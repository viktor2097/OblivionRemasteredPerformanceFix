// Self-test:
// Part A (Audit hardening):
// 1. IoCellFlush queued-before-active fence, priority bucket count (maxPri=1), stall fallback recovery
// 2. NavLinkFast CoordsHashIndex interior in-place rewrite immunity + duplicate RemoveAllSwap (in navlink test)
// 3. GpuSceneKeep session-peak regrowth gated on InstanceVramHeadroomOk
// 4. ClothDeferFrame strict anti-stacking before kForceFrames even when spent + est <= budget
// Part B (Engine spike fixes):
// 5. GcPassAfterBusy holds calm frames while GcPrepAhead drains >=12-level backlog (>=50 ms age, <=500 ms bound),
//    then releases cleanly once backlog < 12.
// 6. Native Cell Level-Flow pacing & 3 ms time-slicing discovery (exe+0x92CE740 / 0x45975B0 / 0x4590E60) + unit test.
#pragma once

#include <cstdint>
#include <cstdio>

static void AuditFlowSliceRun(const GameModule& game)
{
    printf("\nAudit Hardening + GC Backlog Drain + Native Cell Level-Flow 3ms Slicing\n");

    // 1. IoCellFlush queued-before-active + priority buckets + stall recovery
    Check(IoCellFlushTestAuditUnit(),
          "ioflush: queued read before active with fence, maxPri bucket sum, bounded stall fallback");

    // 2. InstanceSceneData session-peak regrowth gated on VRAM headroom
    {
        GpuSceneFixInfo gs{};
        bool ok = false;
        if (GpuSceneInfo(&gs)) {
            static const uint8_t kCaller[] = {0x57, 0x56, 0x89, 0xCF, 0x48, 0x89, 0xD6, 0x48, 0x83, 0xEC, 0x28, 0x41, 0xFF,
                                              0xD0, 0x89, 0xF8, 0x48, 0x83, 0xC4, 0x28, 0x5E, 0x5F, 0xC3};
            void* const mem = VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
            if (mem) {
                memcpy(mem, kCaller, sizeof kCaller);
                using CallerFn = uint32_t (*)(uint32_t need, uint8_t* gpuScene, void* target);
                const auto reserve = [&](uint32_t need, uint8_t* scene) {
                    return reinterpret_cast<CallerFn>(mem)(need, scene, RipTarget(gs.strideCall[0], 1, 5));
                };
                constexpr uint32_t kS23 = 1u << 23;  // 8M instances (384 MiB)
                constexpr uint32_t kS22 = 1u << 22;  // 4M instances (192 MiB, > 1/8 peak)
                constexpr uint32_t kS21 = 1u << 21;  // 2M instances ( 96 MiB = 1/4 of 384 MiB)
                constexpr uint32_t kS19 = 1u << 19;  // 0.5M instances (< 1/4 of 192 MiB)
                constexpr int64_t kVram2G = 2048LL << 20;
                constexpr int64_t kVram512M = 512LL << 20;

                SetGpuSceneKeepCapacityEnabled(true);
                alignas(16) uint8_t scene[0x400]{};
                void*& instBuf = *reinterpret_cast<void**>(scene + 0x30);

                // Establish session peak = 384 MiB with abundant VRAM
                GpuSceneTestVram(kVram2G, 1000000ULL);
                ok = reserve(kS23, scene) == kS23;
                instBuf = scene;

                // Tight VRAM: shrink to 96 MiB immediately, then grow to 192 MiB -> MUST NOT jump back to 384 MiB peak!
                GpuSceneTestVram(kVram512M, 2000000ULL);
                ok &= reserve(kS21, scene) == kS21;
                ok &= reserve(kS22, scene) == kS22;

                // Abundant VRAM: dip below 1/4 of 192 MiB for >20 s -> shrinks cleanly, then growing to 192 MiB jumps to session peak 384 MiB
                GpuSceneTestVram(kVram2G, 10000000ULL);
                ok &= reserve(kS19, scene) == kS22;
                GpuSceneTestVram(kVram2G, 31000000ULL);
                ok &= reserve(kS19, scene) == kS19;
                ok &= reserve(kS22, scene) == kS23;

                GpuSceneTestVram(-1, 0);
                VirtualFree(mem, 0, MEM_RELEASE);
            }
        }
        Check(ok, "gpuscene: InstanceSceneData peak regrowth gated on VRAM headroom (tight stays 192M, free jumps to 384M)");
    }

    // 2b. CellBufferTailFree counts contiguous trailing vacancies (interior holes do NOT yield trim to RowPreload)
    {
        uint8_t tesMem[0x100]{};
        uint8_t flagsObj[0x40]{};
        uint64_t tesSlot = reinterpret_cast<uint64_t>(tesMem);
        uint64_t flagsSlot = reinterpret_cast<uint64_t>(flagsObj);
        uint8_t* buf[72]{};
        uint8_t** bufPtr = buf;
        memcpy(tesMem + 0x60, &bufPtr, 8);
        memcpy(tesMem + 0xB0, &streaming_headroom_test::g_preWorld, 8);
        const int32_t gx = 10, gy = 20;
        memcpy(tesMem + 0x38, &gx, 4);
        memcpy(tesMem + 0x3C, &gy, 4);

        uint32_t bound = 72;
        volatile uint32_t base = 36, cap = 72;
        volatile uint8_t done = 1;
        uint64_t dh = 0x1234;
        uint8_t site1[4]{}, site2[4]{};
        uint8_t bg = 1;
        uint32_t grids = 5;

        // Place ONLY ONE tail cell at the very last slot buf[71] (buf[36..70] are interior holes -> 0 contiguous trailing vacancies!)
        streaming_headroom_test::MiniCell tailCell{};
        buf[71] = reinterpret_cast<uint8_t*>(&tailCell);

        CellBufferTest cb{};
        cb.grid = reinterpret_cast<void*>(&streaming_headroom_test::g_noShiftGrid);
        cb.teardown = reinterpret_cast<void*>(&streaming_headroom_test::g_recTeardown);
        cb.dataHandler = &dh;
        cb.bound = &bound;
        cb.base = &base;
        cb.cap = &cap;
        cb.done = &done;
        cb.flagsSlot = &flagsSlot;
        cb.site1Ret = site1;
        cb.site2Ret = site2;
        CellBufferTestSetup(cb);
        SetCellBufferPacedEvict(1);
        SetCellBufferEvictDelay(0);

        RowPreloadFakes rf{
            reinterpret_cast<void*>(&streaming_headroom_test::MiniStub),   reinterpret_cast<void*>(&streaming_headroom_test::MiniLookup),
            reinterpret_cast<void*>(&streaming_headroom_test::MiniIsInt),  reinterpret_cast<void*>(&streaming_headroom_test::MiniInExt),
            reinterpret_cast<void*>(&streaming_headroom_test::MiniLoad),   reinterpret_cast<void*>(&streaming_headroom_test::MiniInsert),
            reinterpret_cast<void*>(&streaming_headroom_test::MiniLoading), &bg, &tesSlot, &flagsSlot, &grids};
        RowPreloadTestSetup(&rf);
        SetRowPreload(1);

        streaming_headroom_test::g_tearCount = 0;
        streaming_headroom_test::g_preNum = 0;
        streaming_headroom_test::g_preLoads = 0;
        for (int y = 18; y <= 20; ++y) RowPreloadTestRequest(1, streaming_headroom_test::g_preWorld, 13, y);

        // Frame 1: buf[71] occupied -> contiguous trailing free == 0 (< 2*g = 10) -> Trim MUST run (not RowPreload!)
        CellBufferTestGridHook(site2, reinterpret_cast<uint64_t>(tesMem), 0, 1);
        const bool trimmedBack = (streaming_headroom_test::g_tearCount == 1 && streaming_headroom_test::g_preLoads == 0 && buf[71] == nullptr);

        SetRowPreload(0);
        RowPreloadTestSetup(nullptr);
        SetCellBufferPacedEvict(0);
        Check(trimmedBack,
              "cellbuf: CellBufferTailFree counts contiguous trailing vacancies (occupied buf[71] forces Trim before RowPreload)");
    }

    // 3. ClothDeferFrame strict anti-stacking before kForceFrames even with tiny spentUs
    {
        static uint8_t clothProxy[0x40]{};
        static int clothBuilds = 0;
        clothBuilds = 0;
        auto fakeRec = +[](uint8_t* c) {
            ++clothBuilds;
            *reinterpret_cast<uint8_t**>(c + 0x940) = clothProxy;
        };
        auto fakeUnreg = +[](uint8_t*) {};
        auto fakeSusp = +[](uint8_t* c) -> bool { return *reinterpret_cast<uint8_t**>(c + 0x940) == nullptr; };
        ClothDeferTestSetFakes(reinterpret_cast<void*>(+fakeRec), reinterpret_cast<void*>(+fakeUnreg), reinterpret_cast<void*>(+fakeSusp));
        static uint8_t comp[0x950]{};
        comp[0x8C] = 1;
        *reinterpret_cast<uint8_t**>(comp + 0x940) = nullptr;
        SetClothBuildDefer(true, 3);
        ClothDeferTestSetDistant(1, 2000);
        ClothDeferTestCallRecreate(comp);
        // Even with spentUs=100 and budgetUs=10000 (where spent+est <= budget), unitsRan=true before kForceFrames MUST wait!
        ClothDeferFrame(2015, false, 100, 10000, true);
        const bool strictNoStack = (clothBuilds == 0 && ClothDeferTestPending() == 1);
        // Next calm frame (unitsRan=false, spentUs=100 < budgetUs): builds cleanly!
        ClothDeferFrame(2016, false, 100, 10000, false);
        const bool builtCalm = (clothBuilds == 1 && ClothDeferTestPending() == 0);
        SetClothBuildDefer(false, 3);
        ClothDeferTestSetDistant(-1, 0);
        Check(strictNoStack && builtCalm,
              "clothdefer: strictly forbids stacking when unitsRan=true before kForceFrames even if budget fits");
    }

    // 4. GcPassAfterBusy holds calm frames while GcPrepAhead drains >=12-level backlog (>=50 ms age)
    {
        using namespace gcprep_test;
        using gchold_test::g_nowUs;
        Setup(1, 2, 500);
        gchold_test::GhReset(500);  // enable GcPassAfterBusy 500 ms hold bound!
        g_nowUs = 10000000ull;
        for (int i = 0; i < 20; ++i) Push(i);
        g_prepared = 0;
        gchold_test::GhTsl() = 10.0f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        Frame();  // stamps all 20 levels at t = 10.00 s

        // Prime g_lastTsl just below g_interval so the next frame crosses continuously (cont == true) at age 76 ms (>= 50 ms)!
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        g_nowUs = 10060000ull;
        Frame();  // GhTsl becomes 59.986f < 60.0f; g_lastTsl = 59.986f, not due yet
        g_nowUs = 10076000ull;
        // Frame 1 (calm, 20 pending >= 12): held by backlog, GcPrepAhead drains 8 -> 12 left
        const char r1 = Frame();
        const bool held1 = (r1 != 'P' && g_prepared == 8 && g_num == 12);
        // Frame 2 (calm, 12 pending >= 12): held by backlog, GcPrepAhead drains 8 -> 4 left
        g_nowUs += 16000ull;
        const char r2 = Frame();
        const bool held2 = (r2 != 'P' && g_prepared == 16 && g_num == 4);
        // Frame 3 (calm, 4 pending < 12): released cleanly! Pass runs and finishes the remaining 4 levels!
        g_nowUs += 16000ull;
        const char r3 = Frame();
        const bool released3 = (r3 == 'P' && g_num == 0 && g_order.size() == 20);

        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(held1 && held2 && released3,
              "gc: GcPassAfterBusy holds calm frames to drain >=12-level backlog at >=50ms age (20->12->4->pass)");
    }

    // 5. Native Cell Level-Flow pacing & 3 ms time-slicing discovery + unit test
    {
        uint32_t rvas[3]{};
        const bool found = NpcPacingTestFlowSliceDiscover(game, rvas);
        Check(found && rvas[0] == 0x92CE740 && rvas[1] == 0x45975B0 && rvas[2] == 0x4590E60,
              "flowslice: discovered bFlowTimeLimitEnabled (exe+0x92CE740), setter (0x45975B0), RunOneCommand (0x4590E60)");
        Check(NpcPacingTestFlowSliceUnit(),
              "flowslice: defers flow off >=1.5ms NPC / >=2.5ms flow frames, toggles native 3ms flag cleanly, honors bound");
    }
}
