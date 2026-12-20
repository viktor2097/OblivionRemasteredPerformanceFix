// Self-test:
// 1. NaniteRtFixes: discovery of staging hysteresis + both Update re-dirty sites, 1-byte patches verified on mapped PE
// 2. VtFileCacheSize: discovery of fc.BlockSize / fc.NumBlocks, RAM-tier unit tests, apply on mapped PE
// 3. LegacyFaceGenSkip: discovery of both Setting structs + ReadSetting, ReadSetting/WriteSetting unit tests, install
// 4. GcPrepAhead: time-to-pass ETA <= 0.75 s bound (>= 50% count, non-sticky, 10 ms gate, 2 s late
//    pause) + ForceGarbageCollection spurious-OnPass bug fix
#pragma once

#include <cstdint>
#include <cstdio>

static void NaniteFaceGenVtCacheRun(const GameModule& game)
{
    printf("\nNaniteRtFixes, VtFileCacheSize, LegacyFaceGenSkip, GcPrepAhead tightened ramp\n");

    // 1. NaniteRtFixes
    {
        uint32_t rvas[4] = {};
        const char* why = "";
        const bool ok = NaniteRtFixesTestDiscover(game, rvas, &why);
        Check(ok && rvas[0] == 0x20D17A4u && rvas[1] == 0x20D9E85u && rvas[2] == 0x20DA54Bu && rvas[3] == 0x1DF7A80u,
              "nanitert: staging hysteresis + both Update AddPrimitiveToUpdate sites discovered uniquely");
        const bool instOk = InstallNaniteRtFixes(true);
        const bool bytesOk = ok && game.base[rvas[0]] == 0xE2 && game.base[rvas[1]] == 0x01 && game.base[rvas[2]] == 0x01;
        Check(instOk && bytesOk,
              "nanitert: InstallNaniteRtFixes patched staging shr->shl (0xE2) and both dirty flags 0x08->0x01");
    }

    // 2. VtFileCacheSize
    {
        uint32_t rvas[2] = {};
        const char* why = "";
        const bool ok = VtFileCacheTestDiscover(game, rvas, &why);
        Check(ok && rvas[0] == 0x8DA8DE0u && rvas[1] == 0x8DA8DE4u,
              "vtcache: fc.BlockSize (0x8DA8DE0) and fc.NumBlocks (0x8DA8DE4) discovered uniquely");
        const bool tiersOk = VtFileCacheTargetBlocks(8192) == 512 && VtFileCacheTargetBlocks(16384) == 1024 &&
                             VtFileCacheTargetBlocks(24576) == 2048 && VtFileCacheTargetBlocks(65536) == 2048;
        Check(tiersOk, "vtcache: RAM scaling tiers (8G->512, 16G->1024, 24G+->2048) exact");
        if (ok) {
            auto* const nb = reinterpret_cast<int32_t*>(game.base + rvas[1]);
            const bool stockOk = (*nb == 256);
            const bool applied = ApplyVtFileCacheSize(true);
            const bool scaledOk = applied && (*nb == 512 || *nb == 1024 || *nb == 2048);
            *nb = 256;
            Check(stockOk && scaledOk, "vtcache: stock fc.NumBlocks=256 scaled cleanly to host RAM tier");
        }
    }

    // 3. LegacyFaceGenSkip
    {
        uint32_t rvas[3] = {};
        int reads[2] = {};
        const char* why = "";
        const bool ok = LegacyFaceGenTestDiscover(game, rvas, reads, &why);
        Check(ok && rvas[0] == 0x8FB4428u && rvas[1] == 0x8FB78B0u && rvas[2] == 0x66E05B0u && reads[0] >= 8 && reads[1] >= 4,
              "facegen: bUseFaceGenHeads (0x8FB4428), bFaceGenTexturing (0x8FB78B0), and ReadSetting (0x66E05B0) discovered uniquely");
        const int unitFail = LegacyFaceGenTestUnit();
        Check(unitFail == 0,
              "facegen: ReadSettingHook capture+zero, unrelated pass-through, and WriteSetting INI restore unit tests passed");
        const bool instOk = InstallLegacyFaceGenSkip(true);
        const bool patchedOk = ok && game.base[rvas[2]] == 0xE9 &&
                               *reinterpret_cast<const uint64_t*>(game.base + rvas[0]) == 0 &&
                               *reinterpret_cast<const uint64_t*>(game.base + rvas[1]) == 0;
        Check(instOk && patchedOk,
              "facegen: InstallLegacyFaceGenSkip detoured ReadSetting and zeroed both legacy FaceGen settings in .data");
    }

    // 4. GcPrepAhead tightened time-to-pass soft-ramp & ForceGarbageCollection spurious-OnPass fix
    {
        using namespace gcprep_test;
        using gchold_test::g_nowUs;
        uint64_t c[32] = {};
        // 4a. Slow IC-like unload rate (4 levels/s = 250 ms/level) at 16..48 levels: ETA = 16 * 2.0/8 = 4.0 s (> 0.75 s)
        // must NOT open softRamp (preserves level reuse, zero pop-in).
        Setup(1);
        g_soft = 64;
        Before(30.0);
        gchold_test::g_async = true;
        gchold_test::g_elapsedUs = 8000;
        for (int i = 0; i < 48; ++i) { Push(i); Frame(); g_nowUs += 250000; }  // 4/s -> ETA at 48 = 4.0 s
        const size_t slowPreps = g_order.size();
        // 4b. Fast Tamriel-like unload rate (~25/s = 40 ms/level): at 52 levels (need=12, spanUs=280ms -> ETA=0.42 s <= 0.75 s),
        // softRamp opens and prepares cleanly even with async/stream-busy active!
        for (int i = 48; i < 56; ++i) { Push(i); GcPassAfterBusyNoteStream(1); Frame(); g_nowUs += 40000; }
        const size_t fastPreps = g_order.size();
        // 4c. Non-sticky: if unloading pauses for 2.1 s, softRamp MUST close immediately (not stay armed!)
        g_nowUs += 2100000;
        const size_t beforeStop = g_order.size();
        Frame();
        const size_t afterStop = g_order.size();
        // 4d. Strict gates during softRamp: elapsed >= 10.0 ms refuses; NPC units busy (>= 1 ms) refuses; purge refuses
        // Re-accelerate to reopen softRamp (8 levels in 240 ms -> ETA <= 0.75 s)
        for (int i = 56; i < 60; ++i) { Push(i); g_nowUs += 30000; }
        gchold_test::g_elapsedUs = 10100;
        const size_t beforeStrict = g_order.size();
        Frame();
        gchold_test::g_elapsedUs = 8000;
        gchold_test::g_unitUs = 1500;
        Frame();
        gchold_test::g_unitUs = 0;
        gchold_test::g_purge = true;
        Frame();
        gchold_test::g_purge = false;
        const size_t afterStrict = g_order.size();
        Check(slowPreps == 0 && fastPreps >= 4 && afterStop == beforeStop && afterStrict == beforeStrict && g_unlockedPreps == 0,
              "gcprepahead: tightened ETA <= 0.75 s ramp stays closed at IC rates, opens at fast traversal, closes when traversal stops, enforces 10 ms/NPC/purge/GC-lock gates");

        // 4e. ForceGarbageCollection spurious-OnPass bug fix: TSL jittering above interval (interval+1.020 -> interval+1.012)
        // while async loading delays the forced GC must NOT trigger OnPass or wipe level ages.
        Setup(1);
        g_soft = 64;
        for (int i = 0; i < 10; ++i) Push(i);
        gchold_test::g_async = true;
        gchold_test::GhTsl() = gchold_test::g_interval + 1.020f;
        Frame();
        gchold_test::GhTsl() = gchold_test::g_interval + 1.012f;  // ForceGarbageCollection(false) reset TSL to interval+1 + smaller dt
        Frame();
        GcPrepAheadTestCounts(c);
        const uint64_t spuriousPasses = c[3];
        // A real GC pass resets TSL to 0 (< interval) and MUST still be detected
        gchold_test::GhTsl() = 0.016f;
        Frame();
        GcPrepAheadTestCounts(c);
        const uint64_t realPasses = c[3];
        Check(spuriousPasses == 0 && realPasses == 1,
              "gcprepahead: ForceGarbageCollection TSL jitter above interval does not spuriously trigger OnPass; real TSL reset to 0 still triggers OnPass");

        // 4f. Async-delayed soft-GC must NOT mark a timely prediction as LATE or pause the next cycle:
        // softRamp opens at 56 levels, reaches 64 within 0.4 s (requested!), then UE delays GC for 3 s behind async loading.
        Setup(1);
        g_soft = 64;
        Before(30.0);
        gchold_test::g_async = true;
        gchold_test::g_elapsedUs = 8000;
        for (int i = 0; i < 64; ++i) { Push(i); Frame(); g_nowUs += 40000; }  // reaches 64 promptly (< 0.5 s after first prep)
        const size_t preppedInCyc = g_order.size();
        g_nowUs += 3000000;  // UE holds the already-requested GC for 3 s while async loading finishes
        gchold_test::g_async = false;
        gchold_test::GhTsl() = 0.016f;
        g_prepared = 0; g_num = 0;
        Frame();  // OnPass runs
        GcPrepAheadTestCounts(c);
        const uint64_t lateSoftAfterDelay = c[26], pausedAfterDelay = c[27];
        Check(preppedInCyc >= 4 && lateSoftAfterDelay == 0 && pausedAfterDelay == 0,
              "gcprepahead: GC delayed > 2 s behind async loading after soft count was reached promptly does not falsely trigger LATE or pause next cycle");

        gchold_test::g_async = false;
        gchold_test::g_elapsedUs = 9000;
        gchold_test::g_unitUs = 0;
        gchold_test::g_purge = false;
        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
    }
}
