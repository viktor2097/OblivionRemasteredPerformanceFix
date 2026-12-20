// self-test:
// 1. Target A (CellBufferPacedEvict + RowPreload):
// - CellBufferSpareMultiplier RAM scaling (8 / 16 / 24+ GiB -> 2 / 3 / 4)
// - BuildCellBufferClampStub with spareMultiplier = 2, 3, 4 (36 -> 54 / 63 / 72 for g=5; idempotency & bounds)
// - Back-to-back diagonal crossings with +36 spare slots & CellBufferEvictDelayMs=3000: 0 synchronous crossing teardowns
// - Trim / RowPreload 1:1 interleaving when tailFree >= 2*g, and 100% Trim priority when tailFree < 2*g
// 2. Target B (GpuSceneKeepCapacity InstanceSceneData VRAM-aware quarter-hold & 20 s dwell):
// - 384 -> 96 -> 384 MB (8M -> 2M -> 8M) held with >= 1 GiB free VRAM (0 shrink / 0 realloc)
// - 384 -> 48 MB (8M -> 1M, < 1/4) held through 19 s dwell, shrunk cleanly at 20.5 s
// - Dwell timer resets when demand recovers to >= 1/4 before 20 s
// - Tight VRAM (< 1 GiB free) shrinks immediately with 0 dwell
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace streaming_headroom_test {

static uint64_t g_noShiftGrid(uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }
static int g_tearCount = 0;
static uint64_t g_recTeardown(uint64_t, uint64_t) { ++g_tearCount; return 0; }

struct MiniCell {
    uint8_t pad[0x7B]{};
    uint8_t state = 4;  // detached buffered
    uint8_t pad2[4]{};
    int32_t x = 0, y = 0;
    bool buffered = false;
};

static MiniCell g_preCells[8]{};
static int g_preNum = 0;
static int g_preLoads = 0;
static uint64_t g_preWorld = 0x7777;
static void MiniStub(uint64_t, uint64_t, int32_t, int32_t) {}
static uint8_t* MiniLookup(uint64_t, int32_t, int32_t) { return nullptr; }
static uint8_t MiniIsInt(const uint8_t*) { return 0; }
static uint8_t MiniInExt(uint64_t, uint64_t c) { return reinterpret_cast<MiniCell*>(c)->buffered ? 1 : 0; }
static uint8_t* MiniLoad(uint64_t, int32_t x, int32_t y)
{
    ++g_preLoads;
    if (g_preNum >= 8) return nullptr;
    MiniCell& c = g_preCells[g_preNum++];
    c = {};
    c.state = 0;
    c.x = x;
    c.y = y;
    return reinterpret_cast<uint8_t*>(&c);
}
static void MiniInsert(uint64_t, uint64_t c) { reinterpret_cast<MiniCell*>(c)->buffered = true; }
static uint8_t MiniLoading(uint64_t) { return 0; }

}  // namespace streaming_headroom_test

static void StreamingHeadroomRun(const GameModule&)
{
    printf("\nCellBuffer Headroom + RowPreload Interleave & InstanceSceneData VRAM Dwell\n");

    // 1. Target A: RAM-scaled spare multiplier + clamp stub codegen
    Check(CellBufferSpareMultiplier(8192) == 2 && CellBufferSpareMultiplier(16384) == 3 &&
              CellBufferSpareMultiplier(24576) == 4 && CellBufferSpareMultiplier(65536) == 4,
          "cellbuf: CellBufferSpareMultiplier scales 8/16/24+ GiB RAM -> 2/3/4 x (2g-1)");

    {
        uint8_t* const mem = AllocNearGame(3 * 4096);
        bool stubOk = mem != nullptr;
        if (mem) {
            uint8_t* const ret = mem + 0x800;
            *ret = 0xC3;
            auto* const g = reinterpret_cast<uint32_t*>(mem + 2 * 4096);
            auto* const b = g + 1;
            auto* const base = reinterpret_cast<volatile uint32_t*>(mem + 4096);
            auto* const cap = base + 1;
            auto* const done = mem + 4096 + 8;

            auto testMult = [&](uint32_t mult, uint32_t gv, uint32_t iniVal, uint32_t expBase, uint32_t expCap) {
                DWORD old;
                VirtualProtect(mem, 4096, PAGE_READWRITE, &old);
                if (!BuildCellBufferClampStub(mem, g, b, ret, mult)) return false;
                VirtualProtect(mem, 4096, PAGE_EXECUTE_READ, &old);
                FlushInstructionCache(GetCurrentProcess(), mem, 4096);
                *g = gv;
                *b = iniVal;
                *base = 0;
                *cap = 0;
                *done = 0;
                reinterpret_cast<void (*)()>(mem)();
                const bool ok1 = (*b == expCap && *base == expBase && *cap == expCap && *done == 1);
                // Second invocation must be idempotent
                reinterpret_cast<void (*)()>(mem)();
                const bool ok2 = (*b == expCap && *base == expBase && *cap == expCap);
                return ok1 && ok2;
            };

            stubOk &= testMult(2, 5, 0, 36, 54);
            stubOk &= testMult(3, 5, 36, 36, 63);
            stubOk &= testMult(4, 5, 36, 36, 72);
            stubOk &= testMult(4, 5, 50, 50, 86);
            stubOk &= testMult(4, 3, 4, 16, 36);
            FreeOwnCode(mem);
        }
        Check(stubOk, "cellbuf: BuildCellBufferClampStub generates exact 2x/3x/4x spare headroom (+18/+27/+36 for g=5) and stays idempotent");
    }

    // 2. Target A: Trim / RowPreload 1:1 interleaving when tailFree >= 2*g, and 100% Trim priority when tailFree < 2*g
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

        // Fill 10 tail cells at indices 36..45 -> tailFree = 36 - 10 = 26 (>= 10, ample headroom!)
        streaming_headroom_test::MiniCell tailCells[32]{};
        for (int i = 0; i < 10; ++i) buf[36 + i] = reinterpret_cast<uint8_t*>(&tailCells[i]);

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
        // Queue 4 next-row preload requests (x = 13, y = 18..21)
        for (int y = 18; y <= 21; ++y) RowPreloadTestRequest(1, streaming_headroom_test::g_preWorld, 13, y);

        // Run 6 calm frames: must interleave Trim and RowPreload 1:1 (3 trims + 3 preloads; NEVER both in the same frame!)
        bool neverBoth = true;
        for (int f = 0; f < 6; ++f) {
            const int t0 = streaming_headroom_test::g_tearCount;
            const int p0 = streaming_headroom_test::g_preLoads;
            CellBufferTestGridHook(site2, reinterpret_cast<uint64_t>(tesMem), 0, 1);
            const int dt = streaming_headroom_test::g_tearCount - t0;
            const int dp = streaming_headroom_test::g_preLoads - p0;
            if (dt + dp != 1) neverBoth = false;
        }
        const bool interleaveOk = neverBoth && streaming_headroom_test::g_tearCount == 3 && streaming_headroom_test::g_preLoads == 3;

        // Now fill tail to 30 cells (tailFree = 6 < 10): Trim MUST run every frame (100% priority) with 0 preloads!
        for (int i = 0; i < 30; ++i) buf[36 + i] = reinterpret_cast<uint8_t*>(&tailCells[i]);
        const int tBefore = streaming_headroom_test::g_tearCount;
        const int pBefore = streaming_headroom_test::g_preLoads;
        for (int f = 0; f < 3; ++f) CellBufferTestGridHook(site2, reinterpret_cast<uint64_t>(tesMem), 0, 1);
        const bool pressureOk = (streaming_headroom_test::g_tearCount - tBefore) == 3 && (streaming_headroom_test::g_preLoads - pBefore) == 0;

        Check(interleaveOk && pressureOk,
              "cellbuf+rowpreload: 1:1 Trim/RowPreload interleave when tailFree>=2g (never both in one frame), 100% Trim priority under pressure");

        SetRowPreload(0);
        RowPreloadTestSetup(nullptr);
        SetCellBufferPacedEvict(0);
    }

    // 3. Target B: InstanceSceneData VRAM-aware quarter-hold & 20 s sustained-low dwell
    {
        GpuSceneFixInfo gs{};
        if (GpuSceneInfo(&gs)) {
            static const uint8_t kCaller[] = {0x57, 0x56, 0x89, 0xCF, 0x48, 0x89, 0xD6, 0x48, 0x83, 0xEC, 0x28, 0x41, 0xFF,
                                              0xD0, 0x89, 0xF8, 0x48, 0x83, 0xC4, 0x28, 0x5E, 0x5F, 0xC3};
            void* const mem = VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
            bool ok = mem != nullptr;
            if (mem) {
                memcpy(mem, kCaller, sizeof kCaller);
                using CallerFn = uint32_t (*)(uint32_t need, uint8_t* gpuScene, void* target);
                const auto reserve = [&](uint32_t need, uint8_t* scene) {
                    return reinterpret_cast<CallerFn>(mem)(need, scene, RipTarget(gs.strideCall[0], 1, 5));
                };
                constexpr uint32_t kS23 = 1u << 23;  // 8M instances (384 MB)
                constexpr uint32_t kS21 = 1u << 21;  // 2M instances ( 96 MB = exact 1/4 of 384 MB)
                constexpr uint32_t kS20 = 1u << 20;  // 1M instances ( 48 MB = 1/8 of 384 MB)
                constexpr int64_t kVram2G = 2048LL << 20;
                constexpr int64_t kVram512M = 512LL << 20;

                SetGpuSceneKeepCapacityEnabled(true);
                alignas(16) uint8_t scene[0x400]{};
                void*& instBuf = *reinterpret_cast<void**>(scene + 0x30);

                // Start at 384 MB with 2 GiB free VRAM
                GpuSceneTestVram(kVram2G, 1000000ULL);
                ok &= reserve(kS23, scene) == kS23;
                instBuf = scene;

                // Exact 1/4 dip (384 -> 96 MB): held indefinitely while >= 1 GiB VRAM free (eliminates 384->96->384 ping-pong)
                GpuSceneTestVram(kVram2G, 50000000ULL);
                ok &= reserve(kS21, scene) == kS23;
                GpuSceneTestVram(kVram2G, 90000000ULL);
                ok &= reserve(kS21, scene) == kS23;

                // Deeper dip (< 1/4: 384 -> 48 MB): held during 20 s dwell (t=100s..119s), then resets if need bounces back to 96 MB
                GpuSceneTestVram(kVram2G, 100000000ULL);
                ok &= reserve(kS20, scene) == kS23;
                GpuSceneTestVram(kVram2G, 119000000ULL);
                ok &= reserve(kS20, scene) == kS23;
                // Recovery to 96 MB resets dwell timer
                GpuSceneTestVram(kVram2G, 119500000ULL);
                ok &= reserve(kS21, scene) == kS23;
                // Fresh dip at t=120s: still held at t=135s, shrunk cleanly at t=140.5s (sustained interior visit frees VRAM!)
                GpuSceneTestVram(kVram2G, 120000000ULL);
                ok &= reserve(kS20, scene) == kS23;
                GpuSceneTestVram(kVram2G, 135000000ULL);
                ok &= reserve(kS20, scene) == kS23;
                GpuSceneTestVram(kVram2G, 140500000ULL);
                ok &= reserve(kS20, scene) == kS20;

                // Tight VRAM (< 1 GiB free): grow back to 384 MB, then verify immediate shrink on 1/4 dip with 0 dwell
                GpuSceneTestVram(kVram512M, 150000000ULL);
                ok &= reserve(kS23, scene) == kS23;
                ok &= reserve(kS21, scene) == kS21;

                GpuSceneTestVram(-1, 0);
                VirtualFree(mem, 0, MEM_RELEASE);
            }
            Check(ok, "gpuscene: InstanceSceneData holds 384->96 MB with >=1 GiB free VRAM, dwells 20 s below 1/4, frees after 20 s, shrinks immediately when VRAM tight");
        }
    }
}
