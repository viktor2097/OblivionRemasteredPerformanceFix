// Self-test: RT InstanceUploadBuffer stepped growth + gpu_pool_spare hardening
// - FRayTracingScene InstanceUploadBuffer stepped growth (kept intact, relief-aware)
// - Hardening of gpu_pool_spare:
//   * Growable & fixed-size UPLOAD allocators (HeapType == 2, including BigBlockAllocator) rejected (0 upload spares)
//   * Paused maker past old 2-second timeout (>2.1 s): DtorHook NEVER calls OrigDtor while maker is active
//   * Virtual teardown of allocator A first while allocator B holds a ready spare retires B's spare immediately (0 stranded)
//   * Cap-zero / MemoryRelief during in-flight creation cleanly discards the freshly made pool (0 leaked pools/backing)
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>

namespace opf {
uint32_t RtSceneInstanceUploadStepSize(uint32_t need, uint32_t stride);
int64_t RtSceneTestUploadCreate(uint32_t size, uint32_t stride, uint32_t usage, uint32_t* seen);
void GpuPoolSpareHintUpload(uint32_t bytes);
bool GpuPoolSpareUploadThrottled();
uint32_t GpuPoolSparePoolSizeFor(uint32_t defSize, uint32_t maxAlloc, uint32_t minSize);
uint64_t GpuPoolSpareUploadBytes();
uint64_t GpuPoolSpareUploadCap();
int GpuPoolSpareTestReadySize(const void* allocator, uint32_t size);
void GpuPoolSpareTestUploadCounts(uint64_t* taken, uint64_t* made, uint64_t* under, uint64_t* back, uint64_t* hints);
void SetGpuPoolSpareUploadStream(bool on, int keepBudgetMB, bool relief);
bool GpuPoolSpareTestDiscoverNonDeletingDtor(const GameModule& game, uint32_t* nonDelDtor, uint32_t* callSite);
void GpuPoolSpareTestNonDeletingDtor(void* allocator);
void GpuPoolSpareTestSetNonDeletingDtor(void* origNonDelDtor, bool hooked);
void GpuPoolSpareTestUploadStreamAge(uint64_t ms);
void GpuPoolSpareTestSetUploadQuiet(uint32_t quietMs, uint32_t paceMs);
void GpuPoolSpareTestSetUploadEnv(int loadingNow, int highVram);
void GpuPoolSpareTestUploadAgeClocks(uint64_t ms);
void GpuPoolSpareNoteRtBurst();
uint32_t GpuPoolSpareUploadMaxAlloc();
int GpuPoolSpareTestUploadReady(const void* allocator, uint32_t size);
}  // namespace opf

namespace rt_upload_spare {

static std::atomic<int> g_destroyCalls{0}, g_deleteCalls{0}, g_createCalls{0}, g_live{0}, g_liveBacking{0}, g_allocDtorCalls{0},
    g_nonDelDtorCalls{0};
static std::atomic<bool> g_pauseNextCreate{false};
static HANDLE g_evEntered = nullptr;
static HANDLE g_evRelease = nullptr;

static void* FakeAllocDtor(void* allocator, uint32_t)
{
    g_allocDtorCalls.fetch_add(1, std::memory_order_acq_rel);
    return allocator;
}

static void FakeNonDelDtor(void*)
{
    g_nonDelDtorCalls.fetch_add(1, std::memory_order_acq_rel);
}

static void FakeDestroy(void*) { g_destroyCalls.fetch_add(1, std::memory_order_acq_rel); }

static void* FakeDelete(void* pool, uint32_t flags)
{
    g_deleteCalls.fetch_add(1, std::memory_order_acq_rel);
    if (flags & 1) {
        uint8_t* p = static_cast<uint8_t*>(pool);
        uint8_t** blocks = *reinterpret_cast<uint8_t***>(p + 0x70);
        delete[] blocks[0];
        delete[] blocks;
        delete[] p;
        g_liveBacking.fetch_sub(1, std::memory_order_acq_rel);
        g_live.fetch_sub(1, std::memory_order_acq_rel);
    }
    return pool;
}

static void* g_vtbl[3] = {reinterpret_cast<void*>(&FakeDelete), nullptr, reinterpret_cast<void*>(&FakeDestroy)};

// Mirrors exe+0x251FAE0 (FD3D12PoolAllocator::CreateNewPool) + FRHIMemoryPool::Init layout.
static void* FakeCreate(void* allocator, uint16_t index, uint32_t minSize, uint32_t type)
{
    if (g_pauseNextCreate.exchange(false, std::memory_order_acq_rel)) {
        if (g_evEntered) SetEvent(g_evEntered);
        if (g_evRelease) WaitForSingleObject(g_evRelease, 10000);
    }
    g_createCalls.fetch_add(1, std::memory_order_acq_rel);
    g_live.fetch_add(1, std::memory_order_acq_rel);
    g_liveBacking.fetch_add(1, std::memory_order_acq_rel);
    const uint32_t defSize = *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(allocator) + 0x08);
    const uint32_t maxAlloc = *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(allocator) + 0x18);
    uint32_t size = defSize;
    if (minSize > defSize) {
        uint32_t p2 = 1;
        while (p2 < minSize) p2 <<= 1;
        size = (maxAlloc && p2 > maxAlloc) ? maxAlloc : p2;
    }
    uint8_t* p = new uint8_t[0xE8]();
    uint8_t* fb = new uint8_t[0x30]();
    uint8_t** blocks = new uint8_t*[4]();
    blocks[0] = fb;
    *reinterpret_cast<void***>(p) = g_vtbl;
    *reinterpret_cast<uint16_t*>(p + 0x08) = index;
    *reinterpret_cast<uint64_t*>(p + 0x10) = size;
    *reinterpret_cast<uint32_t*>(p + 0x1C) = type;
    *reinterpret_cast<uint64_t*>(p + 0x28) = size;
    uint8_t* head = p + 0x40;
    *reinterpret_cast<uint32_t*>(head + 0x0C) = (3u << 16) | index;
    *reinterpret_cast<uint8_t**>(head + 0x10) = fb;
    *reinterpret_cast<uint8_t**>(head + 0x18) = fb;
    *reinterpret_cast<uint32_t*>(fb + 0x00) = size;
    *reinterpret_cast<uint32_t*>(fb + 0x0C) = (1u << 16) | index;
    *reinterpret_cast<uint8_t**>(fb + 0x10) = head;
    *reinterpret_cast<uint8_t**>(fb + 0x18) = head;
    *reinterpret_cast<uint8_t***>(p + 0x70) = blocks;
    *reinterpret_cast<int32_t*>(p + 0x78) = 1;
    *reinterpret_cast<int32_t*>(p + 0x7C) = 4;
    return p;
}

static void ResetCounters()
{
    g_destroyCalls.store(0, std::memory_order_relaxed);
    g_deleteCalls.store(0, std::memory_order_relaxed);
    g_createCalls.store(0, std::memory_order_relaxed);
    g_live.store(0, std::memory_order_relaxed);
    g_liveBacking.store(0, std::memory_order_relaxed);
    g_allocDtorCalls.store(0, std::memory_order_relaxed);
    g_nonDelDtorCalls.store(0, std::memory_order_relaxed);
    g_pauseNextCreate.store(false, std::memory_order_relaxed);
}

static bool Indexed(void* pool, uint16_t index, uint64_t wantSize)
{
    uint8_t* p = static_cast<uint8_t*>(pool);
    uint8_t* fb = (*reinterpret_cast<uint8_t***>(p + 0x70))[0];
    return *reinterpret_cast<uint64_t*>(p + 0x10) == wantSize && *reinterpret_cast<uint16_t*>(p + 0x08) == index &&
           *reinterpret_cast<uint16_t*>(p + 0x4C) == index && *reinterpret_cast<uint16_t*>(fb + 0x0C) == index;
}

struct FakeAlloc {
    alignas(16) uint8_t b[0x100];
    FakeAlloc(uint32_t defSize, uint32_t maxAlloc, uint32_t heapType)
    {
        memset(b, 0, sizeof b);
        *reinterpret_cast<uint32_t*>(b + 0x08) = defSize;
        *reinterpret_cast<uint32_t*>(b + 0x18) = maxAlloc;
        *reinterpret_cast<uint32_t*>(b + 0x20) = 1;  // kManualSubAllocation
        *reinterpret_cast<uint32_t*>(b + 0x98) = heapType;
    }
};

static void Drain()
{
    while (opf::GpuPoolSpareTestWork()) {}
}

inline void Run(const opf::GameModule& game)
{
    using namespace opf;
    constexpr uint32_t M = 1u << 20;
    constexpr uint32_t kStride = 28;
    constexpr uint32_t kQuantum = 8192u * kStride;  // 229,376 B (224 KiB)

    // 1. PE verification against shipping build 19115871 (0xF19077A4 / 0x9E1E000)
    if (game.timeDateStamp == 0xF19077A4u) {
        // FRayTracingScene::Create InstanceUploadBuffer size check: imul ebx,ebx,1Ch; mov rax,[rdi]; ... cmp ebx,eax; ja; shr eax,1; cmp ebx,eax; jae
        const uint8_t* const chk = game.base + 0x2209087;
        Check(chk[0] == 0x6B && chk[1] == 0xDB && chk[2] == 0x1C && game.base[0x2209095] == 0x3B && game.base[0x2209096] == 0xD8,
              "rtupload PE: FRayTracingScene::Create InstanceUploadBuffer 28 B stride & size check at exe+0x2209087");
        uint32_t c = 0, s = 0, v = 0, pi = 0, ta = 0, dt = 0;
        Check(GpuPoolSpareTestDiscover(game, &c, &s, &v, &pi, &ta, &dt) && c == 0x251FAE0 && s == 0x725D268 && dt == 0x25172A0,
              "rtupload PE: FD3D12PoolAllocator::CreateNewPool & DtorHook slots match");
        uint32_t nd = 0, ndCall = 0;
        const bool ndOk = GpuPoolSpareTestDiscoverNonDeletingDtor(game, &nd, &ndCall);
        Check(ndOk && nd == 0x2515230 && ndCall == 0x24EFA87 && game.base[0x24EFA87] == 0xE8 &&
                  game.base[0x24EFA80] == 0x48 && game.base[0x24EFA81] == 0x8D && game.base[0x24EFA82] == 0x8B &&
                  game.base[0x24EFA83] == 0xE8,
              "rtupload PE: ~FD3D12PoolAllocator non-deleting dtor (exe+0x2515230) & unique embedded BigBlockAllocator call (exe+0x24EFA87) match");
        Check(FindRtSceneKeep(), "rtupload PE: FindRtSceneKeep locates InstanceUploadBuffer RHICreateBuffer site");
    }

    // 2. RtSceneInstanceUploadStepSize mathematical invariants
    Check(RtSceneInstanceUploadStepSize(0, kStride) == 0 && RtSceneInstanceUploadStepSize(kQuantum, 0) == kQuantum,
          "rtupload step: zero need or stride passes through");
    Check(RtSceneInstanceUploadStepSize(kQuantum, kStride) == kQuantum && RtSceneInstanceUploadStepSize(4 * kQuantum, kStride) == 4 * kQuantum,
          "rtupload step: needs below 1 MiB (menu / tiny interior) stay exact");
    Check(RtSceneInstanceUploadStepSize(1u << 20, kStride) == (1u << 20),
          "rtupload step: non-stride-aligned need passes through untouched");
    Check(RtSceneInstanceUploadStepSize(293 * kQuantum, kStride) == 293 * kQuantum,
          "rtupload step: needs above 64 MiB (BigBlockAllocator MaxAllocationSize) stay exact");

    bool allOk = true;
    for (uint32_t k = 1; k <= 300; ++k) {
        const uint32_t need = k * kQuantum;
        const uint32_t out = RtSceneInstanceUploadStepSize(need, kStride);
        if (out < need || (out % kStride) != 0 || (out % kQuantum) != 0 || static_cast<uint64_t>(out) > static_cast<uint64_t>(need) * 2u) {
            allOk = false;
            break;
        }
        if (need <= 64 * M) {
            const uint32_t bNeed = GpuPoolSparePoolSizeFor(8 * M, 64 * M, need);
            const uint32_t bOut = GpuPoolSparePoolSizeFor(8 * M, 64 * M, out);
            if (bOut != bNeed) {
                allOk = false;
                break;
            }
        } else if (out != need) {
            allOk = false;
            break;
        }
    }
    Check(allOk, "rtupload step: all 1..300 UE 224 KiB quanta preserve stride/quantum alignment, <= 2x need, and exact power-of-two pool bucket");

    // Empirical ramp replay: growing from 5..105 quanta (1.1 MiB -> 23.0 MiB)
    {
        uint32_t curCap = 0;
        int creates = 0;
        int creates21to23 = 0;
        for (uint32_t k = 5; k <= 105; ++k) {
            const uint32_t need = k * kQuantum;
            if (!curCap || need > curCap || need < curCap / 2) {
                curCap = RtSceneInstanceUploadStepSize(need, kStride);
                ++creates;
                if (k >= 97 && k <= 105) ++creates21to23;  // 21.2 MiB (97q) .. 23.0 MiB (105q)
            }
        }
        Check(creates <= 12 && creates21to23 == 0 && curCap == 109 * kQuantum,
              "rtupload step: empirical ramp (1..23.0 MiB) collapses from 101 recreations to <= 12, with 0 recreations across 21.2 -> 23.0 MiB");
    }

    // Generic stride-aligned need not on 224 KiB boundary
    {
        const uint32_t need = (22u * M / kStride) * kStride;
        const uint32_t out = RtSceneInstanceUploadStepSize(need, kStride);
        Check(out >= need && (out % kStride) == 0 && out <= 24 * M && GpuPoolSparePoolSizeFor(8 * M, 64 * M, out) == 32 * M,
              "rtupload step: generic stride-aligned need rounds cleanly inside its pool bucket");
    }

    // 3. PoolSizeFor exact power-of-two rule
    Check(GpuPoolSparePoolSizeFor(8 * M, 64 * M, 4096) == 8 * M && GpuPoolSparePoolSizeFor(8 * M, 64 * M, 8 * M) == 8 * M &&
              GpuPoolSparePoolSizeFor(8 * M, 64 * M, 8 * M + 1) == 16 * M && GpuPoolSparePoolSizeFor(8 * M, 64 * M, 16 * M) == 16 * M &&
              GpuPoolSparePoolSizeFor(8 * M, 64 * M, 23 * M) == 32 * M && GpuPoolSparePoolSizeFor(8 * M, 64 * M, 32 * M + 1) == 64 * M &&
              GpuPoolSparePoolSizeFor(8 * M, 64 * M, 80 * M) == 64 * M,
          "rtupload poolsize: exact match to FD3D12PoolAllocator::CreateNewPool power-of-two buckets");

    // 4. UPLOAD allocators (both fixed-size AND growable BigBlockAllocator, HeapType=2) MUST be rejected by gpu_pool_spare!
    ResetCounters();
    {
        FakeAlloc fixedUp(4 * M, 0, 2);
        FakeAlloc fixedDefBufUp(32 * M, 16 * M, 2);
        FakeAlloc bigBlock(8 * M, 64 * M, 2);
        void* got[12] = {};
        int n = 0;

        GpuPoolSpareTestSetup(reinterpret_cast<void*>(&FakeCreate), g_vtbl, reinterpret_cast<void*>(&FakeAllocDtor));
        SetGpuPoolSpare(true, 512, 0);
        Check(GpuPoolSpareUploadCap() == 0 && GpuPoolSpareUploadBytes() == 0 && GpuPoolSpareBytes() == 0 &&
                  !GpuPoolSpareUploadThrottled(),
              "upload-reject: growable UPLOAD spare-ahead is disabled (upload cap/bytes == 0, not throttled under normal budget)");

        got[n++] = GpuPoolSpareTestCall(fixedUp.b, 0, 4096, 1);
        got[n++] = GpuPoolSpareTestCall(fixedDefBufUp.b, 0, 4096, 1);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 0, 4 * M, 1);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 1, 12 * M, 1);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 2, 23 * M, 1);
        GpuPoolSpareHintUpload(24 * M);
        Drain();

        uint64_t uTaken = 1, uMade = 1, uUnder = 1, uBack = 1, uHints = 1;
        GpuPoolSpareTestUploadCounts(&uTaken, &uMade, &uUnder, &uBack, &uHints);
        Check(g_createCalls.load() == 5 &&
                  Indexed(got[2], 0, 8 * M) && Indexed(got[3], 1, 16 * M) && Indexed(got[4], 2, 32 * M) &&
                  GpuPoolSpareTestReady(nullptr) == 0 && GpuPoolSpareTestReady(bigBlock.b) == 0 &&
                  GpuPoolSpareBytes() == 0 && GpuPoolSpareUploadBytes() == 0 &&
                  uTaken == 0 && uMade == 0 && uUnder == 0 && uBack == 0 && uHints == 0,
              "upload-reject: ALL HeapType==2 allocators (including BigBlockAllocator) pass straight through with 0 upload spares");

        // 5. End-to-end RtSceneTestUploadCreate stepped sizing intact under normal play, backs off under MemoryRelief & mode 2
        if (InstallRtSceneKeep(true)) {
            uint32_t seen[3] = {};
            SetRtSceneKeep(1);
            SetGpuPoolSpare(true, 512, 0);
            const uint32_t need21 = 97 * kQuantum;  // 21.2 MiB
            const int64_t created = RtSceneTestUploadCreate(need21, kStride, 0x10104, seen);
            Drain();
            Check(created == 109 * kQuantum && seen[1] == kStride && seen[2] == 0x10104 &&
                      GpuPoolSpareUploadBytes() == 0 && GpuPoolSpareTestReady(nullptr) == 0,
                  "rtscene e2e: InstanceUploadBuffer stepped sizing (21.2 -> 23.84 MiB) stays intact while upload spare-ahead stays disabled");

            // MemoryRelief (cap 0): throttles InstanceUploadBuffer stepping back to exact need
            SetGpuPoolSpare(true, 0, 0);
            Drain();
            Check(GpuPoolSpareUploadThrottled() && GpuPoolSpareUploadBytes() == 0,
                  "rtscene relief: cap 0 reports throttled for stepped upload sizing");
            const int64_t createdRelief = RtSceneTestUploadCreate(need21, kStride, 0x10104, seen);
            Drain();
            Check(createdRelief == need21 && GpuPoolSpareUploadBytes() == 0,
                  "rtscene relief: under MemoryRelief, InstanceUploadBuffer falls back to exact need");

            // Mode 2 (timing only / shared GPU): exact need
            SetGpuPoolSpare(true, 512, 0);
            SetRtSceneKeep(2);
            const int64_t createdMode2 = RtSceneTestUploadCreate(need21, kStride, 0x10104, seen);
            Drain();
            Check(createdMode2 == need21 && GpuPoolSpareUploadBytes() == 0,
                  "rtscene mode 2: timing-only mode leaves InstanceUploadBuffer untouched");
        }

        GpuPoolSpareTestEnd();
        for (int i = 0; i < n; ++i)
            if (got[i]) FakeDelete(got[i], 1);
        Check(g_live.load() == 0 && g_liveBacking.load() == 0,
              "upload-reject cleanup: zero pools or backing allocations leaked");
    }

    // 6. Regression A: Paused maker lasting past old 2.0 s timeout (>2.1 s) -> DtorHook NEVER calls OrigDtor early!
    ResetCounters();
    {
        FakeAlloc a(32 * M, 32 * M, 1);  // DEFAULT heap allocator
        GpuPoolSpareTestSetup(reinterpret_cast<void*>(&FakeCreate), g_vtbl, reinterpret_cast<void*>(&FakeAllocDtor));
        SetGpuPoolSpare(true, 256, 0);

        void* const p0 = GpuPoolSpareTestCall(a.b, 0, 4096, 1);  // queues 32 MiB DEFAULT spare

        g_evEntered = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        g_evRelease = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        g_pauseNextCreate.store(true, std::memory_order_release);

        std::thread worker([] { while (GpuPoolSpareTestWork()) {} });
        const bool entered = g_evEntered && WaitForSingleObject(g_evEntered, 5000) == WAIT_OBJECT_0;

        std::atomic<bool> dtorCalledWhileActive{false};
        std::thread releaser([&] {
            Sleep(2150);  // strictly exceeds old 2000 ms timeout!
            if (g_allocDtorCalls.load(std::memory_order_acquire) != 0)
                dtorCalledWhileActive.store(true, std::memory_order_release);
            if (g_evRelease) SetEvent(g_evRelease);
        });

        const uint64_t t0 = GetTickCount64();
        void* const dtorRet = entered ? GpuPoolSpareTestDtor(a.b, 1) : nullptr;
        const uint64_t waitedMs = GetTickCount64() - t0;

        if (!entered && g_evRelease) SetEvent(g_evRelease);
        releaser.join();
        worker.join();
        if (g_evEntered) { CloseHandle(g_evEntered); g_evEntered = nullptr; }
        if (g_evRelease) { CloseHandle(g_evRelease); g_evRelease = nullptr; }

        GpuPoolSpareTestEnd();
        if (p0) FakeDelete(p0, 1);

        Check(entered && dtorRet == a.b && waitedMs >= 2100 && !dtorCalledWhileActive.load() &&
                  !GpuPoolSpareTestEndTimedOut() && g_allocDtorCalls.load() == 1 &&
                  g_destroyCalls.load() == 1 && g_deleteCalls.load() == 2 &&
                  GpuPoolSpareTestReady(nullptr) == 0 && GpuPoolSpareBytes() == 0 &&
                  g_live.load() == 0 && g_liveBacking.load() == 0,
              "paused-maker >2.1s: DtorHook waits unconditionally (0 timeout-to-free race), retires in-flight pool, then calls OrigDtor (pools=0, backing=0)");
    }

    // 7. Regression B: Virtual teardown of allocator A first while allocator B holds a ready spare -> B's spare retired too!
    ResetCounters();
    {
        FakeAlloc a(32 * M, 32 * M, 1), b(32 * M, 32 * M, 1);
        GpuPoolSpareTestSetup(reinterpret_cast<void*>(&FakeCreate), g_vtbl, reinterpret_cast<void*>(&FakeAllocDtor));
        SetGpuPoolSpare(true, 256, 0);

        void* const pa = GpuPoolSpareTestCall(a.b, 0, 4096, 1);
        void* const pb = GpuPoolSpareTestCall(b.b, 0, 4096, 1);
        Drain();
        const bool bothReadyBefore = (GpuPoolSpareTestReady(a.b) == 1 && GpuPoolSpareTestReady(b.b) == 1 &&
                                      GpuPoolSpareBytes() == 64 * M);

        // Tear down allocator A FIRST: must immediately drain BOTH A's and B's ready spares so none are stranded!
        void* const ra = GpuPoolSpareTestDtor(a.b, 1);
        const bool drainedAllOnFirstDtor = (ra == a.b && GpuPoolSpareTestEnding() &&
                                            GpuPoolSpareTestReady(nullptr) == 0 && GpuPoolSpareBytes() == 0 &&
                                            g_destroyCalls.load() == 2 && g_deleteCalls.load() == 2 &&
                                            g_allocDtorCalls.load() == 1);

        // Subsequent teardown of allocator B must NOT double-destroy anything.
        void* const rb = GpuPoolSpareTestDtor(b.b, 1);
        const bool secondDtorClean = (rb == b.b && g_destroyCalls.load() == 2 && g_deleteCalls.load() == 2 &&
                                      g_allocDtorCalls.load() == 2);

        GpuPoolSpareTestEnd();
        if (pa) FakeDelete(pa, 1);
        if (pb) FakeDelete(pb, 1);

        Check(bothReadyBefore && drainedAllOnFirstDtor && secondDtorClean &&
                  g_live.load() == 0 && g_liveBacking.load() == 0,
              "virtual-teardown A-before-B: first DtorHook drains B's ready spare too (0 stranded spares, 0 double-destroy, pools=0, backing=0)");
    }

    // 8. Regression C: Cap-zero / MemoryRelief during in-flight creation -> freshly created pool discarded cleanly!
    ResetCounters();
    {
        FakeAlloc a(32 * M, 32 * M, 1);
        GpuPoolSpareTestSetup(reinterpret_cast<void*>(&FakeCreate), g_vtbl, reinterpret_cast<void*>(&FakeAllocDtor));
        SetGpuPoolSpare(true, 256, 0);

        void* const p0 = GpuPoolSpareTestCall(a.b, 0, 4096, 1);

        g_evEntered = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        g_evRelease = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        g_pauseNextCreate.store(true, std::memory_order_release);

        std::thread worker([] { while (GpuPoolSpareTestWork()) {} });
        const bool entered = g_evEntered && WaitForSingleObject(g_evEntered, 5000) == WAIT_OBJECT_0;

        // Trigger MemoryRelief / cap-zero while worker is paused inside OrigCreate!
        SetGpuPoolSpare(true, 0, 0);
        if (g_evRelease) SetEvent(g_evRelease);
        worker.join();
        if (g_evEntered) { CloseHandle(g_evEntered); g_evEntered = nullptr; }
        if (g_evRelease) { CloseHandle(g_evRelease); g_evRelease = nullptr; }

        const bool discardedCleanly = (entered && g_destroyCalls.load() == 1 && g_deleteCalls.load() == 1 &&
                                       GpuPoolSpareTestReady(nullptr) == 0 && GpuPoolSpareBytes() == 0 &&
                                       !GpuPoolSpareTestEnding());

        GpuPoolSpareTestEnd();
        if (p0) FakeDelete(p0, 1);

        Check(discardedCleanly && g_live.load() == 0 && g_liveBacking.load() == 0,
              "cap-zero during in-flight make: freshly created pool is discarded cleanly (pools=0, backing=0)");
    }

    // 9. Streaming overflow UPLOAD spares: requires embedded non-deleting dtor hook; reactive take + depth-2 bursts +
    //    proactive 16->32 MiB ladder + 64 MiB LRU eviction + hints + precedence with menu spare + relief + idle TTL.
    ResetCounters();
    {
        FakeAlloc bigBlock(8 * M, 64 * M, 2);
        void* got[24] = {};
        int n = 0;

        GpuPoolSpareTestSetup(reinterpret_cast<void*>(&FakeCreate), g_vtbl, reinterpret_cast<void*>(&FakeAllocDtor));
        SetGpuPoolSpare(true, 384, 0);

        // 9a. Safety gate: without embedded non-deleting dtor hooked, upload stream MUST stay disabled.
        SetGpuPoolSpareUploadStream(true, 384, false);
        Check(GpuPoolSpareUploadCap() == 0 && GpuPoolSpareUploadBytes() == 0,
              "up-stream gate: refused when embedded non-deleting dtor is not hooked");
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 0, 12 * M, 1);
        Drain();
        Check(GpuPoolSpareTestUploadReady(nullptr, 0) == 0 && GpuPoolSpareUploadBytes() == 0,
              "up-stream gate: zero upload spares made without embedded non-deleting dtor coverage");

        // 9b. Enable embedded non-deleting dtor coverage -> cap = min(384/2, 192) = 192 MiB (and 256/2 = 128 MiB).
        GpuPoolSpareTestSetNonDeletingDtor(reinterpret_cast<void*>(&FakeNonDelDtor), true);
        SetGpuPoolSpareUploadStream(true, 256, false);
        const bool cap256Ok = (GpuPoolSpareUploadCap() == 128ull * M);
        SetGpuPoolSpareUploadStream(true, 384, false);
        Check(cap256Ok && GpuPoolSpareUploadCap() == 192ull * M && GpuPoolSpareUploadBytes() == 0,
              "up-stream cap: min(GpuPoolKeepMB/2, 192 MiB) once non-deleting dtor is covered");

        // First 16 MiB miss -> queues 2x 16 MiB + proactive 1x 32 MiB = 64 MiB.
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 1, 12 * M, 1);
        Drain();
        uint64_t uTaken = 0, uMade = 0, uUnder = 0, uBack = 0, uHints = 0;
        GpuPoolSpareTestUploadCounts(&uTaken, &uMade, &uUnder, &uBack, &uHints);
        Check(uUnder == 1 && uTaken == 0 && uMade == 3 &&
                  GpuPoolSpareTestUploadReady(bigBlock.b, 16 * M) == 2 &&
                  GpuPoolSpareTestUploadReady(bigBlock.b, 32 * M) == 1 &&
                  GpuPoolSpareUploadBytes() == 64ull * M && GpuPoolSpareBytes() == 0,
              "up-stream ladder: first 16 MiB call warms 2x 16 MiB + proactive 1x 32 MiB (64 MiB, separate from DEFAULT bytes)");

        // Back-to-back 16 MiB burst (2 takes without calling Drain in between) + first 32 MiB call: ALL 3 hit 0 creates under lock!
        const int createsBeforeBurst = g_createCalls.load();
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 2, 12 * M, 1);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 3, 14 * M, 1);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 4, 23 * M, 1);
        GpuPoolSpareTestUploadCounts(&uTaken, &uMade, &uUnder, &uBack, &uHints);
        Check(g_createCalls.load() == createsBeforeBurst && uTaken == 3 && uUnder == 1 &&
                  Indexed(got[n - 3], 2, 16 * M) && Indexed(got[n - 2], 3, 16 * M) && Indexed(got[n - 1], 4, 32 * M),
              "up-stream burst: back-to-back 16 MiB burst + first 32 MiB surge served at 0 creates under lock");

        // Replenishes 2x 16 MiB + 2x 32 MiB = 96 MiB <= 128 MiB cap.
        Drain();
        Check(GpuPoolSpareTestUploadReady(bigBlock.b, 16 * M) == 2 &&
                  GpuPoolSpareTestUploadReady(bigBlock.b, 32 * M) == 2 &&
                  GpuPoolSpareUploadBytes() == 96ull * M,
              "up-stream replenish: restores 2x 16 MiB + 2x 32 MiB (96 MiB <= 128 MiB cap)");

        // 9c. 64 MiB surge: first runs under lock, evicts oldest 16 MiB spares so 2x32 + 2x64 = 192 MiB fits cleanly!
        GpuPoolSpareTestUploadStreamAge(1000);  // make existing 16/32 MiB older
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 5, 40 * M, 1);
        Drain();
        Check(GpuPoolSpareTestUploadReady(bigBlock.b, 64 * M) == 2 && GpuPoolSpareUploadBytes() <= 192ull * M,
              "up-stream 64 MiB: reactive 64 MiB spares (depth 2 at 192 MiB cap) evict older spares cleanly");
        const int createsBefore64 = g_createCalls.load();
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 6, 48 * M, 1);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 7, 44 * M, 1);  // back-to-back 64 MiB burst (Mania double-buffered RT upload)
        Check(g_createCalls.load() == createsBefore64 && Indexed(got[n - 2], 6, 64 * M) && Indexed(got[n - 1], 7, 64 * M),
              "up-stream 64 MiB: back-to-back 64 MiB calls served from spares at 0 creates under lock");
        Drain();

        // 9d. Precedence with g_up (menu spare): menu spare taken FIRST, streaming spare serves second call immediately.
        SetGpuPoolSpareUploadAhead(true, false, false);
        GpuPoolSpareTestUpKeep(0, 0);
        const uint32_t menuBytes = 3840u * 2160u * 4u;  // 32 MiB bucket
        const int menuReq = GpuPoolSpareUploadAhead(menuBytes);
        Drain();
        uint64_t mt0 = 0, mu0 = 0, mm0 = 0, mb0 = 0;
        GpuPoolSpareTestUpCounts(&mt0, &mu0, &mm0, &mb0);
        const uint64_t stBeforeMenu = uTaken;
        GpuPoolSpareTestUploadCounts(&uTaken, &uMade, &uUnder, &uBack, &uHints);
        const uint64_t st0 = uTaken;
        const int createsBeforePrec = g_createCalls.load();
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 7, menuBytes, 1);  // takes menu spare g_up first
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 8, menuBytes, 1);  // takes streaming spare g_upStream second
        uint64_t mt1 = 0, mu1 = 0, mm1 = 0, mb1 = 0;
        GpuPoolSpareTestUpCounts(&mt1, &mu1, &mm1, &mb1);
        GpuPoolSpareTestUploadCounts(&uTaken, &uMade, &uUnder, &uBack, &uHints);
        (void)stBeforeMenu;
        Check(menuReq == 0 && g_createCalls.load() == createsBeforePrec && mt1 == mt0 + 1 && uTaken == st0 + 1 &&
                  GpuPoolSpareUploadState() == 0,
              "up-stream precedence: menu spare g_up served first, streaming spare serves immediate follow-up at 0 creates");
        SetGpuPoolSpareUploadAhead(false, false, false);
        Drain();

        // 9e. Relief / LoadPeakKeepsBack immediately zeroes cap and returns every spare; hints work after recovery.
        SetGpuPoolSpareUploadStream(true, 384, true);
        Drain();
        Check(GpuPoolSpareUploadCap() == 0 && GpuPoolSpareUploadBytes() == 0 &&
                  GpuPoolSpareTestUploadReady(nullptr, 0) == 0,
              "up-stream relief: MemoryRelief / LoadPeakKeepsBack immediately returns all upload spares (0 MB)");
        GpuPoolSpareHintUpload(13 * M);
        Drain();
        Check(GpuPoolSpareUploadBytes() == 0, "up-stream relief: hints ignored while under relief");

        // Recover from relief and verify proactive hints warm 16->32 MiB AND 32->64 MiB rungs!
        SetGpuPoolSpareUploadStream(true, 384, false);
        const uint64_t hintsBefore = uHints;
        GpuPoolSpareHintUpload(13 * M);  // >= 75% of 16 MiB -> warms 16 MiB + next rung 32 MiB
        Drain();
        GpuPoolSpareTestUploadCounts(&uTaken, &uMade, &uUnder, &uBack, &uHints);
        Check(uHints == hintsBefore + 1 && GpuPoolSpareTestUploadReady(bigBlock.b, 16 * M) == 2 &&
                  GpuPoolSpareTestUploadReady(bigBlock.b, 32 * M) == 1 && GpuPoolSpareUploadBytes() == 64ull * M,
              "up-stream hint: InstanceUploadBuffer 13 MiB hint warms 2x 16 MiB + 1x 32 MiB ahead of miss");

        // Mania dense-RT growth: InstanceUploadBuffer crosses 24 MiB (e.g. 31.9 MiB) -> proactively warms 2x 64 MiB
        // so back-to-back 39.8 MiB RT upload allocations hit 0 creates under lock!
        GpuPoolSpareHintUpload(30 * M);
        Drain();
        const int createsBeforeProactive64 = g_createCalls.load();
        const bool proactive64Ready = (GpuPoolSpareTestUploadReady(bigBlock.b, 64 * M) == 2 &&
                                       GpuPoolSpareUploadBytes() <= 192ull * M);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 9, 40 * M, 1);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 10, 40 * M, 1);
        Check(proactive64Ready && g_createCalls.load() == createsBeforeProactive64 &&
                  Indexed(got[n - 2], 9, 64 * M) && Indexed(got[n - 1], 10, 64 * M),
              "up-stream hint 64 MiB: >=24 MiB hint pre-warms 2x 64 MiB spares so back-to-back 40 MiB bursts take 0 ms under lock");
        Drain();

        // 9f. 3-minute idle TTL returns unused spares automatically.
        GpuPoolSpareTestUploadStreamAge(179000);
        Drain();
        const int stillWarm = GpuPoolSpareTestUploadReady(bigBlock.b, 0);
        GpuPoolSpareTestUploadStreamAge(2000);
        Drain();
        Check(stillWarm >= 2 && GpuPoolSpareTestUploadReady(nullptr, 0) == 0 && GpuPoolSpareUploadBytes() == 0,
              "up-stream TTL: spares stay warm at 179 s and expire cleanly after 180 s idle");

        GpuPoolSpareTestEnd();
        for (int i = 0; i < n; ++i)
            if (got[i]) FakeDelete(got[i], 1);
        Check(g_live.load() == 0 && g_liveBacking.load() == 0,
              "up-stream cleanup: zero pools or backing allocations leaked");
    }

    // 10. Two-thread embedded teardown via NonDeletingDtorHook while OPF-PoolAhead is mid-Orig() on BigBlockAllocator:
    //     NonDeletingDtorHook waits unconditionally until Orig() returns, retires BOTH ready and in-flight upload spares
    //     BEFORE invoking OrigNonDelDtor, and subsequent DtorHook calls perform 0 duplicate destroys.
    ResetCounters();
    {
        FakeAlloc bigBlock(8 * M, 64 * M, 2);
        FakeAlloc defAlloc(32 * M, 32 * M, 1);
        GpuPoolSpareTestSetup(reinterpret_cast<void*>(&FakeCreate), g_vtbl, reinterpret_cast<void*>(&FakeAllocDtor));
        GpuPoolSpareTestSetNonDeletingDtor(reinterpret_cast<void*>(&FakeNonDelDtor), true);
        SetGpuPoolSpare(true, 384, 0);
        SetGpuPoolSpareUploadStream(true, 384, false);

        void* const p0 = GpuPoolSpareTestCall(bigBlock.b, 0, 12 * M, 1);  // queues 2x 16 + 1x 32 MiB
        // Make first spare ready synchronously, then pause worker inside second Orig().
        Check(GpuPoolSpareTestWork(), "up-stream teardown prep: first spare created");
        const bool oneReadyBefore = (GpuPoolSpareTestUploadReady(bigBlock.b, 16 * M) == 1);

        g_evEntered = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        g_evRelease = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        g_pauseNextCreate.store(true, std::memory_order_release);

        std::thread worker([] { while (GpuPoolSpareTestWork()) {} });
        const bool entered = g_evEntered && WaitForSingleObject(g_evEntered, 5000) == WAIT_OBJECT_0;

        std::atomic<bool> nonDelCalledWhileActive{false};
        std::thread releaser([&] {
            Sleep(80);
            if (g_nonDelDtorCalls.load(std::memory_order_acquire) != 0)
                nonDelCalledWhileActive.store(true, std::memory_order_release);
            if (g_evRelease) SetEvent(g_evRelease);
        });

        const uint64_t t0 = GetTickCount64();
        if (entered) GpuPoolSpareTestNonDeletingDtor(bigBlock.b);
        const uint64_t waitedMs = GetTickCount64() - t0;

        if (!entered && g_evRelease) SetEvent(g_evRelease);
        releaser.join();
        worker.join();
        if (g_evEntered) { CloseHandle(g_evEntered); g_evEntered = nullptr; }
        if (g_evRelease) { CloseHandle(g_evRelease); g_evRelease = nullptr; }

        const int destroyAfterNonDel = g_destroyCalls.load();
        const bool endingAfterNonDel = GpuPoolSpareTestEnding();
        const bool noWorkAfterEnd = !GpuPoolSpareTestWork();
        const int readyAfterNonDel = GpuPoolSpareTestUploadReady(nullptr, 0);
        const uint64_t bytesAfterNonDel = GpuPoolSpareUploadBytes();
        void* const rDef = GpuPoolSpareTestDtor(defAlloc.b, 1);

        GpuPoolSpareTestEnd();
        if (p0) FakeDelete(p0, 1);

        Check(oneReadyBefore && entered && waitedMs >= 60 && !nonDelCalledWhileActive.load() &&
                  endingAfterNonDel && g_nonDelDtorCalls.load() == 1 && rDef == defAlloc.b &&
                  destroyAfterNonDel == 2 && g_destroyCalls.load() == 2 &&
                  readyAfterNonDel == 0 && bytesAfterNonDel == 0 &&
                  noWorkAfterEnd && g_live.load() == 0 && g_liveBacking.load() == 0,
              "up-stream non-deleting dtor teardown: waits unconditionally for mid-Orig() upload spare, retires ready+in-flight spares "
              "before OrigNonDelDtor, 0 duplicate destroys on subsequent DtorHook (pools=0, backing=0)");
    }

    // 11. Quiet-window + inter-map cooldown + loading-screen bypass + 64->96 MiB raise + oversize-hint guard
    ResetCounters();
    {
        FakeAlloc bigBlock(8 * M, 64 * M, 2);
        void* got[12] = {};
        int n = 0;

        GpuPoolSpareTestSetup(reinterpret_cast<void*>(&FakeCreate), g_vtbl, reinterpret_cast<void*>(&FakeAllocDtor));
        GpuPoolSpareTestSetNonDeletingDtor(reinterpret_cast<void*>(&FakeNonDelDtor), true);
        GpuPoolSpareTestSetUploadQuiet(1000, 350);
        GpuPoolSpareTestSetUploadEnv(/*loadingNow=*/0, /*highVram=*/0);
        SetGpuPoolSpare(true, 384, 0);
        SetGpuPoolSpareUploadStream(true, 384, false);

        // 11a. In play, miss queues spares, but quiet window (1000 ms) defers Lock2 off the burst frame!
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 0, 12 * M, 1);
        uint32_t retryMs = 0;
        const bool ranDuringBurst = GpuPoolSpareTestWork(&retryMs);
        Check(!ranDuringBurst && retryMs > 0 && retryMs <= 1005 && GpuPoolSpareTestUploadReady(bigBlock.b, 0) == 0,
              "up-stream quiet: defers Lock2 off active growth burst in play and schedules retry timer");

        // Oversize hint (>64 MiB when maxAlloc == 64 MiB) MUST be ignored (no unusable 64 MiB spare queued)!
        GpuPoolSpareHintUpload(70 * M);
        Check(GpuPoolSpareTestUploadReady(bigBlock.b, 64 * M) == 0,
              "up-stream oversize-hint: ignores raw >64 MiB hint when BigBlockAllocator max is 64 MiB");

        // After quiet elapses, ONE spare is made, then 350 ms pace cooldown blocks back-to-back chaining!
        GpuPoolSpareTestUploadAgeClocks(1100);
        const bool madeFirst = GpuPoolSpareTestWork(&retryMs);
        const bool ranBackToBack = GpuPoolSpareTestWork(&retryMs);
        Check(madeFirst && !ranBackToBack && retryMs > 0 && retryMs <= 360 &&
                  GpuPoolSpareTestUploadReady(bigBlock.b, 0) == 1,
              "up-stream pace: makes one spare after quiet window, then pauses 350 ms before next Lock2");

        // Behind a loading screen, quiet/pace is bypassed immediately (all pending spares finish at once)!
        GpuPoolSpareTestSetUploadEnv(/*loadingNow=*/1, /*highVram=*/0);
        Drain();
        Check(GpuPoolSpareTestUploadReady(bigBlock.b, 16 * M) == 2 && GpuPoolSpareTestUploadReady(bigBlock.b, 32 * M) == 1,
              "up-stream loading bypass: finishes pending upload spares immediately behind loading screen");

        // 11b. High-VRAM (16 GB+ with 2-4 GiB free -> 320 MiB) and Ultra-VRAM (>=4 GiB free -> 480 MiB 4-frame ladder)!
        // Behind a loading screen, pre-warms 2x16+3x32+3x64 (320 MiB) or 6x16+4x32+4x64 (480 MiB).
        // In play (quiet-scheduled at >=320 MiB), never speculatively triggers >=64 MiB Lock2 maps (30-55 ms VidMm stalls).
        GpuPoolSpareTestSetUploadEnv(/*loadingNow=*/1, /*highVram=*/1);
        SetGpuPoolSpareUploadStream(true, 384, false);
        const uint64_t highCap = GpuPoolSpareUploadCap();
        Drain();
        const bool loadLadder320Ready = (GpuPoolSpareTestUploadReady(bigBlock.b, 16 * M) == 2 &&
                                         GpuPoolSpareTestUploadReady(bigBlock.b, 32 * M) == 3 &&
                                         GpuPoolSpareTestUploadReady(bigBlock.b, 64 * M) == 3 &&
                                         GpuPoolSpareUploadBytes() == 320ull * M);
        GpuPoolSpareTestSetUploadEnv(/*loadingNow=*/1, /*highVram=*/2);
        SetGpuPoolSpareUploadStream(true, 384, false);
        const uint64_t ultraCap = GpuPoolSpareUploadCap();
        Drain();
        const bool loadLadder480Ready = (GpuPoolSpareTestUploadReady(bigBlock.b, 16 * M) == 6 &&
                                         GpuPoolSpareTestUploadReady(bigBlock.b, 32 * M) == 4 &&
                                         GpuPoolSpareTestUploadReady(bigBlock.b, 64 * M) == 4 &&
                                         GpuPoolSpareUploadBytes() == 480ull * M);
        // Switch to play: taking a 64 MiB spare or sending a 48 MiB hint MUST NOT trigger 64/96 MiB Lock2 in play!
        GpuPoolSpareTestSetUploadEnv(/*loadingNow=*/0, /*highVram=*/2);
        const int createsBeforeTake64 = g_createCalls.load();
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 1, 40 * M, 1);  // consumes 1 of 4 pre-warmed 64 MiB spares at 0 ms
        GpuPoolSpareHintUpload(48 * M);
        GpuPoolSpareTestUploadAgeClocks(2000);
        Drain();
        const bool noBigLock2InPlay = (g_createCalls.load() == createsBeforeTake64 &&
                                       Indexed(got[n - 1], 1, 64 * M) &&
                                       GpuPoolSpareTestUploadReady(bigBlock.b, 64 * M) == 3 &&
                                       GpuPoolSpareTestUploadReady(bigBlock.b, 96 * M) == 0);
        // Next loading screen replenishes 64 MiB back to 4x, and reactive >64 MiB call raises max 64 -> 96 MiB!
        GpuPoolSpareTestSetUploadEnv(/*loadingNow=*/1, /*highVram=*/2);
        Drain();
        const bool loadReplenished64 = (GpuPoolSpareTestUploadReady(bigBlock.b, 64 * M) == 4);
        got[n++] = GpuPoolSpareTestCall(bigBlock.b, 2, 70 * M, 1);
        const uint64_t raisedField = *reinterpret_cast<uint64_t*>(bigBlock.b + 0x18);
        Drain();
        const uint32_t step70 = RtSceneInstanceUploadStepSize(294 * kQuantum, kStride);  // 64.3 MiB -> stepped inside 96 MiB!
        Check(highCap == 320ull * M && loadLadder320Ready && ultraCap == 480ull * M && loadLadder480Ready &&
                  noBigLock2InPlay && loadReplenished64 && raisedField == 96ull * M &&
                  GpuPoolSpareUploadMaxAlloc() == 96u * M && Indexed(got[n - 1], 2, 96 * M) &&
                  GpuPoolSpareTestUploadReady(bigBlock.b, 96 * M) >= 1 &&
                  step70 >= 294 * kQuantum && step70 <= 96 * M && (step70 % kQuantum) == 0,
              "up-stream 96 MiB + tiered load ladders: pre-warms 320/480 MiB behind loads, zero >=64 MiB Lock2 in play, pools reactive >64 MiB");

        GpuPoolSpareTestEnd();
        for (int i = 0; i < n; ++i)
            if (got[i]) FakeDelete(got[i], 1);
        Check(g_live.load() == 0 && g_liveBacking.load() == 0,
              "up-stream quiet+96MiB cleanup: zero pools or backing allocations leaked");
    }
}

}  // namespace rt_upload_spare
