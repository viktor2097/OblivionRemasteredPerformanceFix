// Self-tests included by tests/selftest.cpp:
// - Lumen Zero-Copy In-Place Virtual-Reserve Growth (os_page_cache.cpp + stream_churn.cpp)
// - Paired FMallocBinned2 AllocateImpl OOM Live-Count Repair + Site 1 ReallocExternal Unlock (binned2_unlock.cpp)
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace opf {
bool Binned2UnlockBuildOomStubWithUnwind(uint8_t* region, size_t regionBytes, const uint8_t* loopHead,
                                         const uint8_t* zeroStore, PRUNTIME_FUNCTION* outRf,
                                         const uint8_t** outUnwindInfo, size_t* outUnwindBytes);
bool Binned2UnlockTestOomHardening();
}  // namespace opf

namespace lumen_arena_binned2 {

struct FakeOsBlock {
    size_t size = 0;
    bool isArena = false;
    size_t reserved = 0;
    size_t committed = 0;
};

struct ArenaHarness {
    std::mutex m;
    std::map<void*, FakeOsBlock> live;       // OS-level blocks (either direct VirtualAlloc or arena reserve)
    std::map<void*, size_t> binned2Live;     // simulated FMallocBinned2 PoolInfo table (ptr -> osBytes)
    std::atomic<uint64_t> osAllocs{0}, osReserves{0}, osCommits{0}, osFrees{0}, badFrees{0};
    std::atomic<bool> failCommits{false};
    std::atomic<bool> failAllocs{false};
    std::atomic<bool> swallowNextFree{false};
    std::atomic<bool> retireWithoutHookFreeOnce{false};
    std::atomic<bool> returnNullNextAlloc{false};
    std::atomic<void*> returnSameAddrUnconsumed{nullptr};
    std::atomic<bool> bypassReissueOnce{false};
    std::atomic<bool> injectMetadataAlloc{false};
    std::atomic<bool> tableRemovedBeforeFree{true};
    std::atomic<uint64_t> metadataPassThroughs{0};
    const void* useRetAddr = nullptr;
    const void* wrongRetAddr = reinterpret_cast<const void*>(uintptr_t{0x140E0B3F0ull});
    const void* altDirectRet = nullptr;
    bool useAltRetNext = false;
};

static ArenaHarness g_ah{};

static uint8_t PatternByte(uint64_t idx)
{
    uint64_t x = idx * 0x9E3779B97F4A7C15ull ^ (idx >> 7);
    x ^= x >> 33;
    return static_cast<uint8_t>((x & 0xFFu) == 0 ? 0x5Au : (x & 0xFFu));
}

static void* HarnessOsAlloc(SIZE_T size)
{
    if (g_ah.failAllocs.load(std::memory_order_acquire)) return nullptr;
    void* const p = VirtualAlloc(nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) return nullptr;
    std::lock_guard<std::mutex> l(g_ah.m);
    g_ah.live[p] = FakeOsBlock{size, false, size, size};
    g_ah.osAllocs.fetch_add(1, std::memory_order_relaxed);
    return p;
}

static void* HarnessOsReserve(SIZE_T reserveBytes)
{
    void* const p = VirtualAlloc(nullptr, reserveBytes, MEM_RESERVE, PAGE_READWRITE);
    if (!p) return nullptr;
    std::lock_guard<std::mutex> l(g_ah.m);
    g_ah.live[p] = FakeOsBlock{0, true, reserveBytes, 0};
    g_ah.osReserves.fetch_add(1, std::memory_order_relaxed);
    return p;
}

static void* HarnessOsCommit(void* addr, SIZE_T bytes)
{
    if (g_ah.failCommits.load(std::memory_order_acquire)) return nullptr;
    void* const res = VirtualAlloc(addr, bytes, MEM_COMMIT, PAGE_READWRITE);
    if (!res) return nullptr;
    std::lock_guard<std::mutex> l(g_ah.m);
    for (auto& kv : g_ah.live) {
        auto* const base = static_cast<uint8_t*>(kv.first);
        auto* const a = static_cast<uint8_t*>(addr);
        if (kv.second.isArena && a >= base && a + bytes <= base + kv.second.reserved) {
            const size_t newEnd = static_cast<size_t>((a - base) + bytes);
            if (newEnd > kv.second.committed) kv.second.committed = newEnd;
            break;
        }
    }
    g_ah.osCommits.fetch_add(1, std::memory_order_relaxed);
    return res;
}

static BOOL HarnessOsFree(void* ptr)
{
    if (!ptr) return FALSE;
    // Rule 3 check: for any arena block, its arena table entry MUST already be removed before VirtualFree runs.
    if (LumenArenaLookup(ptr, nullptr, nullptr)) {
        g_ah.tableRemovedBeforeFree.store(false, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> l(g_ah.m);
        auto it = g_ah.live.find(ptr);
        if (it == g_ah.live.end()) {
            g_ah.badFrees.fetch_add(1, std::memory_order_relaxed);
            return FALSE;
        }
        g_ah.live.erase(it);
    }
    g_ah.osFrees.fetch_add(1, std::memory_order_relaxed);
    return VirtualFree(ptr, 0, MEM_RELEASE);
}

static uint64_t HarnessNowMs() { return 10000; }

// Simulates UE FMallocBinned2::QuantizeSize (exe+0xE0C650: AlignUp(count, max(pageSize, alignment))).
static size_t MockBinned2Quantize(size_t count, uint32_t alignment)
{
    const size_t ps = LumenArenaPageSize();
    const size_t gran = alignment > ps ? static_cast<size_t>(alignment) : ps;
    return (count + gran - 1) & ~(gran - 1);
}

// Simulates UE FMallocBinned2::ReallocExternal for large (>16 MiB) and small blocks, routing OS calls
// through OsPageCacheTestAllocRet / OsPageCacheTestFree with the exact verified return addresses.
static void* MockBinned2Realloc(void* ptr, size_t count, uint32_t alignment)
{
    const size_t ps = LumenArenaPageSize();
    const size_t normAlign = alignment < 16 ? 16 : alignment;
    if (count == 0) {
        if (!ptr) return nullptr;
        if (g_ah.swallowNextFree.exchange(false)) return nullptr;  // test unacknowledged free (still in binned2Live)
        size_t osBytes = 0;
        {
            std::lock_guard<std::mutex> l(g_ah.m);
            auto it = g_ah.binned2Live.find(ptr);
            if (it == g_ah.binned2Live.end()) {
                g_ah.badFrees.fetch_add(1, std::memory_order_relaxed);
                return nullptr;
            }
            osBytes = it->second;
            g_ah.binned2Live.erase(it);
        }
        // Test mode: Binned2 logically retired ptr, but FreeHook was not reached (freeAcked == false!).
        if (g_ah.retireWithoutHookFreeOnce.exchange(false)) return nullptr;
        OsPageCacheTestFree(ptr, osBytes);
        return nullptr;
    }

    const size_t alignedReq = (count + normAlign - 1) & ~(normAlign - 1);
    const size_t osBytes = (alignedReq + ps - 1) & ~(ps - 1);

    // Test mode: allocator returns nullptr after completed logical free.
    if (g_ah.returnNullNextAlloc.exchange(false)) return nullptr;

    // Test mode: allocator returns the exact same arena address WITHOUT invoking OsPageCacheTestAllocRet (consumed == false!).
    if (void* const samePtr = g_ah.returnSameAddrUnconsumed.exchange(nullptr)) {
        std::lock_guard<std::mutex> l(g_ah.m);
        g_ah.binned2Live[samePtr] = osBytes;
        return samePtr;
    }

    // Optional defensive test: simulate allocator returning a distinct non-arena buffer during Reissue.
    if (g_ah.bypassReissueOnce.exchange(false)) {
        void* const fresh = HarnessOsAlloc(osBytes);
        if (fresh) {
            std::lock_guard<std::mutex> l(g_ah.m);
            g_ah.binned2Live[fresh] = osBytes;
        }
        return fresh;
    }

    // Optional metadata pass-through stress: emit 3 non-matching OS allocs while TLS is armed (must NOT consume TLS!).
    if (g_ah.injectMetadataAlloc.exchange(false)) {
        // 1) Unrelated retAddr + small pool-info table size (64 KiB)
        void* const m1 = OsPageCacheTestAllocRet(65536, g_ah.wrongRetAddr);
        // 2) Unrelated retAddr + EXACT target osBytes (retAddr filter must reject!)
        void* const m2 = OsPageCacheTestAllocRet(osBytes, g_ah.wrongRetAddr);
        // 3) Valid direct retAddr + WRONG size (size filter must reject!)
        void* const m3 = OsPageCacheTestAllocRet(65536, g_ah.useRetAddr);
        if (m1 && m2 && m3) g_ah.metadataPassThroughs.fetch_add(3, std::memory_order_relaxed);
        if (m1) OsPageCacheTestFree(m1, 65536);
        if (m2) OsPageCacheTestFree(m2, osBytes);
        if (m3) OsPageCacheTestFree(m3, 65536);
    }

    const void* const ret = g_ah.useAltRetNext ? g_ah.altDirectRet : g_ah.useRetAddr;
    g_ah.useAltRetNext = !g_ah.useAltRetNext;
    void* const p = OsPageCacheTestAllocRet(osBytes, ret);
    if (p) {
        std::lock_guard<std::mutex> l(g_ah.m);
        g_ah.binned2Live[p] = osBytes;
    }
    return p;
}

static void StampSparse(uint8_t* buf, size_t startByte, size_t endByte)
{
    if (endByte <= startByte) return;
    // Stamp first 4 KiB, last 4 KiB, and 128 bytes at every 2 MiB boundary across [startByte, endByte).
    const size_t headEnd = (std::min)(endByte, startByte + 4096);
    for (size_t i = startByte; i < headEnd; ++i) buf[i] = PatternByte(i);
    const size_t tailStart = endByte > startByte + 4096 ? endByte - 4096 : startByte;
    for (size_t i = tailStart; i < endByte; ++i) buf[i] = PatternByte(i);
    constexpr size_t kStep = 2ull << 20;
    for (size_t off = ((startByte + kStep - 1) / kStep) * kStep; off < endByte; off += kStep) {
        const size_t span = (std::min)(endByte - off, size_t{128});
        for (size_t j = 0; j < span; ++j) buf[off + j] = PatternByte(off + j);
    }
}

static bool VerifySparse(const uint8_t* buf, size_t startByte, size_t endByte)
{
    if (endByte <= startByte) return true;
    const size_t headEnd = (std::min)(endByte, startByte + 4096);
    for (size_t i = startByte; i < headEnd; ++i)
        if (buf[i] != PatternByte(i)) return false;
    const size_t tailStart = endByte > startByte + 4096 ? endByte - 4096 : startByte;
    for (size_t i = tailStart; i < endByte; ++i)
        if (buf[i] != PatternByte(i)) return false;
    constexpr size_t kStep = 2ull << 20;
    for (size_t off = ((startByte + kStep - 1) / kStep) * kStep; off < endByte; off += kStep) {
        const size_t span = (std::min)(endByte - off, size_t{128});
        for (size_t j = 0; j < span; ++j)
            if (buf[off + j] != PatternByte(off + j)) return false;
    }
    return true;
}

static void TestLumenArena(const GameModule& game)
{
    printf("\nLumen Zero-Copy In-Place Virtual-Reserve Arena\n");

    // 1. Verify Rule 1 PE verification against shipping PE 19115871
    LumenArenaVerifyOut vi{};
    Check(LumenArenaVerifyInfo(&vi) && vi.verified, "lumen_arena: PE Rule 1 verification passed at InstallOsPageCache");
    Check(vi.limitSites[0] == game.base + 0xE0BF38 && vi.limitSites[1] == game.base + 0xE0C171 &&
              vi.limitSites[2] == game.base + 0xE0AB7D && vi.limitSites[3] == game.base + 0xE0AED6,
          "lumen_arena: all four 0x4000000 (64 MiB) Binned2 cache-limit immediates verified (0xE0BF38/0xE0C171/0xE0AB7D/0xE0AED6)");
    Check(vi.bypassSites[0] == game.base + 0xDF1B08 && vi.bypassSites[1] == game.base + 0xDF6DC0 &&
              vi.directRet[0] == game.base + 0xDF1BC1 && vi.directRet[1] == game.base + 0xDF1C2F,
          "lumen_arena: both >16 MiB bypass checks (0xDF1B08/0xDF6DC0) and direct OS alloc returns (0xDF1BC1/0xDF1C2F) verified");
    Check(LumenArenaPageSize() >= 4096 && (LumenArenaPageSize() & (LumenArenaPageSize() - 1)) == 0 &&
              LumenArenaMinBytes() == (32ull << 20) && LumenArenaReserveBytes() == 0x54000000ull,
          "lumen_arena: page size valid, threshold 32 MiB (>16 MiB), reserve 0x54000000 (1.3125 GiB > 0x50001000)");

    StreamChurnFixInfo sc{};
    const bool hasSc = StreamChurnInfo(&sc) && sc.growHook != nullptr;
    Check(hasSc, "lumen_arena: StreamChurnInfo + growHook available");
    if (!hasSc) return;
    using GrowFn = void (*)(void*, int32_t);
    struct TestTArray { void* data; int32_t num; int32_t max; };

    // Initialize fake-OS harness backed by real Win32 VirtualAlloc(MEM_RESERVE / MEM_COMMIT / MEM_RELEASE).
    g_ah.live.clear();
    g_ah.binned2Live.clear();
    g_ah.osAllocs = 0;
    g_ah.osReserves = 0;
    g_ah.osCommits = 0;
    g_ah.osFrees = 0;
    g_ah.badFrees = 0;
    g_ah.failCommits = false;
    g_ah.failAllocs = false;
    g_ah.swallowNextFree = false;
    g_ah.retireWithoutHookFreeOnce = false;
    g_ah.returnNullNextAlloc = false;
    g_ah.returnSameAddrUnconsumed = nullptr;
    g_ah.bypassReissueOnce = false;
    g_ah.injectMetadataAlloc = false;
    g_ah.tableRemovedBeforeFree = true;
    g_ah.metadataPassThroughs = 0;
    g_ah.useRetAddr = vi.directRet[0];
    g_ah.altDirectRet = vi.directRet[1];
    g_ah.useAltRetNext = false;

    OsPageCacheTestInit(&HarnessOsAlloc, &HarnessOsFree, &HarnessNowMs);
    OsPageCacheTestSetArena(&HarnessOsReserve, &HarnessOsCommit, vi.directRet[0], vi.directRet[1], 1);
    SetOsPageCacheAsyncRelease(1);
    SetOsPageCache(1, 64, 5, false);
    StreamChurnTestParallelAlloc(&MockBinned2Quantize, &MockBinned2Realloc, 8ull << 20, 256ull << 10);
    SetLumenKeepCapacityEnabled(true);
    LumenGrowTestSetPeak(0);

    // 2. Multi-step in-place zero-copy growth: 81,250 (6.2 MiB) -> 2.6M (208,003,040 req / 208,003,072 OS) ->
    // 5.2M -> 10.4M -> 16,777,267+slack (0x50001000 <= 0x54000000), plus metadata pass-through during armed TLS!
    {
        SetLumenGroupsPrior(2600000, 2048);
        LumenPriorTestCommitRoom(100000, -1);

        const int32_t initNum = 81250;  // exactly prior / 32 (6.2 MiB < 8 MiB parallel threshold!)
        const int32_t initMax = 81250;
        auto* const initBuf = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, static_cast<size_t>(initMax) * 80, 8));
        StampSparse(initBuf, 0, static_cast<size_t>(initNum) * 80);

        TestTArray arr{initBuf, initNum + 1, initMax};
        g_ah.injectMetadataAlloc.store(true);  // test non-matching retAddr/size pass-through during Create!
        const uint64_t ip0 = LumenGrowInPlaceCount();
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, initNum);

        // Verify 2.6M arena creation with exact 32-byte OS page rounding (208,003,040 -> 208,003,072)!
        void* const arenaBase = arr.data;
        size_t comm0 = 0, res0 = 0;
        const bool createdOk = arenaBase != nullptr && arenaBase != initBuf &&
                               (reinterpret_cast<uintptr_t>(arenaBase) & 0xFFFFu) == 0 &&
                               arr.max == 2600038 &&
                               LumenArenaLookup(arenaBase, &comm0, &res0) &&
                               comm0 == 208003072ull && res0 == 0x54000000ull &&
                               g_ah.osReserves.load() == 1 && g_ah.osCommits.load() == 1 &&
                               g_ah.metadataPassThroughs.load() == 3 &&
                               VerifySparse(static_cast<const uint8_t*>(arenaBase), 0, static_cast<size_t>(initNum) * 80);
        Check(createdOk,
              "lumen_arena create: 81,250 -> 2,600,038 creates 1.3125 GiB arena, exact 4 KiB round (208,003,040 -> 208,003,072), "
              "metadata pass-through intact, payload bit-identical");

        // Step 2: 2.6M -> 5.2M in-place zero-copy (with metadata pass-through during Reissue!)
        auto* const baseBytes = static_cast<uint8_t*>(arenaBase);
        StampSparse(baseBytes, static_cast<size_t>(initNum) * 80, static_cast<size_t>(arr.max) * 80);
        const int32_t num1 = arr.max;
        arr.num = num1 + 1;
        const uint64_t allocsBefore1 = g_ah.osAllocs.load();
        const uint64_t freesBefore1 = g_ah.osFrees.load();
        g_ah.injectMetadataAlloc.store(true);  // test non-matching retAddr/size pass-through during Reissue!
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, num1);
        size_t comm1 = 0, res1 = 0;
        const bool step1Ok = arr.data == arenaBase && arr.max == 5200128 &&
                             LumenGrowInPlaceCount() == ip0 + 1 &&
                             LumenArenaLookup(arenaBase, &comm1, &res1) && comm1 == 416010240ull &&
                             g_ah.osReserves.load() == 1 && g_ah.osCommits.load() == 2 &&
                             g_ah.osAllocs.load() == allocsBefore1 + 3 &&  // ONLY the 3 injected metadata allocs!
                             g_ah.osFrees.load() >= freesBefore1 &&        // old arena was NOT VirtualFree'd!
                             g_ah.live.count(arenaBase) == 1 &&
                             VerifySparse(baseBytes, 0, static_cast<size_t>(num1) * 80);
        Check(step1Ok,
              "lumen_arena in-place 2.6M -> 5.2M: ZERO copy, identical base pointer, tail committed (416,010,240 B), "
              "metadata pass-through during Reissue, bit-identical payload");

        // Step 3: 5.2M -> 10.4M in-place zero-copy
        StampSparse(baseBytes, static_cast<size_t>(num1) * 80, static_cast<size_t>(arr.max) * 80);
        const int32_t num2 = arr.max;
        arr.num = num2 + 1;
        const uint64_t allocsBefore2 = g_ah.osAllocs.load();
        const uint64_t freesBefore2 = g_ah.osFrees.load();
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, num2);
        size_t comm2 = 0;
        const bool step2Ok = arr.data == arenaBase && arr.max >= 10400000 &&
                             LumenGrowInPlaceCount() == ip0 + 2 &&
                             LumenArenaLookup(arenaBase, &comm2, nullptr) && comm2 > comm1 &&
                             g_ah.osReserves.load() == 1 && g_ah.osCommits.load() == 3 &&
                             g_ah.osAllocs.load() == allocsBefore2 && g_ah.osFrees.load() == freesBefore2 &&
                             VerifySparse(baseBytes, 0, static_cast<size_t>(num2) * 80);
        Check(step2Ok,
              "lumen_arena in-place 5.2M -> 10.4M: ZERO copy, 0 OS allocs, 0 VirtualFree, bit-identical payload");

        // Step 4: 10.4M -> 16,777,267 + slack (0x50001000 <= 0x54000000)!
        StampSparse(baseBytes, static_cast<size_t>(num2) * 80, static_cast<size_t>(arr.max) * 80);
        const int32_t num3 = arr.max;
        arr.num = num3 + 1;
        const uint64_t allocsBefore3 = g_ah.osAllocs.load();
        const uint64_t freesBefore3 = g_ah.osFrees.load();
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, num3);
        size_t comm3 = 0;
        bool tailWritable = false;
        if (arr.data == arenaBase && LumenArenaLookup(arenaBase, &comm3, nullptr) && comm3 >= 0x50001000ull) {
            baseBytes[comm3 - 1] = 0xA5;
            tailWritable = (baseBytes[comm3 - 1] == 0xA5);
        }
        const bool step3Ok = arr.data == arenaBase && arr.max == 16777267 &&
                             comm3 == 0x50001000ull && tailWritable &&
                             LumenGrowInPlaceCount() == ip0 + 3 &&
                             g_ah.osReserves.load() == 1 && g_ah.osCommits.load() == 4 &&
                             g_ah.osAllocs.load() == allocsBefore3 && g_ah.osFrees.load() == freesBefore3 &&
                             VerifySparse(baseBytes, 0, static_cast<size_t>(num3) * 80);
        Check(step3Ok,
              "lumen_arena in-place 10.4M -> 16,777,267+slack (0x50001000 <= 0x54000000): ZERO copy, full slack committed & writable");

        // Step 5: Rule 3 Normal Free with async release HELD — must remove table entry BEFORE synchronous VirtualFree
        // and NEVER cache or async-queue the arena block!
        Check(OsPageCacheTestWaitIdle(3000), "lumen_arena: prior non-arena metadata async releases drained before Step 5");
        OsPageCacheTestHold(true);
        const uint64_t freesBeforeNormal = g_ah.osFrees.load();
        OsPageCacheAsyncStatsOut aq0{};
        OsPageCacheTestAsyncStats(&aq0);
        MockBinned2Realloc(arr.data, 0, 8);
        OsPageCacheAsyncStatsOut aq1{};
        OsPageCacheTestAsyncStats(&aq1);
        LumenArenaStatsOut st{};
        LumenArenaStats(&st);
        const bool arenaFreedSync = g_ah.osFrees.load() == freesBeforeNormal + 1 &&
                                    g_ah.live.count(arenaBase) == 0 &&
                                    g_ah.tableRemovedBeforeFree.load() &&
                                    st.activeSlots == 0 && st.normalFrees == 1 &&
                                    aq1.queued == aq0.queued && g_ah.binned2Live.empty();
        OsPageCacheTestHold(false);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(0, 64, 5, false);  // flush cached non-arena blocks (initBuf + metadata m1/m3)
        Check(arenaFreedSync && g_ah.live.empty() && g_ah.badFrees.load() == 0,
              "lumen_arena Rule 3 normal free: table entry removed BEFORE synchronous VirtualFree (never cached/async-queued), 0 leaks");

        SetLumenGroupsPrior(0, 2048);
        LumenPriorTestCommitRoom(-1, -1);
    }

    // 3. Same-OS-page quantized grow (newOsBytes == oldCommitted): 0 extra commits, metadata handshake updates cleanly.
    {
        OsPageCacheTestSetArena(&HarnessOsReserve, &HarnessOsCommit, vi.directRet[0], vi.directRet[1], 1);
        SetLumenKeepCapacityEnabled(false);
        auto* const seed = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
        StampSparse(seed, 0, 250000ull * 80);
        TestTArray arr{seed, 305000, 250000};
        // 305,000 + 3*305,000/8 + 16 = 419,391 -> 33,551,280 -> AlignUp(4096) = 33,554,432 (exact 32 MiB, qMax = 419,430!)
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, 250000);
        void* const base = arr.data;
        size_t commBefore = 0;
        const bool created32 = LumenArenaLookup(base, &commBefore, nullptr) && commBefore == (32ull << 20);
        // Simulate a grow where quantized byte size stays inside the exact same 32 MiB OS page (419,400 -> 419,430).
        auto samePageQuantize = [](size_t count, uint32_t) -> size_t {
            constexpr size_t k32M = 32ull << 20;
            constexpr size_t k50M = 50ull << 20;
            return count <= k50M ? k32M : MockBinned2Quantize(count, 8);
        };
        StreamChurnTestParallelAlloc(samePageQuantize, &MockBinned2Realloc, 8ull << 20, 256ull << 10);
        arr.max = 419400;
        arr.num = 419401;
        const uint64_t commitsBefore = g_ah.osCommits.load();
        const uint64_t ipBefore = LumenGrowInPlaceCount();
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, 419400);
        Check(created32 && arr.data == base && arr.max == 419430 &&
                  g_ah.osCommits.load() == commitsBefore && LumenGrowInPlaceCount() == ipBefore + 1,
              "lumen_arena same-OS-page grow (newOsBytes == oldCommitted): 0 extra commits, handshake updates ArrayMax in-place");
        MockBinned2Realloc(arr.data, 0, 8);
        StreamChurnTestParallelAlloc(&MockBinned2Quantize, &MockBinned2Realloc, 8ull << 20, 256ull << 10);
    }

    // 4. Tail-commit OOM fallback (Rule 5):
    // (a) Tail commit fails AND fresh alloc fails -> old arena and array stay 100% intact!
    // (b) Tail commit fails, fresh alloc succeeds -> falls back to parallel copy, old arena freed cleanly, bit-identical.
    {
        OsPageCacheTestSetArena(&HarnessOsReserve, &HarnessOsCommit, vi.directRet[0], vi.directRet[1], 1);
        SetOsPageCache(0, 64, 5, false);
        SetLumenKeepCapacityEnabled(true);
        auto* const seed = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
        TestTArray arr{seed, 250001, 250000};
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, 250000);  // -> ~500K entries (~40 MiB arena)
        void* const arenaA = arr.data;
        const int32_t maxA = arr.max;
        StampSparse(static_cast<uint8_t*>(arenaA), 0, static_cast<size_t>(maxA) * 80);

        // (a) Both tail commit and fallback OS alloc fail -> old arena MUST remain intact & registered!
        g_ah.failCommits.store(true, std::memory_order_release);
        g_ah.failAllocs.store(true, std::memory_order_release);
        arr.num = maxA + 1;
        g_fakeGrowOldNum = -1;
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, maxA);
        g_ah.failCommits.store(false, std::memory_order_release);
        g_ah.failAllocs.store(false, std::memory_order_release);
        const bool intactOnDoubleOom = arr.data == arenaA && LumenArenaLookup(arenaA, nullptr, nullptr) &&
                                       g_fakeGrowOldNum == maxA &&
                                       VerifySparse(static_cast<const uint8_t*>(arenaA), 0, static_cast<size_t>(maxA) * 80);
        Check(intactOnDoubleOom,
              "lumen_arena tail-commit OOM + alloc OOM: old arena remains 100% intact, registered, and payload untouched");

        // (b) Tail commit fails, fresh alloc succeeds -> parallel copy fallback, old arena freed cleanly!
        arr.max = maxA;
        arr.num = maxA + 1;
        g_ah.failCommits.store(true, std::memory_order_release);
        const uint64_t parBefore = LumenGrowParallelCount();
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, maxA);
        g_ah.failCommits.store(false, std::memory_order_release);
        const bool fallbackCopyOk = arr.data != nullptr && arr.data != arenaA &&
                                    !LumenArenaLookup(arenaA, nullptr, nullptr) &&
                                    LumenGrowParallelCount() == parBefore + 1 &&
                                    VerifySparse(static_cast<const uint8_t*>(arr.data), 0, static_cast<size_t>(maxA) * 80);
        Check(fallbackCopyOk,
              "lumen_arena tail-commit OOM fallback: copies payload bit-identically to fresh block and retires old arena cleanly");
        MockBinned2Realloc(arr.data, 0, 8);
    }

    // 5. Post-free ownership safety & defensive fallback regression tests:
    // 5a: completed logical free + distinct pointer (consumed == false) -> copies, retires old, never calls stock ResizeGrow
    // 5b: unacknowledged logical free (freeAcked == false, both recovery-alloc success & failure) -> never calls stock ResizeGrow on oldData
    // 5c: completed logical free (freeAcked == true) + null reissue -> retires orphaned mapping, clears array, NEVER calls stock ResizeGrow!
    // 5d: completed logical free (freeAcked == true) + same-address return with consumed == false -> NEVER retires live pointer, stays valid & freeable!
    {
        OsPageCacheTestSetArena(&HarnessOsReserve, &HarnessOsCommit, vi.directRet[0], vi.directRet[1], 1);
        SetLumenKeepCapacityEnabled(true);
        auto* const seed = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
        TestTArray arr{seed, 250001, 250000};
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, 250000);
        void* const arenaB = arr.data;
        const int32_t maxB = arr.max;
        StampSparse(static_cast<uint8_t*>(arenaB), 0, static_cast<size_t>(maxB) * 80);

        // 5a: Reissue returns a distinct pointer -> copies from kept arenaB, updates header, releases arenaB!
        g_fakeGrowOldNum = -1;
        g_ah.bypassReissueOnce.store(true);
        arr.num = maxB + 1;
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, maxB);
        Check(g_fakeGrowOldNum == -1 && arr.data != nullptr && arr.data != arenaB && !LumenArenaLookup(arenaB, nullptr, nullptr) &&
                  VerifySparse(static_cast<const uint8_t*>(arr.data), 0, static_cast<size_t>(maxB) * 80),
              "lumen_arena defensive newPtr != oldData fallback: copies from kept mapping, retires old arena cleanly, never calls stock");
        MockBinned2Realloc(arr.data, 0, 8);

        // 5b: Missing freeAcked after logical retire in Binned2 -> recovers without calling stock ResizeGrow on retired oldData!
        {
            auto* const seed2 = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
            TestTArray arr2{seed2, 250001, 250000};
            reinterpret_cast<GrowFn>(sc.growHook)(&arr2, 250000);
            void* const arenaC = arr2.data;
            const int32_t maxC = arr2.max;
            StampSparse(static_cast<uint8_t*>(arenaC), 0, static_cast<size_t>(maxC) * 80);
            g_fakeGrowOldNum = -1;
            g_ah.retireWithoutHookFreeOnce.store(true);
            arr2.num = maxC + 1;
            const uint64_t ipPre = LumenGrowInPlaceCount();
            reinterpret_cast<GrowFn>(sc.growHook)(&arr2, maxC);
            const bool recOk = g_fakeGrowOldNum == -1 && LumenGrowInPlaceCount() == ipPre &&
                               arr2.data != nullptr && arr2.data != arenaC && arr2.max > maxC &&
                               LumenArenaLookup(arenaC, nullptr, nullptr) &&
                               VerifySparse(static_cast<const uint8_t*>(arr2.data), 0, static_cast<size_t>(maxC) * 80);
            Check(recOk,
                  "lumen_arena freeAcked==false after logical retire: recovers with fresh copy, clears growingTid, NEVER calls stock ResizeGrow");
            MockBinned2Realloc(arr2.data, 0, 8);
            // Release the un-hook-freed arenaC cleanly (it was logically erased from binned2Live without calling FreeHook).
            OsPageCacheTestFree(arenaC, 0);

            // Also verify freeAcked == false + null recovery alloc still NEVER calls stock ResizeGrow on oldData!
            auto* const seed2b = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
            TestTArray arr2b{seed2b, 250001, 250000};
            reinterpret_cast<GrowFn>(sc.growHook)(&arr2b, 250000);
            void* const arenaC2 = arr2b.data;
            const int32_t maxC2 = arr2b.max;
            g_fakeGrowOldNum = -1;
            g_ah.swallowNextFree.store(true);
            g_ah.returnNullNextAlloc.store(true);
            arr2b.num = maxC2 + 1;
            reinterpret_cast<GrowFn>(sc.growHook)(&arr2b, maxC2);
            Check(g_fakeGrowOldNum == -1 && LumenArenaLookup(arenaC2, nullptr, nullptr),
                  "lumen_arena freeAcked==false + null recovery: clears growingTid and NEVER invokes stock ResizeGrow");
            MockBinned2Realloc(arenaC2, 0, 8);
        }

        // 5c: Completed logical free (freeAcked == true) followed by null reissue -> NEVER calls stock ResizeGrow on retired oldData!
        {
            auto* const seed3 = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
            TestTArray arr3{seed3, 250001, 250000};
            reinterpret_cast<GrowFn>(sc.growHook)(&arr3, 250000);
            void* const arenaD = arr3.data;
            const int32_t maxD = arr3.max;
            g_fakeGrowOldNum = -1;
            g_ah.returnNullNextAlloc.store(true);
            arr3.num = maxD + 1;
            const uint64_t ipPre = LumenGrowInPlaceCount();
            reinterpret_cast<GrowFn>(sc.growHook)(&arr3, maxD);
            LumenArenaStatsOut stNull{};
            LumenArenaStats(&stNull);
            const bool postFreeNullOk = g_fakeGrowOldNum == -1 && LumenGrowInPlaceCount() == ipPre &&
                                        arr3.data == nullptr && arr3.max == 0 &&
                                        !LumenArenaLookup(arenaD, nullptr, nullptr) &&
                                        stNull.activeSlots == 0 && g_ah.live.count(arenaD) == 0 &&
                                        g_ah.binned2Live.count(arenaD) == 0 && g_ah.badFrees.load() == 0;
            Check(postFreeNullOk,
                  "lumen_arena post-free null reissue: NEVER calls stock ResizeGrow on retired oldData, retires orphaned mapping cleanly");
        }

        // 5d: Completed logical free (freeAcked == true) followed by SAME-ADDRESS return with consumed == false ->
        // NEVER retires/unmaps live newPtr == oldData, keeps payload & mapping intact, and normal free later succeeds cleanly!
        {
            auto* const seed4 = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
            TestTArray arr4{seed4, 250001, 250000};
            reinterpret_cast<GrowFn>(sc.growHook)(&arr4, 250000);
            void* const arenaE = arr4.data;
            const int32_t maxE = arr4.max;
            size_t commPreE = 0;
            const bool hadPreE = LumenArenaLookup(arenaE, &commPreE, nullptr);
            StampSparse(static_cast<uint8_t*>(arenaE), 0, static_cast<size_t>(maxE) * 80);

            g_fakeGrowOldNum = -1;
            g_ah.returnSameAddrUnconsumed.store(arenaE);
            arr4.num = maxE + 1;
            const uint64_t ipPre = LumenGrowInPlaceCount();
            reinterpret_cast<GrowFn>(sc.growHook)(&arr4, maxE);
            size_t commPostE = 0;
            bool tailWritable = false;
            const bool stillLiveInArena = LumenArenaLookup(arenaE, &commPostE, nullptr);
            if (arr4.data == arenaE && stillLiveInArena && commPostE > commPreE) {
                static_cast<uint8_t*>(arenaE)[commPostE - 1] = 0xC3;
                tailWritable = (static_cast<uint8_t*>(arenaE)[commPostE - 1] == 0xC3);
            }
            const bool sameAddrOk = hadPreE && g_fakeGrowOldNum == -1 && LumenGrowInPlaceCount() == ipPre &&
                                    arr4.data == arenaE && arr4.max > maxE &&
                                    stillLiveInArena && commPostE > commPreE && tailWritable &&
                                    g_ah.live.count(arenaE) == 1 &&
                                    VerifySparse(static_cast<const uint8_t*>(arenaE), 0, static_cast<size_t>(maxE) * 80);
            MockBinned2Realloc(arr4.data, 0, 8);
            LumenArenaStatsOut stSame{};
            LumenArenaStats(&stSame);
            Check(sameAddrOk && stSame.activeSlots == 0 && g_ah.live.empty() && g_ah.binned2Live.empty() &&
                      g_ah.badFrees.load() == 0,
                  "lumen_arena post-free same-address return (consumed==false): NEVER retires live pointer, payload intact, subsequent free 0 leaks");
        }
    }

    // 6. Rule 5: OsPageCache OFF (g_on == 0) and MemoryRelief ON -> arena create, in-place grow, and normal free still work!
    {
        OsPageCacheTestSetArena(&HarnessOsReserve, &HarnessOsCommit, vi.directRet[0], vi.directRet[1], 1);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(0, 64, 5, false);  // g_on = false!
        SetLumenKeepCapacityEnabled(true);
        auto* const seed = static_cast<uint8_t*>(MockBinned2Realloc(nullptr, 250000ull * 80, 8));
        TestTArray arr{seed, 250001, 250000};
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, 250000);
        void* const arenaOff = arr.data;
        const int32_t max1 = arr.max;
        StampSparse(static_cast<uint8_t*>(arenaOff), 0, static_cast<size_t>(max1) * 80);

        // Switch MemoryRelief ON (g_on still false) and grow in-place!
        SetOsPageCache(1, 64, 5, true);
        arr.num = max1 + 1;
        const uint64_t ipBefore = LumenGrowInPlaceCount();
        reinterpret_cast<GrowFn>(sc.growHook)(&arr, max1);
        const bool reliefGrowOk = arr.data == arenaOff && LumenGrowInPlaceCount() == ipBefore + 1 &&
                                  VerifySparse(static_cast<const uint8_t*>(arenaOff), 0, static_cast<size_t>(max1) * 80);
        MockBinned2Realloc(arr.data, 0, 8);
        LumenArenaStatsOut st{};
        LumenArenaStats(&st);
        Check(reliefGrowOk && st.activeSlots == 0 && g_ah.live.empty() && g_ah.binned2Live.empty() && g_ah.badFrees.load() == 0,
              "lumen_arena Rule 5 g_on=0 / MemoryRelief safety: arena create, in-place grow, and normal free all run ahead of g_on with 0 leaks");
    }

    // Cleanly restore test overrides
    StreamChurnTestParallelAlloc(nullptr, nullptr, 0, 0);
    OsPageCacheTestSetArena(nullptr, nullptr, nullptr, nullptr, -1);
    SetOsPageCache(0, 64, 5, false);
    SetLumenKeepCapacityEnabled(true);
}

// ---- Binned2 AllocateImpl OOM Live-Count Repair + Site 1 Verification & Direct Stub Execution ----
struct FakeCachedBlock {
    void* ptr;
    uint64_t size;
};

struct OomFreeLog {
    std::vector<std::pair<void*, uint64_t>> calls;
};
static OomFreeLog g_oomLog{};

static void MockBinnedFreeToOs(void* ptr, uint64_t size)
{
    g_oomLog.calls.push_back({ptr, size});
}

static void TestBinned2OomAndSite1(const GameModule& game)
{
    printf("\nBinned2 OOM Live-Count Repair + Site 1 ReallocExternal Unlock\n");

    Binned2UnlockInfoOut info{};
    const bool hasInfo = Binned2UnlockInfo(&info);
    Check(hasInfo, "binned2: Binned2UnlockInfo available");
    if (!hasInfo) return;

    // 1. Exact byte + RIP-relative target verification on mapped shipping PE 19115871
    {
        const bool rvasOk = info.allocateImpl == game.base + 0xDF1AE0 &&
                            info.oomJeSite == game.base + 0xDF1B6B &&
                            info.oomCaveSite == game.base + 0xDF1B75 &&
                            info.oomStub != nullptr &&
                            info.reallocSite == game.base + 0xE0CBCA &&
                            info.reallocLargeTarget == game.base + 0xE0BE90 &&
                            info.mallocSmallSite == game.base + 0xE0C15B &&
                            info.freeBundlesSite == game.base + 0xE0AB40;
        Check(rvasOk, "binned2: exact PE RVAs (OOM 0xDF1B6B/0xDF1B75 -> stub, Site 1 0xE0CBCA -> 0xE0BE90, Site 2 0xE0C15B, Site 3 0xE0AB40)");

        const uint8_t* const je = info.oomJeSite;
        const uint8_t* const cave = info.oomCaveSite;
        const uint8_t* const stub = info.oomStub;
        const bool oomPatchOk = je[0] == 0x74 && je[1] == 0x08 &&
                                cave[0] == 0xE9 && RipTarget(cave, 1, 5) == stub &&
                                cave[5] == 0x66 && cave[6] == 0x0F && cave[7] == 0x1F &&
                                stub[0] == 0x48 && stub[1] == 0x8B && stub[2] == 0x44 && stub[3] == 0x24 && stub[4] == 0x58 &&
                                stub[5] == 0x8B && stub[6] == 0x00 && stub[7] == 0x85 && stub[8] == 0xC0 &&
                                stub[9] == 0x0F && stub[10] == 0x84 && RipTarget(stub + 9, 2, 6) == game.base + 0xDF1B9C &&
                                stub[35] == 0xE9 && RipTarget(stub + 35, 1, 5) == game.base + 0xDF1B80;
        Check(oomPatchOk,
              "binned2 OOM patch: 0xDF1B6B je 0xDF1B75 -> jmp near stub -> jz 0xDF1B9C / clamp 128 / jmp 0xDF1B80 verified");

        // Site 1 reordered 30 bytes at 0xE0CBCA
        const uint8_t* const s1 = info.reallocSite;
        void** const impLeave = FindImportSlot(game.base, "KERNEL32.dll", "LeaveCriticalSection");
        static const uint8_t kS1Head[9] = {0x48, 0x8D, 0x8E, 0x88, 0x0C, 0x00, 0x00, 0xFF, 0x15};
        static const uint8_t kS1Mid[10] = {0x44, 0x8B, 0xC5, 0x48, 0x8B, 0xD3, 0x48, 0x8B, 0xCE, 0xE8};
        static const uint8_t kS1Tail[6] = {0x48, 0x8B, 0xE8, 0x49, 0x3B, 0xDE};  // mov rbp, rax; cmp rbx, r14 (0xE0CBE8)
        const bool site1Ok = memcmp(s1, kS1Head, sizeof kS1Head) == 0 &&
                             RipTarget(s1 + 7, 2, 6) == reinterpret_cast<const uint8_t*>(impLeave) &&
                             memcmp(s1 + 13, kS1Mid, sizeof kS1Mid) == 0 &&
                             RipTarget(s1 + 22, 1, 5) == game.base + 0xE0BE90 &&
                             memcmp(s1 + 27, kS1Tail, sizeof kS1Tail) == 0;
        Check(site1Ok,
              "binned2 Site 1 (0xE0CBCA, 30B): LeaveCriticalSection runs BEFORE MallocExternalLarge with exact RIP targets & fallthrough");

        // Site 2 and Site 3 both active alongside OOM repair + Site 1
        static const uint8_t kS2Patched[9] = {0x48, 0x89, 0x5C, 0x24, 0x38, 0x0F, 0x1F, 0x40, 0x00};
        Check(memcmp(game.base + 0xE0C15B, kS2Patched, sizeof kS2Patched) == 0 &&
                  game.base[0xE0AB40] == 0x48 && game.base[0xE0AB41] == 0x89 && game.base[0xE0AB42] == 0x01,
              "binned2 coexistence: Site 2 (0xE0C15B) patched mov [rsp+38h],rbx + 4B NOP, Site 3 (0xE0AB40) intact");
    }

    // 2. Direct x64 CPU execution of the emitted 40-byte OOM stub on a synthetic AllocateImpl stack frame + 128-slot cache
    {
        auto* const page = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
        Check(page != nullptr, "binned2 stub exec: allocated executable test page");
        if (!page) return;
        memset(page, 0xCC, 4096);

        uint8_t* const entry = page + 0x000;
        uint8_t* const stubAt = page + 0x100;
        uint8_t* const loopHead = page + 0x200;
        uint8_t* const zeroStore = page + 0x240;

        // Emit exact production OOM stub via Binned2UnlockBuildOomStub
        const size_t stubLen = Binned2UnlockBuildOomStub(stubAt, loopHead, zeroStore);
        Check(stubLen == 40, "binned2 stub exec: Binned2UnlockBuildOomStub emitted exact 40 bytes");

        // Harness entry: sets up AllocateImpl's exact [rsp+0x58]/[rsp+0x60], rbx=First, rsi=staleLast, rdi=0, then jumps to stubAt
        uint8_t entryCode[] = {
            0x53,                                // push rbx
            0x56,                                // push rsi
            0x57,                                // push rdi
            0x55,                                // push rbp
            0x41, 0x54,                          // push r12
            0x48, 0x83, 0xEC, 0x70,              // sub rsp, 0x70 (rsp % 16 == 0)
            0x4C, 0x89, 0x44, 0x24, 0x58,        // mov [rsp+0x58], r8 (&FreedPageBlocksNum)
            0x48, 0x8B, 0x84, 0x24, 0xC0, 0x00, 0x00, 0x00,  // mov rax, [rsp+0xC0] (arg5: &CachedTotal)
            0x48, 0x89, 0x44, 0x24, 0x60,        // mov [rsp+0x60], rax
            0x48, 0x8B, 0xD9,                    // mov rbx, rcx (First)
            0x48, 0x8B, 0xF2,                    // mov rsi, rdx (staleLast)
            0x4D, 0x8B, 0xE1,                    // mov r12, r9 (freeFn)
            0x33, 0xFF,                          // xor edi, edi (rdi = 0)
            0x33, 0xED,                          // xor ebp, ebp (loopRan = 0)
            0xE9, 0, 0, 0, 0,                    // jmp stubAt
        };
        const int32_t relToStub = static_cast<int32_t>(stubAt - (entry + sizeof entryCode));
        memcpy(entryCode + sizeof entryCode - 4, &relToStub, 4);
        memcpy(entry, entryCode, sizeof entryCode);

        // loopHead (+0x200): mirrors 0xDF1B80..0xDF1B9A identically (+ sets ebp=1 when loop body runs)
        const uint8_t loopCode[] = {
            0xBD, 0x01, 0x00, 0x00, 0x00,        // +00: mov ebp, 1
            0x48, 0x8B, 0x53, 0x08,              // +05: mov rdx, [rbx+8]
            0x48, 0x8B, 0x0B,                    // +09: mov rcx, [rbx]
            0x41, 0xFF, 0xD4,                    // +0C: call r12
            0x48, 0x89, 0x3B,                    // +0F: mov [rbx], rdi
            0x48, 0x89, 0x7B, 0x08,              // +12: mov [rbx+8], rdi
            0x48, 0x83, 0xC3, 0x10,              // +16: add rbx, 10h
            0x48, 0x3B, 0xDE,                    // +1A: cmp rbx, rsi
            0x75, 0xE1,                          // +1D: jne loopHead (-31)
            0xEB, 0x1F,                          // +1F: jmp zeroStore (+0x240)
        };
        memcpy(loopHead, loopCode, sizeof loopCode);

        // zeroStore (+0x240): mirrors 0xDF1B9C..0xDF1BA8 identically, writes final RSI, returns loopRan
        const uint8_t zeroCode[] = {
            0x48, 0x8B, 0x44, 0x24, 0x58,        // mov rax, [rsp+0x58]
            0x89, 0x38,                          // mov [rax], edi
            0x48, 0x8B, 0x44, 0x24, 0x60,        // mov rax, [rsp+0x60]
            0x48, 0x89, 0x38,                    // mov [rax], rdi
            0x48, 0x8B, 0x84, 0x24, 0xC8, 0x00, 0x00, 0x00,  // mov rax, [rsp+0xC8] (arg6: outFinalRsi)
            0x48, 0x89, 0x30,                    // mov [rax], rsi
            0x8B, 0xC5,                          // mov eax, ebp
            0x48, 0x83, 0xC4, 0x70,              // add rsp, 0x70
            0x41, 0x5C,                          // pop r12
            0x5D,                                // pop rbp
            0x5F,                                // pop rdi
            0x5E,                                // pop rsi
            0x5B,                                // pop rbx
            0xC3,                                // ret
        };
        memcpy(zeroStore, zeroCode, sizeof zeroCode);
        FlushInstructionCache(GetCurrentProcess(), page, 4096);

        using HarnessFn = int (*)(void*, void*, uint32_t*, void (*)(void*, uint64_t), uint64_t*, void**);
        const auto runStub = reinterpret_cast<HarnessFn>(entry);

        // 128 physical slots + 1 sentinel slot at index 128 to prove OOB clamp never touches past slot 127!
        FakeCachedBlock slots[129]{};
        auto initSlots = [&] {
            for (size_t i = 0; i < 129; ++i) {
                slots[i].ptr = reinterpret_cast<void*>(0x10000000ull + i * 0x10000ull);
                slots[i].size = (i + 1) * 65536ull;
            }
            g_oomLog.calls.clear();
        };
        auto verifyCase = [&](uint32_t liveCount, size_t staleCount, size_t expectedFreed, bool expectLoop, const char* label) {
            initSlots();
            uint32_t countVar = liveCount;
            uint64_t totalBytes = 0x12345000ull;
            void* finalRsi = nullptr;
            const int loopRan = runStub(&slots[0], &slots[staleCount], &countVar, &MockBinnedFreeToOs, &totalBytes, &finalRsi);
            bool ok = (loopRan == (expectLoop ? 1 : 0)) && (countVar == 0) && (totalBytes == 0) &&
                      (g_oomLog.calls.size() == expectedFreed);
            if (expectLoop) {
                ok &= (finalRsi == &slots[expectedFreed]);
            }
            for (size_t i = 0; ok && i < expectedFreed; ++i) {
                const void* const expPtr = reinterpret_cast<void*>(0x10000000ull + i * 0x10000ull);
                const uint64_t expSz = (i + 1) * 65536ull;
                ok &= (g_oomLog.calls[i].first == expPtr && g_oomLog.calls[i].second == expSz);
                ok &= (slots[i].ptr == nullptr && slots[i].size == 0);
            }
            for (size_t i = expectedFreed; ok && i < 129; ++i) {
                const void* const expPtr = reinterpret_cast<void*>(0x10000000ull + i * 0x10000ull);
                const uint64_t expSz = (i + 1) * 65536ull;
                ok &= (slots[i].ptr == expPtr && slots[i].size == expSz);
            }
            Check(ok, label);
        };

        verifyCase(0, 10, 0, false,
                   "binned2 stub exec liveCount=0 (drained 10->0): jumps straight to 0xDF1B9C, slot 0 NOT freed/cleared");
        verifyCase(1, 10, 1, true,
                   "binned2 stub exec liveCount=1 (drained 10->1): frees only slot 0, slots 1..9 untouched");
        verifyCase(5, 10, 5, true,
                   "binned2 stub exec liveCount=5 (drained 10->5): frees exact slots 0..4, slots 5..9 untouched");
        verifyCase(12, 5, 12, true,
                   "binned2 stub exec liveCount=12 (grown 5->12 during unlock): frees all 12 live slots 0..11");
        verifyCase(128, 64, 128, true,
                   "binned2 stub exec liveCount=128: frees full 128-slot (0x800B) cache, sentinel slot 128 untouched");
        verifyCase(999, 10, 128, true,
                   "binned2 stub exec liveCount=999: clamps to 128, sentinel slot 128 untouched");
        verifyCase(0xFFFFFFFFu, 10, 128, true,
                   "binned2 stub exec liveCount=0xFFFFFFFF (unsigned corrupt): clamps to 128, sentinel slot 128 untouched");

        VirtualFree(page, 0, MEM_RELEASE);
    }

    // 3. Win64 unwind metadata verification (RtlVirtualUnwind at all 4 required offsets) + rollback & failed RtlAddFunctionTable
    {
        auto verifyUnwindAtFourOffsets = [](const uint8_t* stubBase, const char* label) {
            // Confirm exact instruction encodings at the 4 required probe offsets inside the 40-byte stub:
            // +0x00: mov rax, [rsp+58h] (48 8B 44 24 58) -- beginning
            // +0x05: mov eax, [rax] (8B 00) -- count load
            // +0x1F: lea rsi, [rbx+rax] (48 8D 34 03) -- RSI update
            // +0x23: jmp rel32 (E9 ..) -- final jump
            const bool insnsOk = stubBase[0x00] == 0x48 && stubBase[0x01] == 0x8B &&
                                 stubBase[0x05] == 0x8B && stubBase[0x06] == 0x00 &&
                                 stubBase[0x1F] == 0x48 && stubBase[0x20] == 0x8D && stubBase[0x21] == 0x34 && stubBase[0x22] == 0x03 &&
                                 stubBase[0x23] == 0xE9;

            // Synthetic valid stack frame matching AllocateImpl (exe+0xDF1AE0, unwind RVA 0x882090C):
            // [RSP+0x00..0x18] = home space, [RSP+0x20] = R14, [RSP+0x28] = caller RIP,
            // [RSP+0x30] = RBX, [RSP+0x38] = RBP, [RSP+0x40] = RSI, [RSP+0x48] = RDI.
            alignas(16) uint64_t stack[16]{};
            constexpr uint64_t kSavedR14 = 0x1414141414141414ull;
            constexpr uint64_t kCallerRip = 0x00007FF712345678ull;
            constexpr uint64_t kSavedRbx = 0xBBBBBBBB11111111ull;
            constexpr uint64_t kSavedRbp = 0xBBBBBBBB22222222ull;
            constexpr uint64_t kSavedRsi = 0x5151515133333333ull;
            constexpr uint64_t kSavedRdi = 0xD1D1D1D144444444ull;
            stack[0] = 0xDEAD000000000000ull;  // poison home space so leaf-unwind fallback fails loudly
            stack[1] = 0xDEAD000000000001ull;
            stack[2] = 0xDEAD000000000002ull;
            stack[3] = 0xDEAD000000000003ull;
            stack[4] = kSavedR14;   // +0x20
            stack[5] = kCallerRip;  // +0x28
            stack[6] = kSavedRbx;   // +0x30
            stack[7] = kSavedRbp;   // +0x38
            stack[8] = kSavedRsi;   // +0x40
            stack[9] = kSavedRdi;   // +0x48
            const DWORD64 rsp0 = reinterpret_cast<DWORD64>(&stack[0]);
            const DWORD64 expectCallerRsp = rsp0 + 0x30;  // +0x20 alloc + 0x08 r14 + 0x08 return PC

            static constexpr size_t kOffsets[4] = {0x00, 0x05, 0x1F, 0x23};
            bool allOk = insnsOk;
            for (size_t off : kOffsets) {
                const DWORD64 pc = reinterpret_cast<DWORD64>(stubBase + off);
                DWORD64 imageBase = 0;
                PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(pc, &imageBase, nullptr);
                if (!rf || imageBase != reinterpret_cast<DWORD64>(stubBase) || rf->BeginAddress != 0 || rf->EndAddress != 40) {
                    allOk = false;
                    continue;
                }
                CONTEXT ctx{};
                ctx.Rip = pc;
                ctx.Rsp = rsp0;
                ctx.R14 = 0x9999999900000001ull;
                ctx.Rbx = 0x9999999900000002ull;
                ctx.Rbp = 0x9999999900000003ull;
                ctx.Rsi = 0x9999999900000004ull;
                ctx.Rdi = 0x9999999900000005ull;
                void* handlerData = nullptr;
                DWORD64 establisher = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, pc, rf, &ctx, &handlerData, &establisher, nullptr);
                allOk &= (ctx.Rip == kCallerRip && ctx.Rsp == expectCallerRsp &&
                          ctx.R14 == kSavedR14 && ctx.Rbx == kSavedRbx &&
                          ctx.Rbp == kSavedRbp && ctx.Rsi == kSavedRsi && ctx.Rdi == kSavedRdi);
            }
            // Exclusive end check: stub + 40 must NOT be covered by the 40-byte RUNTIME_FUNCTION entry.
            DWORD64 endBase = 0;
            allOk &= (RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(stubBase + 40), &endBase, nullptr) == nullptr);
            Check(allOk, label);
        };

        // 3a. Verify the live installed OOM stub (registered via RtlAddFunctionTable during InstallBinned2Unlock)
        verifyUnwindAtFourOffsets(
            info.oomStub,
            "binned2 live OOM stub RtlVirtualUnwind (+0/+5/+0x1F/+0x23): recovers Rip/Rsp/R14/Rbx/Rbp/Rsi/Rdi identically");

        // 3b. Emit a fresh OOM stub + unwind info on a scratch page, cross-check against shipping EXE 0x882090C, and unwind!
        auto* const uPage = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        Check(uPage != nullptr, "binned2 scratch unwind test page allocated");
        if (uPage) {
            PRUNTIME_FUNCTION rf = nullptr;
            const uint8_t* unwindBytes = nullptr;
            size_t unwindLen = 0;
            const bool built = Binned2UnlockBuildOomStubWithUnwind(uPage, 256, uPage + 0x200, uPage + 0x240, &rf, &unwindBytes, &unwindLen);
            // Cross-check our emitted UNWIND_INFO directly against shipping PE unwind record at exe+0x882090C!
            const uint8_t* const exeUnwind = game.base + 0x882090C;
            bool exeMatch = built && rf != nullptr && unwindBytes != nullptr && unwindLen == 24 &&
                            exeUnwind[0] == 0x01 && exeUnwind[1] == 0x1A && exeUnwind[2] == 0x0A && exeUnwind[3] == 0x00 &&
                            unwindBytes[0] == 0x02 && unwindBytes[1] == 0x00 && unwindBytes[2] == 0x0A && unwindBytes[3] == 0x00;
            // Compare all 10 unwind-code slots (skipping CodeOffset bytes at even indices in [4..23], matching exact op/info/scaled offsets).
            if (exeMatch) {
                for (size_t i = 4; i < 24; i += 2) {
                    const bool isCodeHeader = (i == 4 || i == 8 || i == 12 || i == 16 || i == 20 || i == 22);
                    if (isCodeHeader) {
                        exeMatch &= (unwindBytes[i] == 0x00 && unwindBytes[i + 1] == exeUnwind[i + 1]);
                    } else {
                        exeMatch &= (unwindBytes[i] == exeUnwind[i] && unwindBytes[i + 1] == exeUnwind[i + 1]);
                    }
                }
            }
            Check(exeMatch, "binned2 unwind metadata matches shipping EXE 0x882090C (same 10 codes & offsets, SizeOfProlog=0, CodeOffset=0)");

            DWORD oldProt = 0;
            const bool protOk = built && VirtualProtect(uPage, 256, PAGE_EXECUTE_READ, &oldProt) != FALSE;
            FlushInstructionCache(GetCurrentProcess(), uPage, 256);
            const bool added = protOk && RtlAddFunctionTable(rf, 1, reinterpret_cast<DWORD64>(uPage)) != FALSE;
            Check(added, "binned2 fresh OOM stub RtlAddFunctionTable registered");
            if (added) {
                verifyUnwindAtFourOffsets(
                    uPage,
                    "binned2 fresh OOM stub RtlVirtualUnwind (+0/+5/+0x1F/+0x23): recovers Rip/Rsp/R14/Rbx/Rbp/Rsi/Rdi identically");
                const bool deleted = RtlDeleteFunctionTable(rf) != FALSE;
                Check(deleted, "binned2 fresh OOM stub RtlDeleteFunctionTable succeeded");
                if (deleted) VirtualFree(uPage, 0, MEM_RELEASE);
            } else {
                VirtualFree(uPage, 0, MEM_RELEASE);
            }
        }

        // 3c. Failed RtlAddFunctionTable prerequisite (0 EXE bytes written) & memcmp-verified rollback + deregister checks
        Check(Binned2UnlockTestOomHardening(),
              "binned2 hardening: failed RtlAddFunctionTable writes 0 EXE bytes; failed jeSite rollback verifies memcmp & RtlDeleteFunctionTable");
    }
}

static void Run(const GameModule& game)
{
    TestLumenArena(game);
    TestBinned2OomAndSite1(game);
}

}  // namespace lumen_arena_binned2
