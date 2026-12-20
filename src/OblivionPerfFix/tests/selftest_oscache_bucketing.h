// Provenance-safe OsPageCache bucketing self-tests, included by tests/selftest.cpp:
// - 1/4-octave size-class bucketing (OsPageCacheBucketSize)
// - Exact sharded provenance tracking + exact-origin counterexample regression
// - Non-AllocateImpl caller exclusion (63A0C20 partial-decommit, DFA3D9 OOM reserve, E0B3F0 pool-info)
// - Protected <= 64 KiB floor (min(32 MiB, cap / 4)) + MemoryRelief full flush
// - Multithreaded provenance/bucketing/floor concurrency stress with actual-backing verification
// - Binned2Unlock Site 2 (0xE0C15B) small-pool unlock PE verification + fail-closed checks
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace opf {
void OsPageCacheTestSlackStats(uint64_t* liveSlack, uint64_t* peakSlack, uint64_t* capBytes, uint64_t* capHits);
void OsPageCacheTestSetSlackCap(uint64_t capBytes);
void OsPageCacheTestLockShard(uint64_t size, bool lock);
bool OsPageCacheTestIsOn();
bool OsPageCacheTestInstallHardening();
}  // namespace opf

namespace oscache_bucketing {

struct TrackedOs {
    std::mutex m;
    std::map<void*, size_t> live;  // ptr -> EXACT OS bytes passed to FakeOsAlloc
    std::atomic<uint64_t> allocs{0}, frees{0}, badFrees{0};
    std::atomic<size_t> lastAllocBytes{0};
    std::atomic<bool> failNext{false};
};
static TrackedOs g_os{};
static uint64_t g_nowMs = 10000;

struct AllocPause {
    std::atomic<bool> armOnce{false};
    std::atomic<size_t> matchSize{0};
    HANDLE evPaused = nullptr;
    HANDLE evResume = nullptr;
};
static AllocPause g_allocPause{};

static void* TrackedAlloc(SIZE_T size)
{
    if (g_os.failNext.exchange(false, std::memory_order_acq_rel)) return nullptr;
    if (g_allocPause.matchSize.load(std::memory_order_acquire) == size &&
        g_allocPause.armOnce.exchange(false, std::memory_order_acq_rel)) {
        if (g_allocPause.evPaused) SetEvent(g_allocPause.evPaused);
        if (g_allocPause.evResume) WaitForSingleObject(g_allocPause.evResume, 5000);
    }
    void* const p = _aligned_malloc(64, 64);  // identity only: cache never dereferences block bytes in FakeAlloc mode
    if (!p) return nullptr;
    {
        std::lock_guard<std::mutex> l(g_os.m);
        g_os.live[p] = size;
    }
    g_os.lastAllocBytes.store(size, std::memory_order_relaxed);
    g_os.allocs.fetch_add(1, std::memory_order_relaxed);
    return p;
}

static BOOL TrackedFree(void* p)
{
    if (!p) return FALSE;
    {
        std::lock_guard<std::mutex> l(g_os.m);
        auto it = g_os.live.find(p);
        if (it == g_os.live.end()) {
            g_os.badFrees.fetch_add(1, std::memory_order_relaxed);
            return FALSE;
        }
        g_os.live.erase(it);
    }
    _aligned_free(p);
    g_os.frees.fetch_add(1, std::memory_order_relaxed);
    return TRUE;
}

static size_t LookupActualOsBytes(void* p)
{
    std::lock_guard<std::mutex> l(g_os.m);
    auto it = g_os.live.find(p);
    return it == g_os.live.end() ? 0 : it->second;
}

static uint64_t TrackedNowMs() { return g_nowMs; }

struct OffDrainPause {
    std::atomic<bool> armOnce{false};
    HANDLE evPaused = nullptr;
    HANDLE evResume = nullptr;
};
static OffDrainPause g_pause{};

static uint64_t PausedProducerNowMs()
{
    if (g_pause.armOnce.exchange(false, std::memory_order_acq_rel)) {
        if (g_pause.evPaused) SetEvent(g_pause.evPaused);
        if (g_pause.evResume) WaitForSingleObject(g_pause.evResume, 5000);
    }
    return g_nowMs;
}

static void ResetTracked()
{
    std::lock_guard<std::mutex> l(g_os.m);
    for (auto& kv : g_os.live) _aligned_free(kv.first);
    g_os.live.clear();
    g_os.allocs = 0;
    g_os.frees = 0;
    g_os.badFrees = 0;
    g_os.lastAllocBytes = 0;
    g_os.failNext = false;
    g_allocPause.armOnce.store(false, std::memory_order_relaxed);
    g_allocPause.matchSize.store(0, std::memory_order_relaxed);
    g_nowMs = 10000;
}

static void Run(const GameModule& game)
{
    printf("\nProvenance-Safe OsPageCache Bucketing + 64 KiB Floor + Binned2 Site 2\n");

    OsPageCacheInfoOut oi{};
    LumenArenaVerifyOut vi{};
    Check(OsPageCacheInfo(&oi) && LumenArenaVerifyInfo(&vi),
          "oscache_bucketing: OsPageCacheInfo and LumenArenaVerifyInfo available");
    const void* const retCacheUnlocked = oi.cacheRet[0];    // exe+0xDF1B4F
    const void* const retCacheLocked = oi.cacheRet[1];      // exe+0xDF1B65
    const void* const retDirectUnlocked = vi.directRet[0];  // exe+0xDF1BC1
    const void* const retDirectLocked = vi.directRet[1];    // exe+0xDF1C2F
    const void* const retPartialDecommit = game.base + 0x63A0C20;
    const void* const retOomReserve = game.base + 0xDFA3D9;
    const void* const retPoolInfo = game.base + 0xE0B3F0;

    // 1. BucketAllocSize mathematical invariants: exact <= 64 KiB and > 16 MiB, monotonic, idempotent, page-aligned, < 25% slack, 32 buckets.
    {
        bool passThroughOk = OsPageCacheBucketSize(0) == 0 && OsPageCacheBucketSize(4096) == 4096 &&
                             OsPageCacheBucketSize(65536) == 65536 &&
                             OsPageCacheBucketSize((16ull << 20) + 4096) == (16ull << 20) + 4096 &&
                             OsPageCacheBucketSize(32ull << 20) == (32ull << 20) &&
                             OsPageCacheBucketSize(208003072ull) == 208003072ull;
        bool spotOk = OsPageCacheBucketSize(68ull << 10) == (80ull << 10) &&
                      OsPageCacheBucketSize(80ull << 10) == (80ull << 10) &&
                      OsPageCacheBucketSize(96ull << 10) == (96ull << 10) &&
                      OsPageCacheBucketSize(112ull << 10) == (112ull << 10) &&
                      OsPageCacheBucketSize(128ull << 10) == (128ull << 10) &&
                      OsPageCacheBucketSize(280ull << 10) == (320ull << 10) &&
                      OsPageCacheBucketSize(300ull << 10) == (320ull << 10) &&
                      OsPageCacheBucketSize((1ull << 20) + 4096) == (1280ull << 10) &&
                      OsPageCacheBucketSize((8ull << 20) + 4096) == (10ull << 20) &&
                      OsPageCacheBucketSize((16ull << 20) - 4096) == (16ull << 20) &&
                      OsPageCacheBucketSize(16ull << 20) == (16ull << 20);
        bool sweepOk = true;
        size_t prev = 0;
        std::set<size_t> distinctBuckets;
        for (size_t sz = 4096; sz <= (16ull << 20) + (64ull << 10); sz += 4096) {
            const size_t b = OsPageCacheBucketSize(sz);
            if (b < sz || b < prev || (b & 4095) != 0) sweepOk = false;
            if (OsPageCacheBucketSize(b) != b) sweepOk = false;
            if (sz <= 65536 || sz > (16ull << 20)) {
                if (b != sz) sweepOk = false;
            } else {
                // Strictly < 25% slack: (b - sz) / sz < 1/4 <=> (b - sz) * 4 < sz
                if ((b - sz) * 4 >= sz) sweepOk = false;
                if (b > (16ull << 20)) sweepOk = false;
                distinctBuckets.insert(b);
            }
            prev = b;
        }
        Check(passThroughOk && spotOk && sweepOk && distinctBuckets.size() == 32,
              "oscache_bucketing BucketAllocSize: exact <=64K/>16M, monotonic, idempotent, 4K-aligned, <25% slack, exactly 32 buckets");
    }

    // 2. Exact-origin counterexample regression test (pre-OPF, relief-era, and async salvage).
    {
        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        constexpr size_t K280 = 280ull << 10;
        constexpr size_t K300 = 300ull << 10;
        constexpr size_t K320 = 320ull << 10;
        constexpr size_t K256 = 256ull << 10;

        // (a) Allocate exact 280 KiB while cache OFF (pre-OPF) and exact 280 KiB during MemoryRelief.
        SetOsPageCache(0, 256, 15, false);
        void* const preOpf280 = OsPageCacheTestAllocRet(K280, retCacheUnlocked);
        void* const preOpf256 = OsPageCacheTestAllocRet(K256, retCacheUnlocked);  // exact bucket boundary!
        SetOsPageCache(1, 256, 15, true);  // relief ON -> g_on = false
        void* const relief280 = OsPageCacheTestAllocRet(K280, retDirectUnlocked);
        const bool exactOrigOk = preOpf280 != nullptr && relief280 != nullptr && preOpf256 != nullptr &&
                                 LookupActualOsBytes(preOpf280) == K280 && LookupActualOsBytes(relief280) == K280 &&
                                 LookupActualOsBytes(preOpf256) == K256 &&
                                 OsPageCacheTestProvLookup(preOpf280) == 0 && OsPageCacheTestProvLookup(relief280) == 0;

        // (b) Turn cache ON + AsyncRelease ON (HELD so released blocks stay in async queue too!)
        SetOsPageCacheAsyncRelease(1);
        SetOsPageCache(1, 256, 15, false);
        OsPageCacheTestHold(true);

        // Free both exact 280 KiB blocks (NOT in provenance table) -> MUST NOT enter 320 KiB cache bucket!
        OsPageCacheTestFree(preOpf280, K280);
        OsPageCacheTestFree(relief280, K280);
        OsPageCacheStatsOut sAfterFree{};
        OsPageCacheTestStats(&sAfterFree);

        // Request 300 KiB from BOTH cache-miss and direct-alloc AllocateImpl sites -> MUST NEVER get preOpf280 or relief280!
        void* const got300a = OsPageCacheTestAllocRet(K300, retCacheUnlocked);
        void* const got300b = OsPageCacheTestAllocRet(K300, retDirectUnlocked);
        const bool noOverAdvertise = got300a != nullptr && got300b != nullptr &&
                                     got300a != preOpf280 && got300a != relief280 &&
                                     got300b != preOpf280 && got300b != relief280 &&
                                     LookupActualOsBytes(got300a) == K320 && LookupActualOsBytes(got300b) == K320 &&
                                     OsPageCacheTestProvLookup(got300a) == K320 && OsPageCacheTestProvLookup(got300b) == K320;

        // Free pre-OPF exact 256 KiB (already a bucket boundary!) -> safe to cache and reuse immediately!
        OsPageCacheTestFree(preOpf256, K256);
        void* const reuse256 = OsPageCacheTestAllocRet(K256, retCacheUnlocked);
        const bool boundarySafeOk = reuse256 == preOpf256 && LookupActualOsBytes(reuse256) == K256 &&
                                    OsPageCacheTestProvLookup(reuse256) == 0;

        OsPageCacheTestFree(got300a, K300);
        OsPageCacheTestFree(got300b, K300);
        OsPageCacheTestFree(reuse256, K256);
        OsPageCacheTestHold(false);
        Check(OsPageCacheTestWaitIdle(3000), "oscache_bucketing counterexample: async queue drained cleanly");
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(0, 256, 15, false);
        OsPageCacheBucketStatsOut bs{};
        OsPageCacheTestBucketStats(&bs);
        Check(exactOrigOk && sAfterFree.blocks == 0 && noOverAdvertise && boundarySafeOk &&
                  bs.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing counterexample: exact 280K (pre-OPF/relief/async) NEVER handed to 300K caller; exact 256K boundary caches cleanly");
    }

    // 3. Provenance round-trip, cross-size reuse (280K -> 300K -> 320K), all 4 AllocateImpl sites, relief drain, and shard-full fail-closed.
    {
        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(1, 256, 15, false);
        constexpr size_t K280 = 280ull << 10;
        constexpr size_t K300 = 300ull << 10;
        constexpr size_t K320 = 320ull << 10;

        // Allocate 280K -> OS allocates 320K, provenance records (p, 320K).
        void* const p = OsPageCacheTestAllocRet(K280, retCacheUnlocked);
        const bool alloc1Ok = p != nullptr && LookupActualOsBytes(p) == K320 && OsPageCacheTestProvLookup(p) == K320;
        OsPageCacheBucketStatsOut b1{};
        OsPageCacheTestBucketStats(&b1);

        // Free 280K -> provenance removed (provLive == 0), cached under TRUE 320K size!
        OsPageCacheTestFree(p, K280);
        OsPageCacheStatsOut s1{};
        OsPageCacheTestStats(&s1);
        OsPageCacheBucketStatsOut b2{};
        OsPageCacheTestBucketStats(&b2);
        const bool free1Ok = s1.blocks == 1 && s1.held == K320 && b2.heldLarge == K320 && b2.provLive == 0;

        // Request 300K -> cache HIT returning p with 0 new OS allocs, provenance re-inserted (p, 320K)!
        const uint64_t allocsPreHit = g_os.allocs.load();
        void* const p2 = OsPageCacheTestAllocRet(K300, retCacheUnlocked);
        OsPageCacheBucketStatsOut b3{};
        OsPageCacheTestBucketStats(&b3);
        const bool reuse300Ok = p2 == p && g_os.allocs.load() == allocsPreHit &&
                                OsPageCacheTestProvLookup(p2) == K320 && b3.provLive == 1 && b3.bucketHits == 1;

        // Free 300K -> cached under 320K -> request exact 320K at empty-UE-cache direct site (0xDF1BC1) -> HIT, 0 prov needed!
        OsPageCacheTestFree(p2, K300);
        void* const p3 = OsPageCacheTestAllocRet(K320, retDirectUnlocked);
        OsPageCacheBucketStatsOut b4{};
        OsPageCacheTestBucketStats(&b4);
        const bool reuse320Ok = p3 == p && g_os.allocs.load() == allocsPreHit &&
                                OsPageCacheTestProvLookup(p3) == 0 && b4.provLive == 0;

        // Free 320K -> allocate 280K again (p reused, provLive == 1) -> trigger MemoryRelief -> free 280K during relief -> provLive == 0 & VirtualFree called!
        OsPageCacheTestFree(p3, K320);
        void* const p4 = OsPageCacheTestAllocRet(K280, retCacheLocked);
        const bool reAllocOk = p4 == p && OsPageCacheTestProvLookup(p4) == K320;
        const uint64_t freesPreRelief = g_os.frees.load();
        SetOsPageCache(1, 256, 15, true);  // MemoryRelief ON
        OsPageCacheTestFree(p4, K280);
        OsPageCacheBucketStatsOut b5{};
        OsPageCacheTestBucketStats(&b5);
        const bool reliefDrainOk = b5.provLive == 0 && g_os.frees.load() == freesPreRelief + 1 && g_os.live.empty();

        Check(alloc1Ok && b1.provLive == 1 && free1Ok && reuse300Ok && reuse320Ok && reAllocOk && reliefDrainOk,
              "oscache_bucketing provenance round-trip: 280K -> 320K cache -> 300K HIT -> 320K HIT -> MemoryRelief free drains to 0 leaks");

        // Verify ALL 4 AllocateImpl return sites round (64K, 16M] and record provenance.
        SetOsPageCache(1, 256, 15, false);
        const void* const all4[4] = {retCacheUnlocked, retCacheLocked, retDirectUnlocked, retDirectLocked};
        void* blk4[4] = {};
        bool all4Ok = true;
        for (int i = 0; i < 4; ++i) {
            blk4[i] = OsPageCacheTestAllocRet(K280, all4[i]);
            all4Ok &= (blk4[i] != nullptr && LookupActualOsBytes(blk4[i]) == K320 && OsPageCacheTestProvLookup(blk4[i]) == K320);
        }
        for (int i = 0; i < 4; ++i) OsPageCacheTestFree(blk4[i], K280);
        SetOsPageCache(0, 256, 15, false);
        OsPageCacheTestBucketStats(&b5);
        Check(all4Ok && b5.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing: all 4 AllocateImpl return sites (0xDF1B4F/0xDF1B65/0xDF1BC1/0xDF1C2F) round & track provenance cleanly");

        // Provenance shard full -> fail-closed exact allocation without rounding!
        SetOsPageCache(1, 256, 15, false);
        OsPageCacheTestSetProvCap(1);  // tiny cap = 1 entry per shard -> collisions rapidly hit shard-full!
        std::vector<void*> held;
        bool sawExactFallback = false;
        for (int i = 0; i < 200; ++i) {
            void* q = OsPageCacheTestAllocRet(K280, retCacheUnlocked);
            if (!q) { all4Ok = false; break; }
            const size_t actual = LookupActualOsBytes(q);
            const uint32_t prov = OsPageCacheTestProvLookup(q);
            if (actual == K280 && prov == 0) sawExactFallback = true;
            else if (!(actual == K320 && prov == K320)) all4Ok = false;
            held.push_back(q);
        }
        OsPageCacheTestBucketStats(&b5);
        for (void* q : held) OsPageCacheTestFree(q, K280);
        OsPageCacheTestSetProvCap(0);
        SetOsPageCache(0, 256, 15, false);
        OsPageCacheBucketStatsOut b6{};
        OsPageCacheTestBucketStats(&b6);
        Check(all4Ok && sawExactFallback && b5.provFull > 0 && b6.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing provenance shard full: fail-closed exact OS alloc (never over-advertises, 0 leaks)");
    }

    // 4. Non-AllocateImpl return addresses (63A0C20 partial-decommit, DFA3D9 OOM reserve, E0B3F0 pool-info) NEVER rounded / NEVER in provenance!
    {
        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(1, 256, 15, false);
        constexpr size_t K280 = 280ull << 10;
        constexpr size_t K320 = 320ull << 10;

        // Pre-populate cache with a 320K block so we also verify non-AllocateImpl callers NEVER pull from cache!
        void* const warm = OsPageCacheTestAllocRet(K280, retCacheUnlocked);
        OsPageCacheTestFree(warm, K280);
        OsPageCacheStatsOut sPre{};
        OsPageCacheTestStats(&sPre);

        void* const pIndirect = OsPageCacheTestAllocRet(K280, retPartialDecommit);
        void* const pOom = OsPageCacheTestAllocRet(K280, retOomReserve);
        void* const pPool = OsPageCacheTestAllocRet(K280, retPoolInfo);
        OsPageCacheStatsOut sPost{};
        OsPageCacheTestStats(&sPost);
        OsPageCacheBucketStatsOut bs{};
        OsPageCacheTestBucketStats(&bs);

        const bool excludedOk = pIndirect != nullptr && pOom != nullptr && pPool != nullptr &&
                                pIndirect != warm && pOom != warm && pPool != warm &&
                                LookupActualOsBytes(pIndirect) == K280 && LookupActualOsBytes(pOom) == K280 &&
                                LookupActualOsBytes(pPool) == K280 &&
                                OsPageCacheTestProvLookup(pIndirect) == 0 && OsPageCacheTestProvLookup(pOom) == 0 &&
                                OsPageCacheTestProvLookup(pPool) == 0 &&
                                sPost.blocks == 1 && sPost.held == K320 && bs.provLive == 0;

        // Simulate 63A0BE0 freeing pIndirect directly via OS VirtualFree (bypassing FreeHook completely)!
        TrackedFree(pIndirect);
        OsPageCacheTestFree(pOom, K280);
        OsPageCacheTestFree(pPool, K280);
        SetOsPageCache(0, 256, 15, false);
        OsPageCacheTestBucketStats(&bs);
        Check(excludedOk && bs.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing non-AllocateImpl (63A0C20/DFA3D9/E0B3F0): never rounded, never cached, never in provenance (0 leak on 63A0BE0 free)");
    }

    // 5. Protected <= 64 KiB floor test (cap 64 MiB -> 16 MiB floor; cap 256 MiB -> 32 MiB floor; MemoryRelief flushes 100%).
    {
        Check(OsPageCacheSmallReserveBytes(256ull << 20) == (32ull << 20) &&
                  OsPageCacheSmallReserveBytes(128ull << 20) == (32ull << 20) &&
                  OsPageCacheSmallReserveBytes(64ull << 20) == (16ull << 20) &&
                  OsPageCacheSmallReserveBytes(16ull << 20) == (4ull << 20) &&
                  OsPageCacheSmallReserveBytes(4ull << 20) == (1ull << 20),
              "oscache_bucketing SmallReserveBytes: min(32 MiB, cap / 4) across 4..256 MiB caps");

        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(1, 256, 15, false);
        constexpr size_t K64 = 64ull << 10;
        constexpr size_t M8 = 8ull << 20;
        constexpr size_t M16 = 16ull << 20;

        // Fill exact 32 MiB floor = 512 x 64 KiB pages
        std::vector<void*> pages64;
        pages64.reserve(512);
        for (int i = 0; i < 512; ++i) pages64.push_back(OsPageCacheTestAllocRet(K64, retCacheUnlocked));
        for (void* p : pages64) OsPageCacheTestFree(p, K64);

        // Flood cache with 8 MiB and 16 MiB blocks (16 x 8M + 12 x 16M = 320 MiB > 256 MiB cap and > 224 MiB largeCap!)
        std::vector<void*> big8, big16;
        for (int i = 0; i < 16; ++i) big8.push_back(OsPageCacheTestAllocRet(M8, retCacheUnlocked));
        for (int i = 0; i < 12; ++i) big16.push_back(OsPageCacheTestAllocRet(M16, retCacheUnlocked));
        for (void* p : big8) OsPageCacheTestFree(p, M8);
        for (void* p : big16) OsPageCacheTestFree(p, M16);

        OsPageCacheStatsOut st{};
        OsPageCacheTestStats(&st);
        OsPageCacheBucketStatsOut bs{};
        OsPageCacheTestBucketStats(&bs);
        const bool floorHeld = st.held <= (256ull << 20) && bs.heldLarge <= (224ull << 20) &&
                               bs.heldSmall == (32ull << 20) && st.evictCap > 0;

        // All 512 hot 64 KiB pages must hit cache with 0 OS allocations!
        const uint64_t allocsPre = g_os.allocs.load();
        std::vector<void*> got64;
        got64.reserve(512);
        for (int i = 0; i < 512; ++i) got64.push_back(OsPageCacheTestAllocRet(K64, retCacheUnlocked));
        const bool all512Hit = g_os.allocs.load() == allocsPre;
        for (void* p : got64) OsPageCacheTestFree(p, K64);

        // Under MemoryRelief, 64 KiB pages MUST flush identically to everything else (zero retention under pressure)!
        SetOsPageCache(1, 256, 15, true);
        OsPageCacheTestStats(&st);
        OsPageCacheTestBucketStats(&bs);
        const bool reliefFlushed = st.blocks == 0 && st.held == 0 && bs.heldSmall == 0 && bs.heldLarge == 0;
        SetOsPageCache(0, 256, 15, false);
        Check(floorHeld && all512Hit && reliefFlushed && g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing 64 KiB protected floor (256 MiB cap -> 32 MiB = 512 pages): 0 evictions under 320 MiB flood, 100% flush on MemoryRelief");
    }

    // 6. Multithreaded provenance + bucketing + floor stress test (8 threads x 10,000 ops):
    // Verifies actual OS backing >= logical requested bytes on EVERY single allocation, 0 dupes, 0 bad frees, 0 leaked provenance!
    {
        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        SetOsPageCacheAsyncRelease(1);
        SetOsPageCache(1, 32, 15, false);  // 32 MiB cap -> 8 MiB small floor, 24 MiB largeCap, 4 MiB MaxBlock
        std::mutex ownM;
        std::set<void*> inUse;
        std::atomic<uint64_t> dup{0}, underAlloc{0};
        constexpr int kThreads = 8;
        constexpr int kOps = 10000;
        std::vector<std::thread> ts;
        for (int tid = 0; tid < kThreads; ++tid) {
            ts.emplace_back([&, tid] {
                uint32_t rng = static_cast<uint32_t>(tid + 1) * 2654435761u ^ 0x5A3C96A5u;
                std::vector<std::pair<void*, size_t>> mine;
                mine.reserve(16);
                for (int i = 0; i < kOps; ++i) {
                    rng = rng * 1664525u + 1013904223u;
                    if (mine.size() < 12 && (rng >> 28) < 9) {
                        const uint32_t kind = (rng >> 24) & 7u;
                        const size_t sz = (kind < 2) ? (64ull << 10) : static_cast<size_t>(4096) * (17 + ((rng >> 8) % 240));
                        const void* ret = (kind == 7) ? retPartialDecommit
                                                      : ((kind & 1) ? retCacheUnlocked : retDirectUnlocked);
                        void* const blk = OsPageCacheTestAllocRet(sz, ret);
                        const size_t actual = LookupActualOsBytes(blk);
                        if (!blk || actual < sz) underAlloc.fetch_add(1, std::memory_order_relaxed);
                        {
                            std::lock_guard<std::mutex> l(ownM);
                            if (!inUse.insert(blk).second) dup.fetch_add(1, std::memory_order_relaxed);
                        }
                        mine.push_back({blk, sz});
                    } else if (!mine.empty()) {
                        const size_t k = (rng >> 4) % mine.size();
                        {
                            std::lock_guard<std::mutex> l(ownM);
                            inUse.erase(mine[k].first);
                        }
                        OsPageCacheTestFree(mine[k].first, mine[k].second);
                        mine[k] = mine.back();
                        mine.pop_back();
                    }
                }
                for (auto& m : mine) {
                    {
                        std::lock_guard<std::mutex> l(ownM);
                        inUse.erase(m.first);
                    }
                    OsPageCacheTestFree(m.first, m.second);
                }
            });
        }
        for (auto& t : ts) t.join();
        OsPageCacheStatsOut st{};
        OsPageCacheTestStats(&st);
        OsPageCacheBucketStatsOut bs{};
        OsPageCacheTestBucketStats(&bs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(0, 64, 5, false);
        Check(OsPageCacheTestWaitIdle(5000), "oscache_bucketing 8-thread stress: async queue drained cleanly");
        OsPageCacheBucketStatsOut bsEnd{};
        OsPageCacheTestBucketStats(&bsEnd);
        Check(dup.load() == 0 && underAlloc.load() == 0 && bs.bucketHits > 5000 &&
                  st.held <= (32ull << 20) && bs.heldLarge <= (24ull << 20) &&
                  bsEnd.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing 8-thread stress: 0 dupes, 0 under-allocs, high bucket hits, floor/cap held, 0 prov/OS leaks");
        printf(" (oscache_bucketing 8-thread stress: %llu hits (%llu bucket hits), %llu misses, provPeak %u)\n",
               static_cast<unsigned long long>(st.hits), static_cast<unsigned long long>(bs.bucketHits),
               static_cast<unsigned long long>(st.misses), bs.provPeak);
    }

    // 7. Binned2 Site 2 (0xE0C15B) PE verification & fail-closed gating check.
    {
        Check(Binned2UnlockTestSite2FailClosed(),
              "binned2 Site 2: fail-closed when OOM repair inactive or pre/mid/pat/post/target bytes mismatch");
        Binned2UnlockInfoOut bi{};
        const bool hasBi = Binned2UnlockInfo(&bi);
        static const uint8_t kS2Patched[9] = {0x48, 0x89, 0x5C, 0x24, 0x38, 0x0F, 0x1F, 0x40, 0x00};
        static const uint8_t kS2PostReload[19] = {
            0x49, 0x8B, 0x06, 0x48, 0x8D, 0x4F, 0x10, 0x48, 0x85, 0xC0,
            0x74, 0x04, 0x48, 0x89, 0x48, 0x18, 0x49, 0x8B, 0x06,
        };
        const bool peOk = hasBi && bi.oomStub != nullptr && bi.mallocSmallSite == game.base + 0xE0C15B &&
                          memcmp(game.base + 0xE0C15B, kS2Patched, sizeof kS2Patched) == 0 &&
                          RipTarget(game.base + 0xE0C17F, 1, 5) == game.base + 0xDF1AE0 &&
                          memcmp(game.base + 0xE0C1DD, kS2PostReload, sizeof kS2PostReload) == 0;
        Check(peOk,
              "binned2 Site 2 PE: OOM repair active, 0xE0C15B = mov [rsp+38h],rbx + 4B NOP, 0xE0C1DD/0xE0C1ED reload [r14]");
    }

    // 8. Off-drain race deterministic tests:
    // 8a: producer paused after outer g_on check and before shard lock across SetOsPageCache(0) -> re-checks g_on inside
    // lock, skips insertion, and releases directly outside lock (0 blocks stranded in cache).
    // 8b: empty-shard lock serialization -> Release(0) acquires even shards with countHint == 0 so an in-progress Put
    // cannot publish into an already-skipped shard.
    {
        constexpr size_t K64 = 64ull << 10;

        // 8a: paused producer across g_on off transition
        ResetTracked();
        g_pause.armOnce.store(false, std::memory_order_relaxed);
        g_pause.evPaused = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        g_pause.evResume = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &PausedProducerNowMs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(1, 256, 15, false);

        void* const blk = OsPageCacheTestAllocRet(K64, retCacheUnlocked);
        g_pause.armOnce.store(true, std::memory_order_release);
        std::thread producer([&] { OsPageCacheTestFree(blk, K64); });
        const bool pausedOk = g_pause.evPaused && WaitForSingleObject(g_pause.evPaused, 5000) == WAIT_OBJECT_0;
        // Producer passed FreeCore's outer g_on check and is now paused inside Put right before sh.lock!
        SetOsPageCache(0, 256, 15, false);
        if (g_pause.evResume) SetEvent(g_pause.evResume);
        producer.join();
        OsPageCacheStatsOut st8a{};
        OsPageCacheTestStats(&st8a);
        if (g_pause.evPaused) { CloseHandle(g_pause.evPaused); g_pause.evPaused = nullptr; }
        if (g_pause.evResume) { CloseHandle(g_pause.evResume); g_pause.evResume = nullptr; }
        Check(pausedOk && blk != nullptr && st8a.blocks == 0 && st8a.held == 0 &&
                  g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing paused producer across off transition: re-checks g_on under shard lock, frees directly, 0 stranded blocks");

        // 8b: empty-shard serialization during Release(0)
        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(1, 256, 15, false);
        OsPageCacheStatsOut stPre{};
        OsPageCacheTestStats(&stPre);
        OsPageCacheTestLockShard(K64, true);
        std::atomic<bool> offDone{false};
        std::thread offThread([&] {
            SetOsPageCache(0, 256, 15, false);
            offDone.store(true, std::memory_order_release);
        });
        for (int i = 0; i < 1000 && OsPageCacheTestIsOn(); ++i) Sleep(1);
        Sleep(25);
        const bool waitedOnEmptyShard = !OsPageCacheTestIsOn() && !offDone.load(std::memory_order_acquire);
        OsPageCacheTestLockShard(K64, false);
        offThread.join();
        OsPageCacheStatsOut st8b{};
        OsPageCacheTestStats(&st8b);
        Check(stPre.blocks == 0 && waitedOnEmptyShard && offDone.load(std::memory_order_acquire) && st8b.blocks == 0,
              "oscache_bucketing empty-shard sweep serialization: Release(0) acquires every shard lock even with countHint==0");
    }

    // 9. Live rounding slack tracking & 64 MiB cap:
    // Verifies liveSlack increments by exact (wantBytes - requestedBytes) on rounded allocs, stops rounding at 64 MiB
    // cap (serving exact size with 0 extra commit), resumes once frees drop below cap, handles size==0 free, and returns to 0.
    {
        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(1, 256, 15, false);  // MaxBlock = 16 MiB
        constexpr size_t M1 = 1ull << 20;
        constexpr size_t M9 = 9ull << 20;   // rounds to 10 MiB -> exact 1 MiB slack per allocation!
        constexpr size_t M10 = 10ull << 20; // exact bucket boundary -> 0 slack
        constexpr uint64_t kCapDefault = 512ull << 20;
        constexpr uint64_t kCap64M = 64ull << 20;

        uint64_t live0 = 1, peak0 = 1, cap0 = 0, hits0 = 1;
        OsPageCacheTestSlackStats(&live0, &peak0, &cap0, &hits0);
        bool ok = (live0 == 0 && peak0 == 0 && cap0 == kCapDefault && hits0 == 0 && OsPageCacheBucketSize(M9) == M10);
        OsPageCacheTestSetSlackCap(kCap64M);

        // Allocate 64 blocks of 9 MiB -> each rounds to 10 MiB (+1 MiB slack), reaching exact 64 MiB cap!
        std::vector<void*> rounded64;
        rounded64.reserve(64);
        for (int i = 0; i < 64; ++i) {
            void* const p = OsPageCacheTestAllocRet(M9, retCacheUnlocked);
            if (!p || LookupActualOsBytes(p) != M10 || OsPageCacheTestProvLookup(p) != M10) ok = false;
            rounded64.push_back(p);
        }
        uint64_t liveAtCap = 0, peakAtCap = 0, capHitsPre = 0;
        OsPageCacheTestSlackStats(&liveAtCap, &peakAtCap, nullptr, &capHitsPre);
        ok &= (liveAtCap == kCap64M && peakAtCap == kCap64M && capHitsPre == 0);

        // 65th 9 MiB allocation at cap: MUST stop rounding (exact 9 MiB, 0 provenance, liveSlack stays 64 MiB, capHits++).
        void* const exactAtCap = OsPageCacheTestAllocRet(M9, retCacheUnlocked);
        uint64_t liveAfterCap = 0, capHitsPost = 0;
        OsPageCacheTestSlackStats(&liveAfterCap, nullptr, nullptr, &capHitsPost);
        ok &= (exactAtCap != nullptr && LookupActualOsBytes(exactAtCap) == M9 &&
               OsPageCacheTestProvLookup(exactAtCap) == 0 && liveAfterCap == kCap64M && capHitsPost == 1);

        // Exact bucket boundary (10 MiB) at cap incurs 0 slack and succeeds cleanly without changing liveSlack.
        void* const exact10 = OsPageCacheTestAllocRet(M10, retCacheUnlocked);
        uint64_t liveAfter10 = 0;
        OsPageCacheTestSlackStats(&liveAfter10, nullptr, nullptr, nullptr);
        ok &= (exact10 != nullptr && LookupActualOsBytes(exact10) == M10 && liveAfter10 == kCap64M);

        // Free 1 rounded block with size==0 -> must still decrement exact 1 MiB slack (64 -> 63 MiB)!
        OsPageCacheTestFree(rounded64[0], 0);
        uint64_t liveAfterOneFree = 0;
        OsPageCacheTestSlackStats(&liveAfterOneFree, nullptr, nullptr, nullptr);
        ok &= (liveAfterOneFree == kCap64M - M1);

        // Allocate another 9 MiB block -> rounding resumes (63 MiB < 64 MiB), hits cached 10 MiB block, liveSlack back to 64 MiB!
        void* const resumed = OsPageCacheTestAllocRet(M9, retCacheUnlocked);
        uint64_t liveResumed = 0;
        OsPageCacheTestSlackStats(&liveResumed, nullptr, nullptr, nullptr);
        ok &= (resumed == rounded64[0] && LookupActualOsBytes(resumed) == M10 && liveResumed == kCap64M);

        // Free all blocks and verify liveSlack decrements back to exact 0 while peakSlack preserves 64 MiB!
        OsPageCacheTestFree(resumed, M9);
        for (size_t i = 1; i < rounded64.size(); ++i) OsPageCacheTestFree(rounded64[i], M9);
        OsPageCacheTestFree(exactAtCap, M9);
        OsPageCacheTestFree(exact10, M10);
        SetOsPageCache(0, 256, 15, false);
        OsPageCacheTestSetSlackCap(kCapDefault);

        uint64_t liveEnd = 1, peakEnd = 0;
        OsPageCacheTestSlackStats(&liveEnd, &peakEnd, nullptr, nullptr);
        OsPageCacheBucketStatsOut bsEnd{};
        OsPageCacheTestBucketStats(&bsEnd);
        Check(ok && liveEnd == 0 && peakEnd == kCap64M && bsEnd.provLive == 0 &&
                  g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing live rounding slack cap (64 MiB): tracks exact slack, stops rounding at cap, resumes after free, drains to 0");
    }

    // 10. Installer hardening: early publication before first EXE write, VirtualProtect check,
    // early cleanup of 0xC32000 cache + relay, and memcmp-verified rollback / hot-patch survival.
    {
        Check(OsPageCacheTestInstallHardening(),
              "oscache_bucketing immutable PCs published before EXE write, failed alloc/VirtualProtect frees cache+relay, rollback verifies memcmp");
    }

    // 11. Atomic live-slack CAS reservation + relief coordination + shard-full rollback + free-after-disable.
    {
        constexpr size_t M9 = 9ull << 20;
        constexpr size_t M10 = 10ull << 20;
        constexpr size_t M14P4K = (14ull << 20) + 4096ull;
        constexpr size_t M16 = 16ull << 20;
        constexpr uint64_t kSlack14P4K = M16 - M14P4K;  // 2,093,056 bytes
        constexpr uint64_t kCap512M = 512ull << 20;

        // 11a: Two threads racing at cap - 2 MiB (510 MiB live slack, cap = 512 MiB):
        // both request 14 MiB + 4 KiB (+2,093,056 B slack). Exactly one gets 16 MiB rounded,
        // the other falls back to exact 14 MiB + 4 KiB; liveSlack <= 512 MiB AND peakSlack <= 512 MiB.
        ResetTracked();
        OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
        SetOsPageCacheAsyncRelease(0);
        SetOsPageCache(1, 256, 15, false);
        OsPageCacheTestSetSlackCap(kCap512M);

        std::vector<void*> base510;
        base510.reserve(510);
        bool ok11a = (OsPageCacheBucketSize(M14P4K) == M16 && OsPageCacheBucketSize(M9) == M10);
        for (int i = 0; i < 510; ++i) {
            void* const p = OsPageCacheTestAllocRet(M9, retCacheUnlocked);
            if (!p || LookupActualOsBytes(p) != M10) ok11a = false;
            base510.push_back(p);
        }
        uint64_t livePre = 0, peakPre = 0, capHitsPre = 0;
        OsPageCacheTestSlackStats(&livePre, &peakPre, nullptr, &capHitsPre);
        ok11a &= (livePre == (510ull << 20) && peakPre == (510ull << 20) && capHitsPre == 0);

        // Deterministic paused race: pause Thread 1 inside TrackedAlloc(16 MiB) BEFORE ProvInsertReserved runs.
        g_allocPause.evPaused = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        g_allocPause.evResume = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        g_allocPause.matchSize.store(M16, std::memory_order_release);
        g_allocPause.armOnce.store(true, std::memory_order_release);

        void* t1Ptr = nullptr;
        std::thread t1([&] { t1Ptr = OsPageCacheTestAllocRet(M14P4K, retCacheUnlocked); });
        const bool t1Paused = g_allocPause.evPaused && WaitForSingleObject(g_allocPause.evPaused, 5000) == WAIT_OBJECT_0;
        // While t1 is mid-OS-alloc (already reserved +2,093,056 B via CAS), t2 races for the same size -> MUST get exact!
        void* const t2Ptr = OsPageCacheTestAllocRet(M14P4K, retCacheUnlocked);
        uint64_t liveMid = 0, peakMid = 0, capHitsMid = 0;
        OsPageCacheTestSlackStats(&liveMid, &peakMid, nullptr, &capHitsMid);
        const bool t2ExactOk = t1Paused && t2Ptr != nullptr && LookupActualOsBytes(t2Ptr) == M14P4K &&
                               OsPageCacheTestProvLookup(t2Ptr) == 0 &&
                               liveMid == (510ull << 20) + kSlack14P4K && peakMid <= kCap512M && capHitsMid == 1;
        if (g_allocPause.evResume) SetEvent(g_allocPause.evResume);
        t1.join();
        if (g_allocPause.evPaused) { CloseHandle(g_allocPause.evPaused); g_allocPause.evPaused = nullptr; }
        if (g_allocPause.evResume) { CloseHandle(g_allocPause.evResume); g_allocPause.evResume = nullptr; }
        g_allocPause.matchSize.store(0, std::memory_order_release);

        uint64_t livePostPause = 0, peakPostPause = 0;
        OsPageCacheTestSlackStats(&livePostPause, &peakPostPause, nullptr, nullptr);
        const bool t1RoundedOk = t1Ptr != nullptr && LookupActualOsBytes(t1Ptr) == M16 &&
                                 OsPageCacheTestProvLookup(t1Ptr) == M16 &&
                                 livePostPause == (510ull << 20) + kSlack14P4K && peakPostPause <= kCap512M;
        OsPageCacheTestFree(t1Ptr, M14P4K);
        OsPageCacheTestFree(t2Ptr, M14P4K);
        // Drain the cached 16 MiB block so simultaneous unpaused rounds also exercise fresh OS allocs & cache hits.
        SetOsPageCache(0, 256, 15, false);
        SetOsPageCache(1, 256, 15, false);

        // 16 rounds of unpaused barrier-released simultaneous 2-thread contention at 510 MiB.
        bool unpausedRaceOk = true;
        for (int round = 0; round < 16 && unpausedRaceOk; ++round) {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            void* pA = nullptr;
            void* pB = nullptr;
            std::thread ta([&] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {}
                pA = OsPageCacheTestAllocRet(M14P4K, retCacheUnlocked);
            });
            std::thread tb([&] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {}
                pB = OsPageCacheTestAllocRet(M14P4K, retDirectUnlocked);
            });
            while (ready.load(std::memory_order_acquire) < 2) SwitchToThread();
            go.store(true, std::memory_order_release);
            ta.join();
            tb.join();
            const size_t szA = LookupActualOsBytes(pA);
            const size_t szB = LookupActualOsBytes(pB);
            const uint32_t provA = OsPageCacheTestProvLookup(pA);
            const uint32_t provB = OsPageCacheTestProvLookup(pB);
            const bool aRounded = (szA == M16 && provA == M16 && szB == M14P4K && provB == 0);
            const bool bRounded = (szB == M16 && provB == M16 && szA == M14P4K && provA == 0);
            uint64_t liveR = 0, peakR = 0;
            OsPageCacheTestSlackStats(&liveR, &peakR, nullptr, nullptr);
            if (!pA || !pB || !(aRounded || bRounded) || liveR != (510ull << 20) + kSlack14P4K || peakR > kCap512M) {
                unpausedRaceOk = false;
            }
            OsPageCacheTestFree(pA, M14P4K);
            OsPageCacheTestFree(pB, M14P4K);
        }
        for (void* p : base510) OsPageCacheTestFree(p, M9);
        SetOsPageCache(0, 256, 15, false);
        uint64_t liveEnd11a = 1, peakEnd11a = 0;
        OsPageCacheTestSlackStats(&liveEnd11a, &peakEnd11a, nullptr, nullptr);
        OsPageCacheBucketStatsOut bs11a{};
        OsPageCacheTestBucketStats(&bs11a);
        Check(ok11a && t2ExactOk && t1RoundedOk && unpausedRaceOk &&
                  liveEnd11a == 0 && peakEnd11a <= kCap512M && bs11a.provLive == 0 &&
                  g_os.live.empty() && g_os.badFrees.load() == 0,
              "oscache_bucketing race at 510 MiB / 512 MiB cap: atomic CAS admits exactly 1 rounded + 1 exact, peakSlack <= cap, 0 leaks");

        // 11b: Relief (and disable) during in-flight OS allocation -> rounded block discarded, exact fallback served, liveSlack == 0.
        bool ok11b = true;
        for (int sub = 0; sub < 2; ++sub) {
            ResetTracked();
            OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
            SetOsPageCacheAsyncRelease(0);
            SetOsPageCache(1, 256, 15, false);
            g_allocPause.evPaused = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            g_allocPause.evResume = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            g_allocPause.matchSize.store(M16, std::memory_order_release);
            g_allocPause.armOnce.store(true, std::memory_order_release);

            void* got = nullptr;
            std::thread worker([&] { got = OsPageCacheTestAllocRet(M14P4K, retCacheUnlocked); });
            const bool paused = g_allocPause.evPaused && WaitForSingleObject(g_allocPause.evPaused, 5000) == WAIT_OBJECT_0;
            if (sub == 0) SetOsPageCache(1, 256, 15, true);   // MemoryRelief ON
            else SetOsPageCache(0, 256, 15, false);           // Cache disabled
            if (g_allocPause.evResume) SetEvent(g_allocPause.evResume);
            worker.join();
            if (g_allocPause.evPaused) { CloseHandle(g_allocPause.evPaused); g_allocPause.evPaused = nullptr; }
            if (g_allocPause.evResume) { CloseHandle(g_allocPause.evResume); g_allocPause.evResume = nullptr; }
            g_allocPause.matchSize.store(0, std::memory_order_release);

            uint64_t liveAfter = 1;
            OsPageCacheTestSlackStats(&liveAfter, nullptr, nullptr, nullptr);
            OsPageCacheBucketStatsOut bs{};
            OsPageCacheTestBucketStats(&bs);
            size_t liveCountMid = 0;
            {
                std::lock_guard<std::mutex> l(g_os.m);
                liveCountMid = g_os.live.size();
            }
            const bool subOk = paused && got != nullptr && LookupActualOsBytes(got) == M14P4K &&
                               OsPageCacheTestProvLookup(got) == 0 && liveAfter == 0 && bs.provLive == 0 &&
                               liveCountMid == 1;  // discarded 16 MiB block was immediately freed
            OsPageCacheTestFree(got, M14P4K);
            SetOsPageCache(0, 256, 15, false);
            uint64_t liveDone = 1;
            OsPageCacheTestSlackStats(&liveDone, nullptr, nullptr, nullptr);
            OsPageCacheTestBucketStats(&bs);
            ok11b &= (subOk && liveDone == 0 && bs.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0);
        }
        Check(ok11b,
              "oscache_bucketing relief/disable during in-flight OS alloc: rounded block freed, exact fallback served, liveSlack == 0");

        // 11c: Shard-full fallback releases reserved slack cleanly (exact liveSlack accounting + 0 after free).
        {
            ResetTracked();
            OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
            SetOsPageCacheAsyncRelease(0);
            SetOsPageCache(1, 256, 15, false);
            OsPageCacheTestSetProvCap(1);
            constexpr size_t K280 = 280ull << 10;
            constexpr size_t K320 = 320ull << 10;
            constexpr uint64_t K40 = 40ull << 10;
            std::vector<void*> held;
            held.reserve(200);
            uint64_t roundedCount = 0;
            bool ok11c = true;
            for (int i = 0; i < 200; ++i) {
                void* const q = OsPageCacheTestAllocRet(K280, retCacheUnlocked);
                if (!q) { ok11c = false; break; }
                const size_t actual = LookupActualOsBytes(q);
                const uint32_t prov = OsPageCacheTestProvLookup(q);
                if (actual == K320 && prov == K320) ++roundedCount;
                else if (!(actual == K280 && prov == 0)) ok11c = false;
                held.push_back(q);
            }
            uint64_t liveHeld = 0;
            OsPageCacheTestSlackStats(&liveHeld, nullptr, nullptr, nullptr);
            OsPageCacheBucketStatsOut bsMid{};
            OsPageCacheTestBucketStats(&bsMid);
            ok11c &= (bsMid.provFull > 0 && bsMid.provLive == roundedCount && liveHeld == roundedCount * K40);
            for (void* q : held) OsPageCacheTestFree(q, K280);
            OsPageCacheTestSetProvCap(0);
            SetOsPageCache(0, 256, 15, false);
            uint64_t liveAfter = 1;
            OsPageCacheTestSlackStats(&liveAfter, nullptr, nullptr, nullptr);
            OsPageCacheBucketStatsOut bsEnd{};
            OsPageCacheTestBucketStats(&bsEnd);
            Check(ok11c && liveAfter == 0 && bsEnd.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0,
                  "oscache_bucketing shard-full fallback: reservedSlack released cleanly on every shard-full fallback, drains to 0");
        }

        // 11d: Free-after-disable + final empty ledger (mix of exact size and size == 0 frees).
        {
            ResetTracked();
            OsPageCacheTestInit(&TrackedAlloc, &TrackedFree, &TrackedNowMs);
            SetOsPageCacheAsyncRelease(0);
            SetOsPageCache(1, 256, 15, false);
            std::vector<void*> blocks;
            blocks.reserve(16);
            bool ok11d = true;
            for (int i = 0; i < 16; ++i) {
                void* const p = OsPageCacheTestAllocRet(M9, retCacheUnlocked);
                if (!p || LookupActualOsBytes(p) != M10 || OsPageCacheTestProvLookup(p) != M10) ok11d = false;
                blocks.push_back(p);
            }
            uint64_t livePreDis = 0;
            OsPageCacheTestSlackStats(&livePreDis, nullptr, nullptr, nullptr);
            OsPageCacheBucketStatsOut bsPreDis{};
            OsPageCacheTestBucketStats(&bsPreDis);
            ok11d &= (livePreDis == (16ull << 20) && bsPreDis.provLive == 16);

            SetOsPageCache(0, 256, 15, false);  // disable cache while rounded blocks are still live
            for (size_t i = 0; i < blocks.size(); ++i) {
                OsPageCacheTestFree(blocks[i], (i & 1) ? 0 : M9);
            }
            uint64_t livePostDis = 1;
            OsPageCacheTestSlackStats(&livePostDis, nullptr, nullptr, nullptr);
            OsPageCacheBucketStatsOut bsPostDis{};
            OsPageCacheTestBucketStats(&bsPostDis);
            Check(ok11d && livePostDis == 0 && bsPostDis.provLive == 0 && g_os.live.empty() && g_os.badFrees.load() == 0,
                  "oscache_bucketing free-after-disable: provLive == 0, liveSlack == 0, OS ledger empty");
        }
    }

    ResetTracked();
}

}  // namespace oscache_bucketing
