// Self-tests for NavLayersFast, PairingSyncFast, TickQueuePrefetch, and OsPageCache capacity/oversized async.
// Included by tests/selftest.cpp.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace nav_pair_tick_oscache {

struct TestIntArray {
    int32_t* data;
    int32_t size;
    int32_t cap;
};

struct TestLayerRegion {
    TestIntArray layers;
    TestIntArray neis;
    uint16_t id;
    uint16_t pad22;
    uint32_t ymin;
    uint32_t ymax;
    uint8_t flags;
    uint8_t pad2D[3];
};

static_assert(sizeof(TestLayerRegion) == 0x30, "TestLayerRegion size");

// Exact reference implementation of stock Recast Phase 3 (exe+0x4181873..0x4181A97) + Phase 4 (exe+0x4181A97..0x4181B39).
static uint16_t StockPhase3And4(std::vector<TestLayerRegion>& regs, std::vector<std::vector<int32_t>>& layerVecs,
                                int32_t walkableHeight)
{
    const size_t n = regs.size();
    const uint32_t h = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<uint16_t>(walkableHeight) << 2));

    for (size_t i = 0; i < n; ++i) {
        if (!(regs[i].flags & 4u)) continue;
        const uint16_t newId = regs[i].id;
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            if (!(regs[j].flags & 4u)) continue;
            if (regs[i].ymin > regs[j].ymax + h) continue;
            if (regs[i].ymax + h < regs[j].ymin) continue;
            const uint32_t maxY = regs[i].ymax > regs[j].ymax ? regs[i].ymax : regs[j].ymax;
            const uint32_t minY = regs[i].ymin < regs[j].ymin ? regs[i].ymin : regs[j].ymin;
            if (static_cast<int32_t>(maxY - minY) >= 255) continue;

            const uint16_t oldId = regs[j].id;
            bool conflict = false;
            for (size_t k = 0; k < n; ++k) {
                if (regs[k].id != oldId) continue;
                for (int32_t v : layerVecs[i]) {
                    if (v == static_cast<int32_t>(k)) {
                        conflict = true;
                        break;
                    }
                }
                if (conflict) break;
            }
            if (conflict) continue;
            if (oldId == 0xFFFFu) break;

            for (size_t k = 0; k < n; ++k) {
                if (regs[k].id != oldId) continue;
                regs[k].flags &= static_cast<uint8_t>(~4u);
                regs[k].id = newId;
                for (int32_t v : layerVecs[k]) {
                    bool found = false;
                    for (int32_t e : layerVecs[i]) {
                        if (e == v) { found = true; break; }
                    }
                    if (!found) layerVecs[i].push_back(v);
                }
                if (regs[k].ymin < regs[i].ymin) regs[i].ymin = regs[k].ymin;
                if (regs[k].ymax > regs[i].ymax) regs[i].ymax = regs[k].ymax;
            }
            j = static_cast<size_t>(-1);
        }
    }

    // Phase 4 Pass 1
    for (size_t k = 0; k < n; ++k) {
        if (regs[k].flags & 8u) {
            regs[k].flags |= 1u;
        } else {
            regs[k].flags &= static_cast<uint8_t>(~1u);
            regs[k].id = 0xFFFFu;
        }
    }
    // Phase 4 Pass 2
    uint16_t nextId = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!(regs[i].flags & 1u)) continue;
        const uint16_t oldId = regs[i].id;
        for (size_t k = i; k < n; ++k) {
            if (regs[k].id == oldId) {
                regs[k].id = nextId;
                regs[k].flags &= static_cast<uint8_t>(~1u);
            }
        }
        ++nextId;
    }
    return nextId;
}

static uint64_t NextRng(uint64_t& s)
{
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

static bool RunNavDiffCase(const std::vector<TestLayerRegion>& initRegs,
                           const std::vector<std::vector<int32_t>>& initLayers,
                           int32_t walkableHeight)
{
    std::vector<TestLayerRegion> stockRegs = initRegs;
    std::vector<std::vector<int32_t>> stockLayers = initLayers;
    const uint16_t stockN = StockPhase3And4(stockRegs, stockLayers, walkableHeight);

    std::vector<TestLayerRegion> fastRegs = initRegs;
    std::vector<std::vector<int32_t>> fastLayers = initLayers;
    for (size_t k = 0; k < fastRegs.size(); ++k) {
        fastRegs[k].layers.data = fastLayers[k].empty() ? nullptr : fastLayers[k].data();
        fastRegs[k].layers.size = static_cast<int32_t>(fastLayers[k].size());
        fastRegs[k].layers.cap = static_cast<int32_t>(fastLayers[k].capacity());
    }
    const uint16_t fastN = NavLayersFastRunDirect(fastRegs.data(), static_cast<intptr_t>(fastRegs.size()), walkableHeight);

    if (fastN != stockN) return false;
    for (size_t k = 0; k < fastRegs.size(); ++k) {
        if (fastRegs[k].id != stockRegs[k].id ||
            fastRegs[k].ymin != stockRegs[k].ymin ||
            fastRegs[k].ymax != stockRegs[k].ymax ||
            fastRegs[k].flags != stockRegs[k].flags) {
            return false;
        }
        // Verify Phase 3 left regs[k].layers pointers/sizes untouched for stock epilogue cleanup.
        if (fastRegs[k].layers.size != static_cast<int32_t>(initLayers[k].size())) return false;
    }
    return true;
}

static void TestNavLayersFast(const GameModule& game)
{
    printf("\nNavLayersFast\n");
    uint64_t rng = 0xC0FFEE123456789BULL;
    bool allDiffOk = true;

    // 1. 350 randomized datasets covering small/medium/large nregs, chains, non-base group members, !hasSpans, 0xFFFF.
    const int sizes[] = {1, 2, 5, 16, 48, 120, 300};
    for (int trial = 0; trial < 350 && allDiffOk; ++trial) {
        const size_t n = static_cast<size_t>(sizes[trial % 7]);
        std::vector<TestLayerRegion> regs(n);
        std::vector<std::vector<int32_t>> layers(n);
        const uint16_t maxGroups = static_cast<uint16_t>((std::max)(size_t(1), n / 3));
        for (size_t k = 0; k < n; ++k) {
            memset(&regs[k], 0, sizeof regs[k]);
            const uint64_t r = NextRng(rng);
            const bool isBase = (r & 3) == 0;
            const bool hasSpans = ((r >> 2) & 7) != 0;
            const bool isNotConn = ((r >> 5) & 31) == 0;
            regs[k].id = isNotConn ? 0xFFFFu : static_cast<uint16_t>((r >> 10) % maxGroups);
            const uint32_t baseY = static_cast<uint32_t>((r >> 20) % 400);
            const uint32_t span = static_cast<uint32_t>((r >> 30) % 140);
            regs[k].ymin = baseY;
            regs[k].ymax = baseY + span;
            regs[k].flags = static_cast<uint8_t>((isBase ? 4u : 0u) | (hasSpans ? 8u : 0u) | ((r >> 40) & 2u));
            const size_t lcnt = static_cast<size_t>((r >> 42) % 5);
            for (size_t m = 0; m < lcnt; ++m) {
                layers[k].push_back(static_cast<int32_t>(NextRng(rng) % (n + 2)));  // include OOB sentinel values
            }
        }
        const int32_t wh = (trial % 11 == 0) ? 0x4003 : static_cast<int32_t>(trial % 25);
        if (!RunNavDiffCase(regs, layers, wh)) {
            printf(" [navlayers] mismatch at trial=%d n=%zu wh=%d\n", trial, n, wh);
            allDiffOk = false;
        }
    }
    Check(allDiffOk, "navlayers: 350 randomized datasets match stock Phase 3 + Phase 4 bit-for-bit");

    // 2. Adversarial cases: height boundary 254/255/256, multi-hop merge chain with non-base L_0 members,
    // duplicate base IDs (oldId == newId), and 0xFFFF break vs conflict continue.
    {
        bool advOk = true;
        // 2a: Exact height boundary 254 (merges) vs 255 (does not merge)
        {
            std::vector<TestLayerRegion> regs(3);
            std::vector<std::vector<int32_t>> layers(3);
            memset(regs.data(), 0, sizeof(TestLayerRegion) * 3);
            regs[0].id = 0; regs[0].ymin = 100; regs[0].ymax = 200; regs[0].flags = 4 | 8;
            regs[1].id = 1; regs[1].ymin = 150; regs[1].ymax = 354; regs[1].flags = 4 | 8;  // 354 - 100 = 254 -> merge
            regs[2].id = 2; regs[2].ymin = 150; regs[2].ymax = 355; regs[2].flags = 4 | 8;  // 355 - 100 = 255 -> no merge
            advOk &= RunNavDiffCase(regs, layers, 4);
        }
        // 2b: Multi-hop merge chain + non-base member holding extra L_0 layer + duplicate base IDs
        {
            std::vector<TestLayerRegion> regs(6);
            std::vector<std::vector<int32_t>> layers(6);
            memset(regs.data(), 0, sizeof(TestLayerRegion) * 6);
            regs[0].id = 10; regs[0].ymin = 10; regs[0].ymax = 20; regs[0].flags = 4 | 8; layers[0] = {4};
            regs[1].id = 10; regs[1].ymin = 12; regs[1].ymax = 22; regs[1].flags = 8;     layers[1] = {5};  // non-base sharing id=10
            regs[2].id = 20; regs[2].ymin = 15; regs[2].ymax = 25; regs[2].flags = 4 | 8; layers[2] = {};
            regs[3].id = 30; regs[3].ymin = 15; regs[3].ymax = 25; regs[3].flags = 4 | 8; layers[3] = {};
            regs[4].id = 40; regs[4].ymin = 15; regs[4].ymax = 25; regs[4].flags = 4 | 8; layers[4] = {};
            regs[5].id = 50; regs[5].ymin = 15; regs[5].ymax = 25; regs[5].flags = 4 | 8; layers[5] = {};
            advOk &= RunNavDiffCase(regs, layers, 2);
            // Duplicate base IDs (oldId == newId)
            regs[1].flags = 4 | 8;
            advOk &= RunNavDiffCase(regs, layers, 2);
        }
        // 2c: 0xFFFF region both with conflict (continues) and without conflict (breaks j loop) + Phase 4 0xFFFF compaction
        {
            std::vector<TestLayerRegion> regs(5);
            std::vector<std::vector<int32_t>> layers(5);
            memset(regs.data(), 0, sizeof(TestLayerRegion) * 5);
            regs[0].id = 1;      regs[0].ymin = 10; regs[0].ymax = 20; regs[0].flags = 4 | 8; layers[0] = {1};
            regs[1].id = 0xFFFF; regs[1].ymin = 10; regs[1].ymax = 20; regs[1].flags = 4 | 8;  // conflict with layers[0] -> continue
            regs[2].id = 2;      regs[2].ymin = 10; regs[2].ymax = 20; regs[2].flags = 4 | 8;
            regs[3].id = 0xFFFF; regs[3].ymin = 10; regs[3].ymax = 20; regs[3].flags = 4 | 8;  // also 0xFFFF
            regs[4].id = 3;      regs[4].ymin = 10; regs[4].ymax = 20; regs[4].flags = 0;      // !hasSpans -> Phase 4 id=0xFFFF
            advOk &= RunNavDiffCase(regs, layers, 4);
            // Remove conflict on 0xFFFF so stock hits break at 0x4181981
            layers[0].clear();
            advOk &= RunNavDiffCase(regs, layers, 4);
        }
        // 2d: Phase 4 ID-aliasing quirk (id=5 remapped to 0, then later id=0 remapped to 1 re-remaps tail k >= i)
        {
            std::vector<TestLayerRegion> regs(5);
            std::vector<std::vector<int32_t>> layers(5);
            memset(regs.data(), 0, sizeof(TestLayerRegion) * 5);
            regs[0].id = 5; regs[0].ymin = 0;   regs[0].ymax = 10;  regs[0].flags = 8;
            regs[1].id = 0; regs[1].ymin = 500; regs[1].ymax = 510; regs[1].flags = 8;
            regs[2].id = 5; regs[2].ymin = 900; regs[2].ymax = 910; regs[2].flags = 8;
            regs[3].id = 1; regs[3].ymin = 0;   regs[3].ymax = 10;  regs[3].flags = 8;
            regs[4].id = 0; regs[4].ymin = 500; regs[4].ymax = 510; regs[4].flags = 8;
            advOk &= RunNavDiffCase(regs, layers, 2);
        }
        Check(advOk, "navlayers: adversarial boundary/chain/duplicate-id/0xFFFF/Phase4-aliasing cases match stock bit-for-bit");
    }

    // 3. Binary discovery & install on shipping PE 19115871
    Check(!InstallNavLayersFast(false), "navlayers: refuses to install after game code started");
    Check(InstallNavLayersFast(true), "navlayers: InstallNavLayersFast succeeds on mapped PE 19115871");
    uint8_t* site = nullptr;
    uint8_t* stub = nullptr;
    Check(NavLayersFastInfo(&site, &stub) && site == game.base + 0x4181873 && stub != nullptr,
          "navlayers: patched Phase 3 entry at exact exe+0x4181873 with near stub");
    if (site && stub) {
        Check(site[0x10] == 0xE8 && RipTarget(site + 0x10, 1, 5) == stub &&
              site[0x1F] == 0xE9 && RipTarget(site + 0x1F, 1, 5) == game.base + 0x4181B4E &&
              stub[0] == 0xFF && stub[1] == 0x25 &&
              game.base[0x4181B44] == 0x48,  // nregs==0 landing at 0x4181B44 untouched
              "navlayers: call -> near stub, jmp -> Phase 5 (exe+0x4181B4E), and nregs==0 landing untouched");
    }
}

static void TestPairingSyncFast(const GameModule& game)
{
    printf("\nPairingSyncFast\n");

    // 1. Name filter & vtable ABI tests
    Check(PairingSyncFastTestCreate(L"ShaderCompileSem_1234", 10) == nullptr &&
          PairingSyncFastTestCreate(nullptr, 10) == nullptr &&
          PairingSyncFastTestCreate(L"ReplicationSem_1234", 0) == nullptr,
          "pairsync: rejects non-Altar names, null name, and zero maxLocks");

    using LockFn = void (*)(void*);
    using TryLockFn = bool (*)(void*, uint64_t);
    using UnlockFn = void (*)(void*);
    using DtorFn = void* (*)(void*, uint32_t);

    void* sem = PairingSyncFastTestCreate(L"ReplicationSem_9999", 35000);
    Check(sem != nullptr, "pairsync: creates FastUserSemaphore for ReplicationSem_<pid>");
    if (sem) {
        void* const* vt = *reinterpret_cast<void* const* const*>(sem);
        auto lock = reinterpret_cast<LockFn>(vt[0]);
        auto tryLock = reinterpret_cast<TryLockFn>(vt[1]);
        auto unlock = reinterpret_cast<UnlockFn>(vt[2]);
        auto dtor = reinterpret_cast<DtorFn>(vt[3]);

        // Verify FWindowsSemaphore layout prefix: Name at +0x08, Handle at +0x108 == nullptr
        const wchar_t* nameField = reinterpret_cast<const wchar_t*>(static_cast<const uint8_t*>(sem) + 0x08);
        HANDLE handleField = *reinterpret_cast<const HANDLE*>(static_cast<const uint8_t*>(sem) + 0x108);
        Check(wcscmp(nameField, L"ReplicationSem_9999") == 0 && handleField == nullptr,
              "pairsync: FSemaphore Name (+0x08) and null HANDLE (+0x108) match UE layout");

        // Startup drain loop (35,000x Lock, matching exe+0x458E5F0)
        for (int i = 0; i < 35000; ++i) lock(sem);
        Check(!tryLock(sem, 0), "pairsync: 35,000 startup Locks drain count cleanly to 0");

        // Timed TryLock timeout + concurrent Unlock wakeup
        Check(!tryLock(sem, 15'000'000ULL), "pairsync: timed TryLock(15ms) returns false on timeout without corrupting waiters");
        std::atomic<bool> wakeGot{false};
        std::thread waiter([&] { wakeGot.store(tryLock(sem, 2'000'000'000ULL), std::memory_order_release); });
        Sleep(20);
        unlock(sem);
        waiter.join();
        Check(wakeGot.load(std::memory_order_acquire) && !tryLock(sem, 0),
              "pairsync: blocked TryLock woken by Unlock acquires exact single token");

        // MaxLocks cap (creating a small maxLocks=3 sem)
        void* capSem = PairingSyncFastTestCreate(L"GameSyncSem_9999", 3);
        Check(capSem != nullptr, "pairsync: creates GameSyncSem_<pid> (maxLocks=3)");
        if (capSem) {
            for (int i = 0; i < 3; ++i) lock(capSem);
            for (int i = 0; i < 10; ++i) unlock(capSem);  // capped at 3
            int got = 0;
            while (tryLock(capSem, 0)) ++got;
            Check(got == 3, "pairsync: Unlock respects maxLocks cap identically to ReleaseSemaphore");
            dtor(capSem, 1);
        }

        // 4 producers + 4 consumers multithreaded stress (hardening: total tokens <= maxLocks=35,000
        // so ReleaseSemaphore cap can never drop a permit under producer-heavy scheduling, plus 5 s deadline).
        constexpr int kProd = 4, kCons = 4, kPerThread = 8000;  // 32,000 <= 35,000 maxLocks
        std::atomic<int> consumed{0};
        std::atomic<bool> timedOut{false};
        const ULONGLONG deadlineMs = GetTickCount64() + 5000ULL;
        std::vector<std::thread> threads;
        for (int c = 0; c < kCons; ++c) {
            threads.emplace_back([&] {
                for (int i = 0; i < kPerThread; ++i) {
                    if ((i & 7) == 0) {
                        while (!tryLock(sem, 50'000'000ULL)) {
                            if (GetTickCount64() >= deadlineMs) {
                                timedOut.store(true, std::memory_order_relaxed);
                                return;
                            }
                        }
                    } else {
                        while (!tryLock(sem, 200'000'000ULL)) {
                            if (GetTickCount64() >= deadlineMs) {
                                timedOut.store(true, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                    consumed.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (int p = 0; p < kProd; ++p) {
            threads.emplace_back([&] {
                for (int i = 0; i < kPerThread; ++i) unlock(sem);
            });
        }
        for (auto& t : threads) t.join();
        Check(!timedOut.load() && consumed.load() == kProd * kPerThread && !tryLock(sem, 0),
              "pairsync: 4x4 multithreaded stress (32,000 <= 35,000 maxLocks) completes within deadline with 0 lost wakeups");

        dtor(sem, 1);
    }

    // 2. Binary install on shipping PE 19115871
    Check(!InstallPairingSyncFast(false), "pairsync: refuses to install after game code started");
    Check(InstallPairingSyncFast(true), "pairsync: InstallPairingSyncFast succeeds on mapped PE 19115871");
    uint8_t* sites[4] = {};
    Check(PairingSyncFastTestInfo(sites) &&
          sites[0] == game.base + 0xF5D7C0 &&
          sites[1] == game.base + 0x4592810 &&
          sites[2] == game.base + 0x458F1C0 &&
          sites[3] == game.base + 0x4597340,
          "pairsync: exact sites (NewSem=0xF5D7C0, GetChan=0x4592810, AllocCmd=0x458F1C0, SetChan=0x4597340)");
    if (sites[0] && sites[1] && sites[2] && sites[3]) {
        const uint8_t* gc = sites[1] + 0x1F;
        const uint8_t* ac = sites[2] + 0x1E;
        const uint8_t* sc = sites[3] + 0x28;
        Check(sites[0][0] == 0xE9 &&
              gc[0] == 0x31 && gc[1] == 0xC9 && gc[2] == 0xEB && gc[3] == 0x4B &&
              ac[0] == 0x48 && ac[1] == 0xC7 && ac[9] == 0xEB && ac[10] == 0x49 &&
              sc[0] == 0x31 && sc[1] == 0xC9 && sc[2] == 0xEB && sc[3] == 0x4B,
              "pairsync: detour and all 3 dead-GetThreadName short-jump patches verified");
    }
}

static void TestTickQueuePrefetch(const GameModule& game)
{
    printf("\nTickQueuePrefetch\n");

    // 1. Read-only synthetic test with both inline (<=128 bits) and heap SecondaryData (>128 bits) TBitArray
    struct FakeInternal { uint8_t pad[32]; };
    struct FakeTickFn {
        uint8_t pad[0x20];
        FakeInternal* internalData;
    };
    struct FakeSetElem {
        FakeTickFn* fn;
        int32_t hashNext;
        int32_t hashIdx;
    };
    struct FakeTickLevel {
        uint8_t pad00[0x08];
        FakeSetElem* data;       // +0x08
        int32_t arrayNum;        // +0x10
        int32_t arrayMax;        // +0x14
        uint32_t inlineBits[4];  // +0x18
        uint32_t* secondaryBits; // +0x28
        int32_t numBits;         // +0x30
        int32_t maxBits;         // +0x34
    };
    static_assert(offsetof(FakeTickLevel, data) == 0x08 && offsetof(FakeTickLevel, arrayNum) == 0x10 &&
                  offsetof(FakeTickLevel, inlineBits) == 0x18 && offsetof(FakeTickLevel, secondaryBits) == 0x28 &&
                  offsetof(FakeTickLevel, numBits) == 0x30);

    std::vector<FakeInternal> internals(256);
    std::vector<FakeTickFn> fns(256);
    std::vector<FakeSetElem> elems(256);
    for (size_t i = 0; i < 256; ++i) {
        fns[i].internalData = (i % 13 == 0) ? nullptr : &internals[i];
        elems[i] = { (i % 17 == 0) ? nullptr : &fns[i], -1, 0 };
    }
    // Inline bitset (96 bits)
    FakeTickLevel lvInline{};
    lvInline.data = elems.data();
    lvInline.arrayNum = 96;
    lvInline.arrayMax = 96;
    lvInline.inlineBits[0] = 0xAAAAAAAAu;
    lvInline.inlineBits[1] = 0x55555555u;
    lvInline.inlineBits[2] = 0xFFFFFFFFu;
    lvInline.secondaryBits = nullptr;
    lvInline.numBits = 96;
    lvInline.maxBits = 128;
    const FakeTickLevel snapInline = lvInline;
    TickQueuePrefetchRunDirect(&lvInline);
    Check(memcmp(&lvInline, &snapInline, sizeof lvInline) == 0,
          "tickpf: inline TBitArray prefetch runs cleanly and is 100% read-only");

    // Heap SecondaryData bitset (250 bits)
    uint32_t heapBits[8] = {0xFFFFFFFFu, 0x0F0F0F0Fu, 0xF0F0F0F0u, 0xFFFFFFFFu, 0, 0x12345678u, 0xFFFFFFFFu, 0xFFFFFFFFu};
    FakeTickLevel lvHeap{};
    lvHeap.data = elems.data();
    lvHeap.arrayNum = 250;
    lvHeap.arrayMax = 256;
    lvHeap.secondaryBits = heapBits;
    lvHeap.numBits = 250;
    lvHeap.maxBits = 256;
    const FakeTickLevel snapHeap = lvHeap;
    TickQueuePrefetchRunDirect(&lvHeap);
    Check(memcmp(&lvHeap, &snapHeap, sizeof lvHeap) == 0,
          "tickpf: heap SecondaryData TBitArray prefetch runs cleanly (handles sparse holes & null entries)");

    // 2. Binary install on shipping PE 19115871
    Check(!InstallTickQueuePrefetch(false), "tickpf: refuses to install after game code started");
    Check(InstallTickQueuePrefetch(true), "tickpf: InstallTickQueuePrefetch succeeds on mapped PE 19115871");
    uint8_t* callSite = nullptr;
    uint8_t* orig = nullptr;
    Check(TickQueuePrefetchInfo(&callSite, &orig) &&
          callSite == game.base + 0x37CCDA8 &&
          orig == game.base + 0x37C7610 &&
          callSite[0] == 0xE8 && RipTarget(callSite, 1, 5) != orig,
          "tickpf: StartFrame call site exe+0x37CCDA8 -> QueueAllTicks exe+0x37C7610 redirected cleanly");
}

static void TestOsPageCacheCapacity()
{
    printf("\nOsPageCache: no-slot capacity & oversized async\n");
    OsPageCacheTestInit(&osc::FakeAlloc, &osc::FakeFree, &osc::FakeNow);
    constexpr SIZE_T k64 = 64u << 10;
    constexpr SIZE_T k208M = 208u << 20;
    constexpr SIZE_T k16M = 16u << 20;

    // 1. Verify kShardNodes = 4096 holds 2,048 x 64 KB blocks (= 128 MB, cap/2 at 256 MB cap) with ZERO no-slot evictions.
    SetOsPageCacheAsyncRelease(0);
    SetOsPageCache(1, 256, 60, false);
    OsPageCacheStatsOut s0{};
    OsPageCacheTestStats(&s0);
    std::vector<void*> blk64;
    blk64.reserve(2048);
    for (int i = 0; i < 2048; ++i) blk64.push_back(OsPageCacheTestAlloc(k64, true));
    for (void* p : blk64) OsPageCacheTestFree(p, k64);
    OsPageCacheStatsOut s1{};
    OsPageCacheTestStats(&s1);
    Check(s1.blocks == 2048 && s1.held == 2048ull * k64 &&
          (s1.evictCap - s0.evictCap) == 0 && (s1.evictSize - s0.evictSize) == 0,
          "oscache: 2,048 x 64 KB blocks cached in kShard64K with 0 no-slot evictions");
    // Drain the 2,048 fake blocks back out cleanly
    SetOsPageCache(0, 64, 5, false);

    // 2. Verify a single 208 MB oversized release (e.g. LumenGrow) when async queue is empty queues asynchronously,
    // and a second block while it is held still hits fullBytes (bounded memory).
    SetOsPageCacheAsyncRelease(1);
    SetOsPageCache(1, 256, 60, false);
    OsPageCacheTestHold(true);
    OsPageCacheAsyncStatsOut a0{};
    OsPageCacheTestAsyncStats(&a0);
    void* big1 = OsPageCacheTestAlloc(4096, false);
    void* big2 = OsPageCacheTestAlloc(4096, false);
    OsPageCacheTestRelease(big1, k208M);
    OsPageCacheAsyncStatsOut a1{};
    OsPageCacheTestAsyncStats(&a1);
    OsPageCacheTestRelease(big2, k16M);
    OsPageCacheAsyncStatsOut a2{};
    OsPageCacheTestAsyncStats(&a2);
    Check(a1.queuedNow == 1 && (a1.fullBytes - a0.fullBytes) == 0 &&
          a2.queuedNow == 1 && (a2.fullBytes - a1.fullBytes) == 1,
          "oscache: single 208 MB oversized release queues async when empty, subsequent block stays bounded");
    OsPageCacheTestHold(false);
    Check(OsPageCacheTestWaitIdle(3000), "oscache: oversized async release drained cleanly");
    SetOsPageCacheAsyncRelease(0);
    SetOsPageCache(0, 64, 5, false);
}

static void Run(const GameModule& game)
{
    TestNavLayersFast(game);
    TestPairingSyncFast(game);
    TestTickQueuePrefetch(game);
    TestOsPageCacheCapacity();
}

}  // namespace nav_pair_tick_oscache
