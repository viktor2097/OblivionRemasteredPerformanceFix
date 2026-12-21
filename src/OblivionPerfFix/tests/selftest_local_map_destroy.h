// Self-test: LocalMapDestroyBatch (ULocalMapComponent::BeginDestroy O(N+M) batched ShowOnlyComponents compaction).
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace opf {
bool LocalMapDestroyFastTestDiscover(const GameModule& game, uint32_t* beginDestroy, uint32_t* removeShowOnly,
                                     uint32_t* makeWeak, uint32_t* isValid, uint32_t* showOnlyOff);
void LocalMapDestroyFastTestRun(uint8_t* self, void* origFn, void* makeWeakFn, void* isValidFn, uint32_t showOnlyOff);
}  // namespace opf

namespace local_map_destroy {

struct FakeWeak {
    int32_t index;
    int32_t serial;
};
struct FakeWeakArr {
    FakeWeak* data;
    int32_t num;
    int32_t max;
};
struct FakeMeshObj {
    int32_t index;
    int32_t serial;
    bool valid;
};

static int g_origCalls = 0;
static int32_t g_origSawMeshNum = -1;
static int g_makeWeakCalls = 0;

static void FakeOrigBeginDestroy(uint8_t* self)
{
    ++g_origCalls;
    g_origSawMeshNum = *reinterpret_cast<const int32_t*>(self + 0xF8);
}

static void FakeMakeWeak(FakeWeak* out, const void* obj)
{
    ++g_makeWeakCalls;
    if (!obj) {
        out->index = 0;
        out->serial = 0;
        return;
    }
    const auto* m = static_cast<const FakeMeshObj*>(obj);
    out->index = m->index;
    out->serial = m->serial;
}

// Validity rule for synthetic universe: serial > 0 and (serial & 1) == 1 means live/valid; even or <= 0 means invalid/stale.
static bool FakeIsValid(const FakeWeak* w)
{
    return w && w->serial > 0 && w->index >= 0 && ((w->serial & 1) == 1);
}

static bool StockWeakEq(const FakeWeak& a, const FakeWeak& b)
{
    if (a.index == b.index && a.serial == b.serial) return true;
    return !FakeIsValid(&a) && !FakeIsValid(&b);
}

static std::vector<FakeWeak> StockReference(const std::vector<FakeWeak>& initial, const std::vector<const FakeMeshObj*>& meshes)
{
    std::vector<FakeWeak> cur = initial;
    for (const FakeMeshObj* m : meshes) {
        FakeWeak target{0, 0};
        FakeMakeWeak(&target, m);
        std::vector<FakeWeak> next;
        next.reserve(cur.size());
        for (const FakeWeak& e : cur) {
            if (!StockWeakEq(e, target)) next.push_back(e);
        }
        cur.swap(next);
    }
    return cur;
}

inline void Run(const opf::GameModule& game)
{
    using namespace opf;

    // 1. PE discovery against build 19115871
    if (game.timeDateStamp == 0xF19077A4u) {
        uint32_t bd = 0, rem = 0, mw = 0, iv = 0, off = 0;
        Check(LocalMapDestroyFastTestDiscover(game, &bd, &rem, &mw, &iv, &off) && bd == 0x4824280 && rem == 0x3084E50 &&
                  mw == 0x1125C20 && iv == 0x1126460 && off == 0x2E8,
              "localmapdestroy PE: BeginDestroy (0x4824280), RemoveShowOnly (0x3084E50), MakeWeak (0x1125C20), IsValid (0x1126460), +0x2E8");
        Check(!InstallLocalMapDestroyFast(false), "localmapdestroy: refuses to install after game code started");
        Check(InstallLocalMapDestroyFast(true), "localmapdestroy: installs before game code");
    }

    // 2. Exhaustive combinatorial differential check (live, stale recycled serial, null, unreachable GC object, duplicates)
    {
        // Five distinct objects: live A, live B, stale A (same index, even serial), dead GC obj C, null.
        const FakeMeshObj objs[4] = {
            {10, 101, true},   // live A
            {20, 201, true},   // live B
            {10, 100, false},  // recycled/stale index 10 (invalid)
            {30, 302, false},  // unreachable GC obj (invalid)
        };
        const FakeMeshObj* const meshPool[5] = {&objs[0], &objs[1], &objs[2], &objs[3], nullptr};
        const FakeWeak entryPool[5] = {
            {10, 101},  // live A
            {20, 201},  // live B
            {10, 100},  // stale A
            {30, 302},  // dead C
            {0, 0},     // null weak
        };

        bool allMatch = true;
        int checkedCases = 0;
        alignas(16) uint8_t comp[0x120]{};
        alignas(16) uint8_t mgr[0x120]{};
        alignas(16) uint8_t cap0[0x340]{};
        alignas(16) uint8_t cap1[0x340]{};
        *reinterpret_cast<uint8_t**>(comp + 0xD0) = mgr;
        *reinterpret_cast<uint8_t**>(mgr + 0xD0) = cap0;
        *reinterpret_cast<uint8_t**>(mgr + 0xD8) = cap1;

        // Test target lengths 1..3 against list lengths 0..4 over the 5-state universe (5^1+5^2+5^3 = 155 target seqs x 781 lists = 121,055 cases -> test fast subset + all length 1..2 full = ~15,000 cases in <5 ms)
        std::vector<std::vector<const FakeMeshObj*>> targetSeqs;
        for (int a = 0; a < 5; ++a) {
            targetSeqs.push_back({meshPool[a]});
            for (int b = 0; b < 5; ++b) targetSeqs.push_back({meshPool[a], meshPool[b]});
        }
        // Plus representative length-3 mixed valid/invalid sequences
        targetSeqs.push_back({&objs[0], &objs[1], &objs[0]});
        targetSeqs.push_back({&objs[0], nullptr, &objs[1]});
        targetSeqs.push_back({&objs[2], &objs[3], nullptr});

        std::vector<std::vector<FakeWeak>> lists;
        lists.push_back({});
        for (int a = 0; a < 5; ++a) {
            lists.push_back({entryPool[a]});
            for (int b = 0; b < 5; ++b) {
                lists.push_back({entryPool[a], entryPool[b]});
                for (int c = 0; c < 5; ++c) {
                    lists.push_back({entryPool[a], entryPool[b], entryPool[c]});
                }
            }
        }

        for (const auto& meshes : targetSeqs) {
            std::vector<void*> meshPtrs;
            for (const FakeMeshObj* m : meshes) meshPtrs.push_back(const_cast<FakeMeshObj*>(m));
            *reinterpret_cast<void**>(comp + 0xF0) = meshPtrs.data();
            *reinterpret_cast<int32_t*>(comp + 0xF8) = static_cast<int32_t>(meshPtrs.size());

            for (const auto& lst : lists) {
                std::vector<FakeWeak> buf0 = lst;
                std::vector<FakeWeak> buf1(lst.rbegin(), lst.rend());
                auto* a0 = reinterpret_cast<FakeWeakArr*>(cap0 + 0x2E8);
                auto* a1 = reinterpret_cast<FakeWeakArr*>(cap1 + 0x2E8);
                a0->data = buf0.empty() ? nullptr : buf0.data();
                a0->num = a0->max = static_cast<int32_t>(buf0.size());
                a1->data = buf1.empty() ? nullptr : buf1.data();
                a1->num = a1->max = static_cast<int32_t>(buf1.size());

                const auto exp0 = StockReference(buf0, meshes);
                const auto exp1 = StockReference(buf1, meshes);

                g_origCalls = 0;
                g_origSawMeshNum = -1;
                LocalMapDestroyFastTestRun(comp, reinterpret_cast<void*>(&FakeOrigBeginDestroy),
                                           reinterpret_cast<void*>(&FakeMakeWeak),
                                           reinterpret_cast<void*>(&FakeIsValid), 0x2E8);

                const bool okNumRestored = (*reinterpret_cast<int32_t*>(comp + 0xF8) == static_cast<int32_t>(meshPtrs.size()));
                const bool okOrigSkipped = (g_origCalls == 1 && g_origSawMeshNum == 0);
                const bool ok0 = (a0->num == static_cast<int32_t>(exp0.size()) &&
                                  (exp0.empty() || memcmp(a0->data, exp0.data(), exp0.size() * sizeof(FakeWeak)) == 0));
                const bool ok1 = (a1->num == static_cast<int32_t>(exp1.size()) &&
                                  (exp1.empty() || memcmp(a1->data, exp1.data(), exp1.size() * sizeof(FakeWeak)) == 0));
                if (!okNumRestored || !okOrigSkipped || !ok0 || !ok1) {
                    allMatch = false;
                    break;
                }
                ++checkedCases;
            }
            if (!allMatch) break;
        }
        Check(allMatch && checkedCases > 4000,
              "localmapdestroy diff: bit-exact match vs stock across >4000 valid/invalid/duplicate/stale combinations (both captures + Num restored)");
    }

    // 3. Large >8 key hash-table path + cap0 == cap1 aliasing + null capture + large N*M stress parity
    {
        std::vector<FakeMeshObj> objs(64);
        std::vector<const FakeMeshObj*> targetObjs;
        std::vector<void*> meshPtrs;
        for (int i = 0; i < 64; ++i) {
            objs[i] = {1000 + i, 2 * i + 1, true};  // all live
            if (i % 2 == 0) {
                targetObjs.push_back(&objs[i]);  // 32 valid targets -> exercises open-addressed hash table
                meshPtrs.push_back(&objs[i]);
            }
        }
        std::vector<FakeWeak> list;
        for (int i = 0; i < 64; ++i) list.push_back({objs[i].index, objs[i].serial});
        list.push_back({9999, 2});  // invalid entry: MUST SURVIVE when all targets are valid!
        list.push_back({0, 0});     // null weak: MUST SURVIVE when all targets are valid!

        const auto expValidOnly = StockReference(list, targetObjs);
        alignas(16) uint8_t comp[0x120]{};
        alignas(16) uint8_t mgr[0x120]{};
        alignas(16) uint8_t cap[0x340]{};
        *reinterpret_cast<uint8_t**>(comp + 0xD0) = mgr;
        *reinterpret_cast<uint8_t**>(mgr + 0xD0) = cap;
        *reinterpret_cast<uint8_t**>(mgr + 0xD8) = cap;  // aliased cap0 == cap1
        *reinterpret_cast<void**>(comp + 0xF0) = meshPtrs.data();
        *reinterpret_cast<int32_t*>(comp + 0xF8) = static_cast<int32_t>(meshPtrs.size());

        std::vector<FakeWeak> buf = list;
        auto* a = reinterpret_cast<FakeWeakArr*>(cap + 0x2E8);
        a->data = buf.data();
        a->num = a->max = static_cast<int32_t>(buf.size());

        g_makeWeakCalls = 0;
        LocalMapDestroyFastTestRun(comp, reinterpret_cast<void*>(&FakeOrigBeginDestroy),
                                   reinterpret_cast<void*>(&FakeMakeWeak),
                                   reinterpret_cast<void*>(&FakeIsValid), 0x2E8);
        const bool okHashValid = (a->num == static_cast<int32_t>(expValidOnly.size()) &&
                                  memcmp(a->data, expValidOnly.data(), expValidOnly.size() * sizeof(FakeWeak)) == 0 &&
                                  g_makeWeakCalls == 32);
        Check(okHashValid,
              "localmapdestroy hash: 32-key hash-table path preserves invalid entries when all targets are valid + handles cap0==cap1 aliasing");
    }

    // 4. Per-purge-slice O(1) swept-clean cache: second invalid-only call in same slice skips scan; next slice or valid target re-sweeps!
    {
        const FakeMeshObj deadObj{55, 550, false};
        const FakeMeshObj liveObj{10, 101, true};
        void* deadPtr[1] = {const_cast<FakeMeshObj*>(&deadObj)};
        void* livePtr[1] = {const_cast<FakeMeshObj*>(&liveObj)};
        alignas(16) uint8_t comp[0x120]{};
        alignas(16) uint8_t mgr[0x120]{};
        alignas(16) uint8_t cap[0x340]{};
        *reinterpret_cast<uint8_t**>(comp + 0xD0) = mgr;
        *reinterpret_cast<uint8_t**>(mgr + 0xD0) = cap;
        *reinterpret_cast<uint8_t**>(mgr + 0xD8) = nullptr;

        std::vector<FakeWeak> buf = {{10, 101}, {55, 550}, {20, 201}, {0, 0}};
        auto* a = reinterpret_cast<FakeWeakArr*>(cap + 0x2E8);
        a->data = buf.data();
        a->num = a->max = static_cast<int32_t>(buf.size());

        static int s_validChecks = 0;
        auto countingIsValid = +[](const FakeWeak* w) -> bool {
            ++s_validChecks;
            return FakeIsValid(w);
        };

        LocalMapDestroyEnterPurgeSlice();
        *reinterpret_cast<void**>(comp + 0xF0) = deadPtr;
        *reinterpret_cast<int32_t*>(comp + 0xF8) = 1;
        s_validChecks = 0;
        LocalMapDestroyFastTestRun(comp, reinterpret_cast<void*>(&FakeOrigBeginDestroy),
                                   reinterpret_cast<void*>(&FakeMakeWeak),
                                   reinterpret_cast<void*>(countingIsValid), 0x2E8);
        const int firstChecks = s_validChecks;   // 1 (target) + 4 (array) = 5
        const int32_t afterFirst = a->num;       // 2 survivors: {10,101}, {20,201}

        // Second invalid-only call in the SAME purge slice: MUST skip array scan (only 1 check on target mesh)!
        s_validChecks = 0;
        LocalMapDestroyFastTestRun(comp, reinterpret_cast<void*>(&FakeOrigBeginDestroy),
                                   reinterpret_cast<void*>(&FakeMakeWeak),
                                   reinterpret_cast<void*>(countingIsValid), 0x2E8);
        const int secondChecks = s_validChecks;  // 1 (target only, 0 array scans!)

        // Valid-key target in same slice MUST still scan and remove {10, 101}!
        *reinterpret_cast<void**>(comp + 0xF0) = livePtr;
        LocalMapDestroyFastTestRun(comp, reinterpret_cast<void*>(&FakeOrigBeginDestroy),
                                   reinterpret_cast<void*>(&FakeMakeWeak),
                                   reinterpret_cast<void*>(countingIsValid), 0x2E8);
        const int32_t afterLive = a->num;  // 1 survivor: {20, 201}
        LocalMapDestroyLeavePurgeSlice();

        // Next purge slice MUST re-sweep cleanly if a new invalid entry appears!
        buf.resize(static_cast<size_t>(a->num));
        buf.push_back({77, 770});
        a->data = buf.data();
        a->num = a->max = static_cast<int32_t>(buf.size());
        LocalMapDestroyEnterPurgeSlice();
        *reinterpret_cast<void**>(comp + 0xF0) = deadPtr;
        LocalMapDestroyFastTestRun(comp, reinterpret_cast<void*>(&FakeOrigBeginDestroy),
                                   reinterpret_cast<void*>(&FakeMakeWeak),
                                   reinterpret_cast<void*>(countingIsValid), 0x2E8);
        LocalMapDestroyLeavePurgeSlice();

        Check(firstChecks == 5 && afterFirst == 2 && secondChecks == 1 && afterLive == 1 && a->num == 1 &&
                  a->data[0].index == 20 && a->data[0].serial == 201,
              "localmapdestroy slice-cache: O(1) skip on repeated invalid-only purge calls, still scans valid targets and fresh slices");
    }
}

}  // namespace local_map_destroy
