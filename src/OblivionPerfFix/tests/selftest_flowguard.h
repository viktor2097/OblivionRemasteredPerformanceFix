// FlowSessionGuard self-test (P0 crash fix), included by selftest.cpp:
// 1. Exact PE discovery on build 19115871 (coexisting after PairRaceRun & NpcCreationPacing).
// 2. Synthetic FlowManager + SessionMap unit tests (inline & heap hash, collisions, cycle/OOB guards,
// found open/closed, missing key, null session ptr, CancelOneCommand st=1/st=4/missing, DrainAndDestroy).
// 3. Multi-threaded concurrency stress test (3 reader threads vs 1 mutating/freeing writer thread under
// [FlowManager+0xF0] — proves zero crashes, zero UAF reads of poisoned freed sessions, zero deadlocks).
// 4. Live install on the mapped PE + direct invocation of detoured exe+0x4593930 FindSession.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace flowguard_test {

struct alignas(8) FakeSlot {
    int32_t key;
    int32_t pad;
    void* val;
    int32_t nextId;
    int32_t pad2;
};
static_assert(sizeof(FakeSlot) == 0x18, "SessionMap element stride must be 0x18");

struct alignas(8) FakeSession {
    void** vtable;
    uint8_t pad[0x46];
    uint8_t isOpen;       // +0x4E
    uint8_t pad2[0x11];
};
static_assert(offsetof(FakeSession, isOpen) == 0x4E, "FlowSession::bIsOpen offset");

struct alignas(8) FakeFlowManager {
    void** vtable;
    uint8_t pad0[0x78];
    uint8_t sessionMap[0x70];  // +0x80: TMap<int32, FlowSession*>
    CRITICAL_SECTION cs;       // +0xF0: [sessionMap+0x70]
};
static_assert(offsetof(FakeFlowManager, sessionMap) == 0x80, "FlowManager::SessionMap offset");
static_assert(offsetof(FakeFlowManager, cs) == 0xF0, "FlowManager::CS offset");

static void SetMapFields(uint8_t* m, const FakeSlot* data, int32_t arrayNum, int32_t numFree,
                         int32_t hashInline, const int32_t* hashSecondary, uint32_t hashSize)
{
    memset(m, 0, 0x70);
    memcpy(m + 0x00, &data, 8);
    memcpy(m + 0x08, &arrayNum, 4);
    memcpy(m + 0x34, &numFree, 4);
    memcpy(m + 0x38, &hashInline, 4);
    memcpy(m + 0x40, &hashSecondary, 8);
    memcpy(m + 0x48, &hashSize, 4);
}

static uint8_t g_cancelRet = 0;
static int g_cancelCalls = 0;
static int g_drainCalls = 0;
static int32_t g_drainLastKey = 0;
static int g_dtorCalls = 0;
static void* g_lastDtorSess = nullptr;
static int g_tmapRemoveCalls = 0;
static int32_t g_tmapRemoveLastKey = 0;

static uint8_t FakeCancelInner(void*, uint32_t arg)
{
    if (arg == 0) ++g_cancelCalls;
    return g_cancelRet;
}

static void FakeDrain(void*, int32_t key)
{
    ++g_drainCalls;
    g_drainLastKey = key;
}

static void FakeSessionDtor(void* sess, uint32_t flags)
{
    if (flags == 1) {
        ++g_dtorCalls;
        g_lastDtorSess = sess;
    }
}

static void FakeTMapRemoveSimple(uint8_t* sessionMap, int32_t key)
{
    ++g_tmapRemoveCalls;
    g_tmapRemoveLastKey = key;
    // Empty the single-slot test map cleanly
    int32_t arrayNum = 0;
    memcpy(&arrayNum, sessionMap + 0x08, 4);
    memcpy(sessionMap + 0x34, &arrayNum, 4);
}

struct alignas(8) FakeMsvcStr {
    union {
        char buf[16];
        const char* ptr;
    };
    size_t size;
    size_t res;
};
static_assert(sizeof(FakeMsvcStr) == 0x20, "FakeMsvcStr size");

struct alignas(8) FakeMapNode {
    void* left;
    void* parent;
    void* right;
    uint8_t color;
    uint8_t isNil;
    uint8_t pad[6];
    FakeMsvcStr keyStr;
    int32_t value;
    uint32_t pad2;
};
static_assert(offsetof(FakeMapNode, value) == 0x40, "FakeMapNode value offset");

static FakeMapNode g_fakeMapHead{};
static FakeMapNode* g_fakeMapLiveNode = nullptr;
static int g_fakeEraseIterCalls = 0;
static void* g_fakeEraseIterLastNode = nullptr;
static int g_fakeEqRangeCalls = 0;
static int g_fakeEraseRangeCalls = 0;
static std::string g_fakeEqRangeSeenKey;

static std::string ExtractFakeStr(const void* p)
{
    FakeMsvcStr s{};
    memcpy(&s, p, sizeof s);
    const char* ptr = (s.res >= 16u) ? s.ptr : static_cast<const char*>(p);
    return std::string(ptr ? ptr : "", s.size);
}

static void* FakeOrigMapFind(void* map, void* outIter, const void* keyStr)
{
    void* const head = *reinterpret_cast<void**>(map);
    const std::string want = ExtractFakeStr(keyStr);
    if (g_fakeMapLiveNode && ExtractFakeStr(&g_fakeMapLiveNode->keyStr) == want) {
        *reinterpret_cast<void**>(outIter) = g_fakeMapLiveNode;
    } else {
        *reinterpret_cast<void**>(outIter) = head;
    }
    return outIter;
}

static void* FakeOrigMapEraseIter(void* map, void* node)
{
    ++g_fakeEraseIterCalls;
    g_fakeEraseIterLastNode = node;
    if (node == g_fakeMapLiveNode) g_fakeMapLiveNode = nullptr;
    return *reinterpret_cast<void**>(map);
}

static void* FakeOrigMapEqRange(void*, void* outPair, const void* keyStr)
{
    ++g_fakeEqRangeCalls;
    g_fakeEqRangeSeenKey = ExtractFakeStr(keyStr);
    auto* p = static_cast<void**>(outPair);
    p[0] = g_fakeMapLiveNode;
    p[1] = &g_fakeMapHead;
    return outPair;
}

static uint64_t FakeOrigMapEraseRange(void*, void* pair)
{
    ++g_fakeEraseRangeCalls;
    auto* p = static_cast<void**>(pair);
    if (p[0] == g_fakeMapLiveNode && g_fakeMapLiveNode) {
        g_fakeMapLiveNode = nullptr;
        return 1;
    }
    return 0;
}

}  // namespace flowguard_test

static void FlowSessionGuardRun(const GameModule& game)
{
    using namespace flowguard_test;
    printf("\nFlowSessionGuard (P0 crash fix)\n");

    // 1. PE discovery (after PairRaceRun & NpcCreationPacing have already patched the mapped image!)
    FlowSessionGuardInfo d{};
    const char* missing = nullptr;
    const bool found = FlowSessionGuardDiscover(game, &d, &missing);
    Check(found, "flowguard: PE discovery on mapped exe (coexists with PairReleaseOnce & NpcCreationPacing)");
    if (!found) {
        printf(" flowguard: first mismatch: %s\n", missing ? missing : "?");
        return;
    }
    if (game.timeDateStamp == 0xF19077A4u) {
        Check(d.findSession - game.base == 0x4593930 && d.destroyAndRemove - game.base == 0x4596C30 &&
                  d.tmapRemove - game.base == 0xFD8850 && d.isOpen - game.base == 0x4596560 &&
                  d.cancelCmd - game.base == 0x4597A20 && d.drain - game.base == 0x4596CE0 &&
                  d.getOrAssign - game.base == 0x45967A0,
              "flowguard: FlowManager RVAs (Find 0x4593930, Destroy 0x4596C30, TMapRem 0xFD8850, vtable targets)");
        Check(d.stdMapFind - game.base == 0x489FA30 && d.stdMapEqRange - game.base == 0x458C0D0 &&
                  d.stdMapEraseRange - game.base == 0x4597B50 && d.stdMapEraseIter - game.base == 0x489F9B0,
              "flowguard: NameMap std::map helper RVAs (0x489FA30, 0x458C0D0, 0x4597B50, 0x489F9B0)");
        Check(reinterpret_cast<uint8_t*>(d.drainSlot) - game.base == 0x7B02758 &&
                  reinterpret_cast<uint8_t*>(d.isOpenSlot) - game.base == 0x7B02790 &&
                  reinterpret_cast<uint8_t*>(d.getOrAssignSlot) - game.base == 0x7B027A8 &&
                  reinterpret_cast<uint8_t*>(d.cancelSlot) - game.base == 0x7B02810,
              "flowguard: FlowManager vtable slots (+0x08, +0x40, +0x58, +0xC0)");
    }

    // 2. Unit tests on synthetic FlowManager + SessionMap
    {
        FakeFlowManager fm{};
        InitializeCriticalSection(&fm.cs);
        void* mgrVt[32]{};
        mgrVt[0x08 / 8] = reinterpret_cast<void*>(&FakeDrain);
        fm.vtable = mgrVt;

        void* sessVt[16]{};
        sessVt[0x30 / 8] = reinterpret_cast<void*>(&FakeCancelInner);
        FakeSession sOpen{}, sClosed{};
        sOpen.vtable = sessVt;
        sOpen.isOpen = 1;
        sClosed.vtable = sessVt;
        sClosed.isOpen = 0;

        // 2a. Empty map (ArrayNum == NumFreeIndices)
        FakeSlot slots[4]{};
        SetMapFields(fm.sessionMap, slots, 2, 2, 0, nullptr, 1);
        Check(FlowSessionGuardTestFind(fm.sessionMap, 42) == nullptr &&
                  FlowSessionGuardTestIsOpen(&fm, 42) == 0,
              "flowguard: empty map (ArrayNum==NumFreeIndices) returns null/0 safely");

        // 2b. Inline hash (hashSecondary == nullptr, hashSize == 1), collision chain: open, closed, null-val
        slots[0] = {10, 0, &sOpen, 1, 0};
        slots[1] = {20, 0, &sClosed, 2, 0};
        slots[2] = {30, 0, nullptr, -1, 0};
        SetMapFields(fm.sessionMap, slots, 3, 0, 0, nullptr, 1);
        Check(FlowSessionGuardTestFind(fm.sessionMap, 10) == &sOpen &&
                  FlowSessionGuardTestIsOpen(&fm, 10) == 1,
              "flowguard: inline hash found open session (+0x4E == 1)");
        Check(FlowSessionGuardTestFind(fm.sessionMap, 20) == &sClosed &&
                  FlowSessionGuardTestIsOpen(&fm, 20) == 0,
              "flowguard: inline hash found closed session (+0x4E == 0)");
        Check(FlowSessionGuardTestFind(fm.sessionMap, 30) == nullptr &&
                  FlowSessionGuardTestIsOpen(&fm, 30) == 0,
              "flowguard: stored nullptr session value returns null/0 safely");
        Check(FlowSessionGuardTestFind(fm.sessionMap, 999) == nullptr &&
                  FlowSessionGuardTestIsOpen(&fm, 999) == 0,
              "flowguard: missing key returns null/0 safely (no 0x4593996 AV)");

        // 2c. Secondary heap hash (hashSize == 16) with negative key & bucket collisions (10 & 26 -> bucket 10)
        int32_t buckets[16];
        for (int i = 0; i < 16; ++i) buckets[i] = -1;
        slots[0] = {10, 0, &sClosed, 1, 0};
        slots[1] = {26, 0, &sOpen, -1, 0};
        slots[2] = {-1, 0, &sOpen, -1, 0};
        buckets[10] = 0;
        buckets[15] = 2;  // uint32_t(-1) & 15 == 15
        SetMapFields(fm.sessionMap, slots, 3, 0, -1, buckets, 16);
        Check(FlowSessionGuardTestFind(fm.sessionMap, 26) == &sOpen &&
                  FlowSessionGuardTestIsOpen(&fm, 26) == 1 &&
                  FlowSessionGuardTestFind(fm.sessionMap, -1) == &sOpen &&
                  FlowSessionGuardTestFind(fm.sessionMap, 42) == nullptr,
              "flowguard: secondary hash table (collisions + negative key -1 + missing key)");

        // 2d. Cycle guard & OOB guard on corrupted chain
        slots[0] = {10, 0, &sOpen, 1, 0};
        slots[1] = {26, 0, &sClosed, 0, 0};  // cycle 0 -> 1 -> 0
        SetMapFields(fm.sessionMap, slots, 2, 0, 0, nullptr, 1);
        Check(FlowSessionGuardTestFind(fm.sessionMap, 777) == nullptr,
              "flowguard: cycle guard terminates cleanly on corrupted HashNextId");

        // 2e. CancelOneCommand (missing -> 0, st=1 -> 1 no drain, st=4 -> 0 + DrainAndDestroy)
        slots[0] = {55, 0, &sOpen, -1, 0};
        SetMapFields(fm.sessionMap, slots, 1, 0, 0, nullptr, 1);
        g_cancelCalls = g_drainCalls = 0;
        g_drainLastKey = 0;
        Check(FlowSessionGuardTestCancel(&fm, 999) == 0 && g_cancelCalls == 0 && g_drainCalls == 0,
              "flowguard: CancelOneCommand missing key returns 0 without deref");
        g_cancelRet = 1;
        Check(FlowSessionGuardTestCancel(&fm, 55) == 1 && g_cancelCalls == 1 && g_drainCalls == 0,
              "flowguard: CancelOneCommand st=1 returns 1 without drain");
        g_cancelRet = 4;
        Check(FlowSessionGuardTestCancel(&fm, 55) == 0 && g_cancelCalls == 2 &&
                  g_drainCalls == 1 && g_drainLastKey == 55,
              "flowguard: CancelOneCommand st=4 calls DrainAndDestroy(key) and returns 0");

        // 2f. DrainAndDestroy (missing -> skips origDrain; present -> calls origDrain)
        g_drainCalls = 0;
        g_drainLastKey = 0;
        FlowSessionGuardTestDrain(&fm, 999, &FakeDrain);
        const bool skipOk = (g_drainCalls == 0);
        FlowSessionGuardTestDrain(&fm, 55, &FakeDrain);
        const bool callOk = (g_drainCalls == 1 && g_drainLastKey == 55);
        Check(skipOk && callOk, "flowguard: DrainAndDestroy skips missing key and forwards present key");

        // 2g. Session lifetime pinning + deferred DestroyAndRemove + ABA key reuse + missing-key DestroyAndRemove
        {
            sessVt[0] = reinterpret_cast<void*>(&FakeSessionDtor);
            FakeSession sOld{}, sReused{};
            sOld.vtable = sessVt;
            sReused.vtable = sessVt;
            FakeSlot pinSlot = {77, 0, &sOld, -1, 0};
            SetMapFields(fm.sessionMap, &pinSlot, 1, 0, 0, nullptr, 1);

            g_dtorCalls = 0;
            g_lastDtorSess = nullptr;
            g_tmapRemoveCalls = 0;
            g_tmapRemoveLastKey = 0;

            // Missing key DestroyAndRemove must return cleanly (fixes 0x4596C99 null deref)
            FlowSessionGuardTestDestroyAndRemove(fm.sessionMap, 999, &FakeTMapRemoveSimple);
            const bool missDestroyOk = (g_dtorCalls == 0 && g_tmapRemoveCalls == 0);

            static FakeSlot* s_abaSlotPtr = nullptr;
            static FakeSession* s_abaOld = nullptr;
            static FakeSession* s_abaNew = nullptr;
            static bool s_innerChecksOk = false;
            s_abaSlotPtr = &pinSlot;
            s_abaOld = &sOld;
            s_abaNew = &sReused;
            s_innerChecksOk = false;

            auto fakeRunBody = +[](void* mgr, int32_t key) -> uint8_t {
                auto* const sm = static_cast<uint8_t*>(mgr) + 0x80;
                // 1) Active pin resolves sOld directly
                void* const p1 = FlowSessionGuardTestFind(sm, key);
                // 2) Concurrent DestroyAndRemove removes key from map, but DEFERS dtor because sOld is pinned!
                FlowSessionGuardTestDestroyAndRemove(sm, key, &FakeTMapRemoveSimple);
                const bool deferred = (g_tmapRemoveCalls == 1 && g_dtorCalls == 0);
                // 3) Even after map removal, active pin still yields sOld (zero null/UAF inside RunSession)
                void* const p2 = FlowSessionGuardTestFind(sm, key);
                // 4) ABA key reuse: a new session sReused takes key 77; DestroyAndRemove from sOld's call chain must NOT remove sReused!
                *s_abaSlotPtr = {key, 0, s_abaNew, -1, 0};
                SetMapFields(sm, s_abaSlotPtr, 1, 0, 0, nullptr, 1);
                FlowSessionGuardTestDestroyAndRemove(sm, key, &FakeTMapRemoveSimple);
                const bool abaProtected = (g_tmapRemoveCalls == 1 && g_dtorCalls == 0);
                s_innerChecksOk = (p1 == s_abaOld && p2 == s_abaOld && deferred && abaProtected);
                return 4;
            };
            const uint8_t runRes = FlowSessionGuardTestRunPinned(&fm, 77, fakeRunBody);
            // After RunPinned returns & unpins sOld, deferred destructor MUST run on sOld (not sReused)!
            const bool deferredFired = (runRes == 4 && s_innerChecksOk && g_dtorCalls == 1 && g_lastDtorSess == &sOld);
            // And sReused is still live in the map!
            const bool abaStillLive = (FlowSessionGuardTestFind(fm.sessionMap, 77) == &sReused);
            Check(missDestroyOk && deferredFired && abaStillLive,
                  "flowguard: session pinning defers destruction across active use, blocks ABA reuse, guards missing DestroyAndRemove");
        }

        // 2h. NameMap proxy node ring + stale/ABA erase protection + atomic eq_range/erase_range
        {
            void* fakeMap = &g_fakeMapHead;
            auto* heapNode = new FakeMapNode{};
            const char* kLongName = "FlowSession_VeryLongUniqueCellName_ExceedsSSO16";
            heapNode->keyStr.ptr = kLongName;
            heapNode->keyStr.size = strlen(kLongName);
            heapNode->keyStr.res = strlen(kLongName);
            heapNode->value = 321;
            g_fakeMapLiveNode = heapNode;

            FakeMsvcStr query{};
            query.ptr = kLongName;
            query.size = strlen(kLongName);
            query.res = strlen(kLongName);

            void* foundIter = nullptr;
            FlowSessionGuardTestStdMapFind(&fakeMap, &foundIter, &query, &FakeOrigMapFind);
            const bool isProxy = (foundIter != nullptr && foundIter != &g_fakeMapHead && foundIter != heapNode);
            // Poison and free real node BEFORE caller reads [iter + 0x40]!
            heapNode->value = 0xDEAD;
            delete heapNode;
            g_fakeMapLiveNode = nullptr;
            int32_t readKey = 0;
            memcpy(&readKey, static_cast<const uint8_t*>(foundIter) + 0x40, 4);
            const bool noUafRead = (readKey == 321);

            // Stale erase after concurrent deletion must skip origErase cleanly
            g_fakeEraseIterCalls = 0;
            FlowSessionGuardTestStdMapEraseIter(&fakeMap, foundIter, &FakeOrigMapFind, &FakeOrigMapEraseIter);
            const bool staleSkipOk = (g_fakeEraseIterCalls == 0);

            // ABA key replacement (same name, DIFFERENT session key 654) must NOT be erased by stale proxy (key 321)
            FakeMapNode liveNode2{};
            liveNode2.keyStr = query;
            liveNode2.value = 321;
            g_fakeMapLiveNode = &liveNode2;
            void* iter2 = nullptr;
            FlowSessionGuardTestStdMapFind(&fakeMap, &iter2, &query, &FakeOrigMapFind);
            liveNode2.value = 654;  // concurrently replaced with a new key
            FlowSessionGuardTestStdMapEraseIter(&fakeMap, iter2, &FakeOrigMapFind, &FakeOrigMapEraseIter);
            const bool abaEraseSkipOk = (g_fakeEraseIterCalls == 0 && g_fakeMapLiveNode == &liveNode2);

            // Matching (name, key) re-finds fresh live node and erases it
            void* iter3 = nullptr;
            FlowSessionGuardTestStdMapFind(&fakeMap, &iter3, &query, &FakeOrigMapFind);
            FlowSessionGuardTestStdMapEraseIter(&fakeMap, iter3, &FakeOrigMapFind, &FakeOrigMapEraseIter);
            const bool validEraseOk = (g_fakeEraseIterCalls == 1 && g_fakeEraseIterLastNode == &liveNode2 && g_fakeMapLiveNode == nullptr);

            // Atomic EqRange + EraseRange proxy pair (no raw node escapes EqRange)
            g_fakeMapLiveNode = &liveNode2;
            g_fakeEqRangeCalls = 0;
            g_fakeEraseRangeCalls = 0;
            g_fakeEqRangeSeenKey.clear();
            void* pairOut[2] = {};
            FlowSessionGuardTestStdMapEqRange(&fakeMap, pairOut, &query);
            const bool eqProxyOk = (pairOut[0] != nullptr && pairOut[0] == pairOut[1] && pairOut[0] != &liveNode2 && g_fakeEqRangeCalls == 0);
            const uint64_t erased = FlowSessionGuardTestStdMapEraseRange(&fakeMap, pairOut, &FakeOrigMapEqRange, &FakeOrigMapEraseRange);
            const bool atomicEqEraseOk = (erased == 1 && g_fakeEqRangeCalls == 1 && g_fakeEraseRangeCalls == 1 &&
                                          g_fakeEqRangeSeenKey == kLongName && g_fakeMapLiveNode == nullptr);

            Check(isProxy && noUafRead && staleSkipOk && abaEraseSkipOk && validEraseOk && eqProxyOk && atomicEqEraseOk,
                  "flowguard: NameMap proxy nodes eliminate post-unlock UAF, block stale/ABA erases, and make eq_range+erase atomic");
        }

        // 3. Multi-threaded concurrency stress test (3 OT-like readers vs 1 GT-like writer/freer under [FM+0xF0])
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> badReads{0};
        std::atomic<uint64_t> totalReads{0};
        std::vector<std::thread> readers;
        for (int t = 0; t < 3; ++t) {
            readers.emplace_back([&, t]() {
                uint64_t localReads = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    for (int32_t k = 1; k <= 16; ++k) {
                        const uint8_t v = FlowSessionGuardTestIsOpen(&fm, k + (t & 1));
                        if (v != 0 && v != 1) badReads.fetch_add(1, std::memory_order_relaxed);
                        ++localReads;
                    }
                }
                totalReads.fetch_add(localReads, std::memory_order_relaxed);
            });
        }
        // Writer repeatedly allocates fresh sessions + hash tables, inserts, toggles open flag, erases & poisons old sessions.
        std::vector<FakeSession*> live;
        for (int round = 0; round < 400; ++round) {
            auto* newSlots = new FakeSlot[16]{};
            auto* newBuckets = new int32_t[16];
            for (int i = 0; i < 16; ++i) newBuckets[i] = -1;
            std::vector<FakeSession*> nextLive;
            const int count = (round & 1) ? 12 : 4;
            for (int i = 0; i < count; ++i) {
                auto* s = new FakeSession{};
                s->isOpen = static_cast<uint8_t>((round + i) & 1);
                const int32_t key = i + 1;
                const uint32_t b = static_cast<uint32_t>(key) & 15u;
                newSlots[i] = {key, 0, s, newBuckets[b], 0};
                newBuckets[b] = i;
                nextLive.push_back(s);
            }
            FakeSlot* oldSlots = nullptr;
            int32_t* oldBuckets = nullptr;
            EnterCriticalSection(&fm.cs);
            memcpy(&oldSlots, fm.sessionMap + 0x00, 8);
            memcpy(&oldBuckets, fm.sessionMap + 0x40, 8);
            SetMapFields(fm.sessionMap, newSlots, count, 0, -1, newBuckets, 16);
            LeaveCriticalSection(&fm.cs);
            // Poison and free old sessions AFTER lock release — if any reader read unlocked, it would see 0xDD!
            for (FakeSession* oldS : live) {
                oldS->isOpen = 0xDD;
                delete oldS;
            }
            if (round > 0) {
                delete[] oldSlots;
                delete[] oldBuckets;
            }
            live.swap(nextLive);
        }
        stop.store(true, std::memory_order_release);
        for (auto& th : readers) th.join();
        // Clean up final writer allocation
        FakeSlot* finalSlots = nullptr;
        int32_t* finalBuckets = nullptr;
        memcpy(&finalSlots, fm.sessionMap + 0x00, 8);
        memcpy(&finalBuckets, fm.sessionMap + 0x40, 8);
        for (FakeSession* s : live) delete s;
        delete[] finalSlots;
        delete[] finalBuckets;
        DeleteCriticalSection(&fm.cs);
        Check(badReads.load() == 0 && totalReads.load() > 1000,
              "flowguard: concurrent insert/erase/free stress test (0 UAF/poison reads, 0 deadlocks)");
    }

    // 4. Live install on mapped PE + end-to-end call through detoured exe+0x4593930 FindSession
    const bool inst = InstallFlowSessionGuard(true);
    Check(inst && FlowSessionGuardInstalled(), "flowguard: InstallFlowSessionGuard succeeds on mapped PE");
    if (inst) {
        Check(d.findSession[0] == 0xE9 && d.destroyAndRemove[0] == 0xE9 && d.stdMapFind[0] == 0xE9 &&
                  d.stdMapEqRange[0] == 0xE9 && d.stdMapEraseRange[0] == 0xE9 && d.stdMapEraseIter[0] == 0xE9,
              "flowguard: FindSession + DestroyAndRemove + all 4 NameMap std::map entries detoured with E9");
        Check(*d.isOpenSlot != d.isOpen && *d.cancelSlot != d.cancelCmd &&
                  *d.drainSlot != d.drain && *d.getOrAssignSlot != d.getOrAssign,
              "flowguard: all 4 FlowManager vtable slots (+0x08, +0x40, +0x58, +0xC0) redirected");

        // Execute the live patched game entry at exe+0x4593930 against a synthetic SessionMap!
        FakeFlowManager fm2{};
        InitializeCriticalSection(&fm2.cs);
        FakeSession s1{};
        s1.isOpen = 1;
        FakeSlot slot1 = {12345, 0, &s1, -1, 0};
        SetMapFields(fm2.sessionMap, &slot1, 1, 0, 0, nullptr, 1);
        using FindFn = void* (*)(uint8_t*, int32_t);
        const auto patchedFind = reinterpret_cast<FindFn>(d.findSession);
        const bool e2eOk = (patchedFind(fm2.sessionMap, 12345) == &s1 && patchedFind(fm2.sessionMap, 99999) == nullptr);
        DeleteCriticalSection(&fm2.cs);
        Check(e2eOk, "flowguard: live call to patched exe+0x4593930 returns found session and null on miss");
    }
}
