// IoCellFlush: fixes two Gamebryo/Altar IOManager::FinishAllTasks stalls on OblivionThread:
//
//  1. Sleep(50) busy-poll bug inside IOManager::FinishAllTasks (exe+0x67E1290 at exe+0x67E13ED):
//     When waiting for the background IO thread to finish a queued task (`pending > finished`), stock executes
//     `mov ecx, 50; call [KERNEL32!Sleep]`, freezing OblivionThread (and GameThread at Pairing::RunSession) for a
//     hardcoded 50 ms even when the IO task completes in < 1 ms. Patching the immediate 50 -> 1 matches the neighboring
//     wait loop at exe+0x67E19E0 (`Sleep(1)`) and eliminates 50 ms sleep stalls across all 16 FinishAllTasks callers.
//
//  2. Whole-queue drain on player exterior cell entry (exe+0x660A8CE -> exe+0x67E1290):
//     When the player crosses into a new cell `playerCell`, stock checks `HasPendingTasksForCell(ioMgr2, playerCell)`
//     (exe+0x67E8C40), reprioritizes all tasks by cell distance (`0x67EE0A0`, placing `playerCell` at priority 0), and
//     calls `IOManager::FinishAllTasks(ioMgr, maxPri)`. However, FinishAllTasks includes the entire `FinishedQueue` and
//     `BackgroundCloneThread` counts across ALL 25 cells in its loop condition, synchronously draining 20-30 ms of
//     distant outer-row cells' tasks in one OblivionThread frame (blocking GameThread in Pairing::RunSession).
//     At exe+0x660A8CE only (during live play, never in menus/loading screens), we run the exact same wakeup and
//     ProcessFinishedTasks loop (with Sleep(1)) and return as soon as `HasPendingTasksForCell(ioMgr2, playerCell)`
//     becomes false (100% of the player's cell is finished; distant cells continue draining normally under the stock
//     per-frame QPC budget).
#include "common.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstring>

namespace opf {
namespace {

using FinishAllFn = void (*)(void* ioMgr, int32_t maxPri);
using HasPendingCellFn = uint8_t (*)(void* ioMgr2, void* cell);
using WakeIoFn = void (*)(void* ioMgr, int32_t maxPri, int32_t a3);
using ProcessFinishedFn = void (*)(void* ioMgr);
using GetCountFn = uint32_t (*)(void* obj);

// Player cell-entry check + reprioritize + FinishAllTasks (exe+0x660A88A..0x660A8D3)
constexpr char kCellEntry[] =
    "48 89 05 ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? 48 8B D0 E8 ?? ?? ?? ?? 84 C0 "
    "0F 84 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? "
    "48 8B 0D ?? ?? ?? ?? 8B D6 E8";
constexpr size_t kCeLastCellOff = 0x00;     // mov [g_lastPlayerCell], rax (7 bytes, disp at +3)
constexpr size_t kCeIoMgr2Off1 = 0x0C;      // mov rcx, [g_ioMgr2] (7 bytes, disp at +3)
constexpr size_t kCeHasPendingOff = 0x16;   // call HasPendingTasksForCell (5 bytes)
constexpr size_t kCeIoMgr2Off2 = 0x2F;      // mov rcx, [g_ioMgr2] (7 bytes, disp at +3)
constexpr size_t kCeFinishCallOff = 0x44;   // call IOManager::FinishAllTasks (5 bytes)

// Inside IOManager::FinishAllTasks (exe+0x67E1290):
//   mov [rsi+68h], edi; call WakeIoThreads
constexpr char kWakeSeq[] = "89 7E 68 E8";
//   GetPending > FinishedQueue->Count -> Sleep(50) -> ProcessFinishedTasks
constexpr char kSleepSeq[] =
    "48 8B 06 48 8B CE FF 50 78 48 8B 4E 60 8B D8 48 8B 11 FF 52 20 3B D8 76 0B "
    "B9 32 00 00 00 FF 15 ?? ?? ?? ?? 48 8B CE E8";
constexpr size_t kSleepImmOff = 0x1A;       // imm32 `32 00 00 00` inside `B9 32 00 00 00`
constexpr size_t kSleepIatOff = 0x1E;       // `FF 15 disp32` -> IAT slot for KERNEL32!Sleep
constexpr size_t kProcessCallOff = 0x27;    // `E8 disp32` -> IOManager::ProcessFinishedTasks
constexpr char kRestorePri[] = "C7 46 68 06 00 00 00";

struct Found {
    uint8_t* finishCallSite = nullptr;
    uint8_t* finishAllFn = nullptr;
    uint8_t* hasPendingFn = nullptr;
    uint8_t* wakeIoFn = nullptr;
    uint8_t* processFinishedFn = nullptr;
    uint8_t* sleepImm = nullptr;
    uint8_t* sleepIatSlot = nullptr;
    uint8_t* lastCellGlobal = nullptr;
    uint8_t* ioMgr2Global = nullptr;
};

FinishAllFn g_origFinishAll = nullptr;
HasPendingCellFn g_hasPendingForCell = nullptr;
WakeIoFn g_wakeIoThreads = nullptr;
ProcessFinishedFn g_processFinished = nullptr;
void* const* g_lastPlayerCell = nullptr;
void* const* g_ioMgr2 = nullptr;
bool g_installed = false;

std::atomic<uint64_t> s_calls{0}, s_earlyExits{0}, s_fallbacks{0}, s_loops{0}, s_sleeps{0};

uint32_t CallVtableCount(void* obj, size_t vtableByteOff)
{
    if (!obj) return 0;
    void* const* vt = *reinterpret_cast<void* const* const*>(obj);
    return reinterpret_cast<GetCountFn>(vt[vtableByteOff / sizeof(void*)])(obj);
}

uint32_t PriorityBucketsCount(void* ioMgr, int32_t maxPri)
{
    const auto* const im = static_cast<const uint8_t*>(ioMgr);
    if (maxPri >= 0 && maxPri <= 6) {
        const uint32_t* buckets = nullptr;
        memcpy(&buckets, im + 0x50, sizeof buckets);
        if (buckets) {
            const int32_t n = (maxPri + 1) * 3;
            uint32_t sum = 0;
            for (int32_t i = 0; i < n; ++i) sum += buckets[i];
            return sum;
        }
    }
    return CallVtableCount(ioMgr, 0x78);
}

bool TotalQueueEmpty(void* ioMgr, void* ioMgr2, int32_t maxPri)
{
    const auto* const im = static_cast<const uint8_t*>(ioMgr);
    if (PriorityBucketsCount(ioMgr, maxPri) != 0) return false;
    void* finishedQ = nullptr;
    memcpy(&finishedQ, im + 0x60, sizeof finishedQ);
    if (finishedQ && CallVtableCount(finishedQ, 0x20) != 0) return false;
    if (ioMgr2) {
        const auto* const im2 = static_cast<const uint8_t*>(ioMgr2);
        void* bgClone = nullptr;
        memcpy(&bgClone, im2 + 0x30, sizeof bgClone);
        if (bgClone) {
            auto* const bc = static_cast<uint8_t*>(bgClone);
            // Match stock observation order (exe+0x67E133D..0x67E134B): read queued BEFORE active so a clone
            // worker claiming the last item (inc active -> dequeue -> complete -> dec active) cannot cause a
            // false empty observation. Full fence prevents reordering across the load pair.
            void* cloneQ = nullptr;
            memcpy(&cloneQ, bc + 0x40, sizeof cloneQ);
            const uint32_t queued = cloneQ ? CallVtableCount(cloneQ, 0x20) : 0;
            MemoryBarrier();
            const uint32_t active =
                static_cast<uint32_t>(InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(bc + 0x38), 0, 0));
            if (queued != 0 || active != 0) return false;
        }
    }
    return true;
}

// Core targeted drain (unit-tested in selftest_w56.h and selftest_w58.h).
// Returns >= 0 on clean drain; returns < 0 on stall/ambiguous completion (caller restores pri=6 and falls back to stock).
int TargetedCellDrainImpl(void* ioMgr, void* ioMgr2, void* playerCell, int32_t maxPri,
                          HasPendingCellFn hasPendingFn, WakeIoFn wakeFn, ProcessFinishedFn procFn,
                          GetCountFn pendingFn, GetCountFn finishedFn, bool (*emptyCheck)(void*, void*, int32_t),
                          void (*sleepFn)(DWORD))
{
    if (!hasPendingFn(ioMgr2, playerCell)) return 0;
    auto* const priSlot = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(ioMgr) + 0x68);
    *priSlot = maxPri;
    wakeFn(ioMgr, maxPri, 0);
    constexpr int kMaxStallIters = 250;
    constexpr int kMaxTotalIters = 5000;
    int iters = 0;
    int stalled = 0;
    uint32_t lastPending = ~0u;
    uint32_t lastFinished = ~0u;
    bool fellBack = false;
    for (;;) {
        const uint32_t pending = pendingFn(ioMgr);
        const uint32_t finished = finishedFn(ioMgr);
        if (pending == lastPending && finished == lastFinished) {
            ++stalled;
        } else {
            stalled = 0;
            lastPending = pending;
            lastFinished = finished;
        }
        if (pending > finished) {
            sleepFn(1);
            s_sleeps.fetch_add(1, std::memory_order_relaxed);
        }
        procFn(ioMgr);
        ++iters;
        if (!hasPendingFn(ioMgr2, playerCell)) break;
        if (emptyCheck(ioMgr, ioMgr2, maxPri)) break;
        if (stalled >= kMaxStallIters || iters >= kMaxTotalIters) {
            fellBack = true;
            break;
        }
    }
    *priSlot = 6;
    return fellBack ? -iters : iters;
}

uint32_t LivePendingCount(void* ioMgr) { return CallVtableCount(ioMgr, 0x78); }
uint32_t LiveFinishedCount(void* ioMgr)
{
    void* q = nullptr;
    memcpy(&q, static_cast<const uint8_t*>(ioMgr) + 0x60, sizeof q);
    return CallVtableCount(q, 0x20);
}

void PlayerCellFlushHook(void* ioMgr, int32_t maxPri)
{
    s_calls.fetch_add(1, std::memory_order_relaxed);
    void* const ioMgr2 = g_ioMgr2 ? *g_ioMgr2 : nullptr;
    void* const playerCell = g_lastPlayerCell ? *g_lastPlayerCell : nullptr;
    int32_t named = 0, mode = 0;
    const bool inLivePlay = ReadMenuFreeze(&named, &mode) && named == 0 && mode == 0;
    if (!ioMgr || !ioMgr2 || !playerCell || !inLivePlay) {
        s_fallbacks.fetch_add(1, std::memory_order_relaxed);
        g_origFinishAll(ioMgr, maxPri);
        return;
    }
    const int iters = TargetedCellDrainImpl(ioMgr, ioMgr2, playerCell, maxPri, g_hasPendingForCell, g_wakeIoThreads,
                                            g_processFinished, &LivePendingCount, &LiveFinishedCount, &TotalQueueEmpty, &Sleep);
    if (iters < 0) {
        s_loops.fetch_add(static_cast<uint64_t>(-iters), std::memory_order_relaxed);
        s_fallbacks.fetch_add(1, std::memory_order_relaxed);
        g_origFinishAll(ioMgr, maxPri);
        return;
    }
    s_loops.fetch_add(static_cast<uint64_t>(iters), std::memory_order_relaxed);
    if (!TotalQueueEmpty(ioMgr, ioMgr2, maxPri)) s_earlyExits.fetch_add(1, std::memory_order_relaxed);
}

bool Discover(const GameModule& game, Found* f, const char** why)
{
    const auto hits = FindAll(game.text, ParsePattern(kCellEntry));
    if (hits.size() != 1) {
        *why = "player cell-entry IOManager flush sequence not found once";
        return false;
    }
    uint8_t* const ce = hits[0];
    uint8_t* const lastCell = RipTarget(ce + kCeLastCellOff, 3, 7);
    uint8_t* const ioMgr2a = RipTarget(ce + kCeIoMgr2Off1, 3, 7);
    uint8_t* const ioMgr2b = RipTarget(ce + kCeIoMgr2Off2, 3, 7);
    uint8_t* const hasPending = RipTarget(ce + kCeHasPendingOff, 1, 5);
    uint8_t* const finishCall = ce + kCeFinishCallOff;
    uint8_t* const finishAll = RipTarget(finishCall, 1, 5);
    if (!game.data.Contains(lastCell) || !game.data.Contains(ioMgr2a) || ioMgr2a != ioMgr2b ||
        !game.text.Contains(hasPending) || !game.text.Contains(finishAll)) {
        *why = "player cell-entry targets out of expected sections";
        return false;
    }
    auto findUniqueIn = [](uint8_t* start, size_t span, const char* pat) -> uint8_t* {
        const Pattern p = ParsePattern(pat);
        uint8_t* out = nullptr;
        for (uint8_t* q = start; q + p.size() <= start + span; ++q) {
            if (MatchesAt(q, p)) {
                if (out) return nullptr;
                out = q;
            }
        }
        return out;
    };
    if (finishAll + 0x220 > game.text.end) {
        *why = "FinishAllTasks span out of .text";
        return false;
    }
    uint8_t* const wake = findUniqueIn(finishAll, 0xA0, kWakeSeq);
    uint8_t* const slp = findUniqueIn(finishAll, 0x1E0, kSleepSeq);
    uint8_t* const rest = findUniqueIn(finishAll + 0x160, 0xC0, kRestorePri);
    if (!wake || !slp || !rest) {
        *why = "FinishAllTasks internal wakeup / Sleep(50) / restore sequence not found";
        return false;
    }
    uint8_t* const wakeFn = RipTarget(wake + 3, 1, 5);
    uint8_t* const procFn = RipTarget(slp + kProcessCallOff, 1, 5);
    uint8_t* const sleepIat = RipTarget(slp + kSleepIatOff, 2, 6);
    if (!game.text.Contains(wakeFn) || !game.text.Contains(procFn) || !game.rdata.Contains(sleepIat)) {
        *why = "FinishAllTasks callee or Sleep IAT out of range";
        return false;
    }
    f->finishCallSite = finishCall;
    f->finishAllFn = finishAll;
    f->hasPendingFn = hasPending;
    f->wakeIoFn = wakeFn;
    f->processFinishedFn = procFn;
    f->sleepImm = slp + kSleepImmOff;
    f->sleepIatSlot = sleepIat;
    f->lastCellGlobal = lastCell;
    f->ioMgr2Global = ioMgr2a;
    return true;
}

}  // namespace

bool InstallIoCellFlush(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[ioflush] IoCellFlush: start-up install only (loaded late here), disabled");
        return false;
    }
    const GameModule& game = Game();
    Found f{};
    const char* why = "";
    if (!Discover(game, &f, &why)) {
        Log("[ioflush] IoCellFlush NOT installed: %s", why);
        return false;
    }
    // Verify the IAT slot in FinishAllTasks actually resolves to KERNEL32!Sleep before patching Sleep(50) -> Sleep(1)
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    void* const k32Sleep = k32 ? reinterpret_cast<void*>(GetProcAddress(k32, "Sleep")) : nullptr;
    void* iatVal = nullptr;
    memcpy(&iatVal, f.sleepIatSlot, sizeof iatVal);
    const bool canPatchSleep = (k32Sleep != nullptr && iatVal == k32Sleep);

    uint8_t* region = AllocNearGame(32);
    int32_t r32 = 0;
    if (region) {
        const int64_t rel = region - (f.finishCallSite + 5);
        if (rel != static_cast<int32_t>(rel)) {
            FreeOwnCode(region);
            region = nullptr;
        } else {
            r32 = static_cast<int32_t>(rel);
            const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
            void* const target = reinterpret_cast<void*>(&PlayerCellFlushHook);
            memcpy(region, jmpAbs, 6);
            memcpy(region + 6, &target, sizeof target);
            if (!rollback::SealExecMemoryOrFree(region, 32, "ioflush")) {
                region = nullptr;
            }
        }
    }

    rollback::PatchSite sites[2]{};
    size_t siteCount = 0;
    const uint8_t oneMs[4] = {1, 0, 0, 0};
    if (canPatchSleep) {
        sites[siteCount++] = rollback::PatchSite::MakeCode(f.sleepImm, oneMs, sizeof oneMs);
    }
    uint8_t callBytes[5] = {0xE8};
    if (region) {
        g_origFinishAll = reinterpret_cast<FinishAllFn>(f.finishAllFn);
        g_hasPendingForCell = reinterpret_cast<HasPendingCellFn>(f.hasPendingFn);
        g_wakeIoThreads = reinterpret_cast<WakeIoFn>(f.wakeIoFn);
        g_processFinished = reinterpret_cast<ProcessFinishedFn>(f.processFinishedFn);
        g_lastPlayerCell = reinterpret_cast<void* const*>(f.lastCellGlobal);
        g_ioMgr2 = reinterpret_cast<void* const*>(f.ioMgr2Global);
        memcpy(callBytes + 1, &r32, 4);
        sites[siteCount++] = rollback::PatchSite::MakeCode(f.finishCallSite, callBytes, sizeof callBytes);
    }
    if (siteCount == 0) {
        Log("[ioflush] IoCellFlush NOT installed: neither Sleep(50) nor cell-entry hook could be prepared");
        return false;
    }

    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, siteCount), region, {}, /*liveExposed=*/!beforeGameCode, "ioflush");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_origFinishAll = nullptr;
            g_hasPendingForCell = nullptr;
            g_wakeIoThreads = nullptr;
            g_processFinished = nullptr;
            g_lastPlayerCell = nullptr;
            g_ioMgr2 = nullptr;
        }
        Log("[ioflush] IoCellFlush NOT installed: patch transaction failed at site %zu", ro.failedSite);
        return false;
    }

    const bool sleepPatched = canPatchSleep;
    const bool cellHooked = (region != nullptr);
    g_installed = sleepPatched || cellHooked;
    Log("[ioflush] installed: FinishAllTasks exe+0x%X Sleep(50->1) %s (exe+0x%X), cell-entry drain %s (site exe+0x%X, HasPending exe+0x%X, ProcessFinished exe+0x%X)",
        static_cast<unsigned>(f.finishAllFn - game.base), sleepPatched ? "on" : "off",
        static_cast<unsigned>(f.sleepImm - game.base), cellHooked ? "on" : "off",
        static_cast<unsigned>(f.finishCallSite - game.base), static_cast<unsigned>(f.hasPendingFn - game.base),
        static_cast<unsigned>(f.processFinishedFn - game.base));
    return g_installed;
}

void LogIoCellFlushStats()
{
    if (!g_installed) return;
    const uint64_t c = s_calls.exchange(0), e = s_earlyExits.exchange(0), fb = s_fallbacks.exchange(0),
                   lp = s_loops.exchange(0), sl = s_sleeps.exchange(0);
    if (!c) return;
    Log("[ioflush] since last report: cell-entry drains %llu (early-exit with distant tasks kept %llu, stock fallbacks %llu, loops %llu, 1ms sleeps %llu)",
        static_cast<unsigned long long>(c), static_cast<unsigned long long>(e), static_cast<unsigned long long>(fb),
        static_cast<unsigned long long>(lp), static_cast<unsigned long long>(sl));
}

// ---- self-test ----
bool IoCellFlushTestDiscover(const GameModule& game, uint32_t outRvas[7])
{
    Found f{};
    const char* why = "";
    if (!Discover(game, &f, &why)) return false;
    uint32_t imm = 0;
    memcpy(&imm, f.sleepImm, 4);
    if (imm != 50u) return false;
    outRvas[0] = static_cast<uint32_t>(f.finishCallSite - game.base);
    outRvas[1] = static_cast<uint32_t>(f.finishAllFn - game.base);
    outRvas[2] = static_cast<uint32_t>(f.hasPendingFn - game.base);
    outRvas[3] = static_cast<uint32_t>(f.wakeIoFn - game.base);
    outRvas[4] = static_cast<uint32_t>(f.processFinishedFn - game.base);
    outRvas[5] = static_cast<uint32_t>(f.sleepImm - game.base);
    outRvas[6] = static_cast<uint32_t>(f.lastCellGlobal - game.base);
    return true;
}

bool IoCellFlushTestUnit()
{
    alignas(16) uint8_t fakeIoMgr[0x80]{};
    auto* const priSlot = reinterpret_cast<int32_t*>(fakeIoMgr + 0x68);
    *priSlot = 6;
    struct FakeState {
        int cellTasks = 2;
        int otherTasks = 250;
        int wakeCalls = 0;
        int wakePri = -1;
        int sleepCalls = 0;
        DWORD lastSleepMs = 0;
        int procCalls = 0;
        bool sawActivePri = true;
    };
    static FakeState st;
    st = FakeState{};
    auto hasPending = [](void*, void*) -> uint8_t { return st.cellTasks > 0 ? 1 : 0; };
    auto wake = [](void*, int32_t pri, int32_t) { ++st.wakeCalls; st.wakePri = pri; };
    auto pending = [](void*) -> uint32_t { return static_cast<uint32_t>(st.cellTasks + st.otherTasks); };
    auto finished = [](void*) -> uint32_t { return st.procCalls == 0 ? static_cast<uint32_t>(st.otherTasks) : static_cast<uint32_t>(st.cellTasks + st.otherTasks); };
    auto proc = [](void* im) {
        if (*reinterpret_cast<int32_t*>(static_cast<uint8_t*>(im) + 0x68) != 0) st.sawActivePri = false;
        ++st.procCalls;
        if (st.cellTasks > 0) --st.cellTasks;
    };
    auto emptyCheck = [](void*, void*, int32_t) -> bool { return st.cellTasks == 0 && st.otherTasks == 0; };
    auto slp = [](DWORD ms) { ++st.sleepCalls; st.lastSleepMs = ms; };

    const int iters = TargetedCellDrainImpl(fakeIoMgr, &st, reinterpret_cast<void*>(0x1234), 0,
                                            hasPending, wake, proc, pending, finished, emptyCheck, slp);
    // Must drain all 2 cell tasks in 2 loops, sleep 1 ms once while pending > finished, leave 250 distant tasks untouched,
    // and restore priority slot [ioMgr+0x68] back to 6!
    return iters == 2 && st.cellTasks == 0 && st.otherTasks == 250 && st.wakeCalls == 1 && st.wakePri == 0 &&
           st.sleepCalls == 1 && st.lastSleepMs == 1 && st.sawActivePri && *priSlot == 6;
}

bool IoCellFlushTestAuditUnit()
{
    // 1. Verify TotalQueueEmpty reads cloneQ (queued) BEFORE active (+0x38) and sums priority buckets (maxPri+1)*3.
    alignas(16) uint8_t fakeIoMgr[0x80]{};
    alignas(16) uint8_t fakeIoMgr2[0x40]{};
    alignas(16) uint8_t fakeBgClone[0x50]{};
    alignas(16) uint8_t fakeFinQ[0x10]{};
    alignas(16) uint8_t fakeCloneQ[0x10]{};
    uint32_t buckets[21]{};  // 7 priority levels * 3
    buckets[5] = 0;
    buckets[6] = 7;  // priority 2 (> maxPri=1): must NOT block maxPri=1 empty check!

    static uint8_t* s_bgClonePtr = nullptr;
    s_bgClonePtr = fakeBgClone;
    auto zeroCount = +[](void*) -> uint32_t { return 0; };
    // Simulate exact worker handoff race: when cloneQ->Count() is called, worker claims the last job
    // (sets active = 1 and returns queued = 0). If active was read BEFORE cloneQ->Count(), it would falsely see 0+0!
    auto handoffCloneCount = +[](void*) -> uint32_t {
        InterlockedExchange(reinterpret_cast<volatile LONG*>(s_bgClonePtr + 0x38), 1);
        return 0;
    };
    void* finVt[6]{};
    finVt[0x20 / sizeof(void*)] = reinterpret_cast<void*>(+zeroCount);
    void* cloneVt[6]{};
    cloneVt[0x20 / sizeof(void*)] = reinterpret_cast<void*>(+handoffCloneCount);
    *reinterpret_cast<void**>(fakeFinQ) = finVt;
    *reinterpret_cast<void**>(fakeCloneQ) = cloneVt;

    uint32_t* bucketsPtr = buckets;
    void* finQPtr = fakeFinQ;
    void* bgPtr = fakeBgClone;
    void* cloneQPtr = fakeCloneQ;
    memcpy(fakeIoMgr + 0x50, &bucketsPtr, 8);
    memcpy(fakeIoMgr + 0x60, &finQPtr, 8);
    memcpy(fakeIoMgr2 + 0x30, &bgPtr, 8);
    memcpy(fakeBgClone + 0x40, &cloneQPtr, 8);
    InterlockedExchange(reinterpret_cast<volatile LONG*>(fakeBgClone + 0x38), 0);

    // Must observe active==1 AFTER cloneQ->Count() returned 0 -> NOT empty!
    const bool caughtHandoff = !TotalQueueEmpty(fakeIoMgr, fakeIoMgr2, 1);

    // Now simulate quiescent clone worker (returns 0, active stays 0): pri=1 ignores bucket[6]=7 -> empty; pri=2 sees bucket[6]=7 -> not empty!
    cloneVt[0x20 / sizeof(void*)] = reinterpret_cast<void*>(+zeroCount);
    InterlockedExchange(reinterpret_cast<volatile LONG*>(fakeBgClone + 0x38), 0);
    const bool pri1Empty = TotalQueueEmpty(fakeIoMgr, fakeIoMgr2, 1);
    const bool pri2NotEmpty = !TotalQueueEmpty(fakeIoMgr, fakeIoMgr2, 2);

    // 2. Verify stall fallback: stuck hasPending with maxPri=1 exits boundedly (< 0) and restores priSlot = 6!
    auto* const priSlot = reinterpret_cast<int32_t*>(fakeIoMgr + 0x68);
    *priSlot = 6;
    static int stallWakes = 0, stallPri = -1;
    stallWakes = 0;
    stallPri = -1;
    auto alwaysPending = +[](void*, void*) -> uint8_t { return 1; };
    auto recWake = +[](void*, int32_t p, int32_t) { ++stallWakes; stallPri = p; };
    auto noopProc = +[](void*) {};
    auto constPend = +[](void*) -> uint32_t { return 5; };
    auto constFin = +[](void*) -> uint32_t { return 5; };
    auto neverEmpty = +[](void*, void*, int32_t) -> bool { return false; };
    auto noopSleep = +[](DWORD) {};
    const int res = TargetedCellDrainImpl(fakeIoMgr, fakeIoMgr2, reinterpret_cast<void*>(0x1234), 1,
                                          alwaysPending, recWake, noopProc, constPend, constFin, neverEmpty, noopSleep);
    const bool stallRecovered = (res < 0 && -res <= 260 && stallWakes == 1 && stallPri == 1 && *priSlot == 6);
    return caughtHandoff && pri1Empty && pri2NotEmpty && stallRecovered;
}

}  // namespace opf
