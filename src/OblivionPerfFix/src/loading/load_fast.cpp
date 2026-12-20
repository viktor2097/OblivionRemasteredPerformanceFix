// LoadFast: Save Load & Door Transition engine optimizations.
//
// Five independent, toggleable Class-A fixes verified against build 19115871 (TimeDateStamp 0xF19077A4):
//
//  1. [LoadFastPsoWatchdog=1]: Fixes Virtuos's broken PSO-completion callback (exe+0x488B52A does
//     `lock cmpxchg [lcd+0xC0], 0` with eax=0, leaving C0=1 so the queued ArmGate at 0x4882730 always
//     aborts and cold save loads sit through the entire 5.0 s FadeInExtraDurationPSOCompilation watchdog).
//     Multi-cache safe: polls on GameThread until IsPrecompiling()==false AND TotalActiveTasks<=0 AND
//     TotalWaitingTasks<=0, then atomically clears C0, cancels the +0x248 watchdog timer, and calls ArmGate
//     once. The original 5.0 s watchdog remains untouched as fallback.
//
//  2. [PsoPrecompileLoadingBatch=512] (in pso_precompile.cpp): Lifts BatchSize/BatchTime ONLY while an
//     opaque loading screen is up and shader cache is warm (!g_cold), avoiding the 4.5 s crawl from 61->93.
//
//  3. [LoadFastReadinessGate=1]: Replaces the blind 1.0 s (interior) / 1.5 s (seamless/save) fade-gate
//     first delay with a strict quiescence-driven readiness check on GameThread:
//       - Gate timer +0x240 active and PSO wait C0 == 0
//       - Seamless travel flags bB9 == 0 and bBA == 0 (Reverse_Post_Seamless + Barrier #2 finished)
//       - UWorldPartitionSubsystem::IsAllStreamingCompleted(world) == true
//       - !UWorld::IsVisibilityRequestPending(world) and !IsAsyncLoading()
//       - !FShaderPipelineCache::IsPrecompiling() and TotalActiveTasks <= 0 and TotalWaitingTasks <= 0
//       - Texture streaming converged: StreamBehindLoadingScreen restored pool + ran updates AND
//         FRenderAssetStreamingManager has 0 async update tasks (+0x3F0) AND 0 assets with
//         NumRequestedMips != NumResidentMips (exact per-asset mip check!)
//       - Early Chaos collision preparation (zero-dt flush + CopySolverAccelerationStructure) finished
//       - Confirmed stable for kQuietFrames consecutive frames + minimal safety dwell
//     Invokes the engine's REAL gate delegate inside FTimerManager (FindTimer -> ExecuteIfSafe), so stock
//     UpdateLevelStreaming, FadeToGame, StreamAll, and Unfreeze all execute unchanged. Stock timer remains
//     as absolute fallback.
//
//  4. [LoadFastKeepTextures=1]: In LoadingStart (exe+0x488C4C0), when DXGI VRAM headroom >= 2048 MiB
//     (< 80% budget), skips the destructive r.Streaming.PoolSize=1 + 2 GB StreamOutTextureData eviction
//     (preserving SavedPoolSize +0x234/+0x238 and ForceGarbageCollection), and tightens the coarse 10 ms
//     polling sleep at exe+0x3770B87 to 1 ms. Saves ~40 ms at load start + ~100-145 ms of texture re-streaming.
//
//  5. [LoadFastSkipStaleBarrier=1]: In PostSeamless (exe+0x4708AFD), skips the first blocking streaming
//     barrier ONLY on World-Partition worlds (UWorld::GetWorldPartition() != nullptr, i.e. L_Tamriel),
//     where Barrier #1 loaded ~208 cells at stale origin (0,0,0) for ~515 ms right before Reverse_Post_Seamless
//     moves the player to the real door exit and Barrier #2 (0x4899D01) immediately deletes those cells and
//     streams the real destination cells in one pass.
#include "common.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstdio>
#include <cstring>

namespace opf {
namespace {

constexpr uint32_t kTestedStamp = 0xF19077A4u;  // build 19115871

// Verified shipping RVAs
constexpr uint32_t kRvaArmOrHold        = 0x4882640;  // 10B: 48 89 5C 24 10 48 89 6C 24 18 (move first 5B only: leaf!)
constexpr uint32_t kRvaArmGate          = 0x4882730;
constexpr uint32_t kRvaLoadingStart     = 0x488C4C0;  //  6B: 48 89 5C 24 20 55 (move first 5B only: leaf!)
constexpr uint32_t kRvaEvictBlock       = 0x488C654;  // 37B through 0x488C678: [r8+B0], [rdx+18], [rdx+20]
constexpr size_t   kEvictBlockLen       = 0x488C679 - 0x488C654;  // 37 bytes
constexpr uint32_t kRvaBarrier1Call     = 0x4708AFD;  // E8 -> 0x37D5470
constexpr uint32_t kRvaBlockTarget      = 0x37D5470;
constexpr uint32_t kRvaDrainSleepCall   = 0x3770B87;  // E8 -> 0x0F5ECE0
constexpr uint32_t kRvaSleepTarget      = 0x0F5ECE0;
constexpr uint32_t kRvaFlushAsyncCall1  = 0x385D498;  // E8 -> 0x0FE6C60 inside UWorld::FlushLevelStreaming (rbx = UWorld*)
constexpr uint32_t kRvaFlushAsyncCall2  = 0x385D4D2;  // E8 -> 0x0FE6C60 inside UWorld::FlushLevelStreaming (rbx = UWorld*)
constexpr uint32_t kRvaFlushAsyncTarget = 0x0FE6C60;
constexpr uint32_t kRvaProcessAsyncLoad = 0x0FEB1B0;  // int32(bool bUseTimeLimit, bool bUseFullTimeLimit, double TimeLimit)
constexpr uint32_t kRvaUpdateStreaming  = 0x3873F60;  // UWorld::UpdateLevelStreaming(UWorld*)
constexpr uint32_t kRvaWeakSet          = 0x1125C20;  // FWeakObjectPtr::operator=(const UObject*)
constexpr uint32_t kRvaWeakGet          = 0x1126290;  // FWeakObjectPtr::Get()
constexpr uint32_t kObjFlagsOff         = 0x08;
constexpr uint32_t kRfDestroyedMask     = 0x60018000u;  // RF_BeginDestroyed | RF_FinishDestroyed | unusable bits

constexpr uint32_t kRvaGetTimerManager  = 0x38602E0;
constexpr uint32_t kRvaFindTimer        = 0x37E3150;
constexpr uint32_t kRvaClearTimer       = 0x37ED670;
constexpr uint32_t kRvaGetWorldPart     = 0x38607F0;
constexpr uint32_t kRvaWpStaticClass    = 0x3898FE0;
constexpr uint32_t kRvaGetSubsystem     = 0x37AE220;
constexpr uint32_t kRvaWpAllCompleted   = 0x38B7BF0;
constexpr uint32_t kRvaVisPending       = 0x3864220;
constexpr uint32_t kRvaAsyncLoadingPtr  = 0x8DAA2E8;
constexpr uint32_t kRvaIsPrecompiling   = 0x26FDB30;
constexpr uint32_t kRvaPsoActiveTasks   = 0x921A208;
constexpr uint32_t kRvaPsoWaitingTasks  = 0x921A210;
constexpr uint32_t kRvaStreamCollection = 0x924C970;
constexpr uint32_t kRvaPoolCvarStatic   = 0x9306EA8;
constexpr uint32_t kRvaGateVtable       = 0x7D7BD78;

constexpr uint32_t kMinQuietFramesExt   = 4;
constexpr uint32_t kMinQuietFramesInt   = 4;
constexpr double   kMinDwellExtMs       = 45.0;   // after bBA==0 && stream started && texPend==0
constexpr double   kMinDwellIntMs       = 60.0;   // small unfrozen settle floor for interiors
constexpr double   kMaxCollisionWaitMs  = 120.0;  // never hold gate past 120 ms for early Chaos prep
constexpr uint64_t kMinFreeVramBytes    = 2048ull << 20;

using ArmOrHoldFn      = void (*)(void* lcd);
using ArmGateFn        = uint64_t (*)(void* lcd);
using LoadingStartFn   = void (*)(void* lcd, int32_t fadeType);
using BlockStreamFn    = void (*)(void* engine, void* world);
using SleepFn          = void (*)(float sec);
using GetTimerMgrFn    = void* (*)(void* world);
using FindTimerFn      = uint8_t* (*)(void* timerMgr, const uint64_t* handle);
using ClearTimerFn     = void (*)(void* timerMgr, uint64_t handle);
using VoidPtrPtrFn     = void* (*)(void*);
using VoidPtrVoidFn    = void* (*)();
using BoolVoidFn       = bool (*)();
using BoolPtrFn        = bool (*)(void*);
using GetSubFn         = void* (*)(void* collection, void* cls);
using ExecIfSafeFn     = bool (*)(void* delegateInstance);
using GetIntFn         = int32_t (*)(void* cvar);
using FlushAsyncFn     = void (*)(int32_t reqId);
using ProcessAsyncFn   = int32_t (*)(bool bUseTimeLimit, bool bUseFullTimeLimit, double timeLimit);
using UpdateStreamFn   = void (*)(void* world);
using WeakSetFn        = void (*)(void* weak, const void* obj);
using WeakGetFn        = void* (*)(const void* weak);

struct State {
    bool installed = false;
    DWORD gameThreadId = 0;
    uint8_t* base = nullptr;
    uint8_t* gateVtable = nullptr;

    // Live switches
    std::atomic<bool> psoWatchdog{true};
    std::atomic<bool> readinessGate{true};
    std::atomic<bool> keepTextures{true};
    std::atomic<bool> skipStaleBarrier{true};
    std::atomic<bool> interleaveFlush{true};

    // Original callables (published before EXE writes; retained if rollback cannot prove clean disconnection)
    ArmOrHoldFn origArmOrHold = nullptr;
    ArmGateFn armGateFn = nullptr;
    LoadingStartFn origLoadingStart = nullptr;
    BlockStreamFn origBlock = nullptr;
    SleepFn origSleep = nullptr;
    FlushAsyncFn origFlushAsync = nullptr;
    ProcessAsyncFn processAsyncFn = nullptr;
    UpdateStreamFn updateStreamFn = nullptr;
    WeakSetFn weakSet = nullptr;
    WeakGetFn weakGet = nullptr;
    bool weakVerified = false;

    // Per-transition tracking (game thread only)
    uint8_t* activeLcd = nullptr;
    uint64_t activeLcdWeak = 0;
    bool activeLcdHasWeak = false;
    double armOrHoldMs = 0.0;
    double gateArmedMs = 0.0;
    double readySinceMs = 0.0;
    uint64_t activeHandle = 0;
    uint64_t triggeredHandle = 0;
    uint32_t quietFrames = 0;
    bool earlyCollisionStarted = false;
    bool earlyCollisionDone = false;
    double earlyCollisionStartMs = 0.0;
    bool psoReleasedThisLcd = false;

    // Counters
    std::atomic<uint64_t> psoReleases{0};
    std::atomic<uint64_t> gateFires{0};
    std::atomic<uint64_t> evictsSkipped{0};
    std::atomic<uint64_t> barriersSkipped{0};
    std::atomic<uint64_t> drainSleepsTightened{0};
    std::atomic<uint64_t> interleavedFlushes{0};
    std::atomic<uint64_t> interleaveSlices{0};
};
State g;

thread_local bool t_skipEvict = false;
thread_local bool t_inInterleave = false;

double QpcMs()
{
    static const double invFreqMs = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return 1000.0 / static_cast<double>(f.QuadPart);
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) * invFreqMs;
}

void WriteAbsJump(uint8_t* at, const void* target)
{
    const uint8_t jmp[6] = {0xFF, 0x25, 0, 0, 0, 0};
    memcpy(at, jmp, sizeof jmp);
    memcpy(at + sizeof jmp, &target, sizeof target);
}

struct ScopedBool {
    bool& ref;
    bool prev;
    ScopedBool(bool& r, bool val) noexcept : ref(r), prev(r) { ref = val; }
    ~ScopedBool() { ref = prev; }
};

bool PlausiblePtr(const void* p) noexcept
{
    const uintptr_t v = reinterpret_cast<uintptr_t>(p);
    return v >= 0x10000 && v < 0x7FFFFFFF0000ull && (v & 7) == 0;
}

bool TryMakeRel5(uint8_t opcode, uint8_t* site, const uint8_t* target, uint8_t out[5]) noexcept
{
    const int64_t rel = target - (site + 5);
    if (rel != static_cast<int32_t>(rel)) return false;
    out[0] = opcode;
    const int32_t r32 = static_cast<int32_t>(rel);
    memcpy(out + 1, &r32, 4);
    return true;
}

bool TryWeakSet(uint64_t* outWeak, const void* obj) noexcept
{
    if (!outWeak || !obj || !g.weakSet) return false;
    __try {
        *outWeak = 0;
        g.weakSet(outWeak, obj);
        return *outWeak != 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        *outWeak = 0;
        return false;
    }
}

void* TryWeakGet(const uint64_t* weak) noexcept
{
    if (!weak || *weak == 0 || !g.weakGet) return nullptr;
    __try {
        return g.weakGet(weak);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

bool SafeLcdFlagsAlive(const uint8_t* lcd) noexcept
{
    if (!PlausiblePtr(lcd)) return false;
    __try {
        const uint32_t flags = *reinterpret_cast<const uint32_t*>(lcd + kObjFlagsOff);
        return (flags & kRfDestroyedMask) == 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool IsActiveLcdAlive() noexcept
{
    uint8_t* const lcd = g.activeLcd;
    if (!PlausiblePtr(lcd)) return false;
    if (g.weakVerified) {
        if (!g.activeLcdHasWeak) return false;
        void* const resolved = TryWeakGet(&g.activeLcdWeak);
        if (resolved != lcd) return false;
        return SafeLcdFlagsAlive(lcd);
    }
    return SafeLcdFlagsAlive(lcd);
}

bool SafeClearPsoWaitFlag(uint8_t* lcd) noexcept
{
    if (!PlausiblePtr(lcd)) return false;
    __try {
        volatile LONG* const c0Ptr = reinterpret_cast<volatile LONG*>(lcd + 0xC0);
        return InterlockedCompareExchange(c0Ptr, 0, 1) == 1;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool IsAsyncLoadingNow() noexcept
{
    __try {
        auto* const asyncFn = *reinterpret_cast<BoolVoidFn*>(g.base + kRvaAsyncLoadingPtr);
        return asyncFn && asyncFn();
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

int32_t ReadConsiderNum(const void* worldPtr) noexcept
{
    if (!worldPtr) return 0;
    __try {
        return *reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(worldPtr) + 0xA0);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0;
    }
}

bool TryPreservePoolSize(void* lcdPtr) noexcept
{
    if (!lcdPtr) return false;
    __try {
        auto* const lcd = static_cast<uint8_t*>(lcdPtr);
        void* const cvar = *reinterpret_cast<void**>(g.base + kRvaPoolCvarStatic);
        if (!cvar) return false;
        if (lcd[0x238] == 0) {
            void** const vt = *reinterpret_cast<void***>(cvar);
            const int32_t cur = reinterpret_cast<GetIntFn>(vt[0x90 / 8])(cvar);
            if (cur > 1) {
                *reinterpret_cast<int32_t*>(lcd + 0x234) = cur;
                lcd[0x238] = 1;  // causes 0x488C58B to skip setting r.Streaming.PoolSize = 1
                return true;
            }
            return false;
        }
        // Already populated by an earlier LoadingStart call in this transition
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool HasVramHeadroom()
{
    uint64_t used = 0, budget = 0;
    if (!LatestGameVram(&used, &budget) || budget == 0 || used >= budget) return false;
    const uint64_t freeBytes = budget - used;
    return freeBytes >= kMinFreeVramBytes && used * 100 < budget * 80;
}

bool IsPsoCompletelyDone()
{
    __try {
        if (reinterpret_cast<BoolVoidFn>(g.base + kRvaIsPrecompiling)()) return false;
        const int64_t active = *reinterpret_cast<const volatile int64_t*>(g.base + kRvaPsoActiveTasks);
        const int64_t waiting = *reinterpret_cast<const volatile int64_t*>(g.base + kRvaPsoWaitingTasks);
        return active <= 0 && waiting <= 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void* LcdGetWorld(uint8_t* lcd)
{
    __try {
        void** vt = *reinterpret_cast<void***>(lcd);
        return reinterpret_cast<VoidPtrPtrFn>(vt[0x188 / 8])(lcd);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

bool IsWpReady(void* world)
{
    if (!world) return false;
    __try {
        void* const wpCls = reinterpret_cast<VoidPtrVoidFn>(g.base + kRvaWpStaticClass)();
        if (!wpCls) return false;
        void* const wpSub = reinterpret_cast<GetSubFn>(g.base + kRvaGetSubsystem)(static_cast<uint8_t*>(world) + 0x840, wpCls);
        if (!wpSub) return true;  // non-WP world (interior / city)
        return reinterpret_cast<BoolPtrFn>(g.base + kRvaWpAllCompleted)(wpSub);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool IsVisAndAsyncReady(void* world)
{
    if (!world) return false;
    __try {
        if (reinterpret_cast<BoolPtrFn>(g.base + kRvaVisPending)(world)) return false;
        auto* const asyncFn = *reinterpret_cast<BoolVoidFn*>(g.base + kRvaAsyncLoadingPtr);
        return asyncFn && !asyncFn();
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Locked scan helper: caller MUST already hold `cs`. __finally guarantees LeaveCriticalSection runs even on SEH fault.
bool ScanTextureArrayLocked(CRITICAL_SECTION* cs, const uint8_t* mgr, int* pendingOut, int* totalOut)
{
    bool ok = false;
    __try {
        int pend = 0;
        const int32_t count = *reinterpret_cast<const int32_t*>(mgr + 0x18);
        const uint8_t* const arr = *reinterpret_cast<const uint8_t* const*>(mgr + 0x10);
        if (count == 0) {
            *totalOut = 0;
            *pendingOut = 0;
            ok = true;
        } else if (arr && count > 0 && count < 200000) {
            *totalOut = count;
            for (int32_t i = 0; i < count; ++i) {
                const uint8_t* const rec = arr + static_cast<size_t>(i) * 0xD8;
                const uint8_t* const obj = *reinterpret_cast<const uint8_t* const*>(rec);
                if (!obj) continue;
                const uint64_t state = *reinterpret_cast<const uint64_t*>(obj + 0xC0);
                if (!state) continue;
                const uint8_t resMips = static_cast<uint8_t>((state >> 40) & 0xFF);
                const uint8_t reqMips = static_cast<uint8_t>((state >> 48) & 0xFF);
                if (reqMips != resMips) ++pend;
            }
            *pendingOut = pend;
            ok = (pend == 0);
        }
    } __finally {
        LeaveCriticalSection(cs);
    }
    return ok;
}

bool QueryTexturesConvergedFromMgr(const uint8_t* mgr, int* tasksOut, int* pendingOut, int* totalOut)
{
    __try {
        if (!mgr) return false;
        const int32_t tasks = *reinterpret_cast<const int32_t*>(mgr + 0x3F0);
        *tasksOut = tasks;
        if (tasks != 0) return false;
        auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(const_cast<uint8_t*>(mgr) + 0x650);
        if (!TryEnterCriticalSection(cs)) return false;
        return ScanTextureArrayLocked(cs, mgr, pendingOut, totalOut);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Exact per-asset streaming convergence check matching FRenderAssetStreamingManager::BlockTillAllRequestsFinished (0x3770AD3).
bool QueryTexturesConverged(int* tasksOut, int* pendingOut, int* totalOut)
{
    *tasksOut = -1;
    *pendingOut = -1;
    *totalOut = 0;
    const uint8_t* mgr = nullptr;
    __try {
        const uint8_t* const coll = *reinterpret_cast<const uint8_t* const*>(g.base + kRvaStreamCollection);
        if (!coll) return false;
        mgr = *reinterpret_cast<const uint8_t* const*>(coll + 0x30);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
    return QueryTexturesConvergedFromMgr(mgr, tasksOut, pendingOut, totalOut);
}

bool TryClearTimer(void* world, uint64_t* handleSlot)
{
    __try {
        if (!world || !handleSlot || *handleSlot == 0) return false;
        void* const tm = reinterpret_cast<GetTimerMgrFn>(g.base + kRvaGetTimerManager)(world);
        if (!tm) return false;
        if (reinterpret_cast<FindTimerFn>(g.base + kRvaFindTimer)(tm, handleSlot)) {
            reinterpret_cast<ClearTimerFn>(g.base + kRvaClearTimer)(tm, *handleSlot);
        }
        *handleSlot = 0;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Invokes the REAL gate timer delegate stored in FTimerManager (preserving its exact [r14+8] FadeToGameDelegate capture).
bool TryFireRealGateDelegate(void* world, uint8_t* lcd)
{
    __try {
        uint64_t* const handleSlot = reinterpret_cast<uint64_t*>(lcd + 0x240);
        if (*handleSlot == 0) return false;
        void* const tm = reinterpret_cast<GetTimerMgrFn>(g.base + kRvaGetTimerManager)(world);
        if (!tm) return false;
        uint8_t* const td = reinterpret_cast<FindTimerFn>(g.base + kRvaFindTimer)(tm, handleSlot);
        if (!td) return false;
        const int32_t sz = *reinterpret_cast<const int32_t*>(td + 0x18);
        uint8_t* const inst = *reinterpret_cast<uint8_t**>(td + 0x10);
        if (!inst || sz == 0) return false;
        void** const vt = *reinterpret_cast<void***>(inst);
        if (reinterpret_cast<uint8_t*>(vt) != g.gateVtable) return false;
        if (*reinterpret_cast<uint8_t**>(inst + 0x18) != lcd) return false;
        // Call ExecuteIfSafe (vtable + 0x60) — runs UpdateLevelStreaming + checks WP/Vis/Async + SetTimerForNextTick(FadeToGame).
        return reinterpret_cast<ExecIfSafeFn>(vt[0x60 / 8])(inst);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void CleanupEarlyCollision()
{
    if (g.earlyCollisionStarted && !g.earlyCollisionDone && PrepareCollisionActive()) {
        PrepareCollisionEnd();
    }
    g.earlyCollisionStarted = false;
    g.earlyCollisionDone = false;
    g.earlyCollisionStartMs = 0.0;
}

void ClearActiveLcd()
{
    CleanupEarlyCollision();
    g.activeLcd = nullptr;
    g.activeLcdWeak = 0;
    g.activeLcdHasWeak = false;
}

void ResetTransitionTracking(uint8_t* lcd)
{
    ClearActiveLcd();
    g.armOrHoldMs = QpcMs();
    g.gateArmedMs = 0.0;
    g.readySinceMs = 0.0;
    g.activeHandle = 0;
    g.quietFrames = 0;
    g.psoReleasedThisLcd = false;
    if (!PlausiblePtr(lcd)) return;
    if (g.weakVerified) {
        uint64_t weak = 0;
        if (!TryWeakSet(&weak, lcd) || TryWeakGet(&weak) != lcd) return;
        g.activeLcd = lcd;
        g.activeLcdWeak = weak;
        g.activeLcdHasWeak = true;
    } else if (SafeLcdFlagsAlive(lcd)) {
        g.activeLcd = lcd;
        g.activeLcdWeak = 0;
        g.activeLcdHasWeak = false;
    }
}

// ---- Hooks ----

void ArmOrHoldHook(void* lcdPtr)
{
    g.origArmOrHold(lcdPtr);
    if (!g.installed || !lcdPtr || GetCurrentThreadId() != g.gameThreadId) return;
    auto* const lcd = static_cast<uint8_t*>(lcdPtr);
    uint32_t c0 = 0;
    uint64_t t240 = 0, t248 = 0;
    __try {
        c0 = *reinterpret_cast<const uint32_t*>(lcd + 0xC0);
        t240 = *reinterpret_cast<const uint64_t*>(lcd + 0x240);
        t248 = *reinterpret_cast<const uint64_t*>(lcd + 0x248);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return;
    }
    if (c0 != 0 || t240 != 0) {
        ResetTransitionTracking(lcd);
        if (g.activeLcd == lcd && t240 != 0) {
            g.gateArmedMs = g.armOrHoldMs;
            g.activeHandle = t240;
        }
        (void)t248;
    }
}

void LoadingStartHook(void* lcdPtr, int32_t fadeType)
{
    if (!g.installed) {
        g.origLoadingStart(lcdPtr, fadeType);
        return;
    }
    bool skip = false;
    if (g.keepTextures.load(std::memory_order_relaxed) && lcdPtr && HasVramHeadroom()) {
        skip = TryPreservePoolSize(lcdPtr);
    }
    ScopedBool skipGuard(t_skipEvict, skip);
    g.origLoadingStart(lcdPtr, fadeType);
}

void MaybeEvictTextures(void* mgr, int64_t bytes)
{
    if (g.installed && t_skipEvict) {
        g.evictsSkipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!mgr) return;
    void** const vt = *reinterpret_cast<void***>(mgr);
    reinterpret_cast<void (*)(void*, int64_t)>(vt[0xB0 / 8])(mgr, bytes);
    reinterpret_cast<void (*)(void*, float)>(vt[0x18 / 8])(mgr, 0.0f);
    reinterpret_cast<void (*)(void*, float, bool)>(vt[0x20 / 8])(mgr, 0.0f, false);
}

void Barrier1Hook(void* engine, void* world)
{
    if (g.installed && g.skipStaleBarrier.load(std::memory_order_relaxed) && world) {
        void* wp = nullptr;
        __try {
            wp = reinterpret_cast<VoidPtrPtrFn>(g.base + kRvaGetWorldPart)(world);
        } __except (EXCEPTION_EXECUTE_HANDLER) {
            wp = nullptr;
        }
        if (wp) {
            g.barriersSkipped.fetch_add(1, std::memory_order_relaxed);
            Log("[loadfast] skipped stale Barrier #1 on WP world %p (Barrier #2 runs after Reverse_Post_Seamless)", world);
            return;
        }
    }
    g.origBlock(engine, world);
}

void FastDrainSleepHook(float sec)
{
    if (g.installed && g.keepTextures.load(std::memory_order_relaxed) && sec >= 0.005f) {
        g.drainSleepsTightened.fetch_add(1, std::memory_order_relaxed);
        g.origSleep(0.001f);  // 1 ms instead of 10 ms coarse poll
        return;
    }
    g.origSleep(sec);
}

// Interleave ProcessAsyncLoading(4 ms slices) with UWorld::UpdateLevelStreaming inside FlushLevelStreaming(Full),
// overlapping GameThread AddToWorld (~260 ms) with AsyncLoadingThread deserialization (~660 ms) instead of serializing them.
void InterleavedFlushHook(int32_t reqId, void* worldPtr)
{
    if (!g.installed || GetCurrentThreadId() != g.gameThreadId || reqId != -1 || !worldPtr || t_inInterleave ||
        !g.interleaveFlush.load(std::memory_order_relaxed) || !g.processAsyncFn || !g.updateStreamFn) {
        g.origFlushAsync(reqId);
        return;
    }
    if (!IsAsyncLoadingNow()) {
        g.origFlushAsync(reqId);
        return;
    }
    const int32_t considerNum = ReadConsiderNum(worldPtr);
    if (considerNum <= 0) {
        g.origFlushAsync(reqId);
        return;
    }

    ScopedBool interleaveGuard(t_inInterleave, true);
    const double t0 = QpcMs();
    double lastUpdateMs = t0;
    uint32_t slices = 0;
    uint32_t adds = 0;
    constexpr double kMaxInterleaveMs = 15000.0;
    constexpr double kUpdateIntervalMs = 4.0;
    while (IsAsyncLoadingNow()) {
        const double st0 = QpcMs();
        if (st0 - t0 >= kMaxInterleaveMs) break;
        g.processAsyncFn(true, false, 0.005);
        ++slices;
        const double st1 = QpcMs();
        if (st1 - lastUpdateMs >= kUpdateIntervalMs) {
            if (ReadConsiderNum(worldPtr) > 0) {
                g.updateStreamFn(worldPtr);
                ++adds;
            }
            lastUpdateMs = QpcMs();
        } else if (st1 - st0 < 0.25 && g.origSleep) {
            // Avoid hammering GAsyncLoader's lock while AsyncLoadingThread deserializes
            g.origSleep(0.001f);
        }
    }
    g.origFlushAsync(reqId);

    g.interleavedFlushes.fetch_add(1, std::memory_order_relaxed);
    g.interleaveSlices.fetch_add(slices, std::memory_order_relaxed);
    const double dur = QpcMs() - t0;
    if (dur >= 20.0) {
        Log("[loadfast] interleaved flush: %.1f ms (%u async slices, %u UpdateLevelStreaming passes, initialConsider=%d)",
            dur, slices, adds, considerNum);
    }
}

bool InstallLoadFastSites(uint8_t* fnArmOrHold, uint8_t* fnLoadStart, uint8_t* evictSite, uint8_t* barrier1Site,
                          uint8_t* sleepSite, uint8_t* flushSite1, uint8_t* flushSite2, uint8_t* base, bool weakOk,
                          uint8_t* weakSetFn, uint8_t* weakGetFn, const rollback::RollbackOps& ops,
                          rollback::RollbackOutcome* outRo = nullptr, uint8_t** outReg = nullptr)
{
    constexpr size_t kRegion = 0x1000;
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    uint8_t* const reg = AllocNearGame(kRegion);
    if (!reg) {
        Log("[loadfast] AllocNearGame failed: not installed");
        return false;
    }

    // Validate ALL 7 rel32 displacements BEFORE sealing memory or writing ANY EXE bytes.
    uint8_t armPatch[5], loadStartPatch[5], barrier1Patch[5], sleepPatch[5], flush1Patch[5], flush2Patch[5];
    uint8_t evictPatch[kEvictBlockLen];
    memset(evictPatch, 0x90, sizeof evictPatch);
    if (!TryMakeRel5(0xE9, fnArmOrHold, reg + 0x00, armPatch) ||
        !TryMakeRel5(0xE9, fnLoadStart, reg + 0x60, loadStartPatch) ||
        !TryMakeRel5(0xE8, evictSite, reg + 0xC0, evictPatch) ||
        !TryMakeRel5(0xE8, barrier1Site, reg + 0xE0, barrier1Patch) ||
        !TryMakeRel5(0xE8, sleepSite, reg + 0x100, sleepPatch) ||
        !TryMakeRel5(0xE8, flushSite1, reg + 0x120, flush1Patch) ||
        !TryMakeRel5(0xE8, flushSite2, reg + 0x120, flush2Patch)) {
        (void)freeFn(reg);
        Log("[loadfast] stub out of rel32 range: not installed");
        return false;
    }

    // Pure leaf, stack-invariant trampolines (ZERO RSP modification, ZERO unwind gap):
    // ArmOrHold: move ONLY first 5B (`mov [rsp+10h], rbx`) and jump back to fnArmOrHold + 5.
    WriteAbsJump(reg + 0x00, reinterpret_cast<const void*>(&ArmOrHoldHook));
    memcpy(reg + 0x20, fnArmOrHold, 5);
    WriteAbsJump(reg + 0x20 + 5, fnArmOrHold + 5);

    // LoadingStart: move ONLY first 5B (`mov [rsp+20h], rbx` — do NOT move `push rbp`!) and jump back to fnLoadStart + 5.
    WriteAbsJump(reg + 0x60, reinterpret_cast<const void*>(&LoadingStartHook));
    memcpy(reg + 0x80, fnLoadStart, 5);
    WriteAbsJump(reg + 0x80 + 5, fnLoadStart + 5);

    // Call-site leaf relays
    WriteAbsJump(reg + 0xC0, reinterpret_cast<const void*>(&MaybeEvictTextures));
    WriteAbsJump(reg + 0xE0, reinterpret_cast<const void*>(&Barrier1Hook));
    WriteAbsJump(reg + 0x100, reinterpret_cast<const void*>(&FastDrainSleepHook));
    // Interleaved flush stub: mov rdx, rbx (48 89 DA); jmp [rip+0] -> InterleavedFlushHook(reqId, world)
    reg[0x120] = 0x48;
    reg[0x121] = 0x89;
    reg[0x122] = 0xDA;
    WriteAbsJump(reg + 0x123, reinterpret_cast<const void*>(&InterleavedFlushHook));

    // Checked RX transition + instruction-cache flush before publishing ANY redirect.
    if (!rollback::SealExecMemoryOrFree(reg, kRegion, "loadfast", ops)) {
        return false;
    }

    // Publish ALL original pointers & metadata BEFORE applying the atomic patch transaction.
    g.base = base;
    g.gateVtable = base + kRvaGateVtable;
    g.gameThreadId = GetCurrentThreadId();
    g.origArmOrHold = reinterpret_cast<ArmOrHoldFn>(reg + 0x20);
    g.armGateFn = reinterpret_cast<ArmGateFn>(base + kRvaArmGate);
    g.origLoadingStart = reinterpret_cast<LoadingStartFn>(reg + 0x80);
    g.origBlock = reinterpret_cast<BlockStreamFn>(base + kRvaBlockTarget);
    g.origSleep = reinterpret_cast<SleepFn>(base + kRvaSleepTarget);
    g.origFlushAsync = reinterpret_cast<FlushAsyncFn>(base + kRvaFlushAsyncTarget);
    g.processAsyncFn = reinterpret_cast<ProcessAsyncFn>(base + kRvaProcessAsyncLoad);
    g.updateStreamFn = reinterpret_cast<UpdateStreamFn>(base + kRvaUpdateStreaming);
    g.weakSet = weakOk ? reinterpret_cast<WeakSetFn>(weakSetFn) : nullptr;
    g.weakGet = weakOk ? reinterpret_cast<WeakGetFn>(weakGetFn) : nullptr;
    g.weakVerified = weakOk;

    const rollback::PatchSite sites[7] = {
        rollback::PatchSite::MakeCode(fnArmOrHold, armPatch, sizeof armPatch),
        rollback::PatchSite::MakeCode(fnLoadStart, loadStartPatch, sizeof loadStartPatch),
        rollback::PatchSite::MakeCode(evictSite, evictPatch, sizeof evictPatch),
        rollback::PatchSite::MakeCode(barrier1Site, barrier1Patch, sizeof barrier1Patch),
        rollback::PatchSite::MakeCode(sleepSite, sleepPatch, sizeof sleepPatch),
        rollback::PatchSite::MakeCode(flushSite1, flush1Patch, sizeof flush1Patch),
        rollback::PatchSite::MakeCode(flushSite2, flush2Patch, sizeof flush2Patch),
    };
    const rollback::RollbackOutcome ro =
        rollback::ApplyPatchTransaction(sites, reg, rollback::UnwindReg{}, /*liveExposed=*/false, "loadfast", ops);
    if (outRo) *outRo = ro;
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g.origArmOrHold = nullptr;
            g.armGateFn = nullptr;
            g.origLoadingStart = nullptr;
            g.origBlock = nullptr;
            g.origSleep = nullptr;
            g.origFlushAsync = nullptr;
            g.processAsyncFn = nullptr;
            g.updateStreamFn = nullptr;
            g.weakSet = nullptr;
            g.weakGet = nullptr;
            g.weakVerified = false;
            g.gameThreadId = 0;
        }
        Log("[loadfast] code patching transaction failed at site %zu (restored=%d)", ro.failedSite, ro.allRestored ? 1 : 0);
        return false;
    }
    if (outReg) *outReg = reg;
    return true;
}

}  // namespace

bool InstallLoadFast(bool beforeGameCode)
{
    if (g.installed) return true;
    const GameModule& game = Game();
    if (!beforeGameCode || game.timeDateStamp != kTestedStamp) {
        Log("[loadfast] skipped (beforeGameCode=%d, stamp=0x%X)", beforeGameCode ? 1 : 0, game.timeDateStamp);
        return false;
    }

    uint8_t* const base         = game.base;
    uint8_t* const fnArmOrHold  = base + kRvaArmOrHold;
    uint8_t* const fnLoadStart  = base + kRvaLoadingStart;
    uint8_t* const evictSite    = base + kRvaEvictBlock;
    uint8_t* const barrier1Site = base + kRvaBarrier1Call;
    uint8_t* const sleepSite    = base + kRvaDrainSleepCall;
    uint8_t* const flushSite1   = base + kRvaFlushAsyncCall1;
    uint8_t* const flushSite2   = base + kRvaFlushAsyncCall2;

    // Exact binary verification on all 7 patched sites (including full 37-byte evict sequence and flush context bytes).
    static constexpr uint8_t pArmOrHold[10] = {0x48, 0x89, 0x5C, 0x24, 0x10, 0x48, 0x89, 0x6C, 0x24, 0x18};
    static constexpr uint8_t pLoadStart[6]  = {0x48, 0x89, 0x5C, 0x24, 0x20, 0x55};
    static constexpr uint8_t pEvictBlock[kEvictBlockLen] = {
        0x4C, 0x8B, 0x00, 0x41, 0xFF, 0x90, 0xB0, 0x00, 0x00, 0x00,
        0x48, 0x8B, 0x13, 0x0F, 0x57, 0xC9, 0x48, 0x8B, 0xCB, 0xFF, 0x52, 0x18,
        0x48, 0x8B, 0x13, 0x45, 0x33, 0xC0, 0x0F, 0x57, 0xC9, 0x48, 0x8B, 0xCB, 0xFF, 0x52, 0x20,
    };
    static constexpr uint8_t pMovEcxNeg1[5] = {0xB9, 0xFF, 0xFF, 0xFF, 0xFF};
    static constexpr uint8_t pMovRcxRbx[3]  = {0x48, 0x8B, 0xCB};

    const bool boundsOk =
        game.text.Contains(fnArmOrHold) && game.text.Contains(fnArmOrHold + sizeof pArmOrHold - 1) &&
        game.text.Contains(fnLoadStart) && game.text.Contains(fnLoadStart + sizeof pLoadStart - 1) &&
        game.text.Contains(evictSite) && game.text.Contains(evictSite + kEvictBlockLen - 1) &&
        game.text.Contains(barrier1Site) && game.text.Contains(barrier1Site + 4) &&
        game.text.Contains(sleepSite) && game.text.Contains(sleepSite + 4) &&
        game.text.Contains(flushSite1 - 5) && game.text.Contains(flushSite1 + 7) &&
        game.text.Contains(flushSite2 - 5) && game.text.Contains(flushSite2 + 7);
    if (!boundsOk ||
        memcmp(fnArmOrHold, pArmOrHold, sizeof pArmOrHold) != 0 ||
        memcmp(fnLoadStart, pLoadStart, sizeof pLoadStart) != 0 ||
        memcmp(evictSite, pEvictBlock, sizeof pEvictBlock) != 0 ||
        barrier1Site[0] != 0xE8 || RipTarget(barrier1Site, 1, 5) != base + kRvaBlockTarget ||
        sleepSite[0] != 0xE8 || RipTarget(sleepSite, 1, 5) != base + kRvaSleepTarget ||
        memcmp(flushSite1 - 5, pMovEcxNeg1, sizeof pMovEcxNeg1) != 0 ||
        flushSite1[0] != 0xE8 || RipTarget(flushSite1, 1, 5) != base + kRvaFlushAsyncTarget ||
        memcmp(flushSite1 + 5, pMovRcxRbx, sizeof pMovRcxRbx) != 0 ||
        memcmp(flushSite2 - 5, pMovEcxNeg1, sizeof pMovEcxNeg1) != 0 ||
        flushSite2[0] != 0xE8 || RipTarget(flushSite2, 1, 5) != base + kRvaFlushAsyncTarget ||
        memcmp(flushSite2 + 5, pMovRcxRbx, sizeof pMovRcxRbx) != 0) {
        Log("[loadfast] byte verification failed: not installed");
        return false;
    }

    // Verify FWeakObjectPtr::operator= (0x1125C20) and FWeakObjectPtr::Get (0x1126290) for UAF-safe activeLcd tracking.
    bool weakOk = false;
    uint8_t* const weakSetFn = base + kRvaWeakSet;
    uint8_t* const weakGetFn = base + kRvaWeakGet;
    static constexpr uint8_t pWeakSetHead[19] = {
        0x40, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0xD9, 0x48, 0x85, 0xD2, 0x74, 0x1A, 0x8B, 0x52, 0x0C, 0x89, 0x11,
    };
    static constexpr uint8_t pWeakGetHead[15] = {
        0x44, 0x8B, 0x49, 0x04, 0x45, 0x85, 0xC9, 0x74, 0x44, 0x8B, 0x01, 0x85, 0xC0, 0x78, 0x3E,
    };
    static constexpr uint8_t pWeakGetMask[9] = {0x41, 0x8B, 0x40, 0x08, 0xA9, 0x00, 0x00, 0x20, 0x30};
    if (game.text.Contains(weakSetFn) && game.text.Contains(weakSetFn + 0x20) &&
        game.text.Contains(weakGetFn) && game.text.Contains(weakGetFn + 0x4B) &&
        memcmp(weakSetFn, pWeakSetHead, sizeof pWeakSetHead) == 0 &&
        weakSetFn[0x13] == 0x48 && weakSetFn[0x14] == 0x8D && weakSetFn[0x15] == 0x0D && weakSetFn[0x1A] == 0xE8 &&
        memcmp(weakGetFn, pWeakGetHead, sizeof pWeakGetHead) == 0 &&
        weakGetFn[0x0F] == 0x3B && weakGetFn[0x10] == 0x05 &&
        weakGetFn[0x24] == 0x48 && weakGetFn[0x25] == 0x8B && weakGetFn[0x26] == 0x05 &&
        memcmp(weakGetFn + 0x3E, pWeakGetMask, sizeof pWeakGetMask) == 0) {
        uint8_t* const uobjArray = RipTarget(weakSetFn + 0x13, 3, 7);
        uint8_t* const uobjNum = RipTarget(weakGetFn + 0x0F, 2, 6);
        uint8_t* const uobjObjs = RipTarget(weakGetFn + 0x24, 3, 7);
        if (game.data.Contains(uobjArray) && uobjObjs == uobjArray + 0x10 && uobjNum == uobjArray + 0x24) {
            weakOk = true;
        }
    }
    if (!weakOk) {
        Log("[loadfast] warning: FWeakObjectPtr verification mismatch; activeLcd falls back to SEH+flags validation");
    }

    if (!InstallLoadFastSites(fnArmOrHold, fnLoadStart, evictSite, barrier1Site, sleepSite, flushSite1, flushSite2,
                              base, weakOk, weakSetFn, weakGetFn, rollback::RollbackOps{})) {
        return false;
    }

    g.installed = true;
    Log("[loadfast] installed: PSO watchdog release, readiness fade gate, VRAM-guarded texture retention, stale WP barrier skip, interleaved level-streaming flush [weakLcd=%d]",
        weakOk ? 1 : 0);
    return true;
}

void SetLoadFastConfig(bool psoWatchdog, bool readinessGate, bool keepTextures, bool skipStaleBarrier, bool interleaveFlush)
{
    g.psoWatchdog.store(psoWatchdog, std::memory_order_relaxed);
    g.readinessGate.store(readinessGate, std::memory_order_relaxed);
    g.keepTextures.store(keepTextures, std::memory_order_relaxed);
    g.skipStaleBarrier.store(skipStaleBarrier, std::memory_order_relaxed);
    g.interleaveFlush.store(interleaveFlush, std::memory_order_relaxed);
}

bool LoadFastEarlyCollisionAlreadyDone()
{
    return g.installed && g.earlyCollisionDone;
}

void LoadFastOnFadeToGame(void* lcdPtr)
{
    if (!g.installed || GetCurrentThreadId() != g.gameThreadId) return;
    if (!lcdPtr || g.activeLcd == static_cast<uint8_t*>(lcdPtr)) {
        ClearActiveLcd();
    }
}

void LoadFastFrameEnd()
{
    if (!g.installed || GetCurrentThreadId() != g.gameThreadId) return;

    if (g.activeLcd && !IsActiveLcdAlive()) {
        ClearActiveLcd();
    }

    // Keep PSO loading-screen burst synchronized on every frame (eliminates 250 ms timer lag)
    PsoPrecompileLoadingTick(g.activeLcd != nullptr);

    uint8_t* const lcd = g.activeLcd;
    if (!lcd) return;

    const double now = QpcMs();
    if (now - g.armOrHoldMs > 30000.0) {
        ClearActiveLcd();
        return;
    }

    uint32_t c0 = 0, type = 0;
    uint64_t t240 = 0, t248 = 0;
    uint8_t b9 = 0, ba = 0, frz = 0;
    __try {
        c0   = *reinterpret_cast<const uint32_t*>(lcd + 0xC0);
        type = *reinterpret_cast<const uint32_t*>(lcd + 0x20C);
        t240 = *reinterpret_cast<const uint64_t*>(lcd + 0x240);
        t248 = *reinterpret_cast<const uint64_t*>(lcd + 0x248);
        b9   = lcd[0xB9];
        ba   = lcd[0xBA];
        frz  = lcd[0x200];
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        ClearActiveLcd();
        return;
    }

    // ---- PSO watchdog release (fixes Virtuos's broken PSO completion callback at 0x488B52A) ----
    if (g.psoWatchdog.load(std::memory_order_relaxed) && c0 == 1 && t240 == 0 && !g.psoReleasedThisLcd) {
        if (IsPsoCompletelyDone()) {
            void* const world = LcdGetWorld(lcd);
            if (world && IsActiveLcdAlive() && SafeClearPsoWaitFlag(lcd)) {
                g.psoReleasedThisLcd = true;
                TryClearTimer(world, reinterpret_cast<uint64_t*>(lcd + 0x248));
                if (IsActiveLcdAlive()) {
                    g.armGateFn(lcd);
                    uint64_t armedNow = 0;
                    __try { armedNow = *reinterpret_cast<const uint64_t*>(lcd + 0x240); } __except (EXCEPTION_EXECUTE_HANDLER) {}
                    g.gateArmedMs = now;
                    g.activeHandle = armedNow;
                    g.psoReleases.fetch_add(1, std::memory_order_relaxed);
                    Log("[loadfast] released completed PSO wait after %.1f ms (bypassed stuck 5.0s watchdog; t240=%d)",
                        now - g.armOrHoldMs, armedNow != 0 ? 1 : 0);
                }
                return;  // let StreamBehindLoadingScreen run on next frame
            }
        }
        return;
    }

    // If gate cleared (FadeToGame ran!), stop tracking this transition
    if (c0 == 0 && t240 == 0) {
        ClearActiveLcd();
        return;
    }

    // Record gate arming if it happened externally (e.g. stock watchdog fired)
    if (t240 != 0 && g.activeHandle != t240) {
        CleanupEarlyCollision();
        g.activeHandle = t240;
        g.gateArmedMs = now;
        g.readySinceMs = 0.0;
        g.quietFrames = 0;
    }

    if (!g.readinessGate.load(std::memory_order_relaxed)) return;
    if (t240 == 0 || t240 == g.triggeredHandle) return;

    // ---- Quiescence-Driven Readiness Fade Gate ----
    // 1. Wait until seamless travel + Reverse_Post_Seamless + Barrier #2 are completely finished
    if (b9 != 0 || ba != 0) {
        g.quietFrames = 0;
        g.readySinceMs = 0.0;
        return;
    }

    void* const world = LcdGetWorld(lcd);
    if (!world) return;

    // 2. Engine streaming & PSO predicates
    if (!IsWpReady(world) || !IsVisAndAsyncReady(world) || !IsPsoCompletelyDone()) {
        g.quietFrames = 0;
        g.readySinceMs = 0.0;
        return;
    }

    // 3. Kick off Chaos zero-dt collision preparation EARLY (overlapped with texture streaming!)
    if (frz != 0 && CollisionPrepareEnabled() && !g.earlyCollisionStarted && !g.earlyCollisionDone) {
        if (PrepareCollisionBegin(world)) {
            g.earlyCollisionStarted = true;
            g.earlyCollisionStartMs = now;
        }
    }
    if (g.earlyCollisionStarted && !g.earlyCollisionDone) {
        if (PrepareCollisionPollComplete()) {
            g.earlyCollisionDone = true;
        }
    }

    // 4. Require StreamBehindLoadingScreen to have restored pool and completed at least 3 Update(mgr) passes
    //    (1st queues requests; 2nd+ populates RequestedMips; 3rd completes DrawBehindLoadingScreen frames).
    if (StreamBehindLoadingUpdatesFor(lcd) < 3) {
        g.quietFrames = 0;
        g.readySinceMs = 0.0;
        return;
    }

    // 5. Exact per-asset texture/mesh streaming convergence (0 pending update tasks AND 0 assets with ReqMips != ResMips)
    int texTasks = -1, texPend = -1, texTot = 0;
    if (!QueryTexturesConverged(&texTasks, &texPend, &texTot)) {
        g.quietFrames = 0;
        g.readySinceMs = 0.0;
        return;
    }

    // 6. Wait for early Chaos collision prep to finish (bounded to kMaxCollisionWaitMs so we never stall)
    if (g.earlyCollisionStarted && !g.earlyCollisionDone && (now - g.earlyCollisionStartMs) < kMaxCollisionWaitMs) {
        return;
    }

    // 7. Quiescence confirmation (consecutive quiet frames + minimal settle dwell)
    ++g.quietFrames;
    if (g.readySinceMs == 0.0) g.readySinceMs = now;
    const uint32_t needFrames = (type == 0) ? kMinQuietFramesInt : kMinQuietFramesExt;
    const double needDwell = (type == 0) ? kMinDwellIntMs : kMinDwellExtMs;
    if (g.quietFrames < needFrames || (now - g.readySinceMs) < needDwell) return;

    // 8. Invoke the engine's OWN gate delegate once! (Stock timer remains as fallback if anything declines.)
    if (!IsActiveLcdAlive()) {
        ClearActiveLcd();
        return;
    }
    g.triggeredHandle = t240;
    const bool fired = TryFireRealGateDelegate(world, lcd);
    if (fired) {
        g.gateFires.fetch_add(1, std::memory_order_relaxed);
        Log("[loadfast] readiness gate fired (type=%u, %.1f ms after arm, tex=0/%d, chaosDone=%d)",
            type, now - g.gateArmedMs, texTot, g.earlyCollisionDone ? 1 : 0);
    }
    (void)t248;
}

void LogLoadFastStats()
{
    if (!g.installed) return;
    Log("[loadfast] stats: psoReleases=%llu gateFires=%llu evictsSkipped=%llu barriersSkipped=%llu drainSleepsTightened=%llu interleavedFlushes=%llu(%llu slices)",
        static_cast<unsigned long long>(g.psoReleases.load()),
        static_cast<unsigned long long>(g.gateFires.load()),
        static_cast<unsigned long long>(g.evictsSkipped.load()),
        static_cast<unsigned long long>(g.barriersSkipped.load()),
        static_cast<unsigned long long>(g.drainSleepsTightened.load()),
        static_cast<unsigned long long>(g.interleavedFlushes.load()),
        static_cast<unsigned long long>(g.interleaveSlices.load()));
}

// ---- Self-test helpers (hardening) ----

// Proves QueryTexturesConvergedFromMgr releases CRITICAL_SECTION via __finally even if an SEH fault occurs mid-scan,
// and correctly detects converged / pending / busy / corrupt states.
bool LoadFastTestQueryCsFault()
{
    struct alignas(16) FakeMgr {
        uint8_t b[0x700]{};
    };
    struct alignas(8) FakeRec {
        uint8_t b[0xD8]{};
    };
    static_assert(sizeof(FakeRec) == 0xD8, "stride");
    struct alignas(16) FakeTex {
        uint8_t b[0x100]{};
    };
    FakeMgr mgr{};
    FakeRec recs[2]{};
    FakeTex tex0{};
    auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(mgr.b + 0x650);
    InitializeCriticalSection(cs);

    auto setMgr = [&](int32_t tasks, const void* arr, int32_t count) {
        memcpy(mgr.b + 0x3F0, &tasks, 4);
        memcpy(mgr.b + 0x10, &arr, 8);
        memcpy(mgr.b + 0x18, &count, 4);
    };

    int tasks = -1, pend = -1, tot = -1;
    // 1. Clean converged texture (resMips=8 == reqMips=8)
    const uint64_t convergedState = (uint64_t{8} << 40) | (uint64_t{8} << 48);
    memcpy(tex0.b + 0xC0, &convergedState, 8);
    const void* pTex0 = tex0.b;
    memcpy(recs[0].b, &pTex0, 8);
    setMgr(0, recs, 1);
    const bool cleanOk = QueryTexturesConvergedFromMgr(mgr.b, &tasks, &pend, &tot) && tasks == 0 && pend == 0 && tot == 1;

    // 2. Pending texture (resMips=6 != reqMips=8) -> false, pend == 1
    const uint64_t pendingState = (uint64_t{6} << 40) | (uint64_t{8} << 48);
    memcpy(tex0.b + 0xC0, &pendingState, 8);
    const bool pendOk = !QueryTexturesConvergedFromMgr(mgr.b, &tasks, &pend, &tot) && pend == 1;

    // 3. Corrupt count > 0 with null array -> fail-closed (false)
    setMgr(0, nullptr, 5);
    const bool corruptOk = !QueryTexturesConvergedFromMgr(mgr.b, &tasks, &pend, &tot);

    // 4. Faulting object pointer inside locked scan -> catches SEH and MUST release CRITICAL_SECTION!
    const void* badPtr = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1234ull));
    memcpy(recs[0].b, &badPtr, 8);
    setMgr(0, recs, 1);
    const bool faultReturnedFalse = !QueryTexturesConvergedFromMgr(mgr.b, &tasks, &pend, &tot);

    // Verify from a DIFFERENT thread that `cs` is NOT held (TryEnterCriticalSection succeeds!).
    struct CsProbe {
        CRITICAL_SECTION* cs = nullptr;
        bool acquired = false;
        static DWORD WINAPI Run(LPVOID p)
        {
            auto* const pr = static_cast<CsProbe*>(p);
            if (TryEnterCriticalSection(pr->cs)) {
                pr->acquired = true;
                LeaveCriticalSection(pr->cs);
            }
            return 0;
        }
    } probe{cs, false};
    const HANDLE th = CreateThread(nullptr, 0, &CsProbe::Run, &probe, 0, nullptr);
    bool csReleasedOk = false;
    if (th) {
        WaitForSingleObject(th, 5000);
        CloseHandle(th);
        csReleasedOk = probe.acquired;
    }
    DeleteCriticalSection(cs);
    return cleanOk && pendOk && corruptOk && faultReturnedFalse && csReleasedOk;
}

// Proves weak-object activeLcd UAF rejection, GameThread affinity enforcement, PSO SEH CAS safety, and flush RAII guard.
bool LoadFastTestHardeningUnit()
{
    const bool savedInstalled = g.installed;
    const DWORD savedGt = g.gameThreadId;
    const auto savedWeakSet = g.weakSet;
    const auto savedWeakGet = g.weakGet;
    const bool savedWeakVer = g.weakVerified;
    uint8_t* const savedLcd = g.activeLcd;
    const uint64_t savedWeak = g.activeLcdWeak;
    const bool savedHasWeak = g.activeLcdHasWeak;
    const double savedArmMs = g.armOrHoldMs, savedGateMs = g.gateArmedMs, savedReadyMs = g.readySinceMs;
    const uint64_t savedHandle = g.activeHandle;
    const uint32_t savedQuiet = g.quietFrames;
    const bool savedEarlyStart = g.earlyCollisionStarted, savedEarlyDone = g.earlyCollisionDone;
    const double savedEarlyMs = g.earlyCollisionStartMs;
    const bool savedPsoRel = g.psoReleasedThisLcd;
    const auto savedFlush = g.origFlushAsync;
    const auto savedProc = g.processAsyncFn;
    const auto savedUpd = g.updateStreamFn;
    const auto savedSleep = g.origSleep;

    struct alignas(16) FakeLcd {
        uint8_t b[0x300]{};
    };
    static FakeLcd fakeLcd;
    static bool weakAlive = true;
    static int flushFallbackCalls = 0;
    memset(&fakeLcd, 0, sizeof fakeLcd);
    weakAlive = true;
    flushFallbackCalls = 0;

    auto fakeWeakSet = +[](void* w, const void* obj) {
        const uint64_t tok = (obj == fakeLcd.b && weakAlive) ? 0x0000000100000042ull : 0ull;
        memcpy(w, &tok, 8);
    };
    auto fakeWeakGet = +[](const void* w) -> void* {
        uint64_t tok = 0;
        memcpy(&tok, w, 8);
        return (weakAlive && tok == 0x0000000100000042ull) ? fakeLcd.b : nullptr;
    };
    auto fakeOrigFlush = +[](int32_t) { ++flushFallbackCalls; };

    g.installed = true;
    g.gameThreadId = GetCurrentThreadId();
    g.weakSet = fakeWeakSet;
    g.weakGet = fakeWeakGet;
    g.weakVerified = true;
    g.origFlushAsync = fakeOrigFlush;
    g.processAsyncFn = nullptr;
    g.updateStreamFn = nullptr;
    g.origSleep = nullptr;

    // 1. Weak-pointer activeLcd tracking: live -> tracked, serial invalidated -> cleared without dereference!
    ResetTransitionTracking(fakeLcd.b);
    const bool trackedLive = (g.activeLcd == fakeLcd.b && g.activeLcdHasWeak && IsActiveLcdAlive());
    weakAlive = false;
    const bool deadDetected = !IsActiveLcdAlive();
    LoadFastFrameEnd();  // must clear g.activeLcd cleanly
    const bool clearedOnDead = (g.activeLcd == nullptr && !g.activeLcdHasWeak && g.activeLcdWeak == 0);

    // 2. GameThread affinity: non-GT thread calling LoadFastFrameEnd / LoadFastOnFadeToGame / InterleavedFlushHook
    weakAlive = true;
    ResetTransitionTracking(fakeLcd.b);
    struct GtProbe {
        static DWORD WINAPI Run(LPVOID)
        {
            LoadFastFrameEnd();
            LoadFastOnFadeToGame(fakeLcd.b);
            InterleavedFlushHook(-1, fakeLcd.b);  // must fall straight through to origFlushAsync on non-GT!
            return 0;
        }
    };
    const HANDLE th = CreateThread(nullptr, 0, &GtProbe::Run, nullptr, 0, nullptr);
    if (th) {
        WaitForSingleObject(th, 5000);
        CloseHandle(th);
    }
    const bool gtAffinityOk = (g.activeLcd == fakeLcd.b && flushFallbackCalls == 1);

    // 3. PSO SEH CAS helper: clears 1->0 on valid pointer, returns false on 0, catches fault on PAGE_NOACCESS page!
    LONG one = 1;
    memcpy(fakeLcd.b + 0xC0, &one, sizeof one);
    const bool cas1 = SafeClearPsoWaitFlag(fakeLcd.b);
    const bool cas2 = !SafeClearPsoWaitFlag(fakeLcd.b);
    void* const noAccess = VirtualAlloc(nullptr, 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
    const bool casFault = noAccess && !SafeClearPsoWaitFlag(static_cast<uint8_t*>(noAccess));
    if (noAccess) VirtualFree(noAccess, 0, MEM_RELEASE);

    // 4. ScopedBool RAII restores flag across nested scope
    t_inInterleave = false;
    {
        ScopedBool guard(t_inInterleave, true);
        (void)guard;
    }
    const bool raiiOk = !t_inInterleave;

    // Restore state
    g.installed = savedInstalled;
    g.gameThreadId = savedGt;
    g.weakSet = savedWeakSet;
    g.weakGet = savedWeakGet;
    g.weakVerified = savedWeakVer;
    g.activeLcd = savedLcd;
    g.activeLcdWeak = savedWeak;
    g.activeLcdHasWeak = savedHasWeak;
    g.armOrHoldMs = savedArmMs;
    g.gateArmedMs = savedGateMs;
    g.readySinceMs = savedReadyMs;
    g.activeHandle = savedHandle;
    g.quietFrames = savedQuiet;
    g.earlyCollisionStarted = savedEarlyStart;
    g.earlyCollisionDone = savedEarlyDone;
    g.earlyCollisionStartMs = savedEarlyMs;
    g.psoReleasedThisLcd = savedPsoRel;
    g.origFlushAsync = savedFlush;
    g.processAsyncFn = savedProc;
    g.updateStreamFn = savedUpd;
    g.origSleep = savedSleep;
    return trackedLive && deadDetected && clearedOnDead && gtAffinityOk && cas1 && cas2 && casFault && raiiOk;
}

// Exercises the real 7-site InstallLoadFastSites transaction on a private near-game buffer:
//   1. RX VirtualProtect & FlushInstructionCache failures abort before any write, free reg, and leave originals null.
//   2. Failure with 2 torn bytes at site 7 rolls back ALL 7 sites (including all 37 bytes of evictSite), frees reg, clears originals.
//   3. Partial tear at site 3 (evictSite) + failed restore triggers onTornInstruction and retains reg + originals.
//   4. Clean 7-site install writes 5-byte leaf trampolines (push rbp untouched) and 37-byte evict call+NOP sled.
const char* LoadFastTestInstallTransaction()
{
    const auto savedBase = g.base;
    const auto savedGateVt = g.gateVtable;
    const auto savedGt = g.gameThreadId;
    const auto savedArm = g.origArmOrHold;
    const auto savedArmGate = g.armGateFn;
    const auto savedStart = g.origLoadingStart;
    const auto savedBlock = g.origBlock;
    const auto savedSleep = g.origSleep;
    const auto savedFlush = g.origFlushAsync;
    const auto savedProc = g.processAsyncFn;
    const auto savedUpd = g.updateStreamFn;
    const auto savedWSet = g.weakSet;
    const auto savedWGet = g.weakGet;
    const auto savedWVer = g.weakVerified;

    struct LfMock {
        bool failProtect = false;
        bool failFlush = false;
        int failWriteAt = 0;
        size_t tearBytes = 0;
        bool failRestore = false;
        int writeCalls = 0;
        int freeCalls = 0;
        int tornCalls = 0;
    };
    static LfMock* s_m = nullptr;
    auto protFn = +[](void* a, size_t sz, DWORD p, DWORD* old) -> BOOL {
        if (s_m && s_m->failProtect) return FALSE;
        return VirtualProtect(a, sz, p, old);
    };
    auto flushFn = +[](HANDLE h, const void* a, size_t sz) -> BOOL {
        if (s_m && s_m->failFlush) return FALSE;
        return FlushInstructionCache(h, a, sz);
    };
    auto freeFn = +[](void* b) -> BOOL {
        if (s_m) ++s_m->freeCalls;
        return FreeOwnCode(b);
    };
    auto tornFn = +[](const char*, const void*, size_t, void*) {
        if (s_m) ++s_m->tornCalls;
    };
    auto writeFn = +[](void* at, std::span<const uint8_t> bytes) -> bool {
        const int n = s_m ? ++s_m->writeCalls : 0;
        if (s_m && s_m->failWriteAt > 0 && n == s_m->failWriteAt) {
            const size_t t = s_m->tearBytes < bytes.size() ? s_m->tearBytes : bytes.size();
            if (t > 0) memcpy(at, bytes.data(), t);
            return false;
        }
        if (s_m && s_m->failWriteAt > 0 && n > s_m->failWriteAt && s_m->failRestore) return false;
        memcpy(at, bytes.data(), bytes.size());
        return true;
    };

    uint8_t* const fakeExe = AllocNearGame(0x1000);
    if (!fakeExe) return "loadfast tx: alloc fakeExe failed";

    static constexpr uint8_t pArmOrHold[10] = {0x48, 0x89, 0x5C, 0x24, 0x10, 0x48, 0x89, 0x6C, 0x24, 0x18};
    static constexpr uint8_t pLoadStart[6]  = {0x48, 0x89, 0x5C, 0x24, 0x20, 0x55};
    static constexpr uint8_t pEvictBlock[kEvictBlockLen] = {
        0x4C, 0x8B, 0x00, 0x41, 0xFF, 0x90, 0xB0, 0x00, 0x00, 0x00,
        0x48, 0x8B, 0x13, 0x0F, 0x57, 0xC9, 0x48, 0x8B, 0xCB, 0xFF, 0x52, 0x18,
        0x48, 0x8B, 0x13, 0x45, 0x33, 0xC0, 0x0F, 0x57, 0xC9, 0x48, 0x8B, 0xCB, 0xFF, 0x52, 0x20,
    };
    static constexpr uint8_t pCall[5] = {0xE8, 0x11, 0x22, 0x33, 0x00};

    uint8_t* const sArm = fakeExe + 0x000;
    uint8_t* const sStart = fakeExe + 0x040;
    uint8_t* const sEvict = fakeExe + 0x080;
    uint8_t* const sBar = fakeExe + 0x100;
    uint8_t* const sSleep = fakeExe + 0x140;
    uint8_t* const sF1 = fakeExe + 0x180;
    uint8_t* const sF2 = fakeExe + 0x1C0;

    auto resetSites = [&]() {
        memcpy(sArm, pArmOrHold, sizeof pArmOrHold);
        memcpy(sStart, pLoadStart, sizeof pLoadStart);
        memcpy(sEvict, pEvictBlock, sizeof pEvictBlock);
        memcpy(sBar, pCall, 5);
        memcpy(sSleep, pCall, 5);
        memcpy(sF1, pCall, 5);
        memcpy(sF2, pCall, 5);
        g.origArmOrHold = nullptr;
        g.origLoadingStart = nullptr;
        g.origFlushAsync = nullptr;
    };
    auto sitesStock = [&]() {
        return memcmp(sArm, pArmOrHold, sizeof pArmOrHold) == 0 &&
               memcmp(sStart, pLoadStart, sizeof pLoadStart) == 0 &&
               memcmp(sEvict, pEvictBlock, sizeof pEvictBlock) == 0 &&
               memcmp(sBar, pCall, 5) == 0 && memcmp(sSleep, pCall, 5) == 0 &&
               memcmp(sF1, pCall, 5) == 0 && memcmp(sF2, pCall, 5) == 0;
    };

    const char* fail = nullptr;

    // 1. RX protect & flush failure abort before any write or original publication
    for (int mode = 0; mode < 2 && !fail; ++mode) {
        resetSites();
        LfMock m{};
        m.failProtect = (mode == 0);
        m.failFlush = (mode == 1);
        s_m = &m;
        rollback::RollbackOps ops{};
        ops.protectMem = protFn;
        ops.flushCache = flushFn;
        ops.freeCode = freeFn;
        ops.writeCode = writeFn;
        ops.onTornInstruction = tornFn;
        const bool ok = InstallLoadFastSites(sArm, sStart, sEvict, sBar, sSleep, sF1, sF2, fakeExe, false, nullptr, nullptr, ops);
        s_m = nullptr;
        if (ok || !sitesStock() || m.writeCalls != 0 || m.freeCalls != 1 || g.origArmOrHold != nullptr || m.tornCalls != 0)
            fail = "loadfast tx: RX/flush failure must abort before EXE write, free reg, and leave originals null";
    }

    // 2. Failure at site 7 with 2 torn bytes restores ALL 7 sites (including 37B evictSite), frees reg, clears originals
    if (!fail) {
        resetSites();
        LfMock m{};
        m.failWriteAt = 7;
        m.tearBytes = 2;
        s_m = &m;
        rollback::RollbackOps ops{};
        ops.freeCode = freeFn;
        ops.writeCode = writeFn;
        ops.onTornInstruction = tornFn;
        rollback::RollbackOutcome ro{};
        const bool ok = InstallLoadFastSites(sArm, sStart, sEvict, sBar, sSleep, sF1, sF2, fakeExe, false, nullptr, nullptr, ops, &ro);
        s_m = nullptr;
        if (ok || !sitesStock() || ro.failedSite != 6 || ro.attemptedSites != 7 || !ro.allRestored ||
            !ro.codeFreed || !ro.canClearOriginals || m.freeCalls != 1 || m.tornCalls != 0 || g.origArmOrHold != nullptr)
            fail = "loadfast tx: site 7 failure must roll back all 7 sites cleanly, free reg, and clear originals";
    }

    // 3. Partial tear at site 3 (evictSite) + failed restore triggers onTornInstruction and retains reg + originals
    if (!fail) {
        resetSites();
        LfMock m{};
        m.failWriteAt = 3;
        m.tearBytes = 4;
        m.failRestore = true;
        s_m = &m;
        rollback::RollbackOps ops{};
        ops.freeCode = freeFn;
        ops.writeCode = writeFn;
        ops.onTornInstruction = tornFn;
        rollback::RollbackOutcome ro{};
        const bool ok = InstallLoadFastSites(sArm, sStart, sEvict, sBar, sSleep, sF1, sF2, fakeExe, false, nullptr, nullptr, ops, &ro);
        s_m = nullptr;
        if (ok || ro.allRestored || !ro.tornInstruction || m.tornCalls != 1 || m.freeCalls != 0 || g.origArmOrHold == nullptr)
            fail = "loadfast tx: unrepairable torn evictSite must invoke onTornInstruction and retain reg/originals";
        if (g.origArmOrHold) FreeOwnCode(reinterpret_cast<uint8_t*>(g.origArmOrHold) - 0x20);
    }

    // 4. Clean 7-site install verifies 5-byte leaf trampolines (push rbp untouched) & 37B evict call+NOP sled
    if (!fail) {
        resetSites();
        LfMock m{};
        s_m = &m;
        rollback::RollbackOps ops{};
        ops.freeCode = freeFn;
        ops.writeCode = writeFn;
        ops.onTornInstruction = tornFn;
        uint8_t* reg = nullptr;
        rollback::RollbackOutcome ro{};
        const bool ok = InstallLoadFastSites(sArm, sStart, sEvict, sBar, sSleep, sF1, sF2, fakeExe, false, nullptr, nullptr, ops, &ro, &reg);
        s_m = nullptr;
        bool nopsOk = (sEvict[0] == 0xE8);
        for (size_t i = 5; i < kEvictBlockLen; ++i) nopsOk = nopsOk && (sEvict[i] == 0x90);
        const bool leafTrampsOk = reg && memcmp(reg + 0x20, pArmOrHold, 5) == 0 && memcmp(reg + 0x80, pLoadStart, 5) == 0 &&
                                  sStart[5] == 0x55;  // push rbp remains untouched in game code
        if (!ok || !ro.applied || !nopsOk || !leafTrampsOk || m.tornCalls != 0)
            fail = "loadfast tx: clean 7-site install did not produce expected leaf trampolines and 37-byte evict patch";
        if (reg) FreeOwnCode(reg);
    }

    FreeOwnCode(fakeExe);
    g.base = savedBase;
    g.gateVtable = savedGateVt;
    g.gameThreadId = savedGt;
    g.origArmOrHold = savedArm;
    g.armGateFn = savedArmGate;
    g.origLoadingStart = savedStart;
    g.origBlock = savedBlock;
    g.origSleep = savedSleep;
    g.origFlushAsync = savedFlush;
    g.processAsyncFn = savedProc;
    g.updateStreamFn = savedUpd;
    g.weakSet = savedWSet;
    g.weakGet = savedWGet;
    g.weakVerified = savedWVer;
    return fail;
}

}  // namespace opf
