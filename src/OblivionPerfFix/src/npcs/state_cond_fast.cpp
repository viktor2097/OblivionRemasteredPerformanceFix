// StateCondFast:
// Eliminates UObject::FindFunctionChecked + UObject::ProcessEvent + FFrame + execCheckCondition reflection
// overhead on Altar's per-frame NPC StateMachine transitions (UVStateBase::GetNextState exe+0x459A630 and
// FVStateConditionList::Check exe+0x459A2F0 — ~592 ms/23.7s = 5.7% of active GameThread CPU in Vanilla).
//
// v2 upgrades:
//  1. 2-way set-associative 512x2 = 1024-slot class cache (32 B/slot -> BOTH ways fit in ONE 64 B cache line),
//     eliminating direct-mapped slot collisions (~31k/min -> ~50 once per session).
//  2. __forceinline zero-frame hot path + __declspec(noinline) cold miss / Blueprint / verify paths (eliminates
//     168-byte stack frame, __security_cookie, and 9 callee-saved register spills on every condition check).
//  3. Hooks UVStateBase::GetNextState (6 .rdata vtable slots) to inline FVStateConditionList::Check and prefetch
//     upcoming transitions' condition arrays and UVStateCondition* objects, hiding L3/DRAM pointer-chase stalls.
// Live modes ([Fixes] StateCondFast): 0 = stock, 1 = fast (default), 2 = live verify vs ProcessEvent.
#include "common.h"
#include "../core/rollback_safe.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace opf {
namespace {

// FVStateConditionList::Check (build 19115871 exe+0x459A2F0)
constexpr char kCheckSig[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 41 56 41 57 48 83 EC 40 "
    "83 79 10 01 4C 8B FA 48 8B E9 0F 8C C1 00 00 00 48 8B 59 08 4C 63 71 10";

// UVStateBase::GetNextState (build 19115871 exe+0x459A630)
constexpr char kGetNextStateSig[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 20 "
    "48 8B 79 60 48 8B F1 48 63 41 68 48 8D 2C 40 48 C1 E5 04 48 03 EF";

// UVStateCondition::execCheckCondition exact prologue/vcall/epilogue verification (no global .text scan needed!)
constexpr uint8_t kExecPrologue[38] = {
    0x48, 0x89, 0x5C, 0x24, 0x10, 0x48, 0x89, 0x74, 0x24, 0x18, 0x48, 0x89, 0x7C, 0x24, 0x20, 0x41,
    0x56, 0x48, 0x83, 0xEC, 0x20, 0x33, 0xFF, 0x4D, 0x8B, 0xF0, 0x48, 0x89, 0x7C, 0x24, 0x30, 0x48,
    0x8B, 0xDA, 0x48, 0x8B, 0xF1, 0xE8
};
constexpr uint8_t kExecVcall2C0[6] = {0xFF, 0x90, 0xC0, 0x02, 0x00, 0x00};
constexpr uint8_t kExecEpilogue[10] = {0x41, 0x88, 0x06, 0x48, 0x83, 0xC4, 0x20, 0x41, 0x5E, 0xC3};

inline bool IsNativeExecCheckCondition(const uint8_t* fn)
{
    const Section& text = Game().text;
    if (!fn || fn < text.begin || fn + 0x9B > text.end) return false;
    return memcmp(fn, kExecPrologue, sizeof(kExecPrologue)) == 0 &&
           memcmp(fn + 0x7C, kExecVcall2C0, sizeof(kExecVcall2C0)) == 0 &&
           memcmp(fn + 0x91, kExecEpilogue, sizeof(kExecEpilogue)) == 0;
}

// UObject::ProcessEvent (exe+0x10F3EA0)
constexpr char kProcessEventSig[] =
    "40 55 56 57 41 54 41 55 41 56 41 57 48 81 EC 10 01 00 00 48 8D 6C 24 30 "
    "48 89 9D 38 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C5 48 89 85 D0 00 00 00 "
    "4D 8B E0 48 8B F2 4C 8B F9";

using CheckListFn     = uint8_t (*)(const uint8_t* list, const void* state);
using GetNextStateFn  = void* (*)(uint8_t* state);
using CanEnterFn      = uint8_t (*)(uint8_t* nextState, const void* curState);
using FindFuncChkFn   = uint8_t* (*)(uint8_t* obj, uint64_t fname);
using FindClassFuncFn = uint8_t* (*)(const uint8_t* uclass, uint64_t fname, int32_t includeSuper);
using ProcessEventFn  = void (*)(uint8_t* obj, uint8_t* ufunc, void* parms);
using CheckImplFn     = uint8_t (*)(uint8_t* cond, const void* state);

CheckListFn     g_origCheck = nullptr;
GetNextStateFn  g_origGetNextState = nullptr;
FindFuncChkFn   g_findFuncChecked = nullptr;
FindClassFuncFn g_findClassFunc = nullptr;
const uint64_t* g_checkCondNamePtr = nullptr;
const void*     g_uobjectProcessEvent = nullptr;
uint8_t*        g_relay = nullptr;
bool            g_installed = false;
std::atomic<int> g_mode{1};

std::atomic<uint64_t> s_lists{0}, s_direct{0}, s_bp{0}, s_null{0}, s_destroyed{0}, s_cacheMiss{0};
std::atomic<uint64_t> s_verified{0}, s_mismatch{0}, s_gnsCalls{0};
std::atomic<uint32_t> s_bpDiagLogged{0};

struct ClassCacheSlot {
    const uint8_t* cls = nullptr;
    uint32_t       internalIndex = 0;
    uint8_t        directNative = 0;
    uint8_t        pad[3]{};
    uint64_t       fname = 0;
    uint8_t*       fn = nullptr;
};
static_assert(sizeof(ClassCacheSlot) == 32, "2 ways must fit in one 64-byte cache line");

struct alignas(64) ClassCacheSet {
    ClassCacheSlot way[2];
};
static_assert(sizeof(ClassCacheSet) == 64, "ClassCacheSet must be exactly 64 bytes");

constexpr size_t kCacheSets = 512;  // 512 sets x 2 ways = 1024 slots (32 KiB L1D-friendly)
constexpr size_t kCacheMask = kCacheSets - 1;

struct TlsState {
    ClassCacheSet sets[kCacheSets]{};
    uint8_t       replaceWay[kCacheSets]{};
    uint64_t lists = 0, direct = 0, bp = 0, nulls = 0, destroyed = 0, miss = 0, gns = 0;
    uint32_t flushCtr = 0;

    __declspec(noinline) void Flush()
    {
        if (lists) { s_lists.fetch_add(lists, std::memory_order_relaxed); lists = 0; }
        if (direct) { s_direct.fetch_add(direct, std::memory_order_relaxed); direct = 0; }
        if (bp) { s_bp.fetch_add(bp, std::memory_order_relaxed); bp = 0; }
        if (nulls) { s_null.fetch_add(nulls, std::memory_order_relaxed); nulls = 0; }
        if (destroyed) { s_destroyed.fetch_add(destroyed, std::memory_order_relaxed); destroyed = 0; }
        if (miss) { s_cacheMiss.fetch_add(miss, std::memory_order_relaxed); miss = 0; }
        if (gns) { s_gnsCalls.fetch_add(gns, std::memory_order_relaxed); gns = 0; }
        flushCtr = 0;
    }
    ~TlsState() { Flush(); }
};

inline TlsState& Tls()
{
    thread_local TlsState t;
    return t;
}

inline uint32_t U32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
inline int32_t  I32(const uint8_t* p) { int32_t v; memcpy(&v, p, 4); return v; }
inline uint64_t U64(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }
inline uint8_t* Ptr(const uint8_t* p) { uint8_t* v; memcpy(&v, p, 8); return v; }

struct CheckParms {
    const void* state;
    uint8_t     ret;
    uint8_t     pad[7];
};

__declspec(noinline) ClassCacheSlot* ResolveClassSlow(
    uint8_t* cond, const uint8_t* cls, uint32_t clsIdx, uint64_t clsName, size_t setIdx, TlsState& tls)
{
    ++tls.miss;
    const uint64_t fname = *g_checkCondNamePtr;
    uint8_t* fn = g_findClassFunc(cls, fname, 1);
    if (!fn) fn = g_findFuncChecked(cond, fname);
    uint8_t directNative = 0;
    if (fn) {
        const uint32_t fflags = U32(fn + 0xB0);
        const int32_t scriptNum = I32(fn + 0x68);
        const uint8_t* evGraph = Ptr(fn + 0xC8);
        const uint8_t* nativeFunc = Ptr(fn + 0xD8);
        auto** vt = *reinterpret_cast<void***>(cond);
        const bool flagsOk = (fflags & 0x00008440u) == 0x00000400u;
        const bool execOk = IsNativeExecCheckCondition(nativeFunc);
        const bool peOk = vt && vt[0x268 / 8] == g_uobjectProcessEvent;
        if (flagsOk && scriptNum == 0 && evGraph == nullptr && execOk && peOk) {
            directNative = 1;
        } else if (s_bpDiagLogged.load(std::memory_order_relaxed) < 8u) {
            const uint32_t n = s_bpDiagLogged.fetch_add(1, std::memory_order_relaxed);
            if (n < 8u) {
                Log("[statecond] bp-class #%u: fflags=0x%X scriptNum=%d evGraph=%d execOk=%d peOk=%d",
                    n + 1u, fflags, scriptNum, evGraph != nullptr ? 1 : 0, execOk ? 1 : 0, peOk ? 1 : 0);
            }
        }
    }
    ClassCacheSet& set = tls.sets[setIdx];
    uint8_t w = 0;
    if (set.way[0].cls == nullptr) w = 0;
    else if (set.way[1].cls == nullptr) w = 1;
    else { w = tls.replaceWay[setIdx] & 1u; tls.replaceWay[setIdx] = w ^ 1u; }
    ClassCacheSlot& dst = set.way[w];
    dst.cls = cls;
    dst.internalIndex = clsIdx;
    dst.fname = clsName;
    dst.fn = fn;
    dst.directNative = directNative;
    return &dst;
}

__declspec(noinline) bool EvalBlueprintOrVerifySlow(
    uint8_t* cond, const uint8_t* cls, uint8_t* fn, uint8_t directNative, uint8_t negate,
    const void* state, TlsState& tls)
{
    if (directNative) {
        // mode == 2 live verification
        const uint32_t objFlags = U32(cond + 0x08);
        uint8_t raw = 0;
        if ((objFlags & 0x60000000u) != 0u) {
            ++tls.destroyed;
            raw = 0;
        } else {
            auto** vt = *reinterpret_cast<void***>(cond);
            raw = reinterpret_cast<CheckImplFn>(vt[0x2C0 / 8])(cond, state);
        }
        if (fn) {
            CheckParms p{state, 0, {}};
            auto** vt = *reinterpret_cast<void***>(cond);
            reinterpret_cast<ProcessEventFn>(vt[0x268 / 8])(cond, fn, &p);
            const uint64_t v = s_verified.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((raw != 0) != (p.ret != 0)) {
                const uint64_t m = s_mismatch.fetch_add(1, std::memory_order_relaxed) + 1;
                if (m <= 5) {
                    Log("[statecond] VERIFY MISMATCH #%llu (after %llu): direct=%u pe=%u cls=%p flags=0x%X",
                        m, v, raw, p.ret, cls, objFlags);
                }
            }
            raw = p.ret;
        }
        return negate ? (raw == 0) : (raw != 0);
    }

    ++tls.bp;
    CheckParms p{state, 0, {}};
    if (fn) {
        auto** vt = *reinterpret_cast<void***>(cond);
        reinterpret_cast<ProcessEventFn>(vt[0x268 / 8])(cond, fn, &p);
    }
    return negate ? (p.ret == 0) : (p.ret != 0);
}

__forceinline bool EvalOneFast(const uint8_t* entry, const void* state, int mode, TlsState& tls)
{
    uint8_t* const cond = Ptr(entry + 0x08);
    if (!cond) {
        ++tls.nulls;
        return false;
    }
    const uint8_t* const cls = Ptr(cond + 0x10);
    if (!cls) {
        ++tls.nulls;
        return false;
    }
    const uint8_t negate = entry[0x00];
    const uint32_t clsIdx = U32(cls + 0x0C);
    const uint64_t clsName = U64(cls + 0x18);
    // Mix upper and lower bits of cls pointer cleanly into 9-bit set index (0..511)
    const uint64_t k = reinterpret_cast<uintptr_t>(cls) >> 6;
    const size_t setIdx = static_cast<size_t>((k ^ (k >> 9) ^ (k >> 18)) * 11400714819323198485ull >> 55) & kCacheMask;
    ClassCacheSet& set = tls.sets[setIdx];

    const ClassCacheSlot* hit = nullptr;
    if (set.way[0].cls == cls && set.way[0].internalIndex == clsIdx && set.way[0].fname == clsName) {
        hit = &set.way[0];
    } else if (set.way[1].cls == cls && set.way[1].internalIndex == clsIdx && set.way[1].fname == clsName) {
        hit = &set.way[1];
    } else {
        hit = ResolveClassSlow(cond, cls, clsIdx, clsName, setIdx, tls);
    }

    if (hit->directNative && mode == 1) {
        ++tls.direct;
        const uint32_t objFlags = U32(cond + 0x08);
        uint8_t raw = 0;
        if ((objFlags & 0x60000000u) == 0u) {
            auto** vt = *reinterpret_cast<void***>(cond);
            raw = reinterpret_cast<CheckImplFn>(vt[0x2C0 / 8])(cond, state);
        } else {
            ++tls.destroyed;
        }
        return negate ? (raw == 0) : (raw != 0);
    }
    return EvalBlueprintOrVerifySlow(cond, cls, hit->fn, hit->directNative, negate, state, tls);
}

__forceinline uint8_t CheckListFast(const uint8_t* list, const void* state, int mode, TlsState& tls)
{
    const int32_t num = I32(list + 0x10);
    if (num < 1) return 1;

    ++tls.lists;
    const uint8_t op = list[0x00];
    const uint8_t* const data = Ptr(list + 0x08);
    if (op == 0) {
        for (int32_t i = 0; i < num; ++i) {
            if (i + 1 < num) {
                const uint8_t* nextCond = Ptr(data + static_cast<size_t>(i + 1) * 0x10u + 0x08);
                if (nextCond) _mm_prefetch(reinterpret_cast<const char*>(nextCond), _MM_HINT_T0);
            }
            if (!EvalOneFast(data + static_cast<size_t>(i) * 0x10u, state, mode, tls)) return 0;
        }
        return 1;
    }
    if (op == 1) {
        for (int32_t i = 0; i < num; ++i) {
            if (i + 1 < num) {
                const uint8_t* nextCond = Ptr(data + static_cast<size_t>(i + 1) * 0x10u + 0x08);
                if (nextCond) _mm_prefetch(reinterpret_cast<const char*>(nextCond), _MM_HINT_T0);
            }
            if (EvalOneFast(data + static_cast<size_t>(i) * 0x10u, state, mode, tls)) return 1;
        }
        return 0;
    }
    return 0;
}

uint8_t HookCheckConditionList(const uint8_t* list, const void* state)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode == 0 || !list) {
        return g_origCheck(list, state);
    }
    TlsState& tls = Tls();
    if (++tls.flushCtr >= 4096u) tls.Flush();
    return CheckListFast(list, state, mode, tls);
}

// Hook for UVStateBase::GetNextState (exe+0x459A630): exact transition loop with lookahead prefetching
// of the next transition's condition array and first UVStateCondition* object.
void* HookGetNextState(uint8_t* state)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode == 0 || !state) {
        return g_origGetNextState(state);
    }
    const int32_t count = I32(state + 0x68);
    if (count <= 0) return nullptr;
    const uint8_t* const trBase = Ptr(state + 0x60);
    if (!trBase) return nullptr;

    TlsState& tls = Tls();
    ++tls.gns;
    if (++tls.flushCtr >= 4096u) tls.Flush();

    // Prefetch the first up to 3 transitions' condition TArray headers & first cond pointers
    const int32_t preN = count < 3 ? count : 3;
    for (int32_t p = 0; p < preN; ++p) {
        const uint8_t* const trP = trBase + static_cast<size_t>(p) * 0x30u;
        if (I32(trP + 0x20) > 0) {
            const uint8_t* const arr = Ptr(trP + 0x18);
            if (arr) _mm_prefetch(reinterpret_cast<const char*>(arr), _MM_HINT_T0);
        }
    }

    for (int32_t i = 0; i < count; ++i) {
        const uint8_t* const tr = trBase + static_cast<size_t>(i) * 0x30u;
        // Prefetch next transition's first UVStateCondition* object while evaluating transition i
        if (i + 1 < count) {
            const uint8_t* const trNext = tr + 0x30u;
            if (I32(trNext + 0x20) > 0) {
                const uint8_t* const arrNext = Ptr(trNext + 0x18);
                if (arrNext) {
                    const uint8_t* const condNext = Ptr(arrNext + 0x08);
                    if (condNext) _mm_prefetch(reinterpret_cast<const char*>(condNext), _MM_HINT_T0);
                }
            }
            if (i + 2 < count) {
                const uint8_t* const tr2 = tr + 0x60u;
                if (I32(tr2 + 0x20) > 0) {
                    const uint8_t* const arr2 = Ptr(tr2 + 0x18);
                    if (arr2) _mm_prefetch(reinterpret_cast<const char*>(arr2), _MM_HINT_T0);
                }
            }
        }

        const uint8_t trMode = tr[0x08];
        const uint8_t* const condList = tr + 0x10u;
        uint8_t* const nextState = Ptr(tr + 0x28u);

        if (trMode == 0) {
            // CheckList AND nextState->CanEnter(state)
            if (CheckListFast(condList, state, mode, tls)) {
                if (nextState) {
                    auto** vt = *reinterpret_cast<void***>(nextState);
                    if (reinterpret_cast<CanEnterFn>(vt[0x2F8 / 8])(nextState, state)) return nextState;
                }
            }
        } else if (trMode == 1) {
            // CheckList OR nextState->CanEnter(state)
            if (CheckListFast(condList, state, mode, tls)) return nextState;
            if (nextState) {
                auto** vt = *reinterpret_cast<void***>(nextState);
                if (reinterpret_cast<CanEnterFn>(vt[0x2F8 / 8])(nextState, state)) return nextState;
            }
        } else if (trMode == 2) {
            // CheckList only
            if (CheckListFast(condList, state, mode, tls)) return nextState;
        }
    }
    return nullptr;
}

}  // namespace

bool InstallStateCondFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) return false;

    const GameModule& game = Game();
    const auto chkHits = FindAll(game.text, ParsePattern(kCheckSig));
    const auto peHits = FindAll(game.text, ParsePattern(kProcessEventSig));
    if (chkHits.size() != 1 || peHits.size() != 1) {
        Log("[statecond] signature mismatch (chk=%zu pe=%zu): unavailable",
            chkHits.size(), peHits.size());
        return false;
    }
    uint8_t* const chkFn = chkHits[0];
    uint8_t* const peFn = peHits[0];

    // Resolve GCheckConditionName at chkFn+0x5C (`48 8B 15 rel32`) and FindFunctionChecked at chkFn+0x76 (`E8 rel32`)
    if (chkFn + 0x80 > game.text.end ||
        chkFn[0x5C] != 0x48 || chkFn[0x5D] != 0x8B || chkFn[0x5E] != 0x15 ||
        chkFn[0x76] != 0xE8) {
        Log("[statecond] FVStateConditionList::Check layout mismatch: unavailable");
        return false;
    }
    uint8_t* const namePtr = RipTarget(chkFn + 0x5C, 3, 7);
    uint8_t* const findChkFn = RipTarget(chkFn + 0x76, 1, 5);
    if (!game.text.Contains(findChkFn) || findChkFn + 0x22 > game.text.end || findChkFn[0x1C] != 0xE8) {
        Log("[statecond] FindFunctionChecked layout mismatch: unavailable");
        return false;
    }
    uint8_t* const findClsFn = RipTarget(findChkFn + 0x1C, 1, 5);
    if (!game.text.Contains(findClsFn)) {
        Log("[statecond] FindFunctionByName out of range: unavailable");
        return false;
    }

    // Locate all E8/E9 call/jmp sites targeting chkFn (expected 4: 1 jmp thunk + 3 calls in UVStateBase::GetNextState)
    uint8_t* sites[8] = {};
    int numSites = 0;
    for (uint8_t* p = game.text.begin; p + 5 <= game.text.end; ++p) {
        if ((p[0] == 0xE8 || p[0] == 0xE9) && RipTarget(p, 1, 5) == chkFn) {
            if (numSites < 8) sites[numSites++] = p;
        }
    }
    if (numSites < 1 || numSites > 6) {
        Log("[statecond] unexpected call site count (%d): unavailable", numSites);
        return false;
    }

    uint8_t* const relay = AllocNearGame(32);
    if (!relay) {
        Log("[statecond] AllocNearGame failed");
        return false;
    }
    rollback::PatchSite patchSites[8]{};
    for (int i = 0; i < numSites; ++i) {
        const int64_t rel = relay - (sites[i] + 5);
        if (rel != static_cast<int32_t>(rel)) {
            FreeOwnCode(relay);
            Log("[statecond] relay out of reach for site %d/%d", i + 1, numSites);
            return false;
        }
        uint8_t patch[5];
        patch[0] = sites[i][0]; // preserve E8 call vs E9 tail-jmp
        const int32_t r32 = static_cast<int32_t>(rel);
        memcpy(patch + 1, &r32, 4);
        patchSites[i] = rollback::PatchSite::MakeCode(sites[i], patch, sizeof patch);
    }
    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    memcpy(relay, jmpAbs, 6);
    const void* targetFn = reinterpret_cast<const void*>(&HookCheckConditionList);
    memcpy(relay + 6, &targetFn, 8);
    if (!rollback::SealExecMemoryOrFree(relay, 32, "statecond")) {
        return false;
    }

    g_origCheck = reinterpret_cast<CheckListFn>(chkFn);
    g_findFuncChecked = reinterpret_cast<FindFuncChkFn>(findChkFn);
    g_findClassFunc = reinterpret_cast<FindClassFuncFn>(findClsFn);
    g_checkCondNamePtr = reinterpret_cast<const uint64_t*>(namePtr);
    g_uobjectProcessEvent = peFn;
    g_relay = relay;

    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(patchSites, static_cast<size_t>(numSites)),
        relay, {}, /*liveExposed=*/!beforeGameCode, "statecond");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_origCheck = nullptr;
            g_findFuncChecked = nullptr;
            g_findClassFunc = nullptr;
            g_checkCondNamePtr = nullptr;
            g_uobjectProcessEvent = nullptr;
            g_relay = nullptr;
        }
        Log("[statecond] patch transaction failed at site %zu/%d", ro.failedSite, numSites);
        return false;
    }
    const int patched = numSites;

    // Optional v2: hook UVStateBase::GetNextState vtable slots in .rdata for lookahead transition/cond prefetching
    int vslotsPatched = 0;
    uint8_t* gnsFn = nullptr;
    const auto gnsHits = FindAll(game.text, ParsePattern(kGetNextStateSig));
    if (gnsHits.size() == 1) {
        gnsFn = gnsHits[0];
        // Verify the 3 calls to chkFn (at +0x4B, +0x58, +0x6D) and CanEnter vcall (+0x85: FF 90 F8 02 00 00)
        const uint8_t kVcall2F8[6] = {0xFF, 0x90, 0xF8, 0x02, 0x00, 0x00};
        if (gnsFn + 0x90 <= game.text.end && memcmp(gnsFn + 0x85, kVcall2F8, 6) == 0) {
            std::vector<rollback::PatchSite> vslotSites;
            for (uint8_t* p = game.rdata.begin; p + 8 <= game.rdata.end; p += 8) {
                void* v = nullptr;
                memcpy(&v, p, 8);
                if (v == gnsFn) {
                    vslotSites.push_back(rollback::PatchSite::MakePointerWithOrig(
                        reinterpret_cast<void**>(p), gnsFn, reinterpret_cast<void*>(&HookGetNextState)));
                }
            }
            if (!vslotSites.empty()) {
                g_origGetNextState = reinterpret_cast<GetNextStateFn>(gnsFn);
                const rollback::RollbackOutcome vRo = rollback::ApplyPatchTransaction(
                    vslotSites, nullptr, {}, /*liveExposed=*/!beforeGameCode, "statecond");
                if (vRo.applied) {
                    vslotsPatched = static_cast<int>(vslotSites.size());
                } else {
                    if (vRo.canClearOriginals) g_origGetNextState = nullptr;
                    Log("[statecond] optional GetNextState vtable hook rolled back at slot %zu/%zu",
                        vRo.failedSite, vslotSites.size());
                }
            }
        }
    }

    g_installed = true;
    Log("[statecond] v2 installed: Check exe+0x%X (%d/%d sites), GetNextState exe+0x%X (%d vslots), ProcessEvent exe+0x%X, 2-way 1024-slot cache",
        static_cast<unsigned>(chkFn - game.base), patched, numSites,
        gnsFn ? static_cast<unsigned>(gnsFn - game.base) : 0u, vslotsPatched,
        static_cast<unsigned>(peFn - game.base));
    return true;
}

void SetStateCondFast(int mode)
{
    if (!g_installed) return;
    mode = mode < 0 ? 0 : (mode > 2 ? 2 : mode);
    if (g_mode.exchange(mode, std::memory_order_relaxed) != mode) {
        Log("[statecond] mode %d (%s)", mode, mode == 0 ? "off" : (mode == 2 ? "verify" : "direct native"));
    }
}

void LogStateCondFastStats()
{
    if (!g_installed) return;
    const uint64_t gns = s_gnsCalls.exchange(0, std::memory_order_relaxed);
    const uint64_t lists = s_lists.exchange(0, std::memory_order_relaxed);
    const uint64_t dir = s_direct.exchange(0, std::memory_order_relaxed);
    const uint64_t bp = s_bp.exchange(0, std::memory_order_relaxed);
    const uint64_t nl = s_null.exchange(0, std::memory_order_relaxed);
    const uint64_t ds = s_destroyed.exchange(0, std::memory_order_relaxed);
    const uint64_t ms = s_cacheMiss.exchange(0, std::memory_order_relaxed);
    const uint64_t ver = s_verified.exchange(0, std::memory_order_relaxed);
    const uint64_t mis = s_mismatch.exchange(0, std::memory_order_relaxed);
    if (!lists && !dir && !bp) return;
    Log("[statecond] v2 (mode=%d): gns=%llu lists=%llu direct=%llu bp=%llu null=%llu destr=%llu clsMiss=%llu | verify=%llu mismatch=%llu",
        g_mode.load(std::memory_order_relaxed), gns, lists, dir, bp, nl, ds, ms, ver, mis);
}

}  // namespace opf
