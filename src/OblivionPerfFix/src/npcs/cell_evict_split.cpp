// CellEvictSplit ([Fixes] CellEvictSplit = actors per step, 2 when on; live once found):
// Spreads a paced cell eviction's actor 3D teardown across multiple OblivionThread frames (a few actors per step,
// up to 3 ms) before CellBufferPacedEvict unloads the cell. Respects live ArrowProjectile and MagicHitEffect gates.
#include "common.h"
#include "npc_common.h"
#include "pattern.h"
#include "util.h"

#include <windows.h>

#include <atomic>

namespace opf {
namespace {

constexpr char kRemove3D[] =
    "48 89 5C 24 08 57 48 83 EC 20 48 8B F9 48 8B D1 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8D 9F B8 00 00 00 "
    "48 85 DB 74 2D 0F 1F 84 00 00 00 00 00 48 8B 0B 48 8B 5B 08 48 85 C9 74 14 48 3B 0D ?? ?? ?? ?? 74 0B "
    "48 8B 01 33 D2 FF 90 D0 02 00 00 48 85 DB 75 DB 48 8B D7 48 8D 0D ?? ?? ?? ?? 48 8B 5C 24 30 48 83 C4 20 5F "
    "E9 ?? ?? ?? ??";

constexpr char kSet3DState1[] =
    "48 8B 87 80 00 00 00 48 85 C0 74 ?? 80 78 7B 01 74 ?? E8 ?? ?? ?? ?? 48 8B C8 48 8B D7 E8 ?? ?? ?? ?? "
    "83 3D ?? ?? ?? ?? 00 7E ?? B2 01 48 8B CF E8 ?? ?? ?? ??";

constexpr char kHitNotify[] =
    "48 89 5C 24 18 48 89 74 24 20 57 48 83 EC 20 33 C0 48 8D B9 90 00 00 00 48 8B F2 89 44 24 30 48 39 47 08 75 0F "
    "8B C8 8D 41 01 48 39 0F 75 0A 0F B6 D8 EB 07 48 8B 4C 24 30 32 DB A8 01 74 1E 48 85 C9 74 19 B8 FF FF FF FF "
    "F0 0F C1 41 08 83 F8 01 75 0A 48 8B 01 BA 01 00 00 00 FF 10 84 DB 75 79 48 85 FF 74 74 48 89 6C 24 38 "
    "48 8D 2D ?? ?? ?? ?? 48 8B 1F 48 85 DB 74 52 F0 FF 43 08 B8 FF FF FF FF F0 0F C1 43 08 83 F8 01 75 0D "
    "48 8B 03 BA 01 00 00 00 48 8B CB FF 10 48 8B 03 48 8B CB FF 50 08 48 85 C0 74 24 48 3B C5 74 0B 48 8B 40 08 "
    "48 85 C0 75 F2 EB 14 48 8D 4B E8 48 39 73 30 75 0A 48 8B 01 FF 50 40 C6 43 3C 01";

using LockFn = void (*)(void* lock, void* cell);
using Set3DFn = void (*)(void* ref, void* node);
using BaseFn = const uint8_t* (*)(const void* ref);
using RttiFn = const uint8_t* (*)(const void* obj);

struct State {
    bool found = false;
    void* lockObj = nullptr;
    LockFn lock = nullptr, unlock = nullptr;
    void** player = nullptr;
    const volatile int32_t* arrows = nullptr;
    uint8_t* const* processLists = nullptr;
    const uint8_t* hitRtti = nullptr;
    std::atomic<int> perStep{0};
    std::atomic<uint64_t> steps{0}, cleared{0}, cells{0}, maxStepUs{0}, returned{0}, faults{0};
    std::atomic<uint64_t> arrowSkips{0}, hitExcluded{0}, limitEnded{0}, fallbacks{0}, emptySteps{0};
    uint8_t* lastCell = nullptr;
    uint32_t stepsLeft = 0;
    bool stepped = false;
#ifdef OPF_SELFTEST
    bool testClock = false;
#endif
} s;

uint64_t Us()
{
#ifdef OPF_SELFTEST
    if (s.testClock) return 0;
#endif
    return util::NowUs();
}

bool IsActor(const void* ref)
{
    const BaseFn base = reinterpret_cast<BaseFn>((*reinterpret_cast<void* const* const*>(ref))[0x310 / 8]);
    const uint8_t* const b = base(ref);
    return b && (b[8] == 0x23 || b[8] == 0x24);
}

int32_t ArrowCount() { return *s.arrows; }

bool IsHitTarget(const void* actor)
{
    const uint8_t* const pl = *s.processLists;
    if (!pl) return false;
    const uint8_t* node = pl + 0x90;
    for (uint32_t i = 0; node && i < 100000; ++i) {
        const uint8_t* const item = *reinterpret_cast<const uint8_t* const*>(node);
        node = *reinterpret_cast<const uint8_t* const*>(node + 8);
        if (!item) continue;
        const RttiFn rttiOf = reinterpret_cast<RttiFn>((*reinterpret_cast<void* const* const*>(item))[1]);
        bool hit = false;
        for (const uint8_t* r = rttiOf(item); r; r = *reinterpret_cast<const uint8_t* const*>(r + 8)) {
            if (r == s.hitRtti) { hit = true; break; }
        }
        if (hit && *reinterpret_cast<const void* const*>(item + 0x30) == actor) return true;
    }
    return false;
}

uint32_t EligibleActors(uint8_t* cell, void** out, uint32_t max, uint32_t* with3d, uint32_t* excluded)
{
    uint32_t n = 0, all = 0, ex = 0;
    void* const player = s.player ? *s.player : nullptr;
    const uint8_t* node = cell + 0xB8;
    for (uint32_t i = 0; node && i < 100000; ++i) {
        void* const item = *reinterpret_cast<void* const*>(node);
        node = *reinterpret_cast<const uint8_t* const*>(node + 8);
        if (!item || item == player) continue;
        if (!*reinterpret_cast<void* const*>(static_cast<uint8_t*>(item) + 0x78)) continue;
        if (!IsActor(item)) continue;
        ++all;
        if (IsHitTarget(item)) { ++ex; continue; }
        if (n < max) out[n] = item;
        ++n;
    }
    *with3d = all;
    *excluded = ex;
    return n;
}

bool Fallback()
{
    s.fallbacks.fetch_add(1, std::memory_order_relaxed);
    s.lastCell = nullptr;
    return false;
}

bool SafeIsHitTarget(const void* actor, bool* fault)
{
    __try {
        return IsHitTarget(actor);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        *fault = true;
        return true;
    }
}

}  // namespace

bool CellEvictSplitFindGates(const GameModule& game, uint32_t out[3])
{
    uint8_t* const b = pat::FindUnique(game.text, kSet3DState1);
    uint8_t* const notify = pat::FindUnique(game.text, kHitNotify);
    if (!b || !notify) return false;
    uint8_t* const getter = pat::FollowCall(b + 0x12);
    if (!getter || pat::FollowCall(b + 0x1D) != notify) return false;
    if (getter < game.text.begin || getter + 8 > game.text.end || getter[0] != 0x48 || getter[1] != 0x8B ||
        getter[2] != 0x05 || getter[7] != 0xC3)
        return false;
    if (out) {
        out[0] = static_cast<uint32_t>(npc::RvaOf(game, RipTarget(b + 0x22, 2, 7)));
        out[1] = static_cast<uint32_t>(npc::RvaOf(game, RipTarget(getter, 3, 7)));
        out[2] = static_cast<uint32_t>(npc::RvaOf(game, RipTarget(notify + 0x6B, 3, 7)));
    }
    return true;
}

bool CellEvictSplitFind(const GameModule& game, uint32_t out[4])
{
    uint8_t* const f = pat::FindUnique(game.text, kRemove3D);
    if (!f) return false;
    if (RipTarget(f + 0x10, 3, 7) != RipTarget(f + 0x58, 3, 7)) return false;
    if (out) {
        out[0] = static_cast<uint32_t>(npc::RvaOf(game, f));
        out[1] = static_cast<uint32_t>(npc::RvaOf(game, pat::FollowCall(f + 0x17)));
        out[2] = static_cast<uint32_t>(npc::RvaOf(game, pat::FollowRelJmp(f + 0x69)));
        out[3] = static_cast<uint32_t>(npc::RvaOf(game, RipTarget(f + 0x3C, 3, 7)));
    }
    return true;
}

bool InstallCellEvictSplit()
{
    const GameModule& game = Game();
    uint32_t o[4] = {};
    if (!CellEvictSplitFind(game, o)) {
        Log("[evictsplit] CellEvictSplit: the cell 3D removal (0x6658290 shape) was not found once: not available");
        return false;
    }
    uint8_t* const f = game.base + o[0];
    s.lockObj = RipTarget(f + 0x10, 3, 7);
    s.lock = reinterpret_cast<LockFn>(game.base + o[1]);
    s.unlock = reinterpret_cast<LockFn>(game.base + o[2]);
    s.player = reinterpret_cast<void**>(game.base + o[3]);
    uint32_t gt[3] = {};
    if (!CellEvictSplitFindGates(game, gt)) {
        Log("[evictsplit] CellEvictSplit: Set3D's cell-state block or the hit-effect walk (0x658B9AF / 0x6741C50 shapes) "
            "was not found once: not available");
        return false;
    }
    s.arrows = reinterpret_cast<const volatile int32_t*>(game.base + gt[0]);
    s.processLists = reinterpret_cast<uint8_t* const*>(game.base + gt[1]);
    s.hitRtti = game.base + gt[2];
    s.found = true;
    Log("[evictsplit] found: 3D removal exe+0x%X, lock exe+0x%X, unlock exe+0x%X, player exe+0x%X, arrow count exe+0x%X, "
        "ProcessLists exe+0x%X, MagicHitEffect RTTI exe+0x%X",
        o[0], o[1], o[2], o[3], gt[0], gt[1], gt[2]);
    return true;
}

void SetCellEvictSplit(int perStep)
{
    if (perStep < 0) perStep = 0;
    if (perStep > 8) perStep = 8;
    if (!s.found) perStep = 0;
    if (s.perStep.exchange(perStep) != perStep)
        Log("[evictsplit] CellEvictSplit=%d (%s)", perStep,
            perStep ? "a paced eviction's actors lose their 3D a few per OT frame before the cell's unload" : "off");
}

bool CellEvictSplitStep(uint8_t* cell)
{
    const int per = s.perStep.load(std::memory_order_relaxed);
    if (!per || !cell) return false;
    void* acts[8] = {};
    uint32_t total = 0, excluded = 0, eligible = 0;
    s.lock(s.lockObj, cell);
    __try {
        eligible = EligibleActors(cell, acts, static_cast<uint32_t>(per), &total, &excluded);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        s.unlock(s.lockObj, cell);
        s.faults.fetch_add(1, std::memory_order_relaxed);
        s.lastCell = nullptr;
        return false;
    }
    if (total <= 1) {
        s.unlock(s.lockObj, cell);
        s.lastCell = nullptr;
        return false;
    }
    if (ArrowCount() > 0) {
        s.unlock(s.lockObj, cell);
        s.arrowSkips.fetch_add(1, std::memory_order_relaxed);
        return Fallback();
    }
    if (excluded) s.hitExcluded.fetch_add(excluded, std::memory_order_relaxed);
    if (eligible < 2) {
        s.unlock(s.lockObj, cell);
        return Fallback();
    }
    if (cell != s.lastCell) {
        if (s.lastCell) s.returned.fetch_add(1, std::memory_order_relaxed);
        s.cells.fetch_add(1, std::memory_order_relaxed);
        s.stepsLeft = (eligible + static_cast<uint32_t>(per) - 1) / static_cast<uint32_t>(per) + 1;
    }
    if (s.stepsLeft == 0) {
        s.unlock(s.lockObj, cell);
        s.limitEnded.fetch_add(1, std::memory_order_relaxed);
        return Fallback();
    }
    --s.stepsLeft;
    s.lastCell = cell;
    const uint32_t take = eligible < static_cast<uint32_t>(per) ? eligible : static_cast<uint32_t>(per);
    const uint64_t t0 = Us();
    uint32_t done = 0;
    bool fault = false;
    for (uint32_t k = 0; k < take; ++k) {
        void* const ref = acts[k];
        if (ArrowCount() > 0) {
            s.arrowSkips.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (SafeIsHitTarget(ref, &fault)) {
            s.hitExcluded.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const Set3DFn set3d = reinterpret_cast<Set3DFn>((*reinterpret_cast<void* const* const*>(ref))[0x2D0 / 8]);
        set3d(ref, nullptr);
        ++done;
        if (Us() - t0 >= 3000) break;
    }
    s.unlock(s.lockObj, cell);
    if (fault) s.faults.fetch_add(1, std::memory_order_relaxed);
    if (!done) {
        s.emptySteps.fetch_add(1, std::memory_order_relaxed);
        return Fallback();
    }
    const uint64_t us = Us() - t0;
    s.steps.fetch_add(1, std::memory_order_relaxed);
    s.cleared.fetch_add(done, std::memory_order_relaxed);
    util::AtomicMax(s.maxStepUs, us);
    s.stepped = true;
    return true;
}

void CellEvictSplitForget()
{
    if (s.lastCell) s.returned.fetch_add(1, std::memory_order_relaxed);
    s.lastCell = nullptr;
}

bool CellEvictSplitTookFrame()
{
    const bool v = s.stepped;
    s.stepped = false;
    return v;
}

void LogCellEvictSplitStats()
{
    static uint64_t last = 0;
    const uint64_t st = s.steps.load() + s.fallbacks.load();
    if (st == last) return;
    last = st;
    Log("[evictsplit] cells split %llu, steps %llu, actors cleared ahead %llu, longest step %.2f ms, left the tail early %llu, "
        "faults %llu; arrow skips %llu, hit-target actors left out %llu, cells ended by the step limit %llu, empty steps %llu, "
        "stock-unload fallbacks %llu",
        static_cast<unsigned long long>(s.cells.load()), static_cast<unsigned long long>(s.steps.load()),
        static_cast<unsigned long long>(s.cleared.load()), s.maxStepUs.load() / 1000.0,
        static_cast<unsigned long long>(s.returned.load()), static_cast<unsigned long long>(s.faults.load()),
        static_cast<unsigned long long>(s.arrowSkips.load()), static_cast<unsigned long long>(s.hitExcluded.load()),
        static_cast<unsigned long long>(s.limitEnded.load()), static_cast<unsigned long long>(s.emptySteps.load()),
        static_cast<unsigned long long>(s.fallbacks.load()));
}

#ifdef OPF_SELFTEST
void CellEvictSplitTestFakes(const CellEvictSplitFakes* f)
{
    struct Saved {
        bool found;
        void* lockObj;
        LockFn lock, unlock;
        void** player;
        const volatile int32_t* arrows;
        uint8_t* const* processLists;
        const uint8_t* hitRtti;
    };
    static Saved saved{};
    static bool have = false;
    if (f) {
        if (!have) saved = {s.found, s.lockObj, s.lock, s.unlock, s.player, s.arrows, s.processLists, s.hitRtti}, have = true;
        s.found = true;
        s.lock = f->lock, s.unlock = f->unlock, s.lockObj = f->lockObj, s.player = f->player, s.arrows = f->arrows;
        s.processLists = f->processLists, s.hitRtti = f->hitRtti;
        s.testClock = true;
    } else if (have) {
        s.perStep = 0;
        s.found = saved.found, s.lockObj = saved.lockObj, s.lock = saved.lock, s.unlock = saved.unlock;
        s.player = saved.player, s.arrows = saved.arrows, s.processLists = saved.processLists, s.hitRtti = saved.hitRtti;
        s.testClock = false;
        have = false;
    }
    s.lastCell = nullptr;
    s.stepsLeft = 0;
    s.stepped = false;
}

void CellEvictSplitTestCounts(uint64_t out[8])
{
    out[0] = s.steps.exchange(0), out[1] = s.cleared.exchange(0), out[2] = s.arrowSkips.exchange(0);
    out[3] = s.hitExcluded.exchange(0), out[4] = s.limitEnded.exchange(0), out[5] = s.emptySteps.exchange(0);
    out[6] = s.fallbacks.exchange(0), out[7] = s.faults.exchange(0);
    s.cells = 0, s.returned = 0, s.maxStepUs = 0;
}
#endif

}  // namespace opf
