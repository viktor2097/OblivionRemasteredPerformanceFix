// ClothBuildDefer ([Fixes] ClothBuildDefer=1): defers a far, unseen NPC's first UChaosClothComponent proxy build a few
// frames so repeated Blueprint rebuilds merge into one, then refreshes local bounds via CalcBounds + MarkRenderTransformDirty.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace opf {
namespace {

constexpr char kRecreate[] = "40 57 48 83 EC 40 F6 81 8C 00 00 00 01 48 8B F9 0F 84";
constexpr uint8_t kRecreatePrologue[6] = {0x40, 0x57, 0x48, 0x83, 0xEC, 0x40};
constexpr char kRecreateProxyField[] = "4C 8D B1 40 09 00 00";
constexpr char kUnregister[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 30 48 8B E9 E8 ?? ?? ?? ?? 48 8D 8D 40 09 00 00 0F 57 C0";
constexpr char kBoolThunk[] =
    "40 53 48 83 EC 20 48 8B 42 20 45 33 C9 48 85 C0 49 8B D8 41 0F 95 C1 4C 03 C8 4C 89 4A 20 E8 ?? ?? ?? ?? 88 03 48 83 C4 20 5B C3";
constexpr size_t kBoolThunkCall = 30;
constexpr char kSuspendedBody[] = "F6 83 18 09 00 00 08 75 ?? 48 83 BB 40 09 00 00 00 74";
constexpr char kEnabledThunk[] =
    "48 89 5C 24 08 57 48 83 EC 20 48 8B 42 20 45 33 C9 48 85 C0 48 8B D9 B9 ?? ?? ?? ?? 49 8B F8 41 0F 95 C1 4C 03 C8 "
    "65 48 8B 04 25 58 00 00 00 4C 89 4A 20 8B 15 ?? ?? ?? ?? 48 8B 14 D0 8B 04 11 39 05 ?? ?? ?? ?? 7F ?? "
    "F6 83 18 09 00 00 04 74 ?? 48 83 BB 40 09 00 00 00 74";
constexpr uint8_t kEnabledPrologue[5] = {0x48, 0x89, 0x5C, 0x24, 0x08};
constexpr size_t kProxyField = 0x940, kRegisteredByte = 0x8C;
constexpr uint64_t kForceFrames = 30, kScaleFrom = 8;

constexpr char kCalcBoundsStart[] = "48 8B C4 48 89 58 20 55 56 57 41 56 41 57";
constexpr char kCalcBoundsCache[] = "F6 81 01 08 00 00 01 0F 85 ?? ?? ?? ?? 44 38 B9 00 08 00 00 0F 8C";
constexpr char kCalcBoundsProxy[] = "48 8B 8B 40 09 00 00";
constexpr char kCalcBoundsStore[] = "0F 11 83 40 08 00 00";
constexpr size_t kCalcBoundsSearch = 0x200;
constexpr char kMarkTransformDirty[] = "0F B6 81 8C 00 00 00 24 03 3C 03 75 ?? 80 89 8D 00 00 00 01 E9 ?? ?? ?? ?? C3";
constexpr char kMarkEndOfFrame[] = "40 53 48 83 EC 20 80 B9 8D 00 00 00 00 48 8B D9 7C";
constexpr size_t kMarkJmp = 20;
constexpr ptrdiff_t kVtableUnregister = 0x350 / 8, kVtableCalcBounds = 0x568 / 8;
constexpr size_t kCacheLocalByte = 0x800, kCacheWorldByte = 0x801;
alignas(16) constexpr double kIdentity[12] = {0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0};

using RecreateFn = void (*)(uint8_t* component);
using CalcBoundsFn = void* (*)(uint8_t* component, void* out, const void* localToWorld);
using MarkFn = void (*)(uint8_t* component);
using UnregisterFn = void (*)(uint8_t* component);
using SuspendedFn = bool (*)(uint8_t* component);
using ThunkFn = void (*)(uint8_t* context, void* stack, void* result);

RecreateFn g_recreateOrig = nullptr;
UnregisterFn g_unregOrig = nullptr;
SuspendedFn g_suspendedFn = nullptr;
ThunkFn g_enabledOrig = nullptr;
uint8_t* g_region = nullptr;
bool g_installed = false;
uint8_t* g_recreateSite = nullptr;
void** g_unregSlot = nullptr;
uint8_t* g_suspendedCall = nullptr;
uint8_t* g_enabledThunk = nullptr;
std::atomic<bool> g_on{false};
std::atomic<int> g_quietFrames{6};
DWORD g_gtId = 0;
#ifdef OPF_SELFTEST
int g_testDistant = -1;
uint64_t g_testFrame = 0;
#endif
CalcBoundsFn g_calcBounds = nullptr;
MarkFn g_markTransform = nullptr;
void* g_clothVtable = nullptr;
std::atomic<bool> g_boundsOn{true};
std::atomic<uint64_t> g_boundsSet{0}, g_boundsOther{0};

struct Pend {
    uint64_t owner = 0, first = 0, last = 0;
    uint32_t requests = 0;
    uint8_t head[16] = {};
};
SRWLOCK g_pendLock = SRWLOCK_INIT;
std::unordered_map<const uint8_t*, Pend> g_pend;
std::atomic<size_t> g_pendCount{0};
enum Why { kQuiet, kSeen, kLag, kFlush, kReader, kNumWhy };
std::atomic<uint64_t> g_deferred{0}, g_merged{0}, g_cancelled{0}, g_asked{0}, g_odd{0}, g_builtUs{0}, g_maxFrameUs{0};
std::atomic<uint64_t> g_by[kNumWhy]{};
double g_estUs = 6000;

uint8_t* ReadProxy(const uint8_t* c) { return util::SafeReadPtr(c, static_cast<ptrdiff_t>(kProxyField)); }
bool Registered(const uint8_t* c)
{
    uint8_t b = 0;
    return util::SafeReadAt(c, static_cast<ptrdiff_t>(kRegisteredByte), b) && (b & 1) != 0;
}

bool OnGameThread()
{
    if (g_gtId) return GetCurrentThreadId() == g_gtId;
    PWSTR name = nullptr;
    bool gt = false;
    if (SUCCEEDED(GetThreadDescription(GetCurrentThread(), &name)) && name) {
        gt = wcscmp(name, L"GameThread") == 0;
        LocalFree(name);
    }
    if (gt) g_gtId = GetCurrentThreadId();
    return gt;
}

bool DistantUnit(uint64_t* owner, uint64_t* frame)
{
#ifdef OPF_SELFTEST
    if (g_testDistant >= 0) { *owner = 1; *frame = g_testFrame; return g_testDistant != 0; }
#endif
    return NpcPacingDistantUnit(owner, frame);
}

bool StillDistant(uint64_t owner)
{
#ifdef OPF_SELFTEST
    if (g_testDistant >= 0) return g_testDistant != 0;
#endif
    return NpcPacingStillDistant(owner);
}

bool IsPending(const uint8_t* component)
{
    if (!g_pendCount.load(std::memory_order_relaxed)) return false;
    AcquireSRWLockShared(&g_pendLock);
    const bool p = g_pend.count(component) != 0;
    ReleaseSRWLockShared(&g_pendLock);
    return p;
}

bool Take(const uint8_t* component, Pend* out)
{
    if (!g_pendCount.load(std::memory_order_relaxed)) return false;
    AcquireSRWLockExclusive(&g_pendLock);
    auto it = g_pend.find(component);
    const bool found = it != g_pend.end();
    if (found) {
        if (out) *out = it->second;
        g_pend.erase(it);
        g_pendCount = g_pend.size();
    }
    ReleaseSRWLockExclusive(&g_pendLock);
    return found;
}

void Defer(const uint8_t* component, uint64_t owner, uint64_t frame)
{
    Pend p;
    p.owner = owner;
    p.first = p.last = frame;
    p.requests = 1;
    util::SafeCopyRead(p.head, component, sizeof p.head);
    AcquireSRWLockExclusive(&g_pendLock);
    g_pend[component] = p;
    g_pendCount = g_pend.size();
    ReleaseSRWLockExclusive(&g_pendLock);
}

void Merge(const uint8_t* component, uint64_t frame)
{
    AcquireSRWLockExclusive(&g_pendLock);
    if (auto it = g_pend.find(component); it != g_pend.end()) {
        it->second.last = frame;
        ++it->second.requests;
    }
    ReleaseSRWLockExclusive(&g_pendLock);
}

bool StillAsDeferred(const uint8_t* component, const Pend& p)
{
    uint8_t head[16];
    if (!util::SafeCopyRead(head, component, sizeof head) || memcmp(head, p.head, 8) != 0 ||
        memcmp(head + 12, p.head + 12, 4) != 0 || !Registered(component) || ReadProxy(component)) {
        ++g_odd;
        return false;
    }
    return true;
}

void RefreshBounds(uint8_t* c)
{
    if (!g_boundsOn.load(std::memory_order_relaxed) || !g_calcBounds || !ReadProxy(c)) return;
    void* vt = nullptr;
    if (!util::SafeRead(c, vt) || vt != g_clothVtable) {
        ++g_boundsOther;
        return;
    }
    c[kCacheLocalByte] &= 0x7F;
    c[kCacheWorldByte] &= 0xFE;
    alignas(16) uint8_t out[64];
    g_calcBounds(c, out, kIdentity);
    g_markTransform(c);
    ++g_boundsSet;
}

uint64_t BuildTaken(uint8_t* component, int why)
{
    const uint64_t t0 = util::NowUs();
    g_recreateOrig(component);
    RefreshBounds(component);
    const uint64_t us = util::NowUs() - t0;
    ++g_by[why];
    g_builtUs += us;
    if (why == kQuiet) g_estUs = g_estUs * 0.75 + static_cast<double>(us) * 0.25;
    return us;
}

void BuildNowIfPending(uint8_t* component)
{
    if (!g_pendCount.load(std::memory_order_relaxed) || !OnGameThread()) return;
    Pend p;
    if (!Take(component, &p) || !StillAsDeferred(component, p)) return;
    BuildTaken(component, kReader);
}

void UnregisterHook(uint8_t* component)
{
    if (g_pendCount.load(std::memory_order_relaxed) && Take(component, nullptr)) ++g_cancelled;
    g_unregOrig(component);
}

bool SuspendedHook(uint8_t* component)
{
    BuildNowIfPending(component);
    return g_suspendedFn(component);
}

void EnabledHook(uint8_t* context, void* stack, void* result)
{
    BuildNowIfPending(context);
    g_enabledOrig(context, stack, result);
}

void RecreateHook(uint8_t* component)
{
    const bool on = g_on.load(std::memory_order_relaxed);
    if ((!on && !g_pendCount.load(std::memory_order_relaxed)) || !OnGameThread()) { g_recreateOrig(component); return; }
    uint64_t owner = 0, frame = 0;
    const bool farUnit = on && DistantUnit(&owner, &frame);
    if (IsPending(component)) {
        if (farUnit) { Merge(component, frame); ++g_merged; return; }
        Take(component, nullptr);
        ++g_asked;
        g_recreateOrig(component);
        RefreshBounds(component);
        return;
    } else if (farUnit && Registered(component) && !ReadProxy(component)) {
        Defer(component, owner, frame);
        ++g_deferred;
        return;
    }
    g_recreateOrig(component);
}

bool Fail(const char* why)
{
    Log("[clothdefer] %s: ClothBuildDefer not installed", why);
    return false;
}

}  // namespace

bool InstallClothBuildDefer(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) return Fail("only installed when the game starts (loaded late here)");
    const auto& game = Game();

    uint8_t* const recreate = pat::FindUnique(game.text, kRecreate);
    if (!recreate) return Fail("RecreateClothSimulationProxy not found exactly once");
    if (memcmp(recreate, kRecreatePrologue, sizeof kRecreatePrologue) != 0) return Fail("unexpected prologue");
    if (!npc::FindNearPattern(recreate, 0x40, kRecreateProxyField)) return Fail("proxy field +0x940 unconfirmed");

    uint8_t* const unreg = pat::FindUnique(game.text, kUnregister);
    if (!unreg) return Fail("OnUnregister not found exactly once");
    g_unregSlot = npc::FindUniqueRdataSlot(game, unreg);
    if (!g_unregSlot) g_unregSlot = ClothRegisterUnregisterSlot();
    if (!g_unregSlot) return Fail("OnUnregister's vtable slot not found exactly once");
    for (uint8_t* t : FindAll(game.text, ParsePattern(kBoolThunk))) {
        uint8_t* const call = t + kBoolThunkCall;
        uint8_t* const fn = pat::FollowCall(call);
        if (!fn || !game.text.Contains(fn) || !npc::FindNearPattern(fn, 0x40, kSuspendedBody)) continue;
        if (g_suspendedCall) return Fail("execIsSimulationSuspended found twice");
        g_suspendedCall = call;
        g_suspendedFn = reinterpret_cast<SuspendedFn>(fn);
    }
    if (!g_suspendedCall) return Fail("execIsSimulationSuspended not found");
    uint8_t* const en = pat::FindUnique(game.text, kEnabledThunk);
    if (!en || memcmp(en, kEnabledPrologue, sizeof kEnabledPrologue) != 0)
        return Fail("execIsSimulationEnabled not found exactly once");
    g_enabledThunk = en;

    void** const vtable = g_unregSlot - kVtableUnregister;
    void* calc = vtable[kVtableCalcBounds];
    ClothRegisterInfoOut cri{};
    if (!game.text.Contains(calc) && ClothRegisterInfo(&cri) && cri.calcBoundsSlot == vtable + kVtableCalcBounds &&
        calc == cri.calcBoundsHook)
        calc = cri.calcBoundsOrig;
    auto* const cb = static_cast<uint8_t*>(calc);
    if (!game.text.Contains(cb) || !MatchesAt(cb, ParsePattern(kCalcBoundsStart)) ||
        !npc::FindNearPattern(cb, kCalcBoundsSearch, kCalcBoundsCache) ||
        !npc::FindNearPattern(cb, kCalcBoundsSearch, kCalcBoundsProxy) ||
        !npc::FindNearPattern(cb, kCalcBoundsSearch, kCalcBoundsStore))
        return Fail("CalcBounds (vtable slot +0x568) not as expected");
    uint8_t* const mark = pat::FindUnique(game.text, kMarkTransformDirty);
    if (!mark) return Fail("MarkRenderTransformDirty not found exactly once");
    uint8_t* const endOfFrame = pat::FollowRelJmp(mark + kMarkJmp);
    if (!endOfFrame || !game.text.Contains(endOfFrame) || !MatchesAt(endOfFrame, ParsePattern(kMarkEndOfFrame)))
        return Fail("MarkRenderTransformDirty's MarkForNeededEndOfFrameUpdate not as expected");
    g_calcBounds = reinterpret_cast<CalcBoundsFn>(cb);
    g_markTransform = reinterpret_cast<MarkFn>(mark);
    g_clothVtable = vtable;

    g_region = AllocNearGame(256);
    if (!g_region) return Fail("no memory near the game for the trampolines");
    x64::Emitter em(g_region, 256);
    uint8_t* recTramp = nullptr;
    uint8_t* enTramp = nullptr;
    uint8_t* const recRelay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&RecreateHook), recreate, sizeof kRecreatePrologue, &recTramp);
    uint8_t* const enRelay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&EnabledHook), g_enabledThunk, sizeof kEnabledPrologue, &enTramp);
    em.alignCC(16);
    uint8_t* const suspRelay = em.cursor();
    em.jmpAbs(reinterpret_cast<void*>(&SuspendedHook));

    rollback::PatchSite sites[4]{};
    const bool ok = recRelay && enRelay && em.ok() &&
                    npc::MakeRel5Patch(g_suspendedCall, 0xE8, suspRelay, &sites[0]) &&
                    npc::MakeRel5Patch(g_enabledThunk, 0xE9, enRelay, &sites[1]) &&
                    npc::MakeRel5Patch(recreate, 0xE9, recRelay, &sites[3]);
    sites[2] = rollback::PatchSite::MakePointer(g_unregSlot, reinterpret_cast<void*>(&UnregisterHook));
    if (!ok) {
        FreeOwnCode(g_region);
        g_region = nullptr;
        return Fail("trampolines out of reach");
    }
    if (!rollback::SealExecMemoryOrFree(g_region, 256, "clothdefer")) {
        g_region = nullptr;
        return Fail("trampoline protection");
    }
    g_recreateOrig = reinterpret_cast<RecreateFn>(recTramp);
    g_enabledOrig = reinterpret_cast<ThunkFn>(enTramp);
    g_unregOrig = reinterpret_cast<UnregisterFn>(*g_unregSlot);

    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(sites, g_region, {}, /*liveExposed=*/!beforeGameCode, "clothdefer");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_recreateOrig = nullptr;
            g_enabledOrig = nullptr;
            g_unregOrig = nullptr;
            g_region = nullptr;
        }
        static const char* const kFailWhy[4] = {
            "execIsSimulationSuspended's call patch failed",
            "execIsSimulationEnabled patch failed",
            "OnUnregister slot patch failed",
            "entry patch failed",
        };
        return Fail(outcome.failedSite < 4 ? kFailWhy[outcome.failedSite] : "patch failed");
    }
    g_recreateSite = recreate;
    g_installed = true;
    Log("[clothdefer] RecreateClothSimulationProxy exe+0x%X, OnUnregister slot exe+0x%X%s, execIsSimulationSuspended's call "
        "exe+0x%X, execIsSimulationEnabled exe+0x%X; bounds after a held build: CalcBounds exe+0x%X, MarkRenderTransformDirty "
        "exe+0x%X: installed",
        static_cast<unsigned>(npc::RvaOf(game, recreate)), static_cast<unsigned>(npc::RvaOf(game, g_unregSlot)),
        g_unregOrig == reinterpret_cast<UnregisterFn>(unreg) ? "" : " (in front of ClothRegisterLite's hook)",
        static_cast<unsigned>(npc::RvaOf(game, g_suspendedCall)), static_cast<unsigned>(npc::RvaOf(game, g_enabledThunk)),
        static_cast<unsigned>(npc::RvaOf(game, cb)), static_cast<unsigned>(npc::RvaOf(game, mark)));
    return true;
}

void SetClothBuildDefer(bool on, int quietFrames)
{
    if (!g_installed) return;
    const int quiet = std::clamp(quietFrames, 1, static_cast<int>(kForceFrames));
    const bool changed = g_on.exchange(on) != on;
    const bool quietChanged = g_quietFrames.exchange(quiet) != quiet;
    if (changed || quietChanged) Log("[clothdefer] %s (%d quiet frames)", on ? "on" : "off", quiet);
}

uint64_t ClothDeferFrame(uint64_t frame, bool flushAll, uint64_t spentUs, uint64_t budgetUs, bool unitsRan, int* built)
{
    if (built) *built = 0;
    if (!g_installed || !g_pendCount.load(std::memory_order_relaxed) || !OnGameThread()) return 0;
    flushAll = flushAll || !g_on.load(std::memory_order_relaxed);
    std::vector<std::pair<uint64_t, const uint8_t*>> order;
    AcquireSRWLockShared(&g_pendLock);
    for (const auto& [c, p] : g_pend) order.emplace_back(p.first, c);
    ReleaseSRWLockShared(&g_pendLock);
    std::sort(order.begin(), order.end());
    const uint64_t quiet = static_cast<uint64_t>(g_quietFrames.load(std::memory_order_relaxed));
    uint64_t used = 0;
    int ran = 0;
    for (const auto& [first, c] : order) {
        uint64_t owner = 0, last = 0;
        AcquireSRWLockShared(&g_pendLock);
        auto it = g_pend.find(c);
        const bool there = it != g_pend.end();
        if (there) { owner = it->second.owner; last = it->second.last; }
        ReleaseSRWLockShared(&g_pendLock);
        if (!there) continue;
        const uint64_t age = frame - first;
        int why = -1;
        if (flushAll) why = kFlush;
        else if (!StillDistant(owner)) why = kSeen;
        else if (age >= 2 * kForceFrames) why = kLag;
        else if (frame - last >= quiet || age >= kForceFrames) {
            const uint64_t spent = spentUs + used;
            if (age < kForceFrames) {
                if (!unitsRan && ran == 0 && spent < budgetUs) why = kQuiet;
            } else {
                const uint64_t scale = 1 + (age > kScaleFrom ? (age - kScaleFrom + 3) / 4 : 0);
                if ((!unitsRan && ran == 0) || spent + static_cast<uint64_t>(g_estUs) <= budgetUs * scale)
                    why = frame - last >= quiet ? kQuiet : kLag;
            }
        }
        if (why < 0) continue;
        uint8_t* const comp = const_cast<uint8_t*>(c);
        Pend p;
        if (!Take(comp, &p) || !StillAsDeferred(comp, p)) continue;
        used += BuildTaken(comp, why);
        ++ran;
    }
    util::AtomicMax(g_maxFrameUs, used);
    if (built) *built = ran;
    return used;
}

void SetClothDeferBoundsLab(bool on)
{
    if (g_boundsOn.exchange(on) != on) Log("[clothdefer] bounds refresh after a held build %s (lab ClothDeferBounds)", on ? "on" : "OFF");
}

void LogClothBuildDeferStats()
{
    const uint64_t d = g_deferred.exchange(0), m = g_merged.exchange(0), c = g_cancelled.exchange(0), a = g_asked.exchange(0),
                   o = g_odd.exchange(0), us = g_builtUs.exchange(0), mx = g_maxFrameUs.exchange(0),
                   bs = g_boundsSet.exchange(0), bo = g_boundsOther.exchange(0);
    uint64_t by[kNumWhy];
    for (int i = 0; i < kNumWhy; ++i) by[i] = g_by[i].exchange(0);
    if (d || m || c || a || o || by[kQuiet] || by[kSeen] || by[kLag] || by[kFlush] || by[kReader] || bs || bo)
        Log("[clothdefer] %llu builds deferred, %llu requests merged into them, %llu dropped at unregister, %llu asked for "
            "again outside a far unit (built then), %llu changed while waiting (left to the game); built later: %llu quiet, "
            "%llu near/seen, %llu lag bound, %llu not deferring, %llu before a Blueprint read, %.1f ms (most in one frame "
            "%.1f ms); %zu waiting; bounds refreshed %llu (%llu of another class left)",
            static_cast<unsigned long long>(d), static_cast<unsigned long long>(m), static_cast<unsigned long long>(c),
            static_cast<unsigned long long>(a), static_cast<unsigned long long>(o), static_cast<unsigned long long>(by[kQuiet]),
            static_cast<unsigned long long>(by[kSeen]), static_cast<unsigned long long>(by[kLag]),
            static_cast<unsigned long long>(by[kFlush]), static_cast<unsigned long long>(by[kReader]), us / 1000.0, mx / 1000.0,
            g_pendCount.load(), static_cast<unsigned long long>(bs), static_cast<unsigned long long>(bo));
}

#ifdef OPF_SELFTEST
void* ClothDeferTestRecreate() { return g_recreateSite; }
void ClothDeferTestSetFakes(void* recreate, void* unregister, void* suspended)
{
    g_recreateOrig = reinterpret_cast<RecreateFn>(recreate);
    g_unregOrig = reinterpret_cast<UnregisterFn>(unregister);
    g_suspendedFn = reinterpret_cast<SuspendedFn>(suspended);
    g_gtId = GetCurrentThreadId();
}
void ClothDeferTestSetDistant(int mode, uint64_t frame) { g_testDistant = mode; g_testFrame = frame; }
bool ClothDeferTestSites(void*** unregisterSlot, void** suspendedCall, void** enabledThunk)
{
    *unregisterSlot = g_unregSlot;
    *suspendedCall = g_suspendedCall;
    *enabledThunk = g_enabledThunk;
    return g_installed;
}
void* ClothDeferTestUnregisterNext() { return reinterpret_cast<void*>(g_unregOrig); }
void ClothDeferTestCallRecreate(uint8_t* component) { RecreateHook(component); }
void ClothDeferTestCallUnregister(uint8_t* component) { UnregisterHook(component); }
bool ClothDeferTestCallSuspended(uint8_t* component) { return SuspendedHook(component); }
size_t ClothDeferTestPending() { return g_pendCount.load(); }
bool ClothDeferTestBoundsSites(void** calcBounds, void** markTransform, void** clothVtable)
{
    *calcBounds = reinterpret_cast<void*>(g_calcBounds);
    *markTransform = reinterpret_cast<void*>(g_markTransform);
    *clothVtable = g_clothVtable;
    return g_installed;
}
void ClothDeferTestSetBoundsFakes(void* calcBounds, void* markTransform)
{
    g_calcBounds = reinterpret_cast<CalcBoundsFn>(calcBounds);
    g_markTransform = reinterpret_cast<MarkFn>(markTransform);
}
#endif

}  // namespace opf
