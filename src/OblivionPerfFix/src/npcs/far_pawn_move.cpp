// FarPawnMoveHalfRate / FarPawnMoveHz / FarHorseMove ([Fixes] FarPawnMoveHalfRate=1, FarPawnMoveHz=30, FarHorseMove=2):
// Runs far (>100 m), calm, non-swimming, non-root-motion NPC and horse CharacterMovementComponent ticks on a hitch-immune
// load-balanced K-slot cadence (default 30 Hz), accumulating skipped dt and averaging accumulated ControlInputVector.
#include "common.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace opf {
namespace {

constexpr char kPairedCtor[] = "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 48 8B F9 E8 ?? ?? ?? ?? 33 F6 66 C7 87 ?? ?? ?? ?? 01 00 "
                               "C6 87 ?? ?? ?? ?? 01 48 8D 05 ?? ?? ?? ?? 48 89 07";
constexpr size_t kPairedVtLea = 0x29;
constexpr char kHorseCtor[] = "40 53 48 83 EC 20 48 8B D9 E8 ?? ?? ?? ?? 48 8B D0 48 8B CB E8 ?? ?? ?? ?? 48 8D 05 ?? ?? ?? ?? "
                              "C6 83 ?? ?? ?? ?? 00 48 89 03";
constexpr size_t kHorseCtorCall = 0x14, kHorseVtLea = 0x19;
constexpr char kTick[] = "4C 8B DC 55 56 49 8D 6B C8 48 81 EC 28 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 E0 48 8B 81 A8 00 00 00";
constexpr int kSlot = 127;
constexpr char kTickRootMotion[] = "48 8B 83 80 01 00 00 48 8B B8 20 03 00 00 48 8B CF 48 8B 07 FF 90 ?? ?? ?? ?? 84 C0 0F 84 ?? ?? ?? ?? "
                                   "48 8B 8B 80 01 00 00 E8";
constexpr size_t kTickRootMotionCall = 0x29;
constexpr char kIsRootMotion[] = "48 8B 89 20 03 00 00 48 85 C9 74 ?? 48 8B 01 48 FF A0 ?? ?? ?? ?? 32 C0 C3";
constexpr char kTickUpdated[] = "48 8B 8B B8 00 00 00 49 8B D4 4C 89 64 24 20 48 8B 01 FF 90 ?? ?? ?? ?? 48 8B 8B 80 01 00 00";
constexpr size_t kTickBodySpan = 0x800;
constexpr char kIsSwimming[] = "80 B9 21 02 00 00 04 75 0D 48 83 B9 B8 00 00 00 00 74 03 B0 01 C3 32 C0";
constexpr char kUpdateVelocity[] = "48 8B 81 B8 00 00 00 48 85 C0 74 1E 0F 10 89 D0 00 00 00 F2 0F 10 81 E0 00 00 00 0F 11 88 ?? ?? ?? ?? "
                                   "F2 0F 11 80 ?? ?? ?? ?? C3";
constexpr int kVtScan = 400;
constexpr char kGetProc[] = "48 8B 99 D0 02 00 00 48 85 DB 74 ?? E8 ?? ?? ?? ?? 48 8B 4B 10 48 83 C0 30 48 63 50 08 3B 51 38 7F ?? 48 8B "
                            "49 30 48 39 04 D1 75 ?? 8B 4B 08 F7 C1 00 00 00 60 75 ?? 0F B6 83 48 04 00 00";
constexpr size_t kGetProcBody = 6;
constexpr uint8_t kGetProcPrologue[] = {0x40, 0x53, 0x48, 0x83, 0xEC, 0x20};
constexpr char kExecGetAttachParent[] = "48 8B 42 20 45 33 C9 48 85 C0 41 0F 95 C1 4C 03 C8 4C 89 4A 20 48 8B 81 ?? ?? ?? ?? 49 89 00 C3";
constexpr size_t kExecAttachDisp = 0x18;

constexpr uint32_t kOwner = 0x180, kUpdated = 0xB8, kVelocity = 0xD0, kMoveMode = 0x221, kController = 0x2D0;
constexpr uint32_t kAttachParent = 0xC8, kRider = 0xE30, kInput = 0x2E8;
constexpr uint8_t kMoveSwimming = 4;
constexpr uint64_t kCalmMask = (1ull << 1) | (1ull << 2) | (1ull << 5) | (1ull << 6) | (1ull << 14) | (1ull << 26);
constexpr double kRiderOnHorse = 300.0;

using TickFn = void (*)(void*, float, int, void*);
using ProcFn = uint8_t (*)(const void* pawn);
using BoolFn = bool (*)(const void* character);

struct Offsets { uint32_t root = 0, location = 0; } g_off;
void* g_orig = nullptr;
void* g_origHorse = nullptr;
ProcFn g_proc = nullptr;
BoolFn g_rootMotion = nullptr;
bool g_installed = false, g_horseInstalled = false;
std::atomic<int> g_mode{0}, g_hz{30}, g_horseMode{0};
double g_minDist = 10000.0;
float g_maxStep = 0.4f;
bool (*g_playerPos)(double*, double*, double*) = &NpcPacingPlayerPos;

std::atomic<uint64_t> g_calls{0}, g_qualified{0}, g_skipped{0}, g_overMax{0}, g_rootKept{0}, g_inputs{0};
std::atomic<uint64_t> g_hCalls{0}, g_hQualified{0}, g_hSkipped{0}, g_hRidden{0}, g_swimKept{0};

struct Entry {
    void* comp;
    const void* owner;
    FarPawnStep s;
    uint64_t lastQpc;
    uint64_t lastFrame;
    uint32_t emaUs;
    uint8_t slot;
    uint8_t slotK;
};
constexpr int kEntries = 2048, kMaxSlots = 8, kDtWindow = 15;
Entry g_tab[kEntries] = {};

uint64_t g_lastFrameStartUs = 0, g_gtFrame = 0;
float g_dtRing[kDtWindow] = {}, g_medianDt = 1.f / 60.f;
int g_dtCount = 0, g_dtPos = 0, g_curK = 1, g_rebalancedThisFrame = 0;
uint32_t g_slotEmaUs[kMaxSlots] = {}, g_frameSlotUs = 0;
uint8_t g_activeSlot = 0;
bool g_activeSlotValid = false;

template <class T>
T Field(const void* p, uint32_t off)
{
    return util::ReadUnaligned<T>(static_cast<const uint8_t*>(p) + off);
}

void AdvanceSlotFrame(float dt, float period, uint64_t startUs, bool forceAdvance)
{
    if (!forceAdvance && startUs == g_lastFrameStartUs) return;
    if (g_activeSlotValid && g_activeSlot < static_cast<uint8_t>(g_curK)) {
        const uint32_t prev = g_slotEmaUs[g_activeSlot];
        g_slotEmaUs[g_activeSlot] = prev ? ((prev * 7u + g_frameSlotUs + 4u) >> 3) : g_frameSlotUs;
    }
    g_frameSlotUs = 0;
    g_lastFrameStartUs = startUs;
    ++g_gtFrame;
    g_rebalancedThisFrame = 0;

    if (dt > 0.0005f && dt < 0.5f) {
        g_dtRing[g_dtPos] = dt;
        g_dtPos = (g_dtPos + 1) % kDtWindow;
        if (g_dtCount < kDtWindow) ++g_dtCount;
        float tmp[kDtWindow];
        memcpy(tmp, g_dtRing, static_cast<size_t>(g_dtCount) * sizeof(float));
        std::sort(tmp, tmp + g_dtCount);
        g_medianDt = tmp[g_dtCount / 2];
    }

    int nextK = g_curK;
    if (period <= 0.f || g_medianDt <= 0.0001f) {
        nextK = 1;
    } else {
        const float ratio = period / g_medianDt;
        if (g_dtCount <= 3) {
            nextK = std::clamp(static_cast<int>(std::floor(ratio + 0.5f)), 1, kMaxSlots);
        } else {
            while (nextK < kMaxSlots && ratio >= static_cast<float>(nextK) + 0.60f) ++nextK;
            while (nextK > 1 && ratio <= static_cast<float>(nextK) - 0.60f) --nextK;
        }
    }
    if (nextK != g_curK) {
        g_curK = nextK;
        memset(g_slotEmaUs, 0, sizeof g_slotEmaUs);
        g_activeSlotValid = false;
    }
    g_activeSlot = static_cast<uint8_t>(g_curK > 1 ? (g_gtFrame % static_cast<uint64_t>(g_curK)) : 0);
    g_activeSlotValid = true;
}

uint8_t PickLightestSlot(int k, uint32_t estUs)
{
    int best = 0;
    uint32_t bestLoad = g_slotEmaUs[0];
    for (int s = 1; s < k; ++s)
        if (g_slotEmaUs[s] < bestLoad) { bestLoad = g_slotEmaUs[s]; best = s; }
    g_slotEmaUs[best] += estUs ? estUs : 25u;
    return static_cast<uint8_t>(best);
}

float Phase(const void* comp)
{
    const uint64_t h = (reinterpret_cast<uintptr_t>(comp) >> 4) * 0x9E3779B97F4A7C15ull;
    return static_cast<float>((h >> 40) & 0xFFFF) / 65536.f;
}

Entry* Find(void* comp, const void* owner, uint64_t now)
{
    const uint64_t h = (reinterpret_cast<uintptr_t>(comp) >> 4) * 0x9E3779B97F4A7C15ull;
    const int start = static_cast<int>(h >> 53) & (kEntries - 1);
    const uint64_t freq = util::QpcFreq();
    Entry* free = nullptr;
    for (int i = 0; i < 16; ++i) {
        Entry& e = g_tab[(start + i) & (kEntries - 1)];
        if (e.comp == comp) {
            if (e.owner != owner) { e.owner = owner; e.s = FarPawnStep{}; e.lastFrame = 0; e.emaUs = 0; e.slot = 0xFF; e.slotK = 0; }
            return &e;
        }
        if (!free) {
            const uint64_t idle = now >= e.lastQpc ? (now - e.lastQpc) : 0;
            if (!e.comp || (idle > 10 * freq && e.s.acc == 0.f) || idle > 60 * freq) free = &e;
        }
    }
    if (!free) return nullptr;
    *free = {comp, owner, FarPawnStep{}, now, 0, 0, 0xFF, 0};
    return free;
}

double PeriodOf(int hz) { return hz <= 0 || hz >= 60 ? 0.0 : 1.0 / hz; }
bool Calm(int proc) { return proc > 0 && proc < 64 && ((kCalmMask >> proc) & 1); }
int Procedure(const void* pawn) { return g_proc(pawn); }

double Dist2(const double* a, double x, double y, double z)
{
    const double dx = a[0] - x, dy = a[1] - y, dz = a[2] - z;
    return dx * dx + dy * dy + dz * dz;
}

bool HorseQualifies(const uint8_t* horse, const double* hl, int hmode)
{
    const auto* rider = Field<const uint8_t*>(horse, kRider);
    if (rider) {
        if (hmode < 2) return false;
        const auto* rroot = Field<const uint8_t*>(rider, g_off.root);
        if (!rroot) return false;
        const auto* rl = reinterpret_cast<const double*>(rroot + g_off.location);
        if (Dist2(rl, hl[0], hl[1], hl[2]) > kRiderOnHorse * kRiderOnHorse) return false;
        if (!Calm(Procedure(rider))) return false;
    }
    if (Field<const void*>(horse, kController)) {
        if (!Calm(Procedure(horse))) return false;
    } else if (!rider) {
        return false;
    }
    if (rider) g_hRidden.fetch_add(1, std::memory_order_relaxed);
    return true;
}

enum Verdict { kNo, kYes, kRootMotion };

Verdict Qualifies(const uint8_t* c, int mode, double px, double py, double pz, bool horseComp, bool carrying)
{
    __try {
        const auto* pawn = Field<const uint8_t*>(c, kOwner);
        const auto* upd = Field<const uint8_t*>(c, kUpdated);
        if (!pawn || !upd) return kNo;
        if (carrying && g_rootMotion(pawn)) return kRootMotion;
        if (c[kMoveMode] == kMoveSwimming) { g_swimKept.fetch_add(1, std::memory_order_relaxed); return kNo; }
        const auto* l = reinterpret_cast<const double*>(upd + g_off.location);
        if (Dist2(l, px, py, pz) < g_minDist * g_minDist) return kNo;
        if (horseComp) {
            const int hmode = g_horseMode.load(std::memory_order_relaxed);
            if (hmode == 0 || !HorseQualifies(pawn, l, hmode)) return kNo;
        } else {
            if (Field<const void*>(upd, kAttachParent)) return kNo;
            if (!Calm(Procedure(pawn))) return kNo;
        }
        if (mode != 2) {
            const auto* v = reinterpret_cast<const double*>(c + kVelocity);
            if (v[0] * v[0] + v[1] * v[1] > 300.0 * 300.0) return kNo;
        }
        if (!carrying && g_rootMotion(pawn)) return kRootMotion;
        return kYes;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return kNo; }
}

void MeanInput(const uint8_t* comp, int k)
{
    __try {
        auto* pawn = Field<uint8_t*>(comp, kOwner);
        if (!pawn) return;
        auto* in = reinterpret_cast<double*>(pawn + kInput);
        if (in[0] == 0.0 && in[1] == 0.0 && in[2] == 0.0) return;
        const double f = 1.0 / k;
        in[0] *= f; in[1] *= f; in[2] *= f;
        g_inputs.fetch_add(1, std::memory_order_relaxed);
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
}

void TickCommon(void* self, float dt, int tickType, void* tf, bool horseComp)
{
    const auto orig = reinterpret_cast<TickFn>(horseComp ? g_origHorse : g_orig);
    (horseComp ? g_hCalls : g_calls).fetch_add(1, std::memory_order_relaxed);
    const int mode = g_mode.load(std::memory_order_relaxed);
    const bool on = horseComp ? g_horseMode.load(std::memory_order_relaxed) != 0 : mode != 0;
    double px, py, pz;
    if (!g_playerPos(&px, &py, &pz)) { orig(self, dt, tickType, tf); return; }
    const uint64_t q = util::NowTicks();
    const auto* c = static_cast<const uint8_t*>(self);
    const void* owner = nullptr;
    util::SafeReadAt(c, static_cast<ptrdiff_t>(kOwner), owner);
    Entry* e = Find(self, owner, q);
    if (!e) { orig(self, dt, tickType, tf); return; }
    e->lastQpc = q;
    double p = on ? PeriodOf(g_hz.load(std::memory_order_relaxed)) : 0.0;
    if (p > g_maxStep) p = g_maxStep;
    const float period = static_cast<float>(p);
    const bool carrying = e->s.acc > 0.f;
    Verdict v = kNo;
    if (period > 0.f || carrying) v = Qualifies(c, mode, px, py, pz, horseComp, carrying);
    if (v == kYes && period <= 0.f) v = kNo;
    if (v == kYes) (horseComp ? g_hQualified : g_qualified).fetch_add(1, std::memory_order_relaxed);
    if (v == kRootMotion) g_rootKept.fetch_add(1, std::memory_order_relaxed);
    float step = dt;
    const int frames = e->s.n + 1;
    uint64_t fStart = 0, fElapsed = 0;
    bool slottedQual = false;
    int slottedK = 1;
    if (NpcPacingFrameClock(&fStart, &fElapsed) && fStart != 0) {
        const bool forceAdv = (e->lastFrame == g_gtFrame && g_gtFrame != 0);
        AdvanceSlotFrame(dt, period, fStart, forceAdv);
        e->lastFrame = g_gtFrame;
        if (v == kYes) {
            const int k = g_curK;
            slottedK = k;
            if (e->slot >= static_cast<uint8_t>(k)) {
                e->slot = PickLightestSlot(k, e->emaUs);
                e->slotK = static_cast<uint8_t>(k);
            }
            const float have = e->s.acc + dt;
            const bool dueSlot = (k <= 1) || (static_cast<int>(g_gtFrame % static_cast<uint64_t>(k)) == static_cast<int>(e->slot));
            const bool overMax = (have + g_medianDt > g_maxStep) || (have + dt > g_maxStep);
            if (!dueSlot && !overMax) {
                e->s.acc = have;
                ++e->s.n;
                (horseComp ? g_hSkipped : g_skipped).fetch_add(1, std::memory_order_relaxed);
                return;
            }
            step = have;
            e->s.acc = 0.f;
            e->s.n = 0;
            slottedQual = true;
        } else if (v == kRootMotion) {
            step = dt;
            e->s.n = 0;
        } else {
            step = dt + e->s.acc;
            e->s.acc = 0.f;
            e->s.n = 0;
        }
    } else if (!FarPawnDecide(e->s, dt, period, g_maxStep, v == kYes, v == kRootMotion, Phase(self), &step)) {
        (horseComp ? g_hSkipped : g_skipped).fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (frames > 1) MeanInput(c, frames);
    if (step > g_maxStep + 0.0005f && step > dt + 0.0005f) g_overMax.fetch_add(1, std::memory_order_relaxed);
    if (slottedQual) {
        const uint64_t t0 = util::NowTicks();
        orig(self, step, tickType, tf);
        const uint32_t us = static_cast<uint32_t>(std::min<double>(util::TicksToUs(util::NowTicks() - t0), 20000.0));
        e->emaUs = e->emaUs ? ((e->emaUs * 3u + us + 2u) >> 2) : us;
        g_frameSlotUs += us;
        if (e->slotK != static_cast<uint8_t>(slottedK)) {
            e->slot = PickLightestSlot(slottedK, e->emaUs);
            e->slotK = static_cast<uint8_t>(slottedK);
        } else if (slottedK > 1 && g_rebalancedThisFrame < 2 && e->emaUs >= 15u) {
            const uint32_t myLoad = g_slotEmaUs[e->slot];
            int minS = 0;
            uint32_t minL = g_slotEmaUs[0];
            for (int s = 1; s < slottedK; ++s)
                if (g_slotEmaUs[s] < minL) { minL = g_slotEmaUs[s]; minS = s; }
            if (minS != static_cast<int>(e->slot) && minL + e->emaUs + 60u < myLoad) {
                g_slotEmaUs[e->slot] = myLoad > e->emaUs ? (myLoad - e->emaUs) : 0u;
                g_slotEmaUs[minS] += e->emaUs;
                e->slot = static_cast<uint8_t>(minS);
                ++g_rebalancedThisFrame;
            }
        }
    } else {
        orig(self, step, tickType, tf);
    }
}

void HookTick(void* self, float dt, int tickType, void* tf) { TickCommon(self, dt, tickType, tf, false); }
void HookTickHorse(void* self, float dt, int tickType, void* tf) { TickCommon(self, dt, tickType, tf, true); }

std::vector<uint32_t> ReflectedOffsets(const GameModule& game, const char* name)
{
    std::vector<const uint8_t*> strs;
    const size_t n = strlen(name) + 1;
    const uint8_t* end = game.rdata.end;
    for (const uint8_t* p = game.rdata.begin + 1; p + n <= end; ++p) {
        p = static_cast<const uint8_t*>(memchr(p, name[0], end - p));
        if (!p || p + n > end) break;
        if (p[-1] == 0 && memcmp(p, name, n) == 0) strs.push_back(p);
    }
    std::vector<uint32_t> out;
    if (strs.empty()) return out;
    for (auto* const* s = reinterpret_cast<void* const*>(game.rdata.begin); s + 7 <= reinterpret_cast<void* const*>(end); ++s)
        for (const uint8_t* str : strs)
            if (*s == str) {
                const auto* params = reinterpret_cast<const uint8_t*>(s);
                if (util::ReadUnaligned<uint16_t>(params + 0x30) == 1)
                    out.push_back(util::ReadUnaligned<uint16_t>(params + 0x32));
            }
    return out;
}

bool Reflected(const GameModule& game, const char* name, uint32_t off)
{
    const auto offs = ReflectedOffsets(game, name);
    return std::find(offs.begin(), offs.end(), off) != offs.end();
}

uint8_t* NativeThunk(const GameModule& game, const char* name, const char* pattern)
{
    const size_t n = strlen(name) + 1;
    std::vector<const uint8_t*> strs;
    for (const uint8_t* p = game.rdata.begin + 1; p + n <= game.rdata.end; ++p) {
        p = static_cast<const uint8_t*>(memchr(p, name[0], game.rdata.end - p));
        if (!p || p + n > game.rdata.end) break;
        if (p[-1] == 0 && memcmp(p, name, n) == 0) strs.push_back(p);
    }
    if (strs.empty()) return nullptr;
    const auto pat = ParsePattern(pattern);
    uint8_t* found = nullptr;
    int hits = 0;
    for (const Section* sec : {&game.rdata, &game.data})
        for (uint8_t* q = sec->begin; q + 16 <= sec->end; q += 8) {
            const auto* const s = *reinterpret_cast<const uint8_t* const*>(q);
            if (std::find(strs.begin(), strs.end(), s) == strs.end()) continue;
            auto* const code = *reinterpret_cast<uint8_t* const*>(q + 8);
            if (!game.text.Contains(code) || !game.text.Contains(code + 32) || !MatchesAt(code, pat)) continue;
            if (code != found) ++hits;
            found = code;
        }
    return hits == 1 ? found : nullptr;
}

bool InVtable(const GameModule& game, void* const* vt, const uint8_t* fn)
{
    int found = 0;
    for (int i = 0; i < kVtScan && game.rdata.Contains(vt + i); ++i) found += vt[i] == fn;
    return found == 1;
}

bool CommitFarPawnSlot(void** slot, bool liveExposed, const rollback::RollbackOps& ops = {},
                       rollback::RollbackOutcome* outOutcome = nullptr)
{
    if (!slot) return false;
    void* const orig = *slot;
    g_orig = orig;
    const rollback::PatchSite site = rollback::PatchSite::MakePointerWithOrig(slot, orig, reinterpret_cast<void*>(&HookTick));
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), nullptr, {}, liveExposed, "farmove", ops);
    if (outOutcome) *outOutcome = ro;
    if (!ro.applied) {
        if (ro.canClearOriginals) g_orig = nullptr;
        return false;
    }
    g_installed = true;
    return true;
}

bool CommitFarHorseSlot(void** slot, bool liveExposed, const rollback::RollbackOps& ops = {},
                        rollback::RollbackOutcome* outOutcome = nullptr)
{
    if (!slot) return false;
    void* const orig = *slot;
    g_origHorse = orig;
    const rollback::PatchSite site = rollback::PatchSite::MakePointerWithOrig(slot, orig, reinterpret_cast<void*>(&HookTickHorse));
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), nullptr, {}, liveExposed, "farmove-horse", ops);
    if (outOutcome) *outOutcome = ro;
    if (!ro.applied) {
        if (ro.canClearOriginals) g_origHorse = nullptr;
        return false;
    }
    g_horseInstalled = true;
    return true;
}

}  // namespace

bool FarPawnDecide(FarPawnStep& s, float dt, float period, float maxStep, bool qualifies, bool rootMotion, float phase, float* step)
{
    if (qualifies) {
        bool first = false;
        if (s.thr < 0.f) { s.thr = s.acc + period * phase; first = true; }
        const float have = s.acc + dt;
        const float thr = std::min(s.thr, period);
        if (have < (first ? thr : thr - 0.5f * dt) && have + dt <= maxStep) { s.acc = have; ++s.n; return false; }
        s.thr = period;
        *step = have;
        s.acc = 0.f;
    } else if (rootMotion) {
        s.thr = -1.f;
        *step = dt;
    } else {
        s.thr = -1.f;
        *step = dt + s.acc;
        s.acc = 0.f;
    }
    s.n = 0;
    return true;
}

bool FarPawnMoveDiscover(const GameModule& game, uint32_t rootOffset, FarPawnMoveDiscovery* out)
{
    *out = FarPawnMoveDiscovery{};
    const auto fail = [&](const char* what) { out->missing = what; return false; };
    uint8_t* const pairedCtor = pat::FindUnique(game.text, kPairedCtor);
    if (!pairedCtor) return fail("the paired movement component's constructor");
    out->pawnVtable = reinterpret_cast<void**>(RipTarget(pairedCtor + kPairedVtLea, 3, 7));
    if (!game.rdata.Contains(out->pawnVtable)) return fail("the paired movement component's vtable");
    uint8_t* const tick = pat::FindUnique(game.text, kTick);
    if (!tick || out->pawnVtable[kSlot] != tick) return fail("CMC TickComponent in slot 127");
    out->tick = tick;
    uint8_t* const rm = pat::FindUnique(game.text, kTickRootMotion);
    uint8_t* const upd = pat::FindUnique(game.text, kTickUpdated);
    if (!rm || rm < tick || rm >= tick + kTickBodySpan || !upd || upd < tick || upd >= tick + kTickBodySpan)
        return fail("TickComponent's CharacterOwner / Mesh / UpdatedComponent reads");
    out->isRootMotion = pat::FollowCall(rm + kTickRootMotionCall);
    if (!out->isRootMotion || !game.text.Contains(out->isRootMotion) || !MatchesAt(out->isRootMotion, ParsePattern(kIsRootMotion)))
        return fail("ACharacter::IsPlayingRootMotion");
    uint8_t* const swim = pat::FindUnique(game.text, kIsSwimming);
    uint8_t* const vel = pat::FindUnique(game.text, kUpdateVelocity);
    if (!swim || !InVtable(game, out->pawnVtable, swim) || !vel || !InVtable(game, out->pawnVtable, vel))
        return fail("the vtable's IsSwimming / UpdateComponentVelocity (MovementMode, Velocity)");
    uint8_t* const proc = pat::FindUnique(game.text, kGetProc);
    if (!proc || memcmp(proc - kGetProcBody, kGetProcPrologue, sizeof kGetProcPrologue) != 0)
        return fail("GetCurrentProcedureType");
    out->getProc = proc - kGetProcBody;
    uint8_t* const getAttach = NativeThunk(game, "GetAttachParent", kExecGetAttachParent);
    if (!getAttach || util::ReadUnaligned<uint32_t>(getAttach + kExecAttachDisp) != kAttachParent)
        return fail("USceneComponent's execGetAttachParent (AttachParent)");
    out->getAttachParent = getAttach;
    if (!Reflected(game, "ControlInputVector", kInput) || (rootOffset && !Reflected(game, "RootComponent", rootOffset)))
        return fail("the property tables' ControlInputVector / RootComponent");
    for (uint8_t* h : FindAll(game.text, ParsePattern(kHorseCtor)))
        if (pat::FollowCall(h + kHorseCtorCall) == pairedCtor) {
            if (out->horseVtable) { out->horseVtable = nullptr; break; }
            out->horseVtable = reinterpret_cast<void**>(RipTarget(h + kHorseVtLea, 3, 7));
        }
    if (out->horseVtable && (!game.rdata.Contains(out->horseVtable) || out->horseVtable[kSlot] != tick ||
                             !Reflected(game, "Rider", kRider)))
        out->horseVtable = nullptr;
    return true;
}

bool InstallFarPawnMove(bool beforeGameCode, int mode, int hz, int horseMode, int minDistance, int maxStepMs)
{
    if (g_installed) return true;
    if (!beforeGameCode) { Log("[farmove] FarPawnMoveHalfRate: start-up only (loaded late here), not installed"); return false; }
    NpcPacingInfoOut pi{};
    if (!NpcPacingInfo(&pi) || !pi.rootOffset || !pi.locationOffset) {
        Log("[farmove] FarPawnMoveHalfRate: needs NpcCreationPacing (the player's position), not installed");
        return false;
    }
    FarPawnMoveDiscovery d;
    if (!FarPawnMoveDiscover(Game(), pi.rootOffset, &d)) {
        Log("[farmove] FarPawnMoveHalfRate: %s not recognised, not installed", d.missing);
        return false;
    }
    g_off = {pi.rootOffset, pi.locationOffset};
    g_proc = reinterpret_cast<ProcFn>(d.getProc);
    g_rootMotion = reinterpret_cast<BoolFn>(d.isRootMotion);
    g_minDist = std::max(1000, minDistance);
    g_maxStep = static_cast<float>(std::clamp(maxStepMs, 20, 1000)) / 1000.f;
    SetFarPawnMove(mode, hz, horseMode);
    if (!CommitFarPawnSlot(&d.pawnVtable[kSlot], /*liveExposed=*/!beforeGameCode)) {
        Log("[farmove] FarPawnMoveHalfRate: vtable slot not writable, not installed");
        return false;
    }
    if (d.horseVtable) (void)CommitFarHorseSlot(&d.horseVtable[kSlot], /*liveExposed=*/!beforeGameCode);
    Log("[farmove] FarPawnMoveHalfRate installed (VPairedPawnMovementComponent exe+0x%llX slot %d%s): FarPawnMoveHalfRate=%d, "
        "FarPawnMoveHz=%d, FarHorseMove=%d, min distance %.0f, max step %.0f ms",
        static_cast<unsigned long long>(npc::RvaOf(Game(), d.pawnVtable)), kSlot,
        g_horseInstalled ? ", horses too" : "; horses not covered (their constructor, vtable or Rider not recognised)",
        g_mode.load(), g_hz.load(), g_horseMode.load(), g_minDist, g_maxStep * 1000.f);
    return true;
}

void SetFarPawnMove(int mode, int hz, int horseMode)
{
    g_mode.store(mode == 1 || mode == 2 ? mode : 0, std::memory_order_relaxed);
    g_hz.store(std::clamp(hz, 1, 60), std::memory_order_relaxed);
    g_horseMode.store(std::clamp(horseMode, 0, 2), std::memory_order_relaxed);
}

void LogFarPawnMoveStats()
{
    if (!g_installed) return;
    static uint64_t last[11] = {};
    const uint64_t now[11] = {g_calls.load(), g_qualified.load(), g_skipped.load(), g_rootKept.load(), g_inputs.load(),
                              g_overMax.load(), g_swimKept.load(), g_hCalls.load(), g_hQualified.load(), g_hRidden.load(),
                              g_hSkipped.load()};
    if (now[1] == last[1] && now[8] == last[8] && now[3] == last[3]) return;
    uint64_t d[11];
    for (int i = 0; i < 11; ++i) d[i] = now[i] - last[i];
    memcpy(last, now, sizeof last);
    Log("[farmove] pawns: ticks %llu, qualified %llu, skipped %llu (%d Hz); root motion kept %llu, inputs averaged %llu, steps over "
        "the max %llu, swimming %llu; horses: ticks %llu, qualified %llu (ridden %llu), skipped %llu",
        static_cast<unsigned long long>(d[0]), static_cast<unsigned long long>(d[1]), static_cast<unsigned long long>(d[2]),
        g_hz.load(), static_cast<unsigned long long>(d[3]), static_cast<unsigned long long>(d[4]),
        static_cast<unsigned long long>(d[5]), static_cast<unsigned long long>(d[6]), static_cast<unsigned long long>(d[7]),
        static_cast<unsigned long long>(d[8]), static_cast<unsigned long long>(d[9]), static_cast<unsigned long long>(d[10]));
}

#ifdef OPF_SELFTEST
void FarPawnMoveTestSetup(const FarPawnMoveTestFakes& f)
{
    g_off = {f.rootOffset, f.locationOffset};
    g_proc = reinterpret_cast<ProcFn>(f.getProc);
    g_rootMotion = reinterpret_cast<BoolFn>(f.isRootMotion);
    g_playerPos = f.playerPos ? f.playerPos : &NpcPacingPlayerPos;
    g_orig = g_origHorse = f.origTick;
    g_minDist = 10000.0;
    g_maxStep = 0.4f;
    memset(g_tab, 0, sizeof g_tab);
    g_lastFrameStartUs = g_gtFrame = 0;
    g_dtCount = g_dtPos = g_rebalancedThisFrame = 0;
    g_medianDt = 1.f / 60.f;
    g_curK = 1;
    memset(g_slotEmaUs, 0, sizeof g_slotEmaUs);
    g_frameSlotUs = 0;
    g_activeSlot = 0;
    g_activeSlotValid = false;
}

void FarPawnMoveTestTick(void* comp, float dt, bool horse) { TickCommon(comp, dt, 0, nullptr, horse); }

const char* FarPawnMoveTestRollback()
{
    void* const savedOrig = g_orig, *const savedOrigHorse = g_origHorse;
    const bool savedInstalled = g_installed, savedHorseInstalled = g_horseInstalled;
    const int savedMode = g_mode.load(), savedHz = g_hz.load(), savedHorseMode = g_horseMode.load();
    auto* const savedPlayerPos = g_playerPos;
    const uint64_t savedCalls = g_calls.load(), savedHCalls = g_hCalls.load();

    struct Mock { bool failRestore = false; int writeCalls = 0, tickCalls = 0; float lastDt = 0.f; };
    static Mock* s_m = nullptr;
    auto fakeOrigTick = +[](void*, float dt, int, void*) { if (s_m) { ++s_m->tickCalls; s_m->lastDt = dt; } };
    auto noPlayerPos = +[](double*, double*, double*) -> bool { return false; };
    auto writePtr = +[](void** slot, void* value) -> bool {
        const int n = s_m ? ++s_m->writeCalls : 0;
        if (n == 1) { *slot = value; return false; }
        if (s_m && s_m->failRestore) return false;
        *slot = value;
        return true;
    };

    const char* fail = nullptr;
    g_playerPos = noPlayerPos;
    rollback::RollbackOps ops{};
    ops.writePointer = writePtr;

    // 1. Horse slot failed restore -> retains g_origHorse non-null and callable.
    {
        void* horseSlot = reinterpret_cast<void*>(fakeOrigTick);
        g_origHorse = nullptr; g_horseInstalled = false;
        Mock m{true, 0, 0, 0.f}; s_m = &m;
        rollback::RollbackOutcome ro{};
        const bool ok = CommitFarHorseSlot(&horseSlot, false, ops, &ro);
        if (ok || ro.allRestored || ro.canClearOriginals || g_horseInstalled || m.writeCalls != 2 ||
            horseSlot != reinterpret_cast<void*>(&HookTickHorse) || g_origHorse != reinterpret_cast<void*>(fakeOrigTick)) {
            fail = "farmove rollback horse retained: expected g_origHorse preserved after failed restore";
        } else {
            reinterpret_cast<TickFn>(horseSlot)(nullptr, 0.025f, 0, nullptr);
            if (m.tickCalls != 1 || m.lastDt != 0.025f)
                fail = "farmove rollback horse retained: surviving horse hook did not forward to g_origHorse";
        }
        s_m = nullptr;
    }
    // 2. Horse slot clean restore -> restores slot and clears g_origHorse.
    if (!fail) {
        void* horseSlot = reinterpret_cast<void*>(fakeOrigTick);
        g_origHorse = nullptr; g_horseInstalled = false;
        Mock m{false, 0, 0, 0.f}; s_m = &m;
        rollback::RollbackOutcome ro{};
        const bool ok = CommitFarHorseSlot(&horseSlot, false, ops, &ro);
        s_m = nullptr;
        if (ok || !ro.allRestored || !ro.canClearOriginals || g_horseInstalled || m.writeCalls != 2 ||
            horseSlot != reinterpret_cast<void*>(fakeOrigTick) || g_origHorse != nullptr)
            fail = "farmove rollback horse clean: expected restored slot and cleared g_origHorse";
    }
    // 3. Pawn slot failed restore -> retains g_orig non-null and callable.
    if (!fail) {
        void* pawnSlot = reinterpret_cast<void*>(fakeOrigTick);
        g_orig = nullptr; g_installed = false;
        Mock m{true, 0, 0, 0.f}; s_m = &m;
        rollback::RollbackOutcome ro{};
        const bool ok = CommitFarPawnSlot(&pawnSlot, false, ops, &ro);
        if (ok || ro.allRestored || ro.canClearOriginals || g_installed || m.writeCalls != 2 ||
            pawnSlot != reinterpret_cast<void*>(&HookTick) || g_orig != reinterpret_cast<void*>(fakeOrigTick)) {
            fail = "farmove rollback pawn retained: expected g_orig preserved after failed restore";
        } else {
            reinterpret_cast<TickFn>(pawnSlot)(nullptr, 0.033f, 0, nullptr);
            if (m.tickCalls != 1 || m.lastDt != 0.033f)
                fail = "farmove rollback pawn retained: surviving pawn hook did not forward to g_orig";
        }
        s_m = nullptr;
    }

    g_orig = savedOrig; g_origHorse = savedOrigHorse;
    g_installed = savedInstalled; g_horseInstalled = savedHorseInstalled;
    g_mode.store(savedMode); g_hz.store(savedHz); g_horseMode.store(savedHorseMode);
    g_playerPos = savedPlayerPos;
    g_calls.store(savedCalls); g_hCalls.store(savedHCalls);
    return fail;
}
#endif

}  // namespace opf
