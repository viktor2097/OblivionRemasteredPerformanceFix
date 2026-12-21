// PacingGateShownHoldMs / PacingGateShownHoldEnd: visual-only dither hold of a far character's spawn fade-in while
// PacingBaseGate holds its heavy units (appearance / equipment), then smoothly converges to the game's own fade end.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr char kApplier[] =
    "40 55 56 57 41 54 41 55 48 8D AC 24 ?? ?? ?? ?? 48 81 EC ?? ?? ?? ?? 0F 29 BC 24 ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? "
    "48 33 C4 48 89 85 ?? ?? ?? ?? 48 8D B1 ?? ?? 00 00 33 FF 0F 28 FB 45 0F B6 E0 4C 8B EA 89 7E 08 39 7E 0C";
constexpr size_t kPrologue = 6;

struct BodyField {
    size_t at;
    const char* bytes;
    size_t len;
};
constexpr BodyField kState = {0x0D, "\x8B\x89", 2};
constexpr BodyField kRate = {0x25, "\xF3\x0F\x59\x8B", 4};
constexpr BodyField kValue = {0x2D, "\xF3\x0F\x58\x8B", 4};
constexpr BodyField kMax = {0x35, "\x0F\x2F\x8B", 3};
constexpr BodyField kOwner = {0x5B, "\x48\x8B\xBB", 3};
constexpr BodyField kActorComp = {0x96, "\x48\x8B\x87", 3};
constexpr BodyField kFloor = {0xA6, "\xF3\x0F\x10\x98", 4};
constexpr BodyField kValue2 = {0xAE, "\xF3\x0F\x5F\x9B", 4};
constexpr size_t kBodyTailJmp = 0xC0;

using ApplyFn = void (*)(uint8_t* comp, uint8_t* owner, bool doDither, float scale);

struct Layout {
    uint32_t state = 0, rate = 0, value = 0, max = 0, owner = 0, actorComp = 0, floor = 0;
};

enum : uint8_t { kFree = 0, kHold, kConv, kDone };
enum : uint8_t { kWhyNone = 0, kWhyRan, kWhyBound, kWhyClock };

struct Slot {
    uintptr_t comp, owner;
    uint64_t openUs;
    float h, hRel, vRel, lastV;
    uint8_t phase, why;
    float onFirst;
    uint8_t onSeen;
    uint64_t lastUs;
    uint8_t eqFirst;
    uint64_t eqUs;
    int32_t ownerIdx;
    uint8_t eqLate;
};
constexpr int kSlots = 64, kFading = 128, kEqNotes = 16;
constexpr float kOpenWindow = 0.25f, kStockRate = 4.0f, kDueSoft = 0.5f;
constexpr uint64_t kStaleUs = 2000000, kEqDeadlineUs = 100000, kLiveUs = 100000, kSweepEveryUs = 250000, kEqNoteUs = 500000;

struct EqNote {
    uintptr_t owner;
    int32_t idx;
    uint64_t us;
};

struct State {
    bool found = false, installed = false;
    uint8_t* applier = nullptr;
    ApplyFn orig = nullptr;
    Layout l;
    Slot slot[kSlots] = {};
    int active = 0;
#ifdef OPF_SELFTEST
    bool (*testHeld)(uintptr_t owner) = nullptr;
    uint64_t (*testNow)() = nullptr;
    int testGt = -1;
    bool (*testQueued)(uintptr_t) = nullptr;
#endif
    uint32_t list = 0, onScreen = 0, epoch = 0;
    uintptr_t fadeComp[kFading] = {}, fadeOwner[kFading] = {};
    int fadeNext = 0;
    float loggedRate = -1.0f, loggedMax = -1.0f;
    int rateLogs = 0;
    EqNote eqNote[kEqNotes] = {};
    int eqNext = 0;
    uint64_t sweptUs = 0;
} a;

std::atomic<int> g_holdMs{0};
std::atomic<int> g_endTenths{10};
std::atomic<uint32_t> g_epoch{0};
std::atomic<uint64_t> s_calls{0}, s_raised{0}, s_opened{0}, s_late{0}, s_full{0}, s_relRan{0}, s_relBound{0}, s_relClock{0},
    s_ended{0}, s_dropped{0}, s_below{0}, s_offGt{0}, s_faults{0}, s_holdUsSum{0}, s_holdUsMax{0}, s_dueNow{0}, s_dueSoft{0},
    s_aiEarly{0}, s_drawn{0}, s_notDrawn{0}, s_aiEarlyHeld{0}, s_reused{0}, s_eqFirst{0}, s_dueReplayMax{0}, s_swept{0},
    s_eqBefore{0}, s_eqDeadline{0};

uint64_t NowUs()
{
#ifdef OPF_SELFTEST
    if (a.testNow) return a.testNow();
#endif
    return util::NowUs();
}

bool OnGt()
{
#ifdef OPF_SELFTEST
    if (a.testGt >= 0) return a.testGt != 0;
#endif
    return NpcPacingOnGameThread();
}

bool Held(uintptr_t owner)
{
#ifdef OPF_SELFTEST
    if (a.testHeld) return a.testHeld(owner);
#endif
    return NpcGateHoldsActor(owner);
}

int32_t OwnerIndex(uintptr_t owner)
{
    int32_t idx = INT32_MIN;
    if (!owner || !util::SafeReadAt(reinterpret_cast<const void*>(owner), 0xC, idx)) return INT32_MIN;
    return idx;
}

bool LiveHold(const Slot& s, uint64_t now)
{
    return s.phase == kHold && now >= s.lastUs && now - s.lastUs < kLiveUs && OwnerIndex(s.owner) == s.ownerIdx;
}

Slot* FindSlot(uintptr_t comp)
{
    if (!comp) return nullptr;
    for (Slot& s : a.slot)
        if (s.phase != kFree && s.comp == comp) return &s;
    return nullptr;
}

void FreeSlot(Slot* s)
{
    if (s->phase == kHold || s->phase == kConv) --a.active;
    s->phase = kFree;
    s->comp = s->owner = 0;
}

Slot* TakeSlot(Slot& s, uintptr_t comp, uintptr_t owner, uint64_t now)
{
    s = Slot{};
    s.comp = comp, s.owner = owner, s.lastUs = now;
    s.phase = kFree, s.why = kWhyNone;
    return &s;
}

Slot* AllocSlot(uintptr_t comp, uintptr_t owner, uint64_t now)
{
    for (Slot& s : a.slot)
        if (s.phase == kFree) return TakeSlot(s, comp, owner, now);
    for (Slot& s : a.slot)
        if (s.phase == kDone) return TakeSlot(s, comp, owner, now);
    for (Slot& s : a.slot)
        if ((s.phase == kHold || s.phase == kConv) && now > s.lastUs && now - s.lastUs >= kStaleUs) {
            --a.active;
            s_reused.fetch_add(1, std::memory_order_relaxed);
            return TakeSlot(s, comp, owner, now);
        }
    return nullptr;
}

void SweepStale(uint64_t now)
{
    if (now >= a.sweptUs && now - a.sweptUs < kSweepEveryUs) return;
    a.sweptUs = now;
    for (Slot& s : a.slot)
        if ((s.phase == kHold || s.phase == kConv) && now > s.lastUs && now - s.lastUs >= kStaleUs) {
            FreeSlot(&s);
            s_swept.fetch_add(1, std::memory_order_relaxed);
        }
}

void OpenHold(Slot* s, uintptr_t owner, float mx, uint64_t now)
{
    s->phase = kHold;
    s->h = mx;
    s->openUs = now;
    s->ownerIdx = OwnerIndex(owner);
    ++a.active;
    s_opened.fetch_add(1, std::memory_order_relaxed);
    for (EqNote& e : a.eqNote) {
        if (e.owner != owner) continue;
        if (e.idx == s->ownerIdx && now >= e.us && now - e.us <= kEqNoteUs) {
            s->eqFirst = 1;
            s->eqUs = e.us;
            s_eqFirst.fetch_add(1, std::memory_order_relaxed);
            s_eqBefore.fetch_add(1, std::memory_order_relaxed);
        }
        e = EqNote{};
    }
}

void NoteFading(uintptr_t comp, uintptr_t owner, int state)
{
    int k = -1, empty = -1;
    for (int i = 0; i < kFading && k < 0; ++i) {
        if (a.fadeComp[i] == comp) k = i;
        else if (empty < 0 && !a.fadeComp[i]) empty = i;
    }
    if (state == 1) {
        if (k < 0) {
            if (empty < 0) { empty = a.fadeNext; a.fadeNext = (a.fadeNext + 1) % kFading; }
            k = empty;
            a.fadeComp[k] = comp;
        }
        a.fadeOwner[k] = owner;
        return;
    }
    if (k < 0) return;
    const bool sameOwner = a.fadeOwner[k] == owner;
    a.fadeComp[k] = 0, a.fadeOwner[k] = 0;
    if (state != 0 || !sameOwner) return;
#ifdef OPF_SELFTEST
    const bool queued = a.testQueued ? a.testQueued(owner) : NpcGateActorQueued(owner);
    const bool gated = a.testHeld ? a.testHeld(owner) : NpcGateActorGated(owner);
#else
    const bool queued = NpcGateActorQueued(owner);
    const bool gated = NpcGateActorGated(owner);
#endif
    if (queued) {
        s_aiEarly.fetch_add(1, std::memory_order_relaxed);
        if (gated) s_aiEarlyHeld.fetch_add(1, std::memory_order_relaxed);
    }
}

void ClearFading()
{
    for (int i = 0; i < kFading; ++i) a.fadeComp[i] = a.fadeOwner[i] = 0;
    a.fadeNext = 0;
}

void Release(Slot* s, float v, uint64_t now, uint8_t why)
{
    if (s->onSeen) (s->onSeen == 2 ? s_drawn : s_notDrawn).fetch_add(1, std::memory_order_relaxed);
    s->phase = kConv;
    s->why = why;
    s->hRel = s->h;
    s->vRel = std::max(v, 1e-3f);
    (why == kWhyRan ? s_relRan : why == kWhyBound ? s_relBound : s_relClock).fetch_add(1, std::memory_order_relaxed);
    const uint64_t held = now > s->openUs ? now - s->openUs : 0;
    s_holdUsSum.fetch_add(held, std::memory_order_relaxed);
    util::AtomicMax(s_holdUsMax, held);
}

float Step(uintptr_t comp, uintptr_t owner, int state, float v, float mx, float arg, uint64_t now, float rate)
{
    const uint32_t epoch = g_epoch.load(std::memory_order_relaxed);
    if (epoch != a.epoch) {
        for (Slot& x : a.slot) x.phase = kFree;
        a.active = 0;
        a.epoch = epoch;
        ClearFading();
        for (EqNote& e : a.eqNote) e = EqNote{};
    }
    NoteFading(comp, owner, state);
    Slot* s = FindSlot(comp);
    if (s && s->owner != owner) { FreeSlot(s); s = nullptr; }
    if (s) s->lastUs = now;
    SweepStale(now);
    if (state != 1 || !(mx > 0.5f && mx <= 10.0f) || !(v >= 0.0f && v <= mx + 1e-3f)) {
        if (s) {
            (state == 0 ? s_ended : s_dropped).fetch_add(1, std::memory_order_relaxed);
            FreeSlot(s);
        }
        return arg;
    }
    if (s && v > s->lastV + 1e-4f) { FreeSlot(s); s = nullptr; }
    const bool held = Held(owner);
    if (!s) {
        if (!held) return arg;
        s = AllocSlot(comp, owner, now);
        if (!s) { s_full.fetch_add(1, std::memory_order_relaxed); return arg; }
        s->lastV = v;
        if (v < mx - kOpenWindow) { s->phase = kDone; s_late.fetch_add(1, std::memory_order_relaxed); return arg; }
        OpenHold(s, owner, mx, now);
    }
    s->lastV = v;
    if (s->phase == kHold) {
        const uint64_t boundUs = static_cast<uint64_t>(std::max(0, g_holdMs.load(std::memory_order_relaxed))) * 1000;
        if (!held) Release(s, v, now, kWhyRan);
        else if (now - s->openUs >= boundUs) Release(s, v, now, kWhyBound);
        else if (v <= (ShownHoldEndValue() + kDueSoft) * rate / kStockRate) Release(s, v, now, kWhyClock);
    }
    if (s->phase == kConv) {
        s->h = std::min(s->h, std::max(0.0f, s->hRel * v / s->vRel));
        if (s->h <= 0.0f) { s->phase = kDone; --a.active; }
    }
    if (s->phase != kHold && s->phase != kConv) return arg;
    if (arg >= s->h) return arg;
    s_raised.fetch_add(1, std::memory_order_relaxed);
    return s->h;
}

float Decide(uint8_t* comp, uint8_t* owner, float arg)
{
    if (!OnGt()) {
        if (a.active) s_offGt.fetch_add(1, std::memory_order_relaxed);
        return arg;
    }
    s_calls.fetch_add(1, std::memory_order_relaxed);
    __try {
        if (!comp || !owner) return arg;
        if (*reinterpret_cast<uint8_t* const*>(comp + a.l.owner) != owner ||
            *reinterpret_cast<uint8_t* const*>(owner + a.l.actorComp) != comp)
            return arg;
        const int32_t state = *reinterpret_cast<const int32_t*>(comp + a.l.state);
        const float v = *reinterpret_cast<const float*>(comp + a.l.value);
        const float mx = *reinterpret_cast<const float*>(comp + a.l.max);
        float rate = *reinterpret_cast<const float*>(comp + a.l.rate);
        if (state == 1 && a.rateLogs < 8 && (a.rateLogs == 0 || ((rate != kStockRate || mx != 5.0f) && (rate != a.loggedRate || mx != a.loggedMax)))) {
            ++a.rateLogs;
            a.loggedRate = rate, a.loggedMax = mx;
            Log("[shownhold] fade rate %.3f per second, max %.3f%s", rate, mx,
                rate == kStockRate && mx == 5.0f ? " (as assumed)" : ": not 4 / 5, the hold's thresholds follow the rate");
        }
        if (!(rate >= 0.5f && rate <= 20.0f)) rate = kStockRate;
        const float shown =
            Step(reinterpret_cast<uintptr_t>(comp), reinterpret_cast<uintptr_t>(owner), state, v, mx, arg, NowUs(), rate);
        if (shown < arg) { s_below.fetch_add(1, std::memory_order_relaxed); return arg; }
        return shown;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        s_faults.fetch_add(1, std::memory_order_relaxed);
        return arg;
    }
}

void ApplyHook(uint8_t* comp, uint8_t* owner, bool doDither, float scale)
{
    if (g_holdMs.load(std::memory_order_relaxed) > 0) scale = Decide(comp, owner, scale);
    a.orig(comp, owner, doDither, scale);
}

bool ReadField(const uint8_t* body, const BodyField& f, uint32_t* out)
{
    if (memcmp(body + f.at, f.bytes, f.len) != 0) return false;
    *out = util::ReadUnaligned<uint32_t>(body + f.at + f.len);
    return *out >= 0x30 && *out < 0x1000;
}

bool Find()
{
    if (a.found) return true;
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kApplier));
    uint32_t jr = 0, br = 0, lo = 0, cl = 0, sr = 0;
    if (hits.size() != 1 || !FadeInUnseenInfo(&jr, &br, &lo, &cl, &sr)) {
        Log("[shownhold] the fade's applier was not recognised (%zu matches) or the fade tick not found: PacingGateShownHoldMs "
            "not available", hits.size());
        return false;
    }
    const uint8_t* const body = game.base + br;
    Layout l;
    if (!ReadField(body, kState, &l.state) || !ReadField(body, kRate, &l.rate) || !ReadField(body, kValue, &l.value) ||
        !ReadField(body, kMax, &l.max) || !ReadField(body, kOwner, &l.owner) || !ReadField(body, kActorComp, &l.actorComp) ||
        !ReadField(body, kFloor, &l.floor) || util::ReadUnaligned<uint32_t>(body + kValue2.at + kValue2.len) != l.value ||
        memcmp(body + kValue2.at, kValue2.bytes, kValue2.len) != 0 ||
        pat::FollowRelJmp(body + kBodyTailJmp) != hits[0] || util::ReadUnaligned<uint32_t>(hits[0] + 0x33) != lo) {
        Log("[shownhold] the fade tick's layout or its call of the applier not recognised: PacingGateShownHoldMs not available");
        return false;
    }
    uint32_t p[5] = {};
    if (NpcPacingFadeLayout(p)) {
        if (p[0] != l.state || p[1] != l.value || p[2] != l.owner || p[3] != l.floor || p[4] != l.actorComp || p[1] + 4 != l.rate) {
            Log("[shownhold] the fade layout differs from pacing's (state +0x%X/+0x%X, value +0x%X/+0x%X, rate +0x%X/+0x%X, "
                "owner +0x%X/+0x%X, floor +0x%X/+0x%X, actor's component +0x%X/+0x%X): PacingGateShownHoldMs not available",
                l.state, p[0], l.value, p[1], l.rate, p[1] + 4, l.owner, p[2], l.floor, p[3], l.actorComp, p[4]);
            return false;
        }
    } else {
        Log("[shownhold] pacing's fade layout not found yet: the hook's layout is not cross-checked");
    }
    a.applier = hits[0];
    a.l = l;
    a.list = lo;
    a.onScreen = cl + 4;
    a.found = true;
    return true;
}

}  // namespace

bool InstallShownHold(bool beforeGameCode)
{
    if (a.installed) return true;
    if (!Find()) return false;
    if (!beforeGameCode) { Log("[shownhold] PacingGateShownHoldMs: start-up install only, not installed"); return false; }
    uint8_t* const region = AllocNearGame(64);
    if (!region) { Log("[shownhold] no memory near the game's code: not installed"); return false; }
    x64::Emitter em(region, 64);
    uint8_t* tramp = nullptr;
    uint8_t* const relay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&ApplyHook), a.applier, kPrologue, &tramp);
    rollback::PatchSite site{};
    if (!relay || !npc::MakeRel5Patch(a.applier, 0xE9, relay, &site)) {
        FreeOwnCode(region);
        Log("[shownhold] out of reach: not installed");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(region, 64, "shownhold")) {
        Log("[shownhold] could not make trampoline executable: not installed");
        return false;
    }
    a.orig = reinterpret_cast<ApplyFn>(tramp);
    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), region, {}, /*liveExposed=*/false, "shownhold");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) a.orig = nullptr;
        Log("[shownhold] code write failed: not installed");
        return false;
    }
    a.installed = true;
    Log("[shownhold] installed: the fade's applier exe+0x%X (component: state +0x%X, value +0x%X, rate +0x%X, max +0x%X, floor "
        "+0x%X, owner +0x%X; actor's fade component +0x%X)",
        static_cast<unsigned>(npc::RvaOf(Game(), a.applier)), a.l.state, a.l.value, a.l.rate, a.l.max, a.l.floor, a.l.owner, a.l.actorComp);
    return true;
}

void SetShownHold(int ms, int endTenths)
{
    const int e = std::clamp(endTenths, 5, 25);
    if (g_endTenths.exchange(e) != e) Log("[shownhold] PacingGateShownHoldEnd %d (fade value %.1f)", e, e / 10.0);
    const int v = a.installed ? std::clamp(ms, 0, 2000) : 0;
    const int was = g_holdMs.exchange(v);
    if (!v) g_epoch.fetch_add(1);
    if (was != v)
        Log("[shownhold] PacingGateShownHoldMs %d%s", v,
            v ? ": a far character whose heavy units the gate holds stays hidden in its spawn fade-in (bounded), then fades in"
              : " (the game's fade)");
}

bool ShownHoldOn() { return g_holdMs.load(std::memory_order_relaxed) > 0; }
float ShownHoldEndValue() { return g_endTenths.load(std::memory_order_relaxed) / 10.0f; }
void ShownHoldCountDue(bool now) { (now ? s_dueNow : s_dueSoft).fetch_add(1, std::memory_order_relaxed); }
void ShownHoldCountDueReplay(int n) { if (n > 0) util::AtomicMax(s_dueReplayMax, static_cast<uint64_t>(n)); }

void ShownHoldNoteEquipFirst(uintptr_t owner)
{
    if (!owner || !ShownHoldOn()) return;
    const uint64_t now = NowUs();
    bool open = false;
    for (Slot& s : a.slot) {
        if (s.owner != owner || !LiveHold(s, now)) continue;
        open = true;
        if (!s.eqFirst) {
            s.eqFirst = 1;
            s.eqUs = now;
            s_eqFirst.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (open) return;
    int k = -1;
    for (int i = 0; i < kEqNotes && k < 0; ++i)
        if (a.eqNote[i].owner == owner) k = i;
    if (k < 0) { k = a.eqNext; a.eqNext = (a.eqNext + 1) % kEqNotes; }
    a.eqNote[k] = EqNote{owner, OwnerIndex(owner), now};
}

float ShownHoldLevel(const uint8_t* comp)
{
    if (!a.active || !ShownHoldOn() || a.epoch != g_epoch.load(std::memory_order_relaxed)) return 0.0f;
    const Slot* s = FindSlot(reinterpret_cast<uintptr_t>(comp));
    return s && (s->phase == kHold || s->phase == kConv) ? s->h : 0.0f;
}

float ShownHoldSpeed(const uint8_t* comp)
{
    if (!a.active || !ShownHoldOn() || a.epoch != g_epoch.load(std::memory_order_relaxed)) return 1.0f;
    const Slot* s = FindSlot(reinterpret_cast<uintptr_t>(comp));
    if (!s || s->phase != kConv || !(s->vRel > 0.0f) || !(s->hRel > s->vRel)) return 1.0f;
    return std::min(s->hRel / s->vRel, 50.0f);
}

int ShownHoldUrgentOwners(uintptr_t* out, float* leftS, int max)
{
    if (!a.active || !ShownHoldOn() || a.epoch != g_epoch.load(std::memory_order_relaxed)) return 0;
    const uint64_t now = NowUs();
    SweepStale(now);
    int n = 0;
    for (Slot& s : a.slot) {
        if (n >= max) break;
        if (!s.eqFirst || !LiveHold(s, now)) continue;
        const uint64_t due = s.eqUs + kEqDeadlineUs;
        out[n] = s.owner;
        leftS[n++] = due > now ? static_cast<float>(due - now) / 1e6f : 0.0f;
        if (due <= now && !s.eqLate) { s.eqLate = 1; s_eqDeadline.fetch_add(1, std::memory_order_relaxed); }
    }
    return n;
}

void LogShownHoldStats()
{
    if (!a.installed) return;
    const uint64_t calls = s_calls.exchange(0), raised = s_raised.exchange(0), opened = s_opened.exchange(0),
                   late = s_late.exchange(0), full = s_full.exchange(0), ran = s_relRan.exchange(0), bound = s_relBound.exchange(0),
                   clock = s_relClock.exchange(0), ended = s_ended.exchange(0), dropped = s_dropped.exchange(0),
                   below = s_below.exchange(0), offGt = s_offGt.exchange(0), faults = s_faults.exchange(0),
                   sum = s_holdUsSum.exchange(0), mx = s_holdUsMax.exchange(0), dn = s_dueNow.exchange(0),
                   ds = s_dueSoft.exchange(0), early = s_aiEarly.exchange(0), drawn = s_drawn.exchange(0),
                   notDrawn = s_notDrawn.exchange(0), earlyHeld = s_aiEarlyHeld.exchange(0), reused = s_reused.exchange(0),
                   eqFirst = s_eqFirst.exchange(0), dueMax = s_dueReplayMax.exchange(0), swept = s_swept.exchange(0),
                   eqBefore = s_eqBefore.exchange(0), eqDeadline = s_eqDeadline.exchange(0);
    if (!(opened || raised || late || below || offGt || faults || ran || bound || clock || dn || ds || early || reused || full || swept))
        return;
    const uint64_t rel = ran + bound + clock;
    (void)drawn, (void)notDrawn;
    Log("[shownhold] %llu holds opened (%llu found too late, %llu table full); released: %llu units ran, %llu bound %d ms, %llu "
        "fade clock; hold ms avg %.0f max %.0f; %llu of %llu applier calls raised; %llu fades ended, %llu dropped (state); "
        "shown below the game's %llu; off-thread %llu; faults %llu; due units run %llu now + %llu soft (end %.1f); fades "
        "ended with units queued (AI before built) %llu",
        static_cast<unsigned long long>(opened), static_cast<unsigned long long>(late), static_cast<unsigned long long>(full),
        static_cast<unsigned long long>(ran), static_cast<unsigned long long>(bound), g_holdMs.load(),
        static_cast<unsigned long long>(clock), rel ? sum / 1000.0 / rel : 0.0, mx / 1000.0,
        static_cast<unsigned long long>(raised), static_cast<unsigned long long>(calls), static_cast<unsigned long long>(ended),
        static_cast<unsigned long long>(dropped), static_cast<unsigned long long>(below), static_cast<unsigned long long>(offGt),
        static_cast<unsigned long long>(faults), static_cast<unsigned long long>(dn), static_cast<unsigned long long>(ds),
        ShownHoldEndValue(), static_cast<unsigned long long>(early));
    Log("[shownhold] holdfix: AI before built %llu with units the gate holds; stale slots reused %llu, table full %llu; "
        "equipment ran before the appearance while held %llu (%llu of them before the hold opened; units due within %.1f s, "
        "past that deadline %llu); most due units in one replay %llu; stale held slots swept %llu",
        static_cast<unsigned long long>(earlyHeld), static_cast<unsigned long long>(reused), static_cast<unsigned long long>(full),
        static_cast<unsigned long long>(eqFirst), static_cast<unsigned long long>(eqBefore), kEqDeadlineUs / 1e6,
        static_cast<unsigned long long>(eqDeadline), static_cast<unsigned long long>(dueMax), static_cast<unsigned long long>(swept));
}

#ifdef OPF_SELFTEST
bool ShownHoldFind(uint32_t out[8])
{
    if (!Find()) return false;
    out[0] = static_cast<uint32_t>(npc::RvaOf(Game(), a.applier));
    out[1] = a.l.state, out[2] = a.l.value, out[3] = a.l.rate, out[4] = a.l.max, out[5] = a.l.floor, out[6] = a.l.owner;
    out[7] = a.l.actorComp;
    return true;
}

void ShownHoldTestSetup(bool (*held)(uintptr_t), uint64_t (*now)(), int gt, int ms, int endTenths)
{
    g_endTenths = endTenths;
    a.testHeld = held;
    a.testNow = now;
    a.testGt = gt;
    for (Slot& s : a.slot) s.phase = kFree;
    a.active = 0;
    ClearFading();
    for (EqNote& e : a.eqNote) e = EqNote{};
    a.sweptUs = 0;
    for (std::atomic<uint64_t>* c : {&s_calls, &s_raised, &s_opened, &s_late, &s_full, &s_relRan, &s_relBound, &s_relClock,
                                     &s_ended, &s_dropped, &s_below, &s_offGt, &s_faults, &s_holdUsSum, &s_holdUsMax, &s_dueNow,
                                     &s_dueSoft, &s_aiEarly, &s_drawn, &s_notDrawn, &s_aiEarlyHeld, &s_reused, &s_eqFirst,
                                     &s_dueReplayMax, &s_swept, &s_eqBefore, &s_eqDeadline})
        c->store(0);
    g_holdMs = ms;
}

void ShownHoldTestQueued(bool (*queued)(uintptr_t)) { a.testQueued = queued; }

int ShownHoldTestHold(uintptr_t comp, uintptr_t owner, bool touch)
{
    a.epoch = g_epoch.load();
    if (touch) {
        const uint64_t now = NowUs();
        Slot* s = FindSlot(comp);
        if (!s && (s = AllocSlot(comp, owner, now)) != nullptr) OpenHold(s, owner, 5.0f, now);
        if (s) s->lastUs = now;
    }
    return a.active;
}

uint64_t ShownHoldTestAiEarly() { return s_aiEarly.exchange(0); }
void ShownHoldTestDueCounts(uint64_t out[2]) { out[0] = s_dueSoft.exchange(0), out[1] = s_dueNow.exchange(0); }
float ShownHoldTestCall(uint8_t* comp, uint8_t* owner, float scale) { return g_holdMs.load() > 0 ? Decide(comp, owner, scale) : scale; }

void ShownHoldTestCounts(uint64_t out[6])
{
    out[0] = s_opened.exchange(0), out[1] = s_late.exchange(0), out[2] = s_relRan.exchange(0), out[3] = s_relBound.exchange(0);
    out[4] = s_relClock.exchange(0), out[5] = s_below.exchange(0);
    s_calls = 0, s_raised = 0, s_full = 0, s_ended = 0, s_dropped = 0, s_offGt = 0, s_faults = 0, s_holdUsSum = 0, s_holdUsMax = 0;
}
#endif

}  // namespace opf
