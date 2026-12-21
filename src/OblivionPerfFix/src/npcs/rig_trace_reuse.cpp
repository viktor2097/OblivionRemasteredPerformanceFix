// RigTraceReuse ([Fixes] RigTraceReuse, default 1; 0 = off, 1 = reuse, 2 = verify).
//
// Inside a single UControlRig::Execute call on one thread, reuses the result (bHit, HitLocation, HitNormal) of an
// earlier sphere trace with bit-identical inputs (context, owner component/actor/world, Start, End, radius, channel,
// rig-to-world transform) rather than repeating SweepSingleByChannel. Nothing is kept across runs.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr char kUnit[] =
    "4C 8B DC 55 53 56 41 54 41 55 41 56 41 57 49 8D AB ?? ?? ?? ?? 48 81 EC ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? 48 33 C4 "
    "48 89 85 ?? ?? ?? ?? 48 8B B5 ?? ?? ?? ?? 4D 8B E0 4C 8B B5 ?? ?? ?? ?? 4C 8B EA 4C 8B BD ?? ?? ?? ?? 48 8B D9 41 C6 07 00";
constexpr size_t kPrologue = 8;
constexpr uint32_t kXform = 0x70, kXformBytes = 0x60, kComp = 0xD0;
constexpr uint8_t kWorldCmp[] = {0x48, 0x83, 0xB9, 0xE0, 0x00, 0x00, 0x00, 0x00};

constexpr char kExecute[] =
    "40 55 56 57 48 8D AC 24 ?? ?? ?? ?? 48 81 EC ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 85 ?? ?? ?? ?? 33 C0 48 89 54 24 38 "
    "89 44 24 70 48 8B F2 89 44 24 58 48 8B F9 48 8B 01 48 89 4C 24 48 FF 90 ?? ?? ?? ?? 84 C0 0F 84 ?? ?? ?? ?? 80 BF ?? ?? ?? ?? 00";
constexpr size_t kExecPrologue = 12;

using UnitFn = void (*)(uint8_t* ctx, const double* start, const double* end, const uint8_t* channel, float radius,
                        uint8_t* hit, double* loc, double* nrm);
using ExecFn = uint64_t (*)(void*, void*, void*, void*);

UnitFn g_unit = nullptr;
ExecFn g_exec = nullptr;
bool g_installed = false;

struct In {
    double s[3], e[3];
    float r;
    uint8_t ch;
    uint8_t unit;
    uint8_t x[kXformBytes];
};
struct Out {
    uint8_t hit;
    double loc[3], nrm[3];
};
bool SameIn(const In& a, const In& b)
{
    return memcmp(a.s, b.s, sizeof a.s) == 0 && memcmp(a.e, b.e, sizeof a.e) == 0 && memcmp(&a.r, &b.r, 4) == 0 &&
           a.ch == b.ch && a.unit == b.unit && memcmp(a.x, b.x, kXformBytes) == 0;
}
bool SameOut(const Out& a, const Out& b)
{
    return a.hit == b.hit && memcmp(a.loc, b.loc, sizeof a.loc) == 0 && memcmp(a.nrm, b.nrm, sizeof a.nrm) == 0;
}

struct Entry {
    uint64_t gen, ctx, comp, actor, world;
    In in;
    Out out;
};
struct Tl {
    uint64_t gen = 1;
    int depth = 0, head = 0;
    Entry e[32];
};
thread_local Tl t_tl;

std::atomic<int> g_reuse{0};
std::atomic<uint64_t> s_reused{0}, s_outside{0}, s_execs{0}, s_verified{0}, s_verifyDiff{0};
std::atomic<uint64_t> s_uCalls[2]{}, s_uRepeats[2]{}, s_uReused[2]{}, s_uVerified[2]{}, s_uDiff[2]{};
uint64_t g_statFrame = 0;

uint64_t ExecHook(void* self, void* name, void* c, void* d)
{
    Tl& t = t_tl;
    ++t.depth;
    ++t.gen;
    s_execs.fetch_add(1, std::memory_order_relaxed);
    const uint64_t r = g_exec(self, name, c, d);
    ++t.gen;
    --t.depth;
    return r;
}

template <class Call>
void TraceCore(int u, uint8_t* ctx, const double* start, const double* end, uint8_t ch, float radius, uint8_t* hit,
               double* loc, double* nrm, Call call)
{
    s_uCalls[u].fetch_add(1, std::memory_order_relaxed);
    Tl& t = t_tl;
    const bool inExec = t.depth > 0;
    In in{};
    memcpy(in.s, start, sizeof in.s);
    memcpy(in.e, end, sizeof in.e);
    in.r = radius;
    in.ch = ch;
    in.unit = static_cast<uint8_t>(u);
    memcpy(in.x, ctx + kXform, kXformBytes);
    const uint64_t comp = *reinterpret_cast<uint64_t*>(ctx + kComp);
    const uint64_t actor = *reinterpret_cast<uint64_t*>(ctx + kComp + 8);
    const uint64_t world = *reinterpret_cast<uint64_t*>(ctx + kComp + 16);
    const int mode = g_reuse.load(std::memory_order_relaxed);
    if (inExec) {
        for (const Entry& e : t.e)
            if (e.gen == t.gen && e.ctx == reinterpret_cast<uint64_t>(ctx) && e.comp == comp && e.actor == actor &&
                e.world == world && SameIn(e.in, in)) {
                s_uRepeats[u].fetch_add(1, std::memory_order_relaxed);
                if (mode == 0) break;
                if (mode == 2) {
                    call();
                    Out now{};
                    now.hit = *hit;
                    memcpy(now.loc, loc, sizeof now.loc);
                    memcpy(now.nrm, nrm, sizeof now.nrm);
                    if (u == 0) s_verified.fetch_add(1, std::memory_order_relaxed);
                    s_uVerified[u].fetch_add(1, std::memory_order_relaxed);
                    if (!SameOut(now, e.out)) {
                        if (u == 0) s_verifyDiff.fetch_add(1, std::memory_order_relaxed);
                        s_uDiff[u].fetch_add(1, std::memory_order_relaxed);
                    }
                    return;
                }
                *hit = e.out.hit;
                memcpy(loc, e.out.loc, sizeof e.out.loc);
                memcpy(nrm, e.out.nrm, sizeof e.out.nrm);
                if (u == 0) s_reused.fetch_add(1, std::memory_order_relaxed);
                s_uReused[u].fetch_add(1, std::memory_order_relaxed);
                return;
            }
    }
    call();
    Out out{};
    out.hit = *hit;
    memcpy(out.loc, loc, sizeof out.loc);
    memcpy(out.nrm, nrm, sizeof out.nrm);
    if (inExec) {
        Entry& e = t.e[t.head];
        t.head = (t.head + 1) & 31;
        e = {t.gen, reinterpret_cast<uint64_t>(ctx), comp, actor, world, in, out};
    } else if (u == 0) {
        s_outside.fetch_add(1, std::memory_order_relaxed);
    }
}

void UnitHook(uint8_t* ctx, const double* start, const double* end, const uint8_t* channel, float radius, uint8_t* hit,
              double* loc, double* nrm)
{
    TraceCore(0, ctx, start, end, *channel, radius, hit, loc, nrm,
              [&] { g_unit(ctx, start, end, channel, radius, hit, loc, nrm); });
}

uint8_t* Discover(const GameModule& game)
{
    const auto hits = FindAll(game.text, ParsePattern(kUnit));
    if (hits.size() != 1) {
        Log("[rigtrace] the sphere-trace rig unit found %zu times (expected 1): RigTraceReuse not installed", hits.size());
        return nullptr;
    }
    uint8_t* const site = hits[0];
    bool world = false;
    for (size_t i = 0; i < 0x90 && !world; ++i) world = memcmp(site + i, kWorldCmp, sizeof kWorldCmp) == 0;
    if (!world) { Log("[rigtrace] no world check where expected: RigTraceReuse not installed"); return nullptr; }
    return site;
}

const char* ModeText(int mode)
{
    return mode == 1 ? "a Control Rig sphere trace repeated with identical inputs inside the same rig execution reuses its result"
         : mode == 2 ? "verify: such repeats run as in the game and their results are compared with the ones that would be reused"
                     : "every Control Rig sphere trace runs, as in the game";
}

}  // namespace

bool InstallRigTraceReuse(bool beforeGameCode, const wchar_t* iniPath)
{
    if (g_installed) return true;
    (void)iniPath;
    if (!beforeGameCode) {
        Log("[rigtrace] RigTraceReuse: only installed when the game starts (loaded late here): not installed");
        return false;
    }
    const GameModule& game = Game();
    uint8_t* const site = Discover(game);
    if (!site) return false;
    const auto ex = FindAll(game.text, ParsePattern(kExecute));
    if (ex.size() != 1) {
        Log("[rigtrace] UControlRig::Execute found %zu times (expected 1): RigTraceReuse not installed", ex.size());
        return false;
    }
    uint8_t* const exec = ex[0];
    uint8_t* const page = AllocNearGame(256);
    if (!page) {
        Log("[rigtrace] no memory near the game's code: RigTraceReuse not installed");
        return false;
    }
    x64::Emitter em(page, 256);
    uint8_t* unitTramp = nullptr;
    uint8_t* execTramp = nullptr;
    uint8_t* const unitRelay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&UnitHook), site, kPrologue, &unitTramp);
    uint8_t* const execRelay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&ExecHook), exec, kExecPrologue, &execTramp);
    rollback::PatchSite patchSites[2]{};
    // Execute first, so a unit call made later always runs inside a counted execution.
    if (!unitRelay || !execRelay || !npc::MakeRel5Patch(exec, 0xE9, execRelay, &patchSites[0]) ||
        !npc::MakeRel5Patch(site, 0xE9, unitRelay, &patchSites[1])) {
        FreeOwnCode(page);
        Log("[rigtrace] trampoline out of reach: RigTraceReuse not installed");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(page, 256, "rigtrace")) {
        Log("[rigtrace] could not make the trampoline executable: RigTraceReuse not installed");
        return false;
    }
    g_unit = reinterpret_cast<UnitFn>(unitTramp);
    g_exec = reinterpret_cast<ExecFn>(execTramp);
    const rollback::RollbackOutcome ro =
        rollback::ApplyPatchTransaction(patchSites, page, {}, /*liveExposed=*/!beforeGameCode, "rigtrace");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_unit = nullptr;
            g_exec = nullptr;
        }
        Log("[rigtrace] could not patch %s: RigTraceReuse not installed",
            ro.failedSite == 0 ? "UControlRig::Execute" : "the unit");
        return false;
    }
    g_installed = true;
    Log("[rigtrace] sphere-trace rig unit exe+0x%X and UControlRig::Execute exe+0x%X hooked (RigTraceReuse installed, live)",
        static_cast<unsigned>(npc::RvaOf(game, site)), static_cast<unsigned>(npc::RvaOf(game, exec)));
    g_statFrame = NpcPacingFrame();
    return true;
}

void SetRigTraceReuse(int mode)
{
    mode = mode == 1 ? 1 : mode == 2 ? 2 : 0;
    if (!g_installed || g_reuse.load() == mode) return;
    g_reuse = mode;
    Log("[rigtrace] RigTraceReuse=%d: %s", mode, ModeText(mode));
}

void LogRigTraceReuseStats()
{
    if (!g_installed) return;
    const uint64_t frame = NpcPacingFrame();
    const double frames = static_cast<double>(frame - g_statFrame);
    g_statFrame = frame;
    const uint64_t ex = s_execs.exchange(0), outside = s_outside.exchange(0);
    uint64_t uc[2], ur[2], uu[2], uv[2], ud[2];
    for (int k = 0; k < 2; ++k) {
        uc[k] = s_uCalls[k].exchange(0); ur[k] = s_uRepeats[k].exchange(0); uu[k] = s_uReused[k].exchange(0);
        uv[k] = s_uVerified[k].exchange(0); ud[k] = s_uDiff[k].exchange(0);
    }
    if (!uc[0] && !uc[1]) return;
    const double fr = frames > 0 ? frames : 1.0;
    Log("[rigtrace] since last report (%.0f frames): %llu Control Rig sphere traces (%.1f/frame), %.1f%% repeats inside the same "
        "rig execution, %llu reused (%.1f%%), %llu verified (%llu with a different result), %llu outside a rig execution; "
        "%llu rig executions (RigTraceReuse=%d)",
        frames, static_cast<unsigned long long>(uc[0]), uc[0] / fr, uc[0] ? 100.0 * ur[0] / uc[0] : 0.0,
        static_cast<unsigned long long>(uu[0]), uc[0] ? 100.0 * uu[0] / uc[0] : 0.0,
        static_cast<unsigned long long>(uv[0]), static_cast<unsigned long long>(ud[0]),
        static_cast<unsigned long long>(outside), static_cast<unsigned long long>(ex), g_reuse.load());
}

#ifdef OPF_SELFTEST
uint32_t RigTraceUnitDiscover(const GameModule& game) { return static_cast<uint32_t>(npc::RvaOf(game, Discover(game))); }

uint32_t RigTraceExecuteDiscover(const GameModule& game)
{
    return static_cast<uint32_t>(npc::RvaOf(game, pat::FindUnique(game.text, kExecute)));
}

void RigTraceTestCall(uint8_t* ctx, const double* start, const double* end, const uint8_t* channel, float radius,
                      uint8_t* hit, double* loc, double* nrm, void* fakeUnit)
{
    g_unit = reinterpret_cast<UnitFn>(fakeUnit);
    UnitHook(ctx, start, end, channel, radius, hit, loc, nrm);
}

uint64_t RigTraceTestExecute(void* fakeExec, void* self)
{
    g_exec = reinterpret_cast<ExecFn>(fakeExec);
    return ExecHook(self, nullptr, nullptr, nullptr);
}

void RigTraceTestSetReuse(bool on) { g_reuse = on ? 1 : 0; }
void RigTraceTestSetMode(int mode) { g_reuse = mode; }
uint64_t RigTraceTestVerified(uint64_t* diff)
{
    if (diff) *diff = s_verifyDiff.load();
    return s_verified.load();
}
uint64_t RigTraceTestReused() { return s_reused.load(); }
#endif

}  // namespace opf
