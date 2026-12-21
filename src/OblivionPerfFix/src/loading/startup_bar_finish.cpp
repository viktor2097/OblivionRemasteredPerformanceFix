// StartupBarFinish (S-058): ends the old engine's startup LoadingMenu bar finish loop at its first step.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

using StepFn = void (*)(uint64_t arg);
using DtorFn = uint64_t (*)(uint64_t menu, uint64_t flags);

constexpr char kLoop1[] =
    "C6 83 B0 00 00 00 01 C7 43 64 64 00 00 00 83 BB A0 00 00 00 64 7D ?? 0F 1F 44 00 00 33 C9 E8 ?? ?? ?? ?? 83 BB A0 00 00 00 "
    "64 7C F0 C6 83 B0 00 00 00 00";
constexpr size_t kLoop1Call = 30;
constexpr char kLoop2[] =
    "83 BB A0 00 00 00 64 C6 83 B0 00 00 00 01 C7 43 64 64 00 00 00 7D ?? 33 C9 E8 ?? ?? ?? ?? 83 BB A0 00 00 00 64 7C F0";
constexpr size_t kLoop2Call = 25;
constexpr char kStep[] = "48 89 6C 24 20 56 48 83 EC 30 0F B6 E9 B9 EF 03 00 00 E8";
constexpr char kStepTarget[] = "8B 87 A4 00 00 00 45 8B 71 10 41 8B D6 2B 97 A8 00 00 00";
constexpr size_t kStepTargetSearch = 0x100;
constexpr char kDtor[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 41 56 41 57 48 83 EC 30 4C 8B F1 48 8D 05 ?? ?? ?? ?? 48 89 01 C7 41 64 64 00 00 00";
constexpr size_t kDtorLoopMax = 0x100;
constexpr char kDeleting[] = "48 89 5C 24 08 57 48 83 EC 20 8B DA 48 8B F9 E8 ?? ?? ?? ?? F6 C3 01";
constexpr size_t kDeletingCall = 15;

constexpr uint32_t kBar = 0xA0, kTarget = 0xA4, kGoal = 0x64, kFinishing = 0xB0;
constexpr int kSites = 2;
constexpr uint64_t kMaxLines = 40;

StepFn g_step = nullptr;
DtorFn g_dtor = nullptr;
bool g_installed = false;
std::atomic<int> g_mode{0};
std::atomic<bool> g_firstClosed{false};
std::atomic<uint64_t> s_loops{0}, s_ended{0}, s_steps{0}, s_lines{0}, s_loopUs{0};

struct Loop { bool active = false, applied = false; int startBar = 0; uint64_t steps = 0; double t0 = 0; };
Loop g_loop[kSites];

double ProcessAgeS()
{
    FILETIME c, e, k, u, now;
    if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return 0;
    GetSystemTimeAsFileTime(&now);
    const uint64_t a = (static_cast<uint64_t>(c.dwHighDateTime) << 32) | c.dwLowDateTime;
    const uint64_t b = (static_cast<uint64_t>(now.dwHighDateTime) << 32) | now.dwLowDateTime;
    return b > a ? static_cast<double>(b - a) / 1e7 : 0;
}

const char* SiteName(int site) { return site == 0 ? "a loading menu closes" : "a load finishes"; }

}  // namespace

void StartupBarFinishStep(uint64_t arg, uint8_t* data, uint64_t site)
{
    Loop& l = g_loop[site < kSites ? site : 0];
    if (!l.active) {
        l.active = true;
        l.steps = 0;
        l.t0 = util::NowMs();
        l.startBar = data ? *reinterpret_cast<const int32_t*>(data + kBar) : -1;
        const int mode = g_mode.load(std::memory_order_relaxed);
        l.applied = mode == 2 || (mode == 1 && site == 0 && !g_firstClosed.load(std::memory_order_relaxed));
        s_loops.fetch_add(1, std::memory_order_relaxed);
    }
    if (l.applied && data && data[kFinishing] == 1 && *reinterpret_cast<const int32_t*>(data + kGoal) == 100 &&
        *reinterpret_cast<const int32_t*>(data + kTarget) < 99)
        *reinterpret_cast<int32_t*>(data + kTarget) = 99;
    g_step(arg);
    ++l.steps;
    if (!data || *reinterpret_cast<const int32_t*>(data + kBar) >= 100) {
        const double ms = util::NowMs() - l.t0;
        const int endBar = data ? *reinterpret_cast<const int32_t*>(data + kBar) : -1;
        l.active = false;
        if (l.applied) s_ended.fetch_add(1, std::memory_order_relaxed);
        s_steps.fetch_add(l.steps, std::memory_order_relaxed);
        s_loopUs.fetch_add(static_cast<uint64_t>(ms * 1000), std::memory_order_relaxed);
        if (s_lines.fetch_add(1, std::memory_order_relaxed) < kMaxLines)
            Log("[barfinish] loading-bar finish loop (%s) at +%.1f s (qpc %.1f to %.1f ms): bar %d -> %d, %llu step calls, %.1f ms%s",
                SiteName(static_cast<int>(site)), ProcessAgeS(), l.t0, l.t0 + ms, l.startBar, endBar,
                static_cast<unsigned long long>(l.steps), ms, l.applied ? " (ended at once: StartupBarFinish)" : " (the game's way)");
    }
}

uint64_t StartupBarFinishDtor(uint64_t menu, uint64_t flags)
{
    const uint64_t r = g_dtor(menu, flags);
    if (!g_firstClosed.exchange(true))
        Log("[barfinish] the first loading menu was closed at +%.1f s: StartupBarFinish=1 has nothing more to do", ProcessAgeS());
    return r;
}

namespace {

struct Found { uint8_t* call[kSites] = {}; uint8_t *step = nullptr, *dtor = nullptr, *dtorCall = nullptr; };

bool Discover(const GameModule& game, Found* f, const char** why)
{
    uint8_t* const l1 = pat::FindUnique(game.text, kLoop1);
    uint8_t* const l2 = pat::FindUnique(game.text, kLoop2);
    if (!l1 || !l2) { *why = "the two finish loops were not found once each"; return false; }
    uint8_t* const c1 = l1 + kLoop1Call;
    uint8_t* const c2 = l2 + kLoop2Call;
    uint8_t* const s1 = RipTarget(c1, 1, 5);
    uint8_t* const s2 = RipTarget(c2, 1, 5);
    if (s1 != s2 || !game.text.Contains(s1) || !MatchesAt(s1, ParsePattern(kStep))) {
        *why = "the loops do not call the same bar step";
        return false;
    }
    const Pattern target = ParsePattern(kStepTarget);
    bool targetFound = false;
    for (size_t i = 0; i < kStepTargetSearch && !targetFound; ++i) targetFound = MatchesAt(s1 + i, target);
    if (!targetFound) { *why = "the bar step's target field (+0xA4) was not found"; return false; }
    uint8_t* const dtor = pat::FindUnique(game.text, kDtor);
    if (!dtor || l1 < dtor || l1 > dtor + kDtorLoopMax) { *why = "LoadingMenu's destructor (around the first loop) not found"; return false; }
    uint8_t* dtorCall = nullptr;
    int calls = 0;
    for (uint8_t* h : FindAll(game.text, ParsePattern(kDeleting)))
        if (RipTarget(h + kDeletingCall, 1, 5) == dtor) dtorCall = h + kDeletingCall, ++calls;
    if (calls != 1) { *why = "LoadingMenu's deleting destructor not found once"; return false; }
    *f = {{c1, c2}, s1, dtor, dtorCall};
    return true;
}

constexpr size_t kStub = 32;
constexpr int kStubs = kSites + 1;

}  // namespace

bool InstallStartupBarFinish(bool beforeGameCode, int key)
{
    if (g_installed) return true;
    if (key == 0) { Log("[barfinish] StartupBarFinish off in OblivionPerfFix.ini (takes a restart to switch on)"); return false; }
    if (!beforeGameCode) { Log("[barfinish] StartupBarFinish: only installed when the game starts (loaded late here), not installed"); return false; }
    const GameModule& game = Game();
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { Log("[barfinish] StartupBarFinish not installed: %s", why); return false; }
    uint8_t* const region = AllocNearGame(kStubs * kStub);
    if (!region) { Log("[barfinish] StartupBarFinish not installed: no memory near the game's code"); return false; }
    uint8_t* const site[kStubs] = {f.call[0], f.call[1], f.dtorCall};
    rollback::PatchSite patchSites[kStubs]{};
    for (int i = 0; i < kStubs; ++i) {
        const int64_t rel = (region + i * kStub) - (site[i] + 5);
        if (!util::FitsRel32(rel)) { FreeOwnCode(region); Log("[barfinish] StartupBarFinish not installed: out of reach"); return false; }
        uint8_t bytes[5] = {0xE8};
        util::WriteUnaligned<int32_t>(bytes + 1, static_cast<int32_t>(rel));
        patchSites[i] = rollback::PatchSite::MakeCode(site[i], bytes, sizeof bytes);
    }
    x64::Emitter e(region, kStubs * kStub);
    for (int s = 0; s < kSites; ++s) {
        e.bytes({0x48, 0x8B, 0xD3, 0x41, 0xB8, static_cast<uint8_t>(s), 0, 0, 0});  // mov rdx,rbx; mov r8d,s
        e.jmpAbs(reinterpret_cast<const void*>(&StartupBarFinishStep));
        e.alignCC(kStub);
    }
    e.jmpAbs(reinterpret_cast<const void*>(&StartupBarFinishDtor));
    if (!rollback::SealExecMemoryOrFree(region, kStubs * kStub, "barfinish")) {
        Log("[barfinish] StartupBarFinish not installed: could not make the stubs executable");
        return false;
    }
    g_step = reinterpret_cast<StepFn>(f.step);
    g_dtor = reinterpret_cast<DtorFn>(f.dtor);
    g_mode = key == 1 || key == 2 ? key : 0;
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(patchSites, kStubs), region, {}, !beforeGameCode, "barfinish");
    if (!ro.applied) {
        if (ro.canClearOriginals) { g_step = nullptr; g_dtor = nullptr; }
        Log("[barfinish] StartupBarFinish not installed: could not patch the loops");
        return false;
    }
    g_installed = true;
    Log("[barfinish] loading-bar finish loops exe+0x%X / exe+0x%X (bar step exe+0x%X), LoadingMenu destructor exe+0x%X "
        "(called at exe+0x%X): installed, %s",
        static_cast<unsigned>(f.call[0] - game.base), static_cast<unsigned>(f.call[1] - game.base),
        static_cast<unsigned>(f.step - game.base), static_cast<unsigned>(f.dtor - game.base),
        static_cast<unsigned>(f.dtorCall - game.base),
        g_mode == 1 ? "the first loading menu's bar ends at once" : g_mode == 2 ? "every loading menu's bar ends at once"
                                                                             : "off (timing the loops only)");
    return true;
}

void SetStartupBarFinish(int key)
{
    const int mode = key == 1 || key == 2 ? key : 0;
    if (!g_installed || g_mode.load() == mode) return;
    g_mode = mode;
    Log("[barfinish] StartupBarFinish now %d (from the next finish loop)", mode);
}

void LogStartupBarFinishStats()
{
    if (!g_installed) return;
    const uint64_t loops = s_loops.exchange(0);
    if (!loops) return;
    Log("[barfinish] since last report: %llu loading-bar finish loops (%llu ended at once), %llu step calls, %.1f ms in the loops",
        static_cast<unsigned long long>(loops), static_cast<unsigned long long>(s_ended.exchange(0)),
        static_cast<unsigned long long>(s_steps.exchange(0)), s_loopUs.exchange(0) / 1000.0);
}

#ifdef OPF_SELFTEST
bool StartupBarFinishTestDiscover(const GameModule& game, uint32_t rva[5])
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) return false;
    rva[0] = static_cast<uint32_t>(f.call[0] - game.base);
    rva[1] = static_cast<uint32_t>(f.call[1] - game.base);
    rva[2] = static_cast<uint32_t>(f.step - game.base);
    rva[3] = static_cast<uint32_t>(f.dtor - game.base);
    rva[4] = static_cast<uint32_t>(f.dtorCall - game.base);
    return true;
}

void StartupBarFinishTestSetup(void* step, void* dtor, int mode, bool firstClosed)
{
    g_step = reinterpret_cast<StepFn>(step);
    g_dtor = reinterpret_cast<DtorFn>(dtor);
    g_mode = mode;
    g_firstClosed = firstClosed;
    for (Loop& l : g_loop) l = Loop{};
    s_loops = 0; s_ended = 0; s_steps = 0; s_loopUs = 0;
}

bool StartupBarFinishTestFirstClosed() { return g_firstClosed.load(); }
#endif

}  // namespace opf
