// OtFrameTrim ([Fixes] OtFrameTrim, default 3 = both bits; 0 = off). Installed at start-up when != 0, then live 0..3.
//
// bit 1: replaces the OblivionThread frame-start Sleep(min(accumulated, 20)) with a timed wait on the background
//        path builder's completion semaphore (re-releasing the semaphore so the poll consumes it normally).
// bit 2: short-circuits the scene-graph node profiler's QPC wrapper to return 0 without the syscall.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <intrin.h>

#include <atomic>

namespace opf {
namespace {

constexpr char kConsumer[] =
    "48 83 EC 28 8B 0D ?? ?? ?? ?? 85 C9 74 20 B8 14 00 00 00 3B C8 0F 47 C8 89 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? C7 05 ?? ?? "
    "?? ?? 00 00 00 00 48 83 C4 28 C3";
constexpr size_t kConsAcc = 4, kConsSleep = 0x1E;
constexpr char kRequest[] = "84 D2 74 07 48 FF 25 ?? ?? ?? ?? 01 0D ?? ?? ?? ?? C3";
constexpr char kPoll[] =
    "40 57 48 83 EC 20 48 8B F9 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 83 7F 78 00 75 0F 48 8B CF E8 ?? ?? ?? ?? 48 83 7F 78 "
    "00 74 51 33 D2 8D 4A 01 E8 ?? ?? ?? ?? 33 D2 48 8B CF E8 ?? ?? ?? ?? 85 C0";
constexpr size_t kPollRequest = 0x30, kPollCheck = 0x3A;
constexpr char kLists[] =
    "40 53 48 83 EC 30 48 8B D9 0F 29 74 24 20 48 8B 0D ?? ?? ?? ?? C7 05 ?? ?? ?? ?? 6E 00 00 00 48 85 C9 74 05 E8";
constexpr size_t kListsObj = 0xE, kListsPoll = 0x24;
constexpr char kCheck[] =
    "8B 43 0C FF C8 83 F8 01 77 ?? 48 8B 43 10 8B 48 48 85 C9 7E ?? 48 89 7C 24 30 48 8B 7B 10 48 85 FF 74 ?? 48 8B 4F 50 BA "
    "FF FF FF FF FF 15 ?? ?? ?? ?? 3D 02 01 00 00 74 ?? F0 FF 4F 48";
constexpr size_t kCheckAt = 0x40;
constexpr char kTimer[] = "48 83 EC 28 48 8D 4C 24 30 FF 15 ?? ?? ?? ?? 8B 44 24 30 48 83 C4 28 C3";
constexpr size_t kPage = 4096;

using SleepFn = void(WINAPI*)(DWORD);
void** g_sleepSlot = nullptr;
void** g_pathObj = nullptr;
volatile LONG* g_timerFlags = nullptr;  // on its own RW page: bit 0 = return 0
std::atomic<int> g_mode{0};
bool g_installed = false;

struct Stats {
    std::atomic<uint64_t> sleeps{}, askedMs{}, ticks{}, early{}, idle{}, full{}, giveBackFailed{};
};
Stats s;

void WINAPI SleepHook(DWORD ms)
{
    if (!(g_mode.load(std::memory_order_relaxed) & 1)) {
        reinterpret_cast<SleepFn>(*g_sleepSlot)(ms);
        return;
    }
    const uint64_t t0 = util::NowTicks();
    s.sleeps.fetch_add(1, std::memory_order_relaxed);
    s.askedMs.fetch_add(ms, std::memory_order_relaxed);
    uint8_t* const obj = static_cast<uint8_t*>(*g_pathObj);
    uint8_t* const ctx = obj ? *reinterpret_cast<uint8_t**>(obj + 0x10) : nullptr;
    const int32_t state = obj ? *reinterpret_cast<volatile int32_t*>(obj + 0xC) : 0;
    const HANDLE done = ctx ? *reinterpret_cast<HANDLE*>(ctx + 0x50) : nullptr;
    if (!ctx || !done || (state != 1 && state != 2)) {
        s.idle.fetch_add(1, std::memory_order_relaxed);
    } else if (WaitForSingleObject(done, ms) == WAIT_OBJECT_0) {
        if (!ReleaseSemaphore(done, 1, nullptr)) s.giveBackFailed.fetch_add(1, std::memory_order_relaxed);
        s.early.fetch_add(1, std::memory_order_relaxed);
    } else {
        s.full.fetch_add(1, std::memory_order_relaxed);
    }
    s.ticks.fetch_add(util::NowTicks() - t0, std::memory_order_relaxed);
}

bool Discover(const GameModule& game, OtFrameTrimDiscovery* d, const char** why)
{
    const auto cons = FindAll(game.text, ParsePattern(kConsumer));
    const auto req = FindAll(game.text, ParsePattern(kRequest));
    const auto poll = FindAll(game.text, ParsePattern(kPoll));
    const auto lists = FindAll(game.text, ParsePattern(kLists));
    const auto timer = FindAll(game.text, ParsePattern(kTimer));
    d->consumers = static_cast<int>(cons.size());
    d->requests = static_cast<int>(req.size());
    d->polls = static_cast<int>(poll.size());
    d->lists = static_cast<int>(lists.size());
    d->timers = static_cast<int>(timer.size());
    if (cons.size() != 1 || req.size() != 1 || poll.size() != 1 || lists.size() != 1 || timer.size() != 1) {
        *why = "code not recognised (pattern counts)";
        return false;
    }
    void** const sleepSlot = FindImportSlot(game.base, "KERNEL32.dll", "Sleep");
    void** const qpcSlot = FindImportSlot(game.base, "KERNEL32.dll", "QueryPerformanceCounter");
    uint8_t* const check = pat::FollowCall(poll[0] + kPollCheck);
    if (!sleepSlot || !qpcSlot || RipTarget(cons[0] + kConsSleep, 2, 6) != reinterpret_cast<uint8_t*>(sleepSlot) ||
        RipTarget(req[0] + 4, 3, 7) != reinterpret_cast<uint8_t*>(sleepSlot) ||
        RipTarget(timer[0] + 9, 2, 6) != reinterpret_cast<uint8_t*>(qpcSlot)) {
        *why = "the Sleep / QueryPerformanceCounter imports are not where expected";
        return false;
    }
    if (RipTarget(req[0] + 0xB, 2, 6) != RipTarget(cons[0] + kConsAcc, 2, 6) ||
        pat::FollowCall(poll[0] + kPollRequest) != req[0] ||
        pat::FollowCall(lists[0] + kListsPoll) != poll[0] || !check || !game.text.Contains(check) ||
        !MatchesAt(check + kCheckAt, ParsePattern(kCheck))) {
        *why = "the sleep request / poll / state check do not belong together";
        return false;
    }
    d->consumer = cons[0];
    d->timer = timer[0];
    d->sleepSlot = sleepSlot;
    d->pathObj = reinterpret_cast<void**>(RipTarget(lists[0] + kListsObj, 3, 7));
    d->accumulator = reinterpret_cast<int32_t*>(RipTarget(cons[0] + kConsAcc, 2, 6));
    return true;
}

bool Install(const GameModule& game, OtFrameTrimDiscovery& d, const char** why, bool liveExposed = false)
{
    if (!Discover(game, &d, why)) return false;
    uint8_t* const mem = AllocNearGame(2 * kPage);
    if (!mem) { *why = "no memory near the game's code"; return false; }
    uint8_t* const th = mem + 32;
    rollback::PatchSite patchSites[2]{};
    if (!npc::MakeRel5Patch(d.consumer + kConsSleep, 0xE8, mem, &patchSites[0], 6) ||
        !npc::MakeRel5Patch(d.timer, 0xE9, th, &patchSites[1], 5)) {
        FreeOwnCode(mem);
        *why = "could not patch (out of reach)";
        return false;
    }
    npc::WriteJumpStub(mem, reinterpret_cast<void*>(&SleepHook));
    auto* const flags = reinterpret_cast<volatile LONG*>(mem + kPage);
    *flags = 0;

    x64::Emitter em(th, kPage - 32);
    bool ripOk = true;
    auto rip = [&](const volatile void* target, size_t tail) {
        const auto* const next = em.cursor() + 4 + tail;
        const int64_t delta = reinterpret_cast<const volatile uint8_t*>(target) - next;
        if (delta != static_cast<int32_t>(delta)) { ripOk = false; return; }
        em.i32(static_cast<int32_t>(delta));
    };
    em.bytes({0xF6, 0x05}); rip(flags, 1); em.u8(0x01);                       // test byte [flags], 1
    em.bytes({0x74, 0x03, 0x31, 0xC0, 0xC3});                                 // jz stock; xor eax,eax; ret
    em.bytes({0x48, 0x83, 0xEC, 0x28, 0x48, 0x8D, 0x4C, 0x24, 0x30, 0xFF, 0x15});
    rip(RipTarget(d.timer + 9, 2, 6), 0);
    em.bytes({0x8B, 0x44, 0x24, 0x30, 0x48, 0x83, 0xC4, 0x28, 0xC3});
    if (!ripOk || !em.ok()) {
        FreeOwnCode(mem);
        *why = "could not patch (out of reach)";
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(mem, kPage, "otframe")) {
        *why = "could not make the thunk executable";
        return false;
    }
    g_sleepSlot = d.sleepSlot;
    g_pathObj = d.pathObj;
    g_timerFlags = flags;
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(patchSites, mem, {}, liveExposed, "otframe");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_sleepSlot = nullptr;
            g_pathObj = nullptr;
            g_timerFlags = nullptr;
        }
        *why = "could not patch (write failed)";
        return false;
    }
    g_installed = true;
    return true;
}

}  // namespace

void SetOtFrameTrim(int mode)
{
    if (!g_installed) return;
    const int m = mode & 3;
    g_mode.store(m, std::memory_order_relaxed);
    _InterlockedExchange(g_timerFlags, (m & 2) ? 1 : 0);
}

bool InstallOtFrameTrim(bool beforeGameCode, int mode)
{
    if (g_installed) return true;
    if (!beforeGameCode) { Log("[otframe] OtFrameTrim: start-up only (loaded late here), not installed"); return false; }
    const char* why = "";
    OtFrameTrimDiscovery d{};
    if (!Install(Game(), d, &why, /*liveExposed=*/!beforeGameCode)) {
        Log("[otframe] OtFrameTrim: %s, not installed", why);
        return false;
    }
    SetOtFrameTrim(mode);
    const GameModule& game = Game();
    Log("[otframe] OtFrameTrim installed (frame-start sleep exe+0x%X, node timer exe+0x%X): OtFrameTrim=%d",
        static_cast<unsigned>(npc::RvaOf(game, d.consumer)), static_cast<unsigned>(npc::RvaOf(game, d.timer)), g_mode.load());
    return true;
}

void LogOtFrameTrimStats()
{
    if (!g_installed) return;
    static uint64_t ls, la, lt, le, li, lf;
    const uint64_t sl = s.sleeps.load(), a = s.askedMs.load(), t = s.ticks.load(), e = s.early.load(), i = s.idle.load(),
                   f = s.full.load();
    if (sl == ls) return;
    Log("[otframe] OtFrameTrim=%d: %llu frame-start sleeps, asked %llu ms, waited %.1f ms (early wake %llu, nothing in flight %llu, "
        "full %llu)%s",
        g_mode.load(), static_cast<unsigned long long>(sl - ls), static_cast<unsigned long long>(a - la),
        util::TicksToMs(t - lt), static_cast<unsigned long long>(e - le), static_cast<unsigned long long>(i - li),
        static_cast<unsigned long long>(f - lf),
        s.giveBackFailed.load() ? "; a completion count could not be given back (please report)" : "");
    ls = sl; la = a; lt = t; le = e; li = i; lf = f;
}

#ifdef OPF_SELFTEST
bool OtFrameTrimDiscover(const GameModule& game, OtFrameTrimDiscovery* out)
{
    const char* why = "";
    return Discover(game, out, &why);
}

bool OtFrameTrimTestInstall()
{
    const char* why = "";
    OtFrameTrimDiscovery d{};
    return Install(Game(), d, &why);
}

void OtFrameTrimTestStats(uint64_t* sleeps, uint64_t* early, uint64_t* idle, uint64_t* full)
{
    *sleeps = s.sleeps.load();
    *early = s.early.load();
    *idle = s.idle.load();
    *full = s.full.load();
}
#endif

}  // namespace opf
