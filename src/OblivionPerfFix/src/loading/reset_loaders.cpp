// ResetLoadersNoFlush (UE 5.4 CL 29406554): skips FlushAsyncLoading in ResetLoaders(UObject*) when package has no FLinkerLoad.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

using ResetFn = void (*)(void* obj);
using ObjFn = void* (*)(void* obj);
using BoolFn = bool (*)();

constexpr char kReset[] =
    "40 53 48 83 EC 20 48 8B D9 FF 15 ?? ?? ?? ?? B9 FF FF FF FF E8 ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8B D3 48 8B C8 48 83 C4 20 5B E9";
constexpr size_t kPrologue = 9, kIsAsync = 9, kFlushCall = 20, kMgrJmp = 41;
constexpr char kMgrHead[] =
    "48 85 D2 0F 84 ?? ?? ?? ?? 48 8B CA E8 ?? ?? ?? ?? 4C 8B F8 48 85 C0 0F 84 ?? ?? ?? ?? 48 8B C8 33 FF E8 ?? ?? ?? ?? "
    "4C 8B F0 48 85 C0 0F 84";
constexpr size_t kMgrSearch = 0x40, kAllJe1 = 3, kPkgCall = 12, kAllJe2 = 23, kLinkerCall = 34;
constexpr char kLinkerFn[] = "48 85 C9 74 05 48 8B 41 ?? C3 33 C0 C3";

ResetFn g_game = nullptr;
ObjFn g_getPackage = nullptr, g_findLinker = nullptr;
BoolFn* g_isAsyncLoading = nullptr;
bool g_installed = false;
std::atomic<bool> g_on{false};
std::atomic<uint64_t> s_calls{0}, s_inFlight{0}, s_skipped{0}, s_skippedInFlight{0}, s_linker{0}, s_nullPkg{0},
    s_flushUs{0}, s_maxFlushUs{0}, s_linkerEver{0};

}  // namespace

void ResetLoadersNoFlushHook(void* obj)
{
    s_calls.fetch_add(1, std::memory_order_relaxed);
    const bool inFlight = g_isAsyncLoading && *g_isAsyncLoading && (*g_isAsyncLoading)();
    if (inFlight) s_inFlight.fetch_add(1, std::memory_order_relaxed);
    bool noLinker = false;
    if (obj) {
        if (void* const pkg = g_getPackage(obj)) {
            if (g_findLinker(pkg)) {
                s_linker.fetch_add(1, std::memory_order_relaxed);
                if (s_linkerEver.fetch_add(1, std::memory_order_relaxed) < 5)
                    Log("[resetloaders] package %p has a loader linker: the game's ResetLoaders runs (flush)", pkg);
            } else {
                noLinker = true;
            }
        } else {
            s_nullPkg.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        s_nullPkg.fetch_add(1, std::memory_order_relaxed);
    }
    if (noLinker && g_on.load(std::memory_order_relaxed)) {
        s_skipped.fetch_add(1, std::memory_order_relaxed);
        if (inFlight) s_skippedInFlight.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const uint64_t t0 = inFlight ? util::NowTicks() : 0;
    g_game(obj);
    if (inFlight) {
        const uint64_t us = static_cast<uint64_t>(util::TicksToUs(util::NowTicks() - t0));
        s_flushUs.fetch_add(us, std::memory_order_relaxed);
        util::AtomicMax(s_maxFlushUs, us);
    }
}

namespace {

struct Found {
    uint8_t *reset = nullptr, *flush = nullptr, *mgrReset = nullptr, *getPackage = nullptr, *findLinker = nullptr;
    BoolFn* isAsync = nullptr;
    uint32_t linkerOff = 0;
};

bool Discover(const GameModule& game, Found* f, const char** why)
{
    uint8_t* const reset = pat::FindUnique(game.text, kReset);
    if (!reset) { *why = "ResetLoaders not found once"; return false; }
    auto* const isAsync = reinterpret_cast<BoolFn*>(RipTarget(reset + kIsAsync, 2, 6));
    if (!game.data.Contains(isAsync)) { *why = "IsAsyncLoading's pointer is not in .data"; return false; }
    uint8_t* const flush = pat::FollowCall(reset + kFlushCall);
    uint8_t* const mgr = pat::FollowRelJmp(reset + kMgrJmp);
    if (!flush || !game.text.Contains(flush) || !mgr || !game.text.Contains(mgr)) {
        *why = "FlushAsyncLoading / FLinkerManager::ResetLoaders not found";
        return false;
    }
    const Pattern head = ParsePattern(kMgrHead);
    uint8_t* h = nullptr;
    for (size_t i = 0; i < kMgrSearch && !h; ++i)
        if (MatchesAt(mgr + i, head)) h = mgr + i;
    if (!h) { *why = "FLinkerManager::ResetLoaders' package / linker test not found"; return false; }
    if (RipTarget(h + kAllJe1, 2, 6) != RipTarget(h + kAllJe2, 2, 6)) { *why = "FLinkerManager::ResetLoaders' branches do not match"; return false; }
    uint8_t* const getPackage = pat::FollowCall(h + kPkgCall);
    uint8_t* const findLinker = pat::FollowCall(h + kLinkerCall);
    if (!getPackage || !game.text.Contains(getPackage) || !findLinker || !game.text.Contains(findLinker) ||
        !MatchesAt(findLinker, ParsePattern(kLinkerFn))) {
        *why = "GetPackage / FindExistingLinkerForPackage not as expected";
        return false;
    }
    *f = {reset, flush, mgr, getPackage, findLinker, isAsync, findLinker[8]};
    return true;
}

}  // namespace

bool InstallResetLoadersNoFlush(bool beforeGameCode, bool key)
{
    if (g_installed) return true;
    if (!key) { Log("[resetloaders] ResetLoadersNoFlush off in OblivionPerfFix.ini (takes a restart to switch on)"); return false; }
    if (!beforeGameCode) { Log("[resetloaders] ResetLoadersNoFlush: only installed when the game starts (loaded late here), not installed"); return false; }
    const GameModule& game = Game();
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { Log("[resetloaders] ResetLoadersNoFlush not installed: %s", why); return false; }
    uint8_t* const region = AllocNearGame(64);
    if (!region) { Log("[resetloaders] ResetLoadersNoFlush not installed: no memory near the game's code"); return false; }
    const int64_t rel = region - (f.reset + 5);
    if (!util::FitsRel32(rel)) { FreeOwnCode(region); Log("[resetloaders] ResetLoadersNoFlush not installed: out of reach"); return false; }
    x64::Emitter e(region, 64);
    e.jmpAbs(reinterpret_cast<const void*>(&ResetLoadersNoFlushHook));
    e.alignCC(16);
    uint8_t* const tramp = e.cursor();
    e.raw(f.reset, kPrologue);
    e.jmpAbs(f.reset + kPrologue);
    if (!rollback::SealExecMemoryOrFree(region, 64, "resetloaders")) {
        Log("[resetloaders] ResetLoadersNoFlush not installed: could not make the trampoline executable");
        return false;
    }
    g_game = reinterpret_cast<ResetFn>(tramp);
    g_getPackage = reinterpret_cast<ObjFn>(f.getPackage);
    g_findLinker = reinterpret_cast<ObjFn>(f.findLinker);
    g_isAsyncLoading = f.isAsync;
    g_on = key;
    uint8_t bytes[5] = {0xE9};
    util::WriteUnaligned<int32_t>(bytes + 1, static_cast<int32_t>(rel));
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(f.reset, bytes, 5);
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), region, {}, !beforeGameCode, "resetloaders");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) g_game = nullptr;
        Log("[resetloaders] ResetLoadersNoFlush not installed: could not patch the function");
        return false;
    }
    g_installed = true;
    Log("[resetloaders] ResetLoaders exe+0x%X (FlushAsyncLoading exe+0x%X, FLinkerManager::ResetLoaders exe+0x%X, GetPackage "
        "exe+0x%X, FindExistingLinkerForPackage exe+0x%X = UPackage +0x%X): installed, %s",
        static_cast<unsigned>(f.reset - game.base), static_cast<unsigned>(f.flush - game.base),
        static_cast<unsigned>(f.mgrReset - game.base), static_cast<unsigned>(f.getPackage - game.base),
        static_cast<unsigned>(f.findLinker - game.base), f.linkerOff,
        key ? "a package without a loader linker is not flushed" : "off (counting only)");
    return true;
}

void SetResetLoadersNoFlush(bool on)
{
    if (!g_installed || g_on.load() == on) return;
    g_on = on;
    Log("[resetloaders] %s", on ? "ResetLoaders of a package without a loader linker no longer waits for loads in flight"
                                : "ResetLoaders waits for every load in flight, as before");
}

void LogResetLoadersNoFlushStats()
{
    if (!g_installed) return;
    const uint64_t calls = s_calls.exchange(0);
    if (!calls) return;
    const uint64_t flight = s_inFlight.exchange(0), skipped = s_skipped.exchange(0), sf = s_skippedInFlight.exchange(0),
                   linker = s_linker.exchange(0), nullPkg = s_nullPkg.exchange(0), fus = s_flushUs.exchange(0),
                   mfus = s_maxFlushUs.exchange(0);
    Log("[resetloaders] since last report: %llu ResetLoaders calls (%llu with loads in flight), %llu not flushed (no loader "
        "linker; %llu of them with loads in flight), %llu with a linker, %llu without a package; the game's flush with loads "
        "in flight took %.1f ms (longest %.1f ms)",
        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(flight), static_cast<unsigned long long>(skipped),
        static_cast<unsigned long long>(sf), static_cast<unsigned long long>(linker), static_cast<unsigned long long>(nullPkg),
        fus / 1000.0, mfus / 1000.0);
}

#ifdef OPF_SELFTEST
bool ResetLoadersNoFlushTestDiscover(const GameModule& game, uint32_t rva[5], uint32_t* linkerOff)
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) return false;
    rva[0] = static_cast<uint32_t>(f.reset - game.base);
    rva[1] = static_cast<uint32_t>(f.flush - game.base);
    rva[2] = static_cast<uint32_t>(f.mgrReset - game.base);
    rva[3] = static_cast<uint32_t>(f.getPackage - game.base);
    rva[4] = static_cast<uint32_t>(f.findLinker - game.base);
    *linkerOff = f.linkerOff;
    return true;
}

void ResetLoadersNoFlushTestSetup(void* game, void* getPackage, void* findLinker, void* isAsyncPtr, bool on)
{
    g_game = reinterpret_cast<ResetFn>(game);
    g_getPackage = reinterpret_cast<ObjFn>(getPackage);
    g_findLinker = reinterpret_cast<ObjFn>(findLinker);
    g_isAsyncLoading = reinterpret_cast<BoolFn*>(isAsyncPtr);
    g_on = on;
}

void ResetLoadersNoFlushTestCounts(uint64_t* calls, uint64_t* skipped, uint64_t* linker)
{
    *calls = s_calls.exchange(0);
    *skipped = s_skipped.exchange(0);
    *linker = s_linker.exchange(0);
    s_inFlight = 0; s_skippedInFlight = 0; s_nullPkg = 0; s_flushUs = 0; s_maxFlushUs = 0;
}
#endif

}  // namespace opf
