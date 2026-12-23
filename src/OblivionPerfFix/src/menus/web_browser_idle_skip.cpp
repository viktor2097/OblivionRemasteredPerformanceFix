// WebBrowserIdleSkip: prevents UE 5.3's FWebBrowserSingleton::Tick from running periodic idle
// CefDoMessageLoopWork() pumps (8-20 ms GameThread stalls in libcef.dll) during active open-world
// gameplay when no live browser window exists. Title screen, EULA, Bethesda.net, pause/dialogue/
// inventory menus, loading screens, and any live browser window pass through 100% untouched.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace opf {
namespace {

using TickFn = bool(__fastcall*)(uint8_t* self, float dt);
using CefWorkFn = void(__fastcall*)();

constexpr char kTickEntryPat[] =
    "48 8B C4 41 55 48 81 EC C0 00 00 00 80 B9 E0 00 00 00 00 4C 8B E9 "
    "44 0F 29 40 98 44 0F 28 C1 0F 84 ?? ?? ?? ?? 48 89 58 10 48 8D 99 F8 00 00 00";
constexpr uint8_t kTickOrig5[5] = {0x48, 0x8B, 0xC4, 0x41, 0x55};  // mov rax, rsp; push r13

constexpr char kCefDoWorkPat[] =
    "48 85 DB 74 09 48 8B CB FF 15 ?? ?? ?? ?? "
    "40 84 ED 75 05 40 84 F6 74 17 E8 ?? ?? ?? ?? "
    "F3 0F 11 3D ?? ?? ?? ?? C7 05 ?? ?? ?? ?? 00 00 00 00";
constexpr size_t kCefDoWorkCallOff = 0x18;

// FWebBrowserSingleton::WindowInterfaces (TArray<TWeakPtr<IWebBrowserWindow>>) layout verified on build 19115871:
//   +0xE8: Data (array of 16-byte {IWebBrowserWindow* Object, FWeakReferencer* Ctrl})
//   +0xF0: int32_t Num
//   Ctrl+0x08: int32_t SharedReferenceCount (> 0 means the window is still alive)
constexpr ptrdiff_t kWinArrayDataOff = 0xE8;
constexpr ptrdiff_t kWinArrayNumOff = 0xF0;
constexpr ptrdiff_t kCtrlSharedRefOff = 0x08;
constexpr int32_t kMaxSafeWindows = 1024;

struct DiscoveredSites {
    uint8_t* tickFn = nullptr;
    uint8_t* cefWorkCall = nullptr;
    uint8_t* cefWorkFn = nullptr;
};

std::atomic<TickFn> g_origTick{nullptr};
std::atomic<CefWorkFn> g_origCefWork{nullptr};
std::atomic<bool> g_installed{false};
std::atomic<bool> g_enabled{true};

std::atomic<uint64_t> g_ticks{0};
std::atomic<uint64_t> g_skippedZeroWin{0};
std::atomic<uint64_t> g_skippedCefWork{0};
std::atomic<uint64_t> g_passMenu{0};
std::atomic<uint64_t> g_passLiveWin{0};
std::atomic<uint64_t> g_maxWinInPlay{0};

thread_local bool t_skipCefWorkInTick = false;

#ifdef OPF_SELFTEST
using FakeFreezeFn = bool (*)(int32_t* namedFreezes, int32_t* mode);
std::atomic<FakeFreezeFn> g_testFreezeFn{nullptr};
#endif

bool PinSelfForWebBrowserIdleSkip()
{
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&PinSelfForWebBrowserIdleSkip), &mod) ||
        !mod) {
        return false;
    }
    s_pinned.store(true, std::memory_order_release);
    return true;
}

bool QueryMenuFreeze(int32_t* namedFreezes, int32_t* mode) noexcept
{
#ifdef OPF_SELFTEST
    if (const auto fn = g_testFreezeFn.load(std::memory_order_acquire)) {
        return fn(namedFreezes, mode);
    }
#endif
    return ReadMenuFreeze(namedFreezes, mode);
}

// Inspects WindowInterfaces without taking locks (GameThread-only): returns true if any weak pointer
// still references a live IWebBrowserWindow, OR if reading the array fails (fail-closed -> pass through).
bool HasLiveBrowserWindow(const uint8_t* self, int32_t winNum) noexcept
{
    if (winNum <= 0) return false;
    if (winNum > kMaxSafeWindows) return true;
    const uint8_t* data = nullptr;
    if (!util::SafeReadAt(self, kWinArrayDataOff, data) || !data) return true;
    for (int32_t i = 0; i < winNum; ++i) {
        const uint8_t* const elem = data + static_cast<size_t>(i) * 16u;
        const uint8_t* obj = nullptr;
        const uint8_t* ctrl = nullptr;
        if (!util::SafeReadAt(elem, 0, obj) || !util::SafeReadAt(elem, 8, ctrl)) return true;
        if (!obj || !ctrl) continue;
        int32_t sharedCount = 0;
        if (!util::SafeReadAt(ctrl, kCtrlSharedRefOff, sharedCount)) return true;
        if (sharedCount > 0) return true;
    }
    return false;
}

bool __fastcall HookWebBrowserTick(uint8_t* self, float dt)
{
    const TickFn orig = g_origTick.load(std::memory_order_acquire);
    if (!orig) return true;
    g_ticks.fetch_add(1, std::memory_order_relaxed);
    if (!self || !g_enabled.load(std::memory_order_relaxed)) {
        return orig(self, dt);
    }

    int32_t namedFreezes = 0;
    int32_t mode = 0;
    if (!QueryMenuFreeze(&namedFreezes, &mode) || namedFreezes != 0 || mode != 0) {
        g_passMenu.fetch_add(1, std::memory_order_relaxed);
        return orig(self, dt);
    }

    int32_t winNum = -1;
    if (!util::SafeReadAt(self, kWinArrayNumOff, winNum) || winNum < 0) {
        g_passLiveWin.fetch_add(1, std::memory_order_relaxed);
        return orig(self, dt);
    }

    if (winNum == 0) {
        g_skippedZeroWin.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    util::AtomicMax(g_maxWinInPlay, static_cast<uint64_t>(winNum));
    if (HasLiveBrowserWindow(self, winNum)) {
        g_passLiveWin.fetch_add(1, std::memory_order_relaxed);
        return orig(self, dt);
    }

    // Only expired weak pointers remain in WindowInterfaces: let stock Tick compact them out,
    // while suppressing the idle CefDoMessageLoopWork() pump during this cleanup tick.
    const bool prevSkip = t_skipCefWorkInTick;
    t_skipCefWorkInTick = true;
    const bool ret = orig(self, dt);
    t_skipCefWorkInTick = prevSkip;
    return ret;
}

void __fastcall HookCefDoMessageLoopWork()
{
    if (t_skipCefWorkInTick && g_enabled.load(std::memory_order_relaxed)) {
        g_skippedCefWork.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (const CefWorkFn orig = g_origCefWork.load(std::memory_order_acquire)) {
        orig();
    }
}

bool DiscoverSites(const GameModule& game, DiscoveredSites* out, const char** why)
{
    if (!out) return false;
    *out = {};

    const auto tickHits = FindAll(game.text, ParsePattern(kTickEntryPat));
    if (tickHits.size() != 1) {
        if (why) *why = tickHits.empty() ? "FWebBrowserSingleton::Tick entry not found" : "Tick entry not unique";
        return false;
    }
    uint8_t* const tickFn = tickHits[0];

    const auto workHits = FindAll(game.text, ParsePattern(kCefDoWorkPat));
    if (workHits.size() != 1) {
        if (why) *why = workHits.empty() ? "CefDoMessageLoopWork call block not found" : "CefDoMessageLoopWork block not unique";
        return false;
    }
    uint8_t* const workBlock = workHits[0];
    if (workBlock <= tickFn || static_cast<size_t>(workBlock - tickFn) >= 0x1000u) {
        if (why) *why = "CefDoMessageLoopWork block outside FWebBrowserSingleton::Tick";
        return false;
    }

    uint8_t* const callSite = workBlock + kCefDoWorkCallOff;
    uint8_t* const workFn = pat::FollowCall(callSite);
    if (!workFn || workFn < game.text.begin || workFn >= game.text.end) {
        if (why) *why = "CefDoMessageLoopWork call target invalid";
        return false;
    }

    // Cross-check: confirm FWebBrowserSingleton::Tick references L"MaxForcedMessageLoopHertz"
    // between tickFn and workBlock so we cannot match an unrelated function.
    const uint8_t* const hzStr = pat::FindWideString(game.rdata, L"MaxForcedMessageLoopHertz");
    if (!hzStr) {
        if (why) *why = "MaxForcedMessageLoopHertz string missing in .rdata";
        return false;
    }
    bool foundStrXref = false;
    for (const uint8_t* p = tickFn; p + 7 <= workBlock; ++p) {
        if ((p[0] == 0x48 || p[0] == 0x4C) && p[1] == 0x8D && (p[2] & 0xC7) == 0x05) {
            if (RipTarget(p, 3, 7) == hzStr) {
                foundStrXref = true;
                break;
            }
        }
    }
    if (!foundStrXref) {
        if (why) *why = "MaxForcedMessageLoopHertz xref not found inside Tick";
        return false;
    }

    out->tickFn = tickFn;
    out->cefWorkCall = callSite;
    out->cefWorkFn = workFn;
    return true;
}

}  // namespace

bool InstallWebBrowserIdleSkip(bool beforeGameCode, bool enabled)
{
    g_enabled.store(enabled, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire)) return true;
    if (!enabled) return false;
    if (!beforeGameCode) {
        Log("[cefidle] WebBrowserIdleSkip not installed: loaded late, after game threads started");
        return false;
    }
    if (!PinSelfForWebBrowserIdleSkip()) {
        Log("[cefidle] WebBrowserIdleSkip not installed: failed to pin module");
        return false;
    }
    if (!FindFreezeSubsystem()) {
        Log("[cefidle] WebBrowserIdleSkip unavailable (freeze subsystem not found)");
        return false;
    }

    const GameModule& game = Game();
    DiscoveredSites sites{};
    const char* why = nullptr;
    if (!DiscoverSites(game, &sites, &why)) {
        Log("[cefidle] WebBrowserIdleSkip unavailable (%s)", why ? why : "unknown");
        return false;
    }

    constexpr size_t kPageSize = 128;
    uint8_t* const page = AllocNearGame(kPageSize);
    if (!page) {
        Log("[cefidle] WebBrowserIdleSkip not installed: AllocNearGame failed");
        return false;
    }
    std::memset(page, 0xCC, kPageSize);

    // Layout inside `page`:
    //   +0x00 (14B): relayTick    -> jmpAbs(&HookWebBrowserTick)
    //   +0x10 (14B): relayCefWork -> jmpAbs(&HookCefDoMessageLoopWork)
    //   +0x20 (10B): trampTick    -> original 5B (mov rax, rsp; push r13) + jmpRel32(tickFn + 5)
    //   +0x40 (8B):  UNWIND_INFO for trampTick (+0x20..+0x2A: prolog=5, UWOP_PUSH_NONVOL r13)
    //   +0x50 (12B): RUNTIME_FUNCTION {0x20, 0x2A, 0x40}
    uint8_t* const relayTick = page + 0x00;
    uint8_t* const relayCefWork = page + 0x10;
    uint8_t* const trampTick = page + 0x20;

    x64::Emitter em0(relayTick, 16);
    em0.jmpAbs(reinterpret_cast<const void*>(&HookWebBrowserTick));
    x64::Emitter em1(relayCefWork, 16);
    em1.jmpAbs(reinterpret_cast<const void*>(&HookCefDoMessageLoopWork));
    x64::Emitter em2(trampTick, 16);
    em2.raw(kTickOrig5, sizeof kTickOrig5).jmpRel32(sites.tickFn + 5);

    if (!em0.ok() || !em1.ok() || !em2.ok() ||
        !util::FitsRel32(sites.tickFn + 5, relayTick) ||
        !util::FitsRel32(sites.cefWorkCall + 5, relayCefWork)) {
        FreeOwnCode(page);
        Log("[cefidle] WebBrowserIdleSkip not installed: relay/trampoline out of rel32 range");
        return false;
    }

    static constexpr uint8_t kUnwind[8] = {
        0x01, 0x05, 0x01, 0x00,  // Version=1, Flags=0, SizeOfProlog=5, CountOfCodes=1, FrameReg=0
        0x05, 0xD0, 0x00, 0x00,  // Offset=5, UWOP_PUSH_NONVOL(0), Reg=r13(13)
    };
    std::memcpy(page + 0x40, kUnwind, sizeof kUnwind);
    auto* const rf = reinterpret_cast<RUNTIME_FUNCTION*>(page + 0x50);
    *rf = {0x20u, 0x2Au, 0x40u};

    if (!rollback::SealExecMemoryOrFree(page, kPageSize, "cefidle") ||
        !rollback::RegisterUnwindOrFree(page, rf, 1, "cefidle")) {
        Log("[cefidle] WebBrowserIdleSkip not installed: seal/unwind registration failed");
        return false;
    }

    uint8_t patchTick[5] = {0xE9};
    uint8_t patchCall[5] = {0xE8};
    util::WriteUnaligned<int32_t>(
        patchTick + 1, static_cast<int32_t>(reinterpret_cast<intptr_t>(relayTick) - reinterpret_cast<intptr_t>(sites.tickFn + 5)));
    util::WriteUnaligned<int32_t>(
        patchCall + 1, static_cast<int32_t>(reinterpret_cast<intptr_t>(relayCefWork) - reinterpret_cast<intptr_t>(sites.cefWorkCall + 5)));

    g_origTick.store(reinterpret_cast<TickFn>(trampTick), std::memory_order_release);
    g_origCefWork.store(reinterpret_cast<CefWorkFn>(sites.cefWorkFn), std::memory_order_release);

    const rollback::PatchSite patchSites[2] = {
        rollback::PatchSite::MakeCode(sites.tickFn, patchTick, 5),
        rollback::PatchSite::MakeCode(sites.cefWorkCall, patchCall, 5),
    };
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        patchSites, page, {rf, true}, /*liveExposed=*/false, "cefidle");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_origTick.store(nullptr, std::memory_order_release);
            g_origCefWork.store(nullptr, std::memory_order_release);
        }
        Log("[cefidle] WebBrowserIdleSkip not installed: patch transaction failed");
        return false;
    }

    g_installed.store(true, std::memory_order_release);
    Log("[cefidle] WebBrowserIdleSkip installed (Tick exe+0x%X, CefDoMessageLoopWork call exe+0x%X -> exe+0x%X)",
        static_cast<unsigned>(sites.tickFn - game.base),
        static_cast<unsigned>(sites.cefWorkCall - game.base),
        static_cast<unsigned>(sites.cefWorkFn - game.base));
    return true;
}

void SetWebBrowserIdleSkip(bool enabled)
{
    const bool prev = g_enabled.exchange(enabled, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire) && prev != enabled) {
        Log("[cefidle] WebBrowserIdleSkip %s", enabled ? "on" : "off (stock CEF message loop)");
    }
}

void LogWebBrowserIdleSkipStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    static uint64_t lastTicks = 0, lastSkipZero = 0, lastSkipWork = 0, lastMenu = 0, lastLive = 0;
    const uint64_t ticks = g_ticks.load(std::memory_order_relaxed);
    const uint64_t sz = g_skippedZeroWin.load(std::memory_order_relaxed);
    const uint64_t sw = g_skippedCefWork.load(std::memory_order_relaxed);
    const uint64_t pm = g_passMenu.load(std::memory_order_relaxed);
    const uint64_t pl = g_passLiveWin.load(std::memory_order_relaxed);
    if (ticks == lastTicks) return;
    Log("[cefidle] since last report: ticks %llu (skipped 0-win %llu, skipped dead-win cefWork %llu, menu/loading pass %llu, live-win pass %llu, maxWinInPlay %llu)",
        static_cast<unsigned long long>(ticks - lastTicks),
        static_cast<unsigned long long>(sz - lastSkipZero),
        static_cast<unsigned long long>(sw - lastSkipWork),
        static_cast<unsigned long long>(pm - lastMenu),
        static_cast<unsigned long long>(pl - lastLive),
        static_cast<unsigned long long>(g_maxWinInPlay.load(std::memory_order_relaxed)));
    lastTicks = ticks;
    lastSkipZero = sz;
    lastSkipWork = sw;
    lastMenu = pm;
    lastLive = pl;
}

#ifdef OPF_SELFTEST
bool WebBrowserIdleSkipTestDiscover(const GameModule& game, uint32_t outRvas[3], const char** why)
{
    DiscoveredSites s{};
    if (!DiscoverSites(game, &s, why)) return false;
    if (outRvas) {
        outRvas[0] = static_cast<uint32_t>(s.tickFn - game.base);
        outRvas[1] = static_cast<uint32_t>(s.cefWorkCall - game.base);
        outRvas[2] = static_cast<uint32_t>(s.cefWorkFn - game.base);
    }
    return true;
}

void WebBrowserIdleSkipTestSetup(void* fakeOrigTick, void* fakeOrigCefWork,
                                 bool (*fakeFreeze)(int32_t*, int32_t*), bool enabled)
{
    g_origTick.store(reinterpret_cast<TickFn>(fakeOrigTick), std::memory_order_release);
    g_origCefWork.store(reinterpret_cast<CefWorkFn>(fakeOrigCefWork), std::memory_order_release);
    g_testFreezeFn.store(fakeFreeze, std::memory_order_release);
    g_enabled.store(enabled, std::memory_order_relaxed);
    g_ticks.store(0, std::memory_order_relaxed);
    g_skippedZeroWin.store(0, std::memory_order_relaxed);
    g_skippedCefWork.store(0, std::memory_order_relaxed);
    g_passMenu.store(0, std::memory_order_relaxed);
    g_passLiveWin.store(0, std::memory_order_relaxed);
    g_maxWinInPlay.store(0, std::memory_order_relaxed);
    t_skipCefWorkInTick = false;
}

bool WebBrowserIdleSkipTestCallTick(uint8_t* self, float dt)
{
    return HookWebBrowserTick(self, dt);
}

void WebBrowserIdleSkipTestCallCefWork()
{
    HookCefDoMessageLoopWork();
}

void WebBrowserIdleSkipTestGetStats(WebBrowserIdleSkipStats* out)
{
    if (!out) return;
    out->ticks = g_ticks.load(std::memory_order_relaxed);
    out->skippedZeroWin = g_skippedZeroWin.load(std::memory_order_relaxed);
    out->skippedCefWork = g_skippedCefWork.load(std::memory_order_relaxed);
    out->passMenu = g_passMenu.load(std::memory_order_relaxed);
    out->passLiveWin = g_passLiveWin.load(std::memory_order_relaxed);
    out->maxWinInPlay = g_maxWinInPlay.load(std::memory_order_relaxed);
}
#endif

}  // namespace opf
