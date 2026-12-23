// FrameCapPresentPace: moves UE 5.3's in-game Frame Rate Limit (t.MaxFPS) wait from GameThread frame-start
// (UEngine::UpdateTimeAndHandleMaxTickRate) to Present-time (FD3D12Viewport::PresentChecked, exe+0x25634A7).
//
// Why: stock UE sleeps BEFORE variable GameThread work runs, so every +/-1 ms swing in GameThread work adds
// 1:1 to Present-to-Present jitter (e.g. a 15 ms active frame after a 10 ms sleep produces a 27 ms Present
// gap followed by an 8 ms snapback, even though the frame never missed 16.67 ms!). Pacing right before
// SwapChain->Present with a high-resolution waitable timer + sub-ms spin locks Present cadence to the exact
// target period while keeping GameThread slack visible to CreateAhead.
//
// Fail-closed safeguards:
//   - Automatically yields to stock UE / FG whenever Frame Generation is ON (live FG CVars or AMD FFX active),
//     when CustomPresent swallows native Present, when uncapped (rate <= 1 or >= 1000), or if Present hasn't
//     ticked in 500 ms (minimized/loading stall).
//   - Closed-loop VSync handling (zero refresh-rate guessing, multi-monitor & NVCP-override safe): when
//     syncInterval > 0, G-Sync/FreeSync caps (e.g. 141 on 144 Hz) and driver-forced-off VSync don't block
//     inside Present and stay software Present-paced; fixed-Hz VSync at the cap self-detects VBlank blocking
//     and enters hardware VSync pass-through (keeping UE's GT sleep off so GT never fights VBlank), self-healing
//     back to software pacing within 3 frames if actual cadence ever exceeds the cap.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <intrin.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cwchar>

namespace opf {
namespace {

using PresentCheckedFn = bool(__fastcall*)(void* viewport, int32_t syncInterval);

constexpr char kPresentCallPat[] =
    "45 84 F6 74 07 E8 ?? ?? ?? ?? 8B F8 8B D7 48 8B CB E8 ?? ?? ?? ?? "
    "0F B6 F8 84 C0 75 6C 48 8B 8B 38 01 00 00";
constexpr size_t kPresentCallOff = 0x11;  // E8 rel32 -> FD3D12Viewport::PresentChecked

constexpr char kPresentCheckedPat[] =
    "89 54 24 10 4C 8B DC 57 41 56 48 83 EC 58 45 33 F6 48 8B F9 "
    "44 38 71 2B 74 49 48 8B 49 30";

// GConsoleManager lookup (same verified UE 5.3 signature used by skin_separable.cpp / menu_hdr_background.cpp):
//   rcx = GConsoleManager, FindConsoleVariable(L"r.HDR.UI.Luminance", true) at vtable+0xB8, GetInt at +0x90.
constexpr char kConsoleMgrPat[] =
    "48 8B 0D ?? ?? ?? ?? 48 85 C9 75 0C E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? "
    "48 8B 01 48 8D 15 ?? ?? ?? ?? 41 B0 01 FF 90 B8 00 00 00";
constexpr size_t kConsoleMgrLoad1 = 0, kConsoleMgrLoad2 = 17, kConsoleMgrName = 27;
constexpr size_t kCvarFindVar = 0xB8, kCvarGetInt = 0x90;

using FindCvarFn = void*(__fastcall*)(void* mgr, const wchar_t* name, bool trackFrequentCalls);
using CvarGetIntFn = int32_t(__fastcall*)(void* cvar);

struct DiscoveredSites {
    uint8_t* callSite = nullptr;
    uint8_t* presentChecked = nullptr;
    void** consoleMgrSlot = nullptr;
};

std::atomic<PresentCheckedFn> g_origPresent{nullptr};
std::atomic<bool> g_installed{false};
std::atomic<bool> g_enabled{true};

// Real-time FG cvar discovery (GameThread-only pointers, single-writer atomic summary for RHIThread).
void** g_consoleMgrSlot = nullptr;
void* g_cvarDlssg = nullptr;
void* g_cvarFsrFg = nullptr;
void* g_cvarXessFg = nullptr;
uint64_t g_lastCvarResolveTicks = 0;
std::atomic<bool> g_fgActiveCached{false};

// Shared GT <-> RHI state (single-writer atomics, zero locks).
std::atomic<double> g_targetFps{0.0};
std::atomic<uint64_t> g_lastPresentTicks{0};
std::atomic<uint64_t> g_swallowUntilTicks{0};
std::atomic<bool> g_takingOver{false};
std::atomic<uint64_t> g_lastWaitUs{0};

// Present-thread-only pacing deadline and closed-loop VSync state.
uint64_t g_nextPresentTicks = 0;
uint64_t g_prevPresentEndTicks = 0;
double g_pacedFpsLast = 0.0;
int32_t g_lastSyncInterval = -1;
bool g_vsyncPaced = false;
uint32_t g_vsyncBlockHits = 0;
uint32_t g_vsyncFastStreak = 0;
int32_t g_vsyncFasterSync = 0;
double g_vsyncFasterFps = 0.0;

// Telemetry counters.
std::atomic<uint64_t> g_pacedFrames{0};
std::atomic<uint64_t> g_lateFrames{0};
std::atomic<uint64_t> g_resets{0};
std::atomic<uint64_t> g_fgYields{0};
std::atomic<uint64_t> g_vsyncPassthroughCount{0};
std::atomic<uint64_t> g_totalWaitUs{0};
std::atomic<uint64_t> g_maxWaitUs{0};
std::atomic<uint64_t> g_gtSkips{0};

#ifdef OPF_SELFTEST
std::atomic<bool (*)(void)> g_testFgOverride{nullptr};
#endif

bool PinSelfForPresentPace()
{
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&PinSelfForPresentPace), &mod) ||
        !mod) {
        return false;
    }
    s_pinned.store(true, std::memory_order_release);
    return true;
}

int32_t SafeCvarGetInt(void* cvar) noexcept
{
    if (!cvar) return 0;
    __try {
        void** const vt = *reinterpret_cast<void***>(cvar);
        if (!vt) return 0;
        return reinterpret_cast<CvarGetIntFn>(vt[kCvarGetInt / 8])(cvar);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0;
    }
}

void* SafeFindCvar(void* mgr, const wchar_t* name) noexcept
{
    if (!mgr || !name) return nullptr;
    __try {
        void** const vt = *reinterpret_cast<void***>(mgr);
        if (!vt) return nullptr;
        return reinterpret_cast<FindCvarFn>(vt[kCvarFindVar / 8])(mgr, name, false);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

// Called on GameThread (inside FrameCapPresentPaceOnRate): reads the actual live engine FG CVars
// (`r.Streamline.DLSSG.Enable`, `r.FidelityFX.FI.Enabled`, `r.XeSS.FrameGeneration.Enabled`) plus
// AMD's `FrameGenPresentsQuiet()`, falling back to Altar's UI flag only before any FG CVar is registered.
bool RefreshFgActiveGameThread(uint64_t nowTicks, uint64_t freq) noexcept
{
#ifdef OPF_SELFTEST
    if (const auto fn = g_testFgOverride.load(std::memory_order_acquire)) {
        const bool v = fn();
        g_fgActiveCached.store(v, std::memory_order_relaxed);
        return v;
    }
#endif
    if (FrameGenPresentsQuiet() == 0) {
        g_fgActiveCached.store(true, std::memory_order_relaxed);
        return true;
    }
    if (g_consoleMgrSlot && (!g_cvarDlssg || !g_cvarFsrFg || !g_cvarXessFg) &&
        (g_lastCvarResolveTicks == 0 || (nowTicks >= g_lastCvarResolveTicks && nowTicks - g_lastCvarResolveTicks >= freq))) {
        g_lastCvarResolveTicks = nowTicks;
        void* const mgr = util::SafeReadOr<void*>(g_consoleMgrSlot, nullptr);
        if (mgr) {
            if (!g_cvarDlssg) g_cvarDlssg = SafeFindCvar(mgr, L"r.Streamline.DLSSG.Enable");
            if (!g_cvarFsrFg) g_cvarFsrFg = SafeFindCvar(mgr, L"r.FidelityFX.FI.Enabled");
            if (!g_cvarXessFg) g_cvarXessFg = SafeFindCvar(mgr, L"r.XeSS.FrameGeneration.Enabled");
        }
    }
    bool fgOn = false;
    if (g_cvarDlssg || g_cvarFsrFg || g_cvarXessFg) {
        fgOn = SafeCvarGetInt(g_cvarDlssg) > 0 || SafeCvarGetInt(g_cvarFsrFg) > 0 || SafeCvarGetInt(g_cvarXessFg) > 0;
    } else {
        fgOn = FrameCapStartFgActive();
    }
    g_fgActiveCached.store(fgOn, std::memory_order_relaxed);
    return fgOn;
}

bool IsFgActiveNow() noexcept
{
#ifdef OPF_SELFTEST
    if (const auto fn = g_testFgOverride.load(std::memory_order_acquire)) {
        return fn();
    }
#endif
    if (FrameGenPresentsQuiet() == 0) return true;
    return g_fgActiveCached.load(std::memory_order_relaxed);
}

HANDLE HighResWaitTimer() noexcept
{
    static HANDLE s_timer = []() -> HANDLE {
        // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION (0x00000002, Win10 1803+) gives ~0.5 ms wake granularity
        // without mutating global timeBeginPeriod. Falls back to nullptr (-> Sleep(1)) on older OS/Wine.
        constexpr DWORD kHighResFlag = 0x00000002u;
        return CreateWaitableTimerExW(nullptr, nullptr, kHighResFlag, TIMER_ALL_ACCESS);
    }();
    return s_timer;
}

void WaitUntilQpc(uint64_t targetTicks, uint64_t freq) noexcept
{
    // Leave 1.25 ms for final _mm_pause spin so OS timer wake jitter never overshoots targetTicks.
    const uint64_t spinMarginTicks = freq / 800u;
    const HANDLE timer = HighResWaitTimer();

    for (;;) {
        const uint64_t now = util::NowTicks();
        if (now >= targetTicks) return;
        const uint64_t rem = targetTicks - now;
        if (rem <= spinMarginTicks) break;
        const uint64_t sleepTicks = rem - spinMarginTicks;
        uint64_t sleepUs = (sleepTicks * 1000000ull) / freq;
        if (sleepUs > 100000ull) sleepUs = 100000ull;  // bounded chunk so live toggle/cap changes respond quickly
        if (timer && sleepUs >= 500ull) {
            LARGE_INTEGER due{};
            due.QuadPart = -static_cast<LONGLONG>(sleepUs * 10ull);
            if (SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0)) {
                WaitForSingleObject(timer, 150u);
            } else {
                Sleep(1);
            }
        } else if (sleepUs >= 2000ull) {
            Sleep(1);
        } else {
            break;
        }
        if (!g_enabled.load(std::memory_order_relaxed)) return;
    }

    while (util::NowTicks() < targetTicks) {
        _mm_pause();
    }
}

bool __fastcall HookPresentChecked(void* viewport, int32_t syncInterval)
{
    const PresentCheckedFn orig = g_origPresent.load(std::memory_order_acquire);
    const uint64_t freq = util::QpcFreq();
    const uint64_t now = util::NowTicks();
    g_lastPresentTicks.store(now, std::memory_order_release);

    const bool enabled = g_enabled.load(std::memory_order_relaxed);
    const double fps = g_targetFps.load(std::memory_order_acquire);
    const bool fg = IsFgActiveNow();
    const bool swallowed = now < g_swallowUntilTicks.load(std::memory_order_relaxed);

    if (!enabled || fg || swallowed || !(fps > 1.0 && fps < 1000.0)) {
        if (fg && fps > 1.0 && fps < 1000.0) g_fgYields.fetch_add(1, std::memory_order_relaxed);
        g_nextPresentTicks = 0;
        g_prevPresentEndTicks = 0;
        g_pacedFpsLast = 0.0;
        g_lastSyncInterval = -1;
        g_vsyncPaced = false;
        g_vsyncBlockHits = 0;
        g_vsyncFastStreak = 0;
        g_vsyncFasterSync = 0;
        g_vsyncFasterFps = 0.0;
        g_lastWaitUs.store(0, std::memory_order_relaxed);
        const bool ret = orig ? orig(viewport, syncInterval) : true;
        if (!ret) g_swallowUntilTicks.store(util::NowTicks() + freq, std::memory_order_relaxed);
        return ret;
    }

    const uint64_t periodTicks = static_cast<uint64_t>(static_cast<double>(freq) / fps + 0.5);
    const bool fpsChanged = std::fabs(fps - g_pacedFpsLast) > 0.01;
    const bool syncChanged = syncInterval != g_lastSyncInterval;
    if (fpsChanged || syncChanged) {
        if (fpsChanged) {
            g_nextPresentTicks = 0;
            g_pacedFpsLast = fps;
        }
        g_lastSyncInterval = syncInterval;
        g_vsyncPaced = false;
        g_vsyncBlockHits = 0;
        g_vsyncFastStreak = 0;
        g_vsyncFasterSync = 0;
        g_vsyncFasterFps = 0.0;
    }

    // Closed-loop hardware VSync pass-through: active only after directly observing orig(Present) block on
    // VBlank right after our own pre-Present wait. Skips redundant software wait while keeping UE's GT sleep
    // suppressed so GT never fights VBlank, and exits within 3 frames if actual cadence exceeds the cap.
    if (syncInterval > 0 && g_vsyncPaced) {
        const uint64_t tPres0 = now;
        const bool ret = orig ? orig(viewport, syncInterval) : true;
        const uint64_t tPres1 = util::NowTicks();
        if (!ret) {
            g_swallowUntilTicks.store(tPres1 + freq, std::memory_order_relaxed);
            g_nextPresentTicks = 0;
            g_prevPresentEndTicks = 0;
            g_vsyncPaced = false;
            return ret;
        }
        const uint64_t presWaitUs = tPres1 > tPres0 ? ((tPres1 - tPres0) * 1000000ull) / freq : 0;
        g_lastWaitUs.store(presWaitUs, std::memory_order_relaxed);
        g_vsyncPassthroughCount.fetch_add(1, std::memory_order_relaxed);

        if (g_prevPresentEndTicks != 0 && tPres1 > g_prevPresentEndTicks) {
            const uint64_t dtTicks = tPres1 - g_prevPresentEndTicks;
            const uint64_t minHoldTicks = (periodTicks * 97ull) / 100ull;
            if (dtTicks < minHoldTicks) {
                if (++g_vsyncFastStreak >= 3u) {
                    g_vsyncPaced = false;
                    g_vsyncBlockHits = 0;
                    g_vsyncFastStreak = 0;
                    g_vsyncFasterSync = syncInterval;
                    g_vsyncFasterFps = fps;
                    g_nextPresentTicks = tPres1 + periodTicks;
                    g_resets.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                g_vsyncFastStreak = 0;
            }
        }
        g_prevPresentEndTicks = tPres1;
        return ret;
    }

    uint64_t waitUs = 0;
    bool didWait = false;
    bool anchorAfterPresent = false;
    if (g_nextPresentTicks == 0) {
        anchorAfterPresent = true;
        g_resets.fetch_add(1, std::memory_order_relaxed);
    } else if (now < g_nextPresentTicks) {
        const uint64_t tWait0 = now;
        WaitUntilQpc(g_nextPresentTicks, freq);
        const uint64_t tWait1 = util::NowTicks();
        waitUs = tWait1 > tWait0 ? ((tWait1 - tWait0) * 1000000ull) / freq : 0;
        didWait = true;
        g_nextPresentTicks += periodTicks;
        g_pacedFrames.fetch_add(1, std::memory_order_relaxed);
        g_totalWaitUs.fetch_add(waitUs, std::memory_order_relaxed);
        util::AtomicMax(g_maxWaitUs, waitUs);
    } else {
        // Arrived late: present immediately without sleeping. If late by more than 1/8 period (~2 ms at 60 FPS),
        // re-anchor the grid AFTER orig(Present) returns so any DXGI/VBlank block inside orig() doesn't eat into
        // the next period (keeps both late recovery and closed-loop VSync detection clean).
        g_lateFrames.fetch_add(1, std::memory_order_relaxed);
        if (now - g_nextPresentTicks > (periodTicks >> 3)) {
            anchorAfterPresent = true;
            g_resets.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_nextPresentTicks += periodTicks;
        }
    }

    g_lastWaitUs.store(waitUs, std::memory_order_relaxed);
    const uint64_t tPres0 = util::NowTicks();
    const bool ret = orig ? orig(viewport, syncInterval) : true;
    const uint64_t tPres1 = util::NowTicks();
    if (!ret) {
        g_swallowUntilTicks.store(tPres1 + freq, std::memory_order_relaxed);
        g_nextPresentTicks = 0;
        g_prevPresentEndTicks = 0;
        return ret;
    }
    if (anchorAfterPresent) {
        g_nextPresentTicks = tPres1 + periodTicks;
    }

    if (syncInterval > 0 && didWait) {
        const uint64_t presBlockTicks = tPres1 > tPres0 ? (tPres1 - tPres0) : 0;
        const bool alreadyProvedFaster =
            (g_vsyncFasterSync == syncInterval && std::fabs(fps - g_vsyncFasterFps) <= 0.01);
        if (!alreadyProvedFaster && presBlockTicks >= (periodTicks >> 2)) {
            if (++g_vsyncBlockHits >= 2u) {
                g_vsyncPaced = true;
                g_vsyncBlockHits = 0;
                g_vsyncFastStreak = 0;
                g_nextPresentTicks = 0;
            }
        }
    }
    g_prevPresentEndTicks = tPres1;
    return ret;
}

bool DiscoverSites(const GameModule& game, DiscoveredSites* out, const char** why)
{
    if (!out) return false;
    *out = {};

    const auto callHits = FindAll(game.text, ParsePattern(kPresentCallPat));
    if (callHits.size() != 1) {
        if (why) *why = callHits.empty() ? "FD3D12Viewport::Present call block not found" : "Present call block not unique";
        return false;
    }
    const auto fnHits = FindAll(game.text, ParsePattern(kPresentCheckedPat));
    if (fnHits.size() != 1) {
        if (why) *why = fnHits.empty() ? "FD3D12Viewport::PresentChecked not found" : "PresentChecked not unique";
        return false;
    }

    uint8_t* const callSite = callHits[0] + kPresentCallOff;
    uint8_t* const target = pat::FollowCall(callSite);
    if (!target || target != fnHits[0]) {
        if (why) *why = "Present call target does not match FD3D12Viewport::PresentChecked";
        return false;
    }

    // Cross-check IDXGISwapChain::Present call (`FF 50 40`) inside PresentChecked.
    bool hasSwapPresent = false;
    const uint8_t* const end = (target + 0x160u <= game.text.end) ? target + 0x160u : game.text.end;
    for (const uint8_t* p = target; p + 3 <= end; ++p) {
        if (p[0] == 0xFF && p[1] == 0x50 && p[2] == 0x40) {
            hasSwapPresent = true;
            break;
        }
    }
    if (!hasSwapPresent) {
        if (why) *why = "SwapChain->Present (FF 50 40) not found inside PresentChecked";
        return false;
    }

    out->callSite = callSite;
    out->presentChecked = target;

    // Best-effort GConsoleManager slot discovery for real-time FG CVar inspection.
    const auto mgrHits = FindAll(game.text, ParsePattern(kConsoleMgrPat));
    for (uint8_t* h : mgrHits) {
        uint8_t* const s1 = RipTarget(h + kConsoleMgrLoad1, 3, 7);
        uint8_t* const s2 = RipTarget(h + kConsoleMgrLoad2, 3, 7);
        const auto* const str = reinterpret_cast<const wchar_t*>(RipTarget(h + kConsoleMgrName, 3, 7));
        if (s1 == s2 && game.data.Contains(s1) && game.rdata.Contains(str) &&
            std::wcscmp(str, L"r.HDR.UI.Luminance") == 0) {
            out->consoleMgrSlot = reinterpret_cast<void**>(s1);
            break;
        }
    }
    return true;
}

}  // namespace

bool InstallFrameCapPresentPace(bool beforeGameCode, bool enabled)
{
    g_enabled.store(enabled, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire)) return true;
    if (!enabled) return false;
    if (!beforeGameCode) {
        Log("[presentpace] FrameCapPresentPace not installed: loaded late, after game threads started");
        return false;
    }
    if (!PinSelfForPresentPace()) {
        Log("[presentpace] FrameCapPresentPace not installed: failed to pin module");
        return false;
    }

    // Best-effort locate Altar's global FG state byte so FG detection works even if FrameRateLimitAtStart=0.
    FindFrameCapStart();

    if (!NpcPacingEnsureCapRateHook("[presentpace] FrameCapPresentPace")) {
        Log("[presentpace] FrameCapPresentPace unavailable (NpcCreationPacing GetMaxTickRate hook not ready)");
        return false;
    }

    const GameModule& game = Game();
    DiscoveredSites sites{};
    const char* why = nullptr;
    if (!DiscoverSites(game, &sites, &why)) {
        Log("[presentpace] FrameCapPresentPace unavailable (%s)", why ? why : "unknown");
        return false;
    }

    constexpr size_t kPageSize = 32;
    uint8_t* const page = AllocNearGame(kPageSize);
    if (!page) {
        Log("[presentpace] FrameCapPresentPace not installed: AllocNearGame failed");
        return false;
    }
    std::memset(page, 0xCC, kPageSize);
    x64::Emitter em(page, kPageSize);
    em.jmpAbs(reinterpret_cast<const void*>(&HookPresentChecked));
    if (!em.ok() || !util::FitsRel32(sites.callSite + 5, page)) {
        FreeOwnCode(page);
        Log("[presentpace] FrameCapPresentPace not installed: relay out of rel32 range");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(page, kPageSize, "presentpace")) {
        Log("[presentpace] FrameCapPresentPace not installed: SealExecMemoryOrFree failed");
        return false;
    }

    uint8_t patch[5] = {0xE8};
    util::WriteUnaligned<int32_t>(
        patch + 1, static_cast<int32_t>(reinterpret_cast<intptr_t>(page) - reinterpret_cast<intptr_t>(sites.callSite + 5)));
    g_origPresent.store(reinterpret_cast<PresentCheckedFn>(sites.presentChecked), std::memory_order_release);

    const rollback::PatchSite patchSite = rollback::PatchSite::MakeCode(sites.callSite, patch, 5);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&patchSite, 1), page, {}, /*liveExposed=*/false, "presentpace");
    if (!ro.applied) {
        if (ro.canClearOriginals) g_origPresent.store(nullptr, std::memory_order_release);
        Log("[presentpace] FrameCapPresentPace not installed: patch transaction failed");
        return false;
    }

    g_consoleMgrSlot = sites.consoleMgrSlot;
    g_installed.store(true, std::memory_order_release);
    Log("[presentpace] FrameCapPresentPace installed (FD3D12Viewport::Present call exe+0x%X -> PresentChecked exe+0x%X, GConsoleManager=%s)",
        static_cast<unsigned>(sites.callSite - game.base),
        static_cast<unsigned>(sites.presentChecked - game.base),
        g_consoleMgrSlot ? "ok" : "fallback");
    return true;
}

void SetFrameCapPresentPace(bool enabled)
{
    const bool prev = g_enabled.exchange(enabled, std::memory_order_relaxed);
    if (!enabled) g_takingOver.store(false, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire) && prev != enabled) {
        Log("[presentpace] FrameCapPresentPace %s", enabled ? "on" : "off (stock UE frame-start cap)");
    }
}

bool FrameCapPresentPaceOnRate(float rate, bool menuCut)
{
    if (!g_installed.load(std::memory_order_acquire) || !g_enabled.load(std::memory_order_relaxed)) {
        g_targetFps.store(0.0, std::memory_order_release);
        g_takingOver.store(false, std::memory_order_relaxed);
        return false;
    }
    const uint64_t now = util::NowTicks();
    const uint64_t freq = util::QpcFreq();
    const bool validCap = !menuCut && rate > 1.0f && rate < 1000.0f;
    g_targetFps.store(validCap ? static_cast<double>(rate) : 0.0, std::memory_order_release);
    if (!validCap || RefreshFgActiveGameThread(now, freq)) {
        g_takingOver.store(false, std::memory_order_relaxed);
        return false;
    }
    const uint64_t lastPres = g_lastPresentTicks.load(std::memory_order_acquire);
    const bool presentLive = lastPres != 0 && now >= lastPres && (now - lastPres) < (freq / 2u);
    const bool swallowed = now < g_swallowUntilTicks.load(std::memory_order_relaxed);
    if (!presentLive || swallowed) {
        g_takingOver.store(false, std::memory_order_relaxed);
        return false;
    }
    g_takingOver.store(true, std::memory_order_relaxed);
    g_gtSkips.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool FrameCapPresentPaceActive()
{
    return g_takingOver.load(std::memory_order_relaxed);
}

bool FrameCapPresentPaceFgActive()
{
    return IsFgActiveNow();
}

uint64_t FrameCapPresentPaceLastWaitUs()
{
    return g_lastWaitUs.load(std::memory_order_relaxed);
}

void LogFrameCapPresentPaceStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    static uint64_t lastPaced = 0, lastLate = 0, lastResets = 0, lastFg = 0, lastVs = 0, lastWaitUs = 0, lastGt = 0;
    const uint64_t p = g_pacedFrames.load(std::memory_order_relaxed);
    const uint64_t l = g_lateFrames.load(std::memory_order_relaxed);
    const uint64_t r = g_resets.load(std::memory_order_relaxed);
    const uint64_t fg = g_fgYields.load(std::memory_order_relaxed);
    const uint64_t vs = g_vsyncPassthroughCount.load(std::memory_order_relaxed);
    const uint64_t wu = g_totalWaitUs.load(std::memory_order_relaxed);
    const uint64_t gt = g_gtSkips.load(std::memory_order_relaxed);
    if (p == lastPaced && l == lastLate && fg == lastFg && vs == lastVs) return;
    const uint64_t dp = p - lastPaced;
    const uint64_t dw = wu - lastWaitUs;
    Log("[presentpace] since last report: paced %llu (avg wait %.2f ms, max %.2f ms), late %llu, resets %llu, gt-sleep-handed-off %llu, fg-yields %llu, vsync-passthrough %llu, target %.1f fps",
        static_cast<unsigned long long>(dp),
        dp ? static_cast<double>(dw) / (static_cast<double>(dp) * 1000.0) : 0.0,
        static_cast<double>(g_maxWaitUs.load(std::memory_order_relaxed)) / 1000.0,
        static_cast<unsigned long long>(l - lastLate),
        static_cast<unsigned long long>(r - lastResets),
        static_cast<unsigned long long>(gt - lastGt),
        static_cast<unsigned long long>(fg - lastFg),
        static_cast<unsigned long long>(vs - lastVs),
        g_targetFps.load(std::memory_order_relaxed));
    lastPaced = p;
    lastLate = l;
    lastResets = r;
    lastFg = fg;
    lastVs = vs;
    lastWaitUs = wu;
    lastGt = gt;
}

#ifdef OPF_SELFTEST
bool FrameCapPresentPaceTestDiscover(const GameModule& game, uint32_t outRvas[2], const char** why)
{
    DiscoveredSites s{};
    if (!DiscoverSites(game, &s, why)) return false;
    if (outRvas) {
        outRvas[0] = static_cast<uint32_t>(s.callSite - game.base);
        outRvas[1] = static_cast<uint32_t>(s.presentChecked - game.base);
    }
    return true;
}

void FrameCapPresentPaceTestSetup(void* fakeOrigPresent, bool (*fakeFg)(), bool enabled)
{
    g_origPresent.store(reinterpret_cast<PresentCheckedFn>(fakeOrigPresent), std::memory_order_release);
    g_testFgOverride.store(fakeFg, std::memory_order_release);
    g_installed.store(fakeOrigPresent != nullptr, std::memory_order_release);
    g_enabled.store(enabled, std::memory_order_relaxed);
    g_targetFps.store(0.0, std::memory_order_release);
    g_lastPresentTicks.store(0, std::memory_order_release);
    g_swallowUntilTicks.store(0, std::memory_order_release);
    g_takingOver.store(false, std::memory_order_relaxed);
    g_lastWaitUs.store(0, std::memory_order_relaxed);
    g_fgActiveCached.store(false, std::memory_order_relaxed);
    g_nextPresentTicks = 0;
    g_prevPresentEndTicks = 0;
    g_pacedFpsLast = 0.0;
    g_lastSyncInterval = -1;
    g_vsyncPaced = false;
    g_vsyncBlockHits = 0;
    g_vsyncFastStreak = 0;
    g_vsyncFasterSync = 0;
    g_vsyncFasterFps = 0.0;
    g_pacedFrames.store(0, std::memory_order_relaxed);
    g_lateFrames.store(0, std::memory_order_relaxed);
    g_resets.store(0, std::memory_order_relaxed);
    g_fgYields.store(0, std::memory_order_relaxed);
    g_vsyncPassthroughCount.store(0, std::memory_order_relaxed);
    g_totalWaitUs.store(0, std::memory_order_relaxed);
    g_maxWaitUs.store(0, std::memory_order_relaxed);
    g_gtSkips.store(0, std::memory_order_relaxed);
}

bool FrameCapPresentPaceTestPresent(void* viewport, int32_t syncInterval)
{
    return HookPresentChecked(viewport, syncInterval);
}

void FrameCapPresentPaceTestGetStats(FrameCapPresentPaceStats* out)
{
    if (!out) return;
    out->pacedFrames = g_pacedFrames.load(std::memory_order_relaxed);
    out->lateFrames = g_lateFrames.load(std::memory_order_relaxed);
    out->resets = g_resets.load(std::memory_order_relaxed);
    out->fgYields = g_fgYields.load(std::memory_order_relaxed);
    out->vsyncPassthroughs = g_vsyncPassthroughCount.load(std::memory_order_relaxed);
    out->gtSkips = g_gtSkips.load(std::memory_order_relaxed);
    out->lastWaitUs = g_lastWaitUs.load(std::memory_order_relaxed);
}
#endif

}  // namespace opf
