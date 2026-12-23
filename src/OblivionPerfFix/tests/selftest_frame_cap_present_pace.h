// Self-tests for FrameCapPresentPace (Present-time high-resolution pacing + closed-loop VSync handling).
#pragma once

#include "common.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace frame_cap_present_pace {

namespace {

std::atomic<int> g_presentCalls{0};
bool g_fakePresentReturn = true;
bool g_fakeFg = false;

// Simulated hardware VBlank period (0 = non-blocking VRR / VSync-OFF / NVCP-forced-OFF).
uint64_t g_fakeVblankPeriodUs = 0;
uint64_t g_fakeVblankOriginUs = 0;

bool FakeFgQuery() { return g_fakeFg; }

void BusyWaitUntilUs(uint64_t targetUs)
{
    while (opf::util::NowUs() < targetUs) SwitchToThread();
}

void BusyWaitUs(uint64_t us)
{
    BusyWaitUntilUs(opf::util::NowUs() + us);
}

bool __fastcall FakeOrigPresent(void* /*viewport*/, int32_t syncInterval)
{
    g_presentCalls.fetch_add(1, std::memory_order_relaxed);
    if (syncInterval > 0 && g_fakeVblankPeriodUs > 0) {
        const uint64_t period = g_fakeVblankPeriodUs * static_cast<uint64_t>(syncInterval);
        const uint64_t now = opf::util::NowUs();
        if (g_fakeVblankOriginUs == 0) g_fakeVblankOriginUs = now;
        const uint64_t elapsed = now > g_fakeVblankOriginUs ? (now - g_fakeVblankOriginUs) : 0;
        const uint64_t nextVblank = g_fakeVblankOriginUs + ((elapsed / period) + 1u) * period;
        BusyWaitUntilUs(nextVblank);
    }
    return g_fakePresentReturn;
}

}  // namespace

static void Run(const opf::GameModule& game)
{
    printf("== FrameCapPresentPace ==\n");

    // 1. Binary discovery on mapped OblivionRemastered-Win64-Shipping.exe
    uint32_t rvas[2] = {};
    const char* why = nullptr;
    const bool found = opf::FrameCapPresentPaceTestDiscover(game, rvas, &why);
    Check(found, "presentpace: discovers FD3D12Viewport::Present call, PresentChecked target, and SwapChain->Present");
    if (found && game.timeDateStamp == 0xF19077A4u) {
        Check(rvas[0] == 0x25634A7u && rvas[1] == 0x2563540u,
              "presentpace: RVAs match build 19115871 (call=0x25634A7, PresentChecked=0x2563540)");
    }

    auto reset = [](uint64_t vblankUs, bool enabled) {
        g_presentCalls.store(0);
        g_fakePresentReturn = true;
        g_fakeFg = false;
        g_fakeVblankPeriodUs = vblankUs;
        g_fakeVblankOriginUs = 0;
        opf::FrameCapPresentPaceTestSetup(reinterpret_cast<void*>(&FakeOrigPresent), &FakeFgQuery, enabled);
    };

    // 2. Fail-closed watchdog: before any Present has happened, CapRateHook does NOT suppress UE's cap sleep
    reset(0, true);
    Check(!opf::FrameCapPresentPaceOnRate(60.0f, false) && !opf::FrameCapPresentPaceActive(),
          "presentpace: stays fail-closed (does not suppress GT sleep) before first live Present");

    // 3. After live Present, GT sleep hands off to Present pacing (60 FPS, VSync OFF)
    opf::FrameCapPresentPaceTestPresent(nullptr, 0);
    Check(opf::FrameCapPresentPaceOnRate(60.0f, false) && opf::FrameCapPresentPaceActive(),
          "presentpace: activates and hands off GT cap sleep once Present is live");

    // 4. Precision pacing test: 8 frames @ 125 Hz (8.0 ms period) with alternating 1.0 ms / 4.5 ms work
    reset(0, true);
    opf::FrameCapPresentPaceTestPresent(nullptr, 0);  // prime watchdog
    Check(opf::FrameCapPresentPaceOnRate(125.0f, false), "presentpace: 125 Hz cap handed off");
    opf::FrameCapPresentPaceTestPresent(nullptr, 0);  // anchor frame 0
    uint64_t prevUs = opf::util::NowUs();
    double maxErrMs = 0.0;
    for (int i = 0; i < 8; ++i) {
        BusyWaitUs((i % 2 == 0) ? 1000u : 4500u);
        opf::FrameCapPresentPaceTestPresent(nullptr, 0);
        const uint64_t nowUs = opf::util::NowUs();
        const double dtMs = static_cast<double>(nowUs - prevUs) / 1000.0;
        prevUs = nowUs;
        const double err = std::fabs(dtMs - 8.0);
        if (err > maxErrMs) maxErrMs = err;
    }
    opf::FrameCapPresentPaceStats st{};
    opf::FrameCapPresentPaceTestGetStats(&st);
    Check(st.pacedFrames == 8 && maxErrMs < 2.0 && opf::FrameCapPresentPaceLastWaitUs() > 1500u,
          "presentpace: absorbs alternating 1.0 ms / 4.5 ms work swings into flat 8.0 ms Present intervals");

    // 5. Frame Generation active -> immediately yields cleanly to FG/UE
    g_fakeFg = true;
    Check(!opf::FrameCapPresentPaceOnRate(60.0f, false) && !opf::FrameCapPresentPaceActive(),
          "presentpace: yields immediately when Frame Generation is active");
    opf::FrameCapPresentPaceTestPresent(nullptr, 0);
    opf::FrameCapPresentPaceTestGetStats(&st);
    Check(st.fgYields >= 1, "presentpace: Present hook counts FG yield and does not sleep");

    // 6a. Closed-loop VSync — G-Sync/FreeSync (Hz - 3) or NVCP-forced-OFF: syncInterval=1 does NOT block,
    //     so software Present pacing stays active and honors the cap with zero passthrough!
    reset(0, true);
    opf::FrameCapPresentPaceTestPresent(nullptr, 1);  // prime watchdog
    Check(opf::FrameCapPresentPaceOnRate(125.0f, false), "presentpace: VRR/syncInterval=1 cap handed off");
    opf::FrameCapPresentPaceTestPresent(nullptr, 1);  // anchor
    for (int i = 0; i < 6; ++i) {
        BusyWaitUs(1500u);
        opf::FrameCapPresentPaceTestPresent(nullptr, 1);
    }
    opf::FrameCapPresentPaceTestGetStats(&st);
    Check(st.pacedFrames == 6 && st.vsyncPassthroughs == 0 && opf::FrameCapPresentPaceOnRate(125.0f, false),
          "presentpace: VRR / non-blocking syncInterval=1 stays software Present-paced (fixes G-Sync Hz-3 & NVCP off)");

    // 6b. Closed-loop VSync — Fixed-Hz VSync matching cap (125 Hz VBlank == 125 FPS cap, 8.0 ms):
    //     self-detects VBlank blocking after pre-Present wait, switches to hardware VSync pass-through while
    //     keeping UE's GT sleep suppressed, and forwards VSync wait slack to CreateAhead.
    reset(8000u, true);  // 8.0 ms hardware VBlank (125 Hz)
    opf::FrameCapPresentPaceTestPresent(nullptr, 1);  // prime watchdog
    Check(opf::FrameCapPresentPaceOnRate(125.0f, false), "presentpace: fixed-Hz VSync cap handed off");
    for (int i = 0; i < 10; ++i) {
        BusyWaitUs(1500u);
        opf::FrameCapPresentPaceTestPresent(nullptr, 1);
    }
    opf::FrameCapPresentPaceTestGetStats(&st);
    Check(st.vsyncPassthroughs >= 3 && opf::FrameCapPresentPaceOnRate(125.0f, false) &&
              opf::FrameCapPresentPaceLastWaitUs() > 3000u,
          "presentpace: fixed-Hz VSync matching cap self-detects VBlank and passes through with GT sleep still off");

    // 6c. Self-healing exit: if VSync is turned off mid-run (e.g. NVCP override) while in VSync pass-through,
    //     3 fast frames exit pass-through and immediately resume exact software Present pacing!
    g_fakeVblankPeriodUs = 0;  // VSync stops blocking!
    const uint64_t pacedBeforeExit = st.pacedFrames;
    for (int i = 0; i < 8; ++i) {
        BusyWaitUs(1000u);
        opf::FrameCapPresentPaceTestPresent(nullptr, 1);
    }
    opf::FrameCapPresentPaceTestGetStats(&st);
    Check(st.pacedFrames >= pacedBeforeExit + 3,
          "presentpace: self-heals back to software Present pacing within 3 frames if VSync stops holding the cap");

    // 6d. Fixed-Hz VSync FASTER than cap (4.0 ms VBlank = 250 Hz under 100 FPS / 10.0 ms cap):
    //     even if a VBlank collision probes pass-through, 3 fast frames prove VSync > cap and lock software pacing!
    reset(4000u, true);  // 250 Hz VBlank
    opf::FrameCapPresentPaceTestPresent(nullptr, 1);  // prime watchdog
    Check(opf::FrameCapPresentPaceOnRate(100.0f, false), "presentpace: 100 FPS cap on 250 Hz fixed VSync handed off");
    for (int i = 0; i < 12; ++i) {
        BusyWaitUs(1000u);
        opf::FrameCapPresentPaceTestPresent(nullptr, 1);
    }
    const uint64_t ptAfterWarmup = [&]() {
        opf::FrameCapPresentPaceStats s{};
        opf::FrameCapPresentPaceTestGetStats(&s);
        return s.vsyncPassthroughs;
    }();
    for (int i = 0; i < 6; ++i) {
        BusyWaitUs(1000u);
        opf::FrameCapPresentPaceTestPresent(nullptr, 1);
    }
    opf::FrameCapPresentPaceTestGetStats(&st);
    Check(st.vsyncPassthroughs == ptAfterWarmup && st.pacedFrames >= 6,
          "presentpace: fixed-Hz VSync faster than cap (250 Hz vs 100 cap) does not oscillate and holds software pacing");

    // 7. CustomPresent returning false (external FG/overlay Present) triggers fail-closed stand-down
    reset(0, true);
    g_fakePresentReturn = false;
    opf::FrameCapPresentPaceOnRate(60.0f, false);
    opf::FrameCapPresentPaceTestPresent(nullptr, 0);
    Check(!opf::FrameCapPresentPaceOnRate(60.0f, false),
          "presentpace: stands down cleanly when CustomPresent swallows native Present (returns false)");

    // 8. Live disable restores stock UE cap
    reset(0, true);
    opf::FrameCapPresentPaceTestPresent(nullptr, 0);
    opf::SetFrameCapPresentPace(false);
    Check(!opf::FrameCapPresentPaceOnRate(60.0f, false),
          "presentpace: live disable immediately restores stock UE frame-start cap");

    // Clean test fakes and verify real install on mapped exe
    opf::FrameCapPresentPaceTestSetup(nullptr, nullptr, true);
    if (Installed(opf::InstallFrameCapPresentPace(true, true), "presentpace: installed on mapped exe")) {
        if (game.timeDateStamp == 0xF19077A4u) {
            Check(game.base[0x25634A7] == 0xE8, "presentpace: FD3D12Viewport::Present call site patched cleanly");
        }
    }
}

}  // namespace frame_cap_present_pace
