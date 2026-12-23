// Self-tests for WebBrowserIdleSkip (FWebBrowserSingleton::Tick / CefDoMessageLoopWork idle suppression).
#pragma once

#include "common.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace web_browser_idle_skip {

namespace {

struct FakeWeakCtrl {
    void* vtable = nullptr;
    int32_t sharedRef = 0;
    int32_t weakRef = 1;
};

struct FakeWeakWin {
    void* obj = nullptr;
    FakeWeakCtrl* ctrl = nullptr;
};

struct FakeWebBrowserSingleton {
    uint8_t pad0[0xE8] = {};
    FakeWeakWin* data = nullptr;  // +0xE8
    int32_t num = 0;              // +0xF0
    int32_t max = 0;              // +0xF4
};
static_assert(offsetof(FakeWebBrowserSingleton, data) == 0xE8 &&
              offsetof(FakeWebBrowserSingleton, num) == 0xF0, "FakeWebBrowserSingleton layout");

int g_origTicks = 0;
int g_origCefWork = 0;
bool g_freezeKnown = true;
int32_t g_namedFreezes = 0;
int32_t g_freezeMode = 0;

bool FakeFreeze(int32_t* namedFreezes, int32_t* mode)
{
    if (!g_freezeKnown) return false;
    *namedFreezes = g_namedFreezes;
    *mode = g_freezeMode;
    return true;
}

void __fastcall FakeOrigCefWork()
{
    ++g_origCefWork;
}

bool __fastcall FakeOrigTick(uint8_t* /*self*/, float /*dt*/)
{
    ++g_origTicks;
    opf::WebBrowserIdleSkipTestCallCefWork();
    return true;
}

}  // namespace

static void Run(const opf::GameModule& game)
{
    printf("== WebBrowserIdleSkip ==\n");

    // 1. Binary discovery on mapped OblivionRemastered-Win64-Shipping.exe
    uint32_t rvas[3] = {};
    const char* why = nullptr;
    const bool found = opf::WebBrowserIdleSkipTestDiscover(game, rvas, &why);
    Check(found, "cefidle: discovers FWebBrowserSingleton::Tick, CefDoMessageLoopWork call, and MaxForcedMessageLoopHertz xref");
    if (found && game.timeDateStamp == 0xF19077A4u) {
        Check(rvas[0] == 0x5293F20u && rvas[1] == 0x5294538u && rvas[2] == 0x6AC9DD0u,
              "cefidle: RVAs match build 19115871 (Tick=0x5293F20, call=0x5294538, CefDoMessageLoopWork=0x6AC9DD0)");
    }

    // 2. Unit tests with fakes
    auto reset = [](bool enabled) {
        g_origTicks = 0;
        g_origCefWork = 0;
        g_freezeKnown = true;
        g_namedFreezes = 0;
        g_freezeMode = 0;
        opf::WebBrowserIdleSkipTestSetup(reinterpret_cast<void*>(&FakeOrigTick),
                                         reinterpret_cast<void*>(&FakeOrigCefWork),
                                         &FakeFreeze, enabled);
    };

    FakeWebBrowserSingleton self{};
    auto* rawSelf = reinterpret_cast<uint8_t*>(&self);

    // 2a. Active gameplay + 0 windows -> entire Tick skipped (returns true, 0 orig Tick / 0 CefWork)
    reset(true);
    self.num = 0;
    self.data = nullptr;
    const bool r0 = opf::WebBrowserIdleSkipTestCallTick(rawSelf, 0.016f);
    opf::WebBrowserIdleSkipStats st{};
    opf::WebBrowserIdleSkipTestGetStats(&st);
    Check(r0 && g_origTicks == 0 && g_origCefWork == 0 && st.skippedZeroWin == 1,
          "cefidle: active gameplay with 0 browser windows skips Tick and CefDoMessageLoopWork completely");

    // 2b. Menu open / loading screen / unknown freeze state -> 100% pass-through
    reset(true);
    self.num = 0;
    g_namedFreezes = 1;
    opf::WebBrowserIdleSkipTestCallTick(rawSelf, 0.016f);
    g_namedFreezes = 0;
    g_freezeMode = 1;
    opf::WebBrowserIdleSkipTestCallTick(rawSelf, 0.016f);
    g_freezeKnown = false;
    opf::WebBrowserIdleSkipTestCallTick(rawSelf, 0.016f);
    opf::WebBrowserIdleSkipTestGetStats(&st);
    Check(g_origTicks == 3 && g_origCefWork == 3 && st.passMenu == 3 && st.skippedZeroWin == 0,
          "cefidle: menu, loading screen, and unknown freeze state pass through untouched");

    // 2c. Active gameplay + expired weak pointer only -> orig Tick compacts array, CefDoMessageLoopWork skipped
    reset(true);
    FakeWeakCtrl deadCtrl{};
    deadCtrl.sharedRef = 0;
    int dummyWin = 1;
    FakeWeakWin deadArr[1] = {{&dummyWin, &deadCtrl}};
    self.data = deadArr;
    self.num = 1;
    opf::WebBrowserIdleSkipTestCallTick(rawSelf, 0.016f);
    opf::WebBrowserIdleSkipTestGetStats(&st);
    Check(g_origTicks == 1 && g_origCefWork == 0 && st.skippedCefWork == 1 && st.maxWinInPlay == 1,
          "cefidle: active gameplay with only dead weak window pointers runs cleanup Tick but skips CefDoMessageLoopWork");

    // 2d. Active gameplay + live browser window -> 100% pass-through (never breaks visible web views)
    reset(true);
    FakeWeakCtrl liveCtrl{};
    liveCtrl.sharedRef = 1;
    FakeWeakWin liveArr[1] = {{&dummyWin, &liveCtrl}};
    self.data = liveArr;
    self.num = 1;
    opf::WebBrowserIdleSkipTestCallTick(rawSelf, 0.016f);
    opf::WebBrowserIdleSkipTestGetStats(&st);
    Check(g_origTicks == 1 && g_origCefWork == 1 && st.passLiveWin == 1 && st.skippedCefWork == 0,
          "cefidle: active gameplay with a live browser window passes through untouched");

    // 2e. Disabled via live toggle -> 100% pass-through
    reset(false);
    self.num = 0;
    opf::WebBrowserIdleSkipTestCallTick(rawSelf, 0.016f);
    Check(g_origTicks == 1 && g_origCefWork == 1,
          "cefidle: disabled live toggle passes through to stock Tick and CefDoMessageLoopWork");

    // Clean fake freeze hook before testing real install on mapped exe
    opf::WebBrowserIdleSkipTestSetup(nullptr, nullptr, nullptr, true);

    // 3. Real patch transaction + unwind registration on mapped exe
    if (Installed(opf::InstallWebBrowserIdleSkip(true, true), "cefidle: installed on mapped exe")) {
        if (game.timeDateStamp == 0xF19077A4u) {
            Check(game.base[0x5293F20] == 0xE9 && game.base[0x5294538] == 0xE8,
                  "cefidle: Tick entry (E9) and CefDoMessageLoopWork call (E8) patched cleanly");
        }
    }
}

}  // namespace web_browser_idle_skip
