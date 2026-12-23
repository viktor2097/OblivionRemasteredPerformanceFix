// Self-tests for CellLockWaitFast (TES::s_CellLockMap spin + Dekker WaitOnAddress/WakeByAddressAll).
#pragma once

#include "common.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace cell_lock_wait_fast {

namespace {

std::atomic<int> g_fakeLocks{0};
std::atomic<int> g_fakeUnlocks{0};
std::atomic<int> g_fakeSleeps{0};

void __fastcall FakeLockMutex(void* /*mutex*/, const char* /*tag*/)
{
    g_fakeLocks.fetch_add(1, std::memory_order_relaxed);
}

uintptr_t __fastcall FakeUnlockMutex(void* /*mutex*/)
{
    g_fakeUnlocks.fetch_add(1, std::memory_order_relaxed);
    return 0xCAFEu;
}

void __fastcall FakeSleepWrapper(uint32_t /*ms*/, uint8_t /*immediate*/)
{
    g_fakeSleeps.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

static void Run(const opf::GameModule& game)
{
    printf("== CellLockWaitFast ==\n");

    // 1. Binary discovery on mapped OblivionRemastered-Win64-Shipping.exe
    uint32_t rvas[5] = {};
    const char* why = nullptr;
    const bool found = opf::CellLockWaitFastTestDiscover(game, rvas, &why);
    Check(found, "celllock: discovers OT keyed lock/unlock sites, matching LockMutex/UnlockMutex callees, and KERNEL32!Sleep IAT");
    if (found && game.timeDateStamp == 0xF19077A4u) {
        Check(rvas[0] == 0x694FA70u && rvas[1] == 0x694FA9Eu && rvas[2] == 0x694FBC8u &&
                  rvas[3] == 0x694FC80u && rvas[4] == 0x694FDE7u,
              "celllock: RVAs match build 19115871 (Lock=0x694FA70/+0x694FA9E/+0x694FBC8, Unlock=0x694FC80/+0x694FDE7)");
    }

    auto reset = [](bool enabled) {
        g_fakeLocks.store(0);
        g_fakeUnlocks.store(0);
        g_fakeSleeps.store(0);
        opf::CellLockWaitFastTestSetup(reinterpret_cast<void*>(&FakeLockMutex),
                                       reinterpret_cast<void*>(&FakeUnlockMutex),
                                       reinterpret_cast<void*>(&FakeSleepWrapper), enabled);
    };

    // 2. Disabled or immediate==0 passes through to stock SleepWrapper
    reset(false);
    opf::CellLockWaitFastTestSleepWait(10, 1);
    Check(g_fakeSleeps.load() == 1, "celllock: disabled live toggle delegates to stock SleepWrapper");

    reset(true);
    opf::CellLockWaitFastTestSleepWait(10, 0);
    Check(g_fakeSleeps.load() == 1, "celllock: immediate==0 delegates to stock SleepWrapper");

    // 3. Lost-wakeup immunity: Unlock fires between LockMutex and SleepWait -> instant return without sleeping!
    reset(true);
    opf::CellLockWaitFastTestLockMutex(nullptr, "test");
    const uintptr_t ret = opf::CellLockWaitFastTestUnlockMutex(nullptr);
    const uint64_t t0 = opf::util::NowUs();
    opf::CellLockWaitFastTestSleepWait(15, 1);
    const uint64_t dtUs = opf::util::NowUs() - t0;
    opf::CellLockWaitFastStats st{};
    opf::CellLockWaitFastTestGetStats(&st);
    Check(ret == 0xCAFEu && dtUs < 2000u && st.waits == 1 && st.spinHits == 1 && st.kernelWaits == 0 && st.timeouts == 0,
          "celllock: unlock before SleepWait returns immediately via epoch change (zero lost wakeup)");

    // 4. Multi-thread kernel wait + instant WakeByAddressAll (wait for kernelWaits==1, then unlock before 15 ms timeout)
    reset(true);
    std::atomic<bool> waiterEntered{false};
    uint64_t wakeElapsedUs = 0;
    std::thread waiter([&] {
        opf::CellLockWaitFastTestLockMutex(nullptr, "waiter");
        waiterEntered.store(true, std::memory_order_release);
        const uint64_t start = opf::util::NowUs();
        opf::CellLockWaitFastTestSleepWait(15, 1);
        wakeElapsedUs = opf::util::NowUs() - start;
    });
    while (!waiterEntered.load(std::memory_order_acquire)) SwitchToThread();
    // Wait until waiter finishes its ~50 us SpinPhase and increments kernelWaits, then give it ~500 us to enter WaitOnAddress.
    const uint64_t waitStart = opf::util::NowUs();
    for (;;) {
        opf::CellLockWaitFastTestGetStats(&st);
        if (st.kernelWaits >= 1 || opf::util::NowUs() - waitStart > 10000u) break;
        SwitchToThread();
    }
    const uint64_t settleStart = opf::util::NowUs();
    while (opf::util::NowUs() - settleStart < 500u) SwitchToThread();
    opf::CellLockWaitFastTestUnlockMutex(nullptr);
    waiter.join();
    opf::CellLockWaitFastTestGetStats(&st);
    Check(st.waits == 1 && st.kernelWaits == 1 && st.wakes >= 1 && st.timeouts == 0 && wakeElapsedUs < 12000u,
          "celllock: concurrent Unlock wakes blocked waiter via WakeByAddressAll well before 15 ms stock Sleep");

    // 5. Deadlock-proof fallback: if no Unlock ever occurs, WaitOnAddress times out cleanly within bounded ms
    reset(true);
    opf::CellLockWaitFastTestLockMutex(nullptr, "timeout");
    const uint64_t t1 = opf::util::NowUs();
    opf::CellLockWaitFastTestSleepWait(2, 1);
    const uint64_t timeoutUs = opf::util::NowUs() - t1;
    opf::CellLockWaitFastTestGetStats(&st);
    Check(st.waits == 1 && st.kernelWaits == 1 && st.timeouts == 1 && timeoutUs < 100000u,
          "celllock: bounded timeout guarantees deadlock-proof return even without a matching Unlock");

    // 6. Real 3-site atomic patch transaction on mapped exe
    if (Installed(opf::InstallCellLockWaitFast(true, true), "celllock: installed on mapped exe")) {
        if (game.timeDateStamp == 0xF19077A4u) {
            Check(game.base[0x694FA9E] == 0xE8 && game.base[0x694FBC8] == 0xE8 && game.base[0x694FDE7] == 0xE9,
                  "celllock: all 3 call/jmp sites patched cleanly");
        }
    }
}

}  // namespace cell_lock_wait_fast
