// Self-tests for PsoWaitNoSpin (FD3D12PipelineState::InternalGetPipelineState off-lock wait & reserve handoff).
#pragma once

#include "common.h"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

namespace pso_wait_fix {

namespace {

struct FakePsoEntry {
    uint8_t pad0[0x20] = {};
    void* pso = nullptr;
    void* volatile worker = nullptr;
    SRWLOCK lock = SRWLOCK_INIT;
    volatile int32_t initState = 1;
};

std::atomic<int> g_origCalls{0};
void* g_origRetVal = reinterpret_cast<void*>(0x12345678ull);

void* __fastcall FakeOrigInternalGetPso(void* self)
{
    g_origCalls.fetch_add(1, std::memory_order_relaxed);
    auto* e = static_cast<FakePsoEntry*>(self);
    if (e && e->worker) {
        AcquireSRWLockExclusive(&e->lock);
        e->pso = g_origRetVal;
        e->worker = nullptr;
        e->initState = 0;
        ReleaseSRWLockExclusive(&e->lock);
    }
    return g_origRetVal;
}

// Fake LowLevelTasks::TTaskDelegate<bool(), 16> matching task_wait_guard.cpp layout.
struct FakeCondDelegate {
    void* data;
    const void* const* vtable;
};
using MoveFn = void(__fastcall*)(const void*, void*, void*, void*, uint32_t);
using CallFn = bool(__fastcall*)(const void*, void*);
using DestroyFn = void(__fastcall*)(const void*, void*);

std::atomic<int> g_fakeReserveStarted{0};
std::atomic<bool> g_fakeReserveAllowFinish{true};
std::thread g_fakeReserveThread;

bool FakeDoReserve(void*, void* rawCond)
{
    auto* src = static_cast<FakeCondDelegate*>(rawCond);
    FakeCondDelegate moved{};
    auto moveFn = reinterpret_cast<MoveFn>(src->vtable[0]);
    moveFn(src->vtable, &moved.vtable, &moved.data, &src->data, 8);
    g_fakeReserveStarted.fetch_add(1, std::memory_order_relaxed);
    if (g_fakeReserveThread.joinable()) g_fakeReserveThread.join();
    g_fakeReserveThread = std::thread([moved]() mutable {
        auto callFn = reinterpret_cast<CallFn>(moved.vtable[1]);
        auto destroyFn = reinterpret_cast<DestroyFn>(moved.vtable[3]);
        for (int i = 0; i < 2000; ++i) {
            if (callFn(moved.vtable, &moved.data)) break;
            Sleep(1);
        }
        destroyFn(moved.vtable, &moved.data);
    });
    return true;
}

}  // namespace

static void Run(const opf::GameModule& game)
{
    printf("== PsoWaitNoSpin ==\n");

    // 1. Pattern discovery on real OblivionRemastered-Win64-Shipping.exe
    uint32_t rva = 0;
    const char* why = nullptr;
    const bool found = opf::PsoWaitNoSpinTestDiscover(game, &rva, &why);
    Check(found && rva == 0x2527400u,
          "psowait: discovers FD3D12PipelineState::InternalGetPipelineState at exe+0x2527400 with verified SRW/QPC IATs");

    // 2. Fast paths: InitState == 0 (success) and InitState == 2 (failed) return without calling orig or waiting.
    g_origCalls.store(0);
    opf::PsoWaitNoSpinTestSetOrig(reinterpret_cast<void*>(&FakeOrigInternalGetPso), true);
    {
        FakePsoEntry okEntry{};
        okEntry.pso = reinterpret_cast<void*>(0xCAFEBABEull);
        okEntry.initState = 0;
        Check(opf::PsoWaitNoSpinTestCall(&okEntry) == okEntry.pso && g_origCalls.load() == 0,
              "psowait: InitState==0 returns PSO directly without calling orig");

        FakePsoEntry failEntry{};
        failEntry.pso = nullptr;
        failEntry.initState = 2;
        Check(opf::PsoWaitNoSpinTestCall(&failEntry) == nullptr && g_origCalls.load() == 0,
              "psowait: InitState==2 returns nullptr directly without calling orig");
    }

    // 3. Worker != nullptr delegates cleanly to stock orig (never holds Lock across orig call!).
    g_origCalls.store(0);
    opf::PsoWaitNoSpinTestSetOrig(reinterpret_cast<void*>(&FakeOrigInternalGetPso), true);
    {
        FakePsoEntry asyncEntry{};
        asyncEntry.worker = reinterpret_cast<void*>(0x9999ull);
        asyncEntry.initState = 1;
        void* r = opf::PsoWaitNoSpinTestCall(&asyncEntry);
        opf::PsoWaitNoSpinStats st{};
        opf::PsoWaitNoSpinTestGetStats(&st);
        Check(r == g_origRetVal && g_origCalls.load() == 1 && st.workerDelegates == 1 && st.offLockWaits == 0,
              "psowait: Worker!=nullptr delegates to stock orig with Lock released");
    }

    // 4. Multi-thread SRW lock convoy elimination: 4 concurrent waiters drop Lock immediately while InitState == 1.
    g_origCalls.store(0);
    opf::PsoWaitNoSpinTestSetOrig(reinterpret_cast<void*>(&FakeOrigInternalGetPso), true);
    {
        FakePsoEntry shared{};
        shared.pso = nullptr;
        shared.worker = nullptr;
        shared.initState = 1;

        std::atomic<int> started{0};
        void* results[4] = {};
        std::vector<std::thread> waiters;
        for (int i = 0; i < 4; ++i) {
            waiters.emplace_back([&, i] {
                started.fetch_add(1, std::memory_order_release);
                results[i] = opf::PsoWaitNoSpinTestCall(&shared);
            });
        }
        while (started.load(std::memory_order_acquire) < 4) Sleep(1);
        Sleep(10);  // Let all 4 waiters pass the 50 us spin phase into off-lock wait.

        // Crucial check: NONE of the 4 waiters may hold shared.lock while waiting!
        const bool lockFree = TryAcquireSRWLockExclusive(&shared.lock) != 0;
        if (lockFree) ReleaseSRWLockExclusive(&shared.lock);
        Check(lockFree, "psowait: per-PSO SRW lock is NOT held while 4 waiters are waiting (no convoy)");

        // Producer publishes PSO + InitState=0 WITHOUT taking shared.lock (exact UE5 producer semantics).
        void* expectedPso = reinterpret_cast<void*>(0xBEEF0042ull);
        shared.pso = expectedPso;
        std::atomic_thread_fence(std::memory_order_release);
        shared.initState = 0;

        for (auto& t : waiters) t.join();
        bool allOk = true;
        for (int i = 0; i < 4; ++i)
            if (results[i] != expectedPso) allOk = false;
        opf::PsoWaitNoSpinStats st{};
        opf::PsoWaitNoSpinTestGetStats(&st);
        Check(allOk && st.offLockWaits >= 4 && st.wordBlocks >= 4 && g_origCalls.load() == 0,
              "psowait: all 4 concurrent waiters woke cleanly and returned published PSO");
    }

    // 5. TaskGraph reserve-worker handoff via TaskWaitGuardReserveWhile: wakes cleanly with zero leaked contexts.
    {
        uint8_t fakeSched[16] = {};
        opf::TaskWaitGuardTestSet(reinterpret_cast<void*>(&FakeDoReserve), nullptr, fakeSched, 0xFF);
        opf::TaskWaitGuardTestSetForceWorker(true);
        g_fakeReserveStarted.store(0);
        opf::PsoWaitNoSpinTestSetOrig(reinterpret_cast<void*>(&FakeOrigInternalGetPso), true);

        FakePsoEntry e{};
        e.pso = nullptr;
        e.worker = nullptr;
        e.initState = 1;

        void* res = nullptr;
        std::thread waiter([&] { res = opf::PsoWaitNoSpinTestCall(&e); });
        for (int i = 0; i < 100 && g_fakeReserveStarted.load() == 0; ++i) Sleep(2);
        Check(g_fakeReserveStarted.load() == 1, "psowait: TaskGraph worker handed slot to reserve worker");

        void* pso2 = reinterpret_cast<void*>(0x77778888ull);
        e.pso = pso2;
        std::atomic_thread_fence(std::memory_order_release);
        e.initState = 0;

        waiter.join();
        if (g_fakeReserveThread.joinable()) g_fakeReserveThread.join();
        opf::TaskWaitGuardTestSetForceWorker(false);

        opf::PsoWaitNoSpinStats st{};
        opf::PsoWaitNoSpinTestGetStats(&st);
        Check(res == pso2 && st.reserveHandoffs == 1 && opf::TaskWaitGuardTestLiveWaits() == 0,
              "psowait: reserve-worker handoff woke cleanly with 0 leaked wait contexts");
    }

    // 6. Live toggle off delegates straight to orig.
    g_origCalls.store(0);
    opf::PsoWaitNoSpinTestSetOrig(reinterpret_cast<void*>(&FakeOrigInternalGetPso), false);
    {
        FakePsoEntry e{};
        e.initState = 0;
        Check(opf::PsoWaitNoSpinTestCall(&e) == g_origRetVal && g_origCalls.load() == 1,
              "psowait: live PsoWaitNoSpin=0 delegates directly to stock orig");
    }
}

}  // namespace pso_wait_fix
