// self-tests, included by tests/selftest.cpp after selftest_w65_sched.h:
// 1. Stale deferred hold cleared on async-loading early return (Decide line 324)
// 2. Null clock and false-returning clock both fail closed (0 levels prepared, kFrameUnknown) even during deferred drain
// 3. Frame clock queried EXACTLY ONCE per GcPrepAheadFrame invocation (ordinary, deferred drain, and unknown-clock)
// 4. Single wall-clock 15,000 us deadline (entryElapsedUs=14900 + 250 us op1 -> op2 NOT admitted; 15000 -> kLong at entry)
// 5. Pre-op overhead (tryLock / Get) counts against BOTH 15,000 us frame boundary and min(configuredBudgetUs, 1000 us)
// 6. Coherent single-atomic (deferredNow, remMs) snapshot transitions + concurrent reader/writer stress
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace opf {
bool GcPassReadDeferredSnapshot(uint32_t* outRemMs);  // memory/gc_pass_after_busy.cpp 
}  // namespace opf

namespace gc_defer_coherence_test {

inline void SpinUs(int us)
{
    if (us <= 0) return;
    LARGE_INTEGER f, t0, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t0);
    const int64_t target = (static_cast<int64_t>(us) * f.QuadPart + 999999ll) / 1000000ll;
    do {
        QueryPerformanceCounter(&t);
    } while (t.QuadPart - t0.QuadPart < target);
}

inline int g_frameCalls = 0;
inline bool g_frameKnownOverride = true;
inline uint64_t g_frameElapsedOverride = 3000;
inline uint64_t g_frameUnitOverride = 0;

inline bool CountingFrame(uint64_t* elapsedUs, uint64_t* unitUs)
{
    ++g_frameCalls;
    if (!g_frameKnownOverride) return false;
    if (elapsedUs) *elapsedUs = g_frameElapsedOverride;
    if (unitUs) *unitUs = g_frameUnitOverride;
    return true;
}

inline int g_lockSpinUs = 0;
inline int g_getSpinUs = 0;

inline void* SpinningGet(const void* weak)
{
    if (g_getSpinUs > 0) SpinUs(g_getSpinUs);
    return gcprep_test::FakeGet(weak);
}

inline bool SpinningTryLock()
{
    if (g_lockSpinUs > 0) SpinUs(g_lockSpinUs);
    return gcprep_test::FakeTryLock();
}

inline void SetupCustomPrep(int key, int maxPerFrame, int budgetUs,
                            bool (*frameFn)(uint64_t*, uint64_t*),
                            void* (*getFn)(const void*),
                            bool (*tryLockFn)())
{
    gcprep_test::Setup(key, maxPerFrame, budgetUs);
    GcPrepAheadFakes k{};
    k.num = &gcprep_test::g_num;
    k.data = &gcprep_test::g_data;
    k.prepared = &gcprep_test::g_prepared;
    k.get = getFn ? getFn : &gcprep_test::FakeGet;
    k.prep = &gcprep_test::FakePrep;
    k.softCount = &gcprep_test::g_soft;
    k.lowMemory = &gcprep_test::g_lowMem;
    k.engine = &gcprep_test::g_engPtr;
    k.worldList = 0xF80;
    k.worldNum = 0xF88;
    k.ctxWorld = 0x2C0;
    k.inTickOff = 0x13B;
    k.inTickMask = 4;
    k.now = &gchold_test::GhNow;
    k.frame = frameFn;
    k.menu = &gchold_test::GhMenu;
    k.tryLock = tryLockFn ? tryLockFn : &gcprep_test::FakeTryLock;
    k.unlock = &gcprep_test::FakeUnlock;
    GcPrepAheadTestSetup(k);
    SetGcPrepAhead(key, 3000, maxPerFrame, budgetUs, 1000);
}

}  // namespace gc_defer_coherence_test

inline void RunGcDeferCoherenceTests()
{
    using namespace gcprep_test;
    using namespace gc_defer_coherence_test;
    using gchold_test::g_nowUs;

    printf("\nBlocker GC Defer State Coherence + Fail-Closed Clock + Single Wall-Clock Deadline\n");

    // -------------------------------------------------------------------------
    // 1. Stale hold cleared on async-loading early return (Decide line 324)
    // -------------------------------------------------------------------------
    {
        Setup(1, 2, 500);
        gchold_test::GhReset(500);
        g_nowUs = 10000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        gchold_test::g_async = false;
        Frame();  // primes continuity (TSL = 59.986f < 60.0f)

        for (int i = 0; i < 16; ++i) Push(i);
        gchold_test::g_elapsedUs = 14000;  // busy (kTime)
        g_nowUs += 100000ull;

        // Frame 1: busy & due -> GcPassAfterBusy defers -> GcPassIsDeferredNow == true, drains 8 levels.
        const char f1 = Frame();
        uint32_t snapRem1 = 0;
        const bool snap1 = GcPassReadDeferredSnapshot(&snapRem1);
        const bool frame1Ok = (f1 != 'P' && snap1 && snapRem1 == 500 &&
                               GcPassIsDeferredNow() && GcPassDeferRemainingMs() == 500 &&
                               g_prepared == 8 && g_num == 8);

        // Frame 2: async loading active -> Decide hits async early return -> MUST clear deferred state!
        // GcPrepAhead MUST see GcPassIsDeferredNow == false, f.delayed == false, and prepare 0 additional levels.
        gchold_test::g_async = true;
        g_nowUs += 16000ull;
        const char f2 = Frame();
        uint32_t snapRem2 = 999;
        const bool snap2 = GcPassReadDeferredSnapshot(&snapRem2);
        uint64_t c2[32]{};
        GcPrepAheadTestCounts(c2);
        const bool frame2Ok = (f2 != 'P' && !snap2 && snapRem2 == 0 &&
                               !GcPassIsDeferredNow() && GcPassDeferRemainingMs() == 0 &&
                               g_prepared == 8 && g_num == 8 && c2[14 + 0] == 1);

        // Frame 3: async finishes, frame calm & num=8 (< 12 backlog) -> pass runs cleanly ('P').
        gchold_test::g_async = false;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        g_nowUs += 16000ull;
        const char f3 = Frame();
        uint32_t snapRem3 = 999;
        const bool snap3 = GcPassReadDeferredSnapshot(&snapRem3);
        const bool frame3Ok = (f3 == 'P' && !snap3 && snapRem3 == 0 && !GcPassIsDeferredNow() && g_num == 0 && g_order.size() == 16);

        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(frame1Ok && frame2Ok && frame3Ok,
              "async early return: stale GcPassIsDeferredNow cleared to (false, 0), 0 levels prepared on async frame, pass runs cleanly when calm");
    }

    // -------------------------------------------------------------------------
    // 2. Null clock AND false-returning clock both fail closed even during deferred drain
    // -------------------------------------------------------------------------
    {
        // 2a: false-returning frame clock while GcPassIsDeferredNow == true
        Setup(1, 2, 500);
        gchold_test::GhReset(500);
        g_nowUs = 20000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        gchold_test::g_frameKnown = true;
        Frame();

        // Prime an active hold with GcPassAfterBusy (busy via cell remove so hold succeeds even if clock becomes unknown)
        GcPassAfterBusyNoteStream(1);
        g_nowUs += 16000ull;
        Frame();  // active hold (num == 0 so nothing prepared yet)
        const bool holdActiveA = GcPassIsDeferredNow();

        for (int i = 0; i < 8; ++i) Push(i);
        gchold_test::g_frameKnown = false;  // clock returns false!
        GcTimerFrame df{60.5f, 60.0f, false, true};
        GcPrepAheadFrame(df);
        uint64_t cFalse[32]{};
        GcPrepAheadTestCounts(cFalse);
        const bool falseClockFailClosed = (holdActiveA && g_prepared == 0 && g_num == 8 && cFalse[14 + 6] == 1);
        gchold_test::g_frameKnown = true;

        // 2b: null frame clock pointer (g_env.frame == nullptr) while GcPassIsDeferredNow == true
        SetupCustomPrep(1, 2, 500, nullptr, nullptr, nullptr);
        gchold_test::GhReset(500);
        g_nowUs = 25000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        Frame();
        GcPassAfterBusyNoteStream(1);
        g_nowUs += 16000ull;
        Frame();
        const bool holdActiveB = GcPassIsDeferredNow();
        for (int i = 0; i < 8; ++i) Push(i);
        GcPrepAheadFrame(df);
        uint64_t cNull[32]{};
        GcPrepAheadTestCounts(cNull);
        const bool nullClockDeferredFailClosed = (holdActiveB && g_prepared == 0 && g_num == 8 && cNull[14 + 6] == 1);

        // 2c: null frame clock pointer on ordinary (non-deferred) window also fails closed
        SetupCustomPrep(1, 2, 500, nullptr, nullptr, nullptr);
        gchold_test::GhReset(0);
        g_nowUs = 30000000ull;
        for (int i = 0; i < 4; ++i) Push(i);
        GcTimerFrame syncOrd{10.0f, 60.0f, false, false};
        GcPrepAheadFrame(syncOrd);
        g_nowUs += 4000000ull;
        GcTimerFrame winOrd{59.5f, 60.0f, false, false};
        GcPrepAheadFrame(winOrd);
        uint64_t cNullOrd[32]{};
        GcPrepAheadTestCounts(cNullOrd);
        const bool nullClockOrdFailClosed = (!GcPassIsDeferredNow() && g_prepared == 0 && g_num == 4 && cNullOrd[14 + 6] == 1);

        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(falseClockFailClosed && nullClockDeferredFailClosed && nullClockOrdFailClosed,
              "fail-closed clock: null clock and false-returning clock both refuse (kFrameUnknown, 0 prepared) on deferred drain and ordinary prep");
    }

    // -------------------------------------------------------------------------
    // 3. Frame clock queried EXACTLY ONCE per GcPrepAheadFrame invocation
    // -------------------------------------------------------------------------
    {
        SetupCustomPrep(1, 2, 500, &CountingFrame, nullptr, nullptr);
        gchold_test::GhReset(500);
        g_nowUs = 35000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        g_frameKnownOverride = true;
        g_frameElapsedOverride = 3000;
        g_frameUnitOverride = 0;

        // 3a: Ordinary prep frame (full gate path including kBusy check -> prepares 2 levels)
        for (int i = 0; i < 8; ++i) Push(i);
        GcTimerFrame syncF{10.0f, 60.0f, false, false};
        g_frameCalls = 0;
        GcPrepAheadFrame(syncF);
        const int callsSync = g_frameCalls;

        g_nowUs += 4000000ull;
        GcTimerFrame ordF{59.5f, 60.0f, false, false};
        g_frameCalls = 0;
        GcPrepAheadFrame(ordF);
        const int callsOrd = g_frameCalls;
        const bool ordPrepared = (g_prepared == 2);

        // 3b: Deferred drain frame (prepares remaining levels; push fresh levels after priming continuity)
        g_num = 0;
        gchold_test::GhTsl() = 59.97f;
        Frame();  // prime continuity with empty list so nothing prepares on the priming frame
        for (int i = 10; i < 16; ++i) Push(i);
        const int32_t prepBeforeDef = g_prepared;
        gchold_test::g_elapsedUs = 14000;
        g_nowUs += 16000ull;
        g_frameCalls = 0;
        const char fd = Frame();  // triggers Decide -> active hold -> GcPrepAheadFrame(f)
        const int callsDef = g_frameCalls;
        const bool defPrepared = (fd != 'P' && GcPassIsDeferredNow() && g_prepared == prepBeforeDef + 6);

        // 3c: Unknown-clock frame (returns false -> kFrameUnknown)
        Push(20);
        g_frameKnownOverride = false;
        GcTimerFrame unkF{60.5f, 60.0f, false, true};
        g_frameCalls = 0;
        GcPrepAheadFrame(unkF);
        const int callsUnk = g_frameCalls;

        g_frameKnownOverride = true;
        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(callsSync == 1 && callsOrd == 1 && ordPrepared && callsDef == 1 && defPrepared && callsUnk == 1,
              "single frame-clock query: g_env.frame queried exactly once per GcPrepAheadFrame (sync, ordinary, deferred drain, unknown)");
    }

    // -------------------------------------------------------------------------
    // 4. Single wall-clock 15,000 us deadline (no 16,000 us overshoot)
    // -------------------------------------------------------------------------
    {
        Setup(1, 8, 1000);
        gchold_test::GhReset(500);
        g_nowUs = 40000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        Frame();  // prime continuity

        for (int i = 0; i < 6; ++i) Push(i);
        // 4a: entryElapsedUs = 14900, budgetUs = 1000, op 1 takes 250 us -> frameElapsed = 15150 >= 15000 -> op 2 NOT admitted!
        gchold_test::g_elapsedUs = 14900;
        g_spinUs = 250;
        g_nowUs += 16000ull;
        const char f4a = Frame();
        g_spinUs = 0;
        uint64_t c4a[32]{};
        GcPrepAheadTestCounts(c4a);
        const bool stopAt15msOk = (f4a != 'P' && GcPassIsDeferredNow() && g_prepared == 1 && g_num == 5 && c4a[7] == 1);

        // 4b: entryElapsedUs = 15000 -> rejected at entry (kLong, 0 additional levels prepared)
        gchold_test::g_elapsedUs = 15000;
        g_nowUs += 16000ull;
        const char f4b = Frame();
        uint64_t c4b[32]{};
        GcPrepAheadTestCounts(c4b);
        const bool entry15msRejected = (f4b != 'P' && GcPassIsDeferredNow() && g_prepared == 1 && g_num == 5 && c4b[14 + 7] == 1);

        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(stopAt15msOk && entry15msRejected,
              "15,000 us wall-clock deadline: 14,900 us + 250 us op1 stops before op2 (c[7]==1); 15,000 us rejects at entry (kLong)");
    }

    // -------------------------------------------------------------------------
    // 5. Pre-op overhead (tryLock / Get) counts against BOTH 15,000 us AND min(configuredBudgetUs, 1000 us)
    // -------------------------------------------------------------------------
    {
        auto runPreOpCase = [](int budgetUs, uint64_t entryElapsedUs, int lockSpinUs, int getSpinUs) -> bool {
            g_lockSpinUs = 0;
            g_getSpinUs = 0;
            SetupCustomPrep(1, 8, budgetUs, &gchold_test::GhFrame, &SpinningGet, &SpinningTryLock);
            gchold_test::GhReset(500);
            g_nowUs = 50000000ull;
            gchold_test::g_interval = 60.0f;
            gchold_test::GhTsl() = 59.97f;
            gchold_test::g_elapsedUs = 3000;
            gchold_test::g_unitUs = 0;
            Frame();  // prime continuity
            // Trigger hold via cell removal so hold activates regardless of entryElapsedUs
            GcPassAfterBusyNoteStream(1);
            for (int i = 0; i < 6; ++i) Push(i);
            gchold_test::g_elapsedUs = entryElapsedUs;
            g_lockSpinUs = lockSpinUs;
            g_getSpinUs = getSpinUs;
            g_nowUs += 16000ull;
            const char r = Frame();
            g_lockSpinUs = 0;
            g_getSpinUs = 0;
            uint64_t c[32]{};
            GcPrepAheadTestCounts(c);
            const bool ok = (r != 'P' && GcPassIsDeferredNow() && g_prepared == 0 && g_num == 6 &&
                             g_lockDepth == 0 && c[7] == 1);
            GcPrepAheadTestTeardown();
            gchold_test::GhReset(0);
            GcPassAfterBusyTestTeardown();
            return ok;
        };

        // 5a: tryLock overhead pushes elapsed (14850 + 250 = 15100 >= 15000) past frame limit -> 0 prepared, lock unlocked!
        const bool overheadFrameLimitOk = runPreOpCase(1000, 14850, 250, 0);
        // 5b: tryLock overhead exceeds configuredBudgetUs = 250 (< 1000) -> 0 prepared, lock unlocked!
        const bool overheadConfigBudgetOk = runPreOpCase(250, 5000, 320, 0);
        // 5c: tryLock overhead exceeds 1000 us deferred cap when configuredBudgetUs = 2000 -> 0 prepared, lock unlocked!
        const bool overheadCap1000Ok = runPreOpCase(2000, 5000, 1150, 0);
        // 5d: weak-pointer Get overhead exceeds configuredBudgetUs = 250 -> 0 prepared, lock unlocked!
        const bool overheadGetOk = runPreOpCase(250, 5000, 0, 320);

        Check(overheadFrameLimitOk && overheadConfigBudgetOk && overheadCap1000Ok && overheadGetOk,
              "pre-op overhead accounting: tryLock/Get wall time counts against 15,000 us, configured budget (250 us), and 1,000 us cap; lock cleanly released");
    }

    // -------------------------------------------------------------------------
    // 6. Coherent single-atomic (deferredNow, remMs) snapshot transitions + concurrent reader stress
    // -------------------------------------------------------------------------
    {
        Setup(1, 2, 500);
        gchold_test::GhReset(500);
        g_nowUs = 60000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        gchold_test::g_async = false;
        Frame();

        uint32_t rem0 = 777;
        const bool initSnapOk = (!GcPassReadDeferredSnapshot(&rem0) && rem0 == 0);

        std::atomic<bool> readerReady{false}, stop{false};
        std::atomic<uint64_t> torn{0}, sawActive{0}, sawInactive{0};
        std::thread reader([&] {
            readerReady.store(true, std::memory_order_release);
            while (!stop.load(std::memory_order_acquire)) {
                uint32_t rem = 0xDEADBEEFu;
                const bool active = GcPassReadDeferredSnapshot(&rem);
                if (!active) {
                    if (rem != 0) torn.fetch_add(1, std::memory_order_relaxed);
                    sawInactive.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (rem > 500u) torn.fetch_add(1, std::memory_order_relaxed);
                    sawActive.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        while (!readerReady.load(std::memory_order_acquire)) SwitchToThread();

        for (int iter = 0; iter < 4000; ++iter) {
            gchold_test::g_elapsedUs = 14000;  // busy
            gchold_test::g_async = false;
            g_nowUs += 1000ull;
            Frame();  // active hold (or bound release on long cycle)

            gchold_test::g_async = true;
            g_nowUs += 1000ull;
            Frame();  // async early return -> clears to (false, 0)

            if ((iter % 12) == 11) {
                // Reset cycle cleanly so we continuously exercise fresh 500 ms holds
                gchold_test::g_async = false;
                gchold_test::g_elapsedUs = 3000;
                g_nowUs += 1000ull;
                Frame();  // calm pass -> clears hold
                gchold_test::GhTsl() = 59.97f;
                g_nowUs += 1000ull;
                Frame();  // prime continuity again
            }
        }
        stop.store(true, std::memory_order_release);
        reader.join();

        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(initSnapOk && torn.load() == 0 && sawActive.load() > 0 && sawInactive.load() > 0,
              "single-atomic defer snapshot: coherent (deferredNow, remMs) across 4,000 transitions with 0 torn reads");
    }
}
