// Self-test:
// 1. GcPrepAhead delayed-frame drain: when GcPassAfterBusy holds an overdue GC pass (f.delayed == true),
//    GcPrepAhead drains pending levels smoothly (up to 8/frame, >= 250 ms age, even while streaming/async),
//    while strictly respecting NPC-unit busy (bit 2), frame >= 10 ms limit, and !f.delayed due gate.
// 2. LumenCardsNarrow large changed-group list (>65536 removed groups): stays narrowed with zero ClearAll.
// 3. LumenRemoveFast parallel FastFusedLoopAImpl & parallel Consolidate bitmap sort: bit-for-bit parity vs sequential.
// 4. ClothDeferFrame anti-stacking before kForceFrames: refuses to stack onto NPC unit or heavy pair_ms frames,
//    builds cleanly on the next calm frame.
#pragma once

#include <cstdint>
#include <cstdio>

static void GcLumenClothRun(const GameModule&)
{
    printf("\nGcPrepAhead Delayed Drain, Lumen Parallel + LargeList, ClothDefer Anti-Stack, NavLink Cluster Unlink\n");

    // 1. GcPrepAhead delayed-frame drain + gates
    {
        using namespace gcprep_test;
        using gchold_test::g_nowUs;
        Setup(1, 2, 500);
        // Add 20 pending levels at t = 10 s
        g_nowUs = 10000000ull;
        for (int i = 0; i < 20; ++i) Push(i);
        g_prepared = 0;
        GcTimerFrame syncF{10.0f, 61.1f, false, false};
        GcPrepAheadFrame(syncF);  // records firstUs = 10s for all 20 levels

        // Advance 300 ms (>= 250 ms delayed floor, < 3000 ms normal floor)
        g_nowUs = 10300000ull;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_async = 1;
        GcPassAfterBusyNoteAdd(true);  // sets streaming busy bit (bit 0)

        // (a) Un-delayed overdue frame (f.delayed == false): due gate must refuse (0 prepared)
        GcTimerFrame dueF{65.0f, 61.1f, false, false};
        GcPrepAheadFrame(dueF);
        const bool dueRefused = (g_prepared == 0 && g_num == 20);

        // (b) Delayed overdue frame (f.delayed == true): drains 8 levels even while streaming + async active!
        GcTimerFrame holdF{65.0f, 61.1f, false, true};
        GcPrepAheadFrame(holdF);
        const bool holdDrained8 = (g_prepared == 8 && g_num == 12);

        // (c) Delayed frame with frame elapsed >= 10 ms: must refuse (0 more prepared)
        gchold_test::g_elapsedUs = 10500;
        GcPrepAheadFrame(holdF);
        const bool longRefused = (g_prepared == 8 && g_num == 12);

        // (d) Delayed frame with >= 1 ms NPC setup units (busy bit 2): must refuse!
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 2500;
        GcPrepAheadFrame(holdF);
        const bool npcBusyRefused = (g_prepared == 8 && g_num == 12);

        // (e) Delayed frame calm (elapsed 3 ms, unitUs 0): drains next 8 levels!
        gchold_test::g_unitUs = 0;
        GcPrepAheadFrame(holdF);
        const bool holdDrained16 = (g_prepared == 16 && g_num == 4);

        gchold_test::g_async = 0;
        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(dueRefused && holdDrained8 && longRefused && npcBusyRefused && holdDrained16,
              "gcprepahead: delayed hold drains 8/frame across streaming+async while refusing due, >=10ms, and NPC-busy frames");
    }

    // 2. LumenCardsNarrow large changed-group list (>65536 removed groups)
    Check(LumenCardsNarrowTestLargeListUnit(),
          "lumennarrow: 100,000-entry changed-group burst (99,999 removed + 1 live) stays narrowed with zero ClearAll");

    // 3. LumenRemoveFast parallel FastFusedLoopAImpl & parallel Consolidate bitmap sort parity
    Check(LumenRemoveFastTestParallelUnit(),
          "lumenfast: parallel FastFusedLoopA (40K mixed solo/shared/dup/hf/cards) + parallel bitmap sort (64K) match sequential");

    // 4. ClothDeferFrame anti-stacking before kForceFrames
    {
        static uint8_t deferProxy[0x40]{};
        static int deferBuilds = 0;
        deferBuilds = 0;
        auto fakeRec = +[](uint8_t* c) {
            ++deferBuilds;
            *reinterpret_cast<uint8_t**>(c + 0x940) = deferProxy;
        };
        auto fakeUnreg = +[](uint8_t*) {};
        auto fakeSusp = +[](uint8_t* c) -> bool { return *reinterpret_cast<uint8_t**>(c + 0x940) == nullptr; };
        ClothDeferTestSetFakes(reinterpret_cast<void*>(+fakeRec), reinterpret_cast<void*>(+fakeUnreg), reinterpret_cast<void*>(+fakeSusp));
        static uint8_t comp[0x950]{};
        comp[0x8C] = 1;
        *reinterpret_cast<uint8_t**>(comp + 0x940) = nullptr;
        SetClothBuildDefer(true, 3);
        ClothDeferTestSetDistant(1, 1000);
        ClothDeferTestCallRecreate(comp);
        // At age=16 (< kForceFrames=30), quiet for 16 frames:
        // (a) unitsRan=true with spentUs=3500 (old scale=3 would have stacked!): MUST wait!
        ClothDeferFrame(1016, false, 3500, 4000, true);
        const bool waitedOnUnit = (deferBuilds == 0 && ClothDeferTestPending() == 1);
        // (b) unitsRan=false but spentUs=5000 >= budgetUs (heavy pair_ms): MUST wait!
        ClothDeferFrame(1017, false, 5000, 4000, false);
        const bool waitedOnPair = (deferBuilds == 0 && ClothDeferTestPending() == 1);
        // (c) calm frame (unitsRan=false, spentUs=1000 < budgetUs): builds cleanly!
        ClothDeferFrame(1018, false, 1000, 4000, false);
        const bool builtOnCalm = (deferBuilds == 1 && ClothDeferTestPending() == 0);
        SetClothBuildDefer(false, 3);
        ClothDeferTestSetDistant(-1, 0);
        Check(waitedOnUnit && waitedOnPair && builtOnCalm,
              "clothdefer: refuses to stack onto NPC unit or heavy pair_ms frame before kForceFrames; builds on calm frame");
    }
}
