// self-test:
// 1. NavLinkFast v4:
// - Binary discovery of AttachTiles / DetachTiles / GetActiveTileCoords / ResizeGrow / GetDetourNav / getTileAt / Shrink
// - CoordsHashIndex O(1) AddUnique + RemoveSwap + external-mutation rebuild unit test
// - UnconnectHook v4 off-mesh connection + diagonal skip unit test (0 stock fallbacks, both landing & own off-mesh links unlinked)
// 2. GcPassAfterBusy (Adaptive IncrementalPurgeGarbage slicing + World Partition soft-GC deferral):
// - Binary discovery of ConditionalCollectGarbage->IncrementalPurgeGarbage call, WorldPartition soft ForceGarbageCollection(false) call, and GIsLowMemory
// - AdaptPurgeSlice unit test (full purge untouched, low-mem untouched, menu untouched, heavy skip x2 -> 0.5 ms anti-starvation floor, moderate 1.0 ms trim, calm +0.5 ms catch-up boost)
// 3. IoCellFlush (OblivionThread IOManager::FinishAllTasks Sleep(50->1) + targeted player-cell drain):
// - Binary discovery of player cell-entry flush site, FinishAllTasks, HasPendingTasksForCell, WakeIoThreads, ProcessFinishedTasks, Sleep(50) immediate, and g_lastPlayerCell
// - TargetedCellDrainImpl unit test (drains player cell tasks, sleeps 1 ms when pending > finished, exits leaving distant cells' tasks queued, restores priority slot [ioMgr+0x68] = 6)
#pragma once

#include <cstdint>
#include <cstdio>

static void NavLinkGcIoFlushRun(const GameModule& game)
{
    printf("\nNavLinkFast v4 (Coords O(1) + OffMesh Unlink), Adaptive GC Purge + SoftGC, IoCellFlush\n");

    // 1. NavLinkFast v4 discovery + unit tests
    {
        uint32_t rvas[7]{};
        const bool found = NavLinkFastTestCoordsDiscover(game, rvas);
        Check(found && rvas[0] == 0x41E9400 && rvas[1] == 0x41EB970 && rvas[2] == 0x41CED20 &&
                  rvas[3] == 0xDE6500 && rvas[4] == 0x41D4A40 && rvas[5] == 0x417C920 && rvas[6] == 0xFD9630,
              "navlink: AttachTiles/DetachTiles/GetActiveTileCoords/ResizeGrow/GetNav/getTileAt/Shrink discovered on 19115871");
        Check(NavLinkFastTestCoordsUnit(),
              "navlink: CoordsHashIndex O(1) AddUnique, RemoveSwap, and external-mutation rebuild");
        Check(NavLinkFastTestUnconnectOffMeshUnit(),
              "navlink: UnconnectHook v4 handles tile+target point off-mesh links on diagonal with 0 fallback");
    }

    // 2. GcPassAfterBusy (Adaptive IncrementalPurgeGarbage + WorldPartition soft GC)
    {
        uint32_t rvas[5]{};
        const bool found = GcPassAfterBusyTestPurgeDiscover(game, rvas);
        Check(found && rvas[0] == 0x37D8CE7 && rvas[1] == 0x102F310 && rvas[2] == 0x3874159 &&
                  rvas[3] == 0x37E3240 && rvas[4] == 0x927E7A4,
              "gc: ConditionalCollectGarbage->IncrementalPurgeGarbage + WorldPartition soft GC + GIsLowMemory discovered on 19115871");
        Check(GcPassAfterBusyTestPurgeSliceUnit(),
              "gc: AdaptPurgeSlice safety gates, heavy skip x2 + 0.5 ms anti-starvation floor, 1 ms trim, calm catch-up boost");
    }

    // 3. IoCellFlush (IOManager::FinishAllTasks Sleep(50->1) + targeted player-cell drain)
    {
        uint32_t rvas[7]{};
        const bool found = IoCellFlushTestDiscover(game, rvas);
        Check(found && rvas[0] == 0x660A8CE && rvas[1] == 0x67E1290 && rvas[2] == 0x67E8C40 &&
                  rvas[3] == 0x67E1990 && rvas[4] == 0x67E2190 && rvas[5] == 0x67E13EE && rvas[6] == 0x947FC70,
              "ioflush: cell-entry flush, FinishAllTasks, HasPending, Wake, ProcessFinished, Sleep(50) imm discovered on 19115871");
        Check(IoCellFlushTestUnit(),
              "ioflush: TargetedCellDrainImpl finishes player cell, sleeps 1 ms, keeps distant tasks, restores pri=6");
    }
}
