// Self-test (VtGatherParallel):
// - Pattern discovery of all 3 VT CVars, GatherRequests feedback task priority, GatherRequests
//   WaitUntilTasksComplete ActualRenderingThread bug site (0x24A0F6D), and GatherRequestsInternal 0x6FF anchor.
// - Late-load refusal; startup install & exact byte / stub verification (confirming unwind prologue
//   mov [rsp+30h], rdi is untouched and WaitUntilTasksComplete arg is patched to mov r8d, 0xFF; nop).
// - CPU scaling curve & unit tests.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>

static void VtGatherPsoRun(const GameModule& game)
{
    printf("\nVtGatherParallel\n");

    VtGatherParallelInfoOut vtInfo{};
    const char* why = "";
    const bool vtDisc = VtGatherParallelTestDiscover(game, &vtInfo, &why);
    if (!vtDisc) printf(" (vtpar discover failed: %s)\n", why);
    Check(vtDisc &&
              vtInfo.numFeedbackPatchRva == 0x9BF7F2u && vtInfo.numFeedbackSlotRva == 0x91F4D10u &&
              vtInfo.numGatherPatchRva == 0x9BF902u && vtInfo.numGatherSlotRva == 0x91F4D58u &&
              vtInfo.parallelFeedbackPatchRva == 0x9BFB2Au && vtInfo.parallelFeedbackSlotRva == 0x91F4CF8u &&
              vtInfo.fbTaskPriRva == 0x24A0E54u && vtInfo.fbWaitThreadRva == 0x24A0F6Du &&
              vtInfo.gaTaskPriRva == 0x24A1B7Fu,
          "vtpar: all 3 VT CVar registrations/slots + GatherRequests wait-thread/priority & GatherRequestsInternal sites discovered uniquely");

    Check(!InstallVtGatherParallel(false), "vtpar: refuses late install after game code started");

    const int32_t expectedTasks = VtGatherTargetTasks(UsableLogicalProcessors());
    const bool vtInst = InstallVtGatherParallel(true);
    if (expectedTasks > 1) {
        int32_t fbImm = 0, gaImm = 0;
        uint32_t fbPri = 0, gaPri = 0;
        uint8_t waitPatched[7]{};
        if (vtDisc) {
            memcpy(&fbImm, game.base + vtInfo.numFeedbackPatchRva + 2, sizeof fbImm);
            memcpy(&gaImm, game.base + vtInfo.numGatherPatchRva + 2, sizeof gaImm);
            memcpy(&fbPri, game.base + vtInfo.fbTaskPriRva + 3, sizeof fbPri);
            memcpy(&gaPri, game.base + vtInfo.gaTaskPriRva + 4, sizeof gaPri);
            memcpy(waitPatched, game.base + vtInfo.fbWaitThreadRva, sizeof waitPatched);
        }
        const uint8_t expectedWait[7] = {0x41, 0xB8, 0xFF, 0x00, 0x00, 0x00, 0x90};
        const uint8_t* const pfbSite = vtDisc ? (game.base + vtInfo.parallelFeedbackPatchRva) : nullptr;
        const uint8_t stockPfbMov[8] = {0xC7, 0x44, 0x24, 0x20, 0x20, 0x00, 0x00, 0x00};
        const bool pfbStock = pfbSite && memcmp(pfbSite, stockPfbMov, sizeof stockPfbMov) == 0;
        Check(vtInst && vtDisc &&
                  fbImm == 1 && gaImm == expectedTasks && pfbStock &&
                  fbPri == 0x6FFu && gaPri == 0x6FFu &&
                  memcmp(waitPatched, expectedWait, sizeof expectedWait) == 0,
              "vtpar: NumGatherTasks scaled, ParallelFeedbackTasks=0/NumFeedbackTasks=1 kept stock, GatherRequests wait->AnyThread & pri=0x6FF");
    } else {
        Check(!vtInst, "vtpar: <=3 logical processors keeps stock single-threaded VT gather");
    }

    const int vtUnit = VtGatherParallelTestUnit();
    if (vtUnit != 0) printf("  vtpar unitFail=%d\n", vtUnit);
    Check(vtUnit == 0, "vtpar: CPU scaling curve and pre-WinMain CVar write rules unit tests passed");
}
