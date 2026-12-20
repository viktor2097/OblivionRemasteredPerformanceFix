// self-test (VtLockedIoPriority):
// 1. Pattern discovery of all CVars, IoStore hooks, TaskGraph symbols, and 13 struct offsets on the mapped shipping PE
// 2. Patch verification (startup CVar updates + 6-byte LeaveCS call+nop + two 5-byte ScatterBlock Setup calls -> stubs)
// 3. Unit tests (RAM/CPU scaling, MaxScatterPriority inline/heap/cancelled/failed, stable in-place partition, HiPri/Normal/Prereq dispatch)
#pragma once

#include <cstdint>
#include <cstdio>

static void VtLockedIoRun(const GameModule& game)
{
    printf("\nVtLockedIoPriority\n");

    VtLockedIoInfoOut info{};
    const char* why = "";
    const bool discOk = VtLockedIoTestDiscover(game, &info, &why);
    if (!discOk) printf(" (vtio discover failed: %s)\n", why);
    Check(discOk &&
              info.vtHighPagePriRva == 0x8E7D974u && info.ioBufferMemoryRva == 0x8DCBF20u &&
              info.ioDecompWorkersRva == 0x8DCBF24u && info.leaveCsCallRva == 0x1C8EDB4u &&
              info.setupCall1Rva == 0x1C8F0A9u && info.setupCall2Rva == 0x1C8F0DBu &&
              info.setupFnRva == 0x1CA2170u && info.getTaskGraphRva == 0xDC1750u &&
              info.useHiPriThreadsRva == 0x8DA3104u &&
              info.csOff == 0x2B0u && info.headOff == 0x2A0u && info.tailOff == 0x2A8u &&
              info.scatterInlineOff == 0x58u && info.scatterHeapOff == 0x98u && info.scatterNumOff == 0xA0u &&
              info.scatterSizeOff == 0x18u &&
              info.blockCancelledOff == 0xE8u && info.blockFailedOff == 0xE9u && info.reqPriOff == 0x30u &&
              info.taskThreadOff == 0x48u && info.taskPrereqCountOff == 0x4Cu &&
              info.taskBlockOff == 0x58u && info.taskLockedOff == 0x60u,
          "vtio: all CVars, GetCompletedRequests hooks, Setup/GetTaskGraph RVAs, and 14 struct offsets (incl. Scatter.Size) discovered uniquely");

    const bool instOk = InstallVtLockedIoPriority(true);
    const int32_t highPriVal = discOk ? *reinterpret_cast<const int32_t*>(game.base + info.vtHighPagePriRva) : 0;
    const int32_t bufMBVal = discOk ? *reinterpret_cast<const int32_t*>(game.base + info.ioBufferMemoryRva) : 0;
    const int32_t decompVal = discOk ? *reinterpret_cast<const int32_t*>(game.base + info.ioDecompWorkersRva) : 0;
    const uint8_t* const leaveSite = discOk ? (game.base + info.leaveCsCallRva) : nullptr;
    const uint8_t* const s1Site = discOk ? (game.base + info.setupCall1Rva) : nullptr;
    const uint8_t* const s2Site = discOk ? (game.base + info.setupCall2Rva) : nullptr;
    const uint8_t* const leaveStub = (leaveSite && leaveSite[0] == 0xE8) ? RipTarget(leaveSite, 1, 5) : nullptr;
    const uint8_t* const s1Stub = (s1Site && s1Site[0] == 0xE8) ? RipTarget(s1Site, 1, 5) : nullptr;
    const uint8_t* const s2Stub = (s2Site && s2Site[0] == 0xE8) ? RipTarget(s2Site, 1, 5) : nullptr;
    const bool patchOk = discOk && highPriVal == 5 && bufMBVal >= 16 && decompVal >= 4 &&
                         leaveSite[0] == 0xE8 && leaveSite[5] == 0x90 &&
                         s1Site[0] == 0xE8 && s2Site[0] == 0xE8 &&
                         leaveStub != nullptr && leaveStub[0] == 0xFF && leaveStub[1] == 0x25 &&
                         s1Stub != nullptr && s1Stub == s2Stub && s1Stub[0] == 0xFF && s1Stub[1] == 0x25;
    Check(instOk && patchOk,
          "vtio: startup CVars raised (HighPagePri=5, BufferMB>=16, Decomp>=4) and all 3 call sites redirected to near stubs");

    const int unitFail = VtLockedIoTestUnit();
    if (unitFail != 0) printf("  vtio unitFail=%d\n", unitFail);
    Check(unitFail == 0,
          "vtio: scaling, MaxScatterPriority (inline/heap/poison-cancel Size==0/cancelled/failed), anti-starvation queue partition, and HiPri/Normal/Prereq dispatch unit tests passed");
}
