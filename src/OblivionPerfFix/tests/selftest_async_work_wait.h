// AsyncWorkNoBusyWait self-test:
// - Pattern discovery on mapped shipping PE (GrassTask flags bytes, SkeletalMeshMerge dispatch call, GThreadPool)
// - Unit tests for QueuedFuncWork IQueuedWork vtable slot order, InternalData refcount release,
// heap & inline TUniqueFunction move/invoke/destroy, Abandon cleanup, and null-GThreadPool fail-closed fallback
// - Install on mapped shipping PE verifying GrassTask flags bytes become 1 (DoNotRunInsideBusyWait)
#pragma once

#include <cstdint>
#include <cstdio>

static void AsyncWorkNoBusyWaitRun(const GameModule& game)
{
    printf("\nAsyncWorkNoBusyWait : discovery, IQueuedWork ABI & lifecycle unit tests, install\n");

    uint32_t rvas[5] = {};
    const char* why = "";
    const bool ok = AsyncWorkNoBusyWaitTestDiscover(game, rvas, &why);
    Check(ok && rvas[0] == 0x276A614u && rvas[1] == 0x276A673u && rvas[2] == 0x36DB6CEu &&
              rvas[3] == 0x0DBA770u && rvas[4] == 0x900E9B0u,
          "asyncwait: all 5 RVAs discovered uniquely on shipping exe (grass flags, skelMerge call, AsyncTask, GThreadPool)");

    const int unitFail = AsyncWorkNoBusyWaitTestUnit();
    Check(unitFail == 0, "asyncwait: IQueuedWork vtable slots, InternalData refcount, DoThreadedWork/Abandon, and null-pool fallback passed");

    uint32_t psoRvas[4] = {};
    const char* psoWhy = "";
    const bool psoOk = PsoTaskNoBusyWaitTestDiscover(game, psoRvas, &psoWhy);
    Check(psoOk && psoRvas[0] == 0x0DCFA2Du && psoRvas[1] == 0x0DCB710u &&
              psoRvas[2] == 0x72844B0u && psoRvas[3] == 0x7284498u,
          "asyncwait: PsoTaskNoBusyWait discovered QueueTask Launch call, FScheduler::Launch, and RT/GFX PSO vtables");

    const int psoUnitFail = PsoTaskNoBusyWaitTestUnit();
    Check(psoUnitFail == 0, "asyncwait: PsoTaskNoBusyWait clears bit 62 only on background RT/GFX PSO tasks and preserves foreground/other tasks");

    const bool instOk = InstallAsyncWorkNoBusyWait(true);
    const bool grassPatched = ok && game.base[rvas[0]] == 1 && game.base[rvas[1]] == 1;
    const bool psoPatched = psoOk && game.base[psoRvas[0]] == 0xE8 &&
                            *reinterpret_cast<const int32_t*>(game.base + psoRvas[0] + 1) !=
                                static_cast<int32_t>(static_cast<int64_t>(psoRvas[1]) - static_cast<int64_t>(psoRvas[0] + 5));
    Check(instOk && grassPatched && psoPatched,
          "asyncwait: InstallAsyncWorkNoBusyWait(true) succeeded and patched GrassTask flags + QueueTask PSO Launch call");
}
