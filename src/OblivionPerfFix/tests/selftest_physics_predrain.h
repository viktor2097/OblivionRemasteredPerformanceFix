// Self-test:
// 1. PhysicsPreSwapDrain discovery against mapped shipping PE (all RVAs & offsets verified with zero hardcoding)
// 2. Relocated 11-byte WaitOnAccelerationStructure detour + __security_cookie RIP-relocation exactness
// 3. End-to-end differential unit test (3-way AsyncInternal + AsyncExternal + PendingCache parity, dynamic-tree
//    skip updates PendingCache while skipping collections, multi-step non-blocking defer, WaitOnAccelerationStructure
//    join, block==1 join, pre-flight fail-closed on missing bucket)
#pragma once

#include <cstdint>
#include <cstdio>

static void PhysicsPreDrainRun(const GameModule& game)
{
    printf("\nPhysicsPreSwapDrain\n");

    PhysicsPreDrainInfoOut info{};
    const char* why = "";
    const bool discOk = PhysicsPreDrainTestDiscover(game, &info, &why);
    const uint32_t waitRva = info.waitFn ? static_cast<uint32_t>(info.waitFn - game.base) : 0;
    const uint32_t remRva = info.pendingCacheRemove ? static_cast<uint32_t>(info.pendingCacheRemove - game.base) : 0;
    const uint32_t growRva = info.pendingCacheIndexGrow ? static_cast<uint32_t>(info.pendingCacheIndexGrow - game.base) : 0;
    Check(discOk && waitRva == 0x194A0D0u && remRva == 0x18DF7D0u && growRva == 0xDE6500u &&
              info.pendingIndicesOff == 0x390u && info.cacheIndexOff == 0x3A0u && info.cacheMapOff == 0x3B0u &&
              info.asyncTaskOff == 0x400u && info.asyncLockedOff == 0x420u && info.builderReadyOff == 0x19u,
          "predrain: WaitOnAccelerationStructure (0x194A0D0), PendingCacheRemove (0x18DF7D0), CacheIndexGrow (0xDE6500), and all offsets discovered uniquely");

    const uint8_t* const origCookie = discOk ? RipTarget(info.waitFn + 4, 3, 7) : nullptr;
    const bool instOk = InstallPhysicsPreDrain(true);
    const uint8_t* const trampCookie = PhysicsPreDrainTestTrampolineCookie();
    const bool patchOk = discOk && info.waitFn[0] == 0xE9 && origCookie != nullptr && trampCookie == origCookie;
    Check(instOk && patchOk,
          "predrain: WaitOnAccelerationStructure detoured (11-byte entry) with exact relocated __security_cookie target");

    const int unitFail = PhysicsPreDrainTestUnit();
    if (unitFail != 0) printf("  predrain unitFail=%d\n", unitFail);
    Check(unitFail == 0,
          "predrain: 3-way AsyncInternal/AsyncExternal/PendingCache differential parity, multi-step defer, WaitHook/block==1 join, and fail-closed unit tests passed");
}
