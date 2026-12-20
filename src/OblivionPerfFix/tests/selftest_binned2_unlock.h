// Binned2Unlock self-test, included by selftest.cpp: verifies fail-closed pattern checks, load-stage gating,
// installation on shipping PE 19115871, and exact patched machine code + decoded RIP-relative targets for all
// three FMallocBinned2 mutex-held-across-OS-syscall sites (ReallocExternal, MallocExternalSmall, FreeBundles).
#pragma once

namespace binned2 {

static void Run(const GameModule& game)
{
    Check(Binned2UnlockTestFailClosed(), "binned2 unlock: pattern sizes and zero-buffer fail-closed checks");
    Check(Binned2UnlockTestSite2FailClosed(), "binned2 unlock: site 2 refuses when OOM repair fails or any pre/mid/pat/post byte mismatches");
    // Must refuse outside InDllMain (BeforeWinMain / Late).
    const LoadStage savedStage = CurrentLoadStage();
    SetLoadStage(LoadStage::BeforeWinMain);
    Check(!InstallBinned2Unlock(true), "binned2 unlock: refuses BeforeWinMain load stage (live GMalloc safety)");
    SetLoadStage(LoadStage::Late);
    Check(!InstallBinned2Unlock(false), "binned2 unlock: refuses Late load stage");
    SetLoadStage(savedStage);

    Check(InstallBinned2Unlock(true), "binned2 unlock: installed cleanly on mapped exe");
    Binned2UnlockInfoOut info{};
    if (!Installed(Binned2UnlockInfo(&info), "Binned2Unlock")) return;

    // AllocateImpl OOM repair + Site 1 (ReallocExternal) + Site 2 (MallocExternalSmall) + Site 3 (FreeBundles) ALL active.
    Check(info.oomJeSite == game.base + 0xDF1B6B && info.oomCaveSite == game.base + 0xDF1B75 && info.oomStub != nullptr &&
              info.reallocSite == game.base + 0xE0CBCA && info.mallocSmallSite == game.base + 0xE0C15B,
          "binned2 unlock: OOM repair (0xDF1B6B/0xDF1B75) + Site 1 (0xE0CBCA) + Site 2 (0xE0C15B) active");
    {
        static const uint8_t kS2Patched[9] = {0x48, 0x89, 0x5C, 0x24, 0x38, 0x0F, 0x1F, 0x40, 0x00};
        Check(memcmp(info.mallocSmallSite, kS2Patched, sizeof kS2Patched) == 0 &&
                  RipTarget(game.base + 0xE0C17F, 1, 5) == info.allocateImpl,
              "binned2 unlock site 2 machine code: MallocExternalSmall exe+0xE0C15B patched to mov [rsp+38h], rbx + 4B NOP");
    }
    Check(info.freeBundlesSite == game.base + 0xE0AB40 && info.freeImpl == game.base + 0xDF6DA0 &&
              info.osGranAddr == game.base + 0x900B92C,
          "binned2 unlock site 3: FreeBundles exe+0xE0AB40, FreeImpl exe+0xDF6DA0, OsAllocGran exe+0x900B92C");

    // Verify exact patched machine code + RIP-relative targets for Site 1 (30 bytes at 0xE0CBCA).
    {
        const uint8_t* const s1 = info.reallocSite;
        static const uint8_t kS1Head[9] = {0x48, 0x8D, 0x8E, 0x88, 0x0C, 0x00, 0x00, 0xFF, 0x15};
        static const uint8_t kS1Mid[10] = {0x44, 0x8B, 0xC5, 0x48, 0x8B, 0xD3, 0x48, 0x8B, 0xCE, 0xE8};
        static const uint8_t kS1Tail[3] = {0x48, 0x8B, 0xE8};
        const bool s1Ok = memcmp(s1, kS1Head, sizeof kS1Head) == 0 &&
                          RipTarget(s1 + 7, 2, 6) == static_cast<const uint8_t*>(info.leaveCsSlot) &&
                          memcmp(s1 + 13, kS1Mid, sizeof kS1Mid) == 0 &&
                          RipTarget(s1 + 22, 1, 5) == info.reallocLargeTarget &&
                          memcmp(s1 + 27, kS1Tail, sizeof kS1Tail) == 0;
        Check(s1Ok, "binned2 unlock site 1 machine code: LeaveCriticalSection before MallocExternalLarge at exe+0xE0CBCA");
    }

    // Verify exact patched machine code + RIP-relative target for Site 3 (45 bytes at 0xE0AB40).
    {
        const uint8_t* const s = info.freeBundlesSite;
        static const uint8_t kHead[13] = {0x48, 0x89, 0x01, 0x49, 0x8D, 0x8D, 0x78, 0x04, 0x00, 0x00, 0x44, 0x8B, 0x05};
        static const uint8_t kTail[28] = {
            0x4C, 0x8D, 0x89, 0x08, 0x08, 0x00, 0x00,  // lea r9, [rcx+808h]
            0x48, 0x8D, 0x81, 0x00, 0x08, 0x00, 0x00,  // lea rax, [rcx+800h]
            0x48, 0x89, 0x44, 0x24, 0x38,              // mov [rsp+38h], rax
            0x48, 0x83, 0xC0, 0x10,                    // add rax, 10h (r13+0xC88 = &Mutex)
            0x48, 0x89, 0x44, 0x24, 0x40,              // mov [rsp+40h], rax
        };
        const bool bytesOk = memcmp(s, kHead, sizeof kHead) == 0 && memcmp(s + 17, kTail, sizeof kTail) == 0;
        const bool granOk = RipTarget(s + 10, 3, 7) == info.osGranAddr;
        Check(bytesOk && granOk,
              "binned2 unlock site 3 machine code: computes r13+0xC88 (&Mutex) into [rsp+40h] with exact OsAllocGran disp32");
    }

    // Re-calling InstallBinned2Unlock is idempotent.
    Check(InstallBinned2Unlock(true), "binned2 unlock: idempotent second call returns true");
}

}  // namespace binned2
