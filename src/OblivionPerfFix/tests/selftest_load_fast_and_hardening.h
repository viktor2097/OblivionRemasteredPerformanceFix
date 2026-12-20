// Ship-Readiness Hardening Self-Tests:
// - rollback Real WaterInfo Detour / InstallNearDetour surviving redirect with durable global callback
// - rollback SealExecMemoryOrFree (RX + FlushInstructionCache fail-closed), RigImportTemplate x64 RtlVirtualUnwind
// + unroot, LumenCardsNarrow & LumenScanCull fail-closed unwind & multi-site rollback
// - rollback CommitSingleSiteAtomic lost-CAS (never overwrites winner), post-CAS foreign writer (never overwrites
// winner, retains stub/originals), owned live atomic rollback preserving unrelated bytes, straddling live refusal
// - Stage-B weak-identity Stage B weak-pair re-resolution across callbacks + newly-busy requeue + accounting invariant
// - LoadFast & CRITICAL_SECTION exception-safe unlock, 37-byte evict check, stack-invariant trampolines,
// transaction rollback, and SRW/SEH-guarded PSO loading burst + MinPrecompileTasksInFlight restoration
// - Accounting: SafeDeregisterAndFree freeFailures tracking
#pragma once

#include "rollback_safe.h"

#include <cstdint>
#include <cstring>
#include <span>

namespace load_fast_hardening_test {

struct AtomicMock {
    bool protectMemResult = true;
    int protectFailOnCall = 0;
    bool flushCacheResult = true;
    int flushFailOnCall = 0;
    bool codeSiteProtectResult = true;
    bool freeCodeResult = true;
    bool simulateLostCas = false;
    LONG64 winnerWord = 0;
    bool overwriteAfterCas = false;
    LONG64 postCasWinnerWord = 0;

    int protectCalls = 0;
    int flushCalls = 0;
    int writeCodeCalls = 0;
    int freeCalls = 0;
    int casCalls = 0;
    int tornCalls = 0;

    void Reset() { *this = AtomicMock{}; }
};

static AtomicMock g_m;

static BOOL MockProtectMem(void*, size_t, DWORD, DWORD* oldProt)
{
    const int n = ++g_m.protectCalls;
    if (oldProt) *oldProt = PAGE_EXECUTE_READ;
    if (g_m.protectFailOnCall > 0 && n == g_m.protectFailOnCall) return FALSE;
    return g_m.protectMemResult ? TRUE : FALSE;
}

static BOOL MockFlushCache(HANDLE, const void*, size_t)
{
    const int n = ++g_m.flushCalls;
    if (g_m.flushFailOnCall > 0 && n == g_m.flushFailOnCall) return FALSE;
    return g_m.flushCacheResult ? TRUE : FALSE;
}

static BOOL MockCodeSiteProtect(void*, size_t, DWORD* oldProt)
{
    if (oldProt) *oldProt = PAGE_EXECUTE_READ;
    return g_m.codeSiteProtectResult ? TRUE : FALSE;
}

static bool MockWriteCodeForbidden(void*, std::span<const uint8_t>)
{
    ++g_m.writeCodeCalls;
    return false;
}

static BOOL MockFreeCode(void*)
{
    ++g_m.freeCalls;
    return g_m.freeCodeResult ? TRUE : FALSE;
}

static LONG64 MockCas64(volatile LONG64* dst, LONG64 exchange, LONG64 comparand)
{
    ++g_m.casCalls;
    if (g_m.simulateLostCas && g_m.casCalls == 1) {
        // Another writer won right before our CAS: store winnerWord and return it so CAS loses.
        *dst = g_m.winnerWord;
        return g_m.winnerWord;
    }
    const LONG64 cur = *dst;
    if (cur == comparand) *dst = exchange;
    return cur;
}

static void MockPostCasOverwrite(void*, volatile LONG64* q)
{
    if (g_m.overwriteAfterCas && q) {
        *q = g_m.postCasWinnerWord;
    }
}

static void MockOnTorn(const char*, const void*, size_t, void*)
{
    ++g_m.tornCalls;
}

static opf::rollback::RollbackOps MakeMockOps()
{
    opf::rollback::RollbackOps ops{};
    ops.writeCode = &MockWriteCodeForbidden;
    ops.writeCodeAtomic = &MockWriteCodeForbidden;
    ops.protectMem = &MockProtectMem;
    ops.flushCache = &MockFlushCache;
    ops.codeSiteProtect = &MockCodeSiteProtect;
    ops.freeCode = &MockFreeCode;
    ops.cas64 = &MockCas64;
    ops.postCasHook = &MockPostCasOverwrite;
    ops.onTornInstruction = &MockOnTorn;
    return ops;
}

}  // namespace load_fast_hardening_test

static void RunLoadFastAndHardeningTests(const opf::GameModule& game)
{
    using namespace opf;
    using namespace load_fast_hardening_test;

    // 1. rollback WaterInfo real caller + helper surviving jump & RX/flush fail-closed
    {
        const char* const err = WaterInfoTestRollback();
        if (err) printf(" WaterInfoTestRollback detail: %s\n", err);
        Check(err == nullptr, "water: surviving detour keeps durable global callback callable + RX/flush fail-closed");
    }

    // 2. rollback + x64 Unwind + unroot: RigImportTemplate
    {
        const char* const err = RigTmplTestRollbackAndUnwind();
        if (err) printf(" RigTmplTestRollbackAndUnwind detail: %s\n", err);
        Check(err == nullptr, "rigtmpl: RX/flush/unwind fail-closed, RtlVirtualUnwind across every moved prologue instruction, unroot");
    }

    // 3. rollback LumenCardsNarrow & LumenScanCull fail-closed RX/unwind + checked multi-site transactions
    {
        const char* const errN = LumenNarrowTestRollback(game);
        if (errN) printf(" LumenNarrowTestRollback detail: %s\n", errN);
        Check(errN == nullptr, "lumennarrow: RX/unwind fail-closed + 2-site checked rollback");

        const char* const errS = LumenScanCullTestRollback();
        if (errS) printf(" LumenScanCullTestRollback detail: %s\n", errS);
        Check(errS == nullptr, "lumenscan: RX/unwind fail-closed + multi-site checked rollback");
    }

    // 4. rollback helper: SealExecMemoryOrFree rejects failed VirtualProtect AND failed FlushInstructionCache
    {
        g_m.Reset();
        g_m.protectMemResult = false;
        void* const fakeBase = reinterpret_cast<void*>(uintptr_t{0x12340000});
        const bool ok1 = rollback::SealExecMemoryOrFree(fakeBase, 64, "sealtest", MakeMockOps());
        Check(!ok1 && g_m.freeCalls == 1 && g_m.flushCalls == 0,
              "SealExecMemoryOrFree: VirtualProtect failure frees memory without flushing or publishing");

        g_m.Reset();
        g_m.flushCacheResult = false;
        const bool ok2 = rollback::SealExecMemoryOrFree(fakeBase, 64, "sealtest", MakeMockOps());
        Check(!ok2 && g_m.freeCalls == 1 && g_m.flushCalls == 1,
              "SealExecMemoryOrFree: FlushInstructionCache failure frees memory before publishing");
    }

    // 5. CommitSingleSiteAtomic — lost CAS MUST NEVER touch winning writer's bytes
    {
        alignas(16) uint8_t buf[16] = {0x90, 0x90, 0xE8, 0x38, 0x00, 0x00, 0x00, 0x48, 0x89, 0x5C, 0x24, 0x08, 0x90, 0x90, 0x90, 0x90};
        // Call is at buf + 2..buf + 6 (bytes 2..6 inside aligned qword buf[0..7]).
        const uint8_t orig[5] = {0xE8, 0x38, 0x00, 0x00, 0x00};
        const uint8_t insn[5] = {0xE8, 0x38, 0x00, 0x12, 0x34};  // only high 2 displacement bytes change (like ImageResize/Cloth)
        uint8_t winner[8];
        memcpy(winner, buf, 8);
        winner[3] = 0x77; winner[4] = 0x88; winner[5] = 0x99; winner[6] = 0xAA;  // another mod redirected the same call!

        g_m.Reset();
        g_m.simulateLostCas = true;
        memcpy(&g_m.winnerWord, winner, 8);
        void* const fakeStub = reinterpret_cast<void*>(uintptr_t{0x22340000});
        const rollback::RollbackOutcome out = rollback::CommitSingleSiteAtomic(
            buf + 2, orig, insn, 5, /*beforeGameCode=*/false, fakeStub, {}, "atomic_lost", MakeMockOps());
        Check(!out.applied && out.lostCas && out.foreignChanged && out.canClearOriginals && out.codeFreed &&
                  g_m.writeCodeCalls == 0 && g_m.freeCalls == 1 && memcmp(buf, winner, 8) == 0,
              "lost live CAS leaves winning writer's bytes untouched, never calls WriteCode, frees unpublished stub");
    }

    // 6. CommitSingleSiteAtomic — another writer overwrites AFTER our CAS before readback -> hands off & retain stub!
    {
        alignas(16) uint8_t buf[16] = {0xAA, 0xBB, 0xE8, 0x38, 0x00, 0x00, 0x00, 0xCC, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
        const uint8_t orig[5] = {0xE8, 0x38, 0x00, 0x00, 0x00};
        const uint8_t insn[5] = {0xE8, 0x38, 0x00, 0x12, 0x34};
        uint8_t postWinner[8];
        memcpy(postWinner, buf, 8);
        postWinner[5] = 0xFE; postWinner[6] = 0xED;  // second writer overwrote high bytes right after our CAS

        g_m.Reset();
        g_m.overwriteAfterCas = true;
        memcpy(&g_m.postCasWinnerWord, postWinner, 8);
        void* const fakeStub = reinterpret_cast<void*>(uintptr_t{0x32340000});
        const rollback::RollbackOutcome out = rollback::CommitSingleSiteAtomic(
            buf + 2, orig, insn, 5, /*beforeGameCode=*/false, fakeStub, {}, "atomic_post", MakeMockOps());
        Check(!out.applied && !out.lostCas && out.foreignChanged && !out.allRestored && !out.canClearOriginals &&
                  !out.codeFreed && g_m.writeCodeCalls == 0 && g_m.freeCalls == 0 && memcmp(buf, postWinner, 8) == 0,
              "concurrent writer after live CAS is never overwritten and stub/originals are retained permanently");
    }

    // 6b. CommitSingleSiteAtomic — concurrent writer changes ONLY the previously-unchanged low displacement byte
    //     (E8 38 00 HH HH -> E8 48 00 HH HH, matching ImageResize): full-instruction rollback MUST detect foreign change
    //     and refuse to mix bytes into E8 48 00 00 00!
    {
        alignas(16) uint8_t buf[16] = {0x90, 0x90, 0x90, 0xE8, 0x38, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
        const uint8_t orig[5] = {0xE8, 0x38, 0x00, 0x00, 0x00};
        const uint8_t insn[5] = {0xE8, 0x38, 0x00, 0x12, 0x34};
        uint8_t lowByteWinner[8];
        memcpy(lowByteWinner, buf, 8);
        lowByteWinner[4] = 0x48;  // changed ONLY previously-unchanged low disp byte!
        lowByteWinner[6] = 0x12;
        lowByteWinner[7] = 0x34;

        g_m.Reset();
        g_m.overwriteAfterCas = true;
        memcpy(&g_m.postCasWinnerWord, lowByteWinner, 8);
        void* const fakeStub = reinterpret_cast<void*>(uintptr_t{0x33340000});
        const rollback::RollbackOutcome out = rollback::CommitSingleSiteAtomic(
            buf + 3, orig, insn, 5, /*beforeGameCode=*/false, fakeStub, {}, "atomic_lowbyte", MakeMockOps());
        Check(!out.applied && !out.lostCas && out.foreignChanged && !out.allRestored && !out.canClearOriginals &&
                  !out.codeFreed && g_m.casCalls == 1 && g_m.writeCodeCalls == 0 && g_m.freeCalls == 0 &&
                  memcmp(buf, lowByteWinner, 8) == 0,
              "full-instruction rollback detects foreign change to previously-unchanged low displacement byte (no mixed target)");
    }

    // 7. CommitSingleSiteAtomic — owned live post-publish failure restores atomically preserving unrelated bytes & retains stub
    {
        alignas(16) uint8_t buf[16] = {0x5A, 0xA5, 0xE8, 0x38, 0x00, 0x00, 0x00, 0x7E, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
        uint8_t expectRestored[8];
        memcpy(expectRestored, buf, 8);
        const uint8_t orig[5] = {0xE8, 0x38, 0x00, 0x00, 0x00};
        const uint8_t insn[5] = {0xE8, 0x38, 0x00, 0x12, 0x34};

        g_m.Reset();
        g_m.flushFailOnCall = 1;  // publish CAS succeeds, flush fails -> triggers owned atomic restore!
        void* const fakeStub = reinterpret_cast<void*>(uintptr_t{0x42340000});
        const rollback::RollbackOutcome out = rollback::CommitSingleSiteAtomic(
            buf + 2, orig, insn, 5, /*beforeGameCode=*/false, fakeStub, {}, "atomic_owned", MakeMockOps());
        Check(!out.applied && out.allRestored && out.liveRetained && !out.canClearOriginals && !out.codeFreed &&
                  g_m.casCalls == 2 && g_m.writeCodeCalls == 0 && g_m.freeCalls == 0 && memcmp(buf, expectRestored, 8) == 0,
              "owned live rollback restores full instruction atomically preserving unrelated bytes and retains stub");

        // Also verify rollback helper fails closed when restore flush fails (allRestored == false)
        g_m.Reset();
        g_m.flushCacheResult = false;
        const rollback::RollbackOutcome out2 = rollback::CommitSingleSiteAtomic(
            buf + 2, orig, insn, 5, /*beforeGameCode=*/false, fakeStub, {}, "atomic_owned_flushfail", MakeMockOps());
        Check(!out2.applied && !out2.allRestored && out2.unrestoredSites == 1 && !out2.canClearOriginals && !out2.codeFreed,
              "owned live rollback fails closed when restore FlushInstructionCache fails");
    }

    // 8. CommitSingleSiteAtomic — full instruction straddling two qwords while live declines BEFORE any write
    //    (INCLUDING Cloth-style 53CEEFE case where only the 2 high bytes differ and fit inside the second qword!)
    {
        alignas(16) uint8_t buf[16] = {0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xE8, 0x9D, 0x61, 0xFE, 0xFF, 0x90, 0x90, 0x90, 0x90, 0x90};
        uint8_t snapshot[16];
        memcpy(snapshot, buf, 16);
        const uint8_t orig[5] = {0xE8, 0x9D, 0x61, 0xFE, 0xFF};
        const uint8_t insnHighOnly[5] = {0xE8, 0x9D, 0x61, 0x12, 0x34};  // only bytes +9..+10 differ (same second qword), but opcode+low bytes live in qword 0!

        g_m.Reset();
        void* const fakeStub = reinterpret_cast<void*>(uintptr_t{0x52340000});
        const rollback::RollbackOutcome out = rollback::CommitSingleSiteAtomic(
            buf + 6, orig, insnHighOnly, 5, /*beforeGameCode=*/false, fakeStub, {}, "atomic_cloth_cross", MakeMockOps());
        Check(!out.applied && out.canClearOriginals && out.codeFreed && g_m.casCalls == 0 && g_m.writeCodeCalls == 0 &&
                  g_m.freeCalls == 1 && memcmp(buf, snapshot, 16) == 0,
              "live cross-word call (Cloth-style high-slice-only diff) refused before any protect/CAS/write");
    }

    // 9. Accounting cleanup: SafeDeregisterAndFree tracks VirtualFree failures honestly
    {
        g_m.Reset();
        g_m.freeCodeResult = false;
        rollback::RollbackOutcome out{};
        void* const fakeBase = reinterpret_cast<void*>(uintptr_t{0x62340000});
        (void)rollback::SafeDeregisterAndFree(fakeBase, /*allRestored=*/true, /*liveExposed=*/false, {}, &out,
                                              MakeMockOps(), "freefail");
        Check(out.freeFailures == 1 && !out.codeFreed && out.canClearOriginals,
              "rollback accounting: failed FreeOwnCode sets freeFailures=1 and codeFreed=false");
    }

    // 10. Stage-B weak-identity cross-callback weak re-resolution, mid-batch replacement, serial reuse, newly-busy requeue & accounting
    {
        Check(NpcPacingTestStageBWeakReResolveUnit(),
              "Stage B: cross-callback weak re-resolution blocks stale/replaced dispatch, requeues newly-busy, preserves deadline/accounting");
    }

    // 11. StreamGranularity, StreamChurn (same-page RX isolation & live ownership), and late FastTravel startup gating
    {
        const char* const errSg = StreamGranularityTestRollback();
        if (errSg) printf(" StreamGranularityTestRollback detail: %s\n", errSg);
        Check(errSg == nullptr, "streamgran: checked RX/flush fail-closed, verified rollback & torn-code policy");

        const char* const errSc = StreamChurnTestRollback();
        if (errSc) printf(" StreamChurnTestRollback detail: %s\n", errSc);
        Check(errSc == nullptr, "streamchurn: per-feature RX regions keep published pages executable across same-page collisions + live ownership");

        Check(StreamBehindLoadingTestFastTravelLate(),
              "streamload: late (!beforeGameCode) fast-travel install refuses cross-word code rewrite with zero writes");
    }

    // 12. LoadFast CS exception-safe unlock, weak-LCD/GT/CAS unit, real 7-site installer transaction & PSO burst/restore races
    {
        Check(LoadFastTestQueryCsFault(),
              "LoadFast: QueryTexturesConverged fault inside array scan always unlocks CRITICAL_SECTION");
        Check(LoadFastTestHardeningUnit(),
              "LoadFast: weak LCD liveness, GameThread affinity, PSO SEH CAS & TLS guard");
        const char* const errLf = LoadFastTestInstallTransaction();
        if (errLf) printf(" LoadFastTestInstallTransaction detail: %s\n", errLf);
        Check(errLf == nullptr,
              "LoadFast: 7-site installer RX/flush fail-closed, 37-byte evict & 5-byte leaf trampolines, verified rollback & torn-code policy");
        Check(PsoPrecompileTestLoadingBurstUnit(),
              "PSO loading burst & MinPrecompileTasksInFlight serialized under SRW lock with pre-Apply race, partial-undo, and external-write safety");
    }

    // 13. Real core/mem.cpp post-write failure tests + production-installer rollback & export-pair tests
    {
        // Real WriteCode & WritePointer tests exercising core/mem.cpp's actual post-write VirtualProtect(old)
        // failure, FlushInstructionCache failure, and RecordOwnWrite/OverlapsOwnWrite ledger.
        struct RealMemFault {
            void* target = nullptr;
            int allProtCalls = 0;
            int protRestoreCalls = 0;
            int flushCalls = 0;
            int failProtRestoreMask = 0;  // bit (restoreCallIdx): 1=fail that post-write restore call
            int failFlushMask = 0;        // bit (flushCallIdx): 1=fail that flush call
            int freeCalls = 0;
            int tornCalls = 0;
        };
        static RealMemFault* s_rm = nullptr;
        auto realProtHook = +[](void* a, size_t sz, DWORD p, DWORD* old) -> BOOL {
            if (s_rm && a == s_rm->target) {
                const int callIdx = s_rm->allProtCalls++;
                if ((callIdx & 1) == 1) {  // every 2nd protect call on target is the post-write protection restore
                    const int restoreIdx = s_rm->protRestoreCalls++;
                    if ((s_rm->failProtRestoreMask & (1 << restoreIdx)) != 0) {
                        return FALSE;
                    }
                }
            }
            return VirtualProtect(a, sz, p, old);
        };
        auto realFlushHook = +[](HANDLE proc, const void* a, size_t sz) -> BOOL {
            if (s_rm && a == s_rm->target) {
                const int idx = s_rm->flushCalls++;
                if ((s_rm->failFlushMask & (1 << idx)) != 0) {
                    return FALSE;
                }
            }
            return FlushInstructionCache(proc, a, sz);
        };
        auto realFree = +[](void*) -> BOOL {
            if (s_rm) ++s_rm->freeCalls;
            return TRUE;
        };
        auto realTorn = +[](const char*, const void*, size_t, void*) {
            if (s_rm) ++s_rm->tornCalls;
        };

        auto* const codePage = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
        auto* const ptrPage = static_cast<void**>(VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        Check(codePage != nullptr && ptrPage != nullptr, "real post-write tests allocated private pages");
        if (codePage && ptrPage) {
            const uint8_t origBuf[6] = {0x4C, 0x8B, 0xDC, 0x55, 0x41, 0x54};
            const uint8_t patchBuf[6] = {0xE9, 0x11, 0x22, 0x33, 0x44, 0x90};
            uint8_t* const site = codePage + 64;
            void* const fakeBase = reinterpret_cast<void*>(uintptr_t{0x72340000});
            rollback::RollbackOps txOps{};
            txOps.freeCode = realFree;
            txOps.onTornInstruction = realTorn;

            // (a) Real WriteCode: complete copy + restore VirtualProtect(old) fails (FlushInstructionCache succeeds)
            {
                DWORD oldP = 0;
                memcpy(site, origBuf, 6);
                VirtualProtect(codePage, 4096, PAGE_EXECUTE_READ, &oldP);
                ForgetOwnWritesForTest();
                const rollback::PatchSite ps = rollback::PatchSite::MakeCode(site, patchBuf, 6);

                RealMemFault m1{site, 0, 0, 0, /*failProtRestoreMask=*/1, /*failFlushMask=*/0, 0, 0};
                s_rm = &m1;
                SetMemWriteFaultHooksForTest(realProtHook, realFlushHook);
                const rollback::RollbackOutcome o1 = rollback::ApplyPatchTransaction(
                    std::span<const rollback::PatchSite>(&ps, 1), fakeBase, {}, false, "real-prot-clean", txOps);
                SetMemWriteFaultHooksForTest(nullptr, nullptr);
                s_rm = nullptr;
                Check(!o1.applied && o1.allRestored && o1.canClearOriginals && o1.codeFreed && m1.freeCalls == 1 &&
                          m1.tornCalls == 0 && m1.protRestoreCalls == 2 && m1.flushCalls == 2 &&
                          OverlapsOwnWrite(site, 6) && memcmp(site, origBuf, 6) == 0,
                      "real WriteCode: post-copy protect-restore fail records own write, rolls back cleanly, frees stub");

                VirtualProtect(codePage, 4096, PAGE_EXECUTE_READWRITE, &oldP);
                memcpy(site, origBuf, 6);
                VirtualProtect(codePage, 4096, PAGE_EXECUTE_READ, &oldP);
                ForgetOwnWritesForTest();
                RealMemFault m2{site, 0, 0, 0, /*failProtRestoreMask=*/3, /*failFlushMask=*/0, 0, 0};
                s_rm = &m2;
                SetMemWriteFaultHooksForTest(realProtHook, realFlushHook);
                const rollback::RollbackOutcome o2 = rollback::ApplyPatchTransaction(
                    std::span<const rollback::PatchSite>(&ps, 1), fakeBase, {}, false, "real-prot-retain", txOps);
                SetMemWriteFaultHooksForTest(nullptr, nullptr);
                s_rm = nullptr;
                Check(!o2.applied && !o2.allRestored && !o2.canClearOriginals && !o2.codeFreed && !o2.tornInstruction &&
                          m2.freeCalls == 0 && m2.tornCalls == 0 && m2.protRestoreCalls == 2 && OverlapsOwnWrite(site, 6),
                      "real WriteCode: persistent post-copy protect-restore fail retains stub & originals");
            }

            // (b) Real WriteCode: complete copy + FlushInstructionCache fails (VirtualProtect(old) succeeds)
            {
                DWORD oldP = 0;
                VirtualProtect(codePage, 4096, PAGE_EXECUTE_READWRITE, &oldP);
                memcpy(site, origBuf, 6);
                VirtualProtect(codePage, 4096, PAGE_EXECUTE_READ, &oldP);
                ForgetOwnWritesForTest();
                const rollback::PatchSite ps = rollback::PatchSite::MakeCode(site, patchBuf, 6);

                RealMemFault m1{site, 0, 0, 0, /*failProtRestoreMask=*/0, /*failFlushMask=*/1, 0, 0};
                s_rm = &m1;
                SetMemWriteFaultHooksForTest(realProtHook, realFlushHook);
                const rollback::RollbackOutcome o1 = rollback::ApplyPatchTransaction(
                    std::span<const rollback::PatchSite>(&ps, 1), fakeBase, {}, false, "real-flush-clean", txOps);
                SetMemWriteFaultHooksForTest(nullptr, nullptr);
                s_rm = nullptr;
                Check(!o1.applied && o1.allRestored && o1.canClearOriginals && o1.codeFreed && m1.freeCalls == 1 &&
                          m1.tornCalls == 0 && m1.flushCalls == 2 && OverlapsOwnWrite(site, 6) &&
                          memcmp(site, origBuf, 6) == 0,
                      "real WriteCode: post-copy flush fail records own write, rolls back cleanly, frees stub");

                VirtualProtect(codePage, 4096, PAGE_EXECUTE_READWRITE, &oldP);
                memcpy(site, origBuf, 6);
                VirtualProtect(codePage, 4096, PAGE_EXECUTE_READ, &oldP);
                ForgetOwnWritesForTest();
                RealMemFault m2{site, 0, 0, 0, /*failProtRestoreMask=*/0, /*failFlushMask=*/3, 0, 0};
                s_rm = &m2;
                SetMemWriteFaultHooksForTest(realProtHook, realFlushHook);
                const rollback::RollbackOutcome o2 = rollback::ApplyPatchTransaction(
                    std::span<const rollback::PatchSite>(&ps, 1), fakeBase, {}, false, "real-flush-retain", txOps);
                SetMemWriteFaultHooksForTest(nullptr, nullptr);
                s_rm = nullptr;
                Check(!o2.applied && !o2.allRestored && !o2.canClearOriginals && !o2.codeFreed && !o2.tornInstruction &&
                          m2.freeCalls == 0 && m2.tornCalls == 0 && m2.flushCalls == 2 && OverlapsOwnWrite(site, 6),
                      "real WriteCode: persistent post-copy flush fail retains stub & originals");
            }

            // (c) Real WritePointer: complete InterlockedExchangePointer + restore VirtualProtect(old) fails
            {
                void* const origVal = reinterpret_cast<void*>(uintptr_t{0x140012340ull});
                void* const newVal = reinterpret_cast<void*>(uintptr_t{0x180056780ull});
                void** const slot = ptrPage + 8;
                DWORD oldP = 0;
                VirtualProtect(ptrPage, 4096, PAGE_READWRITE, &oldP);
                *slot = origVal;
                VirtualProtect(ptrPage, 4096, PAGE_READONLY, &oldP);
                const rollback::PatchSite ps = rollback::PatchSite::MakePointer(slot, newVal);

                RealMemFault m1{slot, 0, 0, 0, /*failProtRestoreMask=*/1, 0, 0, 0};
                s_rm = &m1;
                SetMemWriteFaultHooksForTest(realProtHook, realFlushHook);
                const rollback::RollbackOutcome o1 = rollback::ApplyPatchTransaction(
                    std::span<const rollback::PatchSite>(&ps, 1), nullptr, {}, false, "real-ptr-clean", txOps);
                SetMemWriteFaultHooksForTest(nullptr, nullptr);
                s_rm = nullptr;
                Check(!o1.applied && o1.allRestored && o1.canClearOriginals && *slot == origVal && m1.protRestoreCalls == 2,
                      "real WritePointer: transient post-exchange reprotect fail rolls back cleanly");

                VirtualProtect(ptrPage, 4096, PAGE_READWRITE, &oldP);
                *slot = origVal;
                VirtualProtect(ptrPage, 4096, PAGE_READONLY, &oldP);
                RealMemFault m2{slot, 0, 0, 0, /*failProtRestoreMask=*/3, 0, 0, 0};
                s_rm = &m2;
                SetMemWriteFaultHooksForTest(realProtHook, realFlushHook);
                const rollback::RollbackOutcome o2 = rollback::ApplyPatchTransaction(
                    std::span<const rollback::PatchSite>(&ps, 1), nullptr, {}, false, "real-ptr-retain", txOps);
                SetMemWriteFaultHooksForTest(nullptr, nullptr);
                s_rm = nullptr;
                Check(!o2.applied && !o2.allRestored && !o2.canClearOriginals && m2.protRestoreCalls == 2,
                      "real WritePointer: persistent post-exchange reprotect fail retains callable original");
            }
            ForgetOwnWritesForTest();
        }
        if (codePage) VirtualFree(codePage, 0, MEM_RELEASE);
        if (ptrPage) VirtualFree(ptrPage, 0, MEM_RELEASE);

        const char* const errCloud = CloudEmptyLayerTestRollback();
        if (errCloud) printf(" CloudEmptyLayerTestRollback detail: %s\n", errCloud);
        Check(errCloud == nullptr, "CloudEmptyLayerFix: checked RX/flush, post-write retention & torn-code policy");

        const char* const errAnim = MapCaptureAnimTestRollback();
        if (errAnim) printf(" MapCaptureAnimTestRollback detail: %s\n", errAnim);
        Check(errAnim == nullptr, "MapCaptureAnimWakeFix: checked RX/flush sealing, 3-site verified rollback & torn-code policy");

        const char* const errSplit = MapOpenSplitTestRollback();
        if (errSplit) printf(" MapOpenSplitTestRollback detail: %s\n", errSplit);
        Check(errSplit == nullptr, "MapOpenSplit: 7-site entry+slot transaction retains stubs/originals on reverse-write failure");

        const char* const errIcon = MapIconBuildOnceTestRollback();
        if (errIcon) printf(" MapIconBuildOnceTestRollback detail: %s\n", errIcon);
        Check(errIcon == nullptr, "MapIconBuildOnce: base & phase-b verified transactions preserve shared code and originals");

        const char* const errHavok = HavokPickWarningTestRollback();
        if (errHavok) printf(" HavokPickWarningTestRollback detail: %s\n", errHavok);
        Check(errHavok == nullptr, "HavokPickWarning: completed pointer exchange + failed reprotect retains callable original");

        const char* const errHorseFade = HorseFadeGuardTestRollback();
        if (errHorseFade) printf(" HorseFadeGuardTestRollback detail: %s\n", errHorseFade);
        Check(errHorseFade == nullptr, "HorseFadeGuard: completed code write + failed repair retains stub/trampoline and fails fast on tear");

        const char* const errFarMove = FarPawnMoveTestRollback();
        if (errFarMove) printf(" FarPawnMoveTestRollback detail: %s\n", errFarMove);
        Check(errFarMove == nullptr, "FarPawnMove: completed horse vtable exchange + failed reprotect retains callable original");

        const char* const errBody = BodySpreadTestRollback();
        if (errBody) printf(" BodySpreadTestRollback detail: %s\n", errBody);
        Check(errBody == nullptr, "BodyRemovalSpread: checked RX sealing + completed sceneSlot exchange retains callable destructor");

        const char* const errFlow = FlowOverlapsOnceTestRollback();
        if (errFlow) printf(" FlowOverlapsOnceTestRollback detail: %s\n", errFlow);
        Check(errFlow == nullptr, "FlowOverlapsOnce: checked RX/flush sealing, 2-site transaction & per-site torn-code policy");

        const char* const errFgPair = FrameGenPacingTestExportPair();
        if (errFgPair) printf(" FrameGenPacingTestExportPair detail: %s\n", errFgPair);
        Check(errFgPair == nullptr, "FrameGenPacing: destroy-before-create export pairing & pass-through guard");

        const char* const errRdgSwitch = RdgParallelTranslateTestSwitchHardening();
        if (errRdgSwitch) printf(" RdgParallelTranslateTestSwitchHardening detail: %s\n", errRdgSwitch);
        Check(errRdgSwitch == nullptr, "RdgParallelTranslate: live switch reconciles forced/unsynced/foreign states and preserves defrag/fence safeguards");
    }
}
