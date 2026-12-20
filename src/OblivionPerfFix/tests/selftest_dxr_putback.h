// self-test: Exact-Depth Wait-Scoped Put-Back for Compile Tasks inside Altar FTaskHandle::BusyWait.
// - Verifies exact PE RVAs and instruction bytes for 0x725E170, 0xE5969E, 0xDBB620, 0xDBB68B, 0x94E3088 (+0x3C),
// 0xDD8000, and all 4 busy-wait dequeue loop heads (0xDB2620, 0xDB2B30, 0xDB2F80, 0xDB3970)
// - Verifies ZERO byte overlap with busywait_check.cpp (0xDB2684/B94/FE0/9D4) and discovery compatibility with
// BusyWaitFlagCheck enabled (0x81) and disabled (0x85)
// - Verifies Part 1 (launch tagging) and Part 2 (AltarBusyWaitScope exact-depth & nested scopes + fail-open)
// - Directly executes the REAL emitted dequeue filter stub (via an x64 register-preservation harness) across:
// 1. Untagged task: rax/rcx unchanged, bit 62 preserved, zero GP/XMM register clobber
// 2. Tagged task with altarDepth == 0 (normal/reserve worker): rax bit 62 preserved
// 3. Tagged task with curDepth == altarDepth (innermost Altar wait): rax bit 62 cleared, rcx priority preserved,
// task memory untouched, zero GP/XMM register clobber
// 4. Tagged task with curDepth == altarDepth + 1 (nested non-Altar busy-wait): rax bit 62 preserved (anti-deadlock!)
// - Post-install verification of all 5 patched sites on the mapped shipping PE + live BusyWaitFlagCheck coordination
// - hardening regressions:
// * failed RtlAddFunctionTable aborts BEFORE any EXE write (all 5 sites remain 100% stock, stub freed)
// * partial write failure + verified memcmp rollback + failed restore & failed RtlDeleteFunctionTable keep
// stub, unwind table, and original pointers permanently alive
// * SEH & C++ exception unwinding restore g_tlsAltarWaitDepth across outer & nested Altar scopes;
// companion BusyWaitFlagCheck disabled/enabled coordination; worker progress + saturated nested non-Altar wait
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace opf {
uint32_t DxrAltarPutBackTestInstallHardening();
uint32_t DxrAltarPutBackTestScopeHardening();
bool DxrAltarPutBackTestLiveCompanionActive();
uint32_t DxrAltarPutBackTestLiveScopeWithCompanion(bool expectActive);
}  // namespace opf

namespace dxr_putback_test {

struct alignas(16) StubRegCheck {
    uint64_t rax, rbx, rcx, rdx, rsi, rdi, rbp;
    uint64_t r8, r9, r10, r11, r12, r13, r14, r15;
    uint64_t pad;
    alignas(16) uint64_t xmm[6][2];
};
static_assert(offsetof(StubRegCheck, rax) == 0x00 && offsetof(StubRegCheck, rbx) == 0x08 &&
                  offsetof(StubRegCheck, rcx) == 0x10 && offsetof(StubRegCheck, rdx) == 0x18 &&
                  offsetof(StubRegCheck, rsi) == 0x20 && offsetof(StubRegCheck, rdi) == 0x28 &&
                  offsetof(StubRegCheck, rbp) == 0x30 && offsetof(StubRegCheck, r8) == 0x38 &&
                  offsetof(StubRegCheck, r15) == 0x70 && offsetof(StubRegCheck, xmm) == 0x80,
              "StubRegCheck layout must match x64 test caller");

// ml64-verified x64 caller: void(const void* stub [rcx], StubRegCheck* io [rdx])
// Loads rax..r15 and xmm0..xmm5 from *io, calls stub with rsp%16==0 before call, captures all registers back into *io.
static constexpr uint8_t kTestCallerCode[0x101] = {
    0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 0x28,
    0x48, 0x89, 0x0C, 0x24, 0x48, 0x89, 0x54, 0x24, 0x08, 0x0F, 0x10, 0x82, 0x80, 0x00, 0x00, 0x00,
    0x0F, 0x10, 0x8A, 0x90, 0x00, 0x00, 0x00, 0x0F, 0x10, 0x92, 0xA0, 0x00, 0x00, 0x00, 0x0F, 0x10,
    0x9A, 0xB0, 0x00, 0x00, 0x00, 0x0F, 0x10, 0xA2, 0xC0, 0x00, 0x00, 0x00, 0x0F, 0x10, 0xAA, 0xD0,
    0x00, 0x00, 0x00, 0x48, 0x8B, 0x02, 0x48, 0x8B, 0x5A, 0x08, 0x48, 0x8B, 0x4A, 0x10, 0x48, 0x8B,
    0x72, 0x20, 0x48, 0x8B, 0x7A, 0x28, 0x48, 0x8B, 0x6A, 0x30, 0x4C, 0x8B, 0x42, 0x38, 0x4C, 0x8B,
    0x4A, 0x40, 0x4C, 0x8B, 0x52, 0x48, 0x4C, 0x8B, 0x5A, 0x50, 0x4C, 0x8B, 0x62, 0x58, 0x4C, 0x8B,
    0x6A, 0x60, 0x4C, 0x8B, 0x72, 0x68, 0x4C, 0x8B, 0x7A, 0x70, 0x48, 0x8B, 0x52, 0x18, 0xFF, 0x14,
    0x24, 0x48, 0x87, 0x54, 0x24, 0x08, 0x48, 0x89, 0x02, 0x48, 0x89, 0x5A, 0x08, 0x48, 0x89, 0x4A,
    0x10, 0x48, 0x89, 0x72, 0x20, 0x48, 0x89, 0x7A, 0x28, 0x48, 0x89, 0x6A, 0x30, 0x4C, 0x89, 0x42,
    0x38, 0x4C, 0x89, 0x4A, 0x40, 0x4C, 0x89, 0x52, 0x48, 0x4C, 0x89, 0x5A, 0x50, 0x4C, 0x89, 0x62,
    0x58, 0x4C, 0x89, 0x6A, 0x60, 0x4C, 0x89, 0x72, 0x68, 0x4C, 0x89, 0x7A, 0x70, 0x48, 0x8B, 0x44,
    0x24, 0x08, 0x48, 0x89, 0x42, 0x18, 0x0F, 0x11, 0x82, 0x80, 0x00, 0x00, 0x00, 0x0F, 0x11, 0x8A,
    0x90, 0x00, 0x00, 0x00, 0x0F, 0x11, 0x92, 0xA0, 0x00, 0x00, 0x00, 0x0F, 0x11, 0x9A, 0xB0, 0x00,
    0x00, 0x00, 0x0F, 0x11, 0xA2, 0xC0, 0x00, 0x00, 0x00, 0x0F, 0x11, 0xAA, 0xD0, 0x00, 0x00, 0x00,
    0x48, 0x83, 0xC4, 0x28, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B,
    0xC3,
};

inline void FillSentinels(StubRegCheck& s, const void* fakeTaskPtr)
{
    s.rax = 0xAAAAAAAAAAAAAAAAULL;
    s.rbx = 0x1111222233334444ULL;
    s.rcx = 0xCCCCCCCCCCCCCCCCULL;
    s.rdx = 0x2222333344445555ULL;
    s.rsi = 0x3333444455556666ULL;
    s.rdi = 0x4444555566667700ULL;  // low byte dil = 0 (AnyExecuted == false)
    s.rbp = reinterpret_cast<uint64_t>(fakeTaskPtr);
    s.r8  = 0x5555666677778888ULL;
    s.r9  = 0x6666777788889999ULL;
    s.r10 = 0x777788889999AAAAULL;
    s.r11 = 0x88889999AAAABBBBULL;
    s.r12 = 0x9999AAAABBBBCCCCULL;
    s.r13 = 0xAAAABBBBCCCCDDDDULL;
    s.r14 = 0xBBBBCCCCDDDDEEEEULL;
    s.r15 = 0xCCCCDDDDEEEEFFFFULL;
    s.pad = 0;
    for (int i = 0; i < 6; ++i) {
        s.xmm[i][0] = 0xF00D000000000000ULL | (static_cast<uint64_t>(i) << 32) | 0x12345678ULL;
        s.xmm[i][1] = 0xCAFE000000000000ULL | (static_cast<uint64_t>(i) << 32) | 0x9ABCDEF0ULL;
    }
}

inline bool AllPreservedRegsMatch(const StubRegCheck& before, const StubRegCheck& after)
{
    return before.rbx == after.rbx && before.rdx == after.rdx && before.rsi == after.rsi &&
           before.rdi == after.rdi && before.rbp == after.rbp && before.r8 == after.r8 &&
           before.r9 == after.r9 && before.r10 == after.r10 && before.r11 == after.r11 &&
           before.r12 == after.r12 && before.r13 == after.r13 && before.r14 == after.r14 &&
           before.r15 == after.r15 && memcmp(before.xmm, after.xmm, sizeof(before.xmm)) == 0;
}

inline uint64_t MakePackedWord(uint32_t pri, bool allowBusy, bool allowCancel, uint64_t encodedNameField, uint8_t stateBits)
{
    uint64_t v = static_cast<uint64_t>(stateBits & 0x3Fu);
    v |= (encodedNameField & 0x07FFFFFFFFFFFFC0ULL);
    v |= (static_cast<uint64_t>(pri & 7u) << 59);
    if (allowBusy) v |= (1ULL << 62);
    if (allowCancel) v |= (1ULL << 63);
    return v;
}

}  // namespace dxr_putback_test

static void DxrPutBackRun(const GameModule& game)
{
    printf("\nDxrAltarPutBack : PE verification, zero busywait_check overlap, tag/scope & live stub tests\n");

    // 1. Discover and verify every exact shipping PE RVA and byte signature.
    DxrAltarPutBackInfo info{};
    const char* why = "";
    const bool discOk = DxrAltarPutBackTestDiscover(game, &info, &why);
    const bool rvasOk = discOk &&
                        info.dxrColVtableRva == 0x725E170u &&
                        info.altarBusyWaitCallRva == 0x0E5969Eu &&
                        info.busyWaitInternalRva == 0x0DBB620u &&
                        info.busyWaitTlsIncRva == 0x0DBB68Bu &&
                        info.exeTlsIndexRva == 0x94E3088u &&
                        info.busyWaitDepthTlsOff == 0x3Cu &&
                        info.enqueueRva == 0x0DD8000u &&
                        info.dequeueSiteRvas[0] == 0x0DB2620u &&
                        info.dequeueSiteRvas[1] == 0x0DB2B30u &&
                        info.dequeueSiteRvas[2] == 0x0DB2F80u &&
                        info.dequeueSiteRvas[3] == 0x0DB3970u;
    Check(rvasOk,
          "dxr_putback_test: discovered exact RVAs (vt 0x725E170, scope 0xE5969E->0xDBB620, tlsInc 0xDBB68B, _tls_index 0x94E3088+0x3C, 4 dequeue heads)");

    // 2. Verify exact 19-byte sequence at all 4 dequeue loop heads and ZERO overlap with busywait_check.cpp!
    static constexpr uint8_t kExpected19[19] = {
        0x48, 0x8B, 0x45, 0x38, 0x48, 0x8B, 0xC8, 0x48, 0xC1, 0xE8, 0x3E,
        0x48, 0xC1, 0xE9, 0x3B, 0xA8, 0x01, 0x75, 0x08,
    };
    bool bytes19Ok = rvasOk;
    for (int i = 0; bytes19Ok && i < 4; ++i) {
        bytes19Ok = memcmp(game.base + info.dequeueSiteRvas[i], kExpected19, sizeof(kExpected19)) == 0;
    }
    uint8_t* bwSites[8] = {};
    const size_t bwCount = BusyWaitFlagCheckSites(bwSites, 8);
    bool noOverlap = rvasOk && bwCount == 4;
    if (noOverlap) {
        constexpr uint32_t kExpectedBwOps[4] = {0x0DB2684u, 0x0DB2B94u, 0x0DB2FE0u, 0x0DB39D4u};
        for (size_t i = 0; i < 4; ++i) {
            const uint32_t bwOpRva = static_cast<uint32_t>((bwSites[i] - 1) - game.base);
            bool matchedOp = false;
            for (uint32_t exp : kExpectedBwOps) matchedOp = matchedOp || (bwOpRva == exp);
            if (!matchedOp) noOverlap = false;
            for (size_t j = 0; j < 4; ++j) {
                const uint32_t deqStart = info.dequeueSiteRvas[j];
                const uint32_t deqEnd = deqStart + 7u;
                // Require complete disjointness (no overlap with 6-byte jne/jno [bwOpRva, bwOpRva+6) nor busywait_check kCheck at +0x0F).
                if (deqEnd > bwOpRva && deqStart < bwOpRva + 6u) noOverlap = false;
                if (j == i && bwOpRva < deqStart + 0x50u) noOverlap = false;
            }
        }
    }
    Check(bytes19Ok && noOverlap,
          "dxr_putback_test: all 4 dequeue loop heads match exact 19 bytes and have ZERO overlap with busywait_check.cpp (0xDB2684/B94/FE0/9D4)");

    // 3. Verify discovery works identically when BusyWaitFlagCheck is ON (0x81, matching live game install order).
    {
        SetBusyWaitFlagCheck(true);
        DxrAltarPutBackInfo infoOn{};
        const char* whyOn = "";
        const bool okWhenBwOn = DxrAltarPutBackTestDiscover(game, &infoOn, &whyOn) &&
                                memcmp(&info, &infoOn, sizeof(info)) == 0;
        SetBusyWaitFlagCheck(false);
        Check(okWhenBwOn, "dxr_putback_test: discovery succeeds identically with BusyWaitFlagCheck enabled (0x81)");
    }

    // 4. Verify Part 1 (launch tagging) and Part 2 (AltarBusyWaitScope exact-depth, nested, and null-TLS fail-open).
    const uint64_t unitFail = DxrAltarPutBackTestTagAndScopeUnit();
    Check(unitFail == 0,
          "dxr_putback_test: Part 1 launch tagging (0x725E170/72844B0/7284498) and Part 2 exact-depth/nested scope wrapper passed");

    // 5. Direct execution of the emitted dequeue filter stub through x64 register-preservation harness.
    uint64_t encodedTag = 0;
    uint8_t* const stub = DxrAltarPutBackTestCreateStub(&encodedTag);
    uint8_t* const callerMem = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
    Check(stub != nullptr && encodedTag != 0 && callerMem != nullptr,
          "dxr_putback_test: emitted shared dequeue filter stub and allocated test caller");
    if (stub && callerMem) {
        memcpy(callerMem, dxr_putback_test::kTestCallerCode, sizeof(dxr_putback_test::kTestCallerCode));
        FlushInstructionCache(GetCurrentProcess(), callerMem, sizeof(dxr_putback_test::kTestCallerCode));
        using CallerFn = void (*)(const void*, dxr_putback_test::StubRegCheck*);
        const auto callStub = reinterpret_cast<CallerFn>(callerMem);

        // Verify Win64 unwind table lookup covers the slow path (`stub + 0x78`) and treats fast path (`stub + 0x04`) as leaf.
        DWORD64 imgBaseFast = 0, imgBaseSlow = 0;
        const PRUNTIME_FUNCTION rfFast = RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(stub + 0x04), &imgBaseFast, nullptr);
        const PRUNTIME_FUNCTION rfSlow = RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(stub + 0x78), &imgBaseSlow, nullptr);
        Check(rfFast == nullptr && rfSlow != nullptr && imgBaseSlow == reinterpret_cast<DWORD64>(stub) &&
                  rfSlow->BeginAddress == 0x20u && rfSlow->EndAddress == 0xD4u,
              "dxr_putback_test: fast path is leaf (no unwind entry), slow path has valid Win64 RUNTIME_FUNCTION");

        alignas(16) uint8_t fakeTask[0x48] = {};
        auto* const taskPacked = reinterpret_cast<uint64_t*>(fakeTask + 0x38);
        const wchar_t otherName[] = L"OtherTask";
        const uint64_t otherNameField = (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(otherName)) & 0x001FFFFFFFFFFFFFULL) << 6;

        uint32_t mockDepth = 0;

        // Case 1: Untagged task during an active Altar wait -> fast path: rax/rcx unchanged, bit 62 preserved, zero clobber!
        {
            mockDepth = 1;
            DxrAltarPutBackTestSetState(&mockDepth, 1u);
            const uint64_t init = dxr_putback_test::MakePackedWord(0u, true, true, otherNameField, 0x02u);
            *taskPacked = init;
            const uint64_t pbBefore = DxrAltarPutBackTestPutBackCount();
            dxr_putback_test::StubRegCheck before{}, after{};
            dxr_putback_test::FillSentinels(before, fakeTask);
            after = before;
            callStub(stub, &after);
            Check(after.rax == init && after.rcx == init && (after.rax & (1ULL << 62)) != 0 &&
                      *taskPacked == init && dxr_putback_test::AllPreservedRegsMatch(before, after) &&
                      DxrAltarPutBackTestPutBackCount() == pbBefore,
                  "dxr_putback_test stub case 1 (untagged): rax/rcx unchanged, bit 62 preserved, zero GP/XMM register clobber");
        }

        // Case 2: Tagged task with altarDepth == 0 (normal/reserve worker at curDepth == 1) -> bit 62 PRESERVED!
        {
            mockDepth = 1;
            DxrAltarPutBackTestSetState(&mockDepth, 0u);
            const uint64_t init = dxr_putback_test::MakePackedWord(0u, true, true, encodedTag, 0x02u);
            *taskPacked = init;
            const uint64_t pbBefore = DxrAltarPutBackTestPutBackCount();
            dxr_putback_test::StubRegCheck before{}, after{};
            dxr_putback_test::FillSentinels(before, fakeTask);
            after = before;
            callStub(stub, &after);
            Check(after.rax == init && after.rcx == init && (after.rax & (1ULL << 62)) != 0 &&
                      *taskPacked == init && dxr_putback_test::AllPreservedRegsMatch(before, after) &&
                      DxrAltarPutBackTestPutBackCount() == pbBefore,
                  "dxr_putback_test stub case 2 (tagged, altarDepth==0): bit 62 preserved for reserve/normal workers, zero clobber");
        }

        // Case 3: Tagged task with curDepth == altarDepth (innermost Altar wait, depths 1 & 2, priorities 0, 1, 3) ->
        // rax bit 62 CLEARED, rcx priority bits PRESERVED, memory bit 62 UNTOUCHED, all regs PRESERVED!
        {
            bool allOk = true;
            for (uint32_t depth : {1u, 2u}) {
                for (uint32_t pri : {0u, 1u, 3u}) {
                    mockDepth = depth;
                    DxrAltarPutBackTestSetState(&mockDepth, depth);
                    const uint64_t init = dxr_putback_test::MakePackedWord(pri, true, true, encodedTag, 0x02u);
                    *taskPacked = init;
                    const uint64_t pbBefore = DxrAltarPutBackTestPutBackCount();
                    dxr_putback_test::StubRegCheck before{}, after{};
                    dxr_putback_test::FillSentinels(before, fakeTask);
                    after = before;
                    callStub(stub, &after);
                    const bool ok = (after.rax == (init & ~(1ULL << 62))) &&
                                    ((after.rax >> 62) & 1ULL) == 0ULL &&
                                    (after.rcx == init) &&
                                    (((after.rcx >> 59) & 7ULL) == pri) &&
                                    (*taskPacked == init) &&
                                    dxr_putback_test::AllPreservedRegsMatch(before, after) &&
                                    (DxrAltarPutBackTestPutBackCount() == pbBefore + 1ULL);
                    if (!ok) allOk = false;
                }
            }
            Check(allOk,
                  "dxr_putback_test stub case 3 (tagged, curDepth==altarDepth): rax bit 62 cleared, rcx priority & memory & all GP/XMM regs preserved");
        }

        // Case 4: Tagged task with curDepth == altarDepth + 1 (nested non-Altar busy-wait inside Altar waiter) ->
        // rax bit 62 PRESERVED (proves nested anti-deadlock invariant!), zero register clobber!
        {
            mockDepth = 2;
            DxrAltarPutBackTestSetState(&mockDepth, 1u);
            const uint64_t init = dxr_putback_test::MakePackedWord(0u, true, true, encodedTag, 0x02u);
            *taskPacked = init;
            const uint64_t pbBefore = DxrAltarPutBackTestPutBackCount();
            dxr_putback_test::StubRegCheck before{}, after{};
            dxr_putback_test::FillSentinels(before, fakeTask);
            after = before;
            callStub(stub, &after);
            Check(after.rax == init && after.rcx == init && (after.rax & (1ULL << 62)) != 0 &&
                      *taskPacked == init && dxr_putback_test::AllPreservedRegsMatch(before, after) &&
                      DxrAltarPutBackTestPutBackCount() == pbBefore,
                  "dxr_putback_test stub case 4 (tagged, curDepth==altarDepth+1): bit 62 preserved in nested busy-wait (anti-deadlock!), zero clobber");
        }

        DxrAltarPutBackTestSetState(nullptr, 0u);
    }
    if (callerMem) VirtualFree(callerMem, 0, MEM_RELEASE);
    if (stub) DxrAltarPutBackTestDestroyStub(stub);

    // 6. installer & rollback hardening tests:
    // - RtlAddFunctionTable == FALSE aborts before any EXE write, frees stub, leaves all 5 sites stock
    // - partial write + verified memcmp rollback; failed restore & failed RtlDeleteFunctionTable keep
    // stub, unwind table, and original pointers permanently alive
    const uint32_t instHardFail = DxrAltarPutBackTestInstallHardening();
    Check(instHardFail == 0u,
          "dxr_putback_test : RtlAddFunctionTable failure aborts pre-write; failed restore or RtlDeleteFunctionTable keeps stub/unwind/targets alive");

    // 7. scope & concurrency hardening tests:
    // - SEH (RaiseException) & C++ (throw) unwinding restore g_tlsAltarWaitDepth across outer and nested Altar entries
    // - Companion BusyWaitFlagCheck disabled/enabled gating (including mid-wait live toggle off)
    // - Unscoped worker progress on tagged dependency + nested non-Altar wait progress under worker saturation
    const uint32_t scopeHardFail = DxrAltarPutBackTestScopeHardening();
    Check(scopeHardFail == 0u,
          "dxr_putback_test : SEH/C++ unwind restores nested TLS depth, companion BusyWaitFlagCheck gates scope, worker & saturated nested wait progress");
}

static void DxrPutBackVerifyInstall(const GameModule& game)
{
    uint8_t* scopeTramp = nullptr;
    const uint8_t* const installedStub = DxrAltarPutBackTestInstalledStub(&scopeTramp);
    bool patchedOk = installedStub != nullptr && scopeTramp != nullptr;
    if (patchedOk) {
        const uint8_t* const scopeCall = game.base + 0x0E5969Eu;
        patchedOk = scopeCall[0] == 0xE8 && RipTarget(scopeCall, 1, 5) == scopeTramp;
        constexpr uint32_t kDeqRvas[4] = {0x0DB2620u, 0x0DB2B30u, 0x0DB2F80u, 0x0DB3970u};
        for (uint32_t rva : kDeqRvas) {
            const uint8_t* const site = game.base + rva;
            if (site[0] != 0xE8 || RipTarget(site, 1, 5) != installedStub || site[5] != 0x90 || site[6] != 0x90)
                patchedOk = false;
        }
    }
    // Verify BusyWaitFlagCheck sites remain 100% intact, toggleable, AND dynamically gate DxrAltarPutBack !
    SetBusyWaitFlagCheck(true);
    const bool bwOnOk = game.base[0x0DB2685u] == 0x81 && game.base[0x0DB2B95u] == 0x81 &&
                        game.base[0x0DB2FE1u] == 0x81 && game.base[0x0DB39D5u] == 0x81;
    const bool liveOnActive = DxrAltarPutBackTestLiveCompanionActive() &&
                              DxrAltarPutBackTestLiveScopeWithCompanion(true) == 0u;
    SetBusyWaitFlagCheck(false);
    const bool bwOffOk = game.base[0x0DB2685u] == 0x85 && game.base[0x0DB2B95u] == 0x85 &&
                         game.base[0x0DB2FE1u] == 0x85 && game.base[0x0DB39D5u] == 0x85;
    const bool liveOffDormant = !DxrAltarPutBackTestLiveCompanionActive() &&
                                DxrAltarPutBackTestLiveScopeWithCompanion(false) == 0u;
    Check(patchedOk && bwOnOk && bwOffOk,
          "dxr_putback_test: InstallAsyncWorkNoBusyWait(true) patched scope 0xE5969E + 4 dequeue heads and preserved BusyWaitFlagCheck");
    Check(liveOnActive && liveOffDormant,
          "dxr_putback_test : live BusyWaitFlagCheck ON/OFF dynamically arms and disarms DxrAltarPutBack scoping");
}
