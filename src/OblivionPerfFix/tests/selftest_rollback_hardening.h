// rollback Global Installer Rollback Hardening self-test .
// Exercises BOTH the shared verified rollback helper (src/core/rollback_safe.h) AND the real
// rollback paths of 6 hardened legacy installers via fault-injectable RollbackOps callbacks:
// - GateParentState (guards/gate_parent_state.cpp)
// - TaskMapGuard (guards/task_map_guard.cpp)
// - RtSceneKeep (streaming/rt_scene_keep.cpp)
// - StarlightLoad (guards/starlight_load.cpp)
// - FlowSessionGuard (guards/flow_session_guard.cpp)
// - LumenAddFast (render/lumen_add_fast.cpp)
#pragma once

#include "rollback_safe.h"

#include <cstdint>
#include <cstring>
#include <span>

namespace opf {
rollback::RollbackOutcome GateParentStateTestRollback(uint8_t* setDisabled, const uint8_t setPatch[5],
                                                      uint8_t* loopTest, const uint8_t loopPatch[12],
                                                      void** hudSlot, void* hudHook,
                                                      uint8_t* stubs, PRUNTIME_FUNCTION table,
                                                      bool liveExposed, const rollback::RollbackOps& ops,
                                                      bool* unwindAddFailed, bool* originalsKept);
rollback::RollbackOutcome TaskMapGuardTestRollback(std::span<const rollback::PatchSite> sites,
                                                   uint8_t* mem, PRUNTIME_FUNCTION table, int nt,
                                                   bool liveExposed, const rollback::RollbackOps& ops,
                                                   bool* unwindAddFailed, bool* originalsKept);
rollback::RollbackOutcome RtSceneKeepTestRollback(uint8_t* checkAt, const uint8_t checkPatch[8],
                                                  uint8_t* const callSites[3], const uint8_t timerPatch[3][6],
                                                  uint8_t* stub, uint8_t* data, uint8_t* slots,
                                                  bool liveExposed, const rollback::RollbackOps& ops);
rollback::RollbackOutcome StarlightLoadTestRollback(std::span<const rollback::PatchSite> sites, uint8_t* mem,
                                                    bool liveExposed, const rollback::RollbackOps& ops,
                                                    bool* originalsKept);
rollback::RollbackOutcome FlowSessionGuardTestRollback(std::span<const rollback::PatchSite> sites,
                                                       uint8_t* page, PRUNTIME_FUNCTION funcTable, DWORD tableCount,
                                                       bool liveExposed, const rollback::RollbackOps& ops,
                                                       bool* unwindAddFailed, bool* originalsKept);
rollback::RollbackOutcome LumenAddFastTestRollback(uint8_t* addIsmEntry, const uint8_t addIsmPatch[17],
                                                   uint8_t* spanAllocEntry, const uint8_t spanPatch[5],
                                                   uint8_t* mem, PRUNTIME_FUNCTION table,
                                                   bool liveExposed, const rollback::RollbackOps& ops,
                                                   bool* unwindAddFailed, bool* originalsKept);
}  // namespace opf

namespace rollback_hardening_test {

struct MockHarness {
    // Fault injection knobs (1-based call counters; 0 = disabled).
    int failCodeOnCall = 0;         // return false on Nth writeCode call
    size_t tearBytesOnFail = 0;     // if > 0, corrupt this many bytes BEFORE returning false on failed writeCode
    int failCodeSecondCall = 0;     // also return false on a second writeCode call (e.g. during restore)
    int lieCodeOnCall = 0;          // return true WITHOUT copying bytes on Nth writeCode call
    int failPtrOnCall = 0;          // return false on Nth writePointer call
    bool tearPtrOnFail = false;     // if true, store bogus pointer BEFORE returning false on failed writePointer
    int failPtrSecondCall = 0;      // also return false on a second writePointer call
    int liePtrOnCall = 0;           // return true WITHOUT storing pointer on Nth writePointer call
    bool addFnTableResult = true;
    bool delFnTableResult = true;

    // Observed call telemetry.
    int codeCalls = 0;
    int ptrCalls = 0;
    int addCalls = 0;
    int delCalls = 0;
    int freeCalls = 0;
    int tornCalls = 0;
    void* freedPtrs[8]{};
    PRUNTIME_FUNCTION lastDeletedTable = nullptr;

    void Reset()
    {
        *this = MockHarness{};
    }
};

static MockHarness g_h;

static bool MockWriteCode(void* at, std::span<const uint8_t> bytes)
{
    const int n = ++g_h.codeCalls;
    if (n == g_h.lieCodeOnCall) {
        return true;  // lie: claims success without writing target bytes
    }
    if (n == g_h.failCodeOnCall) {
        if (g_h.tearBytesOnFail > 0 && at && bytes.size() > 0) {
            const size_t tear = g_h.tearBytesOnFail < bytes.size() ? g_h.tearBytesOnFail : bytes.size();
            memcpy(at, bytes.data(), tear);
        }
        return false;
    }
    if (n == g_h.failCodeSecondCall) {
        return false;
    }
    if (at && !bytes.empty()) memcpy(at, bytes.data(), bytes.size());
    return true;
}

static bool MockWritePointer(void** slot, void* value)
{
    const int n = ++g_h.ptrCalls;
    if (n == g_h.liePtrOnCall) {
        return true;  // lie: claims success without updating slot
    }
    if (n == g_h.failPtrOnCall) {
        if (g_h.tearPtrOnFail && slot) {
            *slot = reinterpret_cast<void*>(uintptr_t{0xDEAD0000BADDCAFEull});
        }
        return false;
    }
    if (n == g_h.failPtrSecondCall) {
        return false;
    }
    if (slot) *slot = value;
    return true;
}

static BOOLEAN MockAddFnTable(PRUNTIME_FUNCTION, DWORD, DWORD64)
{
    ++g_h.addCalls;
    return g_h.addFnTableResult ? TRUE : FALSE;
}

static BOOLEAN MockDelFnTable(PRUNTIME_FUNCTION rf)
{
    ++g_h.delCalls;
    g_h.lastDeletedTable = rf;
    return g_h.delFnTableResult ? TRUE : FALSE;
}

static BOOL MockFreeCode(void* base)
{
    if (g_h.freeCalls < 8) g_h.freedPtrs[g_h.freeCalls] = base;
    ++g_h.freeCalls;
    return TRUE;
}

static void MockOnTorn(const char*, const void*, size_t, void*)
{
    ++g_h.tornCalls;
}

static opf::rollback::RollbackOps MakeMockOps()
{
    opf::rollback::RollbackOps ops{};
    ops.writeCode = &MockWriteCode;
    ops.writeCodeAtomic = &MockWriteCode;
    ops.writePointer = &MockWritePointer;
    ops.addFnTable = &MockAddFnTable;
    ops.deleteFnTable = &MockDelFnTable;
    ops.freeCode = &MockFreeCode;
    ops.onTornInstruction = &MockOnTorn;
    return ops;
}

static bool BytesEq(const void* a, const void* b, size_t n)
{
    return memcmp(a, b, n) == 0;
}

static void RunCoreHelperTests()
{
    using namespace opf::rollback;
    const RollbackOps ops = MakeMockOps();
    RUNTIME_FUNCTION fakeRf{};
    uint8_t fakeCodePage[64]{};

    // SEH-guarded SafeBytesEqual rejects null / unmapped address cleanly without crashing.
    {
        const uint8_t probe[4] = {0x90, 0x90, 0x90, 0x90};
        const bool nullOk = !SafeBytesEqual(nullptr, probe, 4);
        const bool badAddrOk = !SafeBytesEqual(reinterpret_cast<const void*>(uintptr_t{0x1000}), probe, 4);
        const bool zeroLenOk = SafeBytesEqual(nullptr, nullptr, 0);
        Check(nullOk && badAddrOk && zeroLenOk,
              "rollback core: SafeBytesEqual handles null, unmapped SEH fault, and zero-length safely");
    }

    // Test 1: Partial last write (failed final write corrupts 2 of 5 bytes before returning false) ->
    // rollback restores BOTH earlier sites AND failing last site, verifies all bytes match originals,
    // calls RtlDeleteFunctionTable, frees memory when delete returns TRUE!
    {
        g_h.Reset();
        uint8_t s0[5] = {0xE8, 0x10, 0x11, 0x12, 0x13};
        uint8_t s1[5] = {0xE8, 0x20, 0x21, 0x22, 0x23};
        uint8_t s2[5] = {0xE8, 0x30, 0x31, 0x32, 0x33};
        const uint8_t o0[5] = {0xE8, 0x10, 0x11, 0x12, 0x13};
        const uint8_t o1[5] = {0xE8, 0x20, 0x21, 0x22, 0x23};
        const uint8_t o2[5] = {0xE8, 0x30, 0x31, 0x32, 0x33};
        const uint8_t p0[5] = {0xE9, 0xA0, 0xA1, 0xA2, 0xA3};
        const uint8_t p1[5] = {0xE9, 0xB0, 0xB1, 0xB2, 0xB3};
        const uint8_t p2[5] = {0xE9, 0xC0, 0xC1, 0xC2, 0xC3};
        const PatchSite sites[3] = {
            PatchSite::MakeCode(s0, p0, 5),
            PatchSite::MakeCode(s1, p1, 5),
            PatchSite::MakeCode(s2, p2, 5),
        };
        g_h.failCodeOnCall = 3;
        g_h.tearBytesOnFail = 2;  // corrupts s2[0..1] to {0xE9, 0xC0} before returning false
        const RollbackOutcome out = ApplyPatchTransaction(sites, fakeCodePage, {&fakeRf, true}, false, "test1", ops);
        Check(!out.applied && out.failedSite == 2 && out.attemptedSites == 3 && out.allRestored &&
                  out.unrestoredSites == 0 && out.unwindDeleted && !out.unwindDeleteFailed &&
                  out.codeFreed && out.canClearOriginals &&
                  BytesEq(s0, o0, 5) && BytesEq(s1, o1, 5) && BytesEq(s2, o2, 5) &&
                  g_h.codeCalls == 6 && g_h.delCalls == 1 && g_h.freeCalls == 1 && g_h.freedPtrs[0] == fakeCodePage,
              "rollback Test 1: partial last write (2/5 torn bytes) restores all 3 sites, deletes unwind table, frees code");
    }

    // Test 2: Failed earlier restore (site 0 fails to restore) -> allRestored==false, RtlDeleteFunctionTable NOT called,
    // executable relay NOT freed, original targets NOT cleared!
    {
        g_h.Reset();
        uint8_t s0[5] = {0x48, 0x89, 0x5C, 0x24, 0x08};
        uint8_t s1[5] = {0x48, 0x83, 0xEC, 0x28, 0x90};
        const uint8_t o1[5] = {0x48, 0x83, 0xEC, 0x28, 0x90};
        const uint8_t p0[5] = {0xE9, 0x11, 0x22, 0x33, 0x44};
        const uint8_t p1[5] = {0xE9, 0x55, 0x66, 0x77, 0x88};
        const PatchSite sites[2] = {
            PatchSite::MakeCode(s0, p0, 5),
            PatchSite::MakeCode(s1, p1, 5),
        };
        g_h.failCodeOnCall = 2;       // forward site 1 fails (torn 2 bytes)
        g_h.tearBytesOnFail = 2;
        g_h.failCodeSecondCall = 4;   // call 3 restores site 1; call 4 fails to restore site 0!
        const RollbackOutcome out = ApplyPatchTransaction(sites, fakeCodePage, {&fakeRf, true}, false, "test2", ops);
        Check(!out.applied && !out.allRestored && out.unrestoredSites == 1 &&
                  !out.unwindDeleted && !out.codeFreed && !out.canClearOriginals &&
                  BytesEq(s1, o1, 5) && BytesEq(s0, p0, 5) &&
                  g_h.delCalls == 0 && g_h.freeCalls == 0,
              "rollback Test 2: failed earlier restore retains relay, skips RtlDeleteFunctionTable, keeps originals");
    }

    // Test 3: Lying write (WriteCode returns true on restore, but target bytes don't actually match originals!) ->
    // SafeBytesEqual catches mismatch, retains relay + unwind table + original targets!
    {
        g_h.Reset();
        uint8_t s0[5] = {0x40, 0x53, 0x48, 0x83, 0xEC};
        uint8_t s1[5] = {0x48, 0x8B, 0x05, 0x01, 0x02};
        const uint8_t p0[5] = {0xE9, 0x01, 0x02, 0x03, 0x04};
        const uint8_t p1[5] = {0xE9, 0x05, 0x06, 0x07, 0x08};
        const PatchSite sites[2] = {
            PatchSite::MakeCode(s0, p0, 5),
            PatchSite::MakeCode(s1, p1, 5),
        };
        g_h.failCodeOnCall = 2;  // forward site 1 fails cleanly (0 torn bytes -> SafeBytesEqual sees s1 already stock)
        g_h.lieCodeOnCall = 3;   // restore of site 0 returns TRUE without modifying s0!
        const RollbackOutcome out = ApplyPatchTransaction(sites, fakeCodePage, {&fakeRf, true}, false, "test3", ops);
        Check(!out.applied && !out.allRestored && out.unrestoredSites == 1 &&
                  !out.unwindDeleted && !out.codeFreed && !out.canClearOriginals &&
                  BytesEq(s0, p0, 5) && g_h.delCalls == 0 && g_h.freeCalls == 0,
              "rollback Test 3: lying WriteCode returning true without restoring bytes is caught by SafeBytesEqual");
    }

    // Test 4: RtlDeleteFunctionTable returns FALSE even when all bytes restored cleanly ->
    // executable memory containing RUNTIME_FUNCTION + relay is RETAINED (not freed), originals NOT cleared!
    {
        g_h.Reset();
        uint8_t s0[5] = {0xE8, 0x01, 0x02, 0x03, 0x04};
        uint8_t s1[5] = {0xE8, 0x05, 0x06, 0x07, 0x08};
        const uint8_t o0[5] = {0xE8, 0x01, 0x02, 0x03, 0x04};
        const uint8_t o1[5] = {0xE8, 0x05, 0x06, 0x07, 0x08};
        const uint8_t p0[5] = {0xE9, 0xAA, 0xBB, 0xCC, 0xDD};
        const uint8_t p1[5] = {0xE9, 0xEE, 0xFF, 0x11, 0x22};
        const PatchSite sites[2] = {
            PatchSite::MakeCode(s0, p0, 5),
            PatchSite::MakeCode(s1, p1, 5),
        };
        g_h.failCodeOnCall = 2;
        g_h.tearBytesOnFail = 3;
        g_h.delFnTableResult = false;
        const RollbackOutcome out = ApplyPatchTransaction(sites, fakeCodePage, {&fakeRf, true}, false, "test4", ops);
        Check(!out.applied && out.allRestored && out.unrestoredSites == 0 &&
                  !out.unwindDeleted && out.unwindDeleteFailed && !out.codeFreed && !out.canClearOriginals &&
                  BytesEq(s0, o0, 5) && BytesEq(s1, o1, 5) &&
                  g_h.delCalls == 1 && g_h.freeCalls == 0,
              "rollback Test 4: RtlDeleteFunctionTable FALSE retains executable memory & unwind table even after clean byte restore");
    }

    // Test 5: Clean full rollback when all bytes match originals AND RtlDeleteFunctionTable returns TRUE ->
    // succeeds cleanly and frees memory!
    {
        g_h.Reset();
        uint8_t s0[5] = {0x55, 0x48, 0x89, 0xE5, 0x90};
        void* slot = reinterpret_cast<void*>(uintptr_t{0x10002000});
        const uint8_t o0[5] = {0x55, 0x48, 0x89, 0xE5, 0x90};
        void* const origSlot = slot;
        const uint8_t p0[5] = {0xE9, 0x12, 0x34, 0x56, 0x78};
        void* const newSlot = reinterpret_cast<void*>(uintptr_t{0x30004000});
        const PatchSite sites[2] = {
            PatchSite::MakeCode(s0, p0, 5),
            PatchSite::MakePointer(&slot, newSlot),
        };
        g_h.failPtrOnCall = 1;
        g_h.tearPtrOnFail = true;
        const RollbackOutcome out = ApplyPatchTransaction(sites, fakeCodePage, {&fakeRf, true}, false, "test5", ops);
        Check(!out.applied && out.allRestored && out.unwindDeleted && out.codeFreed && out.canClearOriginals &&
                  BytesEq(s0, o0, 5) && slot == origSlot &&
                  g_h.delCalls == 1 && g_h.freeCalls == 1 && g_h.freedPtrs[0] == fakeCodePage,
              "rollback Test 5: clean full mixed code+pointer rollback verifies bytes, deletes unwind table, frees memory");
    }

    // Test 6: Already-entered / live-exposure retention flag -> retains executable memory, unwind table,
    // and original pointers permanently even when all bytes restore cleanly!
    {
        g_h.Reset();
        uint8_t s0[5] = {0xE8, 0x10, 0x20, 0x30, 0x40};
        uint8_t s1[5] = {0xE8, 0x50, 0x60, 0x70, 0x80};
        const uint8_t o0[5] = {0xE8, 0x10, 0x20, 0x30, 0x40};
        const uint8_t o1[5] = {0xE8, 0x50, 0x60, 0x70, 0x80};
        const uint8_t p0[5] = {0xE9, 0x99, 0x88, 0x77, 0x66};
        const uint8_t p1[5] = {0xE9, 0x55, 0x44, 0x33, 0x22};
        const PatchSite sites[2] = {
            PatchSite::MakeCode(s0, p0, 5),
            PatchSite::MakeCode(s1, p1, 5),
        };
        g_h.failCodeOnCall = 2;
        const RollbackOutcome out = ApplyPatchTransaction(sites, fakeCodePage, {&fakeRf, true}, /*liveExposed=*/true, "test6", ops);
        Check(!out.applied && out.allRestored && out.liveRetained &&
                  !out.unwindDeleted && !out.codeFreed && !out.canClearOriginals &&
                  BytesEq(s0, o0, 5) && BytesEq(s1, o1, 5) &&
                  g_h.delCalls == 0 && g_h.freeCalls == 0,
              "rollback Test 6: live-exposed rollback permanently retains code, unwind table, and originals even when bytes match");
    }

    // Test 7: Lying forward write (WriteCode returns true without changing bytes) -> caught immediately & rolled back!
    {
        g_h.Reset();
        uint8_t s0[5] = {0xE8, 0x01, 0x02, 0x03, 0x04};
        uint8_t s1[5] = {0xE8, 0x05, 0x06, 0x07, 0x08};
        const uint8_t o0[5] = {0xE8, 0x01, 0x02, 0x03, 0x04};
        const uint8_t o1[5] = {0xE8, 0x05, 0x06, 0x07, 0x08};
        const uint8_t p0[5] = {0xE9, 0x11, 0x12, 0x13, 0x14};
        const uint8_t p1[5] = {0xE9, 0x15, 0x16, 0x17, 0x18};
        const PatchSite sites[2] = {
            PatchSite::MakeCode(s0, p0, 5),
            PatchSite::MakeCode(s1, p1, 5),
        };
        g_h.lieCodeOnCall = 2;  // forward site 1 lies!
        const RollbackOutcome out = ApplyPatchTransaction(sites, fakeCodePage, {&fakeRf, true}, false, "test7", ops);
        Check(!out.applied && out.failedSite == 1 && out.allRestored && out.unwindDeleted && out.codeFreed &&
                  BytesEq(s0, o0, 5) && BytesEq(s1, o1, 5) && g_h.delCalls == 1 && g_h.freeCalls == 1,
              "rollback Test 7: lying forward WriteCode caught by post-write SafeBytesEqual and cleanly rolled back");
    }
}

static void RunLegacyInstallerRollbackTests()
{
    using namespace opf;
    using namespace opf::rollback;
    const RollbackOps ops = MakeMockOps();
    RUNTIME_FUNCTION fakeRf[4]{};
    uint8_t fakeStub[256]{};

    // ---- 1. GateParentState real rollback path ----
    {
        uint8_t setDis[5] = {0x48, 0x89, 0x5C, 0x24, 0x08};
        uint8_t loopT[12] = {0x41, 0xF6, 0x46, 0x0C, 0x08, 0x75, 0x06, 0x90, 0x90, 0x90, 0x90, 0x90};
        void* hudSlot = reinterpret_cast<void*>(uintptr_t{0x140006600ull});
        const uint8_t setOrig[5] = {0x48, 0x89, 0x5C, 0x24, 0x08};
        const uint8_t loopOrig[12] = {0x41, 0xF6, 0x46, 0x0C, 0x08, 0x75, 0x06, 0x90, 0x90, 0x90, 0x90, 0x90};
        void* const hudOrig = hudSlot;
        const uint8_t setPatch[5] = {0xE9, 0x11, 0x22, 0x33, 0x44};
        const uint8_t loopPatch[12] = {0xE8, 0x55, 0x66, 0x77, 0x88, 0x0F, 0x1F, 0x80, 0, 0, 0, 0};
        void* const hudHook = reinterpret_cast<void*>(uintptr_t{0x180001234ull});

        // (a) RtlAddFunctionTable fails -> strict pre-write abort: 0 EXE writes, stub freed!
        g_h.Reset();
        g_h.addFnTableResult = false;
        bool addFailed = false, origKept = true;
        RollbackOutcome out = GateParentStateTestRollback(
            setDis, setPatch, loopT, loopPatch, &hudSlot, hudHook, fakeStub, &fakeRf[0], false, ops, &addFailed, &origKept);
        Check(!out.applied && addFailed && g_h.codeCalls == 0 && g_h.ptrCalls == 0 &&
                  g_h.delCalls == 0 && g_h.freeCalls == 1 && !origKept &&
                  BytesEq(setDis, setOrig, 5) && BytesEq(loopT, loopOrig, 12) && hudSlot == hudOrig,
              "rollback [GateParentState]: RtlAddFunctionTable FALSE aborts with 0 EXE writes & frees unpublished stub");

        // (b) HUD test write fails with 3 torn bytes AND SetDisabled fails to restore -> retains stub, unwind, & originals!
        g_h.Reset();
        g_h.failCodeOnCall = 2;
        g_h.tearBytesOnFail = 3;
        g_h.failCodeSecondCall = 4;  // call 3 restores loopT, call 4 fails to restore setDis
        addFailed = false; origKept = false;
        out = GateParentStateTestRollback(
            setDis, setPatch, loopT, loopPatch, &hudSlot, hudHook, fakeStub, &fakeRf[0], false, ops, &addFailed, &origKept);
        Check(!out.applied && !addFailed && !out.allRestored && g_h.delCalls == 0 && g_h.freeCalls == 0 && origKept &&
                  BytesEq(loopT, loopOrig, 12) && BytesEq(setDis, setPatch, 5),
              "rollback [GateParentState]: incomplete restore retains stub, skips RtlDeleteFunctionTable, keeps originals");
        memcpy(setDis, setOrig, 5);

        // (c) HUD slot fails, all bytes restored cleanly, BUT RtlDeleteFunctionTable returns FALSE -> retains stub & originals!
        g_h.Reset();
        g_h.failPtrOnCall = 1;
        g_h.tearPtrOnFail = true;
        g_h.delFnTableResult = false;
        addFailed = false; origKept = false;
        out = GateParentStateTestRollback(
            setDis, setPatch, loopT, loopPatch, &hudSlot, hudHook, fakeStub, &fakeRf[0], false, ops, &addFailed, &origKept);
        Check(!out.applied && out.allRestored && out.unwindDeleteFailed &&
                  g_h.delCalls == 1 && g_h.freeCalls == 0 && origKept &&
                  BytesEq(setDis, setOrig, 5) && BytesEq(loopT, loopOrig, 12) && hudSlot == hudOrig,
              "rollback [GateParentState]: RtlDeleteFunctionTable FALSE retains stub and originals even after clean restore");

        // (d) Clean rollback with RtlDeleteFunctionTable TRUE -> restores all 3, deletes table, frees stub, clears originals!
        g_h.Reset();
        g_h.failPtrOnCall = 1;
        g_h.tearPtrOnFail = true;
        addFailed = false; origKept = true;
        out = GateParentStateTestRollback(
            setDis, setPatch, loopT, loopPatch, &hudSlot, hudHook, fakeStub, &fakeRf[0], false, ops, &addFailed, &origKept);
        Check(!out.applied && out.allRestored && out.unwindDeleted && out.codeFreed && !origKept &&
                  g_h.delCalls == 1 && g_h.freeCalls == 1 &&
                  BytesEq(setDis, setOrig, 5) && BytesEq(loopT, loopOrig, 12) && hudSlot == hudOrig,
              "rollback [GateParentState]: clean full rollback restores all 3 sites, deletes table, frees stub");
    }

    // ---- 2. TaskMapGuard real rollback path (10 sites) ----
    {
        uint8_t buf[10][5]{};
        uint8_t orig[10][5]{};
        uint8_t patch[10][5]{};
        PatchSite sites[10]{};
        auto initTaskSites = [&]() {
            for (int i = 0; i < 10; ++i) {
                for (int b = 0; b < 5; ++b) {
                    orig[i][b] = static_cast<uint8_t>(0x10 + i * 7 + b);
                    patch[i][b] = static_cast<uint8_t>(0xE0 + ((i + b) & 0x0F));
                }
                memcpy(buf[i], orig[i], 5);
                sites[i] = PatchSite::MakeCode(buf[i], patch[i], 5);
            }
        };

        // (a) RtlAddFunctionTable fails -> 0 writes, frees stub!
        initTaskSites();
        g_h.Reset();
        g_h.addFnTableResult = false;
        bool addFailed = false, origKept = true;
        RollbackOutcome out = TaskMapGuardTestRollback(sites, fakeStub, fakeRf, 6, false, ops, &addFailed, &origKept);
        Check(!out.applied && addFailed && g_h.codeCalls == 0 && g_h.delCalls == 0 && g_h.freeCalls == 1 && !origKept,
              "rollback [TaskMapGuard]: RtlAddFunctionTable FALSE aborts before any EXE write");

        // (b) Site 9 fails with 2 torn bytes -> restores site 9 AND sites 8..0, deletes table, frees stub!
        initTaskSites();
        g_h.Reset();
        g_h.failCodeOnCall = 10;
        g_h.tearBytesOnFail = 2;
        addFailed = false; origKept = true;
        out = TaskMapGuardTestRollback(sites, fakeStub, fakeRf, 6, false, ops, &addFailed, &origKept);
        bool allOrig = true;
        for (int i = 0; i < 10; ++i) allOrig = allOrig && BytesEq(buf[i], orig[i], 5);
        Check(!out.applied && out.failedSite == 9 && out.attemptedSites == 10 && out.allRestored &&
                  out.unwindDeleted && out.codeFreed && !origKept && allOrig &&
                  g_h.codeCalls == 20 && g_h.delCalls == 1 && g_h.freeCalls == 1,
              "rollback [TaskMapGuard]: torn final site 9 + earlier 9 sites all restored, verified, deregistered, freed");

        // (c) Lying restore on site 4 -> caught by SafeBytesEqual, retains stub, unwind, and g_assign!
        initTaskSites();
        g_h.Reset();
        g_h.failCodeOnCall = 10;
        g_h.tearBytesOnFail = 2;
        g_h.lieCodeOnCall = 16;  // reverse calls: 11=site9, 12=site8, 13=site7, 14=site6, 15=site5, 16=site4!
        addFailed = false; origKept = false;
        out = TaskMapGuardTestRollback(sites, fakeStub, fakeRf, 6, false, ops, &addFailed, &origKept);
        Check(!out.applied && !out.allRestored && out.unrestoredSites == 1 &&
                  g_h.delCalls == 0 && g_h.freeCalls == 0 && origKept && BytesEq(buf[4], patch[4], 5),
              "rollback [TaskMapGuard]: lying restore on site 4 caught by SafeBytesEqual; stub & unwind retained");

        // (d) RtlDeleteFunctionTable FALSE -> retains stub & g_assign!
        initTaskSites();
        g_h.Reset();
        g_h.failCodeOnCall = 5;
        g_h.delFnTableResult = false;
        addFailed = false; origKept = false;
        out = TaskMapGuardTestRollback(sites, fakeStub, fakeRf, 6, false, ops, &addFailed, &origKept);
        Check(!out.applied && out.allRestored && out.unwindDeleteFailed &&
                  g_h.delCalls == 1 && g_h.freeCalls == 0 && origKept,
              "rollback [TaskMapGuard]: RtlDeleteFunctionTable FALSE retains stub & g_assign");
    }

    // ---- 3. RtSceneKeep real rollback path (check + 3 timers + 3 allocations: stub/data/slots) ----
    {
        uint8_t checkBuf[8] = {0x77, 0x0C, 0x48, 0xD1, 0xE8, 0x48, 0x3B, 0xC8};
        const uint8_t checkOrig[8] = {0x77, 0x0C, 0x48, 0xD1, 0xE8, 0x48, 0x3B, 0xC8};
        const uint8_t checkPatch[8] = {0xE8, 0x11, 0x22, 0x33, 0x44, 0x0F, 0x1F, 0x00};
        uint8_t callBuf[3][6] = {
            {0xFF, 0x90, 0x40, 0x01, 0x00, 0x00},
            {0xFF, 0x90, 0x40, 0x01, 0x00, 0x00},
            {0xFF, 0x90, 0x40, 0x01, 0x00, 0x00},
        };
        const uint8_t callOrig[6] = {0xFF, 0x90, 0x40, 0x01, 0x00, 0x00};
        const uint8_t timerPatch[3][6] = {
            {0xFF, 0x15, 0x10, 0x00, 0x00, 0x00},
            {0xFF, 0x15, 0x20, 0x00, 0x00, 0x00},
            {0xFF, 0x15, 0x30, 0x00, 0x00, 0x00},
        };
        uint8_t* const callPtrs[3] = {callBuf[0], callBuf[1], callBuf[2]};
        uint8_t fakeData[64]{}, fakeSlots[64]{};

        // (a) Timer 2 fails with 2 torn bytes -> restores all 4 sites and frees all 3 regions!
        g_h.Reset();
        g_h.failCodeOnCall = 4;
        g_h.tearBytesOnFail = 2;
        RollbackOutcome out = RtSceneKeepTestRollback(
            checkBuf, checkPatch, callPtrs, timerPatch, fakeStub, fakeData, fakeSlots, false, ops);
        Check(!out.applied && out.allRestored && out.codeFreed && g_h.freeCalls == 3 &&
                  BytesEq(checkBuf, checkOrig, 8) && BytesEq(callBuf[0], callOrig, 6) &&
                  BytesEq(callBuf[1], callOrig, 6) && BytesEq(callBuf[2], callOrig, 6),
              "rollback [RtSceneKeep]: torn timer 2 + earlier sites verified restored; frees stub/data/slots");

        // (b) Lying restore on checkBuf -> allRestored==false, retains ALL 3 allocations!
        g_h.Reset();
        g_h.failCodeOnCall = 4;
        g_h.tearBytesOnFail = 2;
        g_h.lieCodeOnCall = 8;  // calls 5,6,7 restore callBuf[2..0], call 8 lies on checkBuf!
        out = RtSceneKeepTestRollback(
            checkBuf, checkPatch, callPtrs, timerPatch, fakeStub, fakeData, fakeSlots, false, ops);
        Check(!out.applied && !out.allRestored && !out.codeFreed && g_h.freeCalls == 0 &&
                  BytesEq(checkBuf, checkPatch, 8),
              "rollback [RtSceneKeep]: lying restore on size check caught; retains stub/data/slots");
        memcpy(checkBuf, checkOrig, 8);

        // (c) Live-exposed -> retains ALL 3 allocations even with clean byte restore!
        g_h.Reset();
        g_h.failCodeOnCall = 3;
        out = RtSceneKeepTestRollback(
            checkBuf, checkPatch, callPtrs, timerPatch, fakeStub, fakeData, fakeSlots, /*liveExposed=*/true, ops);
        Check(!out.applied && out.allRestored && out.liveRetained && !out.codeFreed && g_h.freeCalls == 0 &&
                  BytesEq(checkBuf, checkOrig, 8) && BytesEq(callBuf[0], callOrig, 6),
              "rollback [RtSceneKeep]: live-exposed rollback retains stub/data/slots permanently");
    }

    // ---- 4. StarlightLoad real rollback path (5 sites INCLUDING final shaderTrigger!) ----
    {
        uint8_t s[5][8]{};
        uint8_t orig[5][8]{};
        uint8_t patch[5][8]{};
        const size_t lens[5] = {5, 5, 5, 8, 5};
        PatchSite sites[5]{};
        auto initStarlight = [&]() {
            for (int i = 0; i < 5; ++i) {
                for (size_t b = 0; b < lens[i]; ++b) {
                    orig[i][b] = static_cast<uint8_t>(0x30 + i * 11 + b);
                    patch[i][b] = static_cast<uint8_t>(0xE9 - i + b);
                }
                memcpy(s[i], orig[i], lens[i]);
                sites[i] = PatchSite::MakeCode(s[i], patch[i], lens[i]);
            }
        };

        // (a) Final site 4 (shaderTrigger) fails with 2 torn bytes -> restores site 4 AND sites 3..0!
        initStarlight();
        g_h.Reset();
        g_h.failCodeOnCall = 5;
        g_h.tearBytesOnFail = 2;
        bool origKept = true;
        RollbackOutcome out = StarlightLoadTestRollback(sites, fakeStub, false, ops, &origKept);
        bool allOrig = true;
        for (int i = 0; i < 5; ++i) allOrig = allOrig && BytesEq(s[i], orig[i], lens[i]);
        Check(!out.applied && out.failedSite == 4 && out.attemptedSites == 5 && out.allRestored &&
                  out.codeFreed && !origKept && allOrig && g_h.freeCalls == 1,
              "rollback [StarlightLoad]: torn final shaderTrigger (site 4) + sites 0..3 restored, frees stub & clears origs");

        // (b) Final site 4 fails with 2 torn bytes AND site 4 restore fails -> retains stub & trampoline/orig pointers!
        initStarlight();
        g_h.Reset();
        g_h.failCodeOnCall = 5;
        g_h.tearBytesOnFail = 2;
        g_h.failCodeSecondCall = 6;  // restore of site 4 fails!
        origKept = false;
        out = StarlightLoadTestRollback(sites, fakeStub, false, ops, &origKept);
        Check(!out.applied && !out.allRestored && out.unrestoredSites == 1 && out.tornInstruction &&
                  g_h.tornCalls == 1 && !out.codeFreed && g_h.freeCalls == 0 && origKept,
              "rollback [StarlightLoad]: unrestored torn shaderTrigger invokes onTornInstruction and retains stub/originals");

        // (c) Live-exposed -> retains stub and trampoline/original pointers permanently!
        initStarlight();
        g_h.Reset();
        g_h.failCodeOnCall = 5;
        origKept = false;
        out = StarlightLoadTestRollback(sites, fakeStub, /*liveExposed=*/true, ops, &origKept);
        Check(!out.applied && out.allRestored && out.liveRetained && !out.codeFreed && g_h.freeCalls == 0 && origKept,
              "rollback [StarlightLoad]: live-exposed rollback retains stub and trampoline/original pointers");
    }

    // ---- 5. FlowSessionGuard real rollback path (6 code + 5 pointer sites + 4-entry unwind table) ----
    {
        uint8_t codeBuf[6][10]{};
        uint8_t codeOrig[6][10]{};
        uint8_t codePatch[6][10]{};
        void* ptrSlots[5]{};
        void* ptrOrigs[5]{};
        void* ptrNews[5]{};
        PatchSite sites[11]{};
        auto initFlow = [&]() {
            for (int i = 0; i < 6; ++i) {
                for (int b = 0; b < 6; ++b) {
                    codeOrig[i][b] = static_cast<uint8_t>(0x40 + i * 5 + b);
                    codePatch[i][b] = static_cast<uint8_t>(0xE9 - i + b);
                }
                memcpy(codeBuf[i], codeOrig[i], 6);
                sites[i] = PatchSite::MakeCode(codeBuf[i], codePatch[i], 6);
            }
            for (int i = 0; i < 5; ++i) {
                ptrOrigs[i] = reinterpret_cast<void*>(uintptr_t{0x140010000ull + static_cast<uintptr_t>(i) * 0x100});
                ptrNews[i] = reinterpret_cast<void*>(uintptr_t{0x180020000ull + static_cast<uintptr_t>(i) * 0x100});
                ptrSlots[i] = ptrOrigs[i];
                sites[6 + i] = PatchSite::MakePointer(&ptrSlots[i], ptrNews[i]);
            }
        };

        // (a) Pointer slot 4 (site 10) fails with torn ptr -> restores all 5 ptrs + 6 code sites, deletes table, frees page!
        initFlow();
        g_h.Reset();
        g_h.failPtrOnCall = 5;
        g_h.tearPtrOnFail = true;
        bool addFailed = false, origKept = true;
        RollbackOutcome out = FlowSessionGuardTestRollback(sites, fakeStub, fakeRf, 4, false, ops, &addFailed, &origKept);
        bool allOrig = true;
        for (int i = 0; i < 6; ++i) allOrig = allOrig && BytesEq(codeBuf[i], codeOrig[i], 6);
        for (int i = 0; i < 5; ++i) allOrig = allOrig && (ptrSlots[i] == ptrOrigs[i]);
        Check(!out.applied && out.failedSite == 10 && out.allRestored && out.unwindDeleted &&
                  out.codeFreed && !origKept && allOrig && g_h.delCalls == 1 && g_h.freeCalls == 1,
              "rollback [FlowSessionGuard]: all 11 mixed code+ptr sites verified restored, table deleted, page freed");

        // (b) Lying WritePointer restore on slot 0 (site 6) -> caught by SafePointerEquals, retains page & unwind table!
        initFlow();
        g_h.Reset();
        g_h.failPtrOnCall = 5;
        g_h.tearPtrOnFail = true;
        g_h.liePtrOnCall = 10;  // ptr calls 1..5 forward, 6=slot4, 7=slot3, 8=slot2, 9=slot1, 10=slot0!
        addFailed = false; origKept = false;
        out = FlowSessionGuardTestRollback(sites, fakeStub, fakeRf, 4, false, ops, &addFailed, &origKept);
        Check(!out.applied && !out.allRestored && out.unrestoredSites == 1 &&
                  g_h.delCalls == 0 && g_h.freeCalls == 0 && origKept && ptrSlots[0] == ptrNews[0],
              "rollback [FlowSessionGuard]: lying WritePointer restore caught by SafePointerEquals; page & table retained");

        // (c) RtlDeleteFunctionTable FALSE -> retains page, unwind table, & originals!
        initFlow();
        g_h.Reset();
        g_h.failPtrOnCall = 3;
        g_h.delFnTableResult = false;
        addFailed = false; origKept = false;
        out = FlowSessionGuardTestRollback(sites, fakeStub, fakeRf, 4, false, ops, &addFailed, &origKept);
        Check(!out.applied && out.allRestored && out.unwindDeleteFailed &&
                  g_h.delCalls == 1 && g_h.freeCalls == 0 && origKept,
              "rollback [FlowSessionGuard]: RtlDeleteFunctionTable FALSE retains page & originals");
    }

    // ---- 6. LumenAddFast real rollback path (17B AddIsm + 5B SpanAlloc + 2-entry unwind table) ----
    {
        uint8_t addBuf[17]{}, addOrig[17]{}, addPatch[17]{};
        uint8_t spanBuf[5]{}, spanOrig[5]{}, spanPatch[5]{};
        auto initLumen = [&]() {
            for (int i = 0; i < 17; ++i) {
                addOrig[i] = static_cast<uint8_t>(0x50 + i);
                addPatch[i] = static_cast<uint8_t>(0xA0 + i);
            }
            for (int i = 0; i < 5; ++i) {
                spanOrig[i] = static_cast<uint8_t>(0x70 + i);
                spanPatch[i] = static_cast<uint8_t>(0xE9 + i);
            }
            memcpy(addBuf, addOrig, 17);
            memcpy(spanBuf, spanOrig, 5);
        };

        // (a) SpanAlloc (site 1) fails with 2 torn bytes -> restores BOTH site 1 (5B) AND site 0 (17B), deletes table, frees stub!
        initLumen();
        g_h.Reset();
        g_h.failCodeOnCall = 2;
        g_h.tearBytesOnFail = 2;
        bool addFailed = false, origKept = true;
        RollbackOutcome out = LumenAddFastTestRollback(
            addBuf, addPatch, spanBuf, spanPatch, fakeStub, fakeRf, false, ops, &addFailed, &origKept);
        Check(!out.applied && out.failedSite == 1 && out.allRestored && out.unwindDeleted &&
                  out.codeFreed && !origKept && BytesEq(addBuf, addOrig, 17) && BytesEq(spanBuf, spanOrig, 5) &&
                  g_h.delCalls == 1 && g_h.freeCalls == 1,
              "rollback [LumenAddFast]: torn SpanAlloc + 17B AddIsm verified restored, table deleted, stub freed");

        // (b) AddIsm (site 0) fails to restore -> skips RtlDeleteFunctionTable, retains stub & originals!
        initLumen();
        g_h.Reset();
        g_h.failCodeOnCall = 2;
        g_h.tearBytesOnFail = 2;
        g_h.failCodeSecondCall = 4;  // call 3 restores spanBuf, call 4 fails on addBuf
        addFailed = false; origKept = false;
        out = LumenAddFastTestRollback(
            addBuf, addPatch, spanBuf, spanPatch, fakeStub, fakeRf, false, ops, &addFailed, &origKept);
        Check(!out.applied && !out.allRestored && out.unrestoredSites == 1 &&
                  g_h.delCalls == 0 && g_h.freeCalls == 0 && origKept && BytesEq(spanBuf, spanOrig, 5),
              "rollback [LumenAddFast]: failed 17B AddIsm restore retains stub, unwind table, & originals");

        // (c) RtlDeleteFunctionTable FALSE -> retains stub & originals!
        initLumen();
        g_h.Reset();
        g_h.failCodeOnCall = 1;
        g_h.tearBytesOnFail = 4;
        g_h.delFnTableResult = false;
        addFailed = false; origKept = false;
        out = LumenAddFastTestRollback(
            addBuf, addPatch, spanBuf, spanPatch, fakeStub, fakeRf, false, ops, &addFailed, &origKept);
        Check(!out.applied && out.allRestored && out.unwindDeleteFailed &&
                  g_h.delCalls == 1 && g_h.freeCalls == 0 && origKept && BytesEq(addBuf, addOrig, 17),
              "rollback [LumenAddFast]: RtlDeleteFunctionTable FALSE after torn site 0 restore retains stub & originals");
    }
}

}  // namespace rollback_hardening_test

inline void RunRollbackHardeningTests()
{
    rollback_hardening_test::RunCoreHelperTests();
    rollback_hardening_test::RunLegacyInstallerRollbackTests();
}
