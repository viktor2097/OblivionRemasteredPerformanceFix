// Shared verified rollback and unwind-deregistration helper for code/pointer installers.
//
// Invariants enforced for every multi-site and single-site installer:
//   1. Original bytes / pointers are snapshotted BEFORE any write is exposed.
//   2. Forward writes are checked for BOTH return status AND post-write byte/pointer equality.
//   3. On any failure at site k, rollback runs in reverse from k down to 0 (INCLUDING the failing
//      site k itself, because a failed WriteCode may have partially torn the target bytes).
//   4. Every restored site is verified byte-for-byte via SEH-guarded comparison (SafeBytesEqual /
//      SafePointerEquals); a `true` write return alone is NEVER trusted.
//   5. Executable pages, unwind tables, and original target pointers are released/cleared ONLY when:
//        - ALL attempted sites (0..k) are proven equal to their saved originals, AND
//        - the edit was NOT live-exposed to running game threads (no quiescence on live edits), AND
//        - if a Win64 unwind table was registered via RtlAddFunctionTable, RtlDeleteFunctionTable
//          returned TRUE (non-zero).
//      Under ANY uncertainty, incomplete rollback, live exposure, or failed deregistration, the
//      executable memory, unwind table, and original target pointers are retained permanently.
#pragma once

#include "common.h"

#include <intrin.h>

#include <cstdint>
#include <cstring>
#include <span>

namespace opf::rollback {

// SEH-guarded leaf helpers (no C++ objects with destructors in frame so /EHsc + __try compiles cleanly).
inline bool SafeBytesEqual(const void* at, const void* expected, size_t len) noexcept
{
    if (len == 0) return true;
    if (!at || !expected) return false;
    __try {
        return memcmp(at, expected, len) == 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

inline bool SafePointerEquals(void* const* slot, const void* expected) noexcept
{
    if (!slot) return false;
    __try {
        return *slot == expected;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

inline bool SafeCopyBytes(void* dst, const void* src, size_t len) noexcept
{
    if (len == 0) return true;
    if (!dst || !src) return false;
    __try {
        memcpy(dst, src, len);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

inline BOOLEAN DefaultAddFnTable(PRUNTIME_FUNCTION rf, DWORD count, DWORD64 base) noexcept
{
    return RtlAddFunctionTable(rf, count, base);
}

inline BOOLEAN DefaultDeleteFnTable(PRUNTIME_FUNCTION rf) noexcept
{
    return RtlDeleteFunctionTable(rf);
}

inline BOOL DefaultProtectMem(void* addr, size_t size, DWORD newProt, DWORD* oldProt) noexcept
{
    return VirtualProtect(addr, size, newProt, oldProt);
}

inline BOOL DefaultFlushCache(HANDLE proc, const void* addr, size_t size) noexcept
{
    return FlushInstructionCache(proc, addr, size);
}

inline BOOL DefaultCodeSiteProtect(void* at, size_t size, DWORD* oldProt) noexcept
{
    return CodeSiteProtect(at, size, oldProt);
}

inline bool SafeReadQword(const volatile LONG64* q, LONG64* outVal) noexcept
{
    if (!q || !outVal) return false;
    __try {
        *outVal = *q;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

inline bool SafeCasQword(volatile LONG64* q, LONG64 exchange, LONG64 comparand, LONG64* observed) noexcept
{
    if (!q || !observed) return false;
    __try {
        *observed = InterlockedCompareExchange64(q, exchange, comparand);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Terminal fail-fast policy when a failed code write leaves a site matching NEITHER its saved original
// NOR the complete target patch after reverse repair, preventing execution from resuming into torn code.
inline void DefaultOnTornInstruction(const char* tag, const void* addr, size_t len, void*) noexcept
{
    Log("[%s] FATAL: unrepairable torn code at %p (%zu bytes) after failed rollback; terminating process to prevent execution of damaged code",
        tag ? tag : "rollback", addr, len);
    TerminateProcess(GetCurrentProcess(), STATUS_IN_PAGE_ERROR);
    __fastfail(FAST_FAIL_FATAL_APP_EXIT);
}

struct RollbackOps {
    using WriteCodeFn = bool (*)(void* at, std::span<const uint8_t> bytes);
    using WritePointerFn = bool (*)(void** slot, void* value);
    using AddFnTableFn = BOOLEAN (*)(PRUNTIME_FUNCTION rf, DWORD count, DWORD64 base);
    using DeleteFnTableFn = BOOLEAN (*)(PRUNTIME_FUNCTION rf);
    using FreeCodeFn = BOOL (*)(void* base);
    using ProtectMemFn = BOOL (*)(void* addr, size_t size, DWORD newProt, DWORD* oldProt);
    using FlushCacheFn = BOOL (*)(HANDLE proc, const void* addr, size_t size);
    using CodeSiteProtectFn = BOOL (*)(void* at, size_t size, DWORD* oldProt);
    using Cas64Fn = LONG64 (*)(volatile LONG64* dst, LONG64 exchange, LONG64 comparand);
    using PostCasHookFn = void (*)(void* ctx, volatile LONG64* q);
    using OnTornInstructionFn = void (*)(const char* tag, const void* addr, size_t len, void* ctx);

    WriteCodeFn writeCode = &WriteCode;
    WriteCodeFn writeCodeAtomic = &WriteCodeAtomic;
    WritePointerFn writePointer = &WritePointer;
    AddFnTableFn addFnTable = &DefaultAddFnTable;
    DeleteFnTableFn deleteFnTable = &DefaultDeleteFnTable;
    FreeCodeFn freeCode = &FreeOwnCode;
    ProtectMemFn protectMem = &DefaultProtectMem;
    FlushCacheFn flushCache = &DefaultFlushCache;
    CodeSiteProtectFn codeSiteProtect = &DefaultCodeSiteProtect;
    Cas64Fn cas64 = nullptr;                       // optional test hook for simulating lost CAS / concurrent writers
    PostCasHookFn postCasHook = nullptr;           // optional test hook fired right after successful publish CAS, before verify
    OnTornInstructionFn onTornInstruction = nullptr; // optional test hook overriding fail-fast termination on torn code
    void* hookCtx = nullptr;
};

struct UnwindReg {
    PRUNTIME_FUNCTION table = nullptr;
    bool registered = false;
};

struct PatchSite {
    enum class Kind : uint8_t { Code, CodeAtomic, Pointer };
    static constexpr size_t kMaxBytes = 160;

    Kind kind = Kind::Code;
    void* addr = nullptr;
    void** slot = nullptr;
    uint8_t orig[kMaxBytes]{};
    uint8_t patch[kMaxBytes]{};
    size_t len = 0;
    void* origPtr = nullptr;
    void* patchPtr = nullptr;
    bool snapshotOk = false;

    static PatchSite MakeCode(void* at, const void* patchBytes, size_t n) noexcept
    {
        PatchSite s{};
        s.kind = Kind::Code;
        s.addr = at;
        s.len = n;
        if (!at || !patchBytes || n == 0 || n > kMaxBytes) return s;
        if (!SafeCopyBytes(s.orig, at, n)) return s;
        memcpy(s.patch, patchBytes, n);
        s.snapshotOk = true;
        return s;
    }

    static PatchSite MakeCode(void* at, std::span<const uint8_t> patchBytes) noexcept
    {
        return MakeCode(at, patchBytes.data(), patchBytes.size());
    }

    static PatchSite MakeCodeWithOrig(void* at, const void* origBytes, const void* patchBytes, size_t n) noexcept
    {
        PatchSite s{};
        s.kind = Kind::Code;
        s.addr = at;
        s.len = n;
        if (!at || !origBytes || !patchBytes || n == 0 || n > kMaxBytes) return s;
        memcpy(s.orig, origBytes, n);
        memcpy(s.patch, patchBytes, n);
        s.snapshotOk = true;
        return s;
    }

    static PatchSite MakeCodeAtomic(void* at, const void* patchBytes, size_t n) noexcept
    {
        PatchSite s = MakeCode(at, patchBytes, n);
        s.kind = Kind::CodeAtomic;
        return s;
    }

    static PatchSite MakeCodeAtomic(void* at, std::span<const uint8_t> patchBytes) noexcept
    {
        return MakeCodeAtomic(at, patchBytes.data(), patchBytes.size());
    }

    static PatchSite MakePointer(void** ptrSlot, void* newVal) noexcept
    {
        PatchSite s{};
        s.kind = Kind::Pointer;
        s.slot = ptrSlot;
        s.patchPtr = newVal;
        if (!ptrSlot) return s;
        if (!SafeCopyBytes(&s.origPtr, ptrSlot, sizeof(void*))) return s;
        s.snapshotOk = true;
        return s;
    }

    static PatchSite MakePointerWithOrig(void** ptrSlot, void* origVal, void* newVal) noexcept
    {
        PatchSite s{};
        s.kind = Kind::Pointer;
        s.slot = ptrSlot;
        s.origPtr = origVal;
        s.patchPtr = newVal;
        if (!ptrSlot) return s;
        s.snapshotOk = true;
        return s;
    }
};

struct RollbackOutcome {
    bool applied = false;
    bool snapshotFailed = false;
    bool allRestored = false;
    bool liveRetained = false;
    bool unwindDeleted = false;
    bool unwindDeleteFailed = false;
    bool codeFreed = false;
    bool canClearOriginals = false;
    bool lostCas = false;
    bool foreignChanged = false;
    bool tornInstruction = false;
    size_t failedSite = 0;
    size_t attemptedSites = 0;
    size_t unrestoredSites = 0;
    size_t tornSites = 0;
    size_t freeFailures = 0;
};

// Transition a newly populated private code allocation to PAGE_EXECUTE_READ and flush the instruction cache.
// Returns true ONLY when BOTH VirtualProtect and FlushInstructionCache succeed.
inline bool SealExecMemory(void* base, size_t size, const RollbackOps& ops = {},
                           const void* flushAddr = nullptr, size_t flushSize = 0) noexcept
{
    if (!base || size == 0) return false;
    const auto protFn = ops.protectMem ? ops.protectMem : &DefaultProtectMem;
    const auto flushFn = ops.flushCache ? ops.flushCache : &DefaultFlushCache;
    DWORD old = 0;
    if (protFn(base, size, PAGE_EXECUTE_READ, &old) == FALSE) return false;
    const void* const fAddr = flushAddr ? flushAddr : base;
    const size_t fSize = flushSize ? flushSize : size;
    if (flushFn(GetCurrentProcess(), fAddr, fSize) == FALSE) return false;
    return true;
}

inline bool SealExecMemoryOrFree(void* base, size_t size, const char* tag, const RollbackOps& ops = {},
                                 void* extraFree1 = nullptr, const void* flushAddr = nullptr, size_t flushSize = 0)
{
    if (SealExecMemory(base, size, ops, flushAddr, flushSize)) return true;
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    if (base) (void)freeFn(base);
    if (extraFree1) (void)freeFn(extraFree1);
    Log("[%s] SealExecMemory failed (VirtualProtect/FlushInstructionCache): aborted before any EXE write",
        tag ? tag : "rollback");
    return false;
}

inline bool RegisterUnwindOrFree(void* codeBase, PRUNTIME_FUNCTION table, DWORD entryCount,
                                 const char* tag, const RollbackOps& ops = {}, void* extraFree1 = nullptr)
{
    const auto addFn = ops.addFnTable ? ops.addFnTable : &DefaultAddFnTable;
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    if (table && entryCount > 0 && addFn(table, entryCount, reinterpret_cast<DWORD64>(codeBase)) != FALSE) {
        return true;
    }
    if (codeBase) (void)freeFn(codeBase);
    if (extraFree1) (void)freeFn(extraFree1);
    Log("[%s] RtlAddFunctionTable failed: aborted before any EXE write", tag ? tag : "rollback");
    return false;
}

inline bool VerifyAndRestoreCode(void* at, const void* origBytes, size_t len,
                                 const RollbackOps& ops = {}, bool atomic = false)
{
    if (!at || !origBytes || len == 0) return false;
    if (SafeBytesEqual(at, origBytes, len)) return true;
    const auto writeFn = atomic ? (ops.writeCodeAtomic ? ops.writeCodeAtomic : &WriteCodeAtomic)
                                : (ops.writeCode ? ops.writeCode : &WriteCode);
    const bool wrote = writeFn(at, std::span<const uint8_t>(static_cast<const uint8_t*>(origBytes), len));
    return wrote && SafeBytesEqual(at, origBytes, len);
}

inline bool VerifyAndRestorePointer(void** slot, void* origPtr, const RollbackOps& ops = {})
{
    if (!slot) return false;
    if (SafePointerEquals(slot, origPtr)) return true;
    const auto writeFn = ops.writePointer ? ops.writePointer : &WritePointer;
    const bool wrote = writeFn(slot, origPtr);
    return wrote && SafePointerEquals(slot, origPtr);
}

inline bool VerifyAndRestoreSite(const PatchSite& site, const RollbackOps& ops = {})
{
    if (!site.snapshotOk) return false;
    if (site.kind == PatchSite::Kind::Pointer) {
        return VerifyAndRestorePointer(site.slot, site.origPtr, ops);
    }
    return VerifyAndRestoreCode(site.addr, site.orig, site.len, ops, site.kind == PatchSite::Kind::CodeAtomic);
}

inline bool SafeDeregisterAndFree(void* codeBase, bool allRestored, bool liveExposed, UnwindReg unwind,
                                  RollbackOutcome* out, const RollbackOps& ops = {}, const char* tag = "rollback",
                                  void* extraBase1 = nullptr, void* extraBase2 = nullptr)
{
    const char* const logTag = tag ? tag : "rollback";
    const auto delFn = ops.deleteFnTable ? ops.deleteFnTable : &DefaultDeleteFnTable;
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;

    if (out) {
        out->allRestored = allRestored;
        out->liveRetained = false;
        out->unwindDeleted = false;
        out->unwindDeleteFailed = false;
        out->codeFreed = false;
        out->canClearOriginals = false;
    }

    if (!allRestored) {
        if (codeBase)
            Log("[%s] rollback incomplete; retaining executable memory %p%s and original targets permanently",
                logTag, codeBase, unwind.registered ? ", unwind table," : "");
        else
            Log("[%s] rollback incomplete; target bytes could not be proven restored (retaining original targets)", logTag);
        return false;
    }
    if (liveExposed) {
        if (out) out->liveRetained = true;
        if (codeBase)
            Log("[%s] live-exposed rollback; retaining executable memory %p%s and original targets permanently (no quiescence)",
                logTag, codeBase, unwind.registered ? ", unwind table," : "");
        else
            Log("[%s] live-exposed rollback; retaining original targets permanently (no quiescence)", logTag);
        return false;
    }
    if (unwind.registered && unwind.table != nullptr) {
        if (delFn(unwind.table) == FALSE) {
            if (out) out->unwindDeleteFailed = true;
            Log("[%s] RtlDeleteFunctionTable failed during rollback; retaining executable memory %p, unwind table, and original targets permanently",
                logTag, codeBase);
            return false;
        }
        if (out) out->unwindDeleted = true;
    }

    bool anyAttempted = false;
    size_t freeFails = 0;
    if (codeBase) {
        anyAttempted = true;
        if (freeFn(codeBase) == FALSE) ++freeFails;
    }
    if (extraBase1) {
        anyAttempted = true;
        if (freeFn(extraBase1) == FALSE) ++freeFails;
    }
    if (extraBase2) {
        anyAttempted = true;
        if (freeFn(extraBase2) == FALSE) ++freeFails;
    }
    if (out) {
        out->freeFailures = freeFails;
        out->codeFreed = anyAttempted && (freeFails == 0);
        out->canClearOriginals = true;
    }
    return true;
}

// Atomically restore all `len` bytes of an instruction contained in ONE aligned 8-byte qword, comparing EVERY
// instruction byte [0..len-1] against `expectedInstalled` so a foreign writer's change (even to bytes that matched
// the original during install) is NEVER mixed or overwritten. Preserves unrelated adjacent bytes in the same qword,
// and requires BOTH protection restoration and instruction-cache flush to succeed.
inline bool TryRestoreOwnedAtomicFull(volatile LONG64* q, uintptr_t addr, size_t len,
                                      const uint8_t* expectedInstalled, const uint8_t* origBytes,
                                      const RollbackOps& ops, bool* foreignSaw = nullptr)
{
    if (foreignSaw) *foreignSaw = false;
    const uintptr_t qword = reinterpret_cast<uintptr_t>(q);
    if (!q || !expectedInstalled || !origBytes || len == 0 || len > 8 || addr < qword || addr + len > qword + 8) {
        return false;
    }
    const size_t off = addr - qword;
    const auto protFn = ops.protectMem ? ops.protectMem : &DefaultProtectMem;
    const auto flushFn = ops.flushCache ? ops.flushCache : &DefaultFlushCache;

    DWORD old = 0;
    if (protFn(const_cast<LONG64*>(q), 8, PAGE_EXECUTE_READWRITE, &old) == FALSE) return false;
    bool restored = false;
    for (int attempt = 0; attempt < 4 && !restored; ++attempt) {
        LONG64 cur = 0;
        if (!SafeReadQword(q, &cur)) break;
        const auto* const curBytes = reinterpret_cast<const uint8_t*>(&cur);
        // Verify EVERY byte of our installed instruction is still present; if another writer changed ANY byte, hands off.
        bool stillOurs = true;
        for (size_t i = 0; i < len; ++i) {
            if (curBytes[off + i] != expectedInstalled[i]) {
                stillOurs = false;
                break;
            }
        }
        if (!stillOurs) {
            if (foreignSaw) *foreignSaw = true;
            break;
        }
        LONG64 want = cur;
        auto* const wantBytes = reinterpret_cast<uint8_t*>(&want);
        for (size_t i = 0; i < len; ++i) {
            wantBytes[off + i] = origBytes[i];
        }
        LONG64 obs = 0;
        bool casRan = false;
        if (ops.cas64) {
            obs = ops.cas64(q, want, cur);
            casRan = true;
        } else {
            casRan = SafeCasQword(q, want, cur, &obs);
        }
        if (!casRan) break;
        if (obs == cur) {
            restored = true;
            break;
        }
        // Lost restore CAS: check on next iteration whether an unrelated byte changed (retry) or our instruction changed (stop).
    }
    const BOOL protRestoreOk = protFn(const_cast<LONG64*>(q), 8, old, &old);
    const BOOL flushOk = flushFn(GetCurrentProcess(), const_cast<LONG64*>(q), 8);
    return restored && protRestoreOk != FALSE && flushOk != FALSE;
}

inline RollbackOutcome ApplyPatchTransaction(std::span<const PatchSite> sites, void* codeBase, UnwindReg unwind,
                                             bool liveExposed, const char* tag, const RollbackOps& ops = {},
                                             void* extraBase1 = nullptr, void* extraBase2 = nullptr);

// Single-site atomic/live-safe code patcher:
//   - Requires the COMPLETE instruction [addr .. addr + len - 1] to fit in ONE aligned 8-byte qword for any live edit;
//     straddling instructions are refused cleanly while live before any write.
//   - Compares EVERY instruction byte [0..len-1] against origExpected before CAS and against insn before owned rollback
//     so a concurrent writer's bytes can NEVER be mixed with ours.
//   - On a lost CAS: NEVER touches EXE bytes, frees unpublished codeBase, sets lostCas=true and canClearOriginals=true.
//   - On a live owned post-publish failure: restores ONLY via full-instruction atomic CAS within the aligned qword
//     (preserving unrelated bytes), NEVER falls back to non-atomic WriteCode, checks protection restore & icache flush,
//     and retains dependencies permanently whenever liveExposed is true or another writer won the site.
inline RollbackOutcome CommitSingleSiteAtomic(void* at, const uint8_t* origExpected, const uint8_t* insn, size_t len,
                                              bool beforeGameCode, void* codeBase, UnwindReg unwind, const char* tag,
                                              const RollbackOps& ops = {}, void* extraBase1 = nullptr)
{
    RollbackOutcome out{};
    if (!at || !origExpected || !insn || len == 0 || len > 8) {
        out.snapshotFailed = true;
        SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
        return out;
    }

    if (memcmp(origExpected, insn, len) == 0) {
        if (SafeBytesEqual(at, insn, len)) {
            out.applied = true;
            return out;
        }
        out.foreignChanged = true;
        SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
        return out;
    }

    const uintptr_t addr = reinterpret_cast<uintptr_t>(at);
    const uintptr_t qword = addr & ~uintptr_t{7};
    const bool fullInOneQword = (qword == ((addr + len - 1) & ~uintptr_t{7}));
    const bool liveExposed = !beforeGameCode;

    if (fullInOneQword) {
        auto* const q = reinterpret_cast<volatile LONG64*>(qword);
        const size_t off = addr - qword;
        const auto siteProtFn = ops.codeSiteProtect ? ops.codeSiteProtect : &DefaultCodeSiteProtect;
        const auto protFn = ops.protectMem ? ops.protectMem : &DefaultProtectMem;
        const auto flushFn = ops.flushCache ? ops.flushCache : &DefaultFlushCache;

        DWORD old = 0;
        if (siteProtFn(reinterpret_cast<void*>(qword), 8, &old) == FALSE) {
            // Never published: leave EXE untouched and reclaim unpublished memory.
            SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
            return out;
        }

        LONG64 before = 0;
        if (!SafeReadQword(q, &before)) {
            (void)protFn(reinterpret_cast<void*>(qword), 8, old, &old);
            out.snapshotFailed = true;
            SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
            return out;
        }

        // Pre-CAS full-instruction ownership check: EVERY byte [0..len-1] must still equal origExpected.
        const auto* const beforeBytes = reinterpret_cast<const uint8_t*>(&before);
        bool matchesOrig = true;
        for (size_t i = 0; i < len; ++i) {
            if (beforeBytes[off + i] != origExpected[i]) {
                matchesOrig = false;
                break;
            }
        }
        if (!matchesOrig) {
            (void)protFn(reinterpret_cast<void*>(qword), 8, old, &old);
            out.lostCas = true;
            out.foreignChanged = true;
            SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
            return out;
        }

        LONG64 after = before;
        auto* const afterBytes = reinterpret_cast<uint8_t*>(&after);
        for (size_t i = 0; i < len; ++i) {
            afterBytes[off + i] = insn[i];
        }

        LONG64 observed = 0;
        bool casRan = false;
        if (ops.cas64) {
            observed = ops.cas64(q, after, before);
            casRan = true;
        } else {
            casRan = SafeCasQword(q, after, before, &observed);
        }
        const BOOL protRestoreOk = protFn(reinterpret_cast<void*>(qword), 8, old, &old);
        const BOOL flushOk = flushFn(GetCurrentProcess(), reinterpret_cast<void*>(qword), 8);

        if (!casRan || observed != before) {
            // LOST CAS: we published NOTHING. NEVER rewrite EXE bytes; reclaim our unpublished stub cleanly.
            out.lostCas = true;
            out.foreignChanged = true;
            SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
            return out;
        }

        // Test hook to simulate another writer overwriting the site right after our CAS published, before readback.
        if (ops.postCasHook) ops.postCasHook(ops.hookCtx, q);

        out.attemptedSites = 1;
        if (protRestoreOk != FALSE && flushOk != FALSE && SafeBytesEqual(at, insn, len)) {
            out.applied = true;
            return out;
        }

        // We published, then verification, protection restore, or cache flush failed. Attempt ONLY an owned atomic
        // restore comparing ALL `len` bytes against `insn` so a concurrent writer's bytes are NEVER mixed/overwritten.
        bool foreign = false;
        const bool restored = TryRestoreOwnedAtomicFull(q, addr, len, insn, origExpected, ops, &foreign);
        out.foreignChanged = foreign;
        out.allRestored = restored && SafeBytesEqual(at, origExpected, len);
        out.unrestoredSites = out.allRestored ? 0u : 1u;
        SafeDeregisterAndFree(codeBase, out.allRestored, liveExposed, unwind, &out, ops, tag, extraBase1);
        return out;
    }

    // Complete instruction straddles two qwords: refuse while live (never perform non-atomic live patch).
    if (!beforeGameCode) {
        SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
        return out;
    }

    if (!SafeBytesEqual(at, origExpected, len)) {
        out.foreignChanged = true;
        SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag, extraBase1);
        return out;
    }

    const PatchSite site = PatchSite::MakeCodeWithOrig(at, origExpected, insn, len);
    return ApplyPatchTransaction(std::span<const PatchSite>(&site, 1), codeBase, unwind, /*liveExposed=*/false, tag, ops, extraBase1);
}

inline RollbackOutcome ApplyPatchTransaction(std::span<const PatchSite> sites, void* codeBase, UnwindReg unwind,
                                             bool liveExposed, const char* tag, const RollbackOps& ops,
                                             void* extraBase1, void* extraBase2)
{
    RollbackOutcome out{};
    const auto writeCodeFn = ops.writeCode ? ops.writeCode : &WriteCode;
    const auto writeAtomicFn = ops.writeCodeAtomic ? ops.writeCodeAtomic : &WriteCodeAtomic;
    const auto writePtrFn = ops.writePointer ? ops.writePointer : &WritePointer;

    for (size_t i = 0; i < sites.size(); ++i) {
        if (!sites[i].snapshotOk) {
            out.snapshotFailed = true;
            out.failedSite = i;
            out.attemptedSites = 0;
            SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, unwind, &out, ops, tag,
                                  extraBase1, extraBase2);
            return out;
        }
    }

    size_t patched = 0;
    for (; patched < sites.size(); ++patched) {
        const PatchSite& s = sites[patched];
        bool ok = false;
        if (s.kind == PatchSite::Kind::Pointer) {
            ok = writePtrFn(s.slot, s.patchPtr) && SafePointerEquals(s.slot, s.patchPtr);
        } else if (s.kind == PatchSite::Kind::CodeAtomic) {
            ok = writeAtomicFn(s.addr, std::span<const uint8_t>(s.patch, s.len)) &&
                 SafeBytesEqual(s.addr, s.patch, s.len);
        } else {
            ok = writeCodeFn(s.addr, std::span<const uint8_t>(s.patch, s.len)) &&
                 SafeBytesEqual(s.addr, s.patch, s.len);
        }
        if (!ok) break;
    }

    if (patched == sites.size()) {
        out.applied = true;
        out.attemptedSites = sites.size();
        return out;
    }

    out.failedSite = patched;
    out.attemptedSites = patched + 1;  // always include the failing site itself in case of partial write
    size_t unrestored = 0;
    for (size_t rev = out.attemptedSites; rev > 0; --rev) {
        const size_t idx = rev - 1;
        if (!VerifyAndRestoreSite(sites[idx], ops)) {
            ++unrestored;
        }
    }
    out.unrestoredSites = unrestored;
    out.allRestored = (unrestored == 0);

    SafeDeregisterAndFree(codeBase, out.allRestored, liveExposed, unwind, &out, ops, tag, extraBase1, extraBase2);

    // Final executable-image verification: every attempted code site MUST equal either the complete saved original
    // or the complete verified patch image. If ANY code site remains torn after repair, invoke the terminal handler
    // so execution can never resume into damaged instructions.
    if (unrestored > 0) {
        size_t tornCount = 0;
        const void* firstTornAddr = nullptr;
        size_t firstTornLen = 0;
        for (size_t idx = 0; idx < out.attemptedSites; ++idx) {
            const PatchSite& s = sites[idx];
            if (s.kind == PatchSite::Kind::Pointer) continue;
            if (!SafeBytesEqual(s.addr, s.orig, s.len) && !SafeBytesEqual(s.addr, s.patch, s.len)) {
                if (tornCount == 0) {
                    firstTornAddr = s.addr;
                    firstTornLen = s.len;
                }
                ++tornCount;
            }
        }
        if (tornCount > 0) {
            out.tornSites = tornCount;
            out.tornInstruction = true;
            const auto tornFn = ops.onTornInstruction ? ops.onTornInstruction : &DefaultOnTornInstruction;
            tornFn(tag, firstTornAddr, firstTornLen, ops.hookCtx);
        }
    }
    return out;
}

// Helper for callers that already executed a single write attempt and need verified rollback + unwind-gated free.
// On liveExposed non-pointer code sites, refuses non-atomic WriteCode restoration to prevent overwriting another writer.
inline RollbackOutcome HandleSingleSiteFailure(const PatchSite& site, void* codeBase, UnwindReg unwind,
                                               bool liveExposed, const char* tag, const RollbackOps& ops = {},
                                               void* extraBase1 = nullptr, void* extraBase2 = nullptr)
{
    RollbackOutcome out{};
    out.failedSite = 0;
    out.attemptedSites = 1;
    bool clean = false;
    if (liveExposed && site.kind == PatchSite::Kind::Code) {
        clean = site.snapshotOk && SafeBytesEqual(site.addr, site.orig, site.len);
    } else {
        clean = VerifyAndRestoreSite(site, ops);
    }
    out.unrestoredSites = clean ? 0u : 1u;
    out.allRestored = clean;
    SafeDeregisterAndFree(codeBase, clean, liveExposed, unwind, &out, ops, tag, extraBase1, extraBase2);
    if (!clean && site.kind != PatchSite::Kind::Pointer && site.snapshotOk &&
        !SafeBytesEqual(site.addr, site.orig, site.len) && !SafeBytesEqual(site.addr, site.patch, site.len)) {
        out.tornSites = 1;
        out.tornInstruction = true;
        const auto tornFn = ops.onTornInstruction ? ops.onTornInstruction : &DefaultOnTornInstruction;
        tornFn(tag, site.addr, site.len, ops.hookCtx);
    }
    return out;
}

}  // namespace opf::rollback
