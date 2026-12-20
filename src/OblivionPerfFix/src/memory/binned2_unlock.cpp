// Binned2Unlock: fixes three stock UE 5.3 FMallocBinned2 mutex-held-across-OS-syscall bugs.
//
// In UE 5.3's FMallocBinned2, a single global CRITICAL_SECTION (this + 0xC88) guards both small-pool tables
// and FCachedOSPageAllocator. FCachedOSPageAllocator::AllocateImpl / FreeImpl accept an optional Mutex pointer
// so they can LeaveCriticalSection before VirtualAlloc / VirtualFree and re-EnterCriticalSection afterward.
// Three stock UE 5.3 paths bypass this unlock, freezing GameThread, RenderThread, OblivionThread, Chaos
// physics workers, and helper threads simultaneously during OS page allocation/free:
//
// 1. AllocateImpl OOM live-count repair (exe+0xDF1B6B / 0xDF1B75 cave) &
//    FMallocBinned2::ReallocExternal (large -> large, exe+0xE0CBCA) — PAIRED & ACTIVE:
//    FCachedOSPageAllocator::AllocateImpl (exe+0xDF1AE0) snapshots FreedPageBlocks end in RSI (exe+0xDF1B15)
//    BEFORE releasing Mutex at exe+0xDF1B41, and on OS allocation failure (OOM) enters an unconditional do-while
//    flush loop (exe+0xDF1B80..9A) up to stale RSI without reloading FreedPageBlocksNum. If another thread
//    drains the cache during the unlocked window, OOM recovery can free a live block.
//    Fix (i) redirects the OOM branch (0xDF1B6B: je 0xDF1B75 -> near stub) to reload live count from
//    *([rsp+0x58]), jump straight to 0xDF1B9C when zero, clamp >128 to 128 (physical 0x800B array), and recompute
//    RSI = RBX + liveCount*16 before entering 0xDF1B80.
//    Fix (ii) — installed ONLY AFTER Fix (i) succeeds — reorders the 30 bytes at 0xE0CBCA so LeaveCriticalSection
//    runs before MallocExternalLarge (matching the adjacent large->small branch at 0xE0CBAA).
//
// 2. FMallocBinned2::MallocExternalSmall (exe+0xE0C15B) — PAIRED & ACTIVE:
//    Installed ONLY AFTER Fix (i) AllocateImpl OOM live-count repair succeeds.
//    Verified directly on shipping PE 19115871:
//    - All 4 callers of 0xE0BFF0 (0xE0BE73, 0xE0CA60, 0xE0CAB9, 0xE0CBC0; 0 indirect VA refs) have Mutex depth = 0.
//    - rbx = this + 0xC88 (&Mutex) from 0xE0C0E4 is untouched through 0xE0C15B.
//    - After AllocateImpl returns with Mutex re-acquired, 0xE0C1DD and 0xE0C1ED reload pool list head [r14] fresh
//      before linking the newly created 64 KiB pool (no stale list/pool pointer survives across 0xE0C17F).
//    Fix: replace `mov qword ptr [rsp+38h], 0` (9B at 0xE0C15B) with `mov [rsp+38h], rbx` + 4-byte NOP so fresh
//    64 KiB small-pool misses run unlocked through AllocateImpl's 0xDF1B4A path and our protected 64 KiB OsPageCache floor.
//
// 3. FMallocBinned2::FreeBundles (exe+0xE0AB40..0xE0AB6C, 45 bytes) — ACTIVE & VERIFIED CLEAN:
//    Called only under Mutex (RecursionCount = 1 across both callers: FlushCurrentThreadCache and FreeExternal).
//    When a 64 KB small pool becomes empty (already unlinked and marked 0x3941), FreeBundles passes
//    Mutex = nullptr ([rsp+40h] = 0) to FCachedOSPageAllocator::FreeImpl, holding Mutex across BinnedFreeToOS
//    on cache eviction (whereas FreeExternal passes &Mutex). FreeImpl (exe+0xDF6E46/0xDF6E6D) reloads live
//    count after reacquisition — verified safe.
//    Fix: reorder the 45-byte argument setup and compute `add rax, 10h` (r13 + 0x478 + 0x800 + 0x10 = r13 + 0xC88
//    = &Mutex) into [rsp+40h]. After FreeImpl returns with Mutex re-acquired, FreeBundles resumes only with
//    thread-private bundle pointers (rbp, [rsp+90h]) and immutable table/allocator pointers (r13, r15, r12d).
//
// Installed only in DllMain (LoadStage::InDllMain) before any game code or threads execute.
#include "common.h"
#include "../core/rollback_safe.h"

#include <cstring>

namespace opf {
namespace {

// Site 1: FMallocBinned2::ReallocExternal large->small (0xE0CBAA) immediately followed by large->large (0xE0CBCA).
constexpr char kReallocPat[] =
    "48 8D 8E 88 0C 00 00 "          // +00: lea rcx, [rsi+0C88h]
    "FF 15 ?? ?? ?? ?? "             // +07: call [LeaveCriticalSection]
    "44 8B C5 48 8B D3 48 8B CE "    // +0D: mov r8d,ebp; mov rdx,rbx; mov rcx,rsi
    "E8 ?? ?? ?? ?? "                // +16: call MallocExternalSmall
    "48 8B E8 EB 1E "                // +1B: mov rbp,rax; jmp +1Eh
    "44 8B C5 48 8B D3 48 8B CE "    // +20: mov r8d,ebp; mov rdx,rbx; mov rcx,rsi  <-- patch start (30B)
    "E8 ?? ?? ?? ?? "                // +29: call MallocExternalLarge
    "48 8D 8E 88 0C 00 00 "          // +2E: lea rcx, [rsi+0C88h]
    "48 8B E8 "                      // +35: mov rbp, rax
    "FF 15 ?? ?? ?? ?? "             // +38: call [LeaveCriticalSection]             <-- patch end (+3E)
    "49 3B DE";                      // +3E: cmp rbx, r14

constexpr size_t kReallocPatchOff = 0x20;
constexpr size_t kReallocPatchLen = 30;

// Site 2: FMallocBinned2::MallocExternalSmall AllocateImpl call setup (0xE0C138).
constexpr char kMallocSmallPat[] =
    "48 8D 8D 78 04 00 00 "          // +00: lea rcx, [rbp+478h]
    "45 8B 6E 10 "                   // +07: mov r13d, [r14+10h]
    "4C 8D 81 08 08 00 00 "          // +0B: lea r8, [rcx+808h]
    "41 8B 10 "                      // +12: mov edx, [r8]
    "48 8D 81 00 08 00 00 "          // +15: lea rax, [rcx+800h]
    "48 C1 E2 04 "                   // +1C: shl rdx, 4
    "4C 8B C9 "                      // +20: mov r9, rcx
    "48 C7 44 24 38 00 00 00 00 "    // +23: mov qword ptr [rsp+38h], 0  <-- patch (9B)
    "48 03 D1 "                      // +2C: add rdx, rcx
    "48 89 44 24 30 "                // +2F: mov [rsp+30h], rax
    "4C 89 44 24 28 "                // +34: mov [rsp+28h], r8
    "41 B8 00 00 00 04 "             // +39: mov r8d, 4000000h
    "48 89 54 24 20 "                // +3F: mov [rsp+20h], rdx
    "41 8B D7 "                      // +44: mov edx, r15d
    "E8 ?? ?? ?? ??";                // +47: call AllocateImpl

// Preceding lock acquisition at MallocExternalSmall (0xE0C0E4 = site2 - 0x54) verifying rbx == rbp + 0xC88.
constexpr char kMallocSmallPre[] =
    "48 8D 9D 88 0C 00 00 "          // lea rbx, [rbp+0C88h]
    "48 89 BC 24 90 00 00 00 "       // mov [rsp+90h], rdi
    "48 8B CB "                      // mov rcx, rbx
    "4C 89 74 24 58 "                // mov [rsp+58h], r14
    "4C 89 7C 24 50 "                // mov [rsp+50h], r15
    "48 89 5C 24 40 "                // mov [rsp+40h], rbx
    "FF 15 ?? ?? ?? ??";             // call [EnterCriticalSection]

// Intermediate instructions between EnterCriticalSection (0xE0C10B) and AllocateImpl setup (0xE0C138): rbx untouched.
constexpr char kMallocSmallMid[] =
    "4B 8D 04 64 "                   // +00: lea rax, [r12+r12*2]
    "4D 8B FC "                      // +04: mov r15, r12
    "4C 8D 75 28 "                   // +07: lea r14, [rbp+28h]
    "41 B9 17 F3 00 00 "             // +0B: mov r9d, 0F317h
    "49 8B 3C C6 "                   // +11: mov rdi, [r14+rax*8]
    "4D 8D 34 C6 "                   // +15: lea r14, [r14+rax*8]
    "48 85 FF "                      // +19: test rdi, rdi
    "74 08 "                         // +1C: je +8 (0xE0C131)
    "0F B7 07 "                      // +1E: movzx eax, word ptr [rdi]
    "E9 ?? ?? ?? ?? "                // +21: jmp 0xE0C20A
    "44 8B 3D ?? ?? ?? ??";          // +26: mov r15d, [OsAllocationGranularity]

// Post-AllocateImpl pool list head reloads at 0xE0C1DD (h2 + 0xA5): both loads reload [r14] fresh after re-acquire.
constexpr char kMallocSmallPost[] =
    "49 8B 06 "                      // +00: mov rax, [r14]   (0xE0C1DD)
    "48 8D 4F 10 "                   // +03: lea rcx, [rdi+10h]
    "48 85 C0 "                      // +07: test rax, rax
    "74 04 "                         // +0A: je +4 (0xE0C1ED)
    "48 89 48 18 "                   // +0C: mov [rax+18h], rcx
    "49 8B 06";                      // +10: mov rax, [r14]   (0xE0C1ED)

constexpr size_t kMallocSmallPreOff = 0x54;
constexpr size_t kMallocSmallMidOff = 0x2D;
constexpr size_t kMallocSmallPostOff = 0xA5;
constexpr size_t kMallocSmallPatchOff = 0x23;
constexpr size_t kMallocSmallPatchLen = 9;

// Site 3: FMallocBinned2::FreeBundles FreeImpl call setup (0xE0AB3B).
constexpr char kFreeBundlesPat[] =
    "C6 44 24 48 00 "                // +00: mov byte ptr [rsp+48h], 0
    "48 C7 44 24 40 00 00 00 00 "    // +05: mov qword ptr [rsp+40h], 0  <-- patch start (45B)
    "48 89 01 "                      // +0E: mov [rcx], rax
    "49 8D 8D 78 04 00 00 "          // +11: lea rcx, [r13+478h]
    "44 8B 05 ?? ?? ?? ?? "          // +18: mov r8d, [OsAllocationGranularity]
    "4C 8D 89 08 08 00 00 "          // +1F: lea r9, [rcx+808h]
    "48 8D 81 00 08 00 00 "          // +26: lea rax, [rcx+800h]
    "48 89 44 24 38 "                // +2D: mov [rsp+38h], rax          <-- patch end (+32)
    "4C 89 4C 24 30 "                // +32: mov [rsp+30h], r9
    "41 B9 40 00 00 00 "             // +37: mov r9d, 40h
    "48 89 4C 24 28 "                // +3D: mov [rsp+28h], rcx
    "C7 44 24 20 00 00 00 04 "       // +42: mov dword ptr [rsp+20h], 4000000h
    "E8 ?? ?? ?? ??";                // +4A: call FreeImpl

constexpr size_t kFreeBundlesPatchOff = 0x05;
constexpr size_t kFreeBundlesPatchLen = 45;

// Verify AllocateImpl prologue (push r14; sub rsp, 20h -> arg6 &FreedPageBlocksNum at [rsp+58h]) and stale-Last load.
constexpr char kAllocateImplPrologue[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 48 89 7C 24 20 41 56 48 83 EC 20 "
    "4C 8B 74 24 68 49 8B D9 41 8B C0 48 8B EA 48 C1 E8 02 48 3B D0 0F 87 ?? ?? ?? ?? "
    "48 8B 74 24 50";

// Verify AllocateImpl has the expected Mutex leave/call/enter block (+0x59 from entry).
constexpr char kAllocateImplUnlock[] =
    "4D 85 F6 74 1F 49 8B CE FF 15 ?? ?? ?? ?? 48 8B CD E8 ?? ?? ?? ?? 49 8B CE 48 8B F8 FF 15 ?? ?? ?? ??";

// Verify AllocateImpl OOM check, 11-byte padding cave, do-while flush loop, and [rsp+58h]/[rsp+60h] zero stores (+0x88).
constexpr char kAllocateImplOom[] =
    "48 85 FF "                              // +00: test rdi, rdi          (0xDF1B68)
    "74 13 "                                 // +03: je 0xDF1B80            (0xDF1B6B)
    "48 8B C7 "                              // +05: mov rax, rdi           (0xDF1B6D)
    "E9 ?? ?? ?? ?? "                        // +08: jmp epilogue           (0xDF1B70)
    "66 66 66 0F 1F 84 00 00 00 00 00 "      // +0D: 11-byte nop cave       (0xDF1B75)
    "48 8B 53 08 "                           // +18: mov rdx, [rbx+8]       (0xDF1B80) loopHead
    "48 8B 0B "                              // +1C: mov rcx, [rbx]         (0xDF1B84)
    "E8 ?? ?? ?? ?? "                        // +1F: call BinnedFreeToOS    (0xDF1B87)
    "48 89 3B "                              // +24: mov [rbx], rdi         (0xDF1B8C)
    "48 89 7B 08 "                           // +27: mov [rbx+8], rdi       (0xDF1B8F)
    "48 83 C3 10 "                           // +2B: add rbx, 10h           (0xDF1B93)
    "48 3B DE "                              // +2F: cmp rbx, rsi           (0xDF1B97)
    "75 E4 "                                 // +32: jne 0xDF1B80           (0xDF1B9A)
    "48 8B 44 24 58 "                        // +34: mov rax, [rsp+58h]     (0xDF1B9C) zeroStore
    "89 38 "                                 // +39: mov [rax], edi         (0xDF1BA1)
    "48 8B 44 24 60 "                        // +3B: mov rax, [rsp+60h]     (0xDF1BA3)
    "48 89 38";                              // +40: mov [rax], rdi         (0xDF1BA8)

constexpr size_t kOomOffsetInAllocImpl = 0x88;
constexpr size_t kOomJeOff = 0x03;
constexpr size_t kOomCaveOff = 0x0D;
constexpr size_t kOomLoopOff = 0x18;
constexpr size_t kOomFreeCallOff = 0x1F;
constexpr size_t kOomZeroStoreOff = 0x34;
constexpr size_t kOomStubLen = 40;
constexpr size_t kOomStubRuntimeFnOff = 0x30;
constexpr size_t kOomStubUnwindInfoOff = 0x40;
constexpr size_t kOomStubRegionSize = 0x80;  // 128B: 40B stub + 8B CC + 12B RUNTIME_FUNCTION + 4B CC + 24B UNWIND_INFO + CC
constexpr uint8_t kOomOrigJe[2] = {0x74, 0x13};
constexpr uint8_t kOomOrigCave[11] = {0x66, 0x66, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00};

// Exact Win64 UNWIND_INFO mirroring AllocateImpl (exe+0xDF1AE0..0xDF1C50, unwind RVA 0x882090C) with Version=2,
// SizeOfProlog=0, and CodeOffset=0 because 0xDF1B75 jumps (not calls) into this external 40-byte stub with
// AllocateImpl's frame live:
//   prologue: mov [rsp+08/10/18/20], rbx/rbp/rsi/rdi; push r14; sub rsp, 20h
//   live stack: [RSP+20]=R14, [RSP+28]=caller RIP, [RSP+30]=RBX, [RSP+38]=RBP, [RSP+40]=RSI, [RSP+48]=RDI.
// Version=2 (with zero UWOP_EPILOG records) is required so RtlVirtualUnwind does NOT apply Version 1's heuristic
// epilog scanner to stub+0x23 (`E9 rel32` jumping back to EXE 0xDF1B80 outside [0, 40)), which would otherwise
// misclassify the final jump as a tail-call epilog and skip frame unwinding.
// Unwind codes run in array order: SAVE_NONVOL reads at current RSP before ALLOC_SMALL(+0x20) and PUSH_NONVOL(R14).
constexpr uint8_t kOomStubUnwindInfo[24] = {
    0x02,                    // Version=2 (explicit epilog table = none), Flags=0
    0x00,                    // SizeOfProlog=0 (frame already established before JMP into stub)
    0x0A,                    // CountOfCodes=10 (even -> 20 bytes of codes, 24 bytes total)
    0x00,                    // FrameRegister=0, FrameOffset=0
    0x00, 0x74, 0x09, 0x00,  // CodeOffset=0, UWOP_SAVE_NONVOL(4) RDI(7) @ [RSP+0x48] (9*8)
    0x00, 0x64, 0x08, 0x00,  // CodeOffset=0, UWOP_SAVE_NONVOL(4) RSI(6) @ [RSP+0x40] (8*8)
    0x00, 0x54, 0x07, 0x00,  // CodeOffset=0, UWOP_SAVE_NONVOL(4) RBP(5) @ [RSP+0x38] (7*8)
    0x00, 0x34, 0x06, 0x00,  // CodeOffset=0, UWOP_SAVE_NONVOL(4) RBX(3) @ [RSP+0x30] (6*8)
    0x00, 0x32,              // CodeOffset=0, UWOP_ALLOC_SMALL(2) info=3 -> +0x20
    0x00, 0xE0,              // CodeOffset=0, UWOP_PUSH_NONVOL(0) R14(14) -> pop r14 (+0x08)
};
static_assert(kOomStubLen <= kOomStubRuntimeFnOff && (kOomStubRuntimeFnOff % 4) == 0 &&
                  kOomStubRuntimeFnOff + sizeof(RUNTIME_FUNCTION) <= kOomStubUnwindInfoOff &&
                  (kOomStubUnwindInfoOff % 4) == 0 &&
                  kOomStubUnwindInfoOff + sizeof(kOomStubUnwindInfo) <= kOomStubRegionSize,
              "OOM stub unwind metadata layout");

// Verify FreeImpl has the expected Mutex leave/call/enter eviction block (+0x9E from entry).
constexpr char kFreeImplUnlock[] =
    "4D 85 FF 74 1F 49 8B CF FF 15 ?? ?? ?? ?? 48 8B D7 48 8B CD E8 ?? ?? ?? ?? 49 8B CF FF 15 ?? ?? ?? ??";

bool g_installed = false;
Binned2UnlockInfoOut g_info{};

uint8_t* FindUnique(const char* pat, const char* what)
{
    const auto hits = FindAll(Game().text, ParsePattern(pat));
    if (hits.size() != 1) {
        Log("[binned2] %s not found uniquely (%zu matches)", what, hits.size());
        return nullptr;
    }
    return hits[0];
}

bool Rel32Fits(int64_t rel) { return rel == static_cast<int32_t>(rel); }

bool VerifyUnlockSnippet(const uint8_t* fn, size_t maxScan, const Pattern& pat, const void* impLeave, const void* impEnter,
                         size_t leaveOff, size_t enterOff)
{
    const Section& text = Game().text;
    if (fn < text.begin || fn + pat.size() > text.end) return false;
    const size_t limit = (fn + maxScan <= text.end) ? maxScan : static_cast<size_t>(text.end - fn);
    for (size_t i = 0; i + pat.size() <= limit; ++i) {
        if (MatchesAt(fn + i, pat)) {
            const void* const l = RipTarget(fn + i + leaveOff, 2, 6);
            const void* const e = RipTarget(fn + i + enterOff, 2, 6);
            return l == impLeave && e == impEnter;
        }
    }
    return false;
}

bool PopulateOomStubRegion(uint8_t* region, const uint8_t* loopHead, const uint8_t* zeroStore)
{
    if (!region || !loopHead || !zeroStore) return false;
    memset(region, 0xCC, kOomStubRegionSize);
    if (Binned2UnlockBuildOomStub(region, loopHead, zeroStore) != kOomStubLen) return false;
    RUNTIME_FUNCTION rf{};
    rf.BeginAddress = 0;
    rf.EndAddress = static_cast<DWORD>(kOomStubLen);
    rf.UnwindData = static_cast<DWORD>(kOomStubUnwindInfoOff);
    memcpy(region + kOomStubRuntimeFnOff, &rf, sizeof rf);
    memcpy(region + kOomStubUnwindInfoOff, kOomStubUnwindInfo, sizeof kOomStubUnwindInfo);
    return true;
}

struct OomPatchOps {
    uint8_t* (*allocNear)(size_t bytes) = &AllocNearGame;
    rollback::RollbackOps rb{};
};

bool InstallOomStubAndPatch(uint8_t* jeSite, uint8_t* caveSite, const uint8_t* loopHead, const uint8_t* zeroStore,
                            const OomPatchOps& ops, uint8_t** outStub)
{
    if (outStub) *outStub = nullptr;
    const auto freeFn = ops.rb.freeCode ? ops.rb.freeCode : &FreeOwnCode;
    uint8_t* const stub = ops.allocNear(kOomStubRegionSize);
    if (!stub) {
        Log("[binned2] no near executable memory for AllocateImpl OOM stub: OOM repair not installed");
        return false;
    }
    const int64_t caveRel = stub - (caveSite + 5);
    if (!Rel32Fits(caveRel)) {
        (void)freeFn(stub);
        Log("[binned2] AllocateImpl OOM stub rel32 out of range: OOM repair not installed");
        return false;
    }
    if (!PopulateOomStubRegion(stub, loopHead, zeroStore)) {
        (void)freeFn(stub);
        Log("[binned2] AllocateImpl OOM stub target rel32 out of range: OOM repair not installed");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(stub, kOomStubRegionSize, "binned2", ops.rb)) {
        Log("[binned2] AllocateImpl OOM stub SealExecMemory failed: OOM repair not installed");
        return false;
    }

    // Strict prerequisite: register Win64 unwind metadata BEFORE modifying any byte of the EXE.
    auto* const rf = reinterpret_cast<PRUNTIME_FUNCTION>(stub + kOomStubRuntimeFnOff);
    if (!rollback::RegisterUnwindOrFree(stub, rf, 1, "binned2", ops.rb)) {
        return false;
    }

    uint8_t caveCode[11] = {0xE9, 0, 0, 0, 0, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00};
    const int32_t cr32 = static_cast<int32_t>(caveRel);
    memcpy(caveCode + 1, &cr32, 4);
    const uint8_t jeCode[2] = {0x74, 0x08};  // je +8 -> caveSite (0xDF1B75)

    const rollback::PatchSite sites[2] = {
        rollback::PatchSite::MakeCode(caveSite, caveCode, sizeof caveCode),
        rollback::PatchSite::MakeCode(jeSite, jeCode, sizeof jeCode),
    };
    const rollback::UnwindReg unwind{rf, true};
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, 2), stub, unwind, /*liveExposed=*/false, "binned2", ops.rb);
    if (!ro.applied) return false;
    if (outStub) *outStub = stub;
    return true;
}

bool PatchOomRepair(uint8_t* allocateImpl, const void* impLeave, const void* impEnter, Binned2UnlockInfoOut& out)
{
    const Section& text = Game().text;
    const Pattern pPro = ParsePattern(kAllocateImplPrologue);
    const Pattern pOom = ParsePattern(kAllocateImplOom);
    if (!text.Contains(allocateImpl) || allocateImpl + kOomOffsetInAllocImpl + pOom.size() > text.end) return false;
    if (!MatchesAt(allocateImpl, pPro)) {
        Log("[binned2] AllocateImpl prologue/frame verification failed: OOM repair not installed");
        return false;
    }
    if (!VerifyUnlockSnippet(allocateImpl, 0xA0, ParsePattern(kAllocateImplUnlock), impLeave, impEnter, 8, 28)) {
        Log("[binned2] AllocateImpl unlock verification failed: OOM repair not installed");
        return false;
    }
    uint8_t* const oom = allocateImpl + kOomOffsetInAllocImpl;
    if (!MatchesAt(oom, pOom)) {
        Log("[binned2] AllocateImpl OOM loop/cave verification failed: OOM repair not installed");
        return false;
    }
    if (!text.Contains(RipTarget(oom + kOomFreeCallOff, 1, 5))) {
        Log("[binned2] AllocateImpl OOM BinnedFreeToOS target outside .text: OOM repair not installed");
        return false;
    }
    uint8_t* const jeSite = oom + kOomJeOff;
    uint8_t* const caveSite = oom + kOomCaveOff;
    const uint8_t* const loopHead = oom + kOomLoopOff;
    const uint8_t* const zeroStore = oom + kOomZeroStoreOff;

    uint8_t* stub = nullptr;
    const OomPatchOps ops{};
    if (!InstallOomStubAndPatch(jeSite, caveSite, loopHead, zeroStore, ops, &stub)) return false;

    out.allocateImpl = allocateImpl;
    out.oomJeSite = jeSite;
    out.oomCaveSite = caveSite;
    out.oomStub = stub;
    return true;
}

bool PatchSite1(uint8_t* hit, const void* impLeave, const uint8_t* expectedAllocateImpl, Binned2UnlockInfoOut& out)
{
    const Section& text = Game().text;
    if (RipTarget(hit + 0x07, 2, 6) != impLeave || RipTarget(hit + 0x38, 2, 6) != impLeave) {
        Log("[binned2] ReallocExternal LeaveCriticalSection IAT mismatch: site 1 not patched");
        return false;
    }
    uint8_t* const mallocLarge = RipTarget(hit + 0x29, 1, 5);
    if (!text.Contains(mallocLarge)) {
        Log("[binned2] ReallocExternal MallocExternalLarge outside .text: site 1 not patched");
        return false;
    }
    // Cross-check MallocExternalLarge calls our repaired AllocateImpl before enabling outer unlock.
    bool callsAllocImpl = false;
    const size_t scanMax = (mallocLarge + 0xD0 <= text.end) ? 0xD0 : static_cast<size_t>(text.end - mallocLarge);
    for (size_t i = 0; i + 5 <= scanMax; ++i) {
        if (mallocLarge[i] == 0xE8 && RipTarget(mallocLarge + i, 1, 5) == expectedAllocateImpl) {
            callsAllocImpl = true;
            break;
        }
    }
    if (!callsAllocImpl) {
        Log("[binned2] ReallocExternal MallocExternalLarge does not call verified AllocateImpl: site 1 not patched");
        return false;
    }
    uint8_t* const site = hit + kReallocPatchOff;
    const int64_t newLeaveRel = static_cast<const uint8_t*>(impLeave) - (site + 13);
    const int64_t newMallocRel = mallocLarge - (site + 27);
    if (!Rel32Fits(newLeaveRel) || !Rel32Fits(newMallocRel)) {
        Log("[binned2] ReallocExternal site 1 rel32 out of range: not patched");
        return false;
    }
    uint8_t code[kReallocPatchLen] = {
        0x48, 0x8D, 0x8E, 0x88, 0x0C, 0x00, 0x00,  // +00: lea rcx, [rsi+0C88h]
        0xFF, 0x15, 0, 0, 0, 0,                    // +07: call [LeaveCriticalSection]
        0x44, 0x8B, 0xC5,                          // +0D: mov r8d, ebp
        0x48, 0x8B, 0xD3,                          // +10: mov rdx, rbx
        0x48, 0x8B, 0xCE,                          // +13: mov rcx, rsi
        0xE8, 0, 0, 0, 0,                          // +16: call MallocExternalLarge
        0x48, 0x8B, 0xE8,                          // +1B: mov rbp, rax
    };
    const int32_t lr32 = static_cast<int32_t>(newLeaveRel);
    const int32_t mr32 = static_cast<int32_t>(newMallocRel);
    memcpy(code + 9, &lr32, 4);
    memcpy(code + 23, &mr32, 4);
    const rollback::PatchSite ps = rollback::PatchSite::MakeCode(site, code, sizeof code);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&ps, 1), nullptr, {}, /*liveExposed=*/false, "binned2");
    if (!ro.applied) return false;
    out.reallocSite = site;
    out.reallocLargeTarget = mallocLarge;
    out.leaveCsSlot = impLeave;
    return true;
}

bool VerifySite2Window(const uint8_t* h2, const uint8_t* secBegin, const uint8_t* secEnd, bool oomFixed,
                       const void* impEnter, const uint8_t* expectedAllocateImpl)
{
    if (!oomFixed || !h2 || !expectedAllocateImpl) return false;
    const Pattern pPre = ParsePattern(kMallocSmallPre);
    const Pattern pMid = ParsePattern(kMallocSmallMid);
    const Pattern pPat = ParsePattern(kMallocSmallPat);
    const Pattern pPost = ParsePattern(kMallocSmallPost);
    if (h2 < secBegin + kMallocSmallPreOff || h2 + kMallocSmallPostOff + pPost.size() > secEnd) return false;
    const uint8_t* const pre = h2 - kMallocSmallPreOff;
    const uint8_t* const mid = h2 - kMallocSmallMidOff;
    const uint8_t* const post = h2 + kMallocSmallPostOff;
    if (!MatchesAt(pre, pPre) || !MatchesAt(mid, pMid) || !MatchesAt(h2, pPat) || !MatchesAt(post, pPost)) return false;
    if (impEnter && RipTarget(pre + 0x21, 2, 6) != impEnter) return false;
    if (RipTarget(h2 + 0x47, 1, 5) != expectedAllocateImpl) return false;
    return true;
}

bool PatchSite2(uint8_t* h2, bool oomFixed, const void* impEnter, const uint8_t* expectedAllocateImpl,
                Binned2UnlockInfoOut& out)
{
    const Section& text = Game().text;
    if (!VerifySite2Window(h2, text.begin, text.end, oomFixed, impEnter, expectedAllocateImpl)) {
        Log("[binned2] MallocExternalSmall site 2 verification failed (or OOM repair inactive): site 2 not patched");
        return false;
    }
    uint8_t* const site = h2 + kMallocSmallPatchOff;
    const uint8_t code[kMallocSmallPatchLen] = {
        0x48, 0x89, 0x5C, 0x24, 0x38,  // mov qword ptr [rsp+38h], rbx  (&FMallocBinned2::Mutex)
        0x0F, 0x1F, 0x40, 0x00,        // 4-byte canonical NOP
    };
    const rollback::PatchSite ps = rollback::PatchSite::MakeCode(site, code, sizeof code);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&ps, 1), nullptr, {}, /*liveExposed=*/false, "binned2");
    if (!ro.applied) return false;
    out.mallocSmallSite = site;
    return true;
}

bool PatchSite3(uint8_t* hit, const void* impLeave, const void* impEnter, const uint8_t* expectedOsGran,
                Binned2UnlockInfoOut& out)
{
    uint8_t* const osGran = RipTarget(hit + 0x18, 3, 7);
    if (expectedOsGran && osGran != expectedOsGran) {
        Log("[binned2] FreeBundles OsAllocationGranularity mismatch: not patched");
        return false;
    }
    uint8_t* const freeImpl = RipTarget(hit + 0x4A, 1, 5);
    if (!VerifyUnlockSnippet(freeImpl, 0x120, ParsePattern(kFreeImplUnlock), impLeave, impEnter, 8, 28)) {
        Log("[binned2] FreeBundles FreeImpl unlock verification failed: not patched");
        return false;
    }
    uint8_t* const site = hit + kFreeBundlesPatchOff;
    // Moved `mov r8d, [OsAllocGran]` lands at site + 10 (length 7 -> RIP after = site + 17).
    const int64_t newGranRel = osGran - (site + 10 + 7);
    if (!Rel32Fits(newGranRel)) {
        Log("[binned2] FreeBundles OsAllocationGranularity rel32 out of range: not patched");
        return false;
    }
    uint8_t code[kFreeBundlesPatchLen] = {
        0x48, 0x89, 0x01,                          // +00: mov qword ptr [rcx], rax
        0x49, 0x8D, 0x8D, 0x78, 0x04, 0x00, 0x00,  // +03: lea rcx, [r13+478h]
        0x44, 0x8B, 0x05, 0, 0, 0, 0,              // +0A: mov r8d, dword ptr [OsAllocationGranularity]
        0x4C, 0x8D, 0x89, 0x08, 0x08, 0x00, 0x00,  // +11: lea r9, [rcx+808h]
        0x48, 0x8D, 0x81, 0x00, 0x08, 0x00, 0x00,  // +18: lea rax, [rcx+800h]
        0x48, 0x89, 0x44, 0x24, 0x38,              // +1F: mov qword ptr [rsp+38h], rax
        0x48, 0x83, 0xC0, 0x10,                    // +24: add rax, 10h  (r13 + 0xC88 = &FMallocBinned2::Mutex)
        0x48, 0x89, 0x44, 0x24, 0x40,              // +28: mov qword ptr [rsp+40h], rax
    };
    const int32_t gr32 = static_cast<int32_t>(newGranRel);
    memcpy(code + 13, &gr32, 4);
    const rollback::PatchSite ps = rollback::PatchSite::MakeCode(site, code, sizeof code);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&ps, 1), nullptr, {}, /*liveExposed=*/false, "binned2");
    if (!ro.applied) return false;
    out.freeBundlesSite = site;
    out.freeImpl = freeImpl;
    out.osGranAddr = osGran;
    return true;
}

}  // namespace

bool InstallBinned2Unlock(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode || CurrentLoadStage() != LoadStage::InDllMain) {
        Log("[binned2] only installed in DllMain before game code starts (stage: %s): not installed",
            LoadStageName(CurrentLoadStage()));
        return false;
    }
    void** const impLeave = FindImportSlot(Game().base, "KERNEL32.dll", "LeaveCriticalSection");
    void** const impEnter = FindImportSlot(Game().base, "KERNEL32.dll", "EnterCriticalSection");
    if (!impLeave || !impEnter) {
        Log("[binned2] LeaveCriticalSection / EnterCriticalSection imports not found: not installed");
        return false;
    }
    uint8_t* const h1 = FindUnique(kReallocPat, "FMallocBinned2::ReallocExternal large move");
    uint8_t* const h2 = FindUnique(kMallocSmallPat, "FMallocBinned2::MallocExternalSmall OsGran anchor");
    uint8_t* const h3 = FindUnique(kFreeBundlesPat, "FMallocBinned2::FreeBundles FreeImpl call");
    Binned2UnlockInfoOut info{};
    uint8_t* osGran = nullptr;
    uint8_t* allocateImpl = nullptr;
    if (h2) {
        allocateImpl = RipTarget(h2 + 0x47, 1, 5);
        if (h2 >= Game().text.begin + 7 && h2[-7] == 0x44 && h2[-6] == 0x8B && h2[-5] == 0x3D) {
            osGran = RipTarget(h2 - 7, 3, 7);
        }
    }
    int patched = 0;
    // Fix (i): AllocateImpl OOM live-count repair MUST succeed before enabling Fix (ii) (Site 1) or Site 2 (small-pool).
    const bool oomFixed = allocateImpl && PatchOomRepair(allocateImpl, impLeave, impEnter, info);
    if (oomFixed) {
        ++patched;
        if (h1 && PatchSite1(h1, impLeave, allocateImpl, info)) ++patched;
        if (h2 && PatchSite2(h2, oomFixed, impEnter, allocateImpl, info)) ++patched;
    }
    if (h3 && PatchSite3(h3, impLeave, impEnter, osGran, info)) ++patched;
    if (!patched) return false;
    g_info = info;
    g_installed = true;
    const auto rva = [](const void* p) -> unsigned long long {
        return p ? static_cast<unsigned long long>(static_cast<const uint8_t*>(p) - Game().base) : 0ull;
    };
    Log("[binned2] installed (OOM repair exe+0x%llX/0x%llX -> stub %p, Site 1 ReallocExternal exe+0x%llX, "
        "Site 2 MallocExternalSmall exe+0x%llX, Site 3 FreeBundles exe+0x%llX)",
        rva(info.oomJeSite), rva(info.oomCaveSite), static_cast<void*>(info.oomStub),
        rva(info.reallocSite), rva(info.mallocSmallSite), rva(info.freeBundlesSite));
    return true;
}

bool Binned2UnlockInfo(Binned2UnlockInfoOut* out)
{
    if (!g_installed || !out) return false;
    *out = g_info;
    return true;
}

size_t Binned2UnlockBuildOomStub(uint8_t* out, const uint8_t* loopHead, const uint8_t* zeroStore)
{
    if (!out || !loopHead || !zeroStore) return 0;
    const int64_t relZero = zeroStore - (out + 0x0F);
    const int64_t relLoop = loopHead - (out + kOomStubLen);
    if (!Rel32Fits(relZero) || !Rel32Fits(relLoop)) return 0;
    uint8_t code[kOomStubLen] = {
        0x48, 0x8B, 0x44, 0x24, 0x58,        // +00: mov rax, [rsp+58h]   (&FreedPageBlocksNum)
        0x8B, 0x00,                          // +05: mov eax, [rax]       (liveCount, zero-extended to rax)
        0x85, 0xC0,                          // +07: test eax, eax
        0x0F, 0x84, 0, 0, 0, 0,              // +09: jz zeroStore         (liveCount == 0 -> skip do-while!)
        0x3D, 0x80, 0x00, 0x00, 0x00,        // +0F: cmp eax, 128         (physical 128-slot 0x800B array bound)
        0x76, 0x05,                          // +14: jbe +5               (<= 128 -> keep eax)
        0xB8, 0x80, 0x00, 0x00, 0x00,        // +16: mov eax, 128         (clamp corrupt count to 128)
        0x48, 0xC1, 0xE0, 0x04,              // +1B: shl rax, 4           (rax = liveCount * 16)
        0x48, 0x8D, 0x34, 0x03,              // +1F: lea rsi, [rbx+rax]   (rsi = First + liveCount * 16)
        0xE9, 0, 0, 0, 0,                    // +23: jmp loopHead         (0xDF1B80)
    };
    const int32_t rz = static_cast<int32_t>(relZero);
    const int32_t rl = static_cast<int32_t>(relLoop);
    memcpy(code + 0x0B, &rz, 4);
    memcpy(code + 0x24, &rl, 4);
    memcpy(out, code, kOomStubLen);
    return kOomStubLen;
}

// Self-test helper: verify Site 1/2/3 and OOM repair reject mutated bytes (fail-closed) on a synthetic buffer.
bool Binned2UnlockTestFailClosed()
{
    const Pattern p1 = ParsePattern(kReallocPat);
    const Pattern p2 = ParsePattern(kMallocSmallPat);
    const Pattern p3 = ParsePattern(kFreeBundlesPat);
    const Pattern pre2 = ParsePattern(kMallocSmallPre);
    const Pattern mid2 = ParsePattern(kMallocSmallMid);
    const Pattern post2 = ParsePattern(kMallocSmallPost);
    const Pattern au = ParsePattern(kAllocateImplUnlock);
    const Pattern fu = ParsePattern(kFreeImplUnlock);
    const Pattern pro = ParsePattern(kAllocateImplPrologue);
    const Pattern oom = ParsePattern(kAllocateImplOom);
    if (p1.size() != 0x41 || p2.size() != 0x4C || p3.size() != 0x4F || pre2.size() != 0x27 || mid2.size() != 0x2D ||
        post2.size() != 0x13)
        return false;
    if (au.size() != 34 || fu.size() != 34 || pro.size() != 58 || oom.size() != 0x43) return false;
    uint8_t zeros[128] = {};
    if (MatchesAt(zeros, p1) || MatchesAt(zeros, p2) || MatchesAt(zeros, p3) || MatchesAt(zeros, pre2) ||
        MatchesAt(zeros, mid2) || MatchesAt(zeros, post2) || MatchesAt(zeros, pro) || MatchesAt(zeros, oom))
        return false;
    return true;
}

bool Binned2UnlockTestSite2FailClosed()
{
    // Build a synthetic valid MallocExternalSmall window [pre, mid, pat, post] and verify:
    // 1) Refuses when oomFixed == false (strict prerequisite!).
    // 2) Accepts when oomFixed == true and all 4 regions + EnterCS + AllocateImpl targets match.
    // 3) Refuses when any single region (pre, mid, pat, post) or RIP target is mutated.
    uint8_t buf[0x200];
    memset(buf, 0x90, sizeof buf);
    uint8_t* const h2 = buf + 0x80;
    const auto fillPat = [](uint8_t* dst, const char* patStr) {
        const Pattern p = ParsePattern(patStr);
        for (size_t i = 0; i < p.size(); ++i) dst[i] = p.care[i] ? p.bytes[i] : uint8_t{0};
    };
    fillPat(h2 - kMallocSmallPreOff, kMallocSmallPre);
    fillPat(h2 - kMallocSmallMidOff, kMallocSmallMid);
    fillPat(h2, kMallocSmallPat);
    fillPat(h2 + kMallocSmallPostOff, kMallocSmallPost);

    uint8_t* const fakeEnterSlot = buf + 0x1E0;
    uint8_t* const fakeAllocImpl = buf + 0x1F0;
    const int32_t enterRel = static_cast<int32_t>(fakeEnterSlot - ((h2 - kMallocSmallPreOff) + 0x21 + 6));
    const int32_t allocRel = static_cast<int32_t>(fakeAllocImpl - (h2 + 0x47 + 5));
    memcpy((h2 - kMallocSmallPreOff) + 0x21 + 2, &enterRel, 4);
    memcpy(h2 + 0x47 + 1, &allocRel, 4);

    if (VerifySite2Window(h2, buf, buf + sizeof buf, /*oomFixed=*/false, fakeEnterSlot, fakeAllocImpl)) return false;
    if (!VerifySite2Window(h2, buf, buf + sizeof buf, /*oomFixed=*/true, fakeEnterSlot, fakeAllocImpl)) return false;

    // Wrong EnterCriticalSection IAT or AllocateImpl target -> fail closed.
    if (VerifySite2Window(h2, buf, buf + sizeof buf, true, fakeEnterSlot + 8, fakeAllocImpl)) return false;
    if (VerifySite2Window(h2, buf, buf + sizeof buf, true, fakeEnterSlot, fakeAllocImpl + 4)) return false;

    // Mutate one non-wildcard byte in each of pre, mid, pat, post -> each must fail closed!
    const size_t mutateOffsets[4] = {
        static_cast<size_t>((h2 - kMallocSmallPreOff) - buf) + 0,
        static_cast<size_t>((h2 - kMallocSmallMidOff) - buf) + 0,
        static_cast<size_t>(h2 - buf) + kMallocSmallPatchOff,
        static_cast<size_t>((h2 + kMallocSmallPostOff) - buf) + 0,
    };
    for (size_t off : mutateOffsets) {
        const uint8_t saved = buf[off];
        buf[off] ^= 0xFFu;
        const bool accepted = VerifySite2Window(h2, buf, buf + sizeof buf, true, fakeEnterSlot, fakeAllocImpl);
        buf[off] = saved;
        if (accepted) return false;
    }
    return true;
}

bool Binned2UnlockBuildOomStubWithUnwind(uint8_t* region, size_t regionBytes, const uint8_t* loopHead,
                                        const uint8_t* zeroStore, PRUNTIME_FUNCTION* outRf,
                                        const uint8_t** outUnwindInfo, size_t* outUnwindBytes)
{
    if (!region || regionBytes < kOomStubRegionSize) return false;
    if (!PopulateOomStubRegion(region, loopHead, zeroStore)) return false;
    if (outRf) *outRf = reinterpret_cast<PRUNTIME_FUNCTION>(region + kOomStubRuntimeFnOff);
    if (outUnwindInfo) *outUnwindInfo = region + kOomStubUnwindInfoOff;
    if (outUnwindBytes) *outUnwindBytes = sizeof(kOomStubUnwindInfo);
    return true;
}

// Self-test helper for failed RtlAddFunctionTable prerequisite (-> 0 EXE writes) and memcmp-verified rollback
// & RtlDeleteFunctionTable check before freeing stub).
bool Binned2UnlockTestOomHardening()
{
    auto* const page = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!page) return false;

    struct MockState {
        uint8_t* stubSlot = nullptr;
        uint8_t* jeSite = nullptr;
        uint8_t* caveSite = nullptr;
        bool failProtect = false;
        bool failFlush = false;
        bool failAdd = false;
        bool failDel = false;
        bool failJeWrite = false;
        bool failCaveRestore = false;
        bool failCavePartial = false;
        int addCalls = 0;
        int delCalls = 0;
        int freeCalls = 0;
        int writeCalls = 0;
        int caveWriteCount = 0;
        int tornCalls = 0;
    };
    static MockState* s_m = nullptr;

    auto makeOps = []() -> OomPatchOps {
        OomPatchOps ops{};
        ops.allocNear = [](size_t n) -> uint8_t* { return n <= 256 ? s_m->stubSlot : nullptr; };
        ops.rb.freeCode = [](void* p) -> BOOL {
            if (p == s_m->stubSlot) ++s_m->freeCalls;
            return TRUE;
        };
        ops.rb.protectMem = [](void*, size_t, DWORD, DWORD* old) -> BOOL {
            if (old) *old = PAGE_READWRITE;
            return s_m->failProtect ? FALSE : TRUE;
        };
        ops.rb.flushCache = [](HANDLE, const void*, size_t) -> BOOL {
            return s_m->failFlush ? FALSE : TRUE;
        };
        ops.rb.addFnTable = [](PRUNTIME_FUNCTION, DWORD, DWORD64) -> BOOLEAN {
            ++s_m->addCalls;
            return s_m->failAdd ? FALSE : TRUE;
        };
        ops.rb.deleteFnTable = [](PRUNTIME_FUNCTION) -> BOOLEAN {
            ++s_m->delCalls;
            return s_m->failDel ? FALSE : TRUE;
        };
        ops.rb.writeCode = [](void* at, std::span<const uint8_t> bytes) -> bool {
            ++s_m->writeCalls;
            if (at == s_m->jeSite && s_m->failJeWrite) return false;
            if (at == s_m->caveSite) {
                ++s_m->caveWriteCount;
                if (s_m->failCavePartial) {
                    if (s_m->caveWriteCount == 1) {
                        static_cast<uint8_t*>(at)[0] = bytes[0];  // partial write
                    }
                    return false;
                }
                if (s_m->caveWriteCount == 2 && s_m->failCaveRestore) return false;
            }
            memcpy(at, bytes.data(), bytes.size());
            return true;
        };
        ops.rb.onTornInstruction = [](const char*, const void*, size_t, void*) {
            ++s_m->tornCalls;
        };
        return ops;
    };

    auto resetCase = [&](MockState& st) {
        memset(page, 0x90, 4096);
        st = MockState{};
        st.jeSite = page + 0x020;
        st.caveSite = page + 0x02A;
        st.stubSlot = page + 0x200;
        memcpy(st.jeSite, kOomOrigJe, sizeof kOomOrigJe);
        memcpy(st.caveSite, kOomOrigCave, sizeof kOomOrigCave);
        s_m = &st;
    };

    const uint8_t* const loopHead = page + 0x035;
    const uint8_t* const zeroStore = page + 0x051;
    const OomPatchOps ops = makeOps();
    bool ok = true;

    // Case 1: RtlAddFunctionTable fails -> aborts with 0 EXE writes, 0 delFnTable calls, stub freed.
    {
        MockState st{};
        resetCase(st);
        st.failAdd = true;
        uint8_t* outStub = reinterpret_cast<uint8_t*>(1);
        const bool res = InstallOomStubAndPatch(st.jeSite, st.caveSite, loopHead, zeroStore, ops, &outStub);
        ok &= !res && outStub == nullptr && st.addCalls == 1 && st.writeCalls == 0 && st.delCalls == 0 &&
              st.freeCalls == 1 && memcmp(st.jeSite, kOomOrigJe, sizeof kOomOrigJe) == 0 &&
              memcmp(st.caveSite, kOomOrigCave, sizeof kOomOrigCave) == 0;
    }

    // Case 2: jeSite write fails, caveSite restores & verifies via memcmp, delFnTable succeeds -> stub freed.
    {
        MockState st{};
        resetCase(st);
        st.failJeWrite = true;
        uint8_t* outStub = nullptr;
        const bool res = InstallOomStubAndPatch(st.jeSite, st.caveSite, loopHead, zeroStore, ops, &outStub);
        ok &= !res && outStub == nullptr && st.addCalls == 1 && st.delCalls == 1 && st.freeCalls == 1 &&
              memcmp(st.jeSite, kOomOrigJe, sizeof kOomOrigJe) == 0 &&
              memcmp(st.caveSite, kOomOrigCave, sizeof kOomOrigCave) == 0;
    }

    // Case 3: jeSite write fails, caveSite restore fails (memcmp mismatch) -> MUST NOT deregister or free stub!
    {
        MockState st{};
        resetCase(st);
        st.failJeWrite = true;
        st.failCaveRestore = true;
        uint8_t* outStub = nullptr;
        const bool res = InstallOomStubAndPatch(st.jeSite, st.caveSite, loopHead, zeroStore, ops, &outStub);
        ok &= !res && outStub == nullptr && st.addCalls == 1 && st.delCalls == 0 && st.freeCalls == 0 &&
              st.caveSite[0] == 0xE9;
    }

    // Case 4: jeSite write fails, caveSite restores cleanly, RtlDeleteFunctionTable fails -> MUST NOT free stub!
    {
        MockState st{};
        resetCase(st);
        st.failJeWrite = true;
        st.failDel = true;
        uint8_t* outStub = nullptr;
        const bool res = InstallOomStubAndPatch(st.jeSite, st.caveSite, loopHead, zeroStore, ops, &outStub);
        ok &= !res && outStub == nullptr && st.addCalls == 1 && st.delCalls == 1 && st.freeCalls == 0 &&
              memcmp(st.caveSite, kOomOrigCave, sizeof kOomOrigCave) == 0;
    }

    // Case 5: caveSite partial write fails and restore fails -> MUST NOT deregister or free stub!
    {
        MockState st{};
        resetCase(st);
        st.failCavePartial = true;
        uint8_t* outStub = nullptr;
        const bool res = InstallOomStubAndPatch(st.jeSite, st.caveSite, loopHead, zeroStore, ops, &outStub);
        ok &= !res && outStub == nullptr && st.addCalls == 1 && st.delCalls == 0 && st.freeCalls == 0 &&
              st.tornCalls == 1 && st.caveSite[0] == 0xE9;
    }

    // Case 6: FlushInstructionCache fails -> aborts before RtlAddFunctionTable or any EXE write, stub freed.
    {
        MockState st{};
        resetCase(st);
        st.failFlush = true;
        uint8_t* outStub = reinterpret_cast<uint8_t*>(1);
        const bool res = InstallOomStubAndPatch(st.jeSite, st.caveSite, loopHead, zeroStore, ops, &outStub);
        ok &= !res && outStub == nullptr && st.addCalls == 0 && st.writeCalls == 0 && st.delCalls == 0 &&
              st.freeCalls == 1 && st.tornCalls == 0 &&
              memcmp(st.jeSite, kOomOrigJe, sizeof kOomOrigJe) == 0 &&
              memcmp(st.caveSite, kOomOrigCave, sizeof kOomOrigCave) == 0;
    }

    s_m = nullptr;
    VirtualFree(page, 0, MEM_RELEASE);
    return ok;
}

}  // namespace opf
