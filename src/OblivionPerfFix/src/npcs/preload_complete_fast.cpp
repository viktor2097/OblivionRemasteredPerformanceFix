// PreloadCompleteFast (UVAltarPreloadSubsystem::OnPreloadComplete optimization):
// Fixes four concrete Altar shipping-build bugs inside UVAltarPreloadSubsystem::OnPreloadComplete
// (exe+0x4960800, invoked via FStreamableDelegateDelayHelper::Tick vt:exe+0x77C9FE0 -> exe+0x4957CC0;
// profiled at 39.5-39.7 ms post-load and 1.25-5.29 ms spikes during active gameplay):
//
//  1. Loop 1 (exe+0x4960927..0x49609DA):
//     - Stock copies every TSoftObjectPtr<UObject> (0x28 B) BY VALUE onto stack (heap-allocating & freeing
//       SubPathString on every element) and calls TSoftObjectPtr::Get() (exe+0x27BD190 -> StaticFindObject)
//       TWICE per loaded asset while discarding the cached FWeakObjectPtr.
//     -> Replaced by ResolvePreloadAssetsFast: resolves each non-null TSoftObjectPtr in-place with a
//        single TSoftObjectPtr::Get() call and appends non-null UObject* to LoadedObjects via the game's
//        TArray<UObject*>::Add (exe+0xEDCEC0). Bit-identical LoadedObjects contents.
//
//  2. Dead OwnerName FString + Dead Loop 2 (exe+0x49609DF..0x4960B15):
//     - Stock allocates UObject::GetName() into [rsp+60h] solely for a stripped UE_LOG (never read anywhere
//       else, only freed at epilogue 0x49618BF).
//     - Whenever LoadedCount != TotalCount (even 1 unresolved soft ref in the batch), stock re-iterates the
//       ENTIRE Request.Assets array by value, calling TSoftObjectPtr::Get() -> StaticFindObject on every
//       element a THIRD time and discarding RAX completely (stripped Shipping UE_LOG loop).
//     -> StubLoop1 sets [rsp+60h]=0, r14d=0, [rbp+2A8h]=0 and jumps directly to 0x4960B17, eliminating
//        100% of the dead OwnerName allocation and dead StaticFindObject re-scan.
//
//  3. Loop 3 temp TStrongObjectPtr<UObject> / FGCObject allocation + global GC lock churn
//     (existing-group branch exe+0x4960C76..0x4960D9B, and new-group batch duplicates exe+0x4961370):
//     - To call Group.StrongObjects.Contains(Obj), stock heap-allocates a 0x18-byte FGCObject, acquires
//       the global GGCObjectReferencer lock in FGCObject::Init (exe+0xFB12D0), hashes [gcObj+0x10], probes
//       the TSet, then destroys it via virtual dtor (acquiring GGCObjectReferencer lock again + freeing).
//     -> Replaced by ProbeStrongSetNotFound: pure read-only MurmurFinalize32(ptr >> 4) hash + TSet chain
//        probe comparing [elem+0x10] == obj with zero allocations and zero global GC locks.
//
//  4. Triple TMap<UObject*, FRefInfo> lookup on this+0x2F8 (exe+0x4960EC3 and exe+0x4961494):
//     - Both branches already found the exact matching TMap slot ([r15+rcx*8] / [rdx+rcx*8]) and then
//       performed TWO additional hash lookups for the same pointer just to read +0x0C and increment +0x08.
//     -> In-place direct read + increment of the already-matched entry, jumping straight to the join block.
//
// Log tag: [preloadfast]. 100% generic UE 5.3 / Altar fix; bit-identical state; zero new INI knobs.
#include "common.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstring>

namespace opf {
namespace {

// exe+0x496091A..0x4960946: LoadedObjects init + Loop 1 header (patch jumps at +0x0D = 0x4960927)
constexpr char kLoop1Head[] =
    "4C 89 6C 24 28 41 8B F5 4C 89 6C 24 30 "
    "48 8B 5F 10 44 8B 67 18 49 63 C4 48 8D 0C 80 4C 8D 34 CB 49 3B DE 0F 84 9C 00 00 00 48 8D 7B 08";
constexpr size_t kLoop1PatchOff = 0x0D;  // 0x4960927 (8 bytes: 48 8B 5F 10 44 8B 67 18)
constexpr size_t kLoop1SoftGet1 = 0x74;  // 0x496098E - 0x496091A
constexpr size_t kLoop1SoftGet2 = 0x85;  // 0x496099F - 0x496091A
constexpr size_t kLoop1ArrAdd = 0x97;    // 0x49609B1 - 0x496091A

// exe+0x4960A98: dead Loop 2 header (cmp esi, r12d; je +0x7A -> 0x4960B17)
constexpr char kLoop2Head[] =
    "41 3B F4 74 7A 48 8B 5F 10 48 63 47 18 48 8D 0C 80 48 8D 34 CB 48 3B DE 74 65 48 8D 7B 08";
constexpr size_t kLoop2DeadGet = 0x5C;   // 0x4960AF4 - 0x4960A98
constexpr size_t kAfterLoop2Off = 0x7F;  // 0x4960B17 - 0x4960A98
constexpr char kAfterLoop2Bytes[] = "48 8B 74 24 20 49 8B FD";

// exe+0x4960C60: existing-group Loop 3 probe (patch at +0x16 = 0x4960C76, resume at +0x13B = 0x4960D9B)
constexpr char kProbeExisting[] =
    "48 8B 31 4D 8D 7C 24 08 48 89 74 24 68 48 85 F6 0F 84 FF 00 00 00 "
    "41 83 CE 04 B9 18 00 00 00 44 89 B5 A8 02 00 00 E8";
constexpr size_t kProbeExistingPatchOff = 0x16;   // 0x4960C76 (9 bytes: 41 83 CE 04 B9 18 00 00 00)
constexpr size_t kProbeExistingResumeOff = 0x13B; // 0x4960D9B
constexpr char kProbeExistingResumeBytes[] = "40 84 F6 0F 84 1D 02 00 00";

// exe+0x4960E96: existing-group this+0x2F8 TMap hit -> redundant double FindId at 0x4960EC3..0x4960F2E, join at 0x4960F93
constexpr size_t kMapHitExistingOff = 0x236;      // 0x4960E96 - 0x4960C60
constexpr size_t kMapPatchExistingOff = 0x263;    // 0x4960EC3 - 0x4960C60
constexpr size_t kMapJoinExistingOff = 0x333;     // 0x4960F93 - 0x4960C60
constexpr char kMapHitExistingBytes[] = "4D 39 34 CF 74 27";
constexpr char kMapPatchExistingBytes[] = "45 8B E2 4C 89 75 30";
constexpr char kMapJoinExistingBytes[] = "48 8B 8D 90 02 00 00 45 33 ED";

// exe+0x4961360: new-group Loop 3 (patch at +0x10 = 0x4961370, skip-alloc target at +0x71 = 0x49613D1)
constexpr char kNewLoopHead[] =
    "49 8B 37 48 89 75 E0 48 85 F6 0F 84 87 02 00 00 B9 18 00 00 00 E8 ?? ?? ?? ?? 48 8B D8 48 85 C0 74 20";
constexpr size_t kNewLoopPatchOff = 0x10;   // 0x4961370 (5 bytes: B9 18 00 00 00)
constexpr size_t kNewLoopSkipOff = 0x71;    // 0x49613D1
constexpr char kNewLoopSkipBytes[] = "48 8B 5D E0 4C 8B B5 90 02 00 00";

// exe+0x4961449: new-group this+0x2F8 TMap hit -> redundant double inline lookup at 0x4961494..0x496152C, join at 0x49615D8
constexpr size_t kMapHitNewOff = 0xE9;      // 0x4961449 - 0x4961360
constexpr size_t kMapPatchNewOff = 0x134;   // 0x4961494 - 0x4961360
constexpr size_t kMapJoinNewOff = 0x278;    // 0x49615D8 - 0x4961360
constexpr char kMapHitNewBytes[] = "48 39 1C CA 74 45";
constexpr char kMapPatchNewBytes[] = "41 8B C1 41 8B C9 48 C1 E9 10";
constexpr char kMapJoinNewBytes[] = "48 8B 8D 90 02 00 00 40 0F B6 C6";

using SoftGetFn = void* (*)(void* softPtr);
using ArrayAddFn = int32_t (*)(void* array, void* const* itemPtr);

SoftGetFn g_softGet = nullptr;
ArrayAddFn g_arrayAdd = nullptr;
std::atomic<bool> g_installed{false};
std::atomic<uint64_t> g_batches{0};
std::atomic<uint64_t> g_assetsScanned{0};
std::atomic<uint64_t> g_deadLoopsSkipped{0};
std::atomic<uint64_t> g_tempProbesSaved{0};
std::atomic<uint64_t> g_newDupsSaved{0};
uint64_t g_loggedBatches = 0;

uint32_t RvaOf(const GameModule& game, const void* p)
{
    const auto* const a = static_cast<const uint8_t*>(p);
    return a >= game.base && a < game.base + game.sizeOfImage ? static_cast<uint32_t>(a - game.base) : 0;
}

uint32_t HashStrongObjPtr(const void* obj)
{
    uint32_t h = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(obj) >> 4);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// Pure read-only probe of TSet<TUniquePtr<FStrongObjectPtr>> (stride 0x10: +0x00 FGCObject*, +0x08 HashNextId).
// Returns 1 if obj is NOT in set (needs insert), 0 if already present (exact match to sil at 0x4960D9B).
uint8_t ProbeStrongSetNotFoundCore(const uint8_t* set, const void* obj)
{
    if (!set || !obj) return 0;
    int32_t arrayNum = 0, numFree = 0;
    uint32_t hashSize = 0;
    const uint8_t* data = nullptr;
    const int32_t* hashSecondary = nullptr;
    memcpy(&data, set + 0x00, 8);
    memcpy(&arrayNum, set + 0x08, 4);
    memcpy(&numFree, set + 0x34, 4);
    memcpy(&hashSecondary, set + 0x40, 8);
    memcpy(&hashSize, set + 0x48, 4);
    if (!data || arrayNum <= 0 || arrayNum == numFree || hashSize == 0) return 1;
    const int32_t* const hashArr = hashSecondary ? hashSecondary : reinterpret_cast<const int32_t*>(set + 0x38);
    const uint32_t bucket = HashStrongObjPtr(obj) & (hashSize - 1u);
    int32_t idx = hashArr[bucket];
    for (int32_t steps = 0; idx >= 0 && idx < arrayNum && steps < arrayNum; ++steps) {
        const uint8_t* const slot = data + static_cast<size_t>(idx) * 0x10u;
        const uint8_t* gcObj = nullptr;
        memcpy(&gcObj, slot + 0x00, 8);
        const void* stored = nullptr;
        if (gcObj) memcpy(&stored, gcObj + 0x10, 8);
        if (stored == obj) return 0;
        memcpy(&idx, slot + 0x08, 4);
    }
    return 1;
}

uint8_t ProbeStrongSetExisting(const uint8_t* set, const void* obj)
{
    g_tempProbesSaved.fetch_add(1, std::memory_order_relaxed);
    return ProbeStrongSetNotFoundCore(set, obj);
}

uint8_t ProbeStrongSetNew(const uint8_t* set, const void* obj)
{
    const uint8_t notFound = ProbeStrongSetNotFoundCore(set, obj);
    if (!notFound) g_newDupsSaved.fetch_add(1, std::memory_order_relaxed);
    return notFound;
}

void ResolvePreloadAssetsFast(uint8_t* request, void* loadedObjectsArray)
{
    if (!request || !loadedObjectsArray) return;
    uint8_t* data = nullptr;
    int32_t num = 0;
    memcpy(&data, request + 0x10, 8);
    memcpy(&num, request + 0x18, 4);
    g_batches.fetch_add(1, std::memory_order_relaxed);
    if (!data || num <= 0) return;
    g_assetsScanned.fetch_add(static_cast<uint64_t>(num), std::memory_order_relaxed);
    const SoftGetFn softGet = g_softGet;
    const ArrayAddFn arrAdd = g_arrayAdd;
    uint64_t resolved = 0;
    for (int32_t i = 0; i < num; ++i) {
        const uint8_t* const elem = data + static_cast<size_t>(i) * 0x28u;
        uint64_t pkgName = 0;
        memcpy(&pkgName, elem + 0x08, 8);
        if (pkgName == 0) continue;
        // Resolve a stack copy so TSoftObjectPtr::Get() (0x27BD190 -> 0x1125C20) cannot mutate
        // Request.Assets[i]'s cached FWeakObjectPtr before OnPreloadComplete's completion callback,
        // while avoiding stock's FString heap copy/free (Get reads SubPathString read-only).
        alignas(8) uint8_t tmp[0x28];
        memcpy(tmp, elem, 0x28);
        void* obj = softGet(tmp);
        if (obj) {
            arrAdd(loadedObjectsArray, &obj);
            ++resolved;
        }
    }
    if (resolved != static_cast<uint64_t>(num))
        g_deadLoopsSkipped.fetch_add(1, std::memory_order_relaxed);
}

bool InstallPatches(const PreloadCompleteFastInfo& d, bool liveExposed)
{
    const int64_t newSkipRel = d.newLoopSkip - (d.newLoopPatch + 9);
    if (newSkipRel < -128 || newSkipRel > 127) return false;

    uint8_t* const page = AllocNearGame(4096);
    if (!page) return false;
    memset(page, 0xCC, 4096);
    uint8_t* cur = page;
    auto reserve = [&](size_t n) -> uint8_t* {
        uint8_t* p = cur;
        cur += (n + 15u) & ~size_t(15);
        return p;
    };

    // Genuine x64 call-entered adapters with registered RUNTIME_FUNCTION + UNWIND_INFO (UWOP_ALLOC_SMALL 0x28).
    // All continuations / jumps stay inside OnPreloadComplete so x64 stack unwinding through every helper is exact.

    // ---- Adapter 1 (called from 0x4960927): ResolvePreloadAssetsFast(rdi, [parent_rsp+28h]) ----
    // At entry after `call`: rsp = parent_rsp - 8. After `sub rsp, 28h`: rsp = parent_rsp - 30h,
    // so parent [rsp+28h] (&LoadedObjects) is at [rsp+58h].
    uint8_t* const adapter1 = reserve(48);
    size_t len1 = 0;
    {
        const uint8_t head[] = {0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xF9, 0x48, 0x8D, 0x54, 0x24, 0x58, 0x48, 0xB8};
        memcpy(adapter1 + len1, head, sizeof head);
        len1 += sizeof head;
        const uint64_t fn = reinterpret_cast<uint64_t>(&ResolvePreloadAssetsFast);
        memcpy(adapter1 + len1, &fn, 8);
        len1 += 8;
        const uint8_t tail[] = {0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3};
        memcpy(adapter1 + len1, tail, sizeof tail);
        len1 += sizeof tail;
    }

    // ---- Adapter 2 (called from 0x4960C76): al = ProbeStrongSetExisting(r15, rsi) ----
    uint8_t* const adapter2 = reserve(48);
    size_t len2 = 0;
    {
        const uint8_t head[] = {0x48, 0x83, 0xEC, 0x28, 0x4C, 0x89, 0xF9, 0x48, 0x89, 0xF2, 0x48, 0xB8};
        memcpy(adapter2 + len2, head, sizeof head);
        len2 += sizeof head;
        const uint64_t fn = reinterpret_cast<uint64_t>(&ProbeStrongSetExisting);
        memcpy(adapter2 + len2, &fn, 8);
        len2 += 8;
        const uint8_t tail[] = {0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3};
        memcpy(adapter2 + len2, tail, sizeof tail);
        len2 += sizeof tail;
    }

    // ---- Adapter 3 (called from 0x4961370, replacing mov ecx,18h; call operator new): ----
    // Calls ProbeStrongSetNew(&[r12+8], rsi):
    //   - if al == 0 (duplicate): returns cl = 1, rax = 0 -> inline `test cl,cl; jnz 0x49613D1` skips alloc.
    //   - if al != 0 (not found): calls stock d.fnOpNew(0x18), returns rax = ptr (or 0 on OOM), cl = 0.
    uint8_t* const adapter3 = reserve(80);
    size_t len3 = 0;
    {
        const uint8_t head[] = {0x48, 0x83, 0xEC, 0x28, 0x49, 0x8D, 0x4C, 0x24, 0x08, 0x48, 0x89, 0xF2, 0x48, 0xB8};
        memcpy(adapter3 + len3, head, sizeof head);
        len3 += sizeof head;
        const uint64_t fnProbe = reinterpret_cast<uint64_t>(&ProbeStrongSetNew);
        memcpy(adapter3 + len3, &fnProbe, 8);
        len3 += 8;
        const uint8_t mid[] = {
            0xFF, 0xD0,                    // call ProbeStrongSetNew
            0x84, 0xC0,                    // test al, al
            0x75, 0x09,                    // jnz not_dup (+9 bytes)
            0xB1, 0x01,                    // mov cl, 1 (duplicate)
            0x31, 0xC0,                    // xor eax, eax
            0x48, 0x83, 0xC4, 0x28, 0xC3,  // add rsp, 28h; ret
            0xB9, 0x18, 0x00, 0x00, 0x00,  // not_dup: mov ecx, 18h
            0x48, 0xB8                     // mov rax, d.fnOpNew
        };
        memcpy(adapter3 + len3, mid, sizeof mid);
        len3 += sizeof mid;
        const uint64_t fnNew = reinterpret_cast<uint64_t>(d.fnOpNew);
        memcpy(adapter3 + len3, &fnNew, 8);
        len3 += 8;
        const uint8_t tail[] = {
            0xFF, 0xD0,                    // call operator new(0x18)
            0x31, 0xC9,                    // xor ecx, ecx (cl = 0: not duplicate)
            0x48, 0x83, 0xC4, 0x28, 0xC3   // add rsp, 28h; ret
        };
        memcpy(adapter3 + len3, tail, sizeof tail);
        len3 += sizeof tail;
    }

    // Shared UNWIND_INFO (prolog = 4B `sub rsp, 28h` -> UWOP_ALLOC_SMALL 0x28 = 0x42) and RUNTIME_FUNCTION[3].
    uint8_t* const unwindMem = reserve(16);
    const uint8_t unwind28[8] = {0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00};
    memcpy(unwindMem, unwind28, sizeof unwind28);
    auto* const funcTable = reinterpret_cast<RUNTIME_FUNCTION*>(reserve(3 * sizeof(RUNTIME_FUNCTION)));
    funcTable[0] = {static_cast<DWORD>(adapter1 - page), static_cast<DWORD>((adapter1 - page) + len1),
                    static_cast<DWORD>(unwindMem - page)};
    funcTable[1] = {static_cast<DWORD>(adapter2 - page), static_cast<DWORD>((adapter2 - page) + len2),
                    static_cast<DWORD>(unwindMem - page)};
    funcTable[2] = {static_cast<DWORD>(adapter3 - page), static_cast<DWORD>((adapter3 - page) + len3),
                    static_cast<DWORD>(unwindMem - page)};

    // Prepare all 5 inline code patches and validate every rel32 displacement before writing anything.
    // Patch 1 at 0x4960927 (32 B inside 496 B dead Loop1+Loop2 block):
    //   call adapter1; xor r14d,r14d; mov qword [rsp+60h],0; mov dword [rbp+2A8h],0; jmp 0x4960B17
    uint8_t p1[32] = {
        0xE8, 0, 0, 0, 0,
        0x45, 0x31, 0xF6,
        0x48, 0xC7, 0x44, 0x24, 0x60, 0x00, 0x00, 0x00, 0x00,
        0xC7, 0x85, 0xA8, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0xE9, 0, 0, 0, 0
    };
    // Patch 2 at 0x4960C76 (13 B inside 293 B dead FGCObject probe block):
    //   call adapter2; movzx esi, al; jmp 0x4960D9B
    uint8_t p2[13] = {
        0xE8, 0, 0, 0, 0,
        0x0F, 0xB6, 0xF0,
        0xE9, 0, 0, 0, 0
    };
    // Patch 3 at 0x4961370 (exact 10 B replacing `mov ecx, 18h; call operator new`):
    //   call adapter3; test cl, cl; jnz 0x49613D1; nop
    uint8_t p3[10] = {
        0xE8, 0, 0, 0, 0,
        0x84, 0xC9,
        0x75, static_cast<uint8_t>(static_cast<int8_t>(newSkipRel)),
        0x90
    };
    // Patch 4A at 0x4960EC3 (20 B inside 107 B block):
    //   movzx esi, byte ptr [r15+rcx*8+0Ch]; inc dword ptr [r15+rcx*8+8]; mov r12, [rbp+40h]; jmp 0x4960F93
    uint8_t p4a[20] = {
        0x41, 0x0F, 0xB6, 0x74, 0xCF, 0x0C,
        0x41, 0xFF, 0x44, 0xCF, 0x08,
        0x4C, 0x8B, 0x65, 0x40,
        0xE9, 0, 0, 0, 0
    };
    // Patch 4B at 0x4961494 (14 B inside 153 B block):
    //   movzx esi, byte ptr [rdx+rcx*8+0Ch]; inc dword ptr [rdx+rcx*8+8]; jmp 0x49615D8
    uint8_t p4b[14] = {
        0x0F, 0xB6, 0x74, 0xCA, 0x0C,
        0xFF, 0x44, 0xCA, 0x08,
        0xE9, 0, 0, 0, 0
    };
    auto fillJumpRel = [](uint8_t* dstRel, const uint8_t* siteAfterRel, const uint8_t* target) -> bool {
        const int64_t r = target - siteAfterRel;
        if (r != static_cast<int32_t>(r)) return false;
        const int32_t r32 = static_cast<int32_t>(r);
        memcpy(dstRel, &r32, 4);
        return true;
    };
    if (!fillJumpRel(p1 + 1, d.loop1Patch + 5, adapter1) ||
        !fillJumpRel(p1 + 28, d.loop1Patch + 32, d.afterLoop2) ||
        !fillJumpRel(p2 + 1, d.probeExistingPatch + 5, adapter2) ||
        !fillJumpRel(p2 + 9, d.probeExistingPatch + 13, d.probeExistingResume) ||
        !fillJumpRel(p3 + 1, d.newLoopPatch + 5, adapter3) ||
        !fillJumpRel(p4a + 16, d.mapPatchExisting + 20, d.mapJoinExisting) ||
        !fillJumpRel(p4b + 10, d.mapPatchNew + 14, d.mapJoinNew)) {
        FreeOwnCode(page);
        return false;
    }

    if (!rollback::SealExecMemoryOrFree(page, 4096, "preloadfast")) return false;
    if (!rollback::RegisterUnwindOrFree(page, funcTable, 3, "preloadfast")) return false;

    g_softGet = reinterpret_cast<SoftGetFn>(d.fnSoftGet);
    g_arrayAdd = reinterpret_cast<ArrayAddFn>(d.fnArrayAdd);

    const rollback::PatchSite sites[5] = {
        rollback::PatchSite::MakeCode(d.loop1Patch, p1, sizeof p1),
        rollback::PatchSite::MakeCode(d.probeExistingPatch, p2, sizeof p2),
        rollback::PatchSite::MakeCode(d.newLoopPatch, p3, sizeof p3),
        rollback::PatchSite::MakeCode(d.mapPatchExisting, p4a, sizeof p4a),
        rollback::PatchSite::MakeCode(d.mapPatchNew, p4b, sizeof p4b),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        sites, page, {funcTable, true}, liveExposed, "preloadfast");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_softGet = nullptr;
            g_arrayAdd = nullptr;
        }
        return false;
    }

    g_installed.store(true, std::memory_order_release);
    return true;
}

}  // namespace

bool PreloadCompleteFastDiscover(const GameModule& game, PreloadCompleteFastInfo* out, const char** missing)
{
    PreloadCompleteFastInfo d{};
    auto fail = [&](const char* what) {
        if (missing && !*missing) *missing = what;
        return false;
    };
    auto one = [&](const char* pat, const char* what) -> uint8_t* {
        const auto hits = FindAll(game.text, ParsePattern(pat));
        if (hits.size() != 1) {
            fail(what);
            return nullptr;
        }
        return hits[0];
    };

    uint8_t* const loop1Init = one(kLoop1Head, "OnPreloadComplete Loop 1");
    uint8_t* const loop2 = one(kLoop2Head, "OnPreloadComplete dead Loop 2");
    uint8_t* const probe = one(kProbeExisting, "OnPreloadComplete existing-group probe");
    uint8_t* const newLoop = one(kNewLoopHead, "OnPreloadComplete new-group loop");
    if (!loop1Init || !loop2 || !probe || !newLoop) return false;

    d.loop1Patch = loop1Init + kLoop1PatchOff;
    d.afterLoop2 = loop2 + kAfterLoop2Off;
    d.probeExistingPatch = probe + kProbeExistingPatchOff;
    d.probeExistingResume = probe + kProbeExistingResumeOff;
    d.mapPatchExisting = probe + kMapPatchExistingOff;
    d.mapJoinExisting = probe + kMapJoinExistingOff;
    d.newLoopPatch = newLoop + kNewLoopPatchOff;
    d.newLoopSkip = newLoop + kNewLoopSkipOff;
    d.mapPatchNew = newLoop + kMapPatchNewOff;
    d.mapJoinNew = newLoop + kMapJoinNewOff;

    // Cross-validate relative structure inside UVAltarPreloadSubsystem::OnPreloadComplete.
    if (loop2 <= d.loop1Patch || probe <= loop2 || newLoop <= probe)
        return fail("OnPreloadComplete block ordering");
    if (loop2 - d.loop1Patch != 0x171 || probe - d.loop1Patch != 0x339 || newLoop - d.loop1Patch != 0xA39)
        return fail("OnPreloadComplete block offsets");

    if (loop1Init[kLoop1SoftGet1] != 0xE8 || loop1Init[kLoop1SoftGet2] != 0xE8 || loop1Init[kLoop1ArrAdd] != 0xE8)
        return fail("Loop 1 call opcodes");
    d.fnSoftGet = RipTarget(loop1Init + kLoop1SoftGet1, 1, 5);
    if (RipTarget(loop1Init + kLoop1SoftGet2, 1, 5) != d.fnSoftGet)
        return fail("Loop 1 duplicate TSoftObjectPtr::Get mismatch");
    d.fnArrayAdd = RipTarget(loop1Init + kLoop1ArrAdd, 1, 5);
    if (loop2[kLoop2DeadGet] != 0xE8 || RipTarget(loop2 + kLoop2DeadGet, 1, 5) != d.fnSoftGet)
        return fail("dead Loop 2 TSoftObjectPtr::Get mismatch");

    if (d.newLoopPatch[5] != 0xE8)
        return fail("new-group operator new call opcode");
    d.fnOpNew = RipTarget(d.newLoopPatch + 5, 1, 5);
    if (!game.text.Contains(d.fnOpNew))
        return fail("new-group operator new target out of text");

    if (!MatchesAt(d.afterLoop2, ParsePattern(kAfterLoop2Bytes)))
        return fail("post-Loop-2 target bytes");
    if (!MatchesAt(d.probeExistingResume, ParsePattern(kProbeExistingResumeBytes)))
        return fail("existing-group probe resume bytes");
    if (!MatchesAt(probe + kMapHitExistingOff, ParsePattern(kMapHitExistingBytes)) ||
        !MatchesAt(d.mapPatchExisting, ParsePattern(kMapPatchExistingBytes)) ||
        !MatchesAt(d.mapJoinExisting, ParsePattern(kMapJoinExistingBytes)))
        return fail("existing-group TMap triple-lookup bytes");
    if (!MatchesAt(d.newLoopSkip, ParsePattern(kNewLoopSkipBytes)))
        return fail("new-group duplicate skip target bytes");
    if (!MatchesAt(newLoop + kMapHitNewOff, ParsePattern(kMapHitNewBytes)) ||
        !MatchesAt(d.mapPatchNew, ParsePattern(kMapPatchNewBytes)) ||
        !MatchesAt(d.mapJoinNew, ParsePattern(kMapJoinNewBytes)))
        return fail("new-group TMap triple-lookup bytes");

    if (out) *out = d;
    return true;
}

bool InstallPreloadCompleteFast(bool beforeGameCode)
{
    if (!beforeGameCode) {
        Log("[preloadfast] PreloadCompleteFast: start-up only (loaded late here), not installed");
        return false;
    }
    PreloadCompleteFastInfo d{};
    const char* missing = nullptr;
    if (!PreloadCompleteFastDiscover(Game(), &d, &missing)) {
        Log("[preloadfast] PreloadCompleteFast: game code not recognised (%s): off", missing ? missing : "?");
        return false;
    }
    if (!InstallPatches(d, /*liveExposed=*/!beforeGameCode)) {
        Log("[preloadfast] PreloadCompleteFast: patch failed: off");
        return false;
    }
    const auto& g = Game();
    Log("[preloadfast] PreloadCompleteFast installed: Loop1/DeadLoop2=exe+0x%X->0x%X, StrongProbe=exe+0x%X/0x%X, "
        "RefMapFast=exe+0x%X/0x%X (SoftGet=0x%X, ArrayAdd=0x%X)",
        RvaOf(g, d.loop1Patch), RvaOf(g, d.afterLoop2), RvaOf(g, d.probeExistingPatch), RvaOf(g, d.newLoopPatch),
        RvaOf(g, d.mapPatchExisting), RvaOf(g, d.mapPatchNew), RvaOf(g, d.fnSoftGet), RvaOf(g, d.fnArrayAdd));
    return true;
}

void LogPreloadCompleteFastStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    const uint64_t b = g_batches.load(std::memory_order_relaxed);
    if (b == g_loggedBatches) return;
    g_loggedBatches = b;
    Log("[preloadfast] batches=%llu, assets=%llu, deadLoop2Skipped=%llu, tempFGCObjectProbesSaved=%llu, newBatchDupsSaved=%llu",
        static_cast<unsigned long long>(b),
        static_cast<unsigned long long>(g_assetsScanned.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_deadLoopsSkipped.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_tempProbesSaved.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_newDupsSaved.load(std::memory_order_relaxed)));
}

// ---- self-test helpers ----

uint8_t PreloadCompleteFastTestProbe(const uint8_t* set, const void* obj)
{
    return ProbeStrongSetNotFoundCore(set, obj);
}

void PreloadCompleteFastTestResolve(uint8_t* request, void* loadedObjectsArray,
                                    void* (*fakeSoftGet)(void*), int32_t (*fakeArrayAdd)(void*, void* const*))
{
    const SoftGetFn prevGet = g_softGet;
    const ArrayAddFn prevAdd = g_arrayAdd;
    g_softGet = fakeSoftGet;
    g_arrayAdd = fakeArrayAdd;
    ResolvePreloadAssetsFast(request, loadedObjectsArray);
    g_softGet = prevGet;
    g_arrayAdd = prevAdd;
}

}  // namespace opf
