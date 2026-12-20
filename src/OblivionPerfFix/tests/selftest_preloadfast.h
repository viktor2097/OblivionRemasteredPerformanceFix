// PreloadCompleteFast self-test (UVAltarPreloadSubsystem::OnPreloadComplete):
// 1. Exact PE discovery of all 12 RVAs on build 19115871.
// 2. Differential unit test of ResolvePreloadAssetsFast vs stock Loop 1 (exact LoadedObjects output,
// single TSoftObjectPtr::Get per non-null ref, zero dead Loop 2 re-scan, zero SubPathString copies).
// 3. Differential unit test of ProbeStrongSetNotFound vs stock MurmurFinalize32(ptr >> 4) TSet probe
// (inline hash, heap hash with collisions, empty set, null GCObject slot, cycle guard).
// 4. Live install on mapped PE + live execution verification of in-place Patch 4A (0x4960EC3) and
// Patch 4B (0x4961494) x64 machine instructions on synthetic TMap entries.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace preloadfast_test {

struct alignas(8) FakeSoftPtr {
    int32_t weakIndex;
    int32_t weakSerial;
    uint64_t pkgName;       // +0x08 (0 = null soft ref)
    uint64_t assetName;     // +0x10
    void* subPathData;      // +0x18 (FString Data)
    int32_t subPathNum;     // +0x20
    int32_t subPathMax;     // +0x24
};
static_assert(sizeof(FakeSoftPtr) == 0x28, "TSoftObjectPtr size must be 0x28");

struct FakeRequest {
    uint8_t pad[0x10];
    FakeSoftPtr* assetsData;  // +0x10
    int32_t assetsNum;        // +0x18
    int32_t assetsMax;        // +0x1C
};
static_assert(offsetof(FakeRequest, assetsData) == 0x10 && offsetof(FakeRequest, assetsNum) == 0x18, "Request layout");

struct FakeLoadedArr {
    std::vector<void*> items;
};

struct alignas(8) FakeStrongGcObj {
    void* vtable;   // +0x00
    uint64_t flags; // +0x08
    void* obj;      // +0x10
};
static_assert(offsetof(FakeStrongGcObj, obj) == 0x10 && sizeof(FakeStrongGcObj) == 0x18, "FStrongObjectPtr layout");

struct alignas(8) FakeSetSlot {
    FakeStrongGcObj* gcObj;  // +0x00
    int32_t nextId;          // +0x08
    int32_t pad;             // +0x0C
};
static_assert(sizeof(FakeSetSlot) == 0x10, "TSet<TStrongObjectPtr> slot stride must be 0x10");

struct alignas(8) FakeRefMapEntry {
    void* obj;      // +0x00
    int32_t count;  // +0x08
    uint8_t type;   // +0x0C
    uint8_t pad[3];
    int32_t nextId; // +0x10
    int32_t pad2;
};
static_assert(sizeof(FakeRefMapEntry) == 0x18 && offsetof(FakeRefMapEntry, count) == 0x08 &&
                  offsetof(FakeRefMapEntry, type) == 0x0C,
              "this+0x2F8 TMap entry layout");

static int g_softGetCalls = 0;
static void* FakeSoftGet(void* p)
{
    ++g_softGetCalls;
    auto* s = static_cast<FakeSoftPtr*>(p);
    // Simulate unresolved soft ref when assetName == 0xDEAD
    if (s->assetName == 0xDEADu) return nullptr;
    s->weakIndex = static_cast<int32_t>(s->assetName & 0xFFFFu);
    return reinterpret_cast<void*>(0x10000000ull + s->assetName * 0x100ull);
}

static int32_t FakeArrayAdd(void* arr, void* const* itemPtr)
{
    auto* a = static_cast<FakeLoadedArr*>(arr);
    a->items.push_back(*itemPtr);
    return static_cast<int32_t>(a->items.size() - 1);
}

static uint32_t RefHash(const void* obj)
{
    uint32_t h = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(obj) >> 4);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

static void SetTSetFields(uint8_t* set, const FakeSetSlot* data, int32_t arrayNum, int32_t numFree,
                          int32_t hashInline, const int32_t* hashSecondary, uint32_t hashSize)
{
    memset(set, 0, 0x50);
    memcpy(set + 0x00, &data, 8);
    memcpy(set + 0x08, &arrayNum, 4);
    memcpy(set + 0x34, &numFree, 4);
    memcpy(set + 0x38, &hashInline, 4);
    memcpy(set + 0x40, &hashSecondary, 8);
    memcpy(set + 0x48, &hashSize, 4);
}

}  // namespace preloadfast_test

static void PreloadCompleteFastRun(const GameModule& game)
{
    using namespace preloadfast_test;
    printf("\nPreloadCompleteFast (UVAltarPreloadSubsystem::OnPreloadComplete)\n");

    // 1. Exact PE discovery on build 19115871
    PreloadCompleteFastInfo d{};
    const char* missing = nullptr;
    const bool found = PreloadCompleteFastDiscover(game, &d, &missing);
    Check(found, "preloadfast: PE discovery on mapped exe");
    if (!found) {
        printf(" preloadfast: first mismatch: %s\n", missing ? missing : "?");
        return;
    }
    if (game.timeDateStamp == 0xF19077A4u) {
        Check(d.loop1Patch - game.base == 0x4960927 && d.afterLoop2 - game.base == 0x4960B17 &&
                  d.fnSoftGet - game.base == 0x27BD190 && d.fnArrayAdd - game.base == 0xEDCEC0,
              "preloadfast: Loop1/DeadLoop2 RVAs (0x4960927->0x4960B17, SoftGet=0x27BD190, ArrayAdd=0xEDCEC0)");
        Check(d.probeExistingPatch - game.base == 0x4960C76 && d.probeExistingResume - game.base == 0x4960D9B &&
                  d.newLoopPatch - game.base == 0x4961370 && d.newLoopSkip - game.base == 0x49613D1 &&
                  d.fnOpNew - game.base == 0x4702CB0,
              "preloadfast: StrongObjectPtr TSet probe RVAs (0x4960C76->0x4960D9B, 0x4961370->0x49613D1, opNew=0x4702CB0)");
        Check(d.mapPatchExisting - game.base == 0x4960EC3 && d.mapJoinExisting - game.base == 0x4960F93 &&
                  d.mapPatchNew - game.base == 0x4961494 && d.mapJoinNew - game.base == 0x49615D8,
              "preloadfast: RefMap triple-lookup RVAs (0x4960EC3->0x4960F93, 0x4961494->0x49615D8)");
    }

    // 2. Differential test of ResolvePreloadAssetsFast vs stock Loop 1
    {
        FakeSoftPtr elems[5]{};
        elems[0] = {0, 0, 1, 0x11, reinterpret_cast<void*>(0x1234), 4, 8};       // valid
        elems[1] = {0, 0, 0, 0x22, nullptr, 0, 0};                               // null PackageName -> skipped
        elems[2] = {0, 0, 2, 0xDEAD, reinterpret_cast<void*>(0x5678), 3, 8};     // unresolved -> triggers stock dead Loop 2!
        elems[3] = {0, 0, 3, 0x33, nullptr, 0, 0};                               // valid
        elems[4] = {0, 0, 1, 0x11, reinterpret_cast<void*>(0x1234), 4, 8};       // duplicate valid (must preserve order/count)

        FakeSoftPtr origElems[5]{};
        memcpy(origElems, elems, sizeof(elems));

        FakeRequest req{};
        req.assetsData = elems;
        req.assetsNum = 5;
        req.assetsMax = 5;
        FakeLoadedArr out{};
        g_softGetCalls = 0;

        PreloadCompleteFastTestResolve(reinterpret_cast<uint8_t*>(&req), &out, &FakeSoftGet, &FakeArrayAdd);
        const bool exactItems =
            out.items.size() == 3 &&
            out.items[0] == reinterpret_cast<void*>(0x10001100ull) &&
            out.items[1] == reinterpret_cast<void*>(0x10003300ull) &&
            out.items[2] == reinterpret_cast<void*>(0x10001100ull);
        // Stock would call SoftGet 2*(3 valid) + 1*(unresolved) + 4*(dead Loop 2) = 11 times; fast calls it ONCE per non-null ref = 4!
        const bool singleCall = (g_softGetCalls == 4);
        const bool origElemsUntouched = (memcmp(elems, origElems, sizeof(elems)) == 0);
        Check(exactItems && singleCall && origElemsUntouched,
              "preloadfast: ResolvePreloadAssetsFast bit-identical output, 1x SoftGet/ref, entire original elements untouched");
    }

    // 3. Differential test of ProbeStrongSetNotFound
    {
        uint8_t set[0x50]{};
        void* const objA = reinterpret_cast<void*>(0x000001A2B3C4D010ull);
        void* const objB = reinterpret_cast<void*>(0x000001A2B3C4D080ull);
        void* const objC = reinterpret_cast<void*>(0x000001A2B3C4D990ull);
        FakeStrongGcObj gcA{nullptr, 0, objA};
        FakeStrongGcObj gcB{nullptr, 0, objB};

        // 3a. Empty set (ArrayNum == NumFreeIndices) -> returns 1 (not found)
        FakeSetSlot slots[4]{};
        SetTSetFields(set, slots, 3, 3, 0, nullptr, 1);
        Check(PreloadCompleteFastTestProbe(set, objA) == 1,
              "preloadfast: empty TSet returns 1 (not found)");

        // 3b. Inline hash (hashSize == 1), includes a null FGCObject* slot in chain
        slots[0] = {nullptr, 1, 0};
        slots[1] = {&gcA, 2, 0};
        slots[2] = {&gcB, -1, 0};
        SetTSetFields(set, slots, 3, 0, 0, nullptr, 1);
        Check(PreloadCompleteFastTestProbe(set, objA) == 0 &&
                  PreloadCompleteFastTestProbe(set, objB) == 0 &&
                  PreloadCompleteFastTestProbe(set, objC) == 1,
              "preloadfast: inline hash finds present objects (0) and misses absent (1) with null slot in chain");

        // 3c. Secondary heap hash (hashSize == 16) using exact MurmurFinalize32(ptr >> 4)
        int32_t buckets[16];
        for (int i = 0; i < 16; ++i) buckets[i] = -1;
        const uint32_t bA = RefHash(objA) & 15u;
        const uint32_t bB = RefHash(objB) & 15u;
        slots[0] = {&gcA, buckets[bA], 0};
        buckets[bA] = 0;
        slots[1] = {&gcB, buckets[bB], 0};
        buckets[bB] = 1;
        SetTSetFields(set, slots, 2, 0, -1, buckets, 16);
        Check(PreloadCompleteFastTestProbe(set, objA) == 0 &&
                  PreloadCompleteFastTestProbe(set, objB) == 0 &&
                  PreloadCompleteFastTestProbe(set, objC) == 1,
              "preloadfast: secondary heap hash matches MurmurFinalize32(ptr>>4) bucket layout");

        // 3d. Cycle guard on corrupted HashNextId
        slots[0] = {&gcA, 1, 0};
        slots[1] = {&gcB, 0, 0};
        SetTSetFields(set, slots, 2, 0, 0, nullptr, 1);
        Check(PreloadCompleteFastTestProbe(set, objC) == 1,
              "preloadfast: cycle guard terminates cleanly on corrupted HashNextId");
    }

    // 4. Live install on mapped PE + verify exact machine opcodes & live execution of Patch 4A & 4B bytes!
    const bool inst = InstallPreloadCompleteFast(true);
    Check(inst, "preloadfast: InstallPreloadCompleteFast succeeds on mapped PE");
    if (inst) {
        const uint8_t* const a1 = RipTarget(d.loop1Patch, 1, 5);
        const uint8_t* const a2 = RipTarget(d.probeExistingPatch, 1, 5);
        const uint8_t* const a3 = RipTarget(d.newLoopPatch, 1, 5);
        DWORD64 b1 = 0, b2 = 0, b3 = 0;
        const bool unwindOk =
            RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(a1 + 4), &b1, nullptr) != nullptr &&
            RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(a2 + 4), &b2, nullptr) != nullptr &&
            RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(a3 + 4), &b3, nullptr) != nullptr;
        const bool adaptersOk =
            a1[0] == 0x48 && a1[1] == 0x83 && a1[2] == 0xEC && a1[3] == 0x28 && a1[28] == 0xC3 &&
            a2[0] == 0x48 && a2[1] == 0x83 && a2[2] == 0xEC && a2[3] == 0x28 && a2[26] == 0xC3 &&
            a3[0] == 0x48 && a3[1] == 0x83 && a3[2] == 0xEC && a3[3] == 0x28 && a3[36] == 0xC3 && a3[60] == 0xC3;
        const bool opcodesOk =
            d.loop1Patch[0] == 0xE8 && d.loop1Patch[27] == 0xE9 &&
            RipTarget(d.loop1Patch + 27, 1, 5) == d.afterLoop2 &&
            d.probeExistingPatch[0] == 0xE8 && d.probeExistingPatch[8] == 0xE9 &&
            RipTarget(d.probeExistingPatch + 8, 1, 5) == d.probeExistingResume &&
            d.newLoopPatch[0] == 0xE8 && d.newLoopPatch[5] == 0x84 && d.newLoopPatch[6] == 0xC9 &&
            d.newLoopPatch[7] == 0x75 &&
            (d.newLoopPatch + 9 + static_cast<int8_t>(d.newLoopPatch[8])) == d.newLoopSkip &&
            d.mapPatchExisting[0] == 0x41 && d.mapPatchExisting[15] == 0xE9 &&
            d.mapPatchNew[0] == 0x0F && d.mapPatchNew[9] == 0xE9 &&
            RipTarget(d.mapPatchExisting + 15, 1, 5) == d.mapJoinExisting &&
            RipTarget(d.mapPatchNew + 9, 1, 5) == d.mapJoinNew &&
            adaptersOk && unwindOk;
        Check(opcodesOk, "preloadfast: all 5 patch sites, 3 call-entered adapters, and UNWIND_INFO registered");

        // Execute the exact 15-byte Patch 4A body & 9-byte Patch 4B body copied from the patched mapped PE!
        uint8_t* const exec = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
        bool execOk = false;
        if (exec) {
            // Harness A: uint64_t Test4A(void* r15_data, uint64_t rcx_idx3, void* fakeRbp)
            // push rbp; push rsi; push r12; push r15; mov r15, rcx; mov rcx, rdx; mov rbp, r8;
            // <15 bytes from d.mapPatchExisting>;
            // mov rax, r12; shl rax, 8; or rax, rsi; pop r15; pop r12; pop rsi; pop rbp; ret
            uint8_t* a = exec;
            const uint8_t aPre[] = {0x55, 0x56, 0x41, 0x54, 0x41, 0x57, 0x49, 0x89, 0xCF, 0x48, 0x89, 0xD1, 0x4C, 0x89, 0xC5};
            const uint8_t aPost[] = {0x4C, 0x89, 0xE0, 0x48, 0xC1, 0xE0, 0x08, 0x48, 0x09, 0xF0, 0x41, 0x5F, 0x41, 0x5C, 0x5E, 0x5D, 0xC3};
            memcpy(a, aPre, sizeof aPre);
            memcpy(a + sizeof aPre, d.mapPatchExisting, 15);
            memcpy(a + sizeof aPre + 15, aPost, sizeof aPost);

            // Harness B: uint32_t Test4B(void* rdx_data, uint64_t rcx_idx3)
            // push rsi; mov rax, rcx; mov rcx, rdx; mov rdx, rax;
            // <9 bytes from d.mapPatchNew>;
            // mov eax, esi; pop rsi; ret
            uint8_t* b = exec + 128;
            const uint8_t bPre[] = {0x56, 0x48, 0x89, 0xC8, 0x48, 0x89, 0xD1, 0x48, 0x89, 0xC2};
            const uint8_t bPost[] = {0x89, 0xF0, 0x5E, 0xC3};
            memcpy(b, bPre, sizeof bPre);
            memcpy(b + sizeof bPre, d.mapPatchNew, 9);
            memcpy(b + sizeof bPre + 9, bPost, sizeof bPost);

            FlushInstructionCache(GetCurrentProcess(), exec, 256);

            FakeRefMapEntry entries[3]{};
            entries[2].count = 7;
            entries[2].type = 2;
            uint8_t fakeRbp[0x60]{};
            const uint64_t sentinelR12 = 0x123456789ABC00ull;
            memcpy(fakeRbp + 0x40, &sentinelR12, 8);

            using FnA = uint64_t (*)(void*, uint64_t, void*);
            using FnB = uint32_t (*)(void*, uint64_t);
            // index 2 -> rcx = idx + idx*2 = 6 (rcx*8 == 2 * 0x18)
            const uint64_t resA = reinterpret_cast<FnA>(a)(entries, 6, fakeRbp);
            const bool okA = (entries[2].count == 8 && (resA & 0xFFu) == 2 && (resA >> 8) == sentinelR12);
            const uint32_t resB = reinterpret_cast<FnB>(b)(entries, 6);
            const bool okB = (entries[2].count == 9 && resB == 2);
            execOk = okA && okB;
            VirtualFree(exec, 0, MEM_RELEASE);
        }
        Check(execOk, "preloadfast: live execution of Patch 4A & 4B opcodes increments refcount and loads type/r12");
    }
}
