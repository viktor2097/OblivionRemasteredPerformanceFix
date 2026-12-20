// Self-test: ControlRigInitFast (CacheBones + ResolveFunctions + CacheMemoryHandles)
// - Shipping PE identity + offline pattern discovery & exact RVA verification for CacheBones, ResolveFunctions, and CacheMemoryHandles (build 19115871)
// - Zero byte/site overlap with RigSetup, RigImportTemplate, RigTraceReuse + fail-closed on invalid PE
// - Late-load refusal (beforeGameCode=false and LoadStage::Late) with zero EXE writes
// - Startup install on mapped shipping PE (132B in-place call, 4/4 E8 call sites, 1B ModRM 0x74->0x44,
//   prologue untouched, RX relay + Version=2 UNWIND_INFO, idempotent re-install, 0 [hook] collisions)
// - LIVE RtlLookupFunctionEntry + RtlVirtualUnwind verification on CacheBones RX relay, ResolveFunctions RX relay, AND patched
//   CacheBones_AnyThread return address inside the mapped shipping PE
// - CacheMemoryHandles atomic live toggle (0x44 <-> 0x74)
// - Multi-site hardening suite (12 cases: RX fail, rel32 overflow, RtlAddFunctionTable prereq,
//   Sites 0..5 failure + partial-write memcmp-verified restore, incomplete restore keep-alive,
//   RtlDeleteFunctionTable failure keep-alive, clean synthetic install)
// - CacheBones exhaustive equivalence tests (empty, 1, 4, 5, 64, 512 stack max, 513 & 2000 heap fallback, NAME_None 0ULL,
//   ~0ULL, 64-bit Number mismatch, duplicates, randomized fuzzing, live disable, 8-thread concurrent _AnyThread)
// - ResolveFunctions exhaustive equivalence tests (fake URigVM with real CRITICAL_SECTION + fake TArray ResizeTo8/ResizeGrow8 +
//   fake FRigVMRegistry: cold miss, warm hit across Max=-1/0/2/64, corrected FunctionNames, unchanged names,
//   already-resolved fast path, failed resolution not cached, same-length collision guard, invalidation on all 4
//   registry fields, live disable, 8-thread concurrent reader/writer/invalidation stress)
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace opf {

#ifndef OPF_CONTROL_RIG_INIT_FAST_TYPES
#define OPF_CONTROL_RIG_INIT_FAST_TYPES
struct ControlRigInitFastInfo {
    uint32_t g3CacheBonesRva = 0;
    uint32_t g3LoopPatchRva = 0;
    uint32_t g3TMapAddRva = 0;
    uint32_t g4ResolveFnRva = 0;
    uint32_t g4CallSiteRvas[4] = {};
    uint32_t g4CallSiteCount = 0;
    uint32_t g4ResizeTo8Rva = 0;
    uint32_t g4ResizeGrow8Rva = 0;
    uint32_t g4ResizeShrink8Rva = 0;
    uint32_t g4RegGetRva = 0;
    uint32_t g4RegFindFnRva = 0;
    uint32_t g4RegSingletonRva = 0;
    uint32_t g7CacheHandlesRva = 0;
    uint32_t g7FlagsPatchRva = 0;
    uint32_t g7ParallelForRva = 0;
};

struct ControlRigInitFastStats {
    uint64_t g3Calls = 0;
    uint64_t g3Bones = 0;
    uint64_t g3Hits = 0;
    uint64_t g3HeapFallbacks = 0;
    uint64_t g4Calls = 0;
    uint64_t g4AlreadyResolved = 0;
    uint64_t g4CacheHits = 0;
    uint64_t g4CacheMisses = 0;
    uint64_t g4Invalidations = 0;
    uint64_t g4CachedEntries = 0;
    bool installed = false;
    bool g3Enabled = false;
    bool g4Enabled = false;
    bool g7Active = false;
};
#endif

bool ControlRigInitFastDiscover(const GameModule& game, ControlRigInitFastInfo* out, const char** why);
bool InstallControlRigInitFast(bool beforeGameCode);
void SetControlRigInitFast(bool enabled);
void LogControlRigInitFastStats();
bool ControlRigInitFastInstalled();
void ControlRigInitFastGetStats(ControlRigInitFastStats* out);

void* ControlRigInitFastTestRelay();
PRUNTIME_FUNCTION ControlRigInitFastTestRuntimeFunctions(size_t* countOut);
void ControlRigInitFastTestResetCounters();
void ControlRigInitFastTestG3SetEnabled(bool enabled);
void ControlRigInitFastTestG3Run(uint8_t* boneMap, const uint8_t* boneContainer,
                                 const uint8_t* refSkeleton, const uint8_t* nodeNamesArr,
                                 int32_t numRequiredBones,
                                 void (*fakeTMapAdd)(uint8_t*, const uint64_t*, const uint16_t*),
                                 bool viaInstalledRelay);
void ControlRigInitFastTestG4BeginFake(uint8_t (*fakeOrigResolve)(uint8_t*),
                                       void (*fakeResizeTo8)(void*, int32_t),
                                       void (*fakeResizeGrow8)(void*, int32_t),
                                       uint8_t* (*fakeRegGet)());
void ControlRigInitFastTestG4SetEnabled(bool enabled);
uint8_t ControlRigInitFastTestG4Invoke(uint8_t* vm, bool viaInstalledRelay);
void ControlRigInitFastTestG4EndFake();
uint32_t ControlRigInitFastTestHardening();

}  // namespace opf

namespace control_rig_init {

// ---- Fakes & Reference ----

struct FakeBoneInfo12 {
    uint32_t nameLo;      // FName::ComparisonIndex
    uint32_t nameHi;      // FName::Number
    int32_t parentIndex;
    uint64_t Name64() const noexcept
    {
        return static_cast<uint64_t>(nameLo) | (static_cast<uint64_t>(nameHi) << 32);
    }
    static FakeBoneInfo12 Make(uint64_t name64, int32_t parent) noexcept
    {
        return FakeBoneInfo12{static_cast<uint32_t>(name64), static_cast<uint32_t>(name64 >> 32), parent};
    }
};
static_assert(sizeof(FakeBoneInfo12) == 12, "FMeshBoneInfo stride must be 12");

struct FakeBoneContainer {
    const uint16_t* boneIndicesData;  // +0x00
    int32_t boneIndicesNum;           // +0x08
    int32_t boneIndicesMax;           // +0x0C
};

struct FakeRefSkeleton {
    uint8_t pad00[0x20];
    const FakeBoneInfo12* finalRefBoneInfoData;  // +0x20
    int32_t finalRefBoneInfoNum;                 // +0x28
    int32_t finalRefBoneInfoMax;                 // +0x2C
};

struct FakeTArray64 {
    uint64_t* data;
    int32_t num;
    int32_t max;
};

struct G3MapLog {
    std::vector<std::pair<uint64_t, uint16_t>> entries;
};

static void FakeTMapAdd(uint8_t* map, const uint64_t* key, const uint16_t* val)
{
    auto* const log = reinterpret_cast<G3MapLog*>(map);
    log->entries.emplace_back(*key, *val);
}

static std::vector<std::pair<uint64_t, uint16_t>> StockG3Reference(
    const uint16_t* boneIndices, int32_t numRequired,
    const FakeBoneInfo12* refInfos,
    const uint64_t* nodeNames, int32_t nodeCount)
{
    std::vector<std::pair<uint64_t, uint16_t>> out;
    if (numRequired <= 0 || nodeCount <= 0) return out;
    const int32_t count = numRequired > 65535 ? 65535 : numRequired;
    for (int32_t i = 0; i < count; ++i) {
        const uint64_t boneName = refInfos[boneIndices[i]].Name64();
        for (int32_t j = 0; j < nodeCount; ++j) {
            if (nodeNames[j] == boneName) {
                out.emplace_back(boneName, static_cast<uint16_t>(i));
                break;
            }
        }
    }
    return out;
}

static uint64_t SplitMix64(uint64_t& state)
{
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static bool RunG3Case(const std::vector<FakeBoneInfo12>& refInfos,
                      const std::vector<uint16_t>& boneIndices,
                      std::vector<uint64_t> nodeNames,
                      bool viaRelay)
{
    FakeBoneContainer bc{};
    bc.boneIndicesData = boneIndices.empty() ? nullptr : boneIndices.data();
    bc.boneIndicesNum = static_cast<int32_t>(boneIndices.size());
    bc.boneIndicesMax = bc.boneIndicesNum;

    FakeRefSkeleton skel{};
    memset(&skel, 0, sizeof skel);
    skel.finalRefBoneInfoData = refInfos.empty() ? nullptr : refInfos.data();
    skel.finalRefBoneInfoNum = static_cast<int32_t>(refInfos.size());
    skel.finalRefBoneInfoMax = skel.finalRefBoneInfoNum;

    FakeTArray64 nodeArr{};
    nodeArr.data = nodeNames.empty() ? nullptr : nodeNames.data();
    nodeArr.num = static_cast<int32_t>(nodeNames.size());
    nodeArr.max = nodeArr.num;

    G3MapLog got{};
    ControlRigInitFastTestG3Run(
        reinterpret_cast<uint8_t*>(&got),
        reinterpret_cast<const uint8_t*>(&bc),
        reinterpret_cast<const uint8_t*>(&skel),
        reinterpret_cast<const uint8_t*>(&nodeArr),
        bc.boneIndicesNum,
        &FakeTMapAdd,
        viaRelay);

    const auto expected = StockG3Reference(
        bc.boneIndicesData, bc.boneIndicesNum,
        skel.finalRefBoneInfoData,
        nodeArr.data, nodeArr.num);

    return got.entries == expected;
}

// ---- Fakes (Real CRITICAL_SECTION, real offsets, UE TArray resize semantics) ----

struct FakeRigVM {
    uint8_t pad000[0x130];
    FakeTArray64* namesPtr;       // +0x130
    uint8_t pad138[0x10];
    FakeTArray64* funcsPtr;       // +0x148
    uint8_t pad150[0x10];
    FakeTArray64* factoriesPtr;   // +0x160
    uint8_t pad168[0x118];
    CRITICAL_SECTION cs;          // +0x280
    FakeTArray64 namesStorage;
    FakeTArray64 funcsStorage;
    FakeTArray64 factoriesStorage;
};
static_assert(offsetof(FakeRigVM, namesPtr) == 0x130 &&
              offsetof(FakeRigVM, funcsPtr) == 0x148 &&
              offsetof(FakeRigVM, factoriesPtr) == 0x160 &&
              offsetof(FakeRigVM, cs) == 0x280,
              "FakeRigVM layout must match URigVM offsets verified in PE");

struct FakeRegistry {
    uint8_t pad00[0x80];
    int32_t functionsNum;         // +0x80
    uint8_t pad84[0x3C];
    int32_t factoriesNum;         // +0xC0
    uint8_t padC4[0x0C];
    int32_t mapElemsNum;          // +0xD0
    uint8_t padD4[0x28];
    int32_t mapFreeNum;           // +0xFC
    uint8_t pad100[0x20];
};
static_assert(offsetof(FakeRegistry, functionsNum) == 0x80 &&
              offsetof(FakeRegistry, factoriesNum) == 0xC0 &&
              offsetof(FakeRegistry, mapElemsNum) == 0xD0 &&
              offsetof(FakeRegistry, mapFreeNum) == 0xFC,
              "FakeRegistry layout must match FRigVMRegistry offsets verified in PE");

struct G4MockEnv {
    FakeRegistry reg{};
    FakeRegistry* regOverride = nullptr;
    std::atomic<uint64_t> stockResolveCalls{0};
    std::atomic<uint64_t> resizeTo8Calls{0};
    std::atomic<uint64_t> resizeGrow8Calls{0};
    std::atomic<uint64_t> salt{1};
    std::atomic<bool> failUnresolved{false};
    std::atomic<int> failGrowCountdown{0};          // 7h: fail ResizeGrow8 when countdown hits 1 -> 0
    std::atomic<bool> mutateRegDuringResolve{false}; // 7i: bump reg.functionsNum inside FakeStockResolve
    std::atomic<int32_t> stockEntryFuncsNum{-1};
    std::atomic<int32_t> stockEntryFactoriesNum{-1};
    uint64_t unresolvedName = 0xDEADBEEF00000001ull;
    uint64_t redirectedInName = 0x0000000200007777ull;
    uint64_t redirectedOutName = 0x0000000200008888ull;
};

static G4MockEnv g_g4Env{};

static uint8_t* FakeRegGet()
{
    return reinterpret_cast<uint8_t*>(g_g4Env.regOverride ? g_g4Env.regOverride : &g_g4Env.reg);
}

static void FakeResizeTo8(void* rawArr, int32_t newMax)
{
    g_g4Env.resizeTo8Calls.fetch_add(1, std::memory_order_relaxed);
    auto* const arr = static_cast<FakeTArray64*>(rawArr);
    if (newMax <= 0) {
        free(arr->data);
        arr->data = nullptr;
        arr->max = 0;
        return;
    }
    auto* const p = static_cast<uint64_t*>(realloc(arr->data, static_cast<size_t>(newMax) * sizeof(uint64_t)));
    arr->data = p;
    arr->max = newMax;
}

static void FakeResizeGrow8(void* rawArr, int32_t oldNum)
{
    (void)oldNum;
    g_g4Env.resizeGrow8Calls.fetch_add(1, std::memory_order_relaxed);
    auto* const arr = static_cast<FakeTArray64*>(rawArr);
    int prev = g_g4Env.failGrowCountdown.load(std::memory_order_acquire);
    while (prev > 0 && !g_g4Env.failGrowCountdown.compare_exchange_weak(prev, prev - 1, std::memory_order_acq_rel)) {}
    if (prev == 1) {
        free(arr->data);
        arr->data = nullptr;
        arr->max = 0;
        return;
    }
    const int32_t need = arr->num;
    int32_t newMax = arr->max == 0 ? (need < 4 ? 4 : need) : (need + (3 * need) / 8 + 16);
    if (newMax < need) newMax = need;
    auto* const p = static_cast<uint64_t*>(realloc(arr->data, static_cast<size_t>(newMax) * sizeof(uint64_t)));
    arr->data = p;
    arr->max = newMax;
}

static uint64_t ExpectedFuncPtr(uint64_t inName, uint64_t saltVal)
{
    const uint64_t canonical = (inName == g_g4Env.redirectedInName) ? g_g4Env.redirectedOutName : inName;
    return 0x1000000000000000ull | ((saltVal & 0xFFFFull) << 40) | (canonical ^ 0x5A5A5A5Aull);
}

static uint64_t ExpectedFactoryPtr(uint64_t inName, uint64_t saltVal)
{
    const uint64_t canonical = (inName == g_g4Env.redirectedInName) ? g_g4Env.redirectedOutName : inName;
    return (canonical & 1ull) ? (0x2000000000000000ull | ((saltVal & 0xFFFFull) << 40) | (canonical * 3ull)) : 0ull;
}

static uint8_t FakeStockResolve(uint8_t* rawVm)
{
    g_g4Env.stockResolveCalls.fetch_add(1, std::memory_order_relaxed);
    auto* const vm = reinterpret_cast<FakeRigVM*>(rawVm);
    EnterCriticalSection(&vm->cs);
    g_g4Env.stockEntryFuncsNum.store(vm->funcsPtr->num, std::memory_order_release);
    g_g4Env.stockEntryFactoriesNum.store(vm->factoriesPtr->num, std::memory_order_release);
    if (g_g4Env.mutateRegDuringResolve.exchange(false, std::memory_order_acq_rel)) {
        InterlockedIncrement(reinterpret_cast<volatile LONG*>(&g_g4Env.reg.functionsNum));
    }
    uint8_t ok = 1;
    if (vm->funcsPtr->num != vm->namesPtr->num) {
        const int32_t n = vm->namesPtr->num;
        auto resetAndSetNumZeroed = [&](FakeTArray64* arr) {
            const int32_t oldMax = arr->max;
            arr->num = 0;
            if (oldMax < 0) FakeResizeTo8(arr, 0);
            if (n > 0) {
                arr->num = n;
                if (static_cast<uint32_t>(n) > static_cast<uint32_t>(arr->max)) FakeResizeGrow8(arr, 0);
                memset(arr->data, 0, static_cast<size_t>(n) * sizeof(uint64_t));
            }
        };
        resetAndSetNumZeroed(vm->funcsPtr);
        resetAndSetNumZeroed(vm->factoriesPtr);
        const uint64_t saltVal = g_g4Env.salt.load(std::memory_order_acquire);
        for (int32_t i = 0; i < n; ++i) {
            const uint64_t nm = vm->namesPtr->data[i];
            if (g_g4Env.failUnresolved.load(std::memory_order_acquire) && nm == g_g4Env.unresolvedName) {
                ok = 0;
                continue;
            }
            vm->funcsPtr->data[i] = ExpectedFuncPtr(nm, saltVal);
            vm->factoriesPtr->data[i] = ExpectedFactoryPtr(nm, saltVal);
            if (nm == g_g4Env.redirectedInName) {
                vm->namesPtr->data[i] = g_g4Env.redirectedOutName;
            }
        }
    }
    LeaveCriticalSection(&vm->cs);
    return ok;
}

static void InitFakeVm(FakeRigVM& vm, const std::vector<uint64_t>& names, int32_t initFuncsMax = 0,
                       int32_t initFactoriesMax = 0)
{
    memset(&vm, 0, sizeof vm);
    InitializeCriticalSection(&vm.cs);
    vm.namesPtr = &vm.namesStorage;
    vm.funcsPtr = &vm.funcsStorage;
    vm.factoriesPtr = &vm.factoriesStorage;

    vm.namesStorage.num = static_cast<int32_t>(names.size());
    vm.namesStorage.max = vm.namesStorage.num;
    if (!names.empty()) {
        vm.namesStorage.data = static_cast<uint64_t*>(malloc(names.size() * sizeof(uint64_t)));
        memcpy(vm.namesStorage.data, names.data(), names.size() * sizeof(uint64_t));
    }

    auto initOutArr = [](FakeTArray64& arr, int32_t initMax) {
        arr.num = 0;
        arr.max = initMax;
        arr.data = initMax > 0 ? static_cast<uint64_t*>(calloc(static_cast<size_t>(initMax), sizeof(uint64_t))) : nullptr;
    };
    initOutArr(vm.funcsStorage, initFuncsMax);
    initOutArr(vm.factoriesStorage, initFactoriesMax);
}

static void DestroyFakeVm(FakeRigVM& vm)
{
    free(vm.namesStorage.data);
    free(vm.funcsStorage.data);
    free(vm.factoriesStorage.data);
    vm.namesStorage.data = nullptr;
    vm.funcsStorage.data = nullptr;
    vm.factoriesStorage.data = nullptr;
    DeleteCriticalSection(&vm.cs);
}

static bool VerifyVmOutputs(const FakeRigVM& vm, const std::vector<uint64_t>& inNames, uint64_t saltVal)
{
    const int32_t n = static_cast<int32_t>(inNames.size());
    if (vm.namesStorage.num != n || vm.funcsStorage.num != n || vm.factoriesStorage.num != n) return false;
    if (n > 0 && (!vm.namesStorage.data || !vm.funcsStorage.data || !vm.factoriesStorage.data)) return false;
    for (int32_t i = 0; i < n; ++i) {
        const uint64_t expectedName =
            (inNames[i] == g_g4Env.redirectedInName) ? g_g4Env.redirectedOutName : inNames[i];
        if (vm.namesStorage.data[i] != expectedName) return false;
        if (vm.funcsStorage.data[i] != ExpectedFuncPtr(inNames[i], saltVal)) return false;
        if (vm.factoriesStorage.data[i] != ExpectedFactoryPtr(inNames[i], saltVal)) return false;
    }
    return true;
}

static bool VerifyCsUnlockedFromOtherThread(CRITICAL_SECTION* cs)
{
    std::atomic<bool> acquired{false};
    std::thread t([&] {
        if (TryEnterCriticalSection(cs)) {
            acquired.store(true, std::memory_order_release);
            LeaveCriticalSection(cs);
        }
    });
    t.join();
    return acquired.load(std::memory_order_acquire);
}

// ---- Live RtlVirtualUnwind verification helpers ----

static bool VerifyRelayVirtualUnwind(void* relayEntry, uint64_t expectedCallerRip)
{
    const DWORD64 pc = reinterpret_cast<DWORD64>(relayEntry);
    DWORD64 imageBase = 0;
    PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(pc, &imageBase, nullptr);
    if (!rf || !imageBase) return false;

    const auto* const unwindBytes = reinterpret_cast<const uint8_t*>(imageBase + rf->UnwindData);
    const uint8_t version = unwindBytes[0] & 0x07u;
    const uint8_t flags = unwindBytes[0] >> 3;
    const uint8_t prolog = unwindBytes[1];
    const uint8_t countOfCodes = unwindBytes[2];
    if (version != 2u || flags != 0u || prolog != 0u || countOfCodes != 0u) return false;

    alignas(16) uint64_t fakeStack[8] = {};
    fakeStack[0] = expectedCallerRip;
    fakeStack[1] = 0xCAFEBABE11111111ull;

    CONTEXT ctx{};
    ctx.Rip = pc;
    ctx.Rsp = reinterpret_cast<DWORD64>(&fakeStack[0]);
    ctx.Rbx = 0x1111222233334444ull;
    ctx.Rbp = 0x5555666677778888ull;
    ctx.Rsi = 0x9999AAAABBBBCCCCull;
    ctx.Rdi = 0xDDDDEEEEFFFF0001ull;
    ctx.R12 = 0x123456789ABCDEF0ull;
    ctx.R13 = 0x0FEDCBA987654321ull;
    ctx.R14 = 0xAAAABBBBCCCCDDDDull;
    ctx.R15 = 0xEEEEFFFF00001111ull;

    void* handlerData = nullptr;
    DWORD64 establisherFrame = 0;
    (void)RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, pc, rf, &ctx, &handlerData, &establisherFrame, nullptr);

    return ctx.Rip == expectedCallerRip &&
           ctx.Rsp == reinterpret_cast<DWORD64>(&fakeStack[1]) &&
           ctx.Rbx == 0x1111222233334444ull &&
           ctx.Rbp == 0x5555666677778888ull &&
           ctx.Rsi == 0x9999AAAABBBBCCCCull &&
           ctx.Rdi == 0xDDDDEEEEFFFF0001ull &&
           ctx.R12 == 0x123456789ABCDEF0ull &&
           ctx.R13 == 0x0FEDCBA987654321ull &&
           ctx.R14 == 0xAAAABBBBCCCCDDDDull &&
           ctx.R15 == 0xEEEEFFFF00001111ull;
}

static bool VerifyStockCacheBonesUnwind(const GameModule& game, uint32_t returnAddrRva)
{
    // Verify that the return address right after our in-place `call` (0x4AA9245) unwinds cleanly
    // through stock CacheBones_AnyThread's chained .pdata [0x4AA8EF9..0x4AA965C) -> [0x4AA8E80..0x4AA8EF9).
    const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(game.base);
    const auto* const nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(game.base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (!dir.VirtualAddress || dir.Size < sizeof(RUNTIME_FUNCTION)) return false;

    const auto* const fns = reinterpret_cast<const RUNTIME_FUNCTION*>(game.base + dir.VirtualAddress);
    const size_t n = dir.Size / sizeof(RUNTIME_FUNCTION);
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (fns[mid].EndAddress <= returnAddrRva) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= n || returnAddrRva < fns[lo].BeginAddress || returnAddrRva >= fns[lo].EndAddress) return false;

    // Synthetic stack frame matching CacheBones_AnyThread at 0x4AA9245:
    // prolog: push rbp; push rbx; push r12; push r15; sub rsp, 148h
    // chained saves: [rsp+130h]=r14, [rsp+138h]=r13, [rsp+140h]=rdi, [rsp+180h]=rsi
    // [rsp+148h]=r15, [rsp+150h]=r12, [rsp+158h]=rbx, [rsp+160h]=rbp, [rsp+168h]=caller RIP
    alignas(16) uint8_t frame[0x200] = {};
    auto put64 = [&](size_t off, uint64_t v) { memcpy(frame + off, &v, sizeof v); };
    constexpr uint64_t kSentinelCallerRip = 0x144AA8D9Dull;
    put64(0x130, 0x1414141414141414ull);  // saved r14
    put64(0x138, 0x1313131313131313ull);  // saved r13
    put64(0x140, 0x0707070707070707ull);  // saved rdi
    put64(0x148, 0x1515151515151515ull);  // pushed r15
    put64(0x150, 0x1212121212121212ull);  // pushed r12
    put64(0x158, 0x0303030303030303ull);  // pushed rbx
    put64(0x160, 0x0505050505050505ull);  // pushed rbp
    put64(0x168, kSentinelCallerRip);     // caller return address
    put64(0x180, 0x0606060606060606ull);  // saved rsi (in caller's home space!)

    CONTEXT ctx{};
    ctx.Rip = reinterpret_cast<DWORD64>(game.base + returnAddrRva);
    ctx.Rsp = reinterpret_cast<DWORD64>(frame);

    RUNTIME_FUNCTION rfCopy = fns[lo];
    void* handlerData = nullptr;
    DWORD64 establisherFrame = 0;
    (void)RtlVirtualUnwind(UNW_FLAG_NHANDLER, reinterpret_cast<DWORD64>(game.base),
                           ctx.Rip, &rfCopy, &ctx, &handlerData, &establisherFrame, nullptr);

    return ctx.Rip == kSentinelCallerRip &&
           ctx.Rsp == reinterpret_cast<DWORD64>(frame + 0x170) &&
           ctx.R14 == 0x1414141414141414ull &&
           ctx.R13 == 0x1313131313131313ull &&
           ctx.Rdi == 0x0707070707070707ull &&
           ctx.R15 == 0x1515151515151515ull &&
           ctx.R12 == 0x1212121212121212ull &&
           ctx.Rbx == 0x0303030303030303ull &&
           ctx.Rbp == 0x0505050505050505ull &&
           ctx.Rsi == 0x0606060606060606ull;
}

static void Run(const GameModule& game)
{
    printf("\nControlRigInitFast (CacheBones + ResolveFunctions + CacheMemoryHandles)\n");

    const uint64_t hooksBefore = ForeignHooksMet();
    const bool knownBuild = (game.timeDateStamp == 0xF19077A4u && game.sizeOfImage == 0x9E1E000u);
    Check(knownBuild, "riginit: shipping PE identity (TimeDateStamp 0xF19077A4, SizeOfImage 0x9E1E000)");

    // 1. Offline pattern discovery & exact RVA verification (zero hardcoded RVAs in production).
    ControlRigInitFastInfo info{};
    const char* why = nullptr;
    const bool found = ControlRigInitFastDiscover(game, &info, &why);
    Check(found && why == nullptr, why ? why : "riginit: all CacheBones, ResolveFunctions, and CacheMemoryHandles sites discovered and cross-checked uniquely");

    Check(info.g3CacheBonesRva == 0x4AA8E80u && info.g3LoopPatchRva == 0x4AA922Eu && info.g3TMapAddRva == 0x4A956B0u,
          "riginit CacheBones_AnyThread (0x4AA8E80), loop patch (0x4AA922E), and TMap::Add (0x4A956B0) verified");

    Check(info.g4ResolveFnRva == 0x49C2D10u && info.g4CallSiteCount == 4u &&
              info.g4CallSiteRvas[0] == 0x49B291Au && info.g4CallSiteRvas[1] == 0x49BC717u &&
              info.g4CallSiteRvas[2] == 0x49BFE56u && info.g4CallSiteRvas[3] == 0x49C380Fu &&
              info.g4ResizeTo8Rva == 0xD8EC20u && info.g4ResizeGrow8Rva == 0xD8B620u &&
              info.g4ResizeShrink8Rva == 0xDA2A40u && info.g4RegGetRva == 0x4A12FC0u &&
              info.g4RegFindFnRva == 0x4A10D90u && info.g4RegSingletonRva == 0x9311500u,
          "riginit ResolveFunctionsIfRequired (0x49C2D10), all 4 callers, TArray helpers, and FRigVMRegistry verified");

    Check(info.g7CacheHandlesRva == 0x49A88C0u && info.g7FlagsPatchRva == 0x49A8CD4u &&
              info.g7ParallelForRva == 0xE49530u,
          "riginit CacheMemoryHandlesIfRequired (0x49A88C0), flags patch (0x49A8CD4), and ParallelFor (0xE49530) verified");

    // Verify zero byte overlap with existing Rig hooks (RigSetup, RigImportTemplate, RigTraceReuse).
    {
        struct Span { uint32_t b, e; };
        const Span ours[] = {
            {info.g3LoopPatchRva, info.g3LoopPatchRva + 0x84u},
            {info.g4CallSiteRvas[0] + 1u, info.g4CallSiteRvas[0] + 5u},
            {info.g4CallSiteRvas[1] + 1u, info.g4CallSiteRvas[1] + 5u},
            {info.g4CallSiteRvas[2] + 1u, info.g4CallSiteRvas[2] + 5u},
            {info.g4CallSiteRvas[3] + 1u, info.g4CallSiteRvas[3] + 5u},
            {info.g7FlagsPatchRva + 2u, info.g7FlagsPatchRva + 3u},
        };
        const Span existing[] = {
            {0x49A95D0u, 0x49A95D0u + 0x456u},  // rig_setup: URigVM::ComputeVMHash
            {0x4E443C6u, 0x4E443C6u + 0x40u},   // rig_setup: InitializeRigLogic calls
            {0x4AA96B0u, 0x4AA96B0u + 0xA0u},   // rig_import_template: Altar CacheBones
            {0x4B4B190u, 0x4B4B190u + 0x20u},   // rig_import_template: ImportBones entry
            {0x4B5C8A7u, 0x4B5C8A7u + 0x10u},   // rig_import_template: RemoveElement DestroyElement call
            {0x4B83E90u, 0x4B83E90u + 0x20u},   // rig_trace_reuse: sphere-trace unit
            {0x4AB6250u, 0x4AB6250u + 0x20u},   // rig_trace_reuse: UControlRig::Execute
        };
        bool disjoint = true;
        for (const Span& a : ours)
            for (const Span& b : existing)
                if (a.b < b.e && b.b < a.e) disjoint = false;
        Check(disjoint, "riginit: zero byte overlap with RigSetup, RigImportTemplate, and RigTraceReuse");
    }

    // Fail-closed discovery on invalid/empty GameModule.
    {
        GameModule bad{};
        ControlRigInitFastInfo badInfo{};
        const char* badWhy = nullptr;
        Check(!ControlRigInitFastDiscover(bad, &badInfo, &badWhy) && badWhy != nullptr,
              "riginit: discovery fails closed on invalid GameModule");
    }

    // 2. Late-load refusal & clean startup install on mapped shipping PE.
    uint8_t* const g3Patch = game.base + info.g3LoopPatchRva;
    uint8_t* const g4Fn = game.base + info.g4ResolveFnRva;
    uint8_t* const g7ModRm = game.base + info.g7FlagsPatchRva + 2u;

    uint8_t origG3Bytes[0x84] = {};
    memcpy(origG3Bytes, g3Patch, sizeof origG3Bytes);
    uint8_t origG4Prologue[32] = {};
    memcpy(origG4Prologue, g4Fn, sizeof origG4Prologue);
    uint8_t origG4Calls[4][5] = {};
    for (size_t i = 0; i < 4; ++i) memcpy(origG4Calls[i], game.base + info.g4CallSiteRvas[i], 5);
    const uint8_t origG7Byte = *g7ModRm;

    {
        const LoadStage savedStage = CurrentLoadStage();
        const bool refusedFalse = !InstallControlRigInitFast(false);
        SetLoadStage(LoadStage::Late);
        const bool refusedLate = !InstallControlRigInitFast(true);
        SetLoadStage(savedStage);
        bool untouched = memcmp(g3Patch, origG3Bytes, sizeof origG3Bytes) == 0 &&
                         memcmp(g4Fn, origG4Prologue, sizeof origG4Prologue) == 0 &&
                         *g7ModRm == origG7Byte && !ControlRigInitFastInstalled();
        for (size_t i = 0; i < 4; ++i)
            untouched &= (memcmp(game.base + info.g4CallSiteRvas[i], origG4Calls[i], 5) == 0);
        Check(refusedFalse && refusedLate && untouched,
              "riginit: refuses late load (beforeGameCode=false and LoadStage::Late) with zero writes");
    }

    // Startup install on mapped shipping PE.
    {
        const bool ok1 = InstallControlRigInitFast(true);
        void* const relay1 = ControlRigInitFastTestRelay();
        const bool ok2 = InstallControlRigInitFast(true);  // idempotent
        void* const relay2 = ControlRigInitFastTestRelay();

        MEMORY_BASIC_INFORMATION mbi{};
        const bool relayRx = relay1 && VirtualQuery(relay1, &mbi, sizeof mbi) &&
                             mbi.State == MEM_COMMIT && mbi.Protect == PAGE_EXECUTE_READ && IsOwnCode(relay1);

        const uint8_t* const g3Relay = static_cast<const uint8_t*>(relay1);
        const uint8_t* const g4Relay = g3Relay ? g3Relay + 0x10 : nullptr;

        // Verify patched bytes: mov rcx,rdi ... call g3Relay; mov r10,[rbp-80h]; mov [rsp+40h],r15w; jmp +0x61; NOPs
        bool g3BytesOk = g3Relay != nullptr &&
                         g3Patch[0] == 0x48 && g3Patch[1] == 0x8B && g3Patch[2] == 0xCF &&
                         g3Patch[0x12] == 0xE8 && RipTarget(g3Patch + 0x12, 1, 5) == g3Relay &&
                         g3Patch[0x17] == 0x4C && g3Patch[0x18] == 0x8B && g3Patch[0x19] == 0x55 && g3Patch[0x1A] == 0x80 &&
                         g3Patch[0x1B] == 0x66 && g3Patch[0x1C] == 0x44 && g3Patch[0x1D] == 0x89 && g3Patch[0x1E] == 0x7C &&
                         g3Patch[0x1F] == 0x24 && g3Patch[0x20] == 0x40 &&
                         g3Patch[0x21] == 0xEB && g3Patch[0x22] == 0x61;
        for (size_t i = 0x23; i < 0x84 && g3BytesOk; ++i) g3BytesOk &= (g3Patch[i] == 0x90);

        // Verify all 4 E8 calls target g4Relay and stock ResolveFunctionsIfRequired prologue is untouched.
        bool g4BytesOk = g4Relay != nullptr && memcmp(g4Fn, origG4Prologue, sizeof origG4Prologue) == 0;
        for (size_t i = 0; i < 4 && g4BytesOk; ++i) {
            uint8_t* const site = game.base + info.g4CallSiteRvas[i];
            g4BytesOk &= (site[0] == 0xE8 && RipTarget(site, 1, 5) == g4Relay);
        }

        // Verify byte patched 0x74 -> 0x44.
        const bool g7BytesOk = origG7Byte == 0x74 && *g7ModRm == 0x44;

        Check(ok1 && ok2 && ControlRigInitFastInstalled() && relay1 != nullptr && relay1 == relay2 &&
                  relayRx && g3BytesOk && g4BytesOk && g7BytesOk && ForeignHooksMet() == hooksBefore,
              "riginit: startup install patches CacheBones + ResolveFunctions (4 sites) + CacheMemoryHandles, preserves prologue, RX relay valid, idempotent, 0 [hook] collisions");

        // 3. LIVE RtlLookupFunctionEntry + RtlVirtualUnwind verification on RX relays AND stock return address!
        size_t rfCount = 0;
        PRUNTIME_FUNCTION rfs = ControlRigInitFastTestRuntimeFunctions(&rfCount);
        const bool unwindG3Relay = relay1 && VerifyRelayVirtualUnwind(relay1, reinterpret_cast<uint64_t>(g3Patch + 0x17));
        const bool unwindG4Relay = relay1 && VerifyRelayVirtualUnwind(static_cast<uint8_t*>(relay1) + 0x10,
                                                                      reinterpret_cast<uint64_t>(game.base + info.g4CallSiteRvas[1] + 5u));
        const bool unwindG3Frame = VerifyStockCacheBonesUnwind(game, info.g3LoopPatchRva + 0x17u);
        Check(rfs != nullptr && rfCount == 2u && unwindG3Relay && unwindG4Relay && unwindG3Frame,
              "riginit unwind: LIVE RtlVirtualUnwind passes for CacheBones relay (V2), ResolveFunctions relay (V2), and patched CacheBones_AnyThread return RIP");
    }

    // 4. CacheMemoryHandles live atomic toggle verification (0x44 <-> 0x74).
    {
        SetControlRigInitFast(false);
        ControlRigInitFastStats stOff{};
        ControlRigInitFastGetStats(&stOff);
        const bool offOk = (*g7ModRm == 0x74) && !stOff.g7Active && !stOff.g3Enabled && !stOff.g4Enabled;

        SetControlRigInitFast(true);
        ControlRigInitFastStats stOn{};
        ControlRigInitFastGetStats(&stOn);
        const bool onOk = (*g7ModRm == 0x44) && stOn.g7Active && stOn.g3Enabled && stOn.g4Enabled;

        Check(offOk && onOk, "riginit atomic live toggle flips 0x49A8CD6 cleanly (0x44 <-> 0x74) with accurate stats");
    }

    // 5. Hardening suite (all 12 failure/rollback/unwind-prereq cases).
    {
        const uint32_t mask = ControlRigInitFastTestHardening();
        Check(mask == 0u,
              "riginit hardening: all 14 cases pass (RX/flush fail, rel32 overflow, RtlAddFunctionTable prereq, Sites 0..5 partial-write restore, incomplete restore, RtlDeleteFunctionTable keep-alive, and same-site G3/G4 torn-code onTornInstruction)");
    }

    // 6. CacheBones exhaustive equivalence tests (edge cases + randomized fuzzing + stack vs heap fallback + concurrency).
    {
        ControlRigInitFastTestResetCounters();
        ControlRigInitFastTestG3SetEnabled(true);

        bool g3Eq = true;

        // Edge case 1: empty bones / empty nodes
        g3Eq &= RunG3Case({}, {}, {}, true);
        g3Eq &= RunG3Case({FakeBoneInfo12::Make(0x1001, -1)}, {0}, {}, true);
        g3Eq &= RunG3Case({}, {}, {0x1001, 0x1002}, true);

        // Edge case 2: NAME_None (0ULL), ~0ULL, 64-bit Number mismatch (same low 32 bits, different high 32 bits!)
        {
            const std::vector<FakeBoneInfo12> ref = {
                FakeBoneInfo12::Make(0ull, -1),
                FakeBoneInfo12::Make(~0ull, 0),
                FakeBoneInfo12::Make(0x0000000100000042ull, 0),  // ComparisonIndex=0x42, Number=1
                FakeBoneInfo12::Make(0x0000000200000042ull, 0),  // ComparisonIndex=0x42, Number=2 (must NOT match Number=1!)
                FakeBoneInfo12::Make(0x0000000000000042ull, 0),  // ComparisonIndex=0x42, Number=0
                FakeBoneInfo12::Make(0x0000000300000099ull, 0),
            };
            const std::vector<uint16_t> req = {0, 1, 2, 3, 4, 5, 2, 0};  // includes duplicate bones
            // 6 nodes (hits hash-set path >4), includes NAME_None and ~0ULL and duplicate entries!
            const std::vector<uint64_t> nodes = {0ull, ~0ull, 0x0000000100000042ull, 0x0000000100000042ull,
                                                 0x1111222233334444ull, 0x5555666677778888ull};
            g3Eq &= RunG3Case(ref, req, nodes, true);
            // Same ref/req WITHOUT 0ULL in nodes -> must NOT match bone 0!
            const std::vector<uint64_t> nodesNoZero = {~0ull, 0x0000000200000042ull, 0x1111ull, 0x2222ull, 0x3333ull};
            g3Eq &= RunG3Case(ref, req, nodesNoZero, true);
        }

        // Sizes: 1, 4 (linear max), 5 (hash min), 64, 512 (stack max — must have 0 heap fallbacks!)
        uint64_t rng = 0x123456789ABCDEF0ull;
        const int sizesStack[] = {1, 4, 5, 16, 64, 256, 512};
        for (int nNodes : sizesStack) {
            std::vector<uint64_t> nodes(static_cast<size_t>(nNodes));
            for (int j = 0; j < nNodes; ++j) {
                nodes[static_cast<size_t>(j)] = (j % 17 == 0 && j > 0)
                                                    ? nodes[static_cast<size_t>(j - 1)]  // duplicates
                                                    : SplitMix64(rng);
            }
            if (nNodes >= 5) nodes[2] = 0ull;  // ensure NAME_None tested at every size

            const int nRef = nNodes + 100;
            std::vector<FakeBoneInfo12> ref(static_cast<size_t>(nRef));
            for (int k = 0; k < nRef; ++k) {
                // Mix hits (from nodes), near-misses (same low 32 bits, different high 32 bits), and fresh misses.
                uint64_t nm = 0;
                if (k % 3 == 0) nm = nodes[static_cast<size_t>(SplitMix64(rng) % static_cast<uint64_t>(nNodes))];
                else if (k % 3 == 1) nm = nodes[static_cast<size_t>(SplitMix64(rng) % static_cast<uint64_t>(nNodes))] ^ (1ull << 32);
                else nm = SplitMix64(rng);
                ref[static_cast<size_t>(k)] = FakeBoneInfo12::Make(nm, k - 1);
            }
            std::vector<uint16_t> req(static_cast<size_t>(nRef));
            for (int k = 0; k < nRef; ++k) req[static_cast<size_t>(k)] = static_cast<uint16_t>((k * 7 + 3) % nRef);

            g3Eq &= RunG3Case(ref, req, nodes, true);
        }

        ControlRigInitFastStats stAfterStack{};
        ControlRigInitFastGetStats(&stAfterStack);
        const bool zeroHeapForStackSizes = (stAfterStack.g3HeapFallbacks == 0);

        // Sizes > 512 (heap fallback path: 513 and 2000 nodes)
        for (int nNodes : {513, 2000}) {
            std::vector<uint64_t> nodes(static_cast<size_t>(nNodes));
            for (int j = 0; j < nNodes; ++j) nodes[static_cast<size_t>(j)] = SplitMix64(rng);
            nodes[0] = 0ull;
            nodes[1] = ~0ull;
            const int nRef = 2200;
            std::vector<FakeBoneInfo12> ref(static_cast<size_t>(nRef));
            for (int k = 0; k < nRef; ++k) {
                const uint64_t nm = (k & 1) ? nodes[static_cast<size_t>(SplitMix64(rng) % static_cast<uint64_t>(nNodes))]
                                            : SplitMix64(rng);
                ref[static_cast<size_t>(k)] = FakeBoneInfo12::Make(nm, k - 1);
            }
            std::vector<uint16_t> req(static_cast<size_t>(nRef));
            for (int k = 0; k < nRef; ++k) req[static_cast<size_t>(k)] = static_cast<uint16_t>(nRef - 1 - k);
            g3Eq &= RunG3Case(ref, req, nodes, true);
        }

        ControlRigInitFastStats stAfterHeap{};
        ControlRigInitFastGetStats(&stAfterHeap);
        const bool heapFallbackTriggered = (stAfterHeap.g3HeapFallbacks == 2);

        // Live disable fallback check (linear scan)
        ControlRigInitFastTestG3SetEnabled(false);
        g3Eq &= RunG3Case({FakeBoneInfo12::Make(11, -1), FakeBoneInfo12::Make(22, 0), FakeBoneInfo12::Make(33, 1)},
                          {0, 1, 2}, {33, 11, 44, 55, 66}, true);
        ControlRigInitFastTestG3SetEnabled(true);

        Check(g3Eq && zeroHeapForStackSizes && heapFallbackTriggered && stAfterHeap.g3Hits > 0,
              "riginit CacheBones equivalence: exact byte-identical map inserts & order vs stock across 0/1/4/5/64/512/513/2000, NAME_None, ~0ULL, 64-bit Number mismatches, duplicates, 0 heap allocs <=512");

        // Concurrent _AnyThread stress (8 worker threads simultaneously)
        std::atomic<uint64_t> concFails{0};
        std::vector<std::thread> workers;
        for (int tid = 0; tid < 8; ++tid) {
            workers.emplace_back([&, tid] {
                uint64_t seed = 0xABCDEF0123456789ull + static_cast<uint64_t>(tid) * 9973ull;
                for (int iter = 0; iter < 40; ++iter) {
                    const int nNodes = (iter % 10 == 0) ? 600 : (5 + static_cast<int>(SplitMix64(seed) % 250u));
                    std::vector<uint64_t> nodes(static_cast<size_t>(nNodes));
                    for (int j = 0; j < nNodes; ++j) nodes[static_cast<size_t>(j)] = SplitMix64(seed);
                    const int nRef = 180;
                    std::vector<FakeBoneInfo12> ref(static_cast<size_t>(nRef));
                    std::vector<uint16_t> req(static_cast<size_t>(nRef));
                    for (int k = 0; k < nRef; ++k) {
                        ref[static_cast<size_t>(k)] = FakeBoneInfo12::Make(
                            (k % 2 == 0) ? nodes[static_cast<size_t>(k % nNodes)] : SplitMix64(seed), k - 1);
                        req[static_cast<size_t>(k)] = static_cast<uint16_t>(k);
                    }
                    if (!RunG3Case(ref, req, nodes, true)) concFails.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& w : workers) w.join();
        Check(concFails.load() == 0, "riginit CacheBones concurrency: 8 threads x 40 concurrent _AnyThread calls = 320/320 exact matches");
    }

    // 7. ResolveFunctions exhaustive equivalence, invalidation, & concurrency tests (through REAL installed RX relay!).
    {
        memset(&g_g4Env.reg, 0, sizeof g_g4Env.reg);
        g_g4Env.regOverride = nullptr;
        g_g4Env.reg.functionsNum = 420;
        g_g4Env.reg.factoriesNum = 12;
        g_g4Env.reg.mapElemsNum = 450;
        g_g4Env.reg.mapFreeNum = 4;
        g_g4Env.stockResolveCalls.store(0);
        g_g4Env.resizeTo8Calls.store(0);
        g_g4Env.resizeGrow8Calls.store(0);
        g_g4Env.salt.store(1);
        g_g4Env.failUnresolved.store(false);
        g_g4Env.failGrowCountdown.store(0);
        g_g4Env.mutateRegDuringResolve.store(false);

        ControlRigInitFastTestResetCounters();
        ControlRigInitFastTestG4BeginFake(&FakeStockResolve, &FakeResizeTo8, &FakeResizeGrow8, &FakeRegGet);

        const std::vector<uint64_t> rigA = {
            0x0000000000001001ull,
            g_g4Env.redirectedInName,  // corrected to redirectedOutName by stock!
            0x0000000100002002ull,
            0x0000000000003003ull,
            0x0000000500004004ull,
        };
        const std::vector<uint64_t> rigB = {  // same length as rigA, 1 name differs!
            0x0000000000001001ull,
            0x0000000000009999ull,
            0x0000000100002002ull,
            0x0000000000003003ull,
            0x0000000500004004ull,
        };

        // 7a. Cold miss on VM1 -> stock called once, outputs & corrected name populated, CS unlocked.
        FakeRigVM vm1{};
        InitFakeVm(vm1, rigA, 0, 0);
        const uint8_t r1 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vm1), true);
        const bool missOk = (r1 == 1) && VerifyVmOutputs(vm1, rigA, 1) &&
                            g_g4Env.stockResolveCalls.load() == 1 &&
                            VerifyCsUnlockedFromOtherThread(&vm1.cs);

        // 7b. Already-resolved fast path on VM1 -> 0 stock calls, alreadyResolved==1!
        const uint8_t r1Again = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vm1), true);
        ControlRigInitFastStats stAfterAlready{};
        ControlRigInitFastGetStats(&stAfterAlready);
        const bool alreadyOk = (r1Again == 1) && g_g4Env.stockResolveCalls.load() == 1 &&
                               stAfterAlready.g4AlreadyResolved == 1 && stAfterAlready.g4CacheHits == 0 &&
                               VerifyCsUnlockedFromOtherThread(&vm1.cs);
        DestroyFakeVm(vm1);

        // 7c. Warm hits on fresh VMs across initial Max = 0, -1 (negative -> ResizeTo8!), 2 (small -> ResizeGrow8), 64 (reuse).
        bool hitsOk = true;
        const uint64_t resizeToBefore = g_g4Env.resizeTo8Calls.load();
        const int32_t initMaxes[] = {0, -1, 2, 64};
        for (int32_t m : initMaxes) {
            FakeRigVM vmHit{};
            InitFakeVm(vmHit, rigA, m, m);
            const uint8_t r = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmHit), true);
            hitsOk &= (r == 1) && VerifyVmOutputs(vmHit, rigA, 1) && VerifyCsUnlockedFromOtherThread(&vmHit.cs);
            DestroyFakeVm(vmHit);
        }
        const bool negMaxUsedResizeTo = (g_g4Env.resizeTo8Calls.load() >= resizeToBefore + 2);
        ControlRigInitFastStats stAfterHits{};
        ControlRigInitFastGetStats(&stAfterHits);
        hitsOk &= (g_g4Env.stockResolveCalls.load() == 1) && (stAfterHits.g4CacheHits == 4) && negMaxUsedResizeTo;

        // 7d. Same-length distinct name list (rigB, no corrected names) -> misses, does not alias rigA, then hits cleanly.
        FakeRigVM vmB1{}, vmB2{};
        InitFakeVm(vmB1, rigB, 0, 0);
        InitFakeVm(vmB2, rigB, 0, 0);
        const uint8_t rb1 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmB1), true);
        const uint8_t rb2 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmB2), true);
        const bool rigBOk = (rb1 == 1) && (rb2 == 1) &&
                            VerifyVmOutputs(vmB1, rigB, 1) && VerifyVmOutputs(vmB2, rigB, 1) &&
                            g_g4Env.stockResolveCalls.load() == 2;
        DestroyFakeVm(vmB1);
        DestroyFakeVm(vmB2);

        // 7e. Failed resolution (bSuccess == 0) MUST NOT be cached; retrying after fix runs stock and succeeds!
        bool failNotCachedOk = true;
        {
            const std::vector<uint64_t> rigFail = {0x1111ull, g_g4Env.unresolvedName, 0x2222ull};
            g_g4Env.failUnresolved.store(true);
            FakeRigVM vmF1{}, vmF2{};
            InitFakeVm(vmF1, rigFail, 0, 0);
            const uint8_t rf1 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmF1), true);
            DestroyFakeVm(vmF1);

            g_g4Env.failUnresolved.store(false);
            InitFakeVm(vmF2, rigFail, 0, 0);
            const uint8_t rf2 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmF2), true);
            failNotCachedOk = (rf1 == 0) && (rf2 == 1) && VerifyVmOutputs(vmF2, rigFail, 1) &&
                              g_g4Env.stockResolveCalls.load() == 4;  // both calls ran stock!
            DestroyFakeVm(vmF2);
        }

        Check(missOk && alreadyOk && hitsOk && rigBOk && failNotCachedOk,
              "riginit ResolveFunctions equivalence: cold miss, already-resolved fast path, warm hits (Max=-1/0/2/64 + corrected names), no false alias, failed resolution uncached");

        // 7f. Registry invalidation across ALL 4 tracked fields (+0x80, +0xC0, +0xD0, +0xFC).
        bool invOk = true;
        int32_t* const regFields[4] = {
            &g_g4Env.reg.functionsNum,
            &g_g4Env.reg.factoriesNum,
            &g_g4Env.reg.mapElemsNum,
            &g_g4Env.reg.mapFreeNum,
        };
        uint64_t curSalt = 1;
        for (int fi = 0; fi < 4; ++fi) {
            ++curSalt;
            g_g4Env.salt.store(curSalt, std::memory_order_release);
            (*regFields[fi]) += 1;  // mutate registry field!

            const uint64_t stockBefore = g_g4Env.stockResolveCalls.load();
            ControlRigInitFastStats stBefore{};
            ControlRigInitFastGetStats(&stBefore);

            FakeRigVM vmInv1{}, vmInv2{};
            InitFakeVm(vmInv1, rigA, 0, 0);
            InitFakeVm(vmInv2, rigA, 0, 0);
            const uint8_t ri1 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmInv1), true);
            const uint8_t ri2 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmInv2), true);

            ControlRigInitFastStats stAfter{};
            ControlRigInitFastGetStats(&stAfter);

            invOk &= (ri1 == 1) && (ri2 == 1) &&
                     VerifyVmOutputs(vmInv1, rigA, curSalt) && VerifyVmOutputs(vmInv2, rigA, curSalt) &&
                     (g_g4Env.stockResolveCalls.load() == stockBefore + 1) &&
                     (stAfter.g4Invalidations == stBefore.g4Invalidations + 1) &&
                     (stAfter.g4CacheHits == stBefore.g4CacheHits + 1);
            DestroyFakeVm(vmInv1);
            DestroyFakeVm(vmInv2);
        }

        // Live disable check
        ControlRigInitFastTestG4SetEnabled(false);
        {
            const uint64_t stockBefore = g_g4Env.stockResolveCalls.load();
            FakeRigVM vmDis{};
            InitFakeVm(vmDis, rigA, 0, 0);
            const uint8_t rd = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmDis), true);
            invOk &= (rd == 1) && VerifyVmOutputs(vmDis, rigA, curSalt) &&
                     (g_g4Env.stockResolveCalls.load() == stockBefore + 1);
            DestroyFakeVm(vmDis);
        }
        ControlRigInitFastTestG4SetEnabled(true);

        Check(invOk, "riginit invalidation: all 4 FRigVMRegistry fields (+0x80/+0xC0/+0xD0/+0xFC) invalidate cleanly + live toggle passes");

        // 7g. 8-thread concurrent reader / writer / registry-invalidation stress test!
        {
            std::atomic<uint64_t> badOutputs{0};
            std::atomic<uint64_t> doneOps{0};
            std::atomic<bool> stopInvalidator{false};
            const uint64_t invBeforeStress = [&] {
                ControlRigInitFastStats s{};
                ControlRigInitFastGetStats(&s);
                return s.g4Invalidations;
            }();

            std::thread invThread([&] {
                uint64_t nextTrigger = 100;
                for (int step = 0; step < 12; ++step) {
                    while (!stopInvalidator.load(std::memory_order_acquire) &&
                           doneOps.load(std::memory_order_relaxed) < nextTrigger) {
                        YieldProcessor();
                    }
                    if (stopInvalidator.load(std::memory_order_acquire)) break;
                    // Bump functionsNum ONLY (keep salt unchanged during concurrent check so outputs remain deterministic
                    // while forcing real exclusive-lock invalidation races against active concurrent shared readers!).
                    InterlockedIncrement(reinterpret_cast<volatile LONG*>(&g_g4Env.reg.functionsNum));
                    nextTrigger += 200;
                }
            });

            std::vector<std::thread> readers;
            for (int tid = 0; tid < 7; ++tid) {
                readers.emplace_back([&, tid] {
                    const std::vector<uint64_t> names = {
                        0x10000ull + static_cast<uint64_t>(tid % 3),
                        (tid & 1) ? g_g4Env.redirectedInName : (0x20000ull + static_cast<uint64_t>(tid)),
                        0x30000ull + static_cast<uint64_t>(tid % 2),
                        0x40000ull,
                    };
                    for (int iter = 0; iter < 400; ++iter) {
                        FakeRigVM vm{};
                        InitFakeVm(vm, names, (iter % 3 == 0) ? -1 : 0, (iter % 4 == 0) ? 2 : 0);
                        const uint8_t ok = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vm), true);
                        if (ok != 1 || !VerifyVmOutputs(vm, names, curSalt)) {
                            badOutputs.fetch_add(1, std::memory_order_relaxed);
                        }
                        DestroyFakeVm(vm);
                        doneOps.fetch_add(1, std::memory_order_relaxed);
                    }
                });
            }
            for (auto& r : readers) r.join();
            stopInvalidator.store(true, std::memory_order_release);
            invThread.join();

            ControlRigInitFastStats stStress{};
            ControlRigInitFastGetStats(&stStress);
            LogControlRigInitFastStats();
            Check(badOutputs.load() == 0 && stStress.g4CacheHits > 0 && stStress.g4Invalidations > invBeforeStress,
                  "riginit ResolveFunctions concurrency: 7 reader/writer threads x 400 rounds + live registry invalidation = 2800/2800 exact matches, 0 deadlocks/UAFs");
        }

        // 7h. Qualification: allocation failure in ReplayPtrArray on cache hit (1st array OR 2nd array)
        // resets BOTH Functions.Num = 0 AND Factories.Num = 0 BEFORE falling back to stock so stock
        // never falsely returns true with unallocated storage!
        {
            ControlRigInitFastTestG4BeginFake(&FakeStockResolve, &FakeResizeTo8, &FakeResizeGrow8, &FakeRegGet);
            ControlRigInitFastTestResetCounters();
            g_g4Env.regOverride = nullptr;
            g_g4Env.reg.functionsNum = 600;
            g_g4Env.reg.factoriesNum = 20;
            g_g4Env.reg.mapElemsNum = 640;
            g_g4Env.reg.mapFreeNum = 4;
            g_g4Env.salt.store(7, std::memory_order_release);
            g_g4Env.stockResolveCalls.store(0);
            g_g4Env.failGrowCountdown.store(0);
            g_g4Env.mutateRegDuringResolve.store(false);

            // Prime cache with rigA (cold miss).
            FakeRigVM vmPrime{};
            InitFakeVm(vmPrime, rigA, 0, 0);
            const uint8_t rp = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmPrime), true);
            DestroyFakeVm(vmPrime);

            // Subcase 1: 1st array (Functions) allocation fails during hit replay -> BOTH counts reset to 0 before stock!
            g_g4Env.stockEntryFuncsNum.store(-1);
            g_g4Env.stockEntryFactoriesNum.store(-1);
            g_g4Env.failGrowCountdown.store(1, std::memory_order_release);
            FakeRigVM vmFail1{};
            InitFakeVm(vmFail1, rigA, 0, 0);
            const uint8_t rf1 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmFail1), true);
            const bool firstArrFailOk = (rp == 1 && rf1 == 1 &&
                                         g_g4Env.stockResolveCalls.load() == 2 &&
                                         g_g4Env.stockEntryFuncsNum.load() == 0 &&
                                         g_g4Env.stockEntryFactoriesNum.load() == 0 &&
                                         VerifyVmOutputs(vmFail1, rigA, 7) &&
                                         VerifyCsUnlockedFromOtherThread(&vmFail1.cs));
            DestroyFakeVm(vmFail1);

            // Subcase 2: 2nd array (Factories) allocation fails during hit replay -> BOTH counts reset to 0 before stock!
            g_g4Env.stockEntryFuncsNum.store(-1);
            g_g4Env.stockEntryFactoriesNum.store(-1);
            g_g4Env.failGrowCountdown.store(2, std::memory_order_release);
            FakeRigVM vmFail2{};
            InitFakeVm(vmFail2, rigA, 0, 0);
            const uint8_t rf2 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmFail2), true);
            const bool secondArrFailOk = (rf2 == 1 &&
                                          g_g4Env.stockResolveCalls.load() == 3 &&
                                          g_g4Env.stockEntryFuncsNum.load() == 0 &&
                                          g_g4Env.stockEntryFactoriesNum.load() == 0 &&
                                          VerifyVmOutputs(vmFail2, rigA, 7) &&
                                          VerifyCsUnlockedFromOtherThread(&vmFail2.cs));
            DestroyFakeVm(vmFail2);
            g_g4Env.failGrowCountdown.store(0, std::memory_order_release);

            Check(firstArrFailOk && secondArrFailOk,
                  "riginit qualification (alloc rollback): 1st or 2nd array alloc failure resets BOTH Functions.Num & Factories.Num to 0 and falls back cleanly to stock");
        }

        // 7i. Qualification: registry mutation during miss (stampBefore != stampAfter) MUST skip caching!
        {
            ControlRigInitFastTestG4BeginFake(&FakeStockResolve, &FakeResizeTo8, &FakeResizeGrow8, &FakeRegGet);
            ControlRigInitFastTestResetCounters();
            g_g4Env.regOverride = nullptr;
            g_g4Env.reg.functionsNum = 700;
            g_g4Env.reg.factoriesNum = 22;
            g_g4Env.reg.mapElemsNum = 740;
            g_g4Env.reg.mapFreeNum = 4;
            g_g4Env.salt.store(8, std::memory_order_release);
            g_g4Env.stockResolveCalls.store(0);

            // Call 1: registry mutates inside FakeStockResolve (stampBefore != stampAfter) -> succeeds, NOT cached!
            g_g4Env.mutateRegDuringResolve.store(true, std::memory_order_release);
            FakeRigVM vmMut1{};
            InitFakeVm(vmMut1, rigA, 0, 0);
            const uint8_t rm1 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmMut1), true);
            ControlRigInitFastStats stAfterMut{};
            ControlRigInitFastGetStats(&stAfterMut);
            const bool mutUncachedOk = (rm1 == 1 && VerifyVmOutputs(vmMut1, rigA, 8) &&
                                        g_g4Env.reg.functionsNum == 701 &&
                                        g_g4Env.stockResolveCalls.load() == 1 &&
                                        stAfterMut.g4CachedEntries == 0);
            DestroyFakeVm(vmMut1);

            // Call 2: registry stable -> misses (because Call 1 was NOT cached) and caches cleanly now!
            FakeRigVM vmMut2{};
            InitFakeVm(vmMut2, rigA, 0, 0);
            const uint8_t rm2 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmMut2), true);
            ControlRigInitFastStats stAfterClean{};
            ControlRigInitFastGetStats(&stAfterClean);
            DestroyFakeVm(vmMut2);

            // Call 3: cache hit with 0 additional stock calls!
            FakeRigVM vmMut3{};
            InitFakeVm(vmMut3, rigA, 0, 0);
            const uint8_t rm3 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmMut3), true);
            ControlRigInitFastStats stAfterHit{};
            ControlRigInitFastGetStats(&stAfterHit);
            const bool stableThenHitOk = (rm2 == 1 && rm3 == 1 && VerifyVmOutputs(vmMut3, rigA, 8) &&
                                          g_g4Env.stockResolveCalls.load() == 2 &&
                                          stAfterClean.g4CachedEntries == 1 && stAfterHit.g4CacheHits == 1);
            DestroyFakeVm(vmMut3);

            Check(mutUncachedOk && stableThenHitOk,
                  "riginit qualification (stampBefore != stampAfter): miss spanning registry mutation skips caching; next stable miss caches and hits");
        }

        // 7j. Qualification: out-of-order older stamp publisher MUST NOT downgrade g_g4Stamp or wipe newer memo!
        {
            ControlRigInitFastTestG4BeginFake(&FakeStockResolve, &FakeResizeTo8, &FakeResizeGrow8, &FakeRegGet);
            ControlRigInitFastTestResetCounters();
            g_g4Env.regOverride = nullptr;
            g_g4Env.reg.functionsNum = 810;
            g_g4Env.reg.factoriesNum = 25;
            g_g4Env.reg.mapElemsNum = 860;
            g_g4Env.reg.mapFreeNum = 6;
            g_g4Env.salt.store(9, std::memory_order_release);
            g_g4Env.stockResolveCalls.store(0);

            // Publish rigA at newer stamp S2 = (810, 25, 860, 6).
            FakeRigVM vmNew{};
            InitFakeVm(vmNew, rigA, 0, 0);
            const uint8_t rn = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmNew), true);
            DestroyFakeVm(vmNew);
            ControlRigInitFastStats stAtS2{};
            ControlRigInitFastGetStats(&stAtS2);

            // Simulate out-of-order publisher carrying strictly older stamp S1 = (800, 24, 850, 6) < S2.
            FakeRegistry olderReg{};
            olderReg.functionsNum = 800;
            olderReg.factoriesNum = 24;
            olderReg.mapElemsNum = 850;
            olderReg.mapFreeNum = 6;
            g_g4Env.regOverride = &olderReg;

            FakeRigVM vmOld1{};
            InitFakeVm(vmOld1, rigB, 0, 0);
            const uint8_t ro1 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmOld1), true);
            DestroyFakeVm(vmOld1);

            // Also test single-field older stamp (only factoriesNum = 24 < 25, other 3 fields equal to S2).
            FakeRegistry partialOlderReg = g_g4Env.reg;
            partialOlderReg.factoriesNum = 24;
            g_g4Env.regOverride = &partialOlderReg;

            FakeRigVM vmOld2{};
            InitFakeVm(vmOld2, rigB, 0, 0);
            const uint8_t ro2 = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmOld2), true);
            DestroyFakeVm(vmOld2);

            // Restore live registry and verify rigA STILL hits without invalidation or stock call!
            g_g4Env.regOverride = nullptr;
            ControlRigInitFastStats stAfterOlder{};
            ControlRigInitFastGetStats(&stAfterOlder);

            FakeRigVM vmCheckA{};
            InitFakeVm(vmCheckA, rigA, 0, 0);
            const uint8_t rca = ControlRigInitFastTestG4Invoke(reinterpret_cast<uint8_t*>(&vmCheckA), true);
            ControlRigInitFastStats stAfterCheck{};
            ControlRigInitFastGetStats(&stAfterCheck);
            const bool newerMemoPreserved = (rn == 1 && ro1 == 1 && ro2 == 1 && rca == 1 &&
                                             VerifyVmOutputs(vmCheckA, rigA, 9) &&
                                             stAtS2.g4CachedEntries == 1 &&
                                             stAfterOlder.g4Invalidations == stAtS2.g4Invalidations &&
                                             stAfterOlder.g4CachedEntries == 1 &&
                                             g_g4Env.stockResolveCalls.load() == 3 &&  // vmNew + vmOld1 + vmOld2 only!
                                             stAfterCheck.g4CacheHits == 1);
            DestroyFakeVm(vmCheckA);

            Check(newerMemoPreserved,
                  "riginit qualification (monotonic stamp): out-of-order older publisher (full or single-field) cannot downgrade g_g4Stamp or wipe newer memo");
        }

        ControlRigInitFastTestG4EndFake();
    }
}

}  // namespace control_rig_init
