// ControlRigInitFast (UE 5.3 Control Rig & RigVM Init Optimizations):
// Three provably equivalent, engine-level optimizations in the Control Rig / RigVM initialization path
// (verified on shipping Steam build 19115871, TimeDateStamp=0xF19077A4, SizeOfImage=0x9E1E000):
//
// 1. CacheBones — Replace O(N^2) linear NodeNames.Contains(BoneName) scan in FAnimNode_ControlRigBase::CacheBones_AnyThread
//    (exe+0x4AA8E80, hot loop exe+0x4AA922E..0x4AA92B2):
//    Stock iterates every required bone (r15d = BoneContainer->BoneIndicesArray.Num()) and linearly scans
//    OutNodeNames (TArray<FName> at [rbp-80h]) with exact 64-bit FName equality (`cmp [rdx], rax`), calling
//    TMap<FName, uint16>::Add (exe+0x4A956B0) on a match. We replace the 132-byte loop body [0x4AA922E..0x4AA92B2)
//    in-place (staying strictly inside stock CacheBones_AnyThread's .pdata range [0x4AA8EF9..0x4AA965C)) with a
//    35-byte Win64 ABI call through a 14-byte RX near relay to G3FastBoneMap(), restoring r10=[rbp-80h] and
//    [rsp+40h]=r15w before jumping to 0x4AA92B2. G3FastBoneMap builds an open-addressed 64-bit FName hash set once
//    per call on the thread stack (zero heap allocations for <=512 nodes; vector fallback above 512; 100% lock-free
//    and thread-safe for _AnyThread worker execution), handling all 2^64 FName values including NAME_None (0ULL),
//    and calls the exact stock TMap::Add in the exact same bone order.
//
// 2. ResolveFunctions — Memoize URigVM::ResolveFunctionsIfRequired (exe+0x49C2D10):
//    Stock acquires this+0x280 (ResolveFunctionsMutex), checks FunctionsPtr->Num == FunctionNamesPtr->Num, and on
//    mismatch resolves every FName via FName::ToString (heap alloc) + FRigVMRegistry::FindFunction (global CS
//    exe+0x9310D18 -> FName ctor -> wide string compare). We redirect all 4 direct E8 call sites in the binary
//    (0x49B291A, 0x49BC717, 0x49BFE56, 0x49C380F; zero E9 jumps, zero .rdata/.data pointers) through a 14-byte RX
//    near relay to G4ResolveFunctionsHook(), leaving 0x49C2D10's prologue untouched. On a cache hit (exact full
//    input FunctionNames byte equality + unchanged FRigVMRegistry stamp: FunctionsNum +0x80, FactoriesNum +0xC0,
//    FunctionNameToIndexMap.Elements.Num +0xD0 and NumFreeIndices +0xFC), replays the cached Functions and Factories
//    pointer arrays via UE's exact TArray ResizeTo8/ResizeGrow8 helpers (0xD8EC20 / 0xD8B620) plus any corrected
//    FunctionNames under this+0x280. Only bSuccess==true resolutions with all non-null FRigVMFunction* entries are
//    cached; any registry state change invalidates the cache automatically.
//
// 3. CacheMemoryHandles — Force single-thread inline execution in URigVM::CacheMemoryHandlesIfRequired (exe+0x49A88C0):
//    At exe+0x49A8CD4 (`44 89 74 24 28`: `mov [rsp+28h], r14d`, Flags=0), changing the single ModRM byte at
//    exe+0x49A8CD6 from 0x74 to 0x44 (`mov [rsp+28h], r8d`, where r8d==1 from 0x49A8CBD) sets
//    EParallelForFlags::ForceSingleThread=1. ParallelForInternal (0xE49530) -> GetNumberOfThreadTasks (0xDC1DD0)
//    checks `test sil, 1` and runs the exact 0..Num-1 loop synchronously on the calling thread, eliminating task
//    dispatch overhead and game-thread sleeps behind busy workers with identical output (disjoint handle slices).
//
// Safety & hardening:
//   - Installed strictly before game code starts (LoadStage::InDllMain or LoadStage::BeforeWinMain).
//   - Near RX relay block carries explicit Win64 Version=2 UNWIND_INFO registered via RtlAddFunctionTable BEFORE
//     any EXE write.
//   - Multi-site installation enforces verified rollback: every restored site is checked byte-for-byte
//     via memcmp; if ANY restore or RtlDeleteFunctionTable fails, the relay, unwind table, and original runtime
//     pointers remain permanently alive.
#include "common.h"
#include "../core/rollback_safe.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace opf {

#ifndef OPF_CONTROL_RIG_INIT_FAST_TYPES
#define OPF_CONTROL_RIG_INIT_FAST_TYPES
struct ControlRigInitFastInfo {
    // CacheBones: FAnimNode_ControlRigBase::CacheBones_AnyThread
    uint32_t g3CacheBonesRva = 0;       // 0x4AA8E80
    uint32_t g3LoopPatchRva = 0;        // 0x4AA922E
    uint32_t g3TMapAddRva = 0;          // 0x4A956B0
    // ResolveFunctions: URigVM::ResolveFunctionsIfRequired
    uint32_t g4ResolveFnRva = 0;        // 0x49C2D10
    uint32_t g4CallSiteRvas[4] = {};    // 0x49B291A, 0x49BC717, 0x49BFE56, 0x49C380F
    uint32_t g4CallSiteCount = 0;       // 4
    uint32_t g4ResizeTo8Rva = 0;        // 0xD8EC20
    uint32_t g4ResizeGrow8Rva = 0;      // 0xD8B620
    uint32_t g4ResizeShrink8Rva = 0;    // 0xDA2A40
    uint32_t g4RegGetRva = 0;           // 0x4A12FC0
    uint32_t g4RegFindFnRva = 0;        // 0x4A10D90
    uint32_t g4RegSingletonRva = 0;     // 0x9311500
    // CacheMemoryHandles: URigVM::CacheMemoryHandlesIfRequired
    uint32_t g7CacheHandlesRva = 0;     // 0x49A88C0
    uint32_t g7FlagsPatchRva = 0;       // 0x49A8CD4 (1B ModRM at +2: 0x74 -> 0x44)
    uint32_t g7ParallelForRva = 0;      // 0xE49530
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

namespace {

// ---- Byte patterns (verified unique on shipping Steam build 19115871, zero hardcoded RVAs) ----

// FAnimNode_ControlRigBase::CacheBones_AnyThread (exe+0x4AA91FF..0x4AA92D2):
//   +0x00: mov rbx,[rsp+58h]; lea r8,[rsp+60h]; xor eax,eax; lea rdx,[rbp-80h]; zero OutNodeNames/OutNodeItems;
//          lea rcx,[rbx+338h]; mov rax,[rcx]; call [rax+10h] (GetMappableNodeData)
//   +0x2F (0x4AA922E): start of 132-byte quadratic NodeNames.Contains(BoneName) loop
//   +0x8E (0x4AA928D): call TMap<FName, uint16>::Add (0x4A956B0)
//   +0xB3 (0x4AA92B2): OutNodeItems / OutNodeNames FMemory::Free cleanup
constexpr char kG3RegionPat[] =
    "48 8B 5C 24 58 4C 8D 44 24 60 33 C0 48 8D 55 80 48 89 45 80 48 89 45 88 "
    "48 8D 8B ?? ?? ?? ?? 48 89 44 24 60 48 89 44 24 68 48 8B 01 FF 50 10 "
    "4C 8B 55 80 33 C0 44 0F B7 C0 66 89 44 24 40 0F 1F 00 "
    "0F B7 C8 48 8B 06 0F B7 0C 48 49 8B 45 20 48 8D 14 49 48 63 4D 88 48 8B 04 90 "
    "49 8B D2 48 89 44 24 50 4D 8D 0C CA 4D 3B D1 74 31 0F 1F 44 00 00 "
    "48 39 02 74 0B 48 83 C2 08 49 3B D1 75 F2 EB 1C "
    "4C 8D 44 24 40 48 8B CF 48 8D 54 24 50 E8 ?? ?? ?? ?? "
    "4C 8B 55 80 44 0F B7 44 24 40 66 41 FF C0 45 0F B7 C0 66 44 89 44 24 40 "
    "41 8B C0 45 3B C7 7C 8E "
    "48 8B 4C 24 60 48 85 C9 74 09 E8 ?? ?? ?? ?? 4C 8B 55 80 4D 85 D2 74 08 49 8B CA E8 ?? ?? ?? ??";
constexpr size_t kG3LoopOff = 0x2F;         // 0x4AA922E - 0x4AA91FF
constexpr size_t kG3LoopEndOff = 0xB3;      // 0x4AA92B2 - 0x4AA91FF
constexpr size_t kG3PatchLen = kG3LoopEndOff - kG3LoopOff;  // 132 bytes (0x84)
constexpr size_t kG3TMapAddCallOff = 0x8E;  // 0x4AA928D - 0x4AA91FF
constexpr size_t kG3Free1CallOff = 0xBD;    // 0x4AA92BC - 0x4AA91FF
constexpr size_t kG3Free2CallOff = 0xCE;    // 0x4AA92CD - 0x4AA91FF

constexpr char kG3TMapAddProloguePat[] =
    "48 89 5C 24 10 48 89 6C 24 18 56 57 41 56 48 83 EC 40";

// URigVM::ResolveFunctionsIfRequired (exe+0x49C2D10..0x49C2F95):
constexpr char kG4HeadPat[] =
    "48 89 5C 24 10 48 89 6C 24 18 56 57 41 54 41 56 41 57 48 83 EC 30 "
    "48 8D 99 ?? ?? ?? ?? 4C 8B F9 48 8B CB FF 15 ?? ?? ?? ?? "
    "49 8B 87 ?? ?? ?? ?? 41 B4 01 49 8B 8F ?? ?? ?? ?? 8B 50 08 39 51 08 0F 84 ?? ?? ?? ??";
constexpr size_t kG4FnSize = 0x285;
constexpr size_t kG4CsDispOff = 0x19;           // lea rbx, [rcx + 0x280]
constexpr size_t kG4EnterCsCallOff = 0x23;      // call [EnterCriticalSection]
constexpr size_t kG4NamesPtrDispOff = 0x2C;     // mov rax, [r15 + 0x130]
constexpr size_t kG4FuncsPtrDispOff = 0x36;     // mov rcx, [r15 + 0x148]
constexpr size_t kG4ResizeTo1Off = 0x54;        // call TArray<void*>::ResizeTo (0xD8EC20)
constexpr size_t kG4ResizeGrow1Off = 0x8A;      // call TArray<void*>::ResizeGrow (0xD8B620)
constexpr size_t kG4ResizeShrink1Off = 0xB8;    // call TArray<void*>::ResizeShrink (0xDA2A40)
constexpr size_t kG4FactoriesPtrDispOff = 0xC0; // mov rcx, [r15 + 0x160]
constexpr size_t kG4ResizeTo2Off = 0xD0;        // call TArray<void*>::ResizeTo
constexpr size_t kG4ResizeGrow2Off = 0x106;     // call TArray<void*>::ResizeGrow
constexpr size_t kG4ResizeShrink2Off = 0x134;   // call TArray<void*>::ResizeShrink
constexpr size_t kG4RegGetCallOff = 0x164;      // call FRigVMRegistry::Get (0x4A12FC0)
constexpr size_t kG4FindFnCallOff = 0x17E;      // call FRigVMRegistry::FindFunction (0x4A10D90)
constexpr size_t kG4FactoryLoadOff = 0x1A7;     // 49 8B 42 18: mov rax, [r10 + 0x18]
constexpr size_t kG4LeaveCsCallOff = 0x258;     // call [LeaveCriticalSection]

// Expected URigVM member offsets (pinned against instructions inside ResolveFunctionsIfRequired)
constexpr uint32_t kVmNamesPtrOff = 0x130;
constexpr uint32_t kVmFuncsPtrOff = 0x148;
constexpr uint32_t kVmFactoriesPtrOff = 0x160;
constexpr uint32_t kVmCsOff = 0x280;

// FRigVMRegistry::Register (exe+0x4A22D65): pins Functions.NumElements (+0x80) and global CS check
constexpr char kG4RegRegisterPat[] =
    "48 8D 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? 49 8B D6 48 8B CE E8 ?? ?? ?? ?? "
    "48 8D 0D ?? ?? ?? ?? 48 8B D8 FF 15 ?? ?? ?? ?? 48 85 DB 0F 85 ?? ?? ?? ?? "
    "8B 86 ?? ?? ?? ?? 48 8D 4C 24 60";
constexpr size_t kG4RegRegFindNoLockOff = 0x13;
constexpr size_t kG4RegRegFuncsNumDispOff = 0x33;

// Expected FRigVMRegistry field offsets (pinned against Register / FindFunction_NoLock / FindDispatchFactory)
constexpr uint32_t kRegFunctionsNumOff = 0x80;  // TChunkedArray<FRigVMFunction>::NumElements
constexpr uint32_t kRegFactoriesNumOff = 0xC0;  // TArray<FRigVMDispatchFactory*>::Num
constexpr uint32_t kRegMapElemsNumOff = 0xD0;   // FunctionNameToIndexMap.Pairs.Elements.Num
constexpr uint32_t kRegMapFreeNumOff = 0xFC;    // FunctionNameToIndexMap.Pairs.NumFreeIndices

// URigVM::CacheMemoryHandlesIfRequired (exe+0x49A8C89..0x49A8CE2):
//   +0x00 (0x49A8C89): mov edx, [rdi+0x110]
//   +0x12 (0x49A8C9B): lea rax, [lambdaBody 0x49A8FE0]
//   +0x21 (0x49A8CAA): lea rcx, [L"ParallelFor Task"]
//   +0x34 (0x49A8CBD): mov r8d, 1 (MinBatchSize = 1 -> reused as EParallelForFlags::ForceSingleThread = 1!)
//   +0x4B (0x49A8CD4): 44 89 74 24 28 -> mov [rsp+28h], r14d (r14d==0 from -0x6C: 45 33 F6)
//                      patch byte +0x4D (0x49A8CD6): 0x74 -> 0x44 (mov [rsp+28h], r8d)
//   +0x54 (0x49A8CDD): call ParallelForInternal (0xE49530)
constexpr char kG7RegionPat[] =
    "8B 97 ?? ?? ?? ?? 48 8D 45 07 48 89 45 D7 4C 8D 4D F7 48 8D 05 ?? ?? ?? ?? "
    "48 89 7D DF 48 89 45 F7 48 8D 0D ?? ?? ?? ?? 48 8D 45 D7 4C 89 75 E7 48 89 45 FF "
    "41 B8 01 00 00 00 48 8D 45 E7 44 89 75 EF 48 89 44 24 30 0F B6 45 67 "
    "44 89 74 24 28 88 44 24 20 E8 ?? ?? ?? ??";
constexpr size_t kG7LambdaLeaOff = 0x12;
constexpr size_t kG7StrLeaOff = 0x21;
constexpr size_t kG7FlagsInsnOff = 0x4B;       // 0x49A8CD4
constexpr size_t kG7FlagsModRmOff = 0x4D;      // 0x49A8CD6: 0x74 (r14d=0) -> 0x44 (r8d=1)
constexpr size_t kG7ParallelForCallOff = 0x54; // 0x49A8CDD
constexpr size_t kG7XorR14BackOff = 0x6C;      // 0x49A8C1D: 45 33 F6 (xor r14d, r14d)
constexpr uint8_t kG7OrigByte = 0x74;
constexpr uint8_t kG7PatchedByte = 0x44;

constexpr char kG7LambdaHeadPat[] = "48 83 EC 38 48 8B 41 08";
constexpr char kG7ParallelForHeadPat[] = "85 D2 0F 84 ?? ?? ?? ?? 4C 8B DC";
constexpr size_t kG7ParForTaskCountCallOff = 0x46;  // 0xE49576 -> 0xDC1DD0
constexpr char kG7ForceSingleCheckPat[] = "83 FB 01 7E 23 40 F6 C6 01 75 1D";

// ---- Near RX relay region layout (128 bytes) ----
//   +0x00..+0x0D (14B): CacheBones relay `jmp qword ptr [rip+0]` -> &G3FastBoneMap
//   +0x10..+0x1D (14B): ResolveFunctions relay `jmp qword ptr [rip+0]` -> &G4ResolveFunctionsHook
//   +0x20..+0x37 (24B): RUNTIME_FUNCTION[2] (for CacheBones relay and ResolveFunctions relay)
//   +0x40..+0x43  (4B): Win64 Version=2 UNWIND_INFO (0-prolog leaf tail-jump relay)
constexpr size_t kRelayRegionSize = 128;
constexpr size_t kG3RelayOff = 0x00;
constexpr size_t kG4RelayOff = 0x10;
constexpr size_t kRelayLen = 14;
constexpr size_t kRelayRfOff = 0x20;
constexpr size_t kRelayUnwindOff = 0x40;
constexpr uint8_t kRelayUnwindV2[4] = {
    0x02,  // Version=2 (explicit epilog table = none), Flags=0
    0x00,  // SizeOfProlog=0 (pure 1-instruction leaf tail-jump, RSP unchanged)
    0x00,  // CountOfCodes=0
    0x00,  // FrameRegister=0, FrameOffset=0
};
static_assert(kG3RelayOff + kRelayLen <= kG4RelayOff &&
                  kG4RelayOff + kRelayLen <= kRelayRfOff &&
                  (kRelayRfOff % 4) == 0 &&
                  kRelayRfOff + 2 * sizeof(RUNTIME_FUNCTION) <= kRelayUnwindOff &&
                  (kRelayUnwindOff % 4) == 0 &&
                  kRelayUnwindOff + sizeof(kRelayUnwindV2) <= kRelayRegionSize,
              "Relay region layout invariant");

// ---- Function pointer types & runtime state ----

struct UeArray8 {
    uint64_t* data;
    int32_t num;
    int32_t max;
};
static_assert(sizeof(UeArray8) == 16, "TArray<void*/FName> layout");

struct RegStamp {
    int32_t functionsNum = 0;
    int32_t factoriesNum = 0;
    int32_t mapElemsNum = 0;
    int32_t mapFreeNum = 0;
    bool operator==(const RegStamp& o) const noexcept
    {
        return functionsNum == o.functionsNum && factoriesNum == o.factoriesNum &&
               mapElemsNum == o.mapElemsNum && mapFreeNum == o.mapFreeNum;
    }
    bool operator!=(const RegStamp& o) const noexcept { return !(*this == o); }
};

// ResolveFunctions qualification: FRigVMRegistry is append-only in this shipping build (TChunkedArray<FRigVMFunction>
// never relocates existing slots, and no removal or same-name replacement runs during normal play).
// Returns true iff `candidate` is strictly older than `current` across the 4 tracked registry counters
// (every field <= current and at least one field < current), preventing an out-of-order publisher from
// downgrading g_g4Stamp or wiping a newer memo populated by a concurrent VM.
bool StampIsOlder(const RegStamp& candidate, const RegStamp& current) noexcept
{
    if (candidate.functionsNum > current.functionsNum ||
        candidate.factoriesNum > current.factoriesNum ||
        candidate.mapElemsNum > current.mapElemsNum ||
        candidate.mapFreeNum > current.mapFreeNum) {
        return false;
    }
    return candidate != current;
}

using TMapAddFn = void (*)(uint8_t* map, const uint64_t* key, const uint16_t* value);
using ResolveFn = uint8_t (*)(uint8_t* vm);
using ResizeTo8Fn = void (*)(void* arr, int32_t newMax);
using ResizeGrow8Fn = void (*)(void* arr, int32_t oldNum);
using RegGetFn = uint8_t* (*)();

// Runtime targets published atomically before patching any game site.
std::atomic<TMapAddFn> g_g3TMapAdd{nullptr};
std::atomic<ResolveFn> g_g4OrigResolve{nullptr};
std::atomic<ResizeTo8Fn> g_g4ResizeTo8{nullptr};
std::atomic<ResizeGrow8Fn> g_g4ResizeGrow8{nullptr};
std::atomic<RegGetFn> g_g4RegGet{nullptr};

// Live enable toggles & installation state.
std::atomic<bool> g_installed{false};
std::atomic<bool> g_g3Enabled{true};
std::atomic<bool> g_g4Enabled{true};
std::atomic<bool> g_g7Active{false};
uint8_t* g_g7ModRmSite = nullptr;
uint8_t* g_installedRelay = nullptr;
ControlRigInitFastInfo g_installedInfo{};

// Stats counters.
std::atomic<uint64_t> g_g3Calls{0};
std::atomic<uint64_t> g_g3Bones{0};
std::atomic<uint64_t> g_g3Hits{0};
std::atomic<uint64_t> g_g3HeapFallbacks{0};

std::atomic<uint64_t> g_g4Calls{0};
std::atomic<uint64_t> g_g4AlreadyResolved{0};
std::atomic<uint64_t> g_g4CacheHits{0};
std::atomic<uint64_t> g_g4CacheMisses{0};
std::atomic<uint64_t> g_g4Invalidations{0};
std::atomic<uint64_t> g_g4CachedEntriesCount{0};

// ---- Helpers ----

bool Rel32Fits(int64_t rel) noexcept { return rel == static_cast<int32_t>(rel); }

uint32_t ReadU32(const uint8_t* p) noexcept
{
    uint32_t v = 0;
    memcpy(&v, p, sizeof v);
    return v;
}

inline size_t HashFName64(uint64_t v) noexcept
{
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    return static_cast<size_t>(v);
}

uint64_t Fnv64(const void* data, size_t bytes) noexcept
{
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < bytes; ++i) {
        h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}

struct CsGuard {
    CRITICAL_SECTION* cs;
    explicit CsGuard(CRITICAL_SECTION* c) noexcept : cs(c)
    {
        if (cs) EnterCriticalSection(cs);
    }
    ~CsGuard()
    {
        if (cs) LeaveCriticalSection(cs);
    }
    void Unlock() noexcept
    {
        if (cs) {
            LeaveCriticalSection(cs);
            cs = nullptr;
        }
    }
    CsGuard(const CsGuard&) = delete;
    CsGuard& operator=(const CsGuard&) = delete;
};

struct SrwSharedGuard {
    SRWLOCK* lock;
    explicit SrwSharedGuard(SRWLOCK* l) noexcept : lock(l)
    {
        if (lock) AcquireSRWLockShared(lock);
    }
    ~SrwSharedGuard()
    {
        if (lock) ReleaseSRWLockShared(lock);
    }
    SrwSharedGuard(const SrwSharedGuard&) = delete;
    SrwSharedGuard& operator=(const SrwSharedGuard&) = delete;
};

struct SrwExclusiveGuard {
    SRWLOCK* lock;
    explicit SrwExclusiveGuard(SRWLOCK* l) noexcept : lock(l)
    {
        if (lock) AcquireSRWLockExclusive(lock);
    }
    ~SrwExclusiveGuard()
    {
        if (lock) ReleaseSRWLockExclusive(lock);
    }
    SrwExclusiveGuard(const SrwExclusiveGuard&) = delete;
    SrwExclusiveGuard& operator=(const SrwExclusiveGuard&) = delete;
};

// Walk PE .pdata (including UNW_FLAG_CHAININFO) to recover the enclosing function's primary entry RVA
// and the leaf RUNTIME_FUNCTION range containing `rva`.
bool LookupPdataChain(const GameModule& game, uint32_t rva, uint32_t* outRootBegin,
                      uint32_t* outLeafBegin, uint32_t* outLeafEnd) noexcept
{
    if (!game.base || game.sizeOfImage < sizeof(IMAGE_DOS_HEADER)) return false;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(game.base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(game.base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (!dir.VirtualAddress || dir.Size < sizeof(RUNTIME_FUNCTION)) return false;
    if (dir.VirtualAddress + dir.Size > game.sizeOfImage) return false;

    const auto* fns = reinterpret_cast<const RUNTIME_FUNCTION*>(game.base + dir.VirtualAddress);
    const size_t n = dir.Size / sizeof(RUNTIME_FUNCTION);
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (fns[mid].EndAddress <= rva) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= n || rva < fns[lo].BeginAddress || rva >= fns[lo].EndAddress) return false;

    RUNTIME_FUNCTION cur = fns[lo];
    if (outLeafBegin) *outLeafBegin = cur.BeginAddress;
    if (outLeafEnd) *outLeafEnd = cur.EndAddress;

    for (int depth = 0; depth < 8; ++depth) {
        if (cur.UnwindData + 4 > game.sizeOfImage) return false;
        const uint8_t* const u = game.base + cur.UnwindData;
        const uint8_t flags = static_cast<uint8_t>(u[0] >> 3);
        if ((flags & 0x04u) == 0) {  // !UNW_FLAG_CHAININFO
            if (outRootBegin) *outRootBegin = cur.BeginAddress;
            return true;
        }
        const uint32_t cnt = u[2];
        const uint32_t chainOff = cur.UnwindData + 4u + ((cnt + 1u) & ~1u) * 2u;
        if (chainOff + sizeof(RUNTIME_FUNCTION) > game.sizeOfImage) return false;
        memcpy(&cur, game.base + chainOff, sizeof cur);
    }
    return false;
}

// ---- CacheBones: O(1) open-addressed FName hash set for CacheBones_AnyThread ----

void G3LinearScan(uint8_t* boneMap, const uint16_t* boneIndices, const uint8_t* refBoneInfo,
                  const uint64_t* nodeNames, int32_t nodeCount, int32_t count, TMapAddFn tmapAdd)
{
    uint64_t hits = 0;
    for (int32_t i = 0; i < count; ++i) {
        const uint16_t skelIdx = boneIndices[i];
        uint64_t boneName = 0;
        memcpy(&boneName, refBoneInfo + static_cast<size_t>(skelIdx) * 12u, sizeof boneName);
        for (int32_t j = 0; j < nodeCount; ++j) {
            if (nodeNames[j] == boneName) {
                uint16_t cpIdx = static_cast<uint16_t>(i);
                tmapAdd(boneMap, &boneName, &cpIdx);
                ++hits;
                break;
            }
        }
    }
    g_g3Hits.fetch_add(hits, std::memory_order_relaxed);
}

void G3FastBoneMap(uint8_t* boneMap, const uint8_t* boneContainer, const uint8_t* refSkeleton,
                   const uint8_t* nodeNamesArr, int32_t numRequiredBones)
{
    g_g3Calls.fetch_add(1, std::memory_order_relaxed);
    if (numRequiredBones <= 0 || !boneMap || !boneContainer || !refSkeleton || !nodeNamesArr) return;
    const TMapAddFn tmapAdd = g_g3TMapAdd.load(std::memory_order_acquire);
    if (!tmapAdd) return;

    const int32_t count = numRequiredBones > 65535 ? 65535 : numRequiredBones;
    g_g3Bones.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);

    const auto* const nodeArr = reinterpret_cast<const UeArray8*>(nodeNamesArr);
    const int32_t nodeCount = nodeArr->num;
    const uint64_t* const nodeNames = nodeArr->data;
    if (nodeCount <= 0 || !nodeNames) return;

    const uint16_t* const boneIndices = *reinterpret_cast<const uint16_t* const*>(boneContainer);
    const uint8_t* const refBoneInfo = *reinterpret_cast<const uint8_t* const*>(refSkeleton + 0x20);
    if (!boneIndices || !refBoneInfo) return;

    constexpr int32_t kLinearThreshold = 4;
    constexpr int32_t kMaxHashableNodes = 1 << 22;  // 4M sanity cap
    if (!g_g3Enabled.load(std::memory_order_relaxed) || nodeCount <= kLinearThreshold ||
        nodeCount > kMaxHashableNodes) {
        G3LinearScan(boneMap, boneIndices, refBoneInfo, nodeNames, nodeCount, count, tmapAdd);
        return;
    }

    // Power-of-2 table capacity >= 2 * nodeCount (load factor <= 0.50).
    size_t cap = 16u;
    const size_t minCap = static_cast<size_t>(nodeCount) * 2u;
    while (cap < minCap) cap <<= 1u;

    // Stack buffer holds up to 1024 slots (<= 512 nodes -> zero heap allocations in the common case).
    constexpr size_t kStackSlots = 1024u;
    uint64_t stackBuf[kStackSlots];
    std::vector<uint64_t> heapBuf;
    uint64_t* table = nullptr;
    if (cap <= kStackSlots) {
        memset(stackBuf, 0, cap * sizeof(uint64_t));
        table = stackBuf;
    } else {
        heapBuf.assign(cap, 0ull);
        table = heapBuf.data();
        g_g3HeapFallbacks.fetch_add(1, std::memory_order_relaxed);
    }

    // Insert all node names into open-addressed set; handle 0ULL (NAME_None) separately via hasZero
    // so every possible 64-bit FName value is represented without sentinel collision.
    const size_t mask = cap - 1u;
    bool hasZero = false;
    for (int32_t j = 0; j < nodeCount; ++j) {
        const uint64_t v = nodeNames[j];
        if (v == 0ull) {
            hasZero = true;
            continue;
        }
        size_t slot = HashFName64(v) & mask;
        while (table[slot] != 0ull && table[slot] != v) {
            slot = (slot + 1u) & mask;
        }
        table[slot] = v;
    }

    // Probe each required bone in exact stock order 0..count-1 and invoke stock TMap::Add on hits.
    uint64_t hits = 0;
    for (int32_t i = 0; i < count; ++i) {
        const uint16_t skelIdx = boneIndices[i];
        uint64_t boneName = 0;
        memcpy(&boneName, refBoneInfo + static_cast<size_t>(skelIdx) * 12u, sizeof boneName);
        bool found = false;
        if (boneName == 0ull) {
            found = hasZero;
        } else {
            size_t slot = HashFName64(boneName) & mask;
            for (;;) {
                const uint64_t cur = table[slot];
                if (cur == boneName) {
                    found = true;
                    break;
                }
                if (cur == 0ull) break;
                slot = (slot + 1u) & mask;
            }
        }
        if (found) {
            uint16_t cpIdx = static_cast<uint16_t>(i);
            tmapAdd(boneMap, &boneName, &cpIdx);
            ++hits;
        }
    }
    g_g3Hits.fetch_add(hits, std::memory_order_relaxed);
}

// ---- ResolveFunctions: Content-keyed memoization of URigVM::ResolveFunctionsIfRequired ----

struct G4CacheEntry {
    uint64_t hash = 0;
    std::vector<uint64_t> inNames;
    std::vector<uint64_t> outFuncs;
    std::vector<uint64_t> outFactories;
    std::vector<uint64_t> outNames;  // non-empty only when anyNameChanged == true
    bool anyNameChanged = false;
};

constexpr size_t kG4MaxEntries = 256;
constexpr int32_t kG4MaxCacheableNames = 65536;

SRWLOCK g_g4Lock = SRWLOCK_INIT;
RegStamp g_g4Stamp{};
bool g_g4HasStamp = false;
std::vector<std::unique_ptr<G4CacheEntry>> g_g4Entries;

RegStamp ReadRegStamp(const uint8_t* reg) noexcept
{
    RegStamp s{};
    if (!reg) return s;
    std::atomic_thread_fence(std::memory_order_acquire);
    s.functionsNum = *reinterpret_cast<const volatile int32_t*>(reg + kRegFunctionsNumOff);
    s.factoriesNum = *reinterpret_cast<const volatile int32_t*>(reg + kRegFactoriesNumOff);
    s.mapElemsNum = *reinterpret_cast<const volatile int32_t*>(reg + kRegMapElemsNumOff);
    s.mapFreeNum = *reinterpret_cast<const volatile int32_t*>(reg + kRegMapFreeNumOff);
    std::atomic_thread_fence(std::memory_order_acquire);
    return s;
}

// Matches stock 0x49C2D56..0x49C2DB4 / 0x49C2DD4..0x49C2E30 for n > 0 using UE's exact TArray helpers.
// On any allocation/header failure (null data or max < n), resets arr->num = 0 BEFORE
// returning false so stock fallback never observes Functions.Num == FunctionNames.Num with invalid storage.
bool ReplayPtrArray(UeArray8* arr, const uint64_t* src, int32_t n,
                    ResizeTo8Fn resizeTo8, ResizeGrow8Fn resizeGrow8)
{
    if (!arr || !src || n <= 0) {
        if (arr) arr->num = 0;
        return false;
    }
    const int32_t oldMax = arr->max;
    arr->num = 0;
    if (oldMax < 0) resizeTo8(arr, 0);
    arr->num = n;
    if (static_cast<uint32_t>(n) > static_cast<uint32_t>(arr->max)) {
        resizeGrow8(arr, 0);
    }
    if (!arr->data || arr->max < n) {
        arr->num = 0;
        return false;
    }
    memcpy(arr->data, src, static_cast<size_t>(n) * sizeof(uint64_t));
    return true;
}

bool SameNames(const G4CacheEntry& e, uint64_t hash, const uint64_t* names, int32_t n) noexcept
{
    return e.hash == hash && e.inNames.size() == static_cast<size_t>(n) &&
           memcmp(e.inNames.data(), names, static_cast<size_t>(n) * sizeof(uint64_t)) == 0;
}

void G4ClearCache()
{
    SrwExclusiveGuard guard(&g_g4Lock);
    g_g4Entries.clear();
    g_g4HasStamp = false;
    g_g4Stamp = RegStamp{};
    g_g4CachedEntriesCount.store(0, std::memory_order_relaxed);
}

uint8_t G4ResolveFunctionsHook(uint8_t* vm)
{
    const ResolveFn orig = g_g4OrigResolve.load(std::memory_order_acquire);
    if (!orig) return 0;
    if (!vm || !g_g4Enabled.load(std::memory_order_relaxed)) {
        return orig(vm);
    }
    g_g4Calls.fetch_add(1, std::memory_order_relaxed);

    const ResizeTo8Fn resizeTo8 = g_g4ResizeTo8.load(std::memory_order_acquire);
    const ResizeGrow8Fn resizeGrow8 = g_g4ResizeGrow8.load(std::memory_order_acquire);
    const RegGetFn regGet = g_g4RegGet.load(std::memory_order_acquire);
    if (!resizeTo8 || !resizeGrow8 || !regGet) {
        return orig(vm);
    }

    auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(vm + kVmCsOff);
    CsGuard csGuard(cs);

    auto* const names = *reinterpret_cast<UeArray8**>(vm + kVmNamesPtrOff);
    auto* const funcs = *reinterpret_cast<UeArray8**>(vm + kVmFuncsPtrOff);
    auto* const factories = *reinterpret_cast<UeArray8**>(vm + kVmFactoriesPtrOff);
    if (!names || !funcs || !factories) {
        return orig(vm);
    }

    // Fast path matching stock 0x49C2D4A..0x49C2D50: already resolved!
    const int32_t n = names->num;
    if (funcs->num == n) {
        g_g4AlreadyResolved.fetch_add(1, std::memory_order_relaxed);
        return 1;
    }

    // Non-positive or oversized name list: let stock handle cleanly.
    if (n <= 0 || n > kG4MaxCacheableNames || !names->data) {
        g_g4CacheMisses.fetch_add(1, std::memory_order_relaxed);
        return orig(vm);
    }

    // Ensure registry singleton is initialized (exact same call stock makes inside the loop) and read its stamp.
    const uint8_t* const reg = regGet();
    if (!reg) {
        g_g4CacheMisses.fetch_add(1, std::memory_order_relaxed);
        return orig(vm);
    }
    const RegStamp stampBefore = ReadRegStamp(reg);
    const uint64_t hash = Fnv64(names->data, static_cast<size_t>(n) * sizeof(uint64_t));

    // Shared-lock fast lookup + in-place replay (zero UAF because shared lock stays held across memcpy;
    // lock order is strictly vm+0x280 -> g_g4Lock everywhere).
    bool stampChanged = false;
    {
        SrwSharedGuard readGuard(&g_g4Lock);
        if (g_g4HasStamp) {
            if (g_g4Stamp != stampBefore) {
                stampChanged = true;
            } else {
                for (const auto& up : g_g4Entries) {
                    const G4CacheEntry& e = *up;
                    if (SameNames(e, hash, names->data, n)) {
                        if (ReplayPtrArray(funcs, e.outFuncs.data(), n, resizeTo8, resizeGrow8) &&
                            ReplayPtrArray(factories, e.outFactories.data(), n, resizeTo8, resizeGrow8)) {
                            if (e.anyNameChanged) {
                                memcpy(names->data, e.outNames.data(), static_cast<size_t>(n) * sizeof(uint64_t));
                            }
                            g_g4CacheHits.fetch_add(1, std::memory_order_relaxed);
                            return 1;
                        }
                        // If EITHER Functions or Factories replay failed, roll back BOTH
                        // counts before falling back to stock so stock never observes Functions.Num == n
                        // and falsely returns true with unallocated/partial storage.
                        funcs->num = 0;
                        factories->num = 0;
                        break;
                    }
                }
            }
        }
    }

    if (stampChanged) {
        SrwExclusiveGuard writeGuard(&g_g4Lock);
        // Never downgrade g_g4Stamp or wipe a newer memo when stampBefore is strictly older than g_g4Stamp.
        if (g_g4HasStamp && g_g4Stamp != stampBefore && !StampIsOlder(stampBefore, g_g4Stamp)) {
            if (!g_g4Entries.empty()) {
                g_g4Entries.clear();
                g_g4Invalidations.fetch_add(1, std::memory_order_relaxed);
                g_g4CachedEntriesCount.store(0, std::memory_order_relaxed);
            }
            g_g4Stamp = stampBefore;
        }
    }

    // Cache miss: snapshot input FunctionNames BEFORE stock can overwrite any corrected names,
    // then run stock ResolveFunctionsIfRequired while still holding vm+0x280 (Win32 CRITICAL_SECTION
    // is re-entrant on the owning thread, preventing any concurrent thread from mutating this URigVM).
    g_g4CacheMisses.fetch_add(1, std::memory_order_relaxed);
    std::vector<uint64_t> savedInNames(names->data, names->data + n);

    const uint8_t ok = orig(vm);
    if (!ok) {
        return ok;  // Never cache unresolved/failed resolutions.
    }

    // Verify all outputs are complete and every FRigVMFunction* is non-null before recording.
    std::unique_ptr<G4CacheEntry> newEntry;
    RegStamp stampAfter{};
    if (funcs->num == n && factories->num == n && names->num == n &&
        funcs->data && factories->data && names->data) {
        bool allNonNull = true;
        for (int32_t i = 0; i < n; ++i) {
            if (funcs->data[i] == 0ull) {
                allNonNull = false;
                break;
            }
        }
        if (allNonNull) {
            stampAfter = ReadRegStamp(reg);
            // Require exact stampBefore == stampAfter so a miss spanning a concurrent
            // FRigVMRegistry mutation is never cached.
            if (stampAfter == stampBefore && stampAfter.functionsNum > 0) {
                newEntry = std::make_unique<G4CacheEntry>();
                newEntry->hash = hash;
                newEntry->inNames = std::move(savedInNames);
                newEntry->outFuncs.assign(funcs->data, funcs->data + n);
                newEntry->outFactories.assign(factories->data, factories->data + n);
                if (memcmp(newEntry->inNames.data(), names->data, static_cast<size_t>(n) * sizeof(uint64_t)) != 0) {
                    newEntry->anyNameChanged = true;
                    newEntry->outNames.assign(names->data, names->data + n);
                }
            }
        }
    }

    // Release vm+0x280 before taking exclusive g_g4Lock to keep lock hold minimal.
    csGuard.Unlock();

    if (newEntry) {
        SrwExclusiveGuard writeGuard(&g_g4Lock);
        // Re-sample registry stamp under exclusive g_g4Lock and enforce monotonic
        // progression across all 4 fields so neither a mid-flight mutation nor an out-of-order older
        // publisher can downgrade g_g4Stamp or overwrite a newer memo.
        const RegStamp stampNow = ReadRegStamp(reg);
        if (stampNow != stampAfter) {
            if (g_g4HasStamp && g_g4Stamp != stampNow && !StampIsOlder(stampNow, g_g4Stamp)) {
                if (!g_g4Entries.empty()) {
                    g_g4Entries.clear();
                    g_g4Invalidations.fetch_add(1, std::memory_order_relaxed);
                    g_g4CachedEntriesCount.store(0, std::memory_order_relaxed);
                }
                g_g4Stamp = stampNow;
            }
        } else if (g_g4HasStamp && StampIsOlder(stampAfter, g_g4Stamp)) {
            // Stale out-of-order publisher: keep the newer g_g4Stamp and its cached entries intact.
        } else {
            if (!g_g4HasStamp) {
                g_g4Stamp = stampAfter;
                g_g4HasStamp = true;
            } else if (g_g4Stamp != stampAfter) {
                if (!g_g4Entries.empty()) {
                    g_g4Entries.clear();
                    g_g4Invalidations.fetch_add(1, std::memory_order_relaxed);
                }
                g_g4Stamp = stampAfter;
            }
            bool dup = false;
            for (const auto& up : g_g4Entries) {
                if (SameNames(*up, newEntry->hash, newEntry->inNames.data(), n)) {
                    dup = true;
                    break;
                }
            }
            if (!dup && g_g4Entries.size() < kG4MaxEntries) {
                g_g4Entries.push_back(std::move(newEntry));
            }
            g_g4CachedEntriesCount.store(g_g4Entries.size(), std::memory_order_relaxed);
        }
    }

    return ok;
}

// ---- Discovery (zero hardcoded RVAs; full structural + offset cross-checks) ----

struct ResolvedSites {
    // CacheBones
    uint8_t* g3LoopPatch = nullptr;
    uint8_t* g3TMapAdd = nullptr;
    // ResolveFunctions
    uint8_t* g4ResolveFn = nullptr;
    uint8_t* g4CallSites[4] = {};
    size_t g4CallSiteCount = 0;
    uint8_t* g4ResizeTo8 = nullptr;
    uint8_t* g4ResizeGrow8 = nullptr;
    uint8_t* g4ResizeShrink8 = nullptr;
    uint8_t* g4RegGet = nullptr;
    uint8_t* g4RegFindFn = nullptr;
    uint8_t* g4RegSingleton = nullptr;
    // CacheMemoryHandles
    uint8_t* g7FlagsPatch = nullptr;  // 0x49A8CD4 (5-byte instruction; ModRM is at +2)
    uint8_t* g7ParallelFor = nullptr;

    ControlRigInitFastInfo info{};
};

bool MatchesAtExact(const Section& sec, const uint8_t* at, const Pattern& pat) noexcept
{
    return at && at >= sec.begin && at + pat.size() <= sec.end && MatchesAt(at, pat);
}

bool DiscoverSites(const GameModule& game, ResolvedSites* out, const char** why)
{
    if (why) *why = nullptr;
    if (!out) return false;
    *out = {};
    if (!game.base || !game.text.begin || !game.text.end || !game.rdata.begin || !game.rdata.end) {
        if (why) *why = "invalid GameModule sections";
        return false;
    }

    const auto rvaOf = [&](const void* p) -> uint32_t {
        return static_cast<uint32_t>(static_cast<const uint8_t*>(p) - game.base);
    };

    // ---- 1. Discover & verify CacheBones (FAnimNode_ControlRigBase::CacheBones_AnyThread) ----
    const auto g3Hits = FindAll(game.text, ParsePattern(kG3RegionPat));
    if (g3Hits.size() != 1) {
        if (why) *why = "CacheBones_AnyThread quadratic loop pattern not found uniquely";
        return false;
    }
    uint8_t* const g3Base = g3Hits[0];
    uint8_t* const g3LoopPatch = g3Base + kG3LoopOff;
    uint8_t* const g3TMapAdd = RipTarget(g3Base + kG3TMapAddCallOff, 1, 5);
    uint8_t* const g3Free1 = RipTarget(g3Base + kG3Free1CallOff, 1, 5);
    uint8_t* const g3Free2 = RipTarget(g3Base + kG3Free2CallOff, 1, 5);

    if (!MatchesAtExact(game.text, g3TMapAdd, ParsePattern(kG3TMapAddProloguePat))) {
        if (why) *why = "CacheBones TMap::Add target prologue verification failed";
        return false;
    }
    if (!game.text.Contains(g3Free1) || g3Free1 != g3Free2) {
        if (why) *why = "CacheBones cleanup FMemory::Free cross-check failed";
        return false;
    }
    uint32_t g3RootRva = 0, g3LeafBegin = 0, g3LeafEnd = 0;
    const uint32_t g3PatchRva = rvaOf(g3LoopPatch);
    if (!LookupPdataChain(game, g3PatchRva, &g3RootRva, &g3LeafBegin, &g3LeafEnd) ||
        g3PatchRva < g3LeafBegin || g3PatchRva + kG3PatchLen > g3LeafEnd) {
        if (why) *why = "CacheBones .pdata unwind containment verification failed";
        return false;
    }

    // ---- 2. Discover & verify ResolveFunctions (URigVM::ResolveFunctionsIfRequired + all callers + registry) ----
    void** const impEnterCs = FindImportSlot(game.base, "KERNEL32.dll", "EnterCriticalSection");
    void** const impLeaveCs = FindImportSlot(game.base, "KERNEL32.dll", "LeaveCriticalSection");
    if (!impEnterCs || !impLeaveCs) {
        if (why) *why = "ResolveFunctions KERNEL32 EnterCriticalSection / LeaveCriticalSection imports not found";
        return false;
    }
    const auto g4Hits = FindAll(game.text, ParsePattern(kG4HeadPat));
    if (g4Hits.size() != 1) {
        if (why) *why = "URigVM::ResolveFunctionsIfRequired pattern not found uniquely";
        return false;
    }
    uint8_t* const g4Fn = g4Hits[0];
    if (g4Fn + kG4FnSize > game.text.end) {
        if (why) *why = "ResolveFunctionsIfRequired truncated";
        return false;
    }
    // Pin member offsets & IAT CS calls directly from ResolveFunctionsIfRequired instructions.
    if (ReadU32(g4Fn + kG4CsDispOff) != kVmCsOff ||
        ReadU32(g4Fn + kG4NamesPtrDispOff) != kVmNamesPtrOff ||
        ReadU32(g4Fn + kG4FuncsPtrDispOff) != kVmFuncsPtrOff ||
        ReadU32(g4Fn + kG4FactoriesPtrDispOff) != kVmFactoriesPtrOff) {
        if (why) *why = "ResolveFunctions URigVM member offset verification failed";
        return false;
    }
    if (g4Fn[kG4EnterCsCallOff] != 0xFF || g4Fn[kG4EnterCsCallOff + 1] != 0x15 ||
        RipTarget(g4Fn + kG4EnterCsCallOff, 2, 6) != reinterpret_cast<uint8_t*>(impEnterCs) ||
        g4Fn[kG4LeaveCsCallOff] != 0xFF || g4Fn[kG4LeaveCsCallOff + 1] != 0x15 ||
        RipTarget(g4Fn + kG4LeaveCsCallOff, 2, 6) != reinterpret_cast<uint8_t*>(impLeaveCs)) {
        if (why) *why = "ResolveFunctions Enter/LeaveCriticalSection IAT cross-check failed";
        return false;
    }
    if (g4Fn[kG4FactoryLoadOff] != 0x49 || g4Fn[kG4FactoryLoadOff + 1] != 0x8B ||
        g4Fn[kG4FactoryLoadOff + 2] != 0x42 || g4Fn[kG4FactoryLoadOff + 3] != 0x18) {
        if (why) *why = "ResolveFunctions FRigVMFunction::Factory (+0x18) load verification failed";
        return false;
    }
    // Verify internal helper call instructions and cross-check duplicated TArray helper calls.
    if (g4Fn[kG4ResizeTo1Off] != 0xE8 || g4Fn[kG4ResizeTo2Off] != 0xE8 ||
        g4Fn[kG4ResizeGrow1Off] != 0xE8 || g4Fn[kG4ResizeGrow2Off] != 0xE8 ||
        g4Fn[kG4ResizeShrink1Off] != 0xE8 || g4Fn[kG4ResizeShrink2Off] != 0xE8 ||
        g4Fn[kG4RegGetCallOff] != 0xE8 || g4Fn[kG4FindFnCallOff] != 0xE8) {
        if (why) *why = "ResolveFunctions internal helper call opcodes mismatch";
        return false;
    }
    uint8_t* const resizeTo1 = RipTarget(g4Fn + kG4ResizeTo1Off, 1, 5);
    uint8_t* const resizeTo2 = RipTarget(g4Fn + kG4ResizeTo2Off, 1, 5);
    uint8_t* const resizeGrow1 = RipTarget(g4Fn + kG4ResizeGrow1Off, 1, 5);
    uint8_t* const resizeGrow2 = RipTarget(g4Fn + kG4ResizeGrow2Off, 1, 5);
    uint8_t* const resizeShrink1 = RipTarget(g4Fn + kG4ResizeShrink1Off, 1, 5);
    uint8_t* const resizeShrink2 = RipTarget(g4Fn + kG4ResizeShrink2Off, 1, 5);
    uint8_t* const regGet = RipTarget(g4Fn + kG4RegGetCallOff, 1, 5);
    uint8_t* const regFindFn = RipTarget(g4Fn + kG4FindFnCallOff, 1, 5);
    if (!game.text.Contains(resizeTo1) || resizeTo1 != resizeTo2 ||
        !game.text.Contains(resizeGrow1) || resizeGrow1 != resizeGrow2 ||
        !game.text.Contains(resizeShrink1) || resizeShrink1 != resizeShrink2 ||
        !game.text.Contains(regGet) || !game.text.Contains(regFindFn)) {
        if (why) *why = "ResolveFunctions TArray / FRigVMRegistry helper cross-check failed";
        return false;
    }

    // Verify FRigVMRegistry::Get returns singleton via `lea rax, [regSingleton]` at +0x35.
    if (regGet + 0x41 > game.text.end ||
        regGet[0x35] != 0x48 || regGet[0x36] != 0x8D || regGet[0x37] != 0x05) {
        if (why) *why = "ResolveFunctions FRigVMRegistry::Get singleton LEA verification failed";
        return false;
    }
    uint8_t* const regSingleton = RipTarget(regGet + 0x35, 3, 7);
    if (game.data.begin && game.data.end && !game.data.Contains(regSingleton)) {
        if (why) *why = "ResolveFunctions FRigVMRegistry singleton outside .data";
        return false;
    }

    // Verify FRigVMRegistry::FindFunction -> FindFunction_NoLock -> FindDispatchFactory and pin all 4 stamp offsets!
    if (regFindFn + 0x35 > game.text.end || regFindFn[0x23] != 0xE8) {
        if (why) *why = "ResolveFunctions FRigVMRegistry::FindFunction inner call verification failed";
        return false;
    }
    uint8_t* const regFindNoLock = RipTarget(regFindFn + 0x23, 1, 5);
    if (!game.text.Contains(regFindNoLock) || regFindNoLock + 0x160 > game.text.end) {
        if (why) *why = "ResolveFunctions FRigVMRegistry::FindFunction_NoLock out of bounds";
        return false;
    }
    // FindFunction_NoLock+0x4B: 41 8B 8C 24 D0 00 00 00 (mov ecx, [r12+0xD0])
    // FindFunction_NoLock+0x5F: 41 3B 8C 24 FC 00 00 00 (cmp ecx, [r12+0xFC])
    // FindFunction_NoLock+0x15B: E8 ... (call FindDispatchFactory)
    if (regFindNoLock[0x4B] != 0x41 || regFindNoLock[0x4C] != 0x8B || regFindNoLock[0x4D] != 0x8C ||
        regFindNoLock[0x4E] != 0x24 || ReadU32(regFindNoLock + 0x4F) != kRegMapElemsNumOff ||
        regFindNoLock[0x5F] != 0x41 || regFindNoLock[0x60] != 0x3B || regFindNoLock[0x61] != 0x8C ||
        regFindNoLock[0x62] != 0x24 || ReadU32(regFindNoLock + 0x63) != kRegMapFreeNumOff ||
        regFindNoLock[0x15B] != 0xE8) {
        if (why) *why = "ResolveFunctions FRigVMRegistry map count offsets (+0xD0/+0xFC) verification failed";
        return false;
    }
    uint8_t* const regFindFactory = RipTarget(regFindNoLock + 0x15B, 1, 5);
    // FindDispatchFactory+0x2C: 48 63 85 C0 00 00 00 (movsxd rax, [rbp+0xC0])
    if (!game.text.Contains(regFindFactory) || regFindFactory + 0x34 > game.text.end ||
        regFindFactory[0x2C] != 0x48 || regFindFactory[0x2D] != 0x63 || regFindFactory[0x2E] != 0x85 ||
        ReadU32(regFindFactory + 0x2F) != kRegFactoriesNumOff) {
        if (why) *why = "ResolveFunctions FRigVMRegistry Factories.Num (+0xC0) verification failed";
        return false;
    }
    // Pin FRigVMRegistry::Functions.NumElements (+0x80) via FRigVMRegistry::Register!
    const auto regRegHits = FindAll(game.text, ParsePattern(kG4RegRegisterPat));
    if (regRegHits.size() != 1 ||
        RipTarget(regRegHits[0] + kG4RegRegFindNoLockOff, 1, 5) != regFindNoLock ||
        ReadU32(regRegHits[0] + kG4RegRegFuncsNumDispOff) != kRegFunctionsNumOff) {
        if (why) *why = "ResolveFunctions FRigVMRegistry::Register Functions.NumElements (+0x80) verification failed";
        return false;
    }

    // Enumerate EVERY E8 call site targeting g4Fn across .text and confirm zero E9 tail jumps / zero .rdata pointers!
    std::vector<uint8_t*> callSites;
    for (uint8_t* p = game.text.begin; p + 5 <= game.text.end;) {
        auto* const hit = static_cast<uint8_t*>(memchr(p, 0xE8, static_cast<size_t>((game.text.end - 4) - p)));
        if (!hit) break;
        if (RipTarget(hit, 1, 5) == g4Fn) {
            callSites.push_back(hit);
        }
        p = hit + 1;
    }
    if (callSites.size() != 4) {
        if (why) *why = "ResolveFunctionsIfRequired direct caller count != 4";
        return false;
    }
    for (uint8_t* p = game.text.begin; p + 5 <= game.text.end;) {
        auto* const hit = static_cast<uint8_t*>(memchr(p, 0xE9, static_cast<size_t>((game.text.end - 4) - p)));
        if (!hit) break;
        if (RipTarget(hit, 1, 5) == g4Fn) {
            if (why) *why = "ResolveFunctions unexpected E9 tail jump to ResolveFunctionsIfRequired";
            return false;
        }
        p = hit + 1;
    }
    // Confirm zero .rdata pointers (e.g. vtable slots) pointing to g4Fn.
    {
        const uintptr_t g4Addr = reinterpret_cast<uintptr_t>(g4Fn);
        for (const uint8_t* p = game.rdata.begin; p + 8 <= game.rdata.end; p += 8) {
            uintptr_t slotVal = 0;
            memcpy(&slotVal, p, sizeof slotVal);
            if (slotVal == g4Addr) {
                if (why) *why = "ResolveFunctions unexpected .rdata pointer to ResolveFunctionsIfRequired";
                return false;
            }
        }
    }

    // ---- 3. Discover & verify CacheMemoryHandles (URigVM::CacheMemoryHandlesIfRequired) ----
    const auto g7Hits = FindAll(game.text, ParsePattern(kG7RegionPat));
    if (g7Hits.size() != 1) {
        if (why) *why = "CacheMemoryHandlesIfRequired ParallelFor site not found uniquely";
        return false;
    }
    uint8_t* const g7Base = g7Hits[0];
    // Confirm r14d == 0 immediately prior to setup block (0x49A8C1D: 45 33 F6 = xor r14d, r14d).
    if (g7Base < game.text.begin + kG7XorR14BackOff ||
        g7Base[-static_cast<ptrdiff_t>(kG7XorR14BackOff)] != 0x45 ||
        g7Base[-static_cast<ptrdiff_t>(kG7XorR14BackOff) + 1] != 0x33 ||
        g7Base[-static_cast<ptrdiff_t>(kG7XorR14BackOff) + 2] != 0xF6) {
        if (why) *why = "CacheMemoryHandles xor r14d,r14d anchor check failed";
        return false;
    }
    uint8_t* const g7Lambda = RipTarget(g7Base + kG7LambdaLeaOff, 3, 7);
    const uint8_t* const g7Str = RipTarget(g7Base + kG7StrLeaOff, 3, 7);
    uint8_t* const g7ParFor = RipTarget(g7Base + kG7ParallelForCallOff, 1, 5);
    static constexpr wchar_t kWantParForStr[] = L"ParallelFor Task";
    if (!MatchesAtExact(game.text, g7Lambda, ParsePattern(kG7LambdaHeadPat))) {
        if (why) *why = "CacheMemoryHandles ParallelFor lambda body check failed";
        return false;
    }
    if (!g7Str || g7Str < game.rdata.begin || g7Str + sizeof(kWantParForStr) > game.rdata.end ||
        memcmp(g7Str, kWantParForStr, sizeof(kWantParForStr)) != 0) {
        if (why) *why = "CacheMemoryHandles L\"ParallelFor Task\" string verification failed";
        return false;
    }
    if (!MatchesAtExact(game.text, g7ParFor, ParsePattern(kG7ParallelForHeadPat)) ||
        g7ParFor + kG7ParForTaskCountCallOff + 5 > game.text.end ||
        g7ParFor[kG7ParForTaskCountCallOff] != 0xE8) {
        if (why) *why = "CacheMemoryHandles ParallelForInternal target verification failed";
        return false;
    }
    uint8_t* const g7TaskCountFn = RipTarget(g7ParFor + kG7ParForTaskCountCallOff, 1, 5);
    bool hasForceSingleCheck = false;
    const Pattern pForceSingle = ParsePattern(kG7ForceSingleCheckPat);
    if (game.text.Contains(g7TaskCountFn)) {
        const size_t maxScan = (std::min)(size_t{0x80}, static_cast<size_t>(game.text.end - g7TaskCountFn));
        for (size_t i = 0; i + pForceSingle.size() <= maxScan; ++i) {
            if (MatchesAt(g7TaskCountFn + i, pForceSingle)) {
                hasForceSingleCheck = true;
                break;
            }
        }
    }
    if (!hasForceSingleCheck) {
        if (why) *why = "CacheMemoryHandles GetNumberOfThreadTasks ForceSingleThread bit check failed";
        return false;
    }
    uint8_t* const g7FlagsPatch = g7Base + kG7FlagsInsnOff;
    if (g7FlagsPatch[2] != kG7OrigByte) {
        if (why) *why = "CacheMemoryHandles flags instruction ModRM byte mismatch";
        return false;
    }
    uint32_t g7RootRva = 0, g7LeafBegin = 0, g7LeafEnd = 0;
    const uint32_t g7PatchRva = rvaOf(g7FlagsPatch);
    if (!LookupPdataChain(game, g7PatchRva, &g7RootRva, &g7LeafBegin, &g7LeafEnd) ||
        g7PatchRva < g7LeafBegin || g7PatchRva + 5 > g7LeafEnd) {
        if (why) *why = "CacheMemoryHandles .pdata unwind containment verification failed";
        return false;
    }

    // Populate output struct.
    out->g3LoopPatch = g3LoopPatch;
    out->g3TMapAdd = g3TMapAdd;
    out->g4ResolveFn = g4Fn;
    out->g4CallSiteCount = callSites.size();
    for (size_t i = 0; i < callSites.size(); ++i) out->g4CallSites[i] = callSites[i];
    out->g4ResizeTo8 = resizeTo1;
    out->g4ResizeGrow8 = resizeGrow1;
    out->g4ResizeShrink8 = resizeShrink1;
    out->g4RegGet = regGet;
    out->g4RegFindFn = regFindFn;
    out->g4RegSingleton = regSingleton;
    out->g7FlagsPatch = g7FlagsPatch;
    out->g7ParallelFor = g7ParFor;

    out->info.g3CacheBonesRva = g3RootRva;
    out->info.g3LoopPatchRva = g3PatchRva;
    out->info.g3TMapAddRva = rvaOf(g3TMapAdd);
    out->info.g4ResolveFnRva = rvaOf(g4Fn);
    out->info.g4CallSiteCount = static_cast<uint32_t>(callSites.size());
    for (size_t i = 0; i < callSites.size(); ++i) out->info.g4CallSiteRvas[i] = rvaOf(callSites[i]);
    out->info.g4ResizeTo8Rva = rvaOf(resizeTo1);
    out->info.g4ResizeGrow8Rva = rvaOf(resizeGrow1);
    out->info.g4ResizeShrink8Rva = rvaOf(resizeShrink1);
    out->info.g4RegGetRva = rvaOf(regGet);
    out->info.g4RegFindFnRva = rvaOf(regFindFn);
    out->info.g4RegSingletonRva = rvaOf(regSingleton);
    out->info.g7CacheHandlesRva = g7RootRva;
    out->info.g7FlagsPatchRva = g7PatchRva;
    out->info.g7ParallelForRva = rvaOf(g7ParFor);
    return true;
}

// ---- Multi-site installer with strict unwind prerequisite & verified rollback ----

struct InstallOps {
    uint8_t* (*allocNear)(size_t bytes) = &AllocNearGame;
    rollback::RollbackOps rb{};
};

void PopulateRelayRegion(uint8_t* region, void* g3Hook, void* g4Hook) noexcept
{
    memset(region, 0xCC, kRelayRegionSize);
    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0x00, 0x00, 0x00, 0x00};

    // +0x00: CacheBones relay
    memcpy(region + kG3RelayOff, jmpAbs, sizeof jmpAbs);
    memcpy(region + kG3RelayOff + sizeof jmpAbs, &g3Hook, sizeof g3Hook);

    // +0x10: ResolveFunctions relay
    memcpy(region + kG4RelayOff, jmpAbs, sizeof jmpAbs);
    memcpy(region + kG4RelayOff + sizeof jmpAbs, &g4Hook, sizeof g4Hook);

    // +0x20: RUNTIME_FUNCTION[2] referencing Version=2 0-prolog leaf UNWIND_INFO at +0x40
    RUNTIME_FUNCTION rfs[2] = {};
    rfs[0].BeginAddress = static_cast<DWORD>(kG3RelayOff);
    rfs[0].EndAddress = static_cast<DWORD>(kG3RelayOff + kRelayLen);
    rfs[0].UnwindData = static_cast<DWORD>(kRelayUnwindOff);
    rfs[1].BeginAddress = static_cast<DWORD>(kG4RelayOff);
    rfs[1].EndAddress = static_cast<DWORD>(kG4RelayOff + kRelayLen);
    rfs[1].UnwindData = static_cast<DWORD>(kRelayUnwindOff);
    memcpy(region + kRelayRfOff, rfs, sizeof rfs);
    memcpy(region + kRelayUnwindOff, kRelayUnwindV2, sizeof kRelayUnwindV2);
}

bool BuildG3InPlacePatch(uint8_t* outPatch, const uint8_t* patchSite, const uint8_t* g3Relay) noexcept
{
    // Call instruction is at patchSite + 0x12 (5 bytes -> next RIP is patchSite + 0x17).
    const int64_t rel = g3Relay - (patchSite + 0x17);
    if (!Rel32Fits(rel)) return false;

    memset(outPatch, 0x90, kG3PatchLen);
    const uint8_t seq[] = {
        0x48, 0x8B, 0xCF,                    // +0x00: mov rcx, rdi             (arg1 = boneMap)
        0x48, 0x8B, 0xD6,                    // +0x03: mov rdx, rsi             (arg2 = boneContainer)
        0x4D, 0x8B, 0xC5,                    // +0x06: mov r8,  r13             (arg3 = refSkeleton)
        0x4C, 0x8D, 0x4D, 0x80,              // +0x09: lea r9,  [rbp-80h]       (arg4 = &OutNodeNames)
        0x44, 0x89, 0x7C, 0x24, 0x20,        // +0x0D: mov [rsp+20h], r15d      (arg5 = numRequiredBones)
        0xE8, 0x00, 0x00, 0x00, 0x00,        // +0x12: call g3Relay             (5B)
        0x4C, 0x8B, 0x55, 0x80,              // +0x17: mov r10, [rbp-80h]       (live for 0x4AA92C5!)
        0x66, 0x44, 0x89, 0x7C, 0x24, 0x40,  // +0x1B: mov [rsp+40h], r15w      (exact loop-end value)
        0xEB, 0x61,                          // +0x21: jmp +0x61 (-> +0x84 = 0x4AA92B2)
    };
    static_assert(sizeof(seq) == 0x23 && (0x23 + 0x61) == kG3PatchLen, "CacheBones in-place jump displacement");
    memcpy(outPatch, seq, sizeof seq);
    const int32_t rel32 = static_cast<int32_t>(rel);
    memcpy(outPatch + 0x13, &rel32, sizeof rel32);
    return true;
}

static_assert(kG3PatchLen <= rollback::PatchSite::kMaxBytes, "CacheBones replacement must fit in one PatchSite");

void PublishRuntimeTargets(const ResolvedSites& s) noexcept
{
    g_g3TMapAdd.store(reinterpret_cast<TMapAddFn>(s.g3TMapAdd), std::memory_order_release);
    g_g4OrigResolve.store(reinterpret_cast<ResolveFn>(s.g4ResolveFn), std::memory_order_release);
    g_g4ResizeTo8.store(reinterpret_cast<ResizeTo8Fn>(s.g4ResizeTo8), std::memory_order_release);
    g_g4ResizeGrow8.store(reinterpret_cast<ResizeGrow8Fn>(s.g4ResizeGrow8), std::memory_order_release);
    g_g4RegGet.store(reinterpret_cast<RegGetFn>(s.g4RegGet), std::memory_order_release);
}

void ClearRuntimeTargets() noexcept
{
    g_g3TMapAdd.store(nullptr, std::memory_order_release);
    g_g4OrigResolve.store(nullptr, std::memory_order_release);
    g_g4ResizeTo8.store(nullptr, std::memory_order_release);
    g_g4ResizeGrow8.store(nullptr, std::memory_order_release);
    g_g4RegGet.store(nullptr, std::memory_order_release);
}

bool InstallSites(const ResolvedSites& sites, const InstallOps& ops, uint8_t** outRelay, const char** why,
                  bool beforeGameCode = true, rollback::RollbackOutcome* outcomeOut = nullptr)
{
    if (outRelay) *outRelay = nullptr;
    if (why) *why = nullptr;
    if (outcomeOut) *outcomeOut = {};
    if (!sites.g3LoopPatch || !sites.g3TMapAdd || !sites.g4ResolveFn || sites.g4CallSiteCount != 4 ||
        !sites.g4ResizeTo8 || !sites.g4ResizeGrow8 || !sites.g4RegGet || !sites.g7FlagsPatch) {
        if (why) *why = "incomplete resolved sites";
        return false;
    }
    for (size_t i = 0; i < 4; ++i) {
        if (!sites.g4CallSites[i]) {
            if (why) *why = "null ResolveFunctions call site";
            return false;
        }
    }

    const auto freeFn = ops.rb.freeCode ? ops.rb.freeCode : &FreeOwnCode;

    // 1. Allocate near RX relay block + check every rel32 displacement BEFORE sealing or modifying any EXE byte.
    uint8_t* const relay = ops.allocNear(kRelayRegionSize);
    if (!relay) {
        if (why) *why = "no near executable memory for ControlRigInitFast relay";
        return false;
    }

    uint8_t g3Patch[kG3PatchLen] = {};
    if (!BuildG3InPlacePatch(g3Patch, sites.g3LoopPatch, relay + kG3RelayOff)) {
        (void)freeFn(relay);
        if (why) *why = "CacheBones relay out of rel32 reach";
        return false;
    }
    int32_t g4Rel32[4] = {};
    for (size_t i = 0; i < 4; ++i) {
        const int64_t rel = (relay + kG4RelayOff) - (sites.g4CallSites[i] + 5);
        if (!Rel32Fits(rel)) {
            (void)freeFn(relay);
            if (why) *why = "ResolveFunctions relay out of rel32 reach";
            return false;
        }
        g4Rel32[i] = static_cast<int32_t>(rel);
    }

    PopulateRelayRegion(relay, reinterpret_cast<void*>(&G3FastBoneMap),
                        reinterpret_cast<void*>(&G4ResolveFunctionsHook));

    if (!rollback::SealExecMemoryOrFree(relay, kRelayRegionSize, "ctrlrig", ops.rb)) {
        if (why) *why = "VirtualProtect/FlushInstructionCache failed on ControlRigInitFast relay";
        return false;
    }

    // 2. Strict prerequisite: register Win64 Version=2 UNWIND_INFO BEFORE any EXE write!
    auto* const rf = reinterpret_cast<PRUNTIME_FUNCTION>(relay + kRelayRfOff);
    if (!rollback::RegisterUnwindOrFree(relay, rf, 2, "ctrlrig", ops.rb)) {
        if (why) *why = "RtlAddFunctionTable failed for ControlRigInitFast relays";
        return false;
    }

    // 3. Snapshot all 6 logical patch sites (including the full 132-byte G3 range as ONE unit) and publish
    //    runtime targets BEFORE committing the unified transaction.
    uint8_t g4DispBytes[4][4] = {};
    for (size_t i = 0; i < 4; ++i) {
        memcpy(g4DispBytes[i], &g4Rel32[i], 4);
    }
    const uint8_t g7NewByte = kG7PatchedByte;
    const rollback::PatchSite patchSites[6] = {
        rollback::PatchSite::MakeCode(sites.g3LoopPatch, g3Patch, sizeof g3Patch),
        rollback::PatchSite::MakeCode(sites.g4CallSites[0] + 1, g4DispBytes[0], 4),
        rollback::PatchSite::MakeCode(sites.g4CallSites[1] + 1, g4DispBytes[1], 4),
        rollback::PatchSite::MakeCode(sites.g4CallSites[2] + 1, g4DispBytes[2], 4),
        rollback::PatchSite::MakeCode(sites.g4CallSites[3] + 1, g4DispBytes[3], 4),
        rollback::PatchSite::MakeCode(sites.g7FlagsPatch + 2, &g7NewByte, 1),
    };

    PublishRuntimeTargets(sites);

    const rollback::UnwindReg unwindReg{rf, true};
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        patchSites, relay, unwindReg, /*liveExposed=*/!beforeGameCode, "ctrlrig", ops.rb);
    if (outcomeOut) *outcomeOut = ro;
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            ClearRuntimeTargets();
        }
        if (why) {
            if (ro.snapshotFailed) *why = "ControlRigInitFast site snapshot failed";
            else if (ro.failedSite == 0) *why = "CacheBones_AnyThread loop patch write failed";
            else if (ro.failedSite <= 4) *why = "ResolveFunctionsIfRequired call-site write failed";
            else *why = "CacheMemoryHandlesIfRequired flags byte write failed";
        }
        return false;
    }

    if (outRelay) *outRelay = relay;
    return true;
}

}  // namespace

// ---- Public API ----

bool ControlRigInitFastDiscover(const GameModule& game, ControlRigInitFastInfo* out, const char** why)
{
    ResolvedSites sites{};
    if (!DiscoverSites(game, &sites, why)) return false;
    if (out) *out = sites.info;
    return true;
}

bool InstallControlRigInitFast(bool beforeGameCode)
{
    if (g_installed.load(std::memory_order_acquire)) return true;
    const LoadStage stage = CurrentLoadStage();
    if (!beforeGameCode || (stage != LoadStage::InDllMain && stage != LoadStage::BeforeWinMain)) {
        Log("[riginit] ControlRigInitFast: only installed before game code starts (stage: %s): not installed",
            LoadStageName(stage));
        return false;
    }

    const GameModule& game = Game();
    ResolvedSites sites{};
    const char* why = nullptr;
    if (!DiscoverSites(game, &sites, &why)) {
        Log("[riginit] ControlRigInitFast not installed: %s", why ? why : "discovery failed");
        return false;
    }

    uint8_t* relay = nullptr;
    const InstallOps ops{};
    if (!InstallSites(sites, ops, &relay, &why, beforeGameCode)) {
        Log("[riginit] ControlRigInitFast not installed: %s", why ? why : "site installation failed");
        return false;
    }

    g_installedRelay = relay;
    g_installedInfo = sites.info;
    g_g7ModRmSite = sites.g7FlagsPatch + 2;
    g_g3Enabled.store(true, std::memory_order_release);
    g_g4Enabled.store(true, std::memory_order_release);
    g_g7Active.store(true, std::memory_order_release);
    g_installed.store(true, std::memory_order_release);

    Log("[riginit] installed: CacheBones exe+0x%X (loop exe+0x%X, TMap::Add exe+0x%X); "
        "ResolveFunctions exe+0x%X (4 callers: exe+0x%X/0x%X/0x%X/0x%X, reg exe+0x%X); "
        "CacheMemoryHandles exe+0x%X (flags byte exe+0x%X 0x74->0x44 -> ParallelFor exe+0x%X); "
        "relay %p (Win64 Version=2 UNWIND_INFO registered)",
        sites.info.g3CacheBonesRva, sites.info.g3LoopPatchRva, sites.info.g3TMapAddRva,
        sites.info.g4ResolveFnRva, sites.info.g4CallSiteRvas[0], sites.info.g4CallSiteRvas[1],
        sites.info.g4CallSiteRvas[2], sites.info.g4CallSiteRvas[3], sites.info.g4RegSingletonRva,
        sites.info.g7CacheHandlesRva, sites.info.g7FlagsPatchRva + 2u, sites.info.g7ParallelForRva,
        static_cast<void*>(relay));
    return true;
}

void SetControlRigInitFast(bool enabled)
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    g_g3Enabled.store(enabled, std::memory_order_release);
    g_g4Enabled.store(enabled, std::memory_order_release);
    if (g_g7ModRmSite) {
        const uint8_t wantByte = enabled ? kG7PatchedByte : kG7OrigByte;
        const uint8_t expectByte = enabled ? kG7OrigByte : kG7PatchedByte;
        if (*g_g7ModRmSite != wantByte) {
            const rollback::RollbackOutcome ro = rollback::CommitSingleSiteAtomic(
                g_g7ModRmSite, &expectByte, &wantByte, 1, /*beforeGameCode=*/false, nullptr, {}, "ctrlrig");
            if (ro.applied) {
                g_g7Active.store(enabled, std::memory_order_release);
            }
        } else {
            g_g7Active.store(enabled, std::memory_order_release);
        }
    }
}

bool ControlRigInitFastInstalled()
{
    return g_installed.load(std::memory_order_acquire);
}

void ControlRigInitFastGetStats(ControlRigInitFastStats* out)
{
    if (!out) return;
    out->g3Calls = g_g3Calls.load(std::memory_order_relaxed);
    out->g3Bones = g_g3Bones.load(std::memory_order_relaxed);
    out->g3Hits = g_g3Hits.load(std::memory_order_relaxed);
    out->g3HeapFallbacks = g_g3HeapFallbacks.load(std::memory_order_relaxed);
    out->g4Calls = g_g4Calls.load(std::memory_order_relaxed);
    out->g4AlreadyResolved = g_g4AlreadyResolved.load(std::memory_order_relaxed);
    out->g4CacheHits = g_g4CacheHits.load(std::memory_order_relaxed);
    out->g4CacheMisses = g_g4CacheMisses.load(std::memory_order_relaxed);
    out->g4Invalidations = g_g4Invalidations.load(std::memory_order_relaxed);
    out->g4CachedEntries = g_g4CachedEntriesCount.load(std::memory_order_relaxed);
    out->installed = g_installed.load(std::memory_order_acquire);
    out->g3Enabled = g_g3Enabled.load(std::memory_order_relaxed);
    out->g4Enabled = g_g4Enabled.load(std::memory_order_relaxed);
    out->g7Active = g_g7Active.load(std::memory_order_relaxed);
}

void LogControlRigInitFastStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    static uint64_t s_last[10] = {};
    static bool s_loggedOnce = false;
    ControlRigInitFastStats st{};
    ControlRigInitFastGetStats(&st);
    const uint64_t now[10] = {
        st.g3Calls, st.g3Bones, st.g3Hits, st.g3HeapFallbacks,
        st.g4Calls, st.g4AlreadyResolved, st.g4CacheHits, st.g4CacheMisses,
        st.g4Invalidations, st.g4CachedEntries,
    };
    if (s_loggedOnce && memcmp(now, s_last, sizeof now) == 0) return;
    if (!s_loggedOnce && st.g3Calls == 0 && st.g4Calls == 0) return;
    memcpy(s_last, now, sizeof now);
    s_loggedOnce = true;
    Log("[riginit] CacheBones: calls=%llu bones=%llu hits=%llu heapFallbacks=%llu (%s) | "
        "ResolveFunctions: calls=%llu already=%llu hits=%llu misses=%llu invalidations=%llu entries=%llu (%s) | "
        "ForceSingleThread: %s",
        static_cast<unsigned long long>(st.g3Calls),
        static_cast<unsigned long long>(st.g3Bones),
        static_cast<unsigned long long>(st.g3Hits),
        static_cast<unsigned long long>(st.g3HeapFallbacks),
        st.g3Enabled ? "on" : "off",
        static_cast<unsigned long long>(st.g4Calls),
        static_cast<unsigned long long>(st.g4AlreadyResolved),
        static_cast<unsigned long long>(st.g4CacheHits),
        static_cast<unsigned long long>(st.g4CacheMisses),
        static_cast<unsigned long long>(st.g4Invalidations),
        static_cast<unsigned long long>(st.g4CachedEntries),
        st.g4Enabled ? "on" : "off",
        st.g7Active ? "active" : "off");
}

// ---- Self-test helpers (never called in production) ----

void* ControlRigInitFastTestRelay() { return g_installedRelay; }

PRUNTIME_FUNCTION ControlRigInitFastTestRuntimeFunctions(size_t* countOut)
{
    if (countOut) *countOut = g_installedRelay ? 2u : 0u;
    return g_installedRelay ? reinterpret_cast<PRUNTIME_FUNCTION>(g_installedRelay + kRelayRfOff) : nullptr;
}

void ControlRigInitFastTestResetCounters()
{
    g_g3Calls.store(0, std::memory_order_relaxed);
    g_g3Bones.store(0, std::memory_order_relaxed);
    g_g3Hits.store(0, std::memory_order_relaxed);
    g_g3HeapFallbacks.store(0, std::memory_order_relaxed);
    g_g4Calls.store(0, std::memory_order_relaxed);
    g_g4AlreadyResolved.store(0, std::memory_order_relaxed);
    g_g4CacheHits.store(0, std::memory_order_relaxed);
    g_g4CacheMisses.store(0, std::memory_order_relaxed);
    g_g4Invalidations.store(0, std::memory_order_relaxed);
}

void ControlRigInitFastTestG3SetEnabled(bool enabled)
{
    g_g3Enabled.store(enabled, std::memory_order_release);
}

namespace {
SRWLOCK g_g3TestLock = SRWLOCK_INIT;
int g_g3TestDepth = 0;
TMapAddFn g_g3TestSaved = nullptr;
}  // namespace

void ControlRigInitFastTestG3Run(uint8_t* boneMap, const uint8_t* boneContainer,
                                 const uint8_t* refSkeleton, const uint8_t* nodeNamesArr,
                                 int32_t numRequiredBones,
                                 void (*fakeTMapAdd)(uint8_t*, const uint64_t*, const uint16_t*),
                                 bool viaInstalledRelay)
{
    AcquireSRWLockExclusive(&g_g3TestLock);
    if (g_g3TestDepth++ == 0) {
        g_g3TestSaved = g_g3TMapAdd.exchange(fakeTMapAdd, std::memory_order_acq_rel);
    } else {
        g_g3TMapAdd.store(fakeTMapAdd, std::memory_order_release);
    }
    ReleaseSRWLockExclusive(&g_g3TestLock);

    if (viaInstalledRelay && g_installedRelay) {
        using G3Fn = void (*)(uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int32_t);
        reinterpret_cast<G3Fn>(g_installedRelay + kG3RelayOff)(
            boneMap, boneContainer, refSkeleton, nodeNamesArr, numRequiredBones);
    } else {
        G3FastBoneMap(boneMap, boneContainer, refSkeleton, nodeNamesArr, numRequiredBones);
    }

    AcquireSRWLockExclusive(&g_g3TestLock);
    if (--g_g3TestDepth == 0) {
        g_g3TMapAdd.store(g_g3TestSaved, std::memory_order_release);
        g_g3TestSaved = nullptr;
    }
    ReleaseSRWLockExclusive(&g_g3TestLock);
}

namespace {
struct G4TestSaved {
    ResolveFn orig = nullptr;
    ResizeTo8Fn resizeTo8 = nullptr;
    ResizeGrow8Fn resizeGrow8 = nullptr;
    RegGetFn regGet = nullptr;
    bool enabled = true;
    bool active = false;
} g_g4TestSaved{};
}  // namespace

void ControlRigInitFastTestG4BeginFake(uint8_t (*fakeOrigResolve)(uint8_t*),
                                       void (*fakeResizeTo8)(void*, int32_t),
                                       void (*fakeResizeGrow8)(void*, int32_t),
                                       uint8_t* (*fakeRegGet)())
{
    if (!g_g4TestSaved.active) {
        g_g4TestSaved.orig = g_g4OrigResolve.load(std::memory_order_acquire);
        g_g4TestSaved.resizeTo8 = g_g4ResizeTo8.load(std::memory_order_acquire);
        g_g4TestSaved.resizeGrow8 = g_g4ResizeGrow8.load(std::memory_order_acquire);
        g_g4TestSaved.regGet = g_g4RegGet.load(std::memory_order_acquire);
        g_g4TestSaved.enabled = g_g4Enabled.load(std::memory_order_acquire);
        g_g4TestSaved.active = true;
    }
    G4ClearCache();
    g_g4OrigResolve.store(fakeOrigResolve, std::memory_order_release);
    g_g4ResizeTo8.store(fakeResizeTo8, std::memory_order_release);
    g_g4ResizeGrow8.store(fakeResizeGrow8, std::memory_order_release);
    g_g4RegGet.store(fakeRegGet, std::memory_order_release);
    g_g4Enabled.store(true, std::memory_order_release);
}

void ControlRigInitFastTestG4SetEnabled(bool enabled)
{
    g_g4Enabled.store(enabled, std::memory_order_release);
}

uint8_t ControlRigInitFastTestG4Invoke(uint8_t* vm, bool viaInstalledRelay)
{
    if (viaInstalledRelay && g_installedRelay) {
        return reinterpret_cast<ResolveFn>(g_installedRelay + kG4RelayOff)(vm);
    }
    return G4ResolveFunctionsHook(vm);
}

void ControlRigInitFastTestG4EndFake()
{
    G4ClearCache();
    if (g_g4TestSaved.active) {
        g_g4OrigResolve.store(g_g4TestSaved.orig, std::memory_order_release);
        g_g4ResizeTo8.store(g_g4TestSaved.resizeTo8, std::memory_order_release);
        g_g4ResizeGrow8.store(g_g4TestSaved.resizeGrow8, std::memory_order_release);
        g_g4RegGet.store(g_g4TestSaved.regGet, std::memory_order_release);
        g_g4Enabled.store(g_g4TestSaved.enabled, std::memory_order_release);
        g_g4TestSaved.active = false;
    }
}

// Exhaustive unwind & rollback hardening test on synthetic RW pages (returns 0 on full pass, bitmask of failing cases otherwise).
uint32_t ControlRigInitFastTestHardening()
{
    // Save and restore live global runtime targets so production state installed on the mapped PE is untouched.
    const TMapAddFn savedTMap = g_g3TMapAdd.load(std::memory_order_acquire);
    const ResolveFn savedOrig = g_g4OrigResolve.load(std::memory_order_acquire);
    const ResizeTo8Fn savedTo8 = g_g4ResizeTo8.load(std::memory_order_acquire);
    const ResizeGrow8Fn savedGrow8 = g_g4ResizeGrow8.load(std::memory_order_acquire);
    const RegGetFn savedRegGet = g_g4RegGet.load(std::memory_order_acquire);

    auto* const page = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!page) return 0x80000000u;

    struct MockHarness {
        uint8_t* relaySlot = nullptr;
        uint8_t* g3Site = nullptr;
        uint8_t* g4Sites[4] = {};
        uint8_t* g7ModRm = nullptr;
        bool failAlloc = false;
        bool failProtect = false;
        bool failFlush = false;
        bool forceFarRelay = false;
        bool failAddFn = false;
        bool failDelFn = false;
        int failWriteAtSite = -1;       // 0=CacheBones, 1..4=ResolveFunctions[0..3], 5=CacheMemoryHandles
        bool partialOnFailWrite = false;
        int failRestoreAtSite = -1;     // 0..5
        int addCalls = 0;
        int delCalls = 0;
        int freeCalls = 0;
        int writeCalls = 0;
        int tornCalls = 0;
        const void* lastTornAddr = nullptr;
        size_t lastTornLen = 0;
        int siteWriteCounts[6] = {};
    };
    static MockHarness* s_h = nullptr;

    InstallOps ops{};
    ops.allocNear = [](size_t n) -> uint8_t* {
        if (s_h->failAlloc || n > kRelayRegionSize) return nullptr;
        if (s_h->forceFarRelay) {
            // Return an address guaranteed > 2 GiB away (never dereferenced because rel32 check fails first!).
            return reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(s_h->g3Site) + 0x100000000ull);
        }
        return s_h->relaySlot;
    };
    ops.rb.freeCode = [](void* p) -> BOOL {
        if (p == s_h->relaySlot || s_h->forceFarRelay) ++s_h->freeCalls;
        return TRUE;
    };
    ops.rb.protectMem = [](void*, size_t, DWORD, DWORD* old) -> BOOL {
        if (old) *old = PAGE_READWRITE;
        return s_h->failProtect ? FALSE : TRUE;
    };
    ops.rb.flushCache = [](HANDLE, const void*, size_t) -> BOOL {
        return s_h->failFlush ? FALSE : TRUE;
    };
    ops.rb.addFnTable = [](PRUNTIME_FUNCTION, DWORD, DWORD64) -> BOOLEAN {
        ++s_h->addCalls;
        return s_h->failAddFn ? FALSE : TRUE;
    };
    ops.rb.deleteFnTable = [](PRUNTIME_FUNCTION) -> BOOLEAN {
        ++s_h->delCalls;
        return s_h->failDelFn ? FALSE : TRUE;
    };
    ops.rb.onTornInstruction = [](const char*, const void* addr, size_t len, void*) {
        ++s_h->tornCalls;
        s_h->lastTornAddr = addr;
        s_h->lastTornLen = len;
    };
    ops.rb.writeCode = [](void* at, std::span<const uint8_t> bytes) -> bool {
        ++s_h->writeCalls;
        const auto* const p = static_cast<const uint8_t*>(at);
        int idx = -1;
        if (p == s_h->g3Site) idx = 0;
        else if (p == s_h->g7ModRm) idx = 5;
        else {
            for (int i = 0; i < 4; ++i)
                if (p == s_h->g4Sites[i] + 1) idx = 1 + i;
        }
        if (idx >= 0) {
            const int count = ++s_h->siteWriteCounts[idx];
            if (count == 1 && idx == s_h->failWriteAtSite) {
                if (s_h->partialOnFailWrite && !bytes.empty()) {
                    static_cast<uint8_t*>(at)[0] = bytes[0];  // simulate partial write!
                }
                return false;
            }
            if (count >= 2 && idx == s_h->failRestoreAtSite) {
                return false;  // refuse restore -> leaves site modified (memcmp mismatch)!
            }
        }
        memcpy(at, bytes.data(), bytes.size());
        return true;
    };

    uint8_t stockG3[kG3PatchLen] = {};
    for (size_t i = 0; i < kG3PatchLen; ++i) stockG3[i] = static_cast<uint8_t>(0x30u + (i & 0x3Fu));
    const uint8_t stockG4[4][5] = {
        {0xE8, 0x11, 0x22, 0x33, 0x01},
        {0xE8, 0x44, 0x55, 0x66, 0x02},
        {0xE8, 0x77, 0x88, 0x99, 0x03},
        {0xE8, 0xAA, 0xBB, 0xCC, 0x04},
    };
    const uint8_t stockG7[5] = {0x44, 0x89, kG7OrigByte, 0x24, 0x28};

    auto initSites = [&](MockHarness& h, ResolvedSites& s) {
        memset(page, 0xCC, 4096);
        h = MockHarness{};
        h.g3Site = page + 0x100;
        for (int i = 0; i < 4; ++i) h.g4Sites[i] = page + 0x200 + i * 0x20;
        uint8_t* const g7Insn = page + 0x300;
        h.g7ModRm = g7Insn + 2;
        h.relaySlot = page + 0x800;

        memcpy(h.g3Site, stockG3, sizeof stockG3);
        for (int i = 0; i < 4; ++i) memcpy(h.g4Sites[i], stockG4[i], 5);
        memcpy(g7Insn, stockG7, 5);

        s = ResolvedSites{};
        s.g3LoopPatch = h.g3Site;
        s.g3TMapAdd = page + 0x040;
        s.g4ResolveFn = page + 0x050;
        s.g4CallSiteCount = 4;
        for (int i = 0; i < 4; ++i) s.g4CallSites[i] = h.g4Sites[i];
        s.g4ResizeTo8 = page + 0x060;
        s.g4ResizeGrow8 = page + 0x070;
        s.g4RegGet = page + 0x080;
        s.g7FlagsPatch = g7Insn;
        s_h = &h;
        ClearRuntimeTargets();
    };

    auto allStock = [&](const MockHarness& h) -> bool {
        if (memcmp(h.g3Site, stockG3, sizeof stockG3) != 0) return false;
        for (int i = 0; i < 4; ++i)
            if (memcmp(h.g4Sites[i], stockG4[i], 5) != 0) return false;
        return *h.g7ModRm == kG7OrigByte;
    };

    auto targetsCleared = []() -> bool {
        return g_g3TMapAdd.load() == nullptr && g_g4OrigResolve.load() == nullptr &&
               g_g4ResizeTo8.load() == nullptr && g_g4ResizeGrow8.load() == nullptr &&
               g_g4RegGet.load() == nullptr;
    };

    uint32_t failMask = 0;

    // Bit 0: VirtualProtect(RX) or FlushInstructionCache fails -> 0 EXE writes, 0 addFnTable, relay freed.
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failProtect = true;
        uint8_t* outR = reinterpret_cast<uint8_t*>(1);
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        if (ok || outR != nullptr || h.addCalls != 0 || h.writeCalls != 0 || h.freeCalls != 1 || !allStock(h))
            failMask |= (1u << 0);
    }
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failFlush = true;
        uint8_t* outR = reinterpret_cast<uint8_t*>(1);
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        if (ok || outR != nullptr || h.addCalls != 0 || h.writeCalls != 0 || h.freeCalls != 1 || !allStock(h))
            failMask |= (1u << 0);
    }

    // Bit 1: rel32 out of range -> 0 EXE writes, 0 addFnTable, relay freed.
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.forceFarRelay = true;
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        if (ok || outR != nullptr || h.addCalls != 0 || h.writeCalls != 0 || h.freeCalls != 1 || !allStock(h))
            failMask |= (1u << 1);
    }

    // Bit 2: RtlAddFunctionTable fails -> STRICT prerequisite: 0 EXE writes, 0 delFnTable, relay freed!
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failAddFn = true;
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        if (ok || outR != nullptr || h.addCalls != 1 || h.delCalls != 0 || h.writeCalls != 0 ||
            h.freeCalls != 1 || !allStock(h) || !targetsCleared())
            failMask |= (1u << 2);
    }

    // Bits 3..8: Failure at each site 0..5 WITH simulated partial write -> every site restored & verified via memcmp,
    // unwind table deleted, relay freed, runtime targets cleared!
    for (int failSite = 0; failSite <= 5; ++failSite) {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failWriteAtSite = failSite;
        h.partialOnFailWrite = true;
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        if (ok || outR != nullptr || h.addCalls != 1 || h.delCalls != 1 || h.freeCalls != 1 ||
            !allStock(h) || !targetsCleared()) {
            failMask |= (1u << (3 + failSite));
        }
    }

    // Bit 9: Site 5 fails, and restore of Site 2 FAILS (memcmp mismatch) ->
    // MUST NOT call RtlDeleteFunctionTable, MUST NOT free relay, MUST keep original targets alive!
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failWriteAtSite = 5;
        h.failRestoreAtSite = 2;
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        if (ok || outR != nullptr || h.addCalls != 1 || h.delCalls != 0 || h.freeCalls != 0 ||
            g_g4OrigResolve.load() == nullptr || g_g3TMapAdd.load() == nullptr) {
            failMask |= (1u << 9);
        }
    }

    // Bit 10: Site 5 fails, all sites restore cleanly, BUT RtlDeleteFunctionTable fails ->
    // MUST NOT free relay or clear original pointers (unwind table still references it)!
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failWriteAtSite = 5;
        h.failDelFn = true;
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        if (ok || outR != nullptr || h.addCalls != 1 || h.delCalls != 1 || h.freeCalls != 0 ||
            !allStock(h) || g_g4OrigResolve.load() == nullptr || g_g3TMapAdd.load() == nullptr) {
            failMask |= (1u << 10);
        }
    }

    // Bit 11: Full clean synthetic install succeeds and produces exact expected bytes at all 6 sites!
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        const bool ok = InstallSites(s, ops, &outR, &w);
        const bool g3Ok = h.g3Site[0] == 0x48 && h.g3Site[1] == 0x8B && h.g3Site[2] == 0xCF &&
                          h.g3Site[0x12] == 0xE8 && h.g3Site[0x21] == 0xEB && h.g3Site[0x22] == 0x61 &&
                          RipTarget(h.g3Site + 0x12, 1, 5) == h.relaySlot + kG3RelayOff;
        bool g4Ok = true;
        for (int i = 0; i < 4; ++i) {
            g4Ok &= (RipTarget(h.g4Sites[i], 1, 5) == h.relaySlot + kG4RelayOff);
        }
        const bool g7Ok = (*h.g7ModRm == kG7PatchedByte);
        if (!ok || outR != h.relaySlot || h.addCalls != 1 || h.delCalls != 0 || h.freeCalls != 0 ||
            h.tornCalls != 0 || !g3Ok || !g4Ok || !g7Ok) {
            failMask |= (1u << 11);
        }
    }

    // Bit 12: Failed forward partial write on the 132-byte G3 range + failed reverse write on THAT SAME 132-byte
    //         G3 range -> invokes injected onTornInstruction (tornCalls == 1, full 132-byte range), sets
    //         tornInstruction, and retains relay, unwind table, and original runtime targets!
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failWriteAtSite = 0;
        h.partialOnFailWrite = true;
        h.failRestoreAtSite = 0;
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        rollback::RollbackOutcome ro{};
        const bool ok = InstallSites(s, ops, &outR, &w, true, &ro);
        if (ok || outR != nullptr || !ro.tornInstruction || ro.tornSites != 1 || ro.failedSite != 0 ||
            ro.allRestored || ro.canClearOriginals || h.tornCalls != 1 || h.lastTornAddr != h.g3Site ||
            h.lastTornLen != kG3PatchLen || h.addCalls != 1 || h.delCalls != 0 || h.freeCalls != 0 ||
            g_g3TMapAdd.load() == nullptr || g_g4OrigResolve.load() == nullptr) {
            failMask |= (1u << 12);
        }
    }

    // Bit 13: Failed forward partial write on a G4 displacement + failed reverse write on THAT SAME G4 site ->
    //         invokes injected onTornInstruction (tornCalls == 1, 4-byte displacement), restores prior sites,
    //         and retains relay, unwind table, and original runtime targets!
    {
        MockHarness h{};
        ResolvedSites s{};
        initSites(h, s);
        h.failWriteAtSite = 2;  // G4 call site index 1
        h.partialOnFailWrite = true;
        h.failRestoreAtSite = 2;
        uint8_t* outR = nullptr;
        const char* w = nullptr;
        rollback::RollbackOutcome ro{};
        const bool ok = InstallSites(s, ops, &outR, &w, true, &ro);
        const bool priorRestored = (memcmp(h.g3Site, stockG3, sizeof stockG3) == 0) &&
                                   (memcmp(h.g4Sites[0], stockG4[0], 5) == 0);
        if (ok || outR != nullptr || !ro.tornInstruction || ro.tornSites != 1 || ro.failedSite != 2 ||
            ro.allRestored || ro.canClearOriginals || h.tornCalls != 1 || h.lastTornAddr != h.g4Sites[1] + 1 ||
            h.lastTornLen != 4 || !priorRestored || h.addCalls != 1 || h.delCalls != 0 || h.freeCalls != 0 ||
            g_g3TMapAdd.load() == nullptr || g_g4OrigResolve.load() == nullptr) {
            failMask |= (1u << 13);
        }
    }

    VirtualFree(page, 0, MEM_RELEASE);

    // Restore live runtime targets.
    g_g3TMapAdd.store(savedTMap, std::memory_order_release);
    g_g4OrigResolve.store(savedOrig, std::memory_order_release);
    g_g4ResizeTo8.store(savedTo8, std::memory_order_release);
    g_g4ResizeGrow8.store(savedGrow8, std::memory_order_release);
    g_g4RegGet.store(savedRegGet, std::memory_order_release);
    return failMask;
}

}  // namespace opf
