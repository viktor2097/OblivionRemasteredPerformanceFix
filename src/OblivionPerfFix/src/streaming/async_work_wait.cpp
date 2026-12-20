// AsyncWorkNoBusyWait:
// Prevents two heavy background UE 5.3 tasks from being hijacked inside another task's BusyWaitUntil loop
// (exact priority-inversion sibling of NavmeshBuildNoBusyWait + BusyWaitFlagCheck):
//
//  1. SkeletalMergeNoBusyWait (exe+0x36DB6CE in FSkeletalMeshMerge::DoMerge):
//     Stock UE 5.3 dispatches async skeletal mesh merges (25-43 ms CPU bursts during NPC appearance merges)
//     fire-and-forget via AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask, TUniqueFunction<void()>)
//     (exe+0x140DBA770 with ecx=0x8FF), which schedules a LowLevelTasks task WITH AllowBusyWaiting enabled.
//     When Altar's TG_PrePhysics NPC steering worker calls LowLevelTasks::BusyWaitUntil, it can steal this
//     35-43 ms mesh merge, freezing GameThread inside ReleaseTickGroup for the entire duration.
//     Fix: retarget the fire-and-forget call site at exe+0x36DB6CE to dispatch the exact same moved
//     TUniqueFunction<void()> onto GThreadPool via a self-owning IQueuedWork returning
//     EQueuedWorkFlags::DoNotRunInsideBusyWait (1). GThreadPool::AddQueuedWork (exe+0x390AF20) runs it on
//     the exact same LowLevelTasks background worker pool with AllowBusyWaiting = false. Fail-closed to
//     stock AsyncTask if GThreadPool is null or allocation fails.
//
//  2. GrassBuildNoBusyWait (exe+0x276A673 in ALandscapeProxy::UpdateGrass):
//     Stock UE 5.3 launches FAsyncTask<FAsyncGrassBuilder> (22-39 ms foliage cluster-tree builds) onto
//     GThreadPool with Flags = 0 (EQueuedWorkFlags::None), allowing busy-waiting workers to hijack them.
//     Fix: 1-byte patch of the Flags immediate in `mov word ptr [rbx+28h], 0x0003` -> `0x0103`
//     (Priority Normal = 3, Flags = DoNotRunInsideBusyWait = 1), after verifying the FAsyncGrassTask
//     vtable's GetQueuedWorkFlags() reads byte [rcx+0x29] (exact twin of NavmeshBuildNoBusyWait).
//
//  3. PsoTaskNoBusyWait (exe+0xDCFA2D in FTaskGraphCompatibilityImplementation::QueueTask):
//     Stock UE 5.3's QueueTask hardcodes ETaskFlags::DefaultFlags (bit 62 = AllowBusyWaiting) on EVERY
//     TGraphTask — including 20-25 ms background Ray-Tracing PSO compiles (TGraphTask<FCompileRayTracingPipelineStateTask>,
//     vtable exe+0x72844B0) and background Graphics/Compute PSO compiles (TGraphTask<FCompilePipelineStateTask>,
//     vtable exe+0x7284498). When Altar's TG_PrePhysics steering worker calls LowLevelTasks::BusyWaitUntil,
//     it hijacks a 20-25 ms nvrtum64.dll RT PSO compile, stalling GameThread inside RunTickGroup(TG_PrePhysics).
//     Fix: retarget the single 5-byte call to FScheduler::Launch inside QueueTask (exe+0xDCFA2D, where
//     rdx = &FBaseGraphTask->LowLevelTask, [rdx-8] = FBaseGraphTask vtable, and [rdx+0x38] = PackedData
//     prior to publication into any queue) to clear bit 62 (AllowBusyWaiting) ONLY when the task vtable is
//     FCompileRayTracingPipelineStateTask or FCompilePipelineStateTask AND ETaskPriority >= 2 (BackgroundHigh /
//     BackgroundNormal / BackgroundLow). Foreground on-demand PSOs (High=0, Normal=1) keep AllowBusyWaiting
//     untouched so urgent draw-time waits can never stall even if all normal workers are busy-waiting.
//
//  4. DxrAltarPutBack (Exact-Depth Wait-Scoped Put-Back for Compile Tasks inside Altar FTaskHandle::BusyWait):
//     DXR shader-collection compiles (TGraphTask vtable exe+0x725E170, launched at priority 0 / 0x6FF) cannot
//     globally clear AllowBusyWaiting because reserve workers run FScheduler::BusyWaitInternal (exe+0xDBB620)
//     and waiting RT-pipeline tasks rely on them (clearing bit 62 globally risks cold-cache deadlock).
//     Fix (3 parts, provably deadlock-free):
//       (a) Tag at launch (exe+0xDCFA2D): for vtables 0x725E170, 0x72844B0, and 0x7284498, replace the 53-bit
//           debug-name pointer in FPackedData bits 6..58 (value = ptr << 6) with our unique valid UTF-16LE
//           L"TaskGraphTask" copy. Priority and bit 62 of 0x725E170 stay 100% untouched.
//       (b) Scope at Altar FTaskHandle::BusyWait (exe+0xE5969E -> call FScheduler::BusyWaitInternal 0xDBB620):
//           record targetDepth = [SchedulerTLS + 0x3C] + 1 in thread_local g_tlsAltarWaitDepth around the call.
//       (c) Dequeue loop-head filter at all 4 BusyWait TryExecuteTaskFrom sites (0xDB2620, 0xDB2B30, 0xDB2F80,
//           0xDB3970, disjoint from busywait_check.cpp at 0xDB2684/B94/FE0/9D4): 7-byte call to a shared
//           near-game stub. Fast path (~7 insns, untagged tasks) touches only rax/rcx; slow path (tagged tasks)
//           clears bit 62 in the returned rax copy ONLY when g_tlsAltarWaitDepth != 0 &&
//           [SchedulerTLS + 0x3C] == g_tlsAltarWaitDepth (leaving memory and rcx priority bits intact).
//           Reserve workers, worker main loops, non-Altar busy waits, and any nested busy-wait inside a task
//           executed during an Altar wait (depth > targetDepth) run compile tasks identically to stock.
//
// Zero INI knobs, 100% identical outputs, zero visual/gameplay compromise, universal across hardware.
#include "common.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <intrin.h>
#include <new>

namespace opf {
namespace {

// ---- UE 5.3 ABI structures (verified directly against build 19115871 disassembly) ----

// Raw layout of UE 5.3 TUniqueFunction<void()> (exe+0xDBA798..0xDBA7D1, exe+0xDC0E7F..0xDC0EC4):
//   +0x00: Callable (void(*)(void* objPtr))
//   +0x08: padding / unused
//   +0x10: HeapStorage (IFunction_OwnedObject*, nullptr when inline)
//   +0x18: padding / unused
//   +0x20..0x3F: InlineStorage (32 bytes; starts with IFunction_OwnedObject vptr when HeapStorage == nullptr)
struct alignas(16) RawUniqueFunction {
    void (*callable)(void*) = nullptr;
    uint64_t pad0 = 0;
    uint8_t* heapStorage = nullptr;
    uint64_t pad1 = 0;
    uint8_t inlineStorage[32] = {};
};
static_assert(offsetof(RawUniqueFunction, callable) == 0x00, "callable off");
static_assert(offsetof(RawUniqueFunction, heapStorage) == 0x10, "heapStorage off");
static_assert(offsetof(RawUniqueFunction, inlineStorage) == 0x20, "inlineStorage off");
static_assert(sizeof(RawUniqueFunction) == 0x40, "RawUniqueFunction size");

// UE 5.3 IFunction_OwnedObject vtable (verified at exe+0x77A8920 & exe+0xDC0E9A..0xDC0EC1):
//   slot 1 (+0x08): void* GetAddress()
//   slot 2 (+0x10): void DestroyAndFree()
inline void* GetStorageObjectPtr(uint8_t* storage)
{
    using GetAddrFn = void* (*)(void*);
    auto* const vt = *reinterpret_cast<GetAddrFn* const*>(storage);
    return vt[1](storage);
}

inline void DestroyStorage(uint8_t* storage)
{
    using DestroyFn = void (*)(void*);
    auto* const vt = *reinterpret_cast<DestroyFn* const*>(storage);
    vt[2](storage);
}

// UE 5.3 IQueuedWork ABI (verified from exe+0x6E07C20, exe+0x72AAAC8, exe+0x390B0BD..0x390B166, exe+0xE53F7F..0xE53FA2):
//   vtable[0] (+0x00): void DoThreadedWork()
//   vtable[1] (+0x08): void Abandon()
//   vtable[2] (+0x10): uint8_t GetQueuedWorkFlags() const
//   vtable[3] (+0x18): int64_t GetRequiredMemory() const
//   vtable[4] (+0x20): const wchar_t* GetDebugName() const
//   vtable[5] (+0x28): virtual ~IQueuedWork()
//   +0x08: TRefCountPtr<IInternalData> InternalData (refcount at +0x08; deleting dtor at vtable[0](ptr, 1))
class UeQueuedWorkBase {
public:
    virtual void DoThreadedWork() = 0;
    virtual void Abandon() = 0;
    virtual uint8_t GetQueuedWorkFlags() const = 0;
    virtual int64_t GetRequiredMemory() const = 0;
    virtual const wchar_t* GetDebugName() const = 0;
    virtual ~UeQueuedWorkBase()
    {
        if (internalData) {
            uint8_t* const d = internalData;
            internalData = nullptr;
            if (InterlockedDecrement(reinterpret_cast<volatile long*>(d + 8)) == 0) {
                using DtorFn = void (*)(void*, uint32_t);
                auto* const vt = *reinterpret_cast<DtorFn* const*>(d);
                vt[0](d, 1);
            }
        }
    }

    uint8_t* internalData = nullptr;
};
static_assert(offsetof(UeQueuedWorkBase, internalData) == 0x08, "IQueuedWork InternalData offset must be +0x08");

std::atomic<uint64_t> s_skelDispatched{0};
std::atomic<uint64_t> s_skelExecuted{0};
std::atomic<uint64_t> s_skelAbandoned{0};
std::atomic<uint64_t> s_skelFallback{0};

class QueuedFuncWork final : public UeQueuedWorkBase {
public:
    explicit QueuedFuncWork(RawUniqueFunction* src)
    {
        // Exact move semantics of exe+0x140DBA798..0x140DBA7D1.
        func.callable = src->callable;
        func.heapStorage = src->heapStorage;
        src->heapStorage = nullptr;
        memcpy(func.inlineStorage, src->inlineStorage, sizeof(func.inlineStorage));
        if (func.callable) {
            src->callable = nullptr;
        }
    }

    void DoThreadedWork() override
    {
        if (func.callable) {
            uint8_t* const storage = func.heapStorage ? func.heapStorage : func.inlineStorage;
            void* const obj = GetStorageObjectPtr(storage);
            auto const fn = func.callable;
            fn(obj);
            DestroyFunc();
        }
        s_skelExecuted.fetch_add(1, std::memory_order_relaxed);
        delete this;
    }

    void Abandon() override
    {
        DestroyFunc();
        s_skelAbandoned.fetch_add(1, std::memory_order_relaxed);
        delete this;
    }

    uint8_t GetQueuedWorkFlags() const override { return 1; }  // EQueuedWorkFlags::DoNotRunInsideBusyWait
    int64_t GetRequiredMemory() const override { return -1; }
    const wchar_t* GetDebugName() const override { return nullptr; }

private:
    void DestroyFunc()
    {
        if (func.callable) {
            uint8_t* const storage = func.heapStorage ? func.heapStorage : func.inlineStorage;
            func.callable = nullptr;
            func.heapStorage = nullptr;
            DestroyStorage(storage);
        }
    }

    RawUniqueFunction func;
};

using AsyncTaskFn = void (*)(uint32_t threadEnum, RawUniqueFunction* func);
using AddQueuedWorkFn = void (*)(void* pool, UeQueuedWorkBase* work, uint8_t priority);
using SchedulerLaunchFn = void (*)(void* scheduler, void* lowLevelTask, uint32_t queuePref, uint8_t wake);
using BusyWaitInternalFn = void (*)(void* scheduler, void* conditional, uint8_t permitBackgroundWork);

constexpr uint8_t kQueuedPriorityNormal = 3;
constexpr uint8_t kDoNotRunInsideBusyWait = 1;
constexpr uint64_t kAllowBusyWaitingBit = 1ULL << 62;
constexpr uint32_t kMinBackgroundTaskPri = 2u;  // ETaskPriority::BackgroundHigh(2)/BackgroundNormal(3)/BackgroundLow(4)

// FPackedData layout (verified at exe+0xDCF9A1..0xDCFA07 and exe+0xDB06C9..0xDB070C):
//   bits  0..5  (mask 0x000000000000003F): state flags (bit 0 ready/expedite, bit 1 launched, bit 2 canceled)
//   bits  6..58 (mask 0x07FFFFFFFFFFFFC0): (DebugNamePtr & 0x001FFFFFFFFFFFFF) << 6
//   bits 59..61 (mask 0x3800000000000000): ETaskPriority (0..4)
//   bit  62     (mask 0x4000000000000000): AllowBusyWaiting
//   bit  63     (mask 0x8000000000000000): AllowCancellation
constexpr uint64_t kPackedDebugNameValueMask = 0x001FFFFFFFFFFFFFULL;
constexpr uint64_t kPackedDebugNameFieldMask = kPackedDebugNameValueMask << 6;  // 0x07FFFFFFFFFFFFC0ULL

// Unique mutable static copy in .data so /GF string pooling and /OPT:ICF can never alias it with any other
// L"TaskGraphTask" literal, while still providing a valid NUL-terminated UTF-16LE string if anything reads DebugName.
alignas(64) wchar_t g_taggedCompileName[] = L"TaskGraphTask";

bool EncodeCompileTagField(uint64_t* out)
{
    const uintptr_t addr = reinterpret_cast<uintptr_t>(g_taggedCompileName);
    if (addr == 0 || (addr & ~kPackedDebugNameValueMask) != 0) return false;
    const uint64_t encoded = static_cast<uint64_t>(addr) << 6;
    if ((encoded >> 6) != addr || (encoded & ~kPackedDebugNameFieldMask) != 0) return false;
    if (out) *out = encoded;
    return true;
}

// ---- Byte patterns (build 19115871, each verified unique in .text) ----

// 1. FSkeletalMeshMerge::DoMerge async dispatch (exe+0x36DB689, call AsyncTask at +0x45 = exe+0x36DB6CE)
constexpr char kSkelMergeDispatchPat[] =
    "48 8D 0D ?? ?? ?? ?? 48 8B 45 30 48 8D 55 A0 48 89 43 50 48 85 DB "
    "8B 45 38 4C 89 65 30 89 43 58 8B 45 3C 89 43 5C 48 8D 05 ?? ?? ?? ?? "
    "4C 89 65 38 48 89 07 48 8B 45 A0 48 0F 45 C1 B9 FF 08 00 00 48 89 45 A0 E8 ?? ?? ?? ?? "
    "EB 09 48 8D 4D E0 E8 ?? ?? ?? ??";
constexpr size_t kSkelMergeCallOff = 0x45;

// 2. ALandscapeProxy::UpdateGrass FAsyncGrassTask ctor + StartBackgroundTask (exe+0x276A5F0)
//    +0x11: lea rax, [FAsyncGrassTask vtable] (exe+0x276A601)
//    +0x24: ctor Flags byte in `mov word ptr [rbx+28h], 0x0003` (exe+0x276A614)
//    +0x60: mov rax, [GThreadPool] (exe+0x276A650)
//    +0x83: StartBackgroundTask Flags byte in `mov word ptr [rbx+28h], 0x0003` (exe+0x276A673)
constexpr char kGrassTaskStartPat[] =
    "48 8D 05 ?? ?? ?? ?? 48 89 03 48 8B D7 44 89 6B 10 48 8D 05 ?? ?? ?? ?? "
    "48 89 03 4C 89 6B 20 66 C7 43 28 03 ?? 48 C7 43 30 FF FF FF FF 4C 89 6B 38 "
    "48 89 73 48 0F 10 45 00 0F 11 43 50 0F 10 4D 10 0F 11 4B 60 F2 0F 10 45 20 F2 0F 11 43 70 "
    "48 C7 01 00 00 00 00 E8 ?? ?? ?? ?? EB 03 49 8B DD "
    "48 8B 05 ?? ?? ?? ?? 48 C7 43 30 FF FF FF FF 4C 89 6B 38 0F AE F8 F0 FF 43 10 "
    "48 89 43 20 66 C7 43 28 03 ?? 48 85 C0 74 ?? 48 83 7B 18 00 75 ?? B1 01 E8 ?? ?? ?? ?? "
    "48 89 43 18 48 8B 4B 18 48 8B 01 FF 50 18 48 8B 4B 20 41 B0 03 48 8B D3 48 8B 01 FF 50 10";
constexpr size_t kGrassVtableLeaOff = 0x11;
constexpr size_t kGrassCtorFlagsOff = 0x24;
constexpr size_t kGrassPoolMovOff = 0x60;
constexpr size_t kGrassStartFlagsOff = 0x83;
// IQueuedWork::GetQueuedWorkFlags (vtable +0x10) of FAsyncTaskBase: movzx eax, byte [rcx+29h]; ret
constexpr char kFlagsGetterPat[] = "0F B6 41 29 C3";

// 3. PsoTaskNoBusyWait patterns (build 19115871, each verified unique):
//    FTaskGraphCompatibilityImplementation::QueueTask (exe+0xDCF8C0), Tail at exe+0xDCF9CA:
//      mov rax, 0xFF00000000000000 ; or rcx, rax ; ... ; shl rcx, 6 ; mov [r14+40h], rcx ;
//      ... lock cmpxchg [r14+40h] (bIsLaunched) ... ; lea rdx, [r14+8] ; ... ; call FScheduler::Launch (+0x63 = exe+0xDCFA2D)
constexpr char kQueueTaskLaunchPat[] =
    "48 B8 00 00 00 00 00 00 00 FF 48 0B C8 "
    "65 48 8B 04 25 58 00 00 00 48 C1 E1 06 49 89 4E 40 "
    "48 8B 14 D0 41 83 3C 10 00 45 0F 45 CA 41 0F 0D 4E 40 "
    "49 8B 46 40 66 90 48 8B C8 48 83 C9 02 F0 49 0F B1 4E 40 75 F1 "
    "0F BE C8 D1 E9 F6 D1 41 84 CA 74 ?? "
    "45 0F B6 C1 49 8D 56 08 45 33 C2 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ??";
constexpr size_t kQueueTaskLaunchCallOff = 0x63;

//    TGraphTask<FCompileRayTracingPipelineStateTask> constructor (exe+0x2633C24): vtable LEA at +0x38 (exe+0x72844B0)
constexpr char kRtPsoCtorPat[] =
    "48 8D 05 ?? ?? ?? ?? 48 89 0E 48 89 01 "
    "48 8D 05 ?? ?? ?? ?? 48 89 41 30 "
    "48 B8 20 00 00 00 00 00 00 E8 48 89 41 40 "
    "41 8D 45 01 4C 89 51 38 C7 41 48 FF 00 00 00 89 41 4C "
    "48 8D 05 ?? ?? ?? ?? 48 89 01 "
    "8B 84 24 90 00 00 00 89 46 10 "
    "C6 81 20 01 00 00 00 48 89 99 28 01 00 00";
constexpr size_t kPsoCtorVtableLeaOff = 0x38;
//    ExecuteTask (vtbl[1] + 0x1E = exe+0x263674E) verifier for FCompileRayTracingPipelineStateTask:
constexpr char kRtPsoExecPat[] =
    "4C 8D 81 28 01 00 00 48 8B D9 8B D5 48 83 C1 50 45 0F B6 F1 E8 ?? ?? ?? ?? "
    "48 8B 8B 10 01 00 00 48 85 C9 74 05 E8 ?? ?? ?? ?? 48 8B 8B 00 01 00 00";
constexpr size_t kRtPsoExecOff = 0x1E;

//    TGraphTask<FCompilePipelineStateTask> constructor (exe+0x26339C4): vtable LEA at +0x38 (exe+0x7284498),
//    disambiguated uniquely by ExecuteTask (vtbl[1] + 0x19 = exe+0x2636619) decrementing background PSO count + sfence.
constexpr char kGfxPsoCtorPat[] =
    "48 8D 05 ?? ?? ?? ?? 48 89 0E 48 89 01 "
    "48 8D 05 ?? ?? ?? ?? 48 89 41 30 "
    "48 B8 20 00 00 00 00 00 00 E8 48 89 41 40 "
    "41 8D 45 01 4C 89 51 38 C7 41 48 FF 00 00 00 89 41 4C "
    "48 8D 05 ?? ?? ?? ?? 48 89 01 "
    "8B 84 24 90 00 00 00 89 46 10 "
    "C6 81 38 01 00 00 00 48 89 99 40 01 00 00";
constexpr char kGfxPsoExecPat[] =
    "48 83 C1 50 41 8B E8 4C 8B F2 E8 ?? ?? ?? ?? "
    "66 83 BF 22 01 00 00 00 7D 07 F0 FF 0D ?? ?? ?? ?? C6 87 38 01 00 00 00 0F AE F8";
constexpr size_t kGfxPsoExecOff = 0x19;

// 4. DxrAltarPutBack patterns (build 19115871, verified directly against shipping PE):
//    TGraphTask<DXR collection compile> ctor (exe+0x2520D44, vtable LEA at +0x38 = exe+0x2520D7C -> exe+0x725E170),
//    uniquely disambiguated by ExecuteTask (vtbl[1] + 0x13 = exe+0x2522DF3) and self-vtable LEA at vtbl[1] + 0x5B.
constexpr char kDxrColCtorPat[] =
    "48 8D 05 ?? ?? ?? ?? 48 89 0E 48 89 01 "
    "48 8D 05 ?? ?? ?? ?? 48 89 41 30 "
    "48 B8 20 00 00 00 00 00 00 E8 48 89 41 40 "
    "41 8D 45 01 4C 89 51 38 C7 41 48 FF 00 00 00 89 41 4C "
    "48 8D 05 ?? ?? ?? ?? 48 89 01 "
    "8B 84 24 90 00 00 00 89 46 10 "
    "C6 81 90 00 00 00 00 48 89 99 98 00 00 00";
constexpr char kDxrColExecPat[] =
    "4C 8B F1 41 8B D8 48 8B FA 48 83 C1 50 8B D3 41 0F B6 F1 "
    "4D 8D 86 98 00 00 00 E8 ?? ?? ?? ?? "
    "41 C6 86 90 00 00 00 00 0F AE F8 "
    "49 8B 8E 98 00 00 00 41 B1 01 44 8B C3 48 8B D7 E8 ?? ?? ?? ??";
constexpr size_t kDxrColExecOff = 0x13;
constexpr size_t kDxrColExecSelfVtLeaOff = 0x5B;

//    Altar FTaskHandle::BusyWait (exe+0xE595C0): match exe+0xE5965E..0xE596C2 (unique in .text).
//      +0x39 (exe+0xE59697): lea rcx, [FScheduler] (exe+0x8DA3180)
//      +0x40 (exe+0xE5969E): call FScheduler::BusyWaitInternal (exe+0xDBB620)
constexpr char kAltarBusyWaitPat[] =
    "E8 ?? ?? ?? ?? 48 8B BC 24 88 00 00 00 84 C0 75 ?? "
    "48 8D 05 ?? ?? ?? ?? 4C 8D 44 24 50 48 89 44 24 58 "
    "48 8D 54 24 28 48 8D 4C 24 58 E8 ?? ?? ?? ?? "
    "45 33 C0 48 8D 54 24 50 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? "
    "48 8D 4C 24 58 48 8B 01 48 8D 54 24 50 FF 50 18 "
    "33 C9 33 C0 F0 48 0F B1 4E 58 48 C1 E8 1A A8 01";
constexpr size_t kAltarBusyWaitSchedLeaOff = 0x39;
constexpr size_t kAltarBusyWaitCallOff = 0x40;

//    FScheduler::BusyWaitInternal (exe+0xDBB620):
//      +0x30 (exe+0xDBB650): reads gs:[58h] + _tls_index (at +0x0B -> exe+0x94E3088) + depth offset (imm32 at +0x13 = 0x3C),
//                            stores depth pointer at [rsp+38h], and executes `inc dword ptr [rcx]` at +0x3B (exe+0xDBB68B).
//      +0x282 (exe+0xDBB8A2): reloads [rsp+38h] and executes `dec dword ptr [rax]` at exe+0xDBB8AC.
constexpr char kBusyWaitTlsIncPat[] =
    "65 48 8B 04 25 58 00 00 00 33 DB 44 8B 0D ?? ?? ?? ?? "
    "B9 ?? ?? ?? ?? 41 BF ?? ?? ?? ?? BE 40 00 00 00 "
    "4A 8B 2C C8 32 C0 48 03 CD 88 84 24 A0 00 00 00 "
    "48 89 4C 24 38 48 8B 34 2E FF 01";
constexpr size_t kBusyWaitTlsIncOff = 0x30;
constexpr size_t kBusyWaitTlsIdxOpOff = 0x0B;  // 44 8B 0D disp32 (disp at +3, len 7)
constexpr size_t kBusyWaitDepthImmOff = 0x13;  // B9 imm32 (imm at +1 of +0x12)
constexpr size_t kBusyWaitIncInsnOff = 0x3B;   // FF 01 (inc dword ptr [rcx])
constexpr char kBusyWaitTlsDecPat[] = "48 8B 44 24 38 48 8D 4C 24 40 FF 08";
constexpr size_t kBusyWaitTlsDecOff = 0x282;

//    All 4 BusyWait TryExecuteTaskFrom loop heads (0xDB2620, 0xDB2B30, 0xDB2F80, 0xDB3970).
//    We patch ONLY the first 7 bytes (48 8B 45 38 48 8B C8) with `call rel32; nop; nop`,
//    leaving busywait_check.cpp's pattern (+0x0F..+0x1D and +0x24/+0x20..+0x65) 100% disjoint!
constexpr char kDequeueHeadPat[] =
    "48 8B 45 38 48 8B C8 48 C1 E8 3E 48 C1 E9 3B "
    "A8 01 75 08 48 8B 45 38 A8 05 74 ?? 40 84 FF";
constexpr size_t kDequeueHeadLen = 0x1E;
constexpr size_t kDequeuePatchLen = 7;
constexpr char kDequeueEnqueueTailPat[] =
    "48 8B 5D 38 49 8D ?? 80 00 00 00 83 E1 07 48 8B D5 "
    "48 8D 0C C9 48 C1 E1 09 48 03 C8 E8 ?? ?? ?? ??";
constexpr size_t kDequeueEnqueueCallOff = 0x1C;
constexpr size_t kDequeueSiteCount = 4;

//    QueueTask cross-check offsets relative to kQueueTaskLaunchPat (exe+0xDCF9CA):
constexpr ptrdiff_t kQueueTaskTlsIdxRel = -0x91;     // exe+0xDCF939: 8B 15 disp32 (mov edx, [_tls_index])
constexpr ptrdiff_t kQueueTaskMask53Rel = -0x29;     // exe+0xDCF9A1: 49 B8 FF FF FF FF FF FF 1F 00
constexpr ptrdiff_t kQueueTaskNameLeaRel = -0x16;    // exe+0xDCF9B4: 48 8D 05 disp32 (lea rax, [L"TaskGraphTask"])
constexpr ptrdiff_t kQueueTaskDepthImmRel = -0x06;   // exe+0xDCF9C4: 41 B8 imm32 (mov r8d, 0x3C)
constexpr ptrdiff_t kQueueTaskSchedLeaRel = 0x5C;    // exe+0xDCFA26: 48 8D 0D disp32 (lea rcx, [FScheduler])

// ---- Runtime state ----
AsyncTaskFn g_origAsyncTask = nullptr;
void* const* g_threadPoolPtr = nullptr;
bool g_skelInstalled = false;
bool g_grassInstalled = false;

SchedulerLaunchFn g_origLaunch = nullptr;
const void* g_rtPsoVtable = nullptr;
const void* g_gfxPsoVtable = nullptr;
const void* g_dxrColVtable = nullptr;
uint64_t g_compileTagEncoded = 0;
bool g_psoInstalled = false;
std::atomic<uint64_t> s_rtPsoCleared{0};
std::atomic<uint64_t> s_gfxPsoCleared{0};
std::atomic<uint64_t> s_compileTasksTagged{0};

// DxrAltarPutBack runtime state
BusyWaitInternalFn g_origBusyWaitInternal = nullptr;
const uint32_t* g_exeTlsIndexPtr = nullptr;
uint32_t g_busyWaitDepthTlsOff = 0;
uint8_t* g_dxrStubRegion = nullptr;
bool g_dxrAltarInstalled = false;
bool g_dxrInstallIncompleteRollback = false;
const uint8_t* g_companionBwSites[kDequeueSiteCount] = {};
size_t g_companionBwSiteCount = 0;
int g_testCompanionBwOverride = -1;  // self-test override only: -1 = auto/live, 0 = off, 1 = on
const uint32_t* g_testSchedulerDepthPtr = nullptr;  // self-test override only (nullptr in production)
thread_local uint32_t g_tlsAltarWaitDepth = 0;
std::atomic<uint64_t> s_altarWaitsScoped{0};
std::atomic<uint64_t> s_dxrAltarPutBacks{0};
std::atomic<uint64_t> s_dxrNestedAllowed{0};

bool IsCompanionBusyWaitCheckActive()
{
    if (g_testCompanionBwOverride >= 0) return g_testCompanionBwOverride != 0;
    if (g_companionBwSiteCount != kDequeueSiteCount) {
        // Standalone pre-install unit tests use mock scheduler depth with no installed companion sites.
        return g_testSchedulerDepthPtr != nullptr && !g_dxrAltarInstalled;
    }
    for (size_t i = 0; i < kDequeueSiteCount; ++i) {
        // BusyWaitFlagCheck live-toggles each put-back opcode byte between 0x81 (jno, active) and 0x85 (jne, stock).
        if (*reinterpret_cast<const volatile uint8_t*>(g_companionBwSites[i]) != 0x81u) return false;
    }
    return true;
}

inline const uint32_t* ReadSchedulerBusyWaitDepthPtr()
{
    if (g_testSchedulerDepthPtr) return g_testSchedulerDepthPtr;
    if (!g_exeTlsIndexPtr) return nullptr;
    const auto* const tlsArray = reinterpret_cast<uint8_t* const*>(__readgsqword(0x58));
    if (!tlsArray) return nullptr;
    const uint32_t idx = *g_exeTlsIndexPtr;
    uint8_t* const tlsBlock = tlsArray[idx];
    if (!tlsBlock) return nullptr;
    return reinterpret_cast<const uint32_t*>(tlsBlock + g_busyWaitDepthTlsOff);
}

// Plain SEH frame (zero local C++ objects with destructors) so BOTH Win64 SEH exceptions and MSVC C++ exceptions
// unconditionally restore g_tlsAltarWaitDepth on unwind under /EHsc.
void InvokeBusyWaitWithScopeGuard(void* scheduler, void* conditional, uint8_t permitBg,
                                  BusyWaitInternalFn origFn, uint32_t targetDepth)
{
    const uint32_t prevLevel = g_tlsAltarWaitDepth;
    g_tlsAltarWaitDepth = targetDepth;
    __try {
        origFn(scheduler, conditional, permitBg);
    } __finally {
        g_tlsAltarWaitDepth = prevLevel;
    }
}

void AltarBusyWaitScopeImpl(void* scheduler, void* conditional, uint8_t permitBg, BusyWaitInternalFn origFn)
{
    // Companion BusyWaitFlagCheck must be active (all 4 sites jno=0x81) before arming put-back; otherwise
    // stay dormant so stock second-dequeue routes (e.g. exe+0xDB2FE0..DB2FFF) cannot run unchecked tasks.
    if (!IsCompanionBusyWaitCheckActive()) {
        origFn(scheduler, conditional, permitBg);
        return;
    }
    const uint32_t* const depthPtr = ReadSchedulerBusyWaitDepthPtr();
    if (!depthPtr) {
        origFn(scheduler, conditional, permitBg);
        return;
    }
    const uint32_t curDepth = *depthPtr;
    if (curDepth == UINT32_MAX) {
        origFn(scheduler, conditional, permitBg);
        return;
    }
    s_altarWaitsScoped.fetch_add(1, std::memory_order_relaxed);
    InvokeBusyWaitWithScopeGuard(scheduler, conditional, permitBg, origFn, curDepth + 1u);
}

void AltarBusyWaitScopeHook(void* scheduler, void* conditional, uint8_t permitBg)
{
    const BusyWaitInternalFn orig = g_origBusyWaitInternal;
    if (!orig) return;
    AltarBusyWaitScopeImpl(scheduler, conditional, permitBg, orig);
}

// Slow path called ONLY when FPackedData bits 6..58 equal g_compileTagEncoded.
// Preserves original memory and returns filtered PackedData for rax (rcx keeps original PackedData).
uint64_t DequeueFilterSlowPath(uint64_t origPacked)
{
    const uint32_t targetDepth = g_tlsAltarWaitDepth;
    if (targetDepth != 0 && (origPacked & kAllowBusyWaitingBit) != 0 && IsCompanionBusyWaitCheckActive()) {
        const uint32_t* const depthPtr = ReadSchedulerBusyWaitDepthPtr();
        if (depthPtr) {
            if (*depthPtr == targetDepth) {
                s_dxrAltarPutBacks.fetch_add(1, std::memory_order_relaxed);
                return origPacked & ~kAllowBusyWaitingBit;
            }
            s_dxrNestedAllowed.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return origPacked;
}

void LaunchPsoNoBusyWaitImpl(void* sched, void* lowLevelTask, uint32_t queuePref, uint8_t wake,
                             const void* rtVtbl, const void* gfxVtbl, const void* dxrColVtbl,
                             uint64_t encodedTagField, SchedulerLaunchFn origLaunch)
{
    if (lowLevelTask) {
        auto* const taskBytes = static_cast<uint8_t*>(lowLevelTask);
        const void* const vtbl = *reinterpret_cast<const void* const*>(taskBytes - 8);
        const bool isRt = (rtVtbl != nullptr && vtbl == rtVtbl);
        const bool isGfx = (gfxVtbl != nullptr && vtbl == gfxVtbl);
        const bool isDxrCol = (dxrColVtbl != nullptr && vtbl == dxrColVtbl);
        if (isRt || isGfx || isDxrCol) {
            auto* const packed = reinterpret_cast<volatile LONG64*>(taskBytes + 0x38);
            for (;;) {
                const uint64_t val = static_cast<uint64_t>(*packed);
                uint64_t desired = val;
                const uint32_t pri = static_cast<uint32_t>((val >> 59) & 7u);
                const bool clearBw = (isRt || isGfx) && pri >= kMinBackgroundTaskPri && ((val & kAllowBusyWaitingBit) != 0);
                if (clearBw) desired &= ~kAllowBusyWaitingBit;
                if (encodedTagField != 0) {
                    desired = (desired & ~kPackedDebugNameFieldMask) | encodedTagField;
                }
                if (desired == val) break;
                if (static_cast<uint64_t>(_InterlockedCompareExchange64(
                        packed, static_cast<LONG64>(desired), static_cast<LONG64>(val))) == val) {
                    if (clearBw) {
                        if (isRt) s_rtPsoCleared.fetch_add(1, std::memory_order_relaxed);
                        else s_gfxPsoCleared.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (encodedTagField != 0) {
                        s_compileTasksTagged.fetch_add(1, std::memory_order_relaxed);
                    }
                    break;
                }
            }
        }
    }
    origLaunch(sched, lowLevelTask, queuePref, wake);
}

void LaunchPsoNoBusyWaitHook(void* sched, void* lowLevelTask, uint32_t queuePref, uint8_t wake)
{
    LaunchPsoNoBusyWaitImpl(sched, lowLevelTask, queuePref, wake, g_rtPsoVtable, g_gfxPsoVtable,
                            g_dxrColVtable, g_compileTagEncoded, g_origLaunch);
}

void SkeletalMergeDispatchImpl(uint32_t threadEnum, RawUniqueFunction* func, void* const* poolPtr, AsyncTaskFn origFn)
{
    if (!func || !func->callable || !poolPtr) {
        s_skelFallback.fetch_add(1, std::memory_order_relaxed);
        origFn(threadEnum, func);
        return;
    }
    void* const pool = *poolPtr;
    if (!pool) {
        s_skelFallback.fetch_add(1, std::memory_order_relaxed);
        origFn(threadEnum, func);
        return;
    }
    auto* const vt = *reinterpret_cast<AddQueuedWorkFn* const*>(pool);
    if (!vt || !vt[2]) {
        s_skelFallback.fetch_add(1, std::memory_order_relaxed);
        origFn(threadEnum, func);
        return;
    }
    QueuedFuncWork* const work = new (std::nothrow) QueuedFuncWork(func);
    if (!work) {
        s_skelFallback.fetch_add(1, std::memory_order_relaxed);
        origFn(threadEnum, func);
        return;
    }
    s_skelDispatched.fetch_add(1, std::memory_order_relaxed);
    vt[2](pool, work, kQueuedPriorityNormal);  // IQueuedThreadPool::AddQueuedWork(work, Normal)
}

void SkeletalMergeAsyncHook(uint32_t threadEnum, RawUniqueFunction* func)
{
    SkeletalMergeDispatchImpl(threadEnum, func, g_threadPoolPtr, g_origAsyncTask);
}

struct DiscoveredAsyncWork {
    uint8_t* skelCallSite = nullptr;
    uint8_t* skelOrigAsyncTask = nullptr;
    uint8_t* grassCtorFlagsByte = nullptr;
    uint8_t* grassStartFlagsByte = nullptr;
    void* const* threadPoolPtr = nullptr;
};

bool DiscoverAsyncWork(const GameModule& game, DiscoveredAsyncWork* out, const char** why)
{
    *out = {};
    const auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };

    // 1. Grass task start + GThreadPool global + FAsyncGrassTask vtable verification
    {
        const auto hits = FindAll(game.text, ParsePattern(kGrassTaskStartPat));
        if (hits.size() != 1) return fail("FAsyncGrassTask start not found once");
        uint8_t* const base = hits[0];
        void* const* const vt = reinterpret_cast<void* const*>(RipTarget(base + kGrassVtableLeaOff, 3, 7));
        const uint8_t* const getter = (vt && game.rdata.Contains(vt)) ? static_cast<const uint8_t*>(vt[2]) : nullptr;
        if (!getter || !game.text.Contains(getter) || !MatchesAt(getter, ParsePattern(kFlagsGetterPat)))
            return fail("FAsyncGrassTask vtable GetQueuedWorkFlags mismatch");
        uint8_t* const ctorFlags = base + kGrassCtorFlagsOff;
        uint8_t* const startFlags = base + kGrassStartFlagsOff;
        if (*ctorFlags > kDoNotRunInsideBusyWait || *startFlags > kDoNotRunInsideBusyWait)
            return fail("FAsyncGrassTask flags byte unexpected");
        uint8_t* const poolAddr = RipTarget(base + kGrassPoolMovOff, 3, 7);
        if (!poolAddr || poolAddr < game.base || poolAddr >= game.base + game.sizeOfImage)
            return fail("GThreadPool pointer out of image");
        out->grassCtorFlagsByte = ctorFlags;
        out->grassStartFlagsByte = startFlags;
        out->threadPoolPtr = reinterpret_cast<void* const*>(poolAddr);
    }

    // 2. FSkeletalMeshMerge::DoMerge async dispatch call
    {
        const auto hits = FindAll(game.text, ParsePattern(kSkelMergeDispatchPat));
        if (hits.size() != 1) return fail("FSkeletalMeshMerge::DoMerge dispatch not found once");
        uint8_t* const callSite = hits[0] + kSkelMergeCallOff;
        uint8_t* const origTarget = RipTarget(callSite, 1, 5);
        if (!game.text.Contains(origTarget)) return fail("AsyncTask target out of text");
        out->skelCallSite = callSite;
        out->skelOrigAsyncTask = origTarget;
    }

    return true;
}

struct DiscoveredPsoNoBusyWait {
    uint8_t* launchCallSite = nullptr;
    uint8_t* origLaunch = nullptr;
    const void* rtPsoVtable = nullptr;
    const void* gfxPsoVtable = nullptr;
};

bool DiscoverPsoTaskNoBusyWait(const GameModule& game, DiscoveredPsoNoBusyWait* out, const char** why)
{
    *out = {};
    const auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };

    // 1. QueueTask -> FScheduler::Launch call site
    {
        const auto hits = FindAll(game.text, ParsePattern(kQueueTaskLaunchPat));
        if (hits.size() != 1) return fail("QueueTask FScheduler::Launch site not found once");
        uint8_t* const callSite = hits[0] + kQueueTaskLaunchCallOff;
        uint8_t* const origTarget = RipTarget(callSite, 1, 5);
        if (!game.text.Contains(origTarget)) return fail("FScheduler::Launch target out of text");
        out->launchCallSite = callSite;
        out->origLaunch = origTarget;
    }

    // 2. TGraphTask<FCompileRayTracingPipelineStateTask> vtable
    {
        const auto hits = FindAll(game.text, ParsePattern(kRtPsoCtorPat));
        if (hits.size() != 1) return fail("FCompileRayTracingPipelineStateTask ctor not found once");
        auto* const vt = reinterpret_cast<void* const*>(RipTarget(hits[0] + kPsoCtorVtableLeaOff, 3, 7));
        if (!vt || !game.rdata.Contains(vt)) return fail("RT PSO vtable out of rdata");
        const auto* const execFn = static_cast<const uint8_t*>(vt[1]);
        const Pattern execPat = ParsePattern(kRtPsoExecPat);
        if (!execFn || !game.text.Contains(execFn) || !game.text.Contains(execFn + kRtPsoExecOff + execPat.size()) ||
            !MatchesAt(execFn + kRtPsoExecOff, execPat))
            return fail("RT PSO ExecuteTask signature mismatch");
        out->rtPsoVtable = vt;
    }

    // 3. TGraphTask<FCompilePipelineStateTask> vtable (disambiguated via ExecuteTask signature)
    {
        const auto hits = FindAll(game.text, ParsePattern(kGfxPsoCtorPat));
        const Pattern execPat = ParsePattern(kGfxPsoExecPat);
        const void* found = nullptr;
        size_t matches = 0;
        for (uint8_t* h : hits) {
            auto* const vt = reinterpret_cast<void* const*>(RipTarget(h + kPsoCtorVtableLeaOff, 3, 7));
            if (!vt || !game.rdata.Contains(vt)) continue;
            const auto* const execFn = static_cast<const uint8_t*>(vt[1]);
            if (!execFn || !game.text.Contains(execFn) ||
                !game.text.Contains(execFn + kGfxPsoExecOff + execPat.size()))
                continue;
            if (!MatchesAt(execFn + kGfxPsoExecOff, execPat)) continue;
            if (found != vt) {
                found = vt;
                ++matches;
            }
        }
        if (matches != 1 || !found || found == out->rtPsoVtable)
            return fail("FCompilePipelineStateTask vtable not uniquely identified");
        out->gfxPsoVtable = found;
    }

    return true;
}

// ---- DxrAltarPutBack: Discovery, Shared Stub Emitter, and Installer ----

constexpr size_t kDxrStubRegionSize = 512;
constexpr size_t kDxrStubSlowOff = 0x20;
constexpr size_t kDxrStubSlowEndOff = 0xD4;
constexpr size_t kDxrStubDataMaskOff = 0xD8;
constexpr size_t kDxrStubDataTagOff = 0xE0;
constexpr size_t kDxrStubDataHelperOff = 0xE8;
constexpr size_t kDxrStubRuntimeFnOff = 0xF0;
constexpr size_t kDxrStubUnwindInfoOff = 0xFC;
constexpr size_t kDxrScopeTrampOff = 0x110;

// Machine code verified byte-for-byte with ml64 + dumpbin:
//   [0x00..0x1A]: pure leaf fast path (untagged tasks: 7 insns, touches ONLY rax/rcx/rflags!)
//   [0x20..0xD3]: framed slow path (sub rsp, 0xB8; saves rax/rdx/r8..r11/xmm0..5; calls DequeueFilterSlowPath(origPacked);
//                 restores xmm0..5/r11..r8/rdx and restores origPacked -> rcx while returning filtered value in rax)
constexpr uint8_t kDequeueFilterStubBytes[0xD8] = {
    // 0x00: mov rax, [rbp+38h]; mov rcx, rax
    0x48, 0x8B, 0x45, 0x38,
    0x48, 0x8B, 0xC8,
    // 0x07: and rcx, [rip + 0xCA] (-> 0xD8 kTagMask)
    0x48, 0x23, 0x0D, 0xCA, 0x00, 0x00, 0x00,
    // 0x0E: cmp rcx, [rip + 0xCB] (-> 0xE0 kTagVal)
    0x48, 0x3B, 0x0D, 0xCB, 0x00, 0x00, 0x00,
    // 0x15: je +9 (-> 0x20 slow_path)
    0x74, 0x09,
    // 0x17: mov rcx, rax; ret
    0x48, 0x8B, 0xC8,
    0xC3,
    // 0x1B..0x1F: alignment padding
    0xCC, 0xCC, 0xCC, 0xCC, 0xCC,

    // 0x20: slow_path: sub rsp, 0xB8 (entry rsp%16==8 -> call-aligned rsp%16==0)
    0x48, 0x81, 0xEC, 0xB8, 0x00, 0x00, 0x00,
    // 0x27: save rax(origPacked), rdx, r8, r9, r10, r11
    0x48, 0x89, 0x84, 0x24, 0x80, 0x00, 0x00, 0x00,
    0x48, 0x89, 0x94, 0x24, 0x88, 0x00, 0x00, 0x00,
    0x4C, 0x89, 0x84, 0x24, 0x90, 0x00, 0x00, 0x00,
    0x4C, 0x89, 0x8C, 0x24, 0x98, 0x00, 0x00, 0x00,
    0x4C, 0x89, 0x94, 0x24, 0xA0, 0x00, 0x00, 0x00,
    0x4C, 0x89, 0x9C, 0x24, 0xA8, 0x00, 0x00, 0x00,
    // 0x57: save xmm0..xmm5 at [rsp+0x20..0x7F]
    0x0F, 0x11, 0x44, 0x24, 0x20,
    0x0F, 0x11, 0x4C, 0x24, 0x30,
    0x0F, 0x11, 0x54, 0x24, 0x40,
    0x0F, 0x11, 0x5C, 0x24, 0x50,
    0x0F, 0x11, 0x64, 0x24, 0x60,
    0x0F, 0x11, 0x6C, 0x24, 0x70,
    // 0x75: mov rcx, rax; call [rip + 0x6A] (-> 0xE8 kSlowHelper)
    0x48, 0x8B, 0xC8,
    0xFF, 0x15, 0x6A, 0x00, 0x00, 0x00,
    // 0x7E: restore xmm0..xmm5
    0x0F, 0x10, 0x44, 0x24, 0x20,
    0x0F, 0x10, 0x4C, 0x24, 0x30,
    0x0F, 0x10, 0x54, 0x24, 0x40,
    0x0F, 0x10, 0x5C, 0x24, 0x50,
    0x0F, 0x10, 0x64, 0x24, 0x60,
    0x0F, 0x10, 0x6C, 0x24, 0x70,
    // 0x9C: restore r11, r10, r9, r8, rdx, and original PackedData -> rcx
    0x4C, 0x8B, 0x9C, 0x24, 0xA8, 0x00, 0x00, 0x00,
    0x4C, 0x8B, 0x94, 0x24, 0xA0, 0x00, 0x00, 0x00,
    0x4C, 0x8B, 0x8C, 0x24, 0x98, 0x00, 0x00, 0x00,
    0x4C, 0x8B, 0x84, 0x24, 0x90, 0x00, 0x00, 0x00,
    0x48, 0x8B, 0x94, 0x24, 0x88, 0x00, 0x00, 0x00,
    0x48, 0x8B, 0x8C, 0x24, 0x80, 0x00, 0x00, 0x00,
    // 0xCC: add rsp, 0xB8; ret
    0x48, 0x81, 0xC4, 0xB8, 0x00, 0x00, 0x00,
    0xC3,
    // 0xD4..0xD7: alignment padding to 0xD8
    0xCC, 0xCC, 0xCC, 0xCC,
};
static_assert(sizeof(kDequeueFilterStubBytes) == kDxrStubDataMaskOff, "dequeue stub code size");

struct DxrInstallOps {
    rollback::RollbackOps::WriteCodeFn writeCode = &WriteCode;
    rollback::RollbackOps::AddFnTableFn addFnTable = &rollback::DefaultAddFnTable;
    rollback::RollbackOps::DeleteFnTableFn delFnTable = &rollback::DefaultDeleteFnTable;
    rollback::RollbackOps::FreeCodeFn freeCode = &FreeOwnCode;
    rollback::RollbackOps::ProtectMemFn protectMem = &rollback::DefaultProtectMem;
    rollback::RollbackOps::FlushCacheFn flushCache = &rollback::DefaultFlushCache;
    rollback::RollbackOps::OnTornInstructionFn onTornInstruction = nullptr;
};

struct DxrPatchOutcome {
    bool installed = false;
    bool emitFailed = false;
    bool unwindAddFailed = false;
    bool rollbackComplete = false;
    bool unwindDeleteFailed = false;
    bool tornInstruction = false;
    size_t failedSite = 0;
    size_t unrestoredSites = 0;
};

bool EmitDequeueFilterStubRegion(uint8_t* mem, uint64_t encodedTagField, bool includeScopeTramp,
                                 const rollback::RollbackOps& rbOps, bool* unwindAddedOut, const char** failWhyOut)
{
    if (unwindAddedOut) *unwindAddedOut = false;
    if (failWhyOut) *failWhyOut = nullptr;
    memset(mem, 0xCC, kDxrStubRegionSize);
    memcpy(mem, kDequeueFilterStubBytes, sizeof(kDequeueFilterStubBytes));

    const uint64_t maskVal = kPackedDebugNameFieldMask;
    const uint64_t helperVal = reinterpret_cast<uint64_t>(&DequeueFilterSlowPath);
    memcpy(mem + kDxrStubDataMaskOff, &maskVal, 8);
    memcpy(mem + kDxrStubDataTagOff, &encodedTagField, 8);
    memcpy(mem + kDxrStubDataHelperOff, &helperVal, 8);

    // Win64 unwind metadata for slow_path [0x20..0xD4): prolog = 7 bytes (`sub rsp, 0xB8`), UWOP_ALLOC_LARGE(0xB8 / 8 = 0x17).
    RUNTIME_FUNCTION rf{};
    rf.BeginAddress = static_cast<DWORD>(kDxrStubSlowOff);
    rf.EndAddress = static_cast<DWORD>(kDxrStubSlowEndOff);
    rf.UnwindData = static_cast<DWORD>(kDxrStubUnwindInfoOff);
    memcpy(mem + kDxrStubRuntimeFnOff, &rf, sizeof(rf));
    const uint8_t unwindInfo[8] = {
        0x01,  // Version 1, Flags 0
        0x07,  // SizeOfProlog = 7 (sub rsp, 0xB8)
        0x02,  // CountOfCodes = 2 (UWOP_ALLOC_LARGE + 16-bit scaled size)
        0x00,  // FrameRegister = 0, FrameOffset = 0
        0x07,  // CodeOffset = 7
        0x01,  // UnwindOp = UWOP_ALLOC_LARGE(1), OpInfo = 0 (size = next slot * 8)
        0x17,  // 0x0017 * 8 = 0xB8
        0x00,
    };
    memcpy(mem + kDxrStubUnwindInfoOff, unwindInfo, sizeof(unwindInfo));

    if (includeScopeTramp) {
        const uint8_t jmp[6] = {0xFF, 0x25, 0, 0, 0, 0};
        const void* const scopePtr = reinterpret_cast<const void*>(&AltarBusyWaitScopeHook);
        memcpy(mem + kDxrScopeTrampOff, jmp, 6);
        memcpy(mem + kDxrScopeTrampOff + 6, &scopePtr, 8);
    }

    if (!rollback::SealExecMemory(mem, kDxrStubRegionSize, rbOps)) {
        if (failWhyOut) *failWhyOut = "SealExecMemory";
        return false;
    }

    const auto addFn = rbOps.addFnTable ? rbOps.addFnTable : &rollback::DefaultAddFnTable;
    const bool added = addFn(reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff), 1,
                             reinterpret_cast<DWORD64>(mem)) != FALSE;
    if (unwindAddedOut) *unwindAddedOut = added;
    if (!added) {
        if (failWhyOut) *failWhyOut = "RtlAddFunctionTable";
        return false;
    }
    return true;
}

struct DiscoveredDxrAltarPutBack {
    const void* dxrColVtable = nullptr;
    uint8_t* altarBusyWaitCallSite = nullptr;
    uint8_t* origBusyWaitInternal = nullptr;
    uint8_t* busyWaitTlsIncInsn = nullptr;
    const uint32_t* exeTlsIndexPtr = nullptr;
    uint32_t busyWaitDepthTlsOff = 0;
    uint8_t* enqueueTarget = nullptr;
    uint8_t* dequeueSites[kDequeueSiteCount] = {};
    uint8_t* companionBwOpcodeBytes[kDequeueSiteCount] = {};
    uint64_t encodedTagField = 0;
};

bool DiscoverDxrAltarPutBack(const GameModule& game, DiscoveredDxrAltarPutBack* out, const char** why)
{
    *out = {};
    const auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };

    // 0. Validate static tag string fits cleanly in 53-bit FPackedData debug-name field.
    uint64_t encodedTag = 0;
    if (!EncodeCompileTagField(&encodedTag)) return fail("tagged compile debug-name pointer exceeds 53 bits");
    out->encodedTagField = encodedTag;

    // 1. Cross-check QueueTask FPackedData packing, _tls_index, depth offset, stock name, and FScheduler singleton.
    const uint8_t* queueTlsIdxPtr = nullptr;
    const uint8_t* queueSchedPtr = nullptr;
    uint32_t queueDepthOff = 0;
    {
        const auto hits = FindAll(game.text, ParsePattern(kQueueTaskLaunchPat));
        if (hits.size() != 1) return fail("QueueTask site not found once for DxrAltarPutBack cross-check");
        const uint8_t* const q = hits[0];
        if (q - game.text.begin < -kQueueTaskTlsIdxRel || !game.text.Contains(q + kQueueTaskSchedLeaRel + 7))
            return fail("QueueTask cross-check bounds out of text");
        const uint8_t* const tlsOp = q + kQueueTaskTlsIdxRel;
        const uint8_t* const maskOp = q + kQueueTaskMask53Rel;
        const uint8_t* const nameOp = q + kQueueTaskNameLeaRel;
        const uint8_t* const depthOp = q + kQueueTaskDepthImmRel;
        const uint8_t* const schedOp = q + kQueueTaskSchedLeaRel;
        constexpr uint8_t kMask53Bytes[10] = {0x49, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x1F, 0x00};
        if (tlsOp[0] != 0x8B || tlsOp[1] != 0x15) return fail("QueueTask _tls_index mov mismatch");
        if (memcmp(maskOp, kMask53Bytes, sizeof(kMask53Bytes)) != 0) return fail("QueueTask 53-bit name mask mismatch");
        if (nameOp[0] != 0x48 || nameOp[1] != 0x8D || nameOp[2] != 0x05) return fail("QueueTask DebugName lea mismatch");
        if (depthOp[0] != 0x41 || depthOp[1] != 0xB8) return fail("QueueTask BusyWaitingDepth offset mov mismatch");
        if (schedOp[0] != 0x48 || schedOp[1] != 0x8D || schedOp[2] != 0x0D) return fail("QueueTask FScheduler lea mismatch");

        queueTlsIdxPtr = RipTarget(tlsOp, 2, 6);
        const uint8_t* const stockName = RipTarget(nameOp, 3, 7);
        memcpy(&queueDepthOff, depthOp + 2, 4);
        queueSchedPtr = RipTarget(schedOp, 3, 7);

        if (!game.data.Contains(queueTlsIdxPtr)) return fail("QueueTask _tls_index out of data");
        if (!game.rdata.Contains(stockName) || !game.rdata.Contains(stockName + sizeof(L"TaskGraphTask")) ||
            memcmp(stockName, L"TaskGraphTask", sizeof(L"TaskGraphTask")) != 0)
            return fail("QueueTask stock TaskGraphTask debug-name mismatch");
        if (reinterpret_cast<const void*>(stockName) == reinterpret_cast<const void*>(g_taggedCompileName))
            return fail("tagged debug-name collides with stock exe string");
    }

    // 2. Discover DXR collection compile task vtable (exe+0x725E170) via ctor + unique ExecuteTask + self-vtable LEA.
    {
        const auto hits = FindAll(game.text, ParsePattern(kDxrColCtorPat));
        const Pattern execPat = ParsePattern(kDxrColExecPat);
        const void* found = nullptr;
        size_t matches = 0;
        for (uint8_t* h : hits) {
            auto* const vt = reinterpret_cast<void* const*>(RipTarget(h + kPsoCtorVtableLeaOff, 3, 7));
            if (!vt || !game.rdata.Contains(vt) || !game.rdata.Contains(vt + 3)) continue;
            const auto* const execFn = static_cast<const uint8_t*>(vt[1]);
            if (!execFn || !game.text.Contains(execFn) ||
                !game.text.Contains(execFn + kDxrColExecOff + execPat.size()) ||
                !game.text.Contains(execFn + kDxrColExecSelfVtLeaOff + 7))
                continue;
            if (!MatchesAt(execFn + kDxrColExecOff, execPat)) continue;
            const uint8_t* const selfLea = execFn + kDxrColExecSelfVtLeaOff;
            if (selfLea[0] != 0x48 || selfLea[1] != 0x8D || selfLea[2] != 0x05 ||
                reinterpret_cast<void* const*>(RipTarget(selfLea, 3, 7)) != vt)
                continue;
            if (found != vt) {
                found = vt;
                ++matches;
            }
        }
        if (matches != 1 || !found) return fail("DXR collection compile task vtable not uniquely identified");
        out->dxrColVtable = found;
    }

    // 3. Discover Altar FTaskHandle::BusyWait -> FScheduler::BusyWaitInternal call site (exe+0xE5969E -> 0xDBB620).
    {
        const auto hits = FindAll(game.text, ParsePattern(kAltarBusyWaitPat));
        if (hits.size() != 1) return fail("Altar FTaskHandle::BusyWait call site not found once");
        uint8_t* const base = hits[0];
        const uint8_t* const schedPtr = RipTarget(base + kAltarBusyWaitSchedLeaOff, 3, 7);
        if (schedPtr != queueSchedPtr) return fail("Altar BusyWait FScheduler singleton mismatch with QueueTask");
        uint8_t* const callSite = base + kAltarBusyWaitCallOff;
        uint8_t* const origTarget = RipTarget(callSite, 1, 5);
        if (!game.text.Contains(origTarget)) return fail("FScheduler::BusyWaitInternal target out of text");
        out->altarBusyWaitCallSite = callSite;
        out->origBusyWaitInternal = origTarget;
    }

    // 4. Verify FScheduler::BusyWaitInternal TLS depth increment/decrement and cross-check _tls_index + PE TLS dir.
    {
        const Pattern incPat = ParsePattern(kBusyWaitTlsIncPat);
        const Pattern decPat = ParsePattern(kBusyWaitTlsDecPat);
        uint8_t* const incBlock = out->origBusyWaitInternal + kBusyWaitTlsIncOff;
        uint8_t* const decBlock = out->origBusyWaitInternal + kBusyWaitTlsDecOff;
        if (!game.text.Contains(incBlock) || !game.text.Contains(incBlock + incPat.size()) ||
            !MatchesAt(incBlock, incPat))
            return fail("FScheduler::BusyWaitInternal TLS depth increment mismatch");
        if (!game.text.Contains(decBlock) || !game.text.Contains(decBlock + decPat.size()) ||
            !MatchesAt(decBlock, decPat))
            return fail("FScheduler::BusyWaitInternal TLS depth decrement mismatch");

        const uint8_t* const tlsIdxPtr = RipTarget(incBlock + kBusyWaitTlsIdxOpOff, 3, 7);
        uint32_t depthOff = 0;
        memcpy(&depthOff, incBlock + kBusyWaitDepthImmOff, 4);
        if (tlsIdxPtr != queueTlsIdxPtr) return fail("BusyWaitInternal _tls_index disagrees with QueueTask");
        if (depthOff != queueDepthOff || depthOff == 0 || (depthOff & 3u) != 0 || depthOff > 0x1000u)
            return fail("BusyWaitInternal depth TLS offset disagrees with QueueTask");

        // Cross-verify against the PE's own IMAGE_DIRECTORY_ENTRY_TLS::AddressOfIndex.
        const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(game.base);
        const auto* const nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(game.base + dos->e_lfanew);
        const IMAGE_DATA_DIRECTORY& tlsDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_TLS];
        if (!tlsDir.VirtualAddress || tlsDir.Size < sizeof(IMAGE_TLS_DIRECTORY64))
            return fail("PE TLS directory missing");
        const auto* const tls = reinterpret_cast<const IMAGE_TLS_DIRECTORY64*>(game.base + tlsDir.VirtualAddress);
        if (reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(tls->AddressOfIndex)) != tlsIdxPtr)
            return fail("BusyWaitInternal _tls_index disagrees with PE TLS AddressOfIndex");

        out->busyWaitTlsIncInsn = incBlock + kBusyWaitIncInsnOff;
        out->exeTlsIndexPtr = reinterpret_cast<const uint32_t*>(tlsIdxPtr);
        out->busyWaitDepthTlsOff = depthOff;
    }

    // 5. Discover all 4 BusyWait TryExecuteTaskFrom dequeue loop heads (0xDB2620, 0xDB2B30, 0xDB2F80, 0xDB3970)
    //    without touching or depending on busywait_check.cpp's jne/jno byte further down the put-back path.
    {
        const Pattern headPat = ParsePattern(kDequeueHeadPat);
        const Pattern enqPat = ParsePattern(kDequeueEnqueueTailPat);
        if (headPat.size() != kDequeueHeadLen) return fail("dequeue head pattern size mismatch");
        const auto hits = FindAll(game.text, headPat);
        if (hits.size() != kDequeueSiteCount) return fail("expected exactly 4 busy-wait dequeue loop heads");
        uint8_t* enqueue = nullptr;
        for (size_t i = 0; i < kDequeueSiteCount; ++i) {
            uint8_t* const h = hits[i];
            if (!game.text.Contains(h + kDequeueHeadLen + 6 + enqPat.size()))
                return fail("dequeue site out of text bounds");
            uint8_t* requeue = nullptr;
            if (h[kDequeueHeadLen] == 0x0F && h[kDequeueHeadLen + 1] == 0x84)
                requeue = h + kDequeueHeadLen + 6;
            else if (h[kDequeueHeadLen] == 0x74)
                requeue = h + kDequeueHeadLen + 2;
            else
                return fail("dequeue site missing expected je after test dil,dil");
            if (!MatchesAt(requeue, enqPat)) return fail("dequeue site put-back sequence mismatch");
            uint8_t* const target = RipTarget(requeue + kDequeueEnqueueCallOff, 1, 5);
            if (!game.text.Contains(target) || (enqueue && target != enqueue))
                return fail("dequeue site QueueRegistry.Enqueue target mismatch");
            // Locate companion BusyWaitFlagCheck jne/jno opcode byte (requeue + 0x40: 0F 85 | 0F 81).
            if (!game.text.Contains(requeue + 0x42) || requeue[0x40] != 0x0Fu ||
                (requeue[0x41] != 0x85u && requeue[0x41] != 0x81u))
                return fail("dequeue site companion BusyWaitFlagCheck branch mismatch");
            enqueue = target;
            out->dequeueSites[i] = h;
            out->companionBwOpcodeBytes[i] = requeue + 0x41;
        }
        out->enqueueTarget = enqueue;
    }

    return true;
}

// Emits the stub + Win64 unwind table (aborting BEFORE any EXE write on RtlAddFunctionTable failure) and patches
// site 0 (scope call disp32) + sites 1..4 (dequeue loop heads). On any write failure, restores EVERY attempted
// site (including the failed site in case of partial write) and verifies restored bytes with memcmp. ONLY when
// all attempted sites are proven restored AND RtlDeleteFunctionTable returns TRUE are pointers cleared & stub freed.
DxrPatchOutcome InstallDxrAltarPutBackCore(uint8_t* mem,
                                           uint64_t encodedTagField,
                                           uint8_t* scopeDispAddr,
                                           int32_t scopeRel,
                                           uint8_t* const dequeueSites[kDequeueSiteCount],
                                           const int32_t deqRels[kDequeueSiteCount],
                                           uint8_t* origBusyWaitInternal,
                                           const uint32_t* exeTlsIndexPtr,
                                           uint32_t busyWaitDepthTlsOff,
                                           const DxrInstallOps& ops)
{
    DxrPatchOutcome out{};

    rollback::RollbackOps rbOps{};
    rbOps.writeCode = ops.writeCode ? ops.writeCode : &WriteCode;
    rbOps.addFnTable = ops.addFnTable ? ops.addFnTable : &rollback::DefaultAddFnTable;
    rbOps.deleteFnTable = ops.delFnTable ? ops.delFnTable : &rollback::DefaultDeleteFnTable;
    rbOps.freeCode = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    rbOps.protectMem = ops.protectMem ? ops.protectMem : &rollback::DefaultProtectMem;
    rbOps.flushCache = ops.flushCache ? ops.flushCache : &rollback::DefaultFlushCache;
    rbOps.onTornInstruction = ops.onTornInstruction;

    bool unwindAdded = false;
    const char* emitWhy = nullptr;
    if (!EmitDequeueFilterStubRegion(mem, encodedTagField, true, rbOps, &unwindAdded, &emitWhy)) {
        out.emitFailed = true;
        out.unwindAddFailed = !unwindAdded && emitWhy != nullptr && strcmp(emitWhy, "RtlAddFunctionTable") == 0;
        (void)rbOps.freeCode(mem);
        if (out.unwindAddFailed) {
            Log("[asyncwait] RtlAddFunctionTable failed for DxrAltarPutBack stub: aborted before any EXE write");
        } else {
            Log("[asyncwait] %s failed on DxrAltarPutBack stub region: aborted before any EXE write",
                emitWhy ? emitWhy : "emit");
        }
        return out;
    }

    constexpr size_t kTotalSites = 1 + kDequeueSiteCount;
    uint8_t scopePatch[4] = {};
    memcpy(scopePatch, &scopeRel, 4u);
    uint8_t deqPatch[kDequeueSiteCount][kDequeuePatchLen] = {};
    for (size_t i = 0; i < kDequeueSiteCount; ++i) {
        deqPatch[i][0] = 0xE8u;
        memcpy(deqPatch[i] + 1, &deqRels[i], 4u);
        deqPatch[i][5] = 0x90u;
        deqPatch[i][6] = 0x90u;
    }

    const rollback::PatchSite patchSites[kTotalSites] = {
        rollback::PatchSite::MakeCode(scopeDispAddr, scopePatch, 4u),
        rollback::PatchSite::MakeCode(dequeueSites[0], deqPatch[0], kDequeuePatchLen),
        rollback::PatchSite::MakeCode(dequeueSites[1], deqPatch[1], kDequeuePatchLen),
        rollback::PatchSite::MakeCode(dequeueSites[2], deqPatch[2], kDequeuePatchLen),
        rollback::PatchSite::MakeCode(dequeueSites[3], deqPatch[3], kDequeuePatchLen),
    };

    g_origBusyWaitInternal = reinterpret_cast<BusyWaitInternalFn>(origBusyWaitInternal);
    g_exeTlsIndexPtr = exeTlsIndexPtr;
    g_busyWaitDepthTlsOff = busyWaitDepthTlsOff;

    const rollback::UnwindReg unwindReg{reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff), true};
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        patchSites, mem, unwindReg, CurrentLoadStage() == LoadStage::Late, "asyncwait", rbOps);
    if (ro.applied) {
        out.installed = true;
        return out;
    }

    out.failedSite = ro.failedSite;
    out.unrestoredSites = ro.unrestoredSites;
    out.unwindDeleteFailed = ro.unwindDeleteFailed;
    out.tornInstruction = ro.tornInstruction;
    out.rollbackComplete = ro.canClearOriginals;

    if (ro.canClearOriginals) {
        g_origBusyWaitInternal = nullptr;
        g_exeTlsIndexPtr = nullptr;
        g_busyWaitDepthTlsOff = 0;
        Log("[asyncwait] failed to patch DxrAltarPutBack site %zu; rolled back and verified all %zu attempted site(s) and deregistered unwind table",
            ro.failedSite, ro.attemptedSites);
    } else if (ro.unwindDeleteFailed) {
        Log("[asyncwait] DxrAltarPutBack rollback restored %zu site(s) but RtlDeleteFunctionTable failed; keeping stub, unwind table, and original pointers permanently alive",
            ro.attemptedSites);
    } else {
        Log("[asyncwait] failed to patch DxrAltarPutBack site %zu and rollback INCOMPLETE (%zu/%zu site(s) unrestored); keeping stub, unwind table, and original pointers permanently alive",
            ro.failedSite, ro.unrestoredSites, ro.attemptedSites);
    }
    return out;
}

bool InstallDxrAltarPutBackSub(const GameModule& game)
{
    if (g_dxrAltarInstalled) return true;
    if (g_dxrInstallIncompleteRollback) return false;
    if (!g_psoInstalled) return false;

    DiscoveredDxrAltarPutBack d{};
    const char* why = "";
    if (!DiscoverDxrAltarPutBack(game, &d, &why)) {
        Log("[asyncwait] DxrAltarPutBack discovery failed (%s): skipped", why);
        return false;
    }
    if (d.dxrColVtable == g_rtPsoVtable || d.dxrColVtable == g_gfxPsoVtable) {
        Log("[asyncwait] DxrAltarPutBack vtable collided with RT/GFX PSO vtable: skipped");
        return false;
    }

    // Verify companion BusyWaitFlagCheck sites match all 4 dequeue put-back branches (1-to-1).
    uint8_t* bwSites[8] = {};
    const size_t bwCount = BusyWaitFlagCheckSites(bwSites, 8);
    bool companionMatched = (bwCount == kDequeueSiteCount);
    for (size_t i = 0; companionMatched && i < kDequeueSiteCount; ++i) {
        bool found = false;
        for (size_t j = 0; j < bwCount; ++j) {
            if (bwSites[j] == d.companionBwOpcodeBytes[i]) {
                found = true;
                break;
            }
        }
        if (!found) companionMatched = false;
    }
    if (!companionMatched) {
        Log("[asyncwait] DxrAltarPutBack requires companion BusyWaitFlagCheck (found %zu/4 matching sites): skipped", bwCount);
        return false;
    }

    uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
    if (!mem) {
        Log("[asyncwait] no near-game executable memory for DxrAltarPutBack");
        return false;
    }

    // Validate all 5 rel32 displacements before emitting or patching any bytes.
    const int64_t scopeDelta = (mem + kDxrScopeTrampOff) - (d.altarBusyWaitCallSite + 5);
    const int32_t scopeRel = static_cast<int32_t>(scopeDelta);
    if (scopeDelta != scopeRel) {
        FreeOwnCode(mem);
        Log("[asyncwait] DxrAltarPutBack scope trampoline out of rel32 range");
        return false;
    }
    int32_t deqRels[kDequeueSiteCount] = {};
    for (size_t i = 0; i < kDequeueSiteCount; ++i) {
        const int64_t delta = mem - (d.dequeueSites[i] + 5);
        deqRels[i] = static_cast<int32_t>(delta);
        if (delta != deqRels[i]) {
            FreeOwnCode(mem);
            Log("[asyncwait] DxrAltarPutBack dequeue stub out of rel32 range for site %zu", i);
            return false;
        }
    }

    // Bind companion BusyWaitFlagCheck opcode bytes before exposing the scope hook so runtime gating is immediate.
    for (size_t i = 0; i < kDequeueSiteCount; ++i) g_companionBwSites[i] = d.companionBwOpcodeBytes[i];
    g_companionBwSiteCount = kDequeueSiteCount;

    const DxrPatchOutcome outcome = InstallDxrAltarPutBackCore(
        mem, d.encodedTagField, d.altarBusyWaitCallSite + 1, scopeRel, d.dequeueSites, deqRels,
        d.origBusyWaitInternal, d.exeTlsIndexPtr, d.busyWaitDepthTlsOff, DxrInstallOps{});
    if (!outcome.installed) {
        if (outcome.emitFailed || outcome.rollbackComplete) {
            memset(g_companionBwSites, 0, sizeof(g_companionBwSites));
            g_companionBwSiteCount = 0;
        } else {
            g_dxrInstallIncompleteRollback = true;
        }
        return false;
    }

    // All 5 code patches active: enable launch tagging for 0x725E170, 0x72844B0, 0x7284498.
    g_dxrColVtable = d.dxrColVtable;
    g_compileTagEncoded = d.encodedTagField;
    g_dxrStubRegion = mem;
    g_dxrAltarInstalled = true;

    const bool companionActive = IsCompanionBusyWaitCheckActive();
    const auto rva = [&](const void* ptr) -> unsigned {
        return ptr ? static_cast<unsigned>(reinterpret_cast<const uint8_t*>(ptr) - game.base) : 0u;
    };
    Log("[asyncwait] DxrAltarPutBack installed: dxrColVt exe+0x%X, scopeCall exe+0x%X (orig 0x%X), "
        "tlsIdx exe+0x%X+0x%X, dequeue exe+0x%X/0x%X/0x%X/0x%X (unwind=1, companionBusyWaitFlagCheck=%s)",
        rva(d.dxrColVtable), rva(d.altarBusyWaitCallSite), rva(d.origBusyWaitInternal),
        rva(d.exeTlsIndexPtr), d.busyWaitDepthTlsOff,
        rva(d.dequeueSites[0]), rva(d.dequeueSites[1]), rva(d.dequeueSites[2]), rva(d.dequeueSites[3]),
        companionActive ? "active(0x81)" : "disabled(0x85,scope-dormant-until-enabled)");
    return true;
}

bool InstallPsoTaskNoBusyWaitSub(const GameModule& game)
{
    if (g_psoInstalled) return true;
    DiscoveredPsoNoBusyWait p{};
    const char* why = "";
    if (!DiscoverPsoTaskNoBusyWait(game, &p, &why)) {
        Log("[asyncwait] PsoTaskNoBusyWait discovery failed (%s): skipped", why);
        return false;
    }
    uint8_t* const tramp = AllocNearGame(16);
    if (!tramp) {
        Log("[asyncwait] no near-game executable memory for PsoTaskNoBusyWait");
        return false;
    }
    const int64_t delta = tramp - (p.launchCallSite + 5);
    const int32_t rel = static_cast<int32_t>(delta);
    if (delta != rel) {
        FreeOwnCode(tramp);
        Log("[asyncwait] PsoTaskNoBusyWait trampoline out of rel32 range");
        return false;
    }
    const uint8_t jmp[6] = {0xFF, 0x25, 0, 0, 0, 0};
    const void* const hookPtr = reinterpret_cast<const void*>(&LaunchPsoNoBusyWaitHook);
    memcpy(tramp, jmp, 6);
    memcpy(tramp + 6, &hookPtr, 8);
    if (!rollback::SealExecMemoryOrFree(tramp, 16, "asyncwait")) {
        return false;
    }

    g_rtPsoVtable = p.rtPsoVtable;
    g_gfxPsoVtable = p.gfxPsoVtable;
    g_origLaunch = reinterpret_cast<SchedulerLaunchFn>(p.origLaunch);
    const rollback::PatchSite psoSite = rollback::PatchSite::MakeCode(p.launchCallSite + 1, &rel, 4);
    const rollback::RollbackOutcome psoOutcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&psoSite, 1), tramp, {}, CurrentLoadStage() == LoadStage::Late, "asyncwait");
    if (!psoOutcome.applied) {
        if (psoOutcome.canClearOriginals) {
            g_rtPsoVtable = nullptr;
            g_gfxPsoVtable = nullptr;
            g_origLaunch = nullptr;
        }
        Log("[asyncwait] failed to patch QueueTask FScheduler::Launch call");
        return false;
    }
    g_psoInstalled = true;
    const auto rva = [&](const void* ptr) -> unsigned {
        return ptr ? static_cast<unsigned>(reinterpret_cast<const uint8_t*>(ptr) - game.base) : 0u;
    };
    Log("[asyncwait] PsoTaskNoBusyWait installed: call exe+0x%X (orig 0x%X), rtPsoVt exe+0x%X, gfxPsoVt exe+0x%X",
        rva(p.launchCallSite), rva(p.origLaunch), rva(p.rtPsoVtable), rva(p.gfxPsoVtable));

    // 4. Patch DxrAltarPutBack (exact-depth wait-scoped put-back inside Altar FTaskHandle::BusyWait).
    InstallDxrAltarPutBackSub(game);
    return true;
}

}  // namespace

bool InstallAsyncWorkNoBusyWait(bool beforeGameCode)
{
    if (g_skelInstalled && g_grassInstalled && g_psoInstalled) return true;
    if (!beforeGameCode) {
        Log("[asyncwait] start-up only (loaded late here): not installed");
        return false;
    }

    const GameModule& game = Game();
    DiscoveredAsyncWork d{};
    const char* why = "";
    if (!DiscoverAsyncWork(game, &d, &why)) {
        Log("[asyncwait] discovery failed (%s): not installed", why);
        return false;
    }

    // 1. Patch GrassBuildNoBusyWait atomically (1-byte Flags = DoNotRunInsideBusyWait on both ctor and StartBackgroundTask).
    const uint8_t flagVal = kDoNotRunInsideBusyWait;
    const rollback::PatchSite grassSites[2] = {
        rollback::PatchSite::MakeCode(d.grassCtorFlagsByte, &flagVal, 1),
        rollback::PatchSite::MakeCode(d.grassStartFlagsByte, &flagVal, 1),
    };
    const rollback::RollbackOutcome grassOutcome = rollback::ApplyPatchTransaction(
        grassSites, nullptr, {}, /*liveExposed=*/!beforeGameCode, "asyncwait");
    if (!grassOutcome.applied) {
        Log("[asyncwait] failed to patch FAsyncGrassTask flags bytes (allRestored=%d)",
            grassOutcome.allRestored ? 1 : 0);
        return false;
    }
    g_grassInstalled = true;

    // 2. Patch SkeletalMergeNoBusyWait (retarget 5-byte call at exe+0x36DB6CE to near-game jmp trampoline).
    uint8_t* const tramp = AllocNearGame(16);
    if (!tramp) {
        Log("[asyncwait] no near-game executable memory for SkeletalMergeNoBusyWait (GrassBuildNoBusyWait still active)");
        return true;
    }
    const int64_t delta = tramp - (d.skelCallSite + 5);
    const int32_t rel = static_cast<int32_t>(delta);
    if (delta != rel) {
        FreeOwnCode(tramp);
        Log("[asyncwait] SkeletalMerge trampoline out of rel32 range");
        return true;
    }
    const uint8_t jmp[6] = {0xFF, 0x25, 0, 0, 0, 0};
    const void* const hookPtr = reinterpret_cast<const void*>(&SkeletalMergeAsyncHook);
    memcpy(tramp, jmp, 6);
    memcpy(tramp + 6, &hookPtr, 8);
    if (!rollback::SealExecMemoryOrFree(tramp, 16, "asyncwait")) {
        return true;
    }

    g_threadPoolPtr = d.threadPoolPtr;
    g_origAsyncTask = reinterpret_cast<AsyncTaskFn>(d.skelOrigAsyncTask);
    const rollback::PatchSite skelSite = rollback::PatchSite::MakeCode(d.skelCallSite + 1, &rel, 4);
    const rollback::RollbackOutcome skelOutcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&skelSite, 1), tramp, {}, /*liveExposed=*/!beforeGameCode, "asyncwait");
    if (!skelOutcome.applied) {
        if (skelOutcome.canClearOriginals) {
            g_threadPoolPtr = nullptr;
            g_origAsyncTask = nullptr;
        }
        Log("[asyncwait] failed to patch SkeletalMerge dispatch call");
        return true;
    }
    g_skelInstalled = true;

    const auto rva = [&](const void* p) -> unsigned {
        return p ? static_cast<unsigned>(reinterpret_cast<const uint8_t*>(p) - game.base) : 0u;
    };
    Log("[asyncwait] AsyncWorkNoBusyWait installed: grassFlags exe+0x%X/0x%X, skelMergeCall exe+0x%X (orig 0x%X), GThreadPool exe+0x%X",
        rva(d.grassCtorFlagsByte), rva(d.grassStartFlagsByte), rva(d.skelCallSite), rva(d.skelOrigAsyncTask), rva(d.threadPoolPtr));

    // 3. Patch PsoTaskNoBusyWait (clear AllowBusyWaiting bit 62 on background RT/GFX PSO compile tasks).
    InstallPsoTaskNoBusyWaitSub(game);
    return true;
}

void LogAsyncWorkNoBusyWaitStats()
{
    if (!g_skelInstalled && !g_psoInstalled) return;
    const uint64_t disp = s_skelDispatched.exchange(0);
    const uint64_t exec = s_skelExecuted.exchange(0);
    const uint64_t abnd = s_skelAbandoned.exchange(0);
    const uint64_t fb = s_skelFallback.exchange(0);
    const uint64_t rtClr = s_rtPsoCleared.exchange(0);
    const uint64_t gfxClr = s_gfxPsoCleared.exchange(0);
    const uint64_t tagged = s_compileTasksTagged.exchange(0);
    const uint64_t scoped = s_altarWaitsScoped.exchange(0);
    const uint64_t putBack = s_dxrAltarPutBacks.exchange(0);
    const uint64_t nested = s_dxrNestedAllowed.exchange(0);
    if (!disp && !exec && !abnd && !fb && !rtClr && !gfxClr && !tagged && !scoped && !putBack && !nested) return;
    Log("[asyncwait] stats: skelMerge(dispatched %llu, executed %llu, abandoned %llu, fallback %llu) "
        "psoNoBusyWait(rt %llu, gfx %llu) dxrAltar(tagged %llu, scoped %llu, putBack %llu, nestedAllowed %llu)",
        static_cast<unsigned long long>(disp), static_cast<unsigned long long>(exec),
        static_cast<unsigned long long>(abnd), static_cast<unsigned long long>(fb),
        static_cast<unsigned long long>(rtClr), static_cast<unsigned long long>(gfxClr),
        static_cast<unsigned long long>(tagged), static_cast<unsigned long long>(scoped),
        static_cast<unsigned long long>(putBack), static_cast<unsigned long long>(nested));
}

// ---- Self-test entry points ----

bool AsyncWorkNoBusyWaitTestDiscover(const GameModule& game, uint32_t rvas[5], const char** why)
{
    DiscoveredAsyncWork d{};
    if (!DiscoverAsyncWork(game, &d, why)) return false;
    rvas[0] = static_cast<uint32_t>(d.grassCtorFlagsByte - game.base);
    rvas[1] = static_cast<uint32_t>(d.grassStartFlagsByte - game.base);
    rvas[2] = static_cast<uint32_t>(d.skelCallSite - game.base);
    rvas[3] = static_cast<uint32_t>(d.skelOrigAsyncTask - game.base);
    rvas[4] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(d.threadPoolPtr) - game.base);
    return true;
}

int AsyncWorkNoBusyWaitTestUnit()
{
    // Verify exact IQueuedWork vtable slot order, InternalData refcount release, TUniqueFunction move/invoke/destroy,
    // Abandon path, and null-GThreadPool fail-closed fallback.
    struct FakeInternalData {
        void** vtable;
        volatile long refCount;
        int dtorCalls;
        uint32_t dtorFlags;
        static void ScalarDtor(void* self, uint32_t flags)
        {
            auto* d = static_cast<FakeInternalData*>(self);
            ++d->dtorCalls;
            d->dtorFlags = flags;
        }
    };
    static void* kInternalVt[2] = {reinterpret_cast<void*>(&FakeInternalData::ScalarDtor), nullptr};

    struct FakeOwnedObj {
        void** vtable;
        int payload;
        int invoked;
        int destroyed;
        static void* GetAddr(void* self) { return &static_cast<FakeOwnedObj*>(self)->payload; }
        static void Destroy(void* self) { ++static_cast<FakeOwnedObj*>(self)->destroyed; }
    };
    static void* kOwnedVt[4] = {nullptr, reinterpret_cast<void*>(&FakeOwnedObj::GetAddr),
                                reinterpret_cast<void*>(&FakeOwnedObj::Destroy), nullptr};

    static int g_invokeSum = 0;
    auto callable = [](void* obj) {
        g_invokeSum += *static_cast<int*>(obj);
    };

    struct FakePool {
        void** vtable;
        UeQueuedWorkBase* lastWork = nullptr;
        uint8_t lastPrio = 0;
        uint8_t seenFlags = 0;
        int64_t seenMem = 0;
        const wchar_t* seenName = reinterpret_cast<const wchar_t*>(1);
        FakeInternalData* attachInternal = nullptr;
        static void AddQueuedWork(void* poolSelf, UeQueuedWorkBase* work, uint8_t prio)
        {
            auto* p = static_cast<FakePool*>(poolSelf);
            p->lastWork = work;
            p->lastPrio = prio;
            // Call through raw vtable slots exactly as GThreadPool::AddQueuedWork does!
            auto* const vt = *reinterpret_cast<void* const* const*>(work);
            using FlagsFn = uint8_t (*)(const void*);
            using MemFn = int64_t (*)(const void*);
            using NameFn = const wchar_t* (*)(const void*);
            p->seenFlags = reinterpret_cast<FlagsFn>(vt[2])(work);
            p->seenMem = reinterpret_cast<MemFn>(vt[3])(work);
            p->seenName = reinterpret_cast<NameFn>(vt[4])(work);
            if (p->attachInternal) {
                work->internalData = reinterpret_cast<uint8_t*>(p->attachInternal);
                InterlockedIncrement(&p->attachInternal->refCount);
            }
        }
    };
    static void* kPoolVt[4] = {nullptr, nullptr, reinterpret_cast<void*>(&FakePool::AddQueuedWork), nullptr};

    static int g_origFallbackCalls = 0;
    static uint32_t g_origFallbackEnum = 0;
    auto fakeOrig = [](uint32_t e, RawUniqueFunction*) {
        ++g_origFallbackCalls;
        g_origFallbackEnum = e;
    };

    int fail = 0;

    // Case 1: Heap-backed TUniqueFunction -> dispatched to GThreadPool -> DoThreadedWork via vtable[0] -> InternalData released!
    {
        FakeInternalData id{kInternalVt, 0, 0, 0};
        FakeOwnedObj obj{kOwnedVt, 42, 0, 0};
        FakePool pool{kPoolVt};
        pool.attachInternal = &id;
        void* poolPtr = &pool;

        RawUniqueFunction fn{};
        fn.callable = callable;
        fn.heapStorage = reinterpret_cast<uint8_t*>(&obj);
        g_invokeSum = 0;
        g_origFallbackCalls = 0;

        SkeletalMergeDispatchImpl(0x8FF, &fn, &poolPtr, fakeOrig);
        if (g_origFallbackCalls != 0 || !pool.lastWork || pool.lastPrio != 3) fail |= 1;
        if (pool.seenFlags != 1 || pool.seenMem != -1 || pool.seenName != nullptr) fail |= 2;
        if (fn.callable != nullptr || fn.heapStorage != nullptr) fail |= 4;  // moved-from cleared!
        if (id.refCount != 1 || id.dtorCalls != 0) fail |= 8;

        // Execute through raw vtable slot 0 (+0x00), exactly like exe+0x3909567!
        using DoWorkFn = void (*)(void*);
        auto* const vt = *reinterpret_cast<DoWorkFn* const*>(pool.lastWork);
        vt[0](pool.lastWork);
        if (g_invokeSum != 42 || obj.destroyed != 1) fail |= 16;
        if (id.refCount != 0 || id.dtorCalls != 1 || id.dtorFlags != 1) fail |= 32;
    }

    // Case 2: Inline-backed TUniqueFunction -> Abandon via vtable[1] -> destroyed without invoking, InternalData released!
    {
        FakeInternalData id{kInternalVt, 1, 0, 0};  // extra ref held by LowLevelTask lambda -> should drop 2->1 without dtor
        FakePool pool{kPoolVt};
        pool.attachInternal = &id;
        void* poolPtr = &pool;

        static int g_inlineDestroyed = 0;
        struct InlineStub {
            void** vtable;
            static void* GetAddr(void* s) { return s; }
            static void Destroy(void*) { ++g_inlineDestroyed; }
        };
        static void* kInlineVt[4] = {nullptr, reinterpret_cast<void*>(&InlineStub::GetAddr),
                                     reinterpret_cast<void*>(&InlineStub::Destroy), nullptr};

        RawUniqueFunction fn{};
        fn.callable = callable;
        fn.heapStorage = nullptr;
        *reinterpret_cast<void***>(fn.inlineStorage) = kInlineVt;
        g_invokeSum = 0;
        g_inlineDestroyed = 0;

        SkeletalMergeDispatchImpl(0x8FF, &fn, &poolPtr, fakeOrig);
        if (!pool.lastWork || id.refCount != 2) fail |= 64;

        using AbandonFn = void (*)(void*);
        auto* const vt = *reinterpret_cast<AbandonFn* const*>(pool.lastWork);
        vt[1](pool.lastWork);
        if (g_invokeSum != 0 || g_inlineDestroyed != 1 || id.refCount != 1 || id.dtorCalls != 0) fail |= 128;
    }

    // Case 3: Null GThreadPool -> fail-closed to stock AsyncTask with untouched RawUniqueFunction!
    {
        void* nullPool = nullptr;
        RawUniqueFunction fn{};
        fn.callable = callable;
        g_origFallbackCalls = 0;
        g_origFallbackEnum = 0;
        SkeletalMergeDispatchImpl(0x8FF, &fn, &nullPool, fakeOrig);
        if (g_origFallbackCalls != 1 || g_origFallbackEnum != 0x8FF || fn.callable != callable) fail |= 256;
    }

    return fail;
}

bool PsoTaskNoBusyWaitTestDiscover(const GameModule& game, uint32_t rvas[4], const char** why)
{
    DiscoveredPsoNoBusyWait p{};
    if (!DiscoverPsoTaskNoBusyWait(game, &p, why)) return false;
    rvas[0] = static_cast<uint32_t>(p.launchCallSite - game.base);
    rvas[1] = static_cast<uint32_t>(p.origLaunch - game.base);
    rvas[2] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(p.rtPsoVtable) - game.base);
    rvas[3] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(p.gfxPsoVtable) - game.base);
    return true;
}

int PsoTaskNoBusyWaitTestUnit()
{
    struct FakeGraphTask {
        const void* vtable;
        uint8_t lowLevelTask[0x40];  // PackedData at +0x38 within lowLevelTask (= +0x40 in FakeGraphTask)
    };
    static_assert(offsetof(FakeGraphTask, lowLevelTask) == 0x08, "LowLevelTask offset must be +0x08");

    static int s_calls = 0;
    static void* s_lastSched = nullptr;
    static void* s_lastTask = nullptr;
    static uint32_t s_lastPref = 0;
    static uint8_t s_lastWake = 0;
    static uint64_t s_seenPacked = 0;

    auto fakeLaunch = [](void* sched, void* task, uint32_t pref, uint8_t wake) {
        ++s_calls;
        s_lastSched = sched;
        s_lastTask = task;
        s_lastPref = pref;
        s_lastWake = wake;
        s_seenPacked = task ? *reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(task) + 0x38) : 0;
    };

    const int rtTag = 1, gfxTag = 2, otherTag = 3;
    int dummySched = 0;
    int fail = 0;

    auto makePacked = [](uint32_t pri, bool allowBusy, bool allowCancel, uint64_t lowBits) -> uint64_t {
        uint64_t v = lowBits & ((1ULL << 59) - 1ULL);
        v |= (static_cast<uint64_t>(pri & 7u) << 59);
        if (allowBusy) v |= (1ULL << 62);
        if (allowCancel) v |= (1ULL << 63);
        return v;
    };

    // Case 1: Background RT PSO (pri=3) -> bit 62 cleared, all other 63 bits preserved, args forwarded
    {
        FakeGraphTask t{&rtTag, {}};
        const uint64_t init = makePacked(3, true, true, 0x123456789ABCD02ULL);
        *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
        s_calls = 0;
        LaunchPsoNoBusyWaitImpl(&dummySched, t.lowLevelTask, 1u, 1u, &rtTag, &gfxTag, nullptr, 0ULL, fakeLaunch);
        if (s_calls != 1 || s_lastSched != &dummySched || s_lastTask != t.lowLevelTask || s_lastPref != 1u || s_lastWake != 1u)
            fail |= 1;
        if (s_seenPacked != (init & ~kAllowBusyWaitingBit)) fail |= 2;
    }

    // Case 2: Background GFX PSO (pri=2 BackgroundHigh and pri=4 BackgroundLow) -> bit 62 cleared
    for (uint32_t pri : {2u, 4u}) {
        FakeGraphTask t{&gfxTag, {}};
        const uint64_t init = makePacked(pri, true, true, 0x055555555555502ULL);
        *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
        LaunchPsoNoBusyWaitImpl(&dummySched, t.lowLevelTask, 0u, 0u, &rtTag, &gfxTag, nullptr, 0ULL, fakeLaunch);
        if (s_seenPacked != (init & ~kAllowBusyWaitingBit)) fail |= 4;
    }

    // Case 3: Foreground RT/GFX PSO (pri=0 High, pri=1 Normal) -> bit 62 PRESERVED
    for (uint32_t pri : {0u, 1u}) {
        for (const void* vt : {static_cast<const void*>(&rtTag), static_cast<const void*>(&gfxTag)}) {
            FakeGraphTask t{vt, {}};
            const uint64_t init = makePacked(pri, true, true, 0x0ABCDE012345602ULL);
            *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
            LaunchPsoNoBusyWaitImpl(&dummySched, t.lowLevelTask, 1u, 1u, &rtTag, &gfxTag, nullptr, 0ULL, fakeLaunch);
            if (s_seenPacked != init) fail |= 8;
        }
    }

    // Case 4: Unrelated GraphTask (pri=3) -> bit 62 PRESERVED
    {
        FakeGraphTask t{&otherTag, {}};
        const uint64_t init = makePacked(3, true, true, 0x0FEDCBA98765402ULL);
        *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
        LaunchPsoNoBusyWaitImpl(&dummySched, t.lowLevelTask, 1u, 1u, &rtTag, &gfxTag, nullptr, 0ULL, fakeLaunch);
        if (s_seenPacked != init) fail |= 16;
    }

    // Case 5: Null task passthrough
    {
        s_calls = 0;
        LaunchPsoNoBusyWaitImpl(&dummySched, nullptr, 0u, 1u, &rtTag, &gfxTag, nullptr, 0ULL, fakeLaunch);
        if (s_calls != 1 || s_lastTask != nullptr || s_lastWake != 1u) fail |= 32;
    }

    return fail;
}

bool DxrAltarPutBackTestDiscover(const GameModule& game, DxrAltarPutBackInfo* out, const char** why)
{
    if (!out) return false;
    *out = {};
    DiscoveredDxrAltarPutBack d{};
    if (!DiscoverDxrAltarPutBack(game, &d, why)) return false;
    out->dxrColVtableRva = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(d.dxrColVtable) - game.base);
    out->altarBusyWaitCallRva = static_cast<uint32_t>(d.altarBusyWaitCallSite - game.base);
    out->busyWaitInternalRva = static_cast<uint32_t>(d.origBusyWaitInternal - game.base);
    out->busyWaitTlsIncRva = static_cast<uint32_t>(d.busyWaitTlsIncInsn - game.base);
    out->exeTlsIndexRva = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(d.exeTlsIndexPtr) - game.base);
    out->busyWaitDepthTlsOff = d.busyWaitDepthTlsOff;
    out->enqueueRva = static_cast<uint32_t>(d.enqueueTarget - game.base);
    for (size_t i = 0; i < kDequeueSiteCount; ++i)
        out->dequeueSiteRvas[i] = static_cast<uint32_t>(d.dequeueSites[i] - game.base);
    return true;
}

uint8_t* DxrAltarPutBackTestCreateStub(uint64_t* encodedTagOut)
{
    uint64_t encoded = 0;
    if (!EncodeCompileTagField(&encoded)) return nullptr;
    uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
    if (!mem) return nullptr;
    bool unwindAdded = false;
    if (!EmitDequeueFilterStubRegion(mem, encoded, false, rollback::RollbackOps{}, &unwindAdded, nullptr)) {
        FreeOwnCode(mem);
        return nullptr;
    }
    if (encodedTagOut) *encodedTagOut = encoded;
    return mem;
}

void DxrAltarPutBackTestDestroyStub(uint8_t* mem)
{
    if (!mem) return;
    if (RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff)) != FALSE) {
        FreeOwnCode(mem);
    }
}

void DxrAltarPutBackTestSetState(const uint32_t* mockDepthPtr, uint32_t altarWaitDepth)
{
    g_testSchedulerDepthPtr = mockDepthPtr;
    g_tlsAltarWaitDepth = altarWaitDepth;
}

uint64_t DxrAltarPutBackTestPutBackCount()
{
    return s_dxrAltarPutBacks.load(std::memory_order_relaxed);
}

const uint8_t* DxrAltarPutBackTestInstalledStub(uint8_t** scopeTrampOut)
{
    if (!g_dxrAltarInstalled || !g_dxrStubRegion) {
        if (scopeTrampOut) *scopeTrampOut = nullptr;
        return nullptr;
    }
    if (scopeTrampOut) *scopeTrampOut = g_dxrStubRegion + kDxrScopeTrampOff;
    return g_dxrStubRegion;
}

uint64_t DxrAltarPutBackTestTagAndScopeUnit()
{
    uint64_t fail = 0;
    uint64_t encodedTag = 0;
    if (!EncodeCompileTagField(&encodedTag)) return 1ULL;

    // Verify tag round-trips cleanly to a valid NUL-terminated L"TaskGraphTask".
    const auto* const decodedName = reinterpret_cast<const wchar_t*>(static_cast<uintptr_t>(encodedTag >> 6));
    if (decodedName != g_taggedCompileName || wcscmp(decodedName, L"TaskGraphTask") != 0) fail |= (1ULL << 1);

    struct FakeGraphTask {
        const void* vtable;
        uint8_t lowLevelTask[0x40];
    };
    static uint64_t s_seenPacked = 0;
    auto fakeLaunch = [](void*, void* task, uint32_t, uint8_t) {
        s_seenPacked = task ? *reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(task) + 0x38) : 0;
    };
    auto makePacked = [](uint32_t pri, bool allowBusy, bool allowCancel, uint64_t namePtr, uint8_t stateBits) -> uint64_t {
        uint64_t v = static_cast<uint64_t>(stateBits & 0x3Fu);
        v |= (namePtr & kPackedDebugNameValueMask) << 6;
        v |= (static_cast<uint64_t>(pri & 7u) << 59);
        if (allowBusy) v |= (1ULL << 62);
        if (allowCancel) v |= (1ULL << 63);
        return v;
    };

    const int rtTag = 1, gfxTag = 2, dxrTag = 3, otherTag = 4;
    const wchar_t origName[] = L"TaskGraphTask";
    const uint64_t origNameAddr = reinterpret_cast<uintptr_t>(origName);
    int sched = 0;

    // Part 1a: DXR collection (0x725E170) at pri=0 (0x6FF) -> debug-name replaced with tag; pri, bit 62, bit 63, state UNCHANGED!
    {
        FakeGraphTask t{&dxrTag, {}};
        const uint64_t init = makePacked(0, true, true, origNameAddr, 0x02);
        *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
        LaunchPsoNoBusyWaitImpl(&sched, t.lowLevelTask, 1u, 1u, &rtTag, &gfxTag, &dxrTag, encodedTag, fakeLaunch);
        const uint64_t expected = (init & ~kPackedDebugNameFieldMask) | encodedTag;
        if (s_seenPacked != expected) fail |= (1ULL << 2);
        if ((s_seenPacked & kAllowBusyWaitingBit) == 0 || ((s_seenPacked >> 59) & 7u) != 0u || (s_seenPacked & 0x3Fu) != 0x02u)
            fail |= (1ULL << 3);
    }

    // Part 1b: Background RT PSO (pri=3) -> bit 62 cleared AND debug-name tagged!
    {
        FakeGraphTask t{&rtTag, {}};
        const uint64_t init = makePacked(3, true, true, origNameAddr, 0x02);
        *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
        LaunchPsoNoBusyWaitImpl(&sched, t.lowLevelTask, 1u, 1u, &rtTag, &gfxTag, &dxrTag, encodedTag, fakeLaunch);
        const uint64_t expected = ((init & ~kAllowBusyWaitingBit) & ~kPackedDebugNameFieldMask) | encodedTag;
        if (s_seenPacked != expected) fail |= (1ULL << 4);
    }

    // Part 1c: Foreground GFX PSO (pri=1) -> bit 62 PRESERVED AND debug-name tagged!
    {
        FakeGraphTask t{&gfxTag, {}};
        const uint64_t init = makePacked(1, true, true, origNameAddr, 0x02);
        *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
        LaunchPsoNoBusyWaitImpl(&sched, t.lowLevelTask, 1u, 1u, &rtTag, &gfxTag, &dxrTag, encodedTag, fakeLaunch);
        const uint64_t expected = (init & ~kPackedDebugNameFieldMask) | encodedTag;
        if (s_seenPacked != expected || (s_seenPacked & kAllowBusyWaitingBit) == 0) fail |= (1ULL << 5);
    }

    // Part 1d: Unrelated task -> 100% untouched!
    {
        FakeGraphTask t{&otherTag, {}};
        const uint64_t init = makePacked(0, true, true, origNameAddr, 0x02);
        *reinterpret_cast<uint64_t*>(t.lowLevelTask + 0x38) = init;
        LaunchPsoNoBusyWaitImpl(&sched, t.lowLevelTask, 1u, 1u, &rtTag, &gfxTag, &dxrTag, encodedTag, fakeLaunch);
        if (s_seenPacked != init) fail |= (1ULL << 6);
    }

    // Part 2: AltarBusyWaitScopeImpl exact-depth & nested-scope invariants (including null-TLS fail-open).
    {
        static uint32_t s_mockDepth = 0;
        static uint32_t s_seenOuterTarget = 0, s_seenInnerTarget = 0, s_seenAfterInnerTarget = 0;
        static uint64_t s_outerRes = 0, s_nestedNonAltarRes = 0, s_nestedAltarRes = 0;
        static uint64_t s_taggedWord = 0;
        s_taggedWord = makePacked(0, true, true, reinterpret_cast<uintptr_t>(g_taggedCompileName), 0x02);

        auto outerBusyWait = [](void* sc, void* cd, uint8_t pb) {
            ++s_mockDepth;  // 0 -> 1
            s_seenOuterTarget = g_tlsAltarWaitDepth;
            s_outerRes = DequeueFilterSlowPath(s_taggedWord);  // curDepth==1 == targetDepth==1 -> cleared!

            // Simulate a task run inside the Altar wait entering a NON-Altar BusyWaitInternal (depth 1 -> 2):
            ++s_mockDepth;
            s_nestedNonAltarRes = DequeueFilterSlowPath(s_taggedWord);  // curDepth==2 != targetDepth==1 -> PRESERVED!
            --s_mockDepth;

            // Simulate a nested Altar FTaskHandle::BusyWait (depth 1 -> 2, target 1 -> 2 -> restored to 1):
            AltarBusyWaitScopeImpl(sc, cd, pb, +[](void*, void*, uint8_t) {
                ++s_mockDepth;
                s_seenInnerTarget = g_tlsAltarWaitDepth;
                s_nestedAltarRes = DequeueFilterSlowPath(s_taggedWord);
                --s_mockDepth;
            });
            s_seenAfterInnerTarget = g_tlsAltarWaitDepth;
            --s_mockDepth;
        };

        const uint32_t* const savedPtr = g_testSchedulerDepthPtr;
        const uint32_t savedTls = g_tlsAltarWaitDepth;
        s_mockDepth = 0;
        g_testSchedulerDepthPtr = &s_mockDepth;
        g_tlsAltarWaitDepth = 0;

        int fakeCond = 0;
        AltarBusyWaitScopeImpl(&sched, &fakeCond, 0u, outerBusyWait);

        if (s_seenOuterTarget != 1u || s_seenInnerTarget != 2u || s_seenAfterInnerTarget != 1u || g_tlsAltarWaitDepth != 0u)
            fail |= (1ULL << 7);
        if (s_outerRes != (s_taggedWord & ~kAllowBusyWaitingBit)) fail |= (1ULL << 8);
        if (s_nestedNonAltarRes != s_taggedWord) fail |= (1ULL << 9);
        if (s_nestedAltarRes != (s_taggedWord & ~kAllowBusyWaitingBit)) fail |= (1ULL << 10);

        // Fail-open when scheduler TLS is unavailable (nullptr): must forward directly without altering g_tlsAltarWaitDepth.
        static int s_nullTlsCalls = 0;
        static uint8_t s_nullTlsPermitBg = 0;
        const uint32_t* const savedIdx = g_exeTlsIndexPtr;
        const int savedComp = g_testCompanionBwOverride;
        g_testCompanionBwOverride = 1;
        g_testSchedulerDepthPtr = nullptr;
        g_exeTlsIndexPtr = nullptr;
        s_nullTlsCalls = 0;
        s_nullTlsPermitBg = 0;
        AltarBusyWaitScopeImpl(&sched, &fakeCond, 1u, +[](void*, void*, uint8_t pb) {
            ++s_nullTlsCalls;
            s_nullTlsPermitBg = pb;
            if (g_tlsAltarWaitDepth != 0u) s_nullTlsCalls += 100;
        });
        if (s_nullTlsCalls != 1 || s_nullTlsPermitBg != 1u || g_tlsAltarWaitDepth != 0u) fail |= (1ULL << 11);

        g_testCompanionBwOverride = savedComp;
        g_exeTlsIndexPtr = savedIdx;
        g_testSchedulerDepthPtr = savedPtr;
        g_tlsAltarWaitDepth = savedTls;
    }

    return fail;
}

namespace {

bool RunCatchingSehCode(DWORD expectedCode, void (*fn)())
{
    __try {
        fn();
        return false;
    } __except (GetExceptionCode() == expectedCode ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return true;
    }
}

}  // namespace

uint32_t DxrAltarPutBackTestInstallHardening()
{
    uint64_t encodedTag = 0;
    if (!EncodeCompileTagField(&encodedTag)) return 0x80000000u;

    // Save live globals so this synthetic test never perturbs production/install state.
    const BusyWaitInternalFn savedOrig = g_origBusyWaitInternal;
    const uint32_t* const savedTlsIdx = g_exeTlsIndexPtr;
    const uint32_t savedDepthOff = g_busyWaitDepthTlsOff;

    struct MockOpsCtx {
        uint8_t* sitePtr[5] = {};
        size_t siteLen[5] = {4u, kDequeuePatchLen, kDequeuePatchLen, kDequeuePatchLen, kDequeuePatchLen};
        uint8_t origBytes[5][kDequeuePatchLen] = {};
        bool failAddFnTable = false;
        bool failDelFnTable = false;
        bool failProtect = false;
        bool failFlush = false;
        int failPatchSite = -1;
        bool partialWriteOnFail = false;
        int failRestoreSite = -1;
        bool silentNoOpRestore = false;
        bool realAddCalled = false;
        uint8_t* expectedMem = nullptr;
        int writeCalls = 0;
        int addCalls = 0;
        int delCalls = 0;
        int freeCalls = 0;
        int tornCalls = 0;
    };
    static MockOpsCtx s_ctx;

    auto mockProt = [](void* a, size_t sz, DWORD p, DWORD* old) -> BOOL {
        if (s_ctx.failProtect) return FALSE;
        return VirtualProtect(a, sz, p, old);
    };
    auto mockFlush = [](HANDLE h, const void* a, size_t sz) -> BOOL {
        if (s_ctx.failFlush) return FALSE;
        return FlushInstructionCache(h, a, sz);
    };
    auto mockTorn = [](const char*, const void*, size_t, void*) {
        ++s_ctx.tornCalls;
    };

    auto mockAdd = [](PRUNTIME_FUNCTION rf, DWORD cnt, DWORD64 base) -> BOOLEAN {
        ++s_ctx.addCalls;
        if (s_ctx.failAddFnTable) return FALSE;
        const BOOLEAN ok = RtlAddFunctionTable(rf, cnt, base);
        if (ok) s_ctx.realAddCalled = true;
        return ok;
    };
    auto mockDel = [](PRUNTIME_FUNCTION rf) -> BOOLEAN {
        ++s_ctx.delCalls;
        if (s_ctx.failDelFnTable) return FALSE;
        const BOOLEAN ok = RtlDeleteFunctionTable(rf);
        if (ok) s_ctx.realAddCalled = false;
        return ok;
    };
    auto mockFree = [](void* base) -> BOOL {
        if (base == s_ctx.expectedMem) ++s_ctx.freeCalls;
        return FreeOwnCode(base);
    };
    auto mockWrite = [](void* at, std::span<const uint8_t> bytes) -> bool {
        ++s_ctx.writeCalls;
        size_t idx = 5;
        for (size_t i = 0; i < 5; ++i) {
            if (s_ctx.sitePtr[i] == at && s_ctx.siteLen[i] == bytes.size()) {
                idx = i;
                break;
            }
        }
        if (idx >= 5) return false;
        const bool isRestore = (memcmp(bytes.data(), s_ctx.origBytes[idx], s_ctx.siteLen[idx]) == 0);
        if (!isRestore) {
            if (static_cast<int>(idx) == s_ctx.failPatchSite) {
                if (s_ctx.partialWriteOnFail && bytes.size() >= 3) {
                    memcpy(at, bytes.data(), 3);  // simulate partial write before fault
                }
                return false;
            }
            memcpy(at, bytes.data(), bytes.size());
            return true;
        }
        if (static_cast<int>(idx) == s_ctx.failRestoreSite) return false;
        if (s_ctx.silentNoOpRestore) return true;  // returns true without restoring bytes -> memcmp must catch
        memcpy(at, bytes.data(), bytes.size());
        return true;
    };

    static const uint8_t kStockScope[4] = {0x7D, 0x1F, 0xF6, 0xFF};
    static const uint8_t kStockDeq[kDequeuePatchLen] = {0x48, 0x8B, 0x45, 0x38, 0x48, 0x8B, 0xC8};
    static uint32_t s_dummyTlsIdx = 7;
    uint8_t* const dummyOrigFn = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(0x140DBB620ull));
    const int32_t scopeRel = 0x123456;
    const int32_t deqRels[kDequeueSiteCount] = {0x1111, 0x2222, 0x3333, 0x4444};

    uint8_t fakeScope[4] = {};
    uint8_t fakeDeq[kDequeueSiteCount][kDequeuePatchLen] = {};
    uint8_t* deqPtrs[kDequeueSiteCount] = {fakeDeq[0], fakeDeq[1], fakeDeq[2], fakeDeq[3]};

    auto setupCase = [&](uint8_t* mem) {
        memcpy(fakeScope, kStockScope, 4);
        for (size_t i = 0; i < kDequeueSiteCount; ++i) memcpy(fakeDeq[i], kStockDeq, kDequeuePatchLen);
        s_ctx = MockOpsCtx{};
        s_ctx.sitePtr[0] = fakeScope;
        memcpy(s_ctx.origBytes[0], kStockScope, 4);
        for (size_t i = 0; i < kDequeueSiteCount; ++i) {
            s_ctx.sitePtr[1 + i] = fakeDeq[i];
            memcpy(s_ctx.origBytes[1 + i], kStockDeq, kDequeuePatchLen);
        }
        s_ctx.expectedMem = mem;
        g_origBusyWaitInternal = nullptr;
        g_exeTlsIndexPtr = nullptr;
        g_busyWaitDepthTlsOff = 0;
    };
    auto allStock = [&]() -> bool {
        if (memcmp(fakeScope, kStockScope, 4) != 0) return false;
        for (size_t i = 0; i < kDequeueSiteCount; ++i)
            if (memcmp(fakeDeq[i], kStockDeq, kDequeuePatchLen) != 0) return false;
        return true;
    };
    auto targetsIntact = [&]() -> bool {
        return g_origBusyWaitInternal == reinterpret_cast<BusyWaitInternalFn>(dummyOrigFn) &&
               g_exeTlsIndexPtr == &s_dummyTlsIdx && g_busyWaitDepthTlsOff == 0x3Cu;
    };
    auto targetsCleared = [&]() -> bool {
        return g_origBusyWaitInternal == nullptr && g_exeTlsIndexPtr == nullptr && g_busyWaitDepthTlsOff == 0u;
    };

    uint32_t failMask = 0;
    const DxrInstallOps ops{mockWrite, mockAdd, mockDel, mockFree, mockProt, mockFlush, mockTorn};

    // Case 1: RtlAddFunctionTable returns FALSE -> aborts BEFORE any EXE write, frees stub, leaves all 5 sites stock!
    {
        uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
        if (!mem) return 0x40000000u;
        setupCase(mem);
        s_ctx.failAddFnTable = true;
        const DxrPatchOutcome r = InstallDxrAltarPutBackCore(
            mem, encodedTag, fakeScope, scopeRel, deqPtrs, deqRels, dummyOrigFn, &s_dummyTlsIdx, 0x3Cu, ops);
        if (r.installed || !r.emitFailed || !r.unwindAddFailed || s_ctx.writeCalls != 0 || !allStock() ||
            s_ctx.addCalls != 1 || s_ctx.delCalls != 0 || s_ctx.freeCalls != 1 || !targetsCleared()) {
            failMask |= 1u;
        }
        if (s_ctx.freeCalls == 0) FreeOwnCode(mem);
    }

    // Case 2: Partial write failure at dequeue site 2 (index 3) + clean restore + RtlDeleteFunctionTable TRUE ->
    //         all 5 sites proven stock, unwind deregistered, pointers cleared, stub freed.
    {
        uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
        if (!mem) return 0x40000000u;
        setupCase(mem);
        s_ctx.failPatchSite = 3;
        s_ctx.partialWriteOnFail = true;
        const DxrPatchOutcome r = InstallDxrAltarPutBackCore(
            mem, encodedTag, fakeScope, scopeRel, deqPtrs, deqRels, dummyOrigFn, &s_dummyTlsIdx, 0x3Cu, ops);
        if (r.installed || r.emitFailed || !r.rollbackComplete || r.failedSite != 3 || r.unrestoredSites != 0 ||
            r.unwindDeleteFailed || s_ctx.tornCalls != 0 || !allStock() || s_ctx.delCalls != 1 || s_ctx.freeCalls != 1 ||
            !targetsCleared()) {
            failMask |= 2u;
        }
        if (s_ctx.realAddCalled) RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff));
        if (s_ctx.freeCalls == 0) FreeOwnCode(mem);
    }

    // Case 3: Write fails at index 3 + restore FAILS at index 1 -> incomplete rollback:
    //         unwind table stays registered & lookupable, stub NOT freed, original pointers stay intact!
    {
        uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
        if (!mem) return 0x40000000u;
        setupCase(mem);
        s_ctx.failPatchSite = 3;
        s_ctx.partialWriteOnFail = true;
        s_ctx.failRestoreSite = 1;
        const DxrPatchOutcome r = InstallDxrAltarPutBackCore(
            mem, encodedTag, fakeScope, scopeRel, deqPtrs, deqRels, dummyOrigFn, &s_dummyTlsIdx, 0x3Cu, ops);
        DWORD64 imgBase = 0;
        const PRUNTIME_FUNCTION rfLive = RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(mem + 0x78), &imgBase, nullptr);
        const bool site1StillPatched = (memcmp(fakeDeq[0], kStockDeq, kDequeuePatchLen) != 0);
        const bool site3Restored = (memcmp(fakeDeq[2], kStockDeq, kDequeuePatchLen) == 0);
        if (r.installed || r.rollbackComplete || r.failedSite != 3 || r.unrestoredSites != 1 || s_ctx.tornCalls != 0 ||
            !site1StillPatched || !site3Restored || s_ctx.delCalls != 0 || s_ctx.freeCalls != 0 ||
            !targetsIntact() || rfLive == nullptr || imgBase != reinterpret_cast<DWORD64>(mem)) {
            failMask |= 4u;
        }
        // Clean up temporary test stub now that assertions proved it stayed alive.
        if (s_ctx.realAddCalled) RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff));
        if (s_ctx.freeCalls == 0) FreeOwnCode(mem);
    }

    // Case 4: All sites restored cleanly, but RtlDeleteFunctionTable returns FALSE ->
    //         stub memory & original pointers MUST stay alive (backing storage for unwind entry cannot be freed)!
    {
        uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
        if (!mem) return 0x40000000u;
        setupCase(mem);
        s_ctx.failPatchSite = 2;
        s_ctx.failDelFnTable = true;
        const DxrPatchOutcome r = InstallDxrAltarPutBackCore(
            mem, encodedTag, fakeScope, scopeRel, deqPtrs, deqRels, dummyOrigFn, &s_dummyTlsIdx, 0x3Cu, ops);
        if (r.installed || r.rollbackComplete || !r.unwindDeleteFailed || r.unrestoredSites != 0 ||
            s_ctx.tornCalls != 0 || !allStock() || s_ctx.delCalls != 1 || s_ctx.freeCalls != 0 || !targetsIntact()) {
            failMask |= 8u;
        }
        if (s_ctx.realAddCalled) RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff));
        if (s_ctx.freeCalls == 0) FreeOwnCode(mem);
    }

    // Case 5: Silent no-op restore returns TRUE without actually restoring bytes -> memcmp catches it!
    {
        uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
        if (!mem) return 0x40000000u;
        setupCase(mem);
        s_ctx.failPatchSite = 2;
        s_ctx.silentNoOpRestore = true;
        const DxrPatchOutcome r = InstallDxrAltarPutBackCore(
            mem, encodedTag, fakeScope, scopeRel, deqPtrs, deqRels, dummyOrigFn, &s_dummyTlsIdx, 0x3Cu, ops);
        if (r.installed || r.rollbackComplete || r.unrestoredSites != 2 || s_ctx.tornCalls != 0 ||
            s_ctx.delCalls != 0 || s_ctx.freeCalls != 0 || !targetsIntact()) {
            failMask |= 16u;
        }
        if (s_ctx.realAddCalled) RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff));
        if (s_ctx.freeCalls == 0) FreeOwnCode(mem);
    }

    // Case 6: Partial write + failed restore on the SAME site -> triggers onTornInstruction and retains stub/unwind/targets!
    {
        uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
        if (!mem) return 0x40000000u;
        setupCase(mem);
        s_ctx.failPatchSite = 3;
        s_ctx.partialWriteOnFail = true;
        s_ctx.failRestoreSite = 3;
        const DxrPatchOutcome r = InstallDxrAltarPutBackCore(
            mem, encodedTag, fakeScope, scopeRel, deqPtrs, deqRels, dummyOrigFn, &s_dummyTlsIdx, 0x3Cu, ops);
        if (r.installed || r.rollbackComplete || !r.tornInstruction || r.unrestoredSites != 1 || s_ctx.tornCalls != 1 ||
            s_ctx.delCalls != 0 || s_ctx.freeCalls != 0 || !targetsIntact()) {
            failMask |= 32u;
        }
        if (s_ctx.realAddCalled) RtlDeleteFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(mem + kDxrStubRuntimeFnOff));
        if (s_ctx.freeCalls == 0) FreeOwnCode(mem);
    }

    // Case 7: VirtualProtect(RX) or FlushInstructionCache failure aborts before unwind registration or any EXE write!
    for (int mode = 0; mode < 2; ++mode) {
        uint8_t* const mem = AllocNearGame(kDxrStubRegionSize);
        if (!mem) return 0x40000000u;
        setupCase(mem);
        s_ctx.failProtect = (mode == 0);
        s_ctx.failFlush = (mode == 1);
        const DxrPatchOutcome r = InstallDxrAltarPutBackCore(
            mem, encodedTag, fakeScope, scopeRel, deqPtrs, deqRels, dummyOrigFn, &s_dummyTlsIdx, 0x3Cu, ops);
        if (r.installed || !r.emitFailed || r.unwindAddFailed || s_ctx.addCalls != 0 || s_ctx.writeCalls != 0 ||
            s_ctx.freeCalls != 1 || !allStock() || !targetsCleared()) {
            failMask |= 64u;
        }
        if (s_ctx.freeCalls == 0) FreeOwnCode(mem);
    }

    g_origBusyWaitInternal = savedOrig;
    g_exeTlsIndexPtr = savedTlsIdx;
    g_busyWaitDepthTlsOff = savedDepthOff;
    return failMask;
}

uint32_t DxrAltarPutBackTestScopeHardening()
{
    uint32_t failMask = 0;
    uint64_t encodedTag = 0;
    if (!EncodeCompileTagField(&encodedTag)) return 0x80000000u;

    const uint32_t* const savedPtr = g_testSchedulerDepthPtr;
    const uint32_t savedTls = g_tlsAltarWaitDepth;
    const int savedComp = g_testCompanionBwOverride;

    static uint32_t s_depth = 0;
    static uint32_t s_seenOuter = 0;
    static uint32_t s_seenInner = 0;
    static uint32_t s_seenAfterInner = 0;
    static uint64_t s_taggedWord = 0;
    s_taggedWord = (0x02ULL) | encodedTag | kAllowBusyWaitingBit | (1ULL << 63);
    g_testSchedulerDepthPtr = &s_depth;
    g_testCompanionBwOverride = 1;

    // Case 1 (SEH outer unwind): RaiseException inside origFn MUST still restore g_tlsAltarWaitDepth to 0!
    {
        s_depth = 0;
        g_tlsAltarWaitDepth = 0;
        s_seenOuter = 0;
        const bool caught = RunCatchingSehCode(0xE000A17Au, +[]() {
            int dummy = 0;
            AltarBusyWaitScopeImpl(&dummy, &dummy, 0u, +[](void*, void*, uint8_t) {
                ++s_depth;
                s_seenOuter = g_tlsAltarWaitDepth;
                RaiseException(0xE000A17Au, 0, 0, nullptr);
            });
        });
        if (!caught || s_seenOuter != 1u || g_tlsAltarWaitDepth != 0u) failMask |= 1u;
    }

    // Case 2 (SEH nested Altar unwind): inner RaiseException restores target 2 -> 1; outer exit restores 1 -> 0!
    {
        s_depth = 0;
        g_tlsAltarWaitDepth = 0;
        s_seenOuter = 0;
        s_seenInner = 0;
        s_seenAfterInner = 0;
        static bool s_innerCaught = false;
        s_innerCaught = false;
        int dummy = 0;
        AltarBusyWaitScopeImpl(&dummy, &dummy, 0u, +[](void* sc, void* cd, uint8_t pb) {
            ++s_depth;  // 0 -> 1
            s_seenOuter = g_tlsAltarWaitDepth;
            static void* s_sc = nullptr;
            static void* s_cd = nullptr;
            static uint8_t s_pb = 0;
            s_sc = sc;
            s_cd = cd;
            s_pb = pb;
            s_innerCaught = RunCatchingSehCode(0xE000A17Bu, +[]() {
                AltarBusyWaitScopeImpl(s_sc, s_cd, s_pb, +[](void*, void*, uint8_t) {
                    ++s_depth;  // 1 -> 2
                    s_seenInner = g_tlsAltarWaitDepth;
                    --s_depth;
                    RaiseException(0xE000A17Bu, 0, 0, nullptr);
                });
            });
            s_seenAfterInner = g_tlsAltarWaitDepth;
            --s_depth;
        });
        if (!s_innerCaught || s_seenOuter != 1u || s_seenInner != 2u || s_seenAfterInner != 1u || g_tlsAltarWaitDepth != 0u) {
            failMask |= 2u;
        }
    }

    // Case 3 (C++ exception outer & nested unwind): throw restores nested 2 -> 1 and outer 1 -> 0!
    {
        s_depth = 0;
        g_tlsAltarWaitDepth = 0;
        s_seenOuter = 0;
        s_seenInner = 0;
        s_seenAfterInner = 0;
        bool outerCaught = false;
        try {
            int dummy = 0;
            AltarBusyWaitScopeImpl(&dummy, &dummy, 0u, +[](void* sc, void* cd, uint8_t pb) {
                ++s_depth;  // 0 -> 1
                s_seenOuter = g_tlsAltarWaitDepth;
                try {
                    AltarBusyWaitScopeImpl(sc, cd, pb, +[](void*, void*, uint8_t) {
                        ++s_depth;  // 1 -> 2
                        s_seenInner = g_tlsAltarWaitDepth;
                        --s_depth;
                        throw 77;
                    });
                } catch (int v) {
                    if (v == 77) s_seenAfterInner = g_tlsAltarWaitDepth;
                }
                --s_depth;
                throw 88;
            });
        } catch (int v) {
            outerCaught = (v == 88);
        }
        if (!outerCaught || s_seenOuter != 1u || s_seenInner != 2u || s_seenAfterInner != 1u || g_tlsAltarWaitDepth != 0u) {
            failMask |= 4u;
        }
    }

    // Case 4 (companion BusyWaitFlagCheck disabled vs enabled):
    //   disabled -> scope stays dormant (g_tlsAltarWaitDepth==0) AND DequeueFilterSlowPath preserves bit 62 even if armed;
    //   enabled  -> scope arms g_tlsAltarWaitDepth==1 AND DequeueFilterSlowPath clears bit 62.
    {
        s_depth = 0;
        g_tlsAltarWaitDepth = 0;
        static uint32_t s_depthOff = 99;
        static uint64_t s_resOff = 0;
        static uint64_t s_resMidToggleOff = 0;
        static uint32_t s_depthOn = 0;
        static uint64_t s_resOn = 0;
        int dummy = 0;

        g_testCompanionBwOverride = 0;
        AltarBusyWaitScopeImpl(&dummy, &dummy, 0u, +[](void*, void*, uint8_t) {
            ++s_depth;
            s_depthOff = g_tlsAltarWaitDepth;
            s_resOff = DequeueFilterSlowPath(s_taggedWord);
            --s_depth;
        });
        // Mid-wait toggle off simulation: even if targetDepth was armed, DequeueFilterSlowPath respects disabled companion!
        s_depth = 1;
        g_tlsAltarWaitDepth = 1;
        s_resMidToggleOff = DequeueFilterSlowPath(s_taggedWord);
        g_tlsAltarWaitDepth = 0;
        s_depth = 0;

        g_testCompanionBwOverride = 1;
        AltarBusyWaitScopeImpl(&dummy, &dummy, 0u, +[](void*, void*, uint8_t) {
            ++s_depth;
            s_depthOn = g_tlsAltarWaitDepth;
            s_resOn = DequeueFilterSlowPath(s_taggedWord);
            --s_depth;
        });
        if (s_depthOff != 0u || s_resOff != s_taggedWord || s_resMidToggleOff != s_taggedWord ||
            s_depthOn != 1u || s_resOn != (s_taggedWord & ~kAllowBusyWaitingBit) || g_tlsAltarWaitDepth != 0u) {
            failMask |= 8u;
        }
    }

    // Case 5 (worker progress on tagged dependency + nested non-Altar wait progress under worker saturation):
    {
        g_testCompanionBwOverride = 1;
        s_depth = 0;
        g_tlsAltarWaitDepth = 0;

        struct WorkerCtx {
            std::atomic<bool> waiterPutBack{false};
            std::atomic<bool> workerDone{false};
            std::atomic<bool> workerSawPermit{false};
            uint64_t taggedWord = 0;
        };
        static WorkerCtx s_wctx;
        s_wctx.waiterPutBack.store(false, std::memory_order_relaxed);
        s_wctx.workerDone.store(false, std::memory_order_relaxed);
        s_wctx.workerSawPermit.store(false, std::memory_order_relaxed);
        s_wctx.taggedWord = s_taggedWord;

        HANDLE hThread = CreateThread(
            nullptr, 0,
            +[](LPVOID) -> DWORD {
                // Unscoped worker thread (g_tlsAltarWaitDepth == 0 on this thread): waits until waiter puts back,
                // then dequeues the exact same tagged task and verifies bit 62 is PRESERVED so worker makes progress!
                while (!s_wctx.waiterPutBack.load(std::memory_order_acquire)) Sleep(0);
                const uint64_t res = DequeueFilterSlowPath(s_wctx.taggedWord);
                s_wctx.workerSawPermit.store((res & kAllowBusyWaitingBit) != 0 && res == s_wctx.taggedWord,
                                             std::memory_order_release);
                s_wctx.workerDone.store(true, std::memory_order_release);
                return 0;
            },
            nullptr, 0, nullptr);

        static bool s_waiterSawCleared = false;
        static bool s_nestedSatAllowed = false;
        s_waiterSawCleared = false;
        s_nestedSatAllowed = false;
        const uint64_t nestedBefore = s_dxrNestedAllowed.load(std::memory_order_relaxed);

        bool threadJoined = false;
        if (!hThread) {
            failMask |= 16u;
        } else {
            int dummy = 0;
            AltarBusyWaitScopeImpl(&dummy, &dummy, 0u, +[](void*, void*, uint8_t) {
                ++s_depth;  // depth == 1 == targetDepth
                const uint64_t rWaiter = DequeueFilterSlowPath(s_wctx.taggedWord);
                s_waiterSawCleared = (rWaiter == (s_wctx.taggedWord & ~kAllowBusyWaitingBit));
                s_wctx.waiterPutBack.store(true, std::memory_order_release);
                // Wait for unscoped worker to execute tagged work and complete dependency.
                while (!s_wctx.workerDone.load(std::memory_order_acquire)) Sleep(0);

                // Now simulate worker saturation: inside this Altar wait, a task enters a nested NON-Altar wait (depth 2)
                // depending on tagged work with NO helper workers available -> MUST preserve bit 62 and run inline!
                ++s_depth;  // depth == 2 != targetDepth (1)
                const uint64_t rNested = DequeueFilterSlowPath(s_wctx.taggedWord);
                s_nestedSatAllowed = (rNested == s_wctx.taggedWord && (rNested & kAllowBusyWaitingBit) != 0);
                --s_depth;
                --s_depth;
            });

            threadJoined = (WaitForSingleObject(hThread, 5000) == WAIT_OBJECT_0);
            CloseHandle(hThread);
            const uint64_t nestedAfter = s_dxrNestedAllowed.load(std::memory_order_relaxed);
            if (!threadJoined || !s_waiterSawCleared || !s_wctx.workerSawPermit.load(std::memory_order_acquire) ||
                !s_nestedSatAllowed || nestedAfter <= nestedBefore || g_tlsAltarWaitDepth != 0u) {
                failMask |= 16u;
            }
        }
    }

    g_testCompanionBwOverride = savedComp;
    g_testSchedulerDepthPtr = savedPtr;
    g_tlsAltarWaitDepth = savedTls;
    return failMask;
}

bool DxrAltarPutBackTestLiveCompanionActive()
{
    return IsCompanionBusyWaitCheckActive();
}

uint32_t DxrAltarPutBackTestLiveScopeWithCompanion(bool expectActive)
{
    uint64_t encodedTag = 0;
    if (!EncodeCompileTagField(&encodedTag)) return 1u;
    const uint32_t* const savedPtr = g_testSchedulerDepthPtr;
    const uint32_t savedTls = g_tlsAltarWaitDepth;
    const int savedComp = g_testCompanionBwOverride;

    static uint32_t s_liveDepth = 0;
    static uint32_t s_seenTarget = 0xFFFFFFFFu;
    static uint64_t s_seenFilter = 0;
    static uint64_t s_word = 0;
    s_liveDepth = 0;
    s_seenTarget = 0xFFFFFFFFu;
    s_word = (0x02ULL) | encodedTag | kAllowBusyWaitingBit | (1ULL << 63);

    g_testCompanionBwOverride = -1;  // read REAL g_companionBwSites[0..3] bytes in mapped game image!
    g_testSchedulerDepthPtr = &s_liveDepth;
    g_tlsAltarWaitDepth = 0;

    int dummy = 0;
    AltarBusyWaitScopeImpl(&dummy, &dummy, 0u, +[](void*, void*, uint8_t) {
        ++s_liveDepth;
        s_seenTarget = g_tlsAltarWaitDepth;
        s_seenFilter = DequeueFilterSlowPath(s_word);
        --s_liveDepth;
    });

    uint32_t fail = 0;
    if (IsCompanionBusyWaitCheckActive() != expectActive) fail |= 2u;
    if (expectActive) {
        if (s_seenTarget != 1u || s_seenFilter != (s_word & ~kAllowBusyWaitingBit)) fail |= 4u;
    } else {
        if (s_seenTarget != 0u || s_seenFilter != s_word) fail |= 8u;
    }
    if (g_tlsAltarWaitDepth != 0u) fail |= 16u;

    g_testCompanionBwOverride = savedComp;
    g_testSchedulerDepthPtr = savedPtr;
    g_tlsAltarWaitDepth = savedTls;
    return fail;
}

}  // namespace opf
