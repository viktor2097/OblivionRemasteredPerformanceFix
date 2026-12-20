// PsoFirstBindWarm:
// Pre-materializes newly created D3D12 pipeline states on ONE dedicated THREAD_PRIORITY_BELOW_NORMAL worker
// thread using a single private native D3D12 command allocator + graphics command list (never submitted).
//
// Live E2 probe (Green Road + Tamriel 70 s) established two facts:
//  1. Native scratch SetPipelineState + Close cuts first real-bind SetPipelineState cost by 56%-62.5%
//     (>=1 ms spikes cut 59%-69%) with 0.000 ms displaced into ExecuteIndirect or Dispatch.
//  2. Running scratch binds concurrently across all 14 PSOPrecompilePool threads causes contention on
//     NVIDIA's internal materialize critical section (nvwgf2umx+0x47F801).
//
// Serializing all scratch binds onto ONE below-normal background worker thread eliminates the 14-thread lock
// convoy completely, keeps CreatePipelineState return latency <100 ns, drains all ~18.7k startup PSOs in ~3.4 s
// behind loading/menus, and uses only ONE ID3D12CommandAllocator + ONE ID3D12GraphicsCommandList process-wide
// (automatically released after 5 s of idle, on MemoryRelief, on device change/removal, or on clean shutdown).
#include "common.h"
#include "../core/rollback_safe.h"

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>

namespace opf {
namespace {

constexpr uint32_t kExpectedTimestamp = 0xF19077A4u;
constexpr uint32_t kExpectedImageSize = 0x9E1E000u;
constexpr uint32_t kIidPipelineStateRva = 0x7265198u;
constexpr uint32_t kComputeWrapperRva = 0x255BED0u;
constexpr uint32_t kGraphicsWrapperRva = 0x255C080u;
constexpr size_t kSiteCount = 6;
constexpr size_t kCallPatchLen = 6;  // FF 90 78 01 00 00 -> E8 rel32 90

constexpr uint32_t kQueueCap = 4096u;
constexpr uint32_t kQueueMask = kQueueCap - 1u;
static_assert((kQueueCap & kQueueMask) == 0, "kQueueCap must be a power of 2");

constexpr uint32_t kMaxConsecutiveErrors = 16u;
constexpr DWORD kDefaultIdleReleaseMs = 5000u;

// ID3D12Device / ID3D12CommandAllocator / ID3D12GraphicsCommandList / ID3D12PipelineState
// vtable slot indices (verified against Windows SDK 10.0.26100.0 d3d12.h).
constexpr size_t kIUnknownSlotQueryInterface = 0;
constexpr size_t kIUnknownSlotAddRef = 1;
constexpr size_t kIUnknownSlotRelease = 2;
constexpr size_t kDeviceChildSlotGetDevice = 7;

constexpr size_t kDevSlotQueryInterface = kIUnknownSlotQueryInterface;
constexpr size_t kDevSlotRelease = kIUnknownSlotRelease;
constexpr size_t kDevSlotCreateCommandAllocator = 9;
constexpr size_t kDevSlotCreateCommandList = 12;
constexpr size_t kDevSlotGetDeviceRemovedReason = 37;
constexpr size_t kDevSlotCreatePipelineState = 0x178 / 8;  // ID3D12Device2::CreatePipelineState (slot 47)

constexpr size_t kAllocSlotQueryInterface = kIUnknownSlotQueryInterface;
constexpr size_t kAllocSlotRelease = kIUnknownSlotRelease;
constexpr size_t kAllocSlotGetDevice = kDeviceChildSlotGetDevice;
constexpr size_t kAllocSlotReset = 8;

constexpr size_t kListSlotQueryInterface = kIUnknownSlotQueryInterface;
constexpr size_t kListSlotRelease = kIUnknownSlotRelease;
constexpr size_t kListSlotClose = 9;
constexpr size_t kListSlotReset = 10;
constexpr size_t kListSlotSetPipelineState = 25;

constexpr size_t kPsoSlotQueryInterface = kIUnknownSlotQueryInterface;
constexpr size_t kPsoSlotAddRef = kIUnknownSlotAddRef;
constexpr size_t kPsoSlotRelease = kIUnknownSlotRelease;
constexpr size_t kPsoSlotGetDevice = kDeviceChildSlotGetDevice;

// Exact prologue prefix for both wrapper functions (0x255BED0 compute, 0x255C080 graphics)
constexpr uint8_t kWrapperPrologue[12] = {
    0x48, 0x89, 0x5C, 0x24, 0x20, 0x55, 0x56, 0x57, 0x41, 0x56, 0x41, 0x57
};
constexpr uint8_t kCreatePsoCallBytes[kCallPatchLen] = {
    0xFF, 0x90, 0x78, 0x01, 0x00, 0x00
};

// Exact verified surrounding context bytes for all 6 ID3D12Device2::CreatePipelineState sites
// (mov rax,[rdi]; lea r8,[IID_ID3D12PipelineState]; mov r9,...; lea rdx,...; mov rcx,rdi; call [rax+178h]; mov e**,eax; test ...; j*)
constexpr uint8_t kSite0Ctx[32] = {
    0x48, 0x8B, 0x07, 0x4C, 0x8D, 0x05, 0x07, 0x92, 0xD0, 0x04, 0x4D, 0x8B, 0xCE, 0x48, 0x8D, 0x55,
    0xA7, 0x48, 0x8B, 0xCF, 0xFF, 0x90, 0x78, 0x01, 0x00, 0x00, 0x8B, 0xC8, 0x85, 0xC0, 0x78, 0x2E
};
constexpr uint8_t kSite1Ctx[32] = {
    0x48, 0x8B, 0x07, 0x4C, 0x8D, 0x05, 0xD5, 0x91, 0xD0, 0x04, 0x4D, 0x8B, 0xCE, 0x48, 0x8D, 0x55,
    0xA7, 0x48, 0x8B, 0xCF, 0xFF, 0x90, 0x78, 0x01, 0x00, 0x00, 0x8B, 0xC8, 0x85, 0xC9, 0x79, 0x7D
};
constexpr uint8_t kSite2Ctx[33] = {
    0x48, 0x8B, 0x07, 0x4C, 0x8D, 0x05, 0x60, 0x90, 0xD0, 0x04, 0x4C, 0x8B, 0xCE, 0x48, 0x8D, 0x54,
    0x24, 0x30, 0x48, 0x8B, 0xCF, 0xFF, 0x90, 0x78, 0x01, 0x00, 0x00, 0x8B, 0xD8, 0x85, 0xC0, 0x78, 0x32
};
constexpr uint8_t kSite3Ctx[33] = {
    0x48, 0x8B, 0x07, 0x4C, 0x8D, 0x05, 0x2A, 0x90, 0xD0, 0x04, 0x4C, 0x8B, 0xCE, 0x48, 0x8D, 0x54,
    0x24, 0x30, 0x48, 0x8B, 0xCF, 0xFF, 0x90, 0x78, 0x01, 0x00, 0x00, 0x8B, 0xD8, 0x85, 0xDB, 0x0F, 0x89
};
constexpr uint8_t kSite4Ctx[33] = {
    0x48, 0x8B, 0x07, 0x4C, 0x8D, 0x05, 0x81, 0x8F, 0xD0, 0x04, 0x4C, 0x8B, 0xCE, 0x48, 0x8D, 0x54,
    0x24, 0x30, 0x48, 0x8B, 0xCF, 0xFF, 0x90, 0x78, 0x01, 0x00, 0x00, 0x8B, 0xD8, 0x85, 0xC0, 0x78, 0x32
};
constexpr uint8_t kSite5Ctx[33] = {
    0x48, 0x8B, 0x07, 0x4C, 0x8D, 0x05, 0x4B, 0x8F, 0xD0, 0x04, 0x4C, 0x8B, 0xCE, 0x48, 0x8D, 0x54,
    0x24, 0x30, 0x48, 0x8B, 0xCF, 0xFF, 0x90, 0x78, 0x01, 0x00, 0x00, 0x8B, 0xD8, 0x85, 0xDB, 0x79, 0x58
};

struct SiteSpec {
    uint32_t ctxRva;
    uint32_t leaRva;
    uint32_t callRva;
    const uint8_t* ctxBytes;
    size_t ctxLen;
};

constexpr SiteSpec kSites[kSiteCount] = {
    {0x255BF87u, 0x255BF8Au, 0x255BF9Bu, kSite0Ctx, sizeof kSite0Ctx},
    {0x255BFB9u, 0x255BFBCu, 0x255BFCDu, kSite1Ctx, sizeof kSite1Ctx},
    {0x255C12Eu, 0x255C131u, 0x255C143u, kSite2Ctx, sizeof kSite2Ctx},
    {0x255C164u, 0x255C167u, 0x255C179u, kSite3Ctx, sizeof kSite3Ctx},
    {0x255C20Du, 0x255C210u, 0x255C222u, kSite4Ctx, sizeof kSite4Ctx},
    {0x255C243u, 0x255C246u, 0x255C258u, kSite5Ctx, sizeof kSite5Ctx},
};

enum class ModuleCheck : int {
    NativeOk = 0,
    DxgiProxy = 1,
    NonNative = 2,
};

enum class WarmOutcome : uint8_t {
    Ok = 0,
    DeviceRemoved,
    DxgiProxy,
    NonNativeProxy,
    ComError,
    SehFault,
};

struct WorkerScratch {
    ID3D12Device* dev = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    void** devVt = nullptr;
    void** allocVt = nullptr;
    void** listVt = nullptr;
    void** psoVt = nullptr;
};

struct WarmPending {
    ID3D12Device* gotDev = nullptr;
};

// ---- Synchronization, queue & lifecycle state ----
SRWLOCK g_lifecycleLock = SRWLOCK_INIT;
SRWLOCK g_queueLock = SRWLOCK_INIT;
CONDITION_VARIABLE g_queueCv = CONDITION_VARIABLE_INIT;
CONDITION_VARIABLE g_idleCv = CONDITION_VARIABLE_INIT;

ID3D12PipelineState* g_ring[kQueueCap]{};
uint32_t g_qHead = 0;
uint32_t g_qCount = 0;
bool g_workerBusy = false;
std::atomic<uint32_t> g_qCountAtomic{0};

bool g_installed = false;
uint8_t* g_relay = nullptr;
uint64_t g_qpcFreq = 0;
HANDLE g_workerHandle = nullptr;

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_stopping{false};
std::atomic<bool> g_disabled{false};
std::atomic<bool> g_faulted{false};  // terminal latch set if any COM Release() raises SEH
std::atomic<bool> g_disabledLogged{false};
std::atomic<bool> g_relief{false};
std::atomic<bool> g_workerStarted{false};
std::atomic<bool> g_testHoldWorker{false};
std::atomic<DWORD> g_idleReleaseMs{kDefaultIdleReleaseMs};
std::atomic<uint32_t> g_consecutiveErrors{0};

// Self-test seams (all nullptr in production -> genuine Win32 / mem.cpp paths)
using ComVerifyFn = int (*)(void* obj, char* modOut, size_t modCap);
using SiteWriteFn = bool (*)(void* at, std::span<const uint8_t> bytes);
using RegionFreeFn = BOOL (*)(void* base);
using SetPriFn = BOOL(WINAPI*)(HANDLE thread, int priority);

ComVerifyFn g_testVerifyDev = nullptr;
ComVerifyFn g_testVerifyAlloc = nullptr;
ComVerifyFn g_testVerifyList = nullptr;
ComVerifyFn g_testVerifyPso = nullptr;
bool (*g_testPinOverride)() = nullptr;
SiteWriteFn g_testSiteWrite = nullptr;
RegionFreeFn g_testFreeRelay = nullptr;
void* g_testLastKeptRelay = nullptr;
SetPriFn g_testSetThreadPriority = nullptr;

// Telemetry counters
std::atomic<uint64_t> g_enqueued{0};
std::atomic<uint64_t> g_warmed{0};
std::atomic<uint64_t> g_droppedFull{0};
std::atomic<uint64_t> g_errors{0};
std::atomic<uint64_t> g_dxgiAborts{0};
std::atomic<uint64_t> g_totalUs{0};
std::atomic<uint64_t> g_maxUs{0};
std::atomic<uint64_t> g_ge1ms{0};
std::atomic<uint64_t> g_drained{0};
std::atomic<uint64_t> g_deviceChanges{0};
std::atomic<uint64_t> g_idleReleases{0};
std::atomic<uint64_t> g_priorityFailures{0};

std::atomic<uint32_t> g_nativeDevModState{0};  // 0=empty, 1=writing, 2=ready
char g_nativeDevMod[128] = "none";

// Cached per-thread producer role:
//   0 = unknown / unnamed (re-checked via GetThreadDescription until a non-empty name is observed)
//   1 = hot game/render/RHI thread (skip)
//   2 = named eligible worker (or OS lacks GetThreadDescription)
thread_local uint8_t t_producerRole = 0;

inline uint64_t QpcNow()
{
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return static_cast<uint64_t>(t.QuadPart);
}

inline void EnsureQpcFreq()
{
    if (!g_qpcFreq) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        g_qpcFreq = static_cast<uint64_t>(f.QuadPart);
    }
}

inline uint64_t QpcToUs(uint64_t ticks)
{
    const uint64_t f = g_qpcFreq;
    return f ? QpcToMicroseconds(ticks, f) : 0;
}

inline void StoreMaxU64(std::atomic<uint64_t>& dst, uint64_t v)
{
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

void CopyAscii(char* dst, size_t cap, const char* src)
{
    if (!dst || !cap) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0;
    for (; i + 1 < cap && src[i]; ++i) dst[i] = src[i];
    dst[i] = '\0';
}

int DefaultTestNativeOk(void*, char* modOut, size_t modCap)
{
    CopyAscii(modOut, modCap, "D3D12Core.dll");
    return static_cast<int>(ModuleCheck::NativeOk);
}

void RecordNativeDevModOnce(const char* modName)
{
    if (!modName || !modName[0]) return;
    uint32_t expected = 0;
    if (g_nativeDevModState.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        CopyAscii(g_nativeDevMod, sizeof g_nativeDevMod, modName);
        g_nativeDevModState.store(2, std::memory_order_release);
    }
}

// Allowlist checks the loaded module basename for all invoked vtable slots across
// ID3D12PipelineState, ID3D12Device, ID3D12CommandAllocator, and ID3D12GraphicsCommandList
// (including Agility SDK D3D12\D3D12Core.dll and system d3d12.dll, explicitly flagging dxgi.dll).
ModuleCheck ClassifyModuleBasename(const wchar_t* base)
{
    if (!base || !base[0]) return ModuleCheck::NonNative;
    if (_wcsicmp(base, L"dxgi.dll") == 0) return ModuleCheck::DxgiProxy;
    if (_wcsicmp(base, L"D3D12Core.dll") == 0 || _wcsicmp(base, L"d3d12.dll") == 0)
        return ModuleCheck::NativeOk;
    return ModuleCheck::NonNative;
}

ModuleCheck CheckCodePtrModule(const void* fnPtr, char* modNameOut, size_t modNameCap)
{
    if (modNameOut && modNameCap) modNameOut[0] = '\0';
    if (!fnPtr) return ModuleCheck::NonNative;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            static_cast<LPCWSTR>(fnPtr), &mod) || !mod) {
        return ModuleCheck::NonNative;
    }
    wchar_t path[MAX_PATH]{};
    const DWORD n = GetModuleFileNameW(mod, path, MAX_PATH);
    if (!n || n >= MAX_PATH) return ModuleCheck::NonNative;
    const wchar_t* base = path;
    for (const wchar_t* p = path; *p; ++p)
        if (*p == L'\\' || *p == L'/') base = p + 1;
    if (modNameOut && modNameCap) {
        size_t j = 0;
        for (; j + 1 < modNameCap && base[j]; ++j)
            modNameOut[j] = (base[j] >= 32 && base[j] < 127) ? static_cast<char>(base[j]) : '?';
        modNameOut[j] = '\0';
    }
    return ClassifyModuleBasename(base);
}

// Pure C / SEH-safe vtable provenance check (no C++ objects with destructors).
ModuleCheck VerifyComVtableReal(void* comObj, const size_t* slots, size_t slotCount, char* modNameOut, size_t modNameCap)
{
    if (modNameOut && modNameCap) modNameOut[0] = '\0';
    if (!comObj) return ModuleCheck::NonNative;
    void** const vt = *reinterpret_cast<void***>(comObj);
    if (!vt) return ModuleCheck::NonNative;
    ModuleCheck worst = ModuleCheck::NativeOk;
    char slotMod[128]{};
    for (size_t i = 0; i < slotCount; ++i) {
        const ModuleCheck mc = CheckCodePtrModule(vt[slots[i]], slotMod, sizeof slotMod);
        if (i == 0 && slotMod[0]) CopyAscii(modNameOut, modNameCap, slotMod);
        if (mc == ModuleCheck::DxgiProxy) {
            if (slotMod[0]) CopyAscii(modNameOut, modNameCap, slotMod);
            return ModuleCheck::DxgiProxy;
        }
        if (mc != ModuleCheck::NativeOk && worst == ModuleCheck::NativeOk) {
            worst = mc;
            if (slotMod[0]) CopyAscii(modNameOut, modNameCap, slotMod);
        }
    }
    return worst;
}

static constexpr size_t kDevCheckSlots[5] = {
    kDevSlotQueryInterface,
    kDevSlotRelease,
    kDevSlotCreateCommandAllocator,
    kDevSlotCreateCommandList,
    kDevSlotGetDeviceRemovedReason,
};
static constexpr size_t kAllocCheckSlots[4] = {
    kAllocSlotQueryInterface,
    kAllocSlotRelease,
    kAllocSlotGetDevice,
    kAllocSlotReset,
};
static constexpr size_t kListCheckSlots[5] = {
    kListSlotQueryInterface,
    kListSlotRelease,
    kListSlotClose,
    kListSlotReset,
    kListSlotSetPipelineState,
};
static constexpr size_t kPsoCheckSlots[4] = {
    kPsoSlotQueryInterface,
    kPsoSlotAddRef,
    kPsoSlotRelease,
    kPsoSlotGetDevice,
};

ModuleCheck VerifyDeviceVtable(ID3D12Device* dev, char* modNameOut, size_t modNameCap)
{
    if (g_testVerifyDev) return static_cast<ModuleCheck>(g_testVerifyDev(dev, modNameOut, modNameCap));
    return VerifyComVtableReal(dev, kDevCheckSlots, sizeof(kDevCheckSlots) / sizeof(kDevCheckSlots[0]), modNameOut, modNameCap);
}

ModuleCheck VerifyCommandAllocatorVtable(ID3D12CommandAllocator* alloc, char* modNameOut, size_t modNameCap)
{
    if (g_testVerifyAlloc) return static_cast<ModuleCheck>(g_testVerifyAlloc(alloc, modNameOut, modNameCap));
    return VerifyComVtableReal(alloc, kAllocCheckSlots, sizeof(kAllocCheckSlots) / sizeof(kAllocCheckSlots[0]), modNameOut, modNameCap);
}

ModuleCheck VerifyCommandListVtable(ID3D12GraphicsCommandList* list, char* modNameOut, size_t modNameCap)
{
    if (g_testVerifyList) return static_cast<ModuleCheck>(g_testVerifyList(list, modNameOut, modNameCap));
    return VerifyComVtableReal(list, kListCheckSlots, sizeof(kListCheckSlots) / sizeof(kListCheckSlots[0]), modNameOut, modNameCap);
}

ModuleCheck VerifyPsoVtable(ID3D12PipelineState* pso, char* modNameOut, size_t modNameCap)
{
    if (g_testVerifyPso) return static_cast<ModuleCheck>(g_testVerifyPso(pso, modNameOut, modNameCap));
    return VerifyComVtableReal(pso, kPsoCheckSlots, sizeof(kPsoCheckSlots) / sizeof(kPsoCheckSlots[0]), modNameOut, modNameCap);
}

// Plain SEH-protected COM refcount helpers (zero C++ destructors in scope).
bool SafeAddRefPso(ID3D12PipelineState* pso)
{
    __try {
        pso->AddRef();
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Terminal COM Release-fault policy (zero C++ destructors in scope):
//   1. Every owned COM pointer MUST be detached (owning slot zeroed) BEFORE calling SafeReleaseIUnknown
//      so a faulting Release() is never retried on an indeterminate pointer.
//   2. If ANY SafeReleaseIUnknown catches an SEH fault, warming is disabled permanently via g_faulted +
//      g_disabled + !g_enabled.
//   3. Every OTHER independent detached COM reference still receives its own isolated single Release()
//      attempt (never silently abandoned when an unrelated or duplicate Release() faults).
// Pure-SEH leaf for COM Release() — kept separate from std::atomic stores so MSVC 14.50 /O2
// cannot emit alignment padding (npad) at the __except target and miscompute C_SCOPE_TABLE JumpTarget.
__declspec(noinline) bool SafeReleaseIUnknownRaw(IUnknown* obj) noexcept
{
    bool ok = true;
    __try {
        obj->Release();
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        ok = false;
    }
    return ok;
}

bool SafeReleaseIUnknown(IUnknown* obj)
{
    if (!obj) return true;
    if (SafeReleaseIUnknownRaw(obj)) return true;
    g_faulted.store(true, std::memory_order_release);
    g_disabled.store(true, std::memory_order_release);
    g_enabled.store(false, std::memory_order_release);
    return false;
}

bool SafeReleasePso(ID3D12PipelineState* pso)
{
    return SafeReleaseIUnknown(pso);
}

constexpr uint32_t kRelFaultList = 1u << 0;
constexpr uint32_t kRelFaultAlloc = 1u << 1;
constexpr uint32_t kRelFaultDev = 1u << 2;

// Independently detaches and releases every owned scratch COM reference in strict reverse
// ownership order (list -> alloc -> dev). Each member is set to nullptr BEFORE invoking
// Release() inside its own isolated SEH frame so:
//   1. A fault during list->Release() never abandons releasing alloc or dev.
//   2. A fault during Release() can never cause a retry on the same corrupted pointer.
// Returns 0 iff every non-null Release() completed without raising an SEH exception,
// or a bitmask of kRelFault* flags indicating which Release() call(s) faulted.
uint32_t ReleaseScratch(WorkerScratch* s)
{
    if (!s) return 0;
    uint32_t faults = 0;

    ID3D12GraphicsCommandList* const list = s->list;
    s->list = nullptr;
    s->listVt = nullptr;
    if (list && !SafeReleaseIUnknown(list)) faults |= kRelFaultList;

    ID3D12CommandAllocator* const alloc = s->alloc;
    s->alloc = nullptr;
    s->allocVt = nullptr;
    if (alloc && !SafeReleaseIUnknown(alloc)) faults |= kRelFaultAlloc;

    ID3D12Device* const dev = s->dev;
    s->dev = nullptr;
    s->devVt = nullptr;
    s->psoVt = nullptr;
    if (dev && !SafeReleaseIUnknown(dev)) faults |= kRelFaultDev;

    return faults;
}

void DisableWarmingPermanently(WarmOutcome reason, const char* badMod);

// Non-inlined body invoked inside WarmOnePsoGuarded's SEH frame.
// Every acquired COM interface is written immediately into recoverable state (*pending or *s)
// before any subsequent operation, so an exception at any point never leaks acquired references.
__declspec(noinline) bool WarmOnePsoBody(WorkerScratch* s, WarmPending* pending, ID3D12PipelineState* pso,
                                         uint64_t* outTicks, WarmOutcome* outOutcome,
                                         char* outBadMod, size_t outBadModCap)
{
    // 1. Validate ID3D12PipelineState vtable before invoking GetDevice().
    void** const psoVt = *reinterpret_cast<void***>(pso);
    if (!psoVt) {
        *outOutcome = WarmOutcome::NonNativeProxy;
        return false;
    }
    if (g_testVerifyPso != nullptr || psoVt != s->psoVt) {
        char psoMod[128]{};
        const ModuleCheck psoCheck = VerifyPsoVtable(pso, psoMod, sizeof psoMod);
        if (psoCheck != ModuleCheck::NativeOk) {
            CopyAscii(outBadMod, outBadModCap, psoMod);
            *outOutcome = (psoCheck == ModuleCheck::DxgiProxy) ? WarmOutcome::DxgiProxy : WarmOutcome::NonNativeProxy;
            return false;
        }
        s->psoVt = psoVt;
    }

    // 2. Acquire device reference directly into recoverable pending->gotDev.
    HRESULT hr = pso->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&pending->gotDev));
    if (FAILED(hr) || !pending->gotDev) {
        if (pending->gotDev) {
            ID3D12Device* const stray = pending->gotDev;
            pending->gotDev = nullptr;
            if (!SafeReleaseIUnknown(stray)) {
                *outOutcome = WarmOutcome::SehFault;
                return false;
            }
        }
        *outOutcome = WarmOutcome::ComError;
        return false;
    }

    // 3. Build scratch for a new/changed device, or validate & reuse cached scratch.
    if (s->dev != pending->gotDev || !s->alloc || !s->list) {
        const bool hadPrevDev = (s->dev != nullptr && s->dev != pending->gotDev);
        if (s->dev || s->alloc || s->list) {
            const uint32_t relFaults = ReleaseScratch(s);
            if (relFaults != 0) {
                // Detach and give the independent GetDevice() ref its own single isolated Release()
                // attempt, then disable warming permanently.
                ID3D12Device* const stray = pending->gotDev;
                pending->gotDev = nullptr;
                if (stray) (void)SafeReleaseIUnknown(stray);
                DisableWarmingPermanently(WarmOutcome::SehFault, nullptr);
                *outOutcome = WarmOutcome::SehFault;
                return false;
            }
        }
        if (hadPrevDev) g_deviceChanges.fetch_add(1, std::memory_order_relaxed);

        // Immediately record ownership of the device reference before any further COM call.
        s->dev = pending->gotDev;
        pending->gotDev = nullptr;

        char modName[128]{};
        void** const devVt = *reinterpret_cast<void***>(s->dev);
        const ModuleCheck devCheck = VerifyDeviceVtable(s->dev, modName, sizeof modName);
        if (devCheck != ModuleCheck::NativeOk) {
            CopyAscii(outBadMod, outBadModCap, modName);
            if (ReleaseScratch(s) != 0) {
                *outOutcome = WarmOutcome::SehFault;
                return false;
            }
            *outOutcome = (devCheck == ModuleCheck::DxgiProxy) ? WarmOutcome::DxgiProxy : WarmOutcome::NonNativeProxy;
            return false;
        }
        s->devVt = devVt;
        RecordNativeDevModOnce(modName);

        if (s->dev->GetDeviceRemovedReason() != S_OK) {
            if (ReleaseScratch(s) != 0) {
                *outOutcome = WarmOutcome::SehFault;
                return false;
            }
            *outOutcome = WarmOutcome::DeviceRemoved;
            return false;
        }

        // Write newly created allocator directly into recoverable s->alloc.
        hr = s->dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                            __uuidof(ID3D12CommandAllocator),
                                            reinterpret_cast<void**>(&s->alloc));
        if (FAILED(hr) || !s->alloc) {
            const HRESULT removedHr = s->dev->GetDeviceRemovedReason();
            const bool relClean = (ReleaseScratch(s) == 0);
            *outOutcome = !relClean ? WarmOutcome::SehFault
                                    : (removedHr != S_OK ? WarmOutcome::DeviceRemoved : WarmOutcome::ComError);
            return false;
        }

        // Validate ID3D12CommandAllocator vtable BEFORE creating the command list or calling Reset.
        char allocMod[128]{};
        void** const allocVt = *reinterpret_cast<void***>(s->alloc);
        const ModuleCheck allocCheck = VerifyCommandAllocatorVtable(s->alloc, allocMod, sizeof allocMod);
        if (allocCheck != ModuleCheck::NativeOk) {
            CopyAscii(outBadMod, outBadModCap, allocMod);
            if (ReleaseScratch(s) != 0) {
                *outOutcome = WarmOutcome::SehFault;
                return false;
            }
            *outOutcome = (allocCheck == ModuleCheck::DxgiProxy) ? WarmOutcome::DxgiProxy : WarmOutcome::NonNativeProxy;
            return false;
        }
        s->allocVt = allocVt;

        // Write newly created command list directly into recoverable s->list.
        hr = s->dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, s->alloc, nullptr,
                                       __uuidof(ID3D12GraphicsCommandList),
                                       reinterpret_cast<void**>(&s->list));
        if (FAILED(hr) || !s->list) {
            const HRESULT removedHr = s->dev->GetDeviceRemovedReason();
            const bool relClean = (ReleaseScratch(s) == 0);
            *outOutcome = !relClean ? WarmOutcome::SehFault
                                    : (removedHr != S_OK ? WarmOutcome::DeviceRemoved : WarmOutcome::ComError);
            return false;
        }

        char listMod[128]{};
        void** const listVt = *reinterpret_cast<void***>(s->list);
        const ModuleCheck listCheck = VerifyCommandListVtable(s->list, listMod, sizeof listMod);
        if (listCheck != ModuleCheck::NativeOk) {
            CopyAscii(outBadMod, outBadModCap, listMod);
            if (ReleaseScratch(s) != 0) {
                *outOutcome = WarmOutcome::SehFault;
                return false;
            }
            *outOutcome = (listCheck == ModuleCheck::DxgiProxy) ? WarmOutcome::DxgiProxy : WarmOutcome::NonNativeProxy;
            return false;
        }
        s->listVt = listVt;

        // Initial Close() executes with list, alloc, and dev all recorded in recoverable scratch state.
        hr = s->list->Close();
        if (FAILED(hr)) {
            const HRESULT removedHr = s->dev->GetDeviceRemovedReason();
            const bool relClean = (ReleaseScratch(s) == 0);
            *outOutcome = !relClean ? WarmOutcome::SehFault
                                    : (removedHr != S_OK ? WarmOutcome::DeviceRemoved : WarmOutcome::ComError);
            return false;
        }
    } else {
        // Release duplicate device ref from GetDevice immediately.
        ID3D12Device* const dupDev = pending->gotDev;
        pending->gotDev = nullptr;
        if (!SafeReleaseIUnknown(dupDev)) {
            // dupDev was an independent reference returned by GetDevice(); do NOT zero s->dev.
            // Permanently disable warming and call ReleaseScratch(s) so s->list -> s->alloc -> s->dev
            // EACH still receive their own isolated single Release() attempt.
            DisableWarmingPermanently(WarmOutcome::SehFault, nullptr);
            (void)ReleaseScratch(s);
            *outOutcome = WarmOutcome::SehFault;
            return false;
        }

        // Guard against vtable replacement on already-cached COM interfaces.
        void** const curDevVt = *reinterpret_cast<void***>(s->dev);
        if (curDevVt != s->devVt) {
            char modName[128]{};
            const ModuleCheck mc = VerifyDeviceVtable(s->dev, modName, sizeof modName);
            if (mc != ModuleCheck::NativeOk) {
                CopyAscii(outBadMod, outBadModCap, modName);
                if (ReleaseScratch(s) != 0) {
                    *outOutcome = WarmOutcome::SehFault;
                    return false;
                }
                *outOutcome = (mc == ModuleCheck::DxgiProxy) ? WarmOutcome::DxgiProxy : WarmOutcome::NonNativeProxy;
                return false;
            }
            s->devVt = curDevVt;
        }
        void** const curAllocVt = *reinterpret_cast<void***>(s->alloc);
        if (curAllocVt != s->allocVt) {
            char allocMod[128]{};
            const ModuleCheck mc = VerifyCommandAllocatorVtable(s->alloc, allocMod, sizeof allocMod);
            if (mc != ModuleCheck::NativeOk) {
                CopyAscii(outBadMod, outBadModCap, allocMod);
                if (ReleaseScratch(s) != 0) {
                    *outOutcome = WarmOutcome::SehFault;
                    return false;
                }
                *outOutcome = (mc == ModuleCheck::DxgiProxy) ? WarmOutcome::DxgiProxy : WarmOutcome::NonNativeProxy;
                return false;
            }
            s->allocVt = curAllocVt;
        }
        void** const curListVt = *reinterpret_cast<void***>(s->list);
        if (curListVt != s->listVt) {
            char listMod[128]{};
            const ModuleCheck mc = VerifyCommandListVtable(s->list, listMod, sizeof listMod);
            if (mc != ModuleCheck::NativeOk) {
                CopyAscii(outBadMod, outBadModCap, listMod);
                if (ReleaseScratch(s) != 0) {
                    *outOutcome = WarmOutcome::SehFault;
                    return false;
                }
                *outOutcome = (mc == ModuleCheck::DxgiProxy) ? WarmOutcome::DxgiProxy : WarmOutcome::NonNativeProxy;
                return false;
            }
            s->listVt = curListVt;
        }

        if (s->dev->GetDeviceRemovedReason() != S_OK) {
            if (ReleaseScratch(s) != 0) {
                *outOutcome = WarmOutcome::SehFault;
                return false;
            }
            *outOutcome = WarmOutcome::DeviceRemoved;
            return false;
        }
    }

    // 4. Native scratch bind — NEVER submitted via ExecuteCommandLists!
    hr = s->alloc->Reset();
    if (SUCCEEDED(hr)) {
        hr = s->list->Reset(s->alloc, nullptr);
        if (SUCCEEDED(hr)) {
            const uint64_t q0 = QpcNow();
            s->list->SetPipelineState(pso);
            const uint64_t q1 = QpcNow();
            hr = s->list->Close();
            if (SUCCEEDED(hr)) {
                *outTicks = q1 > q0 ? (q1 - q0) : 0;
                *outOutcome = WarmOutcome::Ok;
                return true;
            }
        }
    }

    const bool removed = (s->dev != nullptr && s->dev->GetDeviceRemovedReason() != S_OK);
    const bool relClean = (ReleaseScratch(s) == 0);
    *outOutcome = !relClean ? WarmOutcome::SehFault
                            : (removed ? WarmOutcome::DeviceRemoved : WarmOutcome::ComError);
    return false;
}

// SEH-protected native scratch pre-materialization for one PSO.
// Caller ALWAYS detaches and calls SafeReleasePso(pso) after this returns, and calls
// ReleaseScratch(s) on any fatal/SEH outcome so zero COM interfaces are ever leaked.
bool WarmOnePsoGuarded(WorkerScratch* s, ID3D12PipelineState* pso, uint64_t* outTicks, WarmOutcome* outOutcome,
                       char* outBadMod, size_t outBadModCap)
{
    *outTicks = 0;
    *outOutcome = WarmOutcome::ComError;
    if (outBadMod && outBadModCap) outBadMod[0] = '\0';

    WarmPending pending{};
    __try {
        return WarmOnePsoBody(s, &pending, pso, outTicks, outOutcome, outBadMod, outBadModCap);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        ID3D12Device* const strayDev = pending.gotDev;
        pending.gotDev = nullptr;
        if (strayDev) SafeReleaseIUnknown(strayDev);
        *outOutcome = WarmOutcome::SehFault;
        return false;
    }
}

// Pops one PSO from the ring buffer. Caller holds g_queueLock exclusive and g_qCount > 0.
ID3D12PipelineState* PopOneLocked()
{
    ID3D12PipelineState* const pso = g_ring[g_qHead];
    g_ring[g_qHead] = nullptr;
    g_qHead = (g_qHead + 1u) & kQueueMask;
    --g_qCount;
    g_qCountAtomic.store(g_qCount, std::memory_order_relaxed);
    return pso;
}

// Drains all queued PSOs and releases their COM refs OUTSIDE g_queueLock.
void DrainAllQueuedPso()
{
    ID3D12PipelineState* batch[64];
    for (;;) {
        uint32_t n = 0;
        AcquireSRWLockExclusive(&g_queueLock);
        while (n < 64u && g_qCount > 0) batch[n++] = PopOneLocked();
        ReleaseSRWLockExclusive(&g_queueLock);
        if (n == 0) break;
        for (uint32_t i = 0; i < n; ++i) {
            ID3D12PipelineState* const p = batch[i];
            batch[i] = nullptr;
            SafeReleasePso(p);
        }
        g_drained.fetch_add(n, std::memory_order_relaxed);
    }
}

void DisableWarmingPermanently(WarmOutcome reason, const char* badMod)
{
    g_disabled.store(true, std::memory_order_release);
    g_enabled.store(false, std::memory_order_release);
    if (!g_disabledLogged.exchange(true, std::memory_order_acq_rel)) {
        switch (reason) {
        case WarmOutcome::DxgiProxy:
            Log("[psowarm] detected dxgi.dll proxy on native D3D12 object (%s): disabling PSO warming fail-closed",
                (badMod && badMod[0]) ? badMod : "dxgi.dll");
            break;
        case WarmOutcome::NonNativeProxy:
            Log("[psowarm] detected non-native D3D12 vtable module (%s): disabling PSO warming fail-closed",
                (badMod && badMod[0]) ? badMod : "unknown");
            break;
        case WarmOutcome::DeviceRemoved:
            Log("[psowarm] D3D12 device removed: disabling PSO warming fail-closed");
            break;
        case WarmOutcome::SehFault:
            Log("[psowarm] exception in native scratch PSO bind: disabling PSO warming fail-closed");
            break;
        default:
            Log("[psowarm] %u consecutive D3D12 scratch errors: disabling PSO warming fail-closed",
                kMaxConsecutiveErrors);
            break;
        }
    }
}

DWORD WINAPI PsoWarmThreadProc(LPVOID)
{
    WorkerScratch scratch{};
    for (;;) {
        ID3D12PipelineState* pso = nullptr;
        bool shouldDrainOnly = false;
        bool releaseScratchNow = false;
        bool countIdleRelease = false;

        AcquireSRWLockExclusive(&g_queueLock);
        for (;;) {
            if (g_stopping.load(std::memory_order_acquire)) break;
            const bool held = g_testHoldWorker.load(std::memory_order_acquire);
            const bool haveScratch = (scratch.dev != nullptr || scratch.alloc != nullptr || scratch.list != nullptr);
            const bool reliefOrDisabled =
                g_relief.load(std::memory_order_acquire) || g_disabled.load(std::memory_order_acquire) ||
                g_faulted.load(std::memory_order_acquire);

            if (!held && g_qCount > 0) break;
            if (!held && haveScratch && reliefOrDisabled) {
                releaseScratchNow = true;
                break;
            }

            const DWORD waitMs = (!held && haveScratch) ? g_idleReleaseMs.load(std::memory_order_relaxed) : INFINITE;
            if (!SleepConditionVariableSRW(&g_queueCv, &g_queueLock, waitMs, 0)) {
                if (GetLastError() == ERROR_TIMEOUT && !g_testHoldWorker.load(std::memory_order_acquire) &&
                    g_qCount == 0 && !g_stopping.load(std::memory_order_acquire) && haveScratch) {
                    releaseScratchNow = true;
                    countIdleRelease = true;
                    break;
                }
            }
        }

        if (g_stopping.load(std::memory_order_acquire)) {
            g_workerBusy = true;
            ReleaseSRWLockExclusive(&g_queueLock);
            break;
        }
        if (g_qCount > 0 && !g_testHoldWorker.load(std::memory_order_acquire)) {
            if (g_disabled.load(std::memory_order_acquire) || g_faulted.load(std::memory_order_acquire) ||
                g_relief.load(std::memory_order_acquire)) {
                shouldDrainOnly = true;
                g_workerBusy = true;
            } else {
                pso = PopOneLocked();
                g_workerBusy = true;
            }
            releaseScratchNow = false;  // mutually exclusive with pop/drain
        } else if (releaseScratchNow) {
            g_workerBusy = true;
        }
        ReleaseSRWLockExclusive(&g_queueLock);

        if (releaseScratchNow) {
            const bool relClean = (ReleaseScratch(&scratch) == 0);
            if (countIdleRelease) g_idleReleases.fetch_add(1, std::memory_order_relaxed);
            if (!relClean) {
                g_errors.fetch_add(1, std::memory_order_relaxed);
                DisableWarmingPermanently(WarmOutcome::SehFault, nullptr);
                DrainAllQueuedPso();
            }
        } else if (shouldDrainOnly) {
            DrainAllQueuedPso();
            if (ReleaseScratch(&scratch) != 0) {
                g_errors.fetch_add(1, std::memory_order_relaxed);
                DisableWarmingPermanently(WarmOutcome::SehFault, nullptr);
                DrainAllQueuedPso();
            }
        } else if (pso) {
            uint64_t ticks = 0;
            WarmOutcome outcome = WarmOutcome::ComError;
            char badMod[128]{};
            const bool ok = WarmOnePsoGuarded(&scratch, pso, &ticks, &outcome, badMod, sizeof badMod);
            // Detach and release queue's AddRef on ALL exit paths (success, error, proxy abort, device removed, SEH).
            ID3D12PipelineState* const poppedPso = pso;
            pso = nullptr;
            const bool psoRelClean = SafeReleasePso(poppedPso);

            if (ok && psoRelClean) {
                g_consecutiveErrors.store(0, std::memory_order_relaxed);
                g_warmed.fetch_add(1, std::memory_order_relaxed);
                const uint64_t us = QpcToUs(ticks);
                g_totalUs.fetch_add(us, std::memory_order_relaxed);
                StoreMaxU64(g_maxUs, us);
                if (us >= 1000) g_ge1ms.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (!psoRelClean) outcome = WarmOutcome::SehFault;
                g_errors.fetch_add(1, std::memory_order_relaxed);
                if (outcome == WarmOutcome::DxgiProxy || outcome == WarmOutcome::NonNativeProxy ||
                    outcome == WarmOutcome::DeviceRemoved || outcome == WarmOutcome::SehFault) {
                    if (outcome == WarmOutcome::DxgiProxy) g_dxgiAborts.fetch_add(1, std::memory_order_relaxed);
                    DisableWarmingPermanently(outcome, badMod);
                    (void)ReleaseScratch(&scratch);
                    DrainAllQueuedPso();
                } else {
                    const uint32_t consec = g_consecutiveErrors.fetch_add(1, std::memory_order_relaxed) + 1u;
                    if (consec >= kMaxConsecutiveErrors) {
                        DisableWarmingPermanently(outcome, badMod);
                        (void)ReleaseScratch(&scratch);
                        DrainAllQueuedPso();
                    }
                }
            }
        }

        AcquireSRWLockExclusive(&g_queueLock);
        g_workerBusy = false;
        const bool nowIdle = (g_qCount == 0);
        ReleaseSRWLockExclusive(&g_queueLock);
        if (nowIdle) WakeAllConditionVariable(&g_idleCv);
    }

    // Clean exit path: drain every remaining queued PSO and release cached scratch objects.
    DrainAllQueuedPso();
    (void)ReleaseScratch(&scratch);
    AcquireSRWLockExclusive(&g_queueLock);
    g_workerBusy = false;
    ReleaseSRWLockExclusive(&g_queueLock);
    WakeAllConditionVariable(&g_idleCv);
    return 0;
}

bool EnsureWorkerStarted()
{
    AcquireSRWLockExclusive(&g_lifecycleLock);
    if (g_stopping.load(std::memory_order_acquire) || g_disabled.load(std::memory_order_acquire) ||
        g_faulted.load(std::memory_order_acquire)) {
        ReleaseSRWLockExclusive(&g_lifecycleLock);
        return false;
    }
    if (g_workerHandle) {
        ReleaseSRWLockExclusive(&g_lifecycleLock);
        return true;
    }
    EnsureQpcFreq();
    HANDLE h = CreateThread(nullptr, 64 * 1024, PsoWarmThreadProc, nullptr, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (!h) {
        g_disabled.store(true, std::memory_order_release);
        g_enabled.store(false, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_lifecycleLock);
        Log("[psowarm] CreateThread failed: disabling PSO warming");
        return false;
    }
    const SetPriFn setPriFn = g_testSetThreadPriority ? g_testSetThreadPriority : &SetThreadPriority;
    const bool priOk = setPriFn(h, THREAD_PRIORITY_BELOW_NORMAL) != FALSE;
    const DWORD priErr = priOk ? 0 : GetLastError();
    DescribeThread(h, L"OblivionPerfFix PSO warm");
    g_workerHandle = h;
    g_workerStarted.store(true, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_lifecycleLock);
    if (!priOk) {
        g_priorityFailures.fetch_add(1, std::memory_order_relaxed);
        Log("[psowarm] warning: SetThreadPriority(THREAD_PRIORITY_BELOW_NORMAL) failed (error %lu); worker continues at default priority",
            priErr);
    }
    return true;
}

bool IsEligibleWarmProducerThread()
{
    uint8_t r = t_producerRole;
    if (r != 0) return r == 2;
    using GetDescFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const auto getDesc = reinterpret_cast<GetDescFn>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription"));
    if (!getDesc) {
        t_producerRole = 2;
        return true;
    }
    PWSTR wname = nullptr;
    if (FAILED(getDesc(GetCurrentThread(), &wname)) || !wname) {
        return true;
    }
    const bool hasName = (wname[0] != L'\0');
    if (hasName) {
        if (wcscmp(wname, L"GameThread") == 0 ||
            wcsncmp(wname, L"RenderThread", 12) == 0 ||
            wcsncmp(wname, L"RHIThread", 9) == 0) {
            r = 1;
        } else {
            r = 2;
        }
        t_producerRole = r;
    }
    LocalFree(wname);
    // If the thread is still unnamed, do NOT cache permanently so later naming as RenderThread/RHIThread is observed.
    return hasName ? (r == 2) : true;
}

void EnqueuePsoForWarm(ID3D12PipelineState* pso)
{
    if (!pso) return;
    if (!g_enabled.load(std::memory_order_acquire) ||
        g_stopping.load(std::memory_order_acquire) ||
        g_disabled.load(std::memory_order_acquire) ||
        g_faulted.load(std::memory_order_acquire) ||
        g_relief.load(std::memory_order_acquire)) {
        return;
    }
    if (!IsEligibleWarmProducerThread()) return;
    if (g_qCountAtomic.load(std::memory_order_relaxed) >= kQueueCap) {
        g_droppedFull.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!g_workerStarted.load(std::memory_order_acquire)) {
        if (!EnsureWorkerStarted()) return;
    }

    // Take our COM reference BEFORE returning from CreatePipelineState (caller holds ref >= 1) and OUTSIDE locks.
    if (!SafeAddRefPso(pso)) {
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    bool queued = false;
    bool wasEmpty = false;
    bool fullDrop = false;
    AcquireSRWLockExclusive(&g_queueLock);
    if (g_enabled.load(std::memory_order_acquire) &&
        !g_stopping.load(std::memory_order_acquire) &&
        !g_disabled.load(std::memory_order_acquire) &&
        !g_faulted.load(std::memory_order_acquire) &&
        !g_relief.load(std::memory_order_acquire)) {
        if (g_qCount < kQueueCap) {
            const uint32_t tail = (g_qHead + g_qCount) & kQueueMask;
            g_ring[tail] = pso;
            wasEmpty = (g_qCount == 0);
            ++g_qCount;
            g_qCountAtomic.store(g_qCount, std::memory_order_relaxed);
            queued = true;
        } else {
            fullDrop = true;
        }
    }
    ReleaseSRWLockExclusive(&g_queueLock);

    if (!queued) {
        SafeReleasePso(pso);
        if (fullDrop) g_droppedFull.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    g_enqueued.fetch_add(1, std::memory_order_relaxed);
    if (wasEmpty) WakeConditionVariable(&g_queueCv);
}

using CreatePsoFn = HRESULT(WINAPI*)(void* dev, const void* desc, const GUID* riid, void** ppPso);

HRESULT WINAPI HookCreatePipelineState(void* dev, const void* desc, const GUID* riid, void** ppPso)
{
    void** const vt = *reinterpret_cast<void***>(dev);
    const HRESULT hr = reinterpret_cast<CreatePsoFn>(vt[kDevSlotCreatePipelineState])(dev, desc, riid, ppPso);
    if (SUCCEEDED(hr) && ppPso && *ppPso && riid &&
        memcmp(riid, &__uuidof(ID3D12PipelineState), sizeof(GUID)) == 0) {
        EnqueuePsoForWarm(static_cast<ID3D12PipelineState*>(*ppPso));
    }
    return hr;
}

bool DiscoverInternal(const GameModule& game, uint32_t outSiteRvas[kSiteCount], const char** why)
{
    auto fail = [&](const char* msg) -> bool {
        if (why) *why = msg;
        return false;
    };
    if (!game.base) return fail("no game module base");
    if (game.timeDateStamp != kExpectedTimestamp || game.sizeOfImage != kExpectedImageSize)
        return fail("PE identity mismatch");

    uint8_t* const base = game.base;
    const uint8_t* const iidPtr = base + kIidPipelineStateRva;
    if (!game.rdata.Contains(iidPtr) || iidPtr + sizeof(GUID) > game.rdata.end)
        return fail("IID_ID3D12PipelineState RVA outside .rdata");
    if (memcmp(iidPtr, &__uuidof(ID3D12PipelineState), sizeof(GUID)) != 0)
        return fail("IID_ID3D12PipelineState bytes mismatch");

    // Verify both containing wrapper prologues
    const uint8_t* const csWrap = base + kComputeWrapperRva;
    const uint8_t* const gfxWrap = base + kGraphicsWrapperRva;
    if (!game.text.Contains(csWrap) || csWrap + sizeof kWrapperPrologue > game.text.end ||
        memcmp(csWrap, kWrapperPrologue, sizeof kWrapperPrologue) != 0)
        return fail("compute wrapper prologue mismatch");
    if (!game.text.Contains(gfxWrap) || gfxWrap + sizeof kWrapperPrologue > game.text.end ||
        memcmp(gfxWrap, kWrapperPrologue, sizeof kWrapperPrologue) != 0)
        return fail("graphics wrapper prologue mismatch");

    for (size_t i = 0; i < kSiteCount; ++i) {
        const SiteSpec& s = kSites[i];
        const uint8_t* const ctx = base + s.ctxRva;
        const uint8_t* const callAt = base + s.callRva;
        const uint8_t* const leaAt = base + s.leaRva;
        if (!game.text.Contains(ctx) || ctx + s.ctxLen > game.text.end)
            return fail("CreatePipelineState context outside .text");
        if (memcmp(ctx, s.ctxBytes, s.ctxLen) != 0)
            return fail("CreatePipelineState surrounding context bytes mismatch");
        if (memcmp(callAt, kCreatePsoCallBytes, kCallPatchLen) != 0)
            return fail("CreatePipelineState call bytes mismatch");
        if (RipTarget(leaAt, 3, 7) != iidPtr)
            return fail("CreatePipelineState IID RIP target mismatch");
        if (outSiteRvas) outSiteRvas[i] = s.callRva;
    }

    if (why) *why = "ok";
    return true;
}

bool PinModuleForPsoWarm()
{
    if (g_testPinOverride) return g_testPinOverride();
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    HMODULE pinned = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCWSTR>(&InstallPsoFirstBindWarm),
            &pinned) ||
        !pinned) {
        return false;
    }
    s_pinned.store(true, std::memory_order_release);
    return true;
}

}  // namespace

bool InstallPsoFirstBindWarm(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[psowarm] only installed at start-up (loaded late here), not installed");
        return false;
    }
    if (!PinModuleForPsoWarm()) {
        Log("[psowarm] failed to pin module for process lifetime: fail-closed, not installed");
        return false;
    }
    const GameModule& game = Game();
    uint32_t rvas[kSiteCount]{};
    const char* why = "";
    if (!DiscoverInternal(game, rvas, &why)) {
        Log("[psowarm] discovery failed (%s): fail-closed, not installed", why);
        return false;
    }

    // Refuse cleanly before allocating or modifying anything if a foreign hook overlaps any site.
    char hookWhy[256]{};
    for (size_t i = 0; i < kSiteCount; ++i) {
        if (ForeignHookOverlap(game.base + rvas[i], kCallPatchLen, hookWhy, sizeof hookWhy)) {
            Log("[psowarm] foreign hook overlaps exe+0x%X (%s): fail-closed, not installed", rvas[i], hookWhy);
            return false;
        }
    }

    uint8_t* const region = AllocNearGame(64);
    if (!region) {
        Log("[psowarm] AllocNearGame(64) failed: not installed");
        return false;
    }

    // Check rel32 reach from all 6 sites before emitting or patching.
    for (size_t i = 0; i < kSiteCount; ++i) {
        const int64_t rel = region - (game.base + rvas[i] + 5);
        if (rel != static_cast<int32_t>(rel)) {
            FreeOwnCode(region);
            Log("[psowarm] relay stub out of rel32 reach from exe+0x%X: not installed", rvas[i]);
            return false;
        }
    }

    // Emit 14-byte absolute jump relay: FF 25 00 00 00 00 <HookCreatePipelineState>
    region[0] = 0xFF;
    region[1] = 0x25;
    region[2] = region[3] = region[4] = region[5] = 0;
    const uint64_t target = reinterpret_cast<uint64_t>(&HookCreatePipelineState);
    memcpy(region + 6, &target, sizeof target);

    rollback::RollbackOps ops{};
    if (g_testSiteWrite) ops.writeCode = g_testSiteWrite;
    if (g_testFreeRelay) ops.freeCode = g_testFreeRelay;

    if (!rollback::SealExecMemoryOrFree(region, 64, "psowarm", ops)) {
        Log("[psowarm] SealExecMemory failed: not installed");
        return false;
    }

    g_testLastKeptRelay = nullptr;

    // Patch all 6 call sites; on any failure, restore EVERY attempted site (including the failed site
    // in case of a partial write) and verify every attempted site byte-for-byte before freeing the relay.
    rollback::PatchSite sites[kSiteCount]{};
    for (size_t i = 0; i < kSiteCount; ++i) {
        uint8_t* const site = game.base + rvas[i];
        const int32_t rel32 = static_cast<int32_t>(region - (site + 5));
        uint8_t code[kCallPatchLen] = {0xE8, 0, 0, 0, 0, 0x90};
        memcpy(code + 1, &rel32, 4);
        sites[i] = rollback::PatchSite::MakeCodeWithOrig(site, kCreatePsoCallBytes, code, kCallPatchLen);
    }

    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        sites, region, {}, /*liveExposed=*/!beforeGameCode, "psowarm", ops);
    if (!ro.applied) {
        g_enabled.store(false, std::memory_order_release);
        if (ro.allRestored && ro.codeFreed) {
            Log("[psowarm] WriteCode failed at site %zu/%zu: verified %zu/%zu attempted site(s) restored, rolled back cleanly",
                ro.failedSite, kSiteCount, ro.attemptedSites, ro.attemptedSites);
        } else {
            // Keep the executable RX relay permanently alive because at least one site could not be
            // proven restored byte-for-byte (g_enabled stays false so calls pass straight to stock).
            if (!ro.codeFreed) g_testLastKeptRelay = region;
            Log("[psowarm] WriteCode failed at site %zu/%zu: rollback INCOMPLETE (%zu/%zu attempted site(s) unrestored); keeping relay %p alive permanently, not installed",
                ro.failedSite, kSiteCount, ro.unrestoredSites, ro.attemptedSites, static_cast<void*>(region));
        }
        return false;
    }

    EnsureQpcFreq();
    g_relay = region;
    g_installed = true;
    g_stopping.store(false, std::memory_order_release);
    g_disabled.store(false, std::memory_order_release);
    g_faulted.store(false, std::memory_order_release);
    g_enabled.store(true, std::memory_order_release);
    Log("[psowarm] installed 6/6 CreatePipelineState sites (compute: 0x%X/0x%X, graphics: 0x%X/0x%X/0x%X/0x%X; single BELOW_NORMAL worker)",
        rvas[0], rvas[1], rvas[2], rvas[3], rvas[4], rvas[5]);
    return true;
}

void SetPsoFirstBindWarmRelief(bool relief)
{
    if (!g_installed && !g_enabled.load(std::memory_order_relaxed)) return;
    const bool prev = g_relief.load(std::memory_order_acquire);
    if (prev == relief) return;
    AcquireSRWLockExclusive(&g_queueLock);
    g_relief.store(relief, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_queueLock);
    if (relief) WakeAllConditionVariable(&g_queueCv);
}

void LogPsoFirstBindWarmStats()
{
    const uint64_t enq = g_enqueued.load(std::memory_order_relaxed);
    const uint64_t wrm = g_warmed.load(std::memory_order_relaxed);
    const uint64_t drp = g_droppedFull.load(std::memory_order_relaxed);
    const uint64_t err = g_errors.load(std::memory_order_relaxed);
    static uint64_t s_lastSum = 0;
    const uint64_t sum = enq + wrm + drp + err;
    if (sum == 0 || sum == s_lastSum) return;
    s_lastSum = sum;

    const char* devMod = (g_nativeDevModState.load(std::memory_order_acquire) == 2) ? g_nativeDevMod : "none";
    Log("[psowarm] enqueued=%llu warmed=%llu droppedFull=%llu errors=%llu totalMs=%.2f maxMs=%.2f ge1ms=%llu (dxgiAbort=%llu dev=%s%s)",
        static_cast<unsigned long long>(enq),
        static_cast<unsigned long long>(wrm),
        static_cast<unsigned long long>(drp),
        static_cast<unsigned long long>(err),
        g_totalUs.load(std::memory_order_relaxed) / 1000.0,
        g_maxUs.load(std::memory_order_relaxed) / 1000.0,
        static_cast<unsigned long long>(g_ge1ms.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_dxgiAborts.load(std::memory_order_relaxed)),
        devMod,
        g_disabled.load(std::memory_order_acquire) ? ", DISABLED" : "");
}

void ShutdownPsoFirstBindWarm(bool otherThreadsEnded)
{
    (void)otherThreadsEnded;
    // Called from DllMain(DLL_PROCESS_DETACH) under the Windows loader lock.
    // The module is pinned for process lifetime (GET_MODULE_HANDLE_EX_FLAG_PIN), so explicit
    // FreeLibrary cannot unmap our code while permanent hooks or the worker exist.
    // On BOTH detach paths (otherThreadsEnded == true or false): NEVER acquire SRWLOCKs,
    // NEVER wait on threads, NEVER close handles while a worker may read them, and NEVER invoke COM.
    g_stopping.store(true, std::memory_order_release);
    g_enabled.store(false, std::memory_order_release);
}

// Explicit out-of-DllMain teardown for self-tests ONLY (never called under the loader lock).
// Returns true iff the worker thread (if started) was proven exited via WAIT_OBJECT_0.
bool ShutdownPsoFirstBindWarmForTest(uint32_t timeoutMs)
{
    g_enabled.store(false, std::memory_order_release);
    AcquireSRWLockExclusive(&g_queueLock);
    g_stopping.store(true, std::memory_order_release);
    g_testHoldWorker.store(false, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_queueLock);
    WakeAllConditionVariable(&g_queueCv);

    AcquireSRWLockExclusive(&g_lifecycleLock);
    HANDLE const h = g_workerHandle;
    ReleaseSRWLockExclusive(&g_lifecycleLock);

    if (h) {
        const DWORD wr = WaitForSingleObject(h, timeoutMs);
        if (wr != WAIT_OBJECT_0) {
            // Leave handle and state intact when join cannot be proven.
            return false;
        }
        AcquireSRWLockExclusive(&g_lifecycleLock);
        if (g_workerHandle == h) {
            g_workerHandle = nullptr;
            g_workerStarted.store(false, std::memory_order_release);
        }
        ReleaseSRWLockExclusive(&g_lifecycleLock);
        CloseHandle(h);
    }

    // Worker has exited (or was never started); safe to drain any remaining queued items.
    DrainAllQueuedPso();
    return true;
}

// ---- Self-test helpers ----
bool PsoFirstBindWarmTestDiscover(const GameModule& game, uint32_t outSiteRvas[6], const char** why)
{
    return DiscoverInternal(game, outSiteRvas, why);
}

void PsoFirstBindWarmTestReset(bool enableForTest, uint32_t idleReleaseMs)
{
    (void)ShutdownPsoFirstBindWarmForTest(5000);
    EnsureQpcFreq();
    AcquireSRWLockExclusive(&g_queueLock);
    g_qHead = 0;
    g_qCount = 0;
    g_workerBusy = false;
    g_qCountAtomic.store(0, std::memory_order_relaxed);
    g_stopping.store(false, std::memory_order_release);
    g_disabled.store(false, std::memory_order_release);
    g_faulted.store(false, std::memory_order_release);
    g_disabledLogged.store(false, std::memory_order_release);
    g_relief.store(false, std::memory_order_release);
    g_testHoldWorker.store(false, std::memory_order_release);
    g_idleReleaseMs.store(idleReleaseMs ? idleReleaseMs : kDefaultIdleReleaseMs, std::memory_order_relaxed);
    g_consecutiveErrors.store(0, std::memory_order_relaxed);
    g_enabled.store(enableForTest, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_queueLock);

    g_enqueued.store(0, std::memory_order_relaxed);
    g_warmed.store(0, std::memory_order_relaxed);
    g_droppedFull.store(0, std::memory_order_relaxed);
    g_errors.store(0, std::memory_order_relaxed);
    g_dxgiAborts.store(0, std::memory_order_relaxed);
    g_totalUs.store(0, std::memory_order_relaxed);
    g_maxUs.store(0, std::memory_order_relaxed);
    g_ge1ms.store(0, std::memory_order_relaxed);
    g_drained.store(0, std::memory_order_relaxed);
    g_deviceChanges.store(0, std::memory_order_relaxed);
    g_idleReleases.store(0, std::memory_order_relaxed);
    g_priorityFailures.store(0, std::memory_order_relaxed);
    g_nativeDevModState.store(0, std::memory_order_release);
    memcpy(g_nativeDevMod, "none", 5);
    g_testVerifyDev = nullptr;
    g_testVerifyAlloc = nullptr;
    g_testVerifyList = nullptr;
    g_testVerifyPso = nullptr;
    g_testSetThreadPriority = nullptr;
}

void PsoFirstBindWarmTestSetHold(bool hold)
{
    AcquireSRWLockExclusive(&g_queueLock);
    g_testHoldWorker.store(hold, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_queueLock);
    if (!hold) WakeAllConditionVariable(&g_queueCv);
}

void PsoFirstBindWarmTestSetVerifier(int (*verifyDev)(void* dev, char* modOut, size_t modCap),
                                     int (*verifyList)(void* list, char* modOut, size_t modCap))
{
    g_testVerifyDev = verifyDev;
    g_testVerifyList = verifyList;
    g_testVerifyAlloc = (verifyDev || verifyList) ? &DefaultTestNativeOk : nullptr;
    g_testVerifyPso = (verifyDev || verifyList) ? &DefaultTestNativeOk : nullptr;
}

void PsoFirstBindWarmTestSetAllVerifiers(int (*verifyDev)(void* dev, char* modOut, size_t modCap),
                                         int (*verifyAlloc)(void* alloc, char* modOut, size_t modCap),
                                         int (*verifyList)(void* list, char* modOut, size_t modCap),
                                         int (*verifyPso)(void* pso, char* modOut, size_t modCap))
{
    g_testVerifyDev = verifyDev;
    g_testVerifyAlloc = verifyAlloc;
    g_testVerifyList = verifyList;
    g_testVerifyPso = verifyPso;
}

void PsoFirstBindWarmTestEnqueue(void* pso)
{
    EnqueuePsoForWarm(static_cast<ID3D12PipelineState*>(pso));
}

bool PsoFirstBindWarmTestWaitIdle(uint32_t timeoutMs)
{
    const ULONGLONG deadline = GetTickCount64() + timeoutMs;
    AcquireSRWLockExclusive(&g_queueLock);
    while (g_qCount > 0 || g_workerBusy) {
        const ULONGLONG now = GetTickCount64();
        if (now >= deadline) {
            ReleaseSRWLockExclusive(&g_queueLock);
            return false;
        }
        const DWORD rem = static_cast<DWORD>(deadline - now);
        SleepConditionVariableSRW(&g_idleCv, &g_queueLock, rem, 0);
    }
    ReleaseSRWLockExclusive(&g_queueLock);
    return true;
}

void PsoFirstBindWarmTestGetStats(PsoFirstBindWarmStats* out)
{
    if (!out) return;
    out->enqueued = g_enqueued.load(std::memory_order_relaxed);
    out->warmed = g_warmed.load(std::memory_order_relaxed);
    out->droppedFull = g_droppedFull.load(std::memory_order_relaxed);
    out->errors = g_errors.load(std::memory_order_relaxed);
    out->dxgiAborts = g_dxgiAborts.load(std::memory_order_relaxed);
    out->totalUs = g_totalUs.load(std::memory_order_relaxed);
    out->maxUs = g_maxUs.load(std::memory_order_relaxed);
    out->ge1ms = g_ge1ms.load(std::memory_order_relaxed);
    out->drained = g_drained.load(std::memory_order_relaxed);
    out->deviceChanges = g_deviceChanges.load(std::memory_order_relaxed);
    out->idleReleases = g_idleReleases.load(std::memory_order_relaxed);
    out->installed = g_installed;
    out->disabled = g_disabled.load(std::memory_order_acquire);
}

int PsoFirstBindWarmTestClassifyModule(const wchar_t* moduleBaseName)
{
    return static_cast<int>(ClassifyModuleBasename(moduleBaseName));
}

int PsoFirstBindWarmTestCheckRealVtableKind(void* comObj, int kind, char* modOut, size_t modCap)
{
    switch (kind) {
    case 1:
        return static_cast<int>(VerifyComVtableReal(
            comObj, kListCheckSlots, sizeof(kListCheckSlots) / sizeof(kListCheckSlots[0]), modOut, modCap));
    case 2:
        return static_cast<int>(VerifyComVtableReal(
            comObj, kAllocCheckSlots, sizeof(kAllocCheckSlots) / sizeof(kAllocCheckSlots[0]), modOut, modCap));
    case 3:
        return static_cast<int>(VerifyComVtableReal(
            comObj, kPsoCheckSlots, sizeof(kPsoCheckSlots) / sizeof(kPsoCheckSlots[0]), modOut, modCap));
    default:
        return static_cast<int>(VerifyComVtableReal(
            comObj, kDevCheckSlots, sizeof(kDevCheckSlots) / sizeof(kDevCheckSlots[0]), modOut, modCap));
    }
}

int PsoFirstBindWarmTestCheckRealVtable(void* comObj, bool isList, char* modOut, size_t modCap)
{
    return PsoFirstBindWarmTestCheckRealVtableKind(comObj, isList ? 1 : 0, modOut, modCap);
}

void PsoFirstBindWarmTestSetInstallHooks(bool (*pinOverride)(),
                                         bool (*siteWrite)(void* at, std::span<const uint8_t> bytes),
                                         BOOL (*freeRelay)(void* base))
{
    g_testPinOverride = pinOverride;
    g_testSiteWrite = siteWrite;
    g_testFreeRelay = freeRelay;
}

void* PsoFirstBindWarmTestLastKeptRelay()
{
    return g_testLastKeptRelay;
}

void PsoFirstBindWarmTestSetPriorityFn(BOOL(WINAPI* fn)(HANDLE, int))
{
    g_testSetThreadPriority = fn;
}

uint64_t PsoFirstBindWarmTestPriorityFailures()
{
    return g_priorityFailures.load(std::memory_order_relaxed);
}

void* PsoFirstBindWarmTestRelay()
{
    return g_relay;
}

}  // namespace opf
