// EngineThreadCaches:
// Enables UE 5.3's stock FMallocBinned2 per-thread TLS allocator caches on the three long-lived engine
// thread classes that omit FMemory::SetupTLSCachesOnCurrentThread:
//   1. OblivionThread           (Altar FRunnable vtable exe+0x7D7DA38, slot +0x08 Run = exe+0x4988900)
//   2. FD3D12Thread             (RHISubmissionThread + RHIInterruptThread, vtable exe+0x7261BF8,
//                                slot +0x08 Run = exe+0x2550030)
//   3. 14 UE 5.3 Reserve Workers (FReserveScheduler::StartWorkers "Reserve Worker #%d" TUniqueFunction
//                                callable `lea rcx, [exe+0xDBB970]` at exe+0xDD3319 -> body exe+0xDB82D0)
//
// Why:
//   Without a per-thread FMallocBinned2 TLS free-list cache, every small malloc/free on these threads
//   acquires FMallocBinned2::Mutex (global CRITICAL_SECTION at this+0xC88). In shipping telemetry
//   (w64_diag), these three thread classes generate 46% of all allocator-mutex waits process-wide and
//   12.4-15.4% of OblivionThread busy time during GameThread pair_ms stalls.
//
// How (100% stock UE 5.3 thread-lifecycle parity, zero hot-path overhead):
//   - OblivionThread and FD3D12Thread: atomic 8-byte .rdata vtable slot swap on FRunnable::Run (+0x08).
//     Zero EXE code bytes modified; zero custom ASM stubs; standard MSVC C++ unwind metadata.
//   - Reserve Workers: 4-byte RIP-relative displacement redirect on the sole `lea rcx, [thunk]` inside
//     the "Reserve Worker #%d" creation loop (exe+0xDD331C) -> 16-byte RX near relay (`jmp [rip+0]; dq hook`)
//     -> plain C++ wrapper. Original thunk (exe+0xDBB970) and worker body (exe+0xDB82D0) stay untouched.
//   - Each wrapper runs ONCE at thread start and ONCE at thread exit inside a plain `__try / __finally`:
//       * On entry: if enabled, not detaching, GMalloc != null, Binned2 TLS slot != 0, and
//         TlsGetValue(slot) == nullptr (never clobbering a pre-existing cache!), calls
//         GMalloc->SetupTLSCachesOnCurrentThread() (vtable +0x68) and arms exit cleanup only if
//         TlsGetValue(slot) transitioned to non-null.
//       * On exit (normal return or caught C++/SEH unwind): if armed and not detaching, reloads
//         GMalloc and slot fresh, checks TlsGetValue(slot) != nullptr, and calls
//         GMalloc->ClearAndDisableTLSCachesOnCurrentThread() (vtable +0x70).
//   - Installed strictly before game code starts (LoadStage::InDllMain or LoadStage::BeforeWinMain)
//     with full multi-site rollback verification (memcmp-verified restore; incomplete rollback keeps
//     relay and original target pointers permanently alive).
#include "common.h"
#include "../core/rollback_safe.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace opf {

#ifndef OPF_ENGINE_THREAD_CACHES_TYPES
#define OPF_ENGINE_THREAD_CACHES_TYPES
struct EngineThreadCachesInfo {
    uint32_t fmemSetupRva = 0;          // FMemory::SetupTLSCachesOnCurrentThread (0xE3B5A0)
    uint32_t fmemClearRva = 0;          // FMemory::ClearAndDisableTLSCachesOnCurrentThread (0xE1DB50)
    uint32_t gMallocRva = 0;            // GMalloc global (0x9032560)
    uint32_t binned2VtableRva = 0;      // FMallocBinned2 vtable (0x6E20438)
    uint32_t binned2SetupRva = 0;       // FMallocBinned2::SetupTLSCachesOnCurrentThread (0xE0D650)
    uint32_t binned2ClearRva = 0;       // FMallocBinned2::ClearAndDisableTLSCachesOnCurrentThread (0xE08B40)
    uint32_t tlsSlotRva = 0;            // FMallocBinned2 TLS slot global (0x900B928)
    uint32_t oblivionVtableRva = 0;     // OblivionThread FRunnable vtable (0x7D7DA38)
    uint32_t oblivionRunSlotRva = 0;    // OblivionThread vtable+0x08 Run slot (0x7D7DA40)
    uint32_t oblivionRunRva = 0;        // OblivionThread::Run (0x4988900)
    uint32_t d3d12VtableRva = 0;        // FD3D12Thread FRunnable vtable (0x7261BF8)
    uint32_t d3d12RunSlotRva = 0;       // FD3D12Thread vtable+0x08 Run slot (0x7261C00)
    uint32_t d3d12RunRva = 0;           // FD3D12Thread::Run (0x2550030)
    uint32_t rhiSubCbRva = 0;           // FD3D12DynamicRHI::ProcessSubmissionQueue (0x254A3D0)
    uint32_t rhiIntCbRva = 0;           // FD3D12DynamicRHI::ProcessInterruptQueueUntil (0x254A120)
    uint32_t reserveLeaRva = 0;         // Reserve Worker creation `lea rcx, [thunk]` (0xDD3319)
    uint32_t reserveThunkRva = 0;       // Reserve Worker TUniqueFunction thunk (0xDBB970)
    uint32_t reserveBodyRva = 0;        // Reserve Worker body (0xDB82D0)
};

struct EngineThreadCachesStats {
    uint64_t oblivionInit = 0;
    uint64_t oblivionClean = 0;
    uint64_t reserveInit = 0;
    uint64_t reserveClean = 0;
    uint64_t rhiSubInit = 0;
    uint64_t rhiSubClean = 0;
    uint64_t rhiIntInit = 0;
    uint64_t rhiIntClean = 0;
    uint64_t alreadyHadCache = 0;
    uint64_t skippedUnavailable = 0;
    uint64_t skippedDetaching = 0;
    bool installed = false;
    bool enabled = false;
};
#endif

namespace {

// ---- Byte patterns (verified unique on shipping Steam build 19115871, zero hardcoded RVAs) ----

// FMemory::SetupTLSCachesOnCurrentThread (exe+0xE3B5A0):
//   sub rsp,28h; mov rcx,[GMalloc]; test rcx,rcx; jne +0Ch; call GCreateMalloc;
//   mov rcx,[GMalloc]; mov rax,[rcx]; add rsp,28h; jmp [rax+68h]
constexpr char kFMemSetupPat[] =
    "48 83 EC 28 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 0C E8 ?? ?? ?? ?? "
    "48 8B 0D ?? ?? ?? ?? 48 8B 01 48 83 C4 28 48 FF 60 68";
constexpr size_t kFMemSetupGMalloc1Off = 0x04;
constexpr size_t kFMemSetupGMalloc2Off = 0x15;

// FMemory::ClearAndDisableTLSCachesOnCurrentThread (exe+0xE1DB50):
//   mov rcx,[GMalloc]; test rcx,rcx; je +7; mov rax,[rcx]; jmp [rax+70h]; ret
constexpr char kFMemClearPat[] =
    "48 8B 0D ?? ?? ?? ?? 48 85 C9 74 07 48 8B 01 48 FF 60 70 C3";

// FMallocBinned2::SetupTLSCachesOnCurrentThread (exe+0xE0D650):
//   sub rsp,28h; mov eax,[slot]; test eax,eax; jne +0Ch; call [TlsAlloc];
//   mov [slot],eax; mov ecx,eax; call [TlsGetValue]; test rax,rax; jne ...
constexpr char kBinned2SetupPat[] =
    "48 83 EC 28 8B 05 ?? ?? ?? ?? 85 C0 75 0C FF 15 ?? ?? ?? ?? "
    "89 05 ?? ?? ?? ?? 8B C8 FF 15 ?? ?? ?? ?? 48 85 C0 0F 85";
constexpr size_t kBinned2SetupSlot1Off = 0x04;
constexpr size_t kBinned2SetupTlsAllocOff = 0x0E;
constexpr size_t kBinned2SetupSlot2Off = 0x14;
constexpr size_t kBinned2SetupTlsGetOff = 0x1C;

// FMallocBinned2::ClearAndDisableTLSCachesOnCurrentThread (exe+0xE08B40):
//   push r15; sub rsp,50h; call FlushCurrentThreadCache; mov ecx,[slot];
//   call [TlsGetValue]; mov r15,rax; test rax,rax; je ...
constexpr char kBinned2ClearPat[] =
    "41 57 48 83 EC 50 E8 ?? ?? ?? ?? 8B 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? 4C 8B F8 48 85 C0 0F 84";
constexpr size_t kBinned2ClearSlotOff = 0x0B;
constexpr size_t kBinned2ClearTlsGetOff = 0x11;

// OblivionThread creation (exe+0x48C12ED):
//   mov ecx,8; call new; test rax,rax; je +0Ah; lea rcx,[vtable]; mov [rax],rcx;
//   mov byte ptr [rsp+28h],1; lea rdx,[L"OblivionThread"]; mov r9d,3
constexpr char kOblivionCtorPat[] =
    "B9 08 00 00 00 E8 ?? ?? ?? ?? 48 85 C0 74 0A "
    "48 8D 0D ?? ?? ?? ?? 48 89 08 C6 44 24 28 01 "
    "48 8D 15 ?? ?? ?? ?? 41 B9 03 00 00 00";
constexpr size_t kOblivionVtableLeaOff = 0x0F;
constexpr size_t kOblivionNameLeaOff = 0x1E;

// OblivionThread::Run prologue (exe+0x4988900):
constexpr char kOblivionRunPat[] =
    "48 83 EC 28 E8 ?? ?? ?? ?? 48 85 C0 74 33 48 89 5C 24 30 48 89 7C 24 20 E8 ?? ?? ?? ?? 48 8B F8";

// FD3D12Thread creation (exe+0x254891F: RHIInterruptThread, followed by RHISubmissionThread using same rbp vtable):
constexpr char kD3d12CtorPat[] =
    "E8 ?? ?? ?? ?? 48 8D 2D ?? ?? ?? ?? 48 8B D8 48 85 C0 74 56 "
    "48 89 28 45 33 C9 48 89 78 08 45 33 C0 48 8D 05 ?? ?? ?? ?? "
    "C6 43 18 00 33 D2 48 89 43 10 33 C9 FF 15 ?? ?? ?? ?? "
    "41 B9 03 00 00 00 C6 44 24 28 00 45 33 C0 48 89 43 20 "
    "48 8D 15 ?? ?? ?? ??";
constexpr size_t kD3d12VtableLeaOff = 0x05;
constexpr size_t kD3d12IntCbLeaOff = 0x21;
constexpr size_t kD3d12IntNameLeaOff = 0x4C;

// RHISubmissionThread callback store inside the same InitializeSubmissionPipe function (+0x1B4 after kD3d12CtorPat):
//   lea rax,[ProcessSubmissionQueue]; mov byte ptr [rbx+18h],0; xor edx,edx; mov [rbx+10h],rax
constexpr char kD3d12SubCbPat[] = "48 8D 05 ?? ?? ?? ?? C6 43 18 00 33 D2 48 89 43 10";

// FD3D12Thread::Run prologue (exe+0x2550030):
constexpr char kD3d12RunPat[] =
    "40 53 48 83 EC 20 80 79 18 00 48 8B D9 75 31 90 48 8B 43 10 48 8D 54 24 30 48 8B 4B 08 FF D0";

// Reserve Worker creation loop in FReserveScheduler::StartWorkers (exe+0xDD32AE):
//   lea rdx,[L"Reserve Worker #%d"]; ...; lea rcx,[thunk 0xDBB970]; xor r9d,r9d; mov [rsp+90h],rcx
constexpr char kReserveSpawnPat[] =
    "48 8D 15 ?? ?? ?? ?? 48 89 44 24 68 48 8D 4C 24 50 66 44 89 4C 24 78 E8 ?? ?? ?? ?? "
    "83 7C 24 58 00 48 8D 3D ?? ?? ?? ?? B9 10 00 00 00 48 0F 45 7C 24 50 E8 ?? ?? ?? ?? "
    "33 C9 48 85 C0 74 75 0F 10 44 24 60 48 89 8C 24 A0 00 00 00 4C 8D 84 24 90 00 00 00 "
    "48 8D 0D ?? ?? ?? ?? 44 89 7C 24 30 48 89 8C 24 B0 00 00 00 83 CD 01 "
    "48 8D 0D ?? ?? ?? ?? 45 33 C9 48 89 8C 24 90 00 00 00";
constexpr size_t kReserveFmtLeaOff = 0x00;
constexpr size_t kReserveCallableLeaOff = 0x6B;

// Reserve Worker thread body prologue (exe+0xDB82D0):
constexpr char kReserveBodyPat[] =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 41 56 41 57 48 83 EC 20 "
    "65 48 8B 04 25 58 00 00 00 48 8B F1 8B 15";

constexpr size_t kSetupTlsVtableIndex = 0x68 / sizeof(void*);  // FMalloc::SetupTLSCachesOnCurrentThread
constexpr size_t kClearTlsVtableIndex = 0x70 / sizeof(void*);  // FMalloc::ClearAndDisableTLSCachesOnCurrentThread
constexpr size_t kRelaySize = 16;                              // FF 25 00 00 00 00 <abs64> CC CC

using MallocTlsFn = void (*)(void* self);
using OblivionRunFn = uint32_t (*)(void* self);
using D3d12RunFn = uint32_t (*)(void* self);
using ReserveWorkerFn = void (*)(void* capture);

enum class ThreadKind : uint8_t {
    Oblivion = 0,
    Reserve = 1,
    RhiSubmission = 2,
    RhiInterrupt = 3,
};

struct ResolvedSites {
    void** gMalloc = nullptr;
    uint32_t* tlsSlot = nullptr;
    uint8_t* binned2Vtable = nullptr;
    void** oblivionRunSlot = nullptr;
    uint8_t* oblivionRun = nullptr;
    void** d3d12RunSlot = nullptr;
    uint8_t* d3d12Run = nullptr;
    uint8_t* rhiSubCb = nullptr;
    uint8_t* rhiIntCb = nullptr;
    uint8_t* reserveLea = nullptr;
    uint8_t* reserveThunk = nullptr;
    uint8_t* reserveBody = nullptr;
    EngineThreadCachesInfo info{};
};

// ---- Runtime state (all atomics with trivial destructors so __try / __finally frames stay POD) ----
std::atomic<bool> g_installed{false};
std::atomic<bool> g_enabled{true};
std::atomic<bool> g_processDetaching{false};

std::atomic<void* const*> g_gMalloc{nullptr};
std::atomic<const volatile uint32_t*> g_tlsSlot{nullptr};
std::atomic<OblivionRunFn> g_origOblivionRun{nullptr};
std::atomic<D3d12RunFn> g_origD3d12Run{nullptr};
std::atomic<ReserveWorkerFn> g_origReserveThunk{nullptr};
std::atomic<void*> g_rhiSubCb{nullptr};
std::atomic<void*> g_rhiIntCb{nullptr};

uint8_t* g_installedRelay = nullptr;
EngineThreadCachesInfo g_installedInfo{};

// Telemetry counters
std::atomic<uint64_t> g_oblivionInit{0}, g_oblivionClean{0};
std::atomic<uint64_t> g_reserveInit{0}, g_reserveClean{0};
std::atomic<uint64_t> g_rhiSubInit{0}, g_rhiSubClean{0};
std::atomic<uint64_t> g_rhiIntInit{0}, g_rhiIntClean{0};
std::atomic<uint64_t> g_alreadyHadCache{0};
std::atomic<uint64_t> g_skippedUnavailable{0};
std::atomic<uint64_t> g_skippedDetaching{0};
uint64_t g_lastLoggedSum = 0;

bool Rel32Fits(int64_t rel) { return rel == static_cast<int32_t>(rel); }

bool HasValidPeHeader(const uint8_t* base)
{
    if (!base) return false;
    const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x4000) return false;
    const auto* const nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    return nt->Signature == IMAGE_NT_SIGNATURE && nt->FileHeader.Machine == IMAGE_FILE_MACHINE_AMD64;
}

bool RdataWideEquals(const Section& rdata, const uint8_t* ptr, const wchar_t* expected)
{
    if (!ptr || !expected || !rdata.Contains(ptr)) return false;
    const size_t bytes = (wcslen(expected) + 1) * sizeof(wchar_t);
    if (static_cast<size_t>(rdata.end - ptr) < bytes) return false;
    return memcmp(ptr, expected, bytes) == 0;
}

uint8_t* FindUniqueText(const GameModule& game, const char* patText, const char* what, const char** why)
{
    const auto hits = FindAll(game.text, ParsePattern(patText));
    if (hits.size() != 1) {
        if (why) *why = what;
        return nullptr;
    }
    return hits[0];
}

void RecordInit(ThreadKind kind)
{
    switch (kind) {
    case ThreadKind::Oblivion:      g_oblivionInit.fetch_add(1, std::memory_order_relaxed); break;
    case ThreadKind::Reserve:       g_reserveInit.fetch_add(1, std::memory_order_relaxed); break;
    case ThreadKind::RhiSubmission: g_rhiSubInit.fetch_add(1, std::memory_order_relaxed); break;
    case ThreadKind::RhiInterrupt:  g_rhiIntInit.fetch_add(1, std::memory_order_relaxed); break;
    }
}

void RecordClean(ThreadKind kind)
{
    switch (kind) {
    case ThreadKind::Oblivion:      g_oblivionClean.fetch_add(1, std::memory_order_relaxed); break;
    case ThreadKind::Reserve:       g_reserveClean.fetch_add(1, std::memory_order_relaxed); break;
    case ThreadKind::RhiSubmission: g_rhiSubClean.fetch_add(1, std::memory_order_relaxed); break;
    case ThreadKind::RhiInterrupt:  g_rhiIntClean.fetch_add(1, std::memory_order_relaxed); break;
    }
}

// Entry setup: returns true ONLY if THIS call transitioned the thread's TLS cache from null -> non-null.
bool EnterThreadTlsCache(ThreadKind kind)
{
    if (!g_enabled.load(std::memory_order_acquire)) return false;
    if (g_processDetaching.load(std::memory_order_acquire)) return false;

    void* const* const gMallocPtr = g_gMalloc.load(std::memory_order_acquire);
    const volatile uint32_t* const tlsSlotPtr = g_tlsSlot.load(std::memory_order_acquire);
    if (!gMallocPtr || !tlsSlotPtr) {
        g_skippedUnavailable.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void* const mallocObj = *reinterpret_cast<void* const volatile*>(gMallocPtr);
    const uint32_t slot = *tlsSlotPtr;
    if (!mallocObj || slot == 0 || slot == TLS_OUT_OF_INDEXES) {
        g_skippedUnavailable.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const DWORD savedErr = GetLastError();
    void* const before = TlsGetValue(slot);
    if (before != nullptr) {
        // Thread already owns a TLS cache (e.g., set by engine or another layer): leave untouched and never clear on exit.
        g_alreadyHadCache.fetch_add(1, std::memory_order_relaxed);
        SetLastError(savedErr);
        return false;
    }

    void* const* const vt = *reinterpret_cast<void* const* const*>(mallocObj);
    const MallocTlsFn setupFn = vt ? reinterpret_cast<MallocTlsFn>(vt[kSetupTlsVtableIndex]) : nullptr;
    if (!setupFn) {
        g_skippedUnavailable.fetch_add(1, std::memory_order_relaxed);
        SetLastError(savedErr);
        return false;
    }

    setupFn(mallocObj);

    const uint32_t slotAfter = *tlsSlotPtr;
    const bool created = (slotAfter != 0 && slotAfter != TLS_OUT_OF_INDEXES && TlsGetValue(slotAfter) != nullptr);
    SetLastError(savedErr);
    if (!created) {
        g_skippedUnavailable.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    RecordInit(kind);
    return true;
}

// Exit cleanup: runs only when EnterThreadTlsCache created the thread's TLS cache and process is not detaching.
void ExitThreadTlsCache(ThreadKind kind)
{
    if (g_processDetaching.load(std::memory_order_acquire)) {
        g_skippedDetaching.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    void* const* const gMallocPtr = g_gMalloc.load(std::memory_order_acquire);
    const volatile uint32_t* const tlsSlotPtr = g_tlsSlot.load(std::memory_order_acquire);
    if (!gMallocPtr || !tlsSlotPtr) return;

    void* const mallocObj = *reinterpret_cast<void* const volatile*>(gMallocPtr);
    const uint32_t slot = *tlsSlotPtr;
    if (!mallocObj || slot == 0 || slot == TLS_OUT_OF_INDEXES) return;

    const DWORD savedErr = GetLastError();
    if (TlsGetValue(slot) == nullptr) {
        SetLastError(savedErr);
        return;
    }

    void* const* const vt = *reinterpret_cast<void* const* const*>(mallocObj);
    const MallocTlsFn clearFn = vt ? reinterpret_cast<MallocTlsFn>(vt[kClearTlsVtableIndex]) : nullptr;
    if (!clearFn) {
        SetLastError(savedErr);
        return;
    }

    clearFn(mallocObj);
    SetLastError(savedErr);
    RecordClean(kind);
}

// ---- Plain C++ thread lifecycle wrappers (standard MSVC unwind info, __try/__finally safe for C++ & SEH) ----

uint32_t OblivionThreadRunHook(void* self)
{
    const OblivionRunFn orig = g_origOblivionRun.load(std::memory_order_acquire);
    if (!orig) return 0;
    const bool didSetup = EnterThreadTlsCache(ThreadKind::Oblivion);
    uint32_t ret = 0;
    __try {
        ret = orig(self);
    } __finally {
        if (didSetup) ExitThreadTlsCache(ThreadKind::Oblivion);
    }
    return ret;
}

uint32_t D3d12ThreadRunHook(void* self)
{
    const D3d12RunFn orig = g_origD3d12Run.load(std::memory_order_acquire);
    if (!orig) return 0;
    ThreadKind kind = ThreadKind::RhiSubmission;
    void* const intCb = g_rhiIntCb.load(std::memory_order_acquire);
    if (self && intCb) {
        void* const cb = *reinterpret_cast<void* const*>(static_cast<const uint8_t*>(self) + 0x10);
        if (cb == intCb) kind = ThreadKind::RhiInterrupt;
    }
    const bool didSetup = EnterThreadTlsCache(kind);
    uint32_t ret = 0;
    __try {
        ret = orig(self);
    } __finally {
        if (didSetup) ExitThreadTlsCache(kind);
    }
    return ret;
}

void ReserveWorkerRunHook(void* capture)
{
    const ReserveWorkerFn orig = g_origReserveThunk.load(std::memory_order_acquire);
    if (!orig) return;
    const bool didSetup = EnterThreadTlsCache(ThreadKind::Reserve);
    __try {
        orig(capture);
    } __finally {
        if (didSetup) ExitThreadTlsCache(ThreadKind::Reserve);
    }
}

// ---- Pattern discovery (read-only, zero writes) ----

bool DiscoverSites(const GameModule& game, ResolvedSites* out, const char** why)
{
    if (why) *why = nullptr;
    if (!out) return false;
    *out = {};
    if (!game.base || !game.text.begin || !game.text.end || !game.rdata.begin || !game.rdata.end ||
        !game.data.begin || !game.data.end || game.text.end <= game.text.begin ||
        game.rdata.end <= game.rdata.begin || game.data.end <= game.data.begin ||
        !HasValidPeHeader(game.base)) {
        if (why) *why = "invalid game module layout";
        return false;
    }

    const auto rvaOf = [&](const void* p) -> uint32_t {
        return static_cast<uint32_t>(static_cast<const uint8_t*>(p) - game.base);
    };

    void** const impTlsAlloc = FindImportSlot(game.base, "KERNEL32.dll", "TlsAlloc");
    void** const impTlsGetValue = FindImportSlot(game.base, "KERNEL32.dll", "TlsGetValue");
    if (!impTlsAlloc || !impTlsGetValue) {
        if (why) *why = "KERNEL32 TlsAlloc / TlsGetValue imports not found";
        return false;
    }

    // 1. FMemory::SetupTLSCachesOnCurrentThread & ClearAndDisableTLSCachesOnCurrentThread -> GMalloc
    uint8_t* const fmemSetup = FindUniqueText(game, kFMemSetupPat, "FMemory::SetupTLSCachesOnCurrentThread not found uniquely", why);
    if (!fmemSetup) return false;
    uint8_t* const gMalloc1 = RipTarget(fmemSetup + kFMemSetupGMalloc1Off, 3, 7);
    uint8_t* const gMalloc2 = RipTarget(fmemSetup + kFMemSetupGMalloc2Off, 3, 7);
    if (gMalloc1 != gMalloc2 || !game.data.Contains(gMalloc1) || (reinterpret_cast<uintptr_t>(gMalloc1) & 7) != 0) {
        if (why) *why = "GMalloc cross-check failed in FMemory::SetupTLSCachesOnCurrentThread";
        return false;
    }

    uint8_t* const fmemClear = FindUniqueText(game, kFMemClearPat, "FMemory::ClearAndDisableTLSCachesOnCurrentThread not found uniquely", why);
    if (!fmemClear) return false;
    if (RipTarget(fmemClear, 3, 7) != gMalloc1) {
        if (why) *why = "GMalloc mismatch between FMemory::Setup and Clear";
        return false;
    }

    // 2. FMallocBinned2::SetupTLSCachesOnCurrentThread & ClearAndDisableTLSCachesOnCurrentThread -> TLS slot & vtable
    uint8_t* const binned2Setup = FindUniqueText(game, kBinned2SetupPat, "FMallocBinned2::SetupTLSCachesOnCurrentThread not found uniquely", why);
    if (!binned2Setup) return false;
    uint8_t* const slot1 = RipTarget(binned2Setup + kBinned2SetupSlot1Off, 2, 6);
    uint8_t* const slot2 = RipTarget(binned2Setup + kBinned2SetupSlot2Off, 2, 6);
    if (slot1 != slot2 || !game.data.Contains(slot1) || (reinterpret_cast<uintptr_t>(slot1) & 3) != 0 ||
        RipTarget(binned2Setup + kBinned2SetupTlsAllocOff, 2, 6) != reinterpret_cast<uint8_t*>(impTlsAlloc) ||
        RipTarget(binned2Setup + kBinned2SetupTlsGetOff, 2, 6) != reinterpret_cast<uint8_t*>(impTlsGetValue)) {
        if (why) *why = "FMallocBinned2::SetupTLSCachesOnCurrentThread TLS slot / IAT check failed";
        return false;
    }

    uint8_t* const binned2Clear = FindUniqueText(game, kBinned2ClearPat, "FMallocBinned2::ClearAndDisableTLSCachesOnCurrentThread not found uniquely", why);
    if (!binned2Clear) return false;
    if (RipTarget(binned2Clear + kBinned2ClearSlotOff, 2, 6) != slot1 ||
        RipTarget(binned2Clear + kBinned2ClearTlsGetOff, 2, 6) != reinterpret_cast<uint8_t*>(impTlsGetValue)) {
        if (why) *why = "FMallocBinned2::ClearAndDisableTLSCachesOnCurrentThread TLS slot / IAT check failed";
        return false;
    }

    // Locate unique adjacent {binned2Setup, binned2Clear} pair at vtable+0x68 / +0x70 in .rdata.
    uint8_t* binned2Vtable = nullptr;
    {
        const uintptr_t alignedBegin = (reinterpret_cast<uintptr_t>(game.rdata.begin) + 7) & ~uintptr_t{7};
        const auto* const beginQ = reinterpret_cast<const uint8_t* const*>(alignedBegin);
        const size_t countQ = game.rdata.end > reinterpret_cast<const uint8_t*>(alignedBegin)
                                  ? static_cast<size_t>(game.rdata.end - reinterpret_cast<const uint8_t*>(alignedBegin)) / sizeof(void*)
                                  : 0;
        size_t matches = 0;
        for (size_t i = 0; i + 1 < countQ; ++i) {
            if (beginQ[i] == binned2Setup && beginQ[i + 1] == binned2Clear) {
                const uint8_t* const slotAddr = reinterpret_cast<const uint8_t*>(&beginQ[i]);
                if (slotAddr >= game.rdata.begin + 0x68) {
                    binned2Vtable = const_cast<uint8_t*>(slotAddr - 0x68);
                    ++matches;
                }
            }
        }
        if (matches != 1 || !binned2Vtable) {
            if (why) *why = "FMallocBinned2 vtable (+0x68/+0x70) not found uniquely in .rdata";
            return false;
        }
    }

    // 3. OblivionThread FRunnable vtable + Run slot (+0x08)
    uint8_t* const obCtor = FindUniqueText(game, kOblivionCtorPat, "OblivionThread creation site not found uniquely", why);
    if (!obCtor) return false;
    uint8_t* const obVtable = RipTarget(obCtor + kOblivionVtableLeaOff, 3, 7);
    uint8_t* const obName = RipTarget(obCtor + kOblivionNameLeaOff, 3, 7);
    if (!RdataWideEquals(game.rdata, obName, L"OblivionThread")) {
        if (why) *why = "OblivionThread name string mismatch";
        return false;
    }
    if (!game.rdata.Contains(obVtable) || !game.rdata.Contains(obVtable + 0x2F) ||
        (reinterpret_cast<uintptr_t>(obVtable) & 7) != 0) {
        if (why) *why = "OblivionThread vtable outside .rdata or unaligned";
        return false;
    }
    void** const obRunSlot = reinterpret_cast<void**>(obVtable + 0x08);
    uint8_t* const obRun = static_cast<uint8_t*>(*obRunSlot);
    const Pattern pObRun = ParsePattern(kOblivionRunPat);
    if (!game.text.Contains(obRun) || !game.text.Contains(obRun + pObRun.size() - 1) ||
        !MatchesAtCallable(obRun, pObRun, "EngineThreadCaches OblivionThread::Run")) {
        if (why) *why = "OblivionThread::Run prologue check failed";
        return false;
    }

    // 4. FD3D12Thread FRunnable vtable + Run slot (+0x08) (shared by RHISubmissionThread and RHIInterruptThread)
    uint8_t* const d3dCtor = FindUniqueText(game, kD3d12CtorPat, "FD3D12Thread creation site not found uniquely", why);
    if (!d3dCtor) return false;
    uint8_t* const d3dVtable = RipTarget(d3dCtor + kD3d12VtableLeaOff, 3, 7);
    uint8_t* const intCb = RipTarget(d3dCtor + kD3d12IntCbLeaOff, 3, 7);
    uint8_t* const intName = RipTarget(d3dCtor + kD3d12IntNameLeaOff, 3, 7);
    if (!RdataWideEquals(game.rdata, intName, L"RHIInterruptThread") || !game.text.Contains(intCb)) {
        if (why) *why = "FD3D12Thread RHIInterruptThread check failed";
        return false;
    }
    if (!game.rdata.Contains(d3dVtable) || !game.rdata.Contains(d3dVtable + 0x2F) ||
        (reinterpret_cast<uintptr_t>(d3dVtable) & 7) != 0) {
        if (why) *why = "FD3D12Thread vtable outside .rdata or unaligned";
        return false;
    }
    void** const d3dRunSlot = reinterpret_cast<void**>(d3dVtable + 0x08);
    uint8_t* const d3dRun = static_cast<uint8_t*>(*d3dRunSlot);
    const Pattern pD3dRun = ParsePattern(kD3d12RunPat);
    if (!game.text.Contains(d3dRun) || !game.text.Contains(d3dRun + pD3dRun.size() - 1) ||
        !MatchesAtCallable(d3dRun, pD3dRun, "EngineThreadCaches FD3D12Thread::Run")) {
        if (why) *why = "FD3D12Thread::Run prologue check failed";
        return false;
    }

    // Cross-verify RHISubmissionThread creation right after RHIInterruptThread in the same function.
    uint8_t* subCb = nullptr;
    {
        const Pattern pSub = ParsePattern(kD3d12SubCbPat);
        uint8_t* const scanStart = d3dCtor + kD3d12IntNameLeaOff + 7;
        uint8_t* const scanEnd = (scanStart + 0x220 <= game.text.end) ? (scanStart + 0x220) : game.text.end;
        for (uint8_t* p = scanStart; p + pSub.size() <= scanEnd; ++p) {
            if (!MatchesAt(p, pSub)) continue;
            uint8_t* const candCb = RipTarget(p, 3, 7);
            if (!game.text.Contains(candCb)) continue;
            uint8_t* const nmEnd = (p + 0x50 <= game.text.end) ? (p + 0x50) : game.text.end;
            for (uint8_t* q = p + pSub.size(); q + 7 <= nmEnd; ++q) {
                if (q[0] == 0x48 && q[1] == 0x8D && q[2] == 0x15 &&
                    RdataWideEquals(game.rdata, RipTarget(q, 3, 7), L"RHISubmissionThread")) {
                    subCb = candCb;
                    break;
                }
            }
            if (subCb) break;
        }
        if (!subCb) {
            if (why) *why = "RHISubmissionThread sibling check failed";
            return false;
        }
    }

    // 5. Reserve Worker creation site (`lea rcx, [thunk]` -> `jmp body`)
    uint8_t* const resSpawn = FindUniqueText(game, kReserveSpawnPat, "Reserve Worker creation site not found uniquely", why);
    if (!resSpawn) return false;
    if (!RdataWideEquals(game.rdata, RipTarget(resSpawn + kReserveFmtLeaOff, 3, 7), L"Reserve Worker #%d")) {
        if (why) *why = "Reserve Worker format string mismatch";
        return false;
    }
    uint8_t* const resLea = resSpawn + kReserveCallableLeaOff;
    uint8_t* const resThunk = RipTarget(resLea, 3, 7);
    if (!game.text.Contains(resThunk) || !game.text.Contains(resThunk + 4) || resThunk[0] != 0xE9) {
        if (why) *why = "Reserve Worker callable thunk is not expected E9 jump";
        return false;
    }
    uint8_t* const resBody = RipTarget(resThunk, 1, 5);
    const Pattern pResBody = ParsePattern(kReserveBodyPat);
    if (!game.text.Contains(resBody) || !game.text.Contains(resBody + pResBody.size() - 1) ||
        !MatchesAtCallable(resBody, pResBody, "EngineThreadCaches ReserveWorker body")) {
        if (why) *why = "Reserve Worker body prologue check failed";
        return false;
    }

    out->gMalloc = reinterpret_cast<void**>(gMalloc1);
    out->tlsSlot = reinterpret_cast<uint32_t*>(slot1);
    out->binned2Vtable = binned2Vtable;
    out->oblivionRunSlot = obRunSlot;
    out->oblivionRun = obRun;
    out->d3d12RunSlot = d3dRunSlot;
    out->d3d12Run = d3dRun;
    out->rhiSubCb = subCb;
    out->rhiIntCb = intCb;
    out->reserveLea = resLea;
    out->reserveThunk = resThunk;
    out->reserveBody = resBody;

    out->info.fmemSetupRva = rvaOf(fmemSetup);
    out->info.fmemClearRva = rvaOf(fmemClear);
    out->info.gMallocRva = rvaOf(gMalloc1);
    out->info.binned2VtableRva = rvaOf(binned2Vtable);
    out->info.binned2SetupRva = rvaOf(binned2Setup);
    out->info.binned2ClearRva = rvaOf(binned2Clear);
    out->info.tlsSlotRva = rvaOf(slot1);
    out->info.oblivionVtableRva = rvaOf(obVtable);
    out->info.oblivionRunSlotRva = rvaOf(obRunSlot);
    out->info.oblivionRunRva = rvaOf(obRun);
    out->info.d3d12VtableRva = rvaOf(d3dVtable);
    out->info.d3d12RunSlotRva = rvaOf(d3dRunSlot);
    out->info.d3d12RunRva = rvaOf(d3dRun);
    out->info.rhiSubCbRva = rvaOf(subCb);
    out->info.rhiIntCbRva = rvaOf(intCb);
    out->info.reserveLeaRva = rvaOf(resLea);
    out->info.reserveThunkRva = rvaOf(resThunk);
    out->info.reserveBodyRva = rvaOf(resBody);
    return true;
}

// ---- Multi-site installation with verified rollback ----

struct InstallOps {
    uint8_t* (*allocNear)(size_t bytes) = &AllocNearGame;
    rollback::RollbackOps rb{};
};

void PublishRuntimeTargets(const ResolvedSites& s)
{
    g_gMalloc.store(s.gMalloc, std::memory_order_release);
    g_tlsSlot.store(s.tlsSlot, std::memory_order_release);
    g_origOblivionRun.store(reinterpret_cast<OblivionRunFn>(s.oblivionRun), std::memory_order_release);
    g_origD3d12Run.store(reinterpret_cast<D3d12RunFn>(s.d3d12Run), std::memory_order_release);
    g_origReserveThunk.store(reinterpret_cast<ReserveWorkerFn>(s.reserveThunk), std::memory_order_release);
    g_rhiSubCb.store(s.rhiSubCb, std::memory_order_release);
    g_rhiIntCb.store(s.rhiIntCb, std::memory_order_release);
}

void ClearRuntimeTargets()
{
    g_gMalloc.store(nullptr, std::memory_order_release);
    g_tlsSlot.store(nullptr, std::memory_order_release);
    g_origOblivionRun.store(nullptr, std::memory_order_release);
    g_origD3d12Run.store(nullptr, std::memory_order_release);
    g_origReserveThunk.store(nullptr, std::memory_order_release);
    g_rhiSubCb.store(nullptr, std::memory_order_release);
    g_rhiIntCb.store(nullptr, std::memory_order_release);
}

bool InstallSites(const ResolvedSites& sites, const InstallOps& ops, uint8_t** outRelay, const char** why)
{
    if (outRelay) *outRelay = nullptr;
    if (why) *why = nullptr;
    if (!sites.gMalloc || !sites.tlsSlot || !sites.oblivionRunSlot || !sites.oblivionRun ||
        !sites.d3d12RunSlot || !sites.d3d12Run || !sites.reserveLea || !sites.reserveThunk) {
        if (why) *why = "incomplete resolved sites";
        return false;
    }

    const auto freeFn = ops.rb.freeCode ? ops.rb.freeCode : &FreeOwnCode;

    // 1. Allocate & finalize RX near relay BEFORE modifying any game byte or vtable slot.
    uint8_t* const relay = ops.allocNear(kRelaySize);
    if (!relay) {
        if (why) *why = "no near executable memory for ReserveWorker relay";
        return false;
    }
    const int64_t rel = relay - (sites.reserveLea + 7);
    if (!Rel32Fits(rel)) {
        (void)freeFn(relay);
        if (why) *why = "ReserveWorker relay out of rel32 reach";
        return false;
    }

    uint8_t relayCode[kRelaySize] = {0xFF, 0x25, 0x00, 0x00, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0xCC, 0xCC};
    void* const reserveHookAddr = reinterpret_cast<void*>(&ReserveWorkerRunHook);
    memcpy(relayCode + 6, &reserveHookAddr, sizeof reserveHookAddr);
    memcpy(relay, relayCode, sizeof relayCode);

    if (!rollback::SealExecMemoryOrFree(relay, kRelaySize, "threadcaches", ops.rb)) {
        if (why) *why = "VirtualProtect/FlushInstructionCache failed on ReserveWorker relay";
        return false;
    }

    // 2. Publish original targets before touching any hook site.
    PublishRuntimeTargets(sites);

    uint8_t newDispBytes[4] = {};
    const int32_t rel32 = static_cast<int32_t>(rel);
    memcpy(newDispBytes, &rel32, 4);

    const rollback::PatchSite patchSites[3] = {
        rollback::PatchSite::MakePointer(sites.oblivionRunSlot, reinterpret_cast<void*>(&OblivionThreadRunHook)),
        rollback::PatchSite::MakePointer(sites.d3d12RunSlot, reinterpret_cast<void*>(&D3d12ThreadRunHook)),
        rollback::PatchSite::MakeCode(sites.reserveLea + 3, newDispBytes, sizeof newDispBytes),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(patchSites, 3), relay, {}, /*liveExposed=*/false, "threadcaches", ops.rb);
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            ClearRuntimeTargets();
        }
        if (why) {
            if (outcome.snapshotFailed) *why = "site snapshot failed";
            else if (outcome.failedSite == 0) *why = "OblivionThread vtable slot write failed";
            else if (outcome.failedSite == 1) *why = "FD3D12Thread vtable slot write failed";
            else *why = "ReserveWorker LEA displacement write failed";
        }
        return false;
    }

    if (outRelay) *outRelay = relay;
    return true;
}

}  // namespace

// ---- Public API ----

bool EngineThreadCachesDiscover(const GameModule& game, EngineThreadCachesInfo* out, const char** why)
{
    ResolvedSites sites{};
    if (!DiscoverSites(game, &sites, why)) return false;
    if (out) *out = sites.info;
    return true;
}

bool InstallEngineThreadCaches(bool beforeGameCode)
{
    if (g_installed.load(std::memory_order_acquire)) return true;
    const LoadStage stage = CurrentLoadStage();
    if (!beforeGameCode || (stage != LoadStage::InDllMain && stage != LoadStage::BeforeWinMain)) {
        Log("[threadcaches] EngineThreadCaches: only installed before game code starts (stage: %s): not installed",
            LoadStageName(stage));
        return false;
    }

    const GameModule& game = Game();
    ResolvedSites sites{};
    const char* why = nullptr;
    if (!DiscoverSites(game, &sites, &why)) {
        Log("[threadcaches] EngineThreadCaches not installed: %s", why ? why : "discovery failed");
        return false;
    }

    uint8_t* relay = nullptr;
    const InstallOps ops{};
    if (!InstallSites(sites, ops, &relay, &why)) {
        Log("[threadcaches] EngineThreadCaches not installed: %s", why ? why : "site installation failed");
        return false;
    }

    g_installedRelay = relay;
    g_installedInfo = sites.info;
    g_processDetaching.store(false, std::memory_order_release);
    g_installed.store(true, std::memory_order_release);

    Log("[threadcaches] installed: OblivionThread vt+0x08 exe+0x%X (Run exe+0x%X), "
        "FD3D12Thread vt+0x08 exe+0x%X (Run exe+0x%X), ReserveWorker lea exe+0x%X -> relay %p (thunk exe+0x%X, body exe+0x%X); "
        "GMalloc exe+0x%X, Binned2 TLS slot exe+0x%X",
        sites.info.oblivionRunSlotRva, sites.info.oblivionRunRva,
        sites.info.d3d12RunSlotRva, sites.info.d3d12RunRva,
        sites.info.reserveLeaRva, static_cast<void*>(relay), sites.info.reserveThunkRva, sites.info.reserveBodyRva,
        sites.info.gMallocRva, sites.info.tlsSlotRva);
    return true;
}

void SetEngineThreadCaches(bool enabled)
{
    const bool was = g_enabled.exchange(enabled, std::memory_order_acq_rel);
    if (was == enabled) return;
    if (g_installed.load(std::memory_order_acquire)) {
        Log("[threadcaches] EngineThreadCaches %s", enabled ? "enabled" : "disabled (new engine threads pass through)");
    }
}

bool EngineThreadCachesInstalled()
{
    return g_installed.load(std::memory_order_acquire);
}

void ShutdownEngineThreadCaches(bool otherThreadsEnded)
{
    (void)otherThreadsEnded;
    g_processDetaching.store(true, std::memory_order_release);
}

void EngineThreadCachesGetStats(EngineThreadCachesStats* out)
{
    if (!out) return;
    out->oblivionInit = g_oblivionInit.load(std::memory_order_relaxed);
    out->oblivionClean = g_oblivionClean.load(std::memory_order_relaxed);
    out->reserveInit = g_reserveInit.load(std::memory_order_relaxed);
    out->reserveClean = g_reserveClean.load(std::memory_order_relaxed);
    out->rhiSubInit = g_rhiSubInit.load(std::memory_order_relaxed);
    out->rhiSubClean = g_rhiSubClean.load(std::memory_order_relaxed);
    out->rhiIntInit = g_rhiIntInit.load(std::memory_order_relaxed);
    out->rhiIntClean = g_rhiIntClean.load(std::memory_order_relaxed);
    out->alreadyHadCache = g_alreadyHadCache.load(std::memory_order_relaxed);
    out->skippedUnavailable = g_skippedUnavailable.load(std::memory_order_relaxed);
    out->skippedDetaching = g_skippedDetaching.load(std::memory_order_relaxed);
    out->installed = g_installed.load(std::memory_order_acquire);
    out->enabled = g_enabled.load(std::memory_order_acquire);
}

void LogEngineThreadCachesStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    EngineThreadCachesStats s{};
    EngineThreadCachesGetStats(&s);
    const uint64_t sum = s.oblivionInit + s.oblivionClean + s.reserveInit + s.reserveClean +
                         s.rhiSubInit + s.rhiSubClean + s.rhiIntInit + s.rhiIntClean +
                         s.alreadyHadCache + s.skippedUnavailable + s.skippedDetaching;
    if (sum == 0 || sum == g_lastLoggedSum) return;
    g_lastLoggedSum = sum;
    Log("[threadcaches] init(oblivion=%llu reserve=%llu rhiSub=%llu rhiInt=%llu) "
        "clean(oblivion=%llu reserve=%llu rhiSub=%llu rhiInt=%llu) "
        "already=%llu skipped=%llu detachSkip=%llu",
        static_cast<unsigned long long>(s.oblivionInit),
        static_cast<unsigned long long>(s.reserveInit),
        static_cast<unsigned long long>(s.rhiSubInit),
        static_cast<unsigned long long>(s.rhiIntInit),
        static_cast<unsigned long long>(s.oblivionClean),
        static_cast<unsigned long long>(s.reserveClean),
        static_cast<unsigned long long>(s.rhiSubClean),
        static_cast<unsigned long long>(s.rhiIntClean),
        static_cast<unsigned long long>(s.alreadyHadCache),
        static_cast<unsigned long long>(s.skippedUnavailable),
        static_cast<unsigned long long>(s.skippedDetaching));
}

// ---- Self-test support (never called by production paths) ----

void* EngineThreadCachesTestRelay() { return g_installedRelay; }
void* EngineThreadCachesTestOblivionHook() { return reinterpret_cast<void*>(&OblivionThreadRunHook); }
void* EngineThreadCachesTestD3d12Hook() { return reinterpret_cast<void*>(&D3d12ThreadRunHook); }
void* EngineThreadCachesTestReserveHook() { return reinterpret_cast<void*>(&ReserveWorkerRunHook); }

struct EngineThreadCachesSavedState {
    void* const* gMalloc = nullptr;
    const volatile uint32_t* tlsSlot = nullptr;
    OblivionRunFn origOblivion = nullptr;
    D3d12RunFn origD3d12 = nullptr;
    ReserveWorkerFn origReserve = nullptr;
    void* rhiSubCb = nullptr;
    void* rhiIntCb = nullptr;
    bool enabled = true;
    bool detaching = false;
};

static EngineThreadCachesSavedState g_testSaved{};
static bool g_testSavedValid = false;

void EngineThreadCachesTestResetCounters()
{
    g_oblivionInit.store(0, std::memory_order_relaxed);
    g_oblivionClean.store(0, std::memory_order_relaxed);
    g_reserveInit.store(0, std::memory_order_relaxed);
    g_reserveClean.store(0, std::memory_order_relaxed);
    g_rhiSubInit.store(0, std::memory_order_relaxed);
    g_rhiSubClean.store(0, std::memory_order_relaxed);
    g_rhiIntInit.store(0, std::memory_order_relaxed);
    g_rhiIntClean.store(0, std::memory_order_relaxed);
    g_alreadyHadCache.store(0, std::memory_order_relaxed);
    g_skippedUnavailable.store(0, std::memory_order_relaxed);
    g_skippedDetaching.store(0, std::memory_order_relaxed);
    g_lastLoggedSum = 0;
}

void EngineThreadCachesTestBeginFake(void* const* fakeGMalloc, const uint32_t* fakeTlsSlot,
                                     uint32_t (*fakeOblivion)(void*), uint32_t (*fakeD3d12)(void*),
                                     void (*fakeReserve)(void*), void* fakeSubCb, void* fakeIntCb)
{
    if (!g_testSavedValid) {
        g_testSaved.gMalloc = g_gMalloc.load(std::memory_order_acquire);
        g_testSaved.tlsSlot = g_tlsSlot.load(std::memory_order_acquire);
        g_testSaved.origOblivion = g_origOblivionRun.load(std::memory_order_acquire);
        g_testSaved.origD3d12 = g_origD3d12Run.load(std::memory_order_acquire);
        g_testSaved.origReserve = g_origReserveThunk.load(std::memory_order_acquire);
        g_testSaved.rhiSubCb = g_rhiSubCb.load(std::memory_order_acquire);
        g_testSaved.rhiIntCb = g_rhiIntCb.load(std::memory_order_acquire);
        g_testSaved.enabled = g_enabled.load(std::memory_order_acquire);
        g_testSaved.detaching = g_processDetaching.load(std::memory_order_acquire);
        g_testSavedValid = true;
    }
    EngineThreadCachesTestResetCounters();
    g_gMalloc.store(fakeGMalloc, std::memory_order_release);
    g_tlsSlot.store(fakeTlsSlot, std::memory_order_release);
    g_origOblivionRun.store(fakeOblivion, std::memory_order_release);
    g_origD3d12Run.store(fakeD3d12, std::memory_order_release);
    g_origReserveThunk.store(fakeReserve, std::memory_order_release);
    g_rhiSubCb.store(fakeSubCb, std::memory_order_release);
    g_rhiIntCb.store(fakeIntCb, std::memory_order_release);
    g_enabled.store(true, std::memory_order_release);
    g_processDetaching.store(false, std::memory_order_release);
}

void EngineThreadCachesTestSetDetaching(bool detaching)
{
    g_processDetaching.store(detaching, std::memory_order_release);
}

void EngineThreadCachesTestEndFake()
{
    if (!g_testSavedValid) return;
    g_gMalloc.store(g_testSaved.gMalloc, std::memory_order_release);
    g_tlsSlot.store(g_testSaved.tlsSlot, std::memory_order_release);
    g_origOblivionRun.store(g_testSaved.origOblivion, std::memory_order_release);
    g_origD3d12Run.store(g_testSaved.origD3d12, std::memory_order_release);
    g_origReserveThunk.store(g_testSaved.origReserve, std::memory_order_release);
    g_rhiSubCb.store(g_testSaved.rhiSubCb, std::memory_order_release);
    g_rhiIntCb.store(g_testSaved.rhiIntCb, std::memory_order_release);
    g_enabled.store(g_testSaved.enabled, std::memory_order_release);
    g_processDetaching.store(g_testSaved.detaching, std::memory_order_release);
    EngineThreadCachesTestResetCounters();
    g_testSavedValid = false;
}

// Exercises every multi-site rollback scenario on synthetic memory without touching the mapped game PE.
// Returns a bitmask of failures (0 = all 7 rollback scenarios passed).
uint32_t EngineThreadCachesTestRollbackHardening()
{
    // Save live globals so testing InstallSites never disturbs the installed state.
    const EngineThreadCachesSavedState saved{
        g_gMalloc.load(std::memory_order_acquire),
        g_tlsSlot.load(std::memory_order_acquire),
        g_origOblivionRun.load(std::memory_order_acquire),
        g_origD3d12Run.load(std::memory_order_acquire),
        g_origReserveThunk.load(std::memory_order_acquire),
        g_rhiSubCb.load(std::memory_order_acquire),
        g_rhiIntCb.load(std::memory_order_acquire),
        g_enabled.load(std::memory_order_acquire),
        g_processDetaching.load(std::memory_order_acquire),
    };

    struct RbHarness {
        uint8_t* region = nullptr;
        uint8_t* relayBuf = nullptr;
        bool relayFreed = false;
        bool failProtectRx = false;
        bool failFlushIcache = false;
        bool forceFarRelay = false;
        int failPtrWriteAt = -1;       // 1-based call index to writePointer that fails
        int failCodeWriteAt = -1;      // 1-based call index to writeCode that fails
        bool partialCodeOnFail = false;
        int ptrCalls = 0;
        int codeCalls = 0;
    };
    static RbHarness* s_h = nullptr;

    // Allocate a single 128 KB block: [0..4096) synthetic LEA site, [4096..8192) relay buffer (within rel32!).
    uint8_t* const arena = static_cast<uint8_t*>(VirtualAlloc(nullptr, 0x20000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!arena) return 0xFFFFFFFFu;

    uint32_t failMask = 0;
    void* fakeGMalloc = nullptr;
    uint32_t fakeTlsSlot = 1;
    uint8_t fakeOrigOb[4] = {0x90, 0x90, 0x90, 0xC3};
    uint8_t fakeOrigD3d[4] = {0x90, 0x90, 0x90, 0xC3};
    uint8_t fakeOrigRes[4] = {0x90, 0x90, 0x90, 0xC3};

    const auto runCase = [&](int bit, int failPtrAt, int failCodeAt, bool partialCode, bool failRx, bool failFlush,
                             bool farRelay, bool expectRelayFreed, bool expectRuntimeCleared) {
        RbHarness h{};
        h.region = arena;
        h.relayBuf = arena + 0x1000;
        h.failProtectRx = failRx;
        h.failFlushIcache = failFlush;
        h.forceFarRelay = farRelay;
        h.failPtrWriteAt = failPtrAt;
        h.failCodeWriteAt = failCodeAt;
        h.partialCodeOnFail = partialCode;
        s_h = &h;

        void* obSlot = fakeOrigOb;
        void* d3dSlot = fakeOrigD3d;
        uint8_t* const leaSite = arena + 0x100;
        const uint8_t origLea[7] = {0x48, 0x8D, 0x0D, 0x11, 0x22, 0x33, 0x44};
        memcpy(leaSite, origLea, sizeof origLea);

        ResolvedSites rs{};
        rs.gMalloc = &fakeGMalloc;
        rs.tlsSlot = &fakeTlsSlot;
        rs.oblivionRunSlot = &obSlot;
        rs.oblivionRun = fakeOrigOb;
        rs.d3d12RunSlot = &d3dSlot;
        rs.d3d12Run = fakeOrigD3d;
        rs.reserveLea = leaSite;
        rs.reserveThunk = fakeOrigRes;

        InstallOps ops{};
        ops.allocNear = [](size_t) -> uint8_t* {
            if (s_h->forceFarRelay) return s_h->region + 0x100000000ull;  // >2 GiB away (only pointer arithmetic, never deref'd)
            return s_h->relayBuf;
        };
        ops.rb.freeCode = [](void* p) -> BOOL {
            if (p == s_h->relayBuf || (s_h->forceFarRelay && p == s_h->region + 0x100000000ull)) s_h->relayFreed = true;
            return TRUE;
        };
        ops.rb.protectMem = [](void*, size_t, DWORD, DWORD* old) -> BOOL {
            if (old) *old = PAGE_READWRITE;
            return s_h->failProtectRx ? FALSE : TRUE;
        };
        ops.rb.flushCache = [](HANDLE, const void*, size_t) -> BOOL {
            return s_h->failFlushIcache ? FALSE : TRUE;
        };
        ops.rb.writePointer = [](void** at, void* val) -> bool {
            const int c = ++s_h->ptrCalls;
            if (s_h->failPtrWriteAt == c) return false;
            *at = val;
            return true;
        };
        ops.rb.writeCode = [](void* at, std::span<const uint8_t> bytes) -> bool {
            const int c = ++s_h->codeCalls;
            if (s_h->failCodeWriteAt == c) {
                if (s_h->partialCodeOnFail && bytes.size() >= 2) {
                    static_cast<uint8_t*>(at)[0] = 0xAA;
                    static_cast<uint8_t*>(at)[1] = 0xBB;
                }
                return false;
            }
            memcpy(at, bytes.data(), bytes.size());
            return true;
        };

        ClearRuntimeTargets();
        uint8_t* outRelay = nullptr;
        const char* why = nullptr;
        const bool ok = InstallSites(rs, ops, &outRelay, &why);

        bool pass = !ok && outRelay == nullptr && (h.relayFreed == expectRelayFreed);
        if (expectRuntimeCleared) {
            pass = pass && (obSlot == fakeOrigOb) && (d3dSlot == fakeOrigD3d) &&
                   (memcmp(leaSite, origLea, sizeof origLea) == 0) &&
                   (g_origOblivionRun.load(std::memory_order_acquire) == nullptr) &&
                   (g_origD3d12Run.load(std::memory_order_acquire) == nullptr) &&
                   (g_origReserveThunk.load(std::memory_order_acquire) == nullptr);
        } else {
            // Incomplete rollback: original targets MUST stay permanently alive!
            pass = pass &&
                   (g_origOblivionRun.load(std::memory_order_acquire) == reinterpret_cast<OblivionRunFn>(static_cast<void*>(fakeOrigOb))) &&
                   (g_origD3d12Run.load(std::memory_order_acquire) == reinterpret_cast<D3d12RunFn>(static_cast<void*>(fakeOrigD3d))) &&
                   (g_origReserveThunk.load(std::memory_order_acquire) == reinterpret_cast<ReserveWorkerFn>(static_cast<void*>(fakeOrigRes)));
        }
        if (!pass) failMask |= (1u << bit);
        s_h = nullptr;
    };

    // Case 0: VirtualProtect(RX) or FlushInstructionCache fails before any game site is touched -> relay freed, zero writes
    runCase(0, -1, -1, false, true, false, false, true, true);
    runCase(0, -1, -1, false, false, true, false, true, true);
    // Case 1: rel32 out of range -> relay freed, zero writes
    runCase(1, -1, -1, false, false, false, true, true, true);
    // Case 2: Site 0 (OblivionThread vtable) fails -> clean restore, relay freed
    runCase(2, 1, -1, false, false, false, false, true, true);
    // Case 3: Site 1 (FD3D12Thread vtable) fails -> Site 0 restored & verified, relay freed
    runCase(3, 2, -1, false, false, false, false, true, true);
    // Case 4: Site 2 (ReserveWorker LEA) fails WITH partial 2-byte corruption -> all 3 sites restored & verified, relay freed
    runCase(4, -1, 1, true, false, false, false, true, true);
    // Case 5: INCOMPLETE rollback — Site 2 fails WITH partial write AND Site 2 restore fails (code call #2) -> relay & origs KEPT ALIVE!
    {
        // Use custom inline harness since we need BOTH code call #1 and #2 to fail.
        RbHarness h{};
        h.region = arena;
        h.relayBuf = arena + 0x1000;
        s_h = &h;
        void* obSlot = fakeOrigOb;
        void* d3dSlot = fakeOrigD3d;
        uint8_t* const leaSite = arena + 0x100;
        const uint8_t origLea[7] = {0x48, 0x8D, 0x0D, 0x11, 0x22, 0x33, 0x44};
        memcpy(leaSite, origLea, sizeof origLea);
        ResolvedSites rs{};
        rs.gMalloc = &fakeGMalloc;
        rs.tlsSlot = &fakeTlsSlot;
        rs.oblivionRunSlot = &obSlot;
        rs.oblivionRun = fakeOrigOb;
        rs.d3d12RunSlot = &d3dSlot;
        rs.d3d12Run = fakeOrigD3d;
        rs.reserveLea = leaSite;
        rs.reserveThunk = fakeOrigRes;
        InstallOps ops{};
        ops.allocNear = [](size_t) -> uint8_t* { return s_h->relayBuf; };
        ops.rb.freeCode = [](void*) -> BOOL { s_h->relayFreed = true; return TRUE; };
        ops.rb.protectMem = [](void*, size_t, DWORD, DWORD* o) -> BOOL { if (o) *o = PAGE_READWRITE; return TRUE; };
        ops.rb.flushCache = [](HANDLE, const void*, size_t) -> BOOL { return TRUE; };
        ops.rb.writePointer = [](void** at, void* val) -> bool { *at = val; return true; };
        ops.rb.writeCode = [](void* at, std::span<const uint8_t>) -> bool {
            const int c = ++s_h->codeCalls;
            if (c == 1) static_cast<uint8_t*>(at)[0] = 0xAA;  // partial write
            return false;  // both install and restore fail!
        };
        ops.rb.onTornInstruction = [](const char*, const void*, size_t, void*) {};
        ClearRuntimeTargets();
        uint8_t* outRelay = nullptr;
        const char* why = nullptr;
        const bool ok = InstallSites(rs, ops, &outRelay, &why);
        const bool pass = !ok && !h.relayFreed && obSlot == fakeOrigOb && d3dSlot == fakeOrigD3d &&
                          g_origReserveThunk.load(std::memory_order_acquire) ==
                              reinterpret_cast<ReserveWorkerFn>(static_cast<void*>(fakeOrigRes));
        if (!pass) failMask |= (1u << 5);
        s_h = nullptr;
    }
    // Case 6: INCOMPLETE rollback — Site 2 fails, Site 2 & Site 1 restore, but Site 0 restore fails (ptr call #4) -> relay & origs KEPT ALIVE!
    runCase(6, 4, 1, false, false, false, false, false, false);

    VirtualFree(arena, 0, MEM_RELEASE);

    // Restore live runtime globals cleanly.
    g_gMalloc.store(saved.gMalloc, std::memory_order_release);
    g_tlsSlot.store(saved.tlsSlot, std::memory_order_release);
    g_origOblivionRun.store(saved.origOblivion, std::memory_order_release);
    g_origD3d12Run.store(saved.origD3d12, std::memory_order_release);
    g_origReserveThunk.store(saved.origReserve, std::memory_order_release);
    g_rhiSubCb.store(saved.rhiSubCb, std::memory_order_release);
    g_rhiIntCb.store(saved.rhiIntCb, std::memory_order_release);
    g_enabled.store(saved.enabled, std::memory_order_release);
    g_processDetaching.store(saved.detaching, std::memory_order_release);
    return failMask;
}

}  // namespace opf
