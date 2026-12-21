// FrameGenPacingTuning (default 1 = Set B on AMD DLL swap chains, driver swap chain left at its own pacing) &
// FrameGenOffRaceFix (default 2: serializes FG configures, drops overlapping or RHI-fence-late "on" after "off").
// Hooks amd_fidelityfx_dx12.dll exports (ffxCreateContext, ffxDestroyContext, ffxConfigure, ffxDispatch) at DLL load.
#include "common.h"
#include "detour.h"
#include "util.h"

#include <intrin.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace opf {
namespace {

struct ApiHeader {
    uint64_t type;
    ApiHeader* pNext;
};
constexpr uint64_t kTypeUpscale = 0x00010000, kTypeFrameGen = 0x00020001;
constexpr uint64_t kTypeFgConfigure = 0x00020002, kTypeFgDispatch = 0x00020003, kTypeFgPrepare = 0x00020004;
constexpr uint64_t kTypeSwapWrap = 0x00030001, kTypeSwapNew = 0x00030005, kTypeSwapHwnd = 0x00030006;
constexpr uint64_t kTypeKeyValue = 0x00030008, kKeyFramePacingTuning = 2, kTypeProviderVersion = 6;

struct PacingTuning {
    float safetyMarginInMs;
    float varianceFactor;
    bool allowHybridSpin;
    uint32_t hybridSpinTime;
    bool allowWaitForSingleObjectOnFence;
};
static_assert(sizeof(PacingTuning) == 20 && offsetof(PacingTuning, hybridSpinTime) == 12);
struct KeyValueDesc {
    ApiHeader header;
    uint64_t key, u64;
    void* ptr;
};
static_assert(sizeof(KeyValueDesc) == 40 && offsetof(KeyValueDesc, ptr) == 32);
struct ProviderVersionDesc {
    ApiHeader header;
    uint64_t versionId;
    const char* versionName;
};
static_assert(sizeof(ProviderVersionDesc) == 32);

using CreateFn = uint32_t (*)(void** context, ApiHeader* desc, const void* memCb);
using DestroyFn = uint32_t (*)(void** context, const void* memCb);
using ConfigureFn = uint32_t (*)(void** context, const ApiHeader* desc);
using QueryFn = uint32_t (*)(void** context, ApiHeader* desc);
using DispatchFnApi = uint32_t (*)(void** context, const ApiHeader* desc);

std::atomic<CreateFn> g_create{nullptr};
std::atomic<DestroyFn> g_destroy{nullptr};
std::atomic<ConfigureFn> g_configure{nullptr};
std::atomic<QueryFn> g_query{nullptr};
std::atomic<bool> g_destroyHooked{false};
uint8_t* g_library = nullptr;
SRWLOCK g_lock = SRWLOCK_INIT;
void* g_context = nullptr;
int g_applied = 0;
bool g_driverChain = false, g_driverLogged = false;
std::atomic<int> g_mode{0}, g_queueAsync{-1};
std::atomic<bool> g_unsupportedLogged{false};
std::atomic<uint64_t> s_contexts{0}, s_configured{0}, s_failed{0}, s_providerLines{0};
#ifdef OPF_SELFTEST
bool (*g_supported)() = nullptr;
#endif
SRWLOCK g_infoLock = SRWLOCK_INIT;
bool g_infoDone = false;
FsrLibraryInfo g_info;
char g_providerFg[64] = {}, g_providerUpscale[64] = {};

const FsrLibraryInfo& LibraryInfo()
{
    AcquireSRWLockExclusive(&g_infoLock);
    if (!g_infoDone) {
        g_info = DescribeFsrLibrary(g_library);
        g_infoDone = true;
        Log("[fgpace] amd_fidelityfx_dx12.dll is %s (file version %u.%u.%u.%u): pacing tuning %s, provider query %s",
            g_info.name, g_info.version[0], g_info.version[1], g_info.version[2], g_info.version[3],
            g_info.pacingKey ? "available" : "not available", g_info.providerQuery ? "available" : "not available");
    }
    ReleaseSRWLockExclusive(&g_infoLock);
    return g_info;
}

bool SdkSupportsTuning()
{
#ifdef OPF_SELFTEST
    if (g_supported) return g_supported();
#endif
    return LibraryInfo().pacingKey;
}

const char* ContextKind(uint64_t type)
{
    switch (type) {
    case kTypeUpscale: return "upscaling";
    case kTypeFrameGen: return "frame generation";
    case kTypeSwapWrap: case kTypeSwapNew: case kTypeSwapHwnd: return "frame generation swap chain";
    default: return nullptr;
    }
}

bool LogProvider(void* context, uint64_t type)
{
    const char* const kind = ContextKind(type);
    const QueryFn query = g_query.load();
#ifdef OPF_SELFTEST
    const bool hasQuery = g_supported ? g_supported() : LibraryInfo().providerQuery;
#else
    const bool hasQuery = LibraryInfo().providerQuery;
#endif
    if (!kind || !query || !context || !hasQuery) return false;
    ProviderVersionDesc q{};
    q.header.type = kTypeProviderVersion;
    void* ctx = context;
    const uint32_t r = query(&ctx, &q.header);
    const bool ok = r == 0 && q.versionName;
    const bool driver = ok && (q.versionId & 0x80000000ull);
    char name[64];
    snprintf(name, sizeof name, "%s%s", ok ? q.versionName : "?", driver ? " (driver)" : "");
    if (type == kTypeFrameGen || type == kTypeUpscale) {
        AcquireSRWLockExclusive(&g_infoLock);
        strcpy_s(type == kTypeFrameGen ? g_providerFg : g_providerUpscale, sizeof g_providerFg, name);
        ReleaseSRWLockExclusive(&g_infoLock);
    }
    if (s_providerLines.fetch_add(1, std::memory_order_relaxed) >= 32) return driver;
    if (ok)
        Log("[fgpace] %s context created: provider %s, id 0x%016llX (%s)", kind, q.versionName,
            static_cast<unsigned long long>(q.versionId), driver ? "Adrenalin's driver provider" : "inside AMD's DLL");
    else
        Log("[fgpace] %s context created: provider query returned %u (no answer)", kind, r);
    return driver;
}

constexpr int kMaxMode = 3;
PacingTuning TuningFor(int set)
{
    PacingTuning t{0.1f, 0.1f, false, 2, false};
    if (set == 1) { t.safetyMarginInMs = 0.01f; t.varianceFactor = 0.3f; }
    if (set == 2) { t.safetyMarginInMs = 0.75f; t.varianceFactor = 0.1f; }
    return t;
}
const char* ModeName(int set)
{
    return set == 4 ? "lab middle (0.5 ms, 0.2)" : set == 1 ? "Set B (0.01 ms, 0.3)" : set == 2 ? "Set A (0.75 ms, 0.1)" : "AMD's defaults (0.1 ms, 0.1)";
}
int TuningSetFor(int mode, bool driverChain) { return mode == 1 ? (driverChain ? 0 : 1) : mode == 3 ? 1 : mode; }

void ApplyLocked(int mode)
{
    if (!g_context) return;
    const int set = TuningSetFor(mode, g_driverChain);
    const bool keptForDriver = mode == 1 && g_driverChain;
    if (g_applied == set) {
        if (keptForDriver && !g_driverLogged) {
            g_driverLogged = true;
            Log("[fgpace] the frame generation swap chain is Adrenalin's driver's: its own pacing is kept (FrameGenPacingTuning=1 "
                "sets Set B only on AMD's DLL swap chains; 3 = Set B here too)");
        }
        return;
    }
    const ConfigureFn configure = g_configure.load();
    if (!configure) return;
    if (!SdkSupportsTuning()) {
        if (!g_unsupportedLogged.exchange(true)) {
#ifdef OPF_SELFTEST
            const char* const libName = g_supported ? "this library" : LibraryInfo().name;
#else
            const char* const libName = LibraryInfo().name;
#endif
            Log("[fgpace] frame pacing tuning not supported by %s (needs AMD's FSR 3.1.4 DLL or the SDK 2.x DLLs); nothing changed", libName);
        }
        return;
    }
    PacingTuning t = TuningFor(set);
    KeyValueDesc d{};
    d.header.type = kTypeKeyValue;
    d.key = kKeyFramePacingTuning;
    d.ptr = &t;
    void* ctx = g_context;
    const uint32_t r = configure(&ctx, &d.header);
    if (r == 0) {
        g_applied = set;
        s_configured.fetch_add(1, std::memory_order_relaxed);
        if (keptForDriver) g_driverLogged = true;
    } else {
        s_failed.fetch_add(1, std::memory_order_relaxed);
    }
    Log("[fgpace] frame generation swap chain pacing set to %s%s: ffxConfigure returned %u%s", ModeName(set),
        keptForDriver ? " = Adrenalin's driver swap chain's own pacing (FrameGenPacingTuning=1)" : "", r, r ? " (left as it was)" : "");
}

uint32_t CreateHook(void** context, ApiHeader* desc, const void* memCb)
{
    const uint64_t type = desc ? desc->type : 0;
    const bool swapChain = type == kTypeSwapWrap || type == kTypeSwapNew || type == kTypeSwapHwnd;
    const uint32_t r = g_create.load()(context, desc, memCb);
    const bool driver = r == 0 && context && *context && LogProvider(*context, type);
    if (r != 0 || !swapChain || !context || !*context || !g_destroyHooked.load(std::memory_order_acquire)) return r;
    s_contexts.fetch_add(1, std::memory_order_relaxed);
    g_queueAsync = -1;
    AcquireSRWLockExclusive(&g_lock);
    g_context = *context;
    g_applied = 0;
    g_driverChain = driver;
    g_driverLogged = false;
    const int mode = g_mode.load();
    Log("[fgpace] frame generation swap chain context created (desc type 0x%llX)%s", static_cast<unsigned long long>(type),
        mode ? "" : "; pacing left as the game has it (FrameGenPacingTuning=0)");
    ApplyLocked(mode);
    ReleaseSRWLockExclusive(&g_lock);
    return r;
}

uint32_t DestroyHook(void** context, const void* memCb)
{
    AcquireSRWLockExclusive(&g_lock);
    if (context && *context && *context == g_context) {
        g_queueAsync = -1;
        g_context = nullptr;
        g_applied = 0;
        g_driverChain = false;
    }
    const uint32_t r = g_destroy.load()(context, memCb);
    ReleaseSRWLockExclusive(&g_lock);
    return r;
}

// ---- Call order tracking (configure -> prepare -> generate) ----
constexpr uint32_t kConfigureFrameId = 136, kPrepareFrameId = 16, kDispatchFrameId = 304;
struct OrderEntry { uint64_t id, seqC, seqP; };
OrderEntry g_order[64];
SRWLOCK g_orderLock = SRWLOCK_INIT;
uint64_t g_orderSeq = 0, g_lastPrepareId = 0;
bool g_anyPrepare = false;
FrameGenOrderStats g_os;
int g_orderLogged = 0;
std::atomic<DispatchFnApi> g_dispatchApi{nullptr};
std::atomic<ConfigureFn> g_configureNext{nullptr};

uint64_t FrameIdAt(const ApiHeader* desc, uint32_t off)
{
    return util::ReadUnaligned<uint64_t>(reinterpret_cast<const uint8_t*>(desc) + off);
}

void NoteOrder(uint64_t type, const ApiHeader* desc)
{
    if (!desc || (type != kTypeFgConfigure && type != kTypeFgPrepare && type != kTypeFgDispatch)) return;
    AcquireSRWLockExclusive(&g_orderLock);
    const uint64_t seq = ++g_orderSeq;
    const uint64_t id = FrameIdAt(desc, type == kTypeFgConfigure ? kConfigureFrameId : type == kTypeFgPrepare ? kPrepareFrameId : kDispatchFrameId);
    OrderEntry& e = g_order[id & 63];
    const char* verdict = "";
    if (type == kTypeFgConfigure) {
        ++g_os.configures;
        if (e.id != id) e = OrderEntry{id, 0, 0};
        if (!e.seqC) e.seqC = seq;
    } else if (type == kTypeFgPrepare) {
        ++g_os.prepares;
        if (g_anyPrepare && id != g_lastPrepareId + 1) ++g_os.idJumps;
        g_anyPrepare = true;
        g_lastPrepareId = id;
        if (e.id != id) e = OrderEntry{id, 0, 0};
        e.seqP = seq;
    } else {
        ++g_os.dispatches;
        if (e.id != id || !e.seqP) { ++g_os.noPrepare; verdict = " (no prepare for this frame)"; }
        else if (!e.seqC) { ++g_os.noConfigure; verdict = " (no configure for this frame)"; }
        else if (!(e.seqC < e.seqP)) { ++g_os.outOfOrder; verdict = " (configure after prepare)"; }
        else { ++g_os.inOrder; verdict = " (frame in order)"; }
    }
#ifdef OPF_SELFTEST
    const bool log = g_orderLogged < 9 && !g_supported;
#else
    const bool log = g_orderLogged < 9;
#endif
    if (log) ++g_orderLogged;
    ReleaseSRWLockExclusive(&g_orderLock);
    if (log)
        Log("[fgorder] %s frameID %llu, thread %lu%s",
            type == kTypeFgConfigure ? "configure" : type == kTypeFgPrepare ? "prepare  " : "generate ",
            static_cast<unsigned long long>(id), GetCurrentThreadId(), verdict);
}

// ---- Presenter quiet tracking & FrameGenOffRaceFix ----
std::atomic<int> g_fgEnabled{-1}, g_fgInConfigure{0};
std::atomic<uint32_t> g_fgSwitches{0};
std::atomic<bool> g_configureWatched{false};
constexpr uint32_t kConfigureEnabled = 56, kConfigureAllowAsync = 57, kSwitchesLogged = 12;

std::atomic<bool> g_raceFix{false}, g_lateCheck{false};
std::atomic<int> g_raceMode{0};
SRWLOCK g_fenceLock = SRWLOCK_INIT;
void* g_offFence = nullptr;
std::atomic<uint64_t> s_lateOn{0}, s_lateDropped{0}, s_fences{0};
thread_local int t_threadKind = 0;

int ThreadKind()
{
    if (t_threadKind) return t_threadKind;
    using DescFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const auto desc = reinterpret_cast<DescFn>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription"));
    int kind = 3;
    PWSTR name = nullptr;
    if (desc && SUCCEEDED(desc(GetCurrentThread(), &name)) && name) {
        if (wcsncmp(name, L"RenderThread", 12) == 0) kind = 1;
        else if (wcsncmp(name, L"RHIThread", 9) == 0) kind = 2;
        LocalFree(name);
    }
    return (t_threadKind = kind);
}

struct FgRingEntry {
    uint64_t qpc, frameId;
    uint32_t tid, us;
    uint8_t on, async, kind, outcome;
};
constexpr uint32_t kFgRing = 16;
FgRingEntry g_fgRing[kFgRing];
std::atomic<uint32_t> g_fgRingHead{0};

uint32_t RingAdd(int on, uint8_t async, uint64_t frameId, uint64_t qpc, uint8_t outcome)
{
    const uint32_t n = g_fgRingHead.fetch_add(1);
    FgRingEntry& e = g_fgRing[n % kFgRing];
    e = {qpc, frameId, GetCurrentThreadId(), 0xFFFFFFFFu, static_cast<uint8_t>(on), async, static_cast<uint8_t>(t_threadKind), outcome};
    return n;
}

void QueueOffFence()
{
    void* const ev = QueueImmediateFence();
    if (!ev && ImmediateFenceUnavailable()) g_lateCheck = false;
    AcquireSRWLockExclusive(&g_fenceLock);
    void* const old = g_offFence;
    g_offFence = ev;
    ReleaseSRWLockExclusive(&g_fenceLock);
    FenceEventRelease(old);
    if (ev) s_fences.fetch_add(1, std::memory_order_relaxed);
}

bool OffFencePending()
{
    AcquireSRWLockShared(&g_fenceLock);
    const bool pending = g_offFence && !FenceEventDone(g_offFence);
    ReleaseSRWLockShared(&g_fenceLock);
    return pending;
}

SRWLOCK g_fgCfgLock = SRWLOCK_INIT;
std::atomic<int> g_offPending{0};
#ifdef OPF_SELFTEST
std::atomic<int> g_cfgWaiters{0};
#endif
thread_local bool t_inFgConfigure = false;
std::atomic<uint64_t> g_offApplied{0}, s_offSeen{0}, s_overlapOn{0}, s_droppedOn{0}, s_queueChanges{0};
std::atomic<uint32_t> g_cfgTid{0};
std::atomic<uint64_t> g_cfgSince{0};
std::atomic<uintptr_t> g_cfgCaller{0};
std::atomic<int> g_cfgOn{0};

struct FgCfgScope {
    bool off = false, locked = false, slot = false, active = true;
    void Done()
    {
        if (!active) return;
        active = false;
        if (slot) g_cfgTid.store(0, std::memory_order_release);
        if (off) g_offApplied.fetch_add(1);
        if (locked) ReleaseSRWLockExclusive(&g_fgCfgLock);
        if (off) g_offPending.fetch_sub(1);
        t_inFgConfigure = false;
    }
    ~FgCfgScope() { Done(); }
};

uint32_t ConfigureHook(void** context, const ApiHeader* desc)
{
    const bool fg = desc && desc->type == kTypeFgConfigure;
    NoteOrder(desc ? desc->type : 0, desc);
    if (!fg || t_inFgConfigure) return g_configureNext.load(std::memory_order_relaxed)(context, desc);
    FgCfgScope scope;
    t_inFgConfigure = true;
    const auto* const raw = reinterpret_cast<const uint8_t*>(desc);
    const int on = raw[kConfigureEnabled] ? 1 : 0;
    const uint8_t asyncIn = raw[kConfigureAllowAsync];
    const uintptr_t caller = reinterpret_cast<uintptr_t>(_ReturnAddress());
    const bool fix = g_raceFix.load(std::memory_order_relaxed);
    const int mode = g_raceMode.load(std::memory_order_relaxed);
    const bool lateCheck = mode >= 1 && g_lateCheck.load(std::memory_order_relaxed);
    ThreadKind();
    if (!on) {
        s_offSeen.fetch_add(1, std::memory_order_relaxed);
        if (lateCheck && t_threadKind == 1) QueueOffFence();
        g_offPending.fetch_add(1);
        scope.off = true;
    }
    const uint64_t offSeq0 = g_offApplied.load();
    if (fix) {
#ifdef OPF_SELFTEST
        g_cfgWaiters.fetch_add(1);
#endif
        AcquireSRWLockExclusive(&g_fgCfgLock);
#ifdef OPF_SELFTEST
        g_cfgWaiters.fetch_sub(1);
#endif
        scope.locked = true;
    }
    const bool overlap = on && (g_offPending.load() > 0 || g_offApplied.load() != offSeq0);
    if (overlap) s_overlapOn.fetch_add(1, std::memory_order_relaxed);
    const bool late = on && !overlap && lateCheck && OffFencePending();
    uint64_t latePassedLog = 0;
    if (late) {
        const uint64_t n = s_lateOn.fetch_add(1, std::memory_order_relaxed) + 1;
        if (mode >= 2) {
            scope.Done();
            const uint64_t d = s_lateDropped.fetch_add(1, std::memory_order_relaxed) + 1;
            RingAdd(on, asyncIn, FrameIdAt(desc, kConfigureFrameId), util::NowTicks(), 2);
            if (d <= 5 || (d & (d - 1)) == 0)
                Log("[fgrace] frame generation \"on\" from thread %lu was queued before the game's \"off\" and came after it: not passed "
                    "to AMD, the \"off\" stays (%llu so far)", GetCurrentThreadId(), static_cast<unsigned long long>(d));
            return 0;
        }
        if (n <= 5 || (n & (n - 1)) == 0) latePassedLog = n;
    }
    if (overlap && fix) {
        scope.Done();
        RingAdd(on, asyncIn, FrameIdAt(desc, kConfigureFrameId), util::NowTicks(), 1);
        const uint64_t n = s_droppedOn.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 5 || (n & (n - 1)) == 0)
            Log("[fgrace] frame generation \"on\" from thread %lu came while the game's \"off\" was being applied: not passed to AMD, "
                "the \"off\" stays (%llu so far)", GetCurrentThreadId(), static_cast<unsigned long long>(n));
        return 0;
    }
    const auto note = [&](int was) {
        if (was == on) return;
        const uint32_t n = g_fgSwitches.fetch_add(1) + 1;
        if (n <= kSwitchesLogged)
            Log("[fgpace] frame generation configured %s by the game (frameID %llu, change %u)%s", on ? "on" : "off",
                static_cast<unsigned long long>(FrameIdAt(desc, kConfigureFrameId)), n, n == kSwitchesLogged ? "; later changes not logged" : "");
    };
    g_fgInConfigure.fetch_add(1);
    if (on) note(g_fgEnabled.exchange(1));
    const uint64_t t0 = util::NowTicks();
    const uint32_t ringSlot = RingAdd(on, asyncIn, FrameIdAt(desc, kConfigureFrameId), t0, late ? 3 : overlap ? 4 : 0);
    uint32_t none = 0;
    const bool slot = g_cfgTid.compare_exchange_strong(none, GetCurrentThreadId());
    scope.slot = slot;
    if (slot) {
        g_cfgCaller.store(caller, std::memory_order_relaxed);
        g_cfgOn.store(on, std::memory_order_relaxed);
        g_cfgSince.store(t0, std::memory_order_relaxed);
    }
    const uint32_t r = g_configureNext.load(std::memory_order_relaxed)(context, desc);
    {
        const uint64_t us = (util::NowTicks() - t0) * 1000000ull / util::QpcFreq();
        FgRingEntry& e = g_fgRing[ringSlot % kFgRing];
        if (g_fgRingHead.load() - ringSlot <= kFgRing && e.qpc == t0)
            e.us = static_cast<uint32_t>(us < 0xFFFFFFF0ull ? us : 0xFFFFFFF0ull);
    }
    scope.Done();
    if (latePassedLog)
        Log("[fgrace] frame generation \"on\" from thread %lu was queued before the game's \"off\" and came after it: passed to AMD "
            "(FrameGenOffRaceFix=2 keeps it out) (%llu so far)", GetCurrentThreadId(), static_cast<unsigned long long>(latePassedLog));
    if (r == 0 && asyncIn <= 1) {
        const int was = g_queueAsync.exchange(asyncIn);
        if (was >= 0 && was != asyncIn) s_queueChanges.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_queueAsync = -1;
    }
    if (!on) {
        if (r == 0) note(g_fgEnabled.exchange(0));
        else { int none2 = -1; g_fgEnabled.compare_exchange_strong(none2, 1); }
    }
    g_fgInConfigure.fetch_sub(1);
    return r;
}

uint32_t DispatchHook(void** context, const ApiHeader* desc)
{
    NoteOrder(desc ? desc->type : 0, desc);
    return g_dispatchApi.load(std::memory_order_relaxed)(context, desc);
}

uint32_t* ExportSlot(uint8_t* base, const char* name)
{
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!dir.VirtualAddress || !dir.Size) return nullptr;
    const auto* ex = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + dir.VirtualAddress);
    const auto* names = reinterpret_cast<const uint32_t*>(base + ex->AddressOfNames);
    const auto* ordinals = reinterpret_cast<const uint16_t*>(base + ex->AddressOfNameOrdinals);
    auto* functions = reinterpret_cast<uint32_t*>(base + ex->AddressOfFunctions);
    for (DWORD i = 0; i < ex->NumberOfNames; ++i) {
        if (strcmp(reinterpret_cast<const char*>(base + names[i]), name) != 0) continue;
        if (ordinals[i] >= ex->NumberOfFunctions) return nullptr;
        uint32_t* slot = &functions[ordinals[i]];
        if (*slot >= dir.VirtualAddress && *slot < dir.VirtualAddress + dir.Size) return nullptr;
        return slot;
    }
    return nullptr;
}

bool PatchExportSlot(uint8_t* base, const uint8_t* stub, uint32_t* slot, bool* anyWritten, bool* slotChanged,
                     const rollback::RollbackOps& ops = {})
{
    const auto protFn = ops.protectMem ? ops.protectMem : &rollback::DefaultProtectMem;
    const auto rva = static_cast<uint32_t>(stub - base);
    DWORD old = 0;
    if (protFn(slot, sizeof *slot, PAGE_READWRITE, &old) == FALSE) return false;
    if (anyWritten) *anyWritten = true;
    if (slotChanged) *slotChanged = true;
    InterlockedExchange(reinterpret_cast<volatile LONG*>(slot), static_cast<LONG>(rva));
    if (protFn(slot, sizeof *slot, old, &old) == FALSE) {
        Log("[fgpace] could not restore export slot protection at %p (error %lu)", static_cast<void*>(slot), GetLastError());
        return false;
    }
    return true;
}

bool HookLibrarySlots(uint8_t* base, uint8_t* stubs, uint32_t* create, uint32_t* destroy, uint32_t* configure,
                      uint32_t* dispatch, uint32_t* query, const rollback::RollbackOps& ops = {})
{
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    x64::Emitter em(stubs, 64);
    em.jmpAbs(reinterpret_cast<void*>(&CreateHook)).alignCC(16)
      .jmpAbs(reinterpret_cast<void*>(&DestroyHook)).alignCC(16)
      .jmpAbs(reinterpret_cast<void*>(&ConfigureHook)).alignCC(16);
    if (dispatch) em.jmpAbs(reinterpret_cast<void*>(&DispatchHook));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(stubs, 64, "fgpace", ops)) return false;

    g_create = reinterpret_cast<CreateFn>(base + *create);
    g_destroy = reinterpret_cast<DestroyFn>(base + *destroy);
    g_configure = reinterpret_cast<ConfigureFn>(base + *configure);
    g_configureNext = g_configure.load();
    if (dispatch) g_dispatchApi = reinterpret_cast<DispatchFnApi>(base + *dispatch);
    if (query) g_query = reinterpret_cast<QueryFn>(base + *query);

    bool anyWritten = false, destroyChanged = false;
    // Establish destruction tracking FIRST so ffxCreateContext can never retain a context without paired teardown.
    const bool ok2 = PatchExportSlot(base, stubs + 16, destroy, &anyWritten, &destroyChanged, ops);
    if (destroyChanged) g_destroyHooked.store(true, std::memory_order_release);
    if (!ok2) {
        if (!anyWritten) {
            g_create = nullptr; g_destroy = nullptr; g_configure = nullptr;
            g_configureNext = nullptr; g_dispatchApi = nullptr; g_query = nullptr;
            (void)freeFn(stubs);
            Log("[fgpace] could not make amd_fidelityfx_dx12.dll destroy export slot writable: FrameGenPacingTuning unavailable");
            return false;
        }
        g_library = base;
        Log("[fgpace] ffxDestroyContext export slot reprotection failed; retaining destroy stub and leaving create unhooked");
        return false;
    }

    const bool ok1 = PatchExportSlot(base, stubs, create, &anyWritten, nullptr, ops);
    const bool ok3 = PatchExportSlot(base, stubs + 32, configure, &anyWritten, nullptr, ops);
    g_configureWatched = ok3;
    if (!ok3) Log("[fgrace] ffxConfigure not redirected: FrameGenOffRaceFix does nothing (frame generation configures pass as the game sends them)");
    const bool ok4 = dispatch && PatchExportSlot(base, stubs + 48, dispatch, &anyWritten, nullptr, ops);
    g_library = base;
    Log("[fgpace] amd_fidelityfx_dx12.dll ffxCreateContext (+0x%X) and ffxDestroyContext (+0x%X) watched%s; ffxConfigure / "
        "ffxDispatch watched for the frame generation call order%s",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(g_create.load()) - base),
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(g_destroy.load()) - base), ok1 && ok2 ? "" : " (a redirection failed)",
        ok3 && ok4 ? "" : " (not: a redirection failed)");
    return ok1 && ok2;
}

bool HookLibrary(uint8_t* base, uint32_t sizeOfImage)
{
    uint32_t* const create = ExportSlot(base, "ffxCreateContext");
    uint32_t* const destroy = ExportSlot(base, "ffxDestroyContext");
    uint32_t* const configure = ExportSlot(base, "ffxConfigure");
    if (!create || !destroy || !configure) {
        Log("[fgpace] amd_fidelityfx_dx12.dll lacks ffxCreateContext/ffxDestroyContext/ffxConfigure: FrameGenPacingTuning unavailable");
        return false;
    }
    uint32_t* const dispatch = ExportSlot(base, "ffxDispatch");
    uint8_t* const stubs = AllocNear(base, sizeOfImage, 64);
    if (!stubs || stubs <= base || static_cast<uint64_t>(stubs - base) > 0xFFFFFFC0ull) {
        if (stubs) FreeOwnCode(stubs);
        Log("[fgpace] no memory above amd_fidelityfx_dx12.dll for the redirections: FrameGenPacingTuning unavailable");
        return false;
    }
    return HookLibrarySlots(base, stubs, create, destroy, configure, dispatch, ExportSlot(base, "ffxQuery"));
}

struct UnicodeStr { USHORT Length, MaximumLength; PWSTR Buffer; };
struct DllNotificationData { ULONG Flags; const UnicodeStr* FullDllName; const UnicodeStr* BaseDllName; PVOID DllBase; ULONG SizeOfImage; };
using DllNotificationFn = VOID(CALLBACK*)(ULONG reason, const DllNotificationData* data, PVOID context);
using RegisterFn = LONG(NTAPI*)(ULONG flags, DllNotificationFn callback, PVOID context, PVOID* cookie);
constexpr wchar_t kLibrary[] = L"amd_fidelityfx_dx12.dll";
PVOID g_cookie = nullptr;

VOID CALLBACK OnDllLoaded(ULONG reason, const DllNotificationData* data, PVOID)
{
    if (reason != 1 || !data || !data->BaseDllName || g_library) return;
    const UnicodeStr& n = *data->BaseDllName;
    if (n.Length != (std::size(kLibrary) - 1) * sizeof(wchar_t) || _wcsnicmp(n.Buffer, kLibrary, std::size(kLibrary) - 1) != 0) return;
    HookLibrary(static_cast<uint8_t*>(data->DllBase), data->SizeOfImage);
}

}  // namespace

int FrameGenPresentsQuiet()
{
    if (!g_configureWatched.load()) return GetModuleHandleW(kLibrary) ? -1 : 1;
    return g_fgEnabled.load() != 1 && g_fgInConfigure.load() == 0 ? 1 : 0;
}

int FrameGenStateRule(bool watched, bool amdLoaded, bool quiet, bool otherLoaded, int layer)
{
    if (watched && !quiet) return 0;
    if (!watched && amdLoaded) return -1;
    return watched && !otherLoaded && layer == 0 ? 1 : 2;
}

int FrameGenState()
{
    const bool watched = g_configureWatched.load();
    bool other = false;
    for (const wchar_t* lib : {L"sl.dlss_g.dll", L"nvngx_dlssg.dll", L"libxess_fg.dll", L"dlssg_to_fsr3_amd_is_better.dll"})
        other = other || GetModuleHandleW(lib);
    return FrameGenStateRule(watched, GetModuleHandleW(kLibrary) != nullptr, FrameGenPresentsQuiet() == 1, other, GpuMenuShotLayerSeen());
}

uint32_t FrameGenSwitches() { return g_fgSwitches.load(); }
bool FrameGenOffRaceFixOn() { return g_raceFix.load(); }
int FrameGenOffRaceFixMode() { return g_raceMode.load(); }
bool FrameGenLateOnCheckAvailable() { return g_lateCheck.load(); }

void PrepareFrameGenLateOnCheck()
{
    static bool tried = false;
    if (tried) return;
    tried = true;
    g_lateCheck = FindImmediateCommandList();
}

void SetFrameGenOffRaceFix(int mode)
{
    if (mode < 0 || mode > 2) mode = 1;
    static std::atomic<bool> started{false};
    const bool first = !started.exchange(true);
    g_raceFix = mode >= 1;
    if (g_raceMode.exchange(mode) == mode && !first) return;
    if (first && mode == 0) return;
    Log("[fgrace] FrameGenOffRaceFix %s %d: %s%s%s", first ? "is" : "switched to", mode,
        mode == 2 ? "frame generation configures reach AMD one at a time; an \"on\" overlapping the game's \"off\", or queued before it "
                    "and coming after it, is not passed on"
        : mode == 1 ? "frame generation configures reach AMD one at a time; an \"on\" overlapping the game's \"off\" is not passed on"
                    : "frame generation configures pass to AMD as the game sends them",
        mode == 2 && !g_lateCheck.load() ? " (the late \"on\" check is unavailable: acts as 1)" : "",
        g_configureWatched.load() ? "" : " (AMD's ffxConfigure is not watched yet: it takes effect once the library is loaded at start-up)");
}

size_t FrameGenConfigureRingText(char* out, size_t cap, uint64_t nowQpc, bool compact)
{
    if (!out || cap < 32) return 0;
    out[0] = 0;
    const uint32_t head = g_fgRingHead.load();
    if (!head) return 0;
    const uint32_t count = head < kFgRing ? head : kFgRing;
    const uint32_t shown = compact && count > 6 ? 6 : count;
    static const char* const kOutcome[] = {"passed", "not passed (overlapped an \"off\")", "not passed (late: queued before the \"off\")",
                                           "passed late (queued before the \"off\")", "passed overlapping an \"off\""};
    static const char* const kKind[] = {"?", "render thread", "RHI thread", "thread"};
    const double freqMs = static_cast<double>(util::QpcFreq()) / 1000.0;
    int n = compact ? snprintf(out, cap, "frame generation configures before this (oldest first, of %u):", head)
                    : snprintf(out, cap, "frame generation configures, the last %u of %u (oldest first; ms before this record):\n", count, head);
    for (uint32_t i = head - shown; i != head && n > 0 && static_cast<size_t>(n) < cap; ++i) {
        const FgRingEntry e = g_fgRing[i % kFgRing];
        const double ago = nowQpc > e.qpc ? static_cast<double>(nowQpc - e.qpc) / freqMs : 0.0;
        char inside[48];
        if (e.outcome == 1 || e.outcome == 2) snprintf(inside, sizeof inside, "-");
        else if (e.us == 0xFFFFFFFFu) snprintf(inside, sizeof inside, "still inside AMD");
        else snprintf(inside, sizeof inside, "%.1f ms inside AMD", e.us / 1000.0);
        const char* const kind = kKind[e.kind < 4 ? e.kind : 0];
        if (compact)
            n += snprintf(out + n, cap - n, "%s %s %s %.0f ms before, %s, %s", i == head - shown ? "" : ";", e.on ? "on" : "off", kind, ago,
                          inside, kOutcome[e.outcome < 5 ? e.outcome : 0]);
        else
            n += snprintf(out + n, cap - n, "  %8.1f ms  %-3s %s %lu, async %u, frameID %llu, %s, %s\n", ago, e.on ? "on" : "off", kind,
                          static_cast<unsigned long>(e.tid), e.async, static_cast<unsigned long long>(e.frameId), inside,
                          kOutcome[e.outcome < 5 ? e.outcome : 0]);
    }
    return n < 0 ? 0 : (static_cast<size_t>(n) < cap ? static_cast<size_t>(n) : cap - 1);
}

void LogFrameGenOffRaceFixStats()
{
    static uint64_t logged = ~0ull;
    const uint64_t off = s_offSeen.load(), overlap = s_overlapOn.load(), dropped = s_droppedOn.load(), changes = s_queueChanges.load();
    const uint64_t late = s_lateOn.load(), lateDropped = s_lateDropped.load();
    if (off + overlap + dropped + changes + late + lateDropped == logged) return;
    logged = off + overlap + dropped + changes + late + lateDropped;
    char lateText[160];
    if (g_lateCheck.load())
        snprintf(lateText, sizeof lateText, "; late \"on\" (queued before an \"off\", came after it) %llu, not passed on %llu (RHI thread fences %llu)",
                 static_cast<unsigned long long>(late), static_cast<unsigned long long>(lateDropped),
                 static_cast<unsigned long long>(s_fences.load()));
    else
        snprintf(lateText, sizeof lateText, "; late \"on\" check unavailable");
    Log("[fgrace] frame generation \"off\" configures %llu; \"on\" configures overlapping an \"off\" %llu, not passed on %llu%s; "
        "generation queue changes %llu (FrameGenOffRaceFix %d)",
        static_cast<unsigned long long>(off), static_cast<unsigned long long>(overlap), static_cast<unsigned long long>(dropped), lateText,
        static_cast<unsigned long long>(changes), g_raceMode.load());
}

bool FrameGenConfigureInside(uint32_t* tid, uint64_t* sinceQpc, uintptr_t* caller, int* on)
{
    const uint32_t t = g_cfgTid.load(std::memory_order_acquire);
    if (!t) return false;
    *tid = t;
    *sinceQpc = g_cfgSince.load(std::memory_order_relaxed);
    *caller = g_cfgCaller.load(std::memory_order_relaxed);
    *on = g_cfgOn.load(std::memory_order_relaxed);
    return true;
}

FsrLibraryInfo DescribeFsrLibrary(const void* module)
{
    FsrLibraryInfo info;
    const auto mod = static_cast<HMODULE>(const_cast<void*>(module ? module : GetModuleHandleW(kLibrary)));
    if (!mod) {
        snprintf(info.name, sizeof info.name, "not loaded");
        return info;
    }
    bool found = false;
    if (const HRSRC res = FindResourceW(mod, MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(16))) {
        const DWORD size = SizeofResource(mod, res);
        const HGLOBAL h = LoadResource(mod, res);
        const auto* p = static_cast<const uint8_t*>(h ? LockResource(h) : nullptr);
        for (DWORD at = 0; p && at + sizeof(VS_FIXEDFILEINFO) <= size; at += 4) {
            const auto* ffi = reinterpret_cast<const VS_FIXEDFILEINFO*>(p + at);
            if (ffi->dwSignature != 0xFEEF04BD) continue;
            info.version[0] = HIWORD(ffi->dwFileVersionMS);
            info.version[1] = LOWORD(ffi->dwFileVersionMS);
            info.version[2] = HIWORD(ffi->dwFileVersionLS);
            info.version[3] = LOWORD(ffi->dwFileVersionLS);
            found = true;
            break;
        }
    }
    const uint64_t v = (uint64_t{info.version[0]} << 48) | (uint64_t{info.version[1]} << 32) | (uint64_t{info.version[2]} << 16) | info.version[3];
    constexpr uint64_t k310 = (1ull << 48) | 36604, k314 = (1ull << 48) | (1ull << 16) | 41314;
    if (GetModuleHandleW(L"amd_fidelityfx_framegeneration_dx12.dll") || info.version[0] >= 2) {
        info.kind = FsrLibrary::Sdk2;
        snprintf(info.name, sizeof info.name, "AMD's SDK 2.x loader");
    } else if (found && v == k310) {
        info.kind = FsrLibrary::Game310;
        snprintf(info.name, sizeof info.name, "the game's own FSR 3.1.0");
    } else if (found && v >= k314) {
        info.kind = FsrLibrary::Sdk114;
        snprintf(info.name, sizeof info.name, v == k314 ? "AMD's FSR 3.1.4 (SDK 1.1.4)" : "an AMD SDK 1.x build newer than FSR 3.1.4");
    } else {
        info.kind = FsrLibrary::Sdk11Other;
        snprintf(info.name, sizeof info.name, found ? "an FSR 3.1 build older than 3.1.4" : "an FSR library without a version resource");
    }
    info.pacingKey = info.providerQuery = info.kind == FsrLibrary::Sdk2 || info.kind == FsrLibrary::Sdk114;
    return info;
}

bool ApplyFrameGenPacingTuning(bool beforeGameCode, int mode)
{
    g_mode = mode;
    if (g_library || g_cookie) return true;
    if (!beforeGameCode) {
        Log("[fgpace] FrameGenPacingTuning not installed: it is set up only at the game's start (loaded late here)");
        return false;
    }
    if (GetModuleHandleW(kLibrary)) {
        Log("[fgpace] AMD's FidelityFX library is already loaded: FrameGenPacingTuning needs the game's start (version.dll)");
        return false;
    }
    const auto reg = reinterpret_cast<RegisterFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrRegisterDllNotification"));
    if (!reg || reg(0, &OnDllLoaded, nullptr, &g_cookie) != 0) {
        Log("[fgpace] no DLL load notification: FrameGenPacingTuning unavailable");
        return false;
    }
    Log("[fgpace] frame generation pacing tuning: waiting for amd_fidelityfx_dx12.dll (mode %d: %s)", mode,
        mode == 1 ? "Set B (0.01 ms, 0.3); the driver swap chain keeps its own pacing"
        : mode == 3 ? "Set B (0.01 ms, 0.3) on every swap chain"
        : mode ? ModeName(mode) : "the game's pacing until switched");
    return true;
}

void SetFrameGenPacingTuning(int mode)
{
    if (mode < 0 || mode > kMaxMode) mode = 0;
    if (g_mode.exchange(mode) == mode) return;
    AcquireSRWLockExclusive(&g_lock);
    if (g_context && !(mode == 0 && g_applied == 0)) ApplyLocked(mode);
    ReleaseSRWLockExclusive(&g_lock);
}

void LogFrameGenPacingStats()
{
    static uint64_t orderLogged = 0;
    AcquireSRWLockShared(&g_orderLock);
    const FrameGenOrderStats o = g_os;
    ReleaseSRWLockShared(&g_orderLock);
    if (o.configures + o.prepares + o.dispatches != orderLogged) {
        orderLogged = o.configures + o.prepares + o.dispatches;
        Log("[fgorder] since start: %llu frames generated, %llu in AMD's order (configure, prepare, generate), %llu without "
            "a prepare, %llu without a configure, %llu with the configure after the prepare; calls: %llu configure, %llu "
            "prepare; prepare frameIDs not +1: %llu",
            static_cast<unsigned long long>(o.dispatches), static_cast<unsigned long long>(o.inOrder),
            static_cast<unsigned long long>(o.noPrepare), static_cast<unsigned long long>(o.noConfigure),
            static_cast<unsigned long long>(o.outOfOrder), static_cast<unsigned long long>(o.configures),
            static_cast<unsigned long long>(o.prepares), static_cast<unsigned long long>(o.idJumps));
    }
    static uint64_t logged = 0;
    const uint64_t n = s_contexts.load() + s_configured.load() + s_failed.load();
    if (n == logged) return;
    logged = n;
    char providers[160] = {};
    AcquireSRWLockShared(&g_infoLock);
    if (g_providerFg[0] || g_providerUpscale[0])
        snprintf(providers, sizeof providers, "; providers: frame generation %s, upscaling %s",
                 g_providerFg[0] ? g_providerFg : "?", g_providerUpscale[0] ? g_providerUpscale : "?");
    ReleaseSRWLockShared(&g_infoLock);
    AcquireSRWLockShared(&g_lock);
    const char* const now = g_applied == 0 && g_driverChain ? "the driver swap chain's own pacing" : ModeName(g_applied);
    ReleaseSRWLockShared(&g_lock);
    Log("[fgpace] swap chain contexts %llu, configured %llu, failed %llu; now %s%s", static_cast<unsigned long long>(s_contexts.load()),
        static_cast<unsigned long long>(s_configured.load()), static_cast<unsigned long long>(s_failed.load()), now, providers);
}

#ifdef OPF_SELFTEST
FrameGenRaceCounters FrameGenRaceTestCounters()
{
    return {s_offSeen.load(), s_overlapOn.load(), s_droppedOn.load(), s_queueChanges.load(),
            s_lateOn.load(), s_lateDropped.load(), s_fences.load(), g_offPending.load(), g_cfgWaiters.load()};
}

void FrameGenRaceTestReset()
{
    g_queueAsync = -1;
    s_offSeen = 0; s_overlapOn = 0; s_droppedOn = 0; s_queueChanges = 0;
    s_lateOn = 0; s_lateDropped = 0; s_fences = 0;
    g_lateCheck = ImmediateCommandListForTest() && !ImmediateFenceUnavailable();
    AcquireSRWLockExclusive(&g_fenceLock);
    void* const old = g_offFence;
    g_offFence = nullptr;
    ReleaseSRWLockExclusive(&g_fenceLock);
    FenceEventRelease(old);
}

void FrameGenConfigureTestInside(uint32_t tid, uint64_t sinceQpc, uintptr_t caller, int on)
{
    g_cfgCaller = caller;
    g_cfgOn = on;
    g_cfgSince = sinceQpc;
    g_cfgTid = tid;
}

bool FrameGenPacingTestRun(void* fakeCreate, void* fakeDestroy, void* fakeConfigure, bool supported, int mode, void** outContext)
{
    static bool sup = false;
    sup = supported;
    g_supported = [] { return sup; };
    g_create = reinterpret_cast<CreateFn>(fakeCreate);
    g_destroy = reinterpret_cast<DestroyFn>(fakeDestroy);
    g_destroyHooked.store(fakeDestroy != nullptr, std::memory_order_release);
    g_configure = reinterpret_cast<ConfigureFn>(fakeConfigure);
    g_mode = mode;
    alignas(8) uint8_t desc[0x40] = {};
    reinterpret_cast<ApiHeader*>(desc)->type = kTypeSwapNew;
    void* ctx = nullptr;
    const uint32_t r = CreateHook(&ctx, reinterpret_cast<ApiHeader*>(desc), nullptr);
    if (outContext) *outContext = ctx;
    return r == 0;
}
void FrameGenPacingTestSwitch(int mode) { SetFrameGenPacingTuning(mode); }
void FrameGenPacingTestQuery(void* fakeQuery) { g_query = reinterpret_cast<QueryFn>(fakeQuery); }
void FrameGenPacingTestDestroy(void* context) { DestroyHook(&context, nullptr); }

const char* FrameGenPacingTestProvider(void* fakeCreate, void* fakeQuery, uint64_t type)
{
    static char out[64];
    g_supported = [] { return true; };
    g_create = reinterpret_cast<CreateFn>(fakeCreate);
    g_query = reinterpret_cast<QueryFn>(fakeQuery);
    alignas(8) uint8_t desc[0x40] = {};
    reinterpret_cast<ApiHeader*>(desc)->type = type;
    void* ctx = nullptr;
    CreateHook(&ctx, reinterpret_cast<ApiHeader*>(desc), nullptr);
    g_query = nullptr;
    AcquireSRWLockShared(&g_infoLock);
    strcpy_s(out, g_providerFg);
    ReleaseSRWLockShared(&g_infoLock);
    return out;
}

void FrameGenOrderTestReset(void* fakeConfigure, void* fakeDispatch)
{
    g_supported = [] { return true; };
    g_configureNext = reinterpret_cast<ConfigureFn>(fakeConfigure);
    g_dispatchApi = reinterpret_cast<DispatchFnApi>(fakeDispatch);
    AcquireSRWLockExclusive(&g_orderLock);
    g_os = FrameGenOrderStats{};
    memset(g_order, 0, sizeof g_order);
    g_anyPrepare = false;
    ReleaseSRWLockExclusive(&g_orderLock);
}

void FrameGenQuietTestReset(bool watched)
{
    g_configureWatched = watched;
    g_fgEnabled = -1;
    g_fgInConfigure = 0;
    g_fgSwitches = kSwitchesLogged;
}

int FrameGenQuietTestInConfigure() { return g_fgInConfigure.load(); }

uint32_t FrameGenOrderTestCall(bool configure, void* desc)
{
    void* ctx = reinterpret_cast<void*>(0x1234);
    return configure ? ConfigureHook(&ctx, static_cast<ApiHeader*>(desc)) : DispatchHook(&ctx, static_cast<ApiHeader*>(desc));
}

FrameGenOrderStats FrameGenOrderTestStats()
{
    AcquireSRWLockShared(&g_orderLock);
    const FrameGenOrderStats o = g_os;
    ReleaseSRWLockShared(&g_orderLock);
    return o;
}

int FrameGenPacingTestApplied() { return g_applied; }
void* FrameGenPacingTestContext() { return g_context; }

const char* FrameGenPacingTestExportPair()
{
    const auto savedCreate = g_create.load();
    const auto savedDestroy = g_destroy.load();
    const auto savedConfigure = g_configure.load(), savedConfigureNext = g_configureNext.load();
    const auto savedDispatchApi = g_dispatchApi.load();
    const auto savedQuery = g_query.load();
    const bool savedDestroyHooked = g_destroyHooked.load(), savedConfigureWatched = g_configureWatched.load();
    uint8_t* const savedLibrary = g_library;
    const auto savedSupported = g_supported;
    const int savedMode = g_mode.load();
    AcquireSRWLockExclusive(&g_lock);
    void* const savedContext = g_context;
    const int savedApplied = g_applied;
    const bool savedDriverChain = g_driverChain, savedDriverLogged = g_driverLogged;
    g_context = nullptr; g_applied = 0; g_driverChain = false; g_driverLogged = false;
    ReleaseSRWLockExclusive(&g_lock);

    const char* fail = nullptr;
    auto* const arena = static_cast<uint8_t*>(VirtualAlloc(nullptr, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!arena) return "fgpace test: VirtualAlloc failed";
    uint8_t *const fakeBase = arena, *const stubs = arena + 4096;

    struct PairMock { void* destroySlot = nullptr; int mode = 0, destroyProtCalls = 0, freeCalls = 0; };
    static PairMock* s_pm = nullptr;
    rollback::RollbackOps ops{};
    ops.protectMem = +[](void* a, size_t sz, DWORD p, DWORD* old) -> BOOL {
        if (s_pm && a == s_pm->destroySlot) {
            const int call = ++s_pm->destroyProtCalls;
            if ((s_pm->mode == 1 && call == 1) || (s_pm->mode == 2 && call == 2)) return FALSE;
        }
        return VirtualProtect(a, sz, p, old);
    };
    ops.freeCode = +[](void*) -> BOOL { if (s_pm) ++s_pm->freeCalls; return TRUE; };

    // 1. Failed initial VirtualProtect(RW) on destroy slot -> abort cleanly before touching any slot, free stubs.
    {
        uint32_t slots[4] = {0x100, 0x200, 0x300, 0x400};
        g_destroyHooked.store(false, std::memory_order_release);
        g_library = nullptr;
        PairMock m{&slots[1], 1, 0, 0};
        s_pm = &m;
        DWORD oldStub = 0;
        VirtualProtect(stubs, 4096, PAGE_READWRITE, &oldStub);
        const bool ok = HookLibrarySlots(fakeBase, stubs, &slots[0], &slots[1], &slots[2], &slots[3], nullptr, ops);
        s_pm = nullptr;
        if (ok || slots[0] != 0x100 || slots[1] != 0x200 || slots[2] != 0x300 || slots[3] != 0x400 ||
            g_destroyHooked.load() || m.freeCalls != 1 || g_create.load() != nullptr || g_destroy.load() != nullptr)
            fail = "fgpace test: failed initial destroy protect must leave all slots untouched and free stubs";
    }
    // 2. Failed post-exchange VirtualProtect restore on destroy slot -> destroy active, create unhooked, stubs retained.
    if (!fail) {
        uint32_t slots[4] = {0x100, 0x200, 0x300, 0x400};
        g_destroyHooked.store(false, std::memory_order_release);
        g_library = nullptr;
        PairMock m{&slots[1], 2, 0, 0};
        s_pm = &m;
        DWORD oldStub = 0;
        VirtualProtect(stubs, 4096, PAGE_READWRITE, &oldStub);
        const bool ok = HookLibrarySlots(fakeBase, stubs, &slots[0], &slots[1], &slots[2], &slots[3], nullptr, ops);
        s_pm = nullptr;
        const auto wantDestroyRva = static_cast<uint32_t>((stubs + 16) - fakeBase);
        if (ok || slots[1] != wantDestroyRva || slots[0] != 0x100 || !g_destroyHooked.load() ||
            m.freeCalls != 0 || g_destroy.load() != reinterpret_cast<DestroyFn>(fakeBase + 0x200))
            fail = "fgpace test: failed post-exchange destroy restore must retain stubs/original and leave create unhooked";
    }
    // 3. Defensive pass-through: CreateHook with g_destroyHooked=false forwards but never caches g_context.
    if (!fail) {
        static int s_createCalls = 0, s_cfgCalls = 0;
        s_createCalls = s_cfgCalls = 0;
        g_supported = [] { return true; };
        g_create = +[](void** ctx, ApiHeader*, const void*) -> uint32_t {
            ++s_createCalls; if (ctx) *ctx = reinterpret_cast<void*>(uintptr_t{0xCAFEBABE}); return 0;
        };
        g_configure = +[](void**, const ApiHeader*) -> uint32_t { ++s_cfgCalls; return 0; };
        g_destroyHooked.store(false, std::memory_order_release);
        g_mode.store(1, std::memory_order_relaxed);
        alignas(8) uint8_t desc[0x40] = {};
        reinterpret_cast<ApiHeader*>(desc)->type = kTypeSwapNew;
        void* ctx = nullptr;
        const uint32_t r = CreateHook(&ctx, reinterpret_cast<ApiHeader*>(desc), nullptr);
        if (r != 0 || s_createCalls != 1 || s_cfgCalls != 0 || g_context != nullptr)
            fail = "fgpace test: CreateHook must remain pass-through and never cache context when destroy tracking is inactive";
    }

    VirtualFree(arena, 0, MEM_RELEASE);
    g_create = savedCreate; g_destroy = savedDestroy; g_configure = savedConfigure;
    g_configureNext = savedConfigureNext; g_dispatchApi = savedDispatchApi; g_query = savedQuery;
    g_destroyHooked.store(savedDestroyHooked, std::memory_order_release);
    g_configureWatched.store(savedConfigureWatched, std::memory_order_relaxed);
    g_library = savedLibrary; g_supported = savedSupported; g_mode.store(savedMode, std::memory_order_relaxed);
    AcquireSRWLockExclusive(&g_lock);
    g_context = savedContext; g_applied = savedApplied; g_driverChain = savedDriverChain; g_driverLogged = savedDriverLogged;
    ReleaseSRWLockExclusive(&g_lock);
    return fail;
}
#endif

}  // namespace opf
