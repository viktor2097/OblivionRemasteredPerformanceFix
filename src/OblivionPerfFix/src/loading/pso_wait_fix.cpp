// PsoWaitNoSpin: fixes FD3D12PipelineState::InternalGetPipelineState() SRW-held QPC spin convoy.
// Releases Lock while InitState == 1 (Uninitialized), runs brief SpinPhase, then TaskWaitGuardReserveWhile / WaitOnAddress.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <intrin.h>

#include <atomic>
#include <cstdint>

namespace opf {
namespace {

struct PsoEntry {
    uint8_t pad0[0x20];
    void* pso;
    void* volatile worker;
    SRWLOCK lock;
    volatile int32_t initState;
};
static_assert(offsetof(PsoEntry, pso) == 0x20 && offsetof(PsoEntry, worker) == 0x28 &&
              offsetof(PsoEntry, lock) == 0x30 && offsetof(PsoEntry, initState) == 0x38, "PsoEntry layout");

constexpr int32_t kPsoUninitialized = 1;

constexpr const char* kEntryPattern =
    "48 89 5C 24 20 56 48 83 EC 20 48 8D 71 30 48 8B D9 48 8B CE FF 15 ?? ?? ?? ?? 48 8B 4B 28 48 85 C9 74 6D";
constexpr uint8_t kOrigEntry5[5] = {0x48, 0x89, 0x5C, 0x24, 0x20};
constexpr const char* kElseCheckPattern = "8B 43 38 83 F8 01 75 3B";
constexpr const char* kSpinAndExitPattern =
    "48 8D 4C 24 38 FF 15 ?? ?? ?? ?? 8B 43 38 83 F8 01 74 ED 48 8B 5B 20 48 8B CE FF 15 ?? ?? ?? ??";
constexpr size_t kElseOff = 0x90, kSpinOff = 0xC0, kAcquireCallOff = 0x14, kQpcCallOff = 0xC5, kReleaseCallOff = 0xDA, kMinFnSize = 0xED;

using InternalGetPsoFn = void*(__fastcall*)(void* self);

std::atomic<InternalGetPsoFn> g_orig{nullptr};
std::atomic<bool> g_installed{false}, g_enabled{true};
std::atomic<uint64_t> g_calls{0}, g_workerDelegates{0}, g_offLockWaits{0}, g_reserveHandoffs{0},
    g_wordBlocks{0}, g_waitTotalUs{0}, g_waitMaxUs{0};

bool PinSelfForPsoWait()
{
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&PinSelfForPsoWait), &mod) || !mod)
        return false;
    s_pinned.store(true, std::memory_order_release);
    return true;
}

inline int32_t LoadInitStateAcquire(const PsoEntry* e) noexcept
{
    const int32_t v = __iso_volatile_load32(reinterpret_cast<const volatile int*>(&e->initState));
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

inline void* LoadWorkerAcquire(const PsoEntry* e) noexcept
{
    const int64_t v = __iso_volatile_load64(reinterpret_cast<const volatile long long*>(&e->worker));
    std::atomic_thread_fence(std::memory_order_acquire);
    return reinterpret_cast<void*>(v);
}

bool IsPsoReadyOrHasWorker(void* ctx) noexcept
{
    const auto* e = static_cast<const PsoEntry*>(ctx);
    return LoadInitStateAcquire(e) != kPsoUninitialized || LoadWorkerAcquire(e) != nullptr;
}

void WaitOffLock(PsoEntry* self)
{
    const uint64_t t0 = util::NowUs();
    int spin = 0;
    uint64_t deadline = 0;
    while (!IsPsoReadyOrHasWorker(self)) {
        if (SpinPhase(spin, deadline)) continue;
        if (TaskWaitGuardReserveWhile(&IsPsoReadyOrHasWorker, self, 1)) {
            g_reserveHandoffs.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        int32_t seen = kPsoUninitialized;
        g_wordBlocks.fetch_add(1, std::memory_order_relaxed);
        BlockOnWordFor(&self->initState, &seen, sizeof seen, 1);
    }
    const uint64_t dt = util::NowUs() - t0;
    g_waitTotalUs.fetch_add(dt, std::memory_order_relaxed);
    util::AtomicMax(g_waitMaxUs, dt);
}

void* __fastcall HookInternalGetPipelineState(void* rawSelf)
{
    const InternalGetPsoFn orig = g_orig.load(std::memory_order_acquire);
    if (!rawSelf || !g_enabled.load(std::memory_order_relaxed)) return orig ? orig(rawSelf) : nullptr;
    g_calls.fetch_add(1, std::memory_order_relaxed);
    auto* self = static_cast<PsoEntry*>(rawSelf);
    for (;;) {
        AcquireSRWLockExclusive(&self->lock);
        if (self->worker != nullptr) {
            ReleaseSRWLockExclusive(&self->lock);
            g_workerDelegates.fetch_add(1, std::memory_order_relaxed);
            return orig ? orig(rawSelf) : nullptr;
        }
        if (LoadInitStateAcquire(self) != kPsoUninitialized) {
            void* pso = self->pso;
            ReleaseSRWLockExclusive(&self->lock);
            return pso;
        }
        ReleaseSRWLockExclusive(&self->lock);
        g_offLockWaits.fetch_add(1, std::memory_order_relaxed);
        WaitOffLock(self);
    }
}

uint8_t* DiscoverInternalGetPipelineState(const GameModule& game, const char** why)
{
    const auto hits = FindAll(game.text, ParsePattern(kEntryPattern));
    if (hits.size() != 1) {
        if (why) *why = hits.empty() ? "entry pattern not found" : "entry pattern not unique";
        return nullptr;
    }
    uint8_t* fn = hits[0];
    if (fn + kMinFnSize > game.text.end) { if (why) *why = "function truncated before end of .text"; return nullptr; }
    if (!MatchesAt(fn + kElseOff, ParsePattern(kElseCheckPattern))) { if (why) *why = "InitState check at +0x90 mismatch"; return nullptr; }
    if (!MatchesAt(fn + kSpinOff, ParsePattern(kSpinAndExitPattern))) { if (why) *why = "spin loop or exit at +0xC0 mismatch"; return nullptr; }
    void** const acqSlot = FindImportSlot(game.base, "KERNEL32.dll", "AcquireSRWLockExclusive");
    void** const relSlot = FindImportSlot(game.base, "KERNEL32.dll", "ReleaseSRWLockExclusive");
    void** const qpcSlot = FindImportSlot(game.base, "KERNEL32.dll", "QueryPerformanceCounter");
    if (!acqSlot || !relSlot || !qpcSlot) { if (why) *why = "KERNEL32 SRW/QPC IAT slot missing"; return nullptr; }
    if (reinterpret_cast<void**>(RipTarget(fn + kAcquireCallOff, 2, 6)) != acqSlot ||
        reinterpret_cast<void**>(RipTarget(fn + kQpcCallOff, 2, 6)) != qpcSlot ||
        reinterpret_cast<void**>(RipTarget(fn + kReleaseCallOff, 2, 6)) != relSlot) {
        if (why) *why = "IAT target mismatch on Acquire/QPC/Release";
        return nullptr;
    }
    return fn;
}

}  // namespace

bool InstallPsoWaitNoSpin(bool beforeGameCode, bool enabled)
{
    g_enabled.store(enabled, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire)) return true;
    if (!enabled) return false;
    if (!beforeGameCode) { Log("[psowait] PsoWaitNoSpin not installed: loaded late, after game threads started"); return false; }
    if (!PinSelfForPsoWait()) { Log("[psowait] PsoWaitNoSpin not installed: failed to pin module"); return false; }

    const GameModule& game = Game();
    const char* why = nullptr;
    uint8_t* fn = DiscoverInternalGetPipelineState(game, &why);
    if (!fn) { Log("[psowait] PsoWaitNoSpin unavailable (%s)", why ? why : "unknown"); return false; }

    uint8_t* page = AllocNearGame(64);
    if (!page) { Log("[psowait] PsoWaitNoSpin not installed: AllocNearGame failed"); return false; }
    const int64_t rel = static_cast<int64_t>(page - (fn + 5));
    if (!util::FitsRel32(rel)) {
        FreeOwnCode(page);
        Log("[psowait] PsoWaitNoSpin not installed: relay out of rel32 range");
        return false;
    }

    x64::Emitter e(page, 64);
    e.jmpAbs(reinterpret_cast<const void*>(&HookInternalGetPipelineState));
    e.alignCC(16);
    uint8_t* const tramp = e.cursor();
    e.raw(kOrigEntry5, 5);
    e.jmpAbs(fn + 5);

    if (!rollback::SealExecMemoryOrFree(page, 64, "psowait")) {
        Log("[psowait] PsoWaitNoSpin not installed: SealExecMemoryOrFree failed");
        return false;
    }

    g_orig.store(reinterpret_cast<InternalGetPsoFn>(tramp), std::memory_order_release);
    uint8_t patch[5] = {0xE9};
    util::WriteUnaligned<int32_t>(patch + 1, static_cast<int32_t>(rel));
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(fn, patch, 5);
    const rollback::RollbackOutcome ro =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), page, {}, false, "psowait");
    if (!ro.applied) {
        if (ro.canClearOriginals) g_orig.store(nullptr, std::memory_order_release);
        Log("[psowait] PsoWaitNoSpin not installed: entry patch failed");
        return false;
    }

    g_installed.store(true, std::memory_order_release);
    Log("[psowait] PsoWaitNoSpin installed at FD3D12PipelineState::InternalGetPipelineState exe+0x%X",
        static_cast<unsigned>(fn - game.base));
    return true;
}

void SetPsoWaitNoSpin(bool enabled)
{
    const bool prev = g_enabled.exchange(enabled, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire) && prev != enabled)
        Log("[psowait] live config: PsoWaitNoSpin=%d", enabled ? 1 : 0);
}

void LogPsoWaitNoSpinStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    const uint64_t calls = g_calls.exchange(0, std::memory_order_relaxed),
                   workerDel = g_workerDelegates.exchange(0, std::memory_order_relaxed),
                   waits = g_offLockWaits.exchange(0, std::memory_order_relaxed),
                   handoffs = g_reserveHandoffs.exchange(0, std::memory_order_relaxed),
                   blocks = g_wordBlocks.exchange(0, std::memory_order_relaxed),
                   totUs = g_waitTotalUs.exchange(0, std::memory_order_relaxed),
                   maxUs = g_waitMaxUs.exchange(0, std::memory_order_relaxed);
    if (!waits && !calls) return;
    Log("[psowait] calls=%llu workerDel=%llu offLockWaits=%llu reserveHandoffs=%llu wordBlocks=%llu waitMs=%.1f maxMs=%.1f",
        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(workerDel),
        static_cast<unsigned long long>(waits), static_cast<unsigned long long>(handoffs),
        static_cast<unsigned long long>(blocks), totUs / 1000.0, maxUs / 1000.0);
}

#ifdef OPF_SELFTEST
bool PsoWaitNoSpinTestDiscover(const GameModule& game, uint32_t* outRva, const char** why)
{
    uint8_t* fn = DiscoverInternalGetPipelineState(game, why);
    if (!fn) return false;
    if (outRva) *outRva = static_cast<uint32_t>(fn - game.base);
    return true;
}

void PsoWaitNoSpinTestSetOrig(void* origFn, bool enabled)
{
    g_orig.store(reinterpret_cast<InternalGetPsoFn>(origFn), std::memory_order_release);
    g_enabled.store(enabled, std::memory_order_relaxed);
    g_calls = 0; g_workerDelegates = 0; g_offLockWaits = 0; g_reserveHandoffs = 0;
    g_wordBlocks = 0; g_waitTotalUs = 0; g_waitMaxUs = 0;
}

void* PsoWaitNoSpinTestCall(void* psoEntry) { return HookInternalGetPipelineState(psoEntry); }

void PsoWaitNoSpinTestGetStats(PsoWaitNoSpinStats* out)
{
    if (!out) return;
    *out = {g_calls.load(std::memory_order_relaxed), g_workerDelegates.load(std::memory_order_relaxed),
            g_offLockWaits.load(std::memory_order_relaxed), g_reserveHandoffs.load(std::memory_order_relaxed),
            g_wordBlocks.load(std::memory_order_relaxed)};
}
#endif

}  // namespace opf
