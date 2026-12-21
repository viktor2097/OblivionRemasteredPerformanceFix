// PsoWaitNoSpin:
// Fixes UE 5.3's FD3D12PipelineState::InternalGetPipelineState() (exe+0x2527400) busy-spin lock convoy:
//
// In stock UE 5.3 (D3D12Pipelines.cpp):
//   - InternalGetPipelineState() acquires the per-PSO SRW lock (this+0x30) exclusively at function entry.
//   - If this->Worker != nullptr (async PSO task), it completes/deletes Worker and writes InitState (this+0x38).
//   - Otherwise, if this->InitState == 1 (Uninitialized — another thread is creating this PSO inline via
//     CreatePipelineState), the stock code enters a tight QueryPerformanceCounter loop (0x25274C0..0x25274D1)
//     WITH ZERO PAUSE/YIELD AND WHILE STILL HOLDING this->Lock (this+0x30) EXCLUSIVELY!
//   - Every other thread asking for the same PSO then blocks at AcquireSRWLockExclusive(this+0x30), forming
//     an SRW lock convoy. Under a cold shader cache or driver compile stall, duplicate FCompilePipelineStateTask
//     workers burn 100% CPU across multiple cores and can exhaust all 14 UE5 TaskGraph workers, starving GameThread
//     tick tasks (tg0) while reserve workers stay asleep.
//
// Fix (generic UE 5.3 fix — NVIDIA + AMD, zero visual or behavioral change):
//   - Byte-pattern discovers FD3D12PipelineState::InternalGetPipelineState() and verifies all four struct offsets
//     (+0x20 PSO, +0x28 Worker, +0x30 Lock, +0x38 InitState) and IAT calls directly from machine code.
//   - Installs a verified 5-byte entry detour via sealed RX trampoline (PinSelf + SealExecMemoryOrFree +
//     ApplyPatchTransaction).
//   - When Worker != nullptr, releases Lock and delegates to the original stock function untouched.
//   - When Worker == nullptr && InitState == 1, releases Lock immediately (eliminating the SRW lock convoy),
//     runs a brief ~50 us _mm_pause() spin (SpinPhase) for fast completions, then:
//       * On a UE5 TaskGraph worker thread (when TaskWaitDeadlockGuard is active), hands the worker slot to a
//         reserve worker via TaskWaitGuardReserveWhile() so GameThread tick tasks never starve, sleeping at 0% CPU.
//       * On other threads (or if no reserve worker is free), waits off-lock via WaitOnAddress (1 ms poll cap, 0% CPU).
//     Re-acquires Lock once InitState != 1 (or Worker != nullptr) to guarantee exact stock memory ordering and
//     handle any hypothetical Worker transition safely.
#include "common.h"
#include "../core/rollback_safe.h"

#include <intrin.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace opf {
namespace {

// Exact layout of FD3D12PipelineState verified by pattern discovery against InternalGetPipelineState:
//   +0x20: ID3D12PipelineState* PipelineState
//   +0x28: FAsyncTask<...>* Worker
//   +0x30: SRWLOCK Lock
//   +0x38: volatile int32_t InitState (0 = Initialized, 1 = Uninitialized, 2 = Failed)
struct PsoEntry {
    uint8_t pad0[0x20];
    void* pso;
    void* volatile worker;
    SRWLOCK lock;
    volatile int32_t initState;
};
static_assert(offsetof(PsoEntry, pso) == 0x20, "PSO offset");
static_assert(offsetof(PsoEntry, worker) == 0x28, "Worker offset");
static_assert(offsetof(PsoEntry, lock) == 0x30, "Lock offset");
static_assert(offsetof(PsoEntry, initState) == 0x38, "InitState offset");

constexpr int32_t kPsoUninitialized = 1;

// Prologue + AcquireSRWLockExclusive + Worker null check (offsets +0x00..+0x22):
//   48 89 5C 24 20              mov [rsp+20h], rbx        (5 bytes: overwritten by E9 rel32)
//   56                          push rsi
//   48 83 EC 20                 sub rsp, 20h
//   48 8D 71 30                 lea rsi, [rcx+30h]        (+0x30 Lock)
//   48 8B D9                    mov rbx, rcx
//   48 8B CE                    mov rcx, rsi
//   FF 15 ?? ?? ?? ??           call [AcquireSRWLockExclusive]
//   48 8B 4B 28                 mov rcx, [rbx+28h]        (+0x28 Worker)
//   48 85 C9                    test rcx, rcx
//   74 6D                       je +0x6D (-> +0x90)
constexpr const char* kEntryPattern =
    "48 89 5C 24 20 56 48 83 EC 20 48 8D 71 30 48 8B D9 48 8B CE FF 15 ?? ?? ?? ?? 48 8B 4B 28 48 85 C9 74 6D";
constexpr uint8_t kOrigEntry5[5] = {0x48, 0x89, 0x5C, 0x24, 0x20};

// +0x90: mov eax, [rbx+38h]; cmp eax, 1; jne +0x3B (-> +0xD3)
constexpr const char* kElseCheckPattern = "8B 43 38 83 F8 01 75 3B";
// +0xC0: lea rcx, [rsp+38h]; call [QPC]; mov eax, [rbx+38h]; cmp eax, 1; je -0x13 (-> +0xC0)
// +0xD3: mov rbx, [rbx+20h]; mov rcx, rsi; call [ReleaseSRWLockExclusive]
constexpr const char* kSpinAndExitPattern =
    "48 8D 4C 24 38 FF 15 ?? ?? ?? ?? 8B 43 38 83 F8 01 74 ED 48 8B 5B 20 48 8B CE FF 15 ?? ?? ?? ??";

constexpr size_t kElseOff = 0x90;
constexpr size_t kSpinOff = 0xC0;
constexpr size_t kAcquireCallOff = 0x14;
constexpr size_t kQpcCallOff = 0xC5;
constexpr size_t kReleaseCallOff = 0xDA;
constexpr size_t kMinFnSize = 0xED;

using InternalGetPsoFn = void*(__fastcall*)(void* self);

std::atomic<InternalGetPsoFn> g_orig{nullptr};
std::atomic<bool> g_installed{false};
std::atomic<bool> g_enabled{true};

// Statistics.
std::atomic<uint64_t> g_calls{0};
std::atomic<uint64_t> g_workerDelegates{0};
std::atomic<uint64_t> g_offLockWaits{0};
std::atomic<uint64_t> g_reserveHandoffs{0};
std::atomic<uint64_t> g_wordBlocks{0};
std::atomic<uint64_t> g_waitTotalUs{0};
std::atomic<uint64_t> g_waitMaxUs{0};

bool PinSelfForPsoWait()
{
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&PinSelfForPsoWait), &mod) ||
        !mod) {
        return false;
    }
    s_pinned.store(true, std::memory_order_release);
    return true;
}

uint64_t NowUs() noexcept
{
    static uint64_t s_freq = 0;
    if (!s_freq) {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        s_freq = f.QuadPart > 0 ? static_cast<uint64_t>(f.QuadPart) : 10000000ull;
    }
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    return QpcToMicroseconds(static_cast<uint64_t>(now.QuadPart), s_freq);
}

void RaiseMaxU64(std::atomic<uint64_t>& dst, uint64_t v) noexcept
{
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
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
    const uint64_t t0 = NowUs();
    int spin = 0;
    uint64_t deadline = 0;
    while (!IsPsoReadyOrHasWorker(self)) {
        if (SpinPhase(spin, deadline)) continue;

        // Long wait (> ~50 us): hand off TaskGraph worker slot to a reserve worker when available,
        // otherwise sleep at 0% CPU on InitState with a 1 ms cap (handles Worker null->non-null or
        // unhooked producer stores without burning CPU or holding Lock).
        if (TaskWaitGuardReserveWhile(&IsPsoReadyOrHasWorker, self, 1)) {
            g_reserveHandoffs.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        int32_t seen = kPsoUninitialized;
        g_wordBlocks.fetch_add(1, std::memory_order_relaxed);
        BlockOnWordFor(&self->initState, &seen, sizeof seen, 1);
    }
    const uint64_t dt = NowUs() - t0;
    g_waitTotalUs.fetch_add(dt, std::memory_order_relaxed);
    RaiseMaxU64(g_waitMaxUs, dt);
}

void* __fastcall HookInternalGetPipelineState(void* rawSelf)
{
    const InternalGetPsoFn orig = g_orig.load(std::memory_order_acquire);
    if (!rawSelf || !g_enabled.load(std::memory_order_relaxed)) {
        return orig ? orig(rawSelf) : nullptr;
    }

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
    if (fn + kMinFnSize > game.text.end) {
        if (why) *why = "function truncated before end of .text";
        return nullptr;
    }
    if (!MatchesAt(fn + kElseOff, ParsePattern(kElseCheckPattern))) {
        if (why) *why = "InitState check at +0x90 mismatch";
        return nullptr;
    }
    if (!MatchesAt(fn + kSpinOff, ParsePattern(kSpinAndExitPattern))) {
        if (why) *why = "spin loop or exit at +0xC0 mismatch";
        return nullptr;
    }
    // Verify the three IAT slots referenced by the function are AcquireSRWLockExclusive,
    // QueryPerformanceCounter, and ReleaseSRWLockExclusive.
    void** const acqSlot = FindImportSlot(game.base, "KERNEL32.dll", "AcquireSRWLockExclusive");
    void** const relSlot = FindImportSlot(game.base, "KERNEL32.dll", "ReleaseSRWLockExclusive");
    void** const qpcSlot = FindImportSlot(game.base, "KERNEL32.dll", "QueryPerformanceCounter");
    if (!acqSlot || !relSlot || !qpcSlot) {
        if (why) *why = "KERNEL32 SRW/QPC IAT slot missing";
        return nullptr;
    }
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
    if (!beforeGameCode) {
        Log("[psowait] PsoWaitNoSpin not installed: loaded late, after game threads started");
        return false;
    }
    if (!PinSelfForPsoWait()) {
        Log("[psowait] PsoWaitNoSpin not installed: failed to pin module");
        return false;
    }

    const GameModule& game = Game();
    const char* why = nullptr;
    uint8_t* fn = DiscoverInternalGetPipelineState(game, &why);
    if (!fn) {
        Log("[psowait] PsoWaitNoSpin unavailable (%s)", why ? why : "unknown");
        return false;
    }

    // Allocate one near executable page holding:
    //   [0x00..0x0D]: 14-byte jump relay -> HookInternalGetPipelineState (FF 25 00000000 + abs64)
    //   [0x10..0x22]: 19-byte trampoline -> original 5-byte mov [rsp+20h], rbx + FF 25 00000000 + abs64(fn+5)
    uint8_t* page = AllocNearGame(64);
    if (!page) {
        Log("[psowait] PsoWaitNoSpin not installed: AllocNearGame failed");
        return false;
    }

    uint8_t* const relay = page;
    uint8_t* const tramp = page + 16;

    // Relay: jmp qword ptr [rip+0]; dq &HookInternalGetPipelineState
    relay[0] = 0xFF;
    relay[1] = 0x25;
    memset(relay + 2, 0, 4);
    const uintptr_t hookAddr = reinterpret_cast<uintptr_t>(&HookInternalGetPipelineState);
    memcpy(relay + 6, &hookAddr, 8);

    // Trampoline: original 5 bytes (mov [rsp+20h], rbx) + jmp qword ptr [rip+0]; dq fn+5
    memcpy(tramp, kOrigEntry5, 5);
    tramp[5] = 0xFF;
    tramp[6] = 0x25;
    memset(tramp + 7, 0, 4);
    const uintptr_t resumeAddr = reinterpret_cast<uintptr_t>(fn + 5);
    memcpy(tramp + 11, &resumeAddr, 8);

    const int64_t rel = static_cast<int64_t>(relay - (fn + 5));
    if (rel < INT32_MIN || rel > INT32_MAX) {
        VirtualFree(page, 0, MEM_RELEASE);
        Log("[psowait] PsoWaitNoSpin not installed: relay out of rel32 range");
        return false;
    }

    if (!rollback::SealExecMemoryOrFree(page, 64, "psowait")) {
        Log("[psowait] PsoWaitNoSpin not installed: SealExecMemoryOrFree failed");
        return false;
    }

    g_orig.store(reinterpret_cast<InternalGetPsoFn>(tramp), std::memory_order_release);

    uint8_t patch[5];
    patch[0] = 0xE9;
    const int32_t rel32 = static_cast<int32_t>(rel);
    memcpy(patch + 1, &rel32, 4);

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
    if (g_installed.load(std::memory_order_acquire) && prev != enabled) {
        Log("[psowait] live config: PsoWaitNoSpin=%d", enabled ? 1 : 0);
    }
}

void LogPsoWaitNoSpinStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    const uint64_t calls = g_calls.exchange(0, std::memory_order_relaxed);
    const uint64_t workerDel = g_workerDelegates.exchange(0, std::memory_order_relaxed);
    const uint64_t waits = g_offLockWaits.exchange(0, std::memory_order_relaxed);
    const uint64_t handoffs = g_reserveHandoffs.exchange(0, std::memory_order_relaxed);
    const uint64_t blocks = g_wordBlocks.exchange(0, std::memory_order_relaxed);
    const uint64_t totUs = g_waitTotalUs.exchange(0, std::memory_order_relaxed);
    const uint64_t maxUs = g_waitMaxUs.exchange(0, std::memory_order_relaxed);
    if (!waits && !calls) return;
    Log("[psowait] calls=%llu workerDel=%llu offLockWaits=%llu reserveHandoffs=%llu wordBlocks=%llu waitMs=%.1f maxMs=%.1f",
        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(workerDel),
        static_cast<unsigned long long>(waits), static_cast<unsigned long long>(handoffs),
        static_cast<unsigned long long>(blocks), totUs / 1000.0, maxUs / 1000.0);
}

// ---- Self-test helpers ----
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
    g_calls.store(0, std::memory_order_relaxed);
    g_workerDelegates.store(0, std::memory_order_relaxed);
    g_offLockWaits.store(0, std::memory_order_relaxed);
    g_reserveHandoffs.store(0, std::memory_order_relaxed);
    g_wordBlocks.store(0, std::memory_order_relaxed);
    g_waitTotalUs.store(0, std::memory_order_relaxed);
    g_waitMaxUs.store(0, std::memory_order_relaxed);
}

void* PsoWaitNoSpinTestCall(void* psoEntry) { return HookInternalGetPipelineState(psoEntry); }

void PsoWaitNoSpinTestGetStats(PsoWaitNoSpinStats* out)
{
    if (!out) return;
    out->calls = g_calls.load(std::memory_order_relaxed);
    out->workerDelegates = g_workerDelegates.load(std::memory_order_relaxed);
    out->offLockWaits = g_offLockWaits.load(std::memory_order_relaxed);
    out->reserveHandoffs = g_reserveHandoffs.load(std::memory_order_relaxed);
    out->wordBlocks = g_wordBlocks.load(std::memory_order_relaxed);
}

}  // namespace opf
