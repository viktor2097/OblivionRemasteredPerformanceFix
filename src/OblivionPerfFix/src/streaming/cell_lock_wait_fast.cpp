// CellLockWaitFast: replaces blind KERNEL32!Sleep([rdi+0x100]) retry waits inside the old engine's
// TES::s_CellLockMap keyed lock (exe+0x694FA70 / unlock exe+0x694FC80) with a brief user-space spin
// followed by a Dekker-ordered WaitOnAddress / WakeByAddressAll wait with bounded timeout fallback.
// Eliminates ~11 ms OblivionThread Sleep stalls (which cascade into GameThread PairSync hitches)
// during background cell-loading lock contention while remaining 100% deadlock-proof.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace opf {
namespace {

using LockMutexFn = void(__fastcall*)(void* mutex, const char* tag);
using UnlockMutexFn = uintptr_t(__fastcall*)(void* mutex);
using SleepWrapperFn = void(__fastcall*)(uint32_t sleepMs, uint8_t immediate);

constexpr char kLockEntryPat[] =
    "48 89 5C 24 20 56 57 41 56 48 83 EC 20 48 89 6C 24 40 48 8B F2 "
    "4C 89 7C 24 48 48 8B F9 0F 1F 00 48 8D 15 ?? ?? ?? ?? "
    "48 8D 8F 80 00 00 00 E8 ?? ?? ?? ??";
constexpr size_t kLockLoopHeadOff = 0x20;
constexpr size_t kLockMutexCallOff = 0x2E;

constexpr char kLockSleepPat[] =
    "48 8D 8F 80 00 00 00 E8 ?? ?? ?? ?? "
    "8B 8F 00 01 00 00 B2 01 E8 ?? ?? ?? ?? E9 ?? ?? ?? ??";
constexpr size_t kLockSleepUnlockCallOff = 0x07;
constexpr size_t kLockSleepCallOff = 0x14;
constexpr size_t kLockSleepRetryJmpOff = 0x19;

constexpr char kUnlockEntryPat[] =
    "48 89 5C 24 10 48 89 6C 24 18 56 57 41 56 48 83 EC 20 "
    "48 8B EA 48 8B D9 48 8D 15 ?? ?? ?? ?? 48 83 E9 80 E8 ?? ?? ?? ??";
constexpr size_t kUnlockEntryLockCallOff = 0x23;

constexpr char kUnlockTailPat[] =
    "48 8D 8B 80 00 00 00 48 8B 5C 24 48 48 8B 6C 24 50 48 83 C4 20 "
    "41 5E 5F 5E E9 ?? ?? ?? ??";
constexpr size_t kUnlockTailJmpOff = 0x19;

// SleepWrapper (exe+0x68D4070): test dl, dl; je +7; jmp qword ptr [KERNEL32!Sleep]
constexpr uint8_t kSleepWrapperPrefix[7] = {0x84, 0xD2, 0x74, 0x07, 0x48, 0xFF, 0x25};

struct DiscoveredSites {
    uint8_t* lockEntry = nullptr;
    uint8_t* lockMutexCall = nullptr;
    uint8_t* sleepCall = nullptr;
    uint8_t* unlockEntry = nullptr;
    uint8_t* unlockTailJmp = nullptr;
    uint8_t* lockMutexFn = nullptr;
    uint8_t* unlockMutexFn = nullptr;
    uint8_t* sleepWrapperFn = nullptr;
};

std::atomic<LockMutexFn> g_origLockMutex{nullptr};
std::atomic<UnlockMutexFn> g_origUnlockMutex{nullptr};
std::atomic<SleepWrapperFn> g_origSleepWrapper{nullptr};

std::atomic<bool> g_installed{false};
std::atomic<bool> g_enabled{true};

// Dekker-ordered epoch/waiter pair for lost-wakeup-free waiting.
alignas(64) std::atomic<uint32_t> g_epoch{0};
alignas(64) std::atomic<int32_t> g_waiters{0};
thread_local uint32_t t_seenEpoch = 0;

std::atomic<uint64_t> g_waits{0};
std::atomic<uint64_t> g_spinHits{0};
std::atomic<uint64_t> g_kernelWaits{0};
std::atomic<uint64_t> g_wakes{0};
std::atomic<uint64_t> g_timeouts{0};
std::atomic<uint64_t> g_totalWaitUs{0};
std::atomic<uint64_t> g_maxWaitUs{0};

bool PinSelfForCellLockWaitFast()
{
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&PinSelfForCellLockWaitFast), &mod) ||
        !mod) {
        return false;
    }
    s_pinned.store(true, std::memory_order_release);
    return true;
}

void __fastcall HookLockMutex(void* mutex, const char* tag)
{
    // Sample epoch BEFORE acquiring the map mutex: any Unlock that completes after we inspect
    // the map entry and release the mutex will advance g_epoch past t_seenEpoch.
    t_seenEpoch = g_epoch.load(std::memory_order_acquire);
    if (const LockMutexFn orig = g_origLockMutex.load(std::memory_order_acquire)) {
        orig(mutex, tag);
    }
}

void __fastcall HookSleepWait(uint32_t sleepMs, uint8_t immediate)
{
    if (!g_enabled.load(std::memory_order_relaxed) || immediate == 0) {
        if (const SleepWrapperFn orig = g_origSleepWrapper.load(std::memory_order_acquire)) {
            orig(sleepMs, immediate);
        }
        return;
    }

    g_waits.fetch_add(1, std::memory_order_relaxed);
    const uint64_t t0 = util::NowUs();
    const uint32_t seen = t_seenEpoch;

    int spin = 0;
    uint64_t deadline = 0;
    while (g_epoch.load(std::memory_order_acquire) == seen) {
        if (!SpinPhase(spin, deadline)) break;
    }

    if (g_epoch.load(std::memory_order_acquire) != seen) {
        g_spinHits.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_waiters.fetch_add(1, std::memory_order_seq_cst);
        uint32_t expected = seen;
        if (g_epoch.load(std::memory_order_seq_cst) == expected) {
            g_kernelWaits.fetch_add(1, std::memory_order_relaxed);
            const uint32_t timeoutMs = sleepMs == 0 ? 1u : (sleepMs > 15u ? 15u : sleepMs);
            BlockOnWordFor(&g_epoch, &expected, sizeof expected, timeoutMs);
            if (g_epoch.load(std::memory_order_acquire) == expected) {
                g_timeouts.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            g_spinHits.fetch_add(1, std::memory_order_relaxed);
        }
        g_waiters.fetch_sub(1, std::memory_order_release);
    }

    const uint64_t dt = util::NowUs() - t0;
    g_totalWaitUs.fetch_add(dt, std::memory_order_relaxed);
    util::AtomicMax(g_maxWaitUs, dt);
}

uintptr_t __fastcall HookUnlockMutex(void* mutex)
{
    const UnlockMutexFn orig = g_origUnlockMutex.load(std::memory_order_acquire);
    const uintptr_t r = orig ? orig(mutex) : 0;
    g_epoch.fetch_add(1, std::memory_order_seq_cst);
    if (g_waiters.load(std::memory_order_seq_cst) > 0) {
        g_wakes.fetch_add(1, std::memory_order_relaxed);
        WakeWordAll(&g_epoch);
    }
    return r;
}

bool DiscoverSites(const GameModule& game, DiscoveredSites* out, const char** why)
{
    if (!out) return false;
    *out = {};

    const auto lockHits = FindAll(game.text, ParsePattern(kLockEntryPat));
    if (lockHits.size() != 1) {
        if (why) *why = lockHits.empty() ? "OT keyed lock entry not found" : "OT keyed lock entry not unique";
        return false;
    }
    uint8_t* const lockEntry = lockHits[0];

    const auto sleepHits = FindAll(game.text, ParsePattern(kLockSleepPat));
    if (sleepHits.size() != 1) {
        if (why) *why = sleepHits.empty() ? "OT keyed lock sleep block not found" : "OT keyed lock sleep block not unique";
        return false;
    }
    uint8_t* const sleepBlock = sleepHits[0];
    if (sleepBlock <= lockEntry || static_cast<size_t>(sleepBlock - lockEntry) >= 0x200u) {
        if (why) *why = "OT keyed lock sleep block outside lock function";
        return false;
    }
    if (pat::FollowRelJmp(sleepBlock + kLockSleepRetryJmpOff) != lockEntry + kLockLoopHeadOff) {
        if (why) *why = "OT keyed lock retry jump target mismatch";
        return false;
    }

    const auto unlockHits = FindAll(game.text, ParsePattern(kUnlockEntryPat));
    if (unlockHits.size() != 1) {
        if (why) *why = unlockHits.empty() ? "OT keyed unlock entry not found" : "OT keyed unlock entry not unique";
        return false;
    }
    uint8_t* const unlockEntry = unlockHits[0];

    const auto tailHits = FindAll(game.text, ParsePattern(kUnlockTailPat));
    if (tailHits.size() != 1) {
        if (why) *why = tailHits.empty() ? "OT keyed unlock tail not found" : "OT keyed unlock tail not unique";
        return false;
    }
    uint8_t* const unlockTail = tailHits[0];
    if (unlockTail <= unlockEntry || static_cast<size_t>(unlockTail - unlockEntry) >= 0x200u) {
        if (why) *why = "OT keyed unlock tail outside unlock function";
        return false;
    }

    uint8_t* const lockMutexCall = lockEntry + kLockMutexCallOff;
    uint8_t* const unlockEntryLockCall = unlockEntry + kUnlockEntryLockCallOff;
    uint8_t* const lockSleepUnlockCall = sleepBlock + kLockSleepUnlockCallOff;
    uint8_t* const sleepCall = sleepBlock + kLockSleepCallOff;
    uint8_t* const unlockTailJmp = unlockTail + kUnlockTailJmpOff;

    uint8_t* const lockMutexFn = pat::FollowCall(lockMutexCall);
    uint8_t* const unlockMutexFn = pat::FollowCall(lockSleepUnlockCall);
    uint8_t* const sleepWrapperFn = pat::FollowCall(sleepCall);

    if (!lockMutexFn || lockMutexFn != pat::FollowCall(unlockEntryLockCall)) {
        if (why) *why = "LockMutex callee mismatch between Lock and Unlock";
        return false;
    }
    if (!unlockMutexFn || unlockMutexFn != pat::FollowRelJmp(unlockTailJmp)) {
        if (why) *why = "UnlockMutex callee mismatch between Lock retry and Unlock tail";
        return false;
    }
    if (!sleepWrapperFn || sleepWrapperFn + 11 > game.text.end ||
        std::memcmp(sleepWrapperFn, kSleepWrapperPrefix, sizeof kSleepWrapperPrefix) != 0) {
        if (why) *why = "SleepWrapper body mismatch";
        return false;
    }
    void** const sleepSlot = FindImportSlot(game.base, "KERNEL32.dll", "Sleep");
    if (!sleepSlot || reinterpret_cast<void**>(RipTarget(sleepWrapperFn + 4, 3, 7)) != sleepSlot) {
        if (why) *why = "SleepWrapper does not jump to KERNEL32!Sleep IAT";
        return false;
    }

    out->lockEntry = lockEntry;
    out->lockMutexCall = lockMutexCall;
    out->sleepCall = sleepCall;
    out->unlockEntry = unlockEntry;
    out->unlockTailJmp = unlockTailJmp;
    out->lockMutexFn = lockMutexFn;
    out->unlockMutexFn = unlockMutexFn;
    out->sleepWrapperFn = sleepWrapperFn;
    return true;
}

}  // namespace

bool InstallCellLockWaitFast(bool beforeGameCode, bool enabled)
{
    g_enabled.store(enabled, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire)) return true;
    if (!enabled) return false;
    if (!beforeGameCode) {
        Log("[celllock] CellLockWaitFast not installed: loaded late, after game threads started");
        return false;
    }
    if (!PinSelfForCellLockWaitFast()) {
        Log("[celllock] CellLockWaitFast not installed: failed to pin module");
        return false;
    }

    const GameModule& game = Game();
    DiscoveredSites sites{};
    const char* why = nullptr;
    if (!DiscoverSites(game, &sites, &why)) {
        Log("[celllock] CellLockWaitFast unavailable (%s)", why ? why : "unknown");
        return false;
    }

    constexpr size_t kPageSize = 64;
    uint8_t* const page = AllocNearGame(kPageSize);
    if (!page) {
        Log("[celllock] CellLockWaitFast not installed: AllocNearGame failed");
        return false;
    }
    std::memset(page, 0xCC, kPageSize);

    uint8_t* const relayLock = page + 0x00;
    uint8_t* const relaySleep = page + 0x10;
    uint8_t* const relayUnlock = page + 0x20;

    x64::Emitter em0(relayLock, 16);
    em0.jmpAbs(reinterpret_cast<const void*>(&HookLockMutex));
    x64::Emitter em1(relaySleep, 16);
    em1.jmpAbs(reinterpret_cast<const void*>(&HookSleepWait));
    x64::Emitter em2(relayUnlock, 16);
    em2.jmpAbs(reinterpret_cast<const void*>(&HookUnlockMutex));

    if (!em0.ok() || !em1.ok() || !em2.ok() ||
        !util::FitsRel32(sites.lockMutexCall + 5, relayLock) ||
        !util::FitsRel32(sites.sleepCall + 5, relaySleep) ||
        !util::FitsRel32(sites.unlockTailJmp + 5, relayUnlock)) {
        FreeOwnCode(page);
        Log("[celllock] CellLockWaitFast not installed: relays out of rel32 range");
        return false;
    }

    if (!rollback::SealExecMemoryOrFree(page, kPageSize, "celllock")) {
        Log("[celllock] CellLockWaitFast not installed: SealExecMemoryOrFree failed");
        return false;
    }

    uint8_t patchLock[5] = {0xE8};
    uint8_t patchSleep[5] = {0xE8};
    uint8_t patchUnlock[5] = {0xE9};
    util::WriteUnaligned<int32_t>(
        patchLock + 1, static_cast<int32_t>(reinterpret_cast<intptr_t>(relayLock) - reinterpret_cast<intptr_t>(sites.lockMutexCall + 5)));
    util::WriteUnaligned<int32_t>(
        patchSleep + 1, static_cast<int32_t>(reinterpret_cast<intptr_t>(relaySleep) - reinterpret_cast<intptr_t>(sites.sleepCall + 5)));
    util::WriteUnaligned<int32_t>(
        patchUnlock + 1, static_cast<int32_t>(reinterpret_cast<intptr_t>(relayUnlock) - reinterpret_cast<intptr_t>(sites.unlockTailJmp + 5)));

    g_origLockMutex.store(reinterpret_cast<LockMutexFn>(sites.lockMutexFn), std::memory_order_release);
    g_origUnlockMutex.store(reinterpret_cast<UnlockMutexFn>(sites.unlockMutexFn), std::memory_order_release);
    g_origSleepWrapper.store(reinterpret_cast<SleepWrapperFn>(sites.sleepWrapperFn), std::memory_order_release);

    const rollback::PatchSite patchSites[3] = {
        rollback::PatchSite::MakeCode(sites.lockMutexCall, patchLock, 5),
        rollback::PatchSite::MakeCode(sites.sleepCall, patchSleep, 5),
        rollback::PatchSite::MakeCode(sites.unlockTailJmp, patchUnlock, 5),
    };
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        patchSites, page, {}, /*liveExposed=*/false, "celllock");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_origLockMutex.store(nullptr, std::memory_order_release);
            g_origUnlockMutex.store(nullptr, std::memory_order_release);
            g_origSleepWrapper.store(nullptr, std::memory_order_release);
        }
        Log("[celllock] CellLockWaitFast not installed: patch transaction failed");
        return false;
    }

    g_installed.store(true, std::memory_order_release);
    Log("[celllock] CellLockWaitFast installed (Lock exe+0x%X [call +0x%X, sleep +0x%X], Unlock exe+0x%X [tail +0x%X])",
        static_cast<unsigned>(sites.lockEntry - game.base),
        static_cast<unsigned>(sites.lockMutexCall - game.base),
        static_cast<unsigned>(sites.sleepCall - game.base),
        static_cast<unsigned>(sites.unlockEntry - game.base),
        static_cast<unsigned>(sites.unlockTailJmp - game.base));
    return true;
}

void SetCellLockWaitFast(bool enabled)
{
    const bool prev = g_enabled.exchange(enabled, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire) && prev != enabled) {
        Log("[celllock] CellLockWaitFast %s", enabled ? "on" : "off (stock Sleep retry)");
    }
}

void LogCellLockWaitFastStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    static uint64_t lastWaits = 0, lastSpin = 0, lastKernel = 0, lastWakes = 0, lastTo = 0, lastUs = 0;
    const uint64_t w = g_waits.load(std::memory_order_relaxed);
    const uint64_t sp = g_spinHits.load(std::memory_order_relaxed);
    const uint64_t kw = g_kernelWaits.load(std::memory_order_relaxed);
    const uint64_t wk = g_wakes.load(std::memory_order_relaxed);
    const uint64_t to = g_timeouts.load(std::memory_order_relaxed);
    const uint64_t us = g_totalWaitUs.load(std::memory_order_relaxed);
    if (w == lastWaits) return;
    const uint64_t dw = w - lastWaits;
    const uint64_t dus = us - lastUs;
    Log("[celllock] since last report: %llu waits (spin %llu, kernel %llu, wakes %llu, timeouts %llu, avg %.1f us, max %.2f ms)",
        static_cast<unsigned long long>(dw),
        static_cast<unsigned long long>(sp - lastSpin),
        static_cast<unsigned long long>(kw - lastKernel),
        static_cast<unsigned long long>(wk - lastWakes),
        static_cast<unsigned long long>(to - lastTo),
        dw ? static_cast<double>(dus) / static_cast<double>(dw) : 0.0,
        static_cast<double>(g_maxWaitUs.load(std::memory_order_relaxed)) / 1000.0);
    lastWaits = w;
    lastSpin = sp;
    lastKernel = kw;
    lastWakes = wk;
    lastTo = to;
    lastUs = us;
}

#ifdef OPF_SELFTEST
bool CellLockWaitFastTestDiscover(const GameModule& game, uint32_t outRvas[5], const char** why)
{
    DiscoveredSites s{};
    if (!DiscoverSites(game, &s, why)) return false;
    if (outRvas) {
        outRvas[0] = static_cast<uint32_t>(s.lockEntry - game.base);
        outRvas[1] = static_cast<uint32_t>(s.lockMutexCall - game.base);
        outRvas[2] = static_cast<uint32_t>(s.sleepCall - game.base);
        outRvas[3] = static_cast<uint32_t>(s.unlockEntry - game.base);
        outRvas[4] = static_cast<uint32_t>(s.unlockTailJmp - game.base);
    }
    return true;
}

void CellLockWaitFastTestSetup(void* fakeLock, void* fakeUnlock, void* fakeSleep, bool enabled)
{
    g_origLockMutex.store(reinterpret_cast<LockMutexFn>(fakeLock), std::memory_order_release);
    g_origUnlockMutex.store(reinterpret_cast<UnlockMutexFn>(fakeUnlock), std::memory_order_release);
    g_origSleepWrapper.store(reinterpret_cast<SleepWrapperFn>(fakeSleep), std::memory_order_release);
    g_enabled.store(enabled, std::memory_order_relaxed);
    g_epoch.store(0, std::memory_order_seq_cst);
    g_waiters.store(0, std::memory_order_seq_cst);
    g_waits.store(0, std::memory_order_relaxed);
    g_spinHits.store(0, std::memory_order_relaxed);
    g_kernelWaits.store(0, std::memory_order_relaxed);
    g_wakes.store(0, std::memory_order_relaxed);
    g_timeouts.store(0, std::memory_order_relaxed);
    g_totalWaitUs.store(0, std::memory_order_relaxed);
    g_maxWaitUs.store(0, std::memory_order_relaxed);
    t_seenEpoch = 0;
}

void CellLockWaitFastTestLockMutex(void* mutex, const char* tag)
{
    HookLockMutex(mutex, tag);
}

void CellLockWaitFastTestSleepWait(uint32_t sleepMs, uint8_t immediate)
{
    HookSleepWait(sleepMs, immediate);
}

uintptr_t CellLockWaitFastTestUnlockMutex(void* mutex)
{
    return HookUnlockMutex(mutex);
}

void CellLockWaitFastTestGetStats(CellLockWaitFastStats* out)
{
    if (!out) return;
    out->waits = g_waits.load(std::memory_order_relaxed);
    out->spinHits = g_spinHits.load(std::memory_order_relaxed);
    out->kernelWaits = g_kernelWaits.load(std::memory_order_relaxed);
    out->wakes = g_wakes.load(std::memory_order_relaxed);
    out->timeouts = g_timeouts.load(std::memory_order_relaxed);
    out->totalWaitUs = g_totalWaitUs.load(std::memory_order_relaxed);
    out->maxWaitUs = g_maxWaitUs.load(std::memory_order_relaxed);
}
#endif

}  // namespace opf
