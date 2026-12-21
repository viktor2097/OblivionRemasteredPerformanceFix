// PairingSyncFast:
// Part A — User-space atomic counting semaphore (FastUserSemaphore via WaitOnAddress/WakeByAddressSingle) for Altar's
//          4 intra-process pairing semaphores (ReplicationSem_, ReverseReplicationSem_, GameSyncSem_, BufferOverlapSem_).
// Part B — Removes dead FThreadManager::GetThreadName + FString alloc/copy/free blocks in GetChannel, AllocateCommand,
//          and SetChannel via surgical in-frame short jumps.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cwchar>

namespace opf {
namespace {

using WaitOnAddressFn = BOOL(WINAPI*)(volatile void*, void*, SIZE_T, DWORD);
using WakeByAddressSingleFn = void(WINAPI*)(void*);
using NewSemFn = void* (*)(const wchar_t* name, bool bCreate, uint32_t maxLocks);

WaitOnAddressFn g_waitOnAddr = nullptr;
WakeByAddressSingleFn g_wakeSingle = nullptr;
NewSemFn g_origNewSem = nullptr;

struct FastUserSemaphore {
    void* const* vtable;         // +0x00
    wchar_t name[128];           // +0x08..+0x107
    HANDLE handle;               // +0x108
    uint32_t maxLocks;           // +0x110
    uint32_t pad114;             // +0x114
    std::atomic<uint64_t> state; // +0x118: low 32 = count, high 32 = waiters
};
static_assert(offsetof(FastUserSemaphore, vtable) == 0x00 &&
              offsetof(FastUserSemaphore, name) == 0x08 &&
              offsetof(FastUserSemaphore, handle) == 0x108,
              "FastUserSemaphore layout must match UE FWindowsSemaphore prefix");

std::atomic<uint64_t> g_semsCreated{0};
std::atomic<uint64_t> g_fastLocks{0}, g_slowLocks{0}, g_fastUnlocks{0}, g_slowUnlocks{0};

void FastSemLock(FastUserSemaphore* self)
{
    uint64_t s = self->state.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t c = static_cast<uint32_t>(s);
        if (c > 0) {
            const uint64_t next = (s & 0xFFFFFFFF00000000ULL) | (c - 1);
            if (self->state.compare_exchange_weak(s, next, std::memory_order_acquire, std::memory_order_relaxed)) {
                g_fastLocks.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            continue;
        }
        const uint32_t w = static_cast<uint32_t>(s >> 32);
        const uint64_t waiting = static_cast<uint64_t>(w + 1) << 32;
        if (self->state.compare_exchange_weak(s, waiting, std::memory_order_relaxed, std::memory_order_relaxed)) {
            s = waiting;
            break;
        }
    }

    g_slowLocks.fetch_add(1, std::memory_order_relaxed);
    uint64_t cur = s;
    for (;;) {
        const uint32_t c = static_cast<uint32_t>(cur);
        const uint32_t w = static_cast<uint32_t>(cur >> 32);
        if (c > 0) {
            const uint64_t next = (static_cast<uint64_t>(w - 1) << 32) | (c - 1);
            if (self->state.compare_exchange_weak(cur, next, std::memory_order_acquire, std::memory_order_relaxed)) {
                if ((w - 1) > 0 && (c - 1) > 0) g_wakeSingle(&self->state);
                return;
            }
            continue;
        }
        g_waitOnAddr(&self->state, &cur, sizeof cur, INFINITE);
        cur = self->state.load(std::memory_order_acquire);
    }
}

bool FastSemTryLock(FastUserSemaphore* self, uint64_t nanosecondsToWait)
{
    const uint64_t ms64 = nanosecondsToWait / 1000000ULL;
    const bool infiniteWait = ms64 >= static_cast<uint64_t>(INFINITE);
    const DWORD ms = infiniteWait ? INFINITE : static_cast<DWORD>(ms64);

    uint64_t s = self->state.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t c = static_cast<uint32_t>(s);
        if (c > 0) {
            const uint64_t next = (s & 0xFFFFFFFF00000000ULL) | (c - 1);
            if (self->state.compare_exchange_weak(s, next, std::memory_order_acquire, std::memory_order_relaxed)) {
                g_fastLocks.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            continue;
        }
        if (ms == 0) return false;
        const uint32_t w = static_cast<uint32_t>(s >> 32);
        const uint64_t waiting = static_cast<uint64_t>(w + 1) << 32;
        if (self->state.compare_exchange_weak(s, waiting, std::memory_order_relaxed, std::memory_order_relaxed)) {
            s = waiting;
            break;
        }
    }

    g_slowLocks.fetch_add(1, std::memory_order_relaxed);
    const uint64_t deadline = infiniteWait ? 0ULL : (GetTickCount64() + ms);
    uint64_t cur = s;
    for (;;) {
        const uint32_t c = static_cast<uint32_t>(cur);
        const uint32_t w = static_cast<uint32_t>(cur >> 32);
        if (c > 0) {
            const uint64_t next = (static_cast<uint64_t>(w - 1) << 32) | (c - 1);
            if (self->state.compare_exchange_weak(cur, next, std::memory_order_acquire, std::memory_order_relaxed)) {
                if ((w - 1) > 0 && (c - 1) > 0) g_wakeSingle(&self->state);
                return true;
            }
            continue;
        }
        DWORD rem = INFINITE;
        if (!infiniteWait) {
            const uint64_t now = GetTickCount64();
            if (now >= deadline) {
                const uint64_t next = static_cast<uint64_t>(w - 1) << 32;
                if (self->state.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed))
                    return false;
                continue;
            }
            rem = static_cast<DWORD>(deadline - now);
        }
        g_waitOnAddr(&self->state, &cur, sizeof cur, rem);
        cur = self->state.load(std::memory_order_acquire);
    }
}

void FastSemUnlock(FastUserSemaphore* self)
{
    uint64_t s = self->state.load(std::memory_order_relaxed);
    for (;;) {
        const uint32_t c = static_cast<uint32_t>(s);
        const uint32_t w = static_cast<uint32_t>(s >> 32);
        if (c >= self->maxLocks) return;
        const uint64_t next = (static_cast<uint64_t>(w) << 32) | (c + 1);
        if (self->state.compare_exchange_weak(s, next, std::memory_order_release, std::memory_order_relaxed)) {
            if (w > 0) {
                g_slowUnlocks.fetch_add(1, std::memory_order_relaxed);
                g_wakeSingle(&self->state);
            } else {
                g_fastUnlocks.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
    }
}

void* FastSemDtor(FastUserSemaphore* self, uint32_t flags)
{
    if (flags & 1u) delete self;
    return self;
}

void* const kFastSemVtable[4] = {
    reinterpret_cast<void*>(&FastSemLock),
    reinterpret_cast<void*>(&FastSemTryLock),
    reinterpret_cast<void*>(&FastSemUnlock),
    reinterpret_cast<void*>(&FastSemDtor),
};

bool IsAltarPairingSemName(const wchar_t* name)
{
    if (!name) return false;
    return wcsncmp(name, L"ReplicationSem_", 15) == 0 ||
           wcsncmp(name, L"ReverseReplicationSem_", 22) == 0 ||
           wcsncmp(name, L"GameSyncSem_", 12) == 0 ||
           wcsncmp(name, L"BufferOverlapSem_", 17) == 0;
}

FastUserSemaphore* CreateFastUserSem(const wchar_t* name, uint32_t maxLocks)
{
    auto* sem = new FastUserSemaphore{};
    sem->vtable = kFastSemVtable;
    if (name) wcsncpy_s(sem->name, name, _TRUNCATE);
    sem->handle = nullptr;
    sem->maxLocks = maxLocks;
    sem->pad114 = 0;
    sem->state.store(static_cast<uint64_t>(maxLocks), std::memory_order_relaxed);
    g_semsCreated.fetch_add(1, std::memory_order_relaxed);
    return sem;
}

void* NewInterprocessSynchObjectHook(const wchar_t* name, bool bCreate, uint32_t maxLocks)
{
    if (bCreate && maxLocks > 0 && maxLocks <= 0x7FFFFFFFu && IsAltarPairingSemName(name))
        return CreateFastUserSem(name, maxLocks);
    return g_origNewSem(name, bCreate, maxLocks);
}

constexpr char kNewSemPat[] =
    "48 89 74 24 10 57 48 83 EC 20 48 8B F1 84 D2 74 5C 4C 8B C9 41 8B D0 33 C9 "
    "FF 15 ?? ?? ?? ?? 48 8B F8 48 85 C0 74 5E B9 10 01 00 00";
constexpr size_t kNewSemCreateCall = 0x19;
constexpr size_t kNewSemVtLea = 0x49;

constexpr char kGetChanPat[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 30 48 8B D9 FF 15 ?? ?? ?? ?? 8B F0 E8 ?? ?? ?? ?? "
    "8B CE E8 ?? ?? ?? ?? 33 C9 48 89 4C 24 20 48 63 78 08 48 8B 28 89 7C 24 28 85 FF 75 06 89 4C 24 2C EB 27 "
    "45 33 C0 48 8D 4C 24 20 8B D7 E8 ?? ?? ?? ?? 48 8B 4C 24 20 4C 8B C7 4D 03 C0 48 8B D5 E8 ?? ?? ?? ?? "
    "48 8B 4C 24 20 39 B3 A8 00 00 00 75 06 48 8B 5B 68 EB 04 48 8B 5B 60 48 85 C9 74 05 E8 ?? ?? ?? ??";
constexpr size_t kGetChanPatchOff = 0x1F, kGetChanJumpDst = 0x6E;

constexpr char kAllocCmdPat[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 30 48 8B F2 48 8D A9 80 00 00 00 FF 15 ?? ?? ?? ?? "
    "8B D8 E8 ?? ?? ?? ?? 8B CB E8 ?? ?? ?? ?? 48 C7 44 24 20 00 00 00 00 "
    "48 63 58 08 48 8B 38 89 5C 24 28 85 DB 75 06 89 5C 24 2C EB 22 "
    "45 33 C0 48 8D 4C 24 20 8B D3 E8 ?? ?? ?? ?? 48 8B 4C 24 20 4C 8B C3 4D 03 C0 48 8B D7 E8 ?? ?? ?? ?? "
    "48 8B CD E8 ?? ?? ?? ??";
constexpr size_t kAllocCmdPatchOff = 0x1E, kAllocCmdJumpDst = 0x72, kAllocCmdGetChanCall = 0x75;

constexpr char kSetChanPat[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 48 89 7C 24 20 41 56 48 83 EC 30 48 8B FA 48 8B D9 FF 15 ?? ?? ?? ?? "
    "8B E8 E8 ?? ?? ?? ?? 8B CD E8 ?? ?? ?? ?? 33 C9 48 89 4C 24 20 "
    "48 63 70 08 4C 8B 30 89 74 24 28 85 F6 75 06 89 4C 24 2C EB 27 "
    "45 33 C0 48 8D 4C 24 20 8B D6 E8 ?? ?? ?? ?? 48 8B 4C 24 20 4C 8B C6 4D 03 C0 49 8B D6 E8 ?? ?? ?? ?? "
    "48 8B 4C 24 20 3B AB A8 00 00 00 75 06 48 89 7B 68 EB 04 48 89 7B 60 48 85 C9 74 05 E8 ?? ?? ?? ??";
constexpr size_t kSetChanPatchOff = 0x28, kSetChanJumpDst = 0x77;

bool ResolveWaitOnAddress()
{
    if (g_waitOnAddr && g_wakeSingle) return true;
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    if (!kb) kb = GetModuleHandleW(L"API-MS-Win-Core-Synch-l1-2-0.dll");
    if (!kb) return false;
    auto w = reinterpret_cast<WaitOnAddressFn>(GetProcAddress(kb, "WaitOnAddress"));
    auto s = reinterpret_cast<WakeByAddressSingleFn>(GetProcAddress(kb, "WakeByAddressSingle"));
    if (!w || !s) return false;
    g_waitOnAddr = w;
    g_wakeSingle = s;
    return true;
}

uint8_t* g_newSemSite = nullptr;
uint8_t* g_newSemStub = nullptr;
uint8_t* g_getChanSite = nullptr;
uint8_t* g_allocCmdSite = nullptr;
uint8_t* g_setChanSite = nullptr;
bool g_installed = false;

}  // namespace

bool InstallPairingSyncFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[pairsync] only at start-up: PairingSyncFast not installed");
        return false;
    }
    const GameModule& game = Game();
    bool anyOk = false;

    // ---- Part A: FastUserSemaphore detour on NewInterprocessSynchObject ----
    if (ResolveWaitOnAddress()) {
        uint8_t* const fn = pat::FindUnique(game.text, kNewSemPat);
        void** const createSemSlot = FindImportSlot(game.base, "KERNEL32.dll", "CreateSemaphoreW");
        if (fn && createSemSlot &&
            RipTarget(fn + kNewSemCreateCall, 2, 6) == reinterpret_cast<uint8_t*>(createSemSlot) &&
            fn[kNewSemVtLea] == 0x48 && fn[kNewSemVtLea + 1] == 0x8D && fn[kNewSemVtLea + 2] == 0x05) {
            uint8_t* const stub = AllocNearGame(128);
            if (stub) {
                memset(stub, 0xCC, 128);
                x64::Emitter emRelay(stub, 16);
                emRelay.jmpAbs(reinterpret_cast<void*>(&NewInterprocessSynchObjectHook));
                // +0x10 (15B): original 10-byte prologue + jmpRel32 fn+0x0A
                x64::Emitter emTramp(stub + 0x10, 32);
                emTramp.bytes(fn, 10).jmpRel32(fn + 10);
                rollback::PatchSite site{};
                if (emRelay.ok() && emTramp.ok() && npc::MakeRel5Patch(fn, 0xE9, stub, &site, 10)) {
                    // Exact x64 UNWIND_INFO for displaced prologue trampoline (+0x10..+0x1F)
                    static constexpr uint8_t kUnwind[12] = {
                        0x01, 0x0A, 0x04, 0x00,
                        0x0A, 0x32,
                        0x06, 0x70,
                        0x05, 0x64, 0x07, 0x00,
                    };
                    memcpy(stub + 0x30, kUnwind, sizeof kUnwind);
                    auto* const rf = reinterpret_cast<RUNTIME_FUNCTION*>(stub + 0x40);
                    *rf = {0x10u, 0x1Fu, 0x30u};
                    if (rollback::SealExecMemoryOrFree(stub, 128, "pairsync") &&
                        rollback::RegisterUnwindOrFree(stub, rf, 1, "pairsync")) {
                        g_origNewSem = reinterpret_cast<NewSemFn>(stub + 0x10);
                        const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
                            std::span<const rollback::PatchSite>(&site, 1), stub, {rf, true},
                            /*liveExposed=*/!beforeGameCode, "pairsync");
                        if (outcome.applied) {
                            g_newSemSite = fn;
                            g_newSemStub = stub;
                            anyOk = true;
                        } else if (outcome.canClearOriginals) {
                            g_origNewSem = nullptr;
                        }
                    }
                } else {
                    FreeOwnCode(stub);
                }
            }
        } else {
            Log("[pairsync] NewInterprocessSynchObject pattern/import mismatch: Part A skipped");
        }
    } else {
        Log("[pairsync] WaitOnAddress/WakeByAddressSingle unavailable: Part A skipped");
    }

    // ---- Part B: Remove dead GetThreadName + FString alloc/memcpy/free in Altar channel helpers ----
    void** const getTidSlot = FindImportSlot(game.base, "KERNEL32.dll", "GetCurrentThreadId");
    const auto getChanHits = FindAll(game.text, ParsePattern(kGetChanPat));
    const auto allocCmdHits = FindAll(game.text, ParsePattern(kAllocCmdPat));
    const auto setChanHits = FindAll(game.text, ParsePattern(kSetChanPat));

    if (getTidSlot && getChanHits.size() == 1 && allocCmdHits.size() == 1 && setChanHits.size() == 1) {
        uint8_t* const gc = getChanHits[0];
        uint8_t* const ac = allocCmdHits[0];
        uint8_t* const sc = setChanHits[0];
        const bool tidOk = RipTarget(gc + 0x17, 2, 6) == reinterpret_cast<uint8_t*>(getTidSlot) &&
                           RipTarget(ac + 0x1E, 2, 6) == reinterpret_cast<uint8_t*>(getTidSlot) &&
                           RipTarget(sc + 0x20, 2, 6) == reinterpret_cast<uint8_t*>(getTidSlot);
        const uint8_t* const tmGet = pat::FollowCall(gc + 0x1F);
        const bool callOk = tmGet && pat::FollowCall(ac + kAllocCmdGetChanCall) == gc &&
                            pat::FollowCall(ac + 0x26) == tmGet && pat::FollowCall(sc + 0x28) == tmGet;
        if (tidOk && callOk) {
            static_assert(kGetChanJumpDst - (kGetChanPatchOff + 4) == 0x4B);
            static_assert(kAllocCmdJumpDst - (kAllocCmdPatchOff + 11) == 0x49);
            static_assert(kSetChanJumpDst - (kSetChanPatchOff + 4) == 0x4B);
            static constexpr uint8_t kGcPatch[4] = {0x31, 0xC9, 0xEB, 0x4B};
            static constexpr uint8_t kAcPatch[11] = {0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x49};
            static constexpr uint8_t kScPatch[4] = {0x31, 0xC9, 0xEB, 0x4B};
            const rollback::PatchSite partBSites[3] = {
                rollback::PatchSite::MakeCode(gc + kGetChanPatchOff, kGcPatch, sizeof kGcPatch),
                rollback::PatchSite::MakeCode(ac + kAllocCmdPatchOff, kAcPatch, sizeof kAcPatch),
                rollback::PatchSite::MakeCode(sc + kSetChanPatchOff, kScPatch, sizeof kScPatch),
            };
            if (rollback::ApplyPatchTransaction(partBSites, nullptr, {}, !beforeGameCode, "pairsync").applied) {
                g_getChanSite = gc;
                g_allocCmdSite = ac;
                g_setChanSite = sc;
                anyOk = true;
            }
        } else {
            Log("[pairsync] channel helper cross-check failed: Part B skipped");
        }
    } else {
        Log("[pairsync] channel helper patterns not uniquely found (%zu/%zu/%zu): Part B skipped",
            getChanHits.size(), allocCmdHits.size(), setChanHits.size());
    }

    g_installed = anyOk;
    if (anyOk) {
        Log("[pairsync] PairingSyncFast installed: FastUserSem=%s (exe+0x%X), DeadThreadNameTrim=(gc exe+0x%X, ac exe+0x%X, sc exe+0x%X)",
            g_newSemSite ? "on" : "off",
            static_cast<unsigned>(npc::RvaOf(game, g_newSemSite)),
            static_cast<unsigned>(npc::RvaOf(game, g_getChanSite)),
            static_cast<unsigned>(npc::RvaOf(game, g_allocCmdSite)),
            static_cast<unsigned>(npc::RvaOf(game, g_setChanSite)));
    }
    return anyOk;
}

void LogPairingSyncFastStats()
{
    static uint64_t lastFL = 0, lastSL = 0, lastFU = 0, lastSU = 0;
    const uint64_t fl = g_fastLocks.load(std::memory_order_relaxed);
    const uint64_t sl = g_slowLocks.load(std::memory_order_relaxed);
    const uint64_t fu = g_fastUnlocks.load(std::memory_order_relaxed);
    const uint64_t su = g_slowUnlocks.load(std::memory_order_relaxed);
    if (fl == lastFL && sl == lastSL && fu == lastFU && su == lastSU) return;
    Log("[pairsync] since last report: sems %llu, fast Lock %llu / kernel wait %llu, fast Unlock %llu / kernel wake %llu",
        static_cast<unsigned long long>(g_semsCreated.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(fl - lastFL), static_cast<unsigned long long>(sl - lastSL),
        static_cast<unsigned long long>(fu - lastFU), static_cast<unsigned long long>(su - lastSU));
    lastFL = fl; lastSL = sl; lastFU = fu; lastSU = su;
}

#ifdef OPF_SELFTEST
void* PairingSyncFastTestCreate(const wchar_t* name, uint32_t maxLocks)
{
    if (!ResolveWaitOnAddress()) return nullptr;
    if (!IsAltarPairingSemName(name) || maxLocks == 0 || maxLocks > 0x7FFFFFFFu) return nullptr;
    return CreateFastUserSem(name, maxLocks);
}

bool PairingSyncFastTestInfo(uint8_t** sitesOut)
{
    if (!g_installed) return false;
    if (sitesOut) {
        sitesOut[0] = g_newSemSite;
        sitesOut[1] = g_getChanSite;
        sitesOut[2] = g_allocCmdSite;
        sitesOut[3] = g_setChanSite;
    }
    return true;
}
#endif

}  // namespace opf
