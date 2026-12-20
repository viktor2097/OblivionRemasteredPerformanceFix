// PairingSyncFast:
// Eliminates two unnecessary OS/heap bottlenecks in Altar's GameThread <-> OblivionThread pairing channels:
//
// Part A — User-space atomic counting semaphore (FastUserSemaphore) for Altar's 4 intra-process pairing semaphores:
//   Altar creates 4 PID-suffixed intra-process semaphores via FWindowsPlatformProcess::NewInterprocessSynchObject
//   (exe+0xF5D7C0 — its ONLY 4 callers in the entire build 19115871 executable):
//     - ReplicationSem_<pid>        (exe+0x458E5BE, maxLocks = 35000, OT -> GT)
//     - ReverseReplicationSem_<pid> (exe+0x458EA1E, maxLocks = 35000, GT -> OT)
//     - GameSyncSem_<pid>           (exe+0x459068C, maxLocks = 10,    GT <-> OT sync)
//     - BufferOverlapSem_<pid>      (exe+0x458E3E8, dynamic buffer overlap)
//   Every individual Pairing and Reverse-Pairing command (Transform, Teleport, Move_Mode, etc. from component ticks
//   at exe+0x48CCE36 / exe+0x48D584E) called Win32 ReleaseSemaphore (exe+0xF5F3D0 -> ntdll!NtReleaseSemaphore at
//   ntdll+0x166534) on commit and Win32 WaitForSingleObject (exe+0xF5D550 -> exe+0x4590F98) on consume, crossing into
//   the Windows kernel twice per command even when the queue is non-empty and no waiter is sleeping.
//   Fix: detour NewInterprocessSynchObject for those 4 PID-suffixed Altar semaphore names (bCreate == true) to return
//   a FastUserSemaphore implementing the exact 4-slot FSemaphore vtable (Lock, TryLock, Unlock, scalar deleting dtor)
//   over a 64-bit packed atomic (count | waiters<<32) + Windows WaitOnAddress / WakeByAddressSingle. Uncontended
//   Lock and Unlock take a single user-space atomic CAS (~5 ns, zero syscalls); kernel waits/wakes occur only when
//   count == 0 or waiters > 0. All other callers fall through unchanged to stock NewInterprocessSynchObject.
//
// Part B — Dead FThreadManager::GetThreadName + FString heap alloc/memcpy/free removal:
//   Altar's GetChannel (exe+0x4592810, called 4x per command), AllocateCommand (exe+0x458F1C0, 1x per command), and
//   SetChannel (exe+0x4597340) each call FThreadManager::Get() -> GetThreadName(tid), heap-allocate an FString copy,
//   memcpy the thread name, never read it, and immediately FMemory::Free it (5 global lock + heap alloc/free trips per
//   command). Surgical in-frame short jumps skip the dead block while preserving exact register state and SEH unwind.
#include "common.h"
#include "rollback_safe.h"

#include <algorithm>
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

// Exact FSemaphore ABI layout (matches UE 5.3 FWindowsPlatformProcess::FWindowsSemaphore in build 19115871):
//   +0x00: vtable { Lock, TryLock, Unlock, ~FSemaphore(deleting) }
//   +0x08: wchar_t Name[128]
//   +0x108: HANDLE Semaphore (kept nullptr; FastUserSemaphore uses WaitOnAddress without a kernel handle)
struct FastUserSemaphore {
    void* const* vtable;        // +0x00
    wchar_t name[128];          // +0x08..+0x107
    HANDLE handle;              // +0x108
    uint32_t maxLocks;          // +0x110
    uint32_t pad114;            // +0x114
    std::atomic<uint64_t> state; // +0x118: low 32 bits = available count, high 32 bits = sleeping waiters
};
static_assert(offsetof(FastUserSemaphore, vtable) == 0x00 &&
              offsetof(FastUserSemaphore, name) == 0x08 &&
              offsetof(FastUserSemaphore, handle) == 0x108,
              "FastUserSemaphore layout must match UE FWindowsSemaphore prefix");

std::atomic<uint64_t> g_semsCreated{0};
std::atomic<uint64_t> g_fastLocks{0};
std::atomic<uint64_t> g_slowLocks{0};
std::atomic<uint64_t> g_fastUnlocks{0};
std::atomic<uint64_t> g_slowUnlocks{0};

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
    // Match stock exe+0xF5F38D..0xF5F39E: ms = nanosecondsToWait / 1,000,000; values >= INFINITE wait infinitely.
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
                if (self->state.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    return false;
                }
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
        if (c >= self->maxLocks) return;  // match Win32 ReleaseSemaphore max-count cap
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
    if (name) {
        wcsncpy_s(sem->name, name, _TRUNCATE);
    }
    sem->handle = nullptr;
    sem->maxLocks = maxLocks;
    sem->pad114 = 0;
    // Match CreateSemaphoreW(nullptr, maxLocks, maxLocks, name): initial count == maxLocks.
    sem->state.store(static_cast<uint64_t>(maxLocks), std::memory_order_relaxed);
    g_semsCreated.fetch_add(1, std::memory_order_relaxed);
    return sem;
}

void* NewInterprocessSynchObjectHook(const wchar_t* name, bool bCreate, uint32_t maxLocks)
{
    if (bCreate && maxLocks > 0 && maxLocks <= 0x7FFFFFFFu && IsAltarPairingSemName(name)) {
        return CreateFastUserSem(name, maxLocks);
    }
    return g_origNewSem(name, bCreate, maxLocks);
}

// ---- Discovery patterns (build 19115871 verified) ----

// FWindowsPlatformProcess::NewInterprocessSynchObject (exe+0xF5D7C0)
constexpr char kNewSemPat[] =
    "48 89 74 24 10 "             // +00: mov [rsp+10h], rsi
    "57 "                         // +05: push rdi
    "48 83 EC 20 "                // +06: sub rsp, 20h
    "48 8B F1 "                   // +0A: mov rsi, rcx
    "84 D2 74 5C "                // +0D: test dl, dl; je +5Ch
    "4C 8B C9 41 8B D0 33 C9 "    // +11: mov r9, rcx; mov edx, r8d; xor ecx, ecx
    "FF 15 ?? ?? ?? ?? "          // +19: call [CreateSemaphoreW]
    "48 8B F8 48 85 C0 74 5E "    // +1F: mov rdi, rax; test rax, rax; je +5Eh
    "B9 10 01 00 00";             // +27: mov ecx, 110h
constexpr size_t kNewSemCreateCall = 0x19;
constexpr size_t kNewSemVtLea = 0x49;  // 0xF5D809: lea rax, [FWindowsSemaphore::vtable]

// Altar GetChannel (exe+0x4592810): dead FThreadManager::GetThreadName + FString alloc/copy/free
constexpr char kGetChanPat[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 30 " // +00: prologue (20B)
    "48 8B D9 "                                                    // +14: mov rbx, rcx
    "FF 15 ?? ?? ?? ?? "                                           // +17: call [GetCurrentThreadId]
    "8B F0 "                                                       // +1D: mov esi, eax
    "E8 ?? ?? ?? ?? "                                              // +1F: call FThreadManager::Get   <-- patch (+1F, 4B)
    "8B CE "                                                       // +24: mov ecx, esi
    "E8 ?? ?? ?? ?? "                                              // +26: call GetThreadName
    "33 C9 48 89 4C 24 20 "                                        // +2B: xor ecx, ecx; mov [rsp+20h], rcx
    "48 63 78 08 48 8B 28 89 7C 24 28 85 FF 75 06 89 4C 24 2C EB 27 "
    "45 33 C0 48 8D 4C 24 20 8B D7 E8 ?? ?? ?? ?? "
    "48 8B 4C 24 20 4C 8B C7 4D 03 C0 48 8B D5 E8 ?? ?? ?? ?? "
    "48 8B 4C 24 20 "                                              // +69: mov rcx, [rsp+20h]
    "39 B3 A8 00 00 00 75 06 48 8B 5B 68 EB 04 48 8B 5B 60 "       // +6E: cmp [rbx+0A8h], esi; ...
    "48 85 C9 74 05 E8 ?? ?? ?? ??";                               // +80: test rcx, rcx; je; call Free
constexpr size_t kGetChanPatchOff = 0x1F;
constexpr size_t kGetChanJumpDst = 0x6E;

// Altar AllocateCommand (exe+0x458F1C0): dead FThreadManager::GetThreadName + FString alloc/copy/free
constexpr char kAllocCmdPat[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 30 " // +00: prologue (20B)
    "48 8B F2 "                                                    // +14: mov rsi, rdx
    "48 8D A9 80 00 00 00 "                                        // +17: lea rbp, [rcx+80h]
    "FF 15 ?? ?? ?? ?? "                                           // +1E: call [GetCurrentThreadId]  <-- patch (+1E, 11B)
    "8B D8 "                                                       // +24: mov ebx, eax
    "E8 ?? ?? ?? ?? "                                              // +26: call FThreadManager::Get
    "8B CB "                                                       // +2B: mov ecx, ebx
    "E8 ?? ?? ?? ?? "                                              // +2D: call GetThreadName
    "48 C7 44 24 20 00 00 00 00 "                                  // +32: mov qword [rsp+20h], 0
    "48 63 58 08 48 8B 38 89 5C 24 28 85 DB 75 06 89 5C 24 2C EB 22 "
    "45 33 C0 48 8D 4C 24 20 8B D3 E8 ?? ?? ?? ?? "
    "48 8B 4C 24 20 4C 8B C3 4D 03 C0 48 8B D7 E8 ?? ?? ?? ?? "
    "48 8B CD E8 ?? ?? ?? ??";                                     // +72: mov rcx, rbp; call GetChannel
constexpr size_t kAllocCmdPatchOff = 0x1E;
constexpr size_t kAllocCmdJumpDst = 0x72;
constexpr size_t kAllocCmdGetChanCall = 0x75;

// Altar SetChannel (exe+0x4597340): dead FThreadManager::GetThreadName + FString alloc/copy/free
constexpr char kSetChanPat[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 48 89 7C 24 20 41 56 48 83 EC 30 " // +00: prologue (26B)
    "48 8B FA 48 8B D9 "                                           // +1A: mov rdi, rdx; mov rbx, rcx
    "FF 15 ?? ?? ?? ?? "                                           // +20: call [GetCurrentThreadId]
    "8B E8 "                                                       // +26: mov ebp, eax
    "E8 ?? ?? ?? ?? "                                              // +28: call FThreadManager::Get   <-- patch (+28, 4B)
    "8B CD "                                                       // +2D: mov ecx, ebp
    "E8 ?? ?? ?? ?? "                                              // +2F: call GetThreadName
    "33 C9 48 89 4C 24 20 "
    "48 63 70 08 4C 8B 30 89 74 24 28 85 F6 75 06 89 4C 24 2C EB 27 "
    "45 33 C0 48 8D 4C 24 20 8B D6 E8 ?? ?? ?? ?? "
    "48 8B 4C 24 20 4C 8B C6 4D 03 C0 49 8B D6 E8 ?? ?? ?? ?? "
    "48 8B 4C 24 20 "                                              // +72: mov rcx, [rsp+20h]
    "3B AB A8 00 00 00 75 06 48 89 7B 68 EB 04 48 89 7B 60 "       // +77: cmp ebp, [rbx+0A8h]; ...
    "48 85 C9 74 05 E8 ?? ?? ?? ??";                               // +89: test rcx, rcx; je; call Free
constexpr size_t kSetChanPatchOff = 0x28;
constexpr size_t kSetChanJumpDst = 0x77;

bool ResolveWaitOnAddress()
{
    if (g_waitOnAddr && g_wakeSingle) return true;
    // kernelbase.dll is always loaded in every Win10/11 process; GetModuleHandleW is DllMain loader-lock safe.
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
        const auto hits = FindAll(game.text, ParsePattern(kNewSemPat));
        void** const createSemSlot = FindImportSlot(game.base, "KERNEL32.dll", "CreateSemaphoreW");
        if (hits.size() == 1 && createSemSlot &&
            RipTarget(hits[0] + kNewSemCreateCall, 2, 6) == reinterpret_cast<uint8_t*>(createSemSlot) &&
            hits[0][kNewSemVtLea] == 0x48 && hits[0][kNewSemVtLea + 1] == 0x8D && hits[0][kNewSemVtLea + 2] == 0x05) {
            uint8_t* const fn = hits[0];
            // 128B near block: +0x00 hook jmp (14B), +0x10 displaced prologue trampoline (15B),
            // +0x30 UNWIND_INFO for displaced prologue (12B), +0x40 RUNTIME_FUNCTION (12B).
            uint8_t* const stub = AllocNearGame(128);
            if (stub) {
                memset(stub, 0xCC, 128);
                // +0x00 (14B): jmp [rip+0] -> NewInterprocessSynchObjectHook
                stub[0] = 0xFF;
                stub[1] = 0x25;
                memset(stub + 2, 0, 4);
                const uintptr_t hookAddr = reinterpret_cast<uintptr_t>(&NewInterprocessSynchObjectHook);
                memcpy(stub + 6, &hookAddr, 8);

                // +0x10 (15B): original 10-byte prologue (mov [rsp+10h],rsi; push rdi; sub rsp,20h) + jmp fn+0x0A
                memcpy(stub + 0x10, fn, 10);
                const int64_t backDisp = (fn + 10) - (stub + 0x10 + 10 + 5);
                const int64_t fwdDisp = stub - (fn + 5);
                if (backDisp == static_cast<int32_t>(backDisp) && fwdDisp == static_cast<int32_t>(fwdDisp)) {
                    stub[0x10 + 10] = 0xE9;
                    const int32_t backRel = static_cast<int32_t>(backDisp);
                    memcpy(stub + 0x10 + 11, &backRel, 4);

                    // Register exact x64 UNWIND_INFO for displaced prologue trampoline (+0x10..+0x1F).
                    // Prologue: +0..+5 mov [rsp+10h],rsi (slot 7 after 0x28 alloc), +5..+6 push rdi (reg 7), +6..+10 sub rsp,20h.
                    const uint8_t unwind[12] = {
                        0x01, 0x0A, 0x04, 0x00,  // Version=1, Flags=0, SizeOfProlog=10, CountOfCodes=4
                        0x0A, 0x32,              // +0x0A: UWOP_ALLOC_SMALL(0x20) -> info=(0x20/8)-1=3, op=2
                        0x06, 0x70,              // +0x06: UWOP_PUSH_NONVOL(RDI=7)
                        0x05, 0x64, 0x07, 0x00,  // +0x05: UWOP_SAVE_NONVOL(RSI=6, offset=0x38/8=7)
                    };
                    memcpy(stub + 0x30, unwind, sizeof unwind);
                    auto* const rf = reinterpret_cast<RUNTIME_FUNCTION*>(stub + 0x40);
                    rf->BeginAddress = 0x10u;
                    rf->EndAddress = 0x1Fu;
                    rf->UnwindData = 0x30u;

                    if (rollback::SealExecMemoryOrFree(stub, 128, "pairsync") &&
                        rollback::RegisterUnwindOrFree(stub, rf, 1, "pairsync")) {
                        g_origNewSem = reinterpret_cast<NewSemFn>(stub + 0x10);
                        uint8_t entryPatch[10] = {0xE9, 0, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90};
                        const int32_t fwdRel = static_cast<int32_t>(fwdDisp);
                        memcpy(entryPatch + 1, &fwdRel, 4);
                        const rollback::PatchSite site = rollback::PatchSite::MakeCode(fn, entryPatch, sizeof entryPatch);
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
        const bool callOk = RipTarget(ac + kAllocCmdGetChanCall, 1, 5) == gc &&
                            RipTarget(gc + 0x1F, 1, 5) == RipTarget(ac + 0x26, 1, 5) &&
                            RipTarget(gc + 0x1F, 1, 5) == RipTarget(sc + 0x28, 1, 5);
        if (tidOk && callOk) {
            static_assert(kGetChanJumpDst - (kGetChanPatchOff + 4) == 0x4B);
            static_assert(kAllocCmdJumpDst - (kAllocCmdPatchOff + 11) == 0x49);
            static_assert(kSetChanJumpDst - (kSetChanPatchOff + 4) == 0x4B);
            const uint8_t gcPatch[4] = {0x31, 0xC9, 0xEB, 0x4B};  // xor ecx, ecx; jmp +0x4B
            const uint8_t acPatch[11] = {0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x49};
            const uint8_t scPatch[4] = {0x31, 0xC9, 0xEB, 0x4B};  // xor ecx, ecx; jmp +0x4B
            const rollback::PatchSite partBSites[3] = {
                rollback::PatchSite::MakeCode(gc + kGetChanPatchOff, gcPatch, sizeof gcPatch),
                rollback::PatchSite::MakeCode(ac + kAllocCmdPatchOff, acPatch, sizeof acPatch),
                rollback::PatchSite::MakeCode(sc + kSetChanPatchOff, scPatch, sizeof scPatch),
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
            g_newSemSite ? static_cast<unsigned>(g_newSemSite - game.base) : 0u,
            g_getChanSite ? static_cast<unsigned>(g_getChanSite - game.base) : 0u,
            g_allocCmdSite ? static_cast<unsigned>(g_allocCmdSite - game.base) : 0u,
            g_setChanSite ? static_cast<unsigned>(g_setChanSite - game.base) : 0u);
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
        static_cast<unsigned long long>(fl - lastFL),
        static_cast<unsigned long long>(sl - lastSL),
        static_cast<unsigned long long>(fu - lastFU),
        static_cast<unsigned long long>(su - lastSU));
    lastFL = fl; lastSL = sl; lastFU = fu; lastSU = su;
}

// Self-test seams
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

}  // namespace opf
