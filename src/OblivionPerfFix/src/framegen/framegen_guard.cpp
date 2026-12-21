// FrameGenCrashGuard: prevents null-deref crash in amd_fidelityfx_dx12.dll (FSR 3.1.0 / 3.1.4 Dx12CommandPool<8>)
// when all 8 command list slots are still in flight on the GPU. Redirects direct calls to the pool acquire function
// via LdrRegisterDllNotification before library code runs, waiting up to 3 s for a free slot under the pool lock.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <atomic>
#include <cstdio>
#include <iterator>

namespace opf {
namespace {

constexpr char kAcquire[] =
    "40 53 ?? 41 54 41 55 41 56 41 57 48 81 EC ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 44 24 ?? 48 8B 02 "
    "4C 8B FA 4C 8B E9 4C 89 44 24 ?? 48 8D 54 24 ?? 49 8B CF FF 90 90 00 00 00 49 8B CD FF 15";
constexpr char kSlot[] =
    "48 63 44 24 ?? BD 05 40 00 80 48 8D 0C C5 01 00 00 00 49 03 CE 48 8D 04 89 48 8D 1C C5 00 00 00 00 49 03 DD "
    "48 8B 43 08";
constexpr char kFree[] = "48 8B 4B 18 48 8B 01 FF 50 40 48 3B 43 20 48 0F 43 ?? 49 FF C6 49 83 FE 08 0F 82 ?? ?? ?? ?? "
                         "48 8B ?? 08 48 FF ?? 20";
constexpr size_t kFreeCmov = 17, kFreeUse = 33, kFreeInc = 37, kSearch = 0x300, kRegion = 64;
constexpr uint32_t kSlotSize = 40, kSlots = 8, kAllocator = 8, kFence = 0x18, kValue = 0x20;
constexpr uint32_t kGetDesc = 0x90, kGetCompletedValue = 0x40, kMaxType = 7;
constexpr uint64_t kMaxWaitMs = 3000;

using AcquireFn = void* (*)(void* pool, void* queue, const void* name);
using GetDescFn = void* (*)(void* queue, void* desc);
using GetCompletedFn = uint64_t (*)(void* fence);

struct State {
    uint8_t* module = nullptr;
    uint8_t* acquire = nullptr;
    uint8_t* region = nullptr;
    int calls = 0;
} g;

AcquireFn g_original = nullptr;
std::atomic<bool> g_installed{false}, g_on{false}, g_watching{false};
std::atomic<uint64_t> s_waits{0}, s_waitUs{0}, s_maxWaitUs{0}, s_gaveUp{0};
std::atomic<int> s_logged{0};
void* g_cookie = nullptr;

template <class T> T At(const uint8_t* p, uint32_t off) { return util::ReadUnaligned<T>(p + off); }

bool AnySlotFree(const uint8_t* pool, uint32_t type)
{
    for (uint32_t i = 0; i < kSlots; ++i) {
        const uint8_t* slot = pool + (type * kSlots + 1 + i) * kSlotSize;
        if (!At<void*>(slot, kAllocator)) return true;
        void* const fence = At<void*>(slot, kFence);
        if (!fence) return true;
        const auto completed = reinterpret_cast<GetCompletedFn>(At<void* const*>(static_cast<uint8_t*>(fence), 0)[kGetCompletedValue / 8]);
        if (completed(fence) >= At<uint64_t>(slot, kValue)) return true;
    }
    return false;
}

void* AcquireHook(void* poolPtr, void* queue, const void* name)
{
    if (!g_on.load(std::memory_order_relaxed)) return g_original(poolPtr, queue, name);
    auto* const pool = static_cast<uint8_t*>(poolPtr);
    auto* const lock = static_cast<CRITICAL_SECTION*>(poolPtr);
    uint32_t desc[4] = {};
    reinterpret_cast<GetDescFn>(At<void* const*>(static_cast<uint8_t*>(queue), 0)[kGetDesc / 8])(queue, desc);
    const uint32_t type = desc[0];
    if (type > kMaxType) return g_original(poolPtr, queue, name);
    uint64_t start = 0;
    bool gaveUp = false;
    for (;;) {
        EnterCriticalSection(lock);
        if (AnySlotFree(pool, type)) break;
        LeaveCriticalSection(lock);
        const uint64_t now = util::NowUs();
        if (!start) start = now;
        if (now - start >= kMaxWaitMs * 1000) {
            s_gaveUp.fetch_add(1, std::memory_order_relaxed);
            gaveUp = true;
            Log("[fg] frame generation's command lists (queue type %u): none free after %llu ms, the library runs as before",
                type, static_cast<unsigned long long>(kMaxWaitMs));
            EnterCriticalSection(lock);
            break;
        }
        Sleep(1);
    }
    if (start && !gaveUp) {
        const uint64_t us = util::NowUs() - start;
        s_waits.fetch_add(1, std::memory_order_relaxed);
        s_waitUs.fetch_add(us, std::memory_order_relaxed);
        util::AtomicMax(s_maxWaitUs, us);
        if (s_logged.fetch_add(1, std::memory_order_relaxed) < 8)
            Log("[fg] frame generation's command lists (queue type %u): all 8 still on the GPU, waited %.1f ms for one "
                "(the game would have crashed here)", type, us / 1000.0);
    }
    void* const slot = g_original(poolPtr, queue, name);
    LeaveCriticalSection(lock);
    return slot;
}

bool Fail(const char* why)
{
    Log("[fg] frame generation crash guard not installed: %s", why);
    return false;
}

bool Install(HMODULE module)
{
    if (g_installed) return true;
    GameModule m;
    if (!ParseModule(m, module)) return Fail("unexpected library layout");
    const auto hits = FindAll(m.text, ParsePattern(kAcquire));
    if (hits.size() != 1) {
        char why[160];
        snprintf(why, sizeof why, "the command list pool function found %zu times (expected once; AMD's SDK 2.x DLLs, with "
                 "32 lists, do not need the guard)", hits.size());
        return Fail(why);
    }
    uint8_t* const fn = hits[0];
    const Section body{fn, fn + kSearch < m.text.end ? fn + kSearch : m.text.end};
    const uint8_t* const freeHit = pat::FindUnique(body, kFree);
    if (!pat::FindUnique(body, kSlot) || !freeHit)
        return Fail("the command list pool's slots are not laid out as expected");
    const uint8_t cmov = freeHit[kFreeCmov], use = freeHit[kFreeUse], inc = freeHit[kFreeInc];
    const uint8_t reg = (cmov >> 3) & 7;
    if ((cmov & 0xC7) != 0xC3 || use != (0x48 | reg) || inc != (0x40 | reg) || reg == 4 || reg == 5)
        return Fail("the command list pool's free test does not match its use");

    const auto calls = pat::FindAllCallsTo(m.text, fn);
    if (calls.empty() || calls.size() > 32) return Fail("no calls of the command list pool function");
    uint8_t* const region = AllocNear(m.base, m.sizeOfImage, kRegion);
    if (!region) return Fail("no free memory near the library");

    rollback::PatchSite sites[32]{};
    for (size_t i = 0; i < calls.size(); ++i) {
        if (!util::FitsRel32(calls[i] + 5, region)) {
            FreeOwnCode(region);
            return Fail("the wrapper is out of reach");
        }
        const auto rel32 = static_cast<int32_t>(region - (calls[i] + 5));
        sites[i] = rollback::PatchSite::MakeCode(calls[i] + 1, &rel32, 4);
    }

    x64::Emitter em(region, kRegion);
    em.jmpAbs(reinterpret_cast<void*>(&AcquireHook));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, kRegion, "fg"))
        return Fail("could not make wrapper executable");

    g_original = reinterpret_cast<AcquireFn>(fn);
    g.module = m.base;
    g.acquire = fn;
    g.region = region;
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, calls.size()), region, {}, /*liveExposed=*/false, "fg");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_original = nullptr;
            g.module = g.acquire = g.region = nullptr;
        }
        return Fail("could not patch command list pool calls");
    }
    g.calls = static_cast<int>(calls.size());
    g_installed = true;
    Log("[fg] frame generation crash guard installed: amd_fidelityfx_dx12.dll's command list pool function +0x%X (unchecked "
        "read at +0x%X), %d of %zu calls through the guard",
        static_cast<unsigned>(fn - m.base), static_cast<unsigned>(freeHit + kFreeUse - 2 - m.base), g.calls, calls.size());
    return true;
}

struct UnicodeStr { USHORT Length, MaximumLength; PWSTR Buffer; };
struct DllNotificationData { ULONG Flags; const UnicodeStr* FullDllName; const UnicodeStr* BaseDllName; PVOID DllBase; ULONG SizeOfImage; };
using DllNotificationFn = VOID(CALLBACK*)(ULONG reason, const DllNotificationData* data, PVOID context);
using RegisterFn = LONG(NTAPI*)(ULONG flags, DllNotificationFn callback, PVOID context, PVOID* cookie);
constexpr ULONG kReasonLoaded = 1, kReasonUnloaded = 2;
constexpr wchar_t kLibrary[] = L"amd_fidelityfx_dx12.dll";

VOID CALLBACK OnDllLoaded(ULONG reason, const DllNotificationData* data, PVOID)
{
    if (!data || !data->BaseDllName) return;
    const UnicodeStr& n = *data->BaseDllName;
    if (n.Length != (std::size(kLibrary) - 1) * sizeof(wchar_t) || _wcsnicmp(n.Buffer, kLibrary, std::size(kLibrary) - 1) != 0) return;
    if (reason == kReasonUnloaded && g_installed && data->DllBase == g.module) {
        g_installed = false;
        Log("[fg] amd_fidelityfx_dx12.dll unloaded");
    } else if (reason == kReasonLoaded && !g_installed && Install(static_cast<HMODULE>(data->DllBase))) {
        g_on = true;
    }
}

}  // namespace

bool WatchFrameGenLibrary(bool beforeGameCode)
{
    if (g_installed) return true;
    if (HMODULE m = GetModuleHandleW(kLibrary)) {
        if (!beforeGameCode) return Fail("the library was already loaded (loaded late here)");
        if (CurrentLoadStage() != LoadStage::InDllMain)
            return Fail("the library was already loaded before the game's start (by another mod or tool)");
        if (Install(m)) g_on = true;
        return g_installed;
    }
    if (g_watching.exchange(true)) return false;
    const auto reg = reinterpret_cast<RegisterFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrRegisterDllNotification"));
    if (!reg || reg(0, &OnDllLoaded, nullptr, &g_cookie) != 0) {
        g_watching = false;
        return Fail("no DLL load notification");
    }
    Log("[fg] frame generation crash guard: waiting for amd_fidelityfx_dx12.dll to load");
    return false;
}

void SetFrameGenCrashGuardEnabled(bool enabled)
{
    if (!g_installed || g_on.load() == enabled) return;
    g_on = enabled;
    Log("[fg] frame generation crash guard %s", enabled ? "on" : "off (the library's command list pool as before)");
}

void LogFrameGenCrashGuardStats()
{
    const uint64_t n = s_waits.exchange(0), us = s_waitUs.exchange(0), mx = s_maxWaitUs.exchange(0), gave = s_gaveUp.exchange(0);
    if (n || gave)
        Log("[fg] since last report: %llu waits for a free frame generation command list (%.1f ms in all, longest %.1f ms), "
            "%llu gave up", static_cast<unsigned long long>(n), us / 1000.0, mx / 1000.0, static_cast<unsigned long long>(gave));
}

#ifdef OPF_SELFTEST
bool FrameGenCrashGuardInfo(FrameGenGuardInfo* out)
{
    if (!g_installed) return false;
    out->module = g.module;
    out->acquire = g.acquire;
    out->calls = g.calls;
    out->waits = s_waits.load();
    out->gaveUp = s_gaveUp.load();
    return true;
}

void* FrameGenCrashGuardTestAcquire(void* pool, void* queue, const void* name) { return AcquireHook(pool, queue, name); }
#endif

}  // namespace opf
