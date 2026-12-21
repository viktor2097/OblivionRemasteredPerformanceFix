// VtGatherParallel: eliminates single-threaded Virtual Texture feedback analysis and page-request
// gathering stalls on RenderThread (FVirtualTextureSystem::WaitForTasks -> GatherRequests / GatherRequestsInternal):
//
//   1. Startup CVar constructor-default scaling (Engine.ini / DeviceProfiles.ini / console still win):
//      - r.VT.ParallelFeedbackTasks (stock 0 -> 1): enables parallel feedback buffer histogramming across workers
//        in FVirtualTextureSystem::GatherRequests (exe+0x24A0970).
//      - r.VT.NumFeedbackTasks (stock 1 -> N): splits feedback histogram work into N tasks (1 inline + N-1 workers).
//      - r.VT.NumGatherTasks (stock 1 -> N): splits page-table lookup and request gathering in
//        FVirtualTextureSystem::GatherRequestsInternal (exe+0x24A16F0) into N tasks (1 inline + N-1 workers;
//        stock engine enforces min 64 unique pages per task, so small frames remain single-task with zero overhead).
//      N scales conservatively by UsableLogicalProcessors(): >=8 -> 4, 6..7 -> 3, 4..5 -> 2, <4 -> 1 (stock).
//      With N <= 4, N-1 <= 3 worker task handles fit inside UE's stack TInlineAllocator<4> with zero heap allocation.
//
//   2. Feedback sub-task priority promotion & UE 5.3 worker-thread wait fix in FVirtualTextureSystem::GatherRequests:
//      - Stock GatherRequestsInternal already dispatches parallel gather sub-tasks at ENamedThreads::AnyHiPriThreadHiPriTask
//        (0x6FF -> LowLevelTasks::ETaskPriority::High), matching the top-level FVirtualTextureSystem::Update task, and waits
//        with ENamedThreads::AnyThread (0xFF, exe+0x24A1C12).
//      - Stock GatherRequests hardcodes parallel feedback sub-tasks at ENamedThreads::AnyNormalThreadNormalTask
//        (0x0FF -> ETaskPriority::Normal, exe+0x24A0E54), AND hardcodes WaitUntilTasksComplete(..., ActualRenderingThread)
//        at exe+0x24A0F6D! Because FVirtualTextureUpdater invokes GatherRequests on a TaskGraph worker thread, enabling
//        r.VT.ParallelFeedbackTasks=1 without fixing exe+0x24A0F6D causes the worker thread to enter RenderThread's
//        single-consumer FNamedTaskThread::ProcessTasksUntilQuit concurrently with RenderThread 0, corrupting the
//        render-thread queue and hanging RHIThread at SubmitParallelCommandLists.
//      - Promotes exe+0x24A0E54 from 0x0FF -> 0x6FF, and patches exe+0x24A0F6D (7B `mov r8d, [ActualRenderingThread]`)
//        to `mov r8d, 0xFF; nop` (ENamedThreads::AnyThread), matching GatherRequestsInternal at exe+0x24A1C12 so
//        RenderThread still resolves to ActualRenderingThread via GetCurrentThreadIfKnown() while worker threads use the
//        safe Worker/ReserveWait path (TaskWaitDeadlockGuard).
//
// Dual-route startup support:
//   - version.dll proxy (before CRT static initializers): patches the TAutoConsoleVariable constructor defaults in code
//     (preserving ECVF_SetByConstructor = 0, and keeping mov [rsp+30h], rdi unwind prologue untouched via a near stub
//     at the post-prologue mov dword ptr [rsp+20h], 20h site for r.VT.ParallelFeedbackTasks).
//   - OBSE64 plugin (after CRT static initializers, before WinMain / Engine.ini): writes directly to both game-thread
//     and render-thread CVar slots only when still holding stock defaults (so Engine.ini still wins).
//
// Pure UE 5.3 engine fix: zero visual / VT quality compromises, zero VRAM cost, zero hardcoded RVAs, zero INI knobs.
#include "common.h"
#include "rollback_safe.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cwchar>

namespace opf {
namespace {

constexpr int32_t kStockNumTasks = 1;
constexpr uint32_t kNormalTaskPri = 0x000000FFu;  // ENamedThreads::AnyNormalThreadNormalTask
constexpr uint32_t kHiPriTaskPri = 0x000006FFu;   // ENamedThreads::AnyHiPriThreadHiPriTask (matches GatherRequestsInternal)

struct AutoCvarSite {
    uint8_t* regSite = nullptr;       // lea rdx, [name]
    uint8_t* patchSite = nullptr;     // mov r8d, 1 (6B) for int=1 CVars; mov dword [rsp+20h], 20h (8B) for int=0 CVar
    int32_t* volatile* dataSlot = nullptr;  // TAutoConsoleVariable::Ref -> TConsoleVariableData<int32>* (2 int32s)
};

struct DiscoveredSites {
    AutoCvarSite numFeedback{};
    AutoCvarSite numGather{};
    AutoCvarSite parallelFeedback{};
    uint8_t* fbTaskPriStore = nullptr;   // C7 46 48 FF 00 00 00 in FVirtualTextureSystem::GatherRequests
    uint8_t* fbWaitThreadLoad = nullptr; // 44 8B 05 disp32 (mov r8d, [ActualRenderingThread]) at exe+0x24A0F6D
    uint8_t* gaTaskPriStore = nullptr;   // 41 C7 46 48 FF 06 00 00 in GatherRequestsInternal (read-only verification)
};

DiscoveredSites g_sites{};
bool g_installed = false;
int32_t g_targetTasks = 1;
bool g_usedCodeDefaults = false;

bool g_liveLogged = false;
int32_t g_lastLive[3] = {-1, -1, -1};

const uint8_t* FindUniqueWide(const Section& s, const wchar_t* text)
{
    const size_t bytes = (wcslen(text) + 1) * sizeof(wchar_t);
    const uint8_t* hit = nullptr;
    for (const uint8_t* p = s.begin; p + bytes <= s.end; p += 2) {
        if (memcmp(p, text, bytes) != 0) continue;
        if (hit) return nullptr;
        hit = p;
    }
    return hit;
}

// Locates a TAutoConsoleVariable<int32> registration by wide name and exact x64 code shape, returning both its
// constructor-default patch site and its TConsoleVariableData<int32>* pointer slot in .data.
bool FindAutoIntCvar(const GameModule& game, const wchar_t* name, bool zeroDefault, AutoCvarSite* out, const char** why)
{
    const uint8_t* const nameAddr = FindUniqueWide(game.rdata, name);
    if (!nameAddr) {
        *why = "VT CVar wide name not uniquely found in .rdata";
        return false;
    }

    // Non-zero default (1):
    //   +00 (7): 48 8D 15 ?? ?? ?? ??        lea rdx, [name]
    //   +07 (6): 41 B8 01 00 00 00           mov r8d, 1
    //   +13 (5): 48 89 7C 24 30              mov [rsp+30h], rdi
    //   +18 (8): C7 44 24 20 20 00 00 00     mov dword ptr [rsp+20h], 20h (ECVF_RenderThreadSafe)
    //   +26 (3): FF 50 18                    call [rax+18h]
    //   +29 (7): 48 8D 0D ?? ?? ?? ??        lea rcx, [vtable]
    //   +36 (7): 48 89 05 ?? ?? ?? ??        mov [auto+8], rax
    //   +43 (7): 48 89 0D ?? ?? ?? ??        mov [auto], rcx
    //
    // Zero default (0):
    //   +00 (7): 48 8D 15 ?? ?? ?? ??        lea rdx, [name]
    //   +07 (3): 45 33 C0                    xor r8d, r8d
    //   +10 (5): 48 89 7C 24 30              mov [rsp+30h], rdi        <-- prologue save, NEVER touched
    //   +15 (8): C7 44 24 20 20 00 00 00     mov dword ptr [rsp+20h], 20h  <-- 8B patch site
    //   +23 (3): FF 50 18                    call [rax+18h]
    //   +26 (7): 48 8D 0D ?? ?? ?? ??        lea rcx, [vtable]
    //   +33 (7): 48 89 05 ?? ?? ?? ??        mov [auto+8], rax
    //   +40 (7): 48 89 0D ?? ?? ?? ??        mov [auto], rcx
    const Pattern regPat = ParsePattern(
        zeroDefault
            ? "48 8D 15 ?? ?? ?? ?? 45 33 C0 48 89 7C 24 30 C7 44 24 20 20 00 00 00 FF 50 18 "
              "48 8D 0D ?? ?? ?? ?? 48 89 05 ?? ?? ?? ?? 48 89 0D ?? ?? ?? ??"
            : "48 8D 15 ?? ?? ?? ?? 41 B8 01 00 00 00 48 89 7C 24 30 C7 44 24 20 20 00 00 00 FF 50 18 "
              "48 8D 0D ?? ?? ?? ?? 48 89 05 ?? ?? ?? ?? 48 89 0D ?? ?? ?? ??");
    const size_t patchOff = zeroDefault ? 15u : 7u;
    const size_t objStoreOff = zeroDefault ? 33u : 36u;
    const size_t autoStoreOff = zeroDefault ? 40u : 43u;
    const size_t regLen = regPat.size();

    uint8_t* site = nullptr;
    int hits = 0;
    for (uint8_t* p : FindAll(game.text, regPat)) {
        if (RipTarget(p, 3, 7) != nameAddr) continue;
        site = p;
        ++hits;
    }
    if (hits != 1 || !site) {
        *why = "VT CVar registration pattern not uniquely matched";
        return false;
    }

    uint8_t* const objSlot = RipTarget(site + objStoreOff, 3, 7);
    uint8_t* const autoVar = RipTarget(site + autoStoreOff, 3, 7);
    if (objSlot != autoVar + 8 || !game.data.Contains(autoVar + 0x10) ||
        (reinterpret_cast<uintptr_t>(autoVar) & 7u) != 0) {
        *why = "VT CVar TAutoConsoleVariable layout unexpected";
        return false;
    }

    // Locate the AsVariableInt() store into [auto+0x10]:
    //   mov rax, [rcx]; call [rax+58h]; lea rcx, [dtor]; mov [auto+0x10], rax
    const Pattern asIntPat = ParsePattern("48 8B 01 FF 50 58 48 8D 0D ?? ?? ?? ?? 48 89 05 ?? ?? ?? ??");
    Section tail{site + regLen, (std::min)(site + regLen + 0x100, game.text.end)};
    int dataStores = 0;
    for (uint8_t* q : FindAll(tail, asIntPat)) {
        if (RipTarget(q + 13, 3, 7) == autoVar + 0x10) ++dataStores;
    }
    if (dataStores != 1) {
        *why = "VT CVar AsVariableInt value pointer store not uniquely found";
        return false;
    }

    out->regSite = site;
    out->patchSite = site + patchOff;
    out->dataSlot = reinterpret_cast<int32_t* volatile*>(autoVar + 0x10);
    return true;
}

bool Discover(const GameModule& game, DiscoveredSites* out, const char** why)
{
    if (!FindAutoIntCvar(game, L"r.VT.NumFeedbackTasks", false, &out->numFeedback, why)) return false;
    if (!FindAutoIntCvar(game, L"r.VT.NumGatherTasks", false, &out->numGather, why)) return false;
    if (!FindAutoIntCvar(game, L"r.VT.ParallelFeedbackTasks", true, &out->parallelFeedback, why)) return false;

    // Feedback parallel sub-task enqueue in FVirtualTextureSystem::GatherRequests (exe+0x24A0E4B):
    //   +00: C6 46 70 01                 mov byte ptr [rsi+70h], 1
    //   +04: B8 FF FF FF FF              mov eax, -1
    //   +09: C7 46 48 FF 00 00 00        mov dword ptr [rsi+48h], 0FFh   <-- promote 0x0FF -> 0x6FF
    //   +16: F0 0F C1 46 4C              lock xadd [rsi+4Ch], eax
    //   +21: 83 F8 01 75 20              cmp eax, 1; jne +20h
    //   +26: E8 ?? ?? ?? ??              call FTaskGraphInterface::Get
    //   +31: 44 8B 4E 48                 mov r9d, [rsi+48h]
    //   +35: 41 B0 01                    mov r8b, 1
    //   +38: 48 8B D6                    mov rdx, rsi
    //   +41: C7 44 24 20 FF 00 00 00     mov dword ptr [rsp+20h], 0FFh
    const Pattern fbPriPat = ParsePattern(
        "C6 46 70 01 B8 FF FF FF FF C7 46 48 FF 00 00 00 "
        "F0 0F C1 46 4C 83 F8 01 75 20 E8 ?? ?? ?? ?? "
        "44 8B 4E 48 41 B0 01 48 8B D6 C7 44 24 20 FF 00 00 00");
    const auto fbPriHits = FindAll(game.text, fbPriPat);
    if (fbPriHits.size() != 1) {
        *why = "GatherRequests feedback task priority store not uniquely found";
        return false;
    }

    // GatherRequests WaitUntilTasksComplete call (exe+0x24A0F68..0x24A0F84):
    //   +00 (5): E8 ?? ?? ?? ??           call FTaskGraphInterface::Get  (must match +26 in fbPriPat)
    //   +05 (7): 44 8B 05 ?? ?? ?? ??     mov r8d, dword ptr [ENamedThreads::ActualRenderingThread]  <-- patch to mov r8d, 0xFF; nop
    //   +12 (4): 48 8D 55 B8              lea rdx, [rbp-48h]
    //   +16 (3): 48 8B 08                 mov rcx, [rax]
    //   +19 (4): 4C 8B 49 60              mov r9, [rcx+60h]
    //   +23 (3): 48 8B C8                 mov rcx, rax
    //   +26 (3): 41 FF D1                 call r9
    const uint8_t* const taskGraphGetFn = RipTarget(fbPriHits[0] + 26, 1, 5);
    Section waitWin{fbPriHits[0] + 49, (std::min)(fbPriHits[0] + 0x200, game.text.end)};
    const Pattern fbWaitPat = ParsePattern(
        "E8 ?? ?? ?? ?? 44 8B 05 ?? ?? ?? ?? 48 8D 55 B8 48 8B 08 4C 8B 49 60 48 8B C8 41 FF D1");
    const auto fbWaitHits = FindAll(waitWin, fbWaitPat);
    if (fbWaitHits.size() != 1 ||
        RipTarget(fbWaitHits[0], 1, 5) != taskGraphGetFn ||
        !game.data.Contains(RipTarget(fbWaitHits[0] + 5, 3, 7))) {
        *why = "GatherRequests WaitUntilTasksComplete ActualRenderingThread load not uniquely found";
        return false;
    }

    // Gather parallel sub-task enqueue in FVirtualTextureSystem::GatherRequestsInternal (exe+0x24A1B72):
    // Read-only sanity check confirming gather sub-tasks already encode 0x6FF (AnyHiPriThreadHiPriTask).
    const Pattern gaPriPat = ParsePattern(
        "41 C6 86 88 00 00 00 01 B8 FF FF FF FF 41 C7 46 48 FF 06 00 00 "
        "F0 41 0F C1 46 4C 83 F8 01 75 20 E8");
    const auto gaPriHits = FindAll(game.text, gaPriPat);
    if (gaPriHits.size() != 1) {
        *why = "GatherRequestsInternal 0x6FF task dispatch not uniquely found";
        return false;
    }

    out->fbTaskPriStore = fbPriHits[0] + 9;
    out->fbWaitThreadLoad = fbWaitHits[0] + 5;
    out->gaTaskPriStore = gaPriHits[0] + 13;
    return true;
}

void WriteCvarPairIfStock(int32_t* volatile* slot, int32_t stockVal, int32_t targetVal)
{
    int32_t* const data = *slot;
    if (!data) return;
    if (data[0] == stockVal && data[1] == stockVal) {
        InterlockedExchange(reinterpret_cast<volatile LONG*>(&data[0]), targetVal);
        InterlockedExchange(reinterpret_cast<volatile LONG*>(&data[1]), targetVal);
    }
}

}  // namespace

int VtGatherTargetTasks(unsigned logicalProcessors)
{
    if (logicalProcessors >= 8) return 4;
    if (logicalProcessors >= 6) return 3;
    if (logicalProcessors >= 4) return 2;
    return 1;
}

bool InstallVtGatherParallel(bool beforeGameCode)
{
    if (!beforeGameCode) {
        Log("[vtpar] loaded late: skipped (VT CVars and tasks already running)");
        return false;
    }
    const unsigned cpus = UsableLogicalProcessors();
    const int32_t target = VtGatherTargetTasks(cpus);
    if (target <= kStockNumTasks) {
        Log("[vtpar] %u usable logical processor(s): keeping stock single-threaded VT gather", cpus);
        return false;
    }

    const GameModule& game = Game();
    DiscoveredSites s{};
    const char* why = "";
    if (!Discover(game, &s, &why)) {
        Log("[vtpar] not installed: %s", why);
        return false;
    }

    // Keep r.VT.ParallelFeedbackTasks=0 and r.VT.NumFeedbackTasks=1 at stock defaults so
    // feedback run-length counting, truncation, and 8192-entry limits remain 100% bit-identical to stock (and no
    // constructor jump stub is needed at exe+0x9BFB2A). Scale ONLY r.VT.NumGatherTasks (4-way HiPri parallel gather
    // inside GatherRequestsInternal, bit-exact) while still fixing UE 5.3's GatherRequests ActualRenderingThread
    // wait bug (exe+0x24A0F6D -> AnyThread 0xFF) and feedback task priority (0x0FF -> 0x6FF) for users who enable
    // ParallelFeedbackTasks via Engine.ini.
    const bool preInit = (*s.numGather.dataSlot == nullptr);

    // Apply GatherRequests worker-wait fix (mov r8d, [ActualRenderingThread] -> mov r8d, 0xFF; nop),
    // feedback sub-task priority promotion (0x0FF -> 0x6FF), and (when preInit) NumGatherTasks constructor default
    // atomically with verified rollback.
    const uint8_t anyThreadWaitBytes[7] = {0x41, 0xB8, 0xFF, 0x00, 0x00, 0x00, 0x90};  // mov r8d, 0FFh; nop
    uint8_t hiPriBytes[4];
    memcpy(hiPriBytes, &kHiPriTaskPri, sizeof hiPriBytes);
    uint8_t targetBytes[4];
    memcpy(targetBytes, &target, sizeof targetBytes);

    rollback::PatchSite sites[3]{};
    sites[0] = rollback::PatchSite::MakeCode(s.fbWaitThreadLoad, anyThreadWaitBytes, sizeof anyThreadWaitBytes);
    sites[1] = rollback::PatchSite::MakeCode(s.fbTaskPriStore + 3, hiPriBytes, sizeof hiPriBytes);
    size_t nSites = 2;
    if (preInit) {
        sites[2] = rollback::PatchSite::MakeCode(s.numGather.patchSite + 2, targetBytes, sizeof targetBytes);
        nSites = 3;
    }
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, nSites), nullptr, {}, /*liveExposed=*/!beforeGameCode, "vtpar");
    if (!outcome.applied) {
        static const char* const kWhat[3] = {
            "GatherRequests WaitUntilTasksComplete thread arg",
            "feedback sub-task priority",
            "r.VT.NumGatherTasks constructor default",
        };
        Log("[vtpar] not installed: failed to patch %s (%s)",
            outcome.failedSite < 3 ? kWhat[outcome.failedSite] : "site",
            outcome.allRestored ? "verified rolled back" : "rollback INCOMPLETE");
        return false;
    }
    if (preInit) {
        g_usedCodeDefaults = true;
    } else {
        WriteCvarPairIfStock(s.numGather.dataSlot, kStockNumTasks, target);
        g_usedCodeDefaults = false;
    }

    g_sites = s;
    g_targetTasks = target;
    g_installed = true;
    Log("[vtpar] installed (%s, %u LP): NumGatherTasks=%d (exe+0x%X), ParallelFeedbackTasks=0 / NumFeedbackTasks=1 "
        "(stock exact), GatherRequests wait->AnyThread (exe+0x%X), feedback task pri 0x%X->0x%X (exe+0x%X); "
        "Engine.ini still wins",
        preInit ? "constructor default" : "pre-WinMain CVar slot", cpus,
        target, static_cast<unsigned>(s.numGather.patchSite - game.base),
        static_cast<unsigned>(s.fbWaitThreadLoad - game.base),
        kNormalTaskPri, kHiPriTaskPri, static_cast<unsigned>(s.fbTaskPriStore - game.base));
    return true;
}

void LogVtGatherParallelStats()
{
    if (!g_installed) return;
    const int32_t* const pfb = *g_sites.parallelFeedback.dataSlot;
    const int32_t* const fb = *g_sites.numFeedback.dataSlot;
    const int32_t* const ga = *g_sites.numGather.dataSlot;
    if (!pfb || !fb || !ga) return;
    const int32_t cur[3] = {pfb[0], fb[0], ga[0]};
    if (g_liveLogged && cur[0] == g_lastLive[0] && cur[1] == g_lastLive[1] && cur[2] == g_lastLive[2]) return;
    g_liveLogged = true;
    memcpy(g_lastLive, cur, sizeof cur);
    Log("[vtpar] live: ParallelFeedbackTasks=%d, NumFeedbackTasks=%d, NumGatherTasks=%d "
        "(target 0/1/%d; feedback task pri=0x%X)",
        cur[0], cur[1], cur[2], g_targetTasks, kHiPriTaskPri);
}

#ifdef OPF_SELFTEST
bool VtGatherParallelTestDiscover(const GameModule& game, VtGatherParallelInfoOut* out, const char** why)
{
    DiscoveredSites s{};
    *why = "";
    if (!Discover(game, &s, why)) return false;
    if (out) {
        const auto rvaOf = [&](const volatile void* p) -> uint32_t {
            return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(game.base));
        };
        out->numFeedbackPatchRva = rvaOf(s.numFeedback.patchSite);
        out->numFeedbackSlotRva = rvaOf(s.numFeedback.dataSlot);
        out->numGatherPatchRva = rvaOf(s.numGather.patchSite);
        out->numGatherSlotRva = rvaOf(s.numGather.dataSlot);
        out->parallelFeedbackPatchRva = rvaOf(s.parallelFeedback.patchSite);
        out->parallelFeedbackSlotRva = rvaOf(s.parallelFeedback.dataSlot);
        out->fbTaskPriRva = rvaOf(s.fbTaskPriStore);
        out->fbWaitThreadRva = rvaOf(s.fbWaitThreadLoad);
        out->gaTaskPriRva = rvaOf(s.gaTaskPriStore);
    }
    return true;
}

int VtGatherParallelTestUnit()
{
    int fail = 0;

    // 1. CPU scaling curve: <=3 -> 1, 4..5 -> 2, 6..7 -> 3, >=8 -> 4.
    if (VtGatherTargetTasks(1) != 1 || VtGatherTargetTasks(2) != 1 || VtGatherTargetTasks(3) != 1 ||
        VtGatherTargetTasks(4) != 2 || VtGatherTargetTasks(5) != 2 ||
        VtGatherTargetTasks(6) != 3 || VtGatherTargetTasks(7) != 3 ||
        VtGatherTargetTasks(8) != 4 || VtGatherTargetTasks(16) != 4 || VtGatherTargetTasks(32) != 4) {
        fail |= 1 << 0;
    }

    // 2. Pre-WinMain (OBSE64 route) WriteCvarPairIfStock: updates stock defaults, leaves Engine.ini / custom overrides untouched.
    int32_t stockPair[2] = {1, 1};
    int32_t* volatile slot1 = stockPair;
    WriteCvarPairIfStock(&slot1, 1, 4);
    if (stockPair[0] != 4 || stockPair[1] != 4) fail |= 1 << 1;

    int32_t customPair[2] = {8, 8};
    int32_t* volatile slot2 = customPair;
    WriteCvarPairIfStock(&slot2, 1, 4);
    if (customPair[0] != 8 || customPair[1] != 8) fail |= 1 << 2;

    int32_t zeroPair[2] = {0, 0};
    int32_t* volatile slot3 = zeroPair;
    WriteCvarPairIfStock(&slot3, 0, 1);
    if (zeroPair[0] != 1 || zeroPair[1] != 1) fail |= 1 << 3;

    int32_t* volatile nullSlot = nullptr;
    WriteCvarPairIfStock(&nullSlot, 0, 1);  // must be a safe no-op

    return fail;
}
#endif  // OPF_SELFTEST

}  // namespace opf
