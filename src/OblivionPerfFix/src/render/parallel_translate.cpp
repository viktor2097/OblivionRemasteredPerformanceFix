// RdgParallelTranslate: in UE 5.3, the render graph (RDG) records its passes on worker threads in "parallel pass
// sets", but only sets flagged ERDGPassFlags::ParallelTranslate (in practice only Nanite's raster
// passes) are also *translated* into D3D12 command lists on workers. Every other set is replayed
// serially on the RHI thread (the "ExecuteCommandLists" lambda in
// FRHICommandListImmediate::QueueAsyncCommandListSubmit). At the Cheydinhal test spots that is
// ~55% of the RHI thread, which is the frame-rate limiter (~94% busy). UE 5.5 translates all such
// command lists in parallel by default (r.RHICmd.ParallelTranslate.Enable).
//
// FRDGBuilder::Execute picks the priority as
//     TranslatePriority = ParallelPassSet.bParallelTranslate ? Normal : Disabled;
// compiled as  cmp byte [r13+32h],0 ; ... ; mov r8d,r15d (r15d = 0) ; setne r8b.
// We replace setne r8b with mov r8b,1 so every RDG parallel pass set takes the parallel translate
// path that 5.3 already uses for the base pass and Nanite. Ray-tracing work (shader bindings,
// acceleration structure builds, ray dispatches) runs in NeverParallel passes on the immediate
// command list, so it stays on the RHI thread in order; this was verified on captures at three
// locations (docs/research.md, "Parallel command translation"). The patch is a single aligned 4-byte write, switched
// live from the ini.
//
// Cost: every parallel-translated set becomes its own D3D12 command-list submission (~55 extra per
// frame, plus one more each because the immediate command list is split around every set), which
// adds ~2.5 ms of GPU time per frame. CPU-bound (720p) that is +22% fps; GPU-bound (4K) it is -5%.
// submit_batch.cpp batches those submissions (RdgSubmitBatch), which removes that GPU cost.
// RHI thread load measured: CPU-bound 82-93% off / 53-59% on; GPU-bound 39-44% off / 21-22% on.
//
// Descriptor heap guard (an early build's start-up crash, "D3D12DescriptorCache.cpp:772 Unable to
// reserve slot"): a D3D12 command context gets its block of the shader-visible view heap
// (FD3D12SubAllocatedOnlineHeap::CurrentBlock) only when it opens its first command list, and
// command lists open lazily. The structured/raw-buffer UAV clear (FD3D12CommandContext::ClearUAV,
// RunOnContext lambda, exe+0x2553860) asks the view heap for a slot *before* anything opens the
// command list: CanReserveSlots(1) -> GetTotalSize is 0 without a block -> 1 > 0 -> fatal error.
// Pooled contexts already own a block, so only a brand-new context whose first command is such a
// clear crashes. With all RDG sets translated on workers the context pool grows (one context per
// concurrent translate job), most of all right after the fix is switched on in menus, where Nanite
// had not created any parallel contexts yet. We wrap the sub-allocated heap's GetTotalSize (vtable
// slot 5): if the heap has no block yet, call its own OpenCommandList (slot 3), which allocates the
// block exactly as opening the command list would have, then return the real size.
#include "common.h"
#include "../core/rollback_safe.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace opf {
namespace {

// The last four bytes are the instruction we switch (either form is accepted, so a site that is
// already patched is recognised).
constexpr char kRdgPattern[] =
    "41 80 7D ?? 00 48 8D 95 ?? ?? ?? ?? 48 8B 4B ?? B8 01 00 00 00 89 85 ?? ?? ?? ?? 45 8B C7 41 ?? ?? ??";
constexpr size_t kSiteOffset = 30;
constexpr uint8_t kOriginal[4] = {0x41, 0x0F, 0x95, 0xC0};  // setne r8b
constexpr uint8_t kForced[4] = {0x41, 0xB0, 0x01, 0x90};    // mov r8b,1 ; nop

enum SiteState : int {
    kStateUnknown = -1,
    kStateStock = 0,          // verified kOriginal with cache synchronization
    kStateForced = 1,         // kForced is active in memory
    kStateStockUnsynced = 2,  // kOriginal is in memory, but cache sync/cleanup failed
    kStateUncertain = 3,      // unreadable or foreign bytes; preserve safeguards, never overwrite
};

uint8_t* g_site = nullptr;
std::atomic<int> g_state{kStateUnknown};
std::atomic<bool> g_allowed{true};  // false if the descriptor heap guard or the defrag guard is unavailable
bool DefragGuardRequired() { return true; }  // public build: the pause is always part of parallel translate
std::atomic<ULONGLONG> g_offSinceMs{0};
std::atomic<bool> g_useFrameFence{false};   // [Fixes] RdgFrameFence (hidden; used while ViewRenameGuard is on)

bool GraceActive(ULONGLONG nowMs, ULONGLONG offSinceMs) noexcept
{
    return offSinceMs != 0 && (nowMs < offSinceMs || nowMs - offSinceMs < 1000);
}

void RecordGraceNow() noexcept
{
    const ULONGLONG doneMs = GetTickCount64();
    g_offSinceMs.store(doneMs ? doneMs : 1);
}

int ObserveSiteState(const uint8_t* site, int priorState) noexcept
{
    uint8_t cur[4]{};
    if (!rollback::SafeCopyBytes(cur, site, 4)) return kStateUncertain;
    if (memcmp(cur, kForced, 4) == 0) return kStateForced;
    if (memcmp(cur, kOriginal, 4) == 0) {
        return priorState == kStateStock ? kStateStock : kStateStockUnsynced;
    }
    return kStateUncertain;
}

int ReconcileAfterAttempt(const uint8_t* site, int priorState, bool triedEnable,
                          const rollback::RollbackOutcome& ro) noexcept
{
    uint8_t cur[4]{};
    if (!rollback::SafeCopyBytes(cur, site, 4)) return kStateUncertain;
    if (memcmp(cur, kForced, 4) == 0) return kStateForced;
    if (memcmp(cur, kOriginal, 4) == 0) {
        if (triedEnable) {
            // A zero-publication attempt proves nothing new about cache synchronization:
            // keep kStateStock only if the site was already verified synchronized stock.
            if (ro.attemptedSites == 0) {
                return priorState == kStateStock ? kStateStock : kStateStockUnsynced;
            }
            // An attempt that published kForced and fully rolled back (CAS + protect restore + icache flush)
            // establishes synchronized stock; the caller records a fresh grace timestamp at completion.
            if (ro.allRestored) return kStateStock;
        }
        return kStateStockUnsynced;
    }
    return kStateUncertain;
}

bool SyncStockCache(uint8_t* site, const rollback::RollbackOps& ops) noexcept
{
    if (!rollback::SafeBytesEqual(site, kOriginal, 4)) return false;
    const auto flushFn = ops.flushCache ? ops.flushCache : &rollback::DefaultFlushCache;
    const uintptr_t qword = reinterpret_cast<uintptr_t>(site) & ~uintptr_t{7};
    return flushFn(GetCurrentProcess(), reinterpret_cast<const void*>(qword), 8) != FALSE &&
           rollback::SafeBytesEqual(site, kOriginal, 4);
}

void SetRdgParallelTranslateEnabledWithOps(bool enabled, const rollback::RollbackOps& ops)
{
    if (enabled && !g_allowed.load()) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
            Log("[rdg] parallel translate stays off: a required guard is not installed (see above)");
        enabled = false;
    }
    if (!g_site) return;
    const ULONGLONG entryNow = GetTickCount64();

    int state = ObserveSiteState(g_site, g_state.load());
    g_state.store(state);

    const bool graceActiveBefore = GraceActive(entryNow, g_offSinceMs.load());
    const bool mayTranslateBefore = (state != kStateStock);
    const bool needGuardBefore = enabled || mayTranslateBefore || graceActiveBefore;
    // translate_frame_fence.cpp: with an RHI thread fence after every BeginFrame, no pass set is translated while a
    // frame's defragmentation runs, so buffers may move again. Fenced while translating (or uncertain/unsynced), and for a second afterwards.
    const bool fenceWanted = g_useFrameFence.load() && FrameFenceAvailable() && needGuardBefore;
    if (fenceWanted) SetFrameFence(true);
    const bool fenced = fenceWanted && FrameFenceReady();
    if (needGuardBefore && DefragGuardRequired() && !fenced) {
        // Buffers must have stopped moving before any pass set is translated on a worker (translate_defrag_guard.cpp).
        // A defragmentation pass that already started this frame finishes first: wait a moment before switching
        // on (the monitor thread calls this every second).
        SetPoolDefragPaused(true);
        if (enabled && !PoolDefragPausedFor(250)) return;
    } else if (enabled || ((mayTranslateBefore || graceActiveBefore) && fenced)) {
        SetPoolDefragPaused(false);  // fenced, or lab A-B: parallel translate without the pause
    }

    if (state == kStateUncertain) {
        Log("[rdg] translate-priority site unreadable or modified externally: preserving safeguards without overwriting");
        return;
    }

    if (enabled) {
        if (state != kStateForced) {
            const int priorState = state;
            const rollback::RollbackOutcome ro = rollback::CommitSingleSiteAtomic(
                g_site, kOriginal, kForced, 4, /*beforeGameCode=*/false, nullptr, {}, "rdg", ops);
            if (ro.applied) {
                state = kStateForced;
                g_state.store(state);
                Log("[rdg] parallel translate of all RDG pass sets enabled");
            } else {
                state = ReconcileAfterAttempt(g_site, priorState, /*triedEnable=*/true, ro);
                if (state == kStateStock && ro.attemptedSites > 0) {
                    // kForced was briefly published before full rollback: start a fresh grace period at completion.
                    RecordGraceNow();
                }
                g_state.store(state);
                Log("[rdg] enable write failed (reconciled state=%d)", state);
                return;
            }
        }
    } else {
        if (state == kStateForced) {
            const rollback::RollbackOutcome ro = rollback::CommitSingleSiteAtomic(
                g_site, kForced, kOriginal, 4, /*beforeGameCode=*/false, nullptr, {}, "rdg", ops);
            if (ro.applied) {
                RecordGraceNow();
                state = kStateStock;
                g_state.store(state);
                Log("[rdg] parallel translate of all RDG pass sets disabled (original behaviour)");
            } else {
                state = ReconcileAfterAttempt(g_site, kStateForced, /*triedEnable=*/false, ro);
                g_state.store(state);
                Log("[rdg] disable write failed (reconciled state=%d): preserving safeguards", state);
                return;
            }
        } else if (state == kStateStockUnsynced) {
            if (SyncStockCache(g_site, ops)) {
                RecordGraceNow();
                state = kStateStock;
                g_state.store(state);
                Log("[rdg] parallel translate stock instruction synchronized: starting disable grace period");
            } else {
                state = ObserveSiteState(g_site, state);
                g_state.store(state);
                Log("[rdg] stock instruction cache sync failed (state=%d): preserving safeguards", state);
                return;
            }
        }
    }

    const ULONGLONG checkNow = GetTickCount64();
    const bool graceActive = GraceActive(checkNow, g_offSinceMs.load());
    const bool stillMayTranslate = (state != kStateStock);
    const bool finalFenceWanted = g_useFrameFence.load() && FrameFenceAvailable() &&
                                  (enabled || stillMayTranslate || graceActive);
    // Defragmentation comes back only when verified stock and no pass set can still be translating on a worker:
    // a second after a verified transition to stock (or straight away if the guard is not wanted).
    if (!enabled && !stillMayTranslate && (!DefragGuardRequired() || !graceActive))
        SetPoolDefragPaused(false);
    // The fence may only go while defragmentation cannot run alongside a translate: verified stock for a
    // full grace second, or the pause in effect (every BeginFrame the RHI thread runs from then on reads it).
    if (!finalFenceWanted && ((!stillMayTranslate && !graceActive) || PoolDefragPausedFor(250)))
        SetFrameFence(false);
}

}  // namespace

bool FindRdgParallelTranslateSite()
{
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kRdgPattern));
    if (hits.size() != 1) {
        Log("[rdg] translate-priority site found %zu times (expected 1): fix unavailable", hits.size());
        return false;
    }
    uint8_t* site = hits[0] + kSiteOffset;
    if (memcmp(site, kOriginal, 4) != 0 && memcmp(site, kForced, 4) != 0) {
        Log("[rdg] unexpected instruction at exe+0x%X: fix unavailable", static_cast<unsigned>(site - game.base));
        return false;
    }
    g_site = site;
    g_state = memcmp(site, kForced, 4) == 0 ? 1 : 0;
    Log("[rdg] translate-priority site at exe+0x%X", static_cast<unsigned>(site - game.base));
    return true;
}

void SetRdgParallelTranslateEnabled(bool enabled)
{
    SetRdgParallelTranslateEnabledWithOps(enabled, {});
}

void SetRdgUseFrameFence(bool use)
{
    if (g_useFrameFence.exchange(use) != use)
        Log("[rdg] frame fence %s by RdgFrameFence", use ? "allowed" : "not used (buffer defragmentation paused while translating)");
}


#ifdef OPF_SELFTEST
uint8_t* RdgParallelTranslateSite() { return g_site; }
#endif

bool RdgParallelTranslateActive()
{
    const int s = g_state.load();
    return s != kStateStock && s != kStateUnknown;
}

void SetRdgParallelTranslateAllowed(bool allowed)
{
    g_allowed = allowed;
    if (!allowed) SetRdgParallelTranslateEnabled(false);
}

// ---- descriptor heap guard ----
namespace {

// FD3D12SubAllocatedOnlineHeap virtuals (exe+0x7259348 in build 19115871). The disp8 is
// CurrentBlock; all three must agree on it.
//   slot 1 RollOver:        AllocateBlock; return CurrentBlock == nullptr;
//   slot 3 OpenCommandList: if (!CurrentBlock) AllocateBlock;  (tail jump)
//   slot 5 GetTotalSize:    return CurrentBlock ? CurrentBlock->Size : 0;
constexpr char kGetTotalSizePattern[] = "48 8B 41 ?? 48 85 C0 74 04 8B 40 ?? C3 C3";
constexpr char kOpenPattern[] = "48 83 79 ?? 00 0F 84 ?? ?? ?? ?? C3";
constexpr char kRollOverPattern[] = "40 53 48 83 EC 20 48 8B D9 E8 ?? ?? ?? ?? 48 83 7B ?? 00 0F 94 C0 48 83 C4 20 5B C3";
constexpr int kSlotRollOver = 1, kSlotOpen = 3, kSlotGetTotalSize = 5;

using HeapSizeFn = uint32_t (*)(void* heap);
using HeapVoidFn = void (*)(void* heap);

HeapSizeFn g_origGetTotalSize = nullptr;
size_t g_blockOffset = 0;
void** g_heapVtable = nullptr;
std::atomic<uint64_t> g_guardHits{0};

uint32_t GuardedGetTotalSize(void* heap)
{
    if (!*reinterpret_cast<void**>(static_cast<uint8_t*>(heap) + g_blockOffset)) {
        // This context has never opened a command list, so it has no descriptor block yet.
        // Allocate it now, the way OpenCommandList would have (slot 3 of the object's own vtable).
        reinterpret_cast<HeapVoidFn>((*static_cast<void***>(heap))[kSlotOpen])(heap);
        if (g_guardHits.fetch_add(1, std::memory_order_relaxed) == 0)
            Log("[rdg] descriptor heap guard: first fresh command context got its view-heap block early (this used to be the 'Unable to reserve slot' crash)");
    }
    return g_origGetTotalSize(heap);
}

}  // namespace

bool InstallDescriptorHeapGuard()
{
    if (g_heapVtable && g_heapVtable[kSlotGetTotalSize] == reinterpret_cast<void*>(&GuardedGetTotalSize)) return true;
    const GameModule& game = Game();
    const Pattern sizeP = ParsePattern(kGetTotalSizePattern), openP = ParsePattern(kOpenPattern),
                  rollP = ParsePattern(kRollOverPattern);
    const auto candidates = FindAll(game.text, sizeP);
    void** found = nullptr;
    int count = 0;
    for (auto** slot = reinterpret_cast<void**>(game.rdata.begin) + kSlotGetTotalSize;
         slot + 1 <= reinterpret_cast<void**>(game.rdata.end); ++slot) {
        auto* fn = static_cast<uint8_t*>(*slot);
        if (!game.text.Contains(fn) || std::find(candidates.begin(), candidates.end(), fn) == candidates.end()) continue;
        void** vt = slot - kSlotGetTotalSize;
        auto* roll = static_cast<uint8_t*>(vt[kSlotRollOver]);
        auto* open = static_cast<uint8_t*>(vt[kSlotOpen]);
        if (!game.text.Contains(roll) || !game.text.Contains(open)) continue;
        if (!MatchesAt(roll, rollP) || !MatchesAt(open, openP)) continue;
        // Same CurrentBlock offset everywhere, and OpenCommandList's tail call is RollOver's AllocateBlock.
        if (fn[3] != open[3] || fn[3] != roll[17] || RipTarget(open + 5, 2, 6) != RipTarget(roll + 9, 1, 5)) continue;
        found = vt;
        ++count;
    }
    if (count != 1) {
        Log("[rdg] descriptor heap guard: sub-allocated view heap vtable found %d times (expected 1): guard unavailable", count);
        return false;
    }
    auto* origSize = static_cast<uint8_t*>(found[kSlotGetTotalSize]);
    g_blockOffset = origSize[3];
    const HeapSizeFn prevOrig = g_origGetTotalSize;
    g_origGetTotalSize = reinterpret_cast<HeapSizeFn>(origSize);
    const rollback::PatchSite site = rollback::PatchSite::MakePointer(
        &found[kSlotGetTotalSize], reinterpret_cast<void*>(&GuardedGetTotalSize));
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), nullptr, {},
        CurrentLoadStage() == LoadStage::Late, "rdg");
    if (!ro.applied) {
        if (ro.canClearOriginals) g_origGetTotalSize = prevOrig;
        Log("[rdg] descriptor heap guard: vtable write failed (allRestored=%d)", ro.allRestored ? 1 : 0);
        return false;
    }
    g_heapVtable = found;
    Log("[rdg] descriptor heap guard installed: sub-allocated view heap vtable exe+0x%X, CurrentBlock at +0x%zX",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(found) - game.base), g_blockOffset);
    return true;
}

uint64_t DescriptorHeapGuardHits() { return g_guardHits.load(); }

#ifdef OPF_SELFTEST
bool DescriptorHeapGuardInfo(void*** vtable, size_t* blockOffset, void** hook)
{
    if (!g_heapVtable) return false;
    *vtable = g_heapVtable;
    *blockOffset = g_blockOffset;
    *hook = reinterpret_cast<void*>(&GuardedGetTotalSize);
    return true;
}

const char* RdgParallelTranslateTestSwitchHardening()
{
    uint8_t* defragVar = nullptr;
    uint8_t* maxCopyVar = nullptr;
    PoolDefragTestAddresses(&defragVar, &maxCopyVar);
    if (!defragVar) return "rdg switch test: defrag switch not found";

    auto* const testPage = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!testPage) return "rdg switch test: VirtualAlloc failed";
    uint8_t* const testSite = testPage + 64;  // 8-byte aligned

    // Save live globals
    uint8_t* const savedSite = g_site;
    const int savedState = g_state.load();
    const bool savedAllowed = g_allowed.load();
    const ULONGLONG savedOffSince = g_offSinceMs.load();
    const bool savedUseFence = g_useFrameFence.load();
    const int32_t savedDefragVal = *reinterpret_cast<int32_t*>(defragVar);
    const bool savedFenceReady = FrameFenceReady();

    struct SwitchMock {
        bool failInitialSiteProt = false;
        bool failRepairProt = false;
        bool failAllFlush = false;
        int failFlushMask = 0;  // bit (flushCallIdx): 1=fail
        int flushCalls = 0;
        int protCalls = 0;
    };
    static SwitchMock* s_sm = nullptr;
    auto siteProtFn = +[](void* a, size_t sz, DWORD* old) -> BOOL {
        if (s_sm && s_sm->failInitialSiteProt) return FALSE;
        return VirtualProtect(a, sz, PAGE_EXECUTE_READWRITE, old);
    };
    auto protFn = +[](void* a, size_t sz, DWORD p, DWORD* old) -> BOOL {
        if (s_sm) {
            const int idx = s_sm->protCalls++;
            // In CommitSingleSiteAtomic: call 0 is forward restore; call 1 is TryRestoreOwnedAtomicFull's RWX request.
            if (s_sm->failRepairProt && idx == 1 && p == PAGE_EXECUTE_READWRITE) return FALSE;
        }
        return VirtualProtect(a, sz, p, old);
    };
    auto flushFn = +[](HANDLE proc, const void* a, size_t sz) -> BOOL {
        if (s_sm) {
            if (s_sm->failAllFlush) return FALSE;
            const int idx = s_sm->flushCalls++;
            if ((s_sm->failFlushMask & (1 << idx)) != 0) return FALSE;
        }
        return FlushInstructionCache(proc, a, sz);
    };
    rollback::RollbackOps ops{};
    ops.codeSiteProtect = siteProtFn;
    ops.protectMem = protFn;
    ops.flushCache = flushFn;

    const char* fail = nullptr;
    g_site = testSite;
    g_allowed.store(true);
    g_useFrameFence.store(false);
    SetFrameFence(false);

    // Ensure defrag pause has been active >= 250 ms for the enable-transition tests.
    *reinterpret_cast<int32_t*>(defragVar) = 1;
    SetPoolDefragPaused(true);
    Sleep(300);

    // 1. Forward CAS succeeds (writes kForced), flush fails, repair RWX protect fails -> kForced survives in memory.
    //    State MUST reconcile to kStateForced (RdgParallelTranslateActive()==true), defrag stays paused.
    //    A later disable with EXPIRED g_offSinceMs MUST NOT skip the write or drop safeguards: it restores kOriginal,
    //    starts a fresh grace period (keeping defrag paused), and releases defrag only after the grace period elapses.
    {
        memcpy(testSite, kOriginal, 4);
        g_state.store(kStateStock);
        g_offSinceMs.store(0);  // expired prior timestamp
        SwitchMock m{};
        m.failFlushMask = 1;    // forward flush fails
        m.failRepairProt = true;  // repair RWX protect fails -> kForced left intact
        s_sm = &m;
        SetRdgParallelTranslateEnabledWithOps(true, ops);
        s_sm = nullptr;
        if (memcmp(testSite, kForced, 4) != 0 || !RdgParallelTranslateActive() ||
            g_state.load() != kStateForced || *reinterpret_cast<int32_t*>(defragVar) != 0 || g_offSinceMs.load() != 0) {
            fail = "rdg switch test 1a: failed enable leaving kForced must reconcile to forced and keep defrag paused";
        }

        // Now disable with expired g_offSinceMs=0 and working ops -> MUST retry kForced->kOriginal and start fresh grace!
        if (!fail) {
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (memcmp(testSite, kOriginal, 4) != 0 || RdgParallelTranslateActive() ||
                g_state.load() != kStateStock || *reinterpret_cast<int32_t*>(defragVar) != 0 ||
                g_offSinceMs.load() == 0) {
                fail = "rdg switch test 1b: disable after surviving kForced must restore kOriginal and keep defrag paused for grace";
            }
        }

        // After grace period (>1000 ms) elapses, disable releases defrag cleanly.
        if (!fail) {
            g_offSinceMs.store(GetTickCount64() - 1500);
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (*reinterpret_cast<int32_t*>(defragVar) != 1 || RdgParallelTranslateActive()) {
                fail = "rdg switch test 1c: defrag must resume after verified stock transition and grace period";
            }
        }
    }

    // Helper to arm FrameFenceReady()==true via one real BeginFrame on a valid fake immediate command list.
    struct FakeFenceEvt {
        uint64_t head;
        uint8_t pad[0x30];
        int32_t refs;
        uint32_t pad2;
    };
    static FakeFenceEvt s_evt{};
    auto fakeFenceFn = +[](void*, void** out, bool) -> void** {
        s_evt.head = (1ull << 26);  // already completed
        s_evt.refs = 2;
        *out = &s_evt;
        return out;
    };
    auto fakeRecycleFn = +[](void*) {};
    auto armReadyFence = [&](const FrameFenceInfoOut& ff) -> bool {
        s_evt = {};
        g_useFrameFence.store(true);
        SetFrameFence(false);
        SetFrameFence(true);
        alignas(16) uint8_t dummyList[0x300]{};
        alignas(16) uint8_t dummyStack[0x200]{};
        void* link = nullptr;
        void* pTop = dummyStack;
        void* pEnd = dummyStack + sizeof dummyStack;
        void* pLink = &link;
        memcpy(dummyList + 0x98, &pTop, sizeof pTop);
        memcpy(dummyList + 0xA0, &pEnd, sizeof pEnd);
        memcpy(dummyList + 0x08, &pLink, sizeof pLink);
        if (ff.rhiThreadFlag) *ff.rhiThreadFlag = 1;
        reinterpret_cast<void (*)(void*)>(ff.beginFrame)(dummyList);
        SetFrameFence(true);
        return FrameFenceReady();
    };

    // 2. Frame-fence safeguard version: when RdgFrameFence is on and FrameFenceReady()==true (so defrag is NOT paused),
    //    surviving kForced MUST keep FrameFenceReady()==true across a subsequent disable with expired g_offSinceMs,
    //    and drop the fence ONLY after verified kForced->kOriginal restoration + 1 s grace period!
    if (!fail) {
        FrameFenceInfoOut ff{};
        if (!FrameFenceAvailable() || !FrameFenceInfo(&ff) || !ff.beginFrame || !ff.threadFence || !ff.recycle) {
            fail = "rdg switch test 2: frame fence prerequisites unavailable";
        } else {
            uint8_t* const prevTf = ff.threadFence;
            uint8_t* const prevRec = ff.recycle;
            FrameFenceTestFakes(reinterpret_cast<void*>(fakeFenceFn), reinterpret_cast<void*>(fakeRecycleFn));

            const bool armed = armReadyFence(ff);
            *reinterpret_cast<int32_t*>(defragVar) = 1;
            SetPoolDefragPaused(false);
            memcpy(testSite, kOriginal, 4);
            g_state.store(kStateStock);
            g_offSinceMs.store(0);

            if (!armed) {
                fail = "rdg switch test 2: failed to arm FrameFenceReady for fence safeguard test";
            } else {
                // Enable: forward CAS writes kForced, flush fails, repair RWX fails -> kForced survives with fence READY and defrag running
                SwitchMock m{};
                m.failFlushMask = 1;
                m.failRepairProt = true;
                s_sm = &m;
                SetRdgParallelTranslateEnabledWithOps(true, ops);
                s_sm = nullptr;
                if (memcmp(testSite, kForced, 4) != 0 || !RdgParallelTranslateActive() ||
                    g_state.load() != kStateForced || !FrameFenceReady()) {
                    fail = "rdg switch test 2a: surviving kForced under frame fence must stay active and keep FrameFenceReady";
                }

                // Disable with EXPIRED g_offSinceMs=0 and failing initial protect -> MUST NOT drop fence!
                if (!fail) {
                    SwitchMock mFailOff{};
                    mFailOff.failInitialSiteProt = true;
                    s_sm = &mFailOff;
                    SetRdgParallelTranslateEnabledWithOps(false, ops);
                    s_sm = nullptr;
                    if (memcmp(testSite, kForced, 4) != 0 || !RdgParallelTranslateActive() || !FrameFenceReady()) {
                        fail = "rdg switch test 2b: failed disable with expired grace must NOT drop FrameFenceReady while kForced survives";
                    }
                }

                // Clean disable -> restores kOriginal, starts fresh grace, keeps FrameFenceReady during grace
                if (!fail) {
                    SwitchMock clean{};
                    s_sm = &clean;
                    SetRdgParallelTranslateEnabledWithOps(false, ops);
                    s_sm = nullptr;
                    if (memcmp(testSite, kOriginal, 4) != 0 || RdgParallelTranslateActive() ||
                        !FrameFenceReady() || g_offSinceMs.load() == 0) {
                        fail = "rdg switch test 2c: clean disable must restore kOriginal and keep FrameFenceReady for grace period";
                    }
                }

                // After grace period expires -> FrameFenceReady turns off cleanly
                if (!fail) {
                    g_offSinceMs.store(GetTickCount64() - 1500);
                    SwitchMock clean{};
                    s_sm = &clean;
                    SetRdgParallelTranslateEnabledWithOps(false, ops);
                    s_sm = nullptr;
                    if (FrameFenceReady()) {
                        fail = "rdg switch test 2d: FrameFenceReady must turn off after verified stock transition and grace period";
                    }
                }
            }

            FrameFenceTestFakes(prevTf, prevRec);
            g_useFrameFence.store(false);
            SetFrameFence(false);
        }
    }

    // 3. Reverse direction: disable CAS succeeds writing kOriginal, forward flush fails, repair fails ->
    //    kOriginal is in memory UNSYNCED (kStateStockUnsynced). Safeguards MUST stay active and grace MUST NOT start
    //    until a retry succeeds in flushing the instruction cache!
    if (!fail) {
        *reinterpret_cast<int32_t*>(defragVar) = 1;
        SetPoolDefragPaused(true);
        Sleep(300);
        memcpy(testSite, kForced, 4);
        g_state.store(kStateForced);
        g_offSinceMs.store(0);
        SwitchMock m{};
        m.failFlushMask = 1;      // forward disable flush fails
        m.failRepairProt = true;  // repair RWX fails -> kOriginal stays in memory unsynced
        s_sm = &m;
        SetRdgParallelTranslateEnabledWithOps(false, ops);
        s_sm = nullptr;
        if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStockUnsynced ||
            !RdgParallelTranslateActive() || *reinterpret_cast<int32_t*>(defragVar) != 0 || g_offSinceMs.load() != 0) {
            fail = "rdg switch test 3a: disable with failed flush must enter unsynced state and keep defrag paused without starting grace";
        }
        // Retry disable while flush STILL fails -> must remain unsynced with defrag paused
        if (!fail) {
            SwitchMock m2{};
            m2.failAllFlush = true;
            s_sm = &m2;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (g_state.load() != kStateStockUnsynced || !RdgParallelTranslateActive() ||
                *reinterpret_cast<int32_t*>(defragVar) != 0 || g_offSinceMs.load() != 0) {
                fail = "rdg switch test 3b: retry with persistent flush failure must keep unsynced state and safeguards";
            }
        }
        // Retry disable with working flush -> syncs cache, transitions to kStateStock, starts grace, then releases after grace
        if (!fail) {
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (g_state.load() != kStateStock || RdgParallelTranslateActive() ||
                *reinterpret_cast<int32_t*>(defragVar) != 0 || g_offSinceMs.load() == 0 || clean.flushCalls != 1) {
                fail = "rdg switch test 3c: retry with working flush must transition to stock and start grace";
            }
        }
        if (!fail) {
            g_offSinceMs.store(GetTickCount64() - 1500);
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (*reinterpret_cast<int32_t*>(defragVar) != 1) {
                fail = "rdg switch test 3d: defrag must resume once grace expires after cache sync";
            }
        }
    }

    // 4. Forward CAS succeeds, forward flush fails, repair reverse CAS restores kOriginal, BUT repair's OWN flush fails ->
    //    kStateStockUnsynced. A subsequent re-enable that fails BEFORE CAS (failInitialSiteProt) MUST preserve
    //    kStateStockUnsynced and keep safeguards active across a later disable with expired grace and failed flush,
    //    releasing ONLY after one verified cache sync + fresh grace expiry. Verified with pause-only AND ready-fence!
    if (!fail) {
        // 4A. Defrag pause as sole guard
        *reinterpret_cast<int32_t*>(defragVar) = 1;
        SetPoolDefragPaused(true);
        Sleep(300);
        memcpy(testSite, kOriginal, 4);
        g_state.store(kStateStock);
        g_offSinceMs.store(0);
        SwitchMock m{};
        m.failFlushMask = 3;  // BOTH forward flush (bit 0) AND repair flush (bit 1) fail!
        s_sm = &m;
        SetRdgParallelTranslateEnabledWithOps(true, ops);
        s_sm = nullptr;
        if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStockUnsynced ||
            !RdgParallelTranslateActive() || *reinterpret_cast<int32_t*>(defragVar) != 0 || g_offSinceMs.load() != 0) {
            fail = "rdg switch test 4a: enable whose reverse CAS restored stock with failed cleanup must hold unsynced safeguards";
        }
        // Re-enable with failInitialSiteProt (zero publications): MUST keep kStateStockUnsynced, active=true, g_offSinceMs=0, pause held!
        if (!fail) {
            SwitchMock mRetry{};
            mRetry.failInitialSiteProt = true;
            s_sm = &mRetry;
            SetRdgParallelTranslateEnabledWithOps(true, ops);
            s_sm = nullptr;
            if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStockUnsynced ||
                !RdgParallelTranslateActive() || *reinterpret_cast<int32_t*>(defragVar) != 0 || g_offSinceMs.load() != 0) {
                fail = "rdg switch test 4b: failed pre-CAS re-enable from unsynced stock must preserve unsynced state and defrag pause";
            }
        }
        // Disable with failAllFlush and expired timestamp: MUST stay unsynced, active=true, pause held, g_offSinceMs=0!
        if (!fail) {
            SwitchMock mFailOff{};
            mFailOff.failAllFlush = true;
            s_sm = &mFailOff;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStockUnsynced ||
                !RdgParallelTranslateActive() || *reinterpret_cast<int32_t*>(defragVar) != 0 || g_offSinceMs.load() != 0) {
                fail = "rdg switch test 4c: disable with failed flush after unsynced re-enable must keep defrag paused";
            }
        }
        // Disable with working flush: syncs cache, starts fresh grace, keeps defrag paused during grace
        if (!fail) {
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStock || RdgParallelTranslateActive() ||
                clean.flushCalls != 1 || g_offSinceMs.load() == 0 || *reinterpret_cast<int32_t*>(defragVar) != 0) {
                fail = "rdg switch test 4d: disable retry must sync cache and hold defrag pause for fresh grace";
            }
        }
        // Release defrag ONLY after fresh grace expires
        if (!fail) {
            g_offSinceMs.store(GetTickCount64() - 1500);
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (*reinterpret_cast<int32_t*>(defragVar) != 1 || RdgParallelTranslateActive()) {
                fail = "rdg switch test 4e: defrag must resume only after fresh grace expiry";
            }
        }
    }

    // 4B. Same unsynced -> failed pre-CAS re-enable -> disable sequence with a ready frame fence as sole guard
    if (!fail) {
        FrameFenceInfoOut ff{};
        if (!FrameFenceAvailable() || !FrameFenceInfo(&ff) || !ff.beginFrame || !ff.threadFence || !ff.recycle) {
            fail = "rdg switch test 4f: frame fence prerequisites unavailable";
        } else {
            uint8_t* const prevTf = ff.threadFence;
            uint8_t* const prevRec = ff.recycle;
            FrameFenceTestFakes(reinterpret_cast<void*>(fakeFenceFn), reinterpret_cast<void*>(fakeRecycleFn));

            const bool armed = armReadyFence(ff);
            *reinterpret_cast<int32_t*>(defragVar) = 1;
            SetPoolDefragPaused(false);
            memcpy(testSite, kOriginal, 4);
            g_state.store(kStateStock);
            g_offSinceMs.store(0);

            if (!armed) {
                fail = "rdg switch test 4f: failed to arm FrameFenceReady";
            } else {
                // Enable with both forward & repair flushes failing -> kStateStockUnsynced with ready fence and defrag running
                SwitchMock m{};
                m.failFlushMask = 3;
                s_sm = &m;
                SetRdgParallelTranslateEnabledWithOps(true, ops);
                s_sm = nullptr;
                if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStockUnsynced ||
                    !RdgParallelTranslateActive() || !FrameFenceReady() || g_offSinceMs.load() != 0 ||
                    *reinterpret_cast<int32_t*>(defragVar) != 1) {
                    fail = "rdg switch test 4f: unsynced rollback under ready fence must hold fence and unsynced state";
                }
                // Re-enable with failInitialSiteProt -> MUST preserve kStateStockUnsynced, active=true, ready fence, unchanged timestamp
                if (!fail) {
                    SwitchMock mRetry{};
                    mRetry.failInitialSiteProt = true;
                    s_sm = &mRetry;
                    SetRdgParallelTranslateEnabledWithOps(true, ops);
                    s_sm = nullptr;
                    if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStockUnsynced ||
                        !RdgParallelTranslateActive() || !FrameFenceReady() || g_offSinceMs.load() != 0) {
                        fail = "rdg switch test 4g: failed pre-CAS re-enable under ready fence must preserve unsynced state and fence";
                    }
                }
                // Disable with failAllFlush and expired timestamp -> MUST NOT drop ready fence!
                if (!fail) {
                    SwitchMock mFailOff{};
                    mFailOff.failAllFlush = true;
                    s_sm = &mFailOff;
                    SetRdgParallelTranslateEnabledWithOps(false, ops);
                    s_sm = nullptr;
                    if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStockUnsynced ||
                        !RdgParallelTranslateActive() || !FrameFenceReady() || g_offSinceMs.load() != 0) {
                        fail = "rdg switch test 4h: disable with failed flush under ready fence must NOT drop fence";
                    }
                }
                // Disable with working flush -> syncs cache, starts fresh grace, keeps ready fence during grace
                if (!fail) {
                    SwitchMock clean{};
                    s_sm = &clean;
                    SetRdgParallelTranslateEnabledWithOps(false, ops);
                    s_sm = nullptr;
                    if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStock || RdgParallelTranslateActive() ||
                        clean.flushCalls != 1 || g_offSinceMs.load() == 0 || !FrameFenceReady()) {
                        fail = "rdg switch test 4i: working sync under ready fence must start fresh grace and keep fence";
                    }
                }
                // Release fence ONLY after fresh grace expiry
                if (!fail) {
                    g_offSinceMs.store(GetTickCount64() - 1500);
                    SwitchMock clean{};
                    s_sm = &clean;
                    SetRdgParallelTranslateEnabledWithOps(false, ops);
                    s_sm = nullptr;
                    if (FrameFenceReady() || RdgParallelTranslateActive()) {
                        fail = "rdg switch test 4j: ready fence must turn off only after fresh grace expiry";
                    }
                }
            }

            FrameFenceTestFakes(prevTf, prevRec);
            g_useFrameFence.store(false);
            SetFrameFence(false);
        }
    }

    // 4C. Verified full rollback after actual publication (forward flush fails, repair CAS + repair flush SUCCEED) ->
    //     establishes synchronized stock AND records a fresh grace timestamp so safeguards stay held for a full grace period.
    if (!fail) {
        *reinterpret_cast<int32_t*>(defragVar) = 1;
        SetPoolDefragPaused(true);
        Sleep(300);
        memcpy(testSite, kOriginal, 4);
        g_state.store(kStateStock);
        g_offSinceMs.store(0);
        SwitchMock m{};
        m.failFlushMask = 1;  // forward flush (bit 0) fails; repair flush (bit 1) succeeds -> allRestored=true
        s_sm = &m;
        SetRdgParallelTranslateEnabledWithOps(true, ops);
        s_sm = nullptr;
        if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStock || RdgParallelTranslateActive() ||
            g_offSinceMs.load() == 0 || *reinterpret_cast<int32_t*>(defragVar) != 0) {
            fail = "rdg switch test 4k: full rollback after publication must sync stock and record fresh grace";
        }
        if (!fail) {
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (*reinterpret_cast<int32_t*>(defragVar) != 0) {
                fail = "rdg switch test 4l: immediate disable after full rollback must keep defrag paused during fresh grace";
            }
        }
        if (!fail) {
            g_offSinceMs.store(GetTickCount64() - 1500);
            SwitchMock clean{};
            s_sm = &clean;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (*reinterpret_cast<int32_t*>(defragVar) != 1) {
                fail = "rdg switch test 4m: defrag must resume after full-rollback grace expires";
            }
        }
    }

    // 5. Control: failed enable BEFORE CAS starting from synchronized stock stays stock (not treated as active);
    //    foreign bytes are never overwritten and preserve safeguards.
    if (!fail) {
        *reinterpret_cast<int32_t*>(defragVar) = 1;
        SetPoolDefragPaused(true);
        Sleep(300);
        memcpy(testSite, kOriginal, 4);
        g_state.store(kStateStock);
        const ULONGLONG expiredTs = GetTickCount64() - 1500;
        g_offSinceMs.store(expiredTs);
        SwitchMock m{};
        m.failInitialSiteProt = true;
        s_sm = &m;
        SetRdgParallelTranslateEnabledWithOps(true, ops);
        s_sm = nullptr;
        if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStock ||
            RdgParallelTranslateActive() || g_offSinceMs.load() != expiredTs) {
            fail = "rdg switch test 5a: failed enable before CAS from synced stock must remain stock with unchanged timestamp";
        }
        // Foreign bytes: never overwritten, safeguards preserved
        if (!fail) {
            const uint8_t foreign[4] = {0x90, 0x90, 0x90, 0x90};
            memcpy(testSite, foreign, 4);
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            if (memcmp(testSite, foreign, 4) != 0 || g_state.load() != kStateUncertain ||
                !RdgParallelTranslateActive() || *reinterpret_cast<int32_t*>(defragVar) != 0) {
                fail = "rdg switch test 5b: foreign site bytes must not be overwritten and must keep safeguards active";
            }
        }
    }

    // 6. Interrupted defrag pause (engine writes 2 after first pause has aged):
    //    Re-pausing MUST restart the 250 ms timer and preserve 2 for final restoration; live nonzero switch MUST reject
    //    PoolDefragPausedFor(250). Verified for: (6A) enable without ready fence, (6B) handoff from ready fence staying
    //    enabled, and (6C) handoff from ready fence with clean disable + fresh 1 s grace.
    if (!fail) {
        // 6A. Enable from stock without ready fence
        g_useFrameFence.store(false);
        SetFrameFence(false);
        SetPoolDefragPaused(false);
        *reinterpret_cast<int32_t*>(defragVar) = 1;
        memcpy(testSite, kOriginal, 4);
        g_state.store(kStateStock);
        g_offSinceMs.store(0);
        SwitchMock clean{};
        s_sm = &clean;
        SetRdgParallelTranslateEnabledWithOps(true, ops);
        s_sm = nullptr;
        if (*reinterpret_cast<int32_t*>(defragVar) != 0 || memcmp(testSite, kOriginal, 4) != 0 ||
            g_state.load() != kStateStock) {
            fail = "rdg switch test 6a: initial enable without fence must pause defrag and defer write";
        }
        if (!fail) {
            Sleep(300);  // first pause has aged >= 250 ms
            if (!PoolDefragPausedFor(250)) {
                fail = "rdg switch test 6a: expected initial uninterrupted pause to mature";
            }
        }
        if (!fail) {
            *reinterpret_cast<int32_t*>(defragVar) = 2;  // engine re-enables defrag from settings
            if (PoolDefragPausedFor(250)) {
                fail = "rdg switch test 6a: live nonzero defrag switch must reject PoolDefragPausedFor(250)";
            }
        }
        if (!fail) {
            SwitchMock clean2{};
            s_sm = &clean2;
            SetRdgParallelTranslateEnabledWithOps(true, ops);
            s_sm = nullptr;
            if (*reinterpret_cast<int32_t*>(defragVar) != 0 || memcmp(testSite, kOriginal, 4) != 0 ||
                g_state.load() != kStateStock || RdgParallelTranslateActive() || PoolDefragPausedFor(250)) {
                fail = "rdg switch test 6a: re-pausing after engine write must restart 250 ms timer and keep stock unmodified";
            }
        }
        if (!fail) {
            Sleep(300);  // new uninterrupted 250 ms pause
            SwitchMock clean3{};
            s_sm = &clean3;
            SetRdgParallelTranslateEnabledWithOps(true, ops);
            s_sm = nullptr;
            if (memcmp(testSite, kForced, 4) != 0 || g_state.load() != kStateForced || !RdgParallelTranslateActive() ||
                *reinterpret_cast<int32_t*>(defragVar) != 0) {
                fail = "rdg switch test 6a: uninterrupted 250 ms after re-pause must allow forced enable";
            }
        }
        if (!fail) {
            SwitchMock clean4{};
            s_sm = &clean4;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            g_offSinceMs.store(GetTickCount64() - 1500);
            SwitchMock clean5{};
            s_sm = &clean5;
            SetRdgParallelTranslateEnabledWithOps(false, ops);
            s_sm = nullptr;
            if (memcmp(testSite, kOriginal, 4) != 0 || *reinterpret_cast<int32_t*>(defragVar) != 2) {
                fail = "rdg switch test 6a: final restoration after interrupted pause must return 2";
            }
        }
    }

    if (!fail) {
        // 6B & 6C. Interrupted handoff from a ready frame fence (staying enabled, and clean disable with fresh grace)
        FrameFenceInfoOut ff{};
        if (!FrameFenceAvailable() || !FrameFenceInfo(&ff) || !ff.beginFrame || !ff.threadFence || !ff.recycle) {
            fail = "rdg switch test 6b: frame fence prerequisites unavailable";
        } else {
            uint8_t* const prevTf = ff.threadFence;
            uint8_t* const prevRec = ff.recycle;
            FrameFenceTestFakes(reinterpret_cast<void*>(fakeFenceFn), reinterpret_cast<void*>(fakeRecycleFn));

            // 6B. Handoff from ready fence while keeping translation requested
            SetPoolDefragPaused(false);
            *reinterpret_cast<int32_t*>(defragVar) = 1;
            memcpy(testSite, kForced, 4);
            g_state.store(kStateForced);
            g_offSinceMs.store(0);
            if (!armReadyFence(ff)) {
                fail = "rdg switch test 6b: failed to arm FrameFenceReady";
            }
            if (!fail) {
                SetRdgUseFrameFence(false);
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(true, ops);
                s_sm = nullptr;
                if (*reinterpret_cast<int32_t*>(defragVar) != 0 || !FrameFenceReady()) {
                    fail = "rdg switch test 6b: first handoff call must start pause and keep fence ready";
                }
            }
            if (!fail) {
                Sleep(300);  // first pause ages >= 250 ms
                *reinterpret_cast<int32_t*>(defragVar) = 2;
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(true, ops);
                s_sm = nullptr;
                if (*reinterpret_cast<int32_t*>(defragVar) != 0 || !FrameFenceReady() ||
                    memcmp(testSite, kForced, 4) != 0 || PoolDefragPausedFor(250)) {
                    fail = "rdg switch test 6b: interrupted handoff must re-pause and keep ready fence on";
                }
            }
            if (!fail) {
                Sleep(300);  // new uninterrupted 250 ms pause
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(true, ops);
                s_sm = nullptr;
                if (FrameFenceReady() || *reinterpret_cast<int32_t*>(defragVar) != 0 ||
                    memcmp(testSite, kForced, 4) != 0) {
                    fail = "rdg switch test 6b: uninterrupted 250 ms after re-pause must allow fence drop";
                }
            }
            if (!fail) {
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(false, ops);
                s_sm = nullptr;
                g_offSinceMs.store(GetTickCount64() - 1500);
                SwitchMock clean2{};
                s_sm = &clean2;
                SetRdgParallelTranslateEnabledWithOps(false, ops);
                s_sm = nullptr;
                if (*reinterpret_cast<int32_t*>(defragVar) != 2 || memcmp(testSite, kOriginal, 4) != 0) {
                    fail = "rdg switch test 6b: final restoration after fence handoff must return 2";
                }
            }

            // 6C. Interrupted handoff from ready fence where second call cleanly disables with fresh 1 s grace
            if (!fail) {
                SetPoolDefragPaused(false);
                *reinterpret_cast<int32_t*>(defragVar) = 1;
                memcpy(testSite, kForced, 4);
                g_state.store(kStateForced);
                g_offSinceMs.store(0);
                if (!armReadyFence(ff)) {
                    fail = "rdg switch test 6c: failed to arm FrameFenceReady";
                }
            }
            if (!fail) {
                SetRdgUseFrameFence(false);
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(true, ops);
                s_sm = nullptr;
                if (*reinterpret_cast<int32_t*>(defragVar) != 0 || !FrameFenceReady()) {
                    fail = "rdg switch test 6c: initial handoff call must start pause and keep fence ready";
                }
            }
            if (!fail) {
                Sleep(300);  // first pause ages >= 250 ms
                *reinterpret_cast<int32_t*>(defragVar) = 2;
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(false, ops);
                s_sm = nullptr;
                if (memcmp(testSite, kOriginal, 4) != 0 || g_state.load() != kStateStock ||
                    g_offSinceMs.load() == 0 || *reinterpret_cast<int32_t*>(defragVar) != 0 ||
                    !FrameFenceReady() || PoolDefragPausedFor(250)) {
                    fail = "rdg switch test 6c: clean disable after interrupted pause must start fresh grace, re-pause, and keep ready fence on";
                }
            }
            if (!fail) {
                Sleep(300);  // new uninterrupted 250 ms pause while 1 s grace is still active
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(false, ops);
                s_sm = nullptr;
                if (FrameFenceReady() || *reinterpret_cast<int32_t*>(defragVar) != 0) {
                    fail = "rdg switch test 6c: uninterrupted 250 ms pause must drop fence while keeping defrag paused for grace";
                }
            }
            if (!fail) {
                g_offSinceMs.store(GetTickCount64() - 1500);
                SwitchMock clean{};
                s_sm = &clean;
                SetRdgParallelTranslateEnabledWithOps(false, ops);
                s_sm = nullptr;
                if (*reinterpret_cast<int32_t*>(defragVar) != 2 || FrameFenceReady() || RdgParallelTranslateActive()) {
                    fail = "rdg switch test 6c: final restoration after grace expiry must return 2";
                }
            }

            FrameFenceTestFakes(prevTf, prevRec);
            g_useFrameFence.store(false);
            SetFrameFence(false);
        }
    }

    VirtualFree(testPage, 0, MEM_RELEASE);

    // Restore live globals
    g_site = savedSite;
    g_state.store(savedState);
    g_allowed.store(savedAllowed);
    g_offSinceMs.store(savedOffSince);
    g_useFrameFence.store(savedUseFence);
    SetPoolDefragPaused(false);
    *reinterpret_cast<int32_t*>(defragVar) = savedDefragVal;
    SetFrameFence(savedFenceReady);
    return fail;
}
#endif

}  // namespace opf
