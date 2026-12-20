// EndPlayDelegateFast:
// O(1) indexed immediate removal for the four UVPhysicsControllerComponent::EndPlay delegate unbinds
// (build 19115871 exe+0x4880A80 -> TMulticastDelegateBase::RemoveDelegateInstance exe+0xE01FC0):
//   - AltarGameModeBase + 0x348 / + 0x360
//   - [VAltarGameInstance + 0x298] + 0x48 / + 0x30
//
// Stock UE 5.3 RemoveDelegateInstance does two O(N) virtual-dispatch passes over the entire invocation
// list (first searching for Handle via GetHandle(), then scanning every entry with IsCompactable()).
// During heavy streaming or dense world traversal, these 4 lists hold thousands of pre-placed physics
// components, driving per-actor EndPlay cost up to 0.33 ms/actor (16 ms single-actor spikes) and
// saturating World Partition level removal behind the 1.0 ms RemoveFromWorld budget.
//
// All four bound lambda vtables share IsSafeToExecute() == true (mov al,1; ret) and IsCompactable() == false,
// so the second full scan can never compact any other element when the list holds only verified lambdas.
// We maintain a fail-closed per-list shadow index (handle -> array index) with exact mutation checks:
//   - Only runs fast path when LockCount == 0, Data pointer matches, Num >= expectedNum, and
//     CompactionThreshold == expectedThreshold - (Num - expectedNum) (proving pure tail appends with
//     no intermediate compaction or external removal).
//   - Verifies every entry's vtable methods at runtime by machine-code signature (100% RVA-independent):
//     IsCompactable == !IsSafeToExecute, IsSafeToExecute == true, GetHandle == [this+0x10].
//   - Performs the exact stock unbind (vt[0](inst,0) + ResizeAllocation(0,0,16) + size=0), exact stock
//     RemoveAtSwapImpl(list, idx, 1, true), and exact stock CompactionThreshold + Shrink tail.
//   - Falls back cleanly to stock RemoveDelegateInstance on any lock, unknown vtable, duplicate handle,
//     miss, or unexpected mutation, and self-heals on the next unlocked clean scan.
//
// 100% bit-for-bit order-identical and memory-identical to stock; zero INI knobs; GPU/CPU universal.
#include "common.h"
#include "../core/rollback_safe.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace opf {
namespace {

struct FDelegateSlot {
    uint8_t* inst;
    int32_t size;
    int32_t pad;
};
static_assert(sizeof(FDelegateSlot) == 0x10, "FDelegateSlot size");

struct FMulticastDelegateList {
    FDelegateSlot* data;
    int32_t num;
    int32_t max;
    int32_t compactionThreshold;
    int32_t lockCount;
};
static_assert(sizeof(FMulticastDelegateList) == 0x18, "FMulticastDelegateList size");

using RemoveDelFn = uint8_t (*)(void* list, uint64_t handle);
using DtorFn = void (*)(void* inst, uint32_t flags);
using ResizeSlotFn = void (*)(void* slot, int32_t prevNum, int32_t newMax, uint32_t elemSize);
using RemoveAtSwapFn = void (*)(void* list, int32_t index, int32_t count, uint8_t allowShrinking);
using ShrinkFn = void (*)(void* list);

// UVPhysicsControllerComponent::EndPlay (exe+0x4880AFD and exe+0x4880BA0):
constexpr char kEndPlayDel12[] =
    "48 8B 95 A0 04 00 00 48 89 7C 24 60 48 85 D2 74 0C 48 8D 8B 48 03 00 00 E8 ?? ?? ?? ?? "
    "48 8B 95 A8 04 00 00 48 85 D2 74 0C 48 8D 8B 60 03 00 00 E8 ?? ?? ?? ??";
constexpr size_t kCall0Off = 0x18, kCall1Off = 0x30;

constexpr char kEndPlayDel34[] =
    "48 8B 95 B0 04 00 00 48 85 D2 74 10 48 8B 8B 98 02 00 00 48 83 C1 48 E8 ?? ?? ?? ?? "
    "48 8B 95 B8 04 00 00 48 85 D2 74 10 48 8B 8B 98 02 00 00 48 83 C1 30 E8 ?? ?? ?? ??";
constexpr size_t kCall2Off = 0x17, kCall3Off = 0x33;

// Stock RemoveDelegateInstance (exe+0xE01FC0) shape checks for extracting its exact internal helpers:
constexpr char kRemoveEntry[] = "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 41 56 41 57 48 83 EC 20";
constexpr char kResizeSlotSeq[] = "41 B9 10 00 00 00 45 33 C0 33 D2 49 8B CE E8";
constexpr size_t kResizeSlotAt = 0x8F, kResizeSlotCallOff = 0x9D;
constexpr char kRemoveAtSwapSeq[] = "41 B1 01 41 B8 01 00 00 00 8B D6 48 8B CF E8";
constexpr size_t kRemoveAtSwapAt = 0xE5, kRemoveAtSwapCallOff = 0xF3;
constexpr char kShrinkSeq[] = "39 57 0C 74 08 48 8B CF E8";
constexpr size_t kShrinkAt = 0x113, kShrinkCallOff = 0x11B;

// Machine-code signatures of the verified non-compactable lambda vtable methods:
//   +0x28 IsCompactable:   sub rsp,28h; mov rax,[rcx]; call [rax+30h]; test al,al; sete al; add rsp,28h; ret
//   +0x30 IsSafeToExecute: mov al,1; ret
//   +0x38 GetHandle:       mov rax,[rcx+10h]; mov [rdx],rax; mov rax,rdx; ret
constexpr uint8_t kSigCompactable[] = {0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x30,
                                       0x84, 0xC0, 0x0F, 0x94, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3};
constexpr uint8_t kSigSafeTrue[] = {0xB0, 0x01, 0xC3};
constexpr uint8_t kSigGetHandle[] = {0x48, 0x8B, 0x41, 0x10, 0x48, 0x89, 0x02, 0x48, 0x8B, 0xC2, 0xC3};

RemoveDelFn g_origRemove = nullptr;
ResizeSlotFn g_resizeSlot = nullptr;
RemoveAtSwapFn g_removeAtSwap = nullptr;
ShrinkFn g_shrink = nullptr;
const uint8_t* g_textBegin = nullptr;
const uint8_t* g_textEnd = nullptr;
const uint8_t* g_rdataBegin = nullptr;
const uint8_t* g_rdataEnd = nullptr;
bool g_installed = false;

// Small verified-vtable cache (only 4 lambda vtables exist on these lists).
constexpr int kMaxVtables = 16;
const void* g_goodVt[kMaxVtables] = {};
int g_goodVtCount = 0;

bool IsVerifiedLambdaVtable(const void* vtPtr)
{
    if (!vtPtr) return false;
    for (int i = 0; i < g_goodVtCount; ++i) {
        if (g_goodVt[i] == vtPtr) return true;
    }
    const auto* const raw = static_cast<const uint8_t*>(vtPtr);
    if (raw < g_rdataBegin || raw + 0x40 > g_rdataEnd) return false;
    const auto* const vt = reinterpret_cast<const uint8_t* const*>(vtPtr);
    const uint8_t* const fnDtor = vt[0];
    const uint8_t* const fnCompact = vt[5];  // +0x28
    const uint8_t* const fnSafe = vt[6];     // +0x30
    const uint8_t* const fnHandle = vt[7];   // +0x38
    if (fnDtor < g_textBegin || fnDtor + 8 > g_textEnd) return false;
    if (fnCompact < g_textBegin || fnCompact + sizeof(kSigCompactable) > g_textEnd) return false;
    if (fnSafe < g_textBegin || fnSafe + sizeof(kSigSafeTrue) > g_textEnd) return false;
    if (fnHandle < g_textBegin || fnHandle + sizeof(kSigGetHandle) > g_textEnd) return false;
    if (memcmp(fnCompact, kSigCompactable, sizeof(kSigCompactable)) != 0) return false;
    if (memcmp(fnSafe, kSigSafeTrue, sizeof(kSigSafeTrue)) != 0) return false;
    if (memcmp(fnHandle, kSigGetHandle, sizeof(kSigGetHandle)) != 0) return false;
    if (g_goodVtCount < kMaxVtables) g_goodVt[g_goodVtCount++] = vtPtr;
    return true;
}

// Open-addressed hash map with backward-shift deletion (zero tombstones).
class HandleMap {
public:
    struct Entry {
        uint64_t handle;
        int32_t idx;
        uint32_t pad;
    };

    void Clear()
    {
        if (!entries_.empty()) memset(entries_.data(), 0, entries_.size() * sizeof(Entry));
        count_ = 0;
    }

    void ReserveFor(size_t n)
    {
        size_t need = 256;
        while (need * 6 < (n + 16) * 10) need <<= 1;
        if (need > entries_.size()) Rehash(need);
    }

    int32_t Find(uint64_t handle) const
    {
        if (entries_.empty() || handle == 0) return -1;
        const size_t mask = entries_.size() - 1;
        size_t i = Hash(handle) & mask;
        for (;;) {
            const uint64_t h = entries_[i].handle;
            if (h == handle) return entries_[i].idx;
            if (h == 0) return -1;
            i = (i + 1) & mask;
        }
    }

    bool InsertUnique(uint64_t handle, int32_t idx)
    {
        if (handle == 0) return false;
        if (entries_.empty()) Rehash(256);
        else if ((count_ + 1) * 10 >= entries_.size() * 6) Rehash(entries_.size() << 1);
        const size_t mask = entries_.size() - 1;
        size_t i = Hash(handle) & mask;
        for (;;) {
            const uint64_t h = entries_[i].handle;
            if (h == 0) {
                entries_[i].handle = handle;
                entries_[i].idx = idx;
                ++count_;
                return true;
            }
            if (h == handle) return false;
            i = (i + 1) & mask;
        }
    }

    bool Update(uint64_t handle, int32_t newIdx)
    {
        if (entries_.empty() || handle == 0) return false;
        const size_t mask = entries_.size() - 1;
        size_t i = Hash(handle) & mask;
        for (;;) {
            const uint64_t h = entries_[i].handle;
            if (h == handle) {
                entries_[i].idx = newIdx;
                return true;
            }
            if (h == 0) return false;
            i = (i + 1) & mask;
        }
    }

    bool Erase(uint64_t handle)
    {
        if (entries_.empty() || handle == 0) return false;
        const size_t mask = entries_.size() - 1;
        size_t i = Hash(handle) & mask;
        for (;;) {
            const uint64_t h = entries_[i].handle;
            if (h == handle) break;
            if (h == 0) return false;
            i = (i + 1) & mask;
        }
        --count_;
        for (;;) {
            entries_[i].handle = 0;
            size_t j = i;
            for (;;) {
                j = (j + 1) & mask;
                const uint64_t hj = entries_[j].handle;
                if (hj == 0) return true;
                const size_t r = Hash(hj) & mask;
                if (((i - r) & mask) < ((j - r) & mask)) {
                    entries_[i] = entries_[j];
                    i = j;
                    break;
                }
            }
        }
    }

private:
    static size_t Hash(uint64_t x)
    {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }

    void Rehash(size_t newCap)
    {
        std::vector<Entry> next(newCap, Entry{0, 0, 0});
        const size_t mask = newCap - 1;
        for (const Entry& e : entries_) {
            if (e.handle == 0) continue;
            size_t i = Hash(e.handle) & mask;
            while (next[i].handle != 0) i = (i + 1) & mask;
            next[i] = e;
        }
        entries_.swap(next);
    }

    std::vector<Entry> entries_;
    size_t count_ = 0;
};

struct ListShadow {
    void* listPtr = nullptr;
    FDelegateSlot* expectedData = nullptr;
    int32_t expectedNum = 0;
    int32_t expectedThreshold = 0;
    bool clean = false;
    HandleMap map;
};

constexpr int kMaxTrackedLists = 8;
SRWLOCK g_lock = SRWLOCK_INIT;
ListShadow g_shadows[kMaxTrackedLists];
int g_shadowCount = 0;

// Telemetry counters (logged every stats interval when non-zero).
std::atomic<uint64_t> s_fastHits{0};
std::atomic<uint64_t> s_rebuilds{0};
std::atomic<uint64_t> s_stockSmall{0};
std::atomic<uint64_t> s_stockLocked{0};
std::atomic<uint64_t> s_stockNonWhite{0};
std::atomic<uint64_t> s_stockMiss{0};
std::atomic<uint64_t> s_stockVerify{0};
std::atomic<uint64_t> s_absorbedAppends{0};
std::atomic<int32_t> s_peakListNum{0};

inline bool ReadSlotHandle(const FDelegateSlot& s, uint64_t* outHandle)
{
    if (s.size == 0 || !s.inst) return false;
    const void* const vt = *reinterpret_cast<const void* const*>(s.inst);
    if (!IsVerifiedLambdaVtable(vt)) return false;
    const uint64_t h = *reinterpret_cast<const uint64_t*>(s.inst + 0x10);
    if (h == 0) return false;
    *outHandle = h;
    return true;
}

ListShadow* GetShadowLocked(void* listPtr)
{
    for (int i = 0; i < g_shadowCount; ++i) {
        if (g_shadows[i].listPtr == listPtr) return &g_shadows[i];
    }
    int slot = g_shadowCount;
    if (slot < kMaxTrackedLists) {
        ++g_shadowCount;
    } else {
        // World reload / new GameMode or GameInstance: reuse slot 0 (FIFO rotation).
        static int s_evict = 0;
        slot = s_evict;
        s_evict = (s_evict + 1) % kMaxTrackedLists;
    }
    ListShadow& sh = g_shadows[slot];
    sh.listPtr = listPtr;
    sh.expectedData = nullptr;
    sh.expectedNum = 0;
    sh.expectedThreshold = 0;
    sh.clean = false;
    sh.map.Clear();
    return &sh;
}

bool RebuildShadowLocked(ListShadow& sh, const FMulticastDelegateList* list)
{
    const int32_t n = list->num;
    if (!list->data || n < 4) {
        sh.clean = false;
        return false;
    }
    sh.map.Clear();
    sh.map.ReserveFor(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        uint64_t h = 0;
        if (!ReadSlotHandle(list->data[i], &h) || !sh.map.InsertUnique(h, i)) {
            sh.clean = false;
            sh.map.Clear();
            return false;
        }
    }
    sh.expectedData = list->data;
    sh.expectedNum = n;
    sh.expectedThreshold = list->compactionThreshold;
    sh.clean = true;
    s_rebuilds.fetch_add(1, std::memory_order_relaxed);
    return true;
}

uint8_t FastRemoveDelegateInstance(void* listVoid, uint64_t handle)
{
    if (!listVoid || handle == 0) return g_origRemove(listVoid, handle);

    auto* const list = static_cast<FMulticastDelegateList*>(listVoid);
    const int32_t numNow = list->num;
    if (numNow > s_peakListNum.load(std::memory_order_relaxed)) {
        int32_t prev = s_peakListNum.load(std::memory_order_relaxed);
        while (numNow > prev && !s_peakListNum.compare_exchange_weak(prev, numNow, std::memory_order_relaxed)) {}
    }

    AcquireSRWLockExclusive(&g_lock);
    ListShadow* const sh = GetShadowLocked(listVoid);

    if (list->lockCount != 0) {
        sh->clean = false;
        ReleaseSRWLockExclusive(&g_lock);
        s_stockLocked.fetch_add(1, std::memory_order_relaxed);
        return g_origRemove(listVoid, handle);
    }

    if (list->num < 4 || !list->data) {
        sh->clean = false;
        ReleaseSRWLockExclusive(&g_lock);
        s_stockSmall.fetch_add(1, std::memory_order_relaxed);
        return g_origRemove(listVoid, handle);
    }

    // Check incremental validity against last known clean state.
    if (sh->clean) {
        const int32_t k = list->num - sh->expectedNum;
        if (list->data == sh->expectedData && sh->expectedNum >= 4 && k >= 0 &&
            list->compactionThreshold == sh->expectedThreshold - k) {
            if (k > 0) {
                sh->map.ReserveFor(static_cast<size_t>(list->num));
                bool ok = true;
                for (int32_t i = sh->expectedNum; i < list->num; ++i) {
                    uint64_t h = 0;
                    if (!ReadSlotHandle(list->data[i], &h) || !sh->map.InsertUnique(h, i)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sh->expectedNum = list->num;
                    sh->expectedThreshold = list->compactionThreshold;
                    s_absorbedAppends.fetch_add(static_cast<uint64_t>(k), std::memory_order_relaxed);
                } else {
                    sh->clean = false;
                }
            }
        } else {
            sh->clean = false;
        }
    }

    // Rebuild once cleanly if dirty (e.g. first use, TArray growth realloc, or threshold compaction).
    if (!sh->clean) {
        if (!RebuildShadowLocked(*sh, list)) {
            ReleaseSRWLockExclusive(&g_lock);
            s_stockNonWhite.fetch_add(1, std::memory_order_relaxed);
            return g_origRemove(listVoid, handle);
        }
    }

    const int32_t idx = sh->map.Find(handle);
    if (idx < 0 || idx >= list->num) {
        sh->clean = false;
        ReleaseSRWLockExclusive(&g_lock);
        s_stockMiss.fetch_add(1, std::memory_order_relaxed);
        return g_origRemove(listVoid, handle);
    }

    // Verify target slot and swap-tail slot before mutating anything.
    uint64_t checkHandle = 0;
    if (!ReadSlotHandle(list->data[idx], &checkHandle) || checkHandle != handle) {
        sh->clean = false;
        ReleaseSRWLockExclusive(&g_lock);
        s_stockVerify.fetch_add(1, std::memory_order_relaxed);
        return g_origRemove(listVoid, handle);
    }
    const int32_t lastIdx = list->num - 1;
    uint64_t movedHandle = 0;
    if (idx != lastIdx) {
        if (!ReadSlotHandle(list->data[lastIdx], &movedHandle)) {
            sh->clean = false;
            ReleaseSRWLockExclusive(&g_lock);
            s_stockVerify.fetch_add(1, std::memory_order_relaxed);
            return g_origRemove(listVoid, handle);
        }
    }

    // Execute exact stock unbind + RemoveAtSwap + threshold/shrink tail (exe+0xE0203A..0xE020E0).
    const int32_t oldNum = list->num;
    FDelegateSlot& slot = list->data[idx];
    {
        uint8_t* const inst = slot.inst;
        const auto* const vt = *reinterpret_cast<void* const* const*>(inst);
        reinterpret_cast<DtorFn>(vt[0])(inst, 0);
        g_resizeSlot(&slot, 0, 0, 0x10);
        slot.size = 0;
    }
    g_removeAtSwap(listVoid, idx, 1, 1);

    const int32_t newNum = list->num;
    int32_t thr = newNum * 2;
    if (thr < 2) thr = 2;
    list->compactionThreshold = thr;
    if (oldNum > thr && list->max != newNum) {
        g_shrink(listVoid);
    }

    // Update shadow in O(1) and self-verify swapped slot.
    sh->map.Erase(handle);
    if (idx < newNum) {
        if (movedHandle == 0 || !list->data || !list->data[idx].inst ||
            *reinterpret_cast<const uint64_t*>(list->data[idx].inst + 0x10) != movedHandle ||
            !sh->map.Update(movedHandle, idx)) {
            sh->clean = false;
        }
    }
    sh->expectedData = list->data;
    sh->expectedNum = newNum;
    sh->expectedThreshold = thr;
    if (newNum < 4) sh->clean = false;

    ReleaseSRWLockExclusive(&g_lock);
    s_fastHits.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

bool Fail(const char* why)
{
    Log("[endplaydel] %s: EndPlayDelegateFast unavailable", why);
    return false;
}

}  // namespace

bool InstallEndPlayDelegateFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) return Fail("start-up only (loaded late here)");

    const GameModule& game = Game();
    const auto hits12 = FindAll(game.text, ParsePattern(kEndPlayDel12));
    const auto hits34 = FindAll(game.text, ParsePattern(kEndPlayDel34));
    if (hits12.size() != 1 || hits34.size() != 1) {
        Log("[endplaydel] UVPhysicsControllerComponent::EndPlay unbind sites found %zu/%zu (expected 1/1): unavailable",
            hits12.size(), hits34.size());
        return false;
    }

    uint8_t* calls[4] = {
        hits12[0] + kCall0Off,
        hits12[0] + kCall1Off,
        hits34[0] + kCall2Off,
        hits34[0] + kCall3Off,
    };

    uint8_t* const removeFn = RipTarget(calls[0], 1, 5);
    if (!game.text.Contains(removeFn) || !game.text.Contains(removeFn + 0x130)) return Fail("RemoveDelegateInstance out of text");
    for (int i = 1; i < 4; ++i) {
        if (RipTarget(calls[i], 1, 5) != removeFn) return Fail("EndPlay unbind targets disagree");
    }

    if (!MatchesAt(removeFn, ParsePattern(kRemoveEntry))) return Fail("RemoveDelegateInstance prologue mismatch");
    if (!MatchesAt(removeFn + kResizeSlotAt, ParsePattern(kResizeSlotSeq))) return Fail("ResizeAllocation call mismatch");
    if (!MatchesAt(removeFn + kRemoveAtSwapAt, ParsePattern(kRemoveAtSwapSeq))) return Fail("RemoveAtSwapImpl call mismatch");
    if (!MatchesAt(removeFn + kShrinkAt, ParsePattern(kShrinkSeq))) return Fail("Shrink call mismatch");

    uint8_t* const resizeSlot = RipTarget(removeFn + kResizeSlotCallOff, 1, 5);
    uint8_t* const removeAtSwap = RipTarget(removeFn + kRemoveAtSwapCallOff, 1, 5);
    uint8_t* const shrink = RipTarget(removeFn + kShrinkCallOff, 1, 5);
    if (!game.text.Contains(resizeSlot) || !game.text.Contains(removeAtSwap) || !game.text.Contains(shrink))
        return Fail("helper target out of text");

    uint8_t* const stub = AllocNearGame(32);
    if (!stub) return Fail("no free memory near the game's code");

    int32_t rels[4] = {};
    for (int i = 0; i < 4; ++i) {
        const int64_t d = stub - (calls[i] + 5);
        rels[i] = static_cast<int32_t>(d);
        if (d != rels[i]) {
            FreeOwnCode(stub);
            return Fail("stub out of rel32 reach");
        }
    }

    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    void* const hook = reinterpret_cast<void*>(&FastRemoveDelegateInstance);
    memcpy(stub, jmpAbs, sizeof jmpAbs);
    memcpy(stub + sizeof jmpAbs, &hook, sizeof hook);
    if (!rollback::SealExecMemoryOrFree(stub, 32, "endplaydel")) {
        return Fail("could not make stub executable");
    }

    g_origRemove = reinterpret_cast<RemoveDelFn>(removeFn);
    g_resizeSlot = reinterpret_cast<ResizeSlotFn>(resizeSlot);
    g_removeAtSwap = reinterpret_cast<RemoveAtSwapFn>(removeAtSwap);
    g_shrink = reinterpret_cast<ShrinkFn>(shrink);
    g_textBegin = game.text.begin;
    g_textEnd = game.text.end;
    g_rdataBegin = game.rdata.begin;
    g_rdataEnd = game.rdata.end;

    rollback::PatchSite sites[4]{};
    for (int i = 0; i < 4; ++i) {
        sites[i] = rollback::PatchSite::MakeCode(calls[i] + 1, &rels[i], 4);
    }
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, 4), stub, {}, /*liveExposed=*/false, "endplaydel");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_origRemove = nullptr;
            g_resizeSlot = nullptr;
            g_removeAtSwap = nullptr;
            g_shrink = nullptr;
        }
        return Fail("could not patch EndPlay call site");
    }

    g_installed = true;
    Log("[endplaydel] EndPlayDelegateFast installed: 4 sites (exe+0x%X/0x%X/0x%X/0x%X) -> Remove exe+0x%X (ResizeSlot 0x%X, RemoveAtSwap 0x%X, Shrink 0x%X)",
        static_cast<unsigned>(calls[0] - game.base), static_cast<unsigned>(calls[1] - game.base),
        static_cast<unsigned>(calls[2] - game.base), static_cast<unsigned>(calls[3] - game.base),
        static_cast<unsigned>(removeFn - game.base), static_cast<unsigned>(resizeSlot - game.base),
        static_cast<unsigned>(removeAtSwap - game.base), static_cast<unsigned>(shrink - game.base));
    return true;
}

void LogEndPlayDelegateFastStats()
{
    if (!g_installed) return;
    const uint64_t hits = s_fastHits.exchange(0);
    const uint64_t reb = s_rebuilds.exchange(0);
    const uint64_t smallN = s_stockSmall.exchange(0);
    const uint64_t locked = s_stockLocked.exchange(0);
    const uint64_t nonW = s_stockNonWhite.exchange(0);
    const uint64_t miss = s_stockMiss.exchange(0);
    const uint64_t ver = s_stockVerify.exchange(0);
    const uint64_t app = s_absorbedAppends.exchange(0);
    if (!hits && !reb && !smallN && !locked && !nonW && !miss && !ver) return;
    Log("[endplaydel] since last report: fast O(1) %llu, appends absorbed %llu, rebuilds %llu, peak list %d; "
        "stock fallback (small %llu, locked %llu, non-whitelist %llu, miss %llu, verify %llu)",
        static_cast<unsigned long long>(hits), static_cast<unsigned long long>(app),
        static_cast<unsigned long long>(reb), s_peakListNum.load(std::memory_order_relaxed),
        static_cast<unsigned long long>(smallN), static_cast<unsigned long long>(locked),
        static_cast<unsigned long long>(nonW), static_cast<unsigned long long>(miss),
        static_cast<unsigned long long>(ver));
}

}  // namespace opf
