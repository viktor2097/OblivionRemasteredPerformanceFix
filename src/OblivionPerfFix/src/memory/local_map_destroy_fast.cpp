// LocalMapDestroyBatch: O(N + M) single-pass batched removal for ULocalMapComponent::BeginDestroy (exe+0x4824280).
//
// In shipping build 19115871, ULocalMapComponent::BeginDestroy iterates OwnerStaticMeshes (+0xF0, count +0xF8) and
// calls USceneCaptureComponent::RemoveShowOnlyComponent (exe+0x3084E50) on both LocalMapManager's depth (+0xD0) and
// base-color (+0xD8) capture components. Each RemoveShowOnlyComponent performs a linear TArray<TWeakObjectPtr>::Remove
// (exe+0x3084770) calling FWeakObjectPtr::operator== (exe+0x100DA00) -> FWeakObjectPtr::IsValid (exe+0x1126460) plus
// memmove compaction. During GC incremental purge (UnhashUnreachableObjects, exe+0x106EE30), a single BeginDestroy is
// un-interruptible and degrades into O(N * M) GUObjectArray lookups + memmoves, measured at 30.6-51.6 ms on GameThread
// in dense open-world streaming (plus ~474 samples across ordinary GC purge slices).
//
// Exact equivalence: FWeakObjectPtr::operator==(a, b) is true iff (a.index == b.index && a.serial == b.serial) OR
// (!IsValid(a) && !IsValid(b)). Under stable GC-purge validity, building all N keys in original encounter order via the
// engine's own FWeakObjectPtr::operator= (exe+0x1125C20, preserving serial-number allocation side effects) and running
// ONE order-preserving compaction pass per non-null capture with predicate:
//   remove(e) = validKeys.contains(e.index, e.serial) || (anyInvalidTarget && !IsValid(e))
// produces bit-identical surviving arrays (same elements, same order, same capacity) in O(N + M) time.
// After compacting both captures, OwnerStaticMeshes.Num is temporarily set to 0 while calling the original BeginDestroy
// so its loop is skipped while manager unlinking (+0xD8/+0xF0), OriginalMaterials.Empty() (+0xE0), and
// Super::BeginDestroy (exe+0x2FCF4A0) run identically; OwnerStaticMeshes.Num is restored immediately on return.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace opf {
namespace {

// ULocalMapComponent::BeginDestroy (build 19115871 exe+0x4824280):
//   push rbx; sub rsp,20h; mov rax,[rcx+0D0h]; mov rbx,rcx; test rax,rax; je +106h
constexpr char kBeginDestroy[] =
    "40 53 48 83 EC 20 48 8B 81 D0 00 00 00 48 8B D9 48 85 C0 0F 84 ?? ?? ?? ?? "
    "48 89 74 24 38 33 F6 48 89 7C 24 40 39 B1 F8 00 00 00 7E";
// Loop header inside BeginDestroy (+0x40): mov rax,[rbx+0F0h]; mov rcx,[rdi+0D0h]; mov rbp,[r14+rax]
constexpr char kLoopHead[] = "48 8B 83 F0 00 00 00 48 8B 8F D0 00 00 00 49 8B 2C 06";
// Tail epilogue (+0x13A): mov rcx,rbx; add rsp,20h; pop rbx; jmp Super::BeginDestroy
constexpr char kTailJmp[] = "48 8B CB 48 83 C4 20 5B E9";
// USceneCaptureComponent::RemoveShowOnlyComponent (exe+0x3084E50):
//   push rbx; sub rsp,20h; mov rbx,rcx; xor eax,eax; lea rcx,[rsp+30h]; mov [rsp+30h],rax; call MakeWeak;
//   lea rcx,[rbx+ShowOnlyOff]; lea rdx,[rsp+30h]; call TArray::Remove
constexpr char kRemoveShowOnly[] =
    "40 53 48 83 EC 20 48 8B D9 33 C0 48 8D 4C 24 30 48 89 44 24 30 E8 ?? ?? ?? ?? "
    "48 8D 8B ?? ?? ?? ?? 48 8D 54 24 30 E8 ?? ?? ?? ?? 48 83 C4 20 5B C3";
constexpr size_t kRemoveMakeWeakCallOff = 0x15;
constexpr size_t kRemoveShowOnlyDispOff = 0x1D;
constexpr size_t kRemoveArrayCallOff = 0x26;
// FWeakObjectPtr::operator=(const UObject*) (exe+0x1125C20)
constexpr char kMakeWeak[] = "40 53 48 83 EC 20 48 8B D9 48 85 D2 74 1A 8B 52 0C 89 11";
// TArray<TWeakObjectPtr>::Remove (exe+0x3084770)
constexpr char kArrayRemove[] = "40 57 41 54 41 55 48 83 EC 30 8B 79 08 4C 8B EA 4C 8B E1 85 FF 75 0C";
// FWeakObjectPtr::operator== (exe+0x100DA00)
constexpr char kWeakEq[] = "40 53 48 83 EC 20 8B 02 48 8B DA 39 01 75 08 8B 42 04 39 41 04 74 15 E8";
constexpr size_t kWeakEqCall1Off = 0x17;
constexpr size_t kWeakEqCall2Off = 0x23;
// FWeakObjectPtr::IsValid (exe+0x1126460)
constexpr char kWeakIsValid[] = "44 8B 41 04 45 85 C0 74 ?? 8B 01 85 C0 78";
constexpr char kWeakInvalidFlags[] = "A9 00 00 20 30";  // test eax, 30200000h

constexpr size_t kStolenPrologueLen = 6;  // push rbx (2) + sub rsp, 20h (4)
constexpr uint32_t kMgrOff = 0xD0;
constexpr uint32_t kMeshesDataOff = 0xF0;
constexpr uint32_t kMeshesNumOff = 0xF8;
constexpr uint32_t kCap0Off = 0xD0;
constexpr uint32_t kCap1Off = 0xD8;
constexpr int32_t kMaxBatchMeshes = 65536;

struct WeakPtr {
    int32_t index;
    int32_t serial;
};
static_assert(sizeof(WeakPtr) == 8, "FWeakObjectPtr must be 8 bytes");

struct WeakArray {
    WeakPtr* data;
    int32_t num;
    int32_t max;
};

using BeginDestroyFn = void (*)(uint8_t* self);
using MakeWeakFn = void (*)(WeakPtr* out, const void* obj);
using IsValidFn = bool (*)(const WeakPtr* wk);

BeginDestroyFn g_orig = nullptr;
MakeWeakFn g_makeWeak = nullptr;
IsValidFn g_isValid = nullptr;
uint32_t g_showOnlyOff = 0;
bool g_installed = false;
std::atomic<bool> g_on{true};

std::atomic<uint64_t> s_calls{0}, s_meshes{0}, s_scanned{0}, s_removed{0}, s_sliceSkipped{0}, s_fallbacks{0};

inline uint64_t PackWeak(const WeakPtr& w) noexcept
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(w.serial)) << 32) | static_cast<uint32_t>(w.index);
}

inline uint64_t HashU64(uint64_t x) noexcept
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

// Reusable per-thread flat open-addressed key set (0 = empty; every valid FWeakObjectPtr has serial != 0).
struct KeySet {
    static constexpr size_t kSmallCap = 8;
    uint64_t small[kSmallCap]{};
    size_t smallCount = 0;
    bool useTable = false;
    std::vector<uint64_t> table;
    size_t mask = 0;

    bool Empty() const noexcept { return !useTable && smallCount == 0; }

    void Reset(size_t expectedKeys)
    {
        smallCount = 0;
        useTable = false;
        if (expectedKeys > kSmallCap) {
            size_t cap = 32;
            while (cap < expectedKeys * 2) cap <<= 1;
            table.assign(cap, 0);
            mask = cap - 1;
        }
    }

    void Insert(uint64_t key)
    {
        if (key == 0) return;
        if (!useTable) {
            for (size_t i = 0; i < smallCount; ++i)
                if (small[i] == key) return;
            if (smallCount < kSmallCap) {
                small[smallCount++] = key;
                return;
            }
            const size_t cap = table.size() >= 32 ? table.size() : 32;
            table.assign(cap, 0);
            mask = cap - 1;
            useTable = true;
            for (size_t i = 0; i < smallCount; ++i) InsertTable(small[i]);
        }
        InsertTable(key);
    }

    void InsertTable(uint64_t key)
    {
        size_t pos = static_cast<size_t>(HashU64(key)) & mask;
        for (;;) {
            const uint64_t cur = table[pos];
            if (cur == 0) {
                table[pos] = key;
                return;
            }
            if (cur == key) return;
            pos = (pos + 1) & mask;
        }
    }

    bool Contains(uint64_t key) const noexcept
    {
        if (key == 0) return false;
        if (!useTable) {
            for (size_t i = 0; i < smallCount; ++i)
                if (small[i] == key) return true;
            return false;
        }
        size_t pos = static_cast<size_t>(HashU64(key)) & mask;
        for (;;) {
            const uint64_t cur = table[pos];
            if (cur == 0) return false;
            if (cur == key) return true;
            pos = (pos + 1) & mask;
        }
    }
};

struct SweptCaptureEntry {
    const uint8_t* cap = nullptr;
    const WeakPtr* data = nullptr;
    int32_t num = -1;
    uint64_t sliceSeq = 0;
};

struct BatchScratch {
    KeySet keys;
    bool inUse = false;
    bool inPurgeSlice = false;
    uint64_t purgeSliceSeq = 0;
    static constexpr int kSweptSlots = 4;
    SweptCaptureEntry swept[kSweptSlots]{};
    int sweptCursor = 0;

    bool IsSweptClean(const uint8_t* cap, const WeakArray* arr) const noexcept
    {
        if (!inPurgeSlice || purgeSliceSeq == 0 || !cap || !arr) return false;
        for (const SweptCaptureEntry& e : swept) {
            if (e.sliceSeq == purgeSliceSeq && e.cap == cap && e.data == arr->data && e.num == arr->num) return true;
        }
        return false;
    }

    void MarkSweptClean(const uint8_t* cap, const WeakArray* arr) noexcept
    {
        if (!inPurgeSlice || purgeSliceSeq == 0 || !cap || !arr) return;
        for (SweptCaptureEntry& e : swept) {
            if (e.cap == cap) {
                e = {cap, arr->data, arr->num, purgeSliceSeq};
                return;
            }
        }
        swept[sweptCursor] = {cap, arr->data, arr->num, purgeSliceSeq};
        sweptCursor = (sweptCursor + 1) % kSweptSlots;
    }
};

BatchScratch& Scratch()
{
    thread_local BatchScratch s;
    return s;
}

bool ValidateCaptureArray(const uint8_t* cap, uint32_t showOnlyOff) noexcept
{
    if (!cap) return true;
    const auto* arr = reinterpret_cast<const WeakArray*>(cap + showOnlyOff);
    if (arr->num < 0 || arr->num > arr->max) return false;
    if (arr->num > 0 && !arr->data) return false;
    return true;
}

uint64_t CompactCaptureArray(uint8_t* cap, uint32_t showOnlyOff, const KeySet& keys, bool anyInvalid, IsValidFn isValidFn,
                             uint64_t* outScanned) noexcept
{
    if (!cap) return 0;
    auto* const arr = reinterpret_cast<WeakArray*>(cap + showOnlyOff);
    const int32_t n = arr->num;
    if (n <= 0) return 0;
    if (outScanned) *outScanned += static_cast<uint64_t>(n);
    WeakPtr* const data = arr->data;
    int32_t write = 0;
    for (int32_t read = 0; read < n; ++read) {
        const WeakPtr e = data[read];
        bool drop = keys.Contains(PackWeak(e));
        if (!drop && anyInvalid) drop = !isValidFn(&e);
        if (!drop) {
            if (write != read) data[write] = e;
            ++write;
        }
    }
    arr->num = write;
    return static_cast<uint64_t>(n - write);
}

void RunBatchedDestroy(uint8_t* self, BeginDestroyFn origFn, MakeWeakFn makeWeakFn, IsValidFn isValidFn, uint32_t showOnlyOff)
{
    if (!self || !origFn || !makeWeakFn || !isValidFn || !showOnlyOff) {
        if (origFn) origFn(self);
        return;
    }
    uint8_t* const mgr = *reinterpret_cast<uint8_t* const*>(self + kMgrOff);
    const int32_t meshNum = *reinterpret_cast<const int32_t*>(self + kMeshesNumOff);
    if (!mgr || meshNum <= 0) {
        origFn(self);
        return;
    }
    if (meshNum > kMaxBatchMeshes) {
        s_fallbacks.fetch_add(1, std::memory_order_relaxed);
        origFn(self);
        return;
    }
    void* const* const meshData = *reinterpret_cast<void* const* const*>(self + kMeshesDataOff);
    if (!meshData) {
        s_fallbacks.fetch_add(1, std::memory_order_relaxed);
        origFn(self);
        return;
    }
    uint8_t* const cap0 = *reinterpret_cast<uint8_t* const*>(mgr + kCap0Off);
    uint8_t* const cap1 = *reinterpret_cast<uint8_t* const*>(mgr + kCap1Off);
    if (!cap0 && !cap1) {
        origFn(self);
        return;
    }
    if (!ValidateCaptureArray(cap0, showOnlyOff) || !ValidateCaptureArray(cap1, showOnlyOff)) {
        s_fallbacks.fetch_add(1, std::memory_order_relaxed);
        origFn(self);
        return;
    }
    BatchScratch& sc = Scratch();
    if (sc.inUse) {
        s_fallbacks.fetch_add(1, std::memory_order_relaxed);
        origFn(self);
        return;
    }
    struct InUseGuard {
        bool& flag;
        ~InUseGuard() { flag = false; }
    } guard{sc.inUse};
    sc.inUse = true;

    sc.keys.Reset(static_cast<size_t>(meshNum));
    bool anyInvalid = false;
    for (int32_t i = 0; i < meshNum; ++i) {
        WeakPtr wk{0, 0};
        makeWeakFn(&wk, meshData[i]);
        if (isValidFn(&wk)) {
            sc.keys.Insert(PackWeak(wk));
        } else {
            anyInvalid = true;
        }
    }

    uint64_t scanned = 0;
    uint64_t removed = 0;
    uint64_t skipped = 0;
    const bool invalidOnly = anyInvalid && sc.keys.Empty();
    auto processCap = [&](uint8_t* cap) {
        if (!cap) return;
        const auto* arr = reinterpret_cast<const WeakArray*>(cap + showOnlyOff);
        if (invalidOnly && sc.IsSweptClean(cap, arr)) {
            ++skipped;
            return;
        }
        removed += CompactCaptureArray(cap, showOnlyOff, sc.keys, anyInvalid, isValidFn, &scanned);
        if (anyInvalid) sc.MarkSweptClean(cap, arr);
    };
    processCap(cap0);
    if (cap1 && cap1 != cap0) processCap(cap1);

    s_calls.fetch_add(1, std::memory_order_relaxed);
    s_meshes.fetch_add(static_cast<uint64_t>(meshNum), std::memory_order_relaxed);
    s_scanned.fetch_add(scanned, std::memory_order_relaxed);
    s_removed.fetch_add(removed, std::memory_order_relaxed);
    if (skipped) s_sliceSkipped.fetch_add(skipped, std::memory_order_relaxed);

    // Temporarily zero OwnerStaticMeshes.Num so origFn skips the O(N*M) loop at +0x25 while running the exact
    // manager-list unlink (+0xD8/+0xF0), OriginalMaterials.Empty() (+0xE0), and Super::BeginDestroy tail.
    int32_t& numField = *reinterpret_cast<int32_t*>(self + kMeshesNumOff);
    struct NumRestoreGuard {
        int32_t& field;
        int32_t saved;
        ~NumRestoreGuard() { field = saved; }
    } numGuard{numField, meshNum};
    numField = 0;
    origFn(self);
}

void BeginDestroyHook(uint8_t* self)
{
    if (!g_on.load(std::memory_order_relaxed)) {
        g_orig(self);
        return;
    }
    RunBatchedDestroy(self, g_orig, g_makeWeak, g_isValid, g_showOnlyOff);
}

struct Found {
    uint8_t* beginDestroy = nullptr;
    uint8_t* removeShowOnly = nullptr;
    uint8_t* makeWeak = nullptr;
    uint8_t* arrayRemove = nullptr;
    uint8_t* weakEq = nullptr;
    uint8_t* weakIsValid = nullptr;
    uint32_t showOnlyOff = 0;
};

bool Within(const uint8_t* fn, const uint8_t* end, const char* pat, const uint8_t** outAt = nullptr)
{
    const Pattern p = ParsePattern(pat);
    for (const uint8_t* q = fn; q + p.size() <= end; ++q) {
        if (MatchesAt(q, p)) {
            if (outAt) *outAt = q;
            return true;
        }
    }
    return false;
}

bool Discover(const GameModule& game, Found* f, const char** why)
{
    const auto hits = FindAll(game.text, ParsePattern(kBeginDestroy));
    if (hits.size() != 1) {
        *why = "ULocalMapComponent::BeginDestroy not found uniquely";
        return false;
    }
    uint8_t* const fn = hits[0];
    if (fn + 0x150 > game.text.end) {
        *why = "ULocalMapComponent::BeginDestroy near end of .text";
        return false;
    }
    const uint8_t* loopAt = nullptr;
    if (!Within(fn, fn + 0x60, kLoopHead, &loopAt) || !Within(fn + 0x100, fn + 0x150, kTailJmp)) {
        *why = "ULocalMapComponent::BeginDestroy body/tail shape mismatch";
        return false;
    }
    // Find the two identical direct E8 calls to USceneCaptureComponent::RemoveShowOnlyComponent inside the loop.
    uint8_t* removeTarget = nullptr;
    int removeCalls = 0;
    for (uint8_t* q = const_cast<uint8_t*>(loopAt); q + 5 <= fn + 0x98; ++q) {
        if (q[0] != 0xE8) continue;
        uint8_t* const t = RipTarget(q, 1, 5);
        if (!game.text.Contains(t)) continue;
        if (!removeTarget) removeTarget = t;
        else if (removeTarget != t) {
            *why = "ULocalMapComponent::BeginDestroy loop calls two different functions";
            return false;
        }
        ++removeCalls;
    }
    if (removeCalls != 2 || !removeTarget) {
        *why = "ULocalMapComponent::BeginDestroy RemoveShowOnlyComponent calls not found";
        return false;
    }
    const Pattern remPat = ParsePattern(kRemoveShowOnly);
    if (removeTarget + remPat.size() > game.text.end || !MatchesAt(removeTarget, remPat)) {
        *why = "USceneCaptureComponent::RemoveShowOnlyComponent shape mismatch";
        return false;
    }
    uint8_t* const makeWeak = RipTarget(removeTarget + kRemoveMakeWeakCallOff, 1, 5);
    const uint32_t showOnlyOff = util::ReadUnaligned<uint32_t>(removeTarget + kRemoveShowOnlyDispOff);
    uint8_t* const arrayRemove = RipTarget(removeTarget + kRemoveArrayCallOff, 1, 5);
    if (!game.text.Contains(makeWeak) || !game.text.Contains(arrayRemove) || showOnlyOff < 0x100 || showOnlyOff > 0x1000) {
        *why = "RemoveShowOnlyComponent targets or ShowOnlyComponents offset out of range";
        return false;
    }
    const Pattern mwPat = ParsePattern(kMakeWeak);
    const Pattern arPat = ParsePattern(kArrayRemove);
    if (makeWeak + mwPat.size() > game.text.end || !MatchesAt(makeWeak, mwPat)) {
        *why = "FWeakObjectPtr::operator= shape mismatch";
        return false;
    }
    if (arrayRemove + arPat.size() > game.text.end || !MatchesAt(arrayRemove, arPat)) {
        *why = "TArray<TWeakObjectPtr>::Remove shape mismatch";
        return false;
    }
    // Locate FWeakObjectPtr::operator== called twice inside TArray<TWeakObjectPtr>::Remove (+0x43 / +0x6E).
    uint8_t* weakEq = nullptr;
    const Pattern eqPat = ParsePattern(kWeakEq);
    for (uint8_t* q = arrayRemove + 0x20; q + 5 <= arrayRemove + 0x90 && q + 5 <= game.text.end; ++q) {
        if (q[0] != 0xE8) continue;
        uint8_t* const t = RipTarget(q, 1, 5);
        if (game.text.Contains(t) && t + eqPat.size() <= game.text.end && MatchesAt(t, eqPat)) {
            weakEq = t;
            break;
        }
    }
    if (!weakEq || weakEq + kWeakEqCall2Off + 5 > game.text.end || weakEq[kWeakEqCall2Off] != 0xE8) {
        *why = "FWeakObjectPtr::operator== not found from TArray::Remove";
        return false;
    }
    uint8_t* const isValid1 = RipTarget(weakEq + kWeakEqCall1Off, 1, 5);
    uint8_t* const isValid2 = RipTarget(weakEq + kWeakEqCall2Off, 1, 5);
    const Pattern ivPat = ParsePattern(kWeakIsValid);
    if (isValid1 != isValid2 || !game.text.Contains(isValid1) || isValid1 + 0x50 > game.text.end ||
        !MatchesAt(isValid1, ivPat) || !Within(isValid1, isValid1 + 0x50, kWeakInvalidFlags)) {
        *why = "FWeakObjectPtr::IsValid verification failed";
        return false;
    }

    f->beginDestroy = fn;
    f->removeShowOnly = removeTarget;
    f->makeWeak = makeWeak;
    f->arrayRemove = arrayRemove;
    f->weakEq = weakEq;
    f->weakIsValid = isValid1;
    f->showOnlyOff = showOnlyOff;
    return true;
}

}  // namespace

bool InstallLocalMapDestroyFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[localmapdestroy] only installed while the game starts: not installed");
        return false;
    }
    const GameModule& game = Game();
    Found f{};
    const char* why = "";
    if (!Discover(game, &f, &why)) {
        Log("[localmapdestroy] %s: unavailable", why);
        return false;
    }
    g_makeWeak = reinterpret_cast<MakeWeakFn>(f.makeWeak);
    g_isValid = reinterpret_cast<IsValidFn>(f.weakIsValid);
    g_showOnlyOff = f.showOnlyOff;
    const hook::HookResult hr = hook::InstallEntryDetour(
        "localmapdestroy", f.beginDestroy, kStolenPrologueLen, &BeginDestroyHook, &g_orig, /*liveExposed=*/false);
    if (!hr.ok) {
        if (hr.rollback.canClearOriginals) {
            g_makeWeak = nullptr;
            g_isValid = nullptr;
            g_showOnlyOff = 0;
        }
        Log("[localmapdestroy] failed to detour ULocalMapComponent::BeginDestroy (%s)",
            hr.rollback.allRestored ? "verified rolled back" : "rollback INCOMPLETE");
        return false;
    }
    g_installed = true;
    Log("[localmapdestroy] installed: ULocalMapComponent::BeginDestroy exe+0x%X -> O(N+M) batched ShowOnlyComponents (+0x%X) "
        "(MakeWeak exe+0x%X, IsValid exe+0x%X)",
        static_cast<unsigned>(f.beginDestroy - game.base), f.showOnlyOff,
        static_cast<unsigned>(f.makeWeak - game.base), static_cast<unsigned>(f.weakIsValid - game.base));
    return true;
}

void SetLocalMapDestroyFast(bool on)
{
    g_on.store(on, std::memory_order_relaxed);
}

void LocalMapDestroyEnterPurgeSlice()
{
    BatchScratch& sc = Scratch();
    if (++sc.purgeSliceSeq == 0) sc.purgeSliceSeq = 1;
    sc.inPurgeSlice = true;
}

void LocalMapDestroyLeavePurgeSlice()
{
    Scratch().inPurgeSlice = false;
}

void LogLocalMapDestroyFastStats()
{
    if (!g_installed) return;
    const uint64_t calls = s_calls.exchange(0, std::memory_order_relaxed);
    const uint64_t meshes = s_meshes.exchange(0, std::memory_order_relaxed);
    const uint64_t scanned = s_scanned.exchange(0, std::memory_order_relaxed);
    const uint64_t removed = s_removed.exchange(0, std::memory_order_relaxed);
    const uint64_t skipped = s_sliceSkipped.exchange(0, std::memory_order_relaxed);
    const uint64_t fb = s_fallbacks.exchange(0, std::memory_order_relaxed);
    if (!calls && !fb) return;
    Log("[localmapdestroy] since last report: %llu batched BeginDestroy calls (%llu meshes, %llu capture entries scanned, "
        "%llu removed, %llu redundant slice scans skipped O(1), %llu stock fallbacks)",
        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(meshes),
        static_cast<unsigned long long>(scanned), static_cast<unsigned long long>(removed),
        static_cast<unsigned long long>(skipped), static_cast<unsigned long long>(fb));
}

#ifdef OPF_SELFTEST
bool LocalMapDestroyFastTestDiscover(const GameModule& game, uint32_t* beginDestroy, uint32_t* removeShowOnly,
                                     uint32_t* makeWeak, uint32_t* isValid, uint32_t* showOnlyOff)
{
    Found f{};
    const char* why = "";
    if (!Discover(game, &f, &why)) {
        printf("    localmapdestroy discovery: %s\n", why);
        return false;
    }
    if (beginDestroy) *beginDestroy = static_cast<uint32_t>(f.beginDestroy - game.base);
    if (removeShowOnly) *removeShowOnly = static_cast<uint32_t>(f.removeShowOnly - game.base);
    if (makeWeak) *makeWeak = static_cast<uint32_t>(f.makeWeak - game.base);
    if (isValid) *isValid = static_cast<uint32_t>(f.weakIsValid - game.base);
    if (showOnlyOff) *showOnlyOff = f.showOnlyOff;
    return true;
}

void LocalMapDestroyFastTestRun(uint8_t* self, void* origFn, void* makeWeakFn, void* isValidFn, uint32_t showOnlyOff)
{
    RunBatchedDestroy(self, reinterpret_cast<BeginDestroyFn>(origFn), reinterpret_cast<MakeWeakFn>(makeWeakFn),
                      reinterpret_cast<IsValidFn>(isValidFn), showOnlyOff);
}
#endif

}  // namespace opf
