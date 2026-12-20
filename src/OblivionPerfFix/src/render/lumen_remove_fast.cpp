// LumenRemoveFast:
// Engine-level UE 5.3 optimizations for Lumen scene update & removal stalls (build 19115871):
//
//  1. FSpanAllocator::Consolidate Hybrid Sort (exe+0x370A554 -> 0x14F8030, all 13 callers):
//     Stock UE 5.3 runs an unstable introsort over PendingFreeSpans (8-byte {Start, Length} records)
//     every frame. During large streaming removal bursts (10K-120K spans), this alone burns 30% of
//     UpdateLumenScenePrimitives worker wait time while RenderThread stalls at UpdateLumenScene.
//     Replaced with a bit-identical, concurrency-safe (3-slot atomic scratch pool) hybrid:
//       - n < 64 or negative starts: stock
//       - already strictly ascending: O(N) zero-write fast exit
//       - all unit spans within bounded span range: O(N + Range/64) 64-bit relative bitmap sort
//       - general non-unit / sparse spans (n <= 524,288): O(N) 3/4-pass 8-bit LSD radix sort
//       - duplicate keys or unavailable scratch: fail-closed to stock on untouched input.
//
//  2. UpdateLumenMeshCards PrimitiveGroupUpload Loop Replacement (exe+0x1F41EDE..0x1F4207E):
//     Stock MSVC codegen spills FVector4f(Center, 1) and FVector4f(Extent, 1) onto the stack with
//     narrow 4-byte writes immediately followed by 16-byte movaps loads (two ~15-cycle store-forwarding
//     stalls per group) plus partial 4-byte overwrites of the 32-byte GPU upload buffer.
//     Replaced via an 18-byte call adapter at 0x1F41EDE (leaves kGroupList at 0x1F41EC3 and kAlloc at
//     0x1F41EF0 untouched so LumenCardsNarrow/LumenScanCull discovery stays intact) with exact SSE
//     operand-order math, full negative-index preflight before any writes, and two 16-byte stores per
//     entry.
//
//  3. Capacity Retention for PendingFreeSpans (exe+0x370A7CB) & ChangedGroups (exe+0x1FE4A1A):
//     Stock shrinks both arrays after every burst, forcing repeated VirtualAlloc/free churn on the next
//     frame's burst. Retained up to bounded ceilings (524,288 entries: 4 MiB / 2 MiB) while
//     LumenKeepArrayCapacity is active (respecting MemoryRelief RAM/commit/shared-GPU pressure).
//
//  4. Loop A Hash & Ordered-Array Pre-Size (exe+0x1F96197 -> 0x1F6D880):
//     Stock builds a temporary robin-hood dedup set ([rbp+0xB0]) and TConcurrentLinearArrayAllocator
//     ordered index list ([rbp+0xA0]) from zero capacity on every removal burst, triggering repeated
//     rehashes and copies. On the first insert of a scene iteration (H->meta == nullptr), reads the
//     exact removal-record counts from [rbp+0x18] (H - 0x98), pre-sizes H via stock rehash (0x1F87220)
//     and reserves [rbp+0xA0] via stock TConcurrentLinearArrayAllocator reserve (0x1DA2510), then
//     forwards to stock insert with recomputed (dist=0, slot=key&mask).
//
//  5. Loop B Pure-Store Group Reset Fast Path (exe+0x1F96250..0x1F9662F):
//     Stock suffers two per-iteration store-forwarding stalls (0x1F964D5 and 0x1F96567) plus
//     no-op RemoveMeshCards(MeshCardsIndex < 0) and TBitArray::SetRange calls for every removed
//     group. Replaced via a 13-byte call adapter with its own registered unwind record (avoiding the
//     3-level chained unwind info of 0x1F95F8E..0x1F966CF). Processes every consecutive run of
//     pure-store groups with strict pre-mutation guards and exact 76-byte reset (+0x44..47 zeroed,
//     +0x4C..4F preserved); hands any group needing growth, FMemory::Free, RT-map removal, or real
//     RemoveMeshCards back to stock cleanly, then re-enters on the next loop iteration.
//
//  6. Single-Pass Fused Loop A + Loop B (exe+0x1F96008..0x1F96022):
//     Stock Loop A touches every removed FLumenPrimitiveGroup (80 bytes inside a ~280-450 MB array)
//     in random order to remove Prim from group->Primitives and insert groupIdx into a temporary
//     Robin-Hood set H + TConcurrentLinearArray GroupsToRemove, then Loop B touches every group a
//     SECOND time after it has been evicted from L3 cache. On huge ISM/foliage streaming bursts
//     (200K-386K group indices), this double random DRAM walk plus H/GroupsToRemove/PendingFreeSpans/
//     ChangedGroups growth takes 19-21 ms on one worker while RenderThread stalls at UpdateLumenScene.
//     Replaced via a call adapter at exe+0x1F96008 (with its own registered unwind record):
//       - Pre-scans PrimitivesToRemove sequentially to compute exact totalGroupRefs & maxGroupIdx
//         and pre-reserves ChangedGroupsBits, PendingFreeSpans, and ChangedGroups ONCE up front.
//       - Walks (prim, groupIdx) in a single pass with software prefetching (_mm_prefetch 16 ahead)
//         across both cache lines of FLumenPrimitiveGroup.
//       - For solo-primitive, non-heightfield, inline-storage, cardless, non-RT-map groups (~98%+ of
//         foliage/ISM removals): performs the exact 76-byte reset, PendingFreeSpans append, AllocBits
//         clear, and ChangedGroups mark inline on the single DRAM touch — completely bypassing Robin-
//         Hood set H, GroupsToRemove, and Loop B.
//       - For shared, multi-primitive, Secondary!=null, heightfield, card-bearing, or RT-map groups:
//         runs exact Loop A removal + HeightfieldRemoveAtSwap and deduplicates into GroupsToRemove via
//         a reusable O(unique-groups)-cleared 2-bit-per-group state bitset so stock Loop B handles
//         only the ~1-2% fallback groups.
//       - PendingFreeSpans is immediately sorted by Consolidate; ChangedGroups is an unordered unique
//         set scattered by PrimitiveGroupUpload -> 100% bit-identical to stock.
//
// 100% bit-identical to stock, baseline x64 (no AVX/BMI), zero INI knobs, GPU/CPU/scene universal.
#include "common.h"
#include "rollback_safe.h"

#include <emmintrin.h>
#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace opf {
namespace {

struct FSpan {
    int32_t start;
    int32_t length;
};
static_assert(sizeof(FSpan) == 8, "FSpan size");

using SortFn = void (*)(FSpan* data, int32_t num, uint8_t predVal, void* predPtr);
using PendingResizeFn = void (*)(uint8_t* arr, int32_t oldNum);
using ChangedResizeFn = void (*)(uint8_t* arr, int32_t req);
using HashInsertFn = void (*)(uint8_t* hash, uint8_t dist, uint8_t* hash2, uint32_t slot, int32_t key1, int32_t key2, uint8_t flag);
using HashRehashFn = void (*)(uint8_t* hash, uint32_t buckets);
using ArrReserveFn = void (*)(uint8_t* arr, uint32_t count);
using HeightfieldRemoveFn = void (*)(uint8_t* arr, int32_t index, int32_t count, uint8_t allowShrink);
using PendingGrowFn = void (*)(uint8_t* arr, int32_t oldNum);
using ChangedGrowFn = void (*)(uint8_t* arr, int32_t oldNum);
using ChangedBitsAddFn = int32_t (*)(uint8_t* bits, uint8_t val, int32_t count);
using ConsolidateFn = void (*)(uint8_t* spanAlloc);

// ---- Byte patterns (build 19115871 RVAs in comments; each verified unique in .text) ----

// 1. FSpanAllocator::Consolidate sort call (exe+0x370A53A, call at +26 = 0x370A554 -> 0x14F8030)
//    and function entry (exe+0x370A500 = sortCall - 0x54, 15-byte prologue with 0 RIP-rel ops).
constexpr char kConsolidateSortPat[] =
    "4C 8D 4D B7 44 0F B6 45 B7 48 83 C1 70 8B 96 C8 00 00 00 48 85 C0 48 0F 45 C8 E8 ?? ?? ?? ?? 8B 56 68 45 33 C0";
constexpr size_t kConsolidateSortCallOff = 26;
constexpr char kConsolidateEntryPat[] = "40 55 56 48 8D 6C 24 B1 48 81 EC B8 00 00 00";
constexpr size_t kConsolidateEntryBackOff = 0x54;
constexpr size_t kConsolidatePrologLen = 15;

// 2. FSpanAllocator::Consolidate PendingFreeSpans.Empty(OldNum) (exe+0x370A7B1, call at +26 = 0x370A7CB -> 0x21A2660)
constexpr char kPendingResizePat[] =
    "85 D2 78 49 C7 86 C8 00 00 00 00 00 00 00 39 96 CC 00 00 00 74 0D 48 8D 4E 70 E8 ?? ?? ?? ?? 4C 8B 45 17 C7 46 08 00 00 00 00";
constexpr size_t kPendingResizeCallOff = 26;

// 3. UpdateLumenScene ChangedGroups reset (exe+0x1FE49FC, call at +30 = 0x1FE4A1A -> 0xDE67D0; excludes 0x1FE49D3 hook)
constexpr char kChangedResetPat[] =
    "81 BB 8C 01 00 00 00 04 00 00 89 B3 88 01 00 00 74 11 BA 00 04 00 00 48 8D 8B 80 01 00 00 E8 ?? ?? ?? ?? 89 B3 A8 01 00 00";
constexpr size_t kChangedResetCallOff = 30;

// 4. UpdateLumenMeshCards PrimitiveGroupUpload entry (exe+0x1F41EC3; patch at +27 = 0x1F41EDE, len 18; exit je at +21)
constexpr char kUploadSitePat[] =
    "4C 8B 97 80 01 00 00 48 63 87 88 01 00 00 4D 8D 1C 82 4D 3B D3 0F 84 ?? ?? ?? ?? "
    "F3 0F 10 25 ?? ?? ?? ?? 66 66 0F 1F 84 00 00 00 00 00 4D 63 02 44 3B 87 B8 01 00 00";
constexpr size_t kUploadJeOff = 21;
constexpr size_t kUploadPatchOff = 27;
constexpr size_t kUploadPatchLen = 18;

// 5. UpdateLumenScenePrimitives Loop A hash insert call (exe+0x1F9617B, insert call at +28 = 0x1F96197, arrGrow at +66 = 0x1F961BD)
constexpr char kLoopAInsertPat[] =
    "88 5C 24 30 4C 8D 85 B0 00 00 00 44 89 74 24 28 48 8D 8D B0 00 00 00 44 89 74 24 20 E8 ?? ?? ?? ?? "
    "48 63 B5 A8 00 00 00 8D 46 01 89 85 A8 00 00 00 3B 85 AC 00 00 00 76 0E 8B D6 48 8D 8D A0 00 00 00 E8 ?? ?? ?? ??";
constexpr size_t kLoopAInsertCallOff = 28;
constexpr size_t kLoopAArrGrowCallOff = 66;
// Inside HashInsert (0x1F6D880 + 0x187 = 0x1F6DA07): call HashRehash (0x1F87220) at +27 (0x1F6DA22)
constexpr char kHashRehashCallPat[] =
    "8B 41 20 33 FF 85 C0 8D 14 45 02 00 00 00 B8 04 00 00 00 0F 44 D7 3B D0 0F 42 D0 E8";
constexpr size_t kHashRehashSearchLen = 0x200;
constexpr size_t kHashRehashCallOff = 27;
// TConcurrentLinearArrayAllocator::Reserve for 4-byte elements (0x1DA2510), disambiguated by matching ResizeAllocation target of arrGrow
constexpr char kArrReserve4Pat[] =
    "3B 51 0C 74 14 89 51 0C 44 8B C2 8B 51 08 41 B9 04 00 00 00 E9 ?? ?? ?? ?? C3";
constexpr size_t kArrReserveJmpOff = 20;
constexpr char kArrGrowTailPat[] = "41 B9 04 00 00 00 49 8B CA 0F 4F D0 41 89 52 0C 44 8B C2 41 8B D3 48 83 C4 28 E9";
constexpr size_t kArrGrowTailJmpOff = 26;

// 6. UpdateLumenScenePrimitives Loop B head (exe+0x1F96250, 13 bytes) + back-edge check at +0x3CC (0x1F9661C)
constexpr char kLoopBHeadPat[] =
    "4C 63 23 49 8B CD 49 8B B5 B0 01 00 00 41 8B D4 44 89 64 24 40 4F 8D 34 A4 49 C1 E6 04 49 03 F6 E8 ?? ?? ?? ??";
constexpr size_t kLoopBPatchLen = 13;
constexpr size_t kLoopBRemoveCardsCallOff = 0x20;
constexpr char kLoopBBackEdgePat[] = "48 83 C3 04 48 89 5C 24 48 48 3B 5D C0 0F 85 ?? ?? ?? ?? 0F B6 5C 24 44";
constexpr size_t kLoopBBackEdgeOff = 0x3CC;  // 0x1F9661C - 0x1F96250
constexpr size_t kLoopBBackJneOff = 13;      // 0x1F96629 - 0x1F9661C
constexpr size_t kLoopBExitOff = 0x3DF;      // 0x1F9662F - 0x1F96250
constexpr char kRemoveCardsNegEarlyPat[] = "49 63 46 1C 85 C0 0F 88";
constexpr size_t kRemoveCardsNegEarlyOff = 0x45;

// 7. Single-Pass Fused Loop A + Loop B entry (exe+0x1F96008, 26 bytes up to cmp rdi, rax at +26 / je 0x1F96209 at +29)
constexpr char kLoopAEntryPat[] =
    "49 63 85 38 09 00 00 49 8B BD 30 09 00 00 48 8D 0C 80 48 8D 04 CF "
    "48 89 45 C0 48 3B F8 0F 84 ?? ?? ?? ?? 48 8D 4F 20 48 89 4C 24 48";
constexpr size_t kLoopAEntryPatchLen = 26;
constexpr size_t kLoopAEntryJeOff = 29;
constexpr char kLoopAHeightfieldPat[] =
    "8B D1 41 B1 01 49 8D 8D 70 03 00 00 45 8B C3 E8 ?? ?? ?? ?? 4C 8B 85 B8 00 00 00";
constexpr size_t kLoopAHeightfieldCallOff = 15;
constexpr char kLoopBPendingGrowPat[] =
    "8D 46 01 89 47 58 3B 47 5C 76 0A 8B D6 48 8B CF E8 ?? ?? ?? ?? 48 8B 47 50 49 8D 8D C0 01 00 00";
constexpr size_t kLoopBPendingGrowCallOff = 16;
constexpr char kLoopBChangedBitsAddPat[] =
    "8B 4F 28 3B C1 7E 16 45 8D 44 24 40 33 D2 41 83 E0 C0 44 2B C1 49 8B CF E8 ?? ?? ?? ??";
constexpr size_t kLoopBChangedBitsAddCallOff = 24;
constexpr char kLoopBChangedGrowPat[] =
    "4C 63 77 08 41 8D 46 01 89 47 08 3B 47 0C 76 0B 41 8B D6 48 8B CF E8 ?? ?? ?? ?? 48 8B 07 49 8B CF";
constexpr size_t kLoopBChangedGrowCallOff = 22;

// ---- Policy bounds ----
constexpr int32_t kSortMinFast = 64;
constexpr int32_t kSortMaxRadix = 524288;          // 2^19 spans -> 8 MiB dual-buffer scratch
constexpr uint64_t kSortMaxBitmapRange = 1ull << 26;  // 64M bits -> 8 MiB bitmap scratch
constexpr int32_t kPendingKeepCap = 524288;        // 4 MiB max retained PendingFreeSpans
constexpr int32_t kChangedKeepCap = 524288;        // 2 MiB max retained ChangedGroups
constexpr uint64_t kLoopAPresizeMin = 64;
constexpr uint64_t kLoopAPresizeMax = 524288;      // transient per-frame dedup cap
constexpr uint64_t kUploadMaxList = 1ull << 26;
constexpr int32_t kFusedMaxGroups = 32000000;
constexpr int32_t kFusedMaxPreReserve = 2000000;
constexpr size_t kFusedKeepScratchBytes = 2u << 20;

// ---- Runtime state ----
SortFn g_origSort = nullptr;
PendingResizeFn g_origPendingResize = nullptr;
ChangedResizeFn g_origChangedResize = nullptr;
HashInsertFn g_origHashInsert = nullptr;
HashRehashFn g_hashRehash = nullptr;
ArrReserveFn g_arrReserve = nullptr;
HeightfieldRemoveFn g_heightfieldRemove = nullptr;
PendingGrowFn g_pendingGrow = nullptr;
ChangedGrowFn g_changedGrow = nullptr;
ChangedBitsAddFn g_changedBitsAdd = nullptr;
ConsolidateFn g_origConsolidate = nullptr;
std::atomic<bool> g_keepCapacityOn{false};
bool g_installed = false;

// ---- Telemetry counters ----
std::atomic<uint64_t> s_sortSmall{0}, s_sortAsc{0}, s_sortBitmap{0}, s_sortBitmapElems{0};
std::atomic<uint64_t> s_sortRadix{0}, s_sortRadixElems{0}, s_sortFallback{0};
std::atomic<uint64_t> s_consolBmp{0}, s_consolBmpElems{0}, s_consolGeneral{0}, s_consolReused{0}, s_consolFallback{0};
std::atomic<uint64_t> s_uploadFast{0}, s_uploadElems{0}, s_uploadEmpty{0}, s_uploadFallback{0};
std::atomic<uint64_t> s_pendingKept{0}, s_pendingStock{0}, s_changedKept{0}, s_changedStock{0};
std::atomic<uint64_t> s_loopAPresized{0}, s_loopAArrPresized{0};
std::atomic<uint64_t> s_loopBFast{0}, s_loopBStock{0}, s_loopBBursts{0};
std::atomic<uint64_t> s_loopBMaxBurst{0};
std::atomic<uint64_t> s_fusedCalls{0}, s_fusedFast{0}, s_fusedFbGroups{0}, s_fusedBailout{0};
std::atomic<uint64_t> s_fusedPrePend{0}, s_fusedPreChg{0}, s_fusedMaxBatch{0};
std::atomic<uint64_t> s_fusedParallel{0}, s_sortParallel{0};

constexpr int kMaxParWorkers = 6;
constexpr uint64_t kFusedParMinRefs = 16384;
constexpr int32_t kSortParMinElems = 32768;
constexpr size_t kSortParMinWords = 1024;

inline int ParallelWorkerCount()
{
    static const int cached = [] {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        int w = static_cast<int>(si.dwNumberOfProcessors / 2u);
        if (w < 2) w = 1;
        if (w > kMaxParWorkers) w = kMaxParWorkers;
        return w;
    }();
    return cached;
}

inline uint32_t Popcnt64(uint64_t x)
{
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return static_cast<uint32_t>((x * 0x0101010101010101ull) >> 56);
}

struct ParDispatch {
    void (*fn)(int worker, void* ctx);
    void* ctx;
    std::atomic<int> nextWorker;
};

void CALLBACK ParTpCallback(PTP_CALLBACK_INSTANCE, PVOID context, PTP_WORK)
{
    auto* const d = static_cast<ParDispatch*>(context);
    const int w = d->nextWorker.fetch_add(1, std::memory_order_relaxed);
    d->fn(w, d->ctx);
}

void RunParallelWork(int workers, void (*fn)(int, void*), void* ctx)
{
    if (workers <= 1) {
        fn(0, ctx);
        return;
    }
    ParDispatch d{fn, ctx, {1}};
    PTP_WORK work = CreateThreadpoolWork(ParTpCallback, &d, nullptr);
    if (!work) {
        for (int w = 0; w < workers; ++w) fn(w, ctx);
        return;
    }
    for (int w = 1; w < workers; ++w) SubmitThreadpoolWork(work);
    fn(0, ctx);
    WaitForThreadpoolWorkCallbacks(work, FALSE);
    CloseThreadpoolWork(work);
}

inline void UpdateMax(std::atomic<uint64_t>& dst, uint64_t val)
{
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (val > cur && !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

// ============================================================================
// 1. Consolidate Hybrid Sort (3-slot atomic scratch pool, concurrent-safe)
// ============================================================================

constexpr int kScratchSlots = 4;
constexpr size_t kMaxScratchBytes = 8u << 20;  // 8 MiB per slot

struct ScratchSlot {
    std::atomic<bool> inUse{false};
    uint8_t* mem = nullptr;
    size_t cap = 0;
};
ScratchSlot g_scratch[kScratchSlots];

int AcquireScratch(size_t needBytes, uint8_t** outMem)
{
    if (needBytes == 0 || needBytes > kMaxScratchBytes) return -1;
    for (int i = 0; i < kScratchSlots; ++i) {
        bool expected = false;
        if (!g_scratch[i].inUse.compare_exchange_strong(expected, true, std::memory_order_acquire)) continue;
        if (g_scratch[i].cap < needBytes) {
            size_t allocBytes = (needBytes + 65535u) & ~size_t(65535u);
            if (allocBytes > kMaxScratchBytes) allocBytes = kMaxScratchBytes;
            uint8_t* next = static_cast<uint8_t*>(VirtualAlloc(nullptr, allocBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!next) {
                g_scratch[i].inUse.store(false, std::memory_order_release);
                return -1;
            }
            if (g_scratch[i].mem) VirtualFree(g_scratch[i].mem, 0, MEM_RELEASE);
            g_scratch[i].mem = next;
            g_scratch[i].cap = allocBytes;
        }
        *outMem = g_scratch[i].mem;
        return i;
    }
    return -1;
}

void ReleaseScratch(int idx)
{
    if (idx >= 0 && idx < kScratchSlots) {
        g_scratch[idx].inUse.store(false, std::memory_order_release);
    }
}

void RadixPass8(const FSpan* src, FSpan* dst, int32_t n, unsigned shift)
{
    uint32_t count[256] = {};
    for (int32_t i = 0; i < n; ++i) {
        ++count[(static_cast<uint32_t>(src[i].start) >> shift) & 0xFFu];
    }
    uint32_t sum = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t c = count[b];
        count[b] = sum;
        sum += c;
    }
    for (int32_t i = 0; i < n; ++i) {
        const uint32_t bucket = (static_cast<uint32_t>(src[i].start) >> shift) & 0xFFu;
        dst[count[bucket]++] = src[i];
    }
}

void FastConsolidateSortImpl(FSpan* data, int32_t num, uint8_t predVal, void* predPtr, SortFn stockFn)
{
    if (!data || num < kSortMinFast) {
        s_sortSmall.fetch_add(1, std::memory_order_relaxed);
        stockFn(data, num, predVal, predPtr);
        return;
    }

    int32_t minS = data[0].start;
    int32_t maxS = minS;
    bool allUnit = (data[0].length == 1);
    bool anyNeg = (minS < 0);
    bool strictAsc = true;
    int32_t prevS = minS;

    for (int32_t i = 1; i < num; ++i) {
        const int32_t s = data[i].start;
        if (s < minS) minS = s;
        if (s > maxS) maxS = s;
        if (s <= prevS) strictAsc = false;
        prevS = s;
        if (s < 0) anyNeg = true;
        if (data[i].length != 1) allUnit = false;
    }

    if (anyNeg) {
        s_sortFallback.fetch_add(1, std::memory_order_relaxed);
        stockFn(data, num, predVal, predPtr);
        return;
    }
    if (strictAsc) {
        s_sortAsc.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const uint64_t range = static_cast<uint64_t>(maxS) - static_cast<uint64_t>(minS) + 1ull;

    // Path A: relative 64-bit bitmap for unit-length spans in a compact range.
    if (allUnit && range <= kSortMaxBitmapRange && range <= 512ull * static_cast<uint64_t>(num)) {
        const size_t words = static_cast<size_t>((range + 63ull) >> 6);
        uint8_t* raw = nullptr;
        const int slot = AcquireScratch(words * sizeof(uint64_t), &raw);
        if (slot >= 0) {
            auto* const bits = reinterpret_cast<uint64_t*>(raw);
            memset(bits, 0, words * sizeof(uint64_t));
            bool dup = false;
            for (int32_t i = 0; i < num; ++i) {
                const uint32_t off = static_cast<uint32_t>(data[i].start - minS);
                const uint64_t mask = 1ull << (off & 63u);
                uint64_t& w = bits[off >> 6];
                if (w & mask) {
                    dup = true;
                    break;
                }
                w |= mask;
            }
            if (dup) {
                ReleaseScratch(slot);
                s_sortFallback.fetch_add(1, std::memory_order_relaxed);
                stockFn(data, num, predVal, predPtr);
                return;
            }
            const int parW = (num >= kSortParMinElems && words >= kSortParMinWords) ? ParallelWorkerCount() : 1;
            if (parW > 1) {
                struct SortExtractCtx {
                    const uint64_t* bits;
                    FSpan* data;
                    int32_t minS;
                    size_t wStart[kMaxParWorkers];
                    size_t wEnd[kMaxParWorkers];
                    int32_t outBase[kMaxParWorkers];
                } sctx{};
                sctx.bits = bits;
                sctx.data = data;
                sctx.minS = minS;
                int32_t running = 0;
                for (int w = 0; w < parW; ++w) {
                    const size_t lo = (static_cast<size_t>(w) * words) / static_cast<size_t>(parW);
                    const size_t hi = (static_cast<size_t>(w + 1) * words) / static_cast<size_t>(parW);
                    sctx.wStart[w] = lo;
                    sctx.wEnd[w] = hi;
                    sctx.outBase[w] = running;
                    uint32_t cnt = 0;
                    for (size_t wi = lo; wi < hi; ++wi) cnt += Popcnt64(bits[wi]);
                    running += static_cast<int32_t>(cnt);
                }
                RunParallelWork(parW, [](int w, void* rawCtx) {
                    auto* const c = static_cast<SortExtractCtx*>(rawCtx);
                    int32_t out = c->outBase[w];
                    const int32_t baseMin = c->minS;
                    for (size_t wi = c->wStart[w]; wi < c->wEnd[w]; ++wi) {
                        uint64_t word = c->bits[wi];
                        while (word) {
                            unsigned long bit = 0;
                            _BitScanForward64(&bit, word);
                            c->data[out].start = baseMin + static_cast<int32_t>((wi << 6) | bit);
                            c->data[out].length = 1;
                            ++out;
                            word &= (word - 1);
                        }
                    }
                }, &sctx);
                s_sortParallel.fetch_add(1, std::memory_order_relaxed);
            } else {
                int32_t out = 0;
                for (size_t wi = 0; wi < words; ++wi) {
                    uint64_t w = bits[wi];
                    while (w) {
                        unsigned long bit = 0;
                        _BitScanForward64(&bit, w);
                        data[out].start = minS + static_cast<int32_t>((wi << 6) | bit);
                        data[out].length = 1;
                        ++out;
                        w &= (w - 1);
                    }
                }
            }
            ReleaseScratch(slot);
            s_sortBitmap.fetch_add(1, std::memory_order_relaxed);
            s_sortBitmapElems.fetch_add(static_cast<uint64_t>(num), std::memory_order_relaxed);
            return;
        }
    }

    // Path B: stable 3/4-pass 8-bit LSD radix sort for general spans or sparse ranges.
    if (num <= kSortMaxRadix) {
        uint8_t* raw = nullptr;
        const size_t bytes = static_cast<size_t>(num) * sizeof(FSpan) * 2u;
        const int slot = AcquireScratch(bytes, &raw);
        if (slot >= 0) {
            auto* const bufA = reinterpret_cast<FSpan*>(raw);
            auto* const bufB = bufA + num;
            RadixPass8(data, bufA, num, 0);
            RadixPass8(bufA, bufB, num, 8);
            RadixPass8(bufB, bufA, num, 16);
            const bool needPass3 = ((static_cast<uint32_t>(minS) ^ static_cast<uint32_t>(maxS)) >> 24) != 0;
            if (needPass3) RadixPass8(bufA, bufB, num, 24);
            const FSpan* const sorted = needPass3 ? bufB : bufA;

            bool dup = false;
            for (int32_t i = 1; i < num; ++i) {
                if (sorted[i].start <= sorted[i - 1].start) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                ReleaseScratch(slot);
                s_sortFallback.fetch_add(1, std::memory_order_relaxed);
                stockFn(data, num, predVal, predPtr);
                return;
            }
            memcpy(data, sorted, static_cast<size_t>(num) * sizeof(FSpan));
            ReleaseScratch(slot);
            s_sortRadix.fetch_add(1, std::memory_order_relaxed);
            s_sortRadixElems.fetch_add(static_cast<uint64_t>(num), std::memory_order_relaxed);
            return;
        }
    }

    s_sortFallback.fetch_add(1, std::memory_order_relaxed);
    stockFn(data, num, predVal, predPtr);
}

void ConsolidateSortHook(FSpan* data, int32_t num, uint8_t predVal, void* predPtr)
{
    FastConsolidateSortImpl(data, num, predVal, predPtr, g_origSort);
}

// ============================================================================
// 2. PrimitiveGroupUpload Full Loop Replacement (exe+0x1F41EDE)
// ============================================================================

uint8_t FastPrimitiveGroupUploadImpl(const uint8_t* lsd, uint8_t* ub, const int32_t* begin, const int32_t* end)
{
    if (!lsd || !ub || !begin || !end || end < begin) {
        s_uploadFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const uintptr_t byteDiff = reinterpret_cast<uintptr_t>(end) - reinterpret_cast<uintptr_t>(begin);
    if ((byteDiff & 3u) != 0) {
        s_uploadFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const uint64_t n64 = byteDiff >> 2;
    if (n64 == 0 || n64 > kUploadMaxList) {
        s_uploadFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    auto* const scatter = *reinterpret_cast<uint32_t* const*>(ub + 0x00);
    auto* const payload = *reinterpret_cast<uint8_t* const*>(ub + 0x08);
    const uint32_t curNum = *reinterpret_cast<const uint32_t*>(ub + 0x10);
    const uint32_t maxNum = *reinterpret_cast<const uint32_t*>(ub + 0x14);
    const uint32_t stride = *reinterpret_cast<const uint32_t*>(ub + 0x18);
    if (!scatter || !payload || curNum != 0 || stride != 0x20u || n64 > maxNum) {
        s_uploadFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    // Non-default FP rounding mode: defer to stock so constant-zero null-group substitution stays exact.
    if ((_mm_getcsr() & 0x6000u) != 0u) {
        s_uploadFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    const uint8_t* const groupsData = *reinterpret_cast<const uint8_t* const*>(lsd + 0x1B0);
    const int32_t groupsNum = *reinterpret_cast<const int32_t*>(lsd + 0x1B8);
    const int32_t bitsNum = *reinterpret_cast<const int32_t*>(lsd + 0x1D8);
    if (groupsNum < 0 || bitsNum < 0 || (groupsNum > 0 && !groupsData)) {
        s_uploadFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const uint32_t* bitsWords = *reinterpret_cast<const uint32_t* const*>(lsd + 0x1D0);
    if (!bitsWords) bitsWords = reinterpret_cast<const uint32_t*>(lsd + 0x1C0);

    // Preflight all indices for negativity BEFORE writing any mapped GPU memory (stock uses signed sar).
    const uint32_t n = static_cast<uint32_t>(n64);
    for (uint32_t i = 0; i < n; ++i) {
        if (begin[i] < 0) {
            s_uploadFallback.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }

    const __m128 half = _mm_set_ss(0.5f);
    const __m128i kNullLo = _mm_setr_epi32(0, 0, 0, -1);
    const __m128i kNullHi = _mm_setzero_si128();

    uint32_t out = 0;
    uint32_t emptyCount = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t idx = begin[i];
        if (idx >= groupsNum) continue;

        scatter[out] = static_cast<uint32_t>(idx);
        uint8_t* const dst = payload + static_cast<size_t>(out) * 32u;
        ++out;

        const bool allocated =
            (idx < bitsNum) && (((bitsWords[static_cast<uint32_t>(idx) >> 5] >> (static_cast<uint32_t>(idx) & 31u)) & 1u) != 0);
        if (!allocated) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), kNullLo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), kNullHi);
            ++emptyCount;
            continue;
        }

        const uint8_t* const g = groupsData + static_cast<size_t>(idx) * 80u;
        const __m128 minX = _mm_load_ss(reinterpret_cast<const float*>(g + 0x24));
        const __m128 minY = _mm_load_ss(reinterpret_cast<const float*>(g + 0x28));
        const __m128 minZ = _mm_load_ss(reinterpret_cast<const float*>(g + 0x2C));
        const __m128 maxX = _mm_load_ss(reinterpret_cast<const float*>(g + 0x30));
        const __m128 maxY = _mm_load_ss(reinterpret_cast<const float*>(g + 0x34));
        const __m128 maxZ = _mm_load_ss(reinterpret_cast<const float*>(g + 0x38));

        // Exact stock SSE operand order (exe+0x1F41F7A..0x1F4201F):
        //   center = {(maxX + minX)*0.5, (minY + maxY)*0.5, (minZ + maxZ)*0.5}
        //   extent = {(maxX - minX)*0.5, (maxY - minY)*0.5, (maxZ - minZ)*0.5}
        const __m128 cx = _mm_mul_ss(_mm_add_ss(maxX, minX), half);
        const __m128 cy = _mm_mul_ss(_mm_add_ss(minY, maxY), half);
        const __m128 cz = _mm_mul_ss(_mm_add_ss(minZ, maxZ), half);

        const __m128 ex = _mm_mul_ss(_mm_sub_ss(maxX, minX), half);
        const __m128 ey = _mm_mul_ss(_mm_sub_ss(maxY, minY), half);
        const __m128 ez = _mm_mul_ss(_mm_sub_ss(maxZ, minZ), half);

        const int32_t mcRaw = *reinterpret_cast<const int32_t*>(g + 0x1C);
        const int32_t mcVal = mcRaw < 0 ? -1 : mcRaw;
        const int32_t flags = (g[0x44] != 0 ? 1 : 0) | (g[0x45] != 0 ? 2 : 0) | (g[0x46] != 0 ? 4 : 0) | (g[0x47] != 0 ? 8 : 0);

        const __m128 mcPs = _mm_castsi128_ps(_mm_cvtsi32_si128(mcVal));
        const __m128 flPs = _mm_castsi128_ps(_mm_cvtsi32_si128(flags));
        const __m128 lo = _mm_movelh_ps(_mm_unpacklo_ps(cx, cy), _mm_unpacklo_ps(cz, mcPs));
        const __m128 hi = _mm_movelh_ps(_mm_unpacklo_ps(ex, ey), _mm_unpacklo_ps(ez, flPs));

        _mm_storeu_ps(reinterpret_cast<float*>(dst), lo);
        _mm_storeu_ps(reinterpret_cast<float*>(dst + 16), hi);
    }

    *reinterpret_cast<uint32_t*>(ub + 0x10) = out;
    s_uploadFast.fetch_add(1, std::memory_order_relaxed);
    s_uploadElems.fetch_add(out, std::memory_order_relaxed);
    s_uploadEmpty.fetch_add(emptyCount, std::memory_order_relaxed);
    return 1;
}

// ============================================================================
// 3. Capacity Retention (PendingFreeSpans & ChangedGroups)
// ============================================================================

void PendingResizeImpl(uint8_t* arr, int32_t req, bool keepOn, PendingResizeFn stockFn)
{
    if (keepOn && arr && req >= 0) {
        const void* const sec = *reinterpret_cast<void* const*>(arr + 0x50);
        const int32_t num = *reinterpret_cast<const int32_t*>(arr + 0x58);
        const int32_t max = *reinterpret_cast<const int32_t*>(arr + 0x5C);
        if (num == 0 && max > 10 && sec != nullptr && max >= req && max <= kPendingKeepCap) {
            s_pendingKept.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    s_pendingStock.fetch_add(1, std::memory_order_relaxed);
    stockFn(arr, req);
}

void PendingResizeHook(uint8_t* arr, int32_t req)
{
    PendingResizeImpl(arr, req, g_keepCapacityOn.load(std::memory_order_relaxed), g_origPendingResize);
}

void ChangedResizeImpl(uint8_t* arr, int32_t req, bool keepOn, ChangedResizeFn stockFn)
{
    if (keepOn && arr && req >= 0) {
        const void* const data = *reinterpret_cast<void* const*>(arr + 0x00);
        const int32_t num = *reinterpret_cast<const int32_t*>(arr + 0x08);
        const int32_t max = *reinterpret_cast<const int32_t*>(arr + 0x0C);
        if (num == 0 && data != nullptr && max > req && max >= 0x400 && max <= kChangedKeepCap) {
            s_changedKept.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    s_changedStock.fetch_add(1, std::memory_order_relaxed);
    stockFn(arr, req);
}

void ChangedResizeHook(uint8_t* arr, int32_t req)
{
    ChangedResizeImpl(arr, req, g_keepCapacityOn.load(std::memory_order_relaxed), g_origChangedResize);
}

// ============================================================================
// 4. Loop A Hash & Ordered-Array Pre-Size (exe+0x1F96197 -> 0x1F6D880)
// ============================================================================

void HashInsertPresizeImpl(uint8_t* hash, uint8_t dist, uint8_t* hash2, uint32_t slot, int32_t key1, int32_t key2, uint8_t flag,
                           HashInsertFn origInsert, HashRehashFn rehashFn, ArrReserveFn reserveFn)
{
    if (*reinterpret_cast<void* const*>(hash + 0x08) != nullptr) {
        origInsert(hash, dist, hash2, slot, key1, key2, flag);
        return;
    }

    // First insert of this scene iteration: verify clean initial state of H ([rbp+0xB0]) and arr ([rbp+0xA0]).
    if (hash == hash2 && rehashFn != nullptr &&
        *reinterpret_cast<const uint32_t*>(hash + 0x20) == 0 &&
        hash[0x24] == 0 &&
        *reinterpret_cast<const uint32_t*>(hash + 0x28) == 0) {
        uint8_t* const arr = hash - 0x10;
        const bool arrEmpty = (*reinterpret_cast<void* const*>(arr + 0x00) == nullptr &&
                               *reinterpret_cast<const int32_t*>(arr + 0x08) == 0 &&
                               *reinterpret_cast<const int32_t*>(arr + 0x0C) == 0);
        const uint8_t* const scene = *reinterpret_cast<const uint8_t* const*>(hash - 0x98);
        if (arrEmpty && scene != nullptr) {
            const uint8_t* const records = *reinterpret_cast<const uint8_t* const*>(scene + 0x930);
            const int32_t recNum = *reinterpret_cast<const int32_t*>(scene + 0x938);
            const int32_t groupsNum = *reinterpret_cast<const int32_t*>(scene + 0x1B8);
            if (records != nullptr && recNum > 0 && recNum <= 1000000 && groupsNum > 0 && groupsNum <= 32000000) {
                uint64_t sum = 0;
                bool valid = true;
                for (int32_t i = 0; i < recNum; ++i) {
                    const int32_t c = *reinterpret_cast<const int32_t*>(records + static_cast<size_t>(i) * 0x28u + 0x20u);
                    if (c < 0 || c > groupsNum) {
                        valid = false;
                        break;
                    }
                    sum += static_cast<uint64_t>(c);
                    if (sum >= static_cast<uint64_t>(groupsNum)) {
                        sum = static_cast<uint64_t>(groupsNum);
                        break;
                    }
                }
                if (valid && sum >= kLoopAPresizeMin && sum <= kLoopAPresizeMax) {
                    const uint32_t wantBuckets = static_cast<uint32_t>((10ull * sum + 8ull) / 9ull + 1ull);
                    rehashFn(hash, wantBuckets);
                    const uint32_t newMask = *reinterpret_cast<const uint32_t*>(hash + 0x20);
                    if (*reinterpret_cast<void* const*>(hash + 0x08) != nullptr && newMask != 0) {
                        dist = 0;
                        slot = static_cast<uint32_t>(key1) & newMask;
                        s_loopAPresized.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (reserveFn != nullptr &&
                        *reinterpret_cast<const int32_t*>(arr + 0x08) == 0 &&
                        *reinterpret_cast<const int32_t*>(arr + 0x0C) == 0) {
                        reserveFn(arr, static_cast<uint32_t>(sum));
                        s_loopAArrPresized.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
    }

    origInsert(hash, dist, hash2, slot, key1, key2, flag);
}

void HashInsertPresizeHook(uint8_t* hash, uint8_t dist, uint8_t* hash2, uint32_t slot, int32_t key1, int32_t key2, uint8_t flag)
{
    HashInsertPresizeImpl(hash, dist, hash2, slot, key1, key2, flag, g_origHashInsert, g_hashRehash, g_arrReserve);
}

// ============================================================================
// 5. Loop B Pure-Store Group Reset Fast Path (exe+0x1F96250)
// ============================================================================

int32_t* FastLoopBProcessImpl(uint8_t* scene, int32_t* cur, int32_t* end)
{
    if (!scene || !cur || !end || cur >= end) return cur;

    uint8_t* const groupsData = *reinterpret_cast<uint8_t**>(scene + 0x1B0);
    const int32_t groupsNum = *reinterpret_cast<const int32_t*>(scene + 0x1B8);
    if (!groupsData || groupsNum <= 0) return cur;

    uint8_t* const allocBitsBase = scene + 0x1C0;
    const int32_t allocBitsNum = *reinterpret_cast<const int32_t*>(allocBitsBase + 0x18);
    uint32_t* allocWords = *reinterpret_cast<uint32_t**>(allocBitsBase + 0x10);
    if (!allocWords) allocWords = reinterpret_cast<uint32_t*>(allocBitsBase);

    uint8_t* const pendingBase = scene + 0x250;
    int32_t pendingNum = *reinterpret_cast<const int32_t*>(pendingBase + 0x58);
    const int32_t pendingMax = *reinterpret_cast<const int32_t*>(pendingBase + 0x5C);
    FSpan* pendingSec = *reinterpret_cast<FSpan**>(pendingBase + 0x50);
    if (pendingNum < 0 || pendingMax < 0 || (pendingMax > 10 && !pendingSec)) return cur;
    FSpan* const pendingData = pendingSec ? pendingSec : reinterpret_cast<FSpan*>(pendingBase);

    uint8_t* const dirtyList = scene + 0x180;
    int32_t* const dirtyData = *reinterpret_cast<int32_t**>(dirtyList + 0x00);
    int32_t dirtyNum = *reinterpret_cast<const int32_t*>(dirtyList + 0x08);
    const int32_t dirtyMax = *reinterpret_cast<const int32_t*>(dirtyList + 0x0C);
    uint8_t* const dirtyBitsBase = scene + 0x190;
    const int32_t dirtyBitsNum = *reinterpret_cast<const int32_t*>(dirtyBitsBase + 0x18);
    uint32_t* dirtyWords = *reinterpret_cast<uint32_t**>(dirtyBitsBase + 0x10);
    if (!dirtyWords) dirtyWords = reinterpret_cast<uint32_t*>(dirtyBitsBase);
    if (dirtyNum < 0 || dirtyMax < 0 || dirtyBitsNum < 0) return cur;

    // Exact 76-byte stock reset constants (exe+0x1F96480..0x1F96502):
    //   +00..0F: {0, 0, 0, 0}
    //   +10..1F: {0, 1, -1, -1}
    //   +20..2F: {-1, +FLT_MAX, +FLT_MAX, +FLT_MAX}
    //   +30..3F: {-FLT_MAX, -FLT_MAX, -FLT_MAX, -1}
    //   +40..47: 0x000000003F800000ULL (1.0f at +40, ZERO at +44..47!)
    //   +48..4B: -1
    //   +4C..4F: PRESERVED!
    const __m128i kR0 = _mm_setzero_si128();
    const __m128i kR1 = _mm_setr_epi32(0, 1, -1, -1);
    const __m128i kR2 = _mm_setr_epi32(-1, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF);
    const __m128i kR3 = _mm_setr_epi32(static_cast<int>(0xFF7FFFFFu), static_cast<int>(0xFF7FFFFFu), static_cast<int>(0xFF7FFFFFu), -1);
    constexpr uint64_t kR40 = 0x000000003F800000ull;

    uint64_t processed = 0;
    while (cur < end) {
        const int32_t idx = *cur;
        if (idx < 0 || idx >= groupsNum || idx >= allocBitsNum || idx >= dirtyBitsNum) break;
        if (pendingNum >= pendingMax) break;

        const uint32_t uIdx = static_cast<uint32_t>(idx);
        const uint32_t bitMask = 1u << (uIdx & 31u);
        const uint32_t wordIdx = uIdx >> 5;
        if ((allocWords[wordIdx] & bitMask) == 0) break;

        uint8_t* const g = groupsData + static_cast<size_t>(uIdx) * 80u;
        // Require pure-store eligibility BEFORE any mutation:
        //   MeshCardsIndex < 0, RayTracingGroupMapElementId == -1, Primitives.Num == 0, Secondary == nullptr
        if (*reinterpret_cast<const int32_t*>(g + 0x1C) >= 0) break;
        if (*reinterpret_cast<const int32_t*>(g + 0x3C) != -1) break;
        if (*reinterpret_cast<const int32_t*>(g + 0x10) != 0) break;
        if (*reinterpret_cast<void* const*>(g + 0x08) != nullptr) break;

        const bool alreadyDirty = (dirtyWords[wordIdx] & bitMask) != 0;
        if (!alreadyDirty && (dirtyNum >= dirtyMax || !dirtyData)) break;

        // 1. Exact 76-byte reset (+0x4C..4F untouched).
        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x00), kR0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x10), kR1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x20), kR2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x30), kR3);
        *reinterpret_cast<uint64_t*>(g + 0x40) = kR40;
        *reinterpret_cast<int32_t*>(g + 0x48) = -1;

        // 2. Append {idx, 1} to PendingFreeSpans.
        pendingData[pendingNum].start = idx;
        pendingData[pendingNum].length = 1;
        ++pendingNum;

        // 3. Clear allocation bit.
        allocWords[wordIdx] &= ~bitMask;

        // 4. Mark dirty if previously clear.
        if (!alreadyDirty) {
            dirtyData[dirtyNum] = idx;
            ++dirtyNum;
            dirtyWords[wordIdx] |= bitMask;
        }

        ++cur;
        ++processed;
    }

    if (processed > 0) {
        *reinterpret_cast<int32_t*>(pendingBase + 0x58) = pendingNum;
        *reinterpret_cast<int32_t*>(dirtyList + 0x08) = dirtyNum;
        s_loopBFast.fetch_add(processed, std::memory_order_relaxed);
        s_loopBBursts.fetch_add(1, std::memory_order_relaxed);
        UpdateMax(s_loopBMaxBurst, processed);
    }
    if (cur < end) {
        s_loopBStock.fetch_add(1, std::memory_order_relaxed);
    }
    return cur;
}

// ============================================================================
// 6. Single-Pass Fused Loop A + Loop B (exe+0x1F96008)
// ============================================================================

struct FusedFbItem {
    int32_t r;
    int32_t k;
};

struct FusedScratch {
    std::atomic<bool> inUse{false};
    uint64_t* stateWords = nullptr;   // 2 bits per group: 0=unseen, 1=fused-done, 2=routed-to-fallback
    size_t stateCapWords = 0;
    uint32_t* dirtyWords = nullptr;   // touched indices in stateWords for O(unique) reset
    size_t dirtyCap = 0;
    int32_t* fbIndices = nullptr;     // unique fallback group indices to copy into GroupsToRemove
    size_t fbCap = 0;
    FusedFbItem* parFbBuf = nullptr;  // preallocated flat fallback item buffer for parallel workers (zero mid-reset allocs)
    size_t parFbCap = 0;
    uint32_t* parTouchedBuf = nullptr;  // preallocated flat touched-word buffer for parallel workers
    size_t parTouchedCap = 0;
};
FusedScratch g_fusedScratch;

bool EnsureFusedBuf(void** ptr, size_t* capElems, size_t needElems, size_t elemBytes)
{
    if (*capElems >= needElems) return true;
    const size_t rawBytes = needElems * elemBytes;
    const size_t allocBytes = (rawBytes + 65535u) & ~size_t(65535u);
    void* const next = VirtualAlloc(nullptr, allocBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!next) return false;
    if (*ptr) VirtualFree(*ptr, 0, MEM_RELEASE);
    *ptr = next;
    *capElems = allocBytes / elemBytes;
    return true;
}

void ReleaseFusedScratch(FusedScratch* sc, uint32_t dirtyCount)
{
    for (uint32_t i = 0; i < dirtyCount; ++i) {
        sc->stateWords[sc->dirtyWords[i]] = 0;
    }
    if (!g_keepCapacityOn.load(std::memory_order_relaxed)) {
        if (sc->stateWords && sc->stateCapWords * sizeof(uint64_t) > kFusedKeepScratchBytes) {
            VirtualFree(sc->stateWords, 0, MEM_RELEASE);
            sc->stateWords = nullptr;
            sc->stateCapWords = 0;
        }
        if (sc->dirtyWords && sc->dirtyCap * sizeof(uint32_t) > kFusedKeepScratchBytes) {
            VirtualFree(sc->dirtyWords, 0, MEM_RELEASE);
            sc->dirtyWords = nullptr;
            sc->dirtyCap = 0;
        }
        if (sc->fbIndices && sc->fbCap * sizeof(int32_t) > kFusedKeepScratchBytes) {
            VirtualFree(sc->fbIndices, 0, MEM_RELEASE);
            sc->fbIndices = nullptr;
            sc->fbCap = 0;
        }
        if (sc->parFbBuf && sc->parFbCap * sizeof(FusedFbItem) > kFusedKeepScratchBytes) {
            VirtualFree(sc->parFbBuf, 0, MEM_RELEASE);
            sc->parFbBuf = nullptr;
            sc->parFbCap = 0;
        }
        if (sc->parTouchedBuf && sc->parTouchedCap * sizeof(uint32_t) > kFusedKeepScratchBytes) {
            VirtualFree(sc->parTouchedBuf, 0, MEM_RELEASE);
            sc->parTouchedBuf = nullptr;
            sc->parTouchedCap = 0;
        }
    }
    sc->inUse.store(false, std::memory_order_release);
}

uint8_t FastFusedLoopAImpl(uint8_t* scene, uint8_t* groupsToRemoveArr, ArrReserveFn reserveFn,
                           HeightfieldRemoveFn hfRemoveFn, PendingGrowFn pendingGrowFn,
                           ChangedGrowFn changedGrowFn, ChangedBitsAddFn changedBitsAddFn)
{
    if (!scene || !groupsToRemoveArr || !reserveFn || !hfRemoveFn || !pendingGrowFn || !changedGrowFn || !changedBitsAddFn) {
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    const int32_t recNum = *reinterpret_cast<const int32_t*>(scene + 0x938);
    if (recNum <= 0) {
        return 1;
    }
    const uint8_t* const records = *reinterpret_cast<const uint8_t* const*>(scene + 0x930);
    if (!records || recNum > 1000000) {
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    // Verify GroupsToRemove ([rbp+0xA0]) starts clean.
    if (*reinterpret_cast<void* const*>(groupsToRemoveArr + 0x00) != nullptr ||
        *reinterpret_cast<const int32_t*>(groupsToRemoveArr + 0x08) != 0 ||
        *reinterpret_cast<const int32_t*>(groupsToRemoveArr + 0x0C) != 0) {
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const groupsData = *reinterpret_cast<uint8_t**>(scene + 0x1B0);
    const int32_t groupsNum = *reinterpret_cast<const int32_t*>(scene + 0x1B8);
    if (!groupsData || groupsNum <= 0 || groupsNum > kFusedMaxGroups) {
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const allocBitsBase = scene + 0x1C0;
    const int32_t allocBitsNum = *reinterpret_cast<const int32_t*>(allocBitsBase + 0x18);
    uint32_t* allocWords = *reinterpret_cast<uint32_t**>(allocBitsBase + 0x10);
    if (!allocWords) allocWords = reinterpret_cast<uint32_t*>(allocBitsBase);

    uint8_t* const pendingBase = scene + 0x250;
    const int32_t origPendingNum = *reinterpret_cast<const int32_t*>(pendingBase + 0x58);
    int32_t pendingMax = *reinterpret_cast<const int32_t*>(pendingBase + 0x5C);
    FSpan* pendingSec = *reinterpret_cast<FSpan**>(pendingBase + 0x50);
    if (origPendingNum < 0 || pendingMax < 0 || (pendingMax > 10 && !pendingSec)) {
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const dirtyList = scene + 0x180;
    const int32_t origDirtyNum = *reinterpret_cast<const int32_t*>(dirtyList + 0x08);
    int32_t dirtyMax = *reinterpret_cast<const int32_t*>(dirtyList + 0x0C);
    uint8_t* const dirtyBitsBase = scene + 0x190;
    int32_t dirtyBitsNum = *reinterpret_cast<const int32_t*>(dirtyBitsBase + 0x18);
    if (origDirtyNum < 0 || dirtyMax < 0 || allocBitsNum < 0 || dirtyBitsNum < 0) {
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    // 1. Read-only sequential pre-scan: validate every index, sum total group references, and find maxGroupIdx.
    uint64_t totalRefs = 0;
    int32_t maxGroupIdx = -1;
    for (int32_t r = 0; r < recNum; ++r) {
        const uint8_t* const rec = records + static_cast<size_t>(r) * 0x28u;
        const int32_t cnt = *reinterpret_cast<const int32_t*>(rec + 0x20);
        if (cnt < 0 || cnt > groupsNum) {
            s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        if (cnt == 0) continue;
        const int32_t* idxArr = *reinterpret_cast<const int32_t* const*>(rec + 0x18);
        if (!idxArr) idxArr = reinterpret_cast<const int32_t*>(rec + 0x10);
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t idx = idxArr[k];
            if (idx < 0 || idx >= groupsNum) {
                s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
                return 0;
            }
            if (idx > maxGroupIdx) maxGroupIdx = idx;
        }
        totalRefs += static_cast<uint64_t>(cnt);
        if (totalRefs > 4000000ull) {
            s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }
    if (totalRefs == 0) {
        return 1;
    }

    const uint32_t maxUnique = static_cast<uint32_t>(
        totalRefs < static_cast<uint64_t>(groupsNum) ? totalRefs : static_cast<uint64_t>(groupsNum));

    // 2. Acquire scratch bitset & fallback buffer BEFORE any mutation to scene state.
    bool expected = false;
    if (!g_fusedScratch.inUse.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const size_t needWords = (static_cast<size_t>(maxGroupIdx) >> 5) + 1u;
    if (!EnsureFusedBuf(reinterpret_cast<void**>(&g_fusedScratch.stateWords), &g_fusedScratch.stateCapWords, needWords, sizeof(uint64_t)) ||
        !EnsureFusedBuf(reinterpret_cast<void**>(&g_fusedScratch.dirtyWords), &g_fusedScratch.dirtyCap, maxUnique, sizeof(uint32_t)) ||
        !EnsureFusedBuf(reinterpret_cast<void**>(&g_fusedScratch.fbIndices), &g_fusedScratch.fbCap, maxUnique, sizeof(int32_t))) {
        g_fusedScratch.inUse.store(false, std::memory_order_release);
        s_fusedBailout.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    // 3. One-shot pre-reserve of UE's 3 target arrays (zero mid-loop reallocs / VirtualAlloc churn).
    if (maxGroupIdx + 1 > dirtyBitsNum) {
        const int32_t newBits = (maxGroupIdx + 0x40) & ~0x3F;
        if (newBits > dirtyBitsNum) {
            changedBitsAddFn(dirtyBitsBase, 0, newBits - dirtyBitsNum);
            dirtyBitsNum = *reinterpret_cast<const int32_t*>(dirtyBitsBase + 0x18);
        }
    }
    {
        const uint64_t wantPend64 = static_cast<uint64_t>(origPendingNum) + static_cast<uint64_t>(maxUnique);
        const int32_t wantPend = static_cast<int32_t>(
            wantPend64 > static_cast<uint64_t>(kFusedMaxPreReserve) ? static_cast<uint64_t>(kFusedMaxPreReserve) : wantPend64);
        if (wantPend > pendingMax) {
            *reinterpret_cast<int32_t*>(pendingBase + 0x58) = wantPend;
            pendingGrowFn(pendingBase, origPendingNum);
            *reinterpret_cast<int32_t*>(pendingBase + 0x58) = origPendingNum;
            pendingMax = *reinterpret_cast<const int32_t*>(pendingBase + 0x5C);
            pendingSec = *reinterpret_cast<FSpan**>(pendingBase + 0x50);
            s_fusedPrePend.fetch_add(1, std::memory_order_relaxed);
        }
    }
    {
        const uint64_t wantDirty64 = static_cast<uint64_t>(origDirtyNum) + static_cast<uint64_t>(maxUnique);
        const int32_t wantDirty = static_cast<int32_t>(
            wantDirty64 > static_cast<uint64_t>(kFusedMaxPreReserve) ? static_cast<uint64_t>(kFusedMaxPreReserve) : wantDirty64);
        if (wantDirty > dirtyMax) {
            *reinterpret_cast<int32_t*>(dirtyList + 0x08) = wantDirty;
            changedGrowFn(dirtyList, origDirtyNum);
            *reinterpret_cast<int32_t*>(dirtyList + 0x08) = origDirtyNum;
            dirtyMax = *reinterpret_cast<const int32_t*>(dirtyList + 0x0C);
            s_fusedPreChg.fetch_add(1, std::memory_order_relaxed);
        }
    }

    FSpan* const pendingData = pendingSec ? pendingSec : reinterpret_cast<FSpan*>(pendingBase);
    int32_t pendingNum = origPendingNum;
    int32_t* const dirtyData = *reinterpret_cast<int32_t**>(dirtyList + 0x00);
    int32_t dirtyNum = origDirtyNum;
    uint32_t* dirtyWords = *reinterpret_cast<uint32_t**>(dirtyBitsBase + 0x10);
    if (!dirtyWords) dirtyWords = reinterpret_cast<uint32_t*>(dirtyBitsBase);

    uint64_t* const stateWords = g_fusedScratch.stateWords;
    uint32_t* const touchedWords = g_fusedScratch.dirtyWords;
    int32_t* const fbIdx = g_fusedScratch.fbIndices;
    uint32_t touchedCount = 0;
    uint32_t fbCount = 0;
    uint64_t fastCount = 0;

    // Exact 76-byte stock reset constants (exe+0x1F96480..0x1F96502; +0x4C..4F preserved).
    const __m128i kR0 = _mm_setzero_si128();
    const __m128i kR1 = _mm_setr_epi32(0, 1, -1, -1);
    const __m128i kR2 = _mm_setr_epi32(-1, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF);
    const __m128i kR3 = _mm_setr_epi32(static_cast<int>(0xFF7FFFFFu), static_cast<int>(0xFF7FFFFFu), static_cast<int>(0xFF7FFFFFu), -1);
    constexpr uint64_t kR40 = 0x000000003F800000ull;
    constexpr int32_t kPrefetchDist = 16;

    // 4. Single-pass fused walk over PrimitivesToRemove with software prefetching on FLumenPrimitiveGroup.
    // For large bursts (>= 16K group refs), shard flatly across Win32 threadpool workers using atomic stateWords
    // ownership so each group is touched once in parallel with zero data races, then compact and replay any
    // fallback (<1%) items sequentially in exact (r, k) stock order.
    const int parWorkers = ParallelWorkerCount();
    bool useParallel = (totalRefs >= kFusedParMinRefs && parWorkers > 1 && dirtyData != nullptr &&
                        maxGroupIdx < allocBitsNum && maxGroupIdx < dirtyBitsNum &&
                        static_cast<uint64_t>(origPendingNum) + totalRefs <= static_cast<uint64_t>(pendingMax) &&
                        static_cast<uint64_t>(origDirtyNum) + totalRefs <= static_cast<uint64_t>(dirtyMax));
    // Preallocate bounded flat per-slice scratch BEFORE touching any scene state so worker callbacks can NEVER
    // allocate or throw OOM mid-reset; if VirtualAlloc fails, cleanly fall back to the sequential path.
    if (useParallel) {
        const size_t needPar = static_cast<size_t>(totalRefs);
        if (!EnsureFusedBuf(reinterpret_cast<void**>(&g_fusedScratch.parFbBuf), &g_fusedScratch.parFbCap, needPar,
                            sizeof(FusedFbItem)) ||
            !EnsureFusedBuf(reinterpret_cast<void**>(&g_fusedScratch.parTouchedBuf), &g_fusedScratch.parTouchedCap, needPar,
                            sizeof(uint32_t))) {
            useParallel = false;
        }
    }
    if (useParallel) {
        struct ParSlice {
            int32_t startR = 0;
            int32_t startK = 0;
            uint32_t itemCount = 0;
            uint32_t outOff = 0;
            uint32_t localPend = 0;
            uint32_t localDirty = 0;
            uint32_t fbCount = 0;
            uint32_t touchedCount = 0;
            FusedFbItem* fbBuf = nullptr;
            uint32_t* touchedBuf = nullptr;
        };
        struct FusedParCtx {
            const uint8_t* records;
            int32_t recNum;
            uint8_t* groupsData;
            uint32_t* allocWords;
            uint32_t* dirtyWords;
            uint64_t* stateWords;
            FSpan* pendingBasePtr;
            int32_t* dirtyBasePtr;
            ParSlice slices[kMaxParWorkers];
        } pctx{};
        pctx.records = records;
        pctx.recNum = recNum;
        pctx.groupsData = groupsData;
        pctx.allocWords = allocWords;
        pctx.dirtyWords = dirtyWords;
        pctx.stateWords = stateWords;
        pctx.pendingBasePtr = pendingData + origPendingNum;
        pctx.dirtyBasePtr = dirtyData + origDirtyNum;

        int32_t curR = 0, curK = 0;
        uint64_t pos = 0;
        for (int w = 0; w < parWorkers; ++w) {
            const uint64_t lo = (static_cast<uint64_t>(w) * totalRefs) / static_cast<uint64_t>(parWorkers);
            const uint64_t hi = (static_cast<uint64_t>(w + 1) * totalRefs) / static_cast<uint64_t>(parWorkers);
            while (curR < recNum) {
                const int32_t cnt = *reinterpret_cast<const int32_t*>(records + static_cast<size_t>(curR) * 0x28u + 0x20);
                if (cnt <= 0 || curK >= cnt) {
                    ++curR;
                    curK = 0;
                    continue;
                }
                const uint64_t remInRec = static_cast<uint64_t>(cnt - curK);
                if (pos + remInRec <= lo) {
                    pos += remInRec;
                    ++curR;
                    curK = 0;
                } else {
                    curK += static_cast<int32_t>(lo - pos);
                    pos = lo;
                    break;
                }
            }
            pctx.slices[w].startR = curR;
            pctx.slices[w].startK = curK;
            pctx.slices[w].itemCount = static_cast<uint32_t>(hi - lo);
            pctx.slices[w].outOff = static_cast<uint32_t>(lo);
            pctx.slices[w].fbBuf = g_fusedScratch.parFbBuf + lo;
            pctx.slices[w].touchedBuf = g_fusedScratch.parTouchedBuf + lo;
        }

        RunParallelWork(parWorkers, [](int w, void* rawCtx) {
            auto* const c = static_cast<FusedParCtx*>(rawCtx);
            ParSlice& sl = c->slices[w];
            if (sl.itemCount == 0) return;

            const __m128i lR0 = _mm_setzero_si128();
            const __m128i lR1 = _mm_setr_epi32(0, 1, -1, -1);
            const __m128i lR2 = _mm_setr_epi32(-1, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF);
            const __m128i lR3 = _mm_setr_epi32(static_cast<int>(0xFF7FFFFFu), static_cast<int>(0xFF7FFFFFu),
                                               static_cast<int>(0xFF7FFFFFu), -1);
            constexpr uint64_t lR40 = 0x000000003F800000ull;

            FSpan* const myPend = c->pendingBasePtr + sl.outOff;
            int32_t* const myDirty = c->dirtyBasePtr + sl.outOff;
            FusedFbItem* const myFb = sl.fbBuf;
            uint32_t* const myTouched = sl.touchedBuf;
            uint32_t localPend = 0;
            uint32_t localDirty = 0;
            uint32_t localFb = 0;
            uint32_t localTouched = 0;

            int32_t r = sl.startR;
            int32_t k = sl.startK;
            uint32_t remaining = sl.itemCount;
            while (remaining > 0 && r < c->recNum) {
                const uint8_t* const rec = c->records + static_cast<size_t>(r) * 0x28u;
                const int32_t cnt = *reinterpret_cast<const int32_t*>(rec + 0x20);
                if (cnt <= 0 || k >= cnt) {
                    ++r;
                    k = 0;
                    continue;
                }
                void* const primPtr = *reinterpret_cast<void* const*>(rec + 0x00);
                const int32_t* idxArr = *reinterpret_cast<const int32_t* const*>(rec + 0x18);
                if (!idxArr) idxArr = reinterpret_cast<const int32_t*>(rec + 0x10);
                const int32_t avail = cnt - k;
                const int32_t step = static_cast<uint32_t>(avail) < remaining ? avail : static_cast<int32_t>(remaining);
                const int32_t endK = k + step;

                const int32_t preEnd = (k + kPrefetchDist < endK) ? (k + kPrefetchDist) : endK;
                for (int32_t p = k; p < preEnd; ++p) {
                    const char* const pg = reinterpret_cast<const char*>(c->groupsData + static_cast<size_t>(idxArr[p]) * 80u);
                    _mm_prefetch(pg, _MM_HINT_T0);
                    _mm_prefetch(pg + 64, _MM_HINT_T0);
                }

                for (; k < endK; ++k) {
                    if (k + kPrefetchDist < endK) {
                        const char* const pg =
                            reinterpret_cast<const char*>(c->groupsData + static_cast<size_t>(idxArr[k + kPrefetchDist]) * 80u);
                        _mm_prefetch(pg, _MM_HINT_T0);
                        _mm_prefetch(pg + 64, _MM_HINT_T0);
                    }
                    const int32_t idx = idxArr[k];
                    const uint32_t uIdx = static_cast<uint32_t>(idx);
                    const uint32_t swIdx = uIdx >> 5;
                    const unsigned shift = (uIdx & 31u) * 2u;
                    const uint64_t claimBit = 1ull << shift;
                    const uint64_t prevWord = static_cast<uint64_t>(InterlockedOr64(
                        reinterpret_cast<volatile LONG64*>(&c->stateWords[swIdx]), static_cast<LONG64>(claimBit)));
                    if (prevWord == 0ull) myTouched[localTouched++] = swIdx;
                    if (((prevWord >> shift) & 3ull) != 0ull) {
                        myFb[localFb++] = FusedFbItem{r, k};
                        continue;
                    }

                    uint8_t* const g = c->groupsData + static_cast<size_t>(uIdx) * 80u;
                    const uint32_t bitMask = 1u << (uIdx & 31u);
                    const uint32_t wordIdx = uIdx >> 5;
                    const uint32_t curAlloc = std::atomic_ref<uint32_t>(c->allocWords[wordIdx]).load(std::memory_order_acquire);
                    if (g[0x46] == 0 &&
                        *reinterpret_cast<const int32_t*>(g + 0x10) == 1 &&
                        *reinterpret_cast<void* const*>(g + 0x08) == nullptr &&
                        *reinterpret_cast<void* const*>(g + 0x00) == primPtr &&
                        *reinterpret_cast<const int32_t*>(g + 0x1C) < 0 &&
                        *reinterpret_cast<const int32_t*>(g + 0x3C) == -1 &&
                        (curAlloc & bitMask) != 0u) {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x00), lR0);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x10), lR1);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x20), lR2);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x30), lR3);
                        *reinterpret_cast<uint64_t*>(g + 0x40) = lR40;
                        *reinterpret_cast<int32_t*>(g + 0x48) = -1;

                        myPend[localPend].start = idx;
                        myPend[localPend].length = 1;
                        ++localPend;

                        InterlockedAnd(reinterpret_cast<volatile LONG*>(&c->allocWords[wordIdx]), ~static_cast<LONG>(bitMask));
                        const uint32_t prevDirty = static_cast<uint32_t>(
                            InterlockedOr(reinterpret_cast<volatile LONG*>(&c->dirtyWords[wordIdx]), static_cast<LONG>(bitMask)));
                        if ((prevDirty & bitMask) == 0u) {
                            myDirty[localDirty++] = idx;
                        }
                    } else {
                        InterlockedOr64(reinterpret_cast<volatile LONG64*>(&c->stateWords[swIdx]),
                                        static_cast<LONG64>(2ull << shift));
                        myFb[localFb++] = FusedFbItem{r, k};
                    }
                }
                remaining -= static_cast<uint32_t>(step);
                if (k >= cnt) {
                    ++r;
                    k = 0;
                }
            }
            sl.localPend = localPend;
            sl.localDirty = localDirty;
            sl.fbCount = localFb;
            sl.touchedCount = localTouched;
        }, &pctx);

        // Phase 2: compact per-slice pendingData & dirtyData in deterministic order, then replay fallback items in (r, k) order.
        for (int w = 0; w < parWorkers; ++w) {
            const uint32_t n = pctx.slices[w].localPend;
            if (n > 0) {
                FSpan* const src = pendingData + origPendingNum + pctx.slices[w].outOff;
                FSpan* const dst = pendingData + pendingNum;
                if (src != dst) memmove(dst, src, static_cast<size_t>(n) * sizeof(FSpan));
                pendingNum += static_cast<int32_t>(n);
            }
            fastCount += n;
        }
        for (int w = 0; w < parWorkers; ++w) {
            const uint32_t n = pctx.slices[w].localDirty;
            if (n > 0) {
                int32_t* const src = dirtyData + origDirtyNum + pctx.slices[w].outOff;
                int32_t* const dst = dirtyData + dirtyNum;
                if (src != dst) memmove(dst, src, static_cast<size_t>(n) * sizeof(int32_t));
                dirtyNum += static_cast<int32_t>(n);
            }
        }
        for (int w = 0; w < parWorkers; ++w) {
            const ParSlice& sl = pctx.slices[w];
            for (uint32_t fi = 0; fi < sl.fbCount; ++fi) {
                const FusedFbItem& item = sl.fbBuf[fi];
                const uint8_t* const rec = records + static_cast<size_t>(item.r) * 0x28u;
                void* const primPtr = *reinterpret_cast<void* const*>(rec + 0x00);
                const int32_t* idxArr = *reinterpret_cast<const int32_t* const*>(rec + 0x18);
                if (!idxArr) idxArr = reinterpret_cast<const int32_t*>(rec + 0x10);
                const int32_t idx = idxArr[item.k];
                const uint32_t uIdx = static_cast<uint32_t>(idx);
                const uint32_t swIdx = uIdx >> 5;
                const unsigned shift = (uIdx & 31u) * 2u;
                const uint32_t st = static_cast<uint32_t>((stateWords[swIdx] >> shift) & 3ull);
                if (st == 1u) continue;  // duplicate of a fast-reset single-primitive group: no-op

                uint8_t* const g = groupsData + static_cast<size_t>(uIdx) * 80u;
                if (g[0x46] != 0) {
                    void** const hfData = *reinterpret_cast<void***>(scene + 0x370);
                    const int32_t hfNum = *reinterpret_cast<const int32_t*>(scene + 0x378);
                    if (hfData && hfNum > 0) {
                        for (int32_t h = 0; h < hfNum; ++h) {
                            if (hfData[h] == primPtr) {
                                hfRemoveFn(scene + 0x370, h, 1, 1);
                                break;
                            }
                        }
                    }
                }
                const int32_t pNum = *reinterpret_cast<const int32_t*>(g + 0x10);
                if (pNum > 0) {
                    void** pSec = *reinterpret_cast<void***>(g + 0x08);
                    void** const pData = pSec ? pSec : reinterpret_cast<void**>(g + 0x00);
                    for (int32_t pi = 0; pi < pNum; ++pi) {
                        if (pData[pi] == primPtr) {
                            if (pi != pNum - 1) pData[pi] = pData[pNum - 1];
                            *reinterpret_cast<int32_t*>(g + 0x10) = pNum - 1;
                            break;
                        }
                    }
                }
                if (st == 3u) {
                    stateWords[swIdx] = (stateWords[swIdx] & ~(3ull << shift)) | (2ull << shift);
                    fbIdx[fbCount++] = idx;
                }
            }
        }
        for (int w = 0; w < parWorkers; ++w) {
            const ParSlice& sl = pctx.slices[w];
            for (uint32_t ti = 0; ti < sl.touchedCount; ++ti) stateWords[sl.touchedBuf[ti]] = 0ull;
        }
        s_fusedParallel.fetch_add(1, std::memory_order_relaxed);
    } else for (int32_t r = 0; r < recNum; ++r) {
        const uint8_t* const rec = records + static_cast<size_t>(r) * 0x28u;
        const int32_t cnt = *reinterpret_cast<const int32_t*>(rec + 0x20);
        if (cnt <= 0) continue;
        void* const primPtr = *reinterpret_cast<void* const*>(rec + 0x00);
        const int32_t* idxArr = *reinterpret_cast<const int32_t* const*>(rec + 0x18);
        if (!idxArr) idxArr = reinterpret_cast<const int32_t*>(rec + 0x10);

        const int32_t preEnd = cnt < kPrefetchDist ? cnt : kPrefetchDist;
        for (int32_t p = 0; p < preEnd; ++p) {
            const char* const pg = reinterpret_cast<const char*>(groupsData + static_cast<size_t>(idxArr[p]) * 80u);
            _mm_prefetch(pg, _MM_HINT_T0);
            _mm_prefetch(pg + 64, _MM_HINT_T0);
        }

        for (int32_t k = 0; k < cnt; ++k) {
            if (k + kPrefetchDist < cnt) {
                const char* const pg = reinterpret_cast<const char*>(groupsData + static_cast<size_t>(idxArr[k + kPrefetchDist]) * 80u);
                _mm_prefetch(pg, _MM_HINT_T0);
                _mm_prefetch(pg + 64, _MM_HINT_T0);
            }

            const int32_t idx = idxArr[k];
            const uint32_t uIdx = static_cast<uint32_t>(idx);
            const uint32_t swIdx = uIdx >> 5;
            const unsigned shift = (uIdx & 31u) * 2u;
            const uint64_t curWord = stateWords[swIdx];
            const uint32_t st = static_cast<uint32_t>((curWord >> shift) & 3ull);

            // Already fused-reset earlier in this pass: Primitives.Num is 0, bHeightfield was 0, already freed/dirtied -> no-op.
            if (st == 1u) continue;

            uint8_t* const g = groupsData + static_cast<size_t>(uIdx) * 80u;
            const uint32_t bitMask = 1u << (uIdx & 31u);
            const uint32_t wordIdx = uIdx >> 5;

            // Fast single-pass fused eligibility (only when unseen so shared groups stay on fallback cleanly):
            if (st == 0u &&
                g[0x46] == 0 &&
                *reinterpret_cast<const int32_t*>(g + 0x10) == 1 &&
                *reinterpret_cast<void* const*>(g + 0x08) == nullptr &&
                *reinterpret_cast<void* const*>(g + 0x00) == primPtr &&
                *reinterpret_cast<const int32_t*>(g + 0x1C) < 0 &&
                *reinterpret_cast<const int32_t*>(g + 0x3C) == -1 &&
                idx < allocBitsNum &&
                (allocWords[wordIdx] & bitMask) != 0 &&
                idx < dirtyBitsNum &&
                pendingNum < pendingMax) {
                const bool alreadyDirty = (dirtyWords[wordIdx] & bitMask) != 0;
                if (alreadyDirty || (dirtyNum < dirtyMax && dirtyData != nullptr)) {
                    // Exact 76-byte reset (+0x4C..4F preserved).
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x00), kR0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x10), kR1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x20), kR2);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x30), kR3);
                    *reinterpret_cast<uint64_t*>(g + 0x40) = kR40;
                    *reinterpret_cast<int32_t*>(g + 0x48) = -1;

                    pendingData[pendingNum].start = idx;
                    pendingData[pendingNum].length = 1;
                    ++pendingNum;

                    allocWords[wordIdx] &= ~bitMask;

                    if (!alreadyDirty) {
                        dirtyData[dirtyNum] = idx;
                        ++dirtyNum;
                        dirtyWords[wordIdx] |= bitMask;
                    }

                    if (curWord == 0ull) touchedWords[touchedCount++] = swIdx;
                    stateWords[swIdx] = curWord | (1ull << shift);
                    ++fastCount;
                    continue;
                }
            }

            // Fallback path (~1-2% shared, heightfield, Secondary!=null, card-bearing, or RT-map groups):
            // 1) Exact stock bHeightfield removal (exe+0x1F96075..0x1F960C8).
            if (g[0x46] != 0) {
                void** const hfData = *reinterpret_cast<void***>(scene + 0x370);
                const int32_t hfNum = *reinterpret_cast<const int32_t*>(scene + 0x378);
                if (hfData && hfNum > 0) {
                    for (int32_t h = 0; h < hfNum; ++h) {
                        if (hfData[h] == primPtr) {
                            hfRemoveFn(scene + 0x370, h, 1, 1);
                            break;
                        }
                    }
                }
            }
            // 2) Exact stock RemoveSingleSwap from group->Primitives (exe+0x1F960CF..0x1F9613B).
            const int32_t pNum = *reinterpret_cast<const int32_t*>(g + 0x10);
            if (pNum > 0) {
                void** pSec = *reinterpret_cast<void***>(g + 0x08);
                void** const pData = pSec ? pSec : reinterpret_cast<void**>(g + 0x00);
                for (int32_t pi = 0; pi < pNum; ++pi) {
                    if (pData[pi] == primPtr) {
                        if (pi != pNum - 1) pData[pi] = pData[pNum - 1];
                        *reinterpret_cast<int32_t*>(g + 0x10) = pNum - 1;
                        break;
                    }
                }
            }
            // 3) Deduplicate into fbIndices so Loop B processes each fallback group once in stock first-seen order.
            if (st == 0u) {
                if (curWord == 0ull) touchedWords[touchedCount++] = swIdx;
                stateWords[swIdx] = curWord | (2ull << shift);
                fbIdx[fbCount++] = idx;
            }
        }
    }

    // Commit updated PendingFreeSpans.Num and ChangedGroups.Num before any Loop B fallback runs.
    *reinterpret_cast<int32_t*>(pendingBase + 0x58) = pendingNum;
    *reinterpret_cast<int32_t*>(dirtyList + 0x08) = dirtyNum;

    // Populate GroupsToRemove ([rbp+0xA0]) ONLY for the fallback groups via stock TConcurrentLinearArrayAllocator::Reserve.
    if (fbCount > 0) {
        reserveFn(groupsToRemoveArr, fbCount);
        int32_t* const dst = *reinterpret_cast<int32_t**>(groupsToRemoveArr + 0x00);
        if (dst) {
            memcpy(dst, fbIdx, static_cast<size_t>(fbCount) * sizeof(int32_t));
            *reinterpret_cast<int32_t*>(groupsToRemoveArr + 0x08) = static_cast<int32_t>(fbCount);
        }
    }

    ReleaseFusedScratch(&g_fusedScratch, touchedCount);

    s_fusedCalls.fetch_add(1, std::memory_order_relaxed);
    s_fusedFast.fetch_add(fastCount, std::memory_order_relaxed);
    s_fusedFbGroups.fetch_add(fbCount, std::memory_order_relaxed);
    UpdateMax(s_fusedMaxBatch, fastCount + fbCount);
    return 1;
}

uint8_t FastFusedLoopAHook(uint8_t* scene, uint8_t* groupsToRemoveArr)
{
    return FastFusedLoopAImpl(scene, groupsToRemoveArr, g_arrReserve, g_heightfieldRemove, g_pendingGrow, g_changedGrow,
                              g_changedBitsAdd);
}

// ============================================================================
// 7. Fused FSpanAllocator::Consolidate (exe+0x370A500)
//    Eliminates bitmap->unit-span write-back, stock merge-loop cmovne/realloc
//    churn (0x370A5C0..0x370A6B0), and per-frame FreeSpans Malloc/Free churn.
// ============================================================================

void FastConsolidateImpl(uint8_t* alloc, PendingResizeFn resizeToFn, ConsolidateFn stockFn)
{
    if (!alloc || !resizeToFn || !stockFn) {
        if (stockFn) stockFn(alloc);
        return;
    }

    const int32_t pendNum = *reinterpret_cast<const int32_t*>(alloc + 0xC8);
    const int32_t firstNE = *reinterpret_cast<const int32_t*>(alloc + 0x08);
    if (pendNum == 0 && firstNE == 0) {
        return;
    }

    const int32_t freeNum = *reinterpret_cast<const int32_t*>(alloc + 0x68);
    const int32_t freeMax = *reinterpret_cast<const int32_t*>(alloc + 0x6C);
    FSpan* const freeSec = *reinterpret_cast<FSpan**>(alloc + 0x60);
    const int32_t pendMax = *reinterpret_cast<const int32_t*>(alloc + 0xCC);
    FSpan* const pendSec = *reinterpret_cast<FSpan**>(alloc + 0xC0);
    if (freeNum < 0 || freeMax < freeNum || pendNum < 0 || pendMax < pendNum ||
        (freeMax > 10 && !freeSec) || (pendMax > 10 && !pendSec)) {
        s_consolFallback.fetch_add(1, std::memory_order_relaxed);
        stockFn(alloc);
        return;
    }

    FSpan* const freeData = freeSec ? freeSec : reinterpret_cast<FSpan*>(alloc + 0x10);
    FSpan* const pendData = pendSec ? pendSec : reinterpret_cast<FSpan*>(alloc + 0x70);

    // Output buffer: use stack for small consolidations, else acquire 1 scratch slot (up to 1M FSpans).
    constexpr int32_t kStackOutCap = 256;
    FSpan stackOut[kStackOutCap];
    FSpan* outBuf = stackOut;
    int32_t outCap = kStackOutCap;
    int outSlot = -1;

    const uint64_t worstOut = static_cast<uint64_t>(freeNum) + static_cast<uint64_t>(pendNum);
    auto acquireOutBuf = [&]() -> bool {
        if (worstOut <= static_cast<uint64_t>(kStackOutCap)) {
            outBuf = stackOut;
            outCap = kStackOutCap;
            return true;
        }
        const size_t capSpans =
            worstOut > (kMaxScratchBytes / sizeof(FSpan)) ? (kMaxScratchBytes / sizeof(FSpan)) : static_cast<size_t>(worstOut);
        uint8_t* raw = nullptr;
        outSlot = AcquireScratch(capSpans * sizeof(FSpan), &raw);
        if (outSlot < 0) return false;
        outBuf = reinterpret_cast<FSpan*>(raw);
        outCap = static_cast<int32_t>(capSpans);
        return true;
    };

    int32_t outNum = 0;
    bool bail = false;
    bool usedBmp = false;

    if (pendNum == 0) {
        if (!acquireOutBuf()) {
            s_consolFallback.fetch_add(1, std::memory_order_relaxed);
            stockFn(alloc);
            return;
        }
        int32_t lastEnd = -1;
        for (int32_t fi = 0; fi < freeNum; ++fi) {
            const FSpan cur = freeData[fi];
            if (cur.length <= 0) continue;
            if (outNum > 0 && lastEnd == cur.start) {
                outBuf[outNum - 1].length += cur.length;
                lastEnd += cur.length;
            } else {
                if (outNum >= outCap) {
                    bail = true;
                    break;
                }
                outBuf[outNum++] = cur;
                lastEnd = cur.start + cur.length;
            }
        }
    } else {
        int32_t minS = pendData[0].start;
        int32_t maxS = minS;
        bool allUnit = (pendData[0].length == 1);
        bool anyNeg = (minS < 0);
        bool strictAsc = true;
        int32_t prevS = minS;

        for (int32_t i = 1; i < pendNum; ++i) {
            const int32_t s = pendData[i].start;
            if (s < minS) minS = s;
            if (s > maxS) maxS = s;
            if (s <= prevS) strictAsc = false;
            prevS = s;
            if (s < 0) anyNeg = true;
            if (pendData[i].length != 1) allUnit = false;
        }

        if (anyNeg) {
            s_consolFallback.fetch_add(1, std::memory_order_relaxed);
            stockFn(alloc);
            return;
        }

        const uint64_t range = static_cast<uint64_t>(maxS) - static_cast<uint64_t>(minS) + 1ull;

        // Path A: Fused 64-bit bitmap run-coalescing -> direct two-way merge with FreeSpans (zero unit write-back).
        if (pendNum >= kSortMinFast && !strictAsc && allUnit && maxS <= INT32_MAX - 64 &&
            range <= kSortMaxBitmapRange && range <= 512ull * static_cast<uint64_t>(pendNum)) {
            const size_t words = static_cast<size_t>((range + 63ull) >> 6);
            uint8_t* rawBmp = nullptr;
            const int bmpSlot = AcquireScratch(words * sizeof(uint64_t), &rawBmp);
            if (bmpSlot >= 0 && acquireOutBuf()) {
                auto* const bits = reinterpret_cast<uint64_t*>(rawBmp);
                memset(bits, 0, words * sizeof(uint64_t));
                bool dup = false;
                for (int32_t i = 0; i < pendNum; ++i) {
                    const uint32_t off = static_cast<uint32_t>(pendData[i].start - minS);
                    const uint64_t mask = 1ull << (off & 63u);
                    uint64_t& w = bits[off >> 6];
                    if (w & mask) {
                        dup = true;
                        break;
                    }
                    w |= mask;
                }
                if (dup) {
                    bail = true;
                } else {
                    int32_t fi = 0;
                    int32_t lastEnd = -1;
                    int32_t prevFreeStart = -1;

                    const auto pushSpan = [&](int32_t s, int32_t len) -> bool {
                        if (len <= 0) return true;
                        if (outNum > 0 && static_cast<int64_t>(lastEnd) > static_cast<int64_t>(s)) return false;
                        if (outNum > 0 && lastEnd == s) {
                            outBuf[outNum - 1].length += len;
                            lastEnd += len;
                            return true;
                        }
                        if (outNum >= outCap) return false;
                        outBuf[outNum].start = s;
                        outBuf[outNum].length = len;
                        ++outNum;
                        lastEnd = s + len;
                        return true;
                    };

                    const auto emitPendingRun = [&](int32_t runStart, int32_t runLen) {
                        if (bail) return;
                        while (fi < freeNum && freeData[fi].start <= runStart) {
                            const int32_t fs = freeData[fi].start;
                            if (fs < 0 || fs < prevFreeStart) {
                                bail = true;
                                return;
                            }
                            prevFreeStart = fs;
                            if (!pushSpan(fs, freeData[fi].length)) {
                                bail = true;
                                return;
                            }
                            ++fi;
                        }
                        while (fi < freeNum && freeData[fi].length <= 0) {
                            const int32_t fs = freeData[fi].start;
                            if (fs < 0 || fs < prevFreeStart) {
                                bail = true;
                                return;
                            }
                            prevFreeStart = fs;
                            ++fi;
                        }
                        if (fi < freeNum &&
                            static_cast<int64_t>(freeData[fi].start) < static_cast<int64_t>(runStart) + static_cast<int64_t>(runLen)) {
                            // Overlap/double-free between FreeSpans and PendingFreeSpans -> defer to stock untouched.
                            bail = true;
                            return;
                        }
                        if (!pushSpan(runStart, runLen)) {
                            bail = true;
                            return;
                        }
                    };

                    bool openRun = false;
                    int32_t openStart = 0;
                    int32_t openLen = 0;
                    for (size_t wi = 0; wi < words && !bail; ++wi) {
                        uint64_t w = bits[wi];
                        const int32_t wordBase = minS + static_cast<int32_t>(wi << 6);
                        if (w == ~0ull) {
                            if (openRun && static_cast<int64_t>(openStart) + static_cast<int64_t>(openLen) ==
                                               static_cast<int64_t>(wordBase)) {
                                openLen += 64;
                            } else {
                                if (openRun) emitPendingRun(openStart, openLen);
                                openStart = wordBase;
                                openLen = 64;
                                openRun = true;
                            }
                            continue;
                        }
                        if (w == 0ull) {
                            if (openRun) {
                                emitPendingRun(openStart, openLen);
                                openRun = false;
                            }
                            continue;
                        }
                        while (w != 0ull && !bail) {
                            unsigned long lo = 0;
                            _BitScanForward64(&lo, w);
                            const uint64_t shifted = w >> lo;
                            const uint64_t inv = ~shifted;
                            unsigned long run = 0;
                            if (inv == 0ull) {
                                run = 64u - lo;
                            } else {
                                _BitScanForward64(&run, inv);
                            }
                            if (lo + run >= 64u) {
                                w = 0ull;
                            } else {
                                w &= ~(((1ull << run) - 1ull) << lo);
                            }
                            const int32_t segStart = wordBase + static_cast<int32_t>(lo);
                            const int32_t segLen = static_cast<int32_t>(run);
                            if (openRun && openStart + openLen == segStart) {
                                openLen += segLen;
                            } else {
                                if (openRun) emitPendingRun(openStart, openLen);
                                openStart = segStart;
                                openLen = segLen;
                                openRun = true;
                            }
                        }
                    }
                    if (openRun && !bail) emitPendingRun(openStart, openLen);
                    while (fi < freeNum && !bail) {
                        const int32_t fs = freeData[fi].start;
                        if (fs < 0 || fs < prevFreeStart) {
                            bail = true;
                            break;
                        }
                        prevFreeStart = fs;
                        if (!pushSpan(fs, freeData[fi].length)) {
                            bail = true;
                            break;
                        }
                        ++fi;
                    }
                    usedBmp = !bail;
                }
                ReleaseScratch(bmpSlot);
            } else {
                if (bmpSlot >= 0) ReleaseScratch(bmpSlot);
                bail = true;
            }
        } else {
            // Path B: Already-ascending, small (<64), or LSD radix sort + tight raw-pointer two-way merge.
            FSpan smallPend[kSortMinFast];
            const FSpan* sortedPend = nullptr;
            int radSlot = -1;

            if (strictAsc) {
                sortedPend = pendData;
            } else if (pendNum < kSortMinFast) {
                memcpy(smallPend, pendData, static_cast<size_t>(pendNum) * sizeof(FSpan));
                for (int32_t i = 1; i < pendNum; ++i) {
                    const FSpan key = smallPend[i];
                    int32_t j = i - 1;
                    while (j >= 0 && smallPend[j].start > key.start) {
                        smallPend[j + 1] = smallPend[j];
                        --j;
                    }
                    smallPend[j + 1] = key;
                }
                for (int32_t i = 1; i < pendNum; ++i) {
                    if (smallPend[i].start <= smallPend[i - 1].start) {
                        bail = true;
                        break;
                    }
                }
                sortedPend = smallPend;
            } else if (pendNum <= kSortMaxRadix) {
                uint8_t* rawRad = nullptr;
                radSlot = AcquireScratch(static_cast<size_t>(pendNum) * sizeof(FSpan) * 2u, &rawRad);
                if (radSlot < 0) {
                    bail = true;
                } else {
                    auto* const bufA = reinterpret_cast<FSpan*>(rawRad);
                    auto* const bufB = bufA + pendNum;
                    RadixPass8(pendData, bufA, pendNum, 0);
                    RadixPass8(bufA, bufB, pendNum, 8);
                    RadixPass8(bufB, bufA, pendNum, 16);
                    const bool needPass3 = ((static_cast<uint32_t>(minS) ^ static_cast<uint32_t>(maxS)) >> 24) != 0;
                    if (needPass3) RadixPass8(bufA, bufB, pendNum, 24);
                    sortedPend = needPass3 ? bufB : bufA;
                    for (int32_t i = 1; i < pendNum; ++i) {
                        if (sortedPend[i].start <= sortedPend[i - 1].start) {
                            bail = true;
                            break;
                        }
                    }
                }
            } else {
                bail = true;
            }

            if (!bail && !acquireOutBuf()) bail = true;

            if (!bail) {
                int32_t fi = 0;
                int32_t pi = 0;
                int32_t lastEnd = -1;
                while (fi < freeNum || pi < pendNum) {
                    FSpan cur;
                    if (fi < freeNum && (pi >= pendNum || freeData[fi].start <= sortedPend[pi].start)) {
                        cur = freeData[fi++];
                    } else {
                        cur = sortedPend[pi++];
                    }
                    if (cur.length <= 0) continue;
                    if (outNum > 0 && lastEnd == cur.start) {
                        outBuf[outNum - 1].length += cur.length;
                        lastEnd += cur.length;
                    } else {
                        if (outNum >= outCap) {
                            bail = true;
                            break;
                        }
                        outBuf[outNum++] = cur;
                        lastEnd = cur.start + cur.length;
                    }
                }
            }

            if (radSlot >= 0) ReleaseScratch(radSlot);
        }
    }

    if (bail) {
        if (outSlot >= 0) ReleaseScratch(outSlot);
        s_consolFallback.fetch_add(1, std::memory_order_relaxed);
        stockFn(alloc);
        return;
    }

    // ---- Commit phase (exact match to stock 0x370A6D0..0x370A7DF) ----
    if (outNum > 0) {
        const int32_t curSize = *reinterpret_cast<const int32_t*>(alloc + 0x00);
        const FSpan& last = outBuf[outNum - 1];
        if (last.start + last.length == curSize) {
            *reinterpret_cast<int32_t*>(alloc + 0x00) = curSize - last.length;
            --outNum;
        }
    }

    const bool keepOn = g_keepCapacityOn.load(std::memory_order_relaxed);
    uint8_t* const freeArr = alloc + 0x10;
    if (freeSec != nullptr && freeMax > 10 && freeMax >= outNum && freeMax <= kPendingKeepCap && (outNum > 10 || keepOn)) {
        if (outNum > 0) memcpy(freeSec, outBuf, static_cast<size_t>(outNum) * sizeof(FSpan));
        *reinterpret_cast<int32_t*>(alloc + 0x68) = outNum;
        s_consolReused.fetch_add(1, std::memory_order_relaxed);
    } else if (outNum <= 10) {
        if (freeSec != nullptr) {
            *reinterpret_cast<int32_t*>(alloc + 0x68) = 0;
            resizeToFn(freeArr, 10);
        } else {
            *reinterpret_cast<int32_t*>(alloc + 0x6C) = 10;
        }
        if (outNum > 0) memcpy(freeArr, outBuf, static_cast<size_t>(outNum) * sizeof(FSpan));
        *reinterpret_cast<int32_t*>(alloc + 0x68) = outNum;
    } else {
        *reinterpret_cast<int32_t*>(alloc + 0x68) = 0;
        resizeToFn(freeArr, outNum);
        FSpan* const newSec = *reinterpret_cast<FSpan**>(alloc + 0x60);
        if (newSec) memcpy(newSec, outBuf, static_cast<size_t>(outNum) * sizeof(FSpan));
        *reinterpret_cast<int32_t*>(alloc + 0x68) = outNum;
    }

    if (outSlot >= 0) ReleaseScratch(outSlot);

    *reinterpret_cast<int32_t*>(alloc + 0xC8) = 0;
    if (*reinterpret_cast<const int32_t*>(alloc + 0xCC) != pendNum) {
        PendingResizeImpl(alloc + 0x70, pendNum, keepOn, resizeToFn);
    }
    *reinterpret_cast<int32_t*>(alloc + 0x08) = 0;

    if (usedBmp) {
        s_consolBmp.fetch_add(1, std::memory_order_relaxed);
        s_consolBmpElems.fetch_add(static_cast<uint64_t>(pendNum), std::memory_order_relaxed);
    } else {
        s_consolGeneral.fetch_add(1, std::memory_order_relaxed);
    }
}

void FastConsolidateHook(uint8_t* alloc)
{
    FastConsolidateImpl(alloc, g_origPendingResize, g_origConsolidate);
}

// ============================================================================
// Adapter machine-code builders (genuine x64 functions with own UNWIND_INFO)
// ============================================================================

void WriteJmpAbs(uint8_t* m, const void* target)
{
    const uint8_t jmp[6] = {0xFF, 0x25, 0, 0, 0, 0};
    memcpy(m, jmp, 6);
    memcpy(m + 6, &target, 8);
}

// UploadAdapter: called from exe+0x1F41EDE.
//   sub rsp, 38h                  ; 4 bytes (PrologSize=4, UWOP_ALLOC_SMALL 0x38)
//   mov [rsp+20h], r10
//   mov [rsp+28h], r11
//   mov rcx, rdi                  ; lsd
//   mov rdx, rbx                  ; ub
//   mov r8, r10                   ; begin
//   mov r9, r11                   ; end
//   mov rax, target; call rax
//   test al, al
//   jne done
//   mov r10, [rsp+20h]
//   mov r11, [rsp+28h]
//   movss xmm4, [rip + half]      ; loads 0.5f, clears upper 96 bits
// done:
//   add rsp, 38h
//   ret
//   align 4: dd 3F000000h
size_t BuildUploadAdapter(uint8_t* base, const void* target, size_t* codeLenOut)
{
    uint8_t* m = base;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    const auto Ptr = [&m](const void* p) { memcpy(m, &p, 8); m += 8; };

    Put({0x48, 0x83, 0xEC, 0x38});                    // sub rsp, 38h
    Put({0x4C, 0x89, 0x54, 0x24, 0x20});              // mov [rsp+20h], r10
    Put({0x4C, 0x89, 0x5C, 0x24, 0x28});              // mov [rsp+28h], r11
    Put({0x48, 0x8B, 0xCF});                          // mov rcx, rdi
    Put({0x48, 0x8B, 0xD3});                          // mov rdx, rbx
    Put({0x4D, 0x8B, 0xC2});                          // mov r8, r10
    Put({0x4D, 0x8B, 0xCB});                          // mov r9, r11
    Put({0x48, 0xB8}); Ptr(target);                   // mov rax, target
    Put({0xFF, 0xD0});                                // call rax
    Put({0x84, 0xC0});                                // test al, al
    uint8_t* const jneOp = m;
    Put({0x75, 0x00});                                // jne done (patched below)
    Put({0x4C, 0x8B, 0x54, 0x24, 0x20});              // mov r10, [rsp+20h]
    Put({0x4C, 0x8B, 0x5C, 0x24, 0x28});              // mov r11, [rsp+28h]
    uint8_t* const movssOp = m;
    Put({0xF3, 0x0F, 0x10, 0x25, 0, 0, 0, 0});        // movss xmm4, [rip+disp32]
    uint8_t* const doneLbl = m;
    Put({0x48, 0x83, 0xC4, 0x38});                    // add rsp, 38h
    Put({0xC3});                                      // ret
    *codeLenOut = static_cast<size_t>(m - base);

    // Align 4 for 0.5f constant.
    while ((reinterpret_cast<uintptr_t>(m) & 3u) != 0) *m++ = 0xCC;
    uint8_t* const halfAddr = m;
    const uint32_t halfBits = 0x3F000000u;
    memcpy(m, &halfBits, 4);
    m += 4;

    jneOp[1] = static_cast<uint8_t>(doneLbl - (jneOp + 2));
    const int32_t halfDisp = static_cast<int32_t>(halfAddr - (movssOp + 8));
    memcpy(movssOp + 4, &halfDisp, 4);
    return static_cast<size_t>(m - base);
}

// LoopBAdapter: called from exe+0x1F96250 (replaces 13 bytes: movsxd r12,[rbx]; mov rcx,r13; mov rsi,[r13+1B0h]).
// At entry: rsp = orig_rsp - 8. After sub rsp, 28h: rsp = orig_rsp - 30h -> orig_rsp + 48h == rsp + 78h.
//   sub rsp, 28h                  ; 4 bytes (PrologSize=4, UWOP_ALLOC_SMALL 0x28)
//   mov rcx, r13                  ; scene
//   mov rdx, rbx                  ; cur
//   mov r8, [rbp-40h]             ; end
//   mov rax, target; call rax     ; -> rax = newCur
//   mov rbx, rax
//   mov [rsp+78h], rax            ; update [orig_rsp+48h]
//   cmp rax, [rbp-40h]
//   je done_all
//   <13 displaced bytes verbatim: movsxd r12,[rbx]; mov rcx,r13; mov rsi,[r13+1B0h]>
//   xor eax, eax                  ; al = 0 -> resume at 0x1F9625D
//   add rsp, 28h
//   ret
// done_all:
//   mov al, 1                     ; al = 1 -> jump to 0x1F9662F
//   add rsp, 28h
//   ret
size_t BuildLoopBAdapter(uint8_t* base, const void* target, const uint8_t displaced[kLoopBPatchLen])
{
    uint8_t* m = base;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    const auto Ptr = [&m](const void* p) { memcpy(m, &p, 8); m += 8; };

    Put({0x48, 0x83, 0xEC, 0x28});                    // sub rsp, 28h
    Put({0x49, 0x8B, 0xCD});                          // mov rcx, r13
    Put({0x48, 0x8B, 0xD3});                          // mov rdx, rbx
    Put({0x4C, 0x8B, 0x45, 0xC0});                    // mov r8, [rbp-40h]
    Put({0x48, 0xB8}); Ptr(target);                   // mov rax, target
    Put({0xFF, 0xD0});                                // call rax
    Put({0x48, 0x8B, 0xD8});                          // mov rbx, rax
    Put({0x48, 0x89, 0x44, 0x24, 0x78});              // mov [rsp+78h], rax
    Put({0x48, 0x3B, 0x45, 0xC0});                    // cmp rax, [rbp-40h]
    uint8_t* const jeOp = m;
    Put({0x74, 0x00});                                // je done_all (patched below)
    memcpy(m, displaced, kLoopBPatchLen);
    m += kLoopBPatchLen;
    Put({0x31, 0xC0});                                // xor eax, eax
    Put({0x48, 0x83, 0xC4, 0x28});                    // add rsp, 28h
    Put({0xC3});                                      // ret
    uint8_t* const doneLbl = m;
    Put({0xB0, 0x01});                                // mov al, 1
    Put({0x48, 0x83, 0xC4, 0x28});                    // add rsp, 28h
    Put({0xC3});                                      // ret

    jeOp[1] = static_cast<uint8_t>(doneLbl - (jeOp + 2));
    return static_cast<size_t>(m - base);
}

// FusedLoopAAdapter: called from exe+0x1F96008 (replaces 26 bytes up to `cmp rdi, rax; je 0x1F96209`).
//   sub rsp, 28h                  ; 4 bytes (PrologSize=4, UWOP_ALLOC_SMALL 0x28)
//   mov rcx, r13                  ; scene
//   lea rdx, [rbp+0A0h]           ; GroupsToRemove
//   mov rax, target; call rax     ; -> al = 1 (handled) or 0 (fallback)
//   test al, al
//   je fallback
//   xor edi, edi                  ; rdi = 0
//   xor eax, eax                  ; rax = 0 -> caller `cmp rdi, rax; je 0x1F96209` skips Loop A
//   add rsp, 28h
//   ret
// fallback:
//   <26 displaced bytes verbatim> ; rdi = begin, rax = end, [rbp-40h] = end
//   mov r11d, 1                   ; restore live volatile r11d = 1
//   xor r8d, r8d                  ; restore live volatile r8 = 0
//   add rsp, 28h
//   ret
size_t BuildFusedLoopAAdapter(uint8_t* base, const void* target, const uint8_t displaced[kLoopAEntryPatchLen])
{
    uint8_t* m = base;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    const auto Ptr = [&m](const void* p) { memcpy(m, &p, 8); m += 8; };

    Put({0x48, 0x83, 0xEC, 0x28});                    // sub rsp, 28h
    Put({0x49, 0x8B, 0xCD});                          // mov rcx, r13
    Put({0x48, 0x8D, 0x95, 0xA0, 0x00, 0x00, 0x00});  // lea rdx, [rbp+0A0h]
    Put({0x48, 0xB8}); Ptr(target);                   // mov rax, target
    Put({0xFF, 0xD0});                                // call rax
    Put({0x84, 0xC0});                                // test al, al
    uint8_t* const jeOp = m;
    Put({0x74, 0x00});                                // je fallback (patched below)
    Put({0x31, 0xFF});                                // xor edi, edi
    Put({0x31, 0xC0});                                // xor eax, eax
    Put({0x48, 0x83, 0xC4, 0x28});                    // add rsp, 28h
    Put({0xC3});                                      // ret
    uint8_t* const fbLbl = m;
    memcpy(m, displaced, kLoopAEntryPatchLen);
    m += kLoopAEntryPatchLen;
    Put({0x41, 0xBB, 0x01, 0x00, 0x00, 0x00});        // mov r11d, 1
    Put({0x45, 0x31, 0xC0});                          // xor r8d, r8d
    Put({0x48, 0x83, 0xC4, 0x28});                    // add rsp, 28h
    Put({0xC3});                                      // ret

    jeOp[1] = static_cast<uint8_t>(fbLbl - (jeOp + 2));
    return static_cast<size_t>(m - base);
}

void WriteAllocSmallUnwind(uint8_t out[8], uint8_t allocBytes)
{
    memset(out, 0, 8);
    out[0] = 0x01;  // Version=1, Flags=0
    out[1] = 4;     // SizeOfProlog = 4 (sub rsp, imm8)
    out[2] = 1;     // CountOfCodes = 1
    out[3] = 0;     // FrameRegister = 0
    out[4] = 4;     // CodeOffset = 4
    out[5] = static_cast<uint8_t>(2u | (((allocBytes / 8u) - 1u) << 4));  // UWOP_ALLOC_SMALL
}

struct DiscoveredSites {
    uint8_t* consolidateEntry = nullptr;
    uint8_t* sortCall = nullptr;
    uint8_t* sortOrig = nullptr;
    uint8_t* pendingCall = nullptr;
    uint8_t* pendingOrig = nullptr;
    uint8_t* changedCall = nullptr;
    uint8_t* changedOrig = nullptr;
    uint8_t* uploadPatch = nullptr;
    uint8_t* uploadExit = nullptr;
    uint8_t* loopAInsertCall = nullptr;
    uint8_t* hashInsertOrig = nullptr;
    uint8_t* hashRehash = nullptr;
    uint8_t* arrReserve = nullptr;
    uint8_t* loopBHead = nullptr;
    uint8_t* loopBExit = nullptr;
    uint8_t* loopAEntry = nullptr;
    uint8_t* heightfieldRemove = nullptr;
    uint8_t* pendingGrow = nullptr;
    uint8_t* changedGrow = nullptr;
    uint8_t* changedBitsAdd = nullptr;
};

bool DiscoverAll(const GameModule& game, DiscoveredSites* out, const char** why)
{
    *out = {};
    const auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };

    // 1. Consolidate sort call & entry prologue (0x370A500 = sortCall - 0x54)
    {
        const auto h = FindAll(game.text, ParsePattern(kConsolidateSortPat));
        if (h.size() != 1) return fail("Consolidate sort site not found once");
        out->sortCall = h[0] + kConsolidateSortCallOff;
        out->sortOrig = RipTarget(out->sortCall, 1, 5);
        if (!game.text.Contains(out->sortOrig)) return fail("Consolidate sort target out of text");
        uint8_t* const entry = out->sortCall - kConsolidateEntryBackOff;
        if (!game.text.Contains(entry) || !MatchesAt(entry, ParsePattern(kConsolidateEntryPat)))
            return fail("Consolidate entry prologue mismatch");
        out->consolidateEntry = entry;
    }

    // 2. PendingFreeSpans resize call
    {
        const auto h = FindAll(game.text, ParsePattern(kPendingResizePat));
        if (h.size() != 1) return fail("PendingFreeSpans resize site not found once");
        out->pendingCall = h[0] + kPendingResizeCallOff;
        out->pendingOrig = RipTarget(out->pendingCall, 1, 5);
        if (!game.text.Contains(out->pendingOrig)) return fail("PendingFreeSpans resize target out of text");
    }

    // 3. ChangedGroups reset call (anchored after 0x1FE49D3)
    {
        const auto h = FindAll(game.text, ParsePattern(kChangedResetPat));
        if (h.size() != 1) return fail("ChangedGroups reset site not found once");
        out->changedCall = h[0] + kChangedResetCallOff;
        out->changedOrig = RipTarget(out->changedCall, 1, 5);
        if (!game.text.Contains(out->changedOrig)) return fail("ChangedGroups reset target out of text");
    }

    // 4. PrimitiveGroupUpload site
    {
        const auto h = FindAll(game.text, ParsePattern(kUploadSitePat));
        if (h.size() != 1) return fail("PrimitiveGroupUpload site not found once");
        out->uploadPatch = h[0] + kUploadPatchOff;
        out->uploadExit = RipTarget(h[0] + kUploadJeOff, 2, 6);
        if (!game.text.Contains(out->uploadExit)) return fail("PrimitiveGroupUpload exit out of text");
        const uint8_t* const halfPtr = RipTarget(out->uploadPatch, 4, 8);
        if (!game.rdata.Contains(halfPtr) || *reinterpret_cast<const uint32_t*>(halfPtr) != 0x3F000000u)
            return fail("PrimitiveGroupUpload 0.5f constant mismatch");
    }

    // 5. Loop A hash insert + rehash + ordered-array reserve
    {
        const auto h = FindAll(game.text, ParsePattern(kLoopAInsertPat));
        if (h.size() != 1) return fail("Loop A hash insert site not found once");
        out->loopAInsertCall = h[0] + kLoopAInsertCallOff;
        out->hashInsertOrig = RipTarget(out->loopAInsertCall, 1, 5);
        if (!game.text.Contains(out->hashInsertOrig) || !game.text.Contains(out->hashInsertOrig + kHashRehashSearchLen))
            return fail("Loop A hash insert target out of text");
        const Pattern rehashPat = ParsePattern(kHashRehashCallPat);
        const Section insertRange{out->hashInsertOrig, out->hashInsertOrig + kHashRehashSearchLen};
        const auto rh = FindAll(insertRange, rehashPat);
        if (rh.size() != 1) return fail("Loop A HashRehash call not found once");
        out->hashRehash = RipTarget(rh[0] + kHashRehashCallOff, 1, 5);
        if (!game.text.Contains(out->hashRehash)) return fail("Loop A HashRehash target out of text");

        // Resolve TConcurrentLinearArrayAllocator::Reserve(4B) via exact match to arrGrow's ResizeAllocation target.
        uint8_t* const arrGrow = RipTarget(h[0] + kLoopAArrGrowCallOff, 1, 5);
        if (game.text.Contains(arrGrow) && game.text.Contains(arrGrow + 0x70)) {
            const Section growRange{arrGrow, arrGrow + 0x70};
            const auto gt = FindAll(growRange, ParsePattern(kArrGrowTailPat));
            if (gt.size() == 1) {
                uint8_t* const resizeAlloc = RipTarget(gt[0] + kArrGrowTailJmpOff, 1, 5);
                uint8_t* matched = nullptr;
                int count = 0;
                for (uint8_t* cand : FindAll(game.text, ParsePattern(kArrReserve4Pat))) {
                    if (RipTarget(cand + kArrReserveJmpOff, 1, 5) == resizeAlloc) {
                        matched = cand;
                        ++count;
                    }
                }
                if (count == 1) out->arrReserve = matched;
            }
        }
    }

    // 6. Loop B head + back-edge + RemoveMeshCards negative-card early-return check
    {
        const auto h = FindAll(game.text, ParsePattern(kLoopBHeadPat));
        if (h.size() != 1) return fail("Loop B head site not found once");
        out->loopBHead = h[0];
        if (!game.text.Contains(out->loopBHead + kLoopBExitOff + 8)) return fail("Loop B body out of text");
        if (!MatchesAt(out->loopBHead + kLoopBBackEdgeOff, ParsePattern(kLoopBBackEdgePat)))
            return fail("Loop B back-edge mismatch");
        if (RipTarget(out->loopBHead + kLoopBBackEdgeOff + kLoopBBackJneOff, 2, 6) != out->loopBHead)
            return fail("Loop B back-edge target mismatch");
        out->loopBExit = out->loopBHead + kLoopBExitOff;
        uint8_t* const removeCards = RipTarget(out->loopBHead + kLoopBRemoveCardsCallOff, 1, 5);
        if (!game.text.Contains(removeCards) || !game.text.Contains(removeCards + 0x60) ||
            !MatchesAt(removeCards + kRemoveCardsNegEarlyOff, ParsePattern(kRemoveCardsNegEarlyPat)))
            return fail("Loop B RemoveMeshCards early-out mismatch");
    }

    // 7. Single-Pass Fused Loop A entry + helper functions (heightfield remove, PendingGrow, ChangedBitsAdd, ChangedGrow)
    {
        const auto h = FindAll(game.text, ParsePattern(kLoopAEntryPat));
        if (h.size() != 1) return fail("Loop A entry site not found once");
        out->loopAEntry = h[0];
        uint8_t* const jeTarget = RipTarget(out->loopAEntry + kLoopAEntryJeOff, 2, 6);
        if (!game.text.Contains(jeTarget) || jeTarget <= out->loopAEntry || jeTarget >= out->loopBHead)
            return fail("Loop A entry je target mismatch");

        const Section loopARange{out->loopAEntry, out->loopBHead};
        const auto hf = FindAll(loopARange, ParsePattern(kLoopAHeightfieldPat));
        if (hf.size() != 1) return fail("Loop A HeightfieldRemove call not found once");
        out->heightfieldRemove = RipTarget(hf[0] + kLoopAHeightfieldCallOff, 1, 5);
        if (!game.text.Contains(out->heightfieldRemove)) return fail("HeightfieldRemove target out of text");

        const Section loopBRange{out->loopBHead, out->loopBExit};
        const auto pg = FindAll(loopBRange, ParsePattern(kLoopBPendingGrowPat));
        if (pg.size() != 1) return fail("Loop B PendingGrow call not found once");
        out->pendingGrow = RipTarget(pg[0] + kLoopBPendingGrowCallOff, 1, 5);
        if (!game.text.Contains(out->pendingGrow)) return fail("PendingGrow target out of text");

        const auto cb = FindAll(loopBRange, ParsePattern(kLoopBChangedBitsAddPat));
        if (cb.size() != 1) return fail("Loop B ChangedBitsAdd call not found once");
        out->changedBitsAdd = RipTarget(cb[0] + kLoopBChangedBitsAddCallOff, 1, 5);
        if (!game.text.Contains(out->changedBitsAdd)) return fail("ChangedBitsAdd target out of text");

        const auto cg = FindAll(loopBRange, ParsePattern(kLoopBChangedGrowPat));
        if (cg.size() != 1) return fail("Loop B ChangedGrow call not found once");
        out->changedGrow = RipTarget(cg[0] + kLoopBChangedGrowCallOff, 1, 5);
        if (!game.text.Contains(out->changedGrow)) return fail("ChangedGrow target out of text");

        if (!out->arrReserve) return fail("TConcurrentLinearArrayAllocator::Reserve not resolved");
    }

    return true;
}

rollback::PatchSite MakeCallRel32Site(uint8_t* callSite, uint8_t* target)
{
    const int64_t d = target - (callSite + 5);
    const int32_t rel = static_cast<int32_t>(d);
    if (d != rel) return rollback::PatchSite{};
    return rollback::PatchSite::MakeCode(callSite + 1, &rel, 4);
}

}  // namespace

void SetLumenRemoveFastKeep(bool keepEnabled)
{
    g_keepCapacityOn.store(keepEnabled, std::memory_order_relaxed);
}

bool InstallLumenRemoveFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[lumenfast] start-up only (loaded late here): not installed");
        return false;
    }

    const GameModule& game = Game();
    DiscoveredSites s{};
    const char* why = "";
    if (!DiscoverAll(game, &s, &why)) {
        Log("[lumenfast] discovery failed (%s): not installed", why);
        return false;
    }

    // Allocate one near-game block for 5 jmp trampolines + Consolidate orig trampoline + 3 call adapters + unwind tables.
    constexpr size_t kOffTrampSort = 0x00;
    constexpr size_t kOffTrampPend = 0x10;
    constexpr size_t kOffTrampChg = 0x20;
    constexpr size_t kOffTrampHash = 0x30;
    constexpr size_t kOffUploadAdapter = 0x40;
    constexpr size_t kOffLoopBAdapter = 0xB0;
    constexpr size_t kOffFusedAdapter = 0x130;
    constexpr size_t kOffUnwindUpload = 0x1D0;
    constexpr size_t kOffUnwindLoopB = 0x1D8;
    constexpr size_t kOffUnwindFused = 0x1E0;
    constexpr size_t kOffUnwindConsol = 0x1E8;  // 12 bytes (+0x1E8..+0x1F3)
    constexpr size_t kOffFuncTable = 0x1F8;     // 4 * 12 = 48 bytes (+0x1F8..+0x227)
    constexpr size_t kOffTrampConsolHook = 0x230;
    constexpr size_t kOffTrampConsolOrig = 0x240;
    constexpr size_t kBlockSize = 0x280;

    uint8_t* const mem = AllocNearGame(kBlockSize);
    if (!mem) {
        Log("[lumenfast] no executable memory near game code: not installed");
        return false;
    }
    memset(mem, 0xCC, kBlockSize);

    WriteJmpAbs(mem + kOffTrampSort, reinterpret_cast<const void*>(&ConsolidateSortHook));
    WriteJmpAbs(mem + kOffTrampPend, reinterpret_cast<const void*>(&PendingResizeHook));
    WriteJmpAbs(mem + kOffTrampChg, reinterpret_cast<const void*>(&ChangedResizeHook));
    WriteJmpAbs(mem + kOffTrampHash, reinterpret_cast<const void*>(&HashInsertPresizeHook));
    WriteJmpAbs(mem + kOffTrampConsolHook, reinterpret_cast<const void*>(&FastConsolidateHook));
    memcpy(mem + kOffTrampConsolOrig, s.consolidateEntry, kConsolidatePrologLen);
    WriteJmpAbs(mem + kOffTrampConsolOrig + kConsolidatePrologLen, s.consolidateEntry + kConsolidatePrologLen);

    size_t uploadCodeLen = 0;
    const size_t uploadTotalLen = BuildUploadAdapter(mem + kOffUploadAdapter, reinterpret_cast<const void*>(&FastPrimitiveGroupUploadImpl), &uploadCodeLen);
    const size_t loopBLen = BuildLoopBAdapter(mem + kOffLoopBAdapter, reinterpret_cast<const void*>(&FastLoopBProcessImpl), s.loopBHead);
    const size_t fusedLen = BuildFusedLoopAAdapter(mem + kOffFusedAdapter, reinterpret_cast<const void*>(&FastFusedLoopAHook), s.loopAEntry);
    if (kOffUploadAdapter + uploadTotalLen > kOffLoopBAdapter ||
        kOffLoopBAdapter + loopBLen > kOffFusedAdapter ||
        kOffFusedAdapter + fusedLen > kOffUnwindUpload) {
        Log("[lumenfast] adapter size overflow: not installed");
        return false;
    }

    WriteAllocSmallUnwind(mem + kOffUnwindUpload, 0x38);
    WriteAllocSmallUnwind(mem + kOffUnwindLoopB, 0x28);
    WriteAllocSmallUnwind(mem + kOffUnwindFused, 0x28);
    // Register exact x64 UNWIND_INFO for Consolidate displaced prologue trampoline
    // (+0x00 push rbp [2B], +0x02 push rsi [1B], +0x03 lea rbp,[rsp-4Fh] [5B], +0x08 sub rsp,0B8h [7B]).
    {
        const uint8_t consolUnwind[12] = {
            0x01, 0x0F, 0x04, 0x00,  // Version=1, Flags=0, SizeOfProlog=15, CountOfCodes=4
            0x0F, 0x01, 0x17, 0x00,  // +0x0F: UWOP_ALLOC_LARGE(0xB8 = 23*8)
            0x03, 0x60,              // +0x03: UWOP_PUSH_NONVOL(RSI=6)
            0x02, 0x50,              // +0x02: UWOP_PUSH_NONVOL(RBP=5)
        };
        memcpy(mem + kOffUnwindConsol, consolUnwind, sizeof consolUnwind);
    }

    auto* const table = reinterpret_cast<RUNTIME_FUNCTION*>(mem + kOffFuncTable);
    table[0].BeginAddress = static_cast<DWORD>(kOffUploadAdapter);
    table[0].EndAddress = static_cast<DWORD>(kOffUploadAdapter + uploadCodeLen);
    table[0].UnwindData = static_cast<DWORD>(kOffUnwindUpload);
    table[1].BeginAddress = static_cast<DWORD>(kOffLoopBAdapter);
    table[1].EndAddress = static_cast<DWORD>(kOffLoopBAdapter + loopBLen);
    table[1].UnwindData = static_cast<DWORD>(kOffUnwindLoopB);
    table[2].BeginAddress = static_cast<DWORD>(kOffFusedAdapter);
    table[2].EndAddress = static_cast<DWORD>(kOffFusedAdapter + fusedLen);
    table[2].UnwindData = static_cast<DWORD>(kOffUnwindFused);
    table[3].BeginAddress = static_cast<DWORD>(kOffTrampConsolOrig);
    table[3].EndAddress = static_cast<DWORD>(kOffTrampConsolOrig + kConsolidatePrologLen + 14);
    table[3].UnwindData = static_cast<DWORD>(kOffUnwindConsol);

    // Verify all rel32 displacements fit BEFORE protecting RX, registering unwind, or modifying any code.
    const auto fits = [](const uint8_t* from, const uint8_t* to) {
        const int64_t d = to - from;
        return d == static_cast<int32_t>(d);
    };
    if (!fits(s.sortCall + 5, mem + kOffTrampSort) || !fits(s.pendingCall + 5, mem + kOffTrampPend) ||
        !fits(s.changedCall + 5, mem + kOffTrampChg) || !fits(s.loopAInsertCall + 5, mem + kOffTrampHash) ||
        !fits(s.uploadPatch + 5, mem + kOffUploadAdapter) || !fits(s.uploadPatch + 13, s.uploadExit) ||
        !fits(s.loopBHead + 5, mem + kOffLoopBAdapter) || !fits(s.loopBHead + 13, s.loopBExit) ||
        !fits(s.loopAEntry + 5, mem + kOffFusedAdapter) || !fits(s.consolidateEntry + 5, mem + kOffTrampConsolHook)) {
        FreeOwnCode(mem);
        Log("[lumenfast] stub out of rel32 range: not installed");
        return false;
    }

    if (!rollback::SealExecMemoryOrFree(mem, kBlockSize, "lumenfast")) {
        Log("[lumenfast] SealExecMemory failed: not installed");
        return false;
    }

    // Require unwind table registration BEFORE patching any call-adapter or trampoline site.
    if (!rollback::RegisterUnwindOrFree(mem, table, 4, "lumenfast")) {
        return false;
    }

    g_origSort = reinterpret_cast<SortFn>(s.sortOrig);
    g_origPendingResize = reinterpret_cast<PendingResizeFn>(s.pendingOrig);
    g_origChangedResize = reinterpret_cast<ChangedResizeFn>(s.changedOrig);
    g_origHashInsert = reinterpret_cast<HashInsertFn>(s.hashInsertOrig);
    g_hashRehash = reinterpret_cast<HashRehashFn>(s.hashRehash);
    g_arrReserve = reinterpret_cast<ArrReserveFn>(s.arrReserve);
    g_heightfieldRemove = reinterpret_cast<HeightfieldRemoveFn>(s.heightfieldRemove);
    g_pendingGrow = reinterpret_cast<PendingGrowFn>(s.pendingGrow);
    g_changedGrow = reinterpret_cast<ChangedGrowFn>(s.changedGrow);
    g_changedBitsAdd = reinterpret_cast<ChangedBitsAddFn>(s.changedBitsAdd);
    g_origConsolidate = reinterpret_cast<ConsolidateFn>(mem + kOffTrampConsolOrig);

    uint8_t uploadPatch[kUploadPatchLen] = {};
    {
        const int32_t relCall = static_cast<int32_t>((mem + kOffUploadAdapter) - (s.uploadPatch + 5));
        const int32_t relJne = static_cast<int32_t>(s.uploadExit - (s.uploadPatch + 13));
        uploadPatch[0] = 0xE8;
        memcpy(uploadPatch + 1, &relCall, 4);
        uploadPatch[5] = 0x84;
        uploadPatch[6] = 0xC0;
        uploadPatch[7] = 0x0F;
        uploadPatch[8] = 0x85;
        memcpy(uploadPatch + 9, &relJne, 4);
        uploadPatch[13] = 0x0F;
        uploadPatch[14] = 0x1F;
        uploadPatch[15] = 0x44;
        uploadPatch[16] = 0x00;
        uploadPatch[17] = 0x00;
    }

    uint8_t loopBPatch[kLoopBPatchLen] = {};
    {
        const int32_t relCall = static_cast<int32_t>((mem + kOffLoopBAdapter) - (s.loopBHead + 5));
        const int32_t relJne = static_cast<int32_t>(s.loopBExit - (s.loopBHead + 13));
        loopBPatch[0] = 0xE8;
        memcpy(loopBPatch + 1, &relCall, 4);
        loopBPatch[5] = 0x84;
        loopBPatch[6] = 0xC0;
        loopBPatch[7] = 0x0F;
        loopBPatch[8] = 0x85;
        memcpy(loopBPatch + 9, &relJne, 4);
    }

    uint8_t loopAPatch[kLoopAEntryPatchLen] = {
        0xE8, 0, 0, 0, 0,
        0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,  // 9-byte nop
        0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,  // 9-byte nop
        0x0F, 0x1F, 0x00,                                      // 3-byte nop
    };
    {
        const int32_t relCall = static_cast<int32_t>((mem + kOffFusedAdapter) - (s.loopAEntry + 5));
        memcpy(loopAPatch + 1, &relCall, 4);
    }

    uint8_t consolJmp[5] = {0xE9, 0, 0, 0, 0};
    {
        const int32_t rel = static_cast<int32_t>((mem + kOffTrampConsolHook) - (s.consolidateEntry + 5));
        memcpy(consolJmp + 1, &rel, 4);
    }

    const rollback::PatchSite sites[8] = {
        MakeCallRel32Site(s.sortCall, mem + kOffTrampSort),
        MakeCallRel32Site(s.pendingCall, mem + kOffTrampPend),
        MakeCallRel32Site(s.changedCall, mem + kOffTrampChg),
        MakeCallRel32Site(s.loopAInsertCall, mem + kOffTrampHash),
        rollback::PatchSite::MakeCode(s.uploadPatch, uploadPatch, sizeof uploadPatch),
        rollback::PatchSite::MakeCode(s.loopBHead, loopBPatch, sizeof loopBPatch),
        rollback::PatchSite::MakeCode(s.loopAEntry, loopAPatch, sizeof loopAPatch),
        rollback::PatchSite::MakeCode(s.consolidateEntry, consolJmp, sizeof consolJmp),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        sites, mem, {table, true}, /*liveExposed=*/!beforeGameCode, "lumenfast");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_origSort = nullptr;
            g_origPendingResize = nullptr;
            g_origChangedResize = nullptr;
            g_origHashInsert = nullptr;
            g_hashRehash = nullptr;
            g_arrReserve = nullptr;
            g_heightfieldRemove = nullptr;
            g_pendingGrow = nullptr;
            g_changedGrow = nullptr;
            g_changedBitsAdd = nullptr;
            g_origConsolidate = nullptr;
        }
        Log("[lumenfast] failed to patch site %zu (allRestored=%d)", outcome.failedSite, outcome.allRestored ? 1 : 0);
        return false;
    }

    g_installed = true;
    const auto rva = [&](const uint8_t* p) -> unsigned { return p ? static_cast<unsigned>(p - game.base) : 0u; };
    Log("[lumenfast] LumenRemoveFast installed: consol exe+0x%X, sort exe+0x%X, pending exe+0x%X, changed exe+0x%X, upload exe+0x%X (exit 0x%X), "
        "fusedLoopA exe+0x%X (hf 0x%X, pGrow 0x%X, cGrow 0x%X, cBits 0x%X, res 0x%X), loopB exe+0x%X (exit 0x%X)",
        rva(s.consolidateEntry), rva(s.sortCall), rva(s.pendingCall), rva(s.changedCall), rva(s.uploadPatch), rva(s.uploadExit),
        rva(s.loopAEntry), rva(s.heightfieldRemove), rva(s.pendingGrow), rva(s.changedGrow), rva(s.changedBitsAdd),
        rva(s.arrReserve), rva(s.loopBHead), rva(s.loopBExit));
    return true;
}

void LogLumenRemoveFastStats()
{
    if (!g_installed) return;
    const uint64_t cBmp = s_consolBmp.exchange(0);
    const uint64_t cBmpE = s_consolBmpElems.exchange(0);
    const uint64_t cGen = s_consolGeneral.exchange(0);
    const uint64_t cReuse = s_consolReused.exchange(0);
    const uint64_t cFb = s_consolFallback.exchange(0);
    const uint64_t sSmall = s_sortSmall.exchange(0);
    const uint64_t sAsc = s_sortAsc.exchange(0);
    const uint64_t sBmp = s_sortBitmap.exchange(0);
    const uint64_t sBmpE = s_sortBitmapElems.exchange(0);
    const uint64_t sRdx = s_sortRadix.exchange(0);
    const uint64_t sRdxE = s_sortRadixElems.exchange(0);
    const uint64_t sFb = s_sortFallback.exchange(0);
    const uint64_t uFast = s_uploadFast.exchange(0);
    const uint64_t uElems = s_uploadElems.exchange(0);
    const uint64_t uEmpty = s_uploadEmpty.exchange(0);
    const uint64_t uFb = s_uploadFallback.exchange(0);
    const uint64_t pKept = s_pendingKept.exchange(0);
    const uint64_t pStk = s_pendingStock.exchange(0);
    const uint64_t cKept = s_changedKept.exchange(0);
    const uint64_t cStk = s_changedStock.exchange(0);
    const uint64_t fCalls = s_fusedCalls.exchange(0);
    const uint64_t fFast = s_fusedFast.exchange(0);
    const uint64_t fFbG = s_fusedFbGroups.exchange(0);
    const uint64_t fBail = s_fusedBailout.exchange(0);
    const uint64_t fPreP = s_fusedPrePend.exchange(0);
    const uint64_t fPreC = s_fusedPreChg.exchange(0);
    const uint64_t fMaxB = s_fusedMaxBatch.exchange(0);
    const uint64_t fPar = s_fusedParallel.exchange(0);
    const uint64_t sPar = s_sortParallel.exchange(0);
    const uint64_t lbF = s_loopBFast.exchange(0);
    const uint64_t lbS = s_loopBStock.exchange(0);
    const uint64_t lbMax = s_loopBMaxBurst.exchange(0);
    if (!cBmp && !cGen && !sSmall && !sAsc && !sBmp && !sRdx && !uFast && !lbF && !fCalls) return;
    Log("[lumenfast] stats: consol(bmp %llu/%llu gen %llu reuse %llu fb %llu) "
        "sort(bmp %llu/%llu par %llu, rdx %llu/%llu, asc %llu, small %llu, fb %llu) "
        "upload(fast %llu/%llu empty %llu fb %llu) keep(pend %llu/%llu chg %llu/%llu) "
        "fused(calls %llu par %llu fast %llu fbGrp %llu bail %llu pre %llu/%llu max %llu) loopB(fast %llu stock %llu maxBurst %llu)",
        static_cast<unsigned long long>(cBmp), static_cast<unsigned long long>(cBmpE),
        static_cast<unsigned long long>(cGen), static_cast<unsigned long long>(cReuse), static_cast<unsigned long long>(cFb),
        static_cast<unsigned long long>(sBmp), static_cast<unsigned long long>(sBmpE), static_cast<unsigned long long>(sPar),
        static_cast<unsigned long long>(sRdx), static_cast<unsigned long long>(sRdxE),
        static_cast<unsigned long long>(sAsc), static_cast<unsigned long long>(sSmall), static_cast<unsigned long long>(sFb),
        static_cast<unsigned long long>(uFast), static_cast<unsigned long long>(uElems),
        static_cast<unsigned long long>(uEmpty), static_cast<unsigned long long>(uFb),
        static_cast<unsigned long long>(pKept), static_cast<unsigned long long>(pStk),
        static_cast<unsigned long long>(cKept), static_cast<unsigned long long>(cStk),
        static_cast<unsigned long long>(fCalls), static_cast<unsigned long long>(fPar), static_cast<unsigned long long>(fFast),
        static_cast<unsigned long long>(fFbG), static_cast<unsigned long long>(fBail),
        static_cast<unsigned long long>(fPreP), static_cast<unsigned long long>(fPreC), static_cast<unsigned long long>(fMaxB),
        static_cast<unsigned long long>(lbF), static_cast<unsigned long long>(lbS), static_cast<unsigned long long>(lbMax));
}

// ============================================================================
// Self-test entry points
// ============================================================================

bool LumenRemoveFastTestDiscover(const GameModule& game, uint32_t rvas[13], const char** why)
{
    DiscoveredSites s{};
    if (!DiscoverAll(game, &s, why)) return false;
    rvas[0] = static_cast<uint32_t>(s.sortCall - game.base);
    rvas[1] = static_cast<uint32_t>(s.pendingCall - game.base);
    rvas[2] = static_cast<uint32_t>(s.changedCall - game.base);
    rvas[3] = static_cast<uint32_t>(s.uploadPatch - game.base);
    rvas[4] = static_cast<uint32_t>(s.loopAInsertCall - game.base);
    rvas[5] = static_cast<uint32_t>(s.hashRehash - game.base);
    rvas[6] = s.arrReserve ? static_cast<uint32_t>(s.arrReserve - game.base) : 0u;
    rvas[7] = static_cast<uint32_t>(s.loopBHead - game.base);
    rvas[8] = static_cast<uint32_t>(s.loopAEntry - game.base);
    rvas[9] = static_cast<uint32_t>(s.heightfieldRemove - game.base);
    rvas[10] = static_cast<uint32_t>(s.pendingGrow - game.base);
    rvas[11] = static_cast<uint32_t>(s.changedGrow - game.base);
    rvas[12] = static_cast<uint32_t>(s.changedBitsAdd - game.base);
    return true;
}

uint8_t LumenRemoveFastTestFusedLoopA(void* scene, void* groupsToRemoveArr, void* reserveFn, void* hfRemoveFn,
                                      void* pendingGrowFn, void* changedGrowFn, void* changedBitsAddFn)
{
    return FastFusedLoopAImpl(static_cast<uint8_t*>(scene), static_cast<uint8_t*>(groupsToRemoveArr),
                              reinterpret_cast<ArrReserveFn>(reserveFn), reinterpret_cast<HeightfieldRemoveFn>(hfRemoveFn),
                              reinterpret_cast<PendingGrowFn>(pendingGrowFn), reinterpret_cast<ChangedGrowFn>(changedGrowFn),
                              reinterpret_cast<ChangedBitsAddFn>(changedBitsAddFn));
}

void LumenRemoveFastTestSort(void* data, int32_t num, uint8_t predVal, void* predPtr, void* stockFn)
{
    FastConsolidateSortImpl(static_cast<FSpan*>(data), num, predVal, predPtr, reinterpret_cast<SortFn>(stockFn));
}

void LumenRemoveFastTestConsolidate(void* alloc, void* resizeToFn, void* stockFn)
{
    FastConsolidateImpl(static_cast<uint8_t*>(alloc), reinterpret_cast<PendingResizeFn>(resizeToFn),
                        reinterpret_cast<ConsolidateFn>(stockFn));
}

uint8_t LumenRemoveFastTestUpload(const void* lsd, void* ub, const int32_t* begin, const int32_t* end)
{
    return FastPrimitiveGroupUploadImpl(static_cast<const uint8_t*>(lsd), static_cast<uint8_t*>(ub), begin, end);
}

int32_t* LumenRemoveFastTestLoopB(void* scene, int32_t* cur, int32_t* end)
{
    return FastLoopBProcessImpl(static_cast<uint8_t*>(scene), cur, end);
}

void LumenRemoveFastTestPendingResize(void* arr, int32_t req, bool keepOn, void* stockFn)
{
    PendingResizeImpl(static_cast<uint8_t*>(arr), req, keepOn, reinterpret_cast<PendingResizeFn>(stockFn));
}

void LumenRemoveFastTestChangedResize(void* arr, int32_t req, bool keepOn, void* stockFn)
{
    ChangedResizeImpl(static_cast<uint8_t*>(arr), req, keepOn, reinterpret_cast<ChangedResizeFn>(stockFn));
}

void LumenRemoveFastTestLoopAInsert(void* hash, uint8_t dist, void* hash2, uint32_t slot, int32_t key1, int32_t key2, uint8_t flag,
                                    void* origInsert, void* rehashFn, void* reserveFn)
{
    HashInsertPresizeImpl(static_cast<uint8_t*>(hash), dist, static_cast<uint8_t*>(hash2), slot, key1, key2, flag,
                          reinterpret_cast<HashInsertFn>(origInsert), reinterpret_cast<HashRehashFn>(rehashFn),
                          reinterpret_cast<ArrReserveFn>(reserveFn));
}

int LumenRemoveFastTestAdapters()
{
    // Test both compiled x64 call adapters end-to-end (stack alignment, unwind registration, handled + fallback paths).
    int fail = 0;
    uint8_t* const mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!mem) return 1;
    memset(mem, 0xCC, 4096);

    // 1. Build all 3 adapters + unwind info + RtlAddFunctionTable
    size_t upCodeLen = 0;
    const size_t upTotal = BuildUploadAdapter(mem + 0x00, reinterpret_cast<const void*>(&FastPrimitiveGroupUploadImpl), &upCodeLen);
    static const uint8_t kLoopBDisp[kLoopBPatchLen] = {
        0x4C, 0x63, 0x23, 0x49, 0x8B, 0xCD, 0x49, 0x8B, 0xB5, 0xB0, 0x01, 0x00, 0x00
    };
    const size_t lbLen = BuildLoopBAdapter(mem + 0x80, reinterpret_cast<const void*>(&FastLoopBProcessImpl), kLoopBDisp);
    static const uint8_t kFusedDisp[kLoopAEntryPatchLen] = {
        0x49, 0x63, 0x85, 0x38, 0x09, 0x00, 0x00,
        0x49, 0x8B, 0xBD, 0x30, 0x09, 0x00, 0x00,
        0x48, 0x8D, 0x0C, 0x80,
        0x48, 0x8D, 0x04, 0xCF,
        0x48, 0x89, 0x45, 0xC0,
    };
    // Test stub returning 1 when scene[0] == 1 else 0 (to verify both handled & fallback paths of FusedLoopAAdapter!)
    auto fakeFusedTarget = [](uint8_t* sc, uint8_t*) -> uint8_t { return sc && sc[0] != 0 ? 1 : 0; };
    uint8_t (*fakeFusedFn)(uint8_t*, uint8_t*) = fakeFusedTarget;
    const size_t faLen = BuildFusedLoopAAdapter(mem + 0x100, reinterpret_cast<const void*>(fakeFusedFn), kFusedDisp);
    if (upTotal > 0x80 || lbLen > 0x80 || faLen > 0xA0) fail |= 2;

    WriteAllocSmallUnwind(mem + 0x1B0, 0x38);
    WriteAllocSmallUnwind(mem + 0x1B8, 0x28);
    WriteAllocSmallUnwind(mem + 0x1C0, 0x28);
    auto* const table = reinterpret_cast<RUNTIME_FUNCTION*>(mem + 0x1D0);
    table[0] = RUNTIME_FUNCTION{0x00u, static_cast<DWORD>(upCodeLen), 0x1B0u};
    table[1] = RUNTIME_FUNCTION{0x80u, static_cast<DWORD>(0x80u + lbLen), 0x1B8u};
    table[2] = RUNTIME_FUNCTION{0x100u, static_cast<DWORD>(0x100u + faLen), 0x1C0u};
    if (!RtlAddFunctionTable(table, 3, reinterpret_cast<DWORD64>(mem))) fail |= 4;

    // Verify RtlLookupFunctionEntry resolves all 3 adapters cleanly.
    DWORD64 imgBase = 0;
    if (!RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(mem + 0x04), &imgBase, nullptr)) fail |= 8;
    if (!RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(mem + 0x84), &imgBase, nullptr)) fail |= 16;
    if (!RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(mem + 0x104), &imgBase, nullptr)) fail |= 256;

    // 2. Build tiny x64 test driver for UploadAdapter:
    //    uint64_t CallUp(const void* lsd [rcx], void* ub [rdx], const int32_t* begin [r8], const int32_t* end [r9], float* outXmm4 [rsp+28h])
    //    returns (al) | ((r10 == begin) << 8) | ((r11 == end) << 16)
    uint8_t* m = mem + 0x200;
    uint8_t* const callUp = m;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    Put({0x53, 0x57, 0x41, 0x54, 0x41, 0x55});        // push rbx, rdi, r12, r13 (4 pushes -> +32 + 8 ret = 40; sub 28h -> 16-aligned!)
    Put({0x48, 0x83, 0xEC, 0x28});                    // sub rsp, 28h (5th arg now at [rsp + 28h + 20h + 28h] = [rsp + 70h])
    Put({0x48, 0x8B, 0xF9});                          // mov rdi, rcx
    Put({0x48, 0x8B, 0xDA});                          // mov rbx, rdx
    Put({0x4D, 0x8B, 0xD0});                          // mov r10, r8
    Put({0x4D, 0x8B, 0xD9});                          // mov r11, r9
    Put({0x4D, 0x8B, 0xE0});                          // mov r12, r8  (save begin)
    Put({0x4D, 0x8B, 0xE9});                          // mov r13, r9  (save end)
    Put({0x0F, 0x57, 0xE4});                          // xorps xmm4, xmm4 (poison xmm4 before fallback test)
    {
        const int32_t rel = static_cast<int32_t>((mem + 0x00) - (m + 5));
        Put({0xE8});
        memcpy(m, &rel, 4);
        m += 4;
    }
    Put({0x0F, 0xB6, 0xC0});                          // movzx eax, al
    Put({0x4D, 0x3B, 0xD4});                          // cmp r10, r12
    Put({0x75, 0x05});                                // jne +5
    Put({0x0D, 0x00, 0x01, 0x00, 0x00});              // or eax, 0x100
    Put({0x4D, 0x3B, 0xDD});                          // cmp r11, r13
    Put({0x75, 0x05});                                // jne +5
    Put({0x0D, 0x00, 0x00, 0x01, 0x00});              // or eax, 0x10000
    Put({0x48, 0x8B, 0x54, 0x24, 0x70});              // mov rdx, [rsp+70h] (outXmm4)
    Put({0xF3, 0x0F, 0x11, 0x22});                    // movss [rdx], xmm4
    Put({0x48, 0x83, 0xC4, 0x28});                    // add rsp, 28h
    Put({0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5B, 0xC3});  // pop r13, r12, rdi, rbx; ret

    // 3. Build tiny x64 test driver for LoopBAdapter:
    //    struct LbOut { uint64_t al; void* rbxOut; void* stackSlot48; int64_t r12Out; void* rcxOut; void* rsiOut; };
    //    void CallLb(void* scene [rcx], int32_t* cur [rdx], int32_t* end [r8], LbOut* out [r9])
    m = mem + 0x300;
    uint8_t* const callLb = m;
    Put({0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56});  // 9 pushes (72B) + ret (8B) = 80B (16-aligned!)
    Put({0x48, 0x81, 0xEC, 0xA0, 0x00, 0x00, 0x00});  // sub rsp, 0A0h (still 16-aligned!)
    Put({0x48, 0x8D, 0x6C, 0x24, 0x80});              // lea rbp, [rsp+80h] -> [rbp-40h] == [rsp+40h]
    Put({0x4C, 0x8B, 0xE9});                          // mov r13, rcx (scene)
    Put({0x48, 0x8B, 0xDA});                          // mov rbx, rdx (cur)
    Put({0x4C, 0x89, 0x45, 0xC0});                    // mov [rbp-40h], r8 (end)
    Put({0x48, 0x89, 0x5C, 0x24, 0x48});              // mov [rsp+48h], rbx (initial cursor slot)
    Put({0x4D, 0x8B, 0xF1});                          // mov r14, r9 (save out)
    Put({0x45, 0x33, 0xE4});                          // xor r12d, r12d
    Put({0x33, 0xF6});                                // xor esi, esi
    {
        const int32_t rel = static_cast<int32_t>((mem + 0x80) - (m + 5));
        Put({0xE8});
        memcpy(m, &rel, 4);
        m += 4;
    }
    Put({0x0F, 0xB6, 0xC0});                          // movzx eax, al
    Put({0x49, 0x89, 0x06});                          // mov [r14+00h], rax (al)
    Put({0x49, 0x89, 0x5E, 0x08});                    // mov [r14+08h], rbx
    Put({0x48, 0x8B, 0x44, 0x24, 0x48});              // mov rax, [rsp+48h]
    Put({0x49, 0x89, 0x46, 0x10});                    // mov [r14+10h], rax
    Put({0x4D, 0x89, 0x66, 0x18});                    // mov [r14+18h], r12
    Put({0x49, 0x89, 0x4E, 0x20});                    // mov [r14+20h], rcx
    Put({0x49, 0x89, 0x76, 0x28});                    // mov [r14+28h], rsi
    Put({0x48, 0x81, 0xC4, 0xA0, 0x00, 0x00, 0x00});  // add rsp, 0A0h
    Put({0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3});

    // 4. Build tiny x64 test driver for FusedLoopAAdapter:
    //    struct FaOut { uint64_t rdiOut, raxOut, rbpM40, r11Out, r8Out; };
    //    void CallFa(void* scene [rcx], FaOut* out [rdx])
    m = mem + 0x400;
    uint8_t* const callFa = m;
    Put({0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56});  // 9 pushes + ret = 80B (16-aligned!)
    Put({0x48, 0x81, 0xEC, 0x80, 0x01, 0x00, 0x00});  // sub rsp, 180h
    Put({0x48, 0x8D, 0x6C, 0x24, 0x60});              // lea rbp, [rsp+60h] -> [rbp-40h]=[rsp+20h], [rbp+0A0h]=[rsp+100h]
    Put({0x4C, 0x8B, 0xE9});                          // mov r13, rcx (scene)
    Put({0x4C, 0x8B, 0xF2});                          // mov r14, rdx (out)
    Put({0x41, 0xBB, 0x99, 0x00, 0x00, 0x00});        // poison r11d = 0x99
    Put({0x41, 0xB8, 0x77, 0x00, 0x00, 0x00});        // poison r8d = 0x77
    Put({0x48, 0xC7, 0x45, 0xC0, 0x00, 0x00, 0x00, 0x00});  // [rbp-40h] = 0
    {
        const int32_t rel = static_cast<int32_t>((mem + 0x100) - (m + 5));
        Put({0xE8});
        memcpy(m, &rel, 4);
        m += 4;
    }
    Put({0x49, 0x89, 0x3E});                          // [r14+00h] = rdi
    Put({0x49, 0x89, 0x46, 0x08});                    // [r14+08h] = rax
    Put({0x48, 0x8B, 0x45, 0xC0});                    // rax = [rbp-40h]
    Put({0x49, 0x89, 0x46, 0x10});                    // [r14+10h] = [rbp-40h]
    Put({0x4D, 0x89, 0x5E, 0x18});                    // [r14+18h] = r11
    Put({0x4D, 0x89, 0x46, 0x20});                    // [r14+20h] = r8
    Put({0x48, 0x81, 0xC4, 0x80, 0x01, 0x00, 0x00});  // add rsp, 180h
    Put({0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3});

    FlushInstructionCache(GetCurrentProcess(), mem, 4096);

    // Run UploadAdapter fallback test (negative index -> al==0, r10/r11 preserved, xmm4==0.5f).
    using CallUpFn = uint64_t (*)(const void*, void*, const int32_t*, const int32_t*, float*);
    alignas(16) uint8_t fakeLsd[0x300] = {};
    alignas(16) uint8_t fakeUb[0x40] = {};
    uint32_t scatterBuf[4] = {};
    alignas(16) uint8_t payBuf[128] = {};
    *reinterpret_cast<uint32_t**>(fakeUb + 0x00) = scatterBuf;
    *reinterpret_cast<uint8_t**>(fakeUb + 0x08) = payBuf;
    *reinterpret_cast<uint32_t*>(fakeUb + 0x14) = 4;
    *reinterpret_cast<uint32_t*>(fakeUb + 0x18) = 0x20;
    int32_t negList[2] = {0, -1};
    float xmm4Out = 0.0f;
    const uint64_t upRes = reinterpret_cast<CallUpFn>(callUp)(fakeLsd, fakeUb, negList, negList + 2, &xmm4Out);
    if (upRes != 0x10100ull || xmm4Out != 0.5f) fail |= 32;

    // Run LoopBAdapter partial-prefix fallback test (group 0 eligible, group 1 has MeshCardsIndex=5 -> returns al=0 at cur+1).
    struct LbOut {
        uint64_t al;
        void* rbxOut;
        void* stackSlot48;
        int64_t r12Out;
        void* rcxOut;
        void* rsiOut;
    };
    using CallLbFn = void (*)(void*, int32_t*, int32_t*, LbOut*);
    alignas(16) uint8_t fakeScene[0x300] = {};
    alignas(16) uint8_t groups[2 * 80] = {};
    int32_t dirtyArr[4] = {};
    *reinterpret_cast<int32_t**>(fakeScene + 0x180) = dirtyArr;
    *reinterpret_cast<int32_t*>(fakeScene + 0x18C) = 4;
    *reinterpret_cast<int32_t*>(fakeScene + 0x1A8) = 32;  // dirtyBitsNum
    *reinterpret_cast<uint8_t**>(fakeScene + 0x1B0) = groups;
    *reinterpret_cast<int32_t*>(fakeScene + 0x1B8) = 2;
    *reinterpret_cast<uint32_t*>(fakeScene + 0x1C0) = 0x3u;  // bits 0 and 1 allocated
    *reinterpret_cast<int32_t*>(fakeScene + 0x1D8) = 32;
    *reinterpret_cast<int32_t*>(fakeScene + 0x250 + 0x5C) = 10;  // inline pending max
    // Group 0: eligible
    *reinterpret_cast<int32_t*>(groups + 0x1C) = -1;
    *reinterpret_cast<int32_t*>(groups + 0x3C) = -1;
    // Group 1: MeshCardsIndex = 5 (forces fallback!)
    *reinterpret_cast<int32_t*>(groups + 80 + 0x1C) = 5;
    *reinterpret_cast<int32_t*>(groups + 80 + 0x3C) = -1;

    int32_t work[2] = {0, 1};
    LbOut lbOut{};
    reinterpret_cast<CallLbFn>(callLb)(fakeScene, work, work + 2, &lbOut);
    if (lbOut.al != 0 || lbOut.rbxOut != work + 1 || lbOut.stackSlot48 != work + 1 ||
        lbOut.r12Out != 1 || lbOut.rcxOut != fakeScene || lbOut.rsiOut != groups)
        fail |= 64;

    // Now make group 1 eligible too and run from work+1 -> must exhaust (al == 1, rbx == work+2).
    *reinterpret_cast<int32_t*>(groups + 80 + 0x1C) = -1;
    lbOut = {};
    reinterpret_cast<CallLbFn>(callLb)(fakeScene, work + 1, work + 2, &lbOut);
    if (lbOut.al != 1 || lbOut.rbxOut != work + 2 || lbOut.stackSlot48 != work + 2) fail |= 128;

    // Run FusedLoopAAdapter handled & fallback tests:
    {
        struct FaOut { uint64_t rdiOut, raxOut, rbpM40, r11Out, r8Out; };
        using CallFaFn = void (*)(void*, FaOut*);
        alignas(16) uint8_t fakeSc2[0x960] = {};
        uint8_t dummyRecs[3 * 0x28] = {};
        *reinterpret_cast<uint8_t**>(fakeSc2 + 0x930) = dummyRecs;
        *reinterpret_cast<int32_t*>(fakeSc2 + 0x938) = 3;

        // Handled (fakeSc2[0] = 1 -> returns 1 -> rdi == rax == 0 so caller `cmp rdi, rax; je 0x1F96209` skips Loop A!)
        fakeSc2[0] = 1;
        FaOut fa1{};
        reinterpret_cast<CallFaFn>(callFa)(fakeSc2, &fa1);
        if (fa1.rdiOut != 0 || fa1.raxOut != 0) fail |= 512;

        // Fallback (fakeSc2[0] = 0 -> returns 0 -> rdi == dummyRecs, rax == dummyRecs + 3*0x28, [rbp-40h] == rax, r11 == 1, r8 == 0!)
        fakeSc2[0] = 0;
        FaOut fa0{};
        reinterpret_cast<CallFaFn>(callFa)(fakeSc2, &fa0);
        const uint64_t wantBeg = reinterpret_cast<uintptr_t>(dummyRecs);
        const uint64_t wantEnd = reinterpret_cast<uintptr_t>(dummyRecs + 3 * 0x28);
        if (fa0.rdiOut != wantBeg || fa0.raxOut != wantEnd || fa0.rbpM40 != wantEnd || fa0.r11Out != 1 || fa0.r8Out != 0)
            fail |= 1024;
    }

    if (RtlDeleteFunctionTable(table) != FALSE) {
        VirtualFree(mem, 0, MEM_RELEASE);
    }
    return fail;
}

bool LumenRemoveFastTestParallelUnit()
{
    bool ok = true;

    // 1. Parallel bitmap sort parity (65,536 shuffled unit spans across 131,072 range -> 2048 words >= kSortParMinWords)
    {
        constexpr int32_t kN = 65536;
        std::vector<FSpan> spans(kN);
        for (int32_t i = 0; i < kN; ++i) {
            spans[i] = FSpan{100 + i * 2, 1};
        }
        uint32_t rng = 0x13579BDFu;
        for (int32_t i = kN - 1; i > 0; --i) {
            rng = rng * 1664525u + 1013904223u;
            const int32_t j = static_cast<int32_t>(rng % static_cast<uint32_t>(i + 1));
            std::swap(spans[i], spans[j]);
        }
        auto dummyStock = +[](FSpan*, int32_t, uint8_t, void*) {};
        const uint64_t parBefore = s_sortParallel.load(std::memory_order_relaxed);
        FastConsolidateSortImpl(spans.data(), kN, 0, nullptr, dummyStock);
        const uint64_t parAfter = s_sortParallel.load(std::memory_order_relaxed);
        if (ParallelWorkerCount() > 1 && parAfter <= parBefore) ok = false;
        for (int32_t i = 0; i < kN; ++i) {
            if (spans[i].start != 100 + i * 2 || spans[i].length != 1) {
                ok = false;
                break;
            }
        }
    }

    // 2. Parallel FastFusedLoopAImpl parity against sequential reference (40,000 refs: solo, shared across slices,
    //    duplicates across slices, heightfield, card-bearing, already-dirty)
    {
        constexpr int32_t kGroups = 42000;
        constexpr int32_t kWordCount = (kGroups + 31) / 32;
        struct SimEnv {
            uint8_t scene[0x960] = {};
            std::vector<uint8_t> groups;
            std::vector<uint32_t> allocBits;
            std::vector<uint32_t> dirtyBits;
            std::vector<FSpan> pending;
            std::vector<int32_t> dirtyList;
            std::vector<void*> hfList;
            std::vector<uint8_t> records;
            std::vector<std::vector<int32_t>> recIdx;
            std::vector<std::vector<void*>> sharedSec;
            uint8_t gtrArr[0x18] = {};
            std::vector<int32_t> gtrBuf;

            void Build()
            {
                groups.assign(static_cast<size_t>(kGroups) * 80u, 0);
                allocBits.assign(static_cast<size_t>(kWordCount), 0xFFFFFFFFu);
                dirtyBits.assign(static_cast<size_t>(kWordCount), 0u);
                pending.resize(65536);
                dirtyList.resize(65536);

                auto setPrim = [&](int32_t g, void* p) {
                    uint8_t* ptr = groups.data() + static_cast<size_t>(g) * 80u;
                    *reinterpret_cast<void**>(ptr + 0x00) = p;
                    *reinterpret_cast<void**>(ptr + 0x08) = nullptr;
                    *reinterpret_cast<int32_t*>(ptr + 0x10) = 1;
                    *reinterpret_cast<int32_t*>(ptr + 0x1C) = -1;
                    *reinterpret_cast<int32_t*>(ptr + 0x3C) = -1;
                    *reinterpret_cast<uint32_t*>(ptr + 0x4C) = 0xCAFE0000u | static_cast<uint32_t>(g & 0xFFFF);
                };

                // Record 0: giant 25,000-group primitive (splits across multiple workers!)
                // Records 1..150: 100 groups each (15,000 more -> 40,000 total)
                const int32_t numRecs = 151;
                records.assign(static_cast<size_t>(numRecs) * 0x28u, 0);
                recIdx.resize(numRecs);
                void* prim0 = reinterpret_cast<void*>(0x10000000ull);
                recIdx[0].reserve(25000);
                for (int32_t i = 0; i < 25000; ++i) {
                    setPrim(i, prim0);
                    recIdx[0].push_back(i);
                }
                int32_t nextG = 25000;
                for (int32_t r = 1; r < numRecs; ++r) {
                    void* pr = reinterpret_cast<void*>(0x10000000ull + static_cast<uint64_t>(r) * 0x100ull);
                    recIdx[r].reserve(100);
                    for (int32_t k = 0; k < 100; ++k) {
                        const int32_t g = nextG++;
                        setPrim(g, pr);
                        recIdx[r].push_back(g);
                    }
                }
                // Inject tricky edge cases across slice boundaries:
                // (a) Shared group g=500 between rec 0 and rec 100 (Secondary storage, 2 prims)
                {
                    void* pr100 = reinterpret_cast<void*>(0x10000000ull + 100ull * 0x100ull);
                    sharedSec.push_back({prim0, pr100});
                    uint8_t* ptr = groups.data() + 500u * 80u;
                    *reinterpret_cast<void**>(ptr + 0x08) = sharedSec.back().data();
                    *reinterpret_cast<int32_t*>(ptr + 0x10) = 2;
                    recIdx[100][5] = 500;
                }
                // (b) Duplicate fast group g=12000 appearing in rec 0 AND rec 120 with same prim0
                {
                    recIdx[120][0] = 12000;
                    uint8_t* rec120 = records.data() + 120u * 0x28u;
                    (void)rec120;
                }
                // (c) Card-bearing group g=17000 (MeshCardsIndex = 42 -> fallback)
                *reinterpret_cast<int32_t*>(groups.data() + 17000u * 80u + 0x1C) = 42;
                // (d) Heightfield group g=26000 (rec 11)
                {
                    void* pr11 = reinterpret_cast<void*>(0x10000000ull + 11ull * 0x100ull);
                    groups[26000u * 80u + 0x46] = 1;
                    hfList.push_back(pr11);
                }
                // (e) Already-dirty group g=30000
                dirtyBits[30000u >> 5] |= (1u << (30000u & 31u));

                for (int32_t r = 0; r < numRecs; ++r) {
                    uint8_t* rec = records.data() + static_cast<size_t>(r) * 0x28u;
                    void* pr = (r == 120) ? prim0
                                          : reinterpret_cast<void*>(0x10000000ull + static_cast<uint64_t>(r) * 0x100ull);
                    if (r == 120) {
                        for (int32_t k = 1; k < 100; ++k) setPrim(recIdx[r][k], pr);
                    }
                    *reinterpret_cast<void**>(rec + 0x00) = pr;
                    *reinterpret_cast<int32_t**>(rec + 0x18) = recIdx[r].data();
                    *reinterpret_cast<int32_t*>(rec + 0x20) = static_cast<int32_t>(recIdx[r].size());
                }

                // Wire scene pointers
                *reinterpret_cast<int32_t**>(scene + 0x180) = dirtyList.data();
                *reinterpret_cast<int32_t*>(scene + 0x188) = 0;
                *reinterpret_cast<int32_t*>(scene + 0x18C) = static_cast<int32_t>(dirtyList.size());
                *reinterpret_cast<uint32_t**>(scene + 0x190 + 0x10) = dirtyBits.data();
                *reinterpret_cast<int32_t*>(scene + 0x190 + 0x18) = kGroups;
                *reinterpret_cast<uint8_t**>(scene + 0x1B0) = groups.data();
                *reinterpret_cast<int32_t*>(scene + 0x1B8) = kGroups;
                *reinterpret_cast<uint32_t**>(scene + 0x1C0 + 0x10) = allocBits.data();
                *reinterpret_cast<int32_t*>(scene + 0x1C0 + 0x18) = kGroups;
                *reinterpret_cast<FSpan**>(scene + 0x250 + 0x50) = pending.data();
                *reinterpret_cast<int32_t*>(scene + 0x250 + 0x58) = 0;
                *reinterpret_cast<int32_t*>(scene + 0x250 + 0x5C) = static_cast<int32_t>(pending.size());
                *reinterpret_cast<void***>(scene + 0x370) = hfList.data();
                *reinterpret_cast<int32_t*>(scene + 0x378) = static_cast<int32_t>(hfList.size());
                *reinterpret_cast<uint8_t**>(scene + 0x930) = records.data();
                *reinterpret_cast<int32_t*>(scene + 0x938) = numRecs;
            }
        };

        SimEnv parEnv, seqEnv;
        parEnv.Build();
        seqEnv.Build();
        // Force seqEnv onto sequential path by setting pendingMax = 40000 - 1? No, just cap pendingMax < totalRefs?
        // Actually set pendingMax = 39999 so origPendingNum + totalRefs (40000) > pendingMax forces sequential path,
        // while fastCount (~39996) still fits!
        *reinterpret_cast<int32_t*>(seqEnv.scene + 0x250 + 0x5C) = 39999;

        static std::vector<int32_t>* s_gtrOut = nullptr;
        auto fakeReserve = +[](uint8_t* arr, uint32_t cnt) {
            s_gtrOut->assign(cnt, 0);
            *reinterpret_cast<int32_t**>(arr + 0x00) = s_gtrOut->data();
            *reinterpret_cast<int32_t*>(arr + 0x0C) = static_cast<int32_t>(cnt);
        };
        auto fakeHfRemove = +[](uint8_t* arr, int32_t idx, int32_t cnt, uint8_t) {
            auto** d = *reinterpret_cast<void***>(arr);
            int32_t& n = *reinterpret_cast<int32_t*>(arr + 8);
            if (idx >= 0 && idx + cnt <= n) {
                for (int32_t i = idx; i + cnt < n; ++i) d[i] = d[i + cnt];
                n -= cnt;
            }
        };
        auto fakeGrow = +[](uint8_t*, int32_t) {};
        auto fakeBitsAdd = +[](uint8_t*, uint8_t, int32_t) -> int32_t { return 0; };

        const uint64_t parBefore = s_fusedParallel.load(std::memory_order_relaxed);
        s_gtrOut = &parEnv.gtrBuf;
        const uint8_t rPar = FastFusedLoopAImpl(parEnv.scene, parEnv.gtrArr, fakeReserve, fakeHfRemove, fakeGrow, fakeGrow, fakeBitsAdd);
        const uint64_t parAfter = s_fusedParallel.load(std::memory_order_relaxed);

        s_gtrOut = &seqEnv.gtrBuf;
        const uint8_t rSeq = FastFusedLoopAImpl(seqEnv.scene, seqEnv.gtrArr, fakeReserve, fakeHfRemove, fakeGrow, fakeGrow, fakeBitsAdd);

        if (rPar != 1 || rSeq != 1) ok = false;
        if (ParallelWorkerCount() > 1 && parAfter <= parBefore) ok = false;
        // Group 500 uses heap-allocated Secondary pointers (different addresses in parEnv vs seqEnv): check its Num==0,
        // then normalize its +0x08 pointer before byte-for-byte comparison of all 42,000 groups.
        if (*reinterpret_cast<const int32_t*>(parEnv.groups.data() + 500u * 80u + 0x10) != 0 ||
            *reinterpret_cast<const int32_t*>(seqEnv.groups.data() + 500u * 80u + 0x10) != 0)
            ok = false;
        *reinterpret_cast<void**>(parEnv.groups.data() + 500u * 80u + 0x08) = nullptr;
        *reinterpret_cast<void**>(seqEnv.groups.data() + 500u * 80u + 0x08) = nullptr;
        if (parEnv.groups != seqEnv.groups) ok = false;
        if (parEnv.allocBits != seqEnv.allocBits) ok = false;
        if (parEnv.dirtyBits != seqEnv.dirtyBits) ok = false;
        if (*reinterpret_cast<int32_t*>(parEnv.scene + 0x378) != *reinterpret_cast<int32_t*>(seqEnv.scene + 0x378)) ok = false;

        const int32_t pNumPar = *reinterpret_cast<int32_t*>(parEnv.scene + 0x250 + 0x58);
        const int32_t pNumSeq = *reinterpret_cast<int32_t*>(seqEnv.scene + 0x250 + 0x58);
        const int32_t dNumPar = *reinterpret_cast<int32_t*>(parEnv.scene + 0x188);
        const int32_t dNumSeq = *reinterpret_cast<int32_t*>(seqEnv.scene + 0x188);
        if (pNumPar != pNumSeq || dNumPar != dNumSeq) {
            ok = false;
        } else {
            std::vector<int32_t> pA(pNumPar), pB(pNumSeq);
            for (int32_t i = 0; i < pNumPar; ++i) { pA[i] = parEnv.pending[i].start; pB[i] = seqEnv.pending[i].start; }
            std::sort(pA.begin(), pA.end());
            std::sort(pB.begin(), pB.end());
            if (pA != pB) ok = false;

            std::vector<int32_t> dA(parEnv.dirtyList.begin(), parEnv.dirtyList.begin() + dNumPar);
            std::vector<int32_t> dB(seqEnv.dirtyList.begin(), seqEnv.dirtyList.begin() + dNumSeq);
            std::sort(dA.begin(), dA.end());
            std::sort(dB.begin(), dB.end());
            if (dA != dB) ok = false;
        }

        const int32_t fbPar = *reinterpret_cast<int32_t*>(parEnv.gtrArr + 0x08);
        const int32_t fbSeq = *reinterpret_cast<int32_t*>(seqEnv.gtrArr + 0x08);
        if (fbPar != fbSeq || fbPar != 3 || parEnv.gtrBuf != seqEnv.gtrBuf) ok = false;
    }

    return ok;
}

}  // namespace opf
