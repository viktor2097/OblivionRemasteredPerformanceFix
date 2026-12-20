// LumenAddFast:
// Engine-level UE 5.3 optimizations for UpdateLumenScenePrimitives Add Pass & FSpanAllocator::Allocate
// (shipping build 19115871, TimeDateStamp=0xF19077A4):
//
//  1. Unmerged ISM Add-Pass Replacement (exe+0x1F9782C..0x1F97E84 -> exit exe+0x1F980D7):
//     When adding unmerged InstancedStaticMesh (foliage/trees/grass) primitives with N > 1 instances,
//     stock UpdateLumenScenePrimitives executes a single-threaded per-instance loop that:
//       - calls FSpanAllocator::Allocate(1) N times (hit by a 4B+4B->8B store-forwarding stall at 0x1DF89FA),
//       - calls TBitArray::SetRange(idx, 1, true) out-of-line N times (0xDA43B0),
//       - grows PrimitiveGroups.Elements, AllocationFlags, ChangedGroupsBits (64 bits at a time), and
//         ChangedGroups (repeated FMallocBinned2::ReallocExternal + memcpy at 0x1F97B3F) incrementally,
//       - default-constructs each FLumenPrimitiveGroup (with another store-forwarding stall at 0x1F97A22)
//         only to overwrite every field 30 instructions later,
//       - promotes 12 floats to a 128-byte stack FMatrix44d, spills/reloads 10 XMM regs into
//         FMatrix44d::operator* (0xEAE0B0), spills/reloads 10 XMM regs again into
//         FBox3f::TransformBy(const FMatrix44d&) (0x26EDAF0), and recomputes constant LocalBounds
//         origin/extent on every instance.
//     Replaced via a 17-byte call adapter at exe+0x1F9782C with its own registered x64 UNWIND_INFO
//     (avoiding the chained unwind record of 0x1F966CF..0x1F9816E, and leaving 0x1F978CE..0x1F97914
//     untouched so LumenKeepArrayCapacity / LumenGrow discovery and patching stay 100% intact):
//       - Batches all N FSpanAllocator::Allocate(1) calls into O(spans_consumed) with exact Consolidate
//         and FirstNonEmptySpan parity, writing directly into primInfo->LumenPrimitiveGroupIndices.
//       - Pre-grows PrimitiveGroups.Elements (via live RipTarget(0x1F97902) -> LumenGrow), AllocationFlags,
//         ChangedGroupsBits, and ChangedGroups ONCE up front.
//       - Sets AllocationFlags and ChangedGroupsBits inline with zero out-of-line SetRange calls.
//       - Hoists loop-invariant LocalToWorld and single-bound Origin/Extent outside the loop.
//       - Fuses FMatrix44d::operator* + FBox3f::TransformBy with exact IEEE-754 non-FMA operand order
//         (runtime-dispatched AVX __m256d with bit-identical SSE2 fallback) and writes each 76-byte
//         FLumenPrimitiveGroup (+0x4C..4F preserved) in one prefetched pass, sharded across up to 6
//         Win32 threadpool workers for N >= 1024.
//
//  2. FSpanAllocator::Allocate Fast Detour (exe+0x1DF8960):
//     Inlines SearchFreeList (0x37326D0) and replaces the MSVC 4B+4B->8B stack store-forwarding stall
//     (0x1DF89E8..0x1DF89FA) with a single 64-bit packed register store for all non-ISM callers
//     (MeshCards, Cards, PageTable, Heightfields, single-instance primitives), routing Consolidate
//     through exe+0x370A500.
//
// 100% bit-identical to stock, zero visual/LOD/Lumen compromises, zero INI knobs, universal across CPUs/GPUs.
#include "common.h"
#include "rollback_safe.h"

#include <emmintrin.h>
#include <immintrin.h>
#include <intrin.h>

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

using PrimIdxGrowFn = void (*)(uint8_t* arr, int32_t oldNum);
using ElemGrowFn = void (*)(uint8_t* arr, int32_t oldNum);
using BitArrayAddUninitFn = int32_t (*)(uint8_t* bits, int32_t numBits);
using BitArraySetRangeFn = void (*)(uint8_t* bits, int32_t index, int32_t numBits, uint8_t val);
using FreeFn = void (*)(void* ptr);
using ChangedGrowFn = void (*)(uint8_t* arr, int32_t oldNum);
using ConsolidateFn = void (*)(uint8_t* spanAlloc);
using SpanAllocateFn = int32_t (*)(uint8_t* spanAlloc, int32_t num);

// ---- Byte patterns (build 19115871 RVAs in comments) ----

// 1. UpdateLumenScenePrimitives unmerged ISM loop entry (exe+0x1F9782C, patch len 17 up to 0x1F9783D).
//    Leaves exe+0x1F978CE..0x1F97914 (LumenKeepArrayCapacity kLumenGrowPattern) completely untouched.
constexpr char kAddIsmEntryPat[] =
    "48 63 7C 24 40 48 8B 5C 24 78 48 81 C3 18 01 00 00 "
    "48 63 73 10 89 75 C0 8D 04 37 89 43 10 8B 43 14 2B C6 3B F8 76 0A 8B D6 48 8B CB E8 ?? ?? ?? ??";
constexpr size_t kAddIsmPatchLen = 17;
constexpr size_t kAddIsmPrimIdxGrowCallOff = 0x2C;  // 0x1F97858 - 0x1F9782C

// Anchored checks inside 0x1F9782C..0x1F97E89:
constexpr char kSpanAllocCallCheck[] = "BA 01 00 00 00 48 8B CB E8";
constexpr size_t kSpanAllocCheckOff = 0x7C;   // 0x1F978A8 - 0x1F9782C
constexpr size_t kSpanAllocCallOff = 0x84;    // 0x1F978B0 - 0x1F9782C

constexpr char kElemGrowCallCheck[] = "41 8B D7 49 8B CC E8";
constexpr size_t kElemGrowCheckOff = 0xD0;    // 0x1F978FC - 0x1F9782C
constexpr size_t kElemGrowCallOff = 0xD6;     // 0x1F97902 - 0x1F9782C

constexpr char kBitAddUninitCheck[] = "8B D3 49 8D 4C 24 10 E8";
constexpr size_t kBitAddUninitCheckOff = 0x159;  // 0x1F97985 - 0x1F9782C
constexpr size_t kBitAddUninitCallOff = 0x160;   // 0x1F9798C - 0x1F9782C

constexpr char kBitSetRangeCheck[] = "44 8B C3 8B D0 E8";
constexpr size_t kBitSetRangeCheckOff = 0x16D;   // 0x1F97999 - 0x1F9782C
constexpr size_t kBitSetRangeCallOff = 0x172;    // 0x1F9799E - 0x1F9782C

constexpr char kFreeCallCheck[] = "48 8B 4B 08 48 85 C9 74 05 E8";
constexpr size_t kFreeCheckOff = 0x1D5;       // 0x1F97A01 - 0x1F9782C
constexpr size_t kFreeCallOff = 0x1DE;        // 0x1F97A0A - 0x1F9782C

constexpr char kChangedGrowCheck[] = "8B D1 48 8B CF E8";
constexpr size_t kChangedGrowCheckOff = 0x30E;   // 0x1F97B3A - 0x1F9782C
constexpr size_t kChangedGrowCallOff = 0x313;    // 0x1F97B3F - 0x1F9782C

constexpr char kLoopTailCheck[] = "3B 44 24 40 0F 8C ?? ?? ?? ?? E9";
constexpr size_t kLoopTailCheckOff = 0x64E;   // 0x1F97E7A - 0x1F9782C
constexpr size_t kLoopExitJmpOff = 0x658;     // 0x1F97E84 - 0x1F9782C

// 2. FSpanAllocator::Allocate entry (exe+0x1DF8960, first 14 bytes have zero RIP-relative ops).
constexpr char kSpanAllocEntryPat[] = "48 89 5C 24 10 57 48 83 EC 20 44 8B 41 08";
constexpr size_t kSpanAllocEntryPrologLen = 14;
constexpr char kSpanAllocSearchCheck[] = "48 8B D9 E8";
constexpr size_t kSpanAllocSearchCheckOff = 0x10;
constexpr char kSpanAllocConsolCheck[] = "48 8B CB E8";
constexpr size_t kSpanAllocConsolCheckOff = 0x29;
constexpr size_t kSpanAllocConsolCallOff = 0x2C;

// ---- Policy & tuning ----
constexpr int32_t kMaxIsmBatch = 2000000;
constexpr int kMaxAddParWorkers = 6;
constexpr int32_t kAddParMinInstances = 1024;
constexpr int32_t kAddParChunkTarget = 512;

// ---- Runtime state ----
uint8_t* g_elemGrowCallSite = nullptr;
PrimIdxGrowFn g_primIdxGrowFn = nullptr;
BitArrayAddUninitFn g_bitArrayAddUninitFn = nullptr;
BitArraySetRangeFn g_bitArraySetRangeFn = nullptr;
FreeFn g_freeFn = nullptr;
ChangedGrowFn g_changedGrowFn = nullptr;
ConsolidateFn g_consolidateFn = nullptr;
SpanAllocateFn g_origSpanAllocate = nullptr;
bool g_installed = false;
std::atomic<bool> g_forceSse2ForTest{false};

// ---- Telemetry ----
std::atomic<uint64_t> s_ismCalls{0}, s_ismInstances{0}, s_ismParallel{0}, s_ismFallback{0};
std::atomic<uint64_t> s_ismMaxBatch{0};
std::atomic<uint64_t> s_spanAllocFast{0}, s_spanAllocConsol{0}, s_spanAllocTail{0}, s_spanAllocFallback{0};

inline void UpdateMax(std::atomic<uint64_t>& dst, uint64_t val)
{
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (val > cur && !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

inline int MaxParallelWorkers()
{
    static const int cached = [] {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        int w = static_cast<int>(si.dwNumberOfProcessors / 2u);
        if (w < 2) w = 1;
        if (w > kMaxAddParWorkers) w = kMaxAddParWorkers;
        return w;
    }();
    return cached;
}

bool HasAvxSupport()
{
    static const bool cached = [] {
        int regs[4] = {};
        __cpuid(regs, 1);
        const bool hasOsxsave = (regs[2] & (1 << 27)) != 0;
        const bool hasAvx = (regs[2] & (1 << 28)) != 0;
        if (!hasOsxsave || !hasAvx) return false;
        const uint64_t xcr0 = _xgetbv(0);
        return (xcr0 & 0x6ull) == 0x6ull;
    }();
    return cached;
}

inline bool DoubleIsFinite(double d)
{
    uint64_t bits = 0;
    memcpy(&bits, &d, 8);
    return (bits & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

struct ParDispatch {
    void (*fn)(int worker, void* ctx) noexcept;
    void* ctx;
    std::atomic<int> nextWorker;
};

void CALLBACK ParTpCallback(PTP_CALLBACK_INSTANCE, PVOID context, PTP_WORK) noexcept
{
    auto* const d = static_cast<ParDispatch*>(context);
    const int w = d->nextWorker.fetch_add(1, std::memory_order_relaxed);
    d->fn(w, d->ctx);
}

struct TpWorkJoinGuard {
    PTP_WORK work = nullptr;
    ~TpWorkJoinGuard() noexcept
    {
        if (work) {
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
};

void RunParallelWork(int workers, void (*fn)(int, void*) noexcept, void* ctx) noexcept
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
    TpWorkJoinGuard joinGuard{work};
    for (int w = 1; w < workers; ++w) SubmitThreadpoolWork(work);
    fn(0, ctx);
}

// Default-construct FLumenPrimitiveGroup[first..last) identically to stock exe+0x1F97925..0x1F9797F
// (only needed in the rare case bGrowOnly / pre-existing SpanAllocator gap left unallocated tail slots).
void DefaultConstructGroups(uint8_t* groupsData, int32_t first, int32_t last)
{
    const __m128i kR1 = _mm_setr_epi32(0, 1, -1, -1);
    const __m128i kR2 = _mm_setr_epi32(-1, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF);
    const __m128i kR3 = _mm_setr_epi32(static_cast<int>(0xFF7FFFFFu), static_cast<int>(0xFF7FFFFFu),
                                       static_cast<int>(0xFF7FFFFFu), -1);
    constexpr uint64_t kR40 = 0x000000003F800000ull;
    for (int32_t s = first; s < last; ++s) {
        uint8_t* const g = groupsData + static_cast<size_t>(s) * 80u;
        *reinterpret_cast<uint64_t*>(g + 0x08) = 0ull;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x10), kR1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x20), kR2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x30), kR3);
        *reinterpret_cast<uint64_t*>(g + 0x40) = kR40;
        *reinterpret_cast<int32_t*>(g + 0x48) = -1;
    }
}

// ============================================================================
// 1. Fused MatMul44d + BoxTransformBy + Group-Fill Kernels (AVX & SSE2)
//    Exact non-FMA IEEE-754 parity with stock 0xEAE0B0 + 0x26EDAF0.
// ============================================================================

inline void StoreGroupPacked(uint8_t* g, const __m128i primRow, int32_t instIdx,
                             const __m128 bMin, const __m128 bMax, uint64_t q40, uint32_t lightMask)
{
    const __m128 neg1Ps = _mm_castsi128_ps(_mm_set1_epi32(-1));
    const __m128 row20Lo = _mm_unpacklo_ps(neg1Ps, bMin);
    const __m128 row20Hi = _mm_shuffle_ps(bMin, bMin, _MM_SHUFFLE(2, 1, 2, 1));
    const __m128 row20 = _mm_movelh_ps(row20Lo, row20Hi);

    const __m128 row30Hi = _mm_unpacklo_ps(_mm_movehl_ps(bMax, bMax), neg1Ps);
    const __m128 row30 = _mm_movelh_ps(bMax, row30Hi);

    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x00), primRow);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x10), _mm_setr_epi32(1, 1, instIdx, -1));
    _mm_storeu_ps(reinterpret_cast<float*>(g + 0x20), row20);
    _mm_storeu_ps(reinterpret_cast<float*>(g + 0x30), row30);
    *reinterpret_cast<uint64_t*>(g + 0x40) = q40;
    *reinterpret_cast<uint32_t*>(g + 0x48) = lightMask;
}

__declspec(noinline) void FillGroupsAvx(
    uint8_t* groupsData,
    const int32_t* outIndices,
    const float* instData,
    const double* ltw,
    const float* boundsData,
    int32_t numBounds,
    void* primInfo,
    int32_t oldElemNum,
    uint64_t q40,
    uint32_t lightMask,
    int32_t startIdx,
    int32_t endIdx,
    void** secOut,
    int32_t& secCount) noexcept
{
    const __m256d B0 = _mm256_loadu_pd(ltw + 0);
    const __m256d B1 = _mm256_loadu_pd(ltw + 4);
    const __m256d B2 = _mm256_loadu_pd(ltw + 8);
    const __m256d B3 = _mm256_loadu_pd(ltw + 12);
    const __m256d Z = _mm256_mul_pd(_mm256_setzero_pd(), B3);
    const __m256d absMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFll));

    const __m128i primRow = _mm_set_epi64x(0ll, static_cast<int64_t>(reinterpret_cast<uintptr_t>(primInfo)));
    const __m128 halfSs = _mm_set_ss(0.5f);

    __m256d oxV{}, oyV{}, ozV{}, exV{}, eyV{}, ezV{};
    const auto loadBounds = [&](int32_t bIdx) {
        const float* const b = boundsData + static_cast<size_t>(bIdx) * 6u;
        const __m128 minX = _mm_load_ss(b + 0);
        const __m128 minY = _mm_load_ss(b + 1);
        const __m128 minZ = _mm_load_ss(b + 2);
        const __m128 maxX = _mm_load_ss(b + 3);
        const __m128 maxY = _mm_load_ss(b + 4);
        const __m128 maxZ = _mm_load_ss(b + 5);
        const float ox = _mm_cvtss_f32(_mm_mul_ss(_mm_add_ss(minX, maxX), halfSs));
        const float oy = _mm_cvtss_f32(_mm_mul_ss(_mm_add_ss(maxY, minY), halfSs));
        const float oz = _mm_cvtss_f32(_mm_mul_ss(_mm_add_ss(maxZ, minZ), halfSs));
        const float ex = _mm_cvtss_f32(_mm_mul_ss(_mm_sub_ss(maxX, minX), halfSs));
        const float ey = _mm_cvtss_f32(_mm_mul_ss(_mm_sub_ss(maxY, minY), halfSs));
        const float ez = _mm_cvtss_f32(_mm_mul_ss(_mm_sub_ss(maxZ, minZ), halfSs));
        oxV = _mm256_set1_pd(static_cast<double>(ox));
        oyV = _mm256_set1_pd(static_cast<double>(oy));
        ozV = _mm256_set1_pd(static_cast<double>(oz));
        exV = _mm256_set1_pd(static_cast<double>(ex));
        eyV = _mm256_set1_pd(static_cast<double>(ey));
        ezV = _mm256_set1_pd(static_cast<double>(ez));
    };

    const bool singleBound = (numBounds == 1);
    if (singleBound) loadBounds(0);

    constexpr int32_t kPrefetchDist = 16;
    const int32_t preEnd = (startIdx + kPrefetchDist < endIdx) ? (startIdx + kPrefetchDist) : endIdx;
    for (int32_t p = startIdx; p < preEnd; ++p) {
        const char* const pg = reinterpret_cast<const char*>(groupsData + static_cast<size_t>(outIndices[p]) * 80u);
        _mm_prefetch(pg, _MM_HINT_T0);
        _mm_prefetch(pg + 64, _MM_HINT_T0);
    }

    for (int32_t i = startIdx; i < endIdx; ++i) {
        if (i + kPrefetchDist < endIdx) {
            const char* const pg =
                reinterpret_cast<const char*>(groupsData + static_cast<size_t>(outIndices[i + kPrefetchDist]) * 80u);
            _mm_prefetch(pg, _MM_HINT_T0);
            _mm_prefetch(pg + 64, _MM_HINT_T0);
        }
        if (!singleBound) {
            const int32_t bIdx = (static_cast<uint32_t>(i) < static_cast<uint32_t>(numBounds)) ? i : 0;
            loadBounds(bIdx);
        }

        const float* const f = instData + static_cast<size_t>(i) * 12u;
        const __m256d m0 = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[0])), B0),
                              _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[1])), B1)),
                _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[2])), B2)),
            Z);
        const __m256d m1 = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[3])), B0),
                              _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[4])), B1)),
                _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[5])), B2)),
            Z);
        const __m256d m2 = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[6])), B0),
                              _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[7])), B1)),
                _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[8])), B2)),
            Z);
        const __m256d m3 = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[9])), B0),
                              _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[10])), B1)),
                _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(f[11])), B2)),
            B3);

        const __m256d newExtD = _mm256_add_pd(
            _mm256_add_pd(_mm256_and_pd(_mm256_mul_pd(exV, m0), absMask),
                          _mm256_and_pd(_mm256_mul_pd(m1, eyV), absMask)),
            _mm256_and_pd(_mm256_mul_pd(m2, ezV), absMask));
        const __m256d newOrgD = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(oxV, m0), _mm256_mul_pd(m1, oyV)),
                _mm256_mul_pd(m2, ozV)),
            m3);

        const __m128 extF = _mm256_cvtpd_ps(newExtD);
        const __m128 orgF = _mm256_cvtpd_ps(newOrgD);
        const __m128 bMin = _mm_sub_ps(orgF, extF);
        const __m128 bMax = _mm_add_ps(orgF, extF);

        const int32_t gIdx = outIndices[i];
        uint8_t* const g = groupsData + static_cast<size_t>(gIdx) * 80u;
        if (gIdx < oldElemNum) {
            void* const oldSec = *reinterpret_cast<void* const*>(g + 0x08);
            if (oldSec && secOut) secOut[secCount++] = oldSec;
        }
        StoreGroupPacked(g, primRow, i, bMin, bMax, q40, lightMask);
    }
    _mm256_zeroupper();
}

__declspec(noinline) void FillGroupsSse2(
    uint8_t* groupsData,
    const int32_t* outIndices,
    const float* instData,
    const double* ltw,
    const float* boundsData,
    int32_t numBounds,
    void* primInfo,
    int32_t oldElemNum,
    uint64_t q40,
    uint32_t lightMask,
    int32_t startIdx,
    int32_t endIdx,
    void** secOut,
    int32_t& secCount) noexcept
{
    const __m128d B0L = _mm_loadu_pd(ltw + 0), B0H = _mm_loadu_pd(ltw + 2);
    const __m128d B1L = _mm_loadu_pd(ltw + 4), B1H = _mm_loadu_pd(ltw + 6);
    const __m128d B2L = _mm_loadu_pd(ltw + 8), B2H = _mm_loadu_pd(ltw + 10);
    const __m128d B3L = _mm_loadu_pd(ltw + 12), B3H = _mm_loadu_pd(ltw + 14);
    const __m128d ZL = _mm_mul_pd(_mm_setzero_pd(), B3L);
    const __m128d ZH = _mm_mul_pd(_mm_setzero_pd(), B3H);
    const __m128d absMask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFll));

    const __m128i primRow = _mm_set_epi64x(0ll, static_cast<int64_t>(reinterpret_cast<uintptr_t>(primInfo)));
    const __m128 halfSs = _mm_set_ss(0.5f);

    __m128d oxV{}, oyV{}, ozV{}, exV{}, eyV{}, ezV{};
    const auto loadBounds = [&](int32_t bIdx) {
        const float* const b = boundsData + static_cast<size_t>(bIdx) * 6u;
        const __m128 minX = _mm_load_ss(b + 0);
        const __m128 minY = _mm_load_ss(b + 1);
        const __m128 minZ = _mm_load_ss(b + 2);
        const __m128 maxX = _mm_load_ss(b + 3);
        const __m128 maxY = _mm_load_ss(b + 4);
        const __m128 maxZ = _mm_load_ss(b + 5);
        const float ox = _mm_cvtss_f32(_mm_mul_ss(_mm_add_ss(minX, maxX), halfSs));
        const float oy = _mm_cvtss_f32(_mm_mul_ss(_mm_add_ss(maxY, minY), halfSs));
        const float oz = _mm_cvtss_f32(_mm_mul_ss(_mm_add_ss(maxZ, minZ), halfSs));
        const float ex = _mm_cvtss_f32(_mm_mul_ss(_mm_sub_ss(maxX, minX), halfSs));
        const float ey = _mm_cvtss_f32(_mm_mul_ss(_mm_sub_ss(maxY, minY), halfSs));
        const float ez = _mm_cvtss_f32(_mm_mul_ss(_mm_sub_ss(maxZ, minZ), halfSs));
        oxV = _mm_set1_pd(static_cast<double>(ox));
        oyV = _mm_set1_pd(static_cast<double>(oy));
        ozV = _mm_set1_pd(static_cast<double>(oz));
        exV = _mm_set1_pd(static_cast<double>(ex));
        eyV = _mm_set1_pd(static_cast<double>(ey));
        ezV = _mm_set1_pd(static_cast<double>(ez));
    };

    const bool singleBound = (numBounds == 1);
    if (singleBound) loadBounds(0);

    constexpr int32_t kPrefetchDist = 16;
    const int32_t preEnd = (startIdx + kPrefetchDist < endIdx) ? (startIdx + kPrefetchDist) : endIdx;
    for (int32_t p = startIdx; p < preEnd; ++p) {
        const char* const pg = reinterpret_cast<const char*>(groupsData + static_cast<size_t>(outIndices[p]) * 80u);
        _mm_prefetch(pg, _MM_HINT_T0);
        _mm_prefetch(pg + 64, _MM_HINT_T0);
    }

    for (int32_t i = startIdx; i < endIdx; ++i) {
        if (i + kPrefetchDist < endIdx) {
            const char* const pg =
                reinterpret_cast<const char*>(groupsData + static_cast<size_t>(outIndices[i + kPrefetchDist]) * 80u);
            _mm_prefetch(pg, _MM_HINT_T0);
            _mm_prefetch(pg + 64, _MM_HINT_T0);
        }
        if (!singleBound) {
            const int32_t bIdx = (static_cast<uint32_t>(i) < static_cast<uint32_t>(numBounds)) ? i : 0;
            loadBounds(bIdx);
        }

        const float* const f = instData + static_cast<size_t>(i) * 12u;
        const auto rowMul = [&](float c0, float c1, float c2, const __m128d tailL, const __m128d tailH,
                                __m128d& outL, __m128d& outH) {
            const __m128d a0 = _mm_set1_pd(static_cast<double>(c0));
            const __m128d a1 = _mm_set1_pd(static_cast<double>(c1));
            const __m128d a2 = _mm_set1_pd(static_cast<double>(c2));
            outL = _mm_add_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(a0, B0L), _mm_mul_pd(a1, B1L)), _mm_mul_pd(a2, B2L)), tailL);
            outH = _mm_add_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(a0, B0H), _mm_mul_pd(a1, B1H)), _mm_mul_pd(a2, B2H)), tailH);
        };
        __m128d m0L, m0H, m1L, m1H, m2L, m2H, m3L, m3H;
        rowMul(f[0], f[1], f[2], ZL, ZH, m0L, m0H);
        rowMul(f[3], f[4], f[5], ZL, ZH, m1L, m1H);
        rowMul(f[6], f[7], f[8], ZL, ZH, m2L, m2H);
        rowMul(f[9], f[10], f[11], B3L, B3H, m3L, m3H);

        const __m128d extL = _mm_add_pd(
            _mm_add_pd(_mm_and_pd(_mm_mul_pd(exV, m0L), absMask), _mm_and_pd(_mm_mul_pd(m1L, eyV), absMask)),
            _mm_and_pd(_mm_mul_pd(m2L, ezV), absMask));
        const __m128d extH = _mm_add_pd(
            _mm_add_pd(_mm_and_pd(_mm_mul_pd(exV, m0H), absMask), _mm_and_pd(_mm_mul_pd(m1H, eyV), absMask)),
            _mm_and_pd(_mm_mul_pd(m2H, ezV), absMask));

        const __m128d orgL = _mm_add_pd(
            _mm_add_pd(_mm_add_pd(_mm_mul_pd(oxV, m0L), _mm_mul_pd(m1L, oyV)), _mm_mul_pd(m2L, ozV)), m3L);
        const __m128d orgH = _mm_add_pd(
            _mm_add_pd(_mm_add_pd(_mm_mul_pd(oxV, m0H), _mm_mul_pd(m1H, oyV)), _mm_mul_pd(m2H, ozV)), m3H);

        const __m128 extF = _mm_movelh_ps(_mm_cvtpd_ps(extL), _mm_cvtpd_ps(extH));
        const __m128 orgF = _mm_movelh_ps(_mm_cvtpd_ps(orgL), _mm_cvtpd_ps(orgH));
        const __m128 bMin = _mm_sub_ps(orgF, extF);
        const __m128 bMax = _mm_add_ps(orgF, extF);

        const int32_t gIdx = outIndices[i];
        uint8_t* const g = groupsData + static_cast<size_t>(gIdx) * 80u;
        if (gIdx < oldElemNum) {
            void* const oldSec = *reinterpret_cast<void* const*>(g + 0x08);
            if (oldSec && secOut) secOut[secCount++] = oldSec;
        }
        StoreGroupPacked(g, primRow, i, bMin, bMax, q40, lightMask);
    }
}

// ============================================================================
// 2. Unmerged ISM Add-Pass Implementation (exe+0x1F9782C)
// ============================================================================

uint8_t FastAddUnmergedIsmImpl(
    uint8_t* scene,
    uint8_t* primInfo,
    const uint8_t* proxy,
    int32_t numInstances,
    const uint8_t* instDataPlus8,
    PrimIdxGrowFn primIdxGrowFn,
    ElemGrowFn elemGrowFn,
    BitArrayAddUninitFn bitAddUninitFn,
    BitArraySetRangeFn bitSetRangeFn,
    FreeFn freeFn,
    ChangedGrowFn changedGrowFn,
    ConsolidateFn consolidateFn)
{
    if (!scene || !primInfo || !proxy || !instDataPlus8 || numInstances <= 0 || numInstances > kMaxIsmBatch ||
        !primIdxGrowFn || !elemGrowFn || !bitAddUninitFn || !bitSetRangeFn || !freeFn || !changedGrowFn || !consolidateFn) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    // Require default round-to-nearest-even FP mode and capture caller MXCSR for worker parity.
    const uint32_t callerMxcsr = _mm_getcsr();
    if ((callerMxcsr & 0x6000u) != 0u) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    // Require InstanceLocalBounds already populated (numBounds >= 1; numBounds == 0 falls back to stock 0x35DA940).
    const int32_t numBounds = *reinterpret_cast<const int32_t*>(proxy + 0xF0);
    if (numBounds <= 0) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const float* const boundsSec = *reinterpret_cast<const float* const*>(proxy + 0xE8);
    if (numBounds > 1 && !boundsSec) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const float* const boundsData = boundsSec ? boundsSec : reinterpret_cast<const float*>(proxy + 0xD0);

    // Require finite LocalToWorld matrix (all 16 doubles).
    const double* const ltw = reinterpret_cast<const double*>(proxy + 0x1A0);
    for (int k = 0; k < 16; ++k) {
        if (!DoubleIsFinite(ltw[k])) {
            s_ismFallback.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }

    // Validate all target arrays BEFORE mutating any state.
    uint8_t* const idxArr = primInfo + 0x118;
    const int32_t oldIdxNum = *reinterpret_cast<const int32_t*>(idxArr + 0x10);
    const int32_t oldIdxMax = *reinterpret_cast<const int32_t*>(idxArr + 0x14);
    if (oldIdxNum < 0 || oldIdxMax < oldIdxNum || oldIdxNum > 0x7FFFFFFF - numInstances ||
        (oldIdxMax > 1 && *reinterpret_cast<void* const*>(idxArr + 0x08) == nullptr)) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const elemsArr = scene + 0x1B0;
    const int32_t oldElemNum = *reinterpret_cast<const int32_t*>(elemsArr + 0x08);
    const int32_t oldElemMax = *reinterpret_cast<const int32_t*>(elemsArr + 0x0C);
    if (oldElemNum < 0 || oldElemMax < oldElemNum ||
        (oldElemMax > 0 && *reinterpret_cast<void* const*>(elemsArr + 0x00) == nullptr)) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const allocBits = scene + 0x1C0;
    const int32_t oldAllocBitsNum = *reinterpret_cast<const int32_t*>(allocBits + 0x18);
    const int32_t oldAllocBitsMax = *reinterpret_cast<const int32_t*>(allocBits + 0x1C);
    if (oldAllocBitsNum < oldElemNum || oldAllocBitsMax < oldAllocBitsNum) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const spanAlloc = scene + 0x1E0;
    const int32_t origCurSize = *reinterpret_cast<const int32_t*>(spanAlloc + 0x00);
    const int32_t origCurMaxSize = *reinterpret_cast<const int32_t*>(spanAlloc + 0x04);
    const int32_t origFirstNE = *reinterpret_cast<const int32_t*>(spanAlloc + 0x08);
    const int32_t origFreeNum = *reinterpret_cast<const int32_t*>(spanAlloc + 0x68);
    const int32_t origFreeMax = *reinterpret_cast<const int32_t*>(spanAlloc + 0x6C);
    const int32_t origPendNum = *reinterpret_cast<const int32_t*>(spanAlloc + 0xC8);
    if (origCurSize < 0 || origCurMaxSize < origCurSize || origFirstNE < 0 || origFreeNum < 0 ||
        origFreeMax < origFreeNum || origPendNum < 0 || origCurSize > 0x7FFFFFFF - numInstances ||
        (origFreeMax > 10 && *reinterpret_cast<void* const*>(spanAlloc + 0x60) == nullptr)) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const dirtyList = scene + 0x180;
    const int32_t oldDirtyNum = *reinterpret_cast<const int32_t*>(dirtyList + 0x08);
    const int32_t oldDirtyMax = *reinterpret_cast<const int32_t*>(dirtyList + 0x0C);
    if (oldDirtyNum < 0 || oldDirtyMax < oldDirtyNum || oldDirtyNum > 0x7FFFFFFF - numInstances ||
        (oldDirtyMax > 0 && *reinterpret_cast<void* const*>(dirtyList + 0x00) == nullptr)) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    uint8_t* const dirtyBits = scene + 0x190;
    int32_t dirtyBitsNum = *reinterpret_cast<const int32_t*>(dirtyBits + 0x18);
    const int32_t dirtyBitsMax = *reinterpret_cast<const int32_t*>(dirtyBits + 0x1C);
    if (dirtyBitsNum < 0 || dirtyBitsMax < dirtyBitsNum) {
        s_ismFallback.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    // Pre-allocate deferred old-secondary-pointer storage BEFORE any scene mutation so the parallel
    // fill phase is strictly non-throwing and allocation-free.
    std::vector<void*> secToFreeBuf;
    if (oldElemNum > 0) {
        try {
            secToFreeBuf.resize(static_cast<size_t>(numInstances));
        } catch (...) {
            s_ismFallback.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }

    // ---- Step 1: Grow primInfo->LumenPrimitiveGroupIndices ONCE (skipping redundant memset) ----
    const int32_t newIdxNum = oldIdxNum + numInstances;
    *reinterpret_cast<int32_t*>(idxArr + 0x10) = newIdxNum;
    if (static_cast<uint32_t>(numInstances) > static_cast<uint32_t>(oldIdxMax - oldIdxNum)) {
        primIdxGrowFn(idxArr, oldIdxNum);
    }
    int32_t* const idxSec = *reinterpret_cast<int32_t**>(idxArr + 0x08);
    int32_t* const outIndices = (idxSec ? idxSec : reinterpret_cast<int32_t*>(idxArr)) + oldIdxNum;

    // ---- Step 2: Batched FSpanAllocator::Allocate(1) x numInstances (exact Consolidate & FirstNonEmptySpan parity) ----
    int32_t allocated = 0;
    int32_t maxGroupIdx = -1;
    auto consumeFreeSpans = [&]() {
        FSpan* const freeSecNow = *reinterpret_cast<FSpan**>(spanAlloc + 0x60);
        FSpan* const freeData = freeSecNow ? freeSecNow : reinterpret_cast<FSpan*>(spanAlloc + 0x10);
        const int32_t freeNumNow = *reinterpret_cast<const int32_t*>(spanAlloc + 0x68);
        int32_t firstNE = *reinterpret_cast<const int32_t*>(spanAlloc + 0x08);
        int32_t scan = firstNE;
        while (allocated < numInstances && scan < freeNumNow) {
            int32_t len = freeData[scan].length;
            if (len >= 1) {
                int32_t st = freeData[scan].start;
                const int32_t take = (numInstances - allocated) < len ? (numInstances - allocated) : len;
                for (int32_t k = 0; k < take; ++k) {
                    outIndices[allocated + k] = st + k;
                }
                if (st + take - 1 > maxGroupIdx) maxGroupIdx = st + take - 1;
                allocated += take;
                st += take;
                len -= take;
                const uint64_t packed = static_cast<uint64_t>(static_cast<uint32_t>(st)) |
                                        (static_cast<uint64_t>(static_cast<uint32_t>(len)) << 32);
                *reinterpret_cast<uint64_t*>(&freeData[scan]) = packed;
                if (len == 0 && firstNE == scan) {
                    firstNE = scan + 1;
                }
            }
            ++scan;
        }
        *reinterpret_cast<int32_t*>(spanAlloc + 0x08) = firstNE;
    };

    consumeFreeSpans();
    if (allocated < numInstances && *reinterpret_cast<const int32_t*>(spanAlloc + 0xC8) != 0) {
        consolidateFn(spanAlloc);
        consumeFreeSpans();
    }
    const int32_t curSizeBeforeTail = *reinterpret_cast<const int32_t*>(spanAlloc + 0x00);
    int32_t tailRem = 0;
    if (allocated < numInstances) {
        int32_t curSz = curSizeBeforeTail;
        int32_t curMaxSz = *reinterpret_cast<const int32_t*>(spanAlloc + 0x04);
        tailRem = numInstances - allocated;
        for (int32_t k = 0; k < tailRem; ++k) {
            outIndices[allocated + k] = curSz + k;
        }
        curSz += tailRem;
        if (curSz - 1 > maxGroupIdx) maxGroupIdx = curSz - 1;
        if (curSz > curMaxSz) curMaxSz = curSz;
        *reinterpret_cast<int32_t*>(spanAlloc + 0x00) = curSz;
        *reinterpret_cast<int32_t*>(spanAlloc + 0x04) = curMaxSz;
        allocated = numInstances;
    }

    // ---- Step 3: One-shot PrimitiveGroups.Elements & AllocationFlags grow ----
    const bool bGrowOnly = spanAlloc[0xD0] != 0;
    const int32_t targetElemNum =
        bGrowOnly ? *reinterpret_cast<const int32_t*>(spanAlloc + 0x04) : *reinterpret_cast<const int32_t*>(spanAlloc + 0x00);
    if (targetElemNum > oldElemNum) {
        const int32_t growCount = targetElemNum - oldElemNum;
        *reinterpret_cast<int32_t*>(elemsArr + 0x08) = targetElemNum;
        if (static_cast<uint32_t>(growCount) > static_cast<uint32_t>(oldElemMax - oldElemNum)) {
            elemGrowFn(elemsArr, oldElemNum);
        }
        uint8_t* const gDataNew = *reinterpret_cast<uint8_t**>(elemsArr + 0x00);
        // When every newly grown slot [oldElemNum..targetElemNum) is overwritten by our tail allocation,
        // skip redundant default-construction (otherwise default-construct the gap slots identically to stock).
        if (tailRem != growCount || curSizeBeforeTail != oldElemNum) {
            DefaultConstructGroups(gDataNew, oldElemNum, targetElemNum);
        }
        const int32_t allocStart = bitAddUninitFn(allocBits, growCount);
        bitSetRangeFn(allocBits, allocStart, growCount, 0);
    }

    // ---- Step 4: One-shot ChangedGroupsBits + ChangedGroups grow & inline bit updates ----
    if (maxGroupIdx + 1 > dirtyBitsNum) {
        const int32_t targetBits = (maxGroupIdx + 0x40) & ~0x3F;
        const int32_t addBits = targetBits - dirtyBitsNum;
        if (addBits > 0) {
            const int32_t startBit = bitAddUninitFn(dirtyBits, addBits);
            bitSetRangeFn(dirtyBits, startBit, addBits, 0);
            dirtyBitsNum = *reinterpret_cast<const int32_t*>(dirtyBits + 0x18);
        }
    }

    uint32_t* allocWords = *reinterpret_cast<uint32_t**>(allocBits + 0x10);
    if (!allocWords) allocWords = reinterpret_cast<uint32_t*>(allocBits);
    uint32_t* dirtyWords = *reinterpret_cast<uint32_t**>(dirtyBits + 0x10);
    if (!dirtyWords) dirtyWords = reinterpret_cast<uint32_t*>(dirtyBits);

    // Count newly dirty indices and set AllocationFlags inline (all outIndices[0..N) are strictly distinct).
    int32_t needDirty = 0;
    for (int32_t i = 0; i < numInstances; ++i) {
        const uint32_t uIdx = static_cast<uint32_t>(outIndices[i]);
        const uint32_t wIdx = uIdx >> 5;
        const uint32_t mask = 1u << (uIdx & 31u);
        allocWords[wIdx] |= mask;
        if ((dirtyWords[wIdx] & mask) == 0u) ++needDirty;
    }

    if (needDirty > 0) {
        const int32_t finalDirtyNum = oldDirtyNum + needDirty;
        *reinterpret_cast<int32_t*>(dirtyList + 0x08) = finalDirtyNum;
        if (static_cast<uint32_t>(needDirty) > static_cast<uint32_t>(oldDirtyMax - oldDirtyNum)) {
            changedGrowFn(dirtyList, oldDirtyNum);
        }
        int32_t* const dirtyData = *reinterpret_cast<int32_t**>(dirtyList + 0x00);
        int32_t dirtyPos = oldDirtyNum;
        for (int32_t i = 0; i < numInstances; ++i) {
            const int32_t gIdx = outIndices[i];
            const uint32_t uIdx = static_cast<uint32_t>(gIdx);
            const uint32_t wIdx = uIdx >> 5;
            const uint32_t mask = 1u << (uIdx & 31u);
            if ((dirtyWords[wIdx] & mask) == 0u) {
                dirtyWords[wIdx] |= mask;
                dirtyData[dirtyPos++] = gIdx;
            }
        }
    }

    // ---- Step 5: Fused MatMul44d + BoxTransformBy + 76-byte FLumenPrimitiveGroup write ----
    uint8_t* const groupsData = *reinterpret_cast<uint8_t**>(elemsArr + 0x00);
    const float* const instData = reinterpret_cast<const float*>(instDataPlus8 - 8);
    const uint8_t bFarField = (proxy[0x78] >> 5) & 1u;
    const uint8_t bEmissive = (proxy[0x6F] >> 6) & 1u;
    const uint32_t lightMask = static_cast<uint32_t>(proxy[0x7B]);
    const uint64_t q40 = 0x000000003F800000ull |
                         (1ull << 32) |
                         (static_cast<uint64_t>(bFarField) << 40) |
                         (static_cast<uint64_t>(bEmissive) << 56);
    const bool useAvx = HasAvxSupport() && !g_forceSse2ForTest.load(std::memory_order_relaxed);

    const int maxW = MaxParallelWorkers();
    int parWorkers = 1;
    if (numInstances >= kAddParMinInstances && maxW > 1) {
        parWorkers = numInstances / kAddParChunkTarget;
        if (parWorkers < 2) parWorkers = 2;
        if (parWorkers > maxW) parWorkers = maxW;
    }

    if (parWorkers > 1) {
        struct AddParCtx {
            uint8_t* groupsData;
            const int32_t* outIndices;
            const float* instData;
            const double* ltw;
            const float* boundsData;
            int32_t numBounds;
            void* primInfo;
            int32_t oldElemNum;
            uint64_t q40;
            uint32_t lightMask;
            uint32_t callerMxcsr;
            bool useAvx;
            void** secBase;
            int32_t startIdx[kMaxAddParWorkers];
            int32_t endIdx[kMaxAddParWorkers];
            int32_t secCount[kMaxAddParWorkers];
        } pctx{};
        pctx.groupsData = groupsData;
        pctx.outIndices = outIndices;
        pctx.instData = instData;
        pctx.ltw = ltw;
        pctx.boundsData = boundsData;
        pctx.numBounds = numBounds;
        pctx.primInfo = primInfo;
        pctx.oldElemNum = oldElemNum;
        pctx.q40 = q40;
        pctx.lightMask = lightMask;
        pctx.callerMxcsr = callerMxcsr;
        pctx.useAvx = useAvx;
        pctx.secBase = secToFreeBuf.empty() ? nullptr : secToFreeBuf.data();
        for (int w = 0; w < parWorkers; ++w) {
            pctx.startIdx[w] = static_cast<int32_t>((static_cast<int64_t>(w) * numInstances) / parWorkers);
            pctx.endIdx[w] = static_cast<int32_t>((static_cast<int64_t>(w + 1) * numInstances) / parWorkers);
            pctx.secCount[w] = 0;
        }
        RunParallelWork(parWorkers, [](int w, void* rawCtx) noexcept {
            auto* const c = static_cast<AddParCtx*>(rawCtx);
            const uint32_t prevMxcsr = _mm_getcsr();
            if (prevMxcsr != c->callerMxcsr) _mm_setcsr(c->callerMxcsr);
            void** const outSlice = c->secBase ? (c->secBase + c->startIdx[w]) : nullptr;
            int32_t count = 0;
            if (c->useAvx) {
                FillGroupsAvx(c->groupsData, c->outIndices, c->instData, c->ltw, c->boundsData, c->numBounds,
                              c->primInfo, c->oldElemNum, c->q40, c->lightMask, c->startIdx[w], c->endIdx[w],
                              outSlice, count);
            } else {
                FillGroupsSse2(c->groupsData, c->outIndices, c->instData, c->ltw, c->boundsData, c->numBounds,
                               c->primInfo, c->oldElemNum, c->q40, c->lightMask, c->startIdx[w], c->endIdx[w],
                               outSlice, count);
            }
            c->secCount[w] = count;
            if (prevMxcsr != c->callerMxcsr) _mm_setcsr(prevMxcsr);
        }, &pctx);
        if (pctx.secBase) {
            for (int w = 0; w < parWorkers; ++w) {
                void** const slice = pctx.secBase + pctx.startIdx[w];
                const int32_t cnt = pctx.secCount[w];
                for (int32_t k = 0; k < cnt; ++k) freeFn(slice[k]);
            }
        }
        s_ismParallel.fetch_add(1, std::memory_order_relaxed);
    } else {
        void** const secOut = secToFreeBuf.empty() ? nullptr : secToFreeBuf.data();
        int32_t secCount = 0;
        if (useAvx) {
            FillGroupsAvx(groupsData, outIndices, instData, ltw, boundsData, numBounds,
                          primInfo, oldElemNum, q40, lightMask, 0, numInstances, secOut, secCount);
        } else {
            FillGroupsSse2(groupsData, outIndices, instData, ltw, boundsData, numBounds,
                           primInfo, oldElemNum, q40, lightMask, 0, numInstances, secOut, secCount);
        }
        for (int32_t k = 0; k < secCount; ++k) freeFn(secOut[k]);
    }

    s_ismCalls.fetch_add(1, std::memory_order_relaxed);
    s_ismInstances.fetch_add(static_cast<uint64_t>(numInstances), std::memory_order_relaxed);
    UpdateMax(s_ismMaxBatch, static_cast<uint64_t>(numInstances));
    return 1;
}

uint8_t FastAddUnmergedIsmHook(uint8_t* scene, uint8_t* primInfo, const uint8_t* proxy,
                               int32_t numInstances, const uint8_t* instDataPlus8)
{
    ElemGrowFn const liveElemGrow = g_elemGrowCallSite
                                        ? reinterpret_cast<ElemGrowFn>(RipTarget(g_elemGrowCallSite, 1, 5))
                                        : nullptr;
    return FastAddUnmergedIsmImpl(scene, primInfo, proxy, numInstances, instDataPlus8,
                                  g_primIdxGrowFn, liveElemGrow, g_bitArrayAddUninitFn, g_bitArraySetRangeFn,
                                  g_freeFn, g_changedGrowFn, g_consolidateFn);
}

// ============================================================================
// 3. FSpanAllocator::Allocate Fast Path (exe+0x1DF8960)
// ============================================================================

int32_t FastSpanAllocateImpl(uint8_t* alloc, int32_t num, ConsolidateFn consolidateFn, SpanAllocateFn fallbackFn)
{
    if (!alloc || num < 0 || *reinterpret_cast<const int32_t*>(alloc + 0x08) < 0) {
        s_spanAllocFallback.fetch_add(1, std::memory_order_relaxed);
        return fallbackFn(alloc, num);
    }

    const auto search = [&](FSpan*& outData) -> int32_t {
        FSpan* const sec = *reinterpret_cast<FSpan**>(alloc + 0x60);
        FSpan* const data = sec ? sec : reinterpret_cast<FSpan*>(alloc + 0x10);
        outData = data;
        const int32_t freeNum = *reinterpret_cast<const int32_t*>(alloc + 0x68);
        int32_t idx = *reinterpret_cast<const int32_t*>(alloc + 0x08);
        for (; idx < freeNum; ++idx) {
            if (data[idx].length >= num) return idx;
        }
        return -1;
    };

    FSpan* freeData = nullptr;
    int32_t found = search(freeData);
    if (found == -1 && *reinterpret_cast<const int32_t*>(alloc + 0xC8) != 0) {
        s_spanAllocConsol.fetch_add(1, std::memory_order_relaxed);
        consolidateFn(alloc);
        found = search(freeData);
    }
    if (found != -1) {
        const FSpan sp = freeData[found];
        const int32_t newStart = sp.start + num;
        const int32_t newLen = sp.length - num;
        const uint64_t packed = static_cast<uint64_t>(static_cast<uint32_t>(newStart)) |
                                (static_cast<uint64_t>(static_cast<uint32_t>(newLen)) << 32);
        *reinterpret_cast<uint64_t*>(&freeData[found]) = packed;
        if (newLen == 0 && *reinterpret_cast<const int32_t*>(alloc + 0x08) == found) {
            *reinterpret_cast<int32_t*>(alloc + 0x08) = found + 1;
        }
        s_spanAllocFast.fetch_add(1, std::memory_order_relaxed);
        return sp.start;
    }

    const int32_t cur = *reinterpret_cast<const int32_t*>(alloc + 0x00);
    const int32_t next = cur + num;
    *reinterpret_cast<int32_t*>(alloc + 0x00) = next;
    const int32_t curMax = *reinterpret_cast<const int32_t*>(alloc + 0x04);
    if (next > curMax) *reinterpret_cast<int32_t*>(alloc + 0x04) = next;
    s_spanAllocTail.fetch_add(1, std::memory_order_relaxed);
    return cur;
}

int32_t FastSpanAllocateHook(uint8_t* alloc, int32_t num)
{
    return FastSpanAllocateImpl(alloc, num, g_consolidateFn, g_origSpanAllocate);
}

// ============================================================================
// Machine-code builders (genuine x64 call adapter with UNWIND_INFO)
// ============================================================================

void WriteJmpAbs(uint8_t* m, const void* target)
{
    const uint8_t jmp[6] = {0xFF, 0x25, 0, 0, 0, 0};
    memcpy(m, jmp, 6);
    memcpy(m + 6, &target, 8);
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

// AddIsmAdapter: called from exe+0x1F9782C (replaces 17 bytes:
//   movsxd rdi,[rsp+40h]; mov rbx,[rsp+78h]; add rbx,118h).
// At entry: rsp = orig_rsp - 8. After sub rsp, 38h: rsp = orig_rsp - 40h -> [orig_rsp+X] == [rsp+X+40h].
//   sub rsp, 38h                      ; 4 bytes (PrologSize=4, UWOP_ALLOC_SMALL 0x38)
//   mov rcx, [rsp+88h]                ; scene ([orig_rsp+48h])
//   mov rdx, [rsp+0B8h]               ; primInfo ([orig_rsp+78h])
//   mov r8, r14                       ; proxy
//   mov r9d, [rsp+80h]                ; numInstances ([orig_rsp+40h])
//   mov rax, [rbp-80h]                ; instDataPlus8
//   mov [rsp+20h], rax                ; 5th arg
//   mov rax, target; call rax         ; -> al = 1 (handled) or 0 (fallback)
//   test al, al
//   jne done
//   movsxd rdi, dword ptr [rsp+80h]   ; displaced insn 1
//   mov rbx, qword ptr [rsp+0B8h]     ; displaced insn 2
//   add rbx, 118h                     ; displaced insn 3
//   xor eax, eax                      ; al = 0 -> resume at 0x1F9783D
// done:
//   add rsp, 38h
//   ret
size_t BuildAddIsmAdapter(uint8_t* base, const void* target)
{
    uint8_t* m = base;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    const auto Ptr = [&m](const void* p) { memcpy(m, &p, 8); m += 8; };

    Put({0x48, 0x83, 0xEC, 0x38});                                // sub rsp, 38h
    Put({0x48, 0x8B, 0x8C, 0x24, 0x88, 0x00, 0x00, 0x00});        // mov rcx, [rsp+88h]
    Put({0x48, 0x8B, 0x94, 0x24, 0xB8, 0x00, 0x00, 0x00});        // mov rdx, [rsp+0B8h]
    Put({0x4D, 0x8B, 0xC6});                                      // mov r8, r14
    Put({0x44, 0x8B, 0x8C, 0x24, 0x80, 0x00, 0x00, 0x00});        // mov r9d, [rsp+80h]
    Put({0x48, 0x8B, 0x45, 0x80});                                // mov rax, [rbp-80h]
    Put({0x48, 0x89, 0x44, 0x24, 0x20});                          // mov [rsp+20h], rax
    Put({0x48, 0xB8}); Ptr(target);                               // mov rax, target
    Put({0xFF, 0xD0});                                            // call rax
    Put({0x84, 0xC0});                                            // test al, al
    uint8_t* const jneOp = m;
    Put({0x75, 0x00});                                            // jne done
    Put({0x48, 0x63, 0xBC, 0x24, 0x80, 0x00, 0x00, 0x00});        // movsxd rdi, dword ptr [rsp+80h]
    Put({0x48, 0x8B, 0x9C, 0x24, 0xB8, 0x00, 0x00, 0x00});        // mov rbx, qword ptr [rsp+0B8h]
    Put({0x48, 0x81, 0xC3, 0x18, 0x01, 0x00, 0x00});              // add rbx, 118h
    Put({0x31, 0xC0});                                            // xor eax, eax
    uint8_t* const doneLbl = m;
    Put({0x48, 0x83, 0xC4, 0x38});                                // add rsp, 38h
    Put({0xC3});                                                  // ret

    jneOp[1] = static_cast<uint8_t>(doneLbl - (jneOp + 2));
    return static_cast<size_t>(m - base);
}

struct DiscoveredSites {
    uint8_t* addIsmEntry = nullptr;
    uint8_t* addIsmExit = nullptr;
    uint8_t* primIdxGrow = nullptr;
    uint8_t* elemGrowCall = nullptr;
    uint8_t* spanAllocEntry = nullptr;
    uint8_t* consolidateFn = nullptr;
    uint8_t* bitAddUninit = nullptr;
    uint8_t* bitSetRange = nullptr;
    uint8_t* freeFn = nullptr;
    uint8_t* changedGrow = nullptr;
};

bool DiscoverAll(const GameModule& game, DiscoveredSites* out, const char** why)
{
    *out = {};
    const auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };

    const auto h = FindAll(game.text, ParsePattern(kAddIsmEntryPat));
    if (h.size() != 1) return fail("AddIsm entry site not found once");
    uint8_t* const entry = h[0];
    if (!game.text.Contains(entry + kLoopExitJmpOff + 6)) return fail("AddIsm body out of text");
    out->addIsmEntry = entry;

    out->primIdxGrow = RipTarget(entry + kAddIsmPrimIdxGrowCallOff, 1, 5);
    if (!game.text.Contains(out->primIdxGrow)) return fail("PrimIdxGrow out of text");

    if (!MatchesAt(entry + kSpanAllocCheckOff, ParsePattern(kSpanAllocCallCheck)))
        return fail("SpanAllocator::Allocate call mismatch");
    out->spanAllocEntry = RipTarget(entry + kSpanAllocCallOff, 1, 5);
    if (!game.text.Contains(out->spanAllocEntry) || !game.text.Contains(out->spanAllocEntry + 0x40))
        return fail("SpanAllocator::Allocate target out of text");

    if (!MatchesAt(out->spanAllocEntry, ParsePattern(kSpanAllocEntryPat)) ||
        !MatchesAt(out->spanAllocEntry + kSpanAllocSearchCheckOff, ParsePattern(kSpanAllocSearchCheck)) ||
        !MatchesAt(out->spanAllocEntry + kSpanAllocConsolCheckOff, ParsePattern(kSpanAllocConsolCheck)))
        return fail("SpanAllocator::Allocate prologue/calls mismatch");
    out->consolidateFn = RipTarget(out->spanAllocEntry + kSpanAllocConsolCallOff, 1, 5);
    if (!game.text.Contains(out->consolidateFn)) return fail("Consolidate target out of text");

    // Note: elemGrowCall (exe+0x1F97902) may already be redirected to near-game LumenGrow by StreamChurn!
    if (!MatchesAt(entry + kElemGrowCheckOff, ParsePattern(kElemGrowCallCheck)))
        return fail("Elements ResizeGrow call mismatch");
    out->elemGrowCall = entry + kElemGrowCallOff;

    if (!MatchesAt(entry + kBitAddUninitCheckOff, ParsePattern(kBitAddUninitCheck)))
        return fail("BitArray AddUninitialized call mismatch");
    out->bitAddUninit = RipTarget(entry + kBitAddUninitCallOff, 1, 5);
    if (!game.text.Contains(out->bitAddUninit)) return fail("BitArray AddUninitialized target out of text");

    if (!MatchesAt(entry + kBitSetRangeCheckOff, ParsePattern(kBitSetRangeCheck)))
        return fail("BitArray SetRange call mismatch");
    out->bitSetRange = RipTarget(entry + kBitSetRangeCallOff, 1, 5);
    if (!game.text.Contains(out->bitSetRange)) return fail("BitArray SetRange target out of text");

    if (!MatchesAt(entry + kFreeCheckOff, ParsePattern(kFreeCallCheck)))
        return fail("FMemory::Free call mismatch");
    out->freeFn = RipTarget(entry + kFreeCallOff, 1, 5);
    if (!game.text.Contains(out->freeFn)) return fail("FMemory::Free target out of text");

    if (!MatchesAt(entry + kChangedGrowCheckOff, ParsePattern(kChangedGrowCheck)))
        return fail("ChangedGroups ResizeGrow call mismatch");
    out->changedGrow = RipTarget(entry + kChangedGrowCallOff, 1, 5);
    if (!game.text.Contains(out->changedGrow)) return fail("ChangedGroups ResizeGrow target out of text");

    if (!MatchesAt(entry + kLoopTailCheckOff, ParsePattern(kLoopTailCheck)))
        return fail("AddIsm tail jmp mismatch");
    out->addIsmExit = RipTarget(entry + kLoopExitJmpOff, 1, 5);
    if (!game.text.Contains(out->addIsmExit) || out->addIsmExit <= entry + kLoopExitJmpOff)
        return fail("AddIsm exit target out of text");

    return true;
}

}  // namespace

static rollback::RollbackOutcome PatchLumenAddSites(uint8_t* addIsmEntry, const uint8_t addIsmPatch[kAddIsmPatchLen],
                                                    uint8_t* spanAllocEntry, const uint8_t spanPatch[5],
                                                    uint8_t* mem, PRUNTIME_FUNCTION table,
                                                    bool liveExposed, const rollback::RollbackOps& ops,
                                                    bool* unwindAddFailed)
{
    if (unwindAddFailed) *unwindAddFailed = false;
    rollback::RollbackOutcome out{};
    if (!rollback::RegisterUnwindOrFree(mem, table, 2, "lumenadd", ops)) {
        if (unwindAddFailed) *unwindAddFailed = true;
        out.codeFreed = (mem != nullptr);
        out.canClearOriginals = true;
        return out;
    }
    const rollback::PatchSite sites[2] = {
        rollback::PatchSite::MakeCode(addIsmEntry, addIsmPatch, kAddIsmPatchLen),
        rollback::PatchSite::MakeCode(spanAllocEntry, spanPatch, 5),
    };
    return rollback::ApplyPatchTransaction(sites, mem, {table, true}, liveExposed, "lumenadd", ops);
}

bool InstallLumenAddFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[lumenadd] start-up only (loaded late here): not installed");
        return false;
    }

    const GameModule& game = Game();
    DiscoveredSites s{};
    const char* why = "";
    if (!DiscoverAll(game, &s, &why)) {
        Log("[lumenadd] discovery failed (%s): not installed", why);
        return false;
    }

    constexpr size_t kOffAddAdapter = 0x00;       // ~85 bytes
    constexpr size_t kOffSpanHookStub = 0x80;     // 14 bytes (jmp abs -> FastSpanAllocateHook)
    constexpr size_t kOffSpanOrigTramp = 0x90;    // 14 displaced + 14 jmp abs = 28 bytes (ends 0xAC)
    constexpr size_t kOffUnwindAdd = 0xB0;        // 8 bytes
    constexpr size_t kOffUnwindSpan = 0xB8;       // 12 bytes (ends 0xC4)
    constexpr size_t kOffFuncTable = 0xD0;        // 2 * 12 = 24 bytes (ends 0xE8)
    constexpr size_t kBlockSize = 0x100;

    uint8_t* const mem = AllocNearGame(kBlockSize);
    if (!mem) {
        Log("[lumenadd] no executable memory near game code: not installed");
        return false;
    }
    memset(mem, 0xCC, kBlockSize);

    const size_t adapterLen = BuildAddIsmAdapter(mem + kOffAddAdapter, reinterpret_cast<const void*>(&FastAddUnmergedIsmHook));
    if (kOffAddAdapter + adapterLen > kOffSpanHookStub) {
        Log("[lumenadd] adapter size overflow: not installed");
        FreeOwnCode(mem);
        return false;
    }

    WriteJmpAbs(mem + kOffSpanHookStub, reinterpret_cast<const void*>(&FastSpanAllocateHook));
    memcpy(mem + kOffSpanOrigTramp, s.spanAllocEntry, kSpanAllocEntryPrologLen);
    WriteJmpAbs(mem + kOffSpanOrigTramp + kSpanAllocEntryPrologLen, s.spanAllocEntry + kSpanAllocEntryPrologLen);

    WriteAllocSmallUnwind(mem + kOffUnwindAdd, 0x38);
    // Displaced prologue of 0x1DF8960: +0 mov [rsp+10h],rbx; +5 push rdi; +6 sub rsp,20h (prolog size 10).
    // After prolog ends: RSP moved -0x28 -> [rsp_entry+0x10] == [rsp_end+0x38] (slot 7).
    const uint8_t spanUnwind[12] = {
        0x01, 0x0A, 0x04, 0x00,
        0x0A, 0x32,              // UWOP_ALLOC_SMALL (0x20)
        0x06, 0x70,              // UWOP_PUSH_NONVOL (RDI = 7)
        0x05, 0x34, 0x07, 0x00,  // UWOP_SAVE_NONVOL (RBX = 3, offset 0x38 / 8 = 7)
    };
    memcpy(mem + kOffUnwindSpan, spanUnwind, sizeof spanUnwind);

    auto* const table = reinterpret_cast<RUNTIME_FUNCTION*>(mem + kOffFuncTable);
    table[0].BeginAddress = static_cast<DWORD>(kOffAddAdapter);
    table[0].EndAddress = static_cast<DWORD>(kOffAddAdapter + adapterLen);
    table[0].UnwindData = static_cast<DWORD>(kOffUnwindAdd);
    table[1].BeginAddress = static_cast<DWORD>(kOffSpanOrigTramp);
    table[1].EndAddress = static_cast<DWORD>(kOffSpanOrigTramp + kSpanAllocEntryPrologLen + 14);
    table[1].UnwindData = static_cast<DWORD>(kOffUnwindSpan);

    const auto fits = [](const uint8_t* from, const uint8_t* to) {
        const int64_t d = to - from;
        return d == static_cast<int32_t>(d);
    };
    if (!fits(s.addIsmEntry + 5, mem + kOffAddAdapter) ||
        !fits(s.addIsmEntry + 13, s.addIsmExit) ||
        !fits(s.spanAllocEntry + 5, mem + kOffSpanHookStub)) {
        Log("[lumenadd] stub out of rel32 range: not installed");
        FreeOwnCode(mem);
        return false;
    }

    if (!rollback::SealExecMemoryOrFree(mem, kBlockSize, "lumenadd")) {
        Log("[lumenadd] SealExecMemory failed: not installed");
        return false;
    }

    g_elemGrowCallSite = s.elemGrowCall;
    g_primIdxGrowFn = reinterpret_cast<PrimIdxGrowFn>(s.primIdxGrow);
    g_bitArrayAddUninitFn = reinterpret_cast<BitArrayAddUninitFn>(s.bitAddUninit);
    g_bitArraySetRangeFn = reinterpret_cast<BitArraySetRangeFn>(s.bitSetRange);
    g_freeFn = reinterpret_cast<FreeFn>(s.freeFn);
    g_changedGrowFn = reinterpret_cast<ChangedGrowFn>(s.changedGrow);
    g_consolidateFn = reinterpret_cast<ConsolidateFn>(s.consolidateFn);
    g_origSpanAllocate = reinterpret_cast<SpanAllocateFn>(mem + kOffSpanOrigTramp);

    // Patch 1: Unmerged ISM Add-Pass entry (17 bytes: call AddIsmAdapter; test al,al; jne exit; 4-byte nop).
    uint8_t addPatch[kAddIsmPatchLen] = {};
    {
        const int32_t relCall = static_cast<int32_t>((mem + kOffAddAdapter) - (s.addIsmEntry + 5));
        const int32_t relJne = static_cast<int32_t>(s.addIsmExit - (s.addIsmEntry + 13));
        addPatch[0] = 0xE8;
        memcpy(addPatch + 1, &relCall, 4);
        addPatch[5] = 0x84;
        addPatch[6] = 0xC0;
        addPatch[7] = 0x0F;
        addPatch[8] = 0x85;
        memcpy(addPatch + 9, &relJne, 4);
        addPatch[13] = 0x0F;
        addPatch[14] = 0x1F;
        addPatch[15] = 0x40;
        addPatch[16] = 0x00;
    }

    // Patch 2: FSpanAllocator::Allocate entry (5-byte E9 jump -> FastSpanAllocateHook).
    uint8_t spanPatch[5] = {0xE9, 0, 0, 0, 0};
    {
        const int32_t rel = static_cast<int32_t>((mem + kOffSpanHookStub) - (s.spanAllocEntry + 5));
        memcpy(spanPatch + 1, &rel, 4);
    }

    bool unwindAddFailed = false;
    const rollback::RollbackOutcome outcome = PatchLumenAddSites(
        s.addIsmEntry, addPatch, s.spanAllocEntry, spanPatch, mem, table,
        /*liveExposed=*/!beforeGameCode, rollback::RollbackOps{}, &unwindAddFailed);
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_elemGrowCallSite = nullptr;
            g_primIdxGrowFn = nullptr;
            g_bitArrayAddUninitFn = nullptr;
            g_bitArraySetRangeFn = nullptr;
            g_freeFn = nullptr;
            g_changedGrowFn = nullptr;
            g_consolidateFn = nullptr;
            g_origSpanAllocate = nullptr;
        }
        if (!unwindAddFailed) {
            Log("[lumenadd] failed to patch %s (allRestored=%d)",
                outcome.failedSite == 0 ? "AddIsm entry" : "FSpanAllocator::Allocate",
                outcome.allRestored ? 1 : 0);
        }
        return false;
    }

    g_installed = true;
    const auto rva = [&](const uint8_t* p) -> unsigned { return p ? static_cast<unsigned>(p - game.base) : 0u; };
    Log("[lumenadd] LumenAddFast installed (%s, maxPar=%d): addIsm exe+0x%X (exit 0x%X, elemGrow 0x%X), "
        "spanAlloc exe+0x%X (consolidate 0x%X)",
        HasAvxSupport() ? "AVX" : "SSE2", MaxParallelWorkers(),
        rva(s.addIsmEntry), rva(s.addIsmExit), rva(s.elemGrowCall),
        rva(s.spanAllocEntry), rva(s.consolidateFn));
    return true;
}

void LogLumenAddFastStats()
{
    if (!g_installed) return;
    const uint64_t calls = s_ismCalls.exchange(0);
    const uint64_t insts = s_ismInstances.exchange(0);
    const uint64_t par = s_ismParallel.exchange(0);
    const uint64_t fb = s_ismFallback.exchange(0);
    const uint64_t maxB = s_ismMaxBatch.exchange(0);
    const uint64_t saFast = s_spanAllocFast.exchange(0);
    const uint64_t saConsol = s_spanAllocConsol.exchange(0);
    const uint64_t saTail = s_spanAllocTail.exchange(0);
    const uint64_t saFb = s_spanAllocFallback.exchange(0);
    if (!calls && !fb && !saFast && !saTail) return;
    Log("[lumenadd] stats: ism(calls %llu insts %llu par %llu fb %llu maxBatch %llu) "
        "spanAlloc(free %llu consol %llu tail %llu fb %llu)",
        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(insts),
        static_cast<unsigned long long>(par), static_cast<unsigned long long>(fb),
        static_cast<unsigned long long>(maxB),
        static_cast<unsigned long long>(saFast), static_cast<unsigned long long>(saConsol),
        static_cast<unsigned long long>(saTail), static_cast<unsigned long long>(saFb));
}

// ============================================================================
// Self-test entry points
// ============================================================================

bool LumenAddFastTestDiscover(const GameModule& game, uint32_t rvas[10], const char** why)
{
    DiscoveredSites s{};
    if (!DiscoverAll(game, &s, why)) return false;
    rvas[0] = static_cast<uint32_t>(s.addIsmEntry - game.base);
    rvas[1] = static_cast<uint32_t>(s.addIsmExit - game.base);
    rvas[2] = static_cast<uint32_t>(s.primIdxGrow - game.base);
    rvas[3] = static_cast<uint32_t>(s.elemGrowCall - game.base);
    rvas[4] = static_cast<uint32_t>(s.spanAllocEntry - game.base);
    rvas[5] = static_cast<uint32_t>(s.consolidateFn - game.base);
    rvas[6] = static_cast<uint32_t>(s.bitAddUninit - game.base);
    rvas[7] = static_cast<uint32_t>(s.bitSetRange - game.base);
    rvas[8] = static_cast<uint32_t>(s.freeFn - game.base);
    rvas[9] = static_cast<uint32_t>(s.changedGrow - game.base);
    return true;
}

uint8_t LumenAddFastTestIsm(void* scene, void* primInfo, const void* proxy, int32_t numInstances,
                            const void* instDataPlus8, void* primIdxGrowFn, void* elemGrowFn,
                            void* bitAddUninitFn, void* bitSetRangeFn, void* freeFn,
                            void* changedGrowFn, void* consolidateFn, bool forceSse2)
{
    g_forceSse2ForTest.store(forceSse2, std::memory_order_relaxed);
    const uint8_t res = FastAddUnmergedIsmImpl(
        static_cast<uint8_t*>(scene), static_cast<uint8_t*>(primInfo), static_cast<const uint8_t*>(proxy),
        numInstances, static_cast<const uint8_t*>(instDataPlus8),
        reinterpret_cast<PrimIdxGrowFn>(primIdxGrowFn), reinterpret_cast<ElemGrowFn>(elemGrowFn),
        reinterpret_cast<BitArrayAddUninitFn>(bitAddUninitFn), reinterpret_cast<BitArraySetRangeFn>(bitSetRangeFn),
        reinterpret_cast<FreeFn>(freeFn), reinterpret_cast<ChangedGrowFn>(changedGrowFn),
        reinterpret_cast<ConsolidateFn>(consolidateFn));
    g_forceSse2ForTest.store(false, std::memory_order_relaxed);
    return res;
}

int32_t LumenAddFastTestSpanAlloc(void* spanAlloc, int32_t num, void* consolidateFn, void* fallbackFn)
{
    return FastSpanAllocateImpl(static_cast<uint8_t*>(spanAlloc), num,
                                reinterpret_cast<ConsolidateFn>(consolidateFn),
                                reinterpret_cast<SpanAllocateFn>(fallbackFn));
}

int LumenAddFastTestAdapter()
{
    int fail = 0;
    uint8_t* const mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!mem) return 1;
    memset(mem, 0xCC, 4096);

    struct SeenArgs {
        void* scene;
        void* primInfo;
        const void* proxy;
        int32_t numInstances;
        const void* instDataPlus8;
    };
    static SeenArgs s_seen{};
    static uint8_t s_retVal = 0;
    auto fakeTarget = +[](uint8_t* sc, uint8_t* pi, const uint8_t* pr, int32_t n, const uint8_t* inst) -> uint8_t {
        s_seen = SeenArgs{sc, pi, pr, n, inst};
        return s_retVal;
    };

    const size_t adLen = BuildAddIsmAdapter(mem + 0x00, reinterpret_cast<const void*>(fakeTarget));
    if (adLen > 0x80) fail |= 2;

    WriteAllocSmallUnwind(mem + 0xA0, 0x38);
    auto* const table = reinterpret_cast<RUNTIME_FUNCTION*>(mem + 0xB0);
    table[0] = RUNTIME_FUNCTION{0x00u, static_cast<DWORD>(adLen), 0xA0u};
    if (!RtlAddFunctionTable(table, 1, reinterpret_cast<DWORD64>(mem))) fail |= 4;

    DWORD64 imgBase = 0;
    if (!RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(mem + 0x04), &imgBase, nullptr)) fail |= 8;

    // Driver: void CallAd(void* scene [rcx], void* primInfo [rdx], void* proxy [r8], int32_t n [r9d],
    //                     void* instDataPlus8 [rsp+28h], AdOut* out [rsp+30h])
    struct AdOut {
        uint64_t al;
        int64_t rdiOut;
        void* rbxOut;
    };
    uint8_t* m = mem + 0x100;
    uint8_t* const callAd = m;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    Put({0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57});  // 8 pushes (64B) + ret (8B) = 72B
    Put({0x48, 0x81, 0xEC, 0x88, 0x01, 0x00, 0x00});  // sub rsp, 188h (total 464, 16-aligned!)
    // Incoming args before 8 pushes (0x40) + sub 0x188 = 0x1C8: 5th at [rsp+1C8h+28h]=[rsp+1F0h], 6th at [rsp+1F8h]
    Put({0x48, 0x8D, 0xAC, 0x24, 0x40, 0x01, 0x00, 0x00});  // lea rbp, [rsp+140h] -> [rbp-80h] == [rsp+0C0h]
    Put({0x48, 0x89, 0x4C, 0x24, 0x48});                    // [rsp+48h] = scene
    Put({0x48, 0x89, 0x54, 0x24, 0x78});                    // [rsp+78h] = primInfo
    Put({0x4D, 0x8B, 0xF0});                                // r14 = proxy
    Put({0x44, 0x89, 0x4C, 0x24, 0x40});                    // [rsp+40h] = numInstances
    Put({0x48, 0x8B, 0x84, 0x24, 0xF0, 0x01, 0x00, 0x00});  // rax = instDataPlus8
    Put({0x48, 0x89, 0x45, 0x80});                          // [rbp-80h] = instDataPlus8
    Put({0x4C, 0x8B, 0xBC, 0x24, 0xF8, 0x01, 0x00, 0x00});  // r15 = out
    Put({0x48, 0xC7, 0xC7, 0x99, 0x00, 0x00, 0x00});        // poison rdi = 0x99
    Put({0x48, 0xC7, 0xC3, 0x77, 0x00, 0x00, 0x00});        // poison rbx = 0x77
    {
        const int32_t rel = static_cast<int32_t>((mem + 0x00) - (m + 5));
        Put({0xE8});
        memcpy(m, &rel, 4);
        m += 4;
    }
    Put({0x0F, 0xB6, 0xC0});                                // movzx eax, al
    Put({0x49, 0x89, 0x07});                                // [r15+00h] = al
    Put({0x49, 0x89, 0x7F, 0x08});                          // [r15+08h] = rdi
    Put({0x49, 0x89, 0x5F, 0x10});                          // [r15+10h] = rbx
    Put({0x48, 0x81, 0xC4, 0x88, 0x01, 0x00, 0x00});
    Put({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3});
    FlushInstructionCache(GetCurrentProcess(), mem, 4096);

    using CallAdFn = void (*)(void*, void*, void*, int32_t, void*, AdOut*);
    void* const fakeScene = reinterpret_cast<void*>(0x1111222233334444ull);
    void* const fakePrim = reinterpret_cast<void*>(0x5555666677778000ull);
    void* const fakeProxy = reinterpret_cast<void*>(0x2222333344445555ull);
    void* const fakeInst = reinterpret_cast<void*>(0x3333444455556666ull);

    // Handled path (returns 1)
    s_retVal = 1;
    s_seen = {};
    AdOut out1{};
    reinterpret_cast<CallAdFn>(callAd)(fakeScene, fakePrim, fakeProxy, 4321, fakeInst, &out1);
    if (out1.al != 1 || s_seen.scene != fakeScene || s_seen.primInfo != fakePrim || s_seen.proxy != fakeProxy ||
        s_seen.numInstances != 4321 || s_seen.instDataPlus8 != fakeInst) {
        fail |= 16;
    }

    // Fallback path (returns 0 -> rdi = 4321, rbx = fakePrim + 0x118)
    s_retVal = 0;
    s_seen = {};
    AdOut out0{};
    reinterpret_cast<CallAdFn>(callAd)(fakeScene, fakePrim, fakeProxy, 4321, fakeInst, &out0);
    if (out0.al != 0 || out0.rdiOut != 4321 ||
        out0.rbxOut != reinterpret_cast<uint8_t*>(fakePrim) + 0x118) {
        fail |= 32;
    }

    if (RtlDeleteFunctionTable(table) != FALSE) {
        VirtualFree(mem, 0, MEM_RELEASE);
    }
    return fail;
}

rollback::RollbackOutcome LumenAddFastTestRollback(uint8_t* addIsmEntry, const uint8_t addIsmPatch[17],
                                                   uint8_t* spanAllocEntry, const uint8_t spanPatch[5],
                                                   uint8_t* mem, PRUNTIME_FUNCTION table,
                                                   bool liveExposed, const rollback::RollbackOps& ops,
                                                   bool* unwindAddFailed, bool* originalsKept)
{
    const SpanAllocateFn prevSpan = g_origSpanAllocate;
    const ConsolidateFn prevConsol = g_consolidateFn;
    g_origSpanAllocate = reinterpret_cast<SpanAllocateFn>(uintptr_t{0x1110});
    g_consolidateFn = reinterpret_cast<ConsolidateFn>(uintptr_t{0x2220});
    const rollback::RollbackOutcome out = PatchLumenAddSites(
        addIsmEntry, addIsmPatch, spanAllocEntry, spanPatch, mem, table, liveExposed, ops, unwindAddFailed);
    if (!out.applied && out.canClearOriginals) {
        g_origSpanAllocate = nullptr;
        g_consolidateFn = nullptr;
    }
    if (originalsKept) *originalsKept = (g_origSpanAllocate != nullptr && g_consolidateFn != nullptr);
    g_origSpanAllocate = prevSpan;
    g_consolidateFn = prevConsol;
    return out;
}

}  // namespace opf
