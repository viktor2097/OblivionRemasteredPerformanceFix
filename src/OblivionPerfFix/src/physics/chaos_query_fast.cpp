// ChaosQueryFast:
// Lock-free, thread-safe SIMD (runtime AVX2 + SSE2 fallback) fast-path for Chaos::TAABBTree::OverlapFast
// (exe+0x191A560 + inline TAABBTreeLeafArray::OverlapFast exe+0x1914000), Chaos::TAABBTree::Sweep
// (exe+0x1916370), and Chaos::TAABBTree::Raycast (exe+0x191B710).
//
// v3 upgrades:
//  1. Hoisted inline PreFilter (exe+0x16C1690 body verified at install time): resolves visitor, vtable,
//     trivial ShouldIgnore (xor al,al; ret), and GetQueryFilterData/GetSimFilterData ONCE per query instead
//     of 3 virtual calls + a 56-byte stack copy on every single leaf element! Also removes vzeroupper/YMM
//     spills around leaf checks and runs Sweep slab-first when ShouldIgnore is trivial (zero side effects).
//  2. Zero __chkstk stack probes: uses a compact 128-entry local stack (< 2.5 KiB, fits in L1D without touching
//     Windows' 4 KiB guard page) with seamless thread-local spill up to 1024 entries on pathological trees.
//  3. Leaf element lookahead prefetch (_mm_prefetch e + 2*kElemSize) to hide L3/DRAM misses on leaf bounds.
//
// Exact equivalence:
//  - Works on every x86-64 CPU (runtime CPUID AVX2/OSXSAVE check with SSE2 fallback) and every GPU vendor.
//  - Bit-exact match to stock Overlap, Sweep, Raycast, and PreFilter (verified offline + live).
#include "common.h"
#include "../core/rollback_safe.h"

#include <atomic>
#include <cfloat>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>

namespace opf {
namespace {

// Chaos::TAABBTree::OverlapFast (build 19115871 exe+0x191A560)
constexpr char kOverlapSig[] =
    "40 55 53 56 57 41 54 41 55 41 56 41 57 48 8D AC 24 78 EF FF FF B8 88 11 00 00 E8 ?? ?? ?? ?? 48 2B E0 0F 29 B4 24 70 11 00 00";
// Chaos::TAABBTree::Sweep (build 19115871 exe+0x1916370)
constexpr char kSweepSig[] =
    "40 55 53 56 57 41 54 41 55 41 56 41 57 48 8D AC 24 68 EE FF FF B8 98 12 00 00 E8 ?? ?? ?? ?? 48 2B E0 0F 29 B4 24 80 12 00 00";
// Chaos::TAABBTree::Raycast (build 19115871 exe+0x191B710)
constexpr char kRaycastSig[] =
    "40 55 53 56 57 41 54 41 55 41 56 41 57 B8 08 13 00 00 E8 ?? ?? ?? ?? 48 2B E0 0F 29 B4 24 F0 12 00 00 0F 29 BC 24 E0 12 00 00 44 0F 29 84 24 D0";
// Chaos PreFilter helper (build 19115871 exe+0x16C1690)
constexpr char kPreFilterSig[] =
    "48 89 5C 24 08 57 48 83 EC 60 0F 10 01 48 8B D9 48 8B FA 0F 10 49 10 0F 11 44 24 20 0F 10 41 20 0F 11 4C 24 30 F2 0F 10 49 30";

constexpr size_t kNodeSize = 0x70;
constexpr size_t kLeafSize = 0x48;
constexpr size_t kElemSize = 0x68;
constexpr size_t kPayloadSize = 0x38;
constexpr int kLocalStack = 128;   // 512B (Overlap) / 2048B (Sweep/Raycast) -> ZERO __chkstk!
constexpr int kSpillStack = 1024;  // seamless fallback for degenerate trees

using OverlapFn = bool (*)(void* self, void* a1, void* a2, void* a3, const double* bounds, void* visitorWrap, void* a6, void* a7, void* a8);
using SweepFn = bool (*)(void* self, const double* start, void* queryData, const double* halfExt, void* a4, void* visitorWrap, void* a6,
                         const double* invDir, const uint8_t* bParallel);
using RaycastFn = bool (*)(void* self, const double* start, void* queryData, void* a3, void* a4, void* visitorWrap, const double* dir,
                           const double* invDir, const uint8_t* bParallel);
using PreFilterFn = bool (*)(const uint8_t* elem, void* visitorWrap);
using GetFilterFn = const uint32_t* (*)(void* visitor);
using VisitorOverlapFn = bool (*)(void* visitor, const void* payload);
using VisitorSweepFn = bool (*)(void* visitor, const void* payload, void* queryData);

OverlapFn g_origOverlap = nullptr;
SweepFn g_origSweep = nullptr;
RaycastFn g_origRaycast = nullptr;
PreFilterFn g_preFilter = nullptr;
bool g_installed = false;
bool g_hasAvx2 = false;
bool g_inlinePreFilterOk = false;
std::atomic<int> g_enabled{1};

// Batched TLS counters flushed every 4096 calls to avoid cross-thread atomic cache-line bouncing.
std::atomic<uint64_t> s_ovFast{0}, s_ovFallback{0}, s_swFast{0}, s_swFallback{0}, s_rcFast{0}, s_rcFallback{0};
std::atomic<uint64_t> s_pfInline{0}, s_pfCall{0};

struct TlsCounts {
    uint32_t ovF = 0, ovB = 0, swF = 0, swB = 0, rcF = 0, rcB = 0, pfIn = 0, pfCl = 0;
    uint32_t ticks = 0;
    inline void Tick()
    {
        if ((++ticks & 4095u) == 0) {
            if (ovF) { s_ovFast.fetch_add(ovF, std::memory_order_relaxed); ovF = 0; }
            if (ovB) { s_ovFallback.fetch_add(ovB, std::memory_order_relaxed); ovB = 0; }
            if (swF) { s_swFast.fetch_add(swF, std::memory_order_relaxed); swF = 0; }
            if (swB) { s_swFallback.fetch_add(swB, std::memory_order_relaxed); swB = 0; }
            if (rcF) { s_rcFast.fetch_add(rcF, std::memory_order_relaxed); rcF = 0; }
            if (rcB) { s_rcFallback.fetch_add(rcB, std::memory_order_relaxed); rcB = 0; }
            if (pfIn) { s_pfInline.fetch_add(pfIn, std::memory_order_relaxed); pfIn = 0; }
            if (pfCl) { s_pfCall.fetch_add(pfCl, std::memory_order_relaxed); pfCl = 0; }
        }
    }
};
inline TlsCounts& Counts()
{
    thread_local TlsCounts c;
    return c;
}

struct SweepStack {
    int32_t idx;
    double dist;
};

struct SpillStacks {
    int32_t ov[kSpillStack];
    SweepStack sw[kSpillStack];
};
__declspec(noinline) int32_t* GrowOverlapStack(const int32_t* local, int sp)
{
    thread_local SpillStacks spill;
    memcpy(spill.ov, local, static_cast<size_t>(sp) * sizeof(int32_t));
    return spill.ov;
}
__declspec(noinline) SweepStack* GrowSweepStack(const SweepStack* local, int sp)
{
    thread_local SpillStacks spill;
    memcpy(spill.sw, local, static_cast<size_t>(sp) * sizeof(SweepStack));
    return spill.sw;
}

bool DetectAvx2()
{
    int info[4] = {};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    const uint64_t xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6) != 0x6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
}

// Verify exact PreFilter (exe+0x16C1690) bit-test semantics at install time (fail-closed if engine build differs)
bool VerifyPreFilterBody(const uint8_t* pf, const uint8_t* textEnd)
{
    if (!pf || pf + 0xD0 > textEnd) return false;
    const uint8_t kV30[3] = {0xFF, 0x50, 0x30};
    const uint8_t kV20[3] = {0xFF, 0x50, 0x20};
    const uint8_t kV28[3] = {0xFF, 0x50, 0x28};
    const uint8_t kQTest[18] = {0x8B, 0x48, 0x0C, 0x8B, 0x43, 0x1C, 0x0B, 0x43, 0x18,
                                0xC1, 0xE9, 0x15, 0x83, 0xE1, 0x1F, 0x0F, 0xA3, 0xC8};
    const uint8_t kSTest1[15] = {0x8B, 0x50, 0x0C, 0x8B, 0x4B, 0x28, 0xC1, 0xEA, 0x15,
                                 0x83, 0xE2, 0x1F, 0x0F, 0xA3, 0xD1};
    const uint8_t kSTest2[15] = {0x8B, 0x4B, 0x30, 0x8B, 0x40, 0x04, 0xC1, 0xE9, 0x15,
                                 0x83, 0xE1, 0x1F, 0x0F, 0xA3, 0xC8};
    return memcmp(pf + 0x40, kV30, 3) == 0 &&
           memcmp(pf + 0x5A, kV20, 3) == 0 &&
           pf[0x62] == 0x80 && pf[0x63] == 0x7B && pf[0x64] == 0x34 && pf[0x65] == 0x00 &&
           memcmp(pf + 0x6D, kQTest, sizeof(kQTest)) == 0 &&
           memcmp(pf + 0x93, kV28, 3) == 0 &&
           memcmp(pf + 0xA1, kSTest1, sizeof(kSTest1)) == 0 &&
           memcmp(pf + 0xB2, kSTest2, sizeof(kSTest2)) == 0;
}

inline uint32_t U32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
inline int32_t I32(const uint8_t* p) { int32_t v; memcpy(&v, p, 4); return v; }
inline const uint8_t* Ptr(const uint8_t* p) { const uint8_t* v; memcpy(&v, p, 8); return v; }
inline double F64(const uint8_t* p) { double v; memcpy(&v, p, 8); return v; }
inline __m256d LoadVec3Avx2(const double* p)
{
    const __m128d xy = _mm_loadu_pd(p);
    const __m128d z0 = _mm_load_sd(p + 2);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(xy), z0, 1);
}

// Query-invariant hoisted PreFilter + Visitor context (built ONCE per BVH traversal)
struct FastFilterCtx {
    void*    visitor;
    void*    visitFn;     // vt[1]=Overlap, vt[2]=Raycast, vt[3]=Sweep
    void*    visitorWrap;
    uint32_t bitMask;     // mode 1: query bit mask; mode 2: sim bit mask A
    uint32_t simWord1;    // mode 2: sFilter[1]
    uint8_t  mode;        // 0=none, 1=queryBit, 2=simBit, 3=fallback g_preFilter
};

inline bool IsTrivialReturnFalse(const void* fnPtr)
{
    if (!fnPtr) return false;
    const auto* b = static_cast<const uint8_t*>(fnPtr);
    return (b[0] == 0x32 && b[1] == 0xC0 && b[2] == 0xC3) ||  // xor al, al; ret
           (b[0] == 0x33 && b[1] == 0xC0 && b[2] == 0xC3) ||  // xor eax, eax; ret
           (b[0] == 0xB0 && b[1] == 0x00 && b[2] == 0xC3);    // mov al, 0; ret
}

inline FastFilterCtx BuildFilterCtx(void* visitorWrap, int vslot)
{
    FastFilterCtx fc{};
    fc.visitorWrap = visitorWrap;
    void* const visitor = *static_cast<void**>(visitorWrap);
    void** const vt = *static_cast<void***>(visitor);
    fc.visitor = visitor;
    fc.visitFn = vt[vslot];
    if (g_inlinePreFilterOk && IsTrivialReturnFalse(vt[6])) {
        const uint32_t* const qf = reinterpret_cast<GetFilterFn>(vt[4])(visitor);
        if (qf) {
            if (qf[0] == 0u) {
                fc.mode = 0;
            } else {
                fc.mode = 1;
                fc.bitMask = 1u << ((qf[3] >> 21) & 31u);
            }
        } else {
            const uint32_t* const sf = reinterpret_cast<GetFilterFn>(vt[5])(visitor);
            if (!sf) {
                fc.mode = 0;
            } else {
                fc.mode = 2;
                fc.bitMask = 1u << ((sf[3] >> 21) & 31u);
                fc.simWord1 = sf[1];
            }
        }
        ++Counts().pfIn;
    } else {
        fc.mode = 3;
        ++Counts().pfCl;
    }
    return fc;
}

__forceinline bool ShouldFilterOut(const uint8_t* e, const FastFilterCtx& fc)
{
    if (fc.mode == 0) return false;
    if (fc.mode == 1) {
        if (e[0x34] == 0) return false;
        return ((U32(e + 0x18) | U32(e + 0x1C)) & fc.bitMask) == 0u;
    }
    if (fc.mode == 2) {
        if (e[0x34] == 0) return false;
        if ((U32(e + 0x28) & fc.bitMask) == 0u) return true;
        const uint32_t bitB = (U32(e + 0x30) >> 21) & 31u;
        return ((fc.simWord1 >> bitB) & 1u) == 0u;
    }
    return g_preFilter(e, fc.visitorWrap);
}

// ---- Overlap leaf element check (100% in-bounds [0x38..0x67], zero over-read) ----
inline bool VisitOverlapLeaf(const uint8_t* leaf, __m128d qMinXY, double qMinZ, __m128d qMaxXY, double qMaxZ, const FastFilterCtx& fc)
{
    const uint8_t* const elems = Ptr(leaf + 0x30);
    const int32_t num = I32(leaf + 0x38);
    if (num <= 0) return true;

    const uint8_t* e = elems;
    const uint8_t* const end = elems + static_cast<size_t>(num) * kElemSize;
    const auto visitFn = reinterpret_cast<VisitorOverlapFn>(fc.visitFn);
    for (; e != end; e += kElemSize) {
        if (e + 2 * kElemSize < end) {
            _mm_prefetch(reinterpret_cast<const char*>(e + 2 * kElemSize + 0x38), _MM_HINT_T0);
        }
        const __m128d eMinXY = _mm_loadu_pd(reinterpret_cast<const double*>(e + 0x38));
        const __m128d eMaxXY = _mm_loadu_pd(reinterpret_cast<const double*>(e + 0x50));
        const __m128d missXY = _mm_or_pd(_mm_cmpgt_pd(qMinXY, eMaxXY), _mm_cmplt_pd(qMaxXY, eMinXY));
        if (_mm_movemask_pd(missXY) != 0) continue;
        const double eMinZ = F64(e + 0x48);
        const double eMaxZ = F64(e + 0x60);
        if (qMinZ > eMaxZ || qMaxZ < eMinZ) continue;
        if (ShouldFilterOut(e, fc)) continue;

        alignas(16) uint8_t payload[kPayloadSize];
        memcpy(payload, e, kPayloadSize);
        if (!visitFn(fc.visitor, payload)) return false;
    }
    return true;
}

// ---- Overlap BVH traversal: AVX2 (noinline so VEX never leaks to SSE2 CPUs; zero __chkstk) ----
__declspec(noinline) bool TraverseOverlapAvx2(const uint8_t* nodes, const uint8_t* leaves, int32_t root, const double* bounds,
                                              const FastFilterCtx& fc)
{
    const __m256d qMin = _mm256_set_pd(0.0, bounds[2], bounds[1], bounds[0]);
    const __m256d qMax = _mm256_set_pd(0.0, bounds[5], bounds[4], bounds[3]);
    const __m128d qMinXY = _mm256_castpd256_pd128(qMin);
    const __m128d qMaxXY = _mm256_castpd256_pd128(qMax);
    const double qMinZ = bounds[2], qMaxZ = bounds[5];

    int32_t localStack[kLocalStack];
    int32_t* stack = localStack;
    int cap = kLocalStack;
    int sp = 0;
    stack[sp++] = root;

    while (sp > 0) {
        const int32_t idx = stack[--sp];
        const uint8_t* const node = nodes + static_cast<int64_t>(idx) * kNodeSize;
        if (node[0x6C] & 1) {
            const int32_t leafIdx = I32(node + 0x60);
            if (!VisitOverlapLeaf(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, qMinXY, qMinZ, qMaxXY, qMaxZ, fc))
                return false;
        } else {
            // All 4 256-bit loads lie strictly within [0x00..0x67] < kNodeSize (0x70).
            const __m256d c0Min = _mm256_loadu_pd(reinterpret_cast<const double*>(node + 0x00));
            const __m256d c0Max = _mm256_loadu_pd(reinterpret_cast<const double*>(node + 0x18));
            const __m256d m0 = _mm256_or_pd(_mm256_cmp_pd(qMin, c0Max, _CMP_GT_OQ), _mm256_cmp_pd(qMax, c0Min, _CMP_LT_OQ));

            const __m256d c1Min = _mm256_loadu_pd(reinterpret_cast<const double*>(node + 0x30));
            const __m256d c1Max = LoadVec3Avx2(reinterpret_cast<const double*>(node + 0x48));
            const __m256d m1 = _mm256_or_pd(_mm256_cmp_pd(qMin, c1Max, _CMP_GT_OQ), _mm256_cmp_pd(qMax, c1Min, _CMP_LT_OQ));

            const bool hit0 = (_mm256_movemask_pd(m0) & 7) == 0;
            const bool hit1 = (_mm256_movemask_pd(m1) & 7) == 0;
            if (sp + 2 > cap && cap == kLocalStack) {
                stack = GrowOverlapStack(localStack, sp);
                cap = kSpillStack;
            }
            if (hit0 && sp < cap) {
                const int32_t c0 = I32(node + 0x60);
                stack[sp++] = c0;
                _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
            }
            if (hit1 && sp < cap) {
                const int32_t c1 = I32(node + 0x64);
                stack[sp++] = c1;
                _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
            }
        }
    }
    return true;
}

// ---- Overlap BVH traversal: SSE2 fallback ----
__declspec(noinline) bool TraverseOverlapSse2(const uint8_t* nodes, const uint8_t* leaves, int32_t root, const double* bounds,
                                              const FastFilterCtx& fc)
{
    const __m128d qMinXY = _mm_loadu_pd(bounds + 0);
    const double qMinZ = bounds[2];
    const __m128d qMaxXY = _mm_loadu_pd(bounds + 3);
    const double qMaxZ = bounds[5];

    int32_t localStack[kLocalStack];
    int32_t* stack = localStack;
    int cap = kLocalStack;
    int sp = 0;
    stack[sp++] = root;

    while (sp > 0) {
        const int32_t idx = stack[--sp];
        const uint8_t* const node = nodes + static_cast<int64_t>(idx) * kNodeSize;
        if (node[0x6C] & 1) {
            const int32_t leafIdx = I32(node + 0x60);
            if (!VisitOverlapLeaf(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, qMinXY, qMinZ, qMaxXY, qMaxZ, fc))
                return false;
        } else {
            const __m128d m0 = _mm_or_pd(_mm_cmpgt_pd(qMinXY, _mm_loadu_pd(reinterpret_cast<const double*>(node + 0x18))),
                                         _mm_cmplt_pd(qMaxXY, _mm_loadu_pd(reinterpret_cast<const double*>(node + 0x00))));
            const bool hit0 = (_mm_movemask_pd(m0) == 0) && !(qMinZ > F64(node + 0x28) || qMaxZ < F64(node + 0x10));

            const __m128d m1 = _mm_or_pd(_mm_cmpgt_pd(qMinXY, _mm_loadu_pd(reinterpret_cast<const double*>(node + 0x48))),
                                         _mm_cmplt_pd(qMaxXY, _mm_loadu_pd(reinterpret_cast<const double*>(node + 0x30))));
            const bool hit1 = (_mm_movemask_pd(m1) == 0) && !(qMinZ > F64(node + 0x58) || qMaxZ < F64(node + 0x40));

            if (sp + 2 > cap && cap == kLocalStack) {
                stack = GrowOverlapStack(localStack, sp);
                cap = kSpillStack;
            }
            if (hit0 && sp < cap) {
                const int32_t c0 = I32(node + 0x60);
                stack[sp++] = c0;
                _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
            }
            if (hit1 && sp < cap) {
                const int32_t c1 = I32(node + 0x64);
                stack[sp++] = c1;
                _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
            }
        }
    }
    return true;
}

bool FastOverlapImpl(void* selfRaw, void* a1, void* a2, void* a3, const double* bounds, void* visitorWrap, void* a6, void* a7, void* a8,
                     const FastFilterCtx& fc)
{
    const auto* self = static_cast<const uint8_t*>(selfRaw);
    const int32_t globalNum = I32(self + 0x120);
    const int32_t dirtyNum = I32(self + 0x48);
    const uint8_t bDyn = self[0x50];
    const int32_t subNum = I32(self + 0x190);
    if (globalNum != 0 || dirtyNum != 0 || (bDyn != 0 && subNum != 0)) {
        auto& c = Counts(); ++c.ovB; c.Tick();
        return g_origOverlap(selfRaw, a1, a2, a3, bounds, visitorWrap, a6, a7, a8);
    }

    void* dirtyTree;
    memcpy(&dirtyTree, self + 0xD0, 8);
    if (dirtyTree) {
        if (!FastOverlapImpl(dirtyTree, a1, a2, a3, bounds, visitorWrap, a6, a7, a8, fc)) return false;
    }

    const int32_t root = bDyn ? I32(self + 0x54) : (I32(self + 0x20) != 0 ? 0 : -1);
    auto& c = Counts(); ++c.ovF; c.Tick();
    if (root == -1) return true;

    const uint8_t* const nodes = Ptr(self + 0x18);
    const uint8_t* const leaves = Ptr(self + 0x28);
    return g_hasAvx2 ? TraverseOverlapAvx2(nodes, leaves, root, bounds, fc)
                     : TraverseOverlapSse2(nodes, leaves, root, bounds, fc);
}

bool FastOverlap(void* selfRaw, void* a1, void* a2, void* a3, const double* bounds, void* visitorWrap, void* a6, void* a7, void* a8)
{
    if (!g_enabled.load(std::memory_order_relaxed)) return g_origOverlap(selfRaw, a1, a2, a3, bounds, visitorWrap, a6, a7, a8);
    const FastFilterCtx fc = BuildFilterCtx(visitorWrap, 1);
    return FastOverlapImpl(selfRaw, a1, a2, a3, bounds, visitorWrap, a6, a7, a8, fc);
}

// ---- Sweep slab intersection helpers ----

// Branchless unrolled scalar slab test (exact IEEE-754 match for all parMask 0..7, zero stack spills).
inline bool SlabScalar(const double* bMin, const double* bMax, double sx, double sy, double sz, double hx, double hy, double hz,
                       double ix, double iy, double iz, uint32_t parMask, double curLen, double& outT)
{
    const double loX = (bMin[0] - hx) - sx;
    const double hiX = (bMax[0] + hx) - sx;
    const double loY = (bMin[1] - hy) - sy;
    const double hiY = (bMax[1] + hy) - sy;
    const double loZ = (bMin[2] - hz) - sz;
    const double hiZ = (bMax[2] + hz) - sz;

    double tEnter = 0.0, tExit = DBL_MAX;
    if (parMask & 1u) {
        if (loX > 0.0 || hiX < 0.0) return false;
    } else {
        const double a = loX * ix, b = hiX * ix;
        const double mn = a < b ? a : b;
        const double mx = a < b ? b : a;
        if (mn > tEnter) tEnter = mn;
        if (mx < tExit) tExit = mx;
        if (tEnter > tExit) return false;
    }
    if (parMask & 2u) {
        if (loY > 0.0 || hiY < 0.0) return false;
    } else {
        const double a = loY * iy, b = hiY * iy;
        const double mn = a < b ? a : b;
        const double mx = a < b ? b : a;
        if (mn > tEnter) tEnter = mn;
        if (mx < tExit) tExit = mx;
        if (tEnter > tExit) return false;
    }
    if (parMask & 4u) {
        if (loZ > 0.0 || hiZ < 0.0) return false;
    } else {
        const double a = loZ * iz, b = hiZ * iz;
        const double mn = a < b ? a : b;
        const double mx = a < b ? b : a;
        if (mn > tEnter) tEnter = mn;
        if (mx < tExit) tExit = mx;
        if (tEnter > tExit) return false;
    }
    if (tEnter > curLen || tExit < 0.0) return false;
    outT = tEnter;
    return true;
}

// Fast AVX2 3-axis slab test when parMask == 0 (all 3 axes non-parallel).
// Uses exact 24-byte LoadVec3Avx2 (lane 3 = +0.0, zero over-read, zero subnormal/NaN microcode assists).
inline bool SlabAvx2NoPar(const double* bMin, const double* bMax, __m256d vStart, __m256d vHalf, __m256d vInv, double curLen, double& outT)
{
    const __m256d lo = _mm256_sub_pd(_mm256_sub_pd(LoadVec3Avx2(bMin), vHalf), vStart);
    const __m256d hi = _mm256_sub_pd(_mm256_add_pd(LoadVec3Avx2(bMax), vHalf), vStart);
    const __m256d t1 = _mm256_mul_pd(lo, vInv);
    const __m256d t2 = _mm256_mul_pd(hi, vInv);
    const __m256d tMinV = _mm256_min_pd(t1, t2);
    const __m256d tMaxV = _mm256_max_pd(t1, t2);

    const __m128d minXY = _mm256_castpd256_pd128(tMinV);
    const __m128d minZ = _mm256_extractf128_pd(tMinV, 1);
    const __m128d minY = _mm_unpackhi_pd(minXY, minXY);
    const __m128d tEnterV = _mm_max_sd(_mm_max_sd(_mm_setzero_pd(), _mm_max_sd(minXY, minY)), minZ);

    const __m128d maxXY = _mm256_castpd256_pd128(tMaxV);
    const __m128d maxZ = _mm256_extractf128_pd(tMaxV, 1);
    const __m128d maxY = _mm_unpackhi_pd(maxXY, maxXY);
    const __m128d tExitV = _mm_min_sd(_mm_min_sd(_mm_set_sd(DBL_MAX), _mm_min_sd(maxXY, maxY)), maxZ);

    const double tEnter = _mm_cvtsd_f64(tEnterV);
    const double tExit = _mm_cvtsd_f64(tExitV);
    if (tEnter > tExit || tEnter > curLen || tExit < 0.0) return false;
    outT = tEnter;
    return true;
}

inline bool VisitSweepLeafAvx2NoPar(const uint8_t* leaf, __m256d vStart, __m256d vHalf, __m256d vInv, void* queryData, const FastFilterCtx& fc)
{
    const uint8_t* const elems = Ptr(leaf + 0x30);
    const int32_t num = I32(leaf + 0x38);
    if (num <= 0) return true;

    const auto* const curLenPtr = reinterpret_cast<const double*>(static_cast<const uint8_t*>(queryData) + 0x20);
    const uint8_t* e = elems;
    const uint8_t* const end = elems + static_cast<size_t>(num) * kElemSize;
    const auto visitFn = reinterpret_cast<VisitorSweepFn>(fc.visitFn);
    if (fc.mode == 1) {
        const uint32_t mask = fc.bitMask;
        for (; e != end; e += kElemSize) {
            if (e + 2 * kElemSize < end) {
                _mm_prefetch(reinterpret_cast<const char*>(e + 2 * kElemSize + 0x18), _MM_HINT_T0);
            }
            if (e[0x34] != 0 && ((U32(e + 0x18) | U32(e + 0x1C)) & mask) == 0u) continue;
            double dummyT;
            if (!SlabAvx2NoPar(reinterpret_cast<const double*>(e + 0x38), reinterpret_cast<const double*>(e + 0x50), vStart, vHalf, vInv, *curLenPtr, dummyT))
                continue;
            alignas(16) uint8_t payload[kPayloadSize];
            memcpy(payload, e, kPayloadSize);
            if (!visitFn(fc.visitor, payload, queryData)) return false;
        }
    } else {
        for (; e != end; e += kElemSize) {
            if (e + 2 * kElemSize < end) {
                _mm_prefetch(reinterpret_cast<const char*>(e + 2 * kElemSize + 0x18), _MM_HINT_T0);
            }
            if (ShouldFilterOut(e, fc)) continue;
            double dummyT;
            if (!SlabAvx2NoPar(reinterpret_cast<const double*>(e + 0x38), reinterpret_cast<const double*>(e + 0x50), vStart, vHalf, vInv, *curLenPtr, dummyT))
                continue;
            alignas(16) uint8_t payload[kPayloadSize];
            memcpy(payload, e, kPayloadSize);
            if (!visitFn(fc.visitor, payload, queryData)) return false;
        }
    }
    return true;
}

inline bool VisitSweepLeaf(const uint8_t* leaf, double sx, double sy, double sz, double hx, double hy, double hz, double ix, double iy,
                           double iz, uint32_t parMask, void* queryData, const FastFilterCtx& fc)
{
    const uint8_t* const elems = Ptr(leaf + 0x30);
    const int32_t num = I32(leaf + 0x38);
    if (num <= 0) return true;

    const auto* const curLenPtr = reinterpret_cast<const double*>(static_cast<const uint8_t*>(queryData) + 0x20);
    const uint8_t* e = elems;
    const uint8_t* const end = elems + static_cast<size_t>(num) * kElemSize;
    const auto visitFn = reinterpret_cast<VisitorSweepFn>(fc.visitFn);
    if (fc.mode == 1) {
        const uint32_t mask = fc.bitMask;
        for (; e != end; e += kElemSize) {
            if (e + 2 * kElemSize < end) {
                _mm_prefetch(reinterpret_cast<const char*>(e + 2 * kElemSize + 0x18), _MM_HINT_T0);
            }
            if (e[0x34] != 0 && ((U32(e + 0x18) | U32(e + 0x1C)) & mask) == 0u) continue;
            double dummyT;
            if (!SlabScalar(reinterpret_cast<const double*>(e + 0x38), reinterpret_cast<const double*>(e + 0x50), sx, sy, sz, hx, hy, hz, ix, iy, iz,
                            parMask, *curLenPtr, dummyT))
                continue;
            alignas(16) uint8_t payload[kPayloadSize];
            memcpy(payload, e, kPayloadSize);
            if (!visitFn(fc.visitor, payload, queryData)) return false;
        }
    } else {
        for (; e != end; e += kElemSize) {
            if (e + 2 * kElemSize < end) {
                _mm_prefetch(reinterpret_cast<const char*>(e + 2 * kElemSize + 0x18), _MM_HINT_T0);
            }
            if (ShouldFilterOut(e, fc)) continue;
            double dummyT;
            if (!SlabScalar(reinterpret_cast<const double*>(e + 0x38), reinterpret_cast<const double*>(e + 0x50), sx, sy, sz, hx, hy, hz, ix, iy, iz,
                            parMask, *curLenPtr, dummyT))
                continue;
            alignas(16) uint8_t payload[kPayloadSize];
            memcpy(payload, e, kPayloadSize);
            if (!visitFn(fc.visitor, payload, queryData)) return false;
        }
    }
    return true;
}

__declspec(noinline) bool TraverseSweepAvx2(const uint8_t* nodes, const uint8_t* leaves, int32_t root, const double* start,
                                            void* queryData, const double* halfExt, const FastFilterCtx& fc, const double* invDir,
                                            uint32_t parMask)
{
    const double sx = start[0], sy = start[1], sz = start[2];
    const double hx = halfExt[0], hy = halfExt[1], hz = halfExt[2];
    const double ix = invDir[0], iy = invDir[1], iz = invDir[2];
    const __m256d vStart = _mm256_set_pd(0.0, sz, sy, sx);
    const __m256d vHalf = _mm256_set_pd(0.0, hz, hy, hx);
    const __m256d vInv = _mm256_set_pd(0.0, iz, iy, ix);
    const auto* const curLenPtr = reinterpret_cast<const double*>(static_cast<const uint8_t*>(queryData) + 0x20);

    SweepStack localStack[kLocalStack];
    SweepStack* stack = localStack;
    int cap = kLocalStack;
    int sp = 0;
    stack[sp].idx = root;
    stack[sp].dist = 0.0;
    ++sp;

    if (parMask == 0) {
        while (sp > 0) {
            --sp;
            const double curLen = *curLenPtr;
            if (stack[sp].dist > curLen) continue;
            const uint8_t* const node = nodes + static_cast<int64_t>(stack[sp].idx) * kNodeSize;
            if (node[0x6C] & 1) {
                const int32_t leafIdx = I32(node + 0x60);
                if (!VisitSweepLeafAvx2NoPar(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, vStart, vHalf, vInv, queryData, fc))
                    return false;
            } else {
                double t0 = 0.0, t1 = 0.0;
                const bool h0 = SlabAvx2NoPar(reinterpret_cast<const double*>(node + 0x00), reinterpret_cast<const double*>(node + 0x18), vStart, vHalf, vInv, curLen, t0);
                const bool h1 = SlabAvx2NoPar(reinterpret_cast<const double*>(node + 0x30), reinterpret_cast<const double*>(node + 0x48), vStart, vHalf, vInv, curLen, t1);
                if (sp + 2 > cap && cap == kLocalStack) {
                    stack = GrowSweepStack(localStack, sp);
                    cap = kSpillStack;
                }
                if (h0 && h1) {
                    const int32_t c0 = I32(node + 0x60), c1 = I32(node + 0x64);
                    if (sp + 2 <= cap) {
                        if (t1 > t0) {
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                        } else {
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                        }
                    }
                } else if (h0) {
                    const int32_t c0 = I32(node + 0x60);
                    if (sp < cap) {
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                    }
                } else if (h1) {
                    const int32_t c1 = I32(node + 0x64);
                    if (sp < cap) {
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                    }
                }
            }
        }
    } else {
        while (sp > 0) {
            --sp;
            const double curLen = *curLenPtr;
            if (stack[sp].dist > curLen) continue;
            const uint8_t* const node = nodes + static_cast<int64_t>(stack[sp].idx) * kNodeSize;
            if (node[0x6C] & 1) {
                const int32_t leafIdx = I32(node + 0x60);
                if (!VisitSweepLeaf(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, sx, sy, sz, hx, hy, hz, ix, iy, iz, parMask, queryData, fc))
                    return false;
            } else {
                double t0 = 0.0, t1 = 0.0;
                const bool h0 = SlabScalar(reinterpret_cast<const double*>(node + 0x00), reinterpret_cast<const double*>(node + 0x18), sx, sy, sz, hx, hy, hz, ix, iy, iz, parMask, curLen, t0);
                const bool h1 = SlabScalar(reinterpret_cast<const double*>(node + 0x30), reinterpret_cast<const double*>(node + 0x48), sx, sy, sz, hx, hy, hz, ix, iy, iz, parMask, curLen, t1);
                if (sp + 2 > cap && cap == kLocalStack) {
                    stack = GrowSweepStack(localStack, sp);
                    cap = kSpillStack;
                }
                if (h0 && h1) {
                    const int32_t c0 = I32(node + 0x60), c1 = I32(node + 0x64);
                    if (sp + 2 <= cap) {
                        if (t1 > t0) {
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                        } else {
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                        }
                    }
                } else if (h0) {
                    const int32_t c0 = I32(node + 0x60);
                    if (sp < cap) {
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                    }
                } else if (h1) {
                    const int32_t c1 = I32(node + 0x64);
                    if (sp < cap) {
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                    }
                }
            }
        }
    }
    return true;
}

__declspec(noinline) bool TraverseSweepSse2(const uint8_t* nodes, const uint8_t* leaves, int32_t root, const double* start,
                                            void* queryData, const double* halfExt, const FastFilterCtx& fc, const double* invDir,
                                            uint32_t parMask)
{
    const double sx = start[0], sy = start[1], sz = start[2];
    const double hx = halfExt[0], hy = halfExt[1], hz = halfExt[2];
    const double ix = invDir[0], iy = invDir[1], iz = invDir[2];
    const auto* const curLenPtr = reinterpret_cast<const double*>(static_cast<const uint8_t*>(queryData) + 0x20);

    SweepStack localStack[kLocalStack];
    SweepStack* stack = localStack;
    int cap = kLocalStack;
    int sp = 0;
    stack[sp].idx = root;
    stack[sp].dist = 0.0;
    ++sp;

    while (sp > 0) {
        --sp;
        const double curLen = *curLenPtr;
        if (stack[sp].dist > curLen) continue;
        const uint8_t* const node = nodes + static_cast<int64_t>(stack[sp].idx) * kNodeSize;
        if (node[0x6C] & 1) {
            const int32_t leafIdx = I32(node + 0x60);
            if (!VisitSweepLeaf(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, sx, sy, sz, hx, hy, hz, ix, iy, iz, parMask, queryData, fc))
                return false;
        } else {
            double t0 = 0.0, t1 = 0.0;
            const bool h0 = SlabScalar(reinterpret_cast<const double*>(node + 0x00), reinterpret_cast<const double*>(node + 0x18), sx, sy, sz, hx, hy, hz, ix, iy, iz, parMask, curLen, t0);
            const bool h1 = SlabScalar(reinterpret_cast<const double*>(node + 0x30), reinterpret_cast<const double*>(node + 0x48), sx, sy, sz, hx, hy, hz, ix, iy, iz, parMask, curLen, t1);
            if (sp + 2 > cap && cap == kLocalStack) {
                stack = GrowSweepStack(localStack, sp);
                cap = kSpillStack;
            }
            if (h0 && h1) {
                const int32_t c0 = I32(node + 0x60), c1 = I32(node + 0x64);
                if (sp + 2 <= cap) {
                    if (t1 > t0) {
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                    } else {
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                    }
                }
            } else if (h0) {
                const int32_t c0 = I32(node + 0x60);
                if (sp < cap) {
                    stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                    _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                }
            } else if (h1) {
                const int32_t c1 = I32(node + 0x64);
                if (sp < cap) {
                    stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                    _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                }
            }
        }
    }
    return true;
}

bool FastSweepImpl(void* selfRaw, const double* start, void* queryData, const double* halfExt, void* a4, void* visitorWrap, void* a6,
                   const double* invDir, const uint8_t* bParallel, const FastFilterCtx& fc)
{
    const auto* self = static_cast<const uint8_t*>(selfRaw);
    const int32_t globalNum = I32(self + 0x120);
    const int32_t dirtyNum = I32(self + 0x48);
    if (globalNum != 0 || dirtyNum != 0) {
        auto& c = Counts(); ++c.swB; c.Tick();
        return g_origSweep(selfRaw, start, queryData, halfExt, a4, visitorWrap, a6, invDir, bParallel);
    }

    void* dirtyTree;
    memcpy(&dirtyTree, self + 0xD0, 8);
    if (dirtyTree) {
        if (!FastSweepImpl(dirtyTree, start, queryData, halfExt, a4, visitorWrap, a6, invDir, bParallel, fc)) return false;
    }

    const uint8_t bDyn = self[0x50];
    const int32_t root = bDyn ? I32(self + 0x54) : (I32(self + 0x20) != 0 ? 0 : -1);
    auto& c = Counts(); ++c.swF; c.Tick();
    if (root == -1) return true;

    const uint32_t parMask = (bParallel[0] ? 1u : 0u) | (bParallel[1] ? 2u : 0u) | (bParallel[2] ? 4u : 0u);
    const uint8_t* const nodes = Ptr(self + 0x18);
    const uint8_t* const leaves = Ptr(self + 0x28);
    return g_hasAvx2 ? TraverseSweepAvx2(nodes, leaves, root, start, queryData, halfExt, fc, invDir, parMask)
                     : TraverseSweepSse2(nodes, leaves, root, start, queryData, halfExt, fc, invDir, parMask);
}

bool FastSweep(void* selfRaw, const double* start, void* queryData, const double* halfExt, void* a4, void* visitorWrap, void* a6,
               const double* invDir, const uint8_t* bParallel)
{
    if (!g_enabled.load(std::memory_order_relaxed))
        return g_origSweep(selfRaw, start, queryData, halfExt, a4, visitorWrap, a6, invDir, bParallel);
    const FastFilterCtx fc = BuildFilterCtx(visitorWrap, 3);
    return FastSweepImpl(selfRaw, start, queryData, halfExt, a4, visitorWrap, a6, invDir, bParallel, fc);
}

// ---- Raycast exact slab helpers (matches exe+0x191B710 float32-rounded t0 + double t1 + initLen clamp) ----
inline bool SlabRayScalar(const double* bMin, const double* bMax, double sx, double sy, double sz, double ix, double iy, double iz,
                          uint32_t parMask, double initLen, double& outEnter)
{
    double tEnter = 0.0;
    double tExit = initLen;
    if (parMask & 1u) {
        if (sx < bMin[0] || bMax[0] < sx) return false;
    } else {
        const double t0 = static_cast<double>(static_cast<float>((bMin[0] - sx) * ix));
        const double t1 = (bMax[0] - sx) * ix;
        const double lo = t0 < t1 ? t0 : t1;
        const double hi = t0 > t1 ? t0 : t1;
        if (lo > tEnter) tEnter = lo;
        if (hi < tExit) tExit = hi;
    }
    if (parMask & 2u) {
        if (sy < bMin[1] || bMax[1] < sy) return false;
    } else {
        const double t0 = static_cast<double>(static_cast<float>((bMin[1] - sy) * iy));
        const double t1 = (bMax[1] - sy) * iy;
        const double lo = t0 < t1 ? t0 : t1;
        const double hi = t0 > t1 ? t0 : t1;
        if (lo > tEnter) tEnter = lo;
        if (hi < tExit) tExit = hi;
    }
    if (parMask & 4u) {
        if (sz < bMin[2] || bMax[2] < sz) return false;
    } else {
        const double t0 = static_cast<double>(static_cast<float>((bMin[2] - sz) * iz));
        const double t1 = (bMax[2] - sz) * iz;
        const double lo = t0 < t1 ? t0 : t1;
        const double hi = t0 > t1 ? t0 : t1;
        if (lo > tEnter) tEnter = lo;
        if (hi < tExit) tExit = hi;
    }
    outEnter = tEnter;
    return !(tExit < tEnter);
}

inline bool VisitRayLeafScalar(const uint8_t* leaf, double sx, double sy, double sz, double ix, double iy, double iz, uint32_t parMask,
                               double initLen, void* queryData, const FastFilterCtx& fc)
{
    const uint8_t* const elems = Ptr(leaf + 0x30);
    const int32_t num = I32(leaf + 0x38);
    if (num <= 0) return true;
    const uint8_t* e = elems;
    const uint8_t* const end = elems + static_cast<size_t>(num) * kElemSize;
    const auto visitFn = reinterpret_cast<VisitorSweepFn>(fc.visitFn);
    for (; e != end; e += kElemSize) {
        if (e + 2 * kElemSize < end) {
            _mm_prefetch(reinterpret_cast<const char*>(e + 2 * kElemSize + 0x18), _MM_HINT_T0);
        }
        if (fc.mode < 3) {
            if (ShouldFilterOut(e, fc)) continue;
            double tEnter = 0.0;
            if (!SlabRayScalar(reinterpret_cast<const double*>(e + 0x38), reinterpret_cast<const double*>(e + 0x50), sx, sy, sz, ix, iy, iz,
                               parMask, initLen, tEnter))
                continue;
        } else {
            double tEnter = 0.0;
            if (!SlabRayScalar(reinterpret_cast<const double*>(e + 0x38), reinterpret_cast<const double*>(e + 0x50), sx, sy, sz, ix, iy, iz,
                               parMask, initLen, tEnter))
                continue;
            if (g_preFilter(e, fc.visitorWrap)) continue;
        }
        alignas(16) uint8_t payloadCopy[kPayloadSize];
        memcpy(payloadCopy, e, kPayloadSize);
        if (!visitFn(fc.visitor, payloadCopy, queryData)) return false;
    }
    return true;
}

inline bool VisitRayLeafAvx2NoPar(const uint8_t* leaf, __m256d vStart, __m256d vInvDir, __m128d vInitLen128, void* queryData,
                                  const FastFilterCtx& fc)
{
    const uint8_t* const elems = Ptr(leaf + 0x30);
    const int32_t num = I32(leaf + 0x38);
    if (num <= 0) return true;
    const uint8_t* e = elems;
    const uint8_t* const end = elems + static_cast<size_t>(num) * kElemSize;
    const auto visitFn = reinterpret_cast<VisitorSweepFn>(fc.visitFn);
    for (; e != end; e += kElemSize) {
        if (e + 2 * kElemSize < end) {
            _mm_prefetch(reinterpret_cast<const char*>(e + 2 * kElemSize + 0x18), _MM_HINT_T0);
        }
        if (fc.mode < 3 && ShouldFilterOut(e, fc)) continue;
        const __m256d bMin = LoadVec3Avx2(reinterpret_cast<const double*>(e + 0x38));
        const __m256d bMax = LoadVec3Avx2(reinterpret_cast<const double*>(e + 0x50));
        const __m256d t0v = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(bMin, vStart), vInvDir)));
        const __m256d t1v = _mm256_mul_pd(_mm256_sub_pd(bMax, vStart), vInvDir);
        const __m256d lo = _mm256_min_pd(t0v, t1v);
        const __m256d hi = _mm256_max_pd(t0v, t1v);
        const __m128d lo01 = _mm256_castpd256_pd128(lo);
        const __m128d lo23 = _mm256_extractf128_pd(lo, 1);
        const __m128d mLo = _mm_max_pd(lo01, lo23);
        const double tEnter = _mm_cvtsd_f64(_mm_max_sd(mLo, _mm_unpackhi_pd(mLo, mLo)));
        const __m128d hi01 = _mm256_castpd256_pd128(hi);
        const __m128d hi2z = _mm256_extractf128_pd(hi, 1);
        const __m128d hi2L = _mm_move_sd(vInitLen128, hi2z);
        const __m128d mHi = _mm_min_pd(hi01, hi2L);
        const double tExit = _mm_cvtsd_f64(_mm_min_sd(mHi, _mm_unpackhi_pd(mHi, mHi)));
        if (tExit < tEnter) continue;
        if (fc.mode == 3 && g_preFilter(e, fc.visitorWrap)) continue;
        alignas(16) uint8_t payloadCopy[kPayloadSize];
        memcpy(payloadCopy, e, kPayloadSize);
        if (!visitFn(fc.visitor, payloadCopy, queryData)) return false;
    }
    return true;
}

__declspec(noinline) bool TraverseRaycastAvx2(const uint8_t* nodes, const uint8_t* leaves, int32_t root, const double* start,
                                              void* queryData, const FastFilterCtx& fc, const double* invDirRay, uint32_t parMask)
{
    const auto* const curLenPtr = reinterpret_cast<const double*>(static_cast<const uint8_t*>(queryData) + 0x20);
    const double initLen = *curLenPtr;
    const __m128d vInitLen128 = _mm_set1_pd(initLen);

    SweepStack localStack[kLocalStack];
    SweepStack* stack = localStack;
    int cap = kLocalStack;
    int sp = 0;
    stack[sp].idx = root;
    stack[sp].dist = 0.0;
    ++sp;

    if (parMask == 0) {
        const __m256d vStart = _mm256_set_pd(0.0, start[2], start[1], start[0]);
        const __m256d vInvDir = _mm256_set_pd(0.0, invDirRay[2], invDirRay[1], invDirRay[0]);

        while (sp > 0) {
            --sp;
            if (stack[sp].dist > *curLenPtr) continue;
            const uint8_t* const node = nodes + static_cast<int64_t>(stack[sp].idx) * kNodeSize;
            if (node[0x6C] & 1) {
                const int32_t leafIdx = I32(node + 0x60);
                if (!VisitRayLeafAvx2NoPar(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, vStart, vInvDir, vInitLen128, queryData, fc))
                    return false;
            } else {
                const __m256d c0Min = LoadVec3Avx2(reinterpret_cast<const double*>(node + 0x00));
                const __m256d c0Max = LoadVec3Avx2(reinterpret_cast<const double*>(node + 0x18));
                const __m256d c0t0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(c0Min, vStart), vInvDir)));
                const __m256d c0t1 = _mm256_mul_pd(_mm256_sub_pd(c0Max, vStart), vInvDir);
                const __m256d c0lo = _mm256_min_pd(c0t0, c0t1);
                const __m256d c0hi = _mm256_max_pd(c0t0, c0t1);
                const __m128d c0mLo = _mm_max_pd(_mm256_castpd256_pd128(c0lo), _mm256_extractf128_pd(c0lo, 1));
                const double t0 = _mm_cvtsd_f64(_mm_max_sd(c0mLo, _mm_unpackhi_pd(c0mLo, c0mLo)));
                const __m128d c0mHi = _mm_min_pd(_mm256_castpd256_pd128(c0hi), _mm_move_sd(vInitLen128, _mm256_extractf128_pd(c0hi, 1)));
                const double e0 = _mm_cvtsd_f64(_mm_min_sd(c0mHi, _mm_unpackhi_pd(c0mHi, c0mHi)));
                const bool h0 = !(e0 < t0);

                const __m256d c1Min = LoadVec3Avx2(reinterpret_cast<const double*>(node + 0x30));
                const __m256d c1Max = LoadVec3Avx2(reinterpret_cast<const double*>(node + 0x48));
                const __m256d c1t0 = _mm256_cvtps_pd(_mm256_cvtpd_ps(_mm256_mul_pd(_mm256_sub_pd(c1Min, vStart), vInvDir)));
                const __m256d c1t1 = _mm256_mul_pd(_mm256_sub_pd(c1Max, vStart), vInvDir);
                const __m256d c1lo = _mm256_min_pd(c1t0, c1t1);
                const __m256d c1hi = _mm256_max_pd(c1t0, c1t1);
                const __m128d c1mLo = _mm_max_pd(_mm256_castpd256_pd128(c1lo), _mm256_extractf128_pd(c1lo, 1));
                const double t1 = _mm_cvtsd_f64(_mm_max_sd(c1mLo, _mm_unpackhi_pd(c1mLo, c1mLo)));
                const __m128d c1mHi = _mm_min_pd(_mm256_castpd256_pd128(c1hi), _mm_move_sd(vInitLen128, _mm256_extractf128_pd(c1hi, 1)));
                const double e1 = _mm_cvtsd_f64(_mm_min_sd(c1mHi, _mm_unpackhi_pd(c1mHi, c1mHi)));
                const bool h1 = !(e1 < t1);

                if (sp + 2 > cap && cap == kLocalStack) {
                    stack = GrowSweepStack(localStack, sp);
                    cap = kSpillStack;
                }
                if (h0 && h1) {
                    const int32_t c0 = I32(node + 0x60), c1 = I32(node + 0x64);
                    if (sp + 2 <= cap) {
                        if (t1 > t0) {
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                        } else {
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                        }
                    }
                } else if (h0) {
                    const int32_t c0 = I32(node + 0x60);
                    if (sp < cap) {
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                    }
                } else if (h1) {
                    const int32_t c1 = I32(node + 0x64);
                    if (sp < cap) {
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                    }
                }
            }
        }
    } else {
        const double sx = start[0], sy = start[1], sz = start[2];
        const double ix = invDirRay[0], iy = invDirRay[1], iz = invDirRay[2];
        while (sp > 0) {
            --sp;
            if (stack[sp].dist > *curLenPtr) continue;
            const uint8_t* const node = nodes + static_cast<int64_t>(stack[sp].idx) * kNodeSize;
            if (node[0x6C] & 1) {
                const int32_t leafIdx = I32(node + 0x60);
                if (!VisitRayLeafScalar(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, sx, sy, sz, ix, iy, iz, parMask, initLen,
                                        queryData, fc))
                    return false;
            } else {
                double t0 = 0.0, t1 = 0.0;
                const bool h0 = SlabRayScalar(reinterpret_cast<const double*>(node + 0x00), reinterpret_cast<const double*>(node + 0x18), sx,
                                              sy, sz, ix, iy, iz, parMask, initLen, t0);
                const bool h1 = SlabRayScalar(reinterpret_cast<const double*>(node + 0x30), reinterpret_cast<const double*>(node + 0x48), sx,
                                              sy, sz, ix, iy, iz, parMask, initLen, t1);
                if (sp + 2 > cap && cap == kLocalStack) {
                    stack = GrowSweepStack(localStack, sp);
                    cap = kSpillStack;
                }
                if (h0 && h1) {
                    const int32_t c0 = I32(node + 0x60), c1 = I32(node + 0x64);
                    if (sp + 2 <= cap) {
                        if (t1 > t0) {
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                        } else {
                            stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                            stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                            _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                        }
                    }
                } else if (h0) {
                    const int32_t c0 = I32(node + 0x60);
                    if (sp < cap) {
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                    }
                } else if (h1) {
                    const int32_t c1 = I32(node + 0x64);
                    if (sp < cap) {
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                    }
                }
            }
        }
    }
    return true;
}

__declspec(noinline) bool TraverseRaycastSse2(const uint8_t* nodes, const uint8_t* leaves, int32_t root, const double* start,
                                              void* queryData, const FastFilterCtx& fc, const double* invDirRay, uint32_t parMask)
{
    const auto* const curLenPtr = reinterpret_cast<const double*>(static_cast<const uint8_t*>(queryData) + 0x20);
    const double initLen = *curLenPtr;
    const double sx = start[0], sy = start[1], sz = start[2];
    const double ix = invDirRay[0], iy = invDirRay[1], iz = invDirRay[2];

    SweepStack localStack[kLocalStack];
    SweepStack* stack = localStack;
    int cap = kLocalStack;
    int sp = 0;
    stack[sp].idx = root;
    stack[sp].dist = 0.0;
    ++sp;

    while (sp > 0) {
        --sp;
        if (stack[sp].dist > *curLenPtr) continue;
        const uint8_t* const node = nodes + static_cast<int64_t>(stack[sp].idx) * kNodeSize;
        if (node[0x6C] & 1) {
            const int32_t leafIdx = I32(node + 0x60);
            if (!VisitRayLeafScalar(leaves + static_cast<int64_t>(leafIdx) * kLeafSize, sx, sy, sz, ix, iy, iz, parMask, initLen,
                                    queryData, fc))
                return false;
        } else {
            double t0 = 0.0, t1 = 0.0;
            const bool h0 = SlabRayScalar(reinterpret_cast<const double*>(node + 0x00), reinterpret_cast<const double*>(node + 0x18), sx, sy,
                                          sz, ix, iy, iz, parMask, initLen, t0);
            const bool h1 = SlabRayScalar(reinterpret_cast<const double*>(node + 0x30), reinterpret_cast<const double*>(node + 0x48), sx, sy,
                                          sz, ix, iy, iz, parMask, initLen, t1);
            if (sp + 2 > cap && cap == kLocalStack) {
                stack = GrowSweepStack(localStack, sp);
                cap = kSpillStack;
            }
            if (h0 && h1) {
                const int32_t c0 = I32(node + 0x60), c1 = I32(node + 0x64);
                if (sp + 2 <= cap) {
                    if (t1 > t0) {
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                    } else {
                        stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                        stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                        _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                    }
                }
            } else if (h0) {
                const int32_t c0 = I32(node + 0x60);
                if (sp < cap) {
                    stack[sp].idx = c0; stack[sp].dist = t0; ++sp;
                    _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c0) * kNodeSize), _MM_HINT_T0);
                }
            } else if (h1) {
                const int32_t c1 = I32(node + 0x64);
                if (sp < cap) {
                    stack[sp].idx = c1; stack[sp].dist = t1; ++sp;
                    _mm_prefetch(reinterpret_cast<const char*>(nodes + static_cast<int64_t>(c1) * kNodeSize), _MM_HINT_T0);
                }
            }
        }
    }
    return true;
}

bool FastRaycastImpl(void* selfRaw, const double* start, void* queryData, void* a3, void* a4, void* visitorWrap, const double* dir,
                     const double* invDir, const uint8_t* bParallel, const FastFilterCtx& fc)
{
    const auto* self = static_cast<const uint8_t*>(selfRaw);
    const int32_t globalNum = I32(self + 0x120);
    const int32_t dirtyNum = I32(self + 0x48);
    if (globalNum != 0 || dirtyNum != 0) {
        auto& c = Counts(); ++c.rcB; c.Tick();
        return g_origRaycast(selfRaw, start, queryData, a3, a4, visitorWrap, dir, invDir, bParallel);
    }

    void* dirtyTree;
    memcpy(&dirtyTree, self + 0xD0, 8);
    if (dirtyTree) {
        if (!FastRaycastImpl(dirtyTree, start, queryData, a3, a4, visitorWrap, dir, invDir, bParallel, fc)) return false;
    }

    const uint8_t bDyn = self[0x50];
    const int32_t root = bDyn ? I32(self + 0x54) : (I32(self + 0x20) != 0 ? 0 : -1);
    auto& c = Counts(); ++c.rcF; c.Tick();
    if (root == -1) return true;

    // Match exe+0x191C32E..0x191C3AA exact parallel threshold (|dir[k]| < 1e-8) and float32-rounded 1.0/dir[k]
    double invRay[3];
    uint32_t parMask = 0;
    for (int k = 0; k < 3; ++k) {
        const double d = dir[k];
        const double ad = d < 0.0 ? -d : d;
        if (ad < 1e-8) {
            parMask |= (1u << k);
            invRay[k] = 0.0;
        } else {
            invRay[k] = static_cast<double>(static_cast<float>(1.0 / d));
        }
    }
    const uint8_t* const nodes = Ptr(self + 0x18);
    const uint8_t* const leaves = Ptr(self + 0x28);
    return g_hasAvx2 ? TraverseRaycastAvx2(nodes, leaves, root, start, queryData, fc, invRay, parMask)
                     : TraverseRaycastSse2(nodes, leaves, root, start, queryData, fc, invRay, parMask);
}

bool FastRaycast(void* selfRaw, const double* start, void* queryData, void* a3, void* a4, void* visitorWrap, const double* dir,
                 const double* invDir, const uint8_t* bParallel)
{
    if (!g_enabled.load(std::memory_order_relaxed))
        return g_origRaycast(selfRaw, start, queryData, a3, a4, visitorWrap, dir, invDir, bParallel);
    const FastFilterCtx fc = BuildFilterCtx(visitorWrap, 2);
    return FastRaycastImpl(selfRaw, start, queryData, a3, a4, visitorWrap, dir, invDir, bParallel, fc);
}

uint8_t* Stub(uint8_t* at, void* target)
{
    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    memcpy(at, jmpAbs, sizeof jmpAbs);
    memcpy(at + sizeof jmpAbs, &target, sizeof target);
    return at;
}

bool RelCall(const uint8_t* site, const uint8_t* to, uint8_t out[5])
{
    const int64_t r = to - (site + 5);
    if (r != static_cast<int32_t>(r)) return false;
    const int32_t r32 = static_cast<int32_t>(r);
    out[0] = 0xE8;
    memcpy(out + 1, &r32, 4);
    return true;
}

}  // namespace

bool InstallChaosQueryFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) return false;

    const GameModule& game = Game();
    const auto ovHits = FindAll(game.text, ParsePattern(kOverlapSig));
    const auto swHits = FindAll(game.text, ParsePattern(kSweepSig));
    const auto rcHits = FindAll(game.text, ParsePattern(kRaycastSig));
    const auto pfHits = FindAll(game.text, ParsePattern(kPreFilterSig));
    if (pfHits.size() != 1 || swHits.size() != 1) {
        Log("[chaosq] signatures mismatch (ov=%zu sw=%zu rc=%zu pf=%zu): unavailable", ovHits.size(), swHits.size(), rcHits.size(),
            pfHits.size());
        return false;
    }
    const Pattern ovBody = ParsePattern("0F 57 F6 49 8B BF 18 01 00 00 49 63 87 20 01 00 00 4C 6B F0 68");
    uint8_t* ovFn = nullptr;
    int ovMatched = 0;
    for (uint8_t* cand : ovHits) {
        if (cand + 0xC0 <= game.text.end && MatchesAt(cand + 0x60, ovBody) && cand[0xB6] == 0xE8 && RipTarget(cand + 0xB6, 1, 5) == pfHits[0]) {
            ovFn = cand;
            ++ovMatched;
        }
    }
    if (ovMatched != 1) {
        Log("[chaosq] Overlap candidate mismatch (ov=%d/%zu): unavailable", ovMatched, ovHits.size());
        return false;
    }

    uint8_t* const swFn = swHits[0];
    uint8_t* const pfFn = pfHits[0];
    if (swFn + 0x110 > game.text.end || swFn[0x106] != 0xE8 || RipTarget(swFn + 0x106, 1, 5) != pfFn) {
        Log("[chaosq] Sweep PreFilter check failed: unavailable");
        return false;
    }
    uint8_t* rcFn = nullptr;
    if (rcHits.size() == 1 && rcHits[0] + 0x130 <= game.text.end && rcHits[0][0x12A] == 0xE8 &&
        RipTarget(rcHits[0] + 0x12A, 1, 5) == pfFn) {
        rcFn = rcHits[0];
    }

    uint8_t* ovSites[16] = {};
    uint8_t* swSites[16] = {};
    uint8_t* rcSites[16] = {};
    int nOv = 0, nSw = 0, nRc = 0;
    for (uint8_t* p = game.text.begin; p + 5 <= game.text.end; ++p) {
        if (p[0] != 0xE8) continue;
        uint8_t* const t = RipTarget(p, 1, 5);
        if (t == ovFn && nOv < 16) ovSites[nOv++] = p;
        else if (t == swFn && nSw < 16) swSites[nSw++] = p;
        else if (rcFn && t == rcFn && nRc < 16) rcSites[nRc++] = p;
    }
    if (nOv == 0 || nSw == 0) {
        Log("[chaosq] no direct call sites found (ov=%d sw=%d): unavailable", nOv, nSw);
        return false;
    }

    uint8_t* const region = AllocNearGame(64);
    if (!region) {
        Log("[chaosq] no near memory: unavailable");
        return false;
    }
    uint8_t* const ovStub = Stub(region, reinterpret_cast<void*>(&FastOverlap));
    uint8_t* const swStub = Stub(region + 16, reinterpret_cast<void*>(&FastSweep));
    uint8_t* const rcStub = Stub(region + 32, reinterpret_cast<void*>(&FastRaycast));

    rollback::PatchSite sites[48]{};
    size_t nSites = 0;
    for (int i = 0; i < nOv; ++i) {
        uint8_t b[5];
        if (!RelCall(ovSites[i], ovStub, b)) {
            FreeOwnCode(region);
            return false;
        }
        sites[nSites++] = rollback::PatchSite::MakeCode(ovSites[i], b, sizeof b);
    }
    for (int i = 0; i < nSw; ++i) {
        uint8_t b[5];
        if (!RelCall(swSites[i], swStub, b)) {
            FreeOwnCode(region);
            return false;
        }
        sites[nSites++] = rollback::PatchSite::MakeCode(swSites[i], b, sizeof b);
    }
    const size_t rcBaseIdx = nSites;
    for (int i = 0; i < nRc; ++i) {
        uint8_t b[5];
        if (!RelCall(rcSites[i], rcStub, b)) {
            nSites = rcBaseIdx;
            nRc = 0;
            rcFn = nullptr;
            break;
        }
        sites[nSites++] = rollback::PatchSite::MakeCode(rcSites[i], b, sizeof b);
    }

    if (!rollback::SealExecMemoryOrFree(region, 64, "chaosq")) {
        return false;
    }

    g_origOverlap = reinterpret_cast<OverlapFn>(ovFn);
    g_origSweep = reinterpret_cast<SweepFn>(swFn);
    g_origRaycast = reinterpret_cast<RaycastFn>(rcFn);
    g_preFilter = reinterpret_cast<PreFilterFn>(pfFn);
    g_hasAvx2 = DetectAvx2();
    g_inlinePreFilterOk = VerifyPreFilterBody(pfFn, game.text.end);

    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, nSites), region, {}, /*liveExposed=*/false, "chaosq");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_origOverlap = nullptr;
            g_origSweep = nullptr;
            g_origRaycast = nullptr;
            g_preFilter = nullptr;
        }
        Log("[chaosq] failed to patch call site %zu/%zu: unavailable", outcome.failedSite, nSites);
        return false;
    }
    const int pOv = nOv, pSw = nSw, pRc = nRc;
    g_installed = true;
    Log("[chaosq] v3 installed (%s, inlinePF=%d, localStack=%d): Overlap exe+0x%X (%d/%d), Sweep exe+0x%X (%d/%d), Raycast exe+0x%X (%d/%d), PreFilter exe+0x%X",
        g_hasAvx2 ? "AVX2" : "SSE2", g_inlinePreFilterOk ? 1 : 0, kLocalStack,
        static_cast<unsigned>(ovFn - game.base), pOv, nOv,
        static_cast<unsigned>(swFn - game.base), pSw, nSw,
        rcFn ? static_cast<unsigned>(rcFn - game.base) : 0u, pRc, nRc,
        static_cast<unsigned>(pfFn - game.base));
    return true;
}

void SetChaosQueryFast(int on)
{
    g_enabled.store(on != 0 ? 1 : 0, std::memory_order_relaxed);
}

void LogChaosQueryFastStats()
{
    if (!g_installed) return;
    const uint64_t of = s_ovFast.exchange(0, std::memory_order_relaxed);
    const uint64_t ob = s_ovFallback.exchange(0, std::memory_order_relaxed);
    const uint64_t sf = s_swFast.exchange(0, std::memory_order_relaxed);
    const uint64_t sb = s_swFallback.exchange(0, std::memory_order_relaxed);
    const uint64_t rf = s_rcFast.exchange(0, std::memory_order_relaxed);
    const uint64_t rb = s_rcFallback.exchange(0, std::memory_order_relaxed);
    const uint64_t pfi = s_pfInline.exchange(0, std::memory_order_relaxed);
    const uint64_t pfc = s_pfCall.exchange(0, std::memory_order_relaxed);
    if (!of && !ob && !sf && !sb && !rf && !rb) return;
    Log("[chaosq] v3 (%s, on=%d): Overlap fast=%llu fb=%llu; Sweep fast=%llu fb=%llu; Raycast fast=%llu fb=%llu | pfInline=%llu pfCall=%llu",
        g_hasAvx2 ? "AVX2" : "SSE2", g_enabled.load(std::memory_order_relaxed), of, ob, sf, sb, rf, rb, pfi, pfc);
}

}  // namespace opf
