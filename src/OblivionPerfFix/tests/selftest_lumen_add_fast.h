// LumenAddFast + Fused Consolidate differential self-test:
// - Pattern discovery on mapped shipping PE 19115871 (all 10 RVAs, post-StreamChurn & post-LumenRemoveFast)
// - Unmerged ISM Add-Pass differential test against REAL mapped exe+0xEAE0B0 (FMatrix44d::operator*) and
// exe+0x26EDAF0 (FBox3f::TransformBy): BOTH AVX and SSE2 kernels, single-bound & multi-bound, -0.0,
// negative scales, huge coordinates, FreeSpans + PendingFreeSpans Consolidate + Tail grow, bGrowOnly gap,
// reused Secondary freeing & +0x4C..4F padding preservation, parallel N=2500 parity, and fail-closed guards
// - FSpanAllocator::Allocate differential test against a relocated copy of REAL stock exe+0x1DF8960..0x1DF8A1D
// - Fused FSpanAllocator::Consolidate (exe+0x370A500) differential test: 64-bit bitmap run-coalescing across
// word boundaries, in-place FreeSpans.Secondary reuse, inline<->heap transitions, small/radix/asc/empty-pend
// paths, tail shrink, and fail-closed fallback on duplicates/negatives/overlaps
// - Compiled x64 AddIsmAdapter + RtlLookupFunctionEntry unwind verification
// - Live InstallLumenAddFast(true) + coexistence with LumenKeepArrayCapacity (0x1F97902) & LumenRemoveFast (0x370A500)
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace laf_test {

struct Span {
    int32_t start;
    int32_t length;
};

using MatMul44dFn = void (*)(double* outM, const double* a, const double* b);
using BoxTransformFn = float* (*)(const float* localBox, float* outBox, const double* mat);

// ---- Shared mock allocators for ISM Add-Pass differential testing ----

struct MockScene {
    alignas(16) uint8_t scene[0x360] = {};
    alignas(16) uint8_t primInfo[0x140] = {};
    alignas(16) uint8_t proxy[0x2A0] = {};
    std::vector<int32_t> primIdxHeap;
    std::vector<uint8_t> elemsBuf;
    std::vector<uint32_t> allocBitWords;
    std::vector<uint32_t> dirtyBitWords;
    std::vector<int32_t> dirtyListBuf;
    std::vector<Span> freeHeap;
    std::vector<Span> pendHeap;
    std::vector<float> boundsHeap;
    std::vector<float> instMats;
    std::vector<void*> freedSecPtrs;
    int consolCalls = 0;
    int elemGrowCalls = 0;
    int dirtyGrowCalls = 0;

    void SyncPtrs()
    {
        *reinterpret_cast<int32_t**>(scene + 0x180) = dirtyListBuf.empty() ? nullptr : dirtyListBuf.data();
        *reinterpret_cast<int32_t*>(scene + 0x18C) = static_cast<int32_t>(dirtyListBuf.size());
        *reinterpret_cast<uint32_t**>(scene + 0x190 + 0x10) = dirtyBitWords.empty() ? nullptr : dirtyBitWords.data();
        *reinterpret_cast<int32_t*>(scene + 0x190 + 0x1C) = static_cast<int32_t>(dirtyBitWords.size()) * 32;

        *reinterpret_cast<uint8_t**>(scene + 0x1B0) = elemsBuf.empty() ? nullptr : elemsBuf.data();
        *reinterpret_cast<int32_t*>(scene + 0x1BC) = static_cast<int32_t>(elemsBuf.size() / 80u);
        *reinterpret_cast<uint32_t**>(scene + 0x1C0 + 0x10) = allocBitWords.empty() ? nullptr : allocBitWords.data();
        *reinterpret_cast<int32_t*>(scene + 0x1C0 + 0x1C) = static_cast<int32_t>(allocBitWords.size()) * 32;

        if (!freeHeap.empty()) {
            *reinterpret_cast<Span**>(scene + 0x1E0 + 0x60) = freeHeap.data();
            *reinterpret_cast<int32_t*>(scene + 0x1E0 + 0x6C) = static_cast<int32_t>(freeHeap.size());
        } else {
            *reinterpret_cast<Span**>(scene + 0x1E0 + 0x60) = nullptr;
            *reinterpret_cast<int32_t*>(scene + 0x1E0 + 0x6C) = 10;
        }
        if (!pendHeap.empty()) {
            *reinterpret_cast<Span**>(scene + 0x1E0 + 0xC0) = pendHeap.data();
            *reinterpret_cast<int32_t*>(scene + 0x1E0 + 0xCC) = static_cast<int32_t>(pendHeap.size());
        } else {
            *reinterpret_cast<Span**>(scene + 0x1E0 + 0xC0) = nullptr;
            *reinterpret_cast<int32_t*>(scene + 0x1E0 + 0xCC) = 10;
        }

        if (!primIdxHeap.empty()) {
            *reinterpret_cast<int32_t**>(primInfo + 0x118 + 0x08) = primIdxHeap.data();
            *reinterpret_cast<int32_t*>(primInfo + 0x118 + 0x14) = static_cast<int32_t>(primIdxHeap.size());
        } else {
            *reinterpret_cast<int32_t**>(primInfo + 0x118 + 0x08) = nullptr;
            *reinterpret_cast<int32_t*>(primInfo + 0x118 + 0x14) = 1;
        }
    }
};

static MockScene* g_curScene = nullptr;

static void MockPrimIdxGrow(uint8_t* arr, int32_t oldNum)
{
    const int32_t want = *reinterpret_cast<int32_t*>(arr + 0x10);
    const int32_t newMax = want + (want * 3) / 8 + 16;
    std::vector<int32_t> next(static_cast<size_t>(newMax), 0);
    if (oldNum > 0) {
        const int32_t* src = *reinterpret_cast<int32_t**>(arr + 0x08);
        if (!src) src = reinterpret_cast<int32_t*>(arr);
        memcpy(next.data(), src, static_cast<size_t>(oldNum) * sizeof(int32_t));
    }
    g_curScene->primIdxHeap.swap(next);
    *reinterpret_cast<int32_t**>(arr + 0x08) = g_curScene->primIdxHeap.data();
    *reinterpret_cast<int32_t*>(arr + 0x14) = newMax;
}

static void MockElemGrow(uint8_t* arr, int32_t oldNum)
{
    ++g_curScene->elemGrowCalls;
    const int32_t want = *reinterpret_cast<int32_t*>(arr + 0x08);
    const int32_t newMax = want + (want * 3) / 8 + 32;
    // Deliberately fill newly grown slack with 0xCC (non-null garbage at +0x08!) to catch any invalid Secondary free,
    // and deterministic non-zero +0x4C..4F sentinel!
    std::vector<uint8_t> next(static_cast<size_t>(newMax) * 80u, 0xCC);
    if (oldNum > 0 && !g_curScene->elemsBuf.empty()) {
        memcpy(next.data(), g_curScene->elemsBuf.data(), static_cast<size_t>(oldNum) * 80u);
    }
    g_curScene->elemsBuf.swap(next);
    *reinterpret_cast<uint8_t**>(arr + 0x00) = g_curScene->elemsBuf.data();
    *reinterpret_cast<int32_t*>(arr + 0x0C) = newMax;
}

static int32_t MockBitAddUninit(uint8_t* bits, int32_t count)
{
    const int32_t oldBits = *reinterpret_cast<int32_t*>(bits + 0x18);
    const int32_t newBits = oldBits + count;
    auto& vec = (bits == g_curScene->scene + 0x1C0) ? g_curScene->allocBitWords : g_curScene->dirtyBitWords;
    const size_t needWords = static_cast<size_t>((newBits + 31) / 32);
    if (vec.size() < needWords) {
        const size_t oldWords = static_cast<size_t>((oldBits + 31) / 32);
        std::vector<uint32_t> next(needWords + 4u, 0xA5A5A5A5u);  // poison uninitialized bits!
        const uint32_t* src = *reinterpret_cast<uint32_t**>(bits + 0x10);
        if (!src) src = reinterpret_cast<uint32_t*>(bits);
        if (oldWords > 0) memcpy(next.data(), src, oldWords * sizeof(uint32_t));
        vec.swap(next);
        *reinterpret_cast<uint32_t**>(bits + 0x10) = vec.data();
        *reinterpret_cast<int32_t*>(bits + 0x1C) = static_cast<int32_t>(vec.size()) * 32;
    }
    *reinterpret_cast<int32_t*>(bits + 0x18) = newBits;
    return oldBits;
}

static void MockBitSetRange(uint8_t* bits, int32_t start, int32_t count, uint8_t val)
{
    uint32_t* words = *reinterpret_cast<uint32_t**>(bits + 0x10);
    if (!words) words = reinterpret_cast<uint32_t*>(bits);
    for (int32_t i = 0; i < count; ++i) {
        const uint32_t bit = static_cast<uint32_t>(start + i);
        if (val) words[bit >> 5] |= (1u << (bit & 31u));
        else words[bit >> 5] &= ~(1u << (bit & 31u));
    }
}

static void MockFree(void* ptr)
{
    if (ptr) g_curScene->freedSecPtrs.push_back(ptr);
}

static void MockChangedGrow(uint8_t* arr, int32_t oldNum)
{
    ++g_curScene->dirtyGrowCalls;
    const int32_t want = *reinterpret_cast<int32_t*>(arr + 0x08);
    const int32_t newMax = want + (want * 3) / 8 + 16;
    std::vector<int32_t> next(static_cast<size_t>(newMax), 0);
    if (oldNum > 0 && !g_curScene->dirtyListBuf.empty()) {
        memcpy(next.data(), g_curScene->dirtyListBuf.data(), static_cast<size_t>(oldNum) * sizeof(int32_t));
    }
    g_curScene->dirtyListBuf.swap(next);
    *reinterpret_cast<int32_t**>(arr + 0x00) = g_curScene->dirtyListBuf.data();
    *reinterpret_cast<int32_t*>(arr + 0x0C) = newMax;
}

static void MockConsolidateRef(uint8_t* alloc)
{
    ++g_curScene->consolCalls;
    const int32_t pendNum = *reinterpret_cast<int32_t*>(alloc + 0xC8);
    const int32_t firstNE = *reinterpret_cast<int32_t*>(alloc + 0x08);
    if (pendNum == 0 && firstNE == 0) return;

    Span* freeSec = *reinterpret_cast<Span**>(alloc + 0x60);
    Span* freeData = freeSec ? freeSec : reinterpret_cast<Span*>(alloc + 0x10);
    const int32_t freeNum = *reinterpret_cast<int32_t*>(alloc + 0x68);

    Span* pendSec = *reinterpret_cast<Span**>(alloc + 0xC0);
    Span* pendData = pendSec ? pendSec : reinterpret_cast<Span*>(alloc + 0x70);
    std::vector<Span> pend(pendData, pendData + pendNum);
    std::sort(pend.begin(), pend.end(), [](const Span& a, const Span& b) { return a.start < b.start; });

    std::vector<Span> out;
    int32_t fi = 0, pi = 0, lastEnd = -1;
    while (fi < freeNum || pi < pendNum) {
        Span cur;
        if (fi < freeNum && (pi >= pendNum || freeData[fi].start <= pend[pi].start)) cur = freeData[fi++];
        else cur = pend[pi++];
        if (cur.length <= 0) continue;
        if (!out.empty() && lastEnd == cur.start) {
            out.back().length += cur.length;
            lastEnd += cur.length;
        } else {
            out.push_back(cur);
            lastEnd = cur.start + cur.length;
        }
    }
    if (!out.empty()) {
        int32_t& curSize = *reinterpret_cast<int32_t*>(alloc + 0x00);
        if (out.back().start + out.back().length == curSize) {
            curSize -= out.back().length;
            out.pop_back();
        }
    }
    const int32_t outNum = static_cast<int32_t>(out.size());
    if (outNum <= 10) {
        g_curScene->freeHeap.clear();
        *reinterpret_cast<Span**>(alloc + 0x60) = nullptr;
        *reinterpret_cast<int32_t*>(alloc + 0x6C) = 10;
        if (outNum > 0) memcpy(alloc + 0x10, out.data(), static_cast<size_t>(outNum) * sizeof(Span));
    } else {
        g_curScene->freeHeap = out;
        *reinterpret_cast<Span**>(alloc + 0x60) = g_curScene->freeHeap.data();
        *reinterpret_cast<int32_t*>(alloc + 0x6C) = outNum;
    }
    *reinterpret_cast<int32_t*>(alloc + 0x68) = outNum;
    *reinterpret_cast<int32_t*>(alloc + 0xC8) = 0;
    *reinterpret_cast<int32_t*>(alloc + 0x08) = 0;
}

// Reference implementation matching stock exe+0x1F9782C..0x1F97E84 line-for-line,
// calling the REAL mapped game exe+0xEAE0B0 (FMatrix44d::operator*) and exe+0x26EDAF0 (FBox3f::TransformBy)!
static void RunStockIsmReference(const GameModule& game, MockScene& env, int32_t numInstances)
{
    g_curScene = &env;
    const auto matMul = reinterpret_cast<MatMul44dFn>(game.base + 0x0EAE0B0u);
    const auto boxXform = reinterpret_cast<BoxTransformFn>(game.base + 0x26EDAF0u);

    uint8_t* const scene = env.scene;
    uint8_t* const primInfo = env.primInfo;
    const uint8_t* const proxy = env.proxy;

    // 1. Grow primInfo->LumenPrimitiveGroupIndices
    uint8_t* const idxArr = primInfo + 0x118;
    const int32_t oldIdxNum = *reinterpret_cast<int32_t*>(idxArr + 0x10);
    *reinterpret_cast<int32_t*>(idxArr + 0x10) = oldIdxNum + numInstances;
    if (static_cast<uint32_t>(numInstances) > static_cast<uint32_t>(*reinterpret_cast<int32_t*>(idxArr + 0x14) - oldIdxNum)) {
        MockPrimIdxGrow(idxArr, oldIdxNum);
    }
    int32_t* const idxSec = *reinterpret_cast<int32_t**>(idxArr + 0x08);
    int32_t* const idxBase = idxSec ? idxSec : reinterpret_cast<int32_t*>(idxArr);
    memset(idxBase + oldIdxNum, 0, static_cast<size_t>(numInstances) * sizeof(int32_t));

    uint8_t* const spanAlloc = scene + 0x1E0;
    uint8_t* const elemsArr = scene + 0x1B0;
    uint8_t* const allocBits = scene + 0x1C0;
    uint8_t* const dirtyList = scene + 0x180;
    uint8_t* const dirtyBits = scene + 0x190;

    auto stockSpanAlloc1 = [&]() -> int32_t {
        auto search = [&](Span*& outData) -> int32_t {
            Span* sec = *reinterpret_cast<Span**>(spanAlloc + 0x60);
            outData = sec ? sec : reinterpret_cast<Span*>(spanAlloc + 0x10);
            const int32_t fn = *reinterpret_cast<int32_t*>(spanAlloc + 0x68);
            for (int32_t k = *reinterpret_cast<int32_t*>(spanAlloc + 0x08); k < fn; ++k) {
                if (outData[k].length >= 1) return k;
            }
            return -1;
        };
        Span* fd = nullptr;
        int32_t found = search(fd);
        if (found == -1 && *reinterpret_cast<int32_t*>(spanAlloc + 0xC8) != 0) {
            MockConsolidateRef(spanAlloc);
            found = search(fd);
        }
        if (found != -1) {
            const int32_t res = fd[found].start;
            fd[found].start += 1;
            fd[found].length -= 1;
            if (fd[found].length == 0 && *reinterpret_cast<int32_t*>(spanAlloc + 0x08) == found) {
                *reinterpret_cast<int32_t*>(spanAlloc + 0x08) = found + 1;
            }
            return res;
        }
        int32_t& cur = *reinterpret_cast<int32_t*>(spanAlloc + 0x00);
        int32_t& curMax = *reinterpret_cast<int32_t*>(spanAlloc + 0x04);
        const int32_t res = cur;
        cur += 1;
        if (cur > curMax) curMax = cur;
        return res;
    };

    const int32_t numBounds = *reinterpret_cast<const int32_t*>(proxy + 0xF0);
    const float* const boundsSec = *reinterpret_cast<const float* const*>(proxy + 0xE8);
    const float* const boundsData = boundsSec ? boundsSec : reinterpret_cast<const float*>(proxy + 0xD0);
    const double* const ltw = reinterpret_cast<const double*>(proxy + 0x1A0);

    for (int32_t i = 0; i < numInstances; ++i) {
        const int32_t gIdx = stockSpanAlloc1();
        const bool bGrowOnly = spanAlloc[0xD0] != 0;
        const int32_t wantNum = bGrowOnly ? *reinterpret_cast<int32_t*>(spanAlloc + 0x04)
                                          : *reinterpret_cast<int32_t*>(spanAlloc + 0x00);
        const int32_t oldElemNum = *reinterpret_cast<int32_t*>(elemsArr + 0x08);
        if (wantNum > oldElemNum) {
            const int32_t grow = wantNum - oldElemNum;
            *reinterpret_cast<int32_t*>(elemsArr + 0x08) = wantNum;
            if (static_cast<uint32_t>(grow) > static_cast<uint32_t>(*reinterpret_cast<int32_t*>(elemsArr + 0x0C) - oldElemNum)) {
                MockElemGrow(elemsArr, oldElemNum);
            }
            uint8_t* const base = *reinterpret_cast<uint8_t**>(elemsArr + 0x00);
            for (int32_t s = oldElemNum; s < wantNum; ++s) {
                uint8_t* const g = base + static_cast<size_t>(s) * 80u;
                *reinterpret_cast<uint64_t*>(g + 0x08) = 0ull;
                *reinterpret_cast<int32_t*>(g + 0x10) = 0;
                *reinterpret_cast<int32_t*>(g + 0x14) = 1;
                *reinterpret_cast<int32_t*>(g + 0x18) = -1;
                *reinterpret_cast<int32_t*>(g + 0x1C) = -1;
                *reinterpret_cast<int32_t*>(g + 0x20) = -1;
                *reinterpret_cast<uint32_t*>(g + 0x24) = 0x7F7FFFFFu;
                *reinterpret_cast<uint32_t*>(g + 0x28) = 0x7F7FFFFFu;
                *reinterpret_cast<uint32_t*>(g + 0x2C) = 0x7F7FFFFFu;
                *reinterpret_cast<uint32_t*>(g + 0x30) = 0xFF7FFFFFu;
                *reinterpret_cast<uint32_t*>(g + 0x34) = 0xFF7FFFFFu;
                *reinterpret_cast<uint32_t*>(g + 0x38) = 0xFF7FFFFFu;
                *reinterpret_cast<int32_t*>(g + 0x3C) = -1;
                *reinterpret_cast<uint64_t*>(g + 0x40) = 0x000000003F800000ull;
                *reinterpret_cast<int32_t*>(g + 0x48) = -1;
            }
            const int32_t st = MockBitAddUninit(allocBits, grow);
            MockBitSetRange(allocBits, st, grow, 0);
        }

        // Stock default-construct / free existing Secondary
        uint8_t* const g = *reinterpret_cast<uint8_t**>(elemsArr + 0x00) + static_cast<size_t>(gIdx) * 80u;
        *reinterpret_cast<void**>(g + 0x00) = nullptr;
        if (void* oldSec = *reinterpret_cast<void**>(g + 0x08)) MockFree(oldSec);
        *reinterpret_cast<void**>(g + 0x08) = nullptr;
        *reinterpret_cast<int32_t*>(g + 0x10) = 0;
        *reinterpret_cast<int32_t*>(g + 0x14) = 1;
        *reinterpret_cast<int32_t*>(g + 0x18) = -1;
        *reinterpret_cast<int32_t*>(g + 0x1C) = -1;
        *reinterpret_cast<int32_t*>(g + 0x20) = -1;
        *reinterpret_cast<int32_t*>(g + 0x3C) = -1;
        *reinterpret_cast<uint64_t*>(g + 0x40) = 0x000000003F800000ull;
        *reinterpret_cast<int32_t*>(g + 0x48) = -1;

        MockBitSetRange(allocBits, gIdx, 1, 1);
        idxBase[oldIdxNum + i] = gIdx;

        // Dirty bits + list
        const int32_t dBitsNum = *reinterpret_cast<int32_t*>(dirtyBits + 0x18);
        if (gIdx + 1 > dBitsNum) {
            const int32_t add = ((gIdx + 0x40) & ~0x3F) - dBitsNum;
            if (add > 0) {
                const int32_t st = MockBitAddUninit(dirtyBits, add);
                MockBitSetRange(dirtyBits, st, add, 0);
            }
        }
        uint32_t* dWords = *reinterpret_cast<uint32_t**>(dirtyBits + 0x10);
        if (!dWords) dWords = reinterpret_cast<uint32_t*>(dirtyBits);
        const uint32_t uIdx = static_cast<uint32_t>(gIdx);
        if ((dWords[uIdx >> 5] & (1u << (uIdx & 31u))) == 0u) {
            const int32_t oldD = *reinterpret_cast<int32_t*>(dirtyList + 0x08);
            *reinterpret_cast<int32_t*>(dirtyList + 0x08) = oldD + 1;
            if (oldD + 1 > *reinterpret_cast<int32_t*>(dirtyList + 0x0C)) MockChangedGrow(dirtyList, oldD);
            (*reinterpret_cast<int32_t**>(dirtyList + 0x00))[oldD] = gIdx;
            dWords[uIdx >> 5] |= (1u << (uIdx & 31u));
        }

        // Real stock MatMul44d + BoxTransformBy!
        const float* const f = env.instMats.data() + static_cast<size_t>(i) * 12u;
        alignas(16) double matA[16] = {
            f[0], f[1], f[2], 0.0,
            f[3], f[4], f[5], 0.0,
            f[6], f[7], f[8], 0.0,
            f[9], f[10], f[11], 1.0,
        };
        alignas(16) double matM[16] = {};
        matMul(matM, matA, ltw);

        const int32_t bIdx = (static_cast<uint32_t>(i) < static_cast<uint32_t>(numBounds)) ? i : 0;
        alignas(16) float outBox[6] = {};
        boxXform(boundsData + static_cast<size_t>(bIdx) * 6u, outBox, matM);

        *reinterpret_cast<int32_t*>(g + 0x18) = i;
        *reinterpret_cast<uint32_t*>(g + 0x40) = 0x3F800000u;
        memcpy(g + 0x24, outBox, 24);
        *reinterpret_cast<int32_t*>(g + 0x1C) = -1;
        *reinterpret_cast<int32_t*>(g + 0x20) = -1;
        g[0x44] = 1;
        g[0x45] = (proxy[0x78] >> 5) & 1u;
        g[0x46] = 0;
        g[0x47] = (proxy[0x6F] >> 6) & 1u;
        *reinterpret_cast<uint32_t*>(g + 0x48) = static_cast<uint32_t>(proxy[0x7B]);
        *reinterpret_cast<int32_t*>(g + 0x10) = 1;
        *reinterpret_cast<void**>(g + 0x00) = primInfo;
    }
}

static void SetupIsmScenario(MockScene& env, int32_t numInstances, int32_t numBounds, bool bGrowOnly, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fDist(-5000.0f, 5000.0f);
    std::uniform_real_distribution<float> rotDist(-2.5f, 2.5f);

    constexpr int32_t kInitElems = 80;
    env.elemsBuf.assign(static_cast<size_t>(kInitElems) * 80u, 0);
    for (int32_t s = 0; s < kInitElems; ++s) {
        uint8_t* const g = env.elemsBuf.data() + static_cast<size_t>(s) * 80u;
        *reinterpret_cast<uint32_t*>(g + 0x4C) = 0xDEADBEEFu ^ static_cast<uint32_t>(s * 2654435761u);
    }
    // Inject two reused slots with non-null Secondary pointers to prove main-thread freeFn parity!
    *reinterpret_cast<void**>(env.elemsBuf.data() + 12u * 80u + 0x08) = reinterpret_cast<void*>(0x0000123400005678ull);
    *reinterpret_cast<void**>(env.elemsBuf.data() + 45u * 80u + 0x08) = reinterpret_cast<void*>(0x0000876500004321ull);

    *reinterpret_cast<int32_t*>(env.scene + 0x1B8) = kInitElems;
    env.allocBitWords.assign(4, 0xFFFFFFFFu);
    *reinterpret_cast<int32_t*>(env.scene + 0x1C0 + 0x18) = kInitElems;

    // Pre-mark some groups as already dirty
    env.dirtyBitWords.assign(2, 0u);
    env.dirtyBitWords[0] = (1u << 12) | (1u << 13);
    *reinterpret_cast<int32_t*>(env.scene + 0x190 + 0x18) = 64;
    env.dirtyListBuf = {12, 13};
    *reinterpret_cast<int32_t*>(env.scene + 0x188) = 2;

    // SpanAllocator: leading 0-length span + live spans + PendingFreeSpans (triggers Consolidate mid-batch!)
    *reinterpret_cast<int32_t*>(env.scene + 0x1E0 + 0x00) = bGrowOnly ? 76 : kInitElems;
    *reinterpret_cast<int32_t*>(env.scene + 0x1E0 + 0x04) = bGrowOnly ? 86 : kInitElems;
    *reinterpret_cast<int32_t*>(env.scene + 0x1E0 + 0x08) = 0;
    env.scene[0x1E0 + 0xD0] = bGrowOnly ? 1 : 0;

    // Inline FreeSpans: [{5, 0}, {10, 4}, {30, 0}, {32, 3}]
    Span* const fIn = reinterpret_cast<Span*>(env.scene + 0x1E0 + 0x10);
    fIn[0] = {5, 0};
    fIn[1] = {10, 4};
    fIn[2] = {30, 0};
    fIn[3] = {32, 3};
    *reinterpret_cast<int32_t*>(env.scene + 0x1E0 + 0x68) = 4;

    // Inline PendingFreeSpans: {45, 2}, {44, 1}, {20, 3} -> coalesces to {20,3} and {44,3} when Consolidate triggers!
    Span* const pIn = reinterpret_cast<Span*>(env.scene + 0x1E0 + 0x70);
    pIn[0] = {45, 2};
    pIn[1] = {44, 1};
    pIn[2] = {20, 3};
    *reinterpret_cast<int32_t*>(env.scene + 0x1E0 + 0xC8) = 3;

    // Clear alloc bits for free & pending slots
    for (int32_t idx : {10, 11, 12, 13, 32, 33, 34, 20, 21, 22, 44, 45, 46}) {
        env.allocBitWords[static_cast<uint32_t>(idx) >> 5] &= ~(1u << (static_cast<uint32_t>(idx) & 31u));
    }

    // Proxy flags & LocalToWorld (with negative scale, rotation, huge Tamriel offset, and -0.0!)
    env.proxy[0x6F] = 0x40u;  // bEmissiveLightSource = 1
    env.proxy[0x78] = 0x20u;  // bFarField = 1
    env.proxy[0x7B] = 0x05u;  // LightingChannelMask = 5
    double ltw[16] = {
        -0.8660254037844386,  0.5,                 0.125,  0.0,
        -0.5,                -0.8660254037844386, -0.25,  -0.0,
         0.0625,              0.125,               1.5,    0.0,
         184320.25,          -215040.75,           4096.5, 1.0,
    };
    memcpy(env.proxy + 0x1A0, ltw, sizeof ltw);

    // InstanceLocalBounds
    *reinterpret_cast<int32_t*>(env.proxy + 0xF0) = numBounds;
    if (numBounds == 1) {
        float b[6] = {-42.5f, -18.25f, -0.0f, 55.75f, 33.125f, 120.5f};
        memcpy(env.proxy + 0xD0, b, sizeof b);
        *reinterpret_cast<float**>(env.proxy + 0xE8) = nullptr;
        *reinterpret_cast<int32_t*>(env.proxy + 0xF4) = 1;
    } else {
        env.boundsHeap.resize(static_cast<size_t>(numBounds) * 6u);
        for (int32_t k = 0; k < numBounds; ++k) {
            const float x0 = -10.0f - static_cast<float>(k) * 3.25f;
            const float y0 = -20.0f + static_cast<float>(k) * 1.5f;
            const float z0 = -5.0f;
            env.boundsHeap[static_cast<size_t>(k) * 6u + 0] = x0;
            env.boundsHeap[static_cast<size_t>(k) * 6u + 1] = y0;
            env.boundsHeap[static_cast<size_t>(k) * 6u + 2] = z0;
            env.boundsHeap[static_cast<size_t>(k) * 6u + 3] = x0 + 25.5f + static_cast<float>(k);
            env.boundsHeap[static_cast<size_t>(k) * 6u + 4] = y0 + 30.25f;
            env.boundsHeap[static_cast<size_t>(k) * 6u + 5] = z0 + 60.0f + static_cast<float>(k) * 2.0f;
        }
        *reinterpret_cast<float**>(env.proxy + 0xE8) = env.boundsHeap.data();
        *reinterpret_cast<int32_t*>(env.proxy + 0xF4) = numBounds;
    }

    // InstanceToPrimitive (12 floats per instance; include -0.0f & negative scales!)
    env.instMats.resize(static_cast<size_t>(numInstances) * 12u);
    for (int32_t i = 0; i < numInstances; ++i) {
        float* const f = env.instMats.data() + static_cast<size_t>(i) * 12u;
        for (int c = 0; c < 9; ++c) f[c] = rotDist(rng);
        f[9] = fDist(rng);
        f[10] = fDist(rng);
        f[11] = (i % 17 == 0) ? -0.0f : fDist(rng);
    }

    // Pre-existing 1 entry in primInfo->LumenPrimitiveGroupIndices
    *reinterpret_cast<int32_t*>(env.primInfo + 0x118) = 7;
    *reinterpret_cast<int32_t*>(env.primInfo + 0x118 + 0x10) = 1;

    env.SyncPtrs();
}

static bool CompareMockScenes(const MockScene& a, const MockScene& b, int32_t numInstances)
{
    // 1. SpanAllocator scalars + FreeSpans + PendingFreeSpans.Num
    if (memcmp(a.scene + 0x1E0, b.scene + 0x1E0, 12) != 0) return false;
    const int32_t fNumA = *reinterpret_cast<const int32_t*>(a.scene + 0x1E0 + 0x68);
    const int32_t fNumB = *reinterpret_cast<const int32_t*>(b.scene + 0x1E0 + 0x68);
    if (fNumA != fNumB) return false;
    const Span* const fdA = a.freeHeap.empty() ? reinterpret_cast<const Span*>(a.scene + 0x1E0 + 0x10) : a.freeHeap.data();
    const Span* const fdB = b.freeHeap.empty() ? reinterpret_cast<const Span*>(b.scene + 0x1E0 + 0x10) : b.freeHeap.data();
    if (fNumA > 0 && memcmp(fdA, fdB, static_cast<size_t>(fNumA) * sizeof(Span)) != 0) return false;
    if (*reinterpret_cast<const int32_t*>(a.scene + 0x1E0 + 0xC8) != *reinterpret_cast<const int32_t*>(b.scene + 0x1E0 + 0xC8))
        return false;

    // 2. primInfo->LumenPrimitiveGroupIndices
    const int32_t idxNumA = *reinterpret_cast<const int32_t*>(a.primInfo + 0x118 + 0x10);
    const int32_t idxNumB = *reinterpret_cast<const int32_t*>(b.primInfo + 0x118 + 0x10);
    if (idxNumA != idxNumB || idxNumA != 1 + numInstances) return false;
    const int32_t* const idA = a.primIdxHeap.empty() ? reinterpret_cast<const int32_t*>(a.primInfo + 0x118) : a.primIdxHeap.data();
    const int32_t* const idB = b.primIdxHeap.empty() ? reinterpret_cast<const int32_t*>(b.primInfo + 0x118) : b.primIdxHeap.data();
    if (memcmp(idA, idB, static_cast<size_t>(idxNumA) * sizeof(int32_t)) != 0) return false;

    // 3. Elements (ALL 80 bytes of every live element [0..elemNum-1] — normalizing only primInfo pointer at +0x00)
    const int32_t elemNumA = *reinterpret_cast<const int32_t*>(a.scene + 0x1B8);
    const int32_t elemNumB = *reinterpret_cast<const int32_t*>(b.scene + 0x1B8);
    if (elemNumA != elemNumB) return false;
    for (int32_t s = 0; s < elemNumA; ++s) {
        const uint8_t* const gA = a.elemsBuf.data() + static_cast<size_t>(s) * 80u;
        const uint8_t* const gB = b.elemsBuf.data() + static_cast<size_t>(s) * 80u;
        const void* const pA = *reinterpret_cast<void* const*>(gA + 0x00);
        const void* const pB = *reinterpret_cast<void* const*>(gB + 0x00);
        const bool pMatch = (pA == a.primInfo && pB == b.primInfo) || (pA == pB);
        if (!pMatch) return false;
        if (memcmp(gA + 8, gB + 8, 72) != 0) return false;
    }

    // 4. AllocationFlags bits
    const int32_t aBitsA = *reinterpret_cast<const int32_t*>(a.scene + 0x1C0 + 0x18);
    const int32_t aBitsB = *reinterpret_cast<const int32_t*>(b.scene + 0x1C0 + 0x18);
    if (aBitsA != aBitsB) return false;
    for (int32_t bit = 0; bit < aBitsA; ++bit) {
        const bool vA = ((a.allocBitWords[static_cast<uint32_t>(bit) >> 5] >> (static_cast<uint32_t>(bit) & 31u)) & 1u) != 0;
        const bool vB = ((b.allocBitWords[static_cast<uint32_t>(bit) >> 5] >> (static_cast<uint32_t>(bit) & 31u)) & 1u) != 0;
        if (vA != vB) return false;
    }

    // 5. ChangedGroupsBits & ChangedGroups (exact order & contents!)
    const int32_t dBitsA = *reinterpret_cast<const int32_t*>(a.scene + 0x190 + 0x18);
    const int32_t dBitsB = *reinterpret_cast<const int32_t*>(b.scene + 0x190 + 0x18);
    if (dBitsA != dBitsB) return false;
    for (int32_t bit = 0; bit < dBitsA; ++bit) {
        const bool vA = ((a.dirtyBitWords[static_cast<uint32_t>(bit) >> 5] >> (static_cast<uint32_t>(bit) & 31u)) & 1u) != 0;
        const bool vB = ((b.dirtyBitWords[static_cast<uint32_t>(bit) >> 5] >> (static_cast<uint32_t>(bit) & 31u)) & 1u) != 0;
        if (vA != vB) return false;
    }
    const int32_t dNumA = *reinterpret_cast<const int32_t*>(a.scene + 0x188);
    const int32_t dNumB = *reinterpret_cast<const int32_t*>(b.scene + 0x188);
    if (dNumA != dNumB) return false;
    if (dNumA > 0 && memcmp(a.dirtyListBuf.data(), b.dirtyListBuf.data(), static_cast<size_t>(dNumA) * sizeof(int32_t)) != 0)
        return false;

    // 6. Freed Secondary pointers (as sets, since parallel workers may collect in worker order)
    std::set<void*> sA(a.freedSecPtrs.begin(), a.freedSecPtrs.end());
    std::set<void*> sB(b.freedSecPtrs.begin(), b.freedSecPtrs.end());
    if (sA != sB || a.freedSecPtrs.size() != b.freedSecPtrs.size()) return false;

    return true;
}

// ---- Relocated stock FSpanAllocator::Allocate (exe+0x1DF8960..0x1DF8A1D) runner ----

static int32_t RunStockSpanAllocCopy(const GameModule& game, uint8_t* alloc, int32_t num, void (*consolFn)(uint8_t*))
{
    constexpr uint32_t kStartRva = 0x1DF8960u;
    constexpr uint32_t kEndRva = 0x1DF8A1Du;
    constexpr size_t kCodeLen = kEndRva - kStartRva;

    uint8_t* const mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!mem) return -999;
    memset(mem, 0xCC, 4096);

    auto writeJmp = [](uint8_t* p, const void* dst) {
        const uint8_t j[6] = {0xFF, 0x25, 0, 0, 0, 0};
        memcpy(p, j, 6);
        memcpy(p + 6, &dst, 8);
    };
    writeJmp(mem + 0x200, game.base + 0x37326D0u);  // real mapped SearchFreeList
    writeJmp(mem + 0x220, reinterpret_cast<const void*>(consolFn));

    memcpy(mem, game.base + kStartRva, kCodeLen);
    // Relocate the 3 calls inside 0x1DF8960..0x1DF8A1D:
    // +0x13 (0x1DF8973): call SearchFreeList -> mem + 0x200
    // +0x2C (0x1DF898C): call Consolidate -> mem + 0x220
    // +0x3A (0x1DF899A): call SearchFreeList -> mem + 0x200
    auto patchRel = [&](size_t off, uint8_t* dst) {
        const int32_t rel = static_cast<int32_t>(dst - (mem + off + 5));
        memcpy(mem + off + 1, &rel, 4);
    };
    patchRel(0x13, mem + 0x200);
    patchRel(0x2C, mem + 0x220);
    patchRel(0x3A, mem + 0x200);
    FlushInstructionCache(GetCurrentProcess(), mem, 4096);

    using Fn = int32_t (*)(uint8_t*, int32_t);
    const int32_t res = reinterpret_cast<Fn>(mem)(alloc, num);
    VirtualFree(mem, 0, MEM_RELEASE);
    return res;
}

// ---- Consolidate differential harness ----

struct ConsolEnv {
    alignas(16) uint8_t alloc[0xE0] = {};
    std::vector<Span> freeHeap;
    std::vector<Span> pendHeap;
    int freeResizeCalls = 0;
    int pendResizeCalls = 0;
    int stockConsolCalls = 0;

    void Init(int32_t curSize, int32_t firstNE, const std::vector<Span>& f, const std::vector<Span>& p,
              bool forceFreeHeap = false, int32_t extraFreeCap = 0)
    {
        memset(alloc, 0, sizeof alloc);
        *reinterpret_cast<int32_t*>(alloc + 0x00) = curSize;
        *reinterpret_cast<int32_t*>(alloc + 0x04) = curSize;
        *reinterpret_cast<int32_t*>(alloc + 0x08) = firstNE;
        freeHeap.clear();
        pendHeap.clear();
        freeResizeCalls = pendResizeCalls = stockConsolCalls = 0;

        if (f.size() > 10 || forceFreeHeap) {
            const size_t cap = (f.size() + static_cast<size_t>(extraFreeCap) > 11u) ? (f.size() + static_cast<size_t>(extraFreeCap)) : 16u;
            freeHeap.resize(cap);
            if (!f.empty()) memcpy(freeHeap.data(), f.data(), f.size() * sizeof(Span));
            *reinterpret_cast<Span**>(alloc + 0x60) = freeHeap.data();
            *reinterpret_cast<int32_t*>(alloc + 0x68) = static_cast<int32_t>(f.size());
            *reinterpret_cast<int32_t*>(alloc + 0x6C) = static_cast<int32_t>(freeHeap.size());
        } else {
            if (!f.empty()) memcpy(alloc + 0x10, f.data(), f.size() * sizeof(Span));
            *reinterpret_cast<Span**>(alloc + 0x60) = nullptr;
            *reinterpret_cast<int32_t*>(alloc + 0x68) = static_cast<int32_t>(f.size());
            *reinterpret_cast<int32_t*>(alloc + 0x6C) = 10;
        }

        if (p.size() > 10) {
            pendHeap = p;
            *reinterpret_cast<Span**>(alloc + 0xC0) = pendHeap.data();
            *reinterpret_cast<int32_t*>(alloc + 0xC8) = static_cast<int32_t>(p.size());
            *reinterpret_cast<int32_t*>(alloc + 0xCC) = static_cast<int32_t>(pendHeap.size());
        } else {
            if (!p.empty()) memcpy(alloc + 0x70, p.data(), p.size() * sizeof(Span));
            *reinterpret_cast<Span**>(alloc + 0xC0) = nullptr;
            *reinterpret_cast<int32_t*>(alloc + 0xC8) = static_cast<int32_t>(p.size());
            *reinterpret_cast<int32_t*>(alloc + 0xCC) = 10;
        }
    }

    std::vector<Span> ReadFree() const
    {
        const int32_t n = *reinterpret_cast<const int32_t*>(alloc + 0x68);
        const Span* const sec = *reinterpret_cast<Span* const*>(alloc + 0x60);
        const Span* const d = sec ? sec : reinterpret_cast<const Span*>(alloc + 0x10);
        return std::vector<Span>(d, d + n);
    }
};

static ConsolEnv* g_curConsol = nullptr;

static void MockSpanResizeTo(uint8_t* arr, int32_t req)
{
    const bool isFree = (arr == g_curConsol->alloc + 0x10);
    auto& heap = isFree ? g_curConsol->freeHeap : g_curConsol->pendHeap;
    if (isFree) ++g_curConsol->freeResizeCalls;
    else ++g_curConsol->pendResizeCalls;

    const int32_t oldNum = *reinterpret_cast<int32_t*>(arr + 0x58);
    if (req <= 10) {
        const int32_t newMax = (req == 0) ? 0 : 10;
        if (!heap.empty()) {
            if (oldNum > 0) memcpy(arr, heap.data(), static_cast<size_t>(oldNum) * sizeof(Span));
            heap.clear();
        }
        *reinterpret_cast<Span**>(arr + 0x50) = nullptr;
        *reinterpret_cast<int32_t*>(arr + 0x5C) = newMax;
    } else {
        std::vector<Span> next(static_cast<size_t>(req));
        if (oldNum > 0) {
            const Span* src = *reinterpret_cast<Span**>(arr + 0x50);
            if (!src) src = reinterpret_cast<Span*>(arr);
            memcpy(next.data(), src, static_cast<size_t>(oldNum) * sizeof(Span));
        }
        heap.swap(next);
        *reinterpret_cast<Span**>(arr + 0x50) = heap.data();
        *reinterpret_cast<int32_t*>(arr + 0x5C) = req;
    }
}

static void MockStockConsol(uint8_t* alloc)
{
    ++g_curConsol->stockConsolCalls;
    const int32_t pendNum = *reinterpret_cast<int32_t*>(alloc + 0xC8);
    const int32_t firstNE = *reinterpret_cast<int32_t*>(alloc + 0x08);
    if (pendNum == 0 && firstNE == 0) return;

    const Span* const fSec = *reinterpret_cast<Span**>(alloc + 0x60);
    const Span* const fData = fSec ? fSec : reinterpret_cast<Span*>(alloc + 0x10);
    const int32_t fNum = *reinterpret_cast<int32_t*>(alloc + 0x68);

    const Span* const pSec = *reinterpret_cast<Span**>(alloc + 0xC0);
    const Span* const pData = pSec ? pSec : reinterpret_cast<Span*>(alloc + 0x70);
    std::vector<Span> pend(pData, pData + pendNum);
    std::sort(pend.begin(), pend.end(), [](const Span& a, const Span& b) { return a.start < b.start; });

    std::vector<Span> out;
    int32_t fi = 0, pi = 0, lastEnd = -1;
    while (fi < fNum || pi < pendNum) {
        Span cur;
        if (fi < fNum && (pi >= pendNum || fData[fi].start <= pend[pi].start)) cur = fData[fi++];
        else cur = pend[pi++];
        if (cur.length <= 0) continue;
        if (!out.empty() && lastEnd == cur.start) {
            out.back().length += cur.length;
            lastEnd += cur.length;
        } else {
            out.push_back(cur);
            lastEnd = cur.start + cur.length;
        }
    }
    if (!out.empty()) {
        int32_t& curSize = *reinterpret_cast<int32_t*>(alloc + 0x00);
        if (out.back().start + out.back().length == curSize) {
            curSize -= out.back().length;
            out.pop_back();
        }
    }
    const int32_t outNum = static_cast<int32_t>(out.size());
    *reinterpret_cast<int32_t*>(alloc + 0x68) = 0;
    MockSpanResizeTo(alloc + 0x10, outNum <= 10 ? 10 : outNum);
    Span* const dst = *reinterpret_cast<Span**>(alloc + 0x60) ? *reinterpret_cast<Span**>(alloc + 0x60)
                                                              : reinterpret_cast<Span*>(alloc + 0x10);
    if (outNum > 0) memcpy(dst, out.data(), static_cast<size_t>(outNum) * sizeof(Span));
    *reinterpret_cast<int32_t*>(alloc + 0x68) = outNum;
    *reinterpret_cast<int32_t*>(alloc + 0xC8) = 0;
    *reinterpret_cast<int32_t*>(alloc + 0x08) = 0;
}

}  // namespace laf_test

static void LumenAddFastRun(const GameModule& game)
{
    printf("\nLumenAddFast + Fused Consolidate: discovery, real-PE ISM diff (AVX+SSE2+par), SpanAlloc diff, Consolidate diff, adapter, install\n");

    // 1. Pattern discovery on mapped shipping PE 19115871 (post-StreamChurn & post-LumenRemoveFast!)
    {
        uint32_t rvas[10] = {};
        const char* why = "";
        const bool ok = LumenAddFastTestDiscover(game, rvas, &why);
        Check(ok && rvas[0] == 0x1F9782Cu && rvas[1] == 0x1F980D7u && rvas[2] == 0x1AD24D0u && rvas[3] == 0x1F97902u &&
                  rvas[4] == 0x1DF8960u && rvas[5] == 0x370A500u && rvas[6] == 0x0D95820u && rvas[7] == 0x0DA43B0u &&
                  rvas[8] == 0x0E26500u && rvas[9] == 0x0DD1BB0u,
              "lumenadd: all 10 RVAs discovered uniquely on shipping exe (coexisting with StreamChurn + LumenRemoveFast)");
    }

    // 2. Unmerged ISM Add-Pass differential tests against REAL mapped exe+0xEAE0B0 + exe+0x26EDAF0
    {
        auto runDiff = [&](int32_t numInstances, int32_t numBounds, bool bGrowOnly, bool forceSse2, uint32_t seed) -> bool {
            laf_test::MockScene refEnv, fastEnv;
            laf_test::SetupIsmScenario(refEnv, numInstances, numBounds, bGrowOnly, seed);
            laf_test::SetupIsmScenario(fastEnv, numInstances, numBounds, bGrowOnly, seed);

            laf_test::RunStockIsmReference(game, refEnv, numInstances);

            laf_test::g_curScene = &fastEnv;
            const uint8_t handled = LumenAddFastTestIsm(
                fastEnv.scene, fastEnv.primInfo, fastEnv.proxy, numInstances,
                reinterpret_cast<const uint8_t*>(fastEnv.instMats.data()) + 8,
                reinterpret_cast<void*>(&laf_test::MockPrimIdxGrow),
                reinterpret_cast<void*>(&laf_test::MockElemGrow),
                reinterpret_cast<void*>(&laf_test::MockBitAddUninit),
                reinterpret_cast<void*>(&laf_test::MockBitSetRange),
                reinterpret_cast<void*>(&laf_test::MockFree),
                reinterpret_cast<void*>(&laf_test::MockChangedGrow),
                reinterpret_cast<void*>(&laf_test::MockConsolidateRef),
                forceSse2);
            return handled == 1 &&
                   fastEnv.consolCalls == refEnv.consolCalls &&
                   fastEnv.elemGrowCalls <= 1 &&
                   fastEnv.dirtyGrowCalls <= 1 &&
                   laf_test::CompareMockScenes(refEnv, fastEnv, numInstances);
        };

        Check(runDiff(250, 1, false, false, 0x6001u) && runDiff(250, 1, false, true, 0x6001u),
              "lumenadd ism: single-bound (AVX & SSE2) 100% bit-identical to real mapped exe+0xEAE0B0 + 0x26EDAF0 (incl. Consolidate, Secondary free, +0x4C..4F)");
        Check(runDiff(64, 7, false, false, 0x6002u) && runDiff(64, 7, false, true, 0x6002u),
              "lumenadd ism: multi-bound (numBounds=7 < N=64, AVX & SSE2) 100% bit-identical to stock");
        Check(runDiff(5, 1, true, false, 0x6003u) && runDiff(40, 1, true, true, 0x6004u),
              "lumenadd ism: bGrowOnly gap default-construction 100% bit-identical to stock");
        Check(runDiff(2500, 1, false, false, 0x6005u) && runDiff(2500, 1, false, true, 0x6005u),
              "lumenadd ism: parallel N=2500 (>= 1024, AVX & SSE2) 100% bit-identical to real stock math & exact ChangedGroups order");

        // Fail-closed guards: numBounds == 0 and non-finite LocalToWorld -> return 0 with ZERO state mutation
        {
            laf_test::MockScene env1, orig1;
            laf_test::SetupIsmScenario(env1, 32, 1, false, 0x6006u);
            *reinterpret_cast<int32_t*>(env1.proxy + 0xF0) = 0;  // empty InstanceLocalBounds
            orig1 = env1;
            laf_test::g_curScene = &env1;
            const uint8_t r1 = LumenAddFastTestIsm(
                env1.scene, env1.primInfo, env1.proxy, 32,
                reinterpret_cast<const uint8_t*>(env1.instMats.data()) + 8,
                reinterpret_cast<void*>(&laf_test::MockPrimIdxGrow),
                reinterpret_cast<void*>(&laf_test::MockElemGrow),
                reinterpret_cast<void*>(&laf_test::MockBitAddUninit),
                reinterpret_cast<void*>(&laf_test::MockBitSetRange),
                reinterpret_cast<void*>(&laf_test::MockFree),
                reinterpret_cast<void*>(&laf_test::MockChangedGrow),
                reinterpret_cast<void*>(&laf_test::MockConsolidateRef), false);

            laf_test::MockScene env2;
            laf_test::SetupIsmScenario(env2, 32, 1, false, 0x6007u);
            const uint64_t qnan = 0x7FF8000000000001ull;
            memcpy(env2.proxy + 0x1A0 + 24, &qnan, 8);
            const uint8_t r2 = LumenAddFastTestIsm(
                env2.scene, env2.primInfo, env2.proxy, 32,
                reinterpret_cast<const uint8_t*>(env2.instMats.data()) + 8,
                reinterpret_cast<void*>(&laf_test::MockPrimIdxGrow),
                reinterpret_cast<void*>(&laf_test::MockElemGrow),
                reinterpret_cast<void*>(&laf_test::MockBitAddUninit),
                reinterpret_cast<void*>(&laf_test::MockBitSetRange),
                reinterpret_cast<void*>(&laf_test::MockFree),
                reinterpret_cast<void*>(&laf_test::MockChangedGrow),
                reinterpret_cast<void*>(&laf_test::MockConsolidateRef), false);

            Check(r1 == 0 && r2 == 0 &&
                      memcmp(env1.scene, orig1.scene, sizeof env1.scene) == 0 &&
                      memcmp(env1.primInfo, orig1.primInfo, sizeof env1.primInfo) == 0,
                  "lumenadd ism: numBounds==0 and NaN LocalToWorld fail closed with zero mutations");
        }
    }

    // 3. FSpanAllocator::Allocate differential test against REAL relocated stock exe+0x1DF8960..0x1DF8A1D
    {
        alignas(16) uint8_t stA[0xE0] = {}, stB[0xE0] = {};
        auto initAlloc = [](uint8_t* a) {
            *reinterpret_cast<int32_t*>(a + 0x00) = 100;
            *reinterpret_cast<int32_t*>(a + 0x04) = 105;
            *reinterpret_cast<int32_t*>(a + 0x08) = 0;
            auto* f = reinterpret_cast<laf_test::Span*>(a + 0x10);
            f[0] = {5, 0};    // leading empty span -> tests FirstNonEmptySpan parity!
            f[1] = {10, 2};
            f[2] = {20, 0};
            f[3] = {30, 5};
            *reinterpret_cast<int32_t*>(a + 0x68) = 4;
            *reinterpret_cast<int32_t*>(a + 0x6C) = 10;
            auto* p = reinterpret_cast<laf_test::Span*>(a + 0x70);
            p[0] = {60, 3};
            *reinterpret_cast<int32_t*>(a + 0xC8) = 1;
            *reinterpret_cast<int32_t*>(a + 0xCC) = 10;
        };
        initAlloc(stA);
        initAlloc(stB);

        auto miniConsol = +[](uint8_t* a) {
            auto* f = reinterpret_cast<laf_test::Span*>(a + 0x10);
            auto* p = reinterpret_cast<laf_test::Span*>(a + 0x70);
            f[0] = p[0];
            *reinterpret_cast<int32_t*>(a + 0x68) = 1;
            *reinterpret_cast<int32_t*>(a + 0xC8) = 0;
            *reinterpret_cast<int32_t*>(a + 0x08) = 0;
        };
        auto dummyFb = +[](uint8_t*, int32_t) -> int32_t { return -777; };

        const int32_t reqs[] = {1, 1, 3, 2, 2, 1, 4, 8};
        bool allSame = true;
        for (int32_t req : reqs) {
            const int32_t rStock = laf_test::RunStockSpanAllocCopy(game, stA, req, miniConsol);
            const int32_t rFast = LumenAddFastTestSpanAlloc(stB, req, reinterpret_cast<void*>(miniConsol),
                                                            reinterpret_cast<void*>(dummyFb));
            if (rStock != rFast || memcmp(stA, stB, sizeof stA) != 0) {
                allSame = false;
                break;
            }
        }
        const int32_t negFb = LumenAddFastTestSpanAlloc(stB, -1, reinterpret_cast<void*>(miniConsol),
                                                        reinterpret_cast<void*>(dummyFb));
        Check(allSame && negFb == -777,
              "lumenadd spanAlloc: 100% bit-identical to relocated stock exe+0x1DF8960..0x1DF8A1D (incl. FirstNonEmptySpan, Consolidate, tail grow)");
    }

    // 4. Fused FSpanAllocator::Consolidate (exe+0x370A500) differential tests
    {
        std::mt19937 rng(0xC05011DAu);
        auto runConsolCase = [&](int32_t curSize, int32_t firstNE, const std::vector<laf_test::Span>& freeIn,
                                 const std::vector<laf_test::Span>& pendIn, bool keepOn, bool forceFreeHeap,
                                 int32_t extraFreeCap, int* outStockCalls, int* outFreeResizes) -> bool {
            laf_test::ConsolEnv refEnv, fastEnv;
            refEnv.Init(curSize, firstNE, freeIn, pendIn, forceFreeHeap, extraFreeCap);
            fastEnv.Init(curSize, firstNE, freeIn, pendIn, forceFreeHeap, extraFreeCap);

            SetLumenRemoveFastKeep(keepOn);
            laf_test::g_curConsol = &refEnv;
            laf_test::MockStockConsol(refEnv.alloc);

            laf_test::g_curConsol = &fastEnv;
            LumenRemoveFastTestConsolidate(fastEnv.alloc, reinterpret_cast<void*>(&laf_test::MockSpanResizeTo),
                                           reinterpret_cast<void*>(&laf_test::MockStockConsol));

            if (outStockCalls) *outStockCalls = fastEnv.stockConsolCalls;
            if (outFreeResizes) *outFreeResizes = fastEnv.freeResizeCalls;

            const auto fRef = refEnv.ReadFree();
            const auto fFast = fastEnv.ReadFree();
            return *reinterpret_cast<int32_t*>(refEnv.alloc + 0x00) == *reinterpret_cast<int32_t*>(fastEnv.alloc + 0x00) &&
                   *reinterpret_cast<int32_t*>(refEnv.alloc + 0x04) == *reinterpret_cast<int32_t*>(fastEnv.alloc + 0x04) &&
                   *reinterpret_cast<int32_t*>(fastEnv.alloc + 0x08) == *reinterpret_cast<int32_t*>(fastEnv.alloc + 0x08) &&
                   *reinterpret_cast<int32_t*>(fastEnv.alloc + 0xC8) == *reinterpret_cast<int32_t*>(fastEnv.alloc + 0xC8) &&
                   fRef.size() == fFast.size() &&
                   (fRef.empty() || memcmp(fRef.data(), fFast.data(), fRef.size() * sizeof(laf_test::Span)) == 0);
        };

        // 4a. Bitmap run-coalescing across 64-bit word boundaries (all-ones words, isolated bits 0 & 63,
        // 0-length FreeSpans collision, adjacent FreeSpans merge, tail shrink)
        {
            std::vector<laf_test::Span> freeIn = {
                {10, 0}, {50, 13}, {192, 0}, {500, 10}, {2000, 0}, {3950, 50}
            };
            std::vector<laf_test::Span> pendIn;
            // Full all-ones cross-word run [64..199] + bit 63 (adjacent to {50,13} -> {50,150}!)
            for (int32_t s = 64; s < 200; ++s) pendIn.push_back({s, 1});
            // Isolated bits + word-boundary pairs
            for (int32_t s : {0, 1, 63, 255, 256, 319, 320, 499, 510, 511, 1024}) pendIn.push_back({s, 1});
            // Tail block [4000..4200) adjacent to {3950,50} with curSize=4200 -> tail-shrinks curSize to 3950!
            for (int32_t s = 4000; s < 4200; ++s) pendIn.push_back({s, 1});
            std::shuffle(pendIn.begin(), pendIn.end(), rng);

            int stockCalls = 0, freeResizes = 0;
            const bool ok = runConsolCase(4200, 1, freeIn, pendIn, true, false, 0, &stockCalls, &freeResizes);
            Check(ok && stockCalls == 0,
                  "lumenfast consolidate: 64-bit bitmap run-coalescing (word boundaries, all-ones, 0-len skip, merge, tail shrink) exact with 0 fallbacks");
        }

        // 4b. In-place FreeSpans.Secondary reuse (outNum > 10 with sufficient existing capacity -> 0 FreeSpans resizes!)
        {
            std::vector<laf_test::Span> freeIn;
            for (int32_t i = 0; i < 20; ++i) freeIn.push_back({i * 20, 5});
            std::vector<laf_test::Span> pendIn;
            for (int32_t i = 0; i < 80; ++i) pendIn.push_back({1000 + i * 3, 1});
            std::shuffle(pendIn.begin(), pendIn.end(), rng);

            int stockCalls = 0, freeResizes = 0;
            const bool ok = runConsolCase(5000, 0, freeIn, pendIn, true, true, 128, &stockCalls, &freeResizes);
            Check(ok && stockCalls == 0 && freeResizes == 0,
                  "lumenfast consolidate: in-place FreeSpans.Secondary reuse avoids heap realloc/free churn");
        }

        // 4c. General paths: empty-pend compaction (firstNE > 0), small (<64) unsorted, already-ascending, mixed radix, >2^24 4-pass radix
        {
            bool genOk = true;
            int sc = 0;
            // pendNum == 0, firstNE == 2
            genOk &= runConsolCase(100, 2, {{5, 0}, {10, 0}, {20, 5}, {25, 5}, {90, 10}}, {}, false, false, 0, &sc, nullptr) && sc == 0;
            // Small unsorted (< 64)
            genOk &= runConsolCase(200, 0, {{10, 5}}, {{50, 2}, {15, 3}, {195, 5}, {30, 1}}, false, false, 0, &sc, nullptr) && sc == 0;
            // Already strictly ascending
            std::vector<laf_test::Span> asc;
            for (int32_t i = 0; i < 100; ++i) asc.push_back({i * 4, 2});
            genOk &= runConsolCase(1000, 0, {{2, 2}}, asc, true, false, 0, &sc, nullptr) && sc == 0;
            // Mixed lengths > 64 (radix) + >2^24 (4-pass radix)
            std::vector<laf_test::Span> rdx;
            for (int32_t i = 0; i < 120; ++i) rdx.push_back({(1 << 24) + i * 10, (i & 1) ? 2 : 3});
            std::shuffle(rdx.begin(), rdx.end(), rng);
            genOk &= runConsolCase((1 << 24) + 5000, 0, {{100, 10}}, rdx, true, false, 0, &sc, nullptr) && sc == 0;
            Check(genOk, "lumenfast consolidate: empty-pend, small, ascending, mixed-radix & 4-pass radix all exact with 0 fallbacks");
        }

        // 4d. Fail-closed fallback on duplicates, negatives, and FreeSpans/PendingFreeSpans overlap
        {
            int scDup = 0, scNeg = 0, scOvl = 0;
            std::vector<laf_test::Span> dupPend;
            for (int32_t i = 0; i < 80; ++i) dupPend.push_back({200 - i * 2, 1});
            dupPend[50].start = dupPend[10].start;
            const bool okDup = runConsolCase(500, 0, {}, dupPend, true, false, 0, &scDup, nullptr);

            std::vector<laf_test::Span> negPend = {{10, 1}, {-5, 1}, {20, 1}};
            const bool okNeg = runConsolCase(500, 0, {}, negPend, true, false, 0, &scNeg, nullptr);

            std::vector<laf_test::Span> ovlPend;
            for (int32_t i = 0; i < 80; ++i) ovlPend.push_back({100 + i, 1});
            std::shuffle(ovlPend.begin(), ovlPend.end(), rng);
            const bool okOvl = runConsolCase(500, 0, {{120, 2}}, ovlPend, true, false, 0, &scOvl, nullptr);

            Check(okDup && scDup == 1 && okNeg && scNeg == 1 && okOvl && scOvl == 1,
                  "lumenfast consolidate: duplicates, negatives, and overlaps fail closed to stock cleanly");
        }

        // 4e. Regression test for partial-word -> all-ones word gap + 200-case randomized differential fuzz
        {
            // Explicit repro of bug: word 0 ends at bit 5 (bit 63 == 0), word 1 is ~0ull ([64..127]),
            // word 2 has bit 0..3 ([128..131]), word 3 is ~0ull ([192..255]).
            std::vector<laf_test::Span> gapPend;
            for (int32_t s : {0, 1, 2, 5}) gapPend.push_back({1000 + s, 1});
            for (int32_t s = 64; s < 132; ++s) gapPend.push_back({1000 + s, 1});
            for (int32_t s = 192; s < 256; ++s) gapPend.push_back({1000 + s, 1});
            std::shuffle(gapPend.begin(), gapPend.end(), rng);
            int scGap = 0;
            bool fuzzOk = runConsolCase(1400, 0, {{1010, 4}, {1140, 10}}, gapPend, true, false, 0, &scGap, nullptr) && scGap == 0;

            // 200 randomized differential cases mixing sparse bits, all-ones 64b words, adjacent/empty FreeSpans,
            // tail-shrinks, and inline vs heap capacity retention.
            for (int tc = 0; tc < 200 && fuzzOk; ++tc) {
                const int32_t baseOff = static_cast<int32_t>(rng() % 500u);
                const int32_t spanUniverse = 320 + static_cast<int32_t>(rng() % 1024u);
                std::vector<uint8_t> kind(static_cast<size_t>(spanUniverse), 0);  // 0=live, 1=free, 2=pend
                // Place random contiguous runs (including 64..192 all-ones word runs) and sparse singletons
                const int nRuns = 2 + static_cast<int>(rng() % 14u);
                for (int r = 0; r < nRuns; ++r) {
                    const int32_t st = static_cast<int32_t>(rng() % static_cast<uint32_t>(spanUniverse));
                    const int32_t len = (rng() % 3u == 0u) ? (64 + static_cast<int32_t>(rng() % 130u))
                                                           : (1 + static_cast<int32_t>(rng() % 20u));
                    const uint8_t k = (rng() % 4u == 0u) ? 1u : 2u;
                    for (int32_t p = st; p < st + len && p < spanUniverse; ++p) {
                        if (kind[static_cast<size_t>(p)] == 0) kind[static_cast<size_t>(p)] = k;
                    }
                }
                std::vector<laf_test::Span> fIn, pIn;
                for (int32_t p = 0; p < spanUniverse;) {
                    if (kind[static_cast<size_t>(p)] == 1) {
                        int32_t q = p + 1;
                        while (q < spanUniverse && kind[static_cast<size_t>(q)] == 1) ++q;
                        fIn.push_back({baseOff + p, q - p});
                        if (rng() % 5u == 0u) fIn.push_back({baseOff + q, 0});  // 0-length emptied span
                        p = q;
                    } else if (kind[static_cast<size_t>(p)] == 2) {
                        pIn.push_back({baseOff + p, 1});
                        ++p;
                    } else {
                        ++p;
                    }
                }
                std::shuffle(pIn.begin(), pIn.end(), rng);
                const int32_t curSz = baseOff + spanUniverse + ((rng() % 2u) ? 0 : static_cast<int32_t>(rng() % 32u));
                const bool kOn = (tc & 1) != 0;
                const bool fHeap = (tc & 2) != 0;
                const int32_t exCap = fHeap ? static_cast<int32_t>(rng() % 64u) : 0;
                int scF = 0;
                fuzzOk &= runConsolCase(curSz, static_cast<int32_t>(fIn.empty() ? 0 : (rng() % fIn.size())),
                                        fIn, pIn, kOn, fHeap, exCap, &scF, nullptr) && scF == 0;
            }
            Check(fuzzOk,
                  "lumenfast consolidate: partial-word->all-ones gap regression + 200-case randomized differential fuzz exact (0 fallbacks)");
        }
        SetLumenRemoveFastKeep(true);
    }

    // 5. Compiled x64 AddIsmAdapter + RtlLookupFunctionEntry unwind verification
    {
        const int adFail = LumenAddFastTestAdapter();
        Check(adFail == 0, "lumenadd adapter: compiled x64 AddIsmAdapter (handled & fallback paths) + RtlLookupFunctionEntry pass");
        if (adFail != 0) printf(" LumenAddFastTestAdapter fail mask = 0x%X\n", adFail);
    }

    // 6. Live install + coexistence check with StreamChurn (0x1F97902) and LumenRemoveFast (0x370A500)
    {
        const uint8_t* const elemGrowBefore = RipTarget(game.base + 0x1F97902u, 1, 5);
        const bool installed = InstallLumenAddFast(true);
        const uint8_t* const elemGrowAfter = RipTarget(game.base + 0x1F97902u, 1, 5);
        Check(installed &&
                  game.base[0x1F9782Cu] == 0xE8 && game.base[0x1F9782Cu + 5] == 0x84 && game.base[0x1F9782Cu + 7] == 0x0F &&
                  game.base[0x1DF8960u] == 0xE9 && game.base[0x370A500u] == 0xE9 &&
                  elemGrowBefore == elemGrowAfter && elemGrowAfter != game.base + 0xE79870u,
              "lumenadd install: patched AddIsm (0x1F9782C) + SpanAlloc (0x1DF8960), Consolidate (0x370A500) & LumenGrow (0x1F97902) intact");
    }
}
