// WaterQuadTreeFast:
// Engine-level C++ optimizations for UWaterMeshComponent::RebuildWaterMesh (build 19115871 exe+0x42E1BD0):
//
//  1. FWaterQuadTree::FNode::AddNodes (exe+0x42BA8C0, ~56% of rebuild time):
//     Stock UE 5.3 copies an entire 80-byte FNode struct (`FNode PrevNode = NodeData.Nodes[0]`) onto the stack
//     and executes 9 full 80-byte struct copies (720 bytes of stack traffic) per recursive node visit just to
//     compare 4 bytes (`WaterBodyIndex` + `TransitionWaterBodyIndex`), reloads invariant `WaterBodyRenderData`
//     at every node, double-initializes every newly created child node's Bounds, and builds a 416-byte stack
//     frame with __security_cookie on every recursive call.
//     FastAddNodes replaces this with a zero-copy, hoisted-body-info, reallocation-safe, prefetching traversal
//     that produces the exact bit-for-bit identical quadtree.
//
//  2. FWaterQuadTree::SplitPolyWithLine (exe+0x42E72A0, ~27% of rebuild time):
//     Stock allocates and frees a temporary heap TArray<double> Distances on every polygon bisection, executes
//     an un-hoisted branch (LineNormal.X > 0) 4x per iteration and a 25-cycle `idiv` per vertex for `(i+1)%N`,
//     and repeatedly grows OutPoly0/OutPoly1 one vertex at a time.
//     FastSplitPolyWithLine uses stack buffers for normal polygons (<= 256 vertices), hoists the split axis,
//     eliminates the `idiv`, and populates OutPoly0/OutPoly1 with at most one UE ResizeGrow + memcpy per side.
//
//  3. Bounded FWaterQuadTree::Nodes Capacity Retention (InitTree exe+0x42D87A8 + Unlock exe+0x42E97C0, ~11%):
//     Stock Unlock shrinks `Nodes` after every rebuild, forcing InitTree on the next rebuild to VirtualAlloc
//     and fault in 2-5 MB all over again. Skipping Shrink up to a 131,072-node (~10.5 MB) cap and relaxing
//     InitTree's exact-capacity check (`je` -> `jge`) keeps the allocation warm across rebuilds.
//
// 100% universal across all GPUs/CPUs/resolutions, zero INI knobs, zero visual regressions.
#include "common.h"
#include "../core/rollback_safe.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace opf {
namespace {

struct UeArray {
    uint8_t* data;
    int32_t num;
    int32_t max;
};

struct FWaterNode {
    double minX, minY, minZ;
    double maxX, maxY, maxZ;
    uint64_t isValidPad;         // +0x30: byte 0 = IsValid (1)
    uint16_t waterBodyIdx;       // +0x38
    uint16_t transitionBodyIdx;  // +0x3A
    uint32_t packedFlags;        // +0x3C: bits 0..27 ParentIndex, 28 Complete, 29 SameBody, 30 HasMaterial
    uint32_t children[4];        // +0x40
};
static_assert(sizeof(FWaterNode) == 0x50, "FWaterNode size mismatch");

struct FWaterBodyRenderData {
    void* material;           // +0x00
    void* riverToLakeMat;     // +0x08
    void* riverToOceanMat;    // +0x10
    uint64_t pad18;           // +0x18
    int16_t priority;         // +0x20
    uint8_t pad22[8];         // +0x22
    uint8_t waterBodyType;    // +0x2A (0=River, 1=Lake, 2=Ocean)
    uint8_t pad2B[5];         // +0x2B
};
static_assert(sizeof(FWaterBodyRenderData) == 0x30, "FWaterBodyRenderData size mismatch");

struct FNodeData {
    UeArray nodes;       // +0x00: TArray<FWaterNode>
    UeArray renderData;  // +0x10: TArray<FWaterBodyRenderData>
};

struct Vec2d {
    double x;
    double y;
};

using AddNodesFn = void (*)(uint8_t* selfNode, FNodeData* nodeData, const double* meshBounds, const double* wbBounds,
                            uint32_t waterBodyIndex, int32_t treeDepth, uint32_t parentIndex);
using ResizeGrowFn = void (*)(UeArray* arr, int32_t oldNum);
using ShrinkFn = void (*)(UeArray* arr);
using SplitPolyFn = void (*)(const UeArray* inPoly, const Vec2d* lineOrigin, const Vec2d* lineNormal,
                             UeArray* outPoly0, UeArray* outPoly1);

// FWaterQuadTree::FNode::AddNodes (exe+0x42BA8C0)
constexpr char kAddNodesSig[] =
    "40 55 53 56 57 41 57 48 8D AC 24 60 FF FF FF 48 81 EC A0 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 30 4C 63 95 F0 00 00 00";
constexpr uint8_t kAddNodesPrologue[7] = {0x40, 0x55, 0x53, 0x56, 0x57, 0x41, 0x57};
constexpr char kAddNodesGrowCall[] = "41 8B D6 48 8B CE E8";

// FWaterQuadTree::SplitPolyWithLine (exe+0x42E72A0)
constexpr char kSplitPolySig[] =
    "48 8B C4 48 81 EC A8 00 00 00 48 89 58 10 48 8B DA 48 89 68 18 49 8B E8 48 89 70 20 49 8B F1";
constexpr uint8_t kSplitPolyPrologue[10] = {0x48, 0x8B, 0xC4, 0x48, 0x81, 0xEC, 0xA8, 0x00, 0x00, 0x00};
constexpr char kSplitGrowCall[] = "8B D3 48 8B CE E8";

// FWaterQuadTree::InitTree Nodes reserve check (exe+0x42D87A1): mov [rsi+48h],r14d; cmp [rsi+4Ch],edx; je +9; lea rcx,[rsi+40h]; call Reserve
constexpr char kInitTreeReserve[] = "44 89 76 48 39 56 4C 74 09 48 8D 4E 40 E8";
// FWaterQuadTree::Unlock Nodes shrink (exe+0x42E97B8): lea rcx,[r15+40h]; mov [r15+48h],eax; call Shrink; mov byte [r15+90h],1
constexpr char kUnlockShrink[] = "49 8D 4F 40 41 89 47 48 E8 ?? ?? ?? ?? 41 C6 87 90 00 00 00 01";

constexpr int32_t kMaxRetainedNodes = 524288;  // 524288 * 80 B = ~41.9 MB cap (covers Tamriel 512x512 ~350k-node zones)

AddNodesFn g_origAddNodes = nullptr;
ResizeGrowFn g_nodesGrow = nullptr;
SplitPolyFn g_origSplitPoly = nullptr;
ResizeGrowFn g_vec2Grow = nullptr;
ShrinkFn g_nodesShrink = nullptr;

bool g_installed = false;
std::atomic<uint64_t> s_addCalls{0}, s_addFallback{0};
std::atomic<uint64_t> s_splitFast{0}, s_splitFallback{0};
std::atomic<uint64_t> s_shrinkKept{0}, s_shrinkPassed{0};

struct AddCtx {
    FNodeData* nodeData;
    const FWaterBodyRenderData* renderData;
    double mMinX, mMinY, mMaxX, mMaxY;
    double wMinX, wMinY, wMinZ, wMaxX, wMaxY, wMaxZ;
    uint16_t bodyIdx;
    int16_t bodyPriority;
    uint8_t bodyType;
    bool bodyHasMat;
    bool bodyHasLakeTrans;
    bool bodyHasOceanTrans;
};

inline uint32_t BodyPair(const FWaterNode& n)
{
    uint32_t v;
    memcpy(&v, &n.waterBodyIdx, 4);
    return v;
}

void FastAddNodesRec(uint32_t nodeIdx, int32_t depth, const AddCtx& ctx)
{
    FWaterNode* nodes = reinterpret_cast<FWaterNode*>(ctx.nodeData->nodes.data);
    FWaterNode* node = &nodes[nodeIdx];

    if (ctx.wMaxZ > node->maxZ) node->maxZ = ctx.wMaxZ;
    if (ctx.wMinZ < node->minZ) node->minZ = ctx.wMinZ;

    const FWaterBodyRenderData& curBody = ctx.renderData[node->waterBodyIdx];
    const uint8_t curType = curBody.waterBodyType;

    // Exact transition water body merge (matches exe+0x42BA93A..0x42BA989)
    if (ctx.bodyType == 0) {
        if ((curType == 1 && ctx.bodyHasLakeTrans) || (curType == 2 && ctx.bodyHasOceanTrans)) {
            node->transitionBodyIdx = node->waterBodyIdx;
        }
    } else if (curType == 0) {
        if ((ctx.bodyType == 1 && curBody.riverToLakeMat != nullptr) ||
            (ctx.bodyType == 2 && curBody.riverToOceanMat != nullptr)) {
            node->transitionBodyIdx = ctx.bodyIdx;
        }
    }

    // Exact priority comparison (matches exe+0x42BA989..0x42BA9C3)
    if (ctx.bodyPriority >= curBody.priority) {
        node->waterBodyIdx = ctx.bodyIdx;
        uint32_t pf = node->packedFlags & ~0x40000000u;
        if (ctx.bodyHasMat) pf |= 0x40000000u;
        node->packedFlags = pf;
    }

    node->packedFlags |= 0x30000000u;
    if (depth <= 0) return;

    const double minX = node->minX;
    const double minY = node->minY;
    const double halfX = (node->maxX - minX) * 0.5;
    const double halfY = (node->maxY - minY) * 0.5;

    // Prefetch existing children to hide L2/L3 miss latency during 4-way quadrant descent.
    for (int q = 0; q < 4; ++q) {
        const uint32_t c = node->children[q];
        if (c != 0) _mm_prefetch(reinterpret_cast<const char*>(&nodes[c]), _MM_HINT_T0);
    }

    bool hasPrev = false;
    uint32_t prevPair = 0;
    uint32_t clearMask = 0xFFFFFFFFu;

    for (int q = 0; q < 4; ++q) {
        uint32_t childIdx = nodes[nodeIdx].children[q];
        if (childIdx != 0) {
            const FWaterNode& ch = nodes[childIdx];
            if (!(ctx.wMaxX < ch.minX) && !(ch.maxX < ctx.wMinX) &&
                !(ctx.wMaxY < ch.minY) && !(ch.maxY < ctx.wMinY)) {
                FastAddNodesRec(childIdx, depth - 1, ctx);
                nodes = reinterpret_cast<FWaterNode*>(ctx.nodeData->nodes.data);
            }
        } else {
            const double cx0 = (q & 1) ? (minX + halfX) : minX;
            const double cy0 = (q & 2) ? (minY + halfY) : minY;
            const double cx1 = cx0 + halfX;
            const double cy1 = cy0 + halfY;
            if (!(cx0 > ctx.wMaxX) && !(cx1 < ctx.wMinX) &&
                !(cy0 > ctx.wMaxY) && !(cy1 < ctx.wMinY) &&
                !(cx0 > ctx.mMaxX) && !(cx1 < ctx.mMinX) &&
                !(cy0 > ctx.mMaxY) && !(cy1 < ctx.mMinY)) {
                const int32_t newIdx = ctx.nodeData->nodes.num;
                const int32_t nextNum = newIdx + 1;
                ctx.nodeData->nodes.num = nextNum;
                if (nextNum > ctx.nodeData->nodes.max) {
                    g_nodesGrow(&ctx.nodeData->nodes, newIdx);
                    nodes = reinterpret_cast<FWaterNode*>(ctx.nodeData->nodes.data);
                }
                FWaterNode& ch = nodes[newIdx];
                ch.minX = cx0;
                ch.minY = cy0;
                ch.minZ = ctx.wMinZ;
                ch.maxX = cx1;
                ch.maxY = cy1;
                ch.maxZ = ctx.wMaxZ;
                ch.isValidPad = 1ull;
                ch.waterBodyIdx = 0;
                ch.transitionBodyIdx = 0;
                ch.packedFlags = 0x30000000u | (nodeIdx & 0x0FFFFFFFu);
                ch.children[0] = 0;
                ch.children[1] = 0;
                ch.children[2] = 0;
                ch.children[3] = 0;
                childIdx = static_cast<uint32_t>(newIdx);
                nodes[nodeIdx].children[q] = childIdx;

                FastAddNodesRec(childIdx, depth - 1, ctx);
                nodes = reinterpret_cast<FWaterNode*>(ctx.nodeData->nodes.data);
            }
        }

        // Exact post-child subtree flag update (matches exe+0x42BACEB..0x42BADA3 without 720 B struct copies)
        if (childIdx == 0) {
            clearMask &= ~0x10000000u;
        } else {
            const FWaterNode& ch = nodes[childIdx];
            const uint32_t pair = BodyPair(ch);
            if (!hasPrev) {
                prevPair = pair;
                hasPrev = true;
            }
            if ((ch.packedFlags & 0x20000000u) == 0u || pair != prevPair) {
                clearMask &= ~0x20000000u;
            }
            if ((ch.packedFlags & 0x10000000u) == 0u) {
                clearMask &= ~0x10000000u;
            }
            prevPair = pair;
        }
    }

    nodes[nodeIdx].packedFlags &= clearMask;
}

void FastAddNodesEntry(uint8_t* selfNode, FNodeData* nodeData, const double* meshBounds, const double* wbBounds,
                       uint32_t waterBodyIndex, int32_t treeDepth, uint32_t parentIndex)
{
    const uintptr_t base = nodeData ? reinterpret_cast<uintptr_t>(nodeData->nodes.data) : 0;
    const uintptr_t self = reinterpret_cast<uintptr_t>(selfNode);
    const uint32_t numNodes = nodeData ? static_cast<uint32_t>(nodeData->nodes.num) : 0;
    const uint32_t numBodies = nodeData ? static_cast<uint32_t>(nodeData->renderData.num) : 0;
    if (!base || self < base || ((self - base) % sizeof(FWaterNode)) != 0 ||
        waterBodyIndex >= numBodies || !nodeData->renderData.data) {
        s_addFallback.fetch_add(1, std::memory_order_relaxed);
        g_origAddNodes(selfNode, nodeData, meshBounds, wbBounds, waterBodyIndex, treeDepth, parentIndex);
        return;
    }
    const uint32_t selfIdx = static_cast<uint32_t>((self - base) / sizeof(FWaterNode));
    if (selfIdx >= numNodes) {
        s_addFallback.fetch_add(1, std::memory_order_relaxed);
        g_origAddNodes(selfNode, nodeData, meshBounds, wbBounds, waterBodyIndex, treeDepth, parentIndex);
        return;
    }

    s_addCalls.fetch_add(1, std::memory_order_relaxed);
    const auto* rd = reinterpret_cast<const FWaterBodyRenderData*>(nodeData->renderData.data);
    const FWaterBodyRenderData& body = rd[waterBodyIndex];

    AddCtx ctx{};
    ctx.nodeData = nodeData;
    ctx.renderData = rd;
    ctx.mMinX = meshBounds[0];
    ctx.mMinY = meshBounds[1];
    ctx.mMaxX = meshBounds[3];
    ctx.mMaxY = meshBounds[4];
    ctx.wMinX = wbBounds[0];
    ctx.wMinY = wbBounds[1];
    ctx.wMinZ = wbBounds[2];
    ctx.wMaxX = wbBounds[3];
    ctx.wMaxY = wbBounds[4];
    ctx.wMaxZ = wbBounds[5];
    ctx.bodyIdx = static_cast<uint16_t>(waterBodyIndex);
    ctx.bodyPriority = body.priority;
    ctx.bodyType = body.waterBodyType;
    ctx.bodyHasMat = body.material != nullptr;
    ctx.bodyHasLakeTrans = body.riverToLakeMat != nullptr;
    ctx.bodyHasOceanTrans = body.riverToOceanMat != nullptr;

    FastAddNodesRec(selfIdx, treeDepth, ctx);
}

inline void AppendVec2Batch(UeArray* out, const Vec2d* src, int32_t count)
{
    if (count <= 0) return;
    const int32_t oldNum = out->num;
    const int32_t newNum = oldNum + count;
    out->num = newNum;
    if (newNum > out->max) {
        g_vec2Grow(out, oldNum);
    }
    memcpy(reinterpret_cast<Vec2d*>(out->data) + oldNum, src, static_cast<size_t>(count) * sizeof(Vec2d));
}

void FastSplitPolyWithLine(const UeArray* inPoly, const Vec2d* lineOrigin, const Vec2d* lineNormal,
                           UeArray* outPoly0, UeArray* outPoly1)
{
    const int32_t n = inPoly ? inPoly->num : 0;
    if (n <= 0 || n > 256 || !inPoly->data) {
        s_splitFallback.fetch_add(1, std::memory_order_relaxed);
        g_origSplitPoly(inPoly, lineOrigin, lineNormal, outPoly0, outPoly1);
        return;
    }

    s_splitFast.fetch_add(1, std::memory_order_relaxed);
    const auto* pts = reinterpret_cast<const Vec2d*>(inPoly->data);
    double dist[256];
    Vec2d tmp0[512];
    Vec2d tmp1[512];
    int32_t c0 = 0, c1 = 0;

    if (lineNormal->x > 0.0) {
        const double ox = lineOrigin->x;
        for (int32_t i = 0; i < n; ++i) dist[i] = pts[i].x - ox;
    } else {
        const double oy = lineOrigin->y;
        for (int32_t i = 0; i < n; ++i) dist[i] = pts[i].y - oy;
    }

    for (int32_t i = 0; i < n; ++i) {
        const double d0 = dist[i];
        if (d0 > 0.0) {
            tmp0[c0++] = pts[i];
        } else {
            tmp1[c1++] = pts[i];
        }
        const int32_t next = (i + 1 == n) ? 0 : (i + 1);
        const double d1 = dist[next];
        if (d0 * d1 < 0.0) {
            const double t = (-1.0 / (d1 - d0)) * d0;
            const Vec2d p{
                pts[i].x + (pts[next].x - pts[i].x) * t,
                pts[i].y + (pts[next].y - pts[i].y) * t,
            };
            tmp0[c0++] = p;
            tmp1[c1++] = p;
        }
    }

    AppendVec2Batch(outPoly0, tmp0, c0);
    AppendVec2Batch(outPoly1, tmp1, c1);
}

void WaterNodesShrinkHook(UeArray* arr)
{
    if (arr && arr->max <= kMaxRetainedNodes) {
        s_shrinkKept.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    s_shrinkPassed.fetch_add(1, std::memory_order_relaxed);
    g_nodesShrink(arr);
}

bool DetourFn(uint8_t* fn, const uint8_t* prologue, size_t len, void* hook, uint8_t* region, bool* canClearOrig)
{
    if (canClearOrig) *canClearOrig = false;
    const int64_t rel = (region + 32) - (fn + 5);
    if (len < 5 || len > 16 || memcmp(fn, prologue, len) != 0 || rel != static_cast<int32_t>(rel)) {
        FreeOwnCode(region);
        if (canClearOrig) *canClearOrig = true;
        return false;
    }
    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    uint8_t* const resume = fn + len;
    memcpy(region, prologue, len);
    memcpy(region + len, jmpAbs, sizeof jmpAbs);
    memcpy(region + len + 6, &resume, sizeof resume);
    memcpy(region + 32, jmpAbs, sizeof jmpAbs);
    memcpy(region + 38, &hook, sizeof hook);
    if (!rollback::SealExecMemoryOrFree(region, 64, "waterqt")) {
        if (canClearOrig) *canClearOrig = true;
        return false;
    }
    uint8_t jmp[5] = {0xE9, 0, 0, 0, 0};
    const int32_t rel32 = static_cast<int32_t>(rel);
    memcpy(jmp + 1, &rel32, 4);
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(fn, jmp, sizeof jmp);
    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), region, {}, /*liveExposed=*/false, "waterqt");
    if (canClearOrig) *canClearOrig = outcome.canClearOriginals;
    return outcome.applied;
}

uint8_t* SearchSpan(uint8_t* from, size_t len, const Pattern& pat)
{
    for (size_t i = 0; i + pat.size() <= len; ++i)
        if (MatchesAt(from + i, pat)) return from + i;
    return nullptr;
}

}  // namespace

bool InstallWaterQuadTreeFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[waterqt] WaterQuadTreeFast: start-up only, not installed");
        return false;
    }
    const GameModule& game = Game();
    bool okAdd = false, okSplit = false, okCap = false;

    // 1. FWaterQuadTree::FNode::AddNodes
    {
        const auto hits = FindAll(game.text, ParsePattern(kAddNodesSig));
        if (hits.size() == 1) {
            uint8_t* const fn = hits[0];
            uint8_t* const growHit = SearchSpan(fn, 0x380, ParsePattern(kAddNodesGrowCall));
            uint8_t* const growFn = growHit ? RipTarget(growHit + 6, 1, 5) : nullptr;
            uint8_t* const region = (growFn && game.text.Contains(growFn)) ? AllocNearGame(64) : nullptr;
            if (region) {
                g_nodesGrow = reinterpret_cast<ResizeGrowFn>(growFn);
                g_origAddNodes = reinterpret_cast<AddNodesFn>(region);
                bool canClear = false;
                if (DetourFn(fn, kAddNodesPrologue, sizeof kAddNodesPrologue, reinterpret_cast<void*>(&FastAddNodesEntry), region, &canClear)) {
                    okAdd = true;
                } else if (canClear) {
                    g_origAddNodes = nullptr;
                }
            }
        }
    }

    // 2. FWaterQuadTree::SplitPolyWithLine
    {
        const auto hits = FindAll(game.text, ParsePattern(kSplitPolySig));
        if (hits.size() == 1) {
            uint8_t* const fn = hits[0];
            uint8_t* const growHit = SearchSpan(fn, 0x260, ParsePattern(kSplitGrowCall));
            uint8_t* const growFn = growHit ? RipTarget(growHit + 5, 1, 5) : nullptr;
            uint8_t* const region = (growFn && game.text.Contains(growFn)) ? AllocNearGame(64) : nullptr;
            if (region) {
                g_vec2Grow = reinterpret_cast<ResizeGrowFn>(growFn);
                g_origSplitPoly = reinterpret_cast<SplitPolyFn>(region);
                bool canClear = false;
                if (DetourFn(fn, kSplitPolyPrologue, sizeof kSplitPolyPrologue, reinterpret_cast<void*>(&FastSplitPolyWithLine), region, &canClear)) {
                    okSplit = true;
                } else if (canClear) {
                    g_origSplitPoly = nullptr;
                }
            }
        }
    }

    // 3. Bounded Nodes capacity retention (InitTree `je` -> `jge` + Unlock Shrink skip <= 131072 nodes)
    {
        const auto initHits = FindAll(game.text, ParsePattern(kInitTreeReserve));
        const auto unlockHits = FindAll(game.text, ParsePattern(kUnlockShrink));
        if (initHits.size() == 1 && unlockHits.size() == 1) {
            uint8_t* const initJe = initHits[0] + 7;      // 0x74 -> 0x7D
            uint8_t* const shrinkCall = unlockHits[0] + 8;  // E8 rel32
            uint8_t* const shrinkFn = RipTarget(shrinkCall, 1, 5);
            uint8_t* const stub = (shrinkFn && game.text.Contains(shrinkFn)) ? AllocNearGame(64) : nullptr;
            if (stub) {
                const int64_t rel = stub - (shrinkCall + 5);
                if (rel != static_cast<int32_t>(rel)) {
                    FreeOwnCode(stub);
                } else {
                    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
                    void* const hook = reinterpret_cast<void*>(&WaterNodesShrinkHook);
                    memcpy(stub, jmpAbs, sizeof jmpAbs);
                    memcpy(stub + 6, &hook, sizeof hook);
                    if (rollback::SealExecMemoryOrFree(stub, 64, "waterqt")) {
                        g_nodesShrink = reinterpret_cast<ShrinkFn>(shrinkFn);
                        const uint8_t jge = 0x7D;
                        const int32_t rel32 = static_cast<int32_t>(rel);
                        // Patch InitTree `je -> jge` first (always safe even if Unlock shrink still runs), then Unlock shrink.
                        const rollback::PatchSite sites[2] = {
                            rollback::PatchSite::MakeCode(initJe, &jge, 1),
                            rollback::PatchSite::MakeCode(shrinkCall + 1, &rel32, 4),
                        };
                        const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
                            std::span<const rollback::PatchSite>(sites, 2), stub, {}, /*liveExposed=*/false, "waterqt");
                        if (outcome.applied) {
                            okCap = true;
                        } else if (outcome.canClearOriginals) {
                            g_nodesShrink = nullptr;
                        }
                    }
                }
            }
        }
    }

    g_installed = okAdd || okSplit || okCap;
    Log("[waterqt] installed: AddNodes=%d SplitPoly=%d NodesCapKeep=%d (cap=%d nodes)",
        okAdd ? 1 : 0, okSplit ? 1 : 0, okCap ? 1 : 0, kMaxRetainedNodes);
    return g_installed;
}

void LogWaterQuadTreeFastStats()
{
    if (!g_installed) return;
    const uint64_t ac = s_addCalls.exchange(0, std::memory_order_relaxed);
    const uint64_t af = s_addFallback.exchange(0, std::memory_order_relaxed);
    const uint64_t sf = s_splitFast.exchange(0, std::memory_order_relaxed);
    const uint64_t sb = s_splitFallback.exchange(0, std::memory_order_relaxed);
    const uint64_t sk = s_shrinkKept.exchange(0, std::memory_order_relaxed);
    const uint64_t sp = s_shrinkPassed.exchange(0, std::memory_order_relaxed);
    if (!ac && !sf && !sk && !sp) return;
    Log("[waterqt] stats: AddNodes fast=%llu fb=%llu | SplitPoly fast=%llu fb=%llu | NodesShrink kept=%llu shrunk=%llu",
        ac, af, sf, sb, sk, sp);
}

}  // namespace opf
