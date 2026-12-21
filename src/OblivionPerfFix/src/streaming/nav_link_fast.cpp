// NavLinkFast:
//  1. Flat tileIndex-indexed reusable cache + single flat PortalEdge pool (ZERO std::unordered_map lookups, ZERO
//     per-tile std::vector heap allocations, ZERO clear-and-reallocate churn per chunk).
//  2. Direct inline FastConnectExtLinks for safe tiles & even sides (100% of real world navmesh edges):
//     - Eliminates 116k+ dtAlloc(0x180)/dtFree calls inside dtNavMesh::connectExtLinks
//     - Eliminates scanning non-portal polygons/edges and eliminates 30-cycle `idiv` vertex wrap
//     - Precomputes per-portal-edge slabCoord, [amin, amax], [aymin, aymax] ONCE per tile instead of per neighbour
//     - Eliminates 256-byte proxy copies and 500k+ dtNavMesh::findConnectingPolys call frames
//     - Uses exact IEEE-754 Detour overlapSlabs math + the game's own getHeightFromDMesh & connectClusterLink
//     - 100% byte-identical links, order, bmin/bmax, and cluster links on the exact same frame (verified by selftest).
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace opf {
namespace {

// dtNavMesh::findConnectingPolys (build 19115871 exe+0x4174C30)
constexpr char kFind[] =
    "41 55 41 56 48 81 EC 98 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 D0 00 00 00 4C 8B B4 24 D8 01 00 00 "
    "4C 8B E9 48 8B 8C 24 E8 01 00 00";
// its loop set-up at +0x195
constexpr char kFindShape[] =
    "45 8B 85 F8 00 00 00 33 F6 B8 00 80 00 00 F2 0F 11 64 24 40 0F 11 84 24 A0 00 00 00 44 0F B7 CB 49 8B CE F2 0F 10 "
    "42 10 66 44 0B C8 49 2B 8D E8 00 00 00 48 B8 0D C3 30 0C C3 30 0C C3 48 F7 E9 F2 0F 11 84 24 B0 00 00 00 49 8B 46 "
    "08 8B FE 48 03 D1 66 44 89 4C 24 20 48 C1 FA 07 41 8B C8 4C 8B D2 89 74 24 24 49 C1 EA 3F 44 8B FE 4C 03 D2 41 8B "
    "16 45 8B D2 49 D3 E2 41 8B 8D F4 00 00 00 41 03 C8 48 D3 E2 4C 0B D2 4C 89 54 24 48 66 3B 70 04";
constexpr size_t kFindShapeAt = 0x195;
// dtNavMesh::getHeightFromDMesh (exe+0x417B4A0)
constexpr char kHeight[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 20 57 41 54 41 55 41 56 41 57 48 83 EC 40 4D 8B E8 48 8B D9 48 85 C9 "
    "0F 84 ?? ?? ?? ?? 85 D2 0F 88 ?? ?? ?? ?? 48 8B 41 08 44 0F B7 48 12 41 3B D1";
// dtNavMesh::connectExtLinks (exe+0x4171090) and its findConnectingPolys call (+0x20C)
constexpr char kConnect[] =
    "48 85 D2 0F 84 ?? ?? ?? ?? 48 8B C4 44 89 48 20 48 89 48 08 57 41 56 41 57 48 81 EC E0 00 00 00 48 89 58 18 48 8B "
    "FA 4C 8B F1 48 89 70 D8 BB 10 00 00 00 33 D2 B9 80 01 00 00";
constexpr char kFindCall[] = "4C 89 7C 24 28 89 44 24 20 E8";
constexpr size_t kConnectSpan = 0x500;
// dtNavMesh::connectClusterLink (exe+0x4170F10)
constexpr char kClusterLink[] =
    "48 89 5C 24 18 57 48 83 EC 30 44 8B 5C 24 60 4D 8B D1 48 8B DA 48 8B F9 49 3B D1 75 09 45 3B C3";
// dtNavMesh::addTile (exe+0x416E640): its 4 connectExtLinks calls
constexpr char kAddTile[] =
    "41 55 48 81 EC 90 0D 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 50 0D 00 00 66 83 3A 07";
constexpr size_t kAddTileSpan = 0xB80;
// dtNavMesh::removeTile (exe+0x4184B40) and dtNavMesh::unconnectExtLinks (exe+0x4185FE0)
constexpr char kRemoveTile[] =
    "4C 89 4C 24 20 53 57 41 54 41 55 41 56 48 81 EC 40 01 00 00 4D 8B E8 4C 8B F1 48 85 D2 0F 84 7F 03 00 00 44 8B 99 F8 00";
constexpr size_t kRemoveTileSpan = 0x3A0;
constexpr char kUnconnect[] =
    "48 85 D2 0F 84 57 02 00 00 55 41 55 48 83 EC 38 4D 8B E8 4C 8B D2 48 8B E9 4D 85 C0 0F 84 37 02 00 00 44 8B 81 F8 00 00";
// UNavigationDataChunk::AttachTiles / DetachTiles wrappers (exe+0x41E93A0 / exe+0x41EB910):
// both call GetActiveTileCoords (exe+0x41CED20) once and then run O(N^2) AddUnique / RemoveSwap+Shrink per tile!
constexpr char kAttachWrap[] =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 30 48 8B F9 49 8B D8 49 8B C8 48 8B F2 E8 ?? ?? ?? ?? "
    "48 8B C8 E8 ?? ?? ?? ?? 84 C0 4C 8B C3 48 8B D6 48 8B CF 41 0F 94 C1 44 88 4C 24 20 E8";
constexpr size_t kAttachCallAt = 0x3C;
constexpr char kDetachWrap[] =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 30 48 8B F9 49 8B D8 49 8B C8 48 8B F2 E8 ?? ?? ?? ?? "
    "48 8B C8 E8 ?? ?? ?? ?? 44 0F B6 C8 88 44 24 20 4C 8B C3 48 8B D6 48 8B CF E8";
constexpr size_t kDetachCallAt = 0x39;
// Inside AttachTiles: call SupportsStreaming; test al,al; je; mov rcx,r15; call GetActiveTileCoords; mov [rsp+70h],rax
constexpr char kAttachCoordsCall[] = "E8 ?? ?? ?? ?? 84 C0 74 0D 49 8B CF E8 ?? ?? ?? ?? 48 89 44 24 70";
constexpr size_t kAttachCoordsCallOff = 12;
// Inside AttachTiles: cmp eax,[r14+0Ch]; jbe; mov edx,r10d; mov rcx,r14; call TArray<FIntPoint>::ResizeGrow
constexpr char kAttachGrowCall[] = "41 3B 46 0C 76 0B 41 8B D2 49 8B CE E8";
constexpr size_t kAttachGrowCallOff = 12;
// Inside DetachTiles: call SupportsStreaming; test al,al; je; mov rcx,rsi; call GetActiveTileCoords; mov [rbp-80h],rax
constexpr char kDetachCoordsCall[] = "E8 ?? ?? ?? ?? 84 C0 74 0C 48 8B CE E8 ?? ?? ?? ?? 48 89 45 80";
constexpr size_t kDetachCoordsCallOff = 12;
// Inside DetachTiles: mov rcx,rsi; call GetDetourNavMesh; mov [rbp-78h],rax; mov r12,rax
constexpr char kDetachGetNavCall[] = "48 8B CE E8 ?? ?? ?? ?? 48 89 45 88 4C 8B E0 48 85 C0";
constexpr size_t kDetachGetNavCallOff = 3;
// Inside DetachTiles: mov r9d,[r13+10h]; mov rcx,r12; mov r8d,[r13+0Ch]; mov edx,[r13+8]; call dtNavMesh::getTileAt
constexpr char kDetachGetTileAt[] = "45 8B 4D 10 49 8B CC 45 8B 45 0C 41 8B 55 08 E8";
constexpr size_t kDetachGetTileAtOff = 15;
// Inside DetachTiles: test r15b,r15b; je; mov rcx,r14; call TArray<FIntPoint>::Shrink
constexpr char kDetachShrinkCall[] = "45 84 FF 74 08 49 8B CE E8";
constexpr size_t kDetachShrinkCallOff = 8;
// UNavigationSystemV1::AddNavigationDataChunk (exe+0x4823850)
constexpr char kAddChunk[] = "48 89 5C 24 18 57 48 83 EC 20 48 8B D9 41 B0 01 48 81 C1 ?? ?? ?? ?? 48 8B FA E8";

constexpr size_t kTileSize = 0xA8, kPolySize = 0x20, kLinkSize = 0x10;
constexpr double kEps = static_cast<double>(0.01f);  // 0.009999999776482582 (exact UE 5.3 Detour constant)

struct FIntPointArray {
    uint64_t* data;
    int32_t num;
    int32_t max;
};

using FindFn = int (*)(void*, const double*, const double*, void*, uint64_t, uint8_t*, uint64_t, void*);
using ConnectFn = void (*)(void*, uint8_t*, uint8_t*, uint64_t, uint64_t);
using UnconnectFn = void (*)(void*, uint8_t*, uint8_t*);
using ChunkFn = void (*)(void*, void*);
using GetHeightFn = double (*)(const uint8_t* tile, int32_t polyIdx, const double* pos);
using ClusterLinkFn = void (*)(void* nav, uint8_t* tile0, uint32_t c0, uint8_t* tile1, uint32_t c1, uint8_t flags, uint8_t bCheck);
using ConsResizeFn = void (*)(void* cons, int32_t newSize);
using AttachTilesFn = void* (*)(void* chunk, void* outResult, void* navMesh, uint8_t a4, uint8_t a5);
using DetachTilesFn = void* (*)(void* chunk, void* outResult, void* navMesh, uint8_t a4, uint8_t a5);
using GetActiveCoordsFn = FIntPointArray* (*)(void* navMesh);
using GetDetourNavFn = void* (*)(void* navMesh);
using GetTileAtFn = void* (*)(void* nav, int32_t x, int32_t y, int32_t layer);
using CoordsGrowFn = void (*)(FIntPointArray* arr, int32_t oldNum);
using CoordsShrinkFn = void (*)(FIntPointArray* arr);

FindFn g_find = nullptr;
ConnectFn g_connect = nullptr;
UnconnectFn g_unconnect = nullptr;
UnconnectFn g_unconnectCluster = nullptr;
ChunkFn g_addChunk = nullptr, g_removeChunk = nullptr;
GetHeightFn g_getHeight = nullptr;
ClusterLinkFn g_connectCluster = nullptr;
ConsResizeFn g_consResize = nullptr;
AttachTilesFn g_attachTiles = nullptr;
DetachTilesFn g_detachTiles = nullptr;
GetActiveCoordsFn g_getActiveCoords = nullptr;
GetDetourNavFn g_getDetourNav = nullptr;
GetTileAtFn g_getTileAt = nullptr;
CoordsGrowFn g_coordsGrow = nullptr;
CoordsShrinkFn g_coordsShrink = nullptr;
bool g_coordsFastReady = false;
bool g_installed = false;
std::atomic<int> g_mode{0};

struct Cons {  // dtChunkArray<FConnectingPolyData>
    uint8_t* data;
    int32_t size;
    int32_t cap;
};
constexpr size_t kEntry = 0x18;  // {double min, double max, dtPolyRef ref}

// Pre-extracted portal edge on an even side (0, 2, 4, 6).
struct PortalEdge {
    double slab;      // X for sides 0/4, Z for sides 2/6
    double tmin;      // min(u0, u1) along tangent axis (Z for 0/4, X for 2/6)
    double tmax;      // max(u0, u1)
    double ymin;      // Y at tmin
    double ymax;      // Y at tmax
    double v0[3];     // first edge vertex (for getHeightFromDMesh and bmin/bmax)
    double s0, s1;    // raw tangent coords of v0, v1 (for bmin/bmax)
    uint16_t polyIdx;
    uint8_t edgeIdx;
    uint8_t dir;      // 0, 2, 4, 6
    uint8_t exact;    // 1 if (nei & 0xFFF8) == 0x8000 (matches findConnectingPolys' exact marker)
    uint8_t pad[3];
};

struct TileMeta {
    uint32_t gen = 0;
    uint32_t salt = 0;
    const void* header = nullptr;
    uint16_t polyCount = 0;
    uint8_t dirs = 0;
    uint8_t exact = 0;
    uint8_t unsafe = 0;
    uint8_t bigDir = 0;
    // Slices into TileCache::edges (srcAll for side==-1 in poly/edge order; per-side slices for 0,2,4,6)
    uint32_t srcAllOff = 0, srcAllCnt = 0;
    uint32_t srcSideOff[4] = {}, srcSideCnt[4] = {};  // index = side >> 1
    uint32_t dstSideOff[4] = {}, dstSideCnt[4] = {};  // exact edges on side, sorted by (polyIdx, edgeIdx)
};

// Lightweight detach-only portal-polygon index: scans ONLY dtPoly headers (ZERO verts reads, ZERO double math,
// ZERO 80-byte PortalEdge copies) so RemoveTile -> UnconnectHook never triggers full BuildTileMeta on cache misses.
struct UnconnectMeta {
    uint32_t gen = 0;
    uint32_t salt = 0;
    const void* header = nullptr;
    uint16_t polyCount = 0;
    uint8_t dirs = 0;
    uint8_t unsafe = 0;
    uint8_t bigDir = 0;
    uint8_t pad = 0;
    uint32_t allOff = 0, allCnt = 0;
    uint32_t sideOff[4] = {}, sideCnt[4] = {};
};

// Zero-alloc per-thread flat cache: reused across chunks without freeing memory!
struct TileCache {
    uint32_t gen = 1;
    const uint8_t* lastTilesBase = nullptr;
    std::vector<TileMeta> slots;        // direct-indexed by tileIndex = (tile - m_tiles) / 0xA8
    std::vector<PortalEdge> edges;      // flat pool for all portal edges in the current chunk
    std::unordered_map<const uint8_t*, TileMeta> fallback;  // only when nav == nullptr (selftest skip)
    std::vector<PortalEdge> tmpSide[4]; // scratch reused while building one tile
    std::vector<PortalEdge> tmpDst[4];
    std::vector<UnconnectMeta> uSlots;  // direct-indexed lightweight detach metadata
    std::vector<uint16_t> uPolys;       // flat pool of deduplicated portal polygon indices
    std::unordered_map<const uint8_t*, UnconnectMeta> uFallback;
    std::vector<uint16_t> uTmpSide[4];

    void ResetScope()
    {
        if (++gen == 0) {
            gen = 1;
            for (auto& s : slots) s.gen = 0;
            for (auto& u : uSlots) u.gen = 0;
        }
        edges.clear();
        if (!fallback.empty()) fallback.clear();
        uPolys.clear();
        if (!uFallback.empty()) uFallback.clear();
    }
};

TileCache& Cache()
{
    thread_local TileCache c;
    return c;
}
thread_local int t_connectDepth = 0;
thread_local int t_chunkDepth = 0;

// counters (all threads), reset by the report
std::atomic<uint64_t> s_connects{0}, s_skipNoEdge{0}, s_skipNoCand{0}, s_directConnects{0};
std::atomic<uint64_t> s_unconnectFast{0}, s_unconnectFb{0}, s_unconnectDiag{0}, s_unconnectOffMesh{0};
std::atomic<uint64_t> s_coordsAdds{0}, s_coordsRemoves{0}, s_coordsRebuilds{0};
std::atomic<uint64_t> s_finds{0}, s_findsFast{0}, s_polysScanned{0}, s_candidates{0};
std::atomic<uint64_t> s_chunks{0}, s_chunkTicks{0}, s_chunkMax{0}, s_removes{0}, s_removeTicks{0}, s_removeMax{0};

inline uint16_t U16(const uint8_t* p) { return util::ReadUnaligned<uint16_t>(p); }
inline uint32_t U32(const uint8_t* p) { return util::ReadUnaligned<uint32_t>(p); }
inline int32_t I32(const uint8_t* p) { return util::ReadUnaligned<int32_t>(p); }
template <class T> inline T* Ptr(const uint8_t* p) { return util::ReadUnaligned<T*>(p); }

// ---- O(1) hash index mirroring ARecastNavMesh::ActiveTileCoords (TArray<FIntPoint>) ----
// Eliminates O(M*N) linear scans in AttachTiles (AddUnique) and DetachTiles (RemoveSwap + per-tile Shrink).
struct CoordsHashIndex {
    struct Slot {
        uint64_t key = 0;
        int32_t idx = -1;
        uint8_t state = 0;  // 0 empty, 1 used, 2 tombstone
        uint8_t dup = 0;    // 1 = key occurred multiple times in array at Rebuild (use linear RemoveAllSwap)
    };
    std::vector<Slot> table;
    size_t mask = 0;
    size_t used = 0;
    size_t tombstones = 0;
    bool hasAnyDup = false;

    static uint64_t HashKey(uint64_t k)
    {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        return k ^ (k >> 33);
    }

    // Rebuilds cleanly from the authoritative ActiveTileCoords array once per outer AttachTiles/DetachTiles call:
    // O(N + M) per chunk with zero cross-call staleness against in-place engine rewrites or live mode switches.
    void Rebuild(const FIntPointArray* a)
    {
        s_coordsRebuilds.fetch_add(1, std::memory_order_relaxed);
        const int32_t n = (a && a->num > 0) ? a->num : 0;
        size_t cap = 64;
        while (cap < static_cast<size_t>(n) * 4) cap <<= 1;
        table.assign(cap, Slot{});
        mask = cap - 1;
        used = 0;
        tombstones = 0;
        hasAnyDup = false;
        if (a && a->data && n > 0) {
            for (int32_t i = 0; i < n; ++i) InsertRaw(a->data[i], i);
        }
    }

    void InsertRaw(uint64_t key, int32_t idx)
    {
        size_t pos = static_cast<size_t>(HashKey(key)) & mask;
        size_t firstTomb = ~size_t{0};
        for (;;) {
            Slot& s = table[pos];
            if (s.state == 0) {
                Slot& dst = (firstTomb != ~size_t{0}) ? table[firstTomb] : s;
                if (firstTomb != ~size_t{0}) --tombstones;
                dst.key = key;
                dst.idx = idx;
                dst.state = 1;
                dst.dup = 0;
                ++used;
                return;
            }
            if (s.state == 1) {
                if (s.key == key) {
                    s.dup = 1;
                    hasAnyDup = true;
                    return;
                }
            } else if (firstTomb == ~size_t{0}) {
                firstTomb = pos;
            }
            pos = (pos + 1) & mask;
        }
    }

    Slot* FindSlot(uint64_t key)
    {
        if (table.empty()) return nullptr;
        size_t pos = static_cast<size_t>(HashKey(key)) & mask;
        for (;;) {
            Slot& s = table[pos];
            if (s.state == 0) return nullptr;
            if (s.state == 1 && s.key == key) return &s;
            pos = (pos + 1) & mask;
        }
    }

    // Assumes Rebuild(a) was called at the start of the current outer batch.
    bool AddUniqueInBatch(FIntPointArray* a, uint64_t key, CoordsGrowFn growFn)
    {
        if (table.empty() || (used + tombstones + 1) * 2 >= table.size()) Rebuild(a);
        if (FindSlot(key)) return false;
        const int32_t oldNum = a->num;
        a->num = oldNum + 1;
        if (a->num > a->max) growFn(a, oldNum);
        a->data[oldNum] = key;
        InsertRaw(key, oldNum);
        return true;
    }

    // Matches stock DetachTiles (exe+0x41EBC05..69): removes EVERY matching XY occurrence (RemoveAllSwap).
    bool RemoveAllSwapInBatch(FIntPointArray* a, uint64_t key)
    {
        if (table.empty()) Rebuild(a);
        Slot* s = FindSlot(key);
        if (!s) return false;
        if (s->dup || hasAnyDup) {
            bool removed = false;
            for (int32_t i = a->num - 1; i >= 0; --i) {
                if (a->data[i] == key) {
                    const int32_t lastIdx = a->num - 1;
                    if (i != lastIdx) a->data[i] = a->data[lastIdx];
                    a->num = lastIdx;
                    removed = true;
                }
            }
            if (removed) Rebuild(a);
            return removed;
        }
        const int32_t idx = s->idx;
        if (idx < 0 || idx >= a->num || a->data[idx] != key) {
            Rebuild(a);
            s = FindSlot(key);
            if (!s) return false;
        }
        const int32_t rmIdx = s->idx;
        const int32_t lastIdx = a->num - 1;
        s->state = 2;
        s->idx = -1;
        --used;
        ++tombstones;
        if (rmIdx != lastIdx) {
            const uint64_t movedKey = a->data[lastIdx];
            a->data[rmIdx] = movedKey;
            if (Slot* ms = FindSlot(movedKey)) ms->idx = rmIdx;
        }
        a->num = lastIdx;
        return true;
    }

#ifdef OPF_SELFTEST
    // Convenience wrappers (for unit tests) that rebuild cleanly from authoritative array first.
    bool AddUnique(FIntPointArray* a, uint64_t key, CoordsGrowFn growFn)
    {
        Rebuild(a);
        return AddUniqueInBatch(a, key, growFn);
    }

    bool RemoveSwap(FIntPointArray* a, uint64_t key)
    {
        Rebuild(a);
        return RemoveAllSwapInBatch(a, key);
    }
#endif
};

CoordsHashIndex& CoordsIndex()
{
    thread_local CoordsHashIndex idx;
    return idx;
}
thread_local bool t_suppressCoords = false;
thread_local FIntPointArray* t_capturedCoords = nullptr;
thread_local std::vector<uint8_t> t_wasAttached;
thread_local std::vector<uint64_t> t_detachKeys;

FIntPointArray* GetActiveCoordsHook(void* navMesh)
{
    FIntPointArray* const arr = g_getActiveCoords(navMesh);
    if (t_suppressCoords && g_mode.load(std::memory_order_relaxed) == 1) {
        t_capturedCoords = arr;
        return nullptr;
    }
    return arr;
}

void* AttachTilesHook(void* chunk, void* outResult, void* navMesh, uint8_t a4, uint8_t a5)
{
    if (!g_coordsFastReady || g_mode.load(std::memory_order_relaxed) != 1 || !chunk || !navMesh || t_suppressCoords)
        return g_attachTiles(chunk, outResult, navMesh, a4, a5);

    const auto* const chunkBytes = static_cast<const uint8_t*>(chunk);
    const uint8_t* const tilesPtr = Ptr<uint8_t>(chunkBytes + 0x30);
    const int32_t numTiles = I32(chunkBytes + 0x38);
    if (!tilesPtr || numTiles <= 0 || numTiles > 65536)
        return g_attachTiles(chunk, outResult, navMesh, a4, a5);

    t_wasAttached.resize(static_cast<size_t>(numTiles));
    for (int32_t i = 0; i < numTiles; ++i)
        t_wasAttached[static_cast<size_t>(i)] = tilesPtr[static_cast<size_t>(i) * 0x48 + 0x40];

    t_suppressCoords = true;
    t_capturedCoords = nullptr;
    void* const ret = g_attachTiles(chunk, outResult, navMesh, a4, a5);
    t_suppressCoords = false;

    FIntPointArray* const arr = t_capturedCoords;
    t_capturedCoords = nullptr;
    if (arr) {
        const uint8_t* const tilesAfter = Ptr<uint8_t>(chunkBytes + 0x30);
        const int32_t numAfter = I32(chunkBytes + 0x38);
        const int32_t n = (numAfter == numTiles && tilesAfter) ? numTiles : 0;
        auto& idx = CoordsIndex();
        bool built = false;
        uint64_t added = 0;
        for (int32_t i = 0; i < n; ++i) {
            const uint8_t* const tileEntry = tilesAfter + static_cast<size_t>(i) * 0x48;
            if (t_wasAttached[static_cast<size_t>(i)] == 0 && tileEntry[0x40] != 0) {
                if (!built) {
                    idx.Rebuild(arr);
                    built = true;
                }
                uint64_t key = 0;
                memcpy(&key, tileEntry + 0x08, 8);
                idx.AddUniqueInBatch(arr, key, g_coordsGrow);
                ++added;
            }
        }
        if (added) s_coordsAdds.fetch_add(added, std::memory_order_relaxed);
    }
    return ret;
}

void* DetachTilesHook(void* chunk, void* outResult, void* navMesh, uint8_t a4, uint8_t a5)
{
    if (!g_coordsFastReady || g_mode.load(std::memory_order_relaxed) != 1 || !chunk || !navMesh || t_suppressCoords)
        return g_detachTiles(chunk, outResult, navMesh, a4, a5);

    const auto* const chunkBytes = static_cast<const uint8_t*>(chunk);
    const uint8_t* const tilesPtr = Ptr<uint8_t>(chunkBytes + 0x30);
    const int32_t numTiles = I32(chunkBytes + 0x38);
    void* const detourNav = g_getDetourNav(navMesh);
    if (!detourNav || !tilesPtr || numTiles <= 0 || numTiles > 65536)
        return g_detachTiles(chunk, outResult, navMesh, a4, a5);

    t_detachKeys.clear();
    for (int32_t i = 0; i < numTiles; ++i) {
        const uint8_t* const tileEntry = tilesPtr + static_cast<size_t>(i) * 0x48;
        if (tileEntry[0x40] == 0) continue;
        const int32_t x = I32(tileEntry + 0x08);
        const int32_t y = I32(tileEntry + 0x0C);
        const int32_t layer = I32(tileEntry + 0x10);
        if (g_getTileAt(detourNav, x, y, layer) != nullptr) {
            uint64_t key = 0;
            memcpy(&key, tileEntry + 0x08, 8);
            t_detachKeys.push_back(key);
        }
    }

    t_suppressCoords = true;
    t_capturedCoords = nullptr;
    void* const ret = g_detachTiles(chunk, outResult, navMesh, a4, a5);
    t_suppressCoords = false;

    FIntPointArray* const arr = t_capturedCoords;
    t_capturedCoords = nullptr;
    if (arr && !t_detachKeys.empty()) {
        auto& idx = CoordsIndex();
        idx.Rebuild(arr);
        bool anyRemoved = false;
        uint64_t rmCount = 0;
        for (uint64_t key : t_detachKeys) {
            if (idx.RemoveAllSwapInBatch(arr, key)) {
                anyRemoved = true;
                ++rmCount;
            }
        }
        if (anyRemoved) {
            g_coordsShrink(arr);
            s_coordsRemoves.fetch_add(rmCount, std::memory_order_relaxed);
        }
    }
    return ret;
}

void BuildTileMeta(TileCache& c, TileMeta& t, const uint8_t* tile, uint32_t salt, const uint8_t* header, uint16_t polyCount)
{
    t.gen = c.gen;
    t.salt = salt;
    t.header = header;
    t.polyCount = polyCount;
    t.dirs = 0;
    t.exact = 0;
    t.unsafe = !header ? 1 : 0;
    t.bigDir = 0;
    t.srcAllOff = t.srcAllCnt = 0;
    for (int k = 0; k < 4; ++k) {
        t.srcSideOff[k] = t.srcSideCnt[k] = 0;
        t.dstSideOff[k] = t.dstSideCnt[k] = 0;
        c.tmpSide[k].clear();
        c.tmpDst[k].clear();
    }
    if (!header) return;

    const uint8_t* const polys = Ptr<uint8_t>(tile + 0x10);
    const double* const verts = Ptr<double>(tile + 0x18);
    const uint32_t allStart = static_cast<uint32_t>(c.edges.size());

    for (unsigned i = 0; i < polyCount; ++i) {
        const uint8_t* const poly = polys + i * kPolySize;
        const unsigned nv = poly[0x1E];
        if (nv > 6) {
            t.unsafe = 1;
            continue;
        }
        for (unsigned j = 0; j < nv; ++j) {
            const uint16_t nei = U16(poly + 0x10 + 2 * j);
            if (!(nei & 0x8000u)) continue;
            const unsigned dir = nei & 0xFFu;
            if (dir < 8) t.dirs |= static_cast<uint8_t>(1u << dir);
            else t.bigDir = 1;

            const bool isExact = ((nei & 0xFFF8u) == 0x8000u);
            if (isExact) t.exact |= static_cast<uint8_t>(1u << (nei & 7u));

            // Only pre-extract geometry for even sides (0, 2, 4, 6)
            if ((dir & ~6u) == 0 && verts) {
                const uint16_t vi0 = U16(poly + 4 + 2 * j);
                const unsigned j1 = (j + 1 < nv) ? (j + 1) : 0;
                const uint16_t vi1 = U16(poly + 4 + 2 * j1);
                const double* const va = verts + static_cast<size_t>(vi0) * 3;
                const double* const vb = verts + static_cast<size_t>(vi1) * 3;

                PortalEdge e;
                e.polyIdx = static_cast<uint16_t>(i);
                e.edgeIdx = static_cast<uint8_t>(j);
                e.dir = static_cast<uint8_t>(dir);
                e.exact = isExact ? 1 : 0;
                e.v0[0] = va[0]; e.v0[1] = va[1]; e.v0[2] = va[2];

                const bool xz = (dir == 0 || dir == 4);
                e.slab = xz ? va[0] : va[2];
                e.s0 = xz ? va[2] : va[0];
                e.s1 = xz ? vb[2] : vb[0];
                if (e.s0 < e.s1) {
                    e.tmin = e.s0; e.tmax = e.s1;
                    e.ymin = va[1]; e.ymax = vb[1];
                } else {
                    e.tmin = e.s1; e.tmax = e.s0;
                    e.ymin = vb[1]; e.ymax = va[1];
                }
                c.edges.push_back(e);
                const unsigned sk = dir >> 1;
                c.tmpSide[sk].push_back(e);
                if (isExact) c.tmpDst[sk].push_back(e);
            }
        }
    }
    t.srcAllOff = allStart;
    t.srcAllCnt = static_cast<uint32_t>(c.edges.size()) - allStart;
    for (int k = 0; k < 4; ++k) {
        if (!c.tmpSide[k].empty()) {
            t.srcSideOff[k] = static_cast<uint32_t>(c.edges.size());
            t.srcSideCnt[k] = static_cast<uint32_t>(c.tmpSide[k].size());
            c.edges.insert(c.edges.end(), c.tmpSide[k].begin(), c.tmpSide[k].end());
        }
        if (!c.tmpDst[k].empty()) {
            t.dstSideOff[k] = static_cast<uint32_t>(c.edges.size());
            t.dstSideCnt[k] = static_cast<uint32_t>(c.tmpDst[k].size());
            c.edges.insert(c.edges.end(), c.tmpDst[k].begin(), c.tmpDst[k].end());
        }
    }
}

TileMeta GetMeta(const void* nav, const uint8_t* tile)
{
    TileCache& c = Cache();
    const uint32_t salt = U32(tile);
    const uint8_t* const header = Ptr<uint8_t>(tile + 8);
    const uint16_t polyCount = header ? U16(header + 4) : 0;

    if (nav) {
        const uint8_t* const tilesBase = Ptr<uint8_t>(static_cast<const uint8_t*>(nav) + 0xE8);
        if (tilesBase && tile >= tilesBase) {
            const uint64_t diff = static_cast<uint64_t>(tile - tilesBase);
            const uint64_t idx = diff / kTileSize;
            if (idx * kTileSize == diff && idx < 262144u) {
                if (c.lastTilesBase != tilesBase) {
                    c.lastTilesBase = tilesBase;
                    c.ResetScope();
                }
                if (idx >= c.slots.size()) c.slots.resize(static_cast<size_t>(idx) + 64);
                TileMeta& m = c.slots[static_cast<size_t>(idx)];
                if (m.gen == c.gen && header && m.header == header && m.salt == salt && m.polyCount == polyCount) return m;
                BuildTileMeta(c, m, tile, salt, header, polyCount);
                return m;
            }
        }
    }
    TileMeta& m = c.fallback[tile];
    if (m.gen == c.gen && header && m.header == header && m.salt == salt && m.polyCount == polyCount) return m;
    BuildTileMeta(c, m, tile, salt, header, polyCount);
    return m;
}

void BuildUnconnectMeta(TileCache& c, UnconnectMeta& u, const uint8_t* tile, uint32_t salt, const uint8_t* header, uint16_t polyCount)
{
    u.gen = c.gen;
    u.salt = salt;
    u.header = header;
    u.polyCount = polyCount;
    u.dirs = 0;
    u.unsafe = !header ? 1 : 0;
    u.bigDir = 0;
    u.allOff = u.allCnt = 0;
    for (int k = 0; k < 4; ++k) {
        u.sideOff[k] = u.sideCnt[k] = 0;
        c.uTmpSide[k].clear();
    }
    if (!header) return;

    const uint8_t* const polys = Ptr<uint8_t>(tile + 0x10);
    const uint32_t allStart = static_cast<uint32_t>(c.uPolys.size());
    for (unsigned i = 0; i < polyCount; ++i) {
        const uint8_t* const poly = polys + i * kPolySize;
        const unsigned nv = poly[0x1E];
        if (nv > 6) {
            u.unsafe = 1;
            continue;
        }
        uint8_t sideMask = 0;
        for (unsigned j = 0; j < nv; ++j) {
            const uint16_t nei = U16(poly + 0x10 + 2 * j);
            if (!(nei & 0x8000u)) continue;
            const unsigned dir = nei & 0xFFu;
            if (dir < 8) u.dirs |= static_cast<uint8_t>(1u << dir);
            else u.bigDir = 1;
            if ((dir & ~6u) == 0) sideMask |= static_cast<uint8_t>(1u << (dir >> 1));
        }
        if (sideMask) {
            c.uPolys.push_back(static_cast<uint16_t>(i));
            for (unsigned k = 0; k < 4; ++k)
                if (sideMask & (1u << k)) c.uTmpSide[k].push_back(static_cast<uint16_t>(i));
        }
    }
    u.allOff = allStart;
    u.allCnt = static_cast<uint32_t>(c.uPolys.size()) - allStart;
    for (int k = 0; k < 4; ++k) {
        if (!c.uTmpSide[k].empty()) {
            u.sideOff[k] = static_cast<uint32_t>(c.uPolys.size());
            u.sideCnt[k] = static_cast<uint32_t>(c.uTmpSide[k].size());
            c.uPolys.insert(c.uPolys.end(), c.uTmpSide[k].begin(), c.uTmpSide[k].end());
        }
    }
}

UnconnectMeta GetUnconnectMeta(const void* nav, const uint8_t* tile)
{
    TileCache& c = Cache();
    const uint32_t salt = U32(tile);
    const uint8_t* const header = Ptr<uint8_t>(tile + 8);
    const uint16_t polyCount = header ? U16(header + 4) : 0;

    if (nav) {
        const uint8_t* const tilesBase = Ptr<uint8_t>(static_cast<const uint8_t*>(nav) + 0xE8);
        if (tilesBase && tile >= tilesBase) {
            const uint64_t diff = static_cast<uint64_t>(tile - tilesBase);
            const uint64_t idx = diff / kTileSize;
            if (idx * kTileSize == diff && idx < 262144u) {
                if (c.lastTilesBase != tilesBase) {
                    c.lastTilesBase = tilesBase;
                    c.ResetScope();
                }
                if (idx >= c.uSlots.size()) c.uSlots.resize(static_cast<size_t>(idx) + 64);
                UnconnectMeta& u = c.uSlots[static_cast<size_t>(idx)];
                if (u.gen == c.gen && header && u.header == header && u.salt == salt && u.polyCount == polyCount) return u;
                BuildUnconnectMeta(c, u, tile, salt, header, polyCount);
                return u;
            }
        }
    }
    UnconnectMeta& u = c.uFallback[tile];
    if (u.gen == c.gen && header && u.header == header && u.salt == salt && u.polyCount == polyCount) return u;
    BuildUnconnectMeta(c, u, tile, salt, header, polyCount);
    return u;
}

int SkipClassWithMeta(const TileMeta& ti, const TileMeta& gi, uint64_t side64)
{
    if (ti.unsafe || gi.unsafe) return 0;
    const int32_t side = static_cast<int32_t>(static_cast<uint32_t>(side64));
    uint8_t dirs;
    if (side == -1) {
        if (ti.bigDir) return 0;
        dirs = ti.dirs;
    } else if (side >= 0 && side < 8) {
        dirs = ti.dirs & static_cast<uint8_t>(1u << side);
    } else {
        return 0;
    }
    if (!dirs) return 1;
    uint8_t need = 0;
    for (unsigned d = 0; d < 8; ++d)
        if (dirs & (1u << d)) need |= static_cast<uint8_t>(1u << ((d - 4) & 7u));
    return (need & gi.exact) ? 0 : 2;
}

#ifdef OPF_SELFTEST
int SkipClass(const void* nav, const uint8_t* tile, const uint8_t* target, uint64_t side64)
{
    if (tile == nullptr || target == nullptr) return 0;
    const TileMeta& ti = GetMeta(nav, tile);
    const TileMeta& gi = GetMeta(nav, target);
    return SkipClassWithMeta(ti, gi, side64);
}
#endif

// Exact Detour overlapSlabs + detail-mesh height check (100% IEEE-754 identical to exe+0x4174C30).
inline bool EdgeConnects(double walkableClimb, const uint8_t* fromTile, int32_t fromPolyIdx, const double* va,
                         double slabA, double amin, double amax, double aymin, double aymax,
                         const uint8_t* targetTile, unsigned oppSide, const PortalEdge& eb,
                         double& outMinT, double& outMaxT)
{
    if (std::fabs(slabA - eb.slab) > kEps) return false;
    const double minT = amin > eb.tmin ? amin : eb.tmin;
    const double maxT = amax < eb.tmax ? amax : eb.tmax;
    if (maxT - minT < kEps) return false;

    const double as = (aymax - aymin) / (amax - amin);
    const double ac = aymin - amin * as;
    const double bs = (eb.ymax - eb.ymin) / (eb.tmax - eb.tmin);
    const double bc = eb.ymin - eb.tmin * bs;

    const double dmin = (minT * bs + bc) - (minT * as + ac);
    const double dmax = (maxT * bs + bc) - (maxT * as + ac);
    if (!(dmin * dmax < 0.0)) {
        const double maxH = 2.0 * walkableClimb;
        const double maxH2 = maxH * maxH;
        uint8_t flags = 0;
        if (dmin * dmin <= maxH2) flags |= 2;
        if (dmax * dmax <= maxH2) flags |= 4;
        if (flags == 0) return false;
        if (flags == 2 || flags == 4) {
            const double tVal = (flags == 2) ? minT : maxT;
            double posA[3] = {va[0], va[1], va[2]};
            double posB[3] = {eb.v0[0], eb.v0[1], eb.v0[2]};
            if ((oppSide & ~4u) == 0) {
                posA[2] = tVal;
                posB[2] = tVal;
            } else {
                posA[0] = tVal;
                posB[0] = tVal;
            }
            const double hA = g_getHeight(fromTile, fromPolyIdx, posA);
            const double hB = g_getHeight(targetTile, eb.polyIdx, posB);
            if (std::fabs(hA - hB) > walkableClimb) return false;
        }
    }
    outMinT = minT;
    outMaxT = maxT;
    return true;
}

inline uint64_t TileRefBase(const void* nav, const uint8_t* tile)
{
    const auto* n = static_cast<const uint8_t*>(nav);
    const uint8_t* const tiles = Ptr<uint8_t>(n + 0xE8);
    const uint32_t tileBits = U32(n + 0xF4);
    const uint32_t polyBits = U32(n + 0xF8);
    const uint32_t salt = U32(tile);
    const int64_t index = (tile - tiles) / static_cast<int64_t>(kTileSize);
    return (static_cast<uint64_t>(static_cast<uint32_t>(index)) << (polyBits & 63)) |
           (static_cast<uint64_t>(salt) << ((tileBits + polyBits) & 63));
}

// Direct zero-alloc findConnectingPolys for even sides (used by selftest / fallback FindHook).
int DirectFind(void* nav, const double* va, const double* vb, const uint8_t* fromTile, int32_t fromPolyIdx,
               const uint8_t* targetTile, unsigned oppSide, Cons* cons, const TileMeta& gm)
{
    const unsigned sk = oppSide >> 1;
    const uint32_t cnt = gm.dstSideCnt[sk];
    if (cnt == 0) return 0;

    const bool xz = (oppSide == 0 || oppSide == 4);
    const double slabA = xz ? va[0] : va[2];
    const double u0 = xz ? va[2] : va[0];
    const double u1 = xz ? vb[2] : vb[0];
    double amin, amax, aymin, aymax;
    if (u0 < u1) {
        amin = u0; amax = u1; aymin = va[1]; aymax = vb[1];
    } else {
        amin = u1; amax = u0; aymin = vb[1]; aymax = va[1];
    }

    double walkableClimb;
    memcpy(&walkableClimb, static_cast<const uint8_t*>(nav) + 0x10, 8);
    const uint64_t baseRef = TileRefBase(nav, targetTile);
    const PortalEdge* const dstEdges = Cache().edges.data() + gm.dstSideOff[sk];

    int found = 0;
    int32_t lastPoly = -1;
    for (uint32_t i = 0; i < cnt; ++i) {
        const PortalEdge& eb = dstEdges[i];
        if (static_cast<int32_t>(eb.polyIdx) == lastPoly) continue;
        double minT, maxT;
        if (!EdgeConnects(walkableClimb, fromTile, fromPolyIdx, va, slabA, amin, amax, aymin, aymax, targetTile, oppSide, eb, minT, maxT))
            continue;
        lastPoly = eb.polyIdx;
        if (cons->size >= cons->cap && g_consResize) {
            g_consResize(cons, cons->size + 1);
            // resize increments size; write into size - 1
            uint8_t* out = cons->data + static_cast<size_t>(cons->size - 1) * kEntry;
            const uint64_t ref = static_cast<uint64_t>(eb.polyIdx) | baseRef;
            memcpy(out + 0x00, &minT, 8);
            memcpy(out + 0x08, &maxT, 8);
            memcpy(out + 0x10, &ref, 8);
        } else if (cons->size < cons->cap) {
            uint8_t* out = cons->data + static_cast<size_t>(cons->size) * kEntry;
            const uint64_t ref = static_cast<uint64_t>(eb.polyIdx) | baseRef;
            memcpy(out + 0x00, &minT, 8);
            memcpy(out + 0x08, &maxT, 8);
            memcpy(out + 0x10, &ref, 8);
            ++cons->size;
        } else {
            return -1;  // signal fallback
        }
        ++found;
    }
    return found;
}

// Direct zero-alloc replacement for dtNavMesh::connectExtLinks (for safe tiles & even sides).
void DirectConnectExtLinks(void* nav, uint8_t* tile, uint8_t* target, int32_t side, uint8_t updateCLinks,
                           const TileMeta& tm, const TileMeta& gm)
{
    double walkableClimb;
    memcpy(&walkableClimb, static_cast<const uint8_t*>(nav) + 0x10, 8);
    const uint64_t targetBaseRef = TileRefBase(nav, target);

    const uint8_t* const tileHeader = Ptr<uint8_t>(tile + 8);
    const uint8_t* const targetHeader = Ptr<uint8_t>(target + 8);
    uint8_t* const tilePolys = Ptr<uint8_t>(tile + 0x10);
    uint8_t* const tileLinks = Ptr<uint8_t>(tile + 0x20);
    const uint16_t* const tileClusters = updateCLinks ? Ptr<uint16_t>(tile + 0x78) : nullptr;
    const uint16_t* const targetClusters = (updateCLinks && tileClusters) ? Ptr<uint16_t>(target + 0x78) : nullptr;
    const uint16_t tileOffMeshBase = (tileClusters && targetClusters) ? U16(tileHeader + 0x1C) : 0;
    const uint16_t targetOffMeshBase = (tileClusters && targetClusters) ? U16(targetHeader + 0x1C) : 0;

    const PortalEdge* const pool = Cache().edges.data();
    const PortalEdge* srcBegin = nullptr;
    uint32_t srcCount = 0;
    if (side == -1) {
        srcBegin = pool + tm.srcAllOff;
        srcCount = tm.srcAllCnt;
    } else {
        const unsigned sk = static_cast<unsigned>(side) >> 1;
        srcBegin = pool + tm.srcSideOff[sk];
        srcCount = tm.srcSideCnt[sk];
    }

    for (uint32_t si = 0; si < srcCount; ++si) {
        const PortalEdge& ea = srcBegin[si];
        const unsigned dir = ea.dir;
        const unsigned oppSide = (dir - 4u) & 7u;
        const unsigned osk = oppSide >> 1;
        const uint32_t dcnt = gm.dstSideCnt[osk];
        if (dcnt == 0) continue;

        const PortalEdge* const dstBegin = pool + gm.dstSideOff[osk];
        uint8_t* const fromPoly = tilePolys + static_cast<size_t>(ea.polyIdx) * kPolySize;
        const double invSpan = 1.0 / (ea.s1 - ea.s0);

        int32_t lastPoly = -1;
        for (uint32_t di = 0; di < dcnt; ++di) {
            const PortalEdge& eb = dstBegin[di];
            if (static_cast<int32_t>(eb.polyIdx) == lastPoly) continue;
            double minT, maxT;
            if (!EdgeConnects(walkableClimb, tile, ea.polyIdx, ea.v0, ea.slab, ea.tmin, ea.tmax, ea.ymin, ea.ymax, target, oppSide, eb, minT, maxT))
                continue;
            lastPoly = eb.polyIdx;

            // Allocate dtLink from tile->linksFreeList (+4)
            const uint32_t linkIdx = U32(tile + 4);
            if (linkIdx != 0xFFFFFFFFu) {
                uint8_t* const link = tileLinks + static_cast<size_t>(linkIdx) * kLinkSize;
                const uint32_t nextFree = U32(link + 8);
                memcpy(tile + 4, &nextFree, 4);

                const uint64_t targetRef = static_cast<uint64_t>(eb.polyIdx) | targetBaseRef;
                const uint32_t prevFirst = U32(fromPoly);
                memcpy(link + 0x00, &targetRef, 8);
                memcpy(link + 0x08, &prevFirst, 4);
                link[0x0C] = ea.edgeIdx;
                link[0x0D] = static_cast<uint8_t>(dir);
                memcpy(fromPoly, &linkIdx, 4);

                // Compute bmin / bmax (exact match to exe+0x4171349..0x41713AC)
                const double t0 = (minT - ea.s0) * invSpan;
                const double t1 = (maxT - ea.s0) * invSpan;
                double lo = t0 < t1 ? t0 : t1;
                double hi = t0 > t1 ? t0 : t1;
                lo = lo < 0.0 ? 0.0 : (lo > 1.0 ? 1.0 : lo);
                hi = hi < 0.0 ? 0.0 : (hi > 1.0 ? 1.0 : hi);
                link[0x0E] = static_cast<uint8_t>(static_cast<int32_t>(lo * 255.0));
                link[0x0F] = static_cast<uint8_t>(static_cast<int32_t>(hi * 255.0));
            }

            if (tileClusters && targetClusters && ea.polyIdx < tileOffMeshBase && eb.polyIdx < targetOffMeshBase) {
                const uint32_t fromCluster = tileClusters[ea.polyIdx];
                const uint32_t toCluster = targetClusters[eb.polyIdx];
                g_connectCluster(nav, tile, fromCluster, target, toCluster, 1, 1);
                g_connectCluster(nav, target, toCluster, tile, fromCluster, 2, 1);
            }
        }
    }
}

int FindHook(void* nav, const double* va, const double* vb, void* fromTile, uint64_t fromPolyIdx, uint8_t* tile, uint64_t side64,
             void* consRaw)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    const unsigned side = static_cast<uint32_t>(side64);
    auto* cons = static_cast<Cons*>(consRaw);
    s_finds.fetch_add(1, std::memory_order_relaxed);
    if (mode == 1 && t_connectDepth > 0 && tile && cons && (side & ~6u) == 0 && g_getHeight) {
        const TileMeta& gm = GetMeta(nav, tile);
        if (!gm.unsafe) {
            s_findsFast.fetch_add(1, std::memory_order_relaxed);
            s_candidates.fetch_add(gm.dstSideCnt[side >> 1], std::memory_order_relaxed);
            const int r = DirectFind(nav, va, vb, static_cast<const uint8_t*>(fromTile), static_cast<int32_t>(fromPolyIdx), tile, side, cons, gm);
            if (r >= 0) return r;
        }
    }
    if (tile && Ptr<uint8_t>(tile + 8)) s_polysScanned.fetch_add(U16(Ptr<uint8_t>(tile + 8) + 4), std::memory_order_relaxed);
    return g_find(nav, va, vb, fromTile, fromPolyIdx, tile, side64, consRaw);
}

void ConnectHook(void* nav, uint8_t* tile, uint8_t* target, uint64_t side64, uint64_t updateCLinks)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    ++t_connectDepth;
    s_connects.fetch_add(1, std::memory_order_relaxed);
    if (mode == 1 && tile && target && nav) {
        const TileMeta& tm = GetMeta(nav, tile);
        const TileMeta& gm = GetMeta(nav, target);
        const int skip = SkipClassWithMeta(tm, gm, side64);
        if (skip) {
            (skip == 1 ? s_skipNoEdge : s_skipNoCand).fetch_add(1, std::memory_order_relaxed);
        } else {
            const int32_t side = static_cast<int32_t>(static_cast<uint32_t>(side64));
            const bool evenSide = (side >= 0 && (side & ~6) == 0) || (side == -1 && !tm.bigDir && (tm.dirs & 0xAAu) == 0);
            if (!tm.unsafe && !gm.unsafe && evenSide && g_getHeight && g_connectCluster) {
                s_directConnects.fetch_add(1, std::memory_order_relaxed);
                DirectConnectExtLinks(nav, tile, target, side, static_cast<uint8_t>(updateCLinks != 0), tm, gm);
            } else {
                g_connect(nav, tile, target, side64, updateCLinks);
            }
        }
    } else {
        g_connect(nav, tile, target, side64, updateCLinks);
    }
    --t_connectDepth;
    if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
}

void AddChunkHook(void* navSys, void* chunkActor)
{
    const bool outer = t_chunkDepth++ == 0;
    const uint64_t t0 = util::NowTicks();
    g_addChunk(navSys, chunkActor);
    const uint64_t dt = util::NowTicks() - t0;
    --t_chunkDepth;
    if (!outer) return;
    if (t_connectDepth == 0) Cache().ResetScope();
    s_chunks.fetch_add(1, std::memory_order_relaxed);
    s_chunkTicks.fetch_add(dt, std::memory_order_relaxed);
    util::AtomicMax(s_chunkMax, dt);
}

// Unlink all external links (int8_t(side) >= 0) on `tile`'s polygon `pi` pointing to `targetId`.
// Returns false if a dynamicLinksO index (>= 0x80000000) is encountered (caller delegates to stock).
bool UnlinkPolyToTarget(uint8_t* tile, uint8_t* polys, uint8_t* links, uint8_t* dynLinksS, uint32_t maxLinkCount,
                        uint32_t pi, uint32_t targetId, uint32_t polyBits, uint32_t tileMask)
{
    uint8_t* const poly = polys + static_cast<size_t>(pi) * kPolySize;
    uint32_t k = U32(poly);
    uint32_t prev = 0xFFFFFFFFu;
    while (k != 0xFFFFFFFFu) {
        if (k >= 0x80000000u) return false;
        uint8_t* const lnk = (k < maxLinkCount) ? (links + static_cast<size_t>(k) * kLinkSize)
                                                : (dynLinksS + static_cast<size_t>(k - maxLinkCount) * kLinkSize);
        const uint32_t next = U32(lnk + 0x08);
        if (static_cast<int8_t>(lnk[0x0D]) >= 0) {
            uint64_t ref = 0;
            memcpy(&ref, lnk, 8);
            const uint32_t refTileId = static_cast<uint32_t>(ref >> polyBits) & tileMask;
            if (refTileId == targetId) {
                if (prev == 0xFFFFFFFFu) {
                    memcpy(poly, &next, 4);
                } else {
                    uint8_t* const prevLnk = (prev < maxLinkCount)
                        ? (links + static_cast<size_t>(prev) * kLinkSize)
                        : (dynLinksS + static_cast<size_t>(prev - maxLinkCount) * kLinkSize);
                    memcpy(prevLnk + 0x08, &next, 4);
                }
                if (k < maxLinkCount) {
                    const uint32_t fl = U32(tile + 0x04);
                    memcpy(lnk + 0x08, &fl, 4);
                    memcpy(tile + 0x04, &k, 4);
                } else {
                    const uint32_t dynIdx = k - maxLinkCount;
                    const uint32_t fl = U32(tile + 0xA0);
                    memcpy(lnk + 0x08, &fl, 4);
                    memcpy(tile + 0xA0, &dynIdx, 4);
                }
                k = next;
                continue;
            }
        }
        prev = k;
        k = next;
    }
    return true;
}

void UnconnectHook(void* nav, uint8_t* tile, uint8_t* target)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode != 1 || !tile || !target || !nav || !g_unconnectCluster) {
        s_unconnectFb.fetch_add(1, std::memory_order_relaxed);
        g_unconnect(nav, tile, target);
        return;
    }
    const uint8_t* const tileHdr = Ptr<uint8_t>(tile + 0x08);
    const uint8_t* const targetHdr = Ptr<uint8_t>(target + 0x08);
    if (!tileHdr || !targetHdr) {
        s_unconnectFb.fetch_add(1, std::memory_order_relaxed);
        g_unconnect(nav, tile, target);
        return;
    }
    // Fall back only for segment off-mesh connections (+0x1E); point off-mesh connections (+0x1A) on both tile and
    // target are handled directly below. Note: tile+0x88 is dynamicLinksO.Num (cluster links, handled by
    // g_unconnectCluster at the end); dtNavMesh::unconnectExtLinks never indexes dynamicLinksO during polygon link
    // traversal, and UnlinkPolyToTarget still guards defensively against any link index >= 0x80000000.
    if (U16(tileHdr + 0x1E) != 0 || U16(targetHdr + 0x1E) != 0 || !Ptr<double>(tile + 0x18)) {
        s_unconnectFb.fetch_add(1, std::memory_order_relaxed);
        g_unconnect(nav, tile, target);
        return;
    }

    const uint16_t tileOffCnt = U16(tileHdr + 0x1A);
    const uint16_t tgtOffCnt = U16(targetHdr + 0x1A);
    const uint8_t* const tileOffCons = tileOffCnt ? Ptr<uint8_t>(tile + 0x48) : nullptr;
    const uint8_t* const tgtOffCons = tgtOffCnt ? Ptr<uint8_t>(target + 0x48) : nullptr;
    if ((tileOffCnt && !tileOffCons) || (tgtOffCnt && !tgtOffCons)) {
        s_unconnectFb.fetch_add(1, std::memory_order_relaxed);
        g_unconnect(nav, tile, target);
        return;
    }

    const UnconnectMeta tm = GetUnconnectMeta(nav, tile);
    if (tm.unsafe || tm.bigDir || (tm.dirs & 0xAAu) != 0) {
        s_unconnectFb.fetch_add(1, std::memory_order_relaxed);
        g_unconnect(nav, tile, target);
        if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
        return;
    }

    s_unconnectFast.fetch_add(1, std::memory_order_relaxed);
    if (tileOffCnt || tgtOffCnt) s_unconnectOffMesh.fetch_add(1, std::memory_order_relaxed);

    const auto* const navBytes = static_cast<const uint8_t*>(nav);
    const uint8_t* const mTiles = Ptr<uint8_t>(navBytes + 0xE8);
    const uint32_t polyBits = U32(navBytes + 0xF8);
    const uint32_t tileBits = U32(navBytes + 0xF4);
    const uint32_t tileMask = (1u << tileBits) - 1u;
    const uint32_t polyMask = (1u << polyBits) - 1u;
    const uint32_t targetId = static_cast<uint32_t>(static_cast<size_t>(target - mTiles) / kTileSize) & tileMask;
    const uint32_t tileId = static_cast<uint32_t>(static_cast<size_t>(tile - mTiles) / kTileSize) & tileMask;

    uint8_t* const polys = Ptr<uint8_t>(tile + 0x10);
    uint8_t* const links = Ptr<uint8_t>(tile + 0x20);
    uint8_t* const dynLinksS = Ptr<uint8_t>(tile + 0x90);
    const uint32_t maxLinkCount = U16(tileHdr + 0x10);
    const uint16_t tilePolyCount = U16(tileHdr + 0x04);

    // 1. Portal polygons: narrow to the single facing side for orthogonal neighbours, skip completely for diagonals!
    const int32_t dx = I32(targetHdr + 0x08) - I32(tileHdr + 0x08);
    const int32_t dy = I32(targetHdr + 0x0C) - I32(tileHdr + 0x0C);
    uint32_t portalOff = 0, portalCnt = 0;
    if (dx != 0 && dy != 0) {
        // Diagonal neighbours have zero orthogonal portal links (only off-mesh connections possible)
        s_unconnectDiag.fetch_add(1, std::memory_order_relaxed);
    } else if (dx == 1 && dy == 0) {
        portalOff = tm.sideOff[0]; portalCnt = tm.sideCnt[0];
    } else if (dx == 0 && dy == 1) {
        portalOff = tm.sideOff[1]; portalCnt = tm.sideCnt[1];
    } else if (dx == -1 && dy == 0) {
        portalOff = tm.sideOff[2]; portalCnt = tm.sideCnt[2];
    } else if (dx == 0 && dy == -1) {
        portalOff = tm.sideOff[3]; portalCnt = tm.sideCnt[3];
    } else {
        // Stacked layer (dx == 0 && dy == 0) or non-adjacent: scan all portal polygons
        portalOff = tm.allOff; portalCnt = tm.allCnt;
    }

    if (portalCnt > 0) {
        const auto& uPolys = Cache().uPolys;
        for (uint32_t eIdx = 0; eIdx < portalCnt; ++eIdx) {
            const uint32_t pi = uPolys[portalOff + eIdx];
            if (!UnlinkPolyToTarget(tile, polys, links, dynLinksS, maxLinkCount, pi, targetId, polyBits, tileMask)) {
                g_unconnect(nav, tile, target);
                if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
                return;
            }
        }
    }

    // 2. tile's own external point off-mesh connections (con.side != 0xFF -> con.poly on tile)
    for (uint16_t i = 0; i < tileOffCnt; ++i) {
        const uint8_t* const con = tileOffCons + static_cast<size_t>(i) * 0x50;
        if (con[0x4A] == 0xFFu) continue;
        const uint16_t pi = U16(con + 0x48);
        if (pi < tilePolyCount &&
            !UnlinkPolyToTarget(tile, polys, links, dynLinksS, maxLinkCount, pi, targetId, polyBits, tileMask)) {
            g_unconnect(nav, tile, target);
            if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
            return;
        }
    }

    // 3. Landing polygons on tile referenced by target's external point off-mesh connections
    if (tgtOffCnt > 0) {
        const uint8_t* const tPolys = Ptr<uint8_t>(target + 0x10);
        const uint8_t* const tLinks = Ptr<uint8_t>(target + 0x20);
        const uint8_t* const tDynLinksS = Ptr<uint8_t>(target + 0x90);
        const uint32_t tMaxLinks = U16(targetHdr + 0x10);
        const uint16_t tPolyCount = U16(targetHdr + 0x04);
        if (!tPolys || !tLinks) {
            g_unconnect(nav, tile, target);
            if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
            return;
        }
        for (uint16_t i = 0; i < tgtOffCnt; ++i) {
            const uint8_t* const con = tgtOffCons + static_cast<size_t>(i) * 0x50;
            if (con[0x4A] == 0xFFu) continue;
            const uint16_t tpi = U16(con + 0x48);
            if (tpi >= tPolyCount) continue;
            uint32_t tk = U32(tPolys + static_cast<size_t>(tpi) * kPolySize);
            while (tk != 0xFFFFFFFFu) {
                if (tk >= 0x80000000u) {
                    g_unconnect(nav, tile, target);
                    if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
                    return;
                }
                const uint8_t* const tLnk = (tk < tMaxLinks)
                    ? (tLinks + static_cast<size_t>(tk) * kLinkSize)
                    : (tDynLinksS + static_cast<size_t>(tk - tMaxLinks) * kLinkSize);
                if (static_cast<int8_t>(tLnk[0x0D]) >= 0) {
                    uint64_t ref = 0;
                    memcpy(&ref, tLnk, 8);
                    const uint32_t refTileId = static_cast<uint32_t>(ref >> polyBits) & tileMask;
                    if (refTileId == tileId) {
                        const uint32_t landPoly = static_cast<uint32_t>(ref) & polyMask;
                        if (landPoly < tilePolyCount &&
                            !UnlinkPolyToTarget(tile, polys, links, dynLinksS, maxLinkCount, landPoly, targetId, polyBits, tileMask)) {
                            g_unconnect(nav, tile, target);
                            if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
                            return;
                        }
                    }
                }
                tk = U32(tLnk + 0x08);
            }
        }
    }

    g_unconnectCluster(nav, tile, target);
    if (t_connectDepth == 0 && t_chunkDepth == 0) Cache().ResetScope();
}

void RemoveChunkHook(void* navSys, void* chunkActor)
{
    const bool outer = t_chunkDepth++ == 0;
    const uint64_t t0 = util::NowTicks();
    g_removeChunk(navSys, chunkActor);
    const uint64_t dt = util::NowTicks() - t0;
    --t_chunkDepth;
    if (outer && t_connectDepth == 0) Cache().ResetScope();
    s_removes.fetch_add(1, std::memory_order_relaxed);
    s_removeTicks.fetch_add(dt, std::memory_order_relaxed);
    util::AtomicMax(s_removeMax, dt);
}

uint8_t* FindOne(const char* text, const char* what)
{
    uint8_t* const hit = pat::FindUnique(Game().text, text);
    if (!hit) Log("[navlink] %s not found uniquely: NavLinkFast unavailable", what);
    return hit;
}

bool Fail(const char* why)
{
    Log("[navlink] %s: NavLinkFast unavailable", why);
    return false;
}

bool CallTo(const uint8_t* site, const uint8_t* fn) { return pat::FollowCall(site) == fn; }

#ifdef OPF_SELFTEST
uint8_t* g_findSite = nullptr;
uint8_t* g_connectSites[4] = {};
#endif
void** g_chunkSlot = nullptr;

}  // namespace

bool InstallNavLinkFast(bool beforeGameCode, int mode)
{
    if (g_installed) return true;
    const GameModule& game = Game();
    uint8_t* const find = FindOne(kFind, "findConnectingPolys");
    uint8_t* const connect = FindOne(kConnect, "connectExtLinks");
    uint8_t* const addTile = FindOne(kAddTile, "addTile");
    if (!find || !connect || !addTile) return false;
    if (!MatchesAt(find + kFindShapeAt, ParsePattern(kFindShape))) return Fail("findConnectingPolys has an unexpected shape");

    // Resolve getHeightFromDMesh (2 calls inside findConnectingPolys) and cons resize (at +0x5D0)
    uint8_t* heightFn = nullptr;
    {
        const Pattern h = ParsePattern(kHeight);
        int calls = 0;
        for (uint8_t* p = find; p < find + 0x700; ++p) {
            if (p[0] == 0xE8) {
                uint8_t* const t = RipTarget(p, 1, 5);
                if (game.text.Contains(t) && t + h.size() <= game.text.end && MatchesAt(t, h)) {
                    ++calls;
                    heightFn = t;
                }
            }
        }
        if (calls != 2 || !heightFn) return Fail("getHeightFromDMesh calls not found in findConnectingPolys");
    }
    // Resolve dtChunkArray::resize call inside findConnectingPolys (0x4175200 = find + 0x5D0)
    uint8_t* consResizeFn = nullptr;
    if (find[0x5D0] == 0xE8) {
        uint8_t* const t = RipTarget(find + 0x5D0, 1, 5);
        if (game.text.Contains(t)) consResizeFn = t;
    }

    // Resolve connectClusterLink (2 calls inside connectExtLinks)
    uint8_t* clusterFn = nullptr;
    {
        const Pattern cl = ParsePattern(kClusterLink);
        int calls = 0;
        for (uint8_t* p = connect; p + 5 < connect + kConnectSpan; ++p) {
            if (p[0] == 0xE8) {
                uint8_t* const t = RipTarget(p, 1, 5);
                if (game.text.Contains(t) && t + cl.size() <= game.text.end && MatchesAt(t, cl)) {
                    ++calls;
                    clusterFn = t;
                }
            }
        }
        if (calls != 2) clusterFn = nullptr;
    }

    uint8_t* findSite = nullptr;
    {
        const Pattern c = ParsePattern(kFindCall);
        for (uint8_t* p = connect; p + c.size() + 4 < connect + kConnectSpan; ++p)
            if (MatchesAt(p, c) && CallTo(p + c.size() - 1, find)) {
                if (findSite) return Fail("two findConnectingPolys calls in connectExtLinks");
                findSite = p + c.size() - 1;
            }
        if (!findSite) return Fail("connectExtLinks' findConnectingPolys call not found");
    }
    uint8_t* sites[4] = {};
    int n = 0;
    for (uint8_t* p = addTile; p + 5 < addTile + kAddTileSpan; ++p)
        if (CallTo(p, connect)) {
            if (n == 4) return Fail("more than 4 connectExtLinks calls in addTile");
            sites[n++] = p;
        }
    if (n != 4) return Fail("addTile's 4 connectExtLinks calls not found");

    // Optional v3: resolve removeTile + unconnectExtLinks + unconnectClusterLink
    uint8_t* const removeTile = FindOne(kRemoveTile, "removeTile");
    uint8_t* const unconnect = FindOne(kUnconnect, "unconnectExtLinks");
    uint8_t* unconnectCluster = nullptr;
    uint8_t* unconnectSites[4] = {};
    int nUnc = 0;
    if (removeTile && unconnect && unconnect + 0x24A <= game.text.end && unconnect[0x245] == 0xE8) {
        uint8_t* const uc = RipTarget(unconnect + 0x245, 1, 5);
        if (game.text.Contains(uc)) {
            unconnectCluster = uc;
            for (uint8_t* p = removeTile; p + 5 < removeTile + kRemoveTileSpan; ++p) {
                if (CallTo(p, unconnect) && nUnc < 4) unconnectSites[nUnc++] = p;
            }
        }
    }

    // Optional v4: resolve AttachTiles/DetachTiles + GetActiveTileCoords O(1) index sites
    uint8_t* attachCallSite = nullptr;
    uint8_t* detachCallSite = nullptr;
    uint8_t* attachCoordsSite = nullptr;
    uint8_t* detachCoordsSite = nullptr;
    uint8_t* attachTilesFn = nullptr;
    uint8_t* detachTilesFn = nullptr;
    uint8_t* getActiveCoordsFn = nullptr;
    uint8_t* getDetourNavFn = nullptr;
    uint8_t* getTileAtFn = nullptr;
    uint8_t* coordsGrowFn = nullptr;
    uint8_t* coordsShrinkFn = nullptr;
    {
        auto findUniqueIn = [](uint8_t* start, size_t span, const char* pat) -> uint8_t* {
            const Pattern p = ParsePattern(pat);
            uint8_t* found = nullptr;
            for (uint8_t* q = start; q + p.size() <= start + span; ++q) {
                if (MatchesAt(q, p)) {
                    if (found) return nullptr;
                    found = q;
                }
            }
            return found;
        };
        uint8_t* const aw = FindOne(kAttachWrap, "AttachTiles wrapper");
        uint8_t* const dw = FindOne(kDetachWrap, "DetachTiles wrapper");
        if (aw && dw) {
            uint8_t* const ac = aw + kAttachCallAt;
            uint8_t* const dc = dw + kDetachCallAt;
            uint8_t* const at = RipTarget(ac, 1, 5);
            uint8_t* const dt = RipTarget(dc, 1, 5);
            if (game.text.Contains(at) && game.text.Contains(dt) &&
                at + 0x500 <= game.text.end && dt + 0x500 <= game.text.end) {
                uint8_t* const aCoordsPat = findUniqueIn(at, 0x100, kAttachCoordsCall);
                uint8_t* const aGrowPat = findUniqueIn(at, 0x420, kAttachGrowCall);
                uint8_t* const dCoordsPat = findUniqueIn(dt, 0x100, kDetachCoordsCall);
                uint8_t* const dNavPat = findUniqueIn(dt, 0x100, kDetachGetNavCall);
                uint8_t* const dTilePat = findUniqueIn(dt, 0x180, kDetachGetTileAt);
                uint8_t* const dShrinkPat = findUniqueIn(dt, 0x380, kDetachShrinkCall);
                if (aCoordsPat && aGrowPat && dCoordsPat && dNavPat && dTilePat && dShrinkPat) {
                    uint8_t* const acs = aCoordsPat + kAttachCoordsCallOff;
                    uint8_t* const dcs = dCoordsPat + kDetachCoordsCallOff;
                    uint8_t* const gac1 = RipTarget(acs, 1, 5);
                    uint8_t* const gac2 = RipTarget(dcs, 1, 5);
                    uint8_t* const grow = RipTarget(aGrowPat + kAttachGrowCallOff, 1, 5);
                    uint8_t* const gnav = RipTarget(dNavPat + kDetachGetNavCallOff, 1, 5);
                    uint8_t* const gtile = RipTarget(dTilePat + kDetachGetTileAtOff, 1, 5);
                    uint8_t* const shrink = RipTarget(dShrinkPat + kDetachShrinkCallOff, 1, 5);
                    if (gac1 == gac2 && game.text.Contains(gac1) && game.text.Contains(grow) &&
                        game.text.Contains(gnav) && game.text.Contains(gtile) && game.text.Contains(shrink)) {
                        attachCallSite = ac;
                        detachCallSite = dc;
                        attachCoordsSite = acs;
                        detachCoordsSite = dcs;
                        attachTilesFn = at;
                        detachTilesFn = dt;
                        getActiveCoordsFn = gac1;
                        getDetourNavFn = gnav;
                        getTileAtFn = gtile;
                        coordsGrowFn = grow;
                        coordsShrinkFn = shrink;
                    }
                }
            }
        }
    }

    void** slot = nullptr;
    if (uint8_t* const addChunk = FindOne(kAddChunk, "AddNavigationDataChunk")) {
        int hits = 0;
        for (uint8_t* p = game.rdata.begin; p + 16 <= game.rdata.end; p += 8) {
            void* v;
            memcpy(&v, p, sizeof v);
            if (v == addChunk) {
                ++hits;
                slot = reinterpret_cast<void**>(p);
            }
        }
        void* next = slot ? slot[1] : nullptr;
        if (hits != 1 || !game.text.Contains(next)) {
            Log("[navlink] AddNavigationDataChunk's vtable slot found %d times: no chunk attach timers", hits);
            slot = nullptr;
        }
    }
    if (!beforeGameCode) return Fail("can only be installed at start-up (loaded late here)");
    uint8_t* const region = AllocNearGame(128);
    if (!region) return Fail("no free memory near the game's code");
    uint8_t* const findStub = region;
    uint8_t* const connectStub = region + 16;
    uint8_t* const unconnectStub = region + 32;
    uint8_t* const attachStub = region + 48;
    uint8_t* const detachStub = region + 64;
    uint8_t* const coordsStub = region + 80;
    auto rel = [](const uint8_t* site, const uint8_t* to, uint8_t out[5]) {
        if (!util::FitsRel32(site + 5, to)) return false;
        out[0] = 0xE8;
        util::WriteUnaligned<int32_t>(out + 1, static_cast<int32_t>(to - (site + 5)));
        return true;
    };
    // Verify rel32 reach for all required and eligible optional sites BEFORE sealing executable memory.
    uint8_t findBytes[5]{};
    uint8_t connectBytes[4][5]{};
    if (!rel(findSite, findStub, findBytes)) {
        FreeOwnCode(region);
        return Fail("the hook is out of reach");
    }
    for (int i = 0; i < 4; ++i) {
        if (!rel(sites[i], connectStub, connectBytes[i])) {
            FreeOwnCode(region);
            return Fail("the hook is out of reach");
        }
    }
    uint8_t uncBytes[2][5]{};
    const bool canUnconnect = (unconnect && unconnectCluster && nUnc == 2 &&
                               rel(unconnectSites[0], unconnectStub, uncBytes[0]) &&
                               rel(unconnectSites[1], unconnectStub, uncBytes[1]));
    uint8_t ba[5]{}, bd[5]{}, bca[5]{}, bcd[5]{};
    const bool canCoords = (attachCallSite && detachCallSite && attachCoordsSite && detachCoordsSite &&
                            rel(attachCallSite, attachStub, ba) && rel(detachCallSite, detachStub, bd) &&
                            rel(attachCoordsSite, coordsStub, bca) && rel(detachCoordsSite, coordsStub, bcd));

    x64::Emitter(findStub, 16).jmpAbs(reinterpret_cast<void*>(&FindHook));
    x64::Emitter(connectStub, 16).jmpAbs(reinterpret_cast<void*>(&ConnectHook));
    x64::Emitter(unconnectStub, 16).jmpAbs(reinterpret_cast<void*>(&UnconnectHook));
    x64::Emitter(attachStub, 16).jmpAbs(reinterpret_cast<void*>(&AttachTilesHook));
    x64::Emitter(detachStub, 16).jmpAbs(reinterpret_cast<void*>(&DetachTilesHook));
    x64::Emitter(coordsStub, 16).jmpAbs(reinterpret_cast<void*>(&GetActiveCoordsHook));
    if (!rollback::SealExecMemoryOrFree(region, 128, "navlink")) {
        return Fail("could not make hook stubs executable");
    }

    // Store all originals before publishing any site.
    g_find = reinterpret_cast<FindFn>(find);
    g_connect = reinterpret_cast<ConnectFn>(connect);
    g_unconnect = reinterpret_cast<UnconnectFn>(unconnect);
    g_unconnectCluster = reinterpret_cast<UnconnectFn>(unconnectCluster);
    g_getHeight = reinterpret_cast<GetHeightFn>(heightFn);
    g_connectCluster = reinterpret_cast<ClusterLinkFn>(clusterFn);
    g_consResize = reinterpret_cast<ConsResizeFn>(consResizeFn);
    if (canCoords) {
        g_attachTiles = reinterpret_cast<AttachTilesFn>(attachTilesFn);
        g_detachTiles = reinterpret_cast<DetachTilesFn>(detachTilesFn);
        g_getActiveCoords = reinterpret_cast<GetActiveCoordsFn>(getActiveCoordsFn);
        g_getDetourNav = reinterpret_cast<GetDetourNavFn>(getDetourNavFn);
        g_getTileAt = reinterpret_cast<GetTileAtFn>(getTileAtFn);
        g_coordsGrow = reinterpret_cast<CoordsGrowFn>(coordsGrowFn);
        g_coordsShrink = reinterpret_cast<CoordsShrinkFn>(coordsShrinkFn);
    }
    if (slot) {
        g_addChunk = reinterpret_cast<ChunkFn>(slot[0]);
        g_removeChunk = reinterpret_cast<ChunkFn>(slot[1]);
    }

    rollback::PatchSite patchSites[13]{};
    size_t siteCount = 0;
    patchSites[siteCount++] = rollback::PatchSite::MakeCode(findSite, findBytes, sizeof findBytes);
    for (int i = 0; i < 4; ++i) {
        patchSites[siteCount++] = rollback::PatchSite::MakeCode(sites[i], connectBytes[i], sizeof connectBytes[i]);
    }
    if (canUnconnect) {
        patchSites[siteCount++] = rollback::PatchSite::MakeCode(unconnectSites[0], uncBytes[0], sizeof uncBytes[0]);
        patchSites[siteCount++] = rollback::PatchSite::MakeCode(unconnectSites[1], uncBytes[1], sizeof uncBytes[1]);
    }
    if (canCoords) {
        patchSites[siteCount++] = rollback::PatchSite::MakeCode(attachCallSite, ba, sizeof ba);
        patchSites[siteCount++] = rollback::PatchSite::MakeCode(detachCallSite, bd, sizeof bd);
        patchSites[siteCount++] = rollback::PatchSite::MakeCode(attachCoordsSite, bca, sizeof bca);
        patchSites[siteCount++] = rollback::PatchSite::MakeCode(detachCoordsSite, bcd, sizeof bcd);
    }
    if (slot) {
        patchSites[siteCount++] = rollback::PatchSite::MakePointer(&slot[0], reinterpret_cast<void*>(&AddChunkHook));
        patchSites[siteCount++] = rollback::PatchSite::MakePointer(&slot[1], reinterpret_cast<void*>(&RemoveChunkHook));
    }

    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(patchSites, siteCount), region, {}, /*liveExposed=*/!beforeGameCode, "navlink");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_find = nullptr;
            g_connect = nullptr;
            g_unconnect = nullptr;
            g_unconnectCluster = nullptr;
            g_getHeight = nullptr;
            g_connectCluster = nullptr;
            g_consResize = nullptr;
            g_attachTiles = nullptr;
            g_detachTiles = nullptr;
            g_getActiveCoords = nullptr;
            g_getDetourNav = nullptr;
            g_getTileAt = nullptr;
            g_coordsGrow = nullptr;
            g_coordsShrink = nullptr;
            g_addChunk = nullptr;
            g_removeChunk = nullptr;
        }
        return Fail("could not patch navlink call/vtable sites");
    }

#ifdef OPF_SELFTEST
    g_findSite = findSite;
    for (int i = 0; i < 4; ++i) g_connectSites[i] = sites[i];
#endif
    const int pUnc = canUnconnect ? nUnc : 0;
    if (canCoords) g_coordsFastReady = true;
    if (slot) g_chunkSlot = slot;
    g_installed = true;
    g_mode = mode;
    Log("[navlink] v4 direct linker+unlinker+coords: find exe+0x%X, connect exe+0x%X, unconnect exe+0x%X (%d/%d), coordsIndex %s (getCoords exe+0x%X), getHeight exe+0x%X, cluster exe+0x%X, chunk timers %s, mode %d",
        static_cast<unsigned>(find - game.base), static_cast<unsigned>(connect - game.base),
        unconnect ? static_cast<unsigned>(unconnect - game.base) : 0u, pUnc, nUnc,
        g_coordsFastReady ? "on" : "off",
        getActiveCoordsFn ? static_cast<unsigned>(getActiveCoordsFn - game.base) : 0u,
        static_cast<unsigned>(heightFn - game.base), clusterFn ? static_cast<unsigned>(clusterFn - game.base) : 0u,
        g_chunkSlot ? "on" : "off", mode);
    return true;
}

void SetNavLinkFast(int mode)
{
    if (!g_installed) return;
    mode = mode == 1 ? 1 : 3;
    if (g_mode.exchange(mode) != mode)
        Log("[navlink] mode %d (%s)", mode, mode == 1 ? "v4 direct linker+unlinker+coords" : "stock timed");
}

void LogNavLinkFastStats()
{
    if (!g_installed) return;
    const uint64_t c = s_connects.exchange(0), sk1 = s_skipNoEdge.exchange(0), sk2 = s_skipNoCand.exchange(0), dc = s_directConnects.exchange(0);
    const uint64_t f = s_finds.exchange(0), ff = s_findsFast.exchange(0), ps = s_polysScanned.exchange(0), cand = s_candidates.exchange(0);
    const uint64_t ch = s_chunks.exchange(0), cht = s_chunkTicks.exchange(0), chm = s_chunkMax.exchange(0);
    const uint64_t r = s_removes.exchange(0), rt = s_removeTicks.exchange(0), rm = s_removeMax.exchange(0);
    const uint64_t uf = s_unconnectFast.exchange(0), ub = s_unconnectFb.exchange(0);
    const uint64_t ud = s_unconnectDiag.exchange(0), uo = s_unconnectOffMesh.exchange(0);
    const uint64_t ca = s_coordsAdds.exchange(0), cr = s_coordsRemoves.exchange(0), cb = s_coordsRebuilds.exchange(0);
    if (!c && !ch && !r) return;
    Log("[navlink] v4 (mode %d): chunk attaches %llu (%.2f ms, max %.2f), detaches %llu (%.2f ms, max %.2f); connects %llu (skip %llu/%llu, direct %llu); unconnects fast=%llu (diag=%llu offMesh=%llu) fb=%llu; coords add=%llu rm=%llu rebuild=%llu; fallback finds %llu (fast %llu: %llu edges; stock %llu)",
        g_mode.load(), ch, util::TicksToMs(cht), util::TicksToMs(chm), r, util::TicksToMs(rt), util::TicksToMs(rm), c, sk1, sk2, dc, uf, ud, uo, ub, ca, cr, cb, f, ff, cand, ps);
}

#ifdef OPF_SELFTEST
int NavLinkFastTestFind(int mode, void* nav, const double* va, const double* vb, void* fromTile, int fromPolyIdx, uint8_t* tile, int side,
                        void* cons)
{
    const int keep = g_mode.exchange(mode);
    ++t_connectDepth;
    const int r = FindHook(nav, va, vb, fromTile, static_cast<uint32_t>(fromPolyIdx), tile, static_cast<uint32_t>(side), cons);
    --t_connectDepth;
    Cache().ResetScope();
    g_mode = keep;
    return r;
}
int NavLinkFastTestOriginal(void* nav, const double* va, const double* vb, void* fromTile, int fromPolyIdx, uint8_t* tile, int side,
                            void* cons)
{
    return g_find(nav, va, vb, fromTile, static_cast<uint32_t>(fromPolyIdx), tile, static_cast<uint32_t>(side), cons);
}
int NavLinkFastTestSkip(const uint8_t* tile, const uint8_t* target, int side)
{
    const int r = SkipClass(nullptr, tile, target, static_cast<uint32_t>(side));
    Cache().ResetScope();
    return r;
}
uint8_t* NavLinkFastTestSite(int which) { return which < 0 ? g_findSite : which < 4 ? g_connectSites[which] : nullptr; }

bool NavLinkFastTestCoordsDiscover(const GameModule& game, uint32_t outRvas[7])
{
    if (g_installed) {
        if (!g_coordsFastReady || !g_attachTiles || !g_detachTiles || !g_getActiveCoords ||
            !g_coordsGrow || !g_getDetourNav || !g_getTileAt || !g_coordsShrink)
            return false;
        outRvas[0] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(g_attachTiles) - game.base);
        outRvas[1] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(g_detachTiles) - game.base);
        outRvas[2] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(g_getActiveCoords) - game.base);
        outRvas[3] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(g_coordsGrow) - game.base);
        outRvas[4] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(g_getDetourNav) - game.base);
        outRvas[5] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(g_getTileAt) - game.base);
        outRvas[6] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(g_coordsShrink) - game.base);
        return true;
    }
    auto findUniqueIn = [](uint8_t* start, size_t span, const char* pat) -> uint8_t* {
        const Pattern p = ParsePattern(pat);
        uint8_t* found = nullptr;
        for (uint8_t* q = start; q + p.size() <= start + span; ++q) {
            if (MatchesAt(q, p)) {
                if (found) return nullptr;
                found = q;
            }
        }
        return found;
    };
    const auto aws = FindAll(game.text, ParsePattern(kAttachWrap));
    const auto dws = FindAll(game.text, ParsePattern(kDetachWrap));
    if (aws.size() != 1 || dws.size() != 1) return false;
    uint8_t* const ac = aws[0] + kAttachCallAt;
    uint8_t* const dc = dws[0] + kDetachCallAt;
    uint8_t* const at = RipTarget(ac, 1, 5);
    uint8_t* const dt = RipTarget(dc, 1, 5);
    if (!game.text.Contains(at) || !game.text.Contains(dt)) return false;
    uint8_t* const aCoords = findUniqueIn(at, 0x100, kAttachCoordsCall);
    uint8_t* const aGrow = findUniqueIn(at, 0x420, kAttachGrowCall);
    uint8_t* const dCoords = findUniqueIn(dt, 0x100, kDetachCoordsCall);
    uint8_t* const dNav = findUniqueIn(dt, 0x100, kDetachGetNavCall);
    uint8_t* const dTile = findUniqueIn(dt, 0x180, kDetachGetTileAt);
    uint8_t* const dShrink = findUniqueIn(dt, 0x380, kDetachShrinkCall);
    if (!aCoords || !aGrow || !dCoords || !dNav || !dTile || !dShrink) return false;
    uint8_t* const gac1 = RipTarget(aCoords + kAttachCoordsCallOff, 1, 5);
    uint8_t* const gac2 = RipTarget(dCoords + kDetachCoordsCallOff, 1, 5);
    uint8_t* const grow = RipTarget(aGrow + kAttachGrowCallOff, 1, 5);
    uint8_t* const gnav = RipTarget(dNav + kDetachGetNavCallOff, 1, 5);
    uint8_t* const gtile = RipTarget(dTile + kDetachGetTileAtOff, 1, 5);
    uint8_t* const shrink = RipTarget(dShrink + kDetachShrinkCallOff, 1, 5);
    if (gac1 != gac2 || !game.text.Contains(gac1) || !game.text.Contains(grow) ||
        !game.text.Contains(gnav) || !game.text.Contains(gtile) || !game.text.Contains(shrink))
        return false;
    outRvas[0] = static_cast<uint32_t>(at - game.base);
    outRvas[1] = static_cast<uint32_t>(dt - game.base);
    outRvas[2] = static_cast<uint32_t>(gac1 - game.base);
    outRvas[3] = static_cast<uint32_t>(grow - game.base);
    outRvas[4] = static_cast<uint32_t>(gnav - game.base);
    outRvas[5] = static_cast<uint32_t>(gtile - game.base);
    outRvas[6] = static_cast<uint32_t>(shrink - game.base);
    return true;
}

bool NavLinkFastTestCoordsUnit()
{
    static std::vector<uint64_t> backing;
    backing.clear();
    FIntPointArray arr{nullptr, 0, 0};
    auto grow = [](FIntPointArray* a, int32_t /*oldNum*/) {
        const size_t newCap = a->max > 0 ? static_cast<size_t>(a->max) * 2 : 16;
        backing.resize(newCap);
        a->data = backing.data();
        a->max = static_cast<int32_t>(newCap);
    };
    CoordsHashIndex idx;
    auto pack = [](int32_t x, int32_t y) -> uint64_t {
        return static_cast<uint64_t>(static_cast<uint32_t>(x)) | (static_cast<uint64_t>(static_cast<uint32_t>(y)) << 32);
    };
    // Insert 200 coords + duplicates
    for (int i = 0; i < 200; ++i) {
        if (!idx.AddUnique(&arr, pack(i - 100, i * 3 - 50), grow)) return false;
        if (idx.AddUnique(&arr, pack(i - 100, i * 3 - 50), grow)) return false;
    }
    if (arr.num != 200) return false;
    // Remove every even coord via RemoveSwap
    for (int i = 0; i < 200; i += 2) {
        if (!idx.RemoveSwap(&arr, pack(i - 100, i * 3 - 50))) return false;
        if (idx.RemoveSwap(&arr, pack(i - 100, i * 3 - 50))) return false;
    }
    if (arr.num != 100) return false;
    // Simulate external mutation (array cleared externally) -> must detect and rebuild cleanly
    arr.num = 0;
    if (!idx.AddUnique(&arr, pack(42, -7), grow)) return false;
    if (arr.num != 1 || arr.data[0] != pack(42, -7)) return false;
    if (!idx.RemoveSwap(&arr, pack(42, -7)) || arr.num != 0) return false;
    // Interior in-place replacement [A,B,C,D] -> [A,X,C,D] (same addr/num/first/last)
    // AND duplicate XY removal (must remove ALL occurrences, matching stock DetachTiles 0x41EBC05..69).
    const uint64_t kA = pack(1, 1), kB = pack(2, 2), kC = pack(3, 3), kD = pack(4, 4), kX = pack(99, 99);
    arr.num = 0;
    idx.Rebuild(&arr);
    idx.AddUniqueInBatch(&arr, kA, grow);
    idx.AddUniqueInBatch(&arr, kB, grow);
    idx.AddUniqueInBatch(&arr, kC, grow);
    idx.AddUniqueInBatch(&arr, kD, grow);
    arr.data[1] = kX;  // interior in-place rewrite by external engine writer (same addr, num, first, last!)
    if (!idx.RemoveSwap(&arr, kX) || arr.num != 3) return false;
    if (!idx.AddUnique(&arr, kB, grow) || arr.num != 4) return false;
    // Duplicate entries in ActiveTileCoords: [kA, kD, kC, kB, kC, kC] -> RemoveSwap(kC) removes ALL 3 occurrences!
    arr.data[arr.num++] = kC;
    arr.data[arr.num++] = kC;
    if (!idx.RemoveSwap(&arr, kC) || arr.num != 3) return false;
    for (int32_t i = 0; i < arr.num; ++i)
        if (arr.data[i] == kC) return false;
    return true;
}

bool NavLinkFastTestUnconnectOffMeshUnit()
{
    // Synthetic 2-tile dtNavMesh: tile0 (0,0) with 2 polys (poly 0 = interior landing poly, poly 1 = off-mesh poly)
    // and tile1 (1,1) diagonal neighbour with 1 off-mesh con landing on tile0 poly 0.
    // Proves UnconnectHook v4 handles point off-mesh links on BOTH tile and target (including diagonal!) with 0 fallback.
    alignas(16) uint8_t nav[0x120]{};
    alignas(16) uint8_t tiles[2 * kTileSize]{};
    uint8_t* const tile0 = tiles;
    uint8_t* const tile1 = tiles + kTileSize;
    uint8_t* tilesBase = tiles;
    memcpy(nav + 0xE8, &tilesBase, 8);
    const uint32_t tileBits = 12, polyBits = 10;
    memcpy(nav + 0xF4, &tileBits, 4);
    memcpy(nav + 0xF8, &polyBits, 4);

    alignas(16) uint8_t hdr0[0x60]{}, hdr1[0x60]{};
    const uint16_t polyCnt0 = 2, polyCnt1 = 1, maxLinks = 8, offCnt = 1;
    const int32_t x0 = 0, y0 = 0, x1 = 1, y1 = 1;
    memcpy(hdr0 + 0x04, &polyCnt0, 2); memcpy(hdr0 + 0x08, &x0, 4); memcpy(hdr0 + 0x0C, &y0, 4);
    memcpy(hdr0 + 0x10, &maxLinks, 2); memcpy(hdr0 + 0x1A, &offCnt, 2);
    memcpy(hdr1 + 0x04, &polyCnt1, 2); memcpy(hdr1 + 0x08, &x1, 4); memcpy(hdr1 + 0x0C, &y1, 4);
    memcpy(hdr1 + 0x10, &maxLinks, 2); memcpy(hdr1 + 0x1A, &offCnt, 2);

    alignas(16) uint8_t polys0[2 * kPolySize]{}, polys1[1 * kPolySize]{};
    alignas(16) uint8_t links0[8 * kLinkSize]{}, links1[8 * kLinkSize]{};
    alignas(16) uint8_t offCon0[0x50]{}, offCon1[0x50]{};
    double verts[12]{};

    // tile0 poly 0 has link 0 pointing to tile1 poly 0 (reverse link from tile1's off-mesh con, side = 0x41 >= 0)
    // tile0 poly 1 (tile0's own off-mesh poly) has link 1 pointing to tile1 poly 0 (side = 0x41 >= 0)
    // tile1 poly 0 (tile1's off-mesh poly) has link 0 pointing to tile0 poly 0 (side = 0x45 >= 0)
    const uint32_t zero = 0, one = 1, none = 0xFFFFFFFFu, fl = 2;
    memcpy(polys0 + 0 * kPolySize, &zero, 4);
    memcpy(polys0 + 1 * kPolySize, &one, 4);
    memcpy(polys1 + 0 * kPolySize, &zero, 4);
    const uint64_t refToTile1 = (1ull << polyBits) | 0ull;
    const uint64_t refToTile0Poly0 = (0ull << polyBits) | 0ull;
    memcpy(links0 + 0 * kLinkSize, &refToTile1, 8); memcpy(links0 + 0 * kLinkSize + 8, &none, 4); links0[0 * kLinkSize + 0x0D] = 0x41;
    memcpy(links0 + 1 * kLinkSize, &refToTile1, 8); memcpy(links0 + 1 * kLinkSize + 8, &none, 4); links0[1 * kLinkSize + 0x0D] = 0x41;
    memcpy(links1 + 0 * kLinkSize, &refToTile0Poly0, 8); memcpy(links1 + 0 * kLinkSize + 8, &none, 4); links1[0 * kLinkSize + 0x0D] = 0x45;

    const uint16_t offPoly0 = 1, offPoly1 = 0;
    memcpy(offCon0 + 0x48, &offPoly0, 2); offCon0[0x4A] = 1;  // external off-mesh con on tile0
    memcpy(offCon1 + 0x48, &offPoly1, 2); offCon1[0x4A] = 5;  // external off-mesh con on tile1

    auto wireTile = [&](uint8_t* t, uint8_t* h, uint8_t* p, uint8_t* l, uint8_t* oc) {
        const uint32_t salt = 1;
        memcpy(t + 0x00, &salt, 4);
        memcpy(t + 0x04, &fl, 4);
        memcpy(t + 0x08, &h, 8);
        memcpy(t + 0x10, &p, 8);
        double* vp = verts;
        memcpy(t + 0x18, &vp, 8);
        memcpy(t + 0x20, &l, 8);
        memcpy(t + 0x48, &oc, 8);
    };
    wireTile(tile0, hdr0, polys0, links0, offCon0);
    wireTile(tile1, hdr1, polys1, links1, offCon1);
    // Simulate non-empty dynamicLinksO (cluster links at tile+0x88): must NOT trigger stock fallback (handled by g_unconnectCluster)
    const uint32_t dynClusterLinks = 4;
    memcpy(tile0 + 0x88, &dynClusterLinks, 4);

    static int clusterCalls = 0, stockCalls = 0;
    clusterCalls = stockCalls = 0;
    const auto oldUnc = g_unconnect;
    const auto oldCl = g_unconnectCluster;
    const int oldMode = g_mode.exchange(1);
    g_unconnect = [](void*, uint8_t*, uint8_t*) { ++stockCalls; };
    g_unconnectCluster = [](void*, uint8_t*, uint8_t*) { ++clusterCalls; };

    UnconnectHook(nav, tile0, tile1);

    g_unconnect = oldUnc;
    g_unconnectCluster = oldCl;
    g_mode.store(oldMode);
    Cache().ResetScope();

    // Both links on tile0 (poly 0 landing + poly 1 own off-mesh) must be unlinked, stock must NOT be called, cluster called once!
    return stockCalls == 0 && clusterCalls == 1 && U32(polys0 + 0 * kPolySize) == none && U32(polys0 + 1 * kPolySize) == none;
}
#endif

}  // namespace opf
