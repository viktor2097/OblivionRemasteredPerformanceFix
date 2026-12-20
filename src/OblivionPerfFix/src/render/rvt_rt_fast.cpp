// RVT, RDG Buffer Pool, Primitive Transform Dedup, and Ray Tracing SBT optimizations
// (RVT hooks verified by PE header + byte hashes; RT/dedup hooks pattern-matched).
// 1. RdgBufferPoolHoldFrames: overrides FRDGBufferPool::TickPoolElements hardcoded 30-frame (0.5s) eviction
//    so burst indirect-arg / upload buffers survive between streaming crossings instead of triggering
//    hundreds of synchronous CreatePlacedResource + CreateView calls on RenderThread.
// 2. RvtDeferredInstanceCull (per-Finalize scoped):
//    Fixes UE 5.3 RuntimeVirtualTexture::RenderPages omitting FInstanceCullingManager (passing nullptr to
//    AddSimpleMeshPass) AND shares ONE FInstanceCullingManager across all 8-tile RenderPages batches inside a
//    single FRuntimeVirtualTextureFinalizer::Finalize(owner, FRDGBuilder&) call. Turns 130-550 immediate
//    InstanceCull dispatches + FRDGBuffers per frame into 1-4 total!
// 3. RvtLandTrimMode (native CPU FMeshDrawCommand trim, zero D3D12 hook overhead):
//    0 = off
//    1 = dry-run probe (computes rvt_land::plan and logs stats without mutating draws)
//    2 = trim intersecting landscape draws + 1-quad (2-tri) offscreen fallback for disjoint draws
//    3 = trim intersecting landscape draws + remove disjoint 0-pixel draws before BuildRenderingCommands
#include "common.h"
#include "rollback_safe.h"
#include "rvt_landscape_clip.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>

namespace opf {
namespace rvtfast {

using U32 = uint32_t;
using U64 = uint64_t;

// Verified RVAs for Steam build 19115871 (TimeDateStamp 0xF19077A4, SizeOfImage 0x09E1E000)
constexpr U32 kTickPoolFn      = 0x26C9C10;
constexpr U32 kTickPoolCmp     = 0x26C9C60; // 12 bytes: mov eax,[rsi+30h]; sub eax,[rcx+8Ch]; cmp eax,1Eh
constexpr U32 kTickPoolResume  = 0x26C9C6C; // jbe 0x26C9D11

constexpr U32 kFinalizeFn      = 0x246F420; // FRuntimeVirtualTextureFinalizer::Finalize(void* owner, void* graph)
constexpr U32 kFinalizeVslot   = 0x72483B8; // vtable slot for Finalize (chained to any prior hook)

constexpr U32 kRenderPagesFn   = 0x2480950; // void RenderPages(FRDGBuilder&, const FRenderPageBatchDesc&, FSceneUniformBuffer&)
constexpr U32 kRenderPagesC1   = 0x248080A; // call RenderPages
constexpr U32 kRenderPagesC2   = 0x24808E4; // call RenderPages

constexpr U32 kAddPassCall     = 0x2480054; // call AddSimpleMeshPass (0x2456410) inside RenderPage
constexpr U32 kAddPassTarget   = 0x2456410;
constexpr U32 kCreateVubCall   = 0x247FC3E; // call CreateUniformBufferImmediate (0x1E50930) inside RenderPage
constexpr U32 kCreateVubTarget = 0x1E50930;
constexpr U32 kBuildRcCall     = 0x245669D; // call FSimpleMeshDrawCommandPass::BuildRenderingCommands (0x23A6110)
constexpr U32 kBuildRcTarget   = 0x23A6110;

constexpr U32 kIcmCtor           = 0x1ED3AC0; // FInstanceCullingManager::FInstanceCullingManager(SceneUniforms*, bool, FRDGBuilder*)
constexpr U32 kIcmBeginDef       = 0x1EDBB80; // FInstanceCullingManager::BeginDeferredCulling(FRDGBuilder*, FGPUScene*)

using FinalizeFn    = void (*)(void* owner, void* graph);
using RenderPagesFn = void (*)(void* rdg, const void* desc, void* sceneUniforms);
using CreateVubFn   = void* (*)(void* outRef, const uint8_t* viewParamsRam, U32 usage, U32 validation);
using AddPassFn     = void (*)(void* rdg, void* params, void* scene, void* view, void* icm,
                               void* evName, void* passFlags, void* lambda, void* rect);
using BuildRcFn     = void (*)(void* pass, void* rdg, void* view, void* scene, void* drawParams);
using IcmCtorFn     = void* (*)(void* self, void* sceneUniforms, uint8_t enabled, void* rdg);
using IcmBeginDefFn = void (*)(void* self, void* rdg, void* gpuScene);

static FinalizeFn    g_origFinalize    = nullptr;
static RenderPagesFn g_origRenderPages = nullptr;
static CreateVubFn   g_origCreateVub   = nullptr;
static AddPassFn     g_origAddPass     = nullptr;
static BuildRcFn     g_origBuildRc     = nullptr;
static IcmCtorFn     g_icmCtor         = nullptr;
static IcmBeginDefFn g_icmBeginDef     = nullptr;

// Live settings (updated by MonitorThread)
static uint32_t         g_holdFrames = 30;
static std::atomic<int> g_deferredCull{0};
static std::atomic<int> g_landTrimMode{0};
static bool             g_installed = false;

// Diagnostics
static std::atomic<U64> g_finalizeCalls{0};
static std::atomic<U64> g_batchesTotal{0};
static std::atomic<U64> g_batchesDeferred{0};
static std::atomic<U64> g_batchesReused{0};
static std::atomic<U64> g_tilesDeferred{0};
static std::atomic<U64> g_tilesImmediate{0};

static std::atomic<U64> g_landDrawsSeen{0};
static std::atomic<U64> g_landMatched{0};
static std::atomic<U64> g_landTrimmed{0};
static std::atomic<U64> g_landDisjoint{0};
static std::atomic<U64> g_landDropped{0};
static std::atomic<U64> g_landMiss{0};
static std::atomic<U64> g_landIdxBefore{0};
static std::atomic<U64> g_landIdxAfter{0};

// Persistent ring of FInstanceCullingManager structs (0x40 bytes each) so they outlive FRDGBuilder::Execute()
constexpr size_t kIcmRingSize = 128;
alignas(16) static uint8_t g_icmRing[kIcmRingSize][0x40]{};
alignas(16) static uint8_t g_dummyView[0x360]{}; // zeroed read-only Nanite::FPackedView
static std::atomic<U32> g_icmNext{0};

// Persistent ring of trimmed FMeshDrawCommand copies (0xE8 bytes each) so they outlive FRDGBuilder::Execute()
// without mutating cached scene FMeshDrawCommands. 16384 slots (~3.8 MB) covers 15-50+ frames of RVT bursts.
constexpr size_t kCmdRingSize = 16384;
constexpr size_t kMeshDrawCmdSize = 0xE8;
alignas(16) static uint8_t g_cmdRing[kCmdRingSize][0xF0]{};
static std::atomic<U32> g_cmdNext{0};

struct ThreadCtx {
    bool     inFinalize    = false;
    U32      finalizeCount = 0;
    void*    finalizeRdg   = nullptr;
    void*    finalizeScene = nullptr;
    uint8_t* finalizeIcm   = nullptr;

    void*    activeRdg     = nullptr;
    uint8_t* activeIcm     = nullptr;

    // L1-cached view params captured from system RAM right before CreateUniformBufferImmediate (zero USWC reads!)
    const uint8_t* cachedViewUb = nullptr;
    float viewM[16]{};
    float viewTile[4]{};
    float viewPre[4]{};
    float viewDim[8]{};
    float viewVt[4]{};
};
static thread_local ThreadCtx tls_ctx;

// Direct-mapped DRAM caches for immutable ub2 (16B) and ub3 (208B) so we NEVER re-read USWC upload heap memory.
// Keyed by (ub, mappedPtr): RHIUpdateUniformBuffer always allocates a fresh ResourceLocation, so key is immutable.
struct Ub2Entry { const uint8_t* ub = nullptr; const uint8_t* map = nullptr; float lod[4]{}; };
struct Ub3Entry { const uint8_t* ub = nullptr; const uint8_t* map = nullptr; float land[52]{}; };
constexpr size_t kUbCacheMask = 255;
static thread_local Ub2Entry tls_ub2Cache[kUbCacheMask + 1];
static thread_local Ub3Entry tls_ub3Cache[kUbCacheMask + 1];

static void* HookCreateViewUB(void* outRef, const uint8_t* viewParamsRam, U32 usage, U32 validation)
{
    void* ret = g_origCreateVub(outRef, viewParamsRam, usage, validation);
    if (viewParamsRam && outRef) {
        const auto* ub = *reinterpret_cast<const uint8_t* const*>(outRef);
        tls_ctx.cachedViewUb = ub;
        memcpy(tls_ctx.viewM,    viewParamsRam + 0,    64);
        memcpy(tls_ctx.viewTile, viewParamsRam + 960,  16);
        memcpy(tls_ctx.viewPre,  viewParamsRam + 1152, 16);
        memcpy(tls_ctx.viewDim,  viewParamsRam + 1984, 32);
        memcpy(tls_ctx.viewVt,   viewParamsRam + 3840, 16);
    }
    return ret;
}

static uint8_t* CreateDeferredIcm(void* rdg, void* scene, void* sceneUniforms)
{
    auto* gpuScene = static_cast<uint8_t*>(scene) + 0x2CA0;
    if (*(gpuScene + 0x3EC) == 0) return nullptr;
    const U32 slot = g_icmNext.fetch_add(1, std::memory_order_relaxed) & (kIcmRingSize - 1);
    uint8_t* icm = g_icmRing[slot];
    memset(icm, 0, 0x40);
    g_icmCtor(icm, sceneUniforms, 1, rdg);
    // Supply 1 zeroed FPackedView so BeginDeferredCulling creates DeferredContext
    // (VirtualTextureDraw uses EInstanceCullingFlags::NoViews = 1).
    *reinterpret_cast<void**>(icm + 0x28)   = g_dummyView;
    *reinterpret_cast<int32_t*>(icm + 0x30) = 1;
    *reinterpret_cast<int32_t*>(icm + 0x34) = 1;
    g_icmBeginDef(icm, rdg, gpuScene);
    void* defCtx = *reinterpret_cast<void**>(icm + 0x18);
    if (!defCtx) return nullptr;
    return icm;
}

static bool IsIcmReusable(uint8_t* icm)
{
    if (!icm) return false;
    auto* defCtx = *reinterpret_cast<const uint8_t* const*>(icm + 0x18);
    if (!defCtx) return false;
    // FInstanceCullingDeferredContext::bProcessed is at +0x198
    return *(defCtx + 0x198) == 0;
}

static void HookFinalize(void* owner, void* graph)
{
    g_finalizeCalls.fetch_add(1, std::memory_order_relaxed);
    const ThreadCtx prev = tls_ctx;
    tls_ctx.inFinalize    = true;
    tls_ctx.finalizeCount = owner ? *reinterpret_cast<const U32*>(static_cast<const uint8_t*>(owner) + 0x190) : 0u;
    tls_ctx.finalizeRdg   = graph;
    tls_ctx.finalizeScene = nullptr;
    tls_ctx.finalizeIcm   = nullptr;

    g_origFinalize(owner, graph);

    tls_ctx = prev;
}

static void HookRenderPages(void* rdg, const void* desc, void* sceneUniforms)
{
    g_batchesTotal.fetch_add(1, std::memory_order_relaxed);
    void*    prevRdg = tls_ctx.activeRdg;
    uint8_t* prevIcm = tls_ctx.activeIcm;
    tls_ctx.activeRdg = rdg;
    tls_ctx.activeIcm = nullptr;

    if (g_deferredCull.load(std::memory_order_relaxed) != 0 && rdg && desc && sceneUniforms) {
        void* scene = *reinterpret_cast<void* const*>(desc);
        const int32_t numPages = *reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(desc) + 0xF8);
        if (scene) {
            if (tls_ctx.inFinalize && tls_ctx.finalizeRdg == rdg && tls_ctx.finalizeCount >= 2) {
                if (tls_ctx.finalizeIcm && tls_ctx.finalizeScene == scene && IsIcmReusable(tls_ctx.finalizeIcm)) {
                    tls_ctx.activeIcm = tls_ctx.finalizeIcm;
                    g_batchesReused.fetch_add(1, std::memory_order_relaxed);
                } else {
                    uint8_t* icm = CreateDeferredIcm(rdg, scene, sceneUniforms);
                    if (icm) {
                        tls_ctx.finalizeScene = scene;
                        tls_ctx.finalizeIcm   = icm;
                        tls_ctx.activeIcm     = icm;
                        g_batchesDeferred.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else if (numPages >= 2) {
                uint8_t* icm = CreateDeferredIcm(rdg, scene, sceneUniforms);
                if (icm) {
                    tls_ctx.activeIcm = icm;
                    g_batchesDeferred.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }

    g_origRenderPages(rdg, desc, sceneUniforms);

    tls_ctx.activeRdg = prevRdg;
    tls_ctx.activeIcm = prevIcm;
}

static void HookAddSimpleMeshPass(void* rdg, void* params, void* scene, void* view, void* icm,
                                  void* evName, void* passFlags, void* lambda, void* rect)
{
    if (icm == nullptr && tls_ctx.activeIcm != nullptr && tls_ctx.activeRdg == rdg) {
        icm = tls_ctx.activeIcm;
        g_tilesDeferred.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_tilesImmediate.fetch_add(1, std::memory_order_relaxed);
    }
    g_origAddPass(rdg, params, scene, view, icm, evName, passFlags, lambda, rect);
}

// Extract CPU mapped pointer from FD3D12UniformBuffer (size at +0x28, ResourceLocation.MappedBaseAddress at +0xD8)
static const uint8_t* ReadUniformBufferData(const uint8_t* ub, U32 minBytes)
{
    if (!ub) return nullptr;
    const U32 cbSize = *reinterpret_cast<const U32*>(ub + 0x28);
    if (cbSize < minBytes) return nullptr;
    return *reinterpret_cast<const uint8_t* const*>(ub + 0xD8);
}

static const float* GetCachedUb2(const uint8_t* ub)
{
    const uint8_t* mem = ReadUniformBufferData(ub, 16u);
    if (!mem) return nullptr;
    const size_t idx = ((reinterpret_cast<uintptr_t>(ub) >> 6) ^ (reinterpret_cast<uintptr_t>(mem) >> 8)) & kUbCacheMask;
    auto& e = tls_ub2Cache[idx];
    if (e.ub != ub || e.map != mem) {
        memcpy(e.lod, mem, 16);
        e.ub = ub;
        e.map = mem;
    }
    return e.lod;
}

static const float* GetCachedUb3(const uint8_t* ub)
{
    const uint8_t* mem = ReadUniformBufferData(ub, 208u);
    if (!mem) return nullptr;
    const size_t idx = ((reinterpret_cast<uintptr_t>(ub) >> 6) ^ (reinterpret_cast<uintptr_t>(mem) >> 8)) & kUbCacheMask;
    auto& e = tls_ub3Cache[idx];
    if (e.ub != ub || e.map != mem) {
        memcpy(e.land, mem, 208);
        e.ub = ub;
        e.map = mem;
    }
    return e.land;
}

static void HookBuildRC(void* pass, void* rdg, void* view, void* scene, void* drawParams)
{
    const int mode = g_landTrimMode.load(std::memory_order_relaxed);
    if (mode != 0 && pass && view) {
        auto* p = static_cast<uint8_t*>(pass);
        auto* visData = *reinterpret_cast<uint8_t**>(p + 0x00);
        int32_t visNum = *reinterpret_cast<int32_t*>(p + 0x08);
        if (visData && visNum > 0 && visNum <= 4096) {
            const auto* viewUb = *reinterpret_cast<const uint8_t* const*>(static_cast<const uint8_t*>(view) + 0x20);
            bool haveView = false;
            rvt_land::Params lpBase{};
            if (viewUb && viewUb == tls_ctx.cachedViewUb) {
                memcpy(lpBase.m,    tls_ctx.viewM,    64);
                memcpy(lpBase.tile, tls_ctx.viewTile, 16);
                memcpy(lpBase.pre,  tls_ctx.viewPre,  16);
                memcpy(lpBase.dim,  tls_ctx.viewDim,  32);
                memcpy(lpBase.vt,   tls_ctx.viewVt,   16);
                haveView = true;
            } else if (const uint8_t* viewMem = ReadUniformBufferData(viewUb, 3856u)) {
                memcpy(lpBase.m,    viewMem + 0,    64);
                memcpy(lpBase.tile, viewMem + 960,  16);
                memcpy(lpBase.pre,  viewMem + 1152, 16);
                memcpy(lpBase.dim,  viewMem + 1984, 32);
                memcpy(lpBase.vt,   viewMem + 3840, 16);
                haveView = true;
            }
            if (haveView) {
                int32_t writeIdx = 0;
                for (int32_t i = 0; i < visNum; ++i) {
                    auto* vis = visData + static_cast<size_t>(i) * 0x40;
                    const auto* cmd = *reinterpret_cast<const uint8_t* const*>(vis + 0x00);
                    bool dropThis = false;
                    if (cmd) {
                        const U32 firstIdx = *reinterpret_cast<const U32*>(cmd + 0xC4);
                        const U32 numPrims = *reinterpret_cast<const U32*>(cmd + 0xC8);
                        const U32 numInst  = *reinterpret_cast<const U32*>(cmd + 0xCC);
                        if (numPrims == 129032u && firstIdx == 0u && numInst == 1u) {
                            g_landDrawsSeen.fetch_add(1, std::memory_order_relaxed);
                            const uint16_t sbSize = *reinterpret_cast<const uint16_t*>(cmd + 0x72);
                            const uint8_t* sbData = sbSize <= 0x50u
                                ? (cmd + 0x20)
                                : *reinterpret_cast<const uint8_t* const*>(cmd + 0x20);
                            if (sbData && sbSize >= 32u) {
                                const auto* ubs = reinterpret_cast<const uint8_t* const*>(sbData);
                                const float* lod  = GetCachedUb2(ubs[2]);
                                const float* land = GetCachedUb3(ubs[3]);
                                if (lod && land) {
                                    rvt_land::Params lp = lpBase;
                                    memcpy(lp.lod,  lod,  16);
                                    memcpy(lp.land, land, 208);
                                    rvt_land::Clip clip{};
                                    if (rvt_land::plan(lp, clip) &&
                                        (clip.count % 3u) == 0u &&
                                        clip.first + clip.count <= 387096u) {
                                        g_landMatched.fetch_add(1, std::memory_order_relaxed);
                                        g_landIdxBefore.fetch_add(387096ull, std::memory_order_relaxed);
                                        if (clip.mask == 0u) {
                                            g_landDisjoint.fetch_add(1, std::memory_order_relaxed);
                                            if (mode == 3) {
                                                dropThis = true;
                                                g_landDropped.fetch_add(1, std::memory_order_relaxed);
                                            } else if (mode == 2) {
                                                const U32 slot = g_cmdNext.fetch_add(1, std::memory_order_relaxed) & (kCmdRingSize - 1);
                                                uint8_t* dst = g_cmdRing[slot];
                                                memcpy(dst, cmd, kMeshDrawCmdSize);
                                                *reinterpret_cast<U32*>(dst + 0xC4) = clip.first;
                                                *reinterpret_cast<U32*>(dst + 0xC8) = clip.count / 3u;
                                                *reinterpret_cast<const uint8_t**>(vis + 0x00) = dst;
                                                g_landTrimmed.fetch_add(1, std::memory_order_relaxed);
                                                g_landIdxAfter.fetch_add(clip.count, std::memory_order_relaxed);
                                            } else {
                                                g_landIdxAfter.fetch_add(clip.count, std::memory_order_relaxed);
                                            }
                                        } else if (clip.count < 387096u) {
                                            g_landIdxAfter.fetch_add(clip.count, std::memory_order_relaxed);
                                            if (mode >= 2) {
                                                const U32 slot = g_cmdNext.fetch_add(1, std::memory_order_relaxed) & (kCmdRingSize - 1);
                                                uint8_t* dst = g_cmdRing[slot];
                                                memcpy(dst, cmd, kMeshDrawCmdSize);
                                                *reinterpret_cast<U32*>(dst + 0xC4) = clip.first;
                                                *reinterpret_cast<U32*>(dst + 0xC8) = clip.count / 3u;
                                                *reinterpret_cast<const uint8_t**>(vis + 0x00) = dst;
                                                g_landTrimmed.fetch_add(1, std::memory_order_relaxed);
                                            }
                                        } else {
                                            g_landIdxAfter.fetch_add(387096ull, std::memory_order_relaxed);
                                        }
                                    } else {
                                        g_landMiss.fetch_add(1, std::memory_order_relaxed);
                                    }
                                } else {
                                    g_landMiss.fetch_add(1, std::memory_order_relaxed);
                                }
                            } else {
                                g_landMiss.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                    if (!dropThis) {
                        if (writeIdx != i) {
                            memcpy(visData + static_cast<size_t>(writeIdx) * 0x40, vis, 0x40);
                        }
                        ++writeIdx;
                    }
                }
                if (writeIdx != visNum) {
                    *reinterpret_cast<int32_t*>(p + 0x08) = writeIdx;
                }
            }
        }
    }
    g_origBuildRc(pass, rdg, view, scene, drawParams);
}

static std::atomic<int> g_gpuDefaultCvars{1};
static std::atomic<int> g_primDedupMode{1};
static std::atomic<bool> g_gpuCvarsApplied{false};

// ---- PrimTransformDedup: measure/skip redundant bit-identical FScene::UpdatePrimitiveTransform calls ----
using UpdatePrimTransformFn = void (*)(void* scene, uint8_t* comp);
static UpdatePrimTransformFn g_origUpdatePrimTransform = nullptr;
static bool g_primDedupHooked = false;
static std::atomic<uint64_t> g_primCalls{0}, g_primNoProxy{0}, g_primRecreate{0}, g_primSameXform{0}, g_primSameAll{0}, g_primSkipped{0};

constexpr size_t kPrimStripes = 64;
constexpr size_t kPrimTableSize = 4096; // power of 2
struct PrimXformEntry {
    const void* comp = nullptr;
    const void* proxy = nullptr;
    double q[4] = {};   // +0x260 (32B)
    double t[3] = {};   // +0x280 (24B)
    double s[3] = {};   // +0x2A0 (24B)
    double b[7] = {};   // +0x108 (56B FBoxSphereBounds: Origin3 + BoxExtent3 + SphereRadius1)
};
static PrimXformEntry g_primTable[kPrimTableSize];
static SRWLOCK g_primLocks[kPrimStripes];
static bool g_primLocksInit = false;

static void HookUpdatePrimitiveTransform(void* scene, uint8_t* comp)
{
    const int mode = g_primDedupMode.load(std::memory_order_relaxed);
    if (mode <= 0 || !comp) {
        g_origUpdatePrimTransform(scene, comp);
        return;
    }
    g_primCalls.fetch_add(1, std::memory_order_relaxed);
    void* proxy = *reinterpret_cast<void* const*>(comp + 0x578);
    if (!proxy) {
        g_primNoProxy.fetch_add(1, std::memory_order_relaxed);
        g_origUpdatePrimTransform(scene, comp);
        return;
    }
    // Check ShouldRecreateProxyOnUpdateTransform() at comp->vtable[+0x7E0]
    using ShouldRecreateFn = uint8_t (*)(uint8_t*);
    auto** vt = *reinterpret_cast<void***>(comp);
    if (reinterpret_cast<ShouldRecreateFn>(vt[0x7E0 / 8])(comp) != 0) {
        g_primRecreate.fetch_add(1, std::memory_order_relaxed);
        g_origUpdatePrimTransform(scene, comp);
        return;
    }

    double q[4], t[3], s[3], b[7];
    memcpy(q, comp + 0x260, sizeof q);
    memcpy(t, comp + 0x280, sizeof t);
    memcpy(s, comp + 0x2A0, sizeof s);
    memcpy(b, comp + 0x108, sizeof b);

    const uintptr_t h = (reinterpret_cast<uintptr_t>(comp) >> 6) * 2654435761ull;
    const size_t idx = h & (kPrimTableSize - 1);
    const size_t stripe = idx & (kPrimStripes - 1);

    bool sameXform = false, sameAll = false;
    AcquireSRWLockExclusive(&g_primLocks[stripe]);
    PrimXformEntry& e = g_primTable[idx];
    if (e.comp == comp && e.proxy == proxy) {
        if (memcmp(e.q, q, sizeof q) == 0 && memcmp(e.t, t, sizeof t) == 0 && memcmp(e.s, s, sizeof s) == 0) {
            sameXform = true;
            if (memcmp(e.b, b, sizeof b) == 0) {
                sameAll = true;
            }
        }
    }
    if (!sameAll) {
        e.comp = comp;
        e.proxy = proxy;
        memcpy(e.q, q, sizeof q);
        memcpy(e.t, t, sizeof t);
        memcpy(e.s, s, sizeof s);
        memcpy(e.b, b, sizeof b);
    }
    ReleaseSRWLockExclusive(&g_primLocks[stripe]);

    if (sameXform) g_primSameXform.fetch_add(1, std::memory_order_relaxed);
    if (sameAll) {
        g_primSameAll.fetch_add(1, std::memory_order_relaxed);
        if (mode >= 2) {
            g_primSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    g_origUpdatePrimTransform(scene, comp);
}

using CityHash64Fn = uint64_t (*)(const uint8_t* data, size_t len);
static CityHash64Fn g_origCityHash64 = nullptr;
static bool g_rtSbtFixInstalled = false;
static uint8_t* g_rtSbtRelay = nullptr;

static uint64_t HashRtSbtKey(const uint8_t* keyBase, size_t ubBytes)
{
    uint64_t h = ubBytes ? g_origCityHash64(keyBase, ubBytes) : 0x9AE16A3B2F90404Full;
    const uint32_t shaderIdx = *reinterpret_cast<const uint32_t*>(keyBase + 0x3C);
    h ^= static_cast<uint64_t>(shaderIdx) * 0x9E3779B97F4A7C15ull;
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDull;
    h ^= (h >> 33);
    return h;
}

static void InstallRtSbtCacheFix(const GameModule& game)
{
    // Fix UE 5.3 FD3D12CommandContext::RHISetRayTracingHitGroup (exe+0x2530C80) excluding NumUniformBuffers == 0
    // (~49.2% of all RT hit-group bindings!) from CacheShaderRecords, and mix ShaderIndex into Key.Hash so every
    // zero-UB (and multi-shader shared-UB) record gets O(1) collision-free cache lookup.
    constexpr char kGatePat[] =
        "41 39 99 EC 00 00 00 0F 85 ?? ?? ?? ?? 39 9D 68 01 00 00 0F 85 ?? ?? ?? ?? "
        "8B 8D 58 01 00 00 8D 41 FF 83 F8 05 0F 87 ?? ?? ?? ??";
    const auto hits = FindAll(game.text, ParsePattern(kGatePat));
    if (hits.size() != 1) {
        Log("[rtsbt] cache-gate pattern mismatch (%zu): unavailable", hits.size());
        return;
    }
    uint8_t* const gate = const_cast<uint8_t*>(hits[0]) + 31; // 8D 41 FF 83 F8 05 (lea eax,[rcx-1]; cmp eax,5)
    // Locate the subsequent `lea rcx, [rbp+0x80]; call CityHash64` (48 8D 8D 80 00 00 00 E8 ??)
    const Pattern hashPat = ParsePattern("48 8D 8D 80 00 00 00 E8 ?? ?? ?? ??");
    const Section sub{gate, (gate + 160 < game.text.end) ? (gate + 160) : game.text.end};
    const auto hHits = FindAll(sub, hashPat);
    if (hHits.size() != 1) {
        Log("[rtsbt] CityHash64 call mismatch (%zu): unavailable", hHits.size());
        return;
    }
    uint8_t* const hashCall = const_cast<uint8_t*>(hHits[0]) + 7;
    uint8_t* const origHash = RipTarget(hashCall, 1, 5);
    if (!game.text.Contains(origHash)) {
        Log("[rtsbt] CityHash64 target out of range");
        return;
    }
    uint8_t* const relay = AllocNearGame(32);
    if (!relay) {
        Log("[rtsbt] AllocNearGame failed");
        return;
    }
    // Emit absolute jmp to HashRtSbtKey
    relay[0] = 0xFF; relay[1] = 0x25;
    relay[2] = 0; relay[3] = 0; relay[4] = 0; relay[5] = 0;
    const void* fnPtr = reinterpret_cast<const void*>(&HashRtSbtKey);
    memcpy(relay + 6, &fnPtr, 8);
    const intptr_t rel = reinterpret_cast<intptr_t>(relay) - reinterpret_cast<intptr_t>(hashCall) - 5;
    if (rel < INT32_MIN || rel > INT32_MAX) {
        FreeOwnCode(relay);
        return;
    }
    if (!rollback::SealExecMemoryOrFree(relay, 32, "rtsbt")) return;
    g_origCityHash64 = reinterpret_cast<CityHash64Fn>(origHash);
    g_rtSbtRelay = relay;
    uint8_t callPatch[5] = {0xE8};
    const int32_t r32 = static_cast<int32_t>(rel);
    memcpy(callPatch + 1, &r32, 4);
    // cmp ecx, 6; nop; nop; nop  (allows 0 <= NumUniformBuffers <= 6 into CacheShaderRecords)
    const uint8_t gatePatch[6] = {0x83, 0xF9, 0x06, 0x90, 0x90, 0x90};
    const rollback::PatchSite sites[2] = {
        rollback::PatchSite::MakeCode(hashCall, callPatch, 5),
        rollback::PatchSite::MakeCode(gate, gatePatch, 6),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        sites, relay, {}, CurrentLoadStage() == LoadStage::Late, "rtsbt");
    if (outcome.applied) {
        g_rtSbtFixInstalled = true;
        Log("[rtsbt] installed zero-UB SBT cache + ShaderIndex hash mix (gate=exe+0x%X, hashCall=exe+0x%X, origHash=exe+0x%X)",
            static_cast<unsigned>(gate - game.base),
            static_cast<unsigned>(hashCall - game.base),
            static_cast<unsigned>(origHash - game.base));
    } else {
        if (outcome.canClearOriginals) {
            g_origCityHash64 = nullptr;
            g_rtSbtRelay = nullptr;
        }
        Log("[rtsbt] WriteCode failed at site %zu (allRestored=%d)", outcome.failedSite, outcome.allRestored ? 1 : 0);
    }
}

// ---- SbtDirectUpload: upload RayTracing Shader Binding Table inline on DirectContext instead of CopyQueue ----
// UE 5.3's FD3D12RayTracingShaderTable::UploadToGPU (exe+0x251EBF0) calls FD3D12Buffer::UploadResourceDataViaCopyQueue
// (exe+0x250B510), which opens a separate Copy Queue command list, calls SubmitPayloads directly (flushing RdgSubmitBatch
// mid-frame!), and appends a CopyQueue SyncPoint onto DirectContext->BatchedSyncPoints.ToWait (making the Direct Queue
// payload unmergeable and stalling the GPU 3D engine on a cross-queue fence wait right before DispatchRays).
// Because UploadToGPU already holds the active DirectContext (r15) and immediately transitions the newly created
// COPY_DEST SBT buffer to NON_PIXEL_SHADER_RESOURCE on it, recording CopyBufferRegion directly on DirectContext is
// 100% D3D12-spec valid, bit-identical, and eliminates all CopyQueue flushes and cross-engine sync stalls for SBT uploads.
using SbtResLocCtorFn = void (*)(void* loc, void* dev);
using SbtUploadAllocFn = void* (*)(void* alloc, uint32_t size, uint32_t align, void* loc);
using SbtUpdateResFn = void (*)(void* ctx, void* fd3d12Res);
using SbtClearReqFn = void (*)(void* resLoc);
using SbtResLocDtorFn = void (*)(void* loc);

static SbtResLocCtorFn g_sbtResLocCtor = nullptr;
static SbtUploadAllocFn g_sbtUploadAlloc = nullptr;
static SbtUpdateResFn g_sbtUpdateRes = nullptr;
static SbtClearReqFn g_sbtClearReq = nullptr;
static SbtResLocDtorFn g_sbtResLocDtor = nullptr;
static uint32_t g_sbtUploadAllocOff = 0x15B8;
static bool g_sbtDirectUploadInstalled = false;
static uint8_t* g_sbtDirectRelay = nullptr;
static std::atomic<U64> g_sbtUpCalls{0};
static std::atomic<U64> g_sbtUpBytes{0};
static std::atomic<U64> g_sbtUpMaxBytes{0};
static bool g_sbtHasAvx2 = false;

static bool DetectAvx2Rvt()
{
    int info[4] = {};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    if ((info[2] & (1 << 27)) == 0 || (info[2] & (1 << 28)) == 0) return false;
    if ((_xgetbv(0) & 0x6) != 0x6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
}

__declspec(noinline) static void StreamCopyWcAvx2(void* dstRaw, const void* srcRaw, size_t size)
{
    auto* dst = static_cast<uint8_t*>(dstRaw);
    const auto* src = static_cast<const uint8_t*>(srcRaw);
    if (size < 64) {
        memcpy(dst, src, size);
        return;
    }
    const size_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
    if (mis) {
        const size_t lead = 32u - mis;
        memcpy(dst, src, lead);
        dst += lead;
        src += lead;
        size -= lead;
    }
    while (size >= 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 96), v3);
        dst += 128;
        src += 128;
        size -= 128;
    }
    while (size >= 32) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
        dst += 32;
        src += 32;
        size -= 32;
    }
    if (size) memcpy(dst, src, size);
    _mm_sfence();
}

__declspec(noinline) static void StreamCopyWcSse2(void* dstRaw, const void* srcRaw, size_t size)
{
    auto* dst = static_cast<uint8_t*>(dstRaw);
    const auto* src = static_cast<const uint8_t*>(srcRaw);
    if (size < 32) {
        memcpy(dst, src, size);
        return;
    }
    const size_t mis = reinterpret_cast<uintptr_t>(dst) & 15u;
    if (mis) {
        const size_t lead = 16u - mis;
        memcpy(dst, src, lead);
        dst += lead;
        src += lead;
        size -= lead;
    }
    while (size >= 64) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48));
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst), v0);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 16), v1);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 32), v2);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 48), v3);
        dst += 64;
        src += 64;
        size -= 64;
    }
    while (size >= 16) {
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        dst += 16;
        src += 16;
        size -= 16;
    }
    if (size) memcpy(dst, src, size);
    _mm_sfence();
}

static void UploadSbtDirect(void* dstBuf, void* directCtx, void* srcData)
{
    auto* buf = static_cast<uint8_t*>(dstBuf);
    auto* ctx = static_cast<uint8_t*>(directCtx);
    const uint32_t size = *reinterpret_cast<const uint32_t*>(buf + 0x20);
    uint8_t* dev = *reinterpret_cast<uint8_t**>(buf + 0x38);

    alignas(16) uint8_t uploadLoc[0x90];
    g_sbtResLocCtor(uploadLoc, dev);
    void* mapped = g_sbtUploadAlloc(dev + g_sbtUploadAllocOff, size, 4, uploadLoc);

    auto** dataVt = *static_cast<void***>(srcData);
    const void* srcPtr = reinterpret_cast<const void* (*)(void*)>(dataVt[2])(srcData); // +0x10 GetResourceData()
    if (mapped && srcPtr && size) {
        if (g_sbtHasAvx2) StreamCopyWcAvx2(mapped, srcPtr, size);
        else StreamCopyWcSse2(mapped, srcPtr, size);
    }

    if (*reinterpret_cast<void**>(ctx + 0xA8) == nullptr) {
        auto** ctxVt = *reinterpret_cast<void***>(ctx);
        reinterpret_cast<void (*)(void*)>(ctxVt[1])(ctx); // +0x08 OpenCommandList()
    }
    auto* cmdHandle = *reinterpret_cast<uint8_t**>(ctx + 0xA8);
    void* d3dCmdList = *reinterpret_cast<void**>(cmdHandle + 0x20);
    ++(*reinterpret_cast<uint32_t*>(cmdHandle + 0x170));

    uint8_t* dstRes = *reinterpret_cast<uint8_t**>(buf + 0x88);
    void* dstD3D = *reinterpret_cast<void**>(dstRes + 0x20);
    const uint64_t dstOff = *reinterpret_cast<const uint64_t*>(buf + 0xE0);

    uint8_t* srcRes = *reinterpret_cast<uint8_t**>(uploadLoc + 0x10);
    void* srcD3D = *reinterpret_cast<void**>(srcRes + 0x20);
    const uint64_t srcOff = *reinterpret_cast<const uint64_t*>(uploadLoc + 0x68);

    auto** cmdVt = *reinterpret_cast<void***>(d3dCmdList);
    using CopyBufRegionFn = void(WINAPI*)(void*, void*, uint64_t, void*, uint64_t, uint64_t);
    reinterpret_cast<CopyBufRegionFn>(cmdVt[0x78 / 8])(d3dCmdList, dstD3D, dstOff, srcD3D, srcOff, size);

    g_sbtUpdateRes(ctx, dstRes);
    g_sbtUpdateRes(ctx, srcRes);
    g_sbtClearReq(buf + 0x78);
    reinterpret_cast<void (*)(void*)>(dataVt[4])(srcData); // +0x20 Discard()
    g_sbtResLocDtor(uploadLoc);

    g_sbtUpCalls.fetch_add(1, std::memory_order_relaxed);
    g_sbtUpBytes.fetch_add(size, std::memory_order_relaxed);
    U64 prevMax = g_sbtUpMaxBytes.load(std::memory_order_relaxed);
    while (size > prevMax && !g_sbtUpMaxBytes.compare_exchange_weak(prevMax, size, std::memory_order_relaxed)) {}
}

static void InstallSbtDirectUpload(const GameModule& game)
{
    constexpr char kUploadSitePat[] =
        "48 8B 4E 60 4C 8D 46 38 48 8D 55 ?? E8 ?? ?? ?? ?? 49 63 7F 20 4C 8B F0";
    const auto hits = FindAll(game.text, ParsePattern(kUploadSitePat));
    if (hits.size() != 1) {
        Log("[sbtup] UploadToGPU pattern mismatch (%zu): unavailable", hits.size());
        return;
    }
    uint8_t* const site = const_cast<uint8_t*>(hits[0]);
    const Pattern transPat = ParsePattern("48 8B 56 60 41 B9 40 00 00 00 41 B8 00 04 00 00");
    const Section tail{site + 17, (site + 140 < game.text.end) ? (site + 140) : game.text.end};
    const auto tHits = FindAll(tail, transPat);
    if (tHits.size() != 1) {
        Log("[sbtup] transition site mismatch (%zu): unavailable", tHits.size());
        return;
    }
    uint8_t* const transSite = const_cast<uint8_t*>(tHits[0]);
    const intptr_t jmpDelta = transSite - (site + 17 + 2);
    if (jmpDelta < 0 || jmpDelta > 127) {
        Log("[sbtup] transition delta out of range (%lld)", static_cast<long long>(jmpDelta));
        return;
    }

    uint8_t* const origUpload = RipTarget(site + 12, 1, 5);
    if (!game.text.Contains(origUpload) || !game.text.Contains(origUpload + 0x244)) {
        Log("[sbtup] origUpload target out of range");
        return;
    }
    if (origUpload[0x35] != 0xE8 || origUpload[0x51] != 0xE8 || origUpload[0x14F] != 0xE8 ||
        origUpload[0x22C] != 0xE8 || origUpload[0x23F] != 0xE8 ||
        origUpload[0x42] != 0x48 || origUpload[0x43] != 0x81 || origUpload[0x44] != 0xC1) {
        Log("[sbtup] origUpload helper layout mismatch");
        return;
    }
    uint8_t* const fnCtor  = RipTarget(origUpload + 0x35,  1, 5);
    uint8_t* const fnAlloc = RipTarget(origUpload + 0x51,  1, 5);
    uint8_t* const fnRes   = RipTarget(origUpload + 0x14F, 1, 5);
    uint8_t* const fnClr   = RipTarget(origUpload + 0x22C, 1, 5);
    uint8_t* const fnDtor  = RipTarget(origUpload + 0x23F, 1, 5);
    if (!game.text.Contains(fnCtor) || !game.text.Contains(fnAlloc) || !game.text.Contains(fnRes) ||
        !game.text.Contains(fnClr)  || !game.text.Contains(fnDtor)) {
        Log("[sbtup] resolved helper out of range");
        return;
    }
    uint32_t allocOff = 0;
    memcpy(&allocOff, origUpload + 0x45, 4);

    uint8_t* const relay = AllocNearGame(32);
    if (!relay) {
        Log("[sbtup] AllocNearGame failed");
        return;
    }
    relay[0] = 0xFF; relay[1] = 0x25;
    relay[2] = 0; relay[3] = 0; relay[4] = 0; relay[5] = 0;
    const void* fnPtr = reinterpret_cast<const void*>(&UploadSbtDirect);
    memcpy(relay + 6, &fnPtr, 8);
    const intptr_t rel = reinterpret_cast<intptr_t>(relay) - reinterpret_cast<intptr_t>(site + 12) - 5;
    if (rel < INT32_MIN || rel > INT32_MAX) {
        FreeOwnCode(relay);
        return;
    }
    if (!rollback::SealExecMemoryOrFree(relay, 32, "sbtup")) return;
    g_sbtResLocCtor = reinterpret_cast<SbtResLocCtorFn>(fnCtor);
    g_sbtUploadAlloc = reinterpret_cast<SbtUploadAllocFn>(fnAlloc);
    g_sbtUpdateRes = reinterpret_cast<SbtUpdateResFn>(fnRes);
    g_sbtClearReq = reinterpret_cast<SbtClearReqFn>(fnClr);
    g_sbtResLocDtor = reinterpret_cast<SbtResLocDtorFn>(fnDtor);
    g_sbtUploadAllocOff = allocOff;
    g_sbtDirectRelay = relay;
    g_sbtHasAvx2 = DetectAvx2Rvt();

    // Replace site+8..site+18 (11 bytes):
    //   mov rdx, r15 (49 8B D7) ; nop (90)
    //   call relay   (E8 rel32)
    //   jmp short transSite (EB delta)
    uint8_t patch[11];
    patch[0] = 0x49; patch[1] = 0x8B; patch[2] = 0xD7; patch[3] = 0x90;
    patch[4] = 0xE8;
    const int32_t r32 = static_cast<int32_t>(rel);
    memcpy(patch + 5, &r32, 4);
    patch[9] = 0xEB;
    patch[10] = static_cast<uint8_t>(jmpDelta);
    const rollback::PatchSite sbtSite = rollback::PatchSite::MakeCode(site + 8, patch, sizeof(patch));
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&sbtSite, 1), relay, {}, CurrentLoadStage() == LoadStage::Late, "sbtup");
    if (outcome.applied) {
        g_sbtDirectUploadInstalled = true;
        Log("[sbtup] installed inline DirectContext SBT upload (site=exe+0x%X, origUpload=exe+0x%X, allocOff=0x%X, trans=exe+0x%X)",
            static_cast<unsigned>(site - game.base),
            static_cast<unsigned>(origUpload - game.base),
            allocOff,
            static_cast<unsigned>(transSite - game.base));
    } else {
        if (outcome.canClearOriginals) {
            g_sbtResLocCtor = nullptr;
            g_sbtUploadAlloc = nullptr;
            g_sbtUpdateRes = nullptr;
            g_sbtClearReq = nullptr;
            g_sbtResLocDtor = nullptr;
            g_sbtDirectRelay = nullptr;
        }
        Log("[sbtup] WriteCode failed (allRestored=%d)", outcome.allRestored ? 1 : 0);
    }
}

static void InstallRtBindingsBatchPatch(const GameModule& game)
{
    constexpr char kPat[] =
        "4C 8B DC 55 49 8D 6B A8 48 81 EC 50 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 08 "
        "49 89 5B F0 49 89 73 E8 49 89 7B E0 4D 89 63 D8 4D 8B E0 4C 8B 81 20 FF FF FF";
    const auto hits = FindAll(game.text, ParsePattern(kPat));
    if (hits.size() != 1) {
        Log("[rtsbt] RHISetRayTracingBindings pattern mismatch (%zu)", hits.size());
        return;
    }
    uint8_t* fn = const_cast<uint8_t*>(hits[0]);
    // Lower ParallelFor MinBatchSize from 1024 (0x400) -> 256 (0x100) while keeping UE's 5-task cap intact,
    // so 384..1535-binding calls fan out across workers instead of running single-threaded on RHIThread.
    const Pattern batchPat = ParsePattern("41 B8 00 04 00 00");
    const Section sub{fn, (fn + 0x120 < game.text.end) ? (fn + 0x120) : game.text.end};
    const auto bHits = FindAll(sub, batchPat);
    if (bHits.size() == 1) {
        const uint8_t b256[6] = {0x41, 0xB8, 0x00, 0x01, 0x00, 0x00};
        const rollback::PatchSite site = rollback::PatchSite::MakeCode(const_cast<uint8_t*>(bHits[0]), b256, 6);
        const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
            std::span<const rollback::PatchSite>(&site, 1), nullptr, {},
            CurrentLoadStage() == LoadStage::Late, "rtsbt");
        if (ro.applied) {
            Log("[rtsbt] RHISetRayTracingBindings MinBatchSize 1024 -> 256 (exe+0x%X)",
                static_cast<unsigned>(bHits[0] - game.base));
        }
    }
}

// ---- FastRtHitGroup: lock-free shared cross-task SBT HitGroup cache + inline SSE2 copy ----
// Replaces the serial & parallel RHISetRayTracingHitGroup (exe+0x2530C80) calls inside RHISetRayTracingBindings:
//  - NumUB == 0 && Loose == 0 (49.2% of all bindings): O(1) direct array lookup by ShaderIndex (zero memcpy, zero hash).
//  - 1 <= NumUB <= 12 && Loose == 0 (50.8% of all bindings): inline 64-bit hash + shared lock-free 16384-slot table
//    across all 5 parallel tasks (eliminating 5-way cache-miss duplication, CityHash64, and all VCRUNTIME140 memcpy calls).
//  - Cache misses run 100% unmodified UE 5.3 RHISetRayTracingHitGroup and verify ShaderIdentifier != Null before publishing.
using SetRtBindingsFn = void (*)(void* ctx, void* rtScene, void* rtPipeline, uint32_t numBindings, const void* bindings, uint8_t bindingType);
using SetRtHitGroupFn = void (*)(
    void* cmdCtx, void* device, void* sbt, void* scene,
    void* pipeline, uint32_t instanceIdx, uint32_t segmentIdx, uint32_t shaderSlot,
    uint32_t shaderIdx, uint32_t numUBs, const uint64_t* ubs, uint32_t looseSize,
    const void* looseData, uint32_t userData, int32_t taskIndex);

struct alignas(16) ZeroUbSlot {
    std::atomic<uint32_t> gen{0}; // bit 31 = writing, bits 0..30 = epoch
    uint32_t shaderIdx = 0;
    uint32_t recIdx = 0;
    uint32_t pad = 0;
};

// Single-cache-line (64 B) slot for 1..6 UBs (covers >98% of RT hit groups; 2048 slots = 128 KiB L2-resident!)
struct alignas(64) UbCacheSlot6 {
    std::atomic<uint32_t> gen{0}; // bit 31 = writing, bits 0..30 = epoch
    uint32_t recIdx = 0;
    uint16_t shaderIdx = 0;
    uint16_t numUBs = 0;
    uint32_t hashLo = 0;
    uint64_t ubs[6]{};
};
static_assert(sizeof(UbCacheSlot6) == 64, "UbCacheSlot6 must fit in one 64-byte cache line");

// Overflow slot for 7..12 UBs (or shaderIdx > 65535): 512 slots = 64 KiB
struct alignas(64) UbCacheSlot12 {
    std::atomic<uint32_t> gen{0}; // bit 31 = writing, bits 0..30 = epoch
    uint32_t shaderIdx = 0;
    uint32_t numUBs = 0;
    uint32_t recIdx = 0;
    uint64_t hash = 0;
    uint64_t ubs[12]{};
    uint64_t pad = 0;
};

constexpr size_t kZeroUbSlots = 8192;
constexpr size_t kRtUb6Slots = 2048;
constexpr size_t kRtUb6Mask = kRtUb6Slots - 1;
constexpr size_t kRtUb12Slots = 512;
constexpr size_t kRtUb12Mask = kRtUb12Slots - 1;
constexpr uint32_t kMaxFastUBs = 12;

static SetRtBindingsFn g_origSetRtBindingsFast = nullptr;
static SetRtHitGroupFn g_origSetRtHitGroup = nullptr;
static const volatile int32_t* g_cacheShaderRecordsPtr = nullptr;
static ZeroUbSlot* g_zeroUbTable = nullptr;
static UbCacheSlot6* g_ub6Table = nullptr;
static UbCacheSlot12* g_ub12Table = nullptr;
static uint8_t* g_fastHitGroupRelay = nullptr;
static bool g_fastRtHitGroupInstalled = false;

static std::atomic<uint32_t> g_rtEpoch{1};
static std::atomic<uint32_t> g_rtEpochActive{0};  // 0 = disabled/overlapping, >0 = active single-caller epoch
static std::atomic<uint32_t> g_rtSeq{0};          // seqlock: odd = writing g_rtBatch, even = stable
static std::atomic<int32_t>  g_rtActiveCallers{0};
static std::atomic<void*>    g_rtActiveSbt{nullptr};
static std::atomic<bool>     g_rtCacheBusy{false};
struct alignas(64) RtBatchCtx {
    const void*     scene = nullptr;
    const void*     pipeline = nullptr;
    const uint8_t*  shaderIdBase = nullptr;
    const uint32_t* instOffsetBase = nullptr;
    const uint32_t* instContribBase = nullptr;
    const uint8_t*  sysParamBase0 = nullptr;
    uint32_t        numShaderSlots = 0;
    uint32_t        epoch = 0;
    uint8_t         enabled = 0;
    uint8_t         pad[7]{};
};
static RtBatchCtx g_rtBatch{};

static std::atomic<U64> g_frtBindCalls{0}, g_frtBindTotal{0}, g_frtBindTicks{0}, g_frtBindMaxTicks{0};
static std::atomic<U64> g_frtHit0{0}, g_frtHitUb{0}, g_frtMiss{0}, g_frtFallback{0};
static std::atomic<U64> g_frtOverlap{0}, g_frtSbtMismatch{0};

struct FrtTlsCounts {
    U64 hit0 = 0, hitUb = 0, miss = 0, fb = 0;
    U32 ctr = 0;
    void Flush()
    {
        if (hit0) { g_frtHit0.fetch_add(hit0, std::memory_order_relaxed); hit0 = 0; }
        if (hitUb) { g_frtHitUb.fetch_add(hitUb, std::memory_order_relaxed); hitUb = 0; }
        if (miss) { g_frtMiss.fetch_add(miss, std::memory_order_relaxed); miss = 0; }
        if (fb) { g_frtFallback.fetch_add(fb, std::memory_order_relaxed); fb = 0; }
        ctr = 0;
    }
    inline void Tick() { if (++ctr >= 4096u) Flush(); }
    ~FrtTlsCounts() { Flush(); }
};
static inline FrtTlsCounts& FrtCounts() { thread_local FrtTlsCounts c; return c; }

static inline bool ShaderIdEq32(const uint8_t* a, const uint8_t* b)
{
    const __m128i eq0 = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
    const __m128i eq1 = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16)),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16)));
    return _mm_movemask_epi8(_mm_and_si128(eq0, eq1)) == 0xFFFF;
}

static inline uint8_t* DecodeSbtDataPtr(const uint8_t* sbtPlus40)
{
    intptr_t raw = *reinterpret_cast<const intptr_t*>(sbtPlus40);
    if (raw & 1) {
        return const_cast<uint8_t*>(sbtPlus40 + (raw >> 24));
    }
    return reinterpret_cast<uint8_t*>(raw);
}

static inline void CopySbtHitFast(
    uint8_t* dst, const uint8_t* cachedRec, const uint8_t* shaderIdPtr,
    const uint8_t* sysParamSrc, uint32_t userData, uint32_t instContrib, uint32_t stride)
{
    // 0x00..0x1F: 32-byte ShaderIdentifier
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),      _mm_loadu_si128(reinterpret_cast<const __m128i*>(shaderIdPtr)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_loadu_si128(reinterpret_cast<const __m128i*>(shaderIdPtr + 16)));
    // 0x20..0x47: 40-byte HitGroupSystemParameters with userData (+0x3C) and instContrib (+0x40)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0x20), _mm_loadu_si128(reinterpret_cast<const __m128i*>(sysParamSrc)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0x30), _mm_loadu_si128(reinterpret_cast<const __m128i*>(sysParamSrc + 0x10)));
    *reinterpret_cast<uint64_t*>(dst + 0x40) = *reinterpret_cast<const uint64_t*>(sysParamSrc + 0x20);
    *reinterpret_cast<uint32_t*>(dst + 0x3C) = userData;
    *reinterpret_cast<uint32_t*>(dst + 0x40) = instContrib;
    // 0x48..stride: cached local root signature parameters (inline SSE2/QWORD, zero DLL memcpy)
    const uint32_t tail = stride - 0x48u;
    uint32_t off = 0;
    for (; off + 16u <= tail; off += 16u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0x48u + off),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(cachedRec + 0x48u + off)));
    }
    for (; off + 8u <= tail; off += 8u) {
        *reinterpret_cast<uint64_t*>(dst + 0x48u + off) = *reinterpret_cast<const uint64_t*>(cachedRec + 0x48u + off);
    }
    for (; off < tail; ++off) dst[0x48u + off] = cachedRec[0x48u + off];
}

static void HookSetRayTracingBindingsFast(void* ctx, void* rtScene, void* rtPipeline, uint32_t numBindings, const void* bindings, uint8_t bindingType)
{
    if (bindingType != 0 || !g_fastRtHitGroupInstalled) {
        g_origSetRtBindingsFast(ctx, rtScene, rtPipeline, numBindings, bindings, bindingType);
        return;
    }
    const int32_t active = g_rtActiveCallers.fetch_add(1, std::memory_order_acq_rel) + 1;
    const bool ownsCache = (active == 1) && !g_rtCacheBusy.exchange(true, std::memory_order_acq_rel);
    if (ownsCache) {
        g_rtEpochActive.store(0, std::memory_order_release);
        g_rtSeq.fetch_add(1, std::memory_order_acq_rel);  // odd: mutating g_rtBatch
        uint32_t epoch = g_rtEpoch.load(std::memory_order_relaxed) + 1u;
        if (epoch >= 0x7FFF0000u) {
            if (g_zeroUbTable) memset(g_zeroUbTable, 0, kZeroUbSlots * sizeof(ZeroUbSlot));
            if (g_ub6Table) memset(g_ub6Table, 0, kRtUb6Slots * sizeof(UbCacheSlot6));
            if (g_ub12Table) memset(g_ub12Table, 0, kRtUb12Slots * sizeof(UbCacheSlot12));
            epoch = 1u;
        }
        g_rtEpoch.store(epoch, std::memory_order_relaxed);
        const auto* const sc = static_cast<const uint8_t*>(rtScene);
        const auto* const pl = static_cast<const uint8_t*>(rtPipeline);
        const bool ok = sc && pl &&
                        (!g_cacheShaderRecordsPtr || *g_cacheShaderRecordsPtr != 0) &&
                        *reinterpret_cast<const uint32_t*>(sc + 0xEC) == 0;
        if (ok) {
            g_rtBatch.scene = rtScene;
            g_rtBatch.pipeline = rtPipeline;
            g_rtBatch.shaderIdBase = *reinterpret_cast<const uint8_t* const*>(pl + 0x60);
            g_rtBatch.instOffsetBase = *reinterpret_cast<const uint32_t* const*>(sc + 0xB8);
            g_rtBatch.instContribBase = *reinterpret_cast<const uint32_t* const*>(sc + 0xA8);
            g_rtBatch.sysParamBase0 = *reinterpret_cast<const uint8_t* const*>(sc + 0x178);
            g_rtBatch.numShaderSlots = *reinterpret_cast<const uint32_t*>(sc + 0xE0);
            g_rtBatch.epoch = epoch;
            g_rtBatch.enabled = 1;
        } else {
            g_rtBatch.enabled = 0;
        }
        g_rtActiveSbt.store(nullptr, std::memory_order_relaxed);
        g_rtSeq.fetch_add(1, std::memory_order_release);  // even: stable snapshot
        if (ok && g_rtActiveCallers.load(std::memory_order_acquire) == 1) {
            g_rtEpochActive.store(epoch, std::memory_order_release);
        }
    } else {
        // Overlapping caller: immediately invalidate cache so all workers fail closed to stock.
        g_rtEpochActive.store(0, std::memory_order_release);
        g_frtOverlap.fetch_add(1, std::memory_order_relaxed);
    }

    LARGE_INTEGER t0{}, t1{};
    QueryPerformanceCounter(&t0);
    g_origSetRtBindingsFast(ctx, rtScene, rtPipeline, numBindings, bindings, bindingType);
    QueryPerformanceCounter(&t1);

    if (ownsCache) {
        g_rtEpochActive.store(0, std::memory_order_release);
        g_rtSeq.fetch_add(1, std::memory_order_acq_rel);
        g_rtBatch.enabled = 0;
        g_rtBatch.scene = nullptr;
        g_rtBatch.pipeline = nullptr;
        g_rtActiveSbt.store(nullptr, std::memory_order_relaxed);
        g_rtSeq.fetch_add(1, std::memory_order_release);
        g_rtCacheBusy.store(false, std::memory_order_release);
    }
    g_rtActiveCallers.fetch_sub(1, std::memory_order_acq_rel);
    FrtCounts().Flush();
    const U64 dt = (t1.QuadPart > t0.QuadPart) ? static_cast<U64>(t1.QuadPart - t0.QuadPart) : 0ull;
    g_frtBindCalls.fetch_add(1, std::memory_order_relaxed);
    g_frtBindTotal.fetch_add(numBindings, std::memory_order_relaxed);
    g_frtBindTicks.fetch_add(dt, std::memory_order_relaxed);
    U64 prevMax = g_frtBindMaxTicks.load(std::memory_order_relaxed);
    while (dt > prevMax && !g_frtBindMaxTicks.compare_exchange_weak(prevMax, dt, std::memory_order_relaxed)) {}
}

static void FastSetRayTracingHitGroup(
    void* cmdCtx, void* device, void* sbt, void* scene,
    void* pipeline, uint32_t instanceIdx, uint32_t segmentIdx, uint32_t shaderSlot,
    uint32_t shaderIdx, uint32_t numUBs, const uint64_t* ubs, uint32_t looseSize,
    const void* looseData, uint32_t userData, int32_t taskIndex)
{
    const uint32_t curGen = g_rtEpochActive.load(std::memory_order_acquire);
    if (!curGen || looseSize != 0 || numUBs > kMaxFastUBs || !sbt) {
        auto& fc = FrtCounts(); ++fc.fb; fc.Tick();
        g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                            shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
        return;
    }
    // Seqlock snapshot of g_rtBatch to prevent torn reads during concurrent teardown.
    const uint32_t seq1 = g_rtSeq.load(std::memory_order_acquire);
    if (seq1 & 1u) {
        auto& fc = FrtCounts(); ++fc.fb; fc.Tick();
        g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                            shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
        return;
    }
    const RtBatchCtx bc = g_rtBatch;
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t seq2 = g_rtSeq.load(std::memory_order_acquire);
    if (seq1 != seq2 || !bc.enabled || bc.epoch != curGen || bc.scene != scene || bc.pipeline != pipeline ||
        g_rtEpochActive.load(std::memory_order_acquire) != curGen) {
        auto& fc = FrtCounts(); ++fc.fb; fc.Tick();
        g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                            shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
        return;
    }
    // Enforce single SBT pointer per active epoch so cached recIdx can never cross SBTs.
    void* expectedSbt = g_rtActiveSbt.load(std::memory_order_acquire);
    if (!expectedSbt) {
        if (g_rtActiveSbt.compare_exchange_strong(expectedSbt, sbt, std::memory_order_acq_rel, std::memory_order_acquire))
            expectedSbt = sbt;
    }
    if (expectedSbt != sbt) {
        g_frtSbtMismatch.fetch_add(1, std::memory_order_relaxed);
        auto& fc = FrtCounts(); ++fc.fb; fc.Tick();
        g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                            shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
        return;
    }

    auto* const sbtBytes = static_cast<uint8_t*>(sbt);
    const uint32_t stride = *reinterpret_cast<const uint32_t*>(sbtBytes + 0x34);
    if (stride < 0x48u || stride > 4096u) {
        auto& fc = FrtCounts(); ++fc.fb; fc.Tick();
        g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                            shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
        return;
    }

    const uint32_t hitGroupOff = *reinterpret_cast<const uint32_t*>(sbtBytes + 0x20);
    const uint32_t base = bc.instOffsetBase[instanceIdx] + segmentIdx;
    const uint32_t recordIdx = base * bc.numShaderSlots + shaderSlot;
    uint8_t* const recBase = DecodeSbtDataPtr(sbtBytes + 0x40);
    uint8_t* const dst = recBase + hitGroupOff + static_cast<size_t>(recordIdx) * stride;
    const uint8_t* const shaderIdPtr = bc.shaderIdBase + static_cast<size_t>(shaderIdx) * 32u;

    auto getSysParamSrc = [&]() -> const uint8_t* {
        const uint32_t gpuIdx = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(device) + 8);
        if (gpuIdx == 0) {
            return bc.sysParamBase0 + static_cast<size_t>(base) * 40u;
        }
        const auto* const sceneBytes = static_cast<const uint8_t*>(scene);
        const uint8_t* geom = (*reinterpret_cast<const uint8_t* const* const*>(sceneBytes + 0x98))[instanceIdx];
        return *reinterpret_cast<const uint8_t* const*>(geom + static_cast<size_t>(gpuIdx + 15u) * 16u) + static_cast<size_t>(segmentIdx) * 40u;
    };

    if (numUBs == 0 && shaderIdx < kZeroUbSlots) {
        ZeroUbSlot& z = g_zeroUbTable[shaderIdx];
        if (z.gen.load(std::memory_order_acquire) == curGen && z.shaderIdx == shaderIdx) {
            const uint8_t* cachedRec = recBase + hitGroupOff + static_cast<size_t>(z.recIdx) * stride;
            CopySbtHitFast(dst, cachedRec, shaderIdPtr, getSysParamSrc(), userData, bc.instContribBase[instanceIdx], stride);
            if (!sbtBytes[0x58]) sbtBytes[0x58] = 1;
            auto& fc = FrtCounts(); ++fc.hit0; fc.Tick();
            return;
        }
        { auto& fc = FrtCounts(); ++fc.miss; fc.Tick(); }
        g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                            shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
        if (g_rtEpochActive.load(std::memory_order_acquire) == curGen && ShaderIdEq32(dst, shaderIdPtr)) {
            uint32_t g = z.gen.load(std::memory_order_relaxed);
            if ((g & 0x7FFFFFFFu) != curGen) {
                if (z.gen.compare_exchange_strong(g, curGen | 0x80000000u, std::memory_order_acquire, std::memory_order_relaxed)) {
                    z.shaderIdx = shaderIdx;
                    z.recIdx = recordIdx;
                    z.gen.store(curGen, std::memory_order_release);
                }
            }
        }
        return;
    }

    if (numUBs >= 1 && numUBs <= kMaxFastUBs && ubs) {
        uint64_t h = (static_cast<uint64_t>(shaderIdx) << 32) ^ static_cast<uint64_t>(numUBs);
        for (uint32_t i = 0; i < numUBs; ++i) {
            h ^= ubs[i] * 0x9E3779B97F4A7C15ull;
            h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        }
        h ^= (h >> 31);

        if (numUBs <= 6u && shaderIdx <= 0xFFFFu) {
            const uint32_t h32 = static_cast<uint32_t>(h ^ (h >> 32));
            const size_t startSlot = static_cast<size_t>(h) & kRtUb6Mask;
            int firstFree = -1;
            for (uint32_t probe = 0; probe < 12u; ++probe) {
                const size_t idx = (startSlot + probe) & kRtUb6Mask;
                UbCacheSlot6& s = g_ub6Table[idx];
                const uint32_t g = s.gen.load(std::memory_order_acquire);
                if ((g & 0x7FFFFFFFu) != curGen) {
                    if (firstFree < 0) firstFree = static_cast<int>(idx);
                    break;
                }
                if (g == curGen && s.hashLo == h32 && s.shaderIdx == shaderIdx && s.numUBs == numUBs) {
                    bool eq = true;
                    for (uint32_t i = 0; i < numUBs; ++i) {
                        if (s.ubs[i] != ubs[i]) { eq = false; break; }
                    }
                    if (eq) {
                        const uint8_t* cachedRec = recBase + hitGroupOff + static_cast<size_t>(s.recIdx) * stride;
                        CopySbtHitFast(dst, cachedRec, shaderIdPtr, getSysParamSrc(), userData, bc.instContribBase[instanceIdx], stride);
                        if (!sbtBytes[0x58]) sbtBytes[0x58] = 1;
                        auto& fc = FrtCounts(); ++fc.hitUb; fc.Tick();
                        return;
                    }
                }
            }

            { auto& fc = FrtCounts(); ++fc.miss; fc.Tick(); }
            g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                                shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
            if (firstFree >= 0 && g_rtEpochActive.load(std::memory_order_acquire) == curGen && ShaderIdEq32(dst, shaderIdPtr)) {
                UbCacheSlot6& s = g_ub6Table[firstFree];
                uint32_t g = s.gen.load(std::memory_order_relaxed);
                if ((g & 0x7FFFFFFFu) != curGen) {
                    if (s.gen.compare_exchange_strong(g, curGen | 0x80000000u, std::memory_order_acquire, std::memory_order_relaxed)) {
                        s.recIdx = recordIdx;
                        s.shaderIdx = static_cast<uint16_t>(shaderIdx);
                        s.numUBs = static_cast<uint16_t>(numUBs);
                        s.hashLo = h32;
                        for (uint32_t i = 0; i < numUBs; ++i) s.ubs[i] = ubs[i];
                        s.gen.store(curGen, std::memory_order_release);
                    }
                }
            }
            return;
        }

        const size_t startSlot = static_cast<size_t>(h) & kRtUb12Mask;
        int firstFree = -1;
        for (uint32_t probe = 0; probe < 12u; ++probe) {
            const size_t idx = (startSlot + probe) & kRtUb12Mask;
            UbCacheSlot12& s = g_ub12Table[idx];
            const uint32_t g = s.gen.load(std::memory_order_acquire);
            if ((g & 0x7FFFFFFFu) != curGen) {
                if (firstFree < 0) firstFree = static_cast<int>(idx);
                break;
            }
            if (g == curGen && s.hash == h && s.shaderIdx == shaderIdx && s.numUBs == numUBs) {
                bool eq = true;
                for (uint32_t i = 0; i < numUBs; ++i) {
                    if (s.ubs[i] != ubs[i]) { eq = false; break; }
                }
                if (eq) {
                    const uint8_t* cachedRec = recBase + hitGroupOff + static_cast<size_t>(s.recIdx) * stride;
                    CopySbtHitFast(dst, cachedRec, shaderIdPtr, getSysParamSrc(), userData, bc.instContribBase[instanceIdx], stride);
                    if (!sbtBytes[0x58]) sbtBytes[0x58] = 1;
                    auto& fc = FrtCounts(); ++fc.hitUb; fc.Tick();
                    return;
                }
            }
        }

        { auto& fc = FrtCounts(); ++fc.miss; fc.Tick(); }
        g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                            shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
        if (firstFree >= 0 && g_rtEpochActive.load(std::memory_order_acquire) == curGen && ShaderIdEq32(dst, shaderIdPtr)) {
            UbCacheSlot12& s = g_ub12Table[firstFree];
            uint32_t g = s.gen.load(std::memory_order_relaxed);
            if ((g & 0x7FFFFFFFu) != curGen) {
                if (s.gen.compare_exchange_strong(g, curGen | 0x80000000u, std::memory_order_acquire, std::memory_order_relaxed)) {
                    s.shaderIdx = shaderIdx;
                    s.numUBs = numUBs;
                    s.recIdx = recordIdx;
                    s.hash = h;
                    for (uint32_t i = 0; i < numUBs; ++i) s.ubs[i] = ubs[i];
                    s.gen.store(curGen, std::memory_order_release);
                }
            }
        }
        return;
    }

    { auto& fc = FrtCounts(); ++fc.fb; fc.Tick(); }
    g_origSetRtHitGroup(cmdCtx, device, sbt, scene, pipeline, instanceIdx, segmentIdx, shaderSlot,
                        shaderIdx, numUBs, ubs, looseSize, looseData, userData, taskIndex);
}

static void InstallFastRtHitGroup(const GameModule& game)
{
    // 1. Locate RHISetRayTracingBindings
    constexpr char kBindPat[] =
        "4C 8B DC 55 49 8D 6B A8 48 81 EC 50 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 08 "
        "49 89 5B F0 49 89 73 E8 49 89 7B E0 4D 89 63 D8 4D 8B E0 4C 8B 81 20 FF FF FF";
    const auto bHits = FindAll(game.text, ParsePattern(kBindPat));
    if (bHits.size() != 1) {
        Log("[fastrt] RHISetRayTracingBindings mismatch (%zu): unavailable", bHits.size());
        return;
    }
    uint8_t* const bindFn = const_cast<uint8_t*>(bHits[0]);

    // 2. Find call ParallelForWithExistingTaskContext inside RHISetRayTracingBindings (88 44 24 20 E8 ??)
    const Section bindSub{bindFn, (bindFn + 0x180 < game.text.end) ? (bindFn + 0x180) : game.text.end};
    const auto pfHits = FindAll(bindSub, ParsePattern("88 44 24 20 E8 ?? ?? ?? ??"));
    if (pfHits.size() != 1) {
        Log("[fastrt] ParallelFor call mismatch (%zu): unavailable", pfHits.size());
        return;
    }
    uint8_t* const parForFn = RipTarget(pfHits[0] + 4, 1, 5);
    if (!game.text.Contains(parForFn)) return;

    // 3. Find serial RHISetRayTracingHitGroup call inside parForFn and verify via GRayTracingCacheShaderRecords
    const Section pfSub{parForFn, (parForFn + 0x200 < game.text.end) ? (parForFn + 0x200) : game.text.end};
    const auto serHits = FindAll(pfSub, ParsePattern("48 8B 0B 48 89 44 24 20 E8 ?? ?? ?? ??"));
    uint8_t* hitGroupFn = nullptr;
    for (uint8_t* h : serHits) {
        uint8_t* const cand = RipTarget(h + 8, 1, 5);
        if (!game.text.Contains(cand)) continue;
        const Section hgSub{cand, (cand + 0x200 < game.text.end) ? (cand + 0x200) : game.text.end};
        const auto cvHits = FindAll(hgSub, ParsePattern("C6 46 58 01 39 1D ?? ?? ?? ??"));
        if (cvHits.size() == 1) {
            hitGroupFn = cand;
            g_cacheShaderRecordsPtr = reinterpret_cast<const volatile int32_t*>(RipTarget(cvHits[0] + 4, 2, 6));
            break;
        }
    }
    if (!hitGroupFn) {
        Log("[fastrt] serial HitGroup call not found (cand=%zu): unavailable", serHits.size());
        return;
    }

    // 5. Find all `mov [rsp+20h], rax; call hitGroupFn` sites (serial + parallel worker lambda)
    uint8_t* callSites[8] = {};
    int numSites = 0;
    const Pattern callPat = ParsePattern("48 89 44 24 20 E8 ?? ?? ?? ??");
    for (uint8_t* p : FindAll(game.text, callPat)) {
        if (RipTarget(p + 5, 1, 5) == hitGroupFn) {
            if (numSites < 8) callSites[numSites++] = p + 5;
        }
    }
    if (numSites < 1 || numSites > 3) {
        Log("[fastrt] HitGroup call site count unexpected (%d): unavailable", numSites);
        return;
    }

    g_zeroUbTable = static_cast<ZeroUbSlot*>(VirtualAlloc(nullptr, kZeroUbSlots * sizeof(ZeroUbSlot), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    g_ub6Table = static_cast<UbCacheSlot6*>(VirtualAlloc(nullptr, kRtUb6Slots * sizeof(UbCacheSlot6), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    g_ub12Table = static_cast<UbCacheSlot12*>(VirtualAlloc(nullptr, kRtUb12Slots * sizeof(UbCacheSlot12), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    uint8_t* const relay = AllocNearGame(32);
    if (!g_zeroUbTable || !g_ub6Table || !g_ub12Table || !relay) {
        Log("[fastrt] allocation failed");
        return;
    }
    relay[0] = 0xFF; relay[1] = 0x25;
    relay[2] = 0; relay[3] = 0; relay[4] = 0; relay[5] = 0;
    const void* fnPtr = reinterpret_cast<const void*>(&FastSetRayTracingHitGroup);
    memcpy(relay + 6, &fnPtr, 8);
    if (!rollback::SealExecMemoryOrFree(relay, 32, "fastrt")) return;

    g_origSetRtBindingsFast = reinterpret_cast<SetRtBindingsFn>(bindFn);
    g_origSetRtHitGroup = reinterpret_cast<SetRtHitGroupFn>(hitGroupFn);
    g_fastHitGroupRelay = relay;

    std::vector<rollback::PatchSite> txSites;
    int hookedSlots = 0;
    for (auto** slot = reinterpret_cast<void**>(game.rdata.begin); slot + 1 <= reinterpret_cast<void**>(game.rdata.end); ++slot) {
        if (*slot == bindFn) {
            txSites.push_back(rollback::PatchSite::MakePointer(slot, reinterpret_cast<void*>(&HookSetRayTracingBindingsFast)));
            ++hookedSlots;
        }
    }
    if (hookedSlots == 0) {
        FreeOwnCode(relay);
        g_fastHitGroupRelay = nullptr;
        Log("[fastrt] vtable slot not found");
        return;
    }

    int patchedSites = 0;
    for (int i = 0; i < numSites; ++i) {
        const intptr_t rel = reinterpret_cast<intptr_t>(relay) - reinterpret_cast<intptr_t>(callSites[i]) - 5;
        if (rel < INT32_MIN || rel > INT32_MAX) {
            FreeOwnCode(relay);
            g_fastHitGroupRelay = nullptr;
            Log("[fastrt] call site %d out of rel32 range", i);
            return;
        }
        uint8_t patch[5] = {0xE8};
        const int32_t r32 = static_cast<int32_t>(rel);
        memcpy(patch + 1, &r32, 4);
        txSites.push_back(rollback::PatchSite::MakeCode(callSites[i], patch, 5));
        ++patchedSites;
    }
    if (patchedSites == 0) {
        FreeOwnCode(relay);
        g_fastHitGroupRelay = nullptr;
        return;
    }
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        txSites, relay, {}, CurrentLoadStage() == LoadStage::Late, "fastrt");
    if (outcome.applied) {
        g_fastRtHitGroupInstalled = true;
        Log("[fastrt] installed shared L2-resident RT HitGroup cache (hitGroup=exe+0x%X, patchedSites=%d, vslots=%d, zero=%zu, ub6=%zu[128K], ub12=%zu[64K], wcStream=%s)",
            static_cast<unsigned>(hitGroupFn - game.base), patchedSites, hookedSlots, kZeroUbSlots, kRtUb6Slots, kRtUb12Slots,
            g_sbtHasAvx2 ? "AVX2" : "SSE2");
    } else {
        if (outcome.canClearOriginals) {
            g_origSetRtBindingsFast = nullptr;
            g_origSetRtHitGroup = nullptr;
            g_fastHitGroupRelay = nullptr;
        }
        Log("[fastrt] transaction failed at site %zu (allRestored=%d)", outcome.failedSite, outcome.allRestored ? 1 : 0);
    }
}

static void InstallRtPsoCachePatch(const GameModule& game)
{
    // Pattern-match r.RayTracing.PSOCacheSize registration (default 50 -> 0 to disable RTPSO eviction stutters).
    constexpr wchar_t kName[] = L"r.RayTracing.PSOCacheSize";
    constexpr size_t kBytes = sizeof(kName);
    const uint8_t* name = nullptr;
    for (const uint8_t* p = game.rdata.begin; p + kBytes <= game.rdata.end; p += 2) {
        if (memcmp(p, kName, kBytes) == 0) { name = p; break; }
    }
    if (!name) return;
    const Pattern leaRdx = ParsePattern("48 8D 15 ?? ?? ?? ??");
    const uint8_t movR8d50[6] = {0x41, 0xB8, 0x32, 0x00, 0x00, 0x00};
    const uint8_t movR8d0[6]  = {0x41, 0xB8, 0x00, 0x00, 0x00, 0x00};
    for (uint8_t* r : FindAll(game.text, leaRdx)) {
        if (RipTarget(r, 3, 7) != name) continue;
        if (r + 13 <= game.text.end && memcmp(r + 7, movR8d50, 6) == 0) {
            const rollback::PatchSite site = rollback::PatchSite::MakeCode(r + 7, movR8d0, 6);
            const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
                std::span<const rollback::PatchSite>(&site, 1), nullptr, {},
                CurrentLoadStage() == LoadStage::Late, "gpucvars");
            if (ro.applied) {
                Log("[gpucvars] r.RayTracing.PSOCacheSize startup default 50 -> 0 (RTPSO eviction disabled, exe+0x%X)",
                    static_cast<unsigned>((r + 7) - game.base));
            }
            return;
        }
    }
}

static void InstallPrimTransformDedup(const GameModule& game)
{
    for (auto& lk : g_primLocks) InitializeSRWLock(&lk);
    g_primLocksInit = true;
    // Unique 1-of-1 pattern for FScene::UpdatePrimitiveTransform (exe+0x22A4BD0 in 19115871)
    constexpr char kUpdPrimPat[] =
        "40 55 53 57 48 8D AC 24 10 F9 FF FF 48 81 EC F0 07 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 85 40 06 00 00";
    const auto hits = FindAll(game.text, ParsePattern(kUpdPrimPat));
    if (hits.size() != 1) {
        Log("[primdedup] pattern mismatch (%zu): unavailable", hits.size());
        return;
    }
    uint8_t* fn = const_cast<uint8_t*>(hits[0]);
    g_origUpdatePrimTransform = reinterpret_cast<UpdatePrimTransformFn>(fn);
    std::vector<rollback::PatchSite> slots;
    for (auto** slot = reinterpret_cast<void**>(game.rdata.begin); slot + 1 <= reinterpret_cast<void**>(game.rdata.end); ++slot) {
        if (*slot == fn) {
            slots.push_back(rollback::PatchSite::MakePointer(slot, reinterpret_cast<void*>(&HookUpdatePrimitiveTransform)));
        }
    }
    if (!slots.empty()) {
        const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
            slots, nullptr, {}, CurrentLoadStage() == LoadStage::Late, "primdedup");
        if (outcome.applied) {
            g_primDedupHooked = true;
            Log("[primdedup] installed (%zu vtable slot(s), fn=exe+0x%X)", slots.size(), static_cast<unsigned>(fn - game.base));
        } else if (outcome.canClearOriginals) {
            g_origUpdatePrimTransform = nullptr;
        }
    }
}

// ---- Universal zero-visual-loss GPU/RDG/VSM/Nanite CVars (respects Engine.ini / console overrides) ----
constexpr uint32_t kCvarSetByMask = 0xFF000000u;
constexpr uint32_t kCvarSetByProjectSetting = 0x03000000u; // respects user/mod Engine.ini [SystemSettings] (pri=4) and Console (pri=10)
constexpr size_t kCvarGetFlags = 0x18, kCvarSet = 0x80, kCvarGetInt = 0x90, kCvarFindVar = 0xB8;
using CvarGetFlagsFn = uint32_t (*)(void*);
using CvarSetFn = void (*)(void*, const wchar_t*, uint32_t);
using CvarGetIntFn = int32_t (*)(void*);
using CvarFindFn = void* (*)(void*, const wchar_t*, bool);

static int ApplyOneCvarSeh(void* mgr, const wchar_t* name, int32_t want, int32_t* outOld, uint32_t* outPri)
{
    __try {
        auto** mvt = *static_cast<void***>(mgr);
        void* cv = reinterpret_cast<CvarFindFn>(mvt[kCvarFindVar / 8])(mgr, name, false);
        if (!cv) return -1;
        auto** cvt = *static_cast<void***>(cv);
        const uint32_t flags = reinterpret_cast<CvarGetFlagsFn>(cvt[kCvarGetFlags / 8])(cv);
        const int32_t cur = reinterpret_cast<CvarGetIntFn>(cvt[kCvarGetInt / 8])(cv);
        if (outOld) *outOld = cur;
        if (outPri) *outPri = (flags & kCvarSetByMask) >> 24;
        if ((flags & kCvarSetByMask) > kCvarSetByProjectSetting) return 2; // Engine.ini / DeviceProfile / Console wins
        if (cur == want) return 0;
        wchar_t buf[16];
        swprintf(buf, 16, L"%d", want);
        reinterpret_cast<CvarSetFn>(cvt[kCvarSet / 8])(cv, buf, kCvarSetByProjectSetting);
        return 1;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return -2;
    }
}

static void TryApplyGpuDefaultCvarsOnGameThread()
{
    if (g_gpuCvarsApplied.load(std::memory_order_relaxed)) return;
    if (g_gpuDefaultCvars.load(std::memory_order_relaxed) == 0) return;
    void** const slot = SeparableSkinConsoleManager();
    void* const mgr = slot ? *slot : nullptr;
    if (!mgr) return;
    if (g_gpuCvarsApplied.exchange(true, std::memory_order_acq_rel)) return;

    struct CvarEntry { const wchar_t* name; int32_t val; };
    const CvarEntry universal[] = {
        {L"r.Nanite.MaterialVisibility", 1},
        {L"r.Shadow.Virtual.Nanite.MaterialVisibility", 1},
        {L"r.VT.PageUpdateFlushCount", 128},
    };
    int applied = 0, already = 0, skipped = 0;
    for (const auto& e : universal) {
        int32_t oldv = 0; uint32_t pri = 0;
        const int r = ApplyOneCvarSeh(mgr, e.name, e.val, &oldv, &pri);
        if (r == 1) { ++applied; Log("[gpucvars] %ls: %d -> %d (pri=%u)", e.name, oldv, e.val, pri); }
        else if (r == 0) { ++already; }
        else if (r == 2) { ++skipped; Log("[gpucvars] %ls: kept %d (user/profile pri=%u)", e.name, oldv, pri); }
    }
    // Hardware-adaptive CVars (zero visual impact; NVIDIA AsyncCompute=0, >=12-thread CPUs coalesce BasePass/PrePass/Translucency)
    const uint32_t* vendorPtr = FrameCapStartTestVendor();
    const uint32_t vendor = vendorPtr ? *vendorPtr : 0u;
    if (vendor == 0x10DEu) {
        int32_t oldv = 0; uint32_t pri = 0;
        const int r = ApplyOneCvarSeh(mgr, L"r.RDG.AsyncCompute", 0, &oldv, &pri);
        if (r == 1) { ++applied; Log("[gpucvars] r.RDG.AsyncCompute: %d -> 0 (NVIDIA vendor=0x%04X, pri=%u)", oldv, vendor, pri); }
        else if (r == 2) { ++skipped; Log("[gpucvars] r.RDG.AsyncCompute: kept %d (pri=%u)", oldv, pri); }
    }
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    if (si.dwNumberOfProcessors >= 12) {
        const CvarEntry highCore[] = {
            {L"r.ParallelBasePass", 0},
            {L"r.ParallelPrePass", 0},
            {L"r.ParallelTranslucency", 0},
        };
        for (const auto& e : highCore) {
            int32_t oldv = 0; uint32_t pri = 0;
            const int r = ApplyOneCvarSeh(mgr, e.name, e.val, &oldv, &pri);
            if (r == 1) { ++applied; Log("[gpucvars] %ls: %d -> %d (threads=%lu, pri=%u)", e.name, oldv, e.val, si.dwNumberOfProcessors, pri); }
            else if (r == 2) { ++skipped; Log("[gpucvars] %ls: kept %d (pri=%u)", e.name, oldv, pri); }
        }
    }
    Log("[gpucvars] done: applied=%d already=%d kept=%d (vendor=0x%04X threads=%lu)", applied, already, skipped, vendor, si.dwNumberOfProcessors);
}

static U64 Fnv1a(const uint8_t* p, size_t n)
{
    U64 h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static bool CheckCallTarget(const uint8_t* base, U32 site, U32 expectedTarget)
{
    const uint8_t* p = base + site;
    if (p[0] != 0xE8) return false;
    int32_t rel = 0;
    memcpy(&rel, p + 1, 4);
    return static_cast<U32>(site + 5 + rel) == expectedTarget;
}

static bool MakeRel32Site(uint8_t* at, const uint8_t* target, rollback::PatchSite* out)
{
    const intptr_t d = reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(at) - 5;
    if (d < INT32_MIN || d > INT32_MAX) return false;
    const int32_t rel = static_cast<int32_t>(d);
    uint8_t patch[5];
    patch[0] = at[0];
    memcpy(patch + 1, &rel, 4);
    *out = rollback::PatchSite::MakeCode(at, patch, 5);
    return out->snapshotOk;
}

static void WriteAbsJump(uint8_t* slot, const void* fn)
{
    slot[0] = 0xFF; slot[1] = 0x25;
    slot[2] = 0; slot[3] = 0; slot[4] = 0; slot[5] = 0;
    memcpy(slot + 6, &fn, 8);
}

static bool CheckLayout(const GameModule& game)
{
    if (!game.base || game.timeDateStamp != 0xF19077A4u || game.sizeOfImage != 0x09E1E000u) return false;
    if (Fnv1a(game.base + kTickPoolFn, 0x70) != 0xBC86E202E44BE3D0ull) return false;
    if (Fnv1a(game.base + kTickPoolCmp, 18)  != 0x6D28F9E54AFCAC75ull) return false;
    if (Fnv1a(game.base + kRenderPagesFn, 32) != 0x1B4113B669B340DBull) return false;
    if (Fnv1a(game.base + kFinalizeFn, 0x838) != 0x801D41F4EE35678Cull) return false;
    if (!CheckCallTarget(game.base, kRenderPagesC1, kRenderPagesFn)) return false;
    if (!CheckCallTarget(game.base, kRenderPagesC2, kRenderPagesFn)) return false;
    if (!CheckCallTarget(game.base, kCreateVubCall, kCreateVubTarget)) return false;
    if (!CheckCallTarget(game.base, kAddPassCall,     kAddPassTarget)) return false;
    if (!CheckCallTarget(game.base, kBuildRcCall,     kBuildRcTarget)) return false;
    return true;
}

} // namespace rvtfast

bool InstallRvtAndRtFast(bool beforeGameCode)
{
    using namespace rvtfast;
    if (!beforeGameCode || g_installed) return g_installed;
    const GameModule& game = Game();
    // Pattern-matched PrimTransformDedup + GpuDefaultCvars + RtPsoCacheSize + RtSbtCacheFix + SbtDirectUpload + FastRtHitGroup
    InstallPrimTransformDedup(game);
    InstallRtPsoCachePatch(game);
    InstallRtSbtCacheFix(game);
    InstallSbtDirectUpload(game);
    InstallRtBindingsBatchPatch(game);
    InstallFastRtHitGroup(game);
    if (!CheckLayout(game)) {
        Log("[rvtfast] RVT layout check failed; RVT hooks skipped");
        return g_primDedupHooked;
    }

    uint8_t* relay = AllocNearGame(256);
    if (!relay) {
        Log("[rvtfast] AllocNearGame failed");
        return false;
    }

    WriteAbsJump(relay +  0, reinterpret_cast<const void*>(&HookRenderPages));
    WriteAbsJump(relay + 16, reinterpret_cast<const void*>(&HookAddSimpleMeshPass));
    WriteAbsJump(relay + 32, reinterpret_cast<const void*>(&HookBuildRC));
    WriteAbsJump(relay + 48, reinterpret_cast<const void*>(&HookCreateViewUB));

    // Offset 96: TickPoolElements relay (28 bytes)
    uint8_t* tp = relay + 96;
    const uint8_t tpHead[12] = {
        0x8B, 0x46, 0x30,
        0x2B, 0x81, 0x8C, 0x00, 0x00, 0x00,
        0x52,
        0x48, 0xBA
    };
    memcpy(tp, tpHead, 12);
    const void* holdAddr = &g_holdFrames;
    memcpy(tp + 12, &holdAddr, 8);
    tp[20] = 0x3B; tp[21] = 0x02; // cmp eax, dword ptr [rdx]
    tp[22] = 0x5A;                // pop rdx
    tp[23] = 0xE9;                // jmp kTickPoolResume
    const intptr_t dRes = reinterpret_cast<intptr_t>(game.base + kTickPoolResume) - reinterpret_cast<intptr_t>(tp + 23) - 5;
    if (dRes < INT32_MIN || dRes > INT32_MAX) {
        FreeOwnCode(relay);
        return false;
    }
    int32_t relRes = static_cast<int32_t>(dRes);
    memcpy(tp + 24, &relRes, 4);

    if (!rollback::SealExecMemoryOrFree(relay, 256, "rvtfast")) return false;

    g_origRenderPages = reinterpret_cast<RenderPagesFn>(game.base + kRenderPagesFn);
    g_origCreateVub   = reinterpret_cast<CreateVubFn>(game.base + kCreateVubTarget);
    g_origAddPass     = reinterpret_cast<AddPassFn>(game.base + kAddPassTarget);
    g_origBuildRc     = reinterpret_cast<BuildRcFn>(game.base + kBuildRcTarget);
    g_icmCtor         = reinterpret_cast<IcmCtorFn>(game.base + kIcmCtor);
    g_icmBeginDef     = reinterpret_cast<IcmBeginDefFn>(game.base + kIcmBeginDef);

    // Chain FRuntimeVirtualTextureFinalizer::Finalize vtable slot
    uint8_t* finSlot = game.base + kFinalizeVslot;
    FinalizeFn curFin = nullptr;
    memcpy(&curFin, finSlot, sizeof(curFin));
    if (!curFin) {
        FreeOwnCode(relay);
        return false;
    }
    g_origFinalize = curFin;
    const FinalizeFn newFin = &HookFinalize;

    const intptr_t dTp = reinterpret_cast<intptr_t>(tp) - reinterpret_cast<intptr_t>(game.base + kTickPoolCmp) - 5;
    if (dTp < INT32_MIN || dTp > INT32_MAX) {
        FreeOwnCode(relay);
        return false;
    }
    uint8_t tpPatch[12];
    tpPatch[0] = 0xE9;
    int32_t relTp = static_cast<int32_t>(dTp);
    memcpy(tpPatch + 1, &relTp, 4);
    memset(tpPatch + 5, 0x90, 7);

    rollback::PatchSite rvtSites[7]{};
    rvtSites[0] = rollback::PatchSite::MakeCode(game.base + kTickPoolCmp, tpPatch, 12);
    rvtSites[1] = rollback::PatchSite::MakeCodeAtomic(finSlot, &newFin, sizeof(newFin));
    if (!MakeRel32Site(game.base + kRenderPagesC1, relay + 0, &rvtSites[2]) ||
        !MakeRel32Site(game.base + kRenderPagesC2, relay + 0, &rvtSites[3]) ||
        !MakeRel32Site(game.base + kCreateVubCall, relay + 48, &rvtSites[4]) ||
        !MakeRel32Site(game.base + kAddPassCall, relay + 16, &rvtSites[5]) ||
        !MakeRel32Site(game.base + kBuildRcCall, relay + 32, &rvtSites[6])) {
        FreeOwnCode(relay);
        Log("[rvtfast] one or more rel32 targets out of range");
        return false;
    }

    const rollback::RollbackOutcome rvtOutcome = rollback::ApplyPatchTransaction(
        rvtSites, relay, {}, /*liveExposed=*/!beforeGameCode, "rvtfast");
    if (!rvtOutcome.applied) {
        if (rvtOutcome.canClearOriginals) {
            g_origRenderPages = nullptr;
            g_origCreateVub = nullptr;
            g_origAddPass = nullptr;
            g_origBuildRc = nullptr;
            g_origFinalize = nullptr;
        }
        Log("[rvtfast] patch failed at site %zu (allRestored=%d)", rvtOutcome.failedSite, rvtOutcome.allRestored ? 1 : 0);
        return false;
    }
    g_installed = true;
    Log("[rvtfast] installed (TickPool + PerFinalizeDeferredCull + CachedNativeLandTrim + PrimTransformDedup + RtPsoCache0 + RtSbtCacheFix + SbtDirectUpload + FastRtHitGroup + TwoWaveSubmitBatch + GpuDefaultCvars, chainedFin=%p)", reinterpret_cast<void*>(curFin));
    return true;
}

void RvtAndRtFastGameThreadTick()
{
    using namespace rvtfast;
    if (!g_gpuCvarsApplied.load(std::memory_order_relaxed)) {
        TryApplyGpuDefaultCvarsOnGameThread();
    }
}

void SetRvtAndRtFastConfig(int holdFrames, int deferredCull, int landTrimMode, int gpuDefaultCvars, int primTransformDedup)
{
    using namespace rvtfast;
    if (!g_installed && !g_primDedupHooked) return;
    const uint32_t wantHold = holdFrames >= 30 ? static_cast<uint32_t>(holdFrames) : 30u;
    const uint32_t prevHold = g_holdFrames;
    g_holdFrames = wantHold;
    const int prevDef  = g_deferredCull.exchange(deferredCull ? 1 : 0, std::memory_order_relaxed);
    const int prevTrim = g_landTrimMode.exchange(landTrimMode, std::memory_order_relaxed);
    const int wantCv   = gpuDefaultCvars ? 1 : 0;
    const int prevCv   = g_gpuDefaultCvars.exchange(wantCv, std::memory_order_relaxed);
    const int wantPd   = primTransformDedup < 0 ? 0 : (primTransformDedup > 2 ? 2 : primTransformDedup);
    const int prevPd   = g_primDedupMode.exchange(wantPd, std::memory_order_relaxed);
    if (prevHold != wantHold || prevDef != (deferredCull ? 1 : 0) || prevTrim != landTrimMode || prevCv != wantCv || prevPd != wantPd) {
        const U64 ib = g_landIdxBefore.load(), ia = g_landIdxAfter.load();
        const double pct = ib ? (100.0 * (1.0 - double(ia) / double(ib))) : 0.0;
        Log("[rvtfast] cfg hold=%u def=%d trim=%d cvars=%d prim=%d(calls=%llu sameX=%llu sameAll=%llu skip=%llu noPx=%llu recr=%llu) | fin=%llu batch=%llu icmNew=%llu icmReuse=%llu tDef=%llu tImm=%llu | land=%llu match=%llu trim=%llu disj=%llu drop=%llu miss=%llu idxCut=%.1f%%",
            wantHold, deferredCull ? 1 : 0, landTrimMode, wantCv,
            wantPd, g_primCalls.load(), g_primSameXform.load(), g_primSameAll.load(), g_primSkipped.load(), g_primNoProxy.load(), g_primRecreate.load(),
            g_finalizeCalls.load(), g_batchesTotal.load(), g_batchesDeferred.load(), g_batchesReused.load(),
            g_tilesDeferred.load(), g_tilesImmediate.load(),
            g_landDrawsSeen.load(), g_landMatched.load(), g_landTrimmed.load(),
            g_landDisjoint.load(), g_landDropped.load(), g_landMiss.load(), pct);
    }
}

void LogRvtAndRtFastStats()
{
    using namespace rvtfast;
    if (!g_installed && !g_primDedupHooked) return;
    const U64 ib = g_landIdxBefore.load(), ia = g_landIdxAfter.load();
    const double pct = ib ? (100.0 * (1.0 - double(ia) / double(ib))) : 0.0;
    Log("[rvtfast] stats hold=%u def=%d trim=%d prim=%d(calls=%llu sameX=%llu sameAll=%llu skip=%llu noPx=%llu recr=%llu) | fin=%llu batch=%llu icmNew=%llu icmReuse=%llu tDef=%llu tImm=%llu | land=%llu match=%llu trim=%llu disj=%llu drop=%llu miss=%llu idxCut=%.1f%%",
        g_holdFrames, g_deferredCull.load(), g_landTrimMode.load(),
        g_primDedupMode.load(), g_primCalls.load(), g_primSameXform.load(), g_primSameAll.load(), g_primSkipped.load(), g_primNoProxy.load(), g_primRecreate.load(),
        g_finalizeCalls.load(), g_batchesTotal.load(), g_batchesDeferred.load(), g_batchesReused.load(),
        g_tilesDeferred.load(), g_tilesImmediate.load(),
        g_landDrawsSeen.load(), g_landMatched.load(), g_landTrimmed.load(),
        g_landDisjoint.load(), g_landDropped.load(), g_landMiss.load(), pct);
    if (g_sbtDirectUploadInstalled) {
        const U64 calls = g_sbtUpCalls.load(std::memory_order_relaxed);
        const U64 bytes = g_sbtUpBytes.load(std::memory_order_relaxed);
        const U64 maxB = g_sbtUpMaxBytes.load(std::memory_order_relaxed);
        Log("[sbtup] direct-ctx uploads=%llu total=%.1fMB avg=%.1fKB max=%.1fKB",
            calls, double(bytes) / (1024.0 * 1024.0),
            calls ? (double(bytes) / (1024.0 * double(calls))) : 0.0,
            double(maxB) / 1024.0);
    }
    if (g_fastRtHitGroupInstalled) {
        LARGE_INTEGER hz{};
        QueryPerformanceFrequency(&hz);
        const double ms = hz.QuadPart ? (1000.0 / static_cast<double>(hz.QuadPart)) : 0.0;
        const U64 calls = g_frtBindCalls.load(std::memory_order_relaxed);
        const U64 totB = g_frtBindTotal.load(std::memory_order_relaxed);
        const U64 h0 = g_frtHit0.load(std::memory_order_relaxed);
        const U64 hub = g_frtHitUb.load(std::memory_order_relaxed);
        const U64 miss = g_frtMiss.load(std::memory_order_relaxed);
        const U64 fb = g_frtFallback.load(std::memory_order_relaxed);
        const U64 hTot = h0 + hub + miss + fb;
        const double totMs = ms * static_cast<double>(g_frtBindTicks.load(std::memory_order_relaxed));
        const double maxMs = ms * static_cast<double>(g_frtBindMaxTicks.load(std::memory_order_relaxed));
        Log("[fastrt] calls=%llu bindings=%llu(avg=%.0f) time=%.1fms(avg=%.3fms max=%.3fms %.1fns/b) | hit0=%llu hitUb=%llu miss=%llu fb=%llu overlap=%llu sbtMiss=%llu (hitRate=%.1f%%)",
            calls, totB, calls ? double(totB) / double(calls) : 0.0,
            totMs, calls ? totMs / double(calls) : 0.0, maxMs,
            totB ? (totMs * 1e6 / double(totB)) : 0.0,
            h0, hub, miss, fb, g_frtOverlap.load(std::memory_order_relaxed), g_frtSbtMismatch.load(std::memory_order_relaxed),
            hTot ? (100.0 * double(h0 + hub) / double(hTot)) : 0.0);
    }
}

} // namespace opf
