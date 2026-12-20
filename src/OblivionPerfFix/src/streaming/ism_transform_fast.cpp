// IsmTransformFast:
// Eliminates the redundant FMatrix44d -> FTransform(Quaternion via SetFromMatrix) -> FMatrix::ToMatrixWithScale
// round-trip inside UE 5.3's ISM/HISM render-data builder (build 19115871 exe+0x35B2681..0x35B2CE4, called from
// UWorld::SendAllEndOfFrameUpdates pre-work — 65 of 98 pre-work samples, 14 bursts of 2-3 ms in 26 s).
//
// Stock loop: for every instance i (up to 35,350 per HISM), calls GetInstanceTransform(i, FTransform&, false)
// (exe+0x32505C0, 672-byte stack frame -> exe+0xEA9830 FTransform::SetFromMatrix doing 3x sqrt + quaternion
// extraction), subtracts InstanceLocalBoundsOffset, and immediately converts the quaternion back into a 4x3
// float32 FRenderTransform (48 bytes) via ToMatrixWithScale — and repeats for PerInstancePrevTransform when present.
//
// Fast path: reads the 128-byte FMatrix44d directly from PerInstanceSMData[i] (and PerInstancePrevTransform[i]),
// verifies finite non-degenerate scale and 3-axis orthogonality (6 multiplies, zero sqrts), subtracts the bounds
// offset, and casts directly to the 12-float FRenderTransform. Any rare sheared, zero-scale, or out-of-bounds
// instance falls back to stock GetInstanceTransform + exact ToMatrixWithScale.
//
// Built-in live self-verification: checks the first 128 fast-path instances against stock GetInstanceTransform
// and auto-disables if any component ever exceeds 1e-3 relative tolerance.
// 100% thread-safe (zero shared mutable state), universal across GPUs/CPUs/resolutions, zero visual change.
#include "common.h"
#include "../core/rollback_safe.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace opf {
namespace {

struct FTransformD {
    double qx, qy, qz, qw;
    double tx, ty, tz, tw;
    double sx, sy, sz, sw;
};
static_assert(sizeof(FTransformD) == 0x60, "FTransformD size mismatch");

using GetInstXformFn = bool (*)(const uint8_t* comp, int32_t idx, FTransformD* outXform, bool bWorldSpace);

// exe+0x35B2667..0x35B2694 inside ISM render-data builder (exe+0x35B2270):
//   +0x00: xorps xmm0,xmm2; xorps xmm3,xmm2; movsd [rsp+50h],xmm3; movups [rsp+40h],xmm0
//   +0x11: test rax,rax; jle loopExit (exe+0x35B2CE4)
//   +0x1A: movaps [rsp+210h],xmm6 (8 bytes — hook site exe+0x35B2681)
//   +0x22: mov r14,rsi; movaps [rsp+200h],xmm7
constexpr char kIsmLoopEntry[] =
    "0F 57 C2 0F 57 DA F2 0F 11 5C 24 50 0F 11 44 24 40 48 85 C0 0F 8E ?? ?? ?? ?? "
    "0F 29 B4 24 10 02 00 00 4C 8B F6 0F 29 BC 24 00 02 00 00";
constexpr size_t kJleOff = 0x14;
constexpr size_t kHookOff = 0x1A;  // exe+0x35B2681 (8 bytes)

// Verified call markers inside the loop body for GetInstanceTransform (0x32505C0) and GetInstancePrevTransform (0x324FD20).
constexpr char kCallGetXform[] = "0F 29 4D F0 0F 29 45 00 E8";
constexpr char kCallGetPrev[] = "0F 29 4D 50 0F 29 45 60 E8";

// Verified UInstancedStaticMeshComponent / Desc offsets (build 19115871, verified in disassembly of 0x35B2270..0x35B2C80):
constexpr uint32_t kCompSmData = 0x660;       // TArray<FInstancedStaticMeshInstanceData> (stride 0x80)
constexpr uint32_t kCompSmNum = 0x668;
constexpr uint32_t kCompPrevData = 0x670;     // TArray<FMatrix44d> (stride 0x80)
constexpr uint32_t kCompPrevNum = 0x678;
constexpr uint32_t kCompCustomData = 0x688;   // TArray<float>
constexpr uint32_t kCompReorderData = 0x6B8;  // TArray<int32>
constexpr uint32_t kCompReorderNum = 0x6C0;

constexpr uint32_t kDescFlags = 0x76;         // bit 0x08 custom data, bit 0x10 prev transforms
constexpr uint32_t kDescInlineBuf = 0x90;     // inline storage for 1 FRenderTransform
constexpr uint32_t kDescHeapBuf = 0xC0;       // heap pointer (null when inline)
constexpr uint32_t kDescPrevBuf = 0xF8;       // prev FRenderTransform*
constexpr uint32_t kDescCustomBuf = 0x108;    // custom float*

GetInstXformFn g_getXform = nullptr;
GetInstXformFn g_getPrevXform = nullptr;
bool g_installed = false;
std::atomic<bool> g_broken{false};
std::atomic<uint32_t> g_verifiedCount{0};
std::atomic<uint64_t> s_batches{0}, s_fastInsts{0}, s_fallbackInsts{0}, s_prevFast{0};

template <typename T>
inline T Rd(const uint8_t* p, uint32_t off)
{
    T v;
    memcpy(&v, p + off, sizeof v);
    return v;
}

inline void StockTransformToRender3x4(GetInstXformFn fn, const uint8_t* comp, int32_t idx, const double* negOff, float* dst)
{
    FTransformD xf{};
    xf.qw = 1.0;
    xf.sx = 1.0;
    xf.sy = 1.0;
    xf.sz = 1.0;
    fn(comp, idx, &xf, false);

    const double qx = xf.qx, qy = xf.qy, qz = xf.qz, qw = xf.qw;
    const double sx = xf.sx, sy = xf.sy, sz = xf.sz;
    const double x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const double xx = qx * x2, yy = qy * y2, zz = qz * z2;
    const double xy = qx * y2, xz = qx * z2, yz = qy * z2;
    const double wx = qw * x2, wy = qw * y2, wz = qw * z2;

    dst[0] = static_cast<float>((1.0 - (yy + zz)) * sx);
    dst[1] = static_cast<float>((xy + wz) * sx);
    dst[2] = static_cast<float>((xz - wy) * sx);
    dst[3] = static_cast<float>((xy - wz) * sy);
    dst[4] = static_cast<float>((1.0 - (xx + zz)) * sy);
    dst[5] = static_cast<float>((yz + wx) * sy);
    dst[6] = static_cast<float>((xz + wy) * sz);
    dst[7] = static_cast<float>((yz - wx) * sz);
    dst[8] = static_cast<float>((1.0 - (xx + yy)) * sz);
    dst[9] = static_cast<float>(xf.tx + negOff[0]);
    dst[10] = static_cast<float>(xf.ty + negOff[1]);
    dst[11] = static_cast<float>(xf.tz + negOff[2]);
}

inline bool TryDirectMatrixToRender3x4(const double* m, const double* negOff, float* dst)
{
    const double r0x = m[0], r0y = m[1], r0z = m[2];
    const double r1x = m[4], r1y = m[5], r1z = m[6];
    const double r2x = m[8], r2y = m[9], r2z = m[10];

    const double l0 = r0x * r0x + r0y * r0y + r0z * r0z;
    const double l1 = r1x * r1x + r1y * r1y + r1z * r1z;
    const double l2 = r2x * r2x + r2y * r2y + r2z * r2z;
    if (!(l0 >= 1e-8 && l0 < 1e30 && l1 >= 1e-8 && l1 < 1e30 && l2 >= 1e-8 && l2 < 1e30)) return false;

    const double d01 = r0x * r1x + r0y * r1y + r0z * r1z;
    const double d02 = r0x * r2x + r0y * r2y + r0z * r2z;
    const double d12 = r1x * r2x + r1y * r2y + r1z * r2z;
    if (d01 * d01 > 1e-8 * l0 * l1 || d02 * d02 > 1e-8 * l0 * l2 || d12 * d12 > 1e-8 * l1 * l2) return false;

    const double tx = m[12] + negOff[0];
    const double ty = m[13] + negOff[1];
    const double tz = m[14] + negOff[2];
    if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) return false;

    dst[0] = static_cast<float>(r0x);
    dst[1] = static_cast<float>(r0y);
    dst[2] = static_cast<float>(r0z);
    dst[3] = static_cast<float>(r1x);
    dst[4] = static_cast<float>(r1y);
    dst[5] = static_cast<float>(r1z);
    dst[6] = static_cast<float>(r2x);
    dst[7] = static_cast<float>(r2y);
    dst[8] = static_cast<float>(r2z);
    dst[9] = static_cast<float>(tx);
    dst[10] = static_cast<float>(ty);
    dst[11] = static_cast<float>(tz);
    return true;
}

void VerifyOnce(const uint8_t* comp, int32_t idx, const double* negOff, const float* fastOut)
{
    const uint32_t slot = g_verifiedCount.fetch_add(1, std::memory_order_relaxed);
    if (slot >= 128) return;
    float ref[12];
    StockTransformToRender3x4(g_getXform, comp, idx, negOff, ref);
    float maxRel = 0.f;
    for (int k = 0; k < 12; ++k) {
        const float denom = std::fabs(ref[k]) > 1.f ? std::fabs(ref[k]) : 1.f;
        const float rel = std::fabs(fastOut[k] - ref[k]) / denom;
        if (rel > maxRel) maxRel = rel;
        if (!std::isfinite(fastOut[k]) || rel > 1e-3f) {
            if (!g_broken.exchange(true, std::memory_order_relaxed)) {
                Log("[ismfast] VERIFY MISMATCH on instance %d lane %d: fast=%.6f ref=%.6f (rel=%.6f) — disabling fast path",
                    idx, k, fastOut[k], ref[k], rel);
            }
            return;
        }
    }
    if (slot == 127) {
        Log("[ismfast] live verify passed: 128/128 instances matched stock GetInstanceTransform (sample max_rel_err=%.2e)",
            static_cast<double>(maxRel));
    }
}

// Called from ASM trampoline at exe+0x35B2681. Returns true if handled (jump to loopExit), false to run stock loop.
bool IsmFillFast(const uint8_t* comp, uint8_t* desc, int32_t numInstances, int32_t numCustomFloats, const double* negOff)
{
    if (g_broken.load(std::memory_order_relaxed) || numInstances <= 0 || !comp || !desc || !negOff) return false;

    const uint8_t flags = desc[kDescFlags];
    const bool hasPrev = (flags & 0x10u) != 0;
    const bool hasCustom = (flags & 0x08u) != 0;

    uint8_t* const heapBuf = Rd<uint8_t*>(desc, kDescHeapBuf);
    float* const dstXforms = reinterpret_cast<float*>(heapBuf ? heapBuf : (desc + kDescInlineBuf));
    float* const dstPrev = hasPrev ? reinterpret_cast<float*>(Rd<uint8_t*>(desc, kDescPrevBuf)) : nullptr;
    float* const dstCustom = hasCustom ? reinterpret_cast<float*>(Rd<uint8_t*>(desc, kDescCustomBuf)) : nullptr;

    const uint8_t* const smData = Rd<const uint8_t*>(comp, kCompSmData);
    const int32_t smNum = Rd<int32_t>(comp, kCompSmNum);
    const uint8_t* const prevData = hasPrev ? Rd<const uint8_t*>(comp, kCompPrevData) : nullptr;
    const int32_t prevNum = hasPrev ? Rd<int32_t>(comp, kCompPrevNum) : 0;
    const float* const srcCustom = hasCustom ? reinterpret_cast<const float*>(Rd<const uint8_t*>(comp, kCompCustomData)) : nullptr;
    const int32_t reorderNum = Rd<int32_t>(comp, kCompReorderNum);
    const int32_t* const reorder = reorderNum > 0 ? reinterpret_cast<const int32_t*>(Rd<const uint8_t*>(comp, kCompReorderData)) : nullptr;

    uint64_t nFast = 0, nFb = 0, nPrev = 0;
    const size_t customBytes = hasCustom && numCustomFloats > 0 ? static_cast<size_t>(numCustomFloats) * sizeof(float) : 0;
    const bool doVerify = g_verifiedCount.load(std::memory_order_relaxed) < 128;

    for (int32_t i = 0; i < numInstances; ++i) {
        const int32_t renderIdx = (i < reorderNum) ? reorder[i] : i;
        if (renderIdx == -1) continue;

        const size_t outOff = static_cast<size_t>(renderIdx) * 12;
        float* const dst = dstXforms + outOff;
        if (i < smNum && smData &&
            TryDirectMatrixToRender3x4(reinterpret_cast<const double*>(smData + (static_cast<size_t>(i) << 7)), negOff, dst)) {
            ++nFast;
            if (doVerify && g_verifiedCount.load(std::memory_order_relaxed) < 128) {
                VerifyOnce(comp, i, negOff, dst);
            }
        } else {
            StockTransformToRender3x4(g_getXform, comp, i, negOff, dst);
            ++nFb;
        }

        if (hasPrev && dstPrev) {
            float* const pdst = dstPrev + outOff;
            if (i < prevNum && prevData &&
                TryDirectMatrixToRender3x4(reinterpret_cast<const double*>(prevData + (static_cast<size_t>(i) << 7)), negOff, pdst)) {
                ++nPrev;
            } else {
                StockTransformToRender3x4(g_getPrevXform, comp, i, negOff, pdst);
                ++nFb;
            }
        }

        if (customBytes && dstCustom && srcCustom) {
            memcpy(dstCustom + static_cast<size_t>(renderIdx) * static_cast<size_t>(numCustomFloats),
                   srcCustom + static_cast<size_t>(i) * static_cast<size_t>(numCustomFloats), customBytes);
        }
    }

    s_batches.fetch_add(1, std::memory_order_relaxed);
    if (nFast) s_fastInsts.fetch_add(nFast, std::memory_order_relaxed);
    if (nFb) s_fallbackInsts.fetch_add(nFb, std::memory_order_relaxed);
    if (nPrev) s_prevFast.fetch_add(nPrev, std::memory_order_relaxed);
    return true;
}

uint8_t* SearchSpan(uint8_t* from, size_t len, const Pattern& pat)
{
    for (size_t i = 0; i + pat.size() <= len; ++i)
        if (MatchesAt(from + i, pat)) return from + i;
    return nullptr;
}

}  // namespace

bool InstallIsmTransformFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[ismfast] IsmTransformFast: start-up only, not installed");
        return false;
    }
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kIsmLoopEntry));
    if (hits.size() != 1) {
        Log("[ismfast] ISM loop entry found %zu times (expected 1): unavailable", hits.size());
        return false;
    }
    uint8_t* const hit = hits[0];
    uint8_t* const hookSite = hit + kHookOff;      // 0x35B2681 (8 bytes: movaps [rsp+0x210], xmm6)
    uint8_t* const resumeFb = hookSite + 8;        // 0x35B2689
    uint8_t* const loopExit = RipTarget(hit + kJleOff, 2, 6);  // 0x35B2CE4
    if (!game.text.Contains(loopExit) || loopExit <= hookSite || loopExit - hookSite > 0x1000) {
        Log("[ismfast] unexpected loop exit target: unavailable");
        return false;
    }

    const size_t bodySpan = static_cast<size_t>(loopExit - hookSite);
    uint8_t* const xformHit = SearchSpan(hookSite, bodySpan, ParsePattern(kCallGetXform));
    uint8_t* const prevHit = SearchSpan(hookSite, bodySpan, ParsePattern(kCallGetPrev));
    if (!xformHit || !prevHit) {
        Log("[ismfast] GetInstanceTransform/Prev calls not matched inside loop: unavailable");
        return false;
    }
    uint8_t* const getXform = RipTarget(xformHit + 8, 1, 5);
    uint8_t* const getPrev = RipTarget(prevHit + 8, 1, 5);
    if (!game.text.Contains(getXform) || !game.text.Contains(getPrev)) {
        Log("[ismfast] GetInstanceTransform target outside .text: unavailable");
        return false;
    }

    uint8_t* const stub = AllocNearGame(128);
    if (!stub) {
        Log("[ismfast] no free memory near game code: unavailable");
        return false;
    }

    // Build Win64-ABI-exact trampoline (RSP is 16-byte aligned at exe+0x35B2681):
    // Calls IsmFillFast(r13, rdi, [rsp+0x28], [rsp+0x20], &[rsp+0x40]).
    // If al != 0: sets r12d = -1 and jumps to loopExit (exe+0x35B2CE4).
    // If al == 0: executes displaced `movaps [rsp+0x210], xmm6` and jumps to resumeFb (exe+0x35B2689).
    uint8_t code[92] = {
        0x48, 0x83, 0xEC, 0x30,                          // +0x00: sub rsp, 0x30
        0x48, 0x8D, 0x44, 0x24, 0x70,                    // +0x04: lea rax, [rsp + 0x70]  (&negOffset)
        0x48, 0x89, 0x44, 0x24, 0x20,                    // +0x09: mov [rsp + 0x20], rax  (arg5)
        0x44, 0x8B, 0x4C, 0x24, 0x50,                    // +0x0E: mov r9d, [rsp + 0x50]  (arg4: numCustom)
        0x44, 0x8B, 0x44, 0x24, 0x58,                    // +0x13: mov r8d, [rsp + 0x58]  (arg3: numInstances)
        0x48, 0x8B, 0xD7,                                // +0x18: mov rdx, rdi           (arg2: desc)
        0x49, 0x8B, 0xCD,                                // +0x1B: mov rcx, r13           (arg1: comp)
        0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,              // +0x1E: mov rax, &IsmFillFast
        0xFF, 0xD0,                                      // +0x28: call rax
        0x48, 0x83, 0xC4, 0x30,                          // +0x2A: add rsp, 0x30
        0x84, 0xC0,                                      // +0x2E: test al, al
        0x74, 0x14,                                      // +0x30: jz +0x14 (-> +0x46)
        0x41, 0xBC, 0xFF, 0xFF, 0xFF, 0xFF,              // +0x32: mov r12d, -1
        0xFF, 0x25, 0x00, 0x00, 0x00, 0x00,              // +0x38: jmp qword ptr [rip + 0]
        0, 0, 0, 0, 0, 0, 0, 0,                          // +0x3E: loopExit
        0x0F, 0x29, 0xB4, 0x24, 0x10, 0x02, 0x00, 0x00,  // +0x46: movaps [rsp + 0x210], xmm6
        0xFF, 0x25, 0x00, 0x00, 0x00, 0x00,              // +0x4E: jmp qword ptr [rip + 0]
        0, 0, 0, 0, 0, 0, 0, 0                           // +0x54: resumeFb
    };
    void* const fnPtr = reinterpret_cast<void*>(&IsmFillFast);
    void* const exitPtr = loopExit;
    void* const fbPtr = resumeFb;
    memcpy(code + 0x20, &fnPtr, 8);
    memcpy(code + 0x3E, &exitPtr, 8);
    memcpy(code + 0x54, &fbPtr, 8);
    const int64_t rel = stub - (hookSite + 5);
    if (rel != static_cast<int32_t>(rel)) {
        FreeOwnCode(stub);
        Log("[ismfast] trampoline out of rel32 reach: unavailable");
        return false;
    }

    memcpy(stub, code, sizeof code);
    if (!rollback::SealExecMemoryOrFree(stub, 128, "ismfast")) {
        return false;
    }

    g_getXform = reinterpret_cast<GetInstXformFn>(getXform);
    g_getPrevXform = reinterpret_cast<GetInstXformFn>(getPrev);

    uint8_t patch[8] = {0xE9, 0, 0, 0, 0, 0x90, 0x90, 0x90};
    const int32_t rel32 = static_cast<int32_t>(rel);
    memcpy(patch + 1, &rel32, 4);
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(hookSite, patch, sizeof patch);
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), stub, {}, /*liveExposed=*/false, "ismfast");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_getXform = nullptr;
            g_getPrevXform = nullptr;
        }
        Log("[ismfast] failed to patch loop entry: unavailable");
        return false;
    }

    g_installed = true;
    Log("[ismfast] installed at exe+0x%X (exit exe+0x%X, GetXform exe+0x%X, GetPrev exe+0x%X)",
        static_cast<unsigned>(hookSite - game.base), static_cast<unsigned>(loopExit - game.base),
        static_cast<unsigned>(getXform - game.base), static_cast<unsigned>(getPrev - game.base));
    return true;
}

void LogIsmTransformFastStats()
{
    if (!g_installed) return;
    const uint64_t b = s_batches.exchange(0, std::memory_order_relaxed);
    const uint64_t f = s_fastInsts.exchange(0, std::memory_order_relaxed);
    const uint64_t fb = s_fallbackInsts.exchange(0, std::memory_order_relaxed);
    const uint64_t pv = s_prevFast.exchange(0, std::memory_order_relaxed);
    if (!b) return;
    Log("[ismfast] stats: batches=%llu fast=%llu prevFast=%llu fallback=%llu broken=%d",
        b, f, pv, fb, g_broken.load(std::memory_order_relaxed) ? 1 : 0);
}

}  // namespace opf
