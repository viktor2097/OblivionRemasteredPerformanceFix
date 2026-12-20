// ChaosPushKeep:
// Bounded capacity retention for pooled Chaos FPushPhysicsData arrays in
// FDirtyPropertiesManager::PrepareBuckets (exe+0x177FB50) and SetNumShapes (exe+0x1A365E0).
//
// Why (Live Probe E6, Tamriel 70 s):
//   0x177FB50 (max 6.29 ms, 18 calls >= 2 ms) + 0x1A365E0 (max 5.35 ms, 14 calls >= 2 ms)
//   produce up to 11.6 ms single-frame GameThread stalls under the exclusive Chaos solver SRW lock
//   (0x1A2EAFF..0x1A2ECAC). Across only ~8 pooled FPushPhysicsData buffers, 99.7% (18,655 of 18,710)
//   of all grows on +0x20/+0x50/+0x60 (0x177FB50) and +0x130/+0x140 (0x1A365E0) were pointless
//   shrink-then-regrow Binned2 large-block churn inside each buffer's own previous peak.
//
// How (exact equivalence, zero visual/physics compromise, zero new INI knobs):
//   Hooks 10 high-churn pooled TArray shrink sites across 0x177FB50 (+0x00, +0x10, +0x20, +0x30,
//   +0x40, +0x50, +0x60, +0x70) and 0x1A365E0 (+0x130, +0x140), the unconditional post-push
//   call site 0x1A2EB3B -> 0x1A365E0 inside PushPhysicsState (0x1A2EAB0), AND the sole call site
//   0x176327B -> 0x17639E0 (FPushPhysicsData::~FPushPhysicsData inside BackingBuffer teardown 0x17631F0):
//     - Pure ResizeShrink sites (+0x00/+0x10/+0x20/+0x30/+0x50/+0x70/+0x130): all 7 arrays are
//       trivially destructible (verified in FPushPhysicsData::~FPushPhysicsData 0x17639E0 calling
//       raw FMemory::Free only) and Num is stored before the shrink call. Wrapper skips ResizeShrink
//       only when policy approves retention.
//     - RemoveAt sites (+0x40 at 0x177FD10 -> 0x1782D80 [TSharedPtr], +0x140 at 0x1A3672A ->
//       0x16AB600 [4x nested TArray]): NEVER skips the call — only flips bAllowShrinking (r9b)
//       from 1 -> 0 when retention is approved so all element destructors and Num decrements run
//       unconditionally.
//     - SetNum site (+0x60 at 0x177FD5F -> 0x1786880): NEVER skips the call — on shrink only, flips
//       bAllowShrinking (r8b) from 1 -> 0 when retention is approved; growth & constructors run
//       completely untouched.
//     - Exact lifetime via sole dtor call site 0x176327B -> 0x17639E0 (0x17639E0 itself stays untouched):
//       NEVER expires tracked slots by wall-clock TTL. Retained slack charges stay booked against the
//       160 MiB cap until stock destruction (0x17639E0) frees the buffer's 10 arrays or a live shrink/
//       reconciliation confirms release. If the fixed 512-slot table fills, new keeps fail closed to
//       stock shrink rather than evicting a live buffer's charge. Stored keys are NEVER dereferenced.
//     - Unconditional post-push live reconciliation (0x1A2EB3B -> 0x1A365E0): runs after both 0x177FB50
//       and 0x1A365E0 have updated Num/destructors/constructors on pushData, inspecting all 10 live
//       headers directly (even if activeSlots == 0 or an array had no prior record) so equal-count
//       0->0 returns always reconcile MemoryRelief, 12 MiB/160 MiB caps, and 1,800-call idle decay.
//
// Bounds:
//   - Per-array capacity ceiling: 12 MiB (arr->max * stride <= 12 MiB).
//   - Aggregate retained slack cap across all active pooled buffers: 160 MiB (Tamriel 8-buf peak ~131 MiB).
//   - Prolonged inactivity decay: >= 1,800 consecutive calls with Num * 4 < Max triggers one stock shrink.
//   - MemoryRelief fallback: SetChaosPushKeepRelief(true) immediately forwards all shrinks and sweeps
//     to stock ResizeShrink / bAllowShrinking=1.
#include "common.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace opf {
namespace {

constexpr uint32_t kExpectedTimeDateStamp = 0xF19077A4u;
constexpr uint32_t kExpectedSizeOfImage = 0x09E1E000u;

constexpr size_t kArrayCount = 10;
constexpr size_t kPatchSiteCount = 12;  // 10 array sites + 0x1A2EB3B -> 0x1A365E0 + 0x176327B -> 0x17639E0

constexpr uint64_t kMaxPerArrayBytes = 12ull << 20;        // 12 MiB per individual array
constexpr uint64_t kMaxAggregateSlackBytes = 160ull << 20; // 160 MiB aggregate slack across pooled buffers
constexpr uint32_t kIdleShrinkCalls = 1800u;               // ~20-30 s calm/interior decay threshold
constexpr size_t kMaxTrackedArrays = 512;

struct TArrayHeader {
    void* data;
    int32_t num;
    int32_t max;
};
static_assert(sizeof(TArrayHeader) == 16 && offsetof(TArrayHeader, num) == 8 && offsetof(TArrayHeader, max) == 12,
              "UE5 TArray header layout");

using PureShrinkFn = void (*)(void* arr);
using RemoveAtFn = void (*)(void* arr, int32_t index, int32_t count, uint8_t allowShrinking);
using SetNumFn = void (*)(void* arr, int32_t newNum, uint8_t allowShrinking);
using SetNumShapesFn = void (*)(uint8_t* pushData, int32_t numShapes);
using PushDataDtorFn = void (*)(uint8_t* pushData);
using ClockMsFn = uint64_t (*)();

enum class ArrayKind : uint8_t {
    PureShrink,
    RemoveAt,
    SetNum,
};

struct ArraySpec {
    const char* name;
    uint32_t pushOffset;
    uint32_t elemStride;
    uint32_t callSiteRva;
    uint32_t callTargetRva;
    uint32_t pureShrinkRva;
    ArrayKind kind;
    uint8_t pre8[8];
    uint8_t call5[5];
    uint8_t post8[8];
};

// Exact shipping PE (0xF19077A4 / 0x9E1E000) call-site signatures verified directly via dumpbin + PE byte dump.
constexpr ArraySpec kArrays[kArrayCount] = {
    // 0: 0x177FB50 +0x00 (64B, align 16) — pure ResizeShrink 0x10812C0
    {"+0x00", 0x00u, 64u, 0x177FB94u, 0x10812C0u, 0x10812C0u, ArrayKind::PureShrink,
     {0x3B, 0xC2, 0x7D, 0x09, 0x44, 0x89, 0x41, 0x08},
     {0xE8, 0x27, 0x17, 0x90, 0xFF},
     {0x45, 0x8B, 0x46, 0x2C, 0x48, 0x8D, 0x4D, 0x10}},
    // 1: 0x177FB50 +0x10 (48B, align 8) — pure ResizeShrink 0x0E79BC0
    {"+0x10", 0x10u, 48u, 0x177FBD3u, 0x0E79BC0u, 0x0E79BC0u, ArrayKind::PureShrink,
     {0x3B, 0xC2, 0x7D, 0x09, 0x44, 0x89, 0x41, 0x08},
     {0xE8, 0xE8, 0x9F, 0x6F, 0xFF},
     {0x45, 0x8B, 0x46, 0x2C, 0x48, 0x8D, 0x4D, 0x20}},
    // 2: 0x177FB50 +0x20 (96B, align 8) — pure ResizeShrink 0x11D2680
    {"+0x20", 0x20u, 96u, 0x177FC12u, 0x11D2680u, 0x11D2680u, ArrayKind::PureShrink,
     {0x3B, 0xC2, 0x7D, 0x09, 0x44, 0x89, 0x41, 0x08},
     {0xE8, 0x69, 0x2A, 0xA5, 0xFF},
     {0x41, 0x8B, 0x46, 0x2C, 0x48, 0x89, 0x5C, 0x24}},
    // 3: 0x177FB50 +0x30 (48B, align 8) — pure ResizeShrink 0x0E79BC0
    {"+0x30", 0x30u, 48u, 0x177FC96u, 0x0E79BC0u, 0x0E79BC0u, ArrayKind::PureShrink,
     {0x0C, 0x48, 0x8D, 0x4D, 0x30, 0x89, 0x45, 0x38},
     {0xE8, 0x25, 0x9F, 0x6F, 0xFF},
     {0x41, 0x8B, 0x56, 0x2C, 0x48, 0x63, 0x7D, 0x48}},
    // 4: 0x177FB50 +0x40 (40B, align 8) — RemoveAt 0x1782D80 (TSharedPtr dtors + r9b shrink -> 0x0DA2AD0)
    {"+0x40", 0x40u, 40u, 0x177FD10u, 0x1782D80u, 0x0DA2AD0u, ArrayKind::RemoveAt,
     {0x4D, 0x40, 0x44, 0x8B, 0xC7, 0x41, 0xB1, 0x01},
     {0xE8, 0x6B, 0x30, 0x00, 0x00},
     {0x45, 0x8B, 0x46, 0x2C, 0x48, 0x8D, 0x4D, 0x50}},
    // 5: 0x177FB50 +0x50 (112B, align 16) — pure ResizeShrink 0x17848B0
    {"+0x50", 0x50u, 112u, 0x177FD4Fu, 0x17848B0u, 0x17848B0u, ArrayKind::PureShrink,
     {0x3B, 0xC2, 0x7D, 0x09, 0x44, 0x89, 0x41, 0x08},
     {0xE8, 0x5C, 0x4B, 0x00, 0x00},
     {0x41, 0x8B, 0x56, 0x2C, 0x48, 0x8D, 0x4D, 0x60}},
    // 6: 0x177FB50 +0x60 (80B, align 16) — SetNum 0x1786880 (grow+ctor OR r8b shrink -> 0x0FD9590)
    {"+0x60", 0x60u, 80u, 0x177FD5Fu, 0x1786880u, 0x0FD9590u, ArrayKind::SetNum,
     {0x2C, 0x48, 0x8D, 0x4D, 0x60, 0x41, 0xB0, 0x01},
     {0xE8, 0x1C, 0x6B, 0x00, 0x00},
     {0x41, 0x8B, 0x46, 0x20, 0x48, 0x63, 0x5D, 0x78}},
    // 7: 0x177FB50 +0x70 (768B, align 16) — pure ResizeShrink 0x1784770
    {"+0x70", 0x70u, 768u, 0x177FDC9u, 0x1784770u, 0x1784770u, ArrayKind::PureShrink,
     {0x0C, 0x48, 0x8D, 0x4D, 0x70, 0x89, 0x45, 0x78},
     {0xE8, 0xA2, 0x49, 0x00, 0x00},
     {0x41, 0x8B, 0x46, 0x20, 0x48, 0x8D, 0xB5, 0x80}},
    // 8: 0x1A365E0 +0x130 (48B, align 8) — pure ResizeShrink 0x0E79BC0
    {"+0x130", 0x130u, 48u, 0x1A36686u, 0x0E79BC0u, 0x0E79BC0u, ArrayKind::PureShrink,
     {0x7D, 0x0B, 0x48, 0x8B, 0xCD, 0x89, 0x7D, 0x08},
     {0xE8, 0x35, 0x35, 0x44, 0xFF},
     {0x49, 0x8D, 0xAE, 0x40, 0x01, 0x00, 0x00, 0x48}},
    // 9: 0x1A365E0 +0x140 (64B, align 8) — RemoveAt 0x16AB600 (4x nested TArray dtors + r9b shrink -> 0x1186B50)
    {"+0x140", 0x140u, 64u, 0x1A3672Au, 0x16AB600u, 0x1186B50u, ArrayKind::RemoveAt,
     {0x44, 0x8B, 0xC6, 0x8B, 0xD7, 0x48, 0x8B, 0xCD},
     {0xE8, 0xD1, 0x4E, 0xC7, 0xFF},
     {0xEB, 0xCB, 0x48, 0x8B, 0xCF, 0xE8, 0xE7, 0xC4}},
};

// Site 10: PushPhysicsState (0x1A2EAB0) unconditional call to SetNumShapes (0x1A365E0) right after 0x177FB50.
constexpr uint32_t kSetNumShapesCallRva = 0x1A2EB3Bu;
constexpr uint32_t kSetNumShapesTargetRva = 0x1A365E0u;
constexpr uint8_t kSetNumShapesPre8[8] = {0x95, 0x10, 0x01, 0x00, 0x00, 0x48, 0x8B, 0xCF};
constexpr uint8_t kSetNumShapesCall5[5] = {0xE8, 0xA0, 0x7A, 0x00, 0x00};
constexpr uint8_t kSetNumShapesPost8[8] = {0x48, 0x8B, 0x85, 0x08, 0x01, 0x00, 0x00, 0x4C};

// Site 11: BackingBuffer teardown (0x17631F0) SOLE direct call site in the shipping PE to
// FPushPhysicsData::~FPushPhysicsData (0x17639E0). Hooking this call site leaves 0x17639E0 itself untouched
// while giving exact buffer-lifetime cleanup for all 10 array keys on real destruction.
constexpr uint32_t kDtorCallRva = 0x176327Bu;
constexpr uint32_t kDtorRva = 0x17639E0u;
constexpr uint8_t kDtorCallPre8[8] = {0xE8, 0xC8, 0x08, 0x00, 0x00, 0x48, 0x8B, 0xCB};
constexpr uint8_t kDtorCall5[5] = {0xE8, 0x60, 0x07, 0x00, 0x00};
constexpr uint8_t kDtorCallPost8[8] = {0xBA, 0xD0, 0x02, 0x00, 0x00, 0x48, 0x8B, 0xCB};

// Read-only sanity verification of target prologues & untouched FPushPhysicsData::~FPushPhysicsData (0x17639E0).
struct PrologueCheck {
    const char* name;
    uint32_t rva;
    uint8_t bytes[16];
};
constexpr PrologueCheck kPrologues[] = {
    {"ResizeShrink(64,16)",  0x10812C0u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x8B, 0x51, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x41, 0x08}},
    {"ResizeShrink(48,8)",   0x0E79BC0u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x44, 0x8B, 0x41, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x49}},
    {"ResizeShrink(96,8)",   0x11D2680u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x44, 0x8B, 0x41, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x49}},
    {"ResizeShrink(40,8)",   0x0DA2AD0u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x44, 0x8B, 0x41, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x49}},
    {"RemoveAt(+0x40)",      0x1782D80u, {0x45, 0x85, 0xC0, 0x0F, 0x84, 0xEC, 0x00, 0x00, 0x00, 0x55, 0x41, 0x54, 0x41, 0x56, 0x41, 0x57}},
    {"ResizeShrink(112,16)", 0x17848B0u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x44, 0x8B, 0x41, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x49}},
    {"ResizeShrink(80,16)",  0x0FD9590u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x44, 0x8B, 0x41, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x49}},
    {"SetNum(+0x60)",        0x1786880u, {0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x63, 0x79, 0x08, 0x48, 0x8B}},
    {"ResizeShrink(768,16)", 0x1784770u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x44, 0x8B, 0x41, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x49}},
    {"RemoveAt(+0x140)",     0x16AB600u, {0x45, 0x85, 0xC0, 0x0F, 0x84, 0xD1, 0x00, 0x00, 0x00, 0x48, 0x89, 0x6C, 0x24, 0x20, 0x56, 0x41}},
    {"ResizeShrink(64,8)",   0x1186B50u, {0x40, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x8B, 0x51, 0x0C, 0x48, 0x8B, 0xD9, 0x4C, 0x63, 0x41, 0x08}},
    {"SetNumShapes",         0x1A365E0u, {0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x6C, 0x24, 0x18, 0x48, 0x89, 0x74, 0x24, 0x20, 0x57}},
    {"FPushPhysicsDataDtor", kDtorRva,   {0x40, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0xD9, 0x48, 0x81, 0xC1, 0x40, 0x01, 0x00, 0x00}},
};

// Exact UE 5.3 TArray::ResizeShrink shrink condition verified in all 8 ResizeShrink helpers:
//   (slack * stride >= 16384 || 3 * num < 2 * max) && (slack > 64 || num == 0)
bool StockWouldShrink(int32_t num, int32_t max, uint32_t stride)
{
    if (num < 0 || max <= num) return false;
    const int64_t slack = static_cast<int64_t>(max) - static_cast<int64_t>(num);
    const uint64_t slackBytes = static_cast<uint64_t>(slack) * static_cast<uint64_t>(stride);
    const bool enoughSlack = (slackBytes >= 16384ull) || (3ll * static_cast<int64_t>(num) < 2ll * static_cast<int64_t>(max));
    return enoughSlack && (slack > 64 || num == 0);
}

enum class ShrinkAction : uint8_t {
    NoOp,
    Keep,
    ShrinkRelief,
    ShrinkCap,
    ShrinkIdle,
};

struct TrackEntry {
    uintptr_t arrAddr = 0;  // opaque key ONLY — NEVER dereferenced
    uint64_t slackBytes = 0;
    uint32_t idleCalls = 0;
    uint32_t handledByShrink = 0;
};

struct RetentionState {
    SRWLOCK lock = SRWLOCK_INIT;
    TrackEntry slots[kMaxTrackedArrays] = {};
    uint32_t liveCount = 0;
    uint64_t totalSlackBytes = 0;
    std::atomic<uint32_t> activeSlots{0};
    std::atomic<bool> relief{false};
    std::atomic<uint64_t> kept{0};
    std::atomic<uint64_t> shrunkCap{0};
    std::atomic<uint64_t> shrunkIdle{0};
    std::atomic<uint64_t> shrunkRelief{0};
    std::atomic<uint64_t> dtorErased{0};
    std::atomic<uint64_t> estSavedBytes{0};

    void ResetLocked(ClockMsFn newClock)
    {
        (void)newClock;
        memset(slots, 0, sizeof(slots));
        liveCount = 0;
        totalSlackBytes = 0;
        activeSlots.store(0u, std::memory_order_release);
        relief.store(false, std::memory_order_release);
        kept.store(0, std::memory_order_relaxed);
        shrunkCap.store(0, std::memory_order_relaxed);
        shrunkIdle.store(0, std::memory_order_relaxed);
        shrunkRelief.store(0, std::memory_order_relaxed);
        dtorErased.store(0, std::memory_order_relaxed);
        estSavedBytes.store(0, std::memory_order_relaxed);
    }

    int FindSlotLocked(uintptr_t arrAddr) const
    {
        for (uint32_t i = 0; i < liveCount; ++i) {
            if (slots[i].arrAddr == arrAddr) return static_cast<int>(i);
        }
        return -1;
    }

    void ClearSlotLocked(int idx)
    {
        if (idx >= 0 && static_cast<uint32_t>(idx) < liveCount) {
            totalSlackBytes -= slots[idx].slackBytes;
            --liveCount;
            if (static_cast<uint32_t>(idx) < liveCount) {
                slots[idx] = slots[liveCount];
            }
            slots[liveCount] = TrackEntry{};
            activeSlots.store(liveCount, std::memory_order_release);
        }
    }

    int InsertSlotLocked(const TrackEntry& entry)
    {
        if (liveCount >= kMaxTrackedArrays) return -1;
        const int idx = static_cast<int>(liveCount);
        slots[idx] = entry;
        ++liveCount;
        totalSlackBytes += entry.slackBytes;
        activeSlots.store(liveCount, std::memory_order_release);
        return idx;
    }

    void UpdateSlackLocked(int idx, uint64_t newSlack)
    {
        totalSlackBytes = totalSlackBytes - slots[idx].slackBytes + newSlack;
        slots[idx].slackBytes = newSlack;
    }

    // Erases all tracked array keys belonging to a destroyed FPushPhysicsData (0x17639E0).
    // Uses pointer arithmetic only — NEVER dereferences pushData or any stored key.
    void ForgetPushData(const uint8_t* pushData)
    {
        if (!pushData) return;
        const uintptr_t base = reinterpret_cast<uintptr_t>(pushData);
        uintptr_t keys[kArrayCount];
        for (size_t k = 0; k < kArrayCount; ++k) {
            keys[k] = base + kArrays[k].pushOffset;
        }

        uint64_t removed = 0;
        AcquireSRWLockExclusive(&lock);
        uint32_t i = 0;
        while (i < liveCount) {
            const uintptr_t addr = slots[i].arrAddr;
            bool match = false;
            for (size_t k = 0; k < kArrayCount; ++k) {
                if (addr == keys[k]) {
                    match = true;
                    break;
                }
            }
            if (match) {
                ClearSlotLocked(static_cast<int>(i));
                ++removed;
            } else {
                ++i;
            }
        }
        ReleaseSRWLockExclusive(&lock);
        if (removed) dtorErased.fetch_add(removed, std::memory_order_relaxed);
    }

    // Exact-lifetime shrink decision: NEVER drops live charges by wall-clock TTL.
    // If the fixed tracking table is full, fails closed to stock shrink rather than evicting a live charge.
    // Must be called with `lock` held exclusively. Never calls engine/allocator code.
    ShrinkAction DecideOnShrinkLocked(uintptr_t arrAddr, int32_t newNum, int32_t curMax, uint32_t stride)
    {
        const bool isRelief = relief.load(std::memory_order_acquire);
        const int myIdx = FindSlotLocked(arrAddr);

        const bool wouldShrink = StockWouldShrink(newNum, curMax, stride);
        if (!wouldShrink) {
            ClearSlotLocked(myIdx);
            return ShrinkAction::NoOp;
        }

        // Gate 0: MemoryRelief active -> forward immediately to stock shrink.
        if (isRelief) {
            ClearSlotLocked(myIdx);
            shrunkRelief.fetch_add(1, std::memory_order_relaxed);
            return ShrinkAction::ShrinkRelief;
        }

        const uint64_t capBytes = static_cast<uint64_t>(curMax) * static_cast<uint64_t>(stride);
        const uint64_t slackBytes = static_cast<uint64_t>(curMax - newNum) * static_cast<uint64_t>(stride);
        const bool underutilized = (static_cast<int64_t>(newNum) * 4ll < static_cast<int64_t>(curMax));

        // Gate 1: Per-array capacity cap (12 MiB).
        if (capBytes > kMaxPerArrayBytes) {
            ClearSlotLocked(myIdx);
            shrunkCap.fetch_add(1, std::memory_order_relaxed);
            return ShrinkAction::ShrinkCap;
        }

        // Gate 2: Fixed table capacity & aggregate retained slack budget (160 MiB).
        const uint64_t oldSlotSlack = (myIdx >= 0) ? slots[myIdx].slackBytes : 0ull;
        const uint64_t newTotalSlack = totalSlackBytes - oldSlotSlack + slackBytes;
        if ((myIdx < 0 && liveCount >= kMaxTrackedArrays) || newTotalSlack > kMaxAggregateSlackBytes) {
            ClearSlotLocked(myIdx);
            shrunkCap.fetch_add(1, std::memory_order_relaxed);
            return ShrinkAction::ShrinkCap;
        }

        // Gate 3: Prolonged inactivity decay (>= 1,800 consecutive calls with Num * 4 < Max).
        const uint32_t prevIdle = (myIdx >= 0) ? slots[myIdx].idleCalls : 0u;
        const uint32_t nextIdle = underutilized ? (prevIdle + 1u) : 0u;
        if (nextIdle >= kIdleShrinkCalls) {
            ClearSlotLocked(myIdx);
            shrunkIdle.fetch_add(1, std::memory_order_relaxed);
            return ShrinkAction::ShrinkIdle;
        }

        // Approved to retain capacity.
        if (myIdx >= 0) {
            UpdateSlackLocked(myIdx, slackBytes);
            slots[myIdx].idleCalls = nextIdle;
            slots[myIdx].handledByShrink = 1u;
        } else {
            TrackEntry e{};
            e.arrAddr = arrAddr;
            e.slackBytes = slackBytes;
            e.idleCalls = nextIdle;
            e.handledByShrink = 1u;
            if (InsertSlotLocked(e) < 0) {
                shrunkCap.fetch_add(1, std::memory_order_relaxed);
                return ShrinkAction::ShrinkCap;
            }
        }
        kept.fetch_add(1, std::memory_order_relaxed);
        estSavedBytes.fetch_add(slackBytes, std::memory_order_relaxed);
        return ShrinkAction::Keep;
    }

    // Reconciles ONE live array header on pushData unconditionally (even if not currently tracked).
    // Preserves stock ResizeGrow geometric headroom (Num * 2 >= Max) for untracked arrays, while reconciling
    // every tracked array and every untracked half-empty / zero-count array against relief, caps, and idle decay.
    ShrinkAction DecideOnSweepLocked(uintptr_t arrAddr, const TArrayHeader* arr, uint32_t stride)
    {
        const int myIdx = FindSlotLocked(arrAddr);
        const bool validLive = (arr != nullptr && arr->data != nullptr && arr->max > 0 && arr->num >= 0 && arr->num <= arr->max);
        const bool wouldShrink = validLive && StockWouldShrink(arr->num, arr->max, stride);

        // Array grew back or has no shrinkable slack -> clear any tracked charge.
        if (!wouldShrink) {
            ClearSlotLocked(myIdx);
            return ShrinkAction::NoOp;
        }

        const bool isRelief = relief.load(std::memory_order_acquire);
        const uint64_t capBytes = static_cast<uint64_t>(arr->max) * static_cast<uint64_t>(stride);
        const uint64_t slackBytes = static_cast<uint64_t>(arr->max - arr->num) * static_cast<uint64_t>(stride);
        const bool underutilized = (static_cast<int64_t>(arr->num) * 4ll < static_cast<int64_t>(arr->max));

        if (myIdx < 0) {
            // Untracked live array: stock TArray::ResizeGrow never produces Num * 2 < Max with slack > 64,
            // whereas any retained/evicted slack at Num == 0 or < 50% fill ALWAYS satisfies Num * 2 < Max.
            if (static_cast<int64_t>(arr->num) * 2ll >= static_cast<int64_t>(arr->max)) {
                return ShrinkAction::NoOp;
            }
            if (isRelief) {
                shrunkRelief.fetch_add(1, std::memory_order_relaxed);
                return ShrinkAction::ShrinkRelief;
            }
            if (capBytes > kMaxPerArrayBytes) {
                shrunkCap.fetch_add(1, std::memory_order_relaxed);
                return ShrinkAction::ShrinkCap;
            }
            if (liveCount >= kMaxTrackedArrays || (totalSlackBytes + slackBytes) > kMaxAggregateSlackBytes) {
                shrunkCap.fetch_add(1, std::memory_order_relaxed);
                return ShrinkAction::ShrinkCap;
            }
            TrackEntry e{};
            e.arrAddr = arrAddr;
            e.slackBytes = slackBytes;
            e.idleCalls = underutilized ? 1u : 0u;
            e.handledByShrink = 0u;
            if (InsertSlotLocked(e) < 0) {
                shrunkCap.fetch_add(1, std::memory_order_relaxed);
                return ShrinkAction::ShrinkCap;
            }
            return ShrinkAction::Keep;
        }

        // Tracked live array: check MemoryRelief FIRST (even if handledByShrink was set earlier in this push).
        if (isRelief) {
            ClearSlotLocked(myIdx);
            shrunkRelief.fetch_add(1, std::memory_order_relaxed);
            return ShrinkAction::ShrinkRelief;
        }

        if (capBytes > kMaxPerArrayBytes) {
            ClearSlotLocked(myIdx);
            shrunkCap.fetch_add(1, std::memory_order_relaxed);
            return ShrinkAction::ShrinkCap;
        }

        const uint64_t oldSlotSlack = slots[myIdx].slackBytes;
        const uint64_t newTotalSlack = totalSlackBytes - oldSlotSlack + slackBytes;
        if (newTotalSlack > kMaxAggregateSlackBytes) {
            ClearSlotLocked(myIdx);
            shrunkCap.fetch_add(1, std::memory_order_relaxed);
            return ShrinkAction::ShrinkCap;
        }

        // Already accounted for by the shrink wrapper earlier in this same push: keep live slack synced without double-counting idle.
        if (slots[myIdx].handledByShrink != 0u) {
            slots[myIdx].handledByShrink = 0u;
            UpdateSlackLocked(myIdx, slackBytes);
            return ShrinkAction::NoOp;
        }

        if (underutilized) {
            ++slots[myIdx].idleCalls;
            if (slots[myIdx].idleCalls >= kIdleShrinkCalls) {
                ClearSlotLocked(myIdx);
                shrunkIdle.fetch_add(1, std::memory_order_relaxed);
                return ShrinkAction::ShrinkIdle;
            }
        } else {
            slots[myIdx].idleCalls = 0u;
        }

        UpdateSlackLocked(myIdx, slackBytes);
        return ShrinkAction::Keep;
    }

    ShrinkAction EvaluateShrink(const void* arr, int32_t newNum, int32_t curMax, uint32_t stride)
    {
        const uintptr_t key = reinterpret_cast<uintptr_t>(arr);
        AcquireSRWLockExclusive(&lock);
        const ShrinkAction action = DecideOnShrinkLocked(key, newNum, curMax, stride);
        ReleaseSRWLockExclusive(&lock);
        return action;
    }
};

RetentionState g_state;

// Active function pointers (populated at install, temporarily overridden only during offline selftest).
PureShrinkFn g_pureShrink[kArrayCount] = {};
RemoveAtFn g_removeAt40 = nullptr;
SetNumFn g_setNum60 = nullptr;
RemoveAtFn g_removeAt140 = nullptr;
SetNumShapesFn g_setNumShapes = nullptr;
PushDataDtorFn g_pushDataDtor = nullptr;

// Real pointers saved during test overrides so ChaosPushKeepTestReset(nullptr) restores cleanly.
bool g_testFakesActive = false;
PureShrinkFn g_savedPureShrink[kArrayCount] = {};
RemoveAtFn g_savedRemoveAt40 = nullptr;
SetNumFn g_savedSetNum60 = nullptr;
RemoveAtFn g_savedRemoveAt140 = nullptr;
SetNumShapesFn g_savedSetNumShapes = nullptr;
PushDataDtorFn g_savedPushDataDtor = nullptr;

uint8_t* g_stub = nullptr;
size_t g_stubSize = 0;
bool g_installed = false;
bool g_installIncompleteRollback = false;

// ---- Hook Wrappers ----

template <size_t Slot>
void KeepPureResizeShrink(void* arrPtr)
{
    auto* const arr = static_cast<TArrayHeader*>(arrPtr);
    const PureShrinkFn orig = g_pureShrink[Slot];
    if (!arr || !orig) return;
    if (g_state.EvaluateShrink(arr, arr->num, arr->max, kArrays[Slot].elemStride) == ShrinkAction::Keep) return;
    orig(arrPtr);
}

void KeepRemoveAt40(void* arrPtr, int32_t index, int32_t count, uint8_t allowShrinking)
{
    auto* const arr = static_cast<TArrayHeader*>(arrPtr);
    const RemoveAtFn orig = g_removeAt40;
    if (!orig) return;
    uint8_t effectiveAllow = allowShrinking;
    if (effectiveAllow != 0u && arr != nullptr && count > 0 && index >= 0 && index + count <= arr->num) {
        const int32_t newNum = arr->num - count;
        if (g_state.EvaluateShrink(arr, newNum, arr->max, kArrays[4].elemStride) == ShrinkAction::Keep) {
            effectiveAllow = 0u;
        }
    }
    // ALWAYS call stock RemoveAt so TSharedPtr destructors and Num updates execute unconditionally.
    orig(arrPtr, index, count, effectiveAllow);
}

void KeepSetNum60(void* arrPtr, int32_t newNum, uint8_t allowShrinking)
{
    auto* const arr = static_cast<TArrayHeader*>(arrPtr);
    const SetNumFn orig = g_setNum60;
    if (!orig) return;
    uint8_t effectiveAllow = allowShrinking;
    if (effectiveAllow != 0u && arr != nullptr && newNum >= 0 && newNum < arr->num) {
        if (g_state.EvaluateShrink(arr, newNum, arr->max, kArrays[6].elemStride) == ShrinkAction::Keep) {
            effectiveAllow = 0u;
        }
    }
    // ALWAYS call stock SetNum so Num updates, growth, and element constructors execute unconditionally.
    orig(arrPtr, newNum, effectiveAllow);
}

void KeepRemoveAt140(void* arrPtr, int32_t index, int32_t count, uint8_t allowShrinking)
{
    auto* const arr = static_cast<TArrayHeader*>(arrPtr);
    const RemoveAtFn orig = g_removeAt140;
    if (!orig) return;
    uint8_t effectiveAllow = allowShrinking;
    if (effectiveAllow != 0u && arr != nullptr && count > 0 && index >= 0 && index + count <= arr->num) {
        const int32_t newNum = arr->num - count;
        if (g_state.EvaluateShrink(arr, newNum, arr->max, kArrays[9].elemStride) == ShrinkAction::Keep) {
            effectiveAllow = 0u;
        }
    }
    // ALWAYS call stock RemoveAt so all 4 nested TArray frees and Num updates execute unconditionally.
    orig(arrPtr, index, count, effectiveAllow);
}

// Reconciles all 10 live array headers on pushData once per push (after both 0x177FB50 and 0x1A365E0 finished).
// Runs unconditionally whenever any live header on pushData has shrinkable slack OR any tracked slots exist.
// Never holds g_state.lock while calling stock ResizeShrink.
void PostPushSweep(uint8_t* pushData)
{
    if (!pushData) return;

    bool anyLiveShrinkable = false;
    for (size_t i = 0; i < kArrayCount; ++i) {
        const auto* const arr = reinterpret_cast<const TArrayHeader*>(pushData + kArrays[i].pushOffset);
        if (arr->data != nullptr && arr->max > 0 && arr->num >= 0 && arr->num <= arr->max &&
            StockWouldShrink(arr->num, arr->max, kArrays[i].elemStride)) {
            anyLiveShrinkable = true;
            break;
        }
    }
    if (!anyLiveShrinkable && g_state.activeSlots.load(std::memory_order_acquire) == 0u) return;

    uint8_t shrinkMask[kArrayCount] = {};
    bool anyShrink = false;

    AcquireSRWLockExclusive(&g_state.lock);
    for (size_t i = 0; i < kArrayCount; ++i) {
        const auto* const arr = reinterpret_cast<const TArrayHeader*>(pushData + kArrays[i].pushOffset);
        const ShrinkAction act = g_state.DecideOnSweepLocked(reinterpret_cast<uintptr_t>(arr), arr, kArrays[i].elemStride);
        if (act == ShrinkAction::ShrinkRelief || act == ShrinkAction::ShrinkCap || act == ShrinkAction::ShrinkIdle) {
            shrinkMask[i] = 1u;
            anyShrink = true;
        }
    }
    ReleaseSRWLockExclusive(&g_state.lock);

    if (!anyShrink) return;
    for (size_t i = 0; i < kArrayCount; ++i) {
        if (shrinkMask[i] && g_pureShrink[i]) {
            g_pureShrink[i](pushData + kArrays[i].pushOffset);
        }
    }
}

void WrapSetNumShapes(uint8_t* pushData, int32_t numShapes)
{
    if (g_setNumShapes) g_setNumShapes(pushData, numShapes);
    PostPushSweep(pushData);
}

// Wraps the sole call site (0x176327B) to FPushPhysicsData::~FPushPhysicsData (0x17639E0).
// Runs stock dtor FIRST so backing allocations are truly freed before releasing their aggregate cap charges,
// and erases all 10 keys BEFORE 0x1763288 deletes pushData (so addresses can never collide on reuse).
void WrapPushDataDtor(uint8_t* pushData)
{
    const PushDataDtorFn orig = g_pushDataDtor;
    if (orig) orig(pushData);
    g_state.ForgetPushData(pushData);
}

void* WrapperForSite(size_t siteIdx)
{
    switch (siteIdx) {
    case 0: return reinterpret_cast<void*>(&KeepPureResizeShrink<0>);
    case 1: return reinterpret_cast<void*>(&KeepPureResizeShrink<1>);
    case 2: return reinterpret_cast<void*>(&KeepPureResizeShrink<2>);
    case 3: return reinterpret_cast<void*>(&KeepPureResizeShrink<3>);
    case 4: return reinterpret_cast<void*>(&KeepRemoveAt40);
    case 5: return reinterpret_cast<void*>(&KeepPureResizeShrink<5>);
    case 6: return reinterpret_cast<void*>(&KeepSetNum60);
    case 7: return reinterpret_cast<void*>(&KeepPureResizeShrink<7>);
    case 8: return reinterpret_cast<void*>(&KeepPureResizeShrink<8>);
    case 9: return reinterpret_cast<void*>(&KeepRemoveAt140);
    case 10: return reinterpret_cast<void*>(&WrapSetNumShapes);
    case 11: return reinterpret_cast<void*>(&WrapPushDataDtor);
    default: return nullptr;
    }
}

const uint8_t* OrigCall5ForSite(size_t siteIdx)
{
    if (siteIdx < kArrayCount) return kArrays[siteIdx].call5;
    if (siteIdx == 10) return kSetNumShapesCall5;
    return kDtorCall5;
}

uint32_t SiteRvaForSite(size_t siteIdx)
{
    if (siteIdx < kArrayCount) return kArrays[siteIdx].callSiteRva;
    if (siteIdx == 10) return kSetNumShapesCallRva;
    return kDtorCallRva;
}

bool VerifyCallSite(const GameModule& game, uint32_t siteRva, uint32_t targetRva,
                    const uint8_t pre8[8], const uint8_t call5[5], const uint8_t post8[8])
{
    uint8_t* const site = game.base + siteRva;
    if (site < game.text.begin + 8 || site + 13 > game.text.end) return false;
    if (memcmp(site - 8, pre8, 8) != 0) return false;
    if (memcmp(site, call5, 5) != 0) return false;
    if (memcmp(site + 5, post8, 8) != 0) return false;
    if (site[0] != 0xE8u) return false;
    return RipTarget(site, 1, 5) == game.base + targetRva;
}

struct ChaosPatchOutcome {
    bool allPatched = false;
    bool rollbackComplete = false;
    bool tornInstruction = false;
    size_t failedSite = 0;
    size_t unrestoredSites = 0;
};

// Patches all 12 call sites atomically through rollback::ApplyPatchTransaction; clears original target pointers
// ONLY when ro.canClearOriginals is true (all sites proven restored and not live-exposed).
ChaosPatchOutcome PatchChaosSitesAndHandleRollback(uint8_t* const siteAddrs[kPatchSiteCount],
                                                   const uint8_t* const origBytes[kPatchSiteCount],
                                                   const uint8_t patchBytes[kPatchSiteCount][5],
                                                   const uint32_t siteRvas[kPatchSiteCount],
                                                   uint8_t* stub,
                                                   bool liveExposed,
                                                   const rollback::RollbackOps& ops = {})
{
    rollback::PatchSite sites[kPatchSiteCount]{};
    for (size_t i = 0; i < kPatchSiteCount; ++i) {
        sites[i] = rollback::PatchSite::MakeCodeWithOrig(siteAddrs[i], origBytes[i], patchBytes[i], 5);
    }
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        sites, stub, {}, liveExposed, "chaospush", ops);

    ChaosPatchOutcome out{};
    out.allPatched = ro.applied;
    out.rollbackComplete = ro.canClearOriginals;
    out.tornInstruction = ro.tornInstruction;
    out.failedSite = ro.failedSite;
    out.unrestoredSites = ro.unrestoredSites;

    if (!ro.applied) {
        if (ro.canClearOriginals) {
            memset(g_pureShrink, 0, sizeof(g_pureShrink));
            g_removeAt40 = nullptr;
            g_setNum60 = nullptr;
            g_removeAt140 = nullptr;
            g_setNumShapes = nullptr;
            g_pushDataDtor = nullptr;
            Log("[chaospush] patch failed at site %zu (exe+0x%X); rolled back and verified all %zu attempted sites",
                ro.failedSite, siteRvas[ro.failedSite], ro.attemptedSites);
        } else {
            // Keep relay page and all original targets permanently alive so any still-patched site executes safely.
            Log("[chaospush] patch failed at site %zu (exe+0x%X); rollback INCOMPLETE (%zu/%zu site(s) unrestored) — keeping relay page and original targets permanently alive",
                ro.failedSite, siteRvas[ro.failedSite], ro.unrestoredSites, ro.attemptedSites);
        }
    }
    return out;
}

}  // namespace

bool ChaosPushKeepDiscover(const GameModule& game, ChaosPushKeepInfo* out, const char** why)
{
    auto fail = [&](const char* reason) {
        if (why) *why = reason;
        return false;
    };
    if (!game.base || !game.text.begin || !game.text.end) return fail("module not mapped");
    if (game.timeDateStamp != kExpectedTimeDateStamp || game.sizeOfImage != kExpectedSizeOfImage)
        return fail("PE identity mismatch (expected 0xF19077A4 / 0x9E1E000)");

    for (size_t i = 0; i < kArrayCount; ++i) {
        const ArraySpec& a = kArrays[i];
        if (!VerifyCallSite(game, a.callSiteRva, a.callTargetRva, a.pre8, a.call5, a.post8))
            return fail(a.name);
    }
    if (!VerifyCallSite(game, kSetNumShapesCallRva, kSetNumShapesTargetRva,
                        kSetNumShapesPre8, kSetNumShapesCall5, kSetNumShapesPost8))
        return fail("SetNumShapes call site 0x1A2EB3B");
    if (!VerifyCallSite(game, kDtorCallRva, kDtorRva, kDtorCallPre8, kDtorCall5, kDtorCallPost8))
        return fail("FPushPhysicsData dtor call site 0x176327B");

    for (const PrologueCheck& p : kPrologues) {
        const uint8_t* const fn = game.base + p.rva;
        if (fn < game.text.begin || fn + sizeof(p.bytes) > game.text.end) return fail(p.name);
        if (memcmp(fn, p.bytes, sizeof(p.bytes)) != 0) return fail(p.name);
    }

    if (out) {
        *out = ChaosPushKeepInfo{};
        for (size_t i = 0; i < kArrayCount; ++i) {
            out->siteRvas[i] = kArrays[i].callSiteRva;
            out->targetRvas[i] = kArrays[i].callTargetRva;
            out->pureShrinkRvas[i] = kArrays[i].pureShrinkRva;
        }
        out->siteRvas[10] = kSetNumShapesCallRva;
        out->targetRvas[10] = kSetNumShapesTargetRva;
        out->dtorRva = kDtorRva;
    }
    if (why) *why = "ok";
    return true;
}

bool InstallChaosPushKeep(bool beforeGameCode)
{
    if (g_installed) return true;
    if (g_installIncompleteRollback) return false;
    if (!beforeGameCode) {
        Log("[chaospush] only at start-up: ChaosPushKeep not installed");
        return false;
    }
    const GameModule& game = Game();
    ChaosPushKeepInfo info{};
    const char* why = "";
    if (!ChaosPushKeepDiscover(game, &info, &why)) {
        Log("[chaospush] signature verification failed (%s): ChaosPushKeep not installed", why);
        return false;
    }

    constexpr size_t kSlotBytes = 16;
    constexpr size_t kTotalStubBytes = kPatchSiteCount * kSlotBytes;
    uint8_t* const stub = AllocNearGame(kTotalStubBytes);
    if (!stub) {
        Log("[chaospush] AllocNearGame(%zu) failed: ChaosPushKeep not installed", kTotalStubBytes);
        return false;
    }

    // Build all 12 16-byte RX trampolines (`ff 25 00 00 00 00 <addr64> cc cc`) and verify rel32 reach before any write.
    uint8_t stubBuf[kTotalStubBytes];
    memset(stubBuf, 0xCC, sizeof(stubBuf));
    uint32_t siteRvas[kPatchSiteCount] = {};
    uint8_t* siteAddrs[kPatchSiteCount] = {};
    const uint8_t* origBytes[kPatchSiteCount] = {};
    uint8_t patchBytes[kPatchSiteCount][5] = {};
    for (size_t i = 0; i < kPatchSiteCount; ++i) {
        uint8_t* const tramp = stub + i * kSlotBytes;
        const uintptr_t fnAddr = reinterpret_cast<uintptr_t>(WrapperForSite(i));
        stubBuf[i * kSlotBytes + 0] = 0xFFu;
        stubBuf[i * kSlotBytes + 1] = 0x25u;
        memset(stubBuf + i * kSlotBytes + 2, 0, 4);
        memcpy(stubBuf + i * kSlotBytes + 6, &fnAddr, 8);

        siteRvas[i] = SiteRvaForSite(i);
        siteAddrs[i] = game.base + siteRvas[i];
        origBytes[i] = OrigCall5ForSite(i);
        const int64_t disp = tramp - (siteAddrs[i] + 5);
        if (disp != static_cast<int32_t>(disp)) {
            FreeOwnCode(stub);
            Log("[chaospush] rel32 out of range at site %zu (exe+0x%X): ChaosPushKeep not installed", i, siteRvas[i]);
            return false;
        }
        const int32_t rel = static_cast<int32_t>(disp);
        patchBytes[i][0] = 0xE8u;
        memcpy(patchBytes[i] + 1, &rel, 4);
    }

    memcpy(stub, stubBuf, kTotalStubBytes);
    if (!rollback::SealExecMemoryOrFree(stub, kTotalStubBytes, "chaospush")) {
        Log("[chaospush] SealExecMemory failed: ChaosPushKeep not installed");
        return false;
    }

    // Populate target function pointers before exposing any call site.
    for (size_t i = 0; i < kArrayCount; ++i) {
        g_pureShrink[i] = reinterpret_cast<PureShrinkFn>(game.base + info.pureShrinkRvas[i]);
    }
    g_removeAt40 = reinterpret_cast<RemoveAtFn>(game.base + kArrays[4].callTargetRva);
    g_setNum60 = reinterpret_cast<SetNumFn>(game.base + kArrays[6].callTargetRva);
    g_removeAt140 = reinterpret_cast<RemoveAtFn>(game.base + kArrays[9].callTargetRva);
    g_setNumShapes = reinterpret_cast<SetNumShapesFn>(game.base + kSetNumShapesTargetRva);
    g_pushDataDtor = reinterpret_cast<PushDataDtorFn>(game.base + kDtorRva);

    const ChaosPatchOutcome outcome =
        PatchChaosSitesAndHandleRollback(siteAddrs, origBytes, patchBytes, siteRvas, stub, /*liveExposed=*/!beforeGameCode);
    if (!outcome.allPatched) {
        if (!outcome.rollbackComplete) g_installIncompleteRollback = true;
        return false;
    }

    g_stub = stub;
    g_stubSize = kTotalStubBytes;
    g_installed = true;
    Log("[chaospush] ChaosPushKeep installed: 10 arrays (0x177FB50 +0x00..+0x70, 0x1A365E0 +0x130/+0x140) + post-push sweep (0x1A2EB3B) + dtor cleanup (0x176327B->0x17639E0), caps 12 MiB/arr 160 MiB total, idle %u calls",
        kIdleShrinkCalls);
    return true;
}

void SetChaosPushKeepRelief(bool relief)
{
    g_state.relief.store(relief, std::memory_order_release);
}

void LogChaosPushKeepStats()
{
    if (!g_installed) return;
    static uint64_t lastTotal = 0;
    const uint64_t kept = g_state.kept.load(std::memory_order_relaxed);
    const uint64_t cap = g_state.shrunkCap.load(std::memory_order_relaxed);
    const uint64_t idle = g_state.shrunkIdle.load(std::memory_order_relaxed);
    const uint64_t rel = g_state.shrunkRelief.load(std::memory_order_relaxed);
    const uint64_t dtorClr = g_state.dtorErased.load(std::memory_order_relaxed);
    const uint64_t total = kept + cap + idle + rel + dtorClr;
    if (total == lastTotal) return;
    lastTotal = total;
    const double savedMiB = static_cast<double>(g_state.estSavedBytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0);
    Log("[chaospush] kept=%llu shrunkCap=%llu shrunkIdle=%llu shrunkRelief=%llu dtorErased=%llu estSavedMiB=%.1f",
        static_cast<unsigned long long>(kept),
        static_cast<unsigned long long>(cap),
        static_cast<unsigned long long>(idle),
        static_cast<unsigned long long>(rel),
        static_cast<unsigned long long>(dtorClr),
        savedMiB);
}

bool ChaosPushKeepInstalledInfo(uint8_t** stubOut, size_t* stubSizeOut)
{
    if (!g_installed) return false;
    if (stubOut) *stubOut = g_stub;
    if (stubSizeOut) *stubSizeOut = g_stubSize;
    return true;
}

ChaosPushKeepStats ChaosPushKeepGetStats()
{
    ChaosPushKeepStats s{};
    s.kept = g_state.kept.load(std::memory_order_relaxed);
    s.shrunkCap = g_state.shrunkCap.load(std::memory_order_relaxed);
    s.shrunkIdle = g_state.shrunkIdle.load(std::memory_order_relaxed);
    s.shrunkRelief = g_state.shrunkRelief.load(std::memory_order_relaxed);
    s.estSavedBytes = g_state.estSavedBytes.load(std::memory_order_relaxed);
    return s;
}

void ChaosPushKeepTestReset(const ChaosPushKeepTestFakes* fakes)
{
    AcquireSRWLockExclusive(&g_state.lock);
    if (fakes) {
        if (!g_testFakesActive) {
            memcpy(g_savedPureShrink, g_pureShrink, sizeof(g_pureShrink));
            g_savedRemoveAt40 = g_removeAt40;
            g_savedSetNum60 = g_setNum60;
            g_savedRemoveAt140 = g_removeAt140;
            g_savedSetNumShapes = g_setNumShapes;
            g_savedPushDataDtor = g_pushDataDtor;
            g_testFakesActive = true;
        }
        for (size_t i = 0; i < kArrayCount; ++i) g_pureShrink[i] = fakes->pureShrink[i];
        g_removeAt40 = fakes->removeAt40;
        g_setNum60 = fakes->setNum60;
        g_removeAt140 = fakes->removeAt140;
        g_setNumShapes = fakes->setNumShapes;
        g_pushDataDtor = nullptr;
        g_state.ResetLocked(fakes->nowMs);
    } else {
        if (g_testFakesActive) {
            memcpy(g_pureShrink, g_savedPureShrink, sizeof(g_pureShrink));
            g_removeAt40 = g_savedRemoveAt40;
            g_setNum60 = g_savedSetNum60;
            g_removeAt140 = g_savedRemoveAt140;
            g_setNumShapes = g_savedSetNumShapes;
            g_pushDataDtor = g_savedPushDataDtor;
            g_testFakesActive = false;
        }
        g_state.ResetLocked(nullptr);
    }
    ReleaseSRWLockExclusive(&g_state.lock);
}

void ChaosPushKeepTestSetDtorFake(void (*dtorFn)(uint8_t*))
{
    AcquireSRWLockExclusive(&g_state.lock);
    g_pushDataDtor = dtorFn;
    ReleaseSRWLockExclusive(&g_state.lock);
}

void ChaosPushKeepTestCallPureShrink(size_t slot, void* arr)
{
    switch (slot) {
    case 0: KeepPureResizeShrink<0>(arr); break;
    case 1: KeepPureResizeShrink<1>(arr); break;
    case 2: KeepPureResizeShrink<2>(arr); break;
    case 3: KeepPureResizeShrink<3>(arr); break;
    case 5: KeepPureResizeShrink<5>(arr); break;
    case 7: KeepPureResizeShrink<7>(arr); break;
    case 8: KeepPureResizeShrink<8>(arr); break;
    default: break;
    }
}

void ChaosPushKeepTestCallRemoveAt(size_t slot, void* arr, int32_t idx, int32_t cnt, uint8_t allowShrink)
{
    if (slot == 4) KeepRemoveAt40(arr, idx, cnt, allowShrink);
    else if (slot == 9) KeepRemoveAt140(arr, idx, cnt, allowShrink);
}

void ChaosPushKeepTestCallSetNum60(void* arr, int32_t newNum, uint8_t allowShrink)
{
    KeepSetNum60(arr, newNum, allowShrink);
}

void ChaosPushKeepTestCallSetNumShapes(uint8_t* pushData, int32_t numShapes)
{
    WrapSetNumShapes(pushData, numShapes);
}

void ChaosPushKeepTestCallPushDataDtor(uint8_t* pushData)
{
    WrapPushDataDtor(pushData);
}

uint32_t ChaosPushKeepTestActiveSlots()
{
    return g_state.activeSlots.load(std::memory_order_acquire);
}

uint64_t ChaosPushKeepTestTrackedSlackBytes()
{
    AcquireSRWLockExclusive(&g_state.lock);
    const uint64_t total = g_state.totalSlackBytes;
    ReleaseSRWLockExclusive(&g_state.lock);
    return total;
}

void ChaosPushKeepTestClearTrackingOnly()
{
    AcquireSRWLockExclusive(&g_state.lock);
    memset(g_state.slots, 0, sizeof(g_state.slots));
    g_state.liveCount = 0;
    g_state.totalSlackBytes = 0;
    g_state.activeSlots.store(0u, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_state.lock);
}

uint32_t ChaosPushKeepTestDtorCallSiteRva()
{
    return kDtorCallRva;
}

uint32_t ChaosPushKeepTestRollbackHardening()
{
    // Save live function pointers so this test never disturbs production or prior test fakes.
    PureShrinkFn savedPure[kArrayCount];
    memcpy(savedPure, g_pureShrink, sizeof(savedPure));
    const RemoveAtFn savedRem40 = g_removeAt40;
    const SetNumFn savedSet60 = g_setNum60;
    const RemoveAtFn savedRem140 = g_removeAt140;
    const SetNumShapesFn savedSetShapes = g_setNumShapes;
    const PushDataDtorFn savedDtor = g_pushDataDtor;

    auto setDummyTargets = []() {
        for (size_t i = 0; i < kArrayCount; ++i)
            g_pureShrink[i] = reinterpret_cast<PureShrinkFn>(static_cast<uintptr_t>(0x1000u + i * 0x10u));
        g_removeAt40 = reinterpret_cast<RemoveAtFn>(static_cast<uintptr_t>(0x2000u));
        g_setNum60 = reinterpret_cast<SetNumFn>(static_cast<uintptr_t>(0x2010u));
        g_removeAt140 = reinterpret_cast<RemoveAtFn>(static_cast<uintptr_t>(0x2020u));
        g_setNumShapes = reinterpret_cast<SetNumShapesFn>(static_cast<uintptr_t>(0x2030u));
        g_pushDataDtor = reinterpret_cast<PushDataDtorFn>(static_cast<uintptr_t>(0x2040u));
    };
    auto allTargetsIntact = []() -> bool {
        for (size_t i = 0; i < kArrayCount; ++i) {
            if (g_pureShrink[i] != reinterpret_cast<PureShrinkFn>(static_cast<uintptr_t>(0x1000u + i * 0x10u))) return false;
        }
        return g_removeAt40 == reinterpret_cast<RemoveAtFn>(static_cast<uintptr_t>(0x2000u)) &&
               g_setNum60 == reinterpret_cast<SetNumFn>(static_cast<uintptr_t>(0x2010u)) &&
               g_removeAt140 == reinterpret_cast<RemoveAtFn>(static_cast<uintptr_t>(0x2020u)) &&
               g_setNumShapes == reinterpret_cast<SetNumShapesFn>(static_cast<uintptr_t>(0x2030u)) &&
               g_pushDataDtor == reinterpret_cast<PushDataDtorFn>(static_cast<uintptr_t>(0x2040u));
    };
    auto allTargetsCleared = []() -> bool {
        for (size_t i = 0; i < kArrayCount; ++i) {
            if (g_pureShrink[i] != nullptr) return false;
        }
        return g_removeAt40 == nullptr && g_setNum60 == nullptr && g_removeAt140 == nullptr &&
               g_setNumShapes == nullptr && g_pushDataDtor == nullptr;
    };

    struct MockWriteCtx {
        uint8_t* sites[kPatchSiteCount] = {};
        size_t failPatchIdx = 0;
        bool partialWriteOnFail = false;
        int failRestoreIdx = -1;
        bool silentNoOpRestore = false;
        uint8_t* expectedStub = nullptr;
        int freeCalls = 0;
        int tornCalls = 0;
    };
    static MockWriteCtx s_ctx;

    auto mockWrite = [](void* at, std::span<const uint8_t> bytes) -> bool {
        size_t idx = kPatchSiteCount;
        for (size_t i = 0; i < kPatchSiteCount; ++i) {
            if (s_ctx.sites[i] == at) {
                idx = i;
                break;
            }
        }
        if (idx >= kPatchSiteCount || bytes.size() != 5) return false;
        const bool isRestore = (memcmp(bytes.data(), OrigCall5ForSite(idx), 5) == 0);
        if (!isRestore) {
            if (idx == s_ctx.failPatchIdx) {
                if (s_ctx.partialWriteOnFail) {
                    memcpy(at, bytes.data(), 2);  // simulate partial write before fault!
                }
                return false;
            }
            memcpy(at, bytes.data(), 5);
            return true;
        }
        if (static_cast<int>(idx) == s_ctx.failRestoreIdx) {
            return false;
        }
        if (s_ctx.silentNoOpRestore) {
            return true;  // returns true without actually writing bytes -> memcmp must catch it!
        }
        memcpy(at, bytes.data(), 5);
        return true;
    };
    auto mockFree = [](void* base) -> BOOL {
        if (base == s_ctx.expectedStub) ++s_ctx.freeCalls;
        return TRUE;
    };
    auto mockTorn = [](const char*, const void*, size_t, void*) {
        ++s_ctx.tornCalls;
    };

    rollback::RollbackOps mockOps{};
    mockOps.writeCode = mockWrite;
    mockOps.freeCode = mockFree;
    mockOps.onTornInstruction = mockTorn;

    uint8_t fakeSites[kPatchSiteCount][5] = {};
    uint8_t* siteAddrs[kPatchSiteCount] = {};
    const uint8_t* origBytes[kPatchSiteCount] = {};
    uint8_t patchBytes[kPatchSiteCount][5] = {};
    uint32_t siteRvas[kPatchSiteCount] = {};
    for (size_t i = 0; i < kPatchSiteCount; ++i) {
        siteAddrs[i] = fakeSites[i];
        origBytes[i] = OrigCall5ForSite(i);
        siteRvas[i] = SiteRvaForSite(i);
        patchBytes[i][0] = 0xE8u;
        patchBytes[i][1] = static_cast<uint8_t>(0x11u + i);
        patchBytes[i][2] = 0x22u;
        patchBytes[i][3] = 0x33u;
        patchBytes[i][4] = 0x44u;
    }
    uint8_t fakeStubSentinel[16] = {};
    uint32_t failMask = 0;

    auto resetFakeSites = [&]() {
        for (size_t i = 0; i < kPatchSiteCount; ++i) memcpy(fakeSites[i], origBytes[i], 5);
    };

    // Case 1: Partial write failure at site 3 + clean restore of sites 3..0 -> verified rollback, pointers cleared, stub freed.
    {
        resetFakeSites();
        setDummyTargets();
        s_ctx = MockWriteCtx{};
        for (size_t i = 0; i < kPatchSiteCount; ++i) s_ctx.sites[i] = siteAddrs[i];
        s_ctx.failPatchIdx = 3;
        s_ctx.partialWriteOnFail = true;
        s_ctx.failRestoreIdx = -1;
        s_ctx.expectedStub = fakeStubSentinel;
        const ChaosPatchOutcome r =
            PatchChaosSitesAndHandleRollback(siteAddrs, origBytes, patchBytes, siteRvas, fakeStubSentinel, false, mockOps);
        bool bytesRestored = true;
        for (size_t i = 0; i < kPatchSiteCount; ++i)
            if (memcmp(fakeSites[i], origBytes[i], 5) != 0) bytesRestored = false;
        if (r.allPatched || !r.rollbackComplete || r.tornInstruction || r.failedSite != 3 || r.unrestoredSites != 0 ||
            s_ctx.tornCalls != 0 || !bytesRestored || !allTargetsCleared() || s_ctx.freeCalls != 1) {
            failMask |= 1u;
        }
    }

    // Case 2: Partial write failure at site 3 + restore FAILS at site 1 -> incomplete rollback, targets intact, stub NOT freed!
    {
        resetFakeSites();
        setDummyTargets();
        s_ctx = MockWriteCtx{};
        for (size_t i = 0; i < kPatchSiteCount; ++i) s_ctx.sites[i] = siteAddrs[i];
        s_ctx.failPatchIdx = 3;
        s_ctx.partialWriteOnFail = true;
        s_ctx.failRestoreIdx = 1;
        s_ctx.expectedStub = fakeStubSentinel;
        const ChaosPatchOutcome r =
            PatchChaosSitesAndHandleRollback(siteAddrs, origBytes, patchBytes, siteRvas, fakeStubSentinel, false, mockOps);
        const bool site1StillPatched = (memcmp(fakeSites[1], patchBytes[1], 5) == 0);
        const bool site3Restored = (memcmp(fakeSites[3], origBytes[3], 5) == 0);
        if (r.allPatched || r.rollbackComplete || r.tornInstruction || r.failedSite != 3 || r.unrestoredSites != 1 ||
            s_ctx.tornCalls != 0 || !site1StillPatched || !site3Restored || !allTargetsIntact() || s_ctx.freeCalls != 0) {
            failMask |= 2u;
        }
    }

    // Case 3: Restore returns true WITHOUT changing bytes -> memcmp catches it, targets intact, stub NOT freed!
    {
        resetFakeSites();
        setDummyTargets();
        s_ctx = MockWriteCtx{};
        for (size_t i = 0; i < kPatchSiteCount; ++i) s_ctx.sites[i] = siteAddrs[i];
        s_ctx.failPatchIdx = 2;
        s_ctx.partialWriteOnFail = false;
        s_ctx.silentNoOpRestore = true;
        s_ctx.expectedStub = fakeStubSentinel;
        const ChaosPatchOutcome r =
            PatchChaosSitesAndHandleRollback(siteAddrs, origBytes, patchBytes, siteRvas, fakeStubSentinel, false, mockOps);
        if (r.allPatched || r.rollbackComplete || r.tornInstruction || r.failedSite != 2 || r.unrestoredSites != 2 ||
            s_ctx.tornCalls != 0 || !allTargetsIntact() || s_ctx.freeCalls != 0) {
            failMask |= 4u;
        }
    }

    // Case 4: Partial write failure at site 3 + failed restore on THAT SAME site 3 -> invokes onTornInstruction and retains targets & stub!
    {
        resetFakeSites();
        setDummyTargets();
        s_ctx = MockWriteCtx{};
        for (size_t i = 0; i < kPatchSiteCount; ++i) s_ctx.sites[i] = siteAddrs[i];
        s_ctx.failPatchIdx = 3;
        s_ctx.partialWriteOnFail = true;
        s_ctx.failRestoreIdx = 3;
        s_ctx.expectedStub = fakeStubSentinel;
        const ChaosPatchOutcome r =
            PatchChaosSitesAndHandleRollback(siteAddrs, origBytes, patchBytes, siteRvas, fakeStubSentinel, false, mockOps);
        if (r.allPatched || r.rollbackComplete || !r.tornInstruction || r.failedSite != 3 || r.unrestoredSites != 1 ||
            s_ctx.tornCalls != 1 || !allTargetsIntact() || s_ctx.freeCalls != 0) {
            failMask |= 8u;
        }
    }

    memcpy(g_pureShrink, savedPure, sizeof(savedPure));
    g_removeAt40 = savedRem40;
    g_setNum60 = savedSet60;
    g_removeAt140 = savedRem140;
    g_setNumShapes = savedSetShapes;
    g_pushDataDtor = savedDtor;
    return failMask;
}

}  // namespace opf
