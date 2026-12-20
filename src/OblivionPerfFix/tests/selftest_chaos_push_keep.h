// ChaosPushKeep self-test (bounded capacity retention for pooled Chaos push arrays).
// - Verifies PE identity (0xF19077A4 / 0x9E1E000), all 12 exact call-site RVAs & surrounding bytes
//   (10 array sites + 0x1A2EB3B post-push sweep + 0x176327B sole dtor caller), all 13 target/dtor
//   prologues, and fail-closed rejection on PE mismatch.
// - Unit tests production wrappers & retention policy on synthetic FPushPhysicsData / TArray structs:
//   1. Normal retention within 12 MiB/array and 160 MiB aggregate caps (pure ResizeShrink skipped;
//      RemoveAt +0x40/+0x140 and SetNum +0x60 ALWAYS invoke original with bAllowShrinking=0 so
//      destructors, Num updates, and constructors never get skipped!)
//   2. Per-array 12 MiB cap triggers immediate stock shrink (shrunkCap, bAllowShrinking=1)
//   3. Aggregate 160 MiB slack cap with exact lifetime (no TTL expiry across pauses; dtor releases charge)
//   4. Regression: 43.5 MiB/buffer x 4 buffers (130.5 MiB vs 174 MiB) across >15 s pause,
//      equal-count 0->0 return under relief & idle decay, dtor cleanup order, untracked live-header
//      reconciliation (activeSlots==0), and 512-slot table-full fail-closed behavior
//   5. MemoryRelief immediate drain on both quiet 0->0 PostPushSweep and direct shrink calls,
//      with zero redundant ResizeShrink calls on subsequent frames
//   6. Prolonged inactivity decay (>= 1,800 consecutive calls with Num * 4 < Max) + activity reset
//   7. Failed-rollback hardening: verified memcmp restore including partial writes; incomplete rollback
//      keeps relay allocation and original target pointers permanently alive
//   8. InstallChaosPushKeep(false) fail-closed; InstallChaosPushKeep(true) patches all 12 sites to
//      RX trampolines, leaves 0x17639E0 (FPushPhysicsData dtor) body untouched, and is idempotent.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace opf {
void ChaosPushKeepTestSetDtorFake(void (*dtorFn)(uint8_t*));
void ChaosPushKeepTestCallPushDataDtor(uint8_t* pushData);
uint32_t ChaosPushKeepTestActiveSlots();
uint64_t ChaosPushKeepTestTrackedSlackBytes();
void ChaosPushKeepTestClearTrackingOnly();
uint32_t ChaosPushKeepTestDtorCallSiteRva();
uint32_t ChaosPushKeepTestRollbackHardening();
}  // namespace opf

namespace chaos_push_keep {

struct FakeTArray {
    void* data = nullptr;
    int32_t num = 0;
    int32_t max = 0;
};
static_assert(sizeof(FakeTArray) == 16);

struct MockState {
    uint64_t nowMs = 100000;
    uint64_t pureShrinkCalls[10] = {};
    uint64_t removeAt40Calls = 0;
    uint64_t removeAt40Dtors = 0;
    uint8_t removeAt40LastAllow = 0xFFu;
    uint64_t setNum60Calls = 0;
    uint64_t setNum60Ctors = 0;
    uint8_t setNum60LastAllow = 0xFFu;
    uint64_t removeAt140Calls = 0;
    uint64_t removeAt140Dtors = 0;
    uint8_t removeAt140LastAllow = 0xFFu;
    uint64_t setNumShapesCalls = 0;
    uint64_t pushDataDtorCalls = 0;
    uint64_t slackDuringLastDtor = 0;
};
static MockState g_mock;
static uint8_t g_fakeBacking[64] = {1};

static constexpr uint32_t kAllOffs[10] = {0x00u, 0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u, 0x70u, 0x130u, 0x140u};
static constexpr uint32_t kAllStrides[10] = {64u, 48u, 96u, 48u, 40u, 112u, 80u, 768u, 48u, 64u};

static uint64_t FakeClockMs() { return g_mock.nowMs; }

template <size_t Slot>
static void FakePureShrink(void* arrPtr)
{
    ++g_mock.pureShrinkCalls[Slot];
    auto* const a = static_cast<FakeTArray*>(arrPtr);
    a->max = a->num;
    if (a->num == 0) a->data = nullptr;
}

static void FakeRemoveAt40(void* arrPtr, int32_t idx, int32_t cnt, uint8_t allowShrink)
{
    ++g_mock.removeAt40Calls;
    g_mock.removeAt40LastAllow = allowShrink;
    if (cnt <= 0) return;
    g_mock.removeAt40Dtors += static_cast<uint64_t>(cnt);
    auto* const a = static_cast<FakeTArray*>(arrPtr);
    if (idx >= 0 && idx + cnt <= a->num) a->num -= cnt;
    if (allowShrink) {
        a->max = a->num;
        if (a->num == 0) a->data = nullptr;
    }
}

static void FakeSetNum60(void* arrPtr, int32_t newNum, uint8_t allowShrink)
{
    ++g_mock.setNum60Calls;
    g_mock.setNum60LastAllow = allowShrink;
    auto* const a = static_cast<FakeTArray*>(arrPtr);
    if (newNum > a->num) {
        g_mock.setNum60Ctors += static_cast<uint64_t>(newNum - a->num);
        a->num = newNum;
        if (newNum > a->max) {
            a->max = newNum;
            if (!a->data) a->data = g_fakeBacking;
        }
    } else if (newNum >= 0 && newNum < a->num) {
        a->num = newNum;
        if (allowShrink) {
            a->max = a->num;
            if (a->num == 0) a->data = nullptr;
        }
    }
}

static void FakeRemoveAt140(void* arrPtr, int32_t idx, int32_t cnt, uint8_t allowShrink)
{
    ++g_mock.removeAt140Calls;
    g_mock.removeAt140LastAllow = allowShrink;
    if (cnt <= 0) return;
    g_mock.removeAt140Dtors += static_cast<uint64_t>(cnt);
    auto* const a = static_cast<FakeTArray*>(arrPtr);
    if (idx >= 0 && idx + cnt <= a->num) a->num -= cnt;
    if (allowShrink) {
        a->max = a->num;
        if (a->num == 0) a->data = nullptr;
    }
}

static void FakeSetNumShapes(uint8_t*, int32_t)
{
    ++g_mock.setNumShapesCalls;
}

static void FakePushDataDtor(uint8_t* pushBuf)
{
    ++g_mock.pushDataDtorCalls;
    // Record tracked slack BEFORE WrapPushDataDtor releases keys to prove stock dtor runs first.
    g_mock.slackDuringLastDtor = ChaosPushKeepTestTrackedSlackBytes();
    if (!pushBuf) return;
    for (size_t i = 0; i < 10; ++i) {
        auto* const a = reinterpret_cast<FakeTArray*>(pushBuf + kAllOffs[i]);
        a->data = nullptr;
        a->num = 0;
        a->max = 0;
    }
}

static void ResetMock()
{
    g_mock = MockState{};
    ChaosPushKeepTestFakes f{};
    f.nowMs = &FakeClockMs;
    f.pureShrink[0] = &FakePureShrink<0>;
    f.pureShrink[1] = &FakePureShrink<1>;
    f.pureShrink[2] = &FakePureShrink<2>;
    f.pureShrink[3] = &FakePureShrink<3>;
    f.pureShrink[4] = &FakePureShrink<4>;
    f.pureShrink[5] = &FakePureShrink<5>;
    f.pureShrink[6] = &FakePureShrink<6>;
    f.pureShrink[7] = &FakePureShrink<7>;
    f.pureShrink[8] = &FakePureShrink<8>;
    f.pureShrink[9] = &FakePureShrink<9>;
    f.removeAt40 = &FakeRemoveAt40;
    f.setNum60 = &FakeSetNum60;
    f.removeAt140 = &FakeRemoveAt140;
    f.setNumShapes = &FakeSetNumShapes;
    ChaosPushKeepTestReset(&f);
    ChaosPushKeepTestSetDtorFake(&FakePushDataDtor);
}

static FakeTArray* ArrAt(uint8_t* pushBuf, uint32_t off)
{
    return reinterpret_cast<FakeTArray*>(pushBuf + off);
}

// Populates all 10 arrays with a 43.5 MiB multi-buffer cap test footprint:
// 9 arrays other than +0x70 at Max=65,536 (sum stride 600B -> 37.5 MiB) + +0x70 at Max=8,192 (768B -> 6.0 MiB)
// = 45,613,056 bytes (43.5 MiB), every single array <= 12 MiB.
static void SeedLarge43_5MiBBuffer(uint8_t* pushBuf, bool dropThroughHooks)
{
    memset(pushBuf, 0, 0x160);
    for (size_t i = 0; i < 10; ++i) {
        const int32_t cap = (i == 7) ? 8192 : 65536;
        FakeTArray* const a = ArrAt(pushBuf, kAllOffs[i]);
        if (!dropThroughHooks) {
            *a = {g_fakeBacking, 0, cap};
            continue;
        }
        if (i == 4 || i == 9) {
            *a = {g_fakeBacking, cap, cap};
            ChaosPushKeepTestCallRemoveAt(i, a, 0, cap, 1u);
        } else if (i == 6) {
            *a = {g_fakeBacking, cap, cap};
            ChaosPushKeepTestCallSetNum60(a, 0, 1u);
        } else {
            *a = {g_fakeBacking, 0, cap};
            ChaosPushKeepTestCallPureShrink(i, a);
        }
    }
    if (dropThroughHooks) {
        ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
    }
}

static uint64_t LiveBufferSlackBytes(const uint8_t* pushBuf)
{
    uint64_t total = 0;
    for (size_t i = 0; i < 10; ++i) {
        const auto* const a = reinterpret_cast<const FakeTArray*>(pushBuf + kAllOffs[i]);
        if (a->data != nullptr && a->max > a->num && a->num >= 0) {
            total += static_cast<uint64_t>(a->max - a->num) * static_cast<uint64_t>(kAllStrides[i]);
        }
    }
    return total;
}

static void Run(const GameModule& game)
{
    printf("\nChaosPushKeep: PE discovery, policy/cap/idle/relief tests, and live install\n");

    // 1. Discover and verify all 11 shipping PE RVAs + target RVAs + fail-closed PE identity check.
    ChaosPushKeepInfo info{};
    const char* why = "";
    const bool discOk = ChaosPushKeepDiscover(game, &info, &why);
    constexpr uint32_t kExpSites[11] = {
        0x177FB94u, 0x177FBD3u, 0x177FC12u, 0x177FC96u, 0x177FD10u,
        0x177FD4Fu, 0x177FD5Fu, 0x177FDC9u, 0x1A36686u, 0x1A3672Au, 0x1A2EB3Bu,
    };
    constexpr uint32_t kExpTargets[11] = {
        0x10812C0u, 0x0E79BC0u, 0x11D2680u, 0x0E79BC0u, 0x1782D80u,
        0x17848B0u, 0x1786880u, 0x1784770u, 0x0E79BC0u, 0x16AB600u, 0x1A365E0u,
    };
    constexpr uint32_t kExpPure[10] = {
        0x10812C0u, 0x0E79BC0u, 0x11D2680u, 0x0E79BC0u, 0x0DA2AD0u,
        0x17848B0u, 0x0FD9590u, 0x1784770u, 0x0E79BC0u, 0x1186B50u,
    };
    bool rvasMatch = discOk && info.dtorRva == 0x17639E0u;
    for (size_t i = 0; rvasMatch && i < 11; ++i)
        rvasMatch = (info.siteRvas[i] == kExpSites[i] && info.targetRvas[i] == kExpTargets[i]);
    for (size_t i = 0; rvasMatch && i < 10; ++i)
        rvasMatch = (info.pureShrinkRvas[i] == kExpPure[i]);

    GameModule badPe = game;
    badPe.timeDateStamp = 0x12345678u;
    const bool failClosedPe = !ChaosPushKeepDiscover(badPe, nullptr, nullptr);
    Check(rvasMatch && ChaosPushKeepTestDtorCallSiteRva() == 0x176327Bu && failClosedPe,
          "chaos_push_keep: PE identity (0xF19077A4/0x9E1E000), all 12 call sites (incl. 0x176327B dtor), 13 prologues verified; bad PE fails closed");

    // 2. Normal retention within caps + NEVER skip destructors, Num updates, or constructors.
    {
        ResetMock();
        alignas(16) uint8_t pushBuf[0x160] = {};
        // Pure ResizeShrink arrays at Tamriel peak dropping to 0.
        constexpr uint32_t kPureSlots[7] = {0, 1, 2, 3, 5, 7, 8};
        constexpr uint32_t kPureOffs[7] = {0x00u, 0x10u, 0x20u, 0x30u, 0x50u, 0x70u, 0x130u};
        constexpr int32_t kPureMax[7] = {13363, 13363, 13363, 13363, 13363, 512, 95402};
        for (size_t i = 0; i < 7; ++i) {
            FakeTArray* a = ArrAt(pushBuf, kPureOffs[i]);
            a->data = g_fakeBacking;
            a->num = 0;
            a->max = kPureMax[i];
            ChaosPushKeepTestCallPureShrink(kPureSlots[i], a);
        }
        bool pureOk = true;
        for (size_t i = 0; i < 7; ++i) {
            if (g_mock.pureShrinkCalls[kPureSlots[i]] != 0) pureOk = false;
            if (ArrAt(pushBuf, kPureOffs[i])->max != kPureMax[i]) pureOk = false;
        }

        // RemoveAt +0x40 (TSharedPtr): shrinking 13363 -> 100 MUST run 13263 dtors & update num=100, with allowShrinking=0!
        FakeTArray* a40 = ArrAt(pushBuf, 0x40u);
        *a40 = {g_fakeBacking, 13363, 13363};
        ChaosPushKeepTestCallRemoveAt(4, a40, 100, 13263, 1u);
        const bool rem40Ok = (g_mock.removeAt40Calls == 1 && g_mock.removeAt40Dtors == 13263 &&
                              g_mock.removeAt40LastAllow == 0u && a40->num == 100 && a40->max == 13363);

        // RemoveAt +0x140 (4x nested TArray): shrinking 95402 -> 0 MUST run 95402 dtors & update num=0, with allowShrinking=0!
        FakeTArray* a140 = ArrAt(pushBuf, 0x140u);
        *a140 = {g_fakeBacking, 95402, 95402};
        ChaosPushKeepTestCallRemoveAt(9, a140, 0, 95402, 1u);
        const bool rem140Ok = (g_mock.removeAt140Calls == 1 && g_mock.removeAt140Dtors == 95402 &&
                               g_mock.removeAt140LastAllow == 0u && a140->num == 0 && a140->max == 95402);

        // SetNum +0x60: shrink 13363 -> 0 flips allowShrinking=0 while updating num=0; regrowth 0 -> 5000 keeps allowShrinking=1 & runs 5000 ctors!
        FakeTArray* a60 = ArrAt(pushBuf, 0x60u);
        *a60 = {g_fakeBacking, 13363, 13363};
        ChaosPushKeepTestCallSetNum60(a60, 0, 1u);
        const bool set60ShrinkOk = (g_mock.setNum60Calls == 1 && g_mock.setNum60LastAllow == 0u &&
                                    a60->num == 0 && a60->max == 13363);
        const uint64_t keptAfterShrink = ChaosPushKeepGetStats().kept;
        ChaosPushKeepTestCallSetNum60(a60, 5000, 1u);
        const bool set60GrowOk = (g_mock.setNum60Calls == 2 && g_mock.setNum60LastAllow == 1u &&
                                  g_mock.setNum60Ctors == 5000 && a60->num == 5000 && a60->max == 13363 &&
                                  ChaosPushKeepGetStats().kept == keptAfterShrink);

        const ChaosPushKeepStats st = ChaosPushKeepGetStats();
        Check(pureOk && rem40Ok && rem140Ok && set60ShrinkOk && set60GrowOk &&
                  st.kept == 10 && st.shrunkCap == 0 && st.shrunkIdle == 0 && st.shrunkRelief == 0 &&
                  st.estSavedBytes > (15ull << 20),
              "chaos_push_keep: normal retention keeps all 10 arrays within cap, flips bAllowShrinking=0, never skips dtors/Num/ctors");
    }

    // 3. Per-array 12 MiB cap triggers immediate stock shrink.
    {
        ResetMock();
        FakeTArray big140{g_fakeBacking, 200000, 200000};  // 200000 * 64B = 12.21 MiB > 12 MiB
        ChaosPushKeepTestCallRemoveAt(9, &big140, 0, 200000, 1u);
        FakeTArray big70{g_fakeBacking, 0, 17000};  // 17000 * 768B = 12.45 MiB > 12 MiB
        ChaosPushKeepTestCallPureShrink(7, &big70);
        const ChaosPushKeepStats st = ChaosPushKeepGetStats();
        Check(g_mock.removeAt140LastAllow == 1u && g_mock.removeAt140Dtors == 200000 && big140.max == 0 &&
                  g_mock.pureShrinkCalls[7] == 1 && big70.max == 0 &&
                  st.kept == 0 && st.shrunkCap == 2,
              "chaos_push_keep: per-array >12 MiB spike forwards to stock shrink (shrunkCap=2, dtors preserved)");
    }

    // 4. Aggregate 160 MiB slack cap with exact lifetime (NO TTL expiry across pauses; real dtor releases charge).
    {
        ResetMock();
        alignas(16) uint8_t pushBufs[16][0x160] = {};
        // Each buffer: +0x140 (64B) * 180,000 = 11,520,000 B (~10.986 MiB <= 12 MiB).
        // 14 buffers = 153.81 MiB <= 160 MiB; 15th = 164.79 MiB > 160 MiB -> shrinks!
        for (int i = 0; i < 15; ++i) {
            FakeTArray* const a140 = ArrAt(pushBufs[i], 0x140u);
            *a140 = {g_fakeBacking, 180000, 180000};
            ChaosPushKeepTestCallRemoveAt(9, a140, 0, 180000, 1u);
        }
        const ChaosPushKeepStats stBeforePause = ChaosPushKeepGetStats();
        const bool first14Kept = (stBeforePause.kept == 14 && stBeforePause.shrunkCap == 1 &&
                                  ArrAt(pushBufs[13], 0x140u)->max == 180000 &&
                                  ArrAt(pushBufs[14], 0x140u)->max == 0);

        // Advance mock clock well past old 15 s TTL WITHOUT destroying pushBufs[0..13]: charges MUST remain!
        g_mock.nowMs += 60000ull;
        FakeTArray* const b15 = ArrAt(pushBufs[15], 0x140u);
        *b15 = {g_fakeBacking, 180000, 180000};
        ChaosPushKeepTestCallRemoveAt(9, b15, 0, 180000, 1u);
        const bool stillCappedAfterPause = (b15->max == 0 && ChaosPushKeepGetStats().shrunkCap == 2 &&
                                            ChaosPushKeepTestActiveSlots() == 14u);

        // Destroy pushBufs[0] via hooked ~FPushPhysicsData wrapper: stock dtor runs BEFORE charge release,
        // then charge drops by 11,520,000 B so pushBufs[15] can now retain cleanly!
        const uint64_t slackBeforeDtor = ChaosPushKeepTestTrackedSlackBytes();
        ChaosPushKeepTestCallPushDataDtor(pushBufs[0]);
        const bool dtorOrderAndReleaseOk = (g_mock.pushDataDtorCalls == 1 &&
                                            g_mock.slackDuringLastDtor == slackBeforeDtor &&
                                            ChaosPushKeepTestActiveSlots() == 13u &&
                                            ChaosPushKeepTestTrackedSlackBytes() == slackBeforeDtor - 11520000ull);

        *b15 = {g_fakeBacking, 180000, 180000};
        ChaosPushKeepTestCallRemoveAt(9, b15, 0, 180000, 1u);
        const bool admittedAfterDtor = (b15->max == 180000 && ChaosPushKeepGetStats().kept == 15 &&
                                        ChaosPushKeepTestActiveSlots() == 14u);
        Check(first14Kept && stillCappedAfterPause && dtorOrderAndReleaseOk && admittedAfterDtor,
              "chaos_push_keep: aggregate 160 MiB cap survives >15 s pause without TTL drop and releases charge only on real dtor");
    }

    // 4b. Regression: 43.5 MiB/buffer x 4 buffers (130.5 MiB vs 174 MiB), pause >15 s,
    // equal-count 0->0 return under relief & idle decay, dtor cleanup, untracked live reconciliation, and table-full fail-closed.
    {
        ResetMock();
        constexpr uint64_t kBufBytes = 45613056ull;      // exact 43.5 MiB
        constexpr uint64_t kCapBytes = 160ull << 20;     // 160 MiB
        alignas(16) uint8_t bufA1[0x160] = {};
        alignas(16) uint8_t bufA2[0x160] = {};
        alignas(16) uint8_t bufA3[0x160] = {};
        alignas(16) uint8_t bufB[0x160] = {};
        alignas(16) uint8_t bufC[0x160] = {};

        // Step 1: Three buffers retain 3 * 43.5 MiB = 130.5 MiB across 30 arrays at Num=0.
        SeedLarge43_5MiBBuffer(bufA1, true);
        SeedLarge43_5MiBBuffer(bufA2, true);
        SeedLarge43_5MiBBuffer(bufA3, true);
        const bool threeHeld = (LiveBufferSlackBytes(bufA1) == kBufBytes &&
                                LiveBufferSlackBytes(bufA2) == kBufBytes &&
                                LiveBufferSlackBytes(bufA3) == kBufBytes &&
                                ChaosPushKeepTestActiveSlots() == 30u &&
                                ChaosPushKeepTestTrackedSlackBytes() == 3ull * kBufBytes);

        // Step 2: Pause > 15 s (60 s). Buffer B tries to retain 43.5 MiB -> MUST NOT admit 174 MiB!
        g_mock.nowMs += 60000ull;
        SeedLarge43_5MiBBuffer(bufB, true);
        const uint64_t liveTotal4 = LiveBufferSlackBytes(bufA1) + LiveBufferSlackBytes(bufA2) +
                                    LiveBufferSlackBytes(bufA3) + LiveBufferSlackBytes(bufB);
        const bool capEnforcedUnder160MiB = (liveTotal4 <= kCapBytes &&
                                             liveTotal4 < 4ull * kBufBytes &&
                                             ChaosPushKeepTestTrackedSlackBytes() == liveTotal4 &&
                                             ChaosPushKeepGetStats().shrunkCap > 0);

        // Step 3: A1 returns with equal count (0->0, bypassing PrepareBuckets shrink sites) under MemoryRelief -> MUST drain all 10 arrays!
        SetChaosPushKeepRelief(true);
        ChaosPushKeepTestCallSetNumShapes(bufA1, 0);
        const uint64_t reliefAfterA1 = ChaosPushKeepGetStats().shrunkRelief;
        const bool a1DrainedOnEqualReturn = (LiveBufferSlackBytes(bufA1) == 0 && reliefAfterA1 == 10);
        // Repeat quiet 0->0 push on A1 while relief stays active: zero redundant shrinks!
        ChaosPushKeepTestCallSetNumShapes(bufA1, 0);
        const bool a1NoRedundant = (ChaosPushKeepGetStats().shrunkRelief == reliefAfterA1);
        SetChaosPushKeepRelief(false);

        // Step 4: A2 (never touched since before the >15 s pause!) returns on quiet 0->0 pushes -> decays cleanly at exact 1800th call!
        // A2 already has idleCalls == 1 from SeedLarge43_5MiBBuffer; 1798 more pushes -> 1799 (still held); 1799th -> 1800 (all 10 shrink!).
        for (int i = 0; i < 1798; ++i) {
            ChaosPushKeepTestCallSetNumShapes(bufA2, 0);
        }
        const bool a2HeldAt1799 = (LiveBufferSlackBytes(bufA2) == kBufBytes && ChaosPushKeepGetStats().shrunkIdle == 0);
        ChaosPushKeepTestCallSetNumShapes(bufA2, 0);
        const bool a2DecayedAt1800 = (LiveBufferSlackBytes(bufA2) == 0 && ChaosPushKeepGetStats().shrunkIdle == 10);

        // Step 5: Destroy A3 via hooked ~FPushPhysicsData -> releases remaining 43.5 MiB so buffer C can retain its full 43.5 MiB!
        const uint64_t slackBeforeA3Dtor = ChaosPushKeepTestTrackedSlackBytes();
        ChaosPushKeepTestCallPushDataDtor(bufA3);
        const bool a3FreedOk = (ChaosPushKeepTestTrackedSlackBytes() == slackBeforeA3Dtor - kBufBytes);
        SeedLarge43_5MiBBuffer(bufC, true);
        const bool cAdmittedFull = (LiveBufferSlackBytes(bufC) == kBufBytes &&
                                    ChaosPushKeepTestTrackedSlackBytes() <= kCapBytes);

        // Step 6: Unconditional live-header reconciliation even if tracking table is empty (activeSlots == 0)!
        alignas(16) uint8_t bufUntracked[0x160] = {};
        ChaosPushKeepTestClearTrackingOnly();
        SeedLarge43_5MiBBuffer(bufUntracked, false);  // live 43.5 MiB at Num=0 with 0 tracked slots!
        const bool emptyBeforeReconcile = (ChaosPushKeepTestActiveSlots() == 0u);
        SetChaosPushKeepRelief(true);
        ChaosPushKeepTestCallSetNumShapes(bufUntracked, 0);
        const bool untrackedReliefDrained = (LiveBufferSlackBytes(bufUntracked) == 0 &&
                                             ChaosPushKeepGetStats().shrunkRelief == reliefAfterA1 + 10);
        SetChaosPushKeepRelief(false);

        // Re-seed untracked live buffer with relief OFF: PostPushSweep re-tracks all 10 arrays and decays them at 1800th idle call!
        SeedLarge43_5MiBBuffer(bufUntracked, false);
        ChaosPushKeepTestCallSetNumShapes(bufUntracked, 0);  // re-tracks with idleCalls=1
        const bool untrackedRetracked = (ChaosPushKeepTestActiveSlots() == 10u &&
                                         ChaosPushKeepTestTrackedSlackBytes() == kBufBytes);
        for (int i = 0; i < 1799; ++i) ChaosPushKeepTestCallSetNumShapes(bufUntracked, 0);
        const bool untrackedDecayed = (LiveBufferSlackBytes(bufUntracked) == 0 &&
                                       ChaosPushKeepTestActiveSlots() == 0u &&
                                       ChaosPushKeepGetStats().shrunkIdle == 20);

        // Step 7: Fixed 512-slot tracking table exhaustion fails closed (refuses 513th keep, NEVER evicts live charges).
        ResetMock();
        FakeTArray smallArrs[513] = {};
        for (int i = 0; i < 512; ++i) {
            smallArrs[i] = {g_fakeBacking, 0, 100};  // 100 * 64B = 6400 B each -> 3.2 MiB total << 160 MiB
            ChaosPushKeepTestCallPureShrink(0, &smallArrs[i]);
        }
        smallArrs[512] = {g_fakeBacking, 0, 100};
        ChaosPushKeepTestCallPureShrink(0, &smallArrs[512]);
        const bool tableFullFailClosed = (ChaosPushKeepTestActiveSlots() == 512u &&
                                          smallArrs[0].max == 100 && smallArrs[511].max == 100 &&
                                          smallArrs[512].max == 0 &&
                                          ChaosPushKeepGetStats().kept == 512 &&
                                          ChaosPushKeepGetStats().shrunkCap == 1);

        Check(threeHeld && capEnforcedUnder160MiB && a1DrainedOnEqualReturn && a1NoRedundant &&
                  a2HeldAt1799 && a2DecayedAt1800 && a3FreedOk && cAdmittedFull &&
                  emptyBeforeReconcile && untrackedReliefDrained && untrackedRetracked && untrackedDecayed &&
                  tableFullFailClosed,
              "chaos_push_keep: 43.5 MiB x 4 never exceeds 160 MiB across >15 s pause, 0->0 returns reconcile relief/idle/untracked, dtor frees charge, table-full fails closed");
    }

    // 5. MemoryRelief immediate stock shrink (both quiet 0->0 PostPushSweep and direct shrink calls, zero redundant shrinks).
    {
        ResetMock();
        alignas(16) uint8_t pushBuf[0x160] = {};
        FakeTArray* a20 = ArrAt(pushBuf, 0x20u);
        FakeTArray* a40 = ArrAt(pushBuf, 0x40u);
        FakeTArray* a60 = ArrAt(pushBuf, 0x60u);
        FakeTArray* a130 = ArrAt(pushBuf, 0x130u);
        FakeTArray* a140 = ArrAt(pushBuf, 0x140u);
        *a20 = {g_fakeBacking, 0, 13363};
        *a40 = {g_fakeBacking, 13363, 13363};
        *a60 = {g_fakeBacking, 13363, 13363};
        *a130 = {g_fakeBacking, 0, 95402};
        *a140 = {g_fakeBacking, 95402, 95402};

        // Retain all 5 on push 1 while relief == false.
        ChaosPushKeepTestCallPureShrink(2, a20);
        ChaosPushKeepTestCallRemoveAt(4, a40, 0, 13363, 1u);
        ChaosPushKeepTestCallSetNum60(a60, 0, 1u);
        ChaosPushKeepTestCallPureShrink(8, a130);
        ChaosPushKeepTestCallRemoveAt(9, a140, 0, 95402, 1u);
        ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);  // clears handledByShrink, keeps all 5

        // Engage MemoryRelief and run a quiet 0->0 push (no shrink site called, only PostPushSweep!).
        SetChaosPushKeepRelief(true);
        ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
        const bool sweepDrained = (a20->max == 0 && a40->max == 0 && a60->max == 0 && a130->max == 0 && a140->max == 0 &&
                                   g_mock.pureShrinkCalls[2] == 1 && g_mock.pureShrinkCalls[4] == 1 &&
                                   g_mock.pureShrinkCalls[6] == 1 && g_mock.pureShrinkCalls[8] == 1 &&
                                   g_mock.pureShrinkCalls[9] == 1 && ChaosPushKeepGetStats().shrunkRelief == 5);

        // Next quiet push with relief still active must do ZERO redundant ResizeShrink calls!
        ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
        const bool noRedundant = (ChaosPushKeepGetStats().shrunkRelief == 5 && g_mock.pureShrinkCalls[2] == 1);

        // Direct RemoveAt + SetNum shrink while relief == true must pass allowShrinking=1 immediately.
        *a40 = {g_fakeBacking, 5000, 5000};
        *a60 = {g_fakeBacking, 5000, 5000};
        ChaosPushKeepTestCallRemoveAt(4, a40, 0, 5000, 1u);
        ChaosPushKeepTestCallSetNum60(a60, 0, 1u);
        const bool directReliefOk = (g_mock.removeAt40LastAllow == 1u && a40->max == 0 &&
                                     g_mock.setNum60LastAllow == 1u && a60->max == 0 &&
                                     ChaosPushKeepGetStats().shrunkRelief == 7);
        SetChaosPushKeepRelief(false);
        Check(sweepDrained && noRedundant && directReliefOk,
              "chaos_push_keep: MemoryRelief immediately drains retained slack on quiet 0->0 push and direct shrinks with zero redundancy");
    }

    // 6. Prolonged inactivity decay (1,800 consecutive calls with Num * 4 < Max) + activity reset.
    {
        ResetMock();
        alignas(16) uint8_t pushBuf[0x160] = {};
        FakeTArray* a20 = ArrAt(pushBuf, 0x20u);
        FakeTArray* a140 = ArrAt(pushBuf, 0x140u);
        *a20 = {g_fakeBacking, 0, 10000};
        *a140 = {g_fakeBacking, 50000, 50000};

        // Call 1: both arrays shrink to 0 and are retained (idleCalls == 1, handledByShrink == 1).
        ChaosPushKeepTestCallPureShrink(2, a20);
        ChaosPushKeepTestCallRemoveAt(9, a140, 0, 50000, 1u);
        // Same-push sweep clears handledByShrink without double-counting idleCalls (still 1).
        ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);

        // Calls 2..1501 (1,500 calm pushes): neither array should shrink yet!
        for (int i = 0; i < 1500; ++i) {
            g_mock.nowMs += 16ull;  // ~60 Hz
            ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
        }
        const bool heldAt1501 = (a20->max == 10000 && a140->max == 50000 && ChaosPushKeepGetStats().shrunkIdle == 0);

        // Call 1502: a20 becomes active (num=3000 -> 3000*4 >= 10000), resetting a20's idleCalls to 0; a140 stays idle (1502).
        a20->num = 3000;
        g_mock.nowMs += 16ull;
        ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
        a20->num = 0;  // back to idle (now a20 idleCalls=1 on next push vs a140 at 1503)

        // Calls 1503..1799 (297 calm pushes): a140 reaches 1799 -> STILL retained!
        for (int i = 0; i < 297; ++i) {
            g_mock.nowMs += 16ull;
            ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
        }
        const bool heldAt1799 = (a20->max == 10000 && a140->max == 50000 && ChaosPushKeepGetStats().shrunkIdle == 0);

        // Call 1800: a140 hits 1800 -> shrinks ONCE via pure ResizeShrink! a20 stays retained (only 298 idle calls since reset).
        g_mock.nowMs += 16ull;
        ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
        const bool shrunkAt1800 = (a140->max == 0 && g_mock.pureShrinkCalls[9] == 1 &&
                                   a20->max == 10000 && g_mock.pureShrinkCalls[2] == 0 &&
                                   ChaosPushKeepGetStats().shrunkIdle == 1);

        // 10 more calm pushes: a140 must not re-shrink.
        for (int i = 0; i < 10; ++i) {
            g_mock.nowMs += 16ull;
            ChaosPushKeepTestCallSetNumShapes(pushBuf, 0);
        }
        Check(heldAt1501 && heldAt1799 && shrunkAt1800 && ChaosPushKeepGetStats().shrunkIdle == 1,
              "chaos_push_keep: prolonged inactivity decays cleanly at exact 1800th underutilized call; activity resets idle counter");
    }

    // Restore clean production state before rollback & live-install verification on mapped PE.
    ChaosPushKeepTestReset(nullptr);

    // 7. Rollback hardening: partial write restore + memcmp verification + incomplete rollback keeps pointers & relay alive.
    const uint32_t rbFail = ChaosPushKeepTestRollbackHardening();
    Check(rbFail == 0u,
          "chaos_push_keep: failed write restores all attempted sites with memcmp verification; failed restore keeps relay & target pointers alive");

    // 8. Live install verification on mapped shipping PE (all 12 sites including 0x176327B dtor caller) + untouched 0x17639E0 body.
    uint8_t dtorBefore[64] = {};
    memcpy(dtorBefore, game.base + 0x17639E0u, sizeof(dtorBefore));

    const bool lateRefused = !InstallChaosPushKeep(false);
    const bool instOk = InstallChaosPushKeep(true);
    const bool idempOk = InstallChaosPushKeep(true);
    uint8_t* stub = nullptr;
    size_t stubSize = 0;
    const uint32_t dtorCallRva = ChaosPushKeepTestDtorCallSiteRva();
    bool patchesOk = lateRefused && instOk && idempOk && ChaosPushKeepInstalledInfo(&stub, &stubSize) &&
                     stub != nullptr && stubSize == 12u * 16u && dtorCallRva == 0x176327Bu;
    for (size_t i = 0; patchesOk && i < 12; ++i) {
        const uint32_t siteRva = (i < 11) ? kExpSites[i] : dtorCallRva;
        const uint8_t* const site = game.base + siteRva;
        const uint8_t* const tramp = stub + i * 16u;
        patchesOk = (site[0] == 0xE8u && RipTarget(site, 1, 5) == tramp &&
                     tramp[0] == 0xFFu && tramp[1] == 0x25u);
    }
    const bool dtorUntouched = (memcmp(dtorBefore, game.base + 0x17639E0u, sizeof(dtorBefore)) == 0);
    LogChaosPushKeepStats();
    Check(patchesOk && dtorUntouched,
          "chaos_push_keep: InstallChaosPushKeep(true) patched all 12 sites (incl. dtor call 0x176327B) to RX trampolines, refused late install, left 0x17639E0 body untouched");
}

}  // namespace chaos_push_keep
