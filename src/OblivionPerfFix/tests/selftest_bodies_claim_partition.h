// Self-tests included by selftest.cpp:
// - static_bodies.cpp: atomic ClaimThrough(expectedGen, lastRequiredSlice) edge cases, 24-bit generation wrap,
//   chunk-end slice math across n=1..300+1000, and 4-helper + 1-GT concurrency race stress across 5,000 synthetic jobs
//   plus 1,000 last-slice contention jobs.
// - body_spread.cpp: O(N) linear stable dead-batch partition vs exact reference erase/insert oracle over
//   deterministic edge cases, 1,000 randomized deques, a 2,000-batch GC death burst, simulated std::bad_alloc fallback
//   intactness, and end-to-end DrainQuota termination order with partial cursors and exhausted batches.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <thread>
#include <vector>

namespace bodies_claim_partition {

struct RefPartitionOut {
    std::vector<uint32_t> order;
    std::vector<size_t> nexts;
    std::vector<size_t> sizes;
    std::vector<uint32_t> weakCalls;
    uint64_t oldest = 0;
    size_t deadBodies = 0;
};

// Exact reference implementation matching the previous DrainQuota erase/insert loop.
inline RefPartitionOut ReferenceEraseInsert(const std::vector<opf::BodySpreadPartitionBatchIn>& in, uint64_t curFrame)
{
    std::deque<opf::BodySpreadPartitionBatchIn> q(in.begin(), in.end());
    RefPartitionOut r;
    r.oldest = curFrame;
    size_t dead = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        const auto& b = q[i];
        r.oldest = std::min(r.oldest, b.frame);
        if (b.next >= b.totalBodies) continue;
        r.weakCalls.push_back(b.id);
        if (!b.dead) continue;
        if (i != dead) {
            auto moved = std::move(q[i]);
            q.erase(q.begin() + static_cast<std::ptrdiff_t>(i));
            q.insert(q.begin() + static_cast<std::ptrdiff_t>(dead), std::move(moved));
        }
        r.deadBodies += q[dead].totalBodies - q[dead].next;
        ++dead;
    }
    r.order.reserve(q.size());
    r.nexts.reserve(q.size());
    r.sizes.reserve(q.size());
    for (const auto& b : q) {
        r.order.push_back(b.id);
        r.nexts.push_back(b.next);
        r.sizes.push_back(b.totalBodies);
    }
    return r;
}

inline bool MatchesReference(const opf::BodySpreadPartitionOut& got, const RefPartitionOut& ref)
{
    return got.intact && !got.fellBack && got.order == ref.order && got.nexts == ref.nexts && got.sizes == ref.sizes &&
           got.weakCalls == ref.weakCalls && got.oldest == ref.oldest && got.deadBodies == ref.deadBodies;
}

inline void RunClaimThroughTests()
{
    using namespace opf;

    // 1. Unit & edge cases: empty, single slice, chunk bound, mismatched gen, stale gen, 24-bit wrap, bound >= total.
    bool unitOk = true;
    {
        std::atomic<uint64_t> word{0};
        // total = 0
        const uint32_t g0 = StaticBodiesTestOpenClaimWord(word, 0);
        if (g0 != 1u || StaticBodiesTestClaimThrough(word, g0, 0u) != -1 || StaticBodiesTestClaimSlice(word) != -1)
            unitOk = false;

        // total = 1, bound = 0
        const uint32_t g1 = StaticBodiesTestOpenClaimWord(word, 1);
        if (g1 != 2u || StaticBodiesTestClaimThrough(word, g1, 0u) != 0 || StaticBodiesTestClaimThrough(word, g1, 0u) != -1 ||
            StaticBodiesTestClaimSlice(word) != -1)
            unitOk = false;

        // total = 8, bound = 3: GT claims strictly 0..3, stops at 3, helpers finish 4..7
        const uint32_t g2 = StaticBodiesTestOpenClaimWord(word, 8);
        const uint64_t snapBeforeWrong = word.load(std::memory_order_relaxed);
        if (StaticBodiesTestClaimThrough(word, g2 ^ 1u, 7u) != -1 || word.load(std::memory_order_relaxed) != snapBeforeWrong)
            unitOk = false;
        if (StaticBodiesTestClaimThrough(word, g2 | (1u << 24), 7u) != -1 || word.load(std::memory_order_relaxed) != snapBeforeWrong)
            unitOk = false;
        for (int expect = 0; expect <= 3; ++expect)
            if (StaticBodiesTestClaimThrough(word, g2, 3u) != expect) unitOk = false;
        if (StaticBodiesTestClaimThrough(word, g2, 3u) != -1) unitOk = false;
        for (int expect = 4; expect < 8; ++expect)
            if (StaticBodiesTestClaimSlice(word) != expect) unitOk = false;
        if (StaticBodiesTestClaimSlice(word) != -1 || StaticBodiesTestClaimThrough(word, g2, 7u) != -1) unitOk = false;

        // Stale gen after opening a new job immediately aborts without mutating the word
        const uint32_t g3 = StaticBodiesTestOpenClaimWord(word, 5);
        const uint64_t snap3 = word.load(std::memory_order_relaxed);
        if (StaticBodiesTestClaimThrough(word, g2, 4u) != -1 || word.load(std::memory_order_relaxed) != snap3)
            unitOk = false;
        // bound >= total (and UINT32_MAX) never overflows next past total
        for (int expect = 0; expect < 5; ++expect)
            if (StaticBodiesTestClaimThrough(word, g3, UINT32_MAX) != expect) unitOk = false;
        if (StaticBodiesTestClaimThrough(word, g3, UINT32_MAX) != -1) unitOk = false;
        const uint64_t after3 = word.load(std::memory_order_relaxed);
        if ((after3 >> 40) != g3 || ((after3 >> 20) & 0xFFFFFull) != 5u || (after3 & 0xFFFFFull) != 5u) unitOk = false;

        // 24-bit generation wraparound: 0xFFFFFF -> 0
        word.store(0xFFFFFFull << 40, std::memory_order_relaxed);
        const uint32_t gWrap = StaticBodiesTestOpenClaimWord(word, 4);
        if (gWrap != 0u || StaticBodiesTestClaimThrough(word, 0x1000000u, 3u) != -1 ||
            StaticBodiesTestClaimThrough(word, 0xFFFFFFu, 3u) != -1)
            unitOk = false;
        if (StaticBodiesTestClaimThrough(word, gWrap, 1u) != 0 || StaticBodiesTestClaimThrough(word, gWrap, 1u) != 1 ||
            StaticBodiesTestClaimThrough(word, gWrap, 1u) != -1)
            unitOk = false;
    }
    Check(unitOk, "ClaimThrough: unit edge cases (empty, bound clamp, wrong/stale gen, 24-bit wrap, no overflow)");

    // 2. ChunkEndSlice math verification against exact legacy loop across n=1..300 and n=1000 + clamping.
    bool chunkMathOk = true;
    {
        auto checkN = [&](int n) {
            const int m = n - 1;
            const int slices = m > 0 ? (m + 15) / 16 : 0;
            for (int start = 0; start < n; start += 64) {
                const int end = start + 64 < n ? start + 64 : n;
                const int slicedEnd = end < m ? end : m;
                std::vector<int> legacy;
                for (int s = start / 16; s * 16 < slicedEnd; ++s) legacy.push_back(s);
                const int last = StaticBodiesTestChunkEndSlice(start, n, slices);
                std::vector<int> actual;
                if (last >= 0) {
                    if (last >= slices) chunkMathOk = false;
                    for (int s = start / 16; s <= last; ++s) actual.push_back(s);
                }
                if (actual != legacy) chunkMathOk = false;
            }
        };
        for (int n = 1; n <= 300; ++n) checkN(n);
        checkN(1000);
        // Spot-check boundary cases: n=64, n=65 (body 64 pre-created -> chunk 1 has no slices), n=66, clamp to total-1
        if (StaticBodiesTestChunkEndSlice(0, 64, 4) != 3) chunkMathOk = false;
        if (StaticBodiesTestChunkEndSlice(0, 65, 4) != 3 || StaticBodiesTestChunkEndSlice(64, 65, 4) != -1) chunkMathOk = false;
        if (StaticBodiesTestChunkEndSlice(64, 66, 5) != 4) chunkMathOk = false;
        if (StaticBodiesTestChunkEndSlice(0, 100, 2) != 1) chunkMathOk = false;
        if (StaticBodiesTestChunkEndSlice(0, 100, 0) != -1 || StaticBodiesTestChunkEndSlice(-16, 100, 6) != -1) chunkMathOk = false;
    }
    Check(chunkMathOk, "ChunkEndSlice: exact slice range equivalence across n=1..300, n=1000, and clamp guards");

    // 3. Multi-threaded concurrency race test: 4 helpers + 1 GT across 5,000 synthetic jobs + 1,000 last-slice races.
    constexpr int kHelpers = 4;
    constexpr int kRandJobs = 5000;
    constexpr int kLastSliceJobs = 1000;
    constexpr int kTotalJobs = kRandJobs + kLastSliceJobs;
    constexpr int kMaxTestSlices = 128;

    std::atomic<uint64_t> claimWord{0};
    std::atomic<int> jobEpoch{0};
    std::atomic<int> helpersDone{0};
    std::atomic<int> curTotal{0};
    std::atomic<int> badHelperClaims{0};
    std::atomic<int> claimCounts[kMaxTestSlices];
    for (auto& c : claimCounts) c.store(0, std::memory_order_relaxed);

    std::vector<std::thread> helpers;
    helpers.reserve(kHelpers);
    for (int h = 0; h < kHelpers; ++h) {
        helpers.emplace_back([&]() {
            int seen = 0;
            for (;;) {
                int ep = jobEpoch.load(std::memory_order_acquire);
                while (ep == seen) {
                    YieldProcessor();
                    ep = jobEpoch.load(std::memory_order_acquire);
                }
                if (ep < 0) break;
                seen = ep;
                const int total = curTotal.load(std::memory_order_relaxed);
                for (;;) {
                    const int s = StaticBodiesTestClaimSlice(claimWord);
                    if (s < 0) break;
                    if (s >= total || s >= kMaxTestSlices) badHelperClaims.fetch_add(1, std::memory_order_relaxed);
                    else claimCounts[s].fetch_add(1, std::memory_order_relaxed);
                }
                helpersDone.fetch_add(1, std::memory_order_release);
            }
        });
    }

    uint32_t rng = 0x63A451C9u;
    auto nextRand = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };

    int badJobs = 0;
    int gtOverBound = 0;
    int wrongGenClaims = 0;
    int wordCorrupt = 0;
    uint64_t totalGtClaims = 0;
    uint64_t totalSlicesChecked = 0;

    for (int j = 1; j <= kTotalJobs; ++j) {
        int total = 1;
        uint32_t bound = 0;
        if (j <= kRandJobs) {
            const uint32_t r = nextRand();
            const uint32_t bucket = r & 7u;
            if (bucket == 0) total = 1 + static_cast<int>((r >> 3) % 4u);          // tiny jobs (1..4)
            else if (bucket == 1) total = 62 + static_cast<int>((r >> 3) % 5u);    // chunk boundary (62..66)
            else total = 1 + static_cast<int>((r >> 3) % kMaxTestSlices);          // general (1..128)
            const uint32_t rb = nextRand();
            if ((rb & 15u) == 0u) bound = static_cast<uint32_t>(total + static_cast<int>((rb >> 4) % 8u));  // bound >= total
            else bound = (rb >> 4) % static_cast<uint32_t>(total);
        } else {
            // Dedicated helper-wins-last-slice hammer: 4 helpers + GT contend on 1 or 2 slices at the exact bound.
            total = (j & 1) ? 1 : 2;
            bound = static_cast<uint32_t>((j & 2) ? (total - 1) : 0);
        }

        for (int s = 0; s < total; ++s) claimCounts[s].store(0, std::memory_order_relaxed);
        curTotal.store(total, std::memory_order_relaxed);
        helpersDone.store(0, std::memory_order_relaxed);
        const uint32_t gen = StaticBodiesTestOpenClaimWord(claimWord, total);
        jobEpoch.store(j, std::memory_order_release);

        // GT races helpers with ClaimThrough(gen, bound) and probes mismatched gen concurrently.
        for (;;) {
            if (StaticBodiesTestClaimThrough(claimWord, gen ^ 1u, bound) >= 0) ++wrongGenClaims;
            const int s = StaticBodiesTestClaimThrough(claimWord, gen, bound);
            if (s < 0) break;
            ++totalGtClaims;
            if (static_cast<uint32_t>(s) > bound || s >= total) ++gtOverBound;
            else claimCounts[s].fetch_add(1, std::memory_order_relaxed);
        }
        // Keep hammering ClaimThrough while helpers drain any slices > bound to verify GT never slips past bound.
        while (helpersDone.load(std::memory_order_acquire) < kHelpers) {
            if (StaticBodiesTestClaimThrough(claimWord, gen, bound) >= 0) ++gtOverBound;
            if (StaticBodiesTestClaimThrough(claimWord, (gen + 7u) & 0xFFFFFFu, static_cast<uint32_t>(total)) >= 0)
                ++wrongGenClaims;
            YieldProcessor();
        }

        bool jobOk = true;
        for (int s = 0; s < total; ++s) {
            if (claimCounts[s].load(std::memory_order_relaxed) != 1) jobOk = false;
        }
        if (!jobOk) ++badJobs;
        totalSlicesChecked += static_cast<uint64_t>(total);

        const uint64_t finalWord = claimWord.load(std::memory_order_acquire);
        const uint32_t fGen = static_cast<uint32_t>(finalWord >> 40);
        const uint32_t fTotal = static_cast<uint32_t>((finalWord >> 20) & 0xFFFFFu);
        const uint32_t fNext = static_cast<uint32_t>(finalWord & 0xFFFFFu);
        if (fGen != gen || fTotal != static_cast<uint32_t>(total) || fNext != static_cast<uint32_t>(total)) ++wordCorrupt;
    }

    jobEpoch.store(-1, std::memory_order_release);
    for (auto& t : helpers) t.join();

    printf(" (ClaimThrough race stress: %d jobs, %llu slices, GT claimed %llu, badJobs %d, gtOverBound %d, badHelper %d, wrongGen %d, wordCorrupt %d)\n",
           kTotalJobs, static_cast<unsigned long long>(totalSlicesChecked), static_cast<unsigned long long>(totalGtClaims),
           badJobs, gtOverBound, badHelperClaims.load(), wrongGenClaims, wordCorrupt);
    Check(badJobs == 0 && gtOverBound == 0 && badHelperClaims.load() == 0 && wrongGenClaims == 0 && wordCorrupt == 0,
          "ClaimThrough: 6,000-job (5,000 varied + 1,000 last-slice) 4-helper+GT race: every slice once, never > bound, no overflow, wrong gen aborts");
}

inline void RunLinearPartitionTests()
{
    using namespace opf;

    auto verifyCase = [](const std::vector<BodySpreadPartitionBatchIn>& in, uint64_t curFrame) -> bool {
        const RefPartitionOut ref = ReferenceEraseInsert(in, curFrame);
        BodySpreadPartitionOut got;
        BodySpreadTestPartition(in, curFrame, 0, &got);
        return MatchesReference(got, ref);
    };

    // 1. Deterministic edge cases
    bool edgeOk = true;
    // Empty
    edgeOk = edgeOk && verifyCase({}, 100);
    // 1 element: live, dead, exhausted (marked dead to prove short-circuit skips weakGet), empty bodies
    edgeOk = edgeOk && verifyCase({{1, 50, 10, 0, false}}, 100);
    edgeOk = edgeOk && verifyCase({{2, 50, 10, 3, true}}, 100);
    edgeOk = edgeOk && verifyCase({{3, 50, 10, 10, true}}, 100);
    edgeOk = edgeOk && verifyCase({{4, 50, 0, 0, true}}, 100);
    // All dead / all live
    {
        std::vector<BodySpreadPartitionBatchIn> allDead, allLive, alreadyPart, revPart, altLD, altDL;
        for (uint32_t i = 0; i < 16; ++i) {
            allDead.push_back({100u + i, 200u - i, 10u + i, i % 5u, true});
            allLive.push_back({200u + i, 200u - i, 10u + i, i % 5u, false});
            alreadyPart.push_back({300u + i, 150u + (i % 7u), 8u + i, (i == 12u) ? (8u + i) : (i % 4u), i < 6u || i == 12u});
            revPart.push_back({400u + i, 150u + (i % 7u), 8u + i, i % 4u, i >= 8u});
            altLD.push_back({500u + i, 100u + i, 12u, i % 6u, (i & 1u) != 0u});
            altDL.push_back({600u + i, 100u + i, 12u, i % 6u, (i & 1u) == 0u});
        }
        edgeOk = edgeOk && verifyCase(allDead, 250);
        edgeOk = edgeOk && verifyCase(allLive, 250);
        edgeOk = edgeOk && verifyCase(alreadyPart, 250);
        edgeOk = edgeOk && verifyCase(revPart, 250);
        edgeOk = edgeOk && verifyCase(altLD, 250);
        edgeOk = edgeOk && verifyCase(altDL, 250);
    }
    // Exhausted entries mixed at front, middle, and back (with dead=true to ensure weakGet is NOT invoked for them)
    {
        std::vector<BodySpreadPartitionBatchIn> mixed = {
            {10, 80, 5, 5, true},   // exhausted at front -> live, no weak call
            {11, 70, 9, 2, false},  // live partial
            {12, 60, 7, 1, true},   // dead partial (6 bodies)
            {13, 50, 0, 0, true},   // empty/exhausted in middle -> live, no weak call
            {14, 90, 4, 0, true},   // dead (4 bodies)
            {15, 40, 6, 6, true},   // exhausted at back -> live, no weak call
        };
        edgeOk = edgeOk && verifyCase(mixed, 75);  // curFrame < some batch frames
        edgeOk = edgeOk && verifyCase(mixed, 100);
    }
    Check(edgeOk, "body_spread linear partition: deterministic edge cases (empty, 1-elem, all dead/live, partitioned, alternating, exhausted)");

    // 2. 1,000 randomized deques vs reference erase/insert oracle
    uint32_t rng = 0xB0D75463u;
    auto nextRand = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    int randDiffs = 0;
    for (int t = 0; t < 1000; ++t) {
        const size_t n = static_cast<size_t>(nextRand() % 121u);  // 0..120
        const uint32_t deadPct = (t % 5 == 0) ? 0u : (t % 5 == 1) ? 100u : (nextRand() % 101u);
        const uint32_t exhPct = nextRand() % 26u;  // 0..25%
        const uint64_t curFrame = 50u + static_cast<uint64_t>(nextRand() % 500u);
        std::vector<BodySpreadPartitionBatchIn> in;
        in.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t total = static_cast<size_t>(nextRand() % 64u);
            const bool makeExh = total == 0 || (nextRand() % 100u) < exhPct;
            const size_t next = makeExh ? total : static_cast<size_t>(nextRand() % total);
            const bool dead = (nextRand() % 100u) < deadPct;
            const uint64_t frame = 1u + static_cast<uint64_t>(nextRand() % (curFrame + 10u));
            in.push_back({static_cast<uint32_t>(t * 1000u + static_cast<uint32_t>(i)), frame, total, next, dead});
        }
        if (!verifyCase(in, curFrame)) ++randDiffs;
    }
    printf(" (body_spread randomized equivalence: 1,000 random deques vs reference erase/insert, %d mismatches)\n", randDiffs);
    Check(randDiffs == 0, "body_spread linear partition: 1,000 randomized deques bit-identical to reference erase/insert");

    // 3. 2,000-batch GC death burst stress test
    bool burstOk = false;
    {
        constexpr size_t kBurst = 2000;
        std::vector<BodySpreadPartitionBatchIn> burst;
        burst.reserve(kBurst);
        for (size_t i = 0; i < kBurst; ++i) {
            const size_t total = 1u + static_cast<size_t>(nextRand() % 32u);
            const bool exh = (i % 20u) == 0u;  // 100 exhausted
            const size_t next = exh ? total : static_cast<size_t>(nextRand() % total);
            const bool dead = !exh && ((nextRand() & 1u) != 0u);
            const uint64_t frame = 1000u + static_cast<uint64_t>(i / 10u);
            burst.push_back({static_cast<uint32_t>(i), frame, total, next, dead});
        }
        const RefPartitionOut ref = ReferenceEraseInsert(burst, 1500);
        BodySpreadPartitionOut got;
        BodySpreadTestPartition(burst, 1500, 0, &got);
        burstOk = MatchesReference(got, ref) && got.weakCalls.size() == 1900u;
    }
    Check(burstOk, "body_spread linear partition: 2,000-batch GC death burst matches reference order, weak-call sequence (1,900), oldest, and deadBodies");

    // 4. Allocation-failure safety: simulated std::bad_alloc on flag scratch (1) and live scratch (2) leaves deque 100% intact
    bool oomOk = true;
    {
        std::vector<BodySpreadPartitionBatchIn> sample = {
            {1, 95, 10, 2, true},   // leading dead (8 bodies)
            {2, 85, 6, 0, false},   // firstLive = 1
            {3, 75, 4, 4, true},    // exhausted -> live, no weak call
            {4, 90, 9, 1, true},    // later dead (8 bodies) -> triggers liveScratch reserve
            {5, 99, 5, 0, false},   // trailing live
        };
        const std::vector<uint32_t> origOrder = {1, 2, 3, 4, 5};
        const RefPartitionOut ref = ReferenceEraseInsert(sample, 100);

        BodySpreadPartitionOut oom1;
        BodySpreadTestPartition(sample, 100, 1, &oom1);
        if (!oom1.fellBack || !oom1.intact || oom1.order != origOrder || !oom1.weakCalls.empty() ||
            oom1.oldest != 75u || oom1.deadBodies != 0u)
            oomOk = false;

        BodySpreadPartitionOut oom2;
        BodySpreadTestPartition(sample, 100, 2, &oom2);
        if (!oom2.fellBack || !oom2.intact || oom2.order != origOrder || oom2.weakCalls != ref.weakCalls ||
            oom2.oldest != 75u || oom2.deadBodies != 8u)
            oomOk = false;
    }
    Check(oomOk, "body_spread linear partition: std::bad_alloc on flag/live scratch leaves deque 100% intact with exact oldest & safe fallback");

    // 5. End-to-end DrainQuota multi-batch ordering with partial cursors and exhausted entries
    const int drainFail = BodySpreadTestDrainQuotaOrder();
    Check(drainFail == 0, "body_spread DrainQuota end-to-end: multi-batch dead/live/partial/exhausted stable termination order & counts");
    if (drainFail) printf(" (DrainQuota end-to-end failed bits: 0x%X)\n", drainFail);
}

inline void Run()
{
    printf("\nstatic_bodies ClaimThrough + body_spread linear stable partition\n");
    RunClaimThroughTests();
    RunLinearPartitionTests();
}

}  // namespace bodies_claim_partition
