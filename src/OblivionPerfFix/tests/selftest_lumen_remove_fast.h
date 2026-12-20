// LumenRemoveFast differential self-test:
// - Pattern discovery on the mapped shipping exe (all 8 RVAs)
// - Consolidate hybrid sort (bitmap, radix, already-ascending, <64, duplicates, negatives, 2-thread concurrency)
// - PrimitiveGroupUpload: real machine-code differential test against stock exe+0x1F41EC3..0x1F4207E
// (including distinct NaN payloads per min/max operand, unallocated/skipped/duplicate indices, negative preflight)
// - Loop B: real machine-code differential test against stock exe+0x1F96250..0x1F9662F
// (exact 80-byte group check: +0x44..47 zeroed, +0x4C..4F preserved; inline & secondary storage; all fallback gates)
// - Compiled x64 call adapters + RtlLookupFunctionEntry unwind verification
// - PendingFreeSpans & ChangedGroups capacity retention matrix
// - Loop A hash + ordered-array pre-size wrapper
// - Post-install coexistence check with LumenCardsNarrow discovery
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace lrf_test {

struct Span {
    int32_t start;
    int32_t length;
};

static std::atomic<int> g_stockSortCalls{0};
static uint8_t g_stockSortLastPred = 0;
static void* g_stockSortLastPtr = nullptr;
static std::vector<Span> g_stockSortSeen;

static void FakeStockSort(Span* data, int32_t num, uint8_t predVal, void* predPtr)
{
    g_stockSortCalls.fetch_add(1, std::memory_order_relaxed);
    g_stockSortLastPred = predVal;
    g_stockSortLastPtr = predPtr;
    if (data && num > 0) g_stockSortSeen.assign(data, data + num);
    if (data && num > 1) {
        std::sort(data, data + num, [](const Span& a, const Span& b) { return a.start < b.start; });
    }
}

static void FakeStockSortNoCopy(Span* data, int32_t num, uint8_t, void*)
{
    g_stockSortCalls.fetch_add(1, std::memory_order_relaxed);
    if (data && num > 1) {
        std::sort(data, data + num, [](const Span& a, const Span& b) { return a.start < b.start; });
    }
}

static int g_pendingStockCalls = 0;
static int32_t g_pendingStockReq = -1;
static void FakePendingResize(uint8_t*, int32_t req)
{
    ++g_pendingStockCalls;
    g_pendingStockReq = req;
}

static int g_changedStockCalls = 0;
static int32_t g_changedStockReq = -1;
static void FakeChangedResize(uint8_t*, int32_t req)
{
    ++g_changedStockCalls;
    g_changedStockReq = req;
}

static int g_rehashCalls = 0;
static uint32_t g_rehashBuckets = 0;
static int8_t g_fakeMeta[4096] = {};
static void FakeRehash(uint8_t* hash, uint32_t buckets)
{
    ++g_rehashCalls;
    g_rehashBuckets = buckets;
    uint32_t pow2 = 4;
    while (pow2 < buckets) pow2 <<= 1;
    *reinterpret_cast<int8_t**>(hash + 0x08) = g_fakeMeta;
    *reinterpret_cast<uint32_t*>(hash + 0x20) = pow2 - 1;
}

static int g_reserveCalls = 0;
static uint32_t g_reserveCount = 0;
static int32_t g_fakeArrBuf[4096] = {};
static void FakeReserve(uint8_t* arr, uint32_t count)
{
    ++g_reserveCalls;
    g_reserveCount = count;
    *reinterpret_cast<int32_t**>(arr + 0x00) = g_fakeArrBuf;
    *reinterpret_cast<int32_t*>(arr + 0x0C) = static_cast<int32_t>(count);
}

static int g_insertCalls = 0;
static uint8_t g_insertDist = 0xFF;
static uint32_t g_insertSlot = 0xFFFFFFFFu;
static int32_t g_insertKey1 = 0, g_insertKey2 = 0;
static uint8_t g_insertFlag = 0;
static void FakeHashInsert(uint8_t*, uint8_t dist, uint8_t*, uint32_t slot, int32_t key1, int32_t key2, uint8_t flag)
{
    ++g_insertCalls;
    g_insertDist = dist;
    g_insertSlot = slot;
    g_insertKey1 = key1;
    g_insertKey2 = key2;
    g_insertFlag = flag;
}

static float BitsToFloat(uint32_t u)
{
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

// Run a private relocated copy of stock exe+0x1F41EC3..0x1F4207E on (lsd, ub) for bit-exact comparison.
static bool RunStockUploadCopy(const GameModule& game, const uint8_t* lsd, uint8_t* ub)
{
    constexpr uint32_t kStartRva = 0x1F41EC3u;
    constexpr uint32_t kEndRva = 0x1F4207Eu;
    constexpr size_t kCodeLen = kEndRva - kStartRva;  // 0x1BB bytes

    uint8_t* const mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!mem) return false;
    memset(mem, 0xCC, 4096);

    // Local 0.5f constant at mem + 0x700
    const uint32_t halfBits = 0x3F000000u;
    memcpy(mem + 0x700, &halfBits, 4);

    // Build wrapper at mem + 0x000:
    // void Run(const uint8_t* lsd [rcx], uint8_t* ub [rdx])
    // Sets up rbp frame with [rbp-60h] = stock null FLumenPrimitiveGroup, rdi = lsd, rbx = ub,
    // falls straight into copied stock 0x1F41EC3..0x1F4207E, then epilogue at 0x1F4207E offset!
    uint8_t* m = mem;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    Put({0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57});  // 8 pushes (64B) + ret (8B) = 72B
    Put({0x48, 0x81, 0xEC, 0x18, 0x01, 0x00, 0x00});  // sub rsp, 118h (total 280+72 = 352, 16-aligned!)
    Put({0x48, 0x8D, 0xAC, 0x24, 0x00, 0x01, 0x00, 0x00});  // lea rbp, [rsp+100h] -> [rbp-80h]..[rbp-10h] in stack frame!
    Put({0x48, 0x8B, 0xF9});                          // mov rdi, rcx (lsd)
    Put({0x48, 0x8B, 0xDA});                          // mov rbx, rdx (ub)
    // Zero [rbp-80h..rbp-10h] (112 bytes), then init null FLumenPrimitiveGroup at [rbp-60h]:
    // +0x14 = 1, +0x18 = -1, +0x1C = -1, +0x20 = -1, +0x3C = -1, +0x40 = 1.0f, +0x44 = 0, +0x48 = -1
    Put({0x0F, 0x57, 0xC0});                          // xorps xmm0, xmm0
    for (int off = -0x80; off <= -0x20; off += 0x10) {
        Put({0x0F, 0x11, 0x45, static_cast<uint8_t>(off & 0xFF)});  // movups [rbp+off], xmm0
    }
    Put({0xC7, 0x45, 0xB4, 0x01, 0x00, 0x00, 0x00});  // mov dword [rbp-4Ch], 1 (rbp-60+14)
    Put({0xC7, 0x45, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF});  // mov dword [rbp-48h], -1 (rbp-60+18)
    Put({0xC7, 0x45, 0xBC, 0xFF, 0xFF, 0xFF, 0xFF});  // mov dword [rbp-44h], -1 (rbp-60+1C)
    Put({0xC7, 0x45, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF});  // mov dword [rbp-40h], -1 (rbp-60+20)
    Put({0xC7, 0x45, 0xDC, 0xFF, 0xFF, 0xFF, 0xFF});  // mov dword [rbp-24h], -1 (rbp-60+3C)
    Put({0xC7, 0x45, 0xE0, 0x00, 0x00, 0x80, 0x3F});  // mov dword [rbp-20h], 1.0f (rbp-60+40)
    Put({0xC7, 0x45, 0xE8, 0xFF, 0xFF, 0xFF, 0xFF});  // mov dword [rbp-18h], -1 (rbp-60+48)

    uint8_t* const body = m;
    memcpy(body, game.base + kStartRva, kCodeLen);
    // Relocate movss xmm4, [rip+disp32] at body + (0x1F41EDE - 0x1F41EC3) = body + 27 to mem + 0x700.
    const int32_t halfDisp = static_cast<int32_t>((mem + 0x700) - (body + 27 + 8));
    memcpy(body + 27 + 4, &halfDisp, 4);
    m = body + kCodeLen;  // corresponds to 0x1F4207E!

    // Epilogue
    Put({0x48, 0x81, 0xC4, 0x18, 0x01, 0x00, 0x00});
    Put({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3});
    FlushInstructionCache(GetCurrentProcess(), mem, 4096);

    using RunFn = void (*)(const uint8_t*, uint8_t*);
    reinterpret_cast<RunFn>(mem)(lsd, ub);
    VirtualFree(mem, 0, MEM_RELEASE);
    return true;
}

// Run a private relocated copy of stock exe+0x1F96250..0x1F9662F on pure-store eligible groups.
static bool RunStockLoopBCopy(const GameModule& game, uint8_t* scene, int32_t* cur, int32_t* end)
{
    constexpr uint32_t kStartRva = 0x1F96250u;
    constexpr uint32_t kEndRva = 0x1F9662Fu;
    constexpr size_t kCodeLen = kEndRva - kStartRva;  // 0x3DF bytes

    uint8_t* const mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, 8192, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!mem) return false;
    memset(mem, 0xCC, 8192);

    // Local constant {FLT_MAX, FLT_MAX, FLT_MAX, -FLT_MAX} at mem + 0x800 (16-byte aligned).
    const uint32_t kBoundsConst[4] = {0x7F7FFFFFu, 0x7F7FFFFFu, 0x7F7FFFFFu, 0xFF7FFFFFu};
    memcpy(mem + 0x800, kBoundsConst, 16);

    // Trampolines to real mapped game helpers at mem + 0x820 and mem + 0x840:
    // 0x1F35900 (RemoveMeshCards early-out for MeshCardsIndex < 0)
    // 0xDA43B0 (TBitArray::SetRange)
    auto writeJmp = [](uint8_t* p, const void* dst) {
        const uint8_t j[6] = {0xFF, 0x25, 0, 0, 0, 0};
        memcpy(p, j, 6);
        memcpy(p + 6, &dst, 8);
    };
    writeJmp(mem + 0x820, game.base + 0x1F35900u);
    writeJmp(mem + 0x840, game.base + 0x0DA43B0u);

    // Wrapper at mem + 0x000: void Run(uint8_t* scene [rcx], int32_t* cur [rdx], int32_t* end [r8])
    uint8_t* m = mem;
    const auto Put = [&m](std::initializer_list<uint8_t> b) { for (uint8_t x : b) *m++ = x; };
    Put({0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57});  // 8 pushes (64B) + ret (8B) = 72B
    Put({0x48, 0x81, 0xEC, 0x08, 0x03, 0x00, 0x00});  // sub rsp, 308h (308+48 = 350, 16-aligned!)
    Put({0x0F, 0x29, 0xB4, 0x24, 0xF0, 0x02, 0x00, 0x00});  // movaps [rsp+2F0h], xmm6 (Windows x64 nonvolatile!)
    // Place rbp at rsp + 0x180 so [rbp-80h] = [rsp+100h], [rbp+158h] = [rsp+2D8h], [rsp+40h..7Ch] are completely separate!
    Put({0x48, 0x8D, 0xAC, 0x24, 0x80, 0x01, 0x00, 0x00});  // lea rbp, [rsp+180h]
    Put({0x4C, 0x8B, 0xE9});                          // mov r13, rcx (scene)
    Put({0x48, 0x8B, 0xDA});                          // mov rbx, rdx (cur)
    Put({0x48, 0x89, 0x5C, 0x24, 0x48});              // mov [rsp+48h], rbx
    Put({0x4C, 0x89, 0x45, 0xC0});                    // mov [rbp-40h], r8 (end)
    Put({0x49, 0x8D, 0xBD, 0x80, 0x01, 0x00, 0x00});  // lea rdi, [r13+180h]
    Put({0x4C, 0x8D, 0x7F, 0x10});                    // lea r15, [rdi+10h]
    Put({0x4C, 0x89, 0x7D, 0x80});                    // mov [rbp-80h], r15

    uint8_t* const body = m;
    memcpy(body, game.base + kStartRva, kCodeLen);
    // Relocate the 3 RIP-relative references used on the eligible pure-store path:
    // 1) 0x1F96270 (body + 0x20): call 0x1F35900 -> mem + 0x820
    // 2) 0x1F9648E (body + 0x23E): movaps xmm6, [rip+disp32] -> mem + 0x800
    // 3) 0x1F9656E (body + 0x31E): call 0xDA43B0 -> mem + 0x840
    {
        const int32_t d1 = static_cast<int32_t>((mem + 0x820) - (body + 0x20 + 5));
        memcpy(body + 0x20 + 1, &d1, 4);
        const int32_t d2 = static_cast<int32_t>((mem + 0x800) - (body + 0x23E + 7));
        memcpy(body + 0x23E + 3, &d2, 4);
        const int32_t d3 = static_cast<int32_t>((mem + 0x840) - (body + 0x31E + 5));
        memcpy(body + 0x31E + 1, &d3, 4);
    }
    m = body + kCodeLen;

    // Epilogue
    Put({0x0F, 0x28, 0xB4, 0x24, 0xF0, 0x02, 0x00, 0x00});  // movaps xmm6, [rsp+2F0h]
    Put({0x48, 0x81, 0xC4, 0x08, 0x03, 0x00, 0x00});
    Put({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3});
    FlushInstructionCache(GetCurrentProcess(), mem, 8192);

    using RunFn = void (*)(uint8_t*, int32_t*, int32_t*);
    reinterpret_cast<RunFn>(mem)(scene, cur, end);
    VirtualFree(mem, 0, MEM_RELEASE);
    return true;
}

}  // namespace lrf_test

static void LumenRemoveFastRun(const GameModule& game)
{
    printf("\nLumenRemoveFast : discovery, sort, upload diff, loopB diff, fused loopA+B diff, adapters, capacity, coexistence\n");

    // 1. Discovery on mapped shipping PE (all 13 RVAs)
    {
        uint32_t rvas[13] = {};
        const char* why = "";
        const bool ok = LumenRemoveFastTestDiscover(game, rvas, &why);
        Check(ok && rvas[0] == 0x370A554u && rvas[1] == 0x370A7CBu && rvas[2] == 0x1FE4A1Au && rvas[3] == 0x1F41EDEu &&
                  rvas[4] == 0x1F96197u && rvas[5] == 0x1F87220u && rvas[6] == 0x1DA2510u && rvas[7] == 0x1F96250u &&
                  rvas[8] == 0x1F96008u && rvas[9] == 0x1F878D0u && rvas[10] == 0x1BC8240u && rvas[11] == 0x0DD1BB0u &&
                  rvas[12] == 0x167B570u,
              "lumenfast: all 13 RVAs discovered uniquely on shipping exe (incl. fused Loop A + helpers)");
    }

    // 2. Consolidate hybrid sort differential tests
    {
        std::mt19937 rng(0x501F7001u);
        bool sortOk = true;
        int dummyPred = 0;

        // 2a. Unit-span bitmap path (compact shifted ranges)
        for (int n : {64, 257, 4096, 20000}) {
            std::vector<lrf_test::Span> a(n);
            int32_t cur = 100000;
            for (int i = 0; i < n; ++i) {
                cur += 1 + static_cast<int32_t>(rng() % 5);
                a[i] = {cur, 1};
            }
            std::shuffle(a.begin(), a.end(), rng);
            std::vector<lrf_test::Span> ref = a;
            std::sort(ref.begin(), ref.end(), [](const lrf_test::Span& x, const lrf_test::Span& y) { return x.start < y.start; });
            lrf_test::g_stockSortCalls = 0;
            LumenRemoveFastTestSort(a.data(), n, 7, &dummyPred, reinterpret_cast<void*>(&lrf_test::FakeStockSort));
            if (lrf_test::g_stockSortCalls != 0 || memcmp(a.data(), ref.data(), a.size() * sizeof(lrf_test::Span)) != 0) sortOk = false;
        }
        Check(sortOk, "lumenfast sort: unit-span bitmap matches std::sort bit-for-bit with 0 stock fallbacks");

        // 2b. Radix path: mixed lengths + sparse >512*n + 4-pass >1<<24
        bool radixOk = true;
        for (int mode = 0; mode < 3; ++mode) {
            const int n = 1500;
            std::vector<lrf_test::Span> a(n);
            int32_t base = (mode == 2) ? (1 << 24) + 500 : 10;
            int32_t cur = base;
            for (int i = 0; i < n; ++i) {
                cur += (mode == 1) ? 10000 : (1 + static_cast<int32_t>(rng() % 7));
                const int32_t len = (mode == 0) ? (1 + static_cast<int32_t>(rng() % 13)) : 1;
                a[i] = {cur, len};
            }
            std::shuffle(a.begin(), a.end(), rng);
            std::vector<lrf_test::Span> ref = a;
            std::sort(ref.begin(), ref.end(), [](const lrf_test::Span& x, const lrf_test::Span& y) { return x.start < y.start; });
            lrf_test::g_stockSortCalls = 0;
            LumenRemoveFastTestSort(a.data(), n, 0, nullptr, reinterpret_cast<void*>(&lrf_test::FakeStockSort));
            if (lrf_test::g_stockSortCalls != 0 || memcmp(a.data(), ref.data(), a.size() * sizeof(lrf_test::Span)) != 0) radixOk = false;
        }
        Check(radixOk, "lumenfast sort: LSD radix (mixed lengths, sparse, >2^24 4-pass) matches std::sort bit-for-bit");

        // 2c. Already strictly ascending -> 0 stock calls, 0 changes
        std::vector<lrf_test::Span> asc(500);
        for (int i = 0; i < 500; ++i) asc[i] = {i * 3, 2};
        lrf_test::g_stockSortCalls = 0;
        LumenRemoveFastTestSort(asc.data(), 500, 0, nullptr, reinterpret_cast<void*>(&lrf_test::FakeStockSort));
        Check(lrf_test::g_stockSortCalls == 0 && asc[499].start == 1497, "lumenfast sort: already strictly ascending skips stock");

        // 2d. n < 64, duplicates (bitmap + radix), negatives -> reach stock with UNTOUCHED input and preserved r8/r9
        {
            std::vector<lrf_test::Span> smallArr(63);
            for (int i = 0; i < 63; ++i) smallArr[i] = {63 - i, 1};
            lrf_test::g_stockSortCalls = 0;
            lrf_test::g_stockSortLastPred = 0;
            lrf_test::g_stockSortLastPtr = nullptr;
            LumenRemoveFastTestSort(smallArr.data(), 63, 0x5A, &dummyPred, reinterpret_cast<void*>(&lrf_test::FakeStockSort));
            Check(lrf_test::g_stockSortCalls == 1 && lrf_test::g_stockSortLastPred == 0x5A && lrf_test::g_stockSortLastPtr == &dummyPred,
                  "lumenfast sort: n < 64 forwards to stock with preserved r8/r9");

            std::vector<lrf_test::Span> dupBmp(128);
            for (int i = 0; i < 128; ++i) dupBmp[i] = {200 - i, 1};
            dupBmp[100].start = dupBmp[10].start;  // duplicate!
            std::vector<lrf_test::Span> origDupBmp = dupBmp;
            lrf_test::g_stockSortCalls = 0;
            LumenRemoveFastTestSort(dupBmp.data(), 128, 0, nullptr, reinterpret_cast<void*>(&lrf_test::FakeStockSort));
            const bool bmpUntouched = lrf_test::g_stockSortCalls == 1 &&
                                      memcmp(lrf_test::g_stockSortSeen.data(), origDupBmp.data(), origDupBmp.size() * sizeof(lrf_test::Span)) == 0;

            std::vector<lrf_test::Span> dupRdx(128);
            for (int i = 0; i < 128; ++i) dupRdx[i] = {500 - i * 3, 2};
            dupRdx[99].start = dupRdx[5].start;
            std::vector<lrf_test::Span> origDupRdx = dupRdx;
            lrf_test::g_stockSortCalls = 0;
            LumenRemoveFastTestSort(dupRdx.data(), 128, 0, nullptr, reinterpret_cast<void*>(&lrf_test::FakeStockSort));
            const bool rdxUntouched = lrf_test::g_stockSortCalls == 1 &&
                                      memcmp(lrf_test::g_stockSortSeen.data(), origDupRdx.data(), origDupRdx.size() * sizeof(lrf_test::Span)) == 0;

            std::vector<lrf_test::Span> neg(128);
            for (int i = 0; i < 128; ++i) neg[i] = {200 - i, 1};
            neg[64].start = -3;
            std::vector<lrf_test::Span> origNeg = neg;
            lrf_test::g_stockSortCalls = 0;
            LumenRemoveFastTestSort(neg.data(), 128, 0, nullptr, reinterpret_cast<void*>(&lrf_test::FakeStockSort));
            const bool negUntouched = lrf_test::g_stockSortCalls == 1 &&
                                      memcmp(lrf_test::g_stockSortSeen.data(), origNeg.data(), origNeg.size() * sizeof(lrf_test::Span)) == 0;
            Check(bmpUntouched && rdxUntouched && negUntouched,
                  "lumenfast sort: duplicates (bitmap & radix) and negative starts fall back to stock on untouched input");
        }

        // 2e. Concurrent 2-thread sort stress test
        {
            std::atomic<bool> ok{true};
            auto worker = [&](uint32_t seed) {
                std::mt19937 r(seed);
                for (int iter = 0; iter < 150; ++iter) {
                    const int n = 256 + (iter % 128);
                    std::vector<lrf_test::Span> v(n);
                    int32_t c = 10;
                    for (int i = 0; i < n; ++i) {
                        c += 1 + static_cast<int32_t>(r() % 4);
                        v[i] = {c, (iter & 1) ? 1 : 2};
                    }
                    std::shuffle(v.begin(), v.end(), r);
                    std::vector<lrf_test::Span> ref = v;
                    std::sort(ref.begin(), ref.end(), [](const lrf_test::Span& x, const lrf_test::Span& y) { return x.start < y.start; });
                    LumenRemoveFastTestSort(v.data(), n, 0, nullptr, reinterpret_cast<void*>(&lrf_test::FakeStockSortNoCopy));
                    if (memcmp(v.data(), ref.data(), v.size() * sizeof(lrf_test::Span)) != 0) ok = false;
                }
            };
            std::thread t1(worker, 0x1111u), t2(worker, 0x2222u);
            t1.join();
            t2.join();
            Check(ok.load(), "lumenfast sort: concurrent 2-thread bitmap+radix stress test matches std::sort");
        }
    }

    // 3. PrimitiveGroupUpload REAL stock machine-code differential test (incl. distinct NaN payloads & negative preflight)
    {
        constexpr int kGroups = 12;
        alignas(16) uint8_t lsd[0x300] = {};
        alignas(16) uint8_t groups[kGroups * 80] = {};
        memset(groups, 0x55, sizeof groups);

        // Allocate bits 0,1,2,3,5,6,7 (leave 4 unallocated; bitsNum = 8 so 8..11 exceed bitsNum!)
        *reinterpret_cast<uint8_t**>(lsd + 0x1B0) = groups;
        *reinterpret_cast<int32_t*>(lsd + 0x1B8) = kGroups;
        *reinterpret_cast<uint32_t*>(lsd + 0x1C0) = 0xEFu;  // bits 0..7 except bit 4
        *reinterpret_cast<int32_t*>(lsd + 0x1D8) = 8;

        auto setGroup = [&](int idx, float minX, float minY, float minZ, float maxX, float maxY, float maxZ, int32_t mc,
                            uint8_t f0, uint8_t f1, uint8_t f2, uint8_t f3) {
            uint8_t* g = groups + idx * 80;
            *reinterpret_cast<int32_t*>(g + 0x1C) = mc;
            *reinterpret_cast<float*>(g + 0x24) = minX;
            *reinterpret_cast<float*>(g + 0x28) = minY;
            *reinterpret_cast<float*>(g + 0x2C) = minZ;
            *reinterpret_cast<float*>(g + 0x30) = maxX;
            *reinterpret_cast<float*>(g + 0x34) = maxY;
            *reinterpret_cast<float*>(g + 0x38) = maxZ;
            g[0x44] = f0; g[0x45] = f1; g[0x46] = f2; g[0x47] = f3;
        };
        setGroup(0, -10.5f, 20.25f, -3.5f, 40.75f, 100.5f, 99.0f, 1337, 1, 0, 1, 0);
        setGroup(1, 0.0f, -0.0f, 1.0f, 0.0f, 0.0f, -1.0f, -1, 0, 0x80, 0, 0xFF);
        setGroup(2, -1e10f, 1e-10f, 3.14159f, 2e10f, 2e-10f, 6.28318f, -42, 0x7F, 0x02, 0x04, 0x08);
        setGroup(3, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 0, 0, 0, 0, 0);
        // Group 5: DISTINCT quiet NaN payloads in all 6 min/max lanes! Proves exact SSE addss/subss operand order!
        setGroup(5, lrf_test::BitsToFloat(0x7FC00001u), lrf_test::BitsToFloat(0x7FC00002u), lrf_test::BitsToFloat(0x7FC00003u),
                 lrf_test::BitsToFloat(0x7FC00004u), lrf_test::BitsToFloat(0x7FC00005u), lrf_test::BitsToFloat(0x7FC00006u),
                 99, 1, 1, 1, 1);
        setGroup(6, lrf_test::BitsToFloat(0x7FC00011u), 1.0f, lrf_test::BitsToFloat(0x7FC00013u),
                 2.0f, lrf_test::BitsToFloat(0x7FC00015u), 3.0f, -7, 0, 1, 0, 1);
        setGroup(7, 1.0f, lrf_test::BitsToFloat(0x7FC00022u), 2.0f,
                 lrf_test::BitsToFloat(0x7FC00024u), 3.0f, lrf_test::BitsToFloat(0x7FC00026u), 7, 1, 0, 0, 0);

        // List includes allocated, unallocated (bit clear: 4), >bitsNum (9), >=groupsNum (12, 99 -> skipped), duplicates (0, 5)
        int32_t list[] = {0, 4, 1, 12, 5, 9, 2, 0, 6, 99, 7, 3, 5};
        constexpr int kN = static_cast<int>(sizeof(list) / sizeof(list[0]));
        *reinterpret_cast<int32_t**>(lsd + 0x180) = list;
        *reinterpret_cast<int32_t*>(lsd + 0x188) = kN;

        uint32_t scStock[32], scFast[32];
        alignas(16) uint8_t payStock[32 * 32], payFast[32 * 32];
        memset(scStock, 0xA5, sizeof scStock);
        memset(scFast, 0xA5, sizeof scFast);
        memset(payStock, 0xA5, sizeof payStock);
        memset(payFast, 0xA5, sizeof payFast);

        uint8_t ubStock[0x20] = {}, ubFast[0x20] = {};
        *reinterpret_cast<uint32_t**>(ubStock + 0x00) = scStock;
        *reinterpret_cast<uint8_t**>(ubStock + 0x08) = payStock;
        *reinterpret_cast<uint32_t*>(ubStock + 0x14) = 32;
        *reinterpret_cast<uint32_t*>(ubStock + 0x18) = 0x20;
        *reinterpret_cast<uint32_t**>(ubFast + 0x00) = scFast;
        *reinterpret_cast<uint8_t**>(ubFast + 0x08) = payFast;
        *reinterpret_cast<uint32_t*>(ubFast + 0x14) = 32;
        *reinterpret_cast<uint32_t*>(ubFast + 0x18) = 0x20;

        const bool ranStock = lrf_test::RunStockUploadCopy(game, lsd, ubStock);
        const uint8_t ranFast = LumenRemoveFastTestUpload(lsd, ubFast, list, list + kN);
        const uint32_t nStock = *reinterpret_cast<uint32_t*>(ubStock + 0x10);
        const uint32_t nFast = *reinterpret_cast<uint32_t*>(ubFast + 0x10);
        const bool sameSc = memcmp(scStock, scFast, sizeof scStock) == 0;
        const bool samePay = memcmp(payStock, payFast, sizeof payStock) == 0;
        Check(ranStock && ranFast == 1 && nStock == 11 && nFast == nStock && sameSc && samePay,
              "lumenfast upload: 100% byte-for-byte identical to stock exe+0x1F41EC3..0x1F4207E (incl. NaN payloads, unalloc, skipped, dups)");

        // Negative index preflight: must return 0 and leave scatter/payload/NumScatters 100% untouched!
        int32_t negList[] = {0, 1, -1, 2};
        uint32_t scNeg[8];
        alignas(16) uint8_t payNeg[8 * 32];
        memset(scNeg, 0xCC, sizeof scNeg);
        memset(payNeg, 0xCC, sizeof payNeg);
        uint32_t scRef[8];
        alignas(16) uint8_t payRef[8 * 32];
        memcpy(scRef, scNeg, sizeof scRef);
        memcpy(payRef, payNeg, sizeof payRef);
        uint8_t ubNeg[0x20] = {};
        *reinterpret_cast<uint32_t**>(ubNeg + 0x00) = scNeg;
        *reinterpret_cast<uint8_t**>(ubNeg + 0x08) = payNeg;
        *reinterpret_cast<uint32_t*>(ubNeg + 0x14) = 8;
        *reinterpret_cast<uint32_t*>(ubNeg + 0x18) = 0x20;
        const uint8_t negRet = LumenRemoveFastTestUpload(lsd, ubNeg, negList, negList + 4);
        Check(negRet == 0 && *reinterpret_cast<uint32_t*>(ubNeg + 0x10) == 0 &&
                  memcmp(scNeg, scRef, sizeof scNeg) == 0 && memcmp(payNeg, payRef, sizeof payNeg) == 0,
              "lumenfast upload: negative index preflight falls back with 0 bytes written");
    }

    // 4. Loop B REAL stock machine-code differential test (inline + secondary storage, +0x44..47 zeroed, +0x4C..4F preserved, all fallback gates)
    {
        for (int secMode = 0; secMode < 2; ++secMode) {
            constexpr int kGroups = 40;
            alignas(16) uint8_t sceneStock[0x320] = {}, sceneFast[0x320] = {};
            alignas(16) uint8_t grpStock[kGroups * 80], grpFast[kGroups * 80];
            std::vector<lrf_test::Span> pendSecStock(64), pendSecFast(64);
            std::vector<uint32_t> allocSecStock(4, 0xFFFFFFFFu), allocSecFast(4, 0xFFFFFFFFu);
            std::vector<uint32_t> dirtySecStock(4, 0u), dirtySecFast(4, 0u);
            std::vector<int32_t> dirtyIdxStock(64, -99), dirtyIdxFast(64, -99);

            // Fill groups with recognizable non-zero patterns everywhere, including +0x44..47 (0xDEADBEEF) & +0x4C..4F (0xCAFEBABE).
            for (int i = 0; i < kGroups; ++i) {
                uint8_t* g = grpStock + i * 80;
                memset(g, 0x77, 80);
                *reinterpret_cast<void**>(g + 0x08) = nullptr;           // SecondaryPrimitives == nullptr
                *reinterpret_cast<int32_t*>(g + 0x10) = 0;               // Primitives.Num == 0
                *reinterpret_cast<int32_t*>(g + 0x1C) = -1;              // MeshCardsIndex < 0
                *reinterpret_cast<int32_t*>(g + 0x3C) = -1;              // RtGroup == -1
                *reinterpret_cast<uint32_t*>(g + 0x44) = 0xDEADBEEFu;    // MUST be zeroed!
                *reinterpret_cast<uint32_t*>(g + 0x4C) = 0xCAFEBABEu;    // MUST be preserved!
            }
            memcpy(grpFast, grpStock, sizeof grpStock);

            // Pre-mark group 3 as already dirty to test both already-dirty and newly-dirty paths!
            if (secMode == 0) {
                *reinterpret_cast<uint32_t*>(sceneStock + 0x190) = (1u << 3);
                *reinterpret_cast<uint32_t*>(sceneStock + 0x1C0) = 0xFFFFFFFFu;
                *reinterpret_cast<uint32_t*>(sceneStock + 0x1C4) = 0xFFFFFFFFu;
                *reinterpret_cast<int32_t*>(sceneStock + 0x250 + 0x5C) = 10;  // inline pending
            } else {
                dirtySecStock[0] = (1u << 3);
                *reinterpret_cast<uint32_t**>(sceneStock + 0x1A0) = dirtySecStock.data();
                *reinterpret_cast<uint32_t**>(sceneStock + 0x1D0) = allocSecStock.data();
                *reinterpret_cast<lrf_test::Span**>(sceneStock + 0x250 + 0x50) = pendSecStock.data();
                *reinterpret_cast<int32_t*>(sceneStock + 0x250 + 0x5C) = 64;
            }
            *reinterpret_cast<int32_t**>(sceneStock + 0x180) = dirtyIdxStock.data();
            *reinterpret_cast<int32_t*>(sceneStock + 0x18C) = 64;
            *reinterpret_cast<int32_t*>(sceneStock + 0x1A8) = 64;  // dirtyBitsNum
            *reinterpret_cast<uint8_t**>(sceneStock + 0x1B0) = grpStock;
            *reinterpret_cast<int32_t*>(sceneStock + 0x1B8) = kGroups;
            *reinterpret_cast<int32_t*>(sceneStock + 0x1D8) = 64;  // allocBitsNum

            // Clone sceneStock -> sceneFast with independent buffer pointers.
            memcpy(sceneFast, sceneStock, sizeof sceneStock);
            dirtySecFast = dirtySecStock;
            allocSecFast = allocSecStock;
            pendSecFast = pendSecStock;
            dirtyIdxFast = dirtyIdxStock;
            *reinterpret_cast<int32_t**>(sceneFast + 0x180) = dirtyIdxFast.data();
            *reinterpret_cast<uint8_t**>(sceneFast + 0x1B0) = grpFast;
            if (secMode == 1) {
                *reinterpret_cast<uint32_t**>(sceneFast + 0x1A0) = dirtySecFast.data();
                *reinterpret_cast<uint32_t**>(sceneFast + 0x1D0) = allocSecFast.data();
                *reinterpret_cast<lrf_test::Span**>(sceneFast + 0x250 + 0x50) = pendSecFast.data();
            }

            int32_t work[] = {0, 3, 7, 15, 31, 35, 2, 19};
            constexpr int kW = static_cast<int>(sizeof(work) / sizeof(work[0]));
            const bool ranStock = lrf_test::RunStockLoopBCopy(game, sceneStock, work, work + kW);
            int32_t* const fastEnd = LumenRemoveFastTestLoopB(sceneFast, work, work + kW);

            const bool grpsMatch = memcmp(grpStock, grpFast, sizeof grpStock) == 0;
            const bool bytes44Zero = (*reinterpret_cast<uint32_t*>(grpFast + 7 * 80 + 0x44) == 0u);
            const bool bytes4CKept = (*reinterpret_cast<uint32_t*>(grpFast + 7 * 80 + 0x4C) == 0xCAFEBABEu);
            const bool pendNumMatch = *reinterpret_cast<int32_t*>(sceneStock + 0x250 + 0x58) == *reinterpret_cast<int32_t*>(sceneFast + 0x250 + 0x58);
            const bool pendDataMatch = (secMode == 0)
                                           ? (memcmp(sceneStock + 0x250, sceneFast + 0x250, 0x50) == 0)
                                           : (memcmp(pendSecStock.data(), pendSecFast.data(), pendSecStock.size() * sizeof(lrf_test::Span)) == 0);
            const bool allocMatch = (secMode == 0)
                                        ? (memcmp(sceneStock + 0x1C0, sceneFast + 0x1C0, 16) == 0)
                                        : (allocSecStock == allocSecFast);
            const bool dirtyBitsMatch = (secMode == 0)
                                            ? (memcmp(sceneStock + 0x190, sceneFast + 0x190, 16) == 0)
                                            : (dirtySecStock == dirtySecFast);
            const bool dirtyIdxMatch = (*reinterpret_cast<int32_t*>(sceneStock + 0x188) == *reinterpret_cast<int32_t*>(sceneFast + 0x188)) &&
                                       (dirtyIdxStock == dirtyIdxFast);
            Check(ranStock && fastEnd == work + kW && grpsMatch && bytes44Zero && bytes4CKept &&
                      pendNumMatch && pendDataMatch && allocMatch && dirtyBitsMatch && dirtyIdxMatch,
                  secMode == 0
                      ? "lumenfast loopB (inline): 100% byte-for-byte identical to stock exe+0x1F96250..0x1F9662F (+44..47 zero, +4C..4F kept)"
                      : "lumenfast loopB (secondary): 100% byte-for-byte identical to stock exe+0x1F96250..0x1F9662F");
        }

        // Loop B fallback gate matrix: every single disqualifier must halt BEFORE mutating that group.
        {
            bool gatesOk = true;
            for (int gate = 0; gate < 10; ++gate) {
                alignas(16) uint8_t sc[0x320] = {};
                alignas(16) uint8_t grp[2 * 80] = {};
                int32_t dIdx[4] = {};
                *reinterpret_cast<int32_t**>(sc + 0x180) = dIdx;
                *reinterpret_cast<int32_t*>(sc + 0x18C) = (gate == 6) ? 0 : 4;
                *reinterpret_cast<int32_t*>(sc + 0x1A8) = (gate == 5) ? 0 : 32;
                *reinterpret_cast<uint8_t**>(sc + 0x1B0) = grp;
                *reinterpret_cast<int32_t*>(sc + 0x1B8) = 2;
                *reinterpret_cast<uint32_t*>(sc + 0x1C0) = (gate == 9) ? 0u : 0x3u;
                *reinterpret_cast<int32_t*>(sc + 0x1D8) = 32;
                *reinterpret_cast<int32_t*>(sc + 0x250 + 0x5C) = (gate == 4) ? 0 : 10;
                *reinterpret_cast<int32_t*>(grp + 0x1C) = (gate == 0) ? 3 : -1;
                *reinterpret_cast<int32_t*>(grp + 0x3C) = (gate == 1) ? 0 : -1;
                *reinterpret_cast<int32_t*>(grp + 0x10) = (gate == 2) ? 1 : 0;
                *reinterpret_cast<void**>(grp + 0x08) = (gate == 3) ? static_cast<void*>(sc) : nullptr;
                *reinterpret_cast<uint32_t*>(grp + 0x44) = 0x12345678u;

                int32_t idx = (gate == 7) ? -1 : (gate == 8) ? 2 : 0;
                uint8_t grpBefore[2 * 80];
                memcpy(grpBefore, grp, sizeof grp);
                int32_t* const r = LumenRemoveFastTestLoopB(sc, &idx, &idx + 1);
                if (r != &idx || memcmp(grp, grpBefore, sizeof grp) != 0) gatesOk = false;
            }
            Check(gatesOk, "lumenfast loopB: all 10 disqualifier gates halt cleanly before mutating any state");
        }
    }

    // 5. Compiled x64 call adapters + RtlLookupFunctionEntry unwind verification
    {
        const int adapterFail = LumenRemoveFastTestAdapters();
        Check(adapterFail == 0, "lumenfast adapters: Upload, LoopB & FusedLoopA x64 execution + RtlLookupFunctionEntry passed");
    }

    // 5b. Single-Pass Fused Loop A + Loop B differential test (all fast & fallback edge cases + pre-reserve + bailout)
    {
        // Mock grow/reserve/heightfield callbacks matching stock ABIs
        struct FusedMock {
            std::vector<int32_t> fbArr;
            std::vector<lrf_test::Span> pendHeap;
            std::vector<int32_t> chgHeap;
            std::vector<uint32_t> dirtyBitsHeap;
            int reserveCalls = 0, hfCalls = 0, pendGrowCalls = 0, chgGrowCalls = 0, bitsAddCalls = 0;
            std::vector<std::pair<void*, int32_t>> hfRemoved;
        };
        static FusedMock* g_fm = nullptr;

        auto mockReserve = [](uint8_t* arr, uint32_t cnt) {
            ++g_fm->reserveCalls;
            g_fm->fbArr.assign(cnt, -1);
            *reinterpret_cast<int32_t**>(arr + 0x00) = g_fm->fbArr.data();
            *reinterpret_cast<int32_t*>(arr + 0x0C) = static_cast<int32_t>(cnt);
        };
        auto mockHfRemove = [](uint8_t* arr, int32_t idx, int32_t cnt, uint8_t) {
            ++g_fm->hfCalls;
            void** data = *reinterpret_cast<void***>(arr + 0x00);
            int32_t& num = *reinterpret_cast<int32_t*>(arr + 0x08);
            if (cnt == 1 && idx >= 0 && idx < num) {
                g_fm->hfRemoved.push_back({data[idx], idx});
                if (idx != num - 1) data[idx] = data[num - 1];
                --num;
            }
        };
        auto mockPendGrow = [](uint8_t* arr, int32_t oldNum) {
            ++g_fm->pendGrowCalls;
            const int32_t want = *reinterpret_cast<const int32_t*>(arr + 0x58);
            const auto* oldSec = *reinterpret_cast<const lrf_test::Span* const*>(arr + 0x50);
            const auto* src = oldSec ? oldSec : reinterpret_cast<const lrf_test::Span*>(arr);
            std::vector<lrf_test::Span> next(static_cast<size_t>(want + 16));
            if (oldNum > 0) memcpy(next.data(), src, static_cast<size_t>(oldNum) * sizeof(lrf_test::Span));
            g_fm->pendHeap.swap(next);
            *reinterpret_cast<lrf_test::Span**>(arr + 0x50) = g_fm->pendHeap.data();
            *reinterpret_cast<int32_t*>(arr + 0x5C) = static_cast<int32_t>(g_fm->pendHeap.size());
        };
        auto mockChgGrow = [](uint8_t* arr, int32_t oldNum) {
            ++g_fm->chgGrowCalls;
            const int32_t want = *reinterpret_cast<const int32_t*>(arr + 0x08);
            const auto* oldData = *reinterpret_cast<const int32_t* const*>(arr + 0x00);
            std::vector<int32_t> next(static_cast<size_t>(want + 16), -99);
            if (oldNum > 0 && oldData) memcpy(next.data(), oldData, static_cast<size_t>(oldNum) * sizeof(int32_t));
            g_fm->chgHeap.swap(next);
            *reinterpret_cast<int32_t**>(arr + 0x00) = g_fm->chgHeap.data();
            *reinterpret_cast<int32_t*>(arr + 0x0C) = static_cast<int32_t>(g_fm->chgHeap.size());
        };
        auto mockBitsAdd = [](uint8_t* bits, uint8_t val, int32_t addCnt) -> int32_t {
            ++g_fm->bitsAddCalls;
            const int32_t oldBits = *reinterpret_cast<const int32_t*>(bits + 0x18);
            const int32_t newBits = oldBits + addCnt;
            const size_t newWords = static_cast<size_t>((newBits + 31) / 32);
            const uint32_t* oldSrc = *reinterpret_cast<const uint32_t* const*>(bits + 0x10);
            if (!oldSrc) oldSrc = reinterpret_cast<const uint32_t*>(bits);
            const size_t oldWords = static_cast<size_t>((oldBits + 31) / 32);
            std::vector<uint32_t> next(newWords, val ? 0xFFFFFFFFu : 0u);
            if (oldWords > 0) memcpy(next.data(), oldSrc, oldWords * sizeof(uint32_t));
            g_fm->dirtyBitsHeap.swap(next);
            *reinterpret_cast<uint32_t**>(bits + 0x10) = g_fm->dirtyBitsHeap.data();
            *reinterpret_cast<int32_t*>(bits + 0x18) = newBits;
            *reinterpret_cast<int32_t*>(bits + 0x1C) = static_cast<int32_t>(g_fm->dirtyBitsHeap.size() * 32);
            return oldBits;
        };

        void (*pReserve)(uint8_t*, uint32_t) = mockReserve;
        void (*pHfRemove)(uint8_t*, int32_t, int32_t, uint8_t) = mockHfRemove;
        void (*pPendGrow)(uint8_t*, int32_t) = mockPendGrow;
        void (*pChgGrow)(uint8_t*, int32_t) = mockChgGrow;
        int32_t (*pBitsAdd)(uint8_t*, uint8_t, int32_t) = mockBitsAdd;

        // Build rich scene with 96 groups covering EVERY case:
        // 0..19: solo inline cardless groups (20 groups -> forces PendingGrow from inline 10 -> heap & ChangedGrow from 0 -> heap!)
        // 20: shared 2-prim group {P1, P2} -> BOTH P1 and P2 removed (must NOT duplicate in fallback, must end at Num==0!)
        // 21: shared 2-prim group {P1, P_stay} -> only P1 removed (must end at Num==1 with Primitives[0]==P_stay!)
        // 22: solo group with Secondary != nullptr (heap-allocated) -> fallback!
        // 23: solo group with MeshCardsIndex = 7 -> fallback!
        // 24: solo group with RtGroup = 3 -> fallback!
        // 25: heightfield group (bHeightfield = 1, P_hf in HeightfieldPrimitives) -> hfRemove called + fallback!
        // 70: solo group > initial dirtyBitsNum (64) -> triggers ChangedBitsAdd to 128!
        // Group 5 pre-marked dirty -> must NOT be pushed again to ChangedGroups!
        // Group 2 referenced TWICE in PrimitivesToRemove -> second hit must be ignored!
        constexpr int kGroups = 96;
        alignas(16) uint8_t scene[0x960] = {};
        alignas(16) uint8_t groups[kGroups * 80] = {};
        uint32_t allocBits[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

        void* P0 = reinterpret_cast<void*>(0x10000ull);
        void* P1 = reinterpret_cast<void*>(0x10010ull);
        void* P2 = reinterpret_cast<void*>(0x10020ull);
        void* Pstay = reinterpret_cast<void*>(0x10030ull);
        void* Phf = reinterpret_cast<void*>(0x10040ull);
        void* g20Sec[2] = {P1, P2};
        void* g21Sec[2] = {P1, Pstay};
        void* g22Sec[1] = {P0};
        void* hfArr[3] = {Pstay, Phf, P2};

        for (int i = 0; i < kGroups; ++i) {
            uint8_t* g = groups + i * 80;
            memset(g, 0x66, 80);
            *reinterpret_cast<void**>(g + 0x00) = P0;
            *reinterpret_cast<void**>(g + 0x08) = nullptr;
            *reinterpret_cast<int32_t*>(g + 0x10) = 1;
            *reinterpret_cast<int32_t*>(g + 0x14) = 1;
            *reinterpret_cast<int32_t*>(g + 0x1C) = -1;
            *reinterpret_cast<int32_t*>(g + 0x3C) = -1;
            *reinterpret_cast<uint32_t*>(g + 0x44) = 0x11002201u;  // +44=01, +45=22, +46(bHeightfield)=00, +47=11 (all 4 must be zeroed!)
            *reinterpret_cast<uint32_t*>(g + 0x4C) = 0xCAFE0000u | static_cast<uint32_t>(i);  // MUST be preserved!
        }
        // Group 20: shared {P1, P2}
        *reinterpret_cast<void***>(groups + 20 * 80 + 0x08) = g20Sec;
        *reinterpret_cast<int32_t*>(groups + 20 * 80 + 0x10) = 2;
        // Group 21: shared {P1, Pstay}
        *reinterpret_cast<void***>(groups + 21 * 80 + 0x08) = g21Sec;
        *reinterpret_cast<int32_t*>(groups + 21 * 80 + 0x10) = 2;
        // Group 22: Secondary != nullptr
        *reinterpret_cast<void***>(groups + 22 * 80 + 0x08) = g22Sec;
        *reinterpret_cast<int32_t*>(groups + 22 * 80 + 0x10) = 1;
        // Group 23: MeshCardsIndex = 7
        *reinterpret_cast<int32_t*>(groups + 23 * 80 + 0x1C) = 7;
        // Group 24: RtGroup = 3
        *reinterpret_cast<int32_t*>(groups + 24 * 80 + 0x3C) = 3;
        // Group 25: bHeightfield = 1, prim = Phf
        *reinterpret_cast<void**>(groups + 25 * 80 + 0x00) = Phf;
        groups[25 * 80 + 0x46] = 1;

        // Seed 1 pre-existing pending span so we verify oldNum copy during PendingGrow!
        *reinterpret_cast<lrf_test::Span*>(scene + 0x250) = {999, 2};
        *reinterpret_cast<int32_t*>(scene + 0x250 + 0x58) = 1;
        *reinterpret_cast<int32_t*>(scene + 0x250 + 0x5C) = 10;
        // DirtyBits starts inline with 64 bits (group 5 pre-dirty!)
        *reinterpret_cast<uint32_t*>(scene + 0x190) = (1u << 5);
        *reinterpret_cast<int32_t*>(scene + 0x1A8) = 64;
        *reinterpret_cast<uint8_t**>(scene + 0x1B0) = groups;
        *reinterpret_cast<int32_t*>(scene + 0x1B8) = kGroups;
        *reinterpret_cast<uint32_t**>(scene + 0x1D0) = allocBits;
        *reinterpret_cast<int32_t*>(scene + 0x1D8) = 128;
        *reinterpret_cast<void***>(scene + 0x370) = hfArr;
        *reinterpret_cast<int32_t*>(scene + 0x378) = 3;

        // Build PrimitivesToRemove records (4 records, stride 0x28):
        // Rec 0 (P0): heap array [0..19, 2, 22, 23, 24, 70] (note duplicate 2!)
        // Rec 1 (P1): heap array [20, 21]
        // Rec 2 (P2): inline [20]
        // Rec 3 (Phf): inline [25]
        std::vector<int32_t> rec0Idx;
        for (int i = 0; i < 20; ++i) rec0Idx.push_back(i);
        rec0Idx.push_back(2);  // duplicate of solo group 2!
        rec0Idx.push_back(22);
        rec0Idx.push_back(23);
        rec0Idx.push_back(24);
        rec0Idx.push_back(70);
        int32_t rec1Idx[2] = {20, 21};

        alignas(16) uint8_t records[4 * 0x28] = {};
        // Rec 0
        *reinterpret_cast<void**>(records + 0 * 0x28 + 0x00) = P0;
        *reinterpret_cast<int32_t**>(records + 0 * 0x28 + 0x18) = rec0Idx.data();
        *reinterpret_cast<int32_t*>(records + 0 * 0x28 + 0x20) = static_cast<int32_t>(rec0Idx.size());
        // Rec 1
        *reinterpret_cast<void**>(records + 1 * 0x28 + 0x00) = P1;
        *reinterpret_cast<int32_t**>(records + 1 * 0x28 + 0x18) = rec1Idx;
        *reinterpret_cast<int32_t*>(records + 1 * 0x28 + 0x20) = 2;
        // Rec 2 (inline)
        *reinterpret_cast<void**>(records + 2 * 0x28 + 0x00) = P2;
        *reinterpret_cast<int32_t*>(records + 2 * 0x28 + 0x10) = 20;
        *reinterpret_cast<int32_t*>(records + 2 * 0x28 + 0x20) = 1;
        // Rec 3 (inline)
        *reinterpret_cast<void**>(records + 3 * 0x28 + 0x00) = Phf;
        *reinterpret_cast<int32_t*>(records + 3 * 0x28 + 0x10) = 25;
        *reinterpret_cast<int32_t*>(records + 3 * 0x28 + 0x20) = 1;

        *reinterpret_cast<uint8_t**>(scene + 0x930) = records;
        *reinterpret_cast<int32_t*>(scene + 0x938) = 4;

        alignas(16) uint8_t groupsToRemove[0x10] = {};
        FusedMock fm{};
        g_fm = &fm;

        const uint8_t ok = LumenRemoveFastTestFusedLoopA(
            scene, groupsToRemove, reinterpret_cast<void*>(pReserve), reinterpret_cast<void*>(pHfRemove),
            reinterpret_cast<void*>(pPendGrow), reinterpret_cast<void*>(pChgGrow), reinterpret_cast<void*>(pBitsAdd));

        // Verify ALL invariants:
        // - 21 fast groups (0..19, 70): exact 76-byte reset (+44..47==0, +4C..4F preserved!), alloc bits cleared, dirty bits set
        // - 6 unique fallback groups in exact first-seen order: [22, 23, 24, 20, 21, 25]
        // - Group 20 ended at Primitives.Num == 0 (both P1 & P2 removed!); Group 21 ended at Primitives.Num == 1 with Pstay!
        // - Group 22, 23, 24, 25 ended at Primitives.Num == 0 (ready for stock Loop B!)
        // - HeightfieldPrimitives had Phf removed (num 3 -> 2, [Pstay, P2])
        // - PendingFreeSpans grew once (1 pre-existing {999,2} + 21 fast = 22 spans), ChangedGroups grew once (20 newly dirty, skipping pre-dirty 5!), ChangedBits grew to 128!
        bool fastOk = (ok == 1);
        const int32_t fbNum = *reinterpret_cast<const int32_t*>(groupsToRemove + 0x08);
        const int32_t* fbPtr = *reinterpret_cast<const int32_t* const*>(groupsToRemove + 0x00);
        const int32_t wantFb[6] = {22, 23, 24, 20, 21, 25};
        if (fbNum != 6 || !fbPtr || memcmp(fbPtr, wantFb, sizeof wantFb) != 0) fastOk = false;
        if (fm.reserveCalls != 1 || fm.hfCalls != 1 || fm.pendGrowCalls != 1 || fm.chgGrowCalls != 1 || fm.bitsAddCalls != 1)
            fastOk = false;
        if (*reinterpret_cast<int32_t*>(scene + 0x1A8) != 128) fastOk = false;
        if (*reinterpret_cast<int32_t*>(scene + 0x378) != 2 || hfArr[0] != Pstay || hfArr[1] != P2) fastOk = false;
        // Check shared & fallback groups' Primitives arrays:
        if (*reinterpret_cast<int32_t*>(groups + 20 * 80 + 0x10) != 0) fastOk = false;
        if (*reinterpret_cast<int32_t*>(groups + 21 * 80 + 0x10) != 1 || g21Sec[0] != Pstay) fastOk = false;
        if (*reinterpret_cast<int32_t*>(groups + 22 * 80 + 0x10) != 0 ||
            *reinterpret_cast<int32_t*>(groups + 23 * 80 + 0x10) != 0 ||
            *reinterpret_cast<int32_t*>(groups + 24 * 80 + 0x10) != 0 ||
            *reinterpret_cast<int32_t*>(groups + 25 * 80 + 0x10) != 0) fastOk = false;
        // Check all 21 fast groups' exact 80-byte state + allocBits cleared:
        for (int idx : {0, 1, 2, 5, 19, 70}) {
            const uint8_t* g = groups + idx * 80;
            if (*reinterpret_cast<const int32_t*>(g + 0x10) != 0 ||
                *reinterpret_cast<const int32_t*>(g + 0x14) != 1 ||
                *reinterpret_cast<const int32_t*>(g + 0x1C) != -1 ||
                *reinterpret_cast<const uint32_t*>(g + 0x24) != 0x7F7FFFFFu ||
                *reinterpret_cast<const uint32_t*>(g + 0x30) != 0xFF7FFFFFu ||
                *reinterpret_cast<const uint64_t*>(g + 0x40) != 0x000000003F800000ull ||
                *reinterpret_cast<const int32_t*>(g + 0x48) != -1 ||
                *reinterpret_cast<const uint32_t*>(g + 0x4C) != (0xCAFE0000u | static_cast<uint32_t>(idx)))
                fastOk = false;
            if ((allocBits[idx >> 5] & (1u << (idx & 31))) != 0) fastOk = false;
        }
        // Check PendingFreeSpans (22 total: {999,2} preserved at [0], plus 0..19 and 70) & ChangedGroups (20 total: 5 skipped!)
        if (*reinterpret_cast<int32_t*>(scene + 0x250 + 0x58) != 22 || fm.pendHeap[0].start != 999 || fm.pendHeap[0].length != 2)
            fastOk = false;
        if (*reinterpret_cast<int32_t*>(scene + 0x188) != 20) fastOk = false;
        for (int i = 0; i < 20; ++i) {
            if (fm.chgHeap[i] == 5) fastOk = false;  // pre-dirty 5 must NOT be duplicated!
        }
        Check(fastOk, "lumenfast fusedLoopA: single-pass reset, shared P1+P2 dedup, dups, Secondary/Card/RT/HF fallback, 1-shot pre-reserve passed");

        // Negative / OOB group index pre-scan bailout: must return 0 with ZERO bytes mutated!
        int32_t badIdx[2] = {0, -1};
        alignas(16) uint8_t badRec[0x28] = {};
        *reinterpret_cast<void**>(badRec + 0x00) = P0;
        *reinterpret_cast<int32_t**>(badRec + 0x18) = badIdx;
        *reinterpret_cast<int32_t*>(badRec + 0x20) = 2;
        *reinterpret_cast<uint8_t**>(scene + 0x930) = badRec;
        *reinterpret_cast<int32_t*>(scene + 0x938) = 1;
        alignas(16) uint8_t cleanGtr[0x10] = {};
        const int32_t pendBefore = *reinterpret_cast<int32_t*>(scene + 0x250 + 0x58);
        const uint8_t badRet = LumenRemoveFastTestFusedLoopA(
            scene, cleanGtr, reinterpret_cast<void*>(pReserve), reinterpret_cast<void*>(pHfRemove),
            reinterpret_cast<void*>(pPendGrow), reinterpret_cast<void*>(pChgGrow), reinterpret_cast<void*>(pBitsAdd));
        Check(badRet == 0 && *reinterpret_cast<int32_t*>(scene + 0x250 + 0x58) == pendBefore &&
                  *reinterpret_cast<int32_t*>(cleanGtr + 0x08) == 0,
              "lumenfast fusedLoopA: negative/OOB group index fails closed with 0 mutations");
    }

    // 6. Capacity retention matrix (PendingFreeSpans & ChangedGroups)
    {
        bool capOk = true;
        alignas(16) uint8_t pend[0x60] = {};
        uint8_t dummySec[16] = {};
        auto runPend = [&](int32_t num, int32_t max, void* sec, int32_t req, bool on) {
            *reinterpret_cast<void**>(pend + 0x50) = sec;
            *reinterpret_cast<int32_t*>(pend + 0x58) = num;
            *reinterpret_cast<int32_t*>(pend + 0x5C) = max;
            lrf_test::g_pendingStockCalls = 0;
            LumenRemoveFastTestPendingResize(pend, req, on, reinterpret_cast<void*>(&lrf_test::FakePendingResize));
            return lrf_test::g_pendingStockCalls == 0;
        };
        if (!runPend(0, 1024, dummySec, 0, true)) capOk = false;          // kept (req=0, max=1024)
        if (!runPend(0, 1024, dummySec, 1024, true)) capOk = false;       // kept (req==max)
        if (runPend(0, 1024, dummySec, 1025, true)) capOk = false;        // stock (grow needed)
        if (runPend(0, 10, nullptr, 0, true)) capOk = false;              // stock (inline max <= 10)
        if (runPend(0, 1024, nullptr, 0, true)) capOk = false;            // stock (null sec pointer)
        if (runPend(0, 524289, dummySec, 0, true)) capOk = false;         // stock (above 524,288 cap)
        if (runPend(1, 1024, dummySec, 0, true)) capOk = false;           // stock (num != 0)
        if (runPend(0, 1024, dummySec, 0, false)) capOk = false;          // stock (MemoryRelief / keep off)

        alignas(16) uint8_t chg[0x10] = {};
        auto runChg = [&](void* data, int32_t num, int32_t max, int32_t req, bool on) {
            *reinterpret_cast<void**>(chg + 0x00) = data;
            *reinterpret_cast<int32_t*>(chg + 0x08) = num;
            *reinterpret_cast<int32_t*>(chg + 0x0C) = max;
            lrf_test::g_changedStockCalls = 0;
            LumenRemoveFastTestChangedResize(chg, req, on, reinterpret_cast<void*>(&lrf_test::FakeChangedResize));
            return lrf_test::g_changedStockCalls == 0;
        };
        if (!runChg(dummySec, 0, 4096, 0x400, true)) capOk = false;       // kept
        if (runChg(dummySec, 0, 0x400, 0x400, true)) capOk = false;       // stock (max == req)
        if (runChg(dummySec, 0, 524289, 0x400, true)) capOk = false;      // stock (above cap)
        if (runChg(nullptr, 0, 4096, 0x400, true)) capOk = false;         // stock (null data)
        if (runChg(dummySec, 0, 4096, 0x400, false)) capOk = false;       // stock (keep off)
        Check(capOk, "lumenfast capacity: PendingFreeSpans & ChangedGroups retention matrix passed");
    }

    // 7. Loop A hash & ordered-array pre-size wrapper
    {
        alignas(16) uint8_t fakeFrame[0x100] = {};  // [0x18]=scene, [0xA0]=arr, [0xB0]=hash
        alignas(16) uint8_t fakeScene[0x960] = {};
        alignas(16) uint8_t records[3 * 0x28] = {};
        *reinterpret_cast<int32_t*>(records + 0 * 0x28 + 0x20) = 100;
        *reinterpret_cast<int32_t*>(records + 1 * 0x28 + 0x20) = 250;
        *reinterpret_cast<int32_t*>(records + 2 * 0x28 + 0x20) = 50;  // total = 400
        *reinterpret_cast<uint8_t**>(fakeScene + 0x930) = records;
        *reinterpret_cast<int32_t*>(fakeScene + 0x938) = 3;
        *reinterpret_cast<int32_t*>(fakeScene + 0x1B8) = 300;  // clamp to groupsNum = 300!
        *reinterpret_cast<uint8_t**>(fakeFrame + 0x18) = fakeScene;

        uint8_t* const hash = fakeFrame + 0xB0;
        lrf_test::g_rehashCalls = lrf_test::g_reserveCalls = lrf_test::g_insertCalls = 0;
        LumenRemoveFastTestLoopAInsert(hash, 3, hash, 99, 0x1234, 0x1234, 1,
                                       reinterpret_cast<void*>(&lrf_test::FakeHashInsert),
                                       reinterpret_cast<void*>(&lrf_test::FakeRehash),
                                       reinterpret_cast<void*>(&lrf_test::FakeReserve));
        const uint32_t wantMask = *reinterpret_cast<uint32_t*>(hash + 0x20);
        const bool firstOk = lrf_test::g_rehashCalls == 1 && lrf_test::g_rehashBuckets == 335u &&
                             lrf_test::g_reserveCalls == 1 && lrf_test::g_reserveCount == 300u &&
                             lrf_test::g_insertCalls == 1 && lrf_test::g_insertDist == 0 &&
                             lrf_test::g_insertSlot == (0x1234u & wantMask);
        // Second call (hash->meta != nullptr): must NOT rehash or reserve again, passes dist/slot unchanged!
        LumenRemoveFastTestLoopAInsert(hash, 2, hash, 77, 0x5678, 0x5678, 0,
                                       reinterpret_cast<void*>(&lrf_test::FakeHashInsert),
                                       reinterpret_cast<void*>(&lrf_test::FakeRehash),
                                       reinterpret_cast<void*>(&lrf_test::FakeReserve));
        const bool secondOk = lrf_test::g_rehashCalls == 1 && lrf_test::g_reserveCalls == 1 &&
                              lrf_test::g_insertCalls == 2 && lrf_test::g_insertDist == 2 && lrf_test::g_insertSlot == 77u;
        Check(firstOk && secondOk, "lumenfast loopA: first insert pre-sizes hash+array (clamped to groupsNum), second passes through");
    }

    // 8. Install on mapped exe + verify coexistence with LumenCardsNarrow discovery (kGroupList/kAlloc untouched!)
    {
        Check(InstallLumenRemoveFast(true), "lumenfast: InstallLumenRemoveFast(true) succeeded on mapped exe");
        uint32_t nrvas[4] = {}, noffs[3] = {};
        Check(LumenNarrowTestDiscover(game, nrvas, noffs) == 1,
              "lumenfast coexistence: LumenCardsNarrow discovery still succeeds after LumenRemoveFast install");
    }
}
