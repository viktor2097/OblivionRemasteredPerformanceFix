// Self-test: EngineThreadCaches
// - Shipping PE pattern discovery & exact RVA verification (all 18 RVAs on build 19115871)
// - Cross-check with HelperThreadCaches + zero overlap with Binned2Unlock / AsyncWorkNoBusyWait / TaskWaitDeadlockGuard
// - Fail-closed rejection on invalid/mutated PE layout and on late load (beforeGameCode=false or LoadStage::Late)
// - Startup install verification on mapped shipping PE (2 .rdata vtable slots + 1 4-byte LEA disp32 -> RX relay,
//   all 4 original function bodies untouched, idempotent re-install, 0 [hook] collisions)
// - Multi-site rollback hardening (all 7 scenarios: RX protect fail, rel32 overflow, Site 0/1/2 fail with
//   partial write restoration + memcmp proof, incomplete rollback keeping relay & originals permanently alive)
// - Fake GMalloc + real Win32 TlsAlloc lifecycle tests through real hooks + real RX relay:
//   * Normal lifecycle for OblivionThread, RHISubmissionThread, RHIInterruptThread, and Reserve Workers
//   * Pre-existing TLS cache untouched (neither Setup nor Clear called; original TLS value preserved)
//   * C++ exception (throw) AND Win32 SEH (RaiseException) unwind -> Clear still runs cleanly
//   * Disabled live toggle (pass-through + live disable mid-run still cleans up created cache)
//   * Null GMalloc / zero TLS slot / Setup no-op / ShutdownEngineThreadCaches process teardown guards
//   * 17-thread x 3-round concurrent stress (14 Reserve Workers + OblivionThread + RHISubmission + RHIInterrupt)
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace opf {

#ifndef OPF_ENGINE_THREAD_CACHES_TYPES
#define OPF_ENGINE_THREAD_CACHES_TYPES
struct EngineThreadCachesInfo {
    uint32_t fmemSetupRva = 0;
    uint32_t fmemClearRva = 0;
    uint32_t gMallocRva = 0;
    uint32_t binned2VtableRva = 0;
    uint32_t binned2SetupRva = 0;
    uint32_t binned2ClearRva = 0;
    uint32_t tlsSlotRva = 0;
    uint32_t oblivionVtableRva = 0;
    uint32_t oblivionRunSlotRva = 0;
    uint32_t oblivionRunRva = 0;
    uint32_t d3d12VtableRva = 0;
    uint32_t d3d12RunSlotRva = 0;
    uint32_t d3d12RunRva = 0;
    uint32_t rhiSubCbRva = 0;
    uint32_t rhiIntCbRva = 0;
    uint32_t reserveLeaRva = 0;
    uint32_t reserveThunkRva = 0;
    uint32_t reserveBodyRva = 0;
};

struct EngineThreadCachesStats {
    uint64_t oblivionInit = 0;
    uint64_t oblivionClean = 0;
    uint64_t reserveInit = 0;
    uint64_t reserveClean = 0;
    uint64_t rhiSubInit = 0;
    uint64_t rhiSubClean = 0;
    uint64_t rhiIntInit = 0;
    uint64_t rhiIntClean = 0;
    uint64_t alreadyHadCache = 0;
    uint64_t skippedUnavailable = 0;
    uint64_t skippedDetaching = 0;
    bool installed = false;
    bool enabled = false;
};
#endif

bool EngineThreadCachesDiscover(const GameModule& game, EngineThreadCachesInfo* out, const char** why);
bool InstallEngineThreadCaches(bool beforeGameCode);
void SetEngineThreadCaches(bool enabled);
void LogEngineThreadCachesStats();
void ShutdownEngineThreadCaches(bool otherThreadsEnded);
bool EngineThreadCachesInstalled();
void EngineThreadCachesGetStats(EngineThreadCachesStats* out);

void* EngineThreadCachesTestRelay();
void* EngineThreadCachesTestOblivionHook();
void* EngineThreadCachesTestD3d12Hook();
void* EngineThreadCachesTestReserveHook();
void EngineThreadCachesTestResetCounters();
void EngineThreadCachesTestBeginFake(void* const* fakeGMalloc, const uint32_t* fakeTlsSlot,
                                     uint32_t (*fakeOblivion)(void*), uint32_t (*fakeD3d12)(void*),
                                     void (*fakeReserve)(void*), void* fakeSubCb, void* fakeIntCb);
void EngineThreadCachesTestSetDetaching(bool detaching);
void EngineThreadCachesTestEndFake();
uint32_t EngineThreadCachesTestRollbackHardening();

}  // namespace opf

namespace engine_thread_caches {

struct FakeMalloc {
    void* const* vtable = nullptr;
};

struct FakeD3d12ThreadObj {
    void* vtable = nullptr;   // +0x00
    void* owner = nullptr;    // +0x08
    void* callback = nullptr; // +0x10
};

struct MockCtx {
    uint32_t tlsSlot = 0;
    void* gMalloc = nullptr;
    FakeMalloc mallocObj{};
    void* mallocVtable[32] = {};
    bool setupNoOp = false;
    bool throwCppInBody = false;
    bool raiseSehInBody = false;
    bool disableMidRun = false;
    bool detachMidRun = false;
    std::atomic<uint64_t> setupCalls{0};
    std::atomic<uint64_t> clearCalls{0};
    std::atomic<uint64_t> bodyCalls{0};
    std::atomic<uint64_t> badSelfPtrs{0};
    std::atomic<uint64_t> sawCacheInBody{0};
    std::atomic<uint64_t> sawNullInBody{0};
    std::atomic<uint64_t> sawSentinelInBody{0};
    std::atomic<uint64_t> badClearWhenNull{0};
    void* sentinelPtr = nullptr;
    // Barrier state for concurrent stress
    std::atomic<int> entered{0};
    std::atomic<bool> releaseBarrier{false};
};

static MockCtx g_ctx{};
static uint8_t g_fakeSubTag = 0;
static uint8_t g_fakeIntTag = 0;
static uint8_t g_preExistingSentinel = 0;

static void FakeSetupTls(void* self)
{
    if (self != &g_ctx.mallocObj) g_ctx.badSelfPtrs.fetch_add(1, std::memory_order_relaxed);
    g_ctx.setupCalls.fetch_add(1, std::memory_order_relaxed);
    if (g_ctx.setupNoOp) return;
    // Store unique per-thread non-null marker (encoded TID | 5) in the real Win32 TLS slot.
    const uintptr_t marker = (static_cast<uintptr_t>(GetCurrentThreadId()) << 4) | 0x5ull;
    TlsSetValue(g_ctx.tlsSlot, reinterpret_cast<void*>(marker));
}

static void FakeClearTls(void* self)
{
    if (self != &g_ctx.mallocObj) g_ctx.badSelfPtrs.fetch_add(1, std::memory_order_relaxed);
    if (TlsGetValue(g_ctx.tlsSlot) == nullptr) g_ctx.badClearWhenNull.fetch_add(1, std::memory_order_relaxed);
    g_ctx.clearCalls.fetch_add(1, std::memory_order_relaxed);
    TlsSetValue(g_ctx.tlsSlot, nullptr);
}

static void RecordBodyObservation()
{
    const DWORD savedErr = GetLastError();
    g_ctx.bodyCalls.fetch_add(1, std::memory_order_relaxed);
    void* const v = TlsGetValue(g_ctx.tlsSlot);
    if (v == nullptr) {
        g_ctx.sawNullInBody.fetch_add(1, std::memory_order_relaxed);
    } else if (v == g_ctx.sentinelPtr) {
        g_ctx.sawSentinelInBody.fetch_add(1, std::memory_order_relaxed);
    } else {
        const uintptr_t expected = (static_cast<uintptr_t>(GetCurrentThreadId()) << 4) | 0x5ull;
        if (reinterpret_cast<uintptr_t>(v) == expected) g_ctx.sawCacheInBody.fetch_add(1, std::memory_order_relaxed);
    }
    if (g_ctx.disableMidRun) SetEngineThreadCaches(false);
    if (g_ctx.detachMidRun) ShutdownEngineThreadCaches(false);
    SetLastError(savedErr);
}

static uint32_t FakeOblivionRun(void* self)
{
    (void)self;
    RecordBodyObservation();
    if (g_ctx.throwCppInBody) throw std::runtime_error("simulated OblivionThread C++ exception");
    if (g_ctx.raiseSehInBody) RaiseException(0xE0001234u, 0, 0, nullptr);
    return 0x11223344u;
}

static uint32_t FakeD3d12Run(void* self)
{
    (void)self;
    RecordBodyObservation();
    if (g_ctx.throwCppInBody) throw std::runtime_error("simulated FD3D12Thread C++ exception");
    if (g_ctx.raiseSehInBody) RaiseException(0xE0001235u, 0, 0, nullptr);
    return 0x55667788u;
}

static void FakeReserveRun(void* capture)
{
    (void)capture;
    RecordBodyObservation();
    if (g_ctx.throwCppInBody) throw std::runtime_error("simulated ReserveWorker C++ exception");
    if (g_ctx.raiseSehInBody) RaiseException(0xE0001236u, 0, 0, nullptr);
}

static uint32_t FakeOblivionConcurrent(void*)
{
    RecordBodyObservation();
    g_ctx.entered.fetch_add(1, std::memory_order_acq_rel);
    while (!g_ctx.releaseBarrier.load(std::memory_order_acquire)) Sleep(0);
    // Re-check cache still intact after barrier
    const uintptr_t expected = (static_cast<uintptr_t>(GetCurrentThreadId()) << 4) | 0x5ull;
    if (reinterpret_cast<uintptr_t>(TlsGetValue(g_ctx.tlsSlot)) != expected)
        g_ctx.badSelfPtrs.fetch_add(1, std::memory_order_relaxed);
    return 7u;
}

static uint32_t FakeD3d12Concurrent(void*)
{
    RecordBodyObservation();
    g_ctx.entered.fetch_add(1, std::memory_order_acq_rel);
    while (!g_ctx.releaseBarrier.load(std::memory_order_acquire)) Sleep(0);
    const uintptr_t expected = (static_cast<uintptr_t>(GetCurrentThreadId()) << 4) | 0x5ull;
    if (reinterpret_cast<uintptr_t>(TlsGetValue(g_ctx.tlsSlot)) != expected)
        g_ctx.badSelfPtrs.fetch_add(1, std::memory_order_relaxed);
    return 9u;
}

static void FakeReserveConcurrent(void*)
{
    RecordBodyObservation();
    g_ctx.entered.fetch_add(1, std::memory_order_acq_rel);
    while (!g_ctx.releaseBarrier.load(std::memory_order_acquire)) Sleep(0);
    const uintptr_t expected = (static_cast<uintptr_t>(GetCurrentThreadId()) << 4) | 0x5ull;
    if (reinterpret_cast<uintptr_t>(TlsGetValue(g_ctx.tlsSlot)) != expected)
        g_ctx.badSelfPtrs.fetch_add(1, std::memory_order_relaxed);
}

static void ResetMockCounters()
{
    g_ctx.setupNoOp = false;
    g_ctx.throwCppInBody = false;
    g_ctx.raiseSehInBody = false;
    g_ctx.disableMidRun = false;
    g_ctx.detachMidRun = false;
    g_ctx.setupCalls.store(0, std::memory_order_relaxed);
    g_ctx.clearCalls.store(0, std::memory_order_relaxed);
    g_ctx.bodyCalls.store(0, std::memory_order_relaxed);
    g_ctx.badSelfPtrs.store(0, std::memory_order_relaxed);
    g_ctx.sawCacheInBody.store(0, std::memory_order_relaxed);
    g_ctx.sawNullInBody.store(0, std::memory_order_relaxed);
    g_ctx.sawSentinelInBody.store(0, std::memory_order_relaxed);
    g_ctx.badClearWhenNull.store(0, std::memory_order_relaxed);
    g_ctx.entered.store(0, std::memory_order_relaxed);
    g_ctx.releaseBarrier.store(false, std::memory_order_relaxed);
    EngineThreadCachesTestResetCounters();
}

static bool InvokeWithSehCatch(void (*fn)(void*), void* arg, DWORD* outCode)
{
    if (outCode) *outCode = 0;
    __try {
        fn(arg);
        return false;
    } __except (GetExceptionCode() == 0xE0001234u || GetExceptionCode() == 0xE0001235u || GetExceptionCode() == 0xE0001236u
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        if (outCode) *outCode = GetExceptionCode();
        return true;
    }
}

static bool InvokeU32WithSehCatch(uint32_t (*fn)(void*), void* arg, DWORD* outCode)
{
    if (outCode) *outCode = 0;
    __try {
        (void)fn(arg);
        return false;
    } __except (GetExceptionCode() == 0xE0001234u || GetExceptionCode() == 0xE0001235u || GetExceptionCode() == 0xE0001236u
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        if (outCode) *outCode = GetExceptionCode();
        return true;
    }
}

static void Run(const GameModule& game)
{
    printf("\nEngineThreadCaches (OblivionThread + Reserve Workers + FD3D12Thread)\n");

    const uint64_t hooksBefore = ForeignHooksMet();
    const bool knownBuild = (game.timeDateStamp == 0xF19077A4u && game.sizeOfImage == 0x9E1E000u);
    Check(knownBuild, "threadcaches: shipping PE identity (TimeDateStamp 0xF19077A4, SizeOfImage 0x9E1E000)");

    // 1. Offline pattern discovery & exact RVA verification (zero hardcoded RVAs in production).
    EngineThreadCachesInfo info{};
    const char* why = nullptr;
    const bool found = EngineThreadCachesDiscover(game, &info, &why);
    Check(found && why == nullptr, why ? why : "threadcaches: all allocator & thread lifecycle sites discovered uniquely");

    Check(info.fmemSetupRva == 0xE3B5A0u && info.fmemClearRva == 0xE1DB50u && info.gMallocRva == 0x9032560u &&
              info.binned2VtableRva == 0x6E20438u && info.binned2SetupRva == 0xE0D650u &&
              info.binned2ClearRva == 0xE08B40u && info.tlsSlotRva == 0x900B928u,
          "threadcaches: allocator RVAs match build 19115871 (FMemory::Setup/Clear, GMalloc, FMallocBinned2 vtable/Setup/Clear/TLS slot)");

    Check(info.oblivionVtableRva == 0x7D7DA38u && info.oblivionRunSlotRva == 0x7D7DA40u && info.oblivionRunRva == 0x4988900u &&
              info.d3d12VtableRva == 0x7261BF8u && info.d3d12RunSlotRva == 0x7261C00u && info.d3d12RunRva == 0x2550030u &&
              info.rhiSubCbRva == 0x254A3D0u && info.rhiIntCbRva == 0x254A120u &&
              info.reserveLeaRva == 0xDD3319u && info.reserveThunkRva == 0xDBB970u && info.reserveBodyRva == 0xDB82D0u,
          "threadcaches: thread lifecycle RVAs match build 19115871 (OblivionThread, FD3D12Thread, Reserve Workers)");

    // Cross-check with HelperThreadCaches (if already discovered) and verify zero overlap with Binned2Unlock / AsyncWorkWait.
    {
        HelperCachesInfoOut hi{};
        const bool helperOk = !HelperThreadCachesInfo(&hi) ||
                              (hi.setup == game.base + info.binned2SetupRva &&
                               hi.slot == reinterpret_cast<uint32_t*>(game.base + info.tlsSlotRva));
        // Patched addresses: .rdata slots 0x7D7DA40, 0x7261C00 and .text 4B [0xDD331C, 0xDD3320)
        const uint32_t resPatchBegin = info.reserveLeaRva + 3;
        const uint32_t resPatchEnd = resPatchBegin + 4;
        const auto disjointFrom = [&](uint32_t b, uint32_t len) {
            return resPatchEnd <= b || (b + len) <= resPatchBegin;
        };
        const bool noOverlap = disjointFrom(0xE0CBCAu, 30) && disjointFrom(0xE0C15Bu, 9) &&
                               disjointFrom(0xE0AB40u, 45) && disjointFrom(0xDF1B6Bu, 21) &&
                               disjointFrom(0xDBB620u, 0x300) && disjointFrom(0xE5969Eu, 5) &&
                               disjointFrom(0xDD66B0u, 0x600);
        Check(helperOk && noOverlap,
              "threadcaches: agrees with HelperThreadCaches and has zero byte/slot overlap with Binned2Unlock, AsyncWorkNoBusyWait, TaskWaitDeadlockGuard");
    }

    // Fail-closed discovery on bogus/empty GameModule.
    {
        GameModule bad{};
        EngineThreadCachesInfo badInfo{};
        const char* badWhy = nullptr;
        Check(!EngineThreadCachesDiscover(bad, &badInfo, &badWhy) && badWhy != nullptr,
              "threadcaches: discovery fails closed on invalid GameModule");
    }

    // 2. Late-load refusal & clean startup install on mapped shipping PE.
    void** const obSlot = reinterpret_cast<void**>(game.base + info.oblivionRunSlotRva);
    void** const d3dSlot = reinterpret_cast<void**>(game.base + info.d3d12RunSlotRva);
    uint8_t* const resLea = game.base + info.reserveLeaRva;
    void* const origObPtr = *obSlot;
    void* const origD3dPtr = *d3dSlot;
    uint8_t origResLeaBytes[7] = {};
    memcpy(origResLeaBytes, resLea, 7);
    uint8_t origObBody[16] = {}, origD3dBody[16] = {}, origResThunk[5] = {}, origResBody[16] = {};
    memcpy(origObBody, game.base + info.oblivionRunRva, sizeof origObBody);
    memcpy(origD3dBody, game.base + info.d3d12RunRva, sizeof origD3dBody);
    memcpy(origResThunk, game.base + info.reserveThunkRva, sizeof origResThunk);
    memcpy(origResBody, game.base + info.reserveBodyRva, sizeof origResBody);

    {
        const LoadStage savedStage = CurrentLoadStage();
        const bool refusedFalse = !InstallEngineThreadCaches(false);
        SetLoadStage(LoadStage::Late);
        const bool refusedLate = !InstallEngineThreadCaches(true);
        SetLoadStage(savedStage);
        const bool untouched = (*obSlot == origObPtr) && (*d3dSlot == origD3dPtr) &&
                               (memcmp(resLea, origResLeaBytes, 7) == 0) && !EngineThreadCachesInstalled();
        Check(refusedFalse && refusedLate && untouched,
              "threadcaches: refuses late load (beforeGameCode=false and LoadStage::Late) with zero writes");
    }

    // Install at startup stage (InDllMain / BeforeWinMain).
    {
        const bool ok1 = InstallEngineThreadCaches(true);
        void* const relay1 = EngineThreadCachesTestRelay();
        const bool ok2 = InstallEngineThreadCaches(true);  // idempotent
        void* const relay2 = EngineThreadCachesTestRelay();

        uint8_t* const leaTarget = RipTarget(resLea, 3, 7);
        MEMORY_BASIC_INFORMATION mbi{};
        const bool relayRx = relay1 && VirtualQuery(relay1, &mbi, sizeof mbi) &&
                             mbi.State == MEM_COMMIT && mbi.Protect == PAGE_EXECUTE_READ && IsOwnCode(relay1);
        void* relayDest = nullptr;
        bool relayBytesOk = false;
        if (relay1) {
            const auto* const rb = static_cast<const uint8_t*>(relay1);
            memcpy(&relayDest, rb + 6, sizeof relayDest);
            relayBytesOk = rb[0] == 0xFF && rb[1] == 0x25 && rb[2] == 0 && rb[3] == 0 && rb[4] == 0 && rb[5] == 0 &&
                           relayDest == EngineThreadCachesTestReserveHook();
        }
        const bool bodiesUntouched = memcmp(game.base + info.oblivionRunRva, origObBody, sizeof origObBody) == 0 &&
                                     memcmp(game.base + info.d3d12RunRva, origD3dBody, sizeof origD3dBody) == 0 &&
                                     memcmp(game.base + info.reserveThunkRva, origResThunk, sizeof origResThunk) == 0 &&
                                     memcmp(game.base + info.reserveBodyRva, origResBody, sizeof origResBody) == 0;

        Check(ok1 && ok2 && EngineThreadCachesInstalled() && relay1 != nullptr && relay1 == relay2 &&
                  *obSlot == EngineThreadCachesTestOblivionHook() &&
                  *d3dSlot == EngineThreadCachesTestD3d12Hook() &&
                  leaTarget == relay1 && relayRx && relayBytesOk && bodiesUntouched &&
                  ForeignHooksMet() == hooksBefore,
              "threadcaches: startup install patches 2 vtable slots + 4-byte LEA -> RX relay, leaves all 4 bodies untouched, idempotent, 0 [hook] collisions");
    }

    // 3. Multi-site rollback hardening (all 7 failure/partial-write/incomplete-rollback cases).
    {
        const uint32_t rbMask = EngineThreadCachesTestRollbackHardening();
        Check(rbMask == 0u,
              "threadcaches rollback: all 7 cases pass (RX fail, rel32 overflow, Site 0/1/2 fail + partial write memcmp restore, incomplete rollback keeps relay & originals alive)");
    }

    // 4. Fake GMalloc + real Win32 TlsAlloc lifecycle tests through real wrappers AND real RX relay!
    {
        const DWORD slot = TlsAlloc();
        Check(slot != TLS_OUT_OF_INDEXES && slot != 0, "threadcaches: allocated real Win32 TLS slot for unit tests");
        if (slot != TLS_OUT_OF_INDEXES && slot != 0) {
            TlsSetValue(slot, nullptr);
            g_ctx.tlsSlot = static_cast<uint32_t>(slot);
            memset(g_ctx.mallocVtable, 0, sizeof g_ctx.mallocVtable);
            g_ctx.mallocVtable[0x68 / sizeof(void*)] = reinterpret_cast<void*>(&FakeSetupTls);
            g_ctx.mallocVtable[0x70 / sizeof(void*)] = reinterpret_cast<void*>(&FakeClearTls);
            g_ctx.mallocObj.vtable = g_ctx.mallocVtable;
            g_ctx.gMalloc = &g_ctx.mallocObj;
            g_ctx.sentinelPtr = &g_preExistingSentinel;

            using ObFn = uint32_t (*)(void*);
            using D3dFn = uint32_t (*)(void*);
            using ResFn = void (*)(void*);
            const auto obHook = reinterpret_cast<ObFn>(EngineThreadCachesTestOblivionHook());
            const auto d3dHook = reinterpret_cast<D3dFn>(EngineThreadCachesTestD3d12Hook());
            // Exercise the ACTUAL allocated PAGE_EXECUTE_READ near relay for Reserve Workers!
            const auto resRelay = reinterpret_cast<ResFn>(EngineThreadCachesTestRelay());

            EngineThreadCachesTestBeginFake(&g_ctx.gMalloc, &g_ctx.tlsSlot, &FakeOblivionRun, &FakeD3d12Run,
                                            &FakeReserveRun, &g_fakeSubTag, &g_fakeIntTag);

            // (a) Normal lifecycle on all 4 thread classes + LastError preservation + return-value preservation.
            {
                ResetMockCounters();
                FakeD3d12ThreadObj subObj{nullptr, nullptr, &g_fakeSubTag};
                FakeD3d12ThreadObj intObj{nullptr, nullptr, &g_fakeIntTag};

                SetLastError(0x13579u);
                const uint32_t rOb = obHook(nullptr);
                const DWORD errAfterOb = GetLastError();
                const bool obAfter = TlsGetValue(slot) == nullptr;

                const uint32_t rSub = d3dHook(&subObj);
                const bool subAfter = TlsGetValue(slot) == nullptr;

                const uint32_t rInt = d3dHook(&intObj);
                const bool intAfter = TlsGetValue(slot) == nullptr;

                resRelay(nullptr);
                const bool resAfter = TlsGetValue(slot) == nullptr;

                EngineThreadCachesStats st{};
                EngineThreadCachesGetStats(&st);
                Check(rOb == 0x11223344u && errAfterOb == 0x13579u && rSub == 0x55667788u && rInt == 0x55667788u &&
                          obAfter && subAfter && intAfter && resAfter &&
                          g_ctx.setupCalls.load() == 4 && g_ctx.clearCalls.load() == 4 &&
                          g_ctx.bodyCalls.load() == 4 && g_ctx.sawCacheInBody.load() == 4 &&
                          g_ctx.badSelfPtrs.load() == 0 && g_ctx.badClearWhenNull.load() == 0 &&
                          st.oblivionInit == 1 && st.oblivionClean == 1 &&
                          st.rhiSubInit == 1 && st.rhiSubClean == 1 &&
                          st.rhiIntInit == 1 && st.rhiIntClean == 1 &&
                          st.reserveInit == 1 && st.reserveClean == 1 &&
                          st.alreadyHadCache == 0 && st.skippedUnavailable == 0,
                      "threadcaches lifecycle: Setup once on entry, live cache in body, Clear once on exit for OblivionThread + RHISubmission + RHIInterrupt + ReserveWorker (via real RX relay)");
            }

            // (b) Pre-existing TLS cache untouched (never redundantly Setup, NEVER cleared on exit!).
            {
                ResetMockCounters();
                TlsSetValue(slot, &g_preExistingSentinel);
                FakeD3d12ThreadObj subObj{nullptr, nullptr, &g_fakeSubTag};

                const uint32_t r1 = obHook(nullptr);
                const bool keep1 = TlsGetValue(slot) == &g_preExistingSentinel;
                const uint32_t r2 = d3dHook(&subObj);
                const bool keep2 = TlsGetValue(slot) == &g_preExistingSentinel;
                resRelay(nullptr);
                const bool keep3 = TlsGetValue(slot) == &g_preExistingSentinel;
                TlsSetValue(slot, nullptr);

                EngineThreadCachesStats st{};
                EngineThreadCachesGetStats(&st);
                Check(r1 == 0x11223344u && r2 == 0x55667788u && keep1 && keep2 && keep3 &&
                          g_ctx.setupCalls.load() == 0 && g_ctx.clearCalls.load() == 0 &&
                          g_ctx.sawSentinelInBody.load() == 3 && st.alreadyHadCache == 3 &&
                          st.oblivionInit == 0 && st.rhiSubInit == 0 && st.reserveInit == 0,
                      "threadcaches pre-existing cache: Setup/Clear skipped, original TLS value untouched across all 3 hooks");
            }

            // (c) Exception exit: BOTH C++ throw AND Win32 SEH RaiseException run Clear cleanly in __finally!
            {
                ResetMockCounters();
                g_ctx.throwCppInBody = true;
                int caughtCpp = 0;
                FakeD3d12ThreadObj subObj{nullptr, nullptr, &g_fakeSubTag};
                try { (void)obHook(nullptr); } catch (const std::runtime_error&) { ++caughtCpp; }
                const bool cppCleared1 = TlsGetValue(slot) == nullptr;
                try { (void)d3dHook(&subObj); } catch (const std::runtime_error&) { ++caughtCpp; }
                const bool cppCleared2 = TlsGetValue(slot) == nullptr;
                try { resRelay(nullptr); } catch (const std::runtime_error&) { ++caughtCpp; }
                const bool cppCleared3 = TlsGetValue(slot) == nullptr;

                g_ctx.throwCppInBody = false;
                g_ctx.raiseSehInBody = true;
                DWORD code1 = 0, code2 = 0, code3 = 0;
                const bool seh1 = InvokeU32WithSehCatch(obHook, nullptr, &code1) && TlsGetValue(slot) == nullptr;
                const bool seh2 = InvokeU32WithSehCatch(d3dHook, &subObj, &code2) && TlsGetValue(slot) == nullptr;
                const bool seh3 = InvokeWithSehCatch(resRelay, nullptr, &code3) && TlsGetValue(slot) == nullptr;
                g_ctx.raiseSehInBody = false;

                EngineThreadCachesStats st{};
                EngineThreadCachesGetStats(&st);
                Check(caughtCpp == 3 && cppCleared1 && cppCleared2 && cppCleared3 &&
                          seh1 && code1 == 0xE0001234u && seh2 && code2 == 0xE0001235u && seh3 && code3 == 0xE0001236u &&
                          g_ctx.setupCalls.load() == 6 && g_ctx.clearCalls.load() == 6 &&
                          g_ctx.sawCacheInBody.load() == 6 && st.oblivionClean == 2 &&
                          st.rhiSubClean == 2 && st.reserveClean == 2,
                      "threadcaches exception unwind: Clear runs cleanly on BOTH C++ throw and Win32 SEH RaiseException across all 3 hooks");
            }

            // (d) Disabled toggle, live disable mid-run, null GMalloc, zero slot, Setup no-op, and process teardown!
            {
                // Disabled -> pass-through
                ResetMockCounters();
                SetEngineThreadCaches(false);
                (void)obHook(nullptr);
                resRelay(nullptr);
                const bool offOk = g_ctx.setupCalls.load() == 0 && g_ctx.clearCalls.load() == 0 &&
                                   g_ctx.sawNullInBody.load() == 2 && TlsGetValue(slot) == nullptr;

                // Live disable mid-run -> thread that created cache while enabled STILL cleans up on exit!
                SetEngineThreadCaches(true);
                ResetMockCounters();
                g_ctx.disableMidRun = true;
                (void)obHook(nullptr);
                const bool midDisableOk = g_ctx.setupCalls.load() == 1 && g_ctx.clearCalls.load() == 1 &&
                                          g_ctx.sawCacheInBody.load() == 1 && TlsGetValue(slot) == nullptr;
                SetEngineThreadCaches(true);

                // Null GMalloc -> skipped safely
                ResetMockCounters();
                g_ctx.gMalloc = nullptr;
                (void)obHook(nullptr);
                EngineThreadCachesStats stNull{};
                EngineThreadCachesGetStats(&stNull);
                const bool nullMallocOk = g_ctx.setupCalls.load() == 0 && g_ctx.clearCalls.load() == 0 &&
                                          g_ctx.sawNullInBody.load() == 1 && stNull.skippedUnavailable == 1;
                g_ctx.gMalloc = &g_ctx.mallocObj;

                // Zero TLS slot -> skipped safely (never touches TLS slot 0)
                ResetMockCounters();
                const uint32_t savedSlotVal = g_ctx.tlsSlot;
                g_ctx.tlsSlot = 0;
                resRelay(nullptr);
                EngineThreadCachesStats stZero{};
                EngineThreadCachesGetStats(&stZero);
                const bool zeroSlotOk = g_ctx.setupCalls.load() == 0 && g_ctx.clearCalls.load() == 0 &&
                                        stZero.skippedUnavailable == 1;
                g_ctx.tlsSlot = savedSlotVal;

                // Setup no-op (leaves TLS null) -> Clear NOT called on exit
                ResetMockCounters();
                g_ctx.setupNoOp = true;
                (void)obHook(nullptr);
                EngineThreadCachesStats stNoOp{};
                EngineThreadCachesGetStats(&stNoOp);
                const bool setupNoOpOk = g_ctx.setupCalls.load() == 1 && g_ctx.clearCalls.load() == 0 &&
                                         stNoOp.oblivionInit == 0 && stNoOp.skippedUnavailable == 1;

                // Process detaching mid-run -> Clear SKIPPED safely on exit (no call into tearing-down GMalloc!)
                ResetMockCounters();
                g_ctx.detachMidRun = true;
                (void)obHook(nullptr);
                EngineThreadCachesStats stDetach{};
                EngineThreadCachesGetStats(&stDetach);
                const bool hadCacheLeft = TlsGetValue(slot) != nullptr;
                TlsSetValue(slot, nullptr);  // clean up test thread TLS slot
                EngineThreadCachesTestSetDetaching(false);
                const bool detachOk = g_ctx.setupCalls.load() == 1 && g_ctx.clearCalls.load() == 0 &&
                                      hadCacheLeft && stDetach.skippedDetaching == 1;

                Check(offOk && midDisableOk && nullMallocOk && zeroSlotOk && setupNoOpOk && detachOk,
                      "threadcaches guards: disabled pass-through, live mid-run disable still cleans, null GMalloc, zero slot, Setup no-op, and process-detach skip");
            }

            // (e) Concurrent 17-thread x 3-round stress (14 Reserve Workers + OblivionThread + RHISubmission + RHIInterrupt).
            {
                EngineThreadCachesTestBeginFake(&g_ctx.gMalloc, &g_ctx.tlsSlot, &FakeOblivionConcurrent,
                                                &FakeD3d12Concurrent, &FakeReserveConcurrent, &g_fakeSubTag, &g_fakeIntTag);
                ResetMockCounters();

                constexpr int kReserve = 14;
                constexpr int kThreads = kReserve + 3;  // 14 Reserve + 1 Oblivion + 1 RhiSub + 1 RhiInt = 17
                constexpr int kRounds = 3;
                std::atomic<uint64_t> leakedAfterExit{0};
                std::atomic<uint64_t> badRet{0};
                FakeD3d12ThreadObj subObj{nullptr, nullptr, &g_fakeSubTag};
                FakeD3d12ThreadObj intObj{nullptr, nullptr, &g_fakeIntTag};

                for (int round = 0; round < kRounds; ++round) {
                    g_ctx.entered.store(0, std::memory_order_relaxed);
                    g_ctx.releaseBarrier.store(false, std::memory_order_release);

                    std::vector<std::thread> threads;
                    threads.reserve(kThreads);
                    threads.emplace_back([&] {
                        if (obHook(nullptr) != 7u) badRet.fetch_add(1, std::memory_order_relaxed);
                        if (TlsGetValue(slot) != nullptr) leakedAfterExit.fetch_add(1, std::memory_order_relaxed);
                    });
                    threads.emplace_back([&] {
                        if (d3dHook(&subObj) != 9u) badRet.fetch_add(1, std::memory_order_relaxed);
                        if (TlsGetValue(slot) != nullptr) leakedAfterExit.fetch_add(1, std::memory_order_relaxed);
                    });
                    threads.emplace_back([&] {
                        if (d3dHook(&intObj) != 9u) badRet.fetch_add(1, std::memory_order_relaxed);
                        if (TlsGetValue(slot) != nullptr) leakedAfterExit.fetch_add(1, std::memory_order_relaxed);
                    });
                    for (int r = 0; r < kReserve; ++r) {
                        threads.emplace_back([&] {
                            resRelay(nullptr);
                            if (TlsGetValue(slot) != nullptr) leakedAfterExit.fetch_add(1, std::memory_order_relaxed);
                        });
                    }
                    while (g_ctx.entered.load(std::memory_order_acquire) < kThreads) Sleep(0);
                    g_ctx.releaseBarrier.store(true, std::memory_order_release);
                    for (std::thread& t : threads) t.join();
                }

                EngineThreadCachesStats st{};
                EngineThreadCachesGetStats(&st);
                LogEngineThreadCachesStats();

                Check(g_ctx.setupCalls.load() == kThreads * kRounds && g_ctx.clearCalls.load() == kThreads * kRounds &&
                          g_ctx.sawCacheInBody.load() == kThreads * kRounds && g_ctx.badSelfPtrs.load() == 0 &&
                          g_ctx.badClearWhenNull.load() == 0 && leakedAfterExit.load() == 0 && badRet.load() == 0 &&
                          st.oblivionInit == kRounds && st.oblivionClean == kRounds &&
                          st.reserveInit == kReserve * kRounds && st.reserveClean == kReserve * kRounds &&
                          st.rhiSubInit == kRounds && st.rhiSubClean == kRounds &&
                          st.rhiIntInit == kRounds && st.rhiIntClean == kRounds,
                      "threadcaches concurrency: 17 threads (14 Reserve + Oblivion + RhiSub + RhiInt) x 3 rounds = 51/51 clean Setup+Clear lifecycles, 0 leaks");
            }

            EngineThreadCachesTestEndFake();
            TlsFree(slot);
        }
    }
}

}  // namespace engine_thread_caches
