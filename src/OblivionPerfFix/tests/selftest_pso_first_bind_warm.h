// PsoFirstBindWarm self-test (Native D3D12 Scratch-List Pipeline Pre-Materialization).
// - Verifies PE identity + all 6 CreatePipelineState RVAs & bytes (FF 90 78 01 00 00) on the mapped shipping PE
// - Verifies late-load refusal, startup install (6/6 sites -> E8 rel32 90 -> RX relay), and zero [hook] collisions
// - Verifies real Win32 module provenance classifier + real dxgi.dll vtable rejection
// - Verifies single THREAD_PRIORITY_BELOW_NORMAL worker thread, exact Reset->Reset->SetPipelineState->Close sequence
//   (NEVER CreateCommandQueue / ExecuteCommandLists), and exact COM refcount balance (0 leaks) across:
//   1. Multi-producer concurrent enqueue through the real RX relay stub
//   2. Real 4096-slot queue-full overflow (64 excess drops with 0 leaked refs)
//   3. Device change (dev1 -> dev2) releasing old list->alloc->dev in reverse order + idle release
//   4. Device removed (DXGI_ERROR_DEVICE_REMOVED) fail-closed disable + queue drain
//   5. dxgi.dll proxy rejection (both device vtable and command list vtable) fail-closed disable + queue drain
//   6. MemoryRelief pause/drain/resume + clean ShutdownPsoFirstBindWarm(false) drain + loader-lock exit path
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace opf {
bool ShutdownPsoFirstBindWarmForTest(uint32_t timeoutMs);
void PsoFirstBindWarmTestSetAllVerifiers(int (*verifyDev)(void* dev, char* modOut, size_t modCap),
                                         int (*verifyAlloc)(void* alloc, char* modOut, size_t modCap),
                                         int (*verifyList)(void* list, char* modOut, size_t modCap),
                                         int (*verifyPso)(void* pso, char* modOut, size_t modCap));
int PsoFirstBindWarmTestCheckRealVtableKind(void* comObj, int kind, char* modOut, size_t modCap);
void PsoFirstBindWarmTestSetInstallHooks(bool (*pinOverride)(),
                                         bool (*siteWrite)(void* at, std::span<const uint8_t> bytes),
                                         BOOL (*freeRelay)(void* base));
void* PsoFirstBindWarmTestLastKeptRelay();
void PsoFirstBindWarmTestSetPriorityFn(BOOL(WINAPI* fn)(HANDLE, int));
uint64_t PsoFirstBindWarmTestPriorityFailures();
}  // namespace opf

namespace pso_first_bind_warm {

enum EventKind : uint8_t {
    kEvAllocReset = 1,
    kEvListReset = 2,
    kEvSetPso = 3,
    kEvListClose = 4,
    kEvListRelease0 = 5,
    kEvAllocRelease0 = 6,
    kEvDevReleaseToTest = 7,
};

struct EventRec {
    EventKind kind;
    const void* obj;
    const void* arg;
};

struct MockDevice;
struct MockAlloc;
struct MockList;
struct MockPso;

static std::atomic<uint64_t> g_unexpectedCalls{0};

static HRESULT WINAPI TrapComSlot(void*)
{
    g_unexpectedCalls.fetch_add(1, std::memory_order_relaxed);
    return E_UNEXPECTED;
}

static void FillTrapVtable(void** vt, size_t n)
{
    for (size_t i = 0; i < n; ++i) vt[i] = reinterpret_cast<void*>(&TrapComSlot);
}

struct MockAlloc {
    void** vtable;
    std::atomic<LONG> ref{1};
    MockDevice* owner = nullptr;
    std::atomic<uint32_t> resetCalls{0};
    std::atomic<uint32_t> releaseCalls{0};
    bool failReset = false;
    bool sehReset = false;
    bool sehRelease = false;
};

struct MockList {
    void** vtable;
    std::atomic<LONG> ref{1};
    MockDevice* owner = nullptr;
    MockAlloc* expectedAlloc = nullptr;
    std::atomic<uint32_t> resetCalls{0};
    std::atomic<uint32_t> setPsoCalls{0};
    std::atomic<uint32_t> closeCalls{0};
    std::atomic<uint32_t> releaseCalls{0};
    std::atomic<bool> isOpen{true};  // newly created D3D12 command list starts open until initial Close
    std::atomic<DWORD> lastWorkerTid{0};
    std::atomic<int> lastWorkerPri{0};
    std::atomic<bool> multiWorkerTid{false};
    std::atomic<bool> badStateTransition{false};
    bool failReset = false;
    bool failClose = false;
    bool sehFirstClose = false;
    bool sehSetPso = false;
    bool sehRelease = false;
};

struct MockPso {
    void** vtable;
    std::atomic<LONG> ref{1};
    MockDevice* dev = nullptr;
    std::atomic<uint32_t> addRefs{0};
    std::atomic<uint32_t> releases{0};
    std::atomic<uint32_t> binds{0};
};

struct MockDevice {
    void** vtable;
    std::atomic<LONG> ref{1};
    std::atomic<HRESULT> removedReason{S_OK};
    std::atomic<uint32_t> allocsCreated{0};
    std::atomic<uint32_t> listsCreated{0};
    std::atomic<uint32_t> createPsoCalls{0};
    std::atomic<uint32_t> releaseCalls{0};
    std::atomic<bool> sehNextRelease{false};
    std::atomic<bool> sehAllReleases{false};
    bool failCreatePso = false;
    bool sehCreateAlloc = false;
    bool sehCreateList = false;
    bool initListSehFirstClose = false;
    bool initListSehSetPso = false;
    bool initListSehRelease = false;
    bool initAllocSehRelease = false;
    MockPso* nextCreatePsoOut = nullptr;

    MockAlloc allocStorage{};
    MockList listStorage{};
    MockAlloc* lastAlloc = nullptr;
    MockList* lastList = nullptr;

    bool recordEvents = false;
    std::mutex evLock;
    std::vector<EventRec> events;

    void PushEvent(EventKind k, const void* obj, const void* arg = nullptr)
    {
        if (!recordEvents) return;
        std::lock_guard<std::mutex> g(evLock);
        events.push_back(EventRec{k, obj, arg});
    }
};

static void* g_psoVt[16];
static void* g_allocVt[16];
static void* g_altAllocVt[16];
static void* g_listVt[64];
static void* g_devVt[64];

// ---- MockPso COM methods ----
static HRESULT WINAPI MockPsoQI(void*, const GUID*, void**) { return E_NOINTERFACE; }
static ULONG WINAPI MockPsoAddRef(void* self)
{
    auto* p = static_cast<MockPso*>(self);
    p->addRefs.fetch_add(1, std::memory_order_relaxed);
    return static_cast<ULONG>(p->ref.fetch_add(1, std::memory_order_acq_rel) + 1);
}
static ULONG WINAPI MockPsoRelease(void* self)
{
    auto* p = static_cast<MockPso*>(self);
    p->releases.fetch_add(1, std::memory_order_relaxed);
    return static_cast<ULONG>(p->ref.fetch_sub(1, std::memory_order_acq_rel) - 1);
}
static HRESULT WINAPI MockPsoGetDevice(void* self, const GUID* riid, void** ppDev)
{
    auto* p = static_cast<MockPso*>(self);
    if (!ppDev || !p->dev || !riid || memcmp(riid, &__uuidof(ID3D12Device), sizeof(GUID)) != 0) return E_INVALIDARG;
    p->dev->ref.fetch_add(1, std::memory_order_acq_rel);
    *ppDev = p->dev;
    return S_OK;
}

// ---- MockAlloc COM methods ----
static HRESULT WINAPI MockAllocQI(void*, const GUID*, void**) { return E_NOINTERFACE; }
static ULONG WINAPI MockAllocAddRef(void* self)
{
    return static_cast<ULONG>(static_cast<MockAlloc*>(self)->ref.fetch_add(1, std::memory_order_acq_rel) + 1);
}
static ULONG WINAPI MockAllocRelease(void* self)
{
    auto* a = static_cast<MockAlloc*>(self);
    a->releaseCalls.fetch_add(1, std::memory_order_relaxed);
    if (a->sehRelease) RaiseException(0xE0000001u, 0, 0, nullptr);
    const LONG r = a->ref.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 0 && a->owner) a->owner->PushEvent(kEvAllocRelease0, a);
    return static_cast<ULONG>(r);
}
static HRESULT WINAPI MockAllocGetDevice(void* self, const GUID* riid, void** ppDev)
{
    auto* a = static_cast<MockAlloc*>(self);
    if (!ppDev || !a->owner || !riid || memcmp(riid, &__uuidof(ID3D12Device), sizeof(GUID)) != 0) return E_INVALIDARG;
    a->owner->ref.fetch_add(1, std::memory_order_acq_rel);
    *ppDev = a->owner;
    return S_OK;
}
static HRESULT WINAPI MockAllocReset(void* self)
{
    auto* a = static_cast<MockAlloc*>(self);
    a->resetCalls.fetch_add(1, std::memory_order_relaxed);
    if (a->sehReset) RaiseException(0xE0000001u, 0, 0, nullptr);
    if (a->owner) a->owner->PushEvent(kEvAllocReset, a);
    return a->failReset ? E_FAIL : S_OK;
}

// ---- MockList COM methods ----
static HRESULT WINAPI MockListQI(void*, const GUID*, void**) { return E_NOINTERFACE; }
static ULONG WINAPI MockListAddRef(void* self)
{
    return static_cast<ULONG>(static_cast<MockList*>(self)->ref.fetch_add(1, std::memory_order_acq_rel) + 1);
}
static ULONG WINAPI MockListRelease(void* self)
{
    auto* l = static_cast<MockList*>(self);
    l->releaseCalls.fetch_add(1, std::memory_order_relaxed);
    if (l->sehRelease) RaiseException(0xE0000001u, 0, 0, nullptr);
    const LONG r = l->ref.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 0 && l->owner) l->owner->PushEvent(kEvListRelease0, l);
    return static_cast<ULONG>(r);
}
static HRESULT WINAPI MockListClose(void* self)
{
    auto* l = static_cast<MockList*>(self);
    const uint32_t callNum = l->closeCalls.fetch_add(1, std::memory_order_relaxed) + 1u;
    if (callNum == 1u && l->sehFirstClose) RaiseException(0xE0000001u, 0, 0, nullptr);
    if (!l->isOpen.exchange(false, std::memory_order_acq_rel)) l->badStateTransition.store(true, std::memory_order_relaxed);
    if (l->owner) l->owner->PushEvent(kEvListClose, l);
    return l->failClose ? E_FAIL : S_OK;
}
static HRESULT WINAPI MockListReset(void* self, ID3D12CommandAllocator* alloc, ID3D12PipelineState* initPso)
{
    auto* l = static_cast<MockList*>(self);
    l->resetCalls.fetch_add(1, std::memory_order_relaxed);
    if (l->isOpen.exchange(true, std::memory_order_acq_rel)) l->badStateTransition.store(true, std::memory_order_relaxed);
    if (reinterpret_cast<void*>(alloc) != l->expectedAlloc || initPso != nullptr)
        l->badStateTransition.store(true, std::memory_order_relaxed);
    if (l->owner) l->owner->PushEvent(kEvListReset, l, alloc);
    return l->failReset ? E_FAIL : S_OK;
}
static void WINAPI MockListSetPso(void* self, ID3D12PipelineState* pso)
{
    auto* l = static_cast<MockList*>(self);
    if (l->sehSetPso) RaiseException(0xE0000001u, 0, 0, nullptr);
    auto* p = reinterpret_cast<MockPso*>(pso);
    if (!l->isOpen.load(std::memory_order_acquire)) l->badStateTransition.store(true, std::memory_order_relaxed);
    if (!p || p->ref.load(std::memory_order_acquire) <= 0) l->badStateTransition.store(true, std::memory_order_relaxed);
    const DWORD tid = GetCurrentThreadId();
    DWORD prevTid = 0;
    if (!l->lastWorkerTid.compare_exchange_strong(prevTid, tid, std::memory_order_acq_rel) && prevTid != tid)
        l->multiWorkerTid.store(true, std::memory_order_relaxed);
    l->lastWorkerPri.store(GetThreadPriority(GetCurrentThread()), std::memory_order_relaxed);
    l->setPsoCalls.fetch_add(1, std::memory_order_relaxed);
    if (p) p->binds.fetch_add(1, std::memory_order_relaxed);
    if (l->owner) l->owner->PushEvent(kEvSetPso, l, pso);
}

// ---- MockDevice COM methods ----
static HRESULT WINAPI MockDevQI(void*, const GUID*, void**) { return E_NOINTERFACE; }
static ULONG WINAPI MockDevAddRef(void* self)
{
    return static_cast<ULONG>(static_cast<MockDevice*>(self)->ref.fetch_add(1, std::memory_order_acq_rel) + 1);
}
static ULONG WINAPI MockDevRelease(void* self)
{
    auto* d = static_cast<MockDevice*>(self);
    d->releaseCalls.fetch_add(1, std::memory_order_relaxed);
    if (d->sehAllReleases.load(std::memory_order_acquire) ||
        d->sehNextRelease.exchange(false, std::memory_order_acq_rel)) {
        RaiseException(0xE0000001u, 0, 0, nullptr);
    }
    const LONG r = d->ref.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 1) d->PushEvent(kEvDevReleaseToTest, d);
    return static_cast<ULONG>(r);
}
static HRESULT WINAPI MockDevCreateAlloc(void* self, D3D12_COMMAND_LIST_TYPE type, const GUID* riid, void** ppAlloc)
{
    auto* d = static_cast<MockDevice*>(self);
    if (d->sehCreateAlloc) RaiseException(0xE0000001u, 0, 0, nullptr);
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT || !ppAlloc || !riid ||
        memcmp(riid, &__uuidof(ID3D12CommandAllocator), sizeof(GUID)) != 0)
        return E_INVALIDARG;
    d->allocsCreated.fetch_add(1, std::memory_order_relaxed);
    d->allocStorage.vtable = g_allocVt;
    d->allocStorage.ref.store(1, std::memory_order_release);
    d->allocStorage.owner = d;
    d->allocStorage.resetCalls.store(0, std::memory_order_relaxed);
    d->allocStorage.releaseCalls.store(0, std::memory_order_relaxed);
    d->allocStorage.failReset = false;
    d->allocStorage.sehReset = false;
    d->allocStorage.sehRelease = d->initAllocSehRelease;
    d->lastAlloc = &d->allocStorage;
    *ppAlloc = &d->allocStorage;
    return S_OK;
}
static HRESULT WINAPI MockDevCreateList(void* self, UINT nodeMask, D3D12_COMMAND_LIST_TYPE type,
                                        ID3D12CommandAllocator* alloc, ID3D12PipelineState* initPso,
                                        const GUID* riid, void** ppList)
{
    auto* d = static_cast<MockDevice*>(self);
    if (d->sehCreateList) RaiseException(0xE0000001u, 0, 0, nullptr);
    if (nodeMask != 0 || type != D3D12_COMMAND_LIST_TYPE_DIRECT || initPso != nullptr || !ppList || !riid ||
        memcmp(riid, &__uuidof(ID3D12GraphicsCommandList), sizeof(GUID)) != 0)
        return E_INVALIDARG;
    d->listsCreated.fetch_add(1, std::memory_order_relaxed);
    d->listStorage.vtable = g_listVt;
    d->listStorage.ref.store(1, std::memory_order_release);
    d->listStorage.owner = d;
    d->listStorage.expectedAlloc = reinterpret_cast<MockAlloc*>(alloc);
    d->listStorage.resetCalls.store(0, std::memory_order_relaxed);
    d->listStorage.setPsoCalls.store(0, std::memory_order_relaxed);
    d->listStorage.closeCalls.store(0, std::memory_order_relaxed);
    d->listStorage.releaseCalls.store(0, std::memory_order_relaxed);
    d->listStorage.isOpen.store(true, std::memory_order_release);
    d->listStorage.lastWorkerTid.store(0, std::memory_order_release);
    d->listStorage.lastWorkerPri.store(0, std::memory_order_release);
    d->listStorage.multiWorkerTid.store(false, std::memory_order_release);
    d->listStorage.badStateTransition.store(false, std::memory_order_release);
    d->listStorage.failReset = false;
    d->listStorage.failClose = false;
    d->listStorage.sehFirstClose = d->initListSehFirstClose;
    d->listStorage.sehSetPso = d->initListSehSetPso;
    d->listStorage.sehRelease = d->initListSehRelease;
    d->lastList = &d->listStorage;
    *ppList = &d->listStorage;
    return S_OK;
}
static HRESULT WINAPI MockDevGetRemovedReason(void* self)
{
    return static_cast<MockDevice*>(self)->removedReason.load(std::memory_order_acquire);
}
static HRESULT WINAPI MockDevCreatePipelineState(void* self, const void*, const GUID*, void** ppPso)
{
    auto* d = static_cast<MockDevice*>(self);
    d->createPsoCalls.fetch_add(1, std::memory_order_relaxed);
    if (d->failCreatePso || !ppPso) return E_OUTOFMEMORY;
    *ppPso = d->nextCreatePsoOut;
    return S_OK;
}

static void InitMockVtables()
{
    FillTrapVtable(g_psoVt, 16);
    g_psoVt[0] = reinterpret_cast<void*>(&MockPsoQI);
    g_psoVt[1] = reinterpret_cast<void*>(&MockPsoAddRef);
    g_psoVt[2] = reinterpret_cast<void*>(&MockPsoRelease);
    g_psoVt[7] = reinterpret_cast<void*>(&MockPsoGetDevice);

    FillTrapVtable(g_allocVt, 16);
    g_allocVt[0] = reinterpret_cast<void*>(&MockAllocQI);
    g_allocVt[1] = reinterpret_cast<void*>(&MockAllocAddRef);
    g_allocVt[2] = reinterpret_cast<void*>(&MockAllocRelease);
    g_allocVt[7] = reinterpret_cast<void*>(&MockAllocGetDevice);
    g_allocVt[8] = reinterpret_cast<void*>(&MockAllocReset);
    memcpy(g_altAllocVt, g_allocVt, sizeof g_allocVt);

    FillTrapVtable(g_listVt, 64);
    g_listVt[0] = reinterpret_cast<void*>(&MockListQI);
    g_listVt[1] = reinterpret_cast<void*>(&MockListAddRef);
    g_listVt[2] = reinterpret_cast<void*>(&MockListRelease);
    g_listVt[9] = reinterpret_cast<void*>(&MockListClose);
    g_listVt[10] = reinterpret_cast<void*>(&MockListReset);
    g_listVt[25] = reinterpret_cast<void*>(&MockListSetPso);

    FillTrapVtable(g_devVt, 64);
    g_devVt[0] = reinterpret_cast<void*>(&MockDevQI);
    g_devVt[1] = reinterpret_cast<void*>(&MockDevAddRef);
    g_devVt[2] = reinterpret_cast<void*>(&MockDevRelease);
    g_devVt[9] = reinterpret_cast<void*>(&MockDevCreateAlloc);
    g_devVt[12] = reinterpret_cast<void*>(&MockDevCreateList);
    g_devVt[37] = reinterpret_cast<void*>(&MockDevGetRemovedReason);
    g_devVt[0x178 / 8] = reinterpret_cast<void*>(&MockDevCreatePipelineState);
}

static void InitMockDevice(MockDevice& d, bool recordEv = false)
{
    d.vtable = g_devVt;
    d.ref.store(1, std::memory_order_release);
    d.removedReason.store(S_OK, std::memory_order_release);
    d.allocsCreated.store(0, std::memory_order_relaxed);
    d.listsCreated.store(0, std::memory_order_relaxed);
    d.createPsoCalls.store(0, std::memory_order_relaxed);
    d.releaseCalls.store(0, std::memory_order_relaxed);
    d.sehNextRelease.store(false, std::memory_order_release);
    d.sehAllReleases.store(false, std::memory_order_release);
    d.failCreatePso = false;
    d.sehCreateAlloc = false;
    d.sehCreateList = false;
    d.initListSehFirstClose = false;
    d.initListSehSetPso = false;
    d.initListSehRelease = false;
    d.initAllocSehRelease = false;
    d.nextCreatePsoOut = nullptr;
    d.lastAlloc = nullptr;
    d.lastList = nullptr;
    d.recordEvents = recordEv;
    d.events.clear();
}

static void InitMockPso(MockPso& p, MockDevice* dev)
{
    p.vtable = g_psoVt;
    p.ref.store(1, std::memory_order_release);
    p.dev = dev;
    p.addRefs.store(0, std::memory_order_relaxed);
    p.releases.store(0, std::memory_order_relaxed);
    p.binds.store(0, std::memory_order_relaxed);
}

static int VerifyNativeOk(void*, char* modOut, size_t modCap)
{
    if (modOut && modCap) snprintf(modOut, modCap, "D3D12Core.dll");
    return 0;
}

static int VerifyDxgiProxy(void*, char* modOut, size_t modCap)
{
    if (modOut && modCap) snprintf(modOut, modCap, "dxgi.dll");
    return 1;
}

static int VerifyNonNativeOverlay(void*, char* modOut, size_t modCap)
{
    if (modOut && modCap) snprintf(modOut, modCap, "SpecialK64.dll");
    return 2;
}

static int VerifyAltAllocDxgi(void* allocObj, char* modOut, size_t modCap)
{
    auto* a = static_cast<MockAlloc*>(allocObj);
    if (a && a->vtable == g_altAllocVt) {
        if (modOut && modCap) snprintf(modOut, modCap, "dxgi.dll");
        return 1;
    }
    if (modOut && modCap) snprintf(modOut, modCap, "D3D12Core.dll");
    return 0;
}

static bool PinFailOverride() { return false; }

static BOOL WINAPI FailSetThreadPriority(HANDLE, int)
{
    SetLastError(ERROR_ACCESS_DENIED);
    return FALSE;
}

struct RollbackHarness {
    size_t patchCalls = 0;
    size_t failPatchIdx = 2;
    bool partialCorruptOnFail = false;
    void* failRestoreAt = nullptr;
    size_t freeCalls = 0;
};
static RollbackHarness g_rb{};

static bool TestRollbackSiteWrite(void* at, std::span<const uint8_t> bytes)
{
    static constexpr uint8_t kOrig[6] = {0xFF, 0x90, 0x78, 0x01, 0x00, 0x00};
    const bool isRestore = (bytes.size() == 6 && memcmp(bytes.data(), kOrig, 6) == 0);
    if (isRestore) {
        if (at == g_rb.failRestoreAt) return false;
        return WriteCode(at, bytes);
    }
    const size_t idx = g_rb.patchCalls++;
    if (idx == g_rb.failPatchIdx) {
        if (g_rb.partialCorruptOnFail) {
            static constexpr uint8_t kPartial[2] = {0xE8, 0xCC};
            (void)WriteCode(at, kPartial);
        }
        return false;
    }
    return WriteCode(at, bytes);
}

static BOOL TestRollbackFreeRelay(void* base)
{
    ++g_rb.freeCalls;
    return FreeOwnCode(base);
}

static void Run(const GameModule& game)
{
    printf("\nPsoFirstBindWarm\n");
    InitMockVtables();
    g_unexpectedCalls.store(0, std::memory_order_relaxed);

    // 1. PE discovery & exact bytes (6 CreatePipelineState sites) + fail-closed checks
    static constexpr uint32_t kExpectedRvas[6] = {
        0x255BF9Bu, 0x255BFCDu, 0x255C143u, 0x255C179u, 0x255C222u, 0x255C258u
    };
    static constexpr uint8_t kExpectedCall[6] = {0xFF, 0x90, 0x78, 0x01, 0x00, 0x00};

    uint32_t discRvas[6]{};
    const char* why = "";
    const bool discOk = PsoFirstBindWarmTestDiscover(game, discRvas, &why);
    if (!discOk) printf(" (psowarm discover failed: %s)\n", why);
    bool rvasAndBytesMatch = discOk;
    for (size_t i = 0; i < 6 && rvasAndBytesMatch; ++i) {
        if (discRvas[i] != kExpectedRvas[i] || memcmp(game.base + discRvas[i], kExpectedCall, 6) != 0)
            rvasAndBytesMatch = false;
    }
    Check(rvasAndBytesMatch,
          "pso_first_bind_warm: all 6 CreatePipelineState RVAs (2 compute + 4 graphics) & FF 90 78 01 00 00 bytes verified on shipping PE");

    // Negative discovery: wrong PE timestamp/size must fail closed
    GameModule badPe = game;
    badPe.timeDateStamp = 0x12345678u;
    uint32_t dummyRvas[6]{};
    Check(!PsoFirstBindWarmTestDiscover(badPe, dummyRvas, &why),
          "pso_first_bind_warm: PE identity mismatch fails closed");

    // Late-load refusal
    Check(!InstallPsoFirstBindWarm(false),
          "pso_first_bind_warm: refuses late install after game code started");

    // Process-lifetime pin failure must abort InstallPsoFirstBindWarm BEFORE any EXE write
    {
        PsoFirstBindWarmTestSetInstallHooks(&PinFailOverride, nullptr, nullptr);
        const bool pinFailInst = InstallPsoFirstBindWarm(true);
        PsoFirstBindWarmTestSetInstallHooks(nullptr, nullptr, nullptr);
        bool untouched = true;
        for (size_t i = 0; i < 6; ++i)
            if (memcmp(game.base + kExpectedRvas[i], kExpectedCall, 6) != 0) untouched = false;
        Check(!pinFailInst && PsoFirstBindWarmTestRelay() == nullptr && untouched,
              "pso_first_bind_warm: failed process-lifetime module pin aborts install cleanly before writing any EXE bytes");
    }

    // Failed write (including partial failed write) + clean rollback vs failed restore keeping relay alive
    {
        // a: site 2 fails after partial write; rollback restores sites 0, 1, AND partially-written site 2 and frees relay
        g_rb = RollbackHarness{0, 2, true, nullptr, 0};
        PsoFirstBindWarmTestSetInstallHooks(nullptr, &TestRollbackSiteWrite, &TestRollbackFreeRelay);
        const bool rbCleanInst = InstallPsoFirstBindWarm(true);
        PsoFirstBindWarmTestSetInstallHooks(nullptr, nullptr, nullptr);
        bool allRestoredA = true;
        for (size_t i = 0; i < 6; ++i)
            if (memcmp(game.base + kExpectedRvas[i], kExpectedCall, 6) != 0) allRestoredA = false;
        Check(!rbCleanInst && g_rb.freeCalls == 1 && PsoFirstBindWarmTestLastKeptRelay() == nullptr &&
                  allRestoredA && LogContains("rolled back cleanly"),
              "pso_first_bind_warm: failed partial write restores all attempted sites byte-for-byte before freeing relay");

        // b: site 2 fails AND restoring site 0 fails -> relay MUST stay alive (MEM_COMMIT + RX) and report INCOMPLETE
        g_rb = RollbackHarness{0, 2, false, game.base + kExpectedRvas[0], 0};
        PsoFirstBindWarmTestSetInstallHooks(nullptr, &TestRollbackSiteWrite, &TestRollbackFreeRelay);
        const bool rbIncompInst = InstallPsoFirstBindWarm(true);
        PsoFirstBindWarmTestSetInstallHooks(nullptr, nullptr, nullptr);
        void* const keptRelay = PsoFirstBindWarmTestLastKeptRelay();
        MEMORY_BASIC_INFORMATION mbi{};
        const bool relayAliveRx = keptRelay != nullptr &&
                                  VirtualQuery(keptRelay, &mbi, sizeof mbi) != 0 &&
                                  mbi.State == MEM_COMMIT && mbi.Protect == PAGE_EXECUTE_READ;
        // Verify site 0 still targets keptRelay, sites 1..5 are restored, and calling keptRelay still safely forwards to stock
        const uint8_t* const s0 = game.base + kExpectedRvas[0];
        int32_t s0Rel = 0;
        memcpy(&s0Rel, s0 + 1, 4);
        bool s0StillPointsToRelay = (s0[0] == 0xE8 && s0[5] == 0x90 && (s0 + 5 + s0Rel) == keptRelay);
        bool s1to5Restored = true;
        for (size_t i = 1; i < 6; ++i)
            if (memcmp(game.base + kExpectedRvas[i], kExpectedCall, 6) != 0) s1to5Restored = false;

        bool keptRelayCallsStock = false;
        if (relayAliveRx) {
            MockDevice rbDev;
            InitMockDevice(rbDev);
            MockPso rbPso;
            InitMockPso(rbPso, &rbDev);
            rbDev.nextCreatePsoOut = &rbPso;
            using CreatePsoFn = HRESULT(WINAPI*)(void*, const void*, const GUID*, void**);
            void* outPso = nullptr;
            const HRESULT hr = reinterpret_cast<CreatePsoFn>(keptRelay)(&rbDev, nullptr, &__uuidof(ID3D12PipelineState), &outPso);
            keptRelayCallsStock = (hr == S_OK && outPso == &rbPso && rbPso.ref.load() == 1 && rbDev.createPsoCalls.load() == 1);
            MockPsoRelease(&rbPso);
        }
        Check(!rbIncompInst && g_rb.freeCalls == 0 && relayAliveRx && s0StillPointsToRelay && s1to5Restored &&
                  keptRelayCallsStock && LogContains("rollback INCOMPLETE"),
              "pso_first_bind_warm: failed write + failed restore keeps RX relay alive, forwards safely to stock, and reports incomplete rollback");

        // Restore site 0 in the mapped test image and release the test's kept-alive relay before the clean install test
        const bool restoredForRealInstall = WriteCode(game.base + kExpectedRvas[0], kExpectedCall) &&
                                            memcmp(game.base + kExpectedRvas[0], kExpectedCall, 6) == 0;
        if (keptRelay) FreeOwnCode(keptRelay);
        Check(restoredForRealInstall,
              "pso_first_bind_warm: test harness restored mapped EXE site 0 cleanly before real startup install");
    }

    // Startup install & zero [hook] collisions & exact patched E8 rel32 90 bytes
    const uint64_t hooksBefore = ForeignHooksMet();
    const bool instOk = InstallPsoFirstBindWarm(true);
    const uint64_t hooksAfter = ForeignHooksMet();
    const auto* const relay = static_cast<const uint8_t*>(PsoFirstBindWarmTestRelay());
    bool allPatchedOk = instOk && relay != nullptr &&
                        relay[0] == 0xFF && relay[1] == 0x25 && relay[2] == 0 && relay[3] == 0 && relay[4] == 0 && relay[5] == 0;
    for (size_t i = 0; i < 6 && allPatchedOk; ++i) {
        const uint8_t* const site = game.base + kExpectedRvas[i];
        int32_t rel32 = 0;
        memcpy(&rel32, site + 1, 4);
        if (site[0] != 0xE8 || site[5] != 0x90 || (site + 5 + rel32) != relay) allPatchedOk = false;
    }
    Check(allPatchedOk && hooksBefore == hooksAfter,
          "pso_first_bind_warm: startup install patches 6/6 sites (E8 rel32 90 -> RX relay) with zero [hook] collisions");

    // 2. Real Win32 module provenance classifier + real dxgi.dll vtable check
    {
        const bool clsOk =
            PsoFirstBindWarmTestClassifyModule(L"D3D12Core.dll") == 0 &&
            PsoFirstBindWarmTestClassifyModule(L"d3d12core.dll") == 0 &&
            PsoFirstBindWarmTestClassifyModule(L"d3d12.dll") == 0 &&
            PsoFirstBindWarmTestClassifyModule(L"dxgi.dll") == 1 &&
            PsoFirstBindWarmTestClassifyModule(L"DXGI.DLL") == 1 &&
            PsoFirstBindWarmTestClassifyModule(L"SpecialK64.dll") == 2 &&
            PsoFirstBindWarmTestClassifyModule(L"d3d12SDKLayers.dll") == 2 &&
            PsoFirstBindWarmTestClassifyModule(L"") == 2;
        Check(clsOk, "pso_first_bind_warm: module provenance classifier accepts D3D12Core/d3d12 and rejects dxgi/overlays");

        // Real vtable in selftest.exe must be rejected as non-native (2) across Device, List, Allocator, and PSO
        MockDevice probeDev;
        InitMockDevice(probeDev);
        MockAlloc probeAlloc{};
        probeAlloc.vtable = g_allocVt;
        MockPso probePso{};
        InitMockPso(probePso, &probeDev);
        char modName[128]{};
        const int selfRes = PsoFirstBindWarmTestCheckRealVtable(&probeDev, false, modName, sizeof modName);
        char allocMod[128]{}, psoMod[128]{};
        const int selfAllocRes = PsoFirstBindWarmTestCheckRealVtableKind(&probeAlloc, 2, allocMod, sizeof allocMod);
        const int selfPsoRes = PsoFirstBindWarmTestCheckRealVtableKind(&probePso, 3, psoMod, sizeof psoMod);
        Check(selfRes == 2 && modName[0] != '\0' && selfAllocRes == 2 && allocMod[0] != '\0' &&
                  selfPsoRes == 2 && psoMod[0] != '\0',
              "pso_first_bind_warm: real GetModuleHandleExW vtable check rejects non-D3D12 device, allocator, and PSO modules");

        // Real vtable pointing into System32 dxgi.dll must be classified specifically as DxgiProxy (1)
        HMODULE hDxgi = GetModuleHandleW(L"dxgi.dll");
        bool loadedDxgi = false;
        if (!hDxgi) {
            hDxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            loadedDxgi = (hDxgi != nullptr);
        }
        FARPROC dxgiFn = hDxgi ? GetProcAddress(hDxgi, "CreateDXGIFactory1") : nullptr;
        if (dxgiFn) {
            void* dxgiVt[64];
            for (size_t i = 0; i < 64; ++i) dxgiVt[i] = reinterpret_cast<void*>(dxgiFn);
            struct FakeCom { void** vt; } fakeDxgiObj{dxgiVt};
            char dxgiMod[128]{}, dxgiAllocMod[128]{}, dxgiPsoMod[128]{};
            const int dxgiDevRes = PsoFirstBindWarmTestCheckRealVtable(&fakeDxgiObj, false, dxgiMod, sizeof dxgiMod);
            const int dxgiListRes = PsoFirstBindWarmTestCheckRealVtable(&fakeDxgiObj, true, dxgiMod, sizeof dxgiMod);
            const int dxgiAllocRes = PsoFirstBindWarmTestCheckRealVtableKind(&fakeDxgiObj, 2, dxgiAllocMod, sizeof dxgiAllocMod);
            const int dxgiPsoRes = PsoFirstBindWarmTestCheckRealVtableKind(&fakeDxgiObj, 3, dxgiPsoMod, sizeof dxgiPsoMod);
            Check(dxgiDevRes == 1 && dxgiListRes == 1 && dxgiAllocRes == 1 && dxgiPsoRes == 1 &&
                      _stricmp(dxgiMod, "dxgi.dll") == 0 && _stricmp(dxgiAllocMod, "dxgi.dll") == 0 &&
                      _stricmp(dxgiPsoMod, "dxgi.dll") == 0,
                  "pso_first_bind_warm: real GetModuleHandleExW vtable check detects dxgi.dll on device, allocator, list, and PSO");
        }
        if (loadedDxgi) FreeLibrary(hDxgi);
    }

    // 3. Unit Test 1: Relay stub + single BELOW_NORMAL worker + exact Reset->Reset->SetPipelineState->Close + refcount == 0
    {
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
        MockDevice dev1;
        InitMockDevice(dev1, /*recordEv=*/true);

        // 3a. Verify AddRef happens BEFORE CreatePipelineState returns (while worker is held)
        PsoFirstBindWarmTestSetHold(true);
        MockPso p0;
        InitMockPso(p0, &dev1);
        dev1.nextCreatePsoOut = &p0;
        using CreatePsoFn = HRESULT(WINAPI*)(void*, const void*, const GUID*, void**);
        const auto callRelay = reinterpret_cast<CreatePsoFn>(PsoFirstBindWarmTestRelay());
        void* outPso = nullptr;
        const HRESULT hrOk = callRelay(&dev1, nullptr, &__uuidof(ID3D12PipelineState), &outPso);
        const LONG refAfterCreate = p0.ref.load(std::memory_order_acquire);
        // Caller releases its own ref before worker even starts -> queue must keep ref == 1!
        MockPsoRelease(&p0);
        const LONG refAfterCallerRelease = p0.ref.load(std::memory_order_acquire);
        // Wrong IID and failed CreatePipelineState must pass through without enqueuing
        MockPso pIgnored;
        InitMockPso(pIgnored, &dev1);
        dev1.nextCreatePsoOut = &pIgnored;
        void* outWrongIid = nullptr;
        const HRESULT hrWrongIid = callRelay(&dev1, nullptr, &__uuidof(ID3D12Device), &outWrongIid);
        dev1.failCreatePso = true;
        void* outFail = nullptr;
        const HRESULT hrFail = callRelay(&dev1, nullptr, &__uuidof(ID3D12PipelineState), &outFail);
        dev1.failCreatePso = false;

        PsoFirstBindWarmTestSetHold(false);
        const bool idle0 = PsoFirstBindWarmTestWaitIdle(5000);
        const LONG refAfterWarm = p0.ref.load(std::memory_order_acquire);

        // Verify exact event sequence for p0:
        // [0] initial ListClose (after CreateCommandList), [1] AllocReset, [2] ListReset, [3] SetPso(&p0), [4] ListClose
        bool seqOk = dev1.events.size() == 5 &&
                     dev1.events[0].kind == kEvListClose &&
                     dev1.events[1].kind == kEvAllocReset &&
                     dev1.events[2].kind == kEvListReset &&
                     dev1.events[3].kind == kEvSetPso && dev1.events[3].arg == &p0 &&
                     dev1.events[4].kind == kEvListClose;
        Check(hrOk == S_OK && outPso == &p0 && refAfterCreate == 2 && refAfterCallerRelease == 1 &&
                  idle0 && refAfterWarm == 0 && p0.binds.load() == 1 && seqOk &&
                  hrWrongIid == S_OK && pIgnored.ref.load() == 1 && pIgnored.binds.load() == 0 &&
                  hrFail == E_OUTOFMEMORY,
              "pso_first_bind_warm: relay AddRef before return, exact Reset->Reset->SetPipelineState->Close sequence, exact Release->0, non-PSO/failed calls ignored");

        // 3b. Concurrent 4-thread producer burst -> serialized to ONE BELOW_NORMAL worker thread, zero leaks
        dev1.recordEvents = false;
        constexpr int kThreads = 4;
        constexpr int kPerThread = 16;
        std::vector<MockPso> burst(kThreads * kPerThread);
        for (auto& p : burst) InitMockPso(p, &dev1);
        std::vector<std::thread> producers;
        for (int t = 0; t < kThreads; ++t) {
            producers.emplace_back([&, t]() {
                for (int k = 0; k < kPerThread; ++k) {
                    MockPso& p = burst[static_cast<size_t>(t * kPerThread + k)];
                    PsoFirstBindWarmTestEnqueue(&p);
                    MockPsoRelease(&p);  // caller releases immediately
                }
            });
        }
        for (auto& th : producers) th.join();
        const bool idleBurst = PsoFirstBindWarmTestWaitIdle(5000);
        bool allZeroAndBoundOnce = idleBurst;
        for (const auto& p : burst) {
            if (p.ref.load() != 0 || p.binds.load() != 1 || p.addRefs.load() != 1 || p.releases.load() != 2)
                allZeroAndBoundOnce = false;
        }
        PsoFirstBindWarmStats st{};
        PsoFirstBindWarmTestGetStats(&st);
        Check(allZeroAndBoundOnce &&
                  st.enqueued == 1 + kThreads * kPerThread &&
                  st.warmed == 1 + kThreads * kPerThread &&
                  st.errors == 0 &&
                  dev1.allocsCreated.load() == 1 && dev1.listsCreated.load() == 1 &&
                  dev1.lastList != nullptr &&
                  !dev1.lastList->multiWorkerTid.load() &&
                  dev1.lastList->lastWorkerPri.load() == THREAD_PRIORITY_BELOW_NORMAL &&
                  !dev1.lastList->badStateTransition.load() &&
                  g_unexpectedCalls.load() == 0,
              "pso_first_bind_warm: 4 concurrent producers serialized onto 1 BELOW_NORMAL worker, 1 alloc/list, NEVER ExecuteCommandLists, 0 leaked refs");
    }

    // 4. Unit Test 2: Real 4096-slot queue-full overflow drops cleanly without leaking refcounts
    {
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
        MockDevice dev;
        InitMockDevice(dev);

        PsoFirstBindWarmTestSetHold(true);
        constexpr size_t kCap = 4096;
        constexpr size_t kOverflow = 64;
        std::vector<MockPso> psos(kCap + kOverflow);
        for (auto& p : psos) InitMockPso(p, &dev);
        for (auto& p : psos) PsoFirstBindWarmTestEnqueue(&p);

        bool queuedRefsOk = true;
        for (size_t i = 0; i < kCap; ++i)
            if (psos[i].ref.load() != 2) queuedRefsOk = false;
        bool droppedRefsOk = true;
        for (size_t i = kCap; i < kCap + kOverflow; ++i)
            if (psos[i].ref.load() != 1) droppedRefsOk = false;

        PsoFirstBindWarmStats stHeld{};
        PsoFirstBindWarmTestGetStats(&stHeld);

        // Release caller's ref on all 4160 PSOs while worker is still held
        for (auto& p : psos) MockPsoRelease(&p);
        bool droppedNowZero = true;
        for (size_t i = kCap; i < kCap + kOverflow; ++i)
            if (psos[i].ref.load() != 0) droppedNowZero = false;

        PsoFirstBindWarmTestSetHold(false);
        const bool idle = PsoFirstBindWarmTestWaitIdle(10000);
        PsoFirstBindWarmStats stDone{};
        PsoFirstBindWarmTestGetStats(&stDone);

        bool allZeroAfter = idle;
        for (size_t i = 0; i < kCap; ++i)
            if (psos[i].ref.load() != 0 || psos[i].binds.load() != 1) allZeroAfter = false;
        for (size_t i = kCap; i < kCap + kOverflow; ++i)
            if (psos[i].ref.load() != 0 || psos[i].binds.load() != 0) allZeroAfter = false;

        Check(queuedRefsOk && droppedRefsOk && droppedNowZero &&
                  stHeld.enqueued == kCap && stHeld.droppedFull == kOverflow &&
                  stDone.warmed == kCap && stDone.droppedFull == kOverflow && stDone.errors == 0 &&
                  allZeroAfter,
              "pso_first_bind_warm: 4096-slot queue-full overflow drops 64 cleanly with 0 leaked refs and warms all 4096 queued");
    }

    // 5. Unit Test 3: Device change (dev1 -> dev2) releases old list->alloc->dev in reverse order + idle timeout release
    {
        PsoFirstBindWarmTestReset(true, /*idleReleaseMs=*/80);
        PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
        MockDevice dev1, dev2;
        InitMockDevice(dev1, /*recordEv=*/true);
        InitMockDevice(dev2, /*recordEv=*/true);

        MockPso a[4], b[4];
        for (int i = 0; i < 4; ++i) {
            InitMockPso(a[i], &dev1);
            PsoFirstBindWarmTestEnqueue(&a[i]);
            MockPsoRelease(&a[i]);
        }
        const bool idle1 = PsoFirstBindWarmTestWaitIdle(5000);
        const bool dev1Active = idle1 && dev1.ref.load() == 2 && dev1.lastAlloc && dev1.lastAlloc->ref.load() == 1 &&
                                dev1.lastList && dev1.lastList->ref.load() == 1;

        for (int i = 0; i < 4; ++i) {
            InitMockPso(b[i], &dev2);
            PsoFirstBindWarmTestEnqueue(&b[i]);
            MockPsoRelease(&b[i]);
        }
        const bool idle2 = PsoFirstBindWarmTestWaitIdle(5000);

        // Verify dev1 release order: ListRelease0 -> AllocRelease0 -> DevReleaseToTest
        bool revOrderOk = false;
        if (dev1.events.size() >= 3) {
            const size_t n = dev1.events.size();
            revOrderOk = dev1.events[n - 3].kind == kEvListRelease0 &&
                         dev1.events[n - 2].kind == kEvAllocRelease0 &&
                         dev1.events[n - 1].kind == kEvDevReleaseToTest;
        }
        PsoFirstBindWarmStats stMid{};
        PsoFirstBindWarmTestGetStats(&stMid);
        bool allZero = true;
        for (int i = 0; i < 4; ++i)
            if (a[i].ref.load() != 0 || a[i].binds.load() != 1 || b[i].ref.load() != 0 || b[i].binds.load() != 1)
                allZero = false;

        Check(dev1Active && idle2 && revOrderOk &&
                  dev1.lastList != nullptr && dev1.lastAlloc != nullptr &&
                  dev1.lastList->ref.load() == 0 && dev1.lastAlloc->ref.load() == 0 && dev1.ref.load() == 1 &&
                  dev2.allocsCreated.load() == 1 && dev2.listsCreated.load() == 1 &&
                  dev2.lastList != nullptr && dev2.lastAlloc != nullptr &&
                  dev2.lastList->setPsoCalls.load() == 4 && stMid.deviceChanges == 1 && allZero,
              "pso_first_bind_warm: device change releases old list->alloc->dev in reverse order and recreates cleanly on new device");

        // Wait for 80 ms idle timeout to verify worker releases dev2 scratch objects when idle
        bool idleReleased = false;
        for (int i = 0; i < 40; ++i) {
            PsoFirstBindWarmStats stIdle{};
            PsoFirstBindWarmTestGetStats(&stIdle);
            if (stIdle.idleReleases >= 1 && dev2.ref.load() == 1 &&
                dev2.lastList && dev2.lastList->ref.load() == 0 &&
                dev2.lastAlloc && dev2.lastAlloc->ref.load() == 0) {
                idleReleased = true;
                break;
            }
            Sleep(25);
        }
        Check(idleReleased,
              "pso_first_bind_warm: idle timeout automatically releases cached list/alloc/dev so 0 COM refs linger when idle");
    }

    // 6. Unit Test 4: Device removed (DXGI_ERROR_DEVICE_REMOVED) fails closed & drains cleanly with 0 leaks
    {
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
        MockDevice dev;
        InitMockDevice(dev);

        MockPso warmFirst[2];
        for (int i = 0; i < 2; ++i) {
            InitMockPso(warmFirst[i], &dev);
            PsoFirstBindWarmTestEnqueue(&warmFirst[i]);
            MockPsoRelease(&warmFirst[i]);
        }
        const bool okInit = PsoFirstBindWarmTestWaitIdle(5000);

        PsoFirstBindWarmTestSetHold(true);
        dev.removedReason.store(DXGI_ERROR_DEVICE_REMOVED, std::memory_order_release);
        MockPso afterRem[10];
        for (int i = 0; i < 10; ++i) {
            InitMockPso(afterRem[i], &dev);
            PsoFirstBindWarmTestEnqueue(&afterRem[i]);
            MockPsoRelease(&afterRem[i]);
        }
        PsoFirstBindWarmTestSetHold(false);
        const bool okRem = PsoFirstBindWarmTestWaitIdle(5000);

        // Enqueue after permanent disable must be skipped cleanly
        MockPso postDisable;
        InitMockPso(postDisable, &dev);
        PsoFirstBindWarmTestEnqueue(&postDisable);
        const LONG postDisableRef = postDisable.ref.load();
        MockPsoRelease(&postDisable);

        PsoFirstBindWarmStats st{};
        PsoFirstBindWarmTestGetStats(&st);
        bool refsZero = true;
        for (int i = 0; i < 2; ++i) if (warmFirst[i].ref.load() != 0) refsZero = false;
        for (int i = 0; i < 10; ++i) if (afterRem[i].ref.load() != 0 || afterRem[i].binds.load() != 0) refsZero = false;

        Check(okInit && okRem && st.disabled && st.warmed == 2 && st.errors == 1 && st.drained == 9 &&
                  dev.ref.load() == 1 && dev.lastList && dev.lastList->ref.load() == 0 &&
                  dev.lastAlloc && dev.lastAlloc->ref.load() == 0 &&
                  postDisableRef == 1 && postDisable.ref.load() == 0 && refsZero,
              "pso_first_bind_warm: GetDeviceRemovedReason != S_OK disables warming fail-closed, releases scratch, drains queue with 0 leaks");
    }

    // 7. Unit Test 5: dxgi.dll proxy rejection (device vtable AND command list vtable) fails closed with 0 leaks
    {
        // 7a. Device vtable in dxgi.dll
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetVerifier(&VerifyDxgiProxy, &VerifyNativeOk);
        MockDevice devProxy;
        InitMockDevice(devProxy);
        PsoFirstBindWarmTestSetHold(true);
        MockPso p[5];
        for (int i = 0; i < 5; ++i) {
            InitMockPso(p[i], &devProxy);
            PsoFirstBindWarmTestEnqueue(&p[i]);
            MockPsoRelease(&p[i]);
        }
        PsoFirstBindWarmTestSetHold(false);
        const bool idleA = PsoFirstBindWarmTestWaitIdle(5000);
        PsoFirstBindWarmStats stA{};
        PsoFirstBindWarmTestGetStats(&stA);
        bool refsA = true;
        for (int i = 0; i < 5; ++i) if (p[i].ref.load() != 0 || p[i].binds.load() != 0) refsA = false;

        Check(idleA && stA.disabled && stA.dxgiAborts == 1 && stA.warmed == 0 && stA.drained == 4 &&
                  devProxy.allocsCreated.load() == 0 && devProxy.listsCreated.load() == 0 &&
                  devProxy.ref.load() == 1 && refsA,
              "pso_first_bind_warm: dxgi.dll device proxy fails closed before CreateCommandAllocator, drains queue with 0 leaks");

        // 7b. Command list vtable in dxgi.dll
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyDxgiProxy);
        MockDevice devListProxy;
        InitMockDevice(devListProxy);
        PsoFirstBindWarmTestSetHold(true);
        MockPso q[3];
        for (int i = 0; i < 3; ++i) {
            InitMockPso(q[i], &devListProxy);
            PsoFirstBindWarmTestEnqueue(&q[i]);
            MockPsoRelease(&q[i]);
        }
        PsoFirstBindWarmTestSetHold(false);
        const bool idleB = PsoFirstBindWarmTestWaitIdle(5000);
        PsoFirstBindWarmStats stB{};
        PsoFirstBindWarmTestGetStats(&stB);
        bool refsB = true;
        for (int i = 0; i < 3; ++i) if (q[i].ref.load() != 0 || q[i].binds.load() != 0) refsB = false;

        Check(idleB && stB.disabled && stB.dxgiAborts == 1 && stB.warmed == 0 && stB.drained == 2 &&
                  devListProxy.lastList && devListProxy.lastList->setPsoCalls.load() == 0 &&
                  devListProxy.lastList->ref.load() == 0 &&
                  devListProxy.lastAlloc && devListProxy.lastAlloc->ref.load() == 0 &&
                  devListProxy.ref.load() == 1 && refsB,
              "pso_first_bind_warm: dxgi.dll command-list proxy fails closed before SetPipelineState, releases alloc/list/dev with 0 leaks");

        // 7c. Command allocator vtable in dxgi.dll -> fails closed BEFORE CreateCommandList with 0 leaks
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetAllVerifiers(&VerifyNativeOk, &VerifyDxgiProxy, &VerifyNativeOk, &VerifyNativeOk);
        MockDevice devAllocDxgi;
        InitMockDevice(devAllocDxgi);
        PsoFirstBindWarmTestSetHold(true);
        MockPso qa[3];
        for (int i = 0; i < 3; ++i) {
            InitMockPso(qa[i], &devAllocDxgi);
            PsoFirstBindWarmTestEnqueue(&qa[i]);
            MockPsoRelease(&qa[i]);
        }
        PsoFirstBindWarmTestSetHold(false);
        const bool idleC = PsoFirstBindWarmTestWaitIdle(5000);
        PsoFirstBindWarmStats stC{};
        PsoFirstBindWarmTestGetStats(&stC);
        bool refsC = true;
        for (int i = 0; i < 3; ++i) if (qa[i].ref.load() != 0 || qa[i].binds.load() != 0) refsC = false;
        Check(idleC && stC.disabled && stC.dxgiAborts == 1 && stC.warmed == 0 && stC.drained == 2 &&
                  devAllocDxgi.allocsCreated.load() == 1 && devAllocDxgi.listsCreated.load() == 0 &&
                  devAllocDxgi.lastAlloc && devAllocDxgi.lastAlloc->ref.load() == 0 &&
                  devAllocDxgi.ref.load() == 1 && refsC,
              "pso_first_bind_warm: dxgi.dll allocator proxy fails closed before CreateCommandList, releases alloc/dev with 0 leaks");

        // 7d. Untrusted non-native module on allocator vtable -> fails closed BEFORE CreateCommandList with 0 leaks
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetAllVerifiers(&VerifyNativeOk, &VerifyNonNativeOverlay, &VerifyNativeOk, &VerifyNativeOk);
        MockDevice devAllocBad;
        InitMockDevice(devAllocBad);
        PsoFirstBindWarmTestSetHold(true);
        MockPso qb[3];
        for (int i = 0; i < 3; ++i) {
            InitMockPso(qb[i], &devAllocBad);
            PsoFirstBindWarmTestEnqueue(&qb[i]);
            MockPsoRelease(&qb[i]);
        }
        PsoFirstBindWarmTestSetHold(false);
        const bool idleD = PsoFirstBindWarmTestWaitIdle(5000);
        PsoFirstBindWarmStats stD{};
        PsoFirstBindWarmTestGetStats(&stD);
        bool refsD = true;
        for (int i = 0; i < 3; ++i) if (qb[i].ref.load() != 0 || qb[i].binds.load() != 0) refsD = false;
        Check(idleD && stD.disabled && stD.dxgiAborts == 0 && stD.errors == 1 && stD.warmed == 0 && stD.drained == 2 &&
                  devAllocBad.allocsCreated.load() == 1 && devAllocBad.listsCreated.load() == 0 &&
                  devAllocBad.lastAlloc && devAllocBad.lastAlloc->ref.load() == 0 &&
                  devAllocBad.ref.load() == 1 && refsD,
              "pso_first_bind_warm: untrusted allocator vtable module fails closed before CreateCommandList with 0 leaks");

        // 7e. Replacement vtable swapped onto already-cached allocator is detected and rejected fail-closed
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetAllVerifiers(&VerifyNativeOk, &VerifyAltAllocDxgi, &VerifyNativeOk, &VerifyNativeOk);
        MockDevice devSwap;
        InitMockDevice(devSwap);
        MockPso pFirst, pAfterSwap;
        InitMockPso(pFirst, &devSwap);
        PsoFirstBindWarmTestEnqueue(&pFirst);
        MockPsoRelease(&pFirst);
        const bool idleSwap1 = PsoFirstBindWarmTestWaitIdle(5000);
        PsoFirstBindWarmTestSetHold(true);
        if (devSwap.lastAlloc) devSwap.lastAlloc->vtable = g_altAllocVt;
        InitMockPso(pAfterSwap, &devSwap);
        PsoFirstBindWarmTestEnqueue(&pAfterSwap);
        MockPsoRelease(&pAfterSwap);
        PsoFirstBindWarmTestSetHold(false);
        const bool idleSwap2 = PsoFirstBindWarmTestWaitIdle(5000);
        PsoFirstBindWarmStats stSwap{};
        PsoFirstBindWarmTestGetStats(&stSwap);
        Check(idleSwap1 && idleSwap2 && stSwap.warmed == 1 && stSwap.disabled && stSwap.dxgiAborts == 1 &&
                  pFirst.ref.load() == 0 && pFirst.binds.load() == 1 &&
                  pAfterSwap.ref.load() == 0 && pAfterSwap.binds.load() == 0 &&
                  devSwap.lastAlloc && devSwap.lastAlloc->resetCalls.load() == 1 && devSwap.lastAlloc->ref.load() == 0 &&
                  devSwap.lastList && devSwap.lastList->ref.load() == 0 && devSwap.ref.load() == 1,
              "pso_first_bind_warm: replacement vtable on cached allocator is detected before Reset, releasing scratch with 0 leaks");
    }

    // 8. Unit Test 6: MemoryRelief pause/drain/resume + Clean shutdown drain + Stats log + Loader-lock exit path
    {
        PsoFirstBindWarmTestReset(true, 5000);
        PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
        MockDevice dev;
        InitMockDevice(dev);

        // Warm 2 PSOs before relief
        MockPso pre[2];
        for (int i = 0; i < 2; ++i) {
            InitMockPso(pre[i], &dev);
            PsoFirstBindWarmTestEnqueue(&pre[i]);
            MockPsoRelease(&pre[i]);
        }
        const bool idlePre = PsoFirstBindWarmTestWaitIdle(5000);

        // Trigger MemoryRelief while 8 PSOs are queued -> must drain without warming and release scratch
        PsoFirstBindWarmTestSetHold(true);
        MockPso relQ[8];
        for (int i = 0; i < 8; ++i) {
            InitMockPso(relQ[i], &dev);
            PsoFirstBindWarmTestEnqueue(&relQ[i]);
            MockPsoRelease(&relQ[i]);
        }
        SetPsoFirstBindWarmRelief(true);
        PsoFirstBindWarmTestSetHold(false);
        const bool idleRel = PsoFirstBindWarmTestWaitIdle(5000);

        // Push while relief is active -> skipped cleanly
        MockPso duringRel;
        InitMockPso(duringRel, &dev);
        PsoFirstBindWarmTestEnqueue(&duringRel);
        const LONG duringRelRef = duringRel.ref.load();
        MockPsoRelease(&duringRel);

        // Clear relief -> warming resumes cleanly
        SetPsoFirstBindWarmRelief(false);
        MockPso postRel[2];
        for (int i = 0; i < 2; ++i) {
            InitMockPso(postRel[i], &dev);
            PsoFirstBindWarmTestEnqueue(&postRel[i]);
            MockPsoRelease(&postRel[i]);
        }
        const bool idlePostRel = PsoFirstBindWarmTestWaitIdle(5000);

        PsoFirstBindWarmStats stRel{};
        PsoFirstBindWarmTestGetStats(&stRel);
        bool relRefsOk = (duringRelRef == 1 && duringRel.ref.load() == 0);
        for (int i = 0; i < 2; ++i) if (pre[i].ref.load() != 0 || postRel[i].ref.load() != 0 || postRel[i].binds.load() != 1) relRefsOk = false;
        for (int i = 0; i < 8; ++i) if (relQ[i].ref.load() != 0 || relQ[i].binds.load() != 0) relRefsOk = false;
        Check(idlePre && idleRel && idlePostRel && stRel.warmed == 4 && stRel.drained == 8 && relRefsOk,
              "pso_first_bind_warm: MemoryRelief drains queued PSOs, skips new pushes, and resumes warming cleanly after recovery");

        // Clean out-of-DllMain test shutdown while worker is held with 25 PSOs queued -> joins worker, drains all 25, releases scratch
        PsoFirstBindWarmTestSetHold(true);
        MockPso shutQ[25];
        for (int i = 0; i < 25; ++i) {
            InitMockPso(shutQ[i], &dev);
            PsoFirstBindWarmTestEnqueue(&shutQ[i]);
            MockPsoRelease(&shutQ[i]);
        }
        const bool joinedOk = ShutdownPsoFirstBindWarmForTest(5000);
        PsoFirstBindWarmStats stShut{};
        PsoFirstBindWarmTestGetStats(&stShut);
        bool shutRefsOk = joinedOk && dev.ref.load() == 1 && dev.lastList && dev.lastList->ref.load() == 0 &&
                          dev.lastAlloc && dev.lastAlloc->ref.load() == 0;
        for (int i = 0; i < 25; ++i) if (shutQ[i].ref.load() != 0 || shutQ[i].binds.load() != 0) shutRefsOk = false;
        Check(shutRefsOk && stShut.drained == 8 + 25 && g_unexpectedCalls.load() == 0,
              "pso_first_bind_warm: out-of-DllMain ShutdownPsoFirstBindWarmForTest joins worker (WAIT_OBJECT_0), drains all 25 PSOs, releases all COM refs to 0");

        // Verify [psowarm] stats log line
        LogPsoFirstBindWarmStats();
        Check(LogContains("[psowarm] enqueued="),
              "pso_first_bind_warm: LogPsoFirstBindWarmStats emits [psowarm] summary line");

        // Verify BOTH DllMain detach paths (otherThreadsEnded == false AND true) are lock-free, wait-free, and COM-free
        for (int mode = 0; mode < 2; ++mode) {
            const bool otherEnded = (mode == 1);
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dDet;
            InitMockDevice(dDet);
            MockPso warmOne;
            InitMockPso(warmOne, &dDet);
            PsoFirstBindWarmTestEnqueue(&warmOne);
            MockPsoRelease(&warmOne);
            const bool wIdle = PsoFirstBindWarmTestWaitIdle(5000);

            PsoFirstBindWarmTestSetHold(true);
            MockPso heldPso;
            InitMockPso(heldPso, &dDet);
            PsoFirstBindWarmTestEnqueue(&heldPso);
            MockPsoRelease(&heldPso);

            const ULONGLONG t0 = GetTickCount64();
            ShutdownPsoFirstBindWarm(otherEnded);
            const ULONGLONG dt = GetTickCount64() - t0;

            // Detach must not have waited or invoked COM Release on the held worker's PSO or cached scratch
            const LONG heldRefRightAfter = heldPso.ref.load(std::memory_order_acquire);
            const LONG devRefRightAfter = dDet.ref.load(std::memory_order_acquire);

            // Subsequent enqueue must be rejected immediately (g_stopping==true, g_enabled==false)
            MockPso postDet;
            InitMockPso(postDet, &dDet);
            PsoFirstBindWarmTestEnqueue(&postDet);
            const LONG postDetRef = postDet.ref.load(std::memory_order_acquire);
            MockPsoRelease(&postDet);

            const bool cleanJoin = ShutdownPsoFirstBindWarmForTest(5000);
            Check(wIdle && dt < 500 && heldRefRightAfter == 1 && devRefRightAfter == 2 &&
                      postDetRef == 1 && postDet.ref.load() == 0 &&
                      cleanJoin && heldPso.ref.load() == 0 && dDet.ref.load() == 1 &&
                      dDet.lastList && dDet.lastList->ref.load() == 0 &&
                      dDet.lastAlloc && dDet.lastAlloc->ref.load() == 0,
                  otherEnded
                      ? "pso_first_bind_warm: DllMain detach(true) is lock-free, wait-free, COM-free and halts further admission"
                      : "pso_first_bind_warm: DllMain detach(false) is lock-free, wait-free, COM-free and halts further admission");
        }
    }

    // 9. Unit Test 7: SEH exceptions at every acquisition, first Close, SetPipelineState, and individual Release
    {
        // 9a. SEH inside CreateCommandAllocator (after GetDevice succeeds) -> dev ref returns to baseline (0 worker refs)
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dev;
            InitMockDevice(dev, /*recordEv=*/true);
            dev.sehCreateAlloc = true;

            PsoFirstBindWarmTestSetHold(true);
            MockPso p[3];
            for (int i = 0; i < 3; ++i) {
                InitMockPso(p[i], &dev);
                PsoFirstBindWarmTestEnqueue(&p[i]);
                MockPsoRelease(&p[i]);
            }
            PsoFirstBindWarmTestSetHold(false);
            const bool idle = PsoFirstBindWarmTestWaitIdle(5000);
            PsoFirstBindWarmStats st{};
            PsoFirstBindWarmTestGetStats(&st);
            bool psoZero = true;
            for (int i = 0; i < 3; ++i) if (p[i].ref.load() != 0 || p[i].binds.load() != 0) psoZero = false;
            Check(idle && st.disabled && st.warmed == 0 && st.errors == 1 && st.drained == 2 &&
                      dev.ref.load() == 1 && dev.lastAlloc == nullptr && dev.lastList == nullptr && psoZero,
                  "pso_first_bind_warm: SEH in CreateCommandAllocator releases GetDevice ref cleanly (0 leaks) and disables warming");
        }

        // 9b. SEH inside CreateCommandList (after GetDevice + CreateCommandAllocator) -> alloc & dev released in reverse order
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dev;
            InitMockDevice(dev, /*recordEv=*/true);
            dev.sehCreateList = true;

            PsoFirstBindWarmTestSetHold(true);
            MockPso p[3];
            for (int i = 0; i < 3; ++i) {
                InitMockPso(p[i], &dev);
                PsoFirstBindWarmTestEnqueue(&p[i]);
                MockPsoRelease(&p[i]);
            }
            PsoFirstBindWarmTestSetHold(false);
            const bool idle = PsoFirstBindWarmTestWaitIdle(5000);
            PsoFirstBindWarmStats st{};
            PsoFirstBindWarmTestGetStats(&st);
            bool psoZero = true;
            for (int i = 0; i < 3; ++i) if (p[i].ref.load() != 0 || p[i].binds.load() != 0) psoZero = false;
            const bool revOk = dev.events.size() >= 2 &&
                               dev.events[dev.events.size() - 2].kind == kEvAllocRelease0 &&
                               dev.events[dev.events.size() - 1].kind == kEvDevReleaseToTest;
            Check(idle && st.disabled && st.warmed == 0 && st.errors == 1 && st.drained == 2 && revOk &&
                      dev.lastAlloc && dev.lastAlloc->ref.load() == 0 && dev.lastList == nullptr &&
                      dev.ref.load() == 1 && psoZero,
                  "pso_first_bind_warm: SEH in CreateCommandList releases alloc->dev in reverse order (0 leaks) and disables warming");
        }

        // 9c. SEH inside first list->Close -> list, alloc, dev ALL released in reverse order (0 leaks)
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dev;
            InitMockDevice(dev, /*recordEv=*/true);
            dev.initListSehFirstClose = true;

            PsoFirstBindWarmTestSetHold(true);
            MockPso p[3];
            for (int i = 0; i < 3; ++i) {
                InitMockPso(p[i], &dev);
                PsoFirstBindWarmTestEnqueue(&p[i]);
                MockPsoRelease(&p[i]);
            }
            PsoFirstBindWarmTestSetHold(false);
            const bool idle = PsoFirstBindWarmTestWaitIdle(5000);
            PsoFirstBindWarmStats st{};
            PsoFirstBindWarmTestGetStats(&st);
            bool psoZero = true;
            for (int i = 0; i < 3; ++i) if (p[i].ref.load() != 0 || p[i].binds.load() != 0) psoZero = false;
            const bool revOk = dev.events.size() >= 3 &&
                               dev.events[dev.events.size() - 3].kind == kEvListRelease0 &&
                               dev.events[dev.events.size() - 2].kind == kEvAllocRelease0 &&
                               dev.events[dev.events.size() - 1].kind == kEvDevReleaseToTest;
            Check(idle && st.disabled && st.warmed == 0 && st.errors == 1 && st.drained == 2 && revOk &&
                      dev.lastList && dev.lastList->setPsoCalls.load() == 0 && dev.lastList->ref.load() == 0 &&
                      dev.lastAlloc && dev.lastAlloc->ref.load() == 0 && dev.ref.load() == 1 && psoZero,
                  "pso_first_bind_warm: SEH in initial list->Close releases list->alloc->dev in reverse order (0 leaks)");
        }

        // 9d. SEH inside list->SetPipelineState -> pso, list, alloc, dev ALL released cleanly and warming stops permanently
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dev;
            InitMockDevice(dev, /*recordEv=*/true);

            MockPso okPso;
            InitMockPso(okPso, &dev);
            PsoFirstBindWarmTestEnqueue(&okPso);
            MockPsoRelease(&okPso);
            const bool idle1 = PsoFirstBindWarmTestWaitIdle(5000);

            PsoFirstBindWarmTestSetHold(true);
            if (dev.lastList) dev.lastList->sehSetPso = true;
            MockPso faultBurst[4];
            for (int i = 0; i < 4; ++i) {
                InitMockPso(faultBurst[i], &dev);
                PsoFirstBindWarmTestEnqueue(&faultBurst[i]);
                MockPsoRelease(&faultBurst[i]);
            }
            PsoFirstBindWarmTestSetHold(false);
            const bool idle2 = PsoFirstBindWarmTestWaitIdle(5000);

            MockPso afterFault;
            InitMockPso(afterFault, &dev);
            PsoFirstBindWarmTestEnqueue(&afterFault);
            const LONG afterFaultRef = afterFault.ref.load();
            MockPsoRelease(&afterFault);

            PsoFirstBindWarmStats st{};
            PsoFirstBindWarmTestGetStats(&st);
            bool burstZero = (okPso.ref.load() == 0 && okPso.binds.load() == 1);
            for (int i = 0; i < 4; ++i)
                if (faultBurst[i].ref.load() != 0 || faultBurst[i].binds.load() != 0) burstZero = false;
            const bool revOk = dev.events.size() >= 3 &&
                               dev.events[dev.events.size() - 3].kind == kEvListRelease0 &&
                               dev.events[dev.events.size() - 2].kind == kEvAllocRelease0 &&
                               dev.events[dev.events.size() - 1].kind == kEvDevReleaseToTest;
            Check(idle1 && idle2 && st.disabled && st.warmed == 1 && st.errors == 1 && st.drained == 3 && revOk &&
                      dev.lastList && dev.lastList->ref.load() == 0 &&
                      dev.lastAlloc && dev.lastAlloc->ref.load() == 0 && dev.ref.load() == 1 &&
                      burstZero && afterFaultRef == 1 && afterFault.ref.load() == 0,
                  "pso_first_bind_warm: SEH in SetPipelineState releases pso + list->alloc->dev (0 leaks), drains queue, and halts warming");
        }

        // 9e. SEH inside list->Release -> detached so list->Release called ONLY once, yet alloc AND dev STILL release cleanly
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dev;
            InitMockDevice(dev, /*recordEv=*/true);

            MockPso p0;
            InitMockPso(p0, &dev);
            PsoFirstBindWarmTestEnqueue(&p0);
            MockPsoRelease(&p0);
            const bool idle1 = PsoFirstBindWarmTestWaitIdle(5000);

            // Arm BOTH SetPipelineState SEH AND list->Release SEH (compound fault)
            PsoFirstBindWarmTestSetHold(true);
            if (dev.lastList) {
                dev.lastList->sehSetPso = true;
                dev.lastList->sehRelease = true;
            }
            MockPso p1;
            InitMockPso(p1, &dev);
            PsoFirstBindWarmTestEnqueue(&p1);
            MockPsoRelease(&p1);
            PsoFirstBindWarmTestSetHold(false);
            const bool idle2 = PsoFirstBindWarmTestWaitIdle(5000);
            const bool joined = ShutdownPsoFirstBindWarmForTest(5000);

            PsoFirstBindWarmStats st{};
            PsoFirstBindWarmTestGetStats(&st);
            Check(idle1 && idle2 && joined && st.disabled &&
                      p0.ref.load() == 0 && p1.ref.load() == 0 &&
                      dev.lastList && dev.lastList->releaseCalls.load() == 1 &&
                      dev.lastAlloc && dev.lastAlloc->ref.load() == 0 &&
                      dev.ref.load() == 1,
                  "pso_first_bind_warm: SEH in list->Release is never retried (releaseCalls==1) and alloc & dev still release cleanly");
        }

        // 9f. SEH inside alloc->Release -> list released first, alloc->Release called ONLY once, yet dev STILL releases cleanly
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dev;
            InitMockDevice(dev, /*recordEv=*/true);

            MockPso p0;
            InitMockPso(p0, &dev);
            PsoFirstBindWarmTestEnqueue(&p0);
            MockPsoRelease(&p0);
            const bool idle1 = PsoFirstBindWarmTestWaitIdle(5000);

            // Trigger ReleaseScratch deterministically via relief drain while alloc->Release raises SEH
            PsoFirstBindWarmTestSetHold(true);
            MockPso p1;
            InitMockPso(p1, &dev);
            PsoFirstBindWarmTestEnqueue(&p1);
            MockPsoRelease(&p1);
            if (dev.lastAlloc) dev.lastAlloc->sehRelease = true;
            SetPsoFirstBindWarmRelief(true);
            PsoFirstBindWarmTestSetHold(false);
            const bool idle2 = PsoFirstBindWarmTestWaitIdle(5000);
            const bool joined = ShutdownPsoFirstBindWarmForTest(5000);

            PsoFirstBindWarmStats st{};
            PsoFirstBindWarmTestGetStats(&st);
            Check(idle1 && idle2 && joined && st.disabled &&
                      p0.ref.load() == 0 && p1.ref.load() == 0 && p1.binds.load() == 0 &&
                      dev.lastList && dev.lastList->ref.load() == 0 &&
                      dev.lastAlloc && dev.lastAlloc->releaseCalls.load() == 1 &&
                      dev.ref.load() == 1,
                  "pso_first_bind_warm: SEH in alloc->Release releases list first, never retries alloc, still releases dev, and disables warming");
        }

        // 9g. Duplicate GetDevice (gotDev == s->dev) Release SEH must NOT zero/abandon cached s->dev:
        // s->list, s->alloc, AND cached s->dev ALL still receive their isolated single Release attempt,
        // queued PSOs drain cleanly, and warming permanently disables on fault.
        {
            bool sub1Ok = false;
            bool sub2Ok = false;
            for (int sub = 0; sub < 2; ++sub) {
                PsoFirstBindWarmTestReset(true, 5000);
                PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
                MockDevice dev;
                InitMockDevice(dev, /*recordEv=*/true);

                // Warm p0 to populate cached scratch (s->dev == &dev, s->alloc, s->list).
                MockPso p0;
                InitMockPso(p0, &dev);
                PsoFirstBindWarmTestEnqueue(&p0);
                MockPsoRelease(&p0);
                const bool idle1 = PsoFirstBindWarmTestWaitIdle(5000);
                const bool preOk = idle1 && dev.ref.load() == 2 && dev.releaseCalls.load() == 0 &&
                                   dev.lastList && dev.lastList->ref.load() == 1 &&
                                   dev.lastAlloc && dev.lastAlloc->ref.load() == 1;

                // Arm fault on duplicate GetDevice Release for p1 (sub 0: only dup Release faults; sub 1: all dev Releases fault).
                PsoFirstBindWarmTestSetHold(true);
                if (sub == 0) dev.sehNextRelease.store(true, std::memory_order_release);
                else dev.sehAllReleases.store(true, std::memory_order_release);

                MockPso q[3];
                for (int i = 0; i < 3; ++i) {
                    InitMockPso(q[i], &dev);
                    PsoFirstBindWarmTestEnqueue(&q[i]);
                    MockPsoRelease(&q[i]);
                }
                PsoFirstBindWarmTestSetHold(false);
                const bool idle2 = PsoFirstBindWarmTestWaitIdle(5000);

                // Verify warming is permanently disabled after the Release fault.
                MockPso postFault;
                InitMockPso(postFault, &dev);
                PsoFirstBindWarmTestEnqueue(&postFault);
                const LONG postFaultRef = postFault.ref.load();
                MockPsoRelease(&postFault);

                const bool joined = ShutdownPsoFirstBindWarmForTest(5000);
                PsoFirstBindWarmStats st{};
                PsoFirstBindWarmTestGetStats(&st);
                bool psosZero = (p0.ref.load() == 0 && p0.binds.load() == 1 &&
                                 postFaultRef == 1 && postFault.ref.load() == 0);
                for (int i = 0; i < 3; ++i)
                    if (q[i].ref.load() != 0 || q[i].binds.load() != 0) psosZero = false;

                // Expected dev.ref: baseline 1 + 1 faulted dupDev (sub 0 -> ref==2; sub 1 -> both fault -> ref==3),
                // and in BOTH subcases dev.releaseCalls MUST be exactly 2 (1 dupDev + 1 cached s->dev, never abandoned & never retried).
                const LONG expectedDevRef = (sub == 0) ? 2 : 3;
                const bool ok = preOk && idle2 && joined && st.disabled && st.warmed == 1 &&
                                st.errors == 1 && st.drained == 2 && psosZero &&
                                dev.lastList && dev.lastList->releaseCalls.load() == 1 && dev.lastList->ref.load() == 0 &&
                                dev.lastAlloc && dev.lastAlloc->releaseCalls.load() == 1 && dev.lastAlloc->ref.load() == 0 &&
                                dev.releaseCalls.load() == 2 && dev.ref.load() == expectedDevRef;
                if (sub == 0) sub1Ok = ok;
                else sub2Ok = ok;
            }
            Check(sub1Ok && sub2Ok,
                  "pso_first_bind_warm: duplicate GetDevice Release SEH still gives s->list, s->alloc, and cached s->dev one isolated Release each and permanently disables warming");
        }
    }

    // 10. Unit Test 8: SetThreadPriority failure warning + initially unnamed producer thread reassessment
    {
        // 10a. SetThreadPriority failure is checked, counted, and logged without breaking warming
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            PsoFirstBindWarmTestSetPriorityFn(&FailSetThreadPriority);
            MockDevice dev;
            InitMockDevice(dev);
            MockPso p;
            InitMockPso(p, &dev);
            PsoFirstBindWarmTestEnqueue(&p);
            MockPsoRelease(&p);
            const bool idle = PsoFirstBindWarmTestWaitIdle(5000);
            const uint64_t priFails = PsoFirstBindWarmTestPriorityFailures();
            Check(idle && priFails == 1 && p.ref.load() == 0 && p.binds.load() == 1 &&
                      LogContains("SetThreadPriority(THREAD_PRIORITY_BELOW_NORMAL) failed"),
                  "pso_first_bind_warm: SetThreadPriority failure is checked, counted, and logged while warming continues cleanly");
        }

        // 10b. Initially unnamed producer threads are reassessed once named (RenderThread / RHIThread rejected, PSOPrecompilePool kept)
        {
            PsoFirstBindWarmTestReset(true, 5000);
            PsoFirstBindWarmTestSetVerifier(&VerifyNativeOk, &VerifyNativeOk);
            MockDevice dev;
            InitMockDevice(dev);

            MockPso a1, a2, b1, b2, c1, c2;
            InitMockPso(a1, &dev); InitMockPso(a2, &dev);
            InitMockPso(b1, &dev); InitMockPso(b2, &dev);
            InitMockPso(c1, &dev); InitMockPso(c2, &dev);

            std::thread tRender([&]() {
                PsoFirstBindWarmTestEnqueue(&a1);  // unnamed -> eligible
                MockPsoRelease(&a1);
                DescribeThread(GetCurrentThread(), L"RenderThread 1");
                PsoFirstBindWarmTestEnqueue(&a2);  // now named RenderThread -> must be skipped!
                MockPsoRelease(&a2);
            });
            std::thread tRhi([&]() {
                PsoFirstBindWarmTestEnqueue(&b1);  // unnamed -> eligible
                MockPsoRelease(&b1);
                DescribeThread(GetCurrentThread(), L"RHIThread");
                PsoFirstBindWarmTestEnqueue(&b2);  // now named RHIThread -> must be skipped!
                MockPsoRelease(&b2);
            });
            std::thread tPool([&]() {
                PsoFirstBindWarmTestEnqueue(&c1);  // unnamed -> eligible
                MockPsoRelease(&c1);
                DescribeThread(GetCurrentThread(), L"PSOPrecompilePool #0");
                PsoFirstBindWarmTestEnqueue(&c2);  // now named worker -> stays eligible!
                MockPsoRelease(&c2);
            });
            tRender.join();
            tRhi.join();
            tPool.join();

            const bool idle = PsoFirstBindWarmTestWaitIdle(5000);
            PsoFirstBindWarmStats st{};
            PsoFirstBindWarmTestGetStats(&st);
            Check(idle && st.warmed == 4 &&
                      a1.ref.load() == 0 && a1.binds.load() == 1 &&
                      a2.ref.load() == 0 && a2.binds.load() == 0 && a2.addRefs.load() == 0 &&
                      b1.ref.load() == 0 && b1.binds.load() == 1 &&
                      b2.ref.load() == 0 && b2.binds.load() == 0 && b2.addRefs.load() == 0 &&
                      c1.ref.load() == 0 && c1.binds.load() == 1 &&
                      c2.ref.load() == 0 && c2.binds.load() == 1,
                  "pso_first_bind_warm: initially unnamed producer is reassessed after naming (RenderThread/RHIThread rejected, PSOPrecompilePool accepted)");
        }

        PsoFirstBindWarmTestReset(false, 5000);
    }
}

}  // namespace pso_first_bind_warm
