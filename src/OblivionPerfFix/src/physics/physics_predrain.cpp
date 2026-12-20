// PhysicsPreSwapDrain: 3-way background pre-swap drain of Chaos AsyncAccelerationQueue.
//
// In UE 5.3 Chaos, FPBDRigidsEvolutionBase::ComputeIntermediateSpatialAcceleration runs on the physics thread inside
// TG_EndPhysics. While a background BuilderTask rebuilds AsyncInternal (+0x2E0) and AsyncExternal (+0x2E8), every
// collision add/update/remove queues into AsyncAccelerationQueue (+0x380). During fast traversal (streaming thousands
// of static & dynamic bodies), 14,000-85,000 ops accumulate before the builder finishes; on the swap step,
// FlushAsyncAccelerationQueue applies the entire queue synchronously on the physics thread (with PhysicsFlushParallel
// splitting AsyncExternal to one helper), blocking the Game Thread at TG_EndPhysics for 10-19 ms in a single frame.
//
// Why this can run off the physics thread with zero visual or simulation compromise:
//  1. Once AsyncTask->IsComplete() is true (bit 26 set with acquire semantics) and before the swap runs,
//     AsyncInternal (+0x2E0), AsyncExternal (+0x2E8), and PendingCache (+0x3A0/+0x3B0) are three 100% disjoint
//     memory structures owned exclusively by the evolution step (verified by full xref audit of the binary).
//  2. ComputeIntermediateSpatialAcceleration checks bAsyncTaskLocked (+0x420): when non-zero, it skips the swap and
//     runs only FlushInternalAccelerationQueue (+0x2D8), leaving both InternalAcceleration (PT) and ExternalAcceleration
//     (GT) 100% up-to-date every step — shifting only the background rebuild's swap 1-2 frames later (stock already
//     varies swap timing arbitrarily based on BuilderTask wall time).
//  3. On the trigger step (block == 0, builder complete, count >= kPreDrainMinOps), the physics thread snapshots all
//     op inputs as self-contained POD values (bounds, hasBounds, AccelHandle with query/sim filters, raw 0x38-byte
//     handle, pre-resolved PendingCache bucket*), resets AsyncAccelerationQueue counts to 0 (keeping PendingFreeHandles
//     +0x338 untouched so UniqueIdxs cannot be recycled while workers run), dispatches 3 persistent helper threads
//     (AsyncInternal, AsyncExternal, PendingCache) in parallel, and defers the swap via bAsyncTaskLocked = 1.
//  4. Zero particle pointers are ever dereferenced on background threads (immune to DestroyPendingProxies between steps).
//  5. On subsequent steps, if workers are still running (block == 0, deferCount < kMaxDeferSteps), swap stays deferred
//     with 0.00 ms wait; once workers finish (or on block != 0, or WaitOnAccelerationStructure / teardown), we join
//     all 3 workers and let stock FlushAsyncAccelerationQueue flush only the small 1-2 frame delta, transfer
//     PendingFreeHandles, stamp SyncTimestamp on both copies, and complete the swap identically to stock.
//
// All addresses and struct offsets are pattern-discovered fail-closed from PhysicsFlushInfo + the mapped exe.
#include "common.h"
#include "../core/rollback_safe.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace opf {
namespace {

constexpr int kPreDrainMinOps = 512;
constexpr int kWave2MinOps = 2048;
constexpr int kMaxDeferSteps = 4;
constexpr int kMaxWavesPerSwap = 2;
constexpr size_t kMaxKeepSnap = 131072;  // release huge one-off snapshot buffers above ~24 MB

constexpr size_t kOpSize = 0x48;
constexpr size_t kOpParticle = 0x08;
constexpr size_t kOpUnique = 0x10;
constexpr size_t kOpIndex = 0x38;
constexpr size_t kOpOperation = 0x40;

// Exact stock AccelHandle layout (56 bytes, verified in physics_flush.cpp and exe+0x193185A..0x19318C0).
struct PreAccelHandle {
    void* gtParticle;
    void* particle;
    uint32_t uniqueIdx;
    uint8_t query[16];
    uint8_t sim[16];
    uint8_t canPreFilter;
    uint8_t pad[3];
};
static_assert(offsetof(PreAccelHandle, uniqueIdx) == 0x10 && offsetof(PreAccelHandle, query) == 0x14 &&
              offsetof(PreAccelHandle, sim) == 0x24 && offsetof(PreAccelHandle, canPreFilter) == 0x34,
              "PreAccelHandle layout");

struct SnapOp {
    uint8_t rawOp[0x38];
    PreAccelHandle updateHandle;
    uint8_t bounds[0x30];
    void* bucket;
    int32_t uniqueIdx;
    uint16_t spatialIdx;
    uint8_t hasBounds;
    uint8_t isUpdate;
    uint8_t skipDyn;
    uint8_t pad[3];
};

// TOptional<int32> (8 bytes) inside Evolution+0x3A0 (TArray<TOptional<int32>>).
struct CacheIndexElem {
    int32_t val;
    uint8_t isSet;
    uint8_t pad[3];
};
static_assert(sizeof(CacheIndexElem) == 8, "CacheIndexElem layout");

struct CacheIndexArray {
    CacheIndexElem* data;
    int32_t num;
    int32_t max;
};

using RemoveFn = bool (*)(void* collection, const void* handle, uint16_t index);
using UpdateFn = bool (*)(void* collection, const PreAccelHandle* handle, const void* bounds, uint8_t hasBounds, uint16_t index);
using FilterFn = void (*)(void* particle, void* out);
using WaitFn = void (*)(uint8_t* evolution);
using CacheRemoveFn = void (*)(void* bucket, int32_t elemIdx);
using CacheIndexGrowFn = void (*)(void* array, int32_t oldNum);

// ---- Patterns (all verified against shipping build 19115871, zero hardcoded RVAs) ----

// ComputeIntermediateSpatialAcceleration swap gate (exe+0x192CD8F..0x192CDE8):
// test bl,bl; je +8; mov rcx,rdi; call WaitOnAccelerationStructure; mov rcx,[rsi]; test rcx,rcx; je +13;
// xor eax,eax; lock cmpxchg [rcx],rbp; shr rax,1Ah; test al,1; je FlushInt; cmp [rdi+Locked],bpl; jne FlushInt;
// cmp qword [rsi],0; je ...; mov rax,[rdi+Internal]; cmp [rax+Ready],bpl; je ...; mov rcx,rdi; mov bpl,1; call FlushAsync
constexpr char kCisaGate[] =
    "84 DB 74 08 48 8B CF E8 ?? ?? ?? ?? 48 8B 0E 48 85 C9 74 13 33 C0 F0 48 0F B1 29 48 C1 E8 1A A8 01 "
    "0F 84 ?? ?? ?? ?? 40 38 AF ?? ?? 00 00 0F 85 ?? ?? ?? ?? 48 83 3E 00 0F 84 ?? ?? ?? ?? "
    "48 8B 87 ?? ?? 00 00 40 38 68 ?? 0F 84 ?? ?? ?? ?? 48 8B CF 40 B5 01 E8 ?? ?? ?? ??";
constexpr size_t kCisaWaitCall = 0x07, kCisaLockedDisp = 0x2A, kCisaInternalDisp = 0x41, kCisaReadyOff = 0x48,
                 kCisaFlushCall = 0x55;
constexpr char kCisaTaskLea[] = "48 8D B7 ?? ?? 00 00";

// WaitOnAccelerationStructure entry (exe+0x194A0D0):
// sub rsp,68h; mov rax,[rip+__security_cookie]; xor rax,rsp; mov [rsp+58h],rax; mov rax,[rcx+AsyncTask]; test rax,rax; je
constexpr char kWaitEntry[] =
    "48 83 EC 68 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 44 24 58 48 8B 81 ?? ?? 00 00 48 85 C0 0F 84 ?? ?? 00 00";
constexpr size_t kWaitPrologueSize = 11;
constexpr size_t kWaitCookieInsn = 4;
constexpr size_t kWaitCookieDisp = 7;
constexpr size_t kWaitTaskDisp = 0x16;

// Inside FlushAsyncAccelerationQueue (exe+0x1931660..0x1931D46):
// 1. CacheIndex array lea: lea r12,[rcx+CacheIndex]; mov edi,0FFFDh; lea r15,[rbx+38h]
constexpr char kCacheIndexLea[] = "4C 8D A1 ?? ?? 00 00 BF FD FF 00 00 4C 8D 7B 38";
// 2. PendingCacheMap TMap lookup (delete path, exe+0x193173A):
constexpr char kCacheMapLookup[] =
    "41 8B 85 ?? ?? 00 00 41 3B 85 ?? ?? 00 00 74 ?? 41 8B 8D ?? ?? 00 00 4D 8D 85 ?? ?? 00 00 "
    "49 8B 50 08 FF C9 45 0F B7 0F 49 23 C9 48 85 D2 4C 0F 45 C2 41 8B 04 88 83 F8 FF 74 ?? 49 8B 95 ?? ?? 00 00";
constexpr size_t kMapNumDisp = 0x03, kMapFreeDisp = 0x0A, kMapHashSizeDisp = 0x13, kMapHashDisp = 0x1A, kMapDataDisp = 0x3E;
// 3. PendingCache delete swap + PendingCacheRemove call (exe+0x193179B):
constexpr char kCacheDeleteCall[] =
    "48 8B 48 08 41 8B 12 44 8B 41 ?? 8D 42 01 41 3B C0 73 18 41 8D 40 FF 4C 63 C0 48 8B 41 ?? "
    "4D 6B C8 38 4D 63 44 01 10 43 89 14 C3 E8 ?? ?? ?? ??";
constexpr size_t kDelBucketNum = 0x0A, kDelBucketPayloads = 0x1D, kDelRemoveCall = 0x2B;
// 4. PendingCacheRemove prologue verification (exe+0x18DF7D0):
constexpr char kCacheRemovePrologue[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 20 48 8B 59 08 8B EA 48 63 41 10";
// 5. PendingCache bucket array resize loop (exe+0x19319D0):
constexpr char kCacheBucketGrow[] =
    "41 8B 46 ?? 89 45 ?? 8D 70 01 41 89 76 ?? 49 8B 5E ?? 49 63 46 ?? 48 8D 3C C3 48 3B DF";
constexpr size_t kGrowBucketNum1 = 0x03, kGrowBucketNum2 = 0x0D, kGrowArrData = 0x11, kGrowArrNum = 0x15;
// 6. CacheIndex TArray<8>::ResizeGrow call (exe+0x1931A2B):
constexpr char kCacheIndexGrowCall[] = "3B D8 76 0A 8B D7 49 8B CC E8 ?? ?? ?? ??";
constexpr char kCacheIndexGrowPrologue[] = "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 30 48 63 59 08";
// 7. Bucket payload field stores (exe+0x1931A79, +0x1931AC2, +0x1931AE8):
constexpr char kBucketHasBoundsPat[] = "49 8B 56 ?? BF FD FF 00 00";
constexpr char kBucketBoundsPat[] = "49 03 46 ?? 0F 10 01 0F 11 00";
constexpr char kBucketPayloadsPat[] = "49 8B 46 ?? 0F 10 0B 0F 10 53 10";
// 8. PendingDataIndices reset (exe+0x1931CF2):
constexpr char kPendingIndicesReset[] = "49 8D 8D ?? ?? 00 00 8B 41 0C 89 79 08";

struct PreDrainSites {
    // From PhysicsFlushInfo
    uint32_t dataOff = 0, numOff = 0, internalCopyOff = 0, externalCopyOff = 0;
    uint32_t removeSlot = 0, updateSlot = 0;
    uint32_t hasBoundsOff = 0, boundsOff = 0, gtParticleOff = 0, uniqueOff = 0;
    const volatile int32_t* dynamicTreeFlag = nullptr;
    FilterFn query = nullptr, sim = nullptr;
    // Discovered here
    uint8_t* waitFn = nullptr;
    CacheRemoveFn pendingCacheRemove = nullptr;
    CacheIndexGrowFn pendingCacheIndexGrow = nullptr;
    uint32_t pendingIndicesOff = 0;
    uint32_t cacheIndexOff = 0;
    uint32_t cacheMapOff = 0;
    uint32_t asyncTaskOff = 0;
    uint32_t asyncLockedOff = 0;
    uint32_t builderReadyOff = 0;
    uint32_t bucketArrDataOff = 0, bucketArrNumOff = 0, bucketNumOff = 0;
    uint32_t bucketHasBoundsOff = 0, bucketBoundsOff = 0, bucketPayloadsOff = 0;
};

PreDrainSites g{};
bool g_discovered = false;
bool g_installed = false;
std::atomic<bool> g_on{false};

uint8_t* g_region = nullptr;
WaitFn g_waitOrig = nullptr;

// Worker pool: 0 = AsyncInternal, 1 = AsyncExternal, 2 = PendingCache.
HANDLE g_go[3]{};
HANDLE g_done[3]{};
HANDLE g_threads[3]{};

SRWLOCK g_stateLock = SRWLOCK_INIT;
std::atomic<bool> g_activeFlag{false};  // fast-path check for WaitHook when idle
bool g_active = false;
uint8_t* g_activeEv = nullptr;
int g_deferSteps = 0;
int g_waves = 0;
int g_activeOps = 0;
uint64_t g_launchUs = 0;

// Shared read-only job description while workers are in flight (mutated only while !g_active under g_stateLock).
std::vector<SnapOp> g_snap;
struct WorkerJob {
    uint8_t* ev = nullptr;
    void* copy = nullptr;
    const SnapOp* ops = nullptr;
    int count = 0;
    int priority = THREAD_PRIORITY_NORMAL;
    uint64_t us = 0;
};
WorkerJob g_jobs[3]{};

// Self-test hook: optional hold (ms) inside workers to exercise multi-step defer & WaitOnAccelerationStructure join.
std::atomic<int> g_testHoldMs{0};

// Stats
std::atomic<uint64_t> s_launched{0}, s_ops{0}, s_defers{0}, s_waitJoins{0}, s_preflightReject{0};
std::atomic<uint64_t> s_snapUs{0}, s_joinWaitUs{0}, s_maxOps{0}, s_maxSnapUs{0}, s_maxJoinWaitUs{0};
std::atomic<uint64_t> s_maxW0Us{0}, s_maxW1Us{0}, s_maxW2Us{0};

uint32_t Disp32(const uint8_t* p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

LARGE_INTEGER Freq()
{
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    return f;
}

uint64_t NowUs()
{
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return QpcToMicroseconds(static_cast<uint64_t>(c.QuadPart), static_cast<uint64_t>(Freq().QuadPart));
}

void AtomicMax(std::atomic<uint64_t>& a, uint64_t v)
{
    uint64_t cur = a.load(std::memory_order_relaxed);
    while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

uint8_t* FindPatternIn(const uint8_t* begin, size_t len, const char* patStr)
{
    const Pattern pat = ParsePattern(patStr);
    if (pat.size() == 0 || pat.size() > len) return nullptr;
    for (size_t i = 0; i + pat.size() <= len; ++i)
        if (MatchesAt(begin + i, pat)) return const_cast<uint8_t*>(begin + i);
    return nullptr;
}

bool SkipDynamic(uint16_t index)
{
    return *g.dynamicTreeFlag != 0 && static_cast<uint16_t>(static_cast<uint16_t>((index >> 3) - 1) & 0xFFFD) == 0;
}

// Read-only lookup into Evolution's TMap<FSpatialAccelerationIdx, TUniquePtr<FSpatialAccelerationCache>> (+0x3B0).
void* FindCacheBucket(const uint8_t* ev, uint16_t spatialIdx)
{
    const uint8_t* const map = ev + g.cacheMapOff;
    const int32_t mapNum = *reinterpret_cast<const int32_t*>(map + 0x08);
    const int32_t mapFree = *reinterpret_cast<const int32_t*>(map + 0x34);
    if (mapNum == mapFree) return nullptr;
    const uint32_t hashSize = *reinterpret_cast<const uint32_t*>(map + 0x48);
    if (hashSize == 0 || (hashSize & (hashSize - 1)) != 0) return nullptr;
    const uint8_t* const inlineHash = map + 0x38;
    const int32_t* const secondary = *reinterpret_cast<const int32_t* const*>(inlineHash + 8);
    const int32_t* const hashTable = secondary ? secondary : reinterpret_cast<const int32_t*>(inlineHash);
    int32_t idx = hashTable[static_cast<uint32_t>(spatialIdx) & (hashSize - 1)];
    if (idx < 0) return nullptr;
    const uint8_t* const elemData = *reinterpret_cast<const uint8_t* const*>(map);
    if (!elemData) return nullptr;
    for (int guard = 0; guard < 256 && idx >= 0; ++guard) {
        const uint8_t* const elem = elemData + static_cast<size_t>(idx) * 0x18;
        if (*reinterpret_cast<const uint16_t*>(elem) == spatialIdx)
            return *reinterpret_cast<void* const*>(elem + 8);
        idx = *reinterpret_cast<const int32_t*>(elem + 0x10);
    }
    return nullptr;
}

// Worker 0 / Worker 1: replay snapshotted ops onto AsyncInternal or AsyncExternal.
void RunCollectionPass(void* copy, const SnapOp* ops, int count)
{
    void* const* const vtable = *static_cast<void* const* const*>(copy);
    const auto remove = reinterpret_cast<RemoveFn>(vtable[g.removeSlot / 8]);
    const auto update = reinterpret_cast<UpdateFn>(vtable[g.updateSlot / 8]);
    for (int i = 0; i < count; ++i) {
        const SnapOp& s = ops[i];
        if (s.skipDyn) continue;
        if (!s.isUpdate) {
            remove(copy, s.rawOp, s.spatialIdx);
        } else {
            update(copy, &s.updateHandle, s.bounds, s.hasBounds, s.spatialIdx);
        }
    }
}

// Worker 2: replay snapshotted ops onto PendingCache (+0x3A0 index array + pre-resolved buckets in +0x3B0),
// matching stock exe+0x193170E..0x19317F5 (delete) and exe+0x19319A3..0x1931B13 (update) byte-for-byte.
void RunPendingCachePass(uint8_t* ev, const SnapOp* ops, int count)
{
    auto* const cacheIdx = reinterpret_cast<CacheIndexArray*>(ev + g.cacheIndexOff);
    for (int i = 0; i < count; ++i) {
        const SnapOp& s = ops[i];
        const int32_t u = s.uniqueIdx;
        uint8_t* const bucket = static_cast<uint8_t*>(s.bucket);
        if (!s.isUpdate) {
            if (u < 0 || u >= cacheIdx->num) continue;
            CacheIndexElem* const data = cacheIdx->data;
            if (!data || data[u].isSet == 0 || !bucket) continue;
            const int32_t elemIdx = data[u].val;
            const int32_t bucketNum = *reinterpret_cast<const int32_t*>(bucket + g.bucketNumOff);
            if (static_cast<uint32_t>(elemIdx + 1) < static_cast<uint32_t>(bucketNum)) {
                const uint8_t* const payloads = *reinterpret_cast<uint8_t* const*>(bucket + g.bucketPayloadsOff);
                const int32_t lastUnique =
                    *reinterpret_cast<const int32_t*>(payloads + static_cast<size_t>(bucketNum - 1) * 0x38 + 0x10);
                data[lastUnique].val = elemIdx;
            }
            g.pendingCacheRemove(bucket, elemIdx);
            if (u >= 0 && u < cacheIdx->num && cacheIdx->data) {
                cacheIdx->data[u].val = 0;
                cacheIdx->data[u].isSet = 0;
            }
            continue;
        }
        int32_t elemIdx;
        if (u >= 0 && u < cacheIdx->num && cacheIdx->data && cacheIdx->data[u].isSet != 0) {
            elemIdx = cacheIdx->data[u].val;
        } else {
            elemIdx = *reinterpret_cast<const int32_t*>(bucket + g.bucketNumOff);
            const int32_t newNum = elemIdx + 1;
            *reinterpret_cast<int32_t*>(bucket + g.bucketNumOff) = newNum;
            void** const arrs = *reinterpret_cast<void***>(bucket + g.bucketArrDataOff);
            const int32_t arrNum = *reinterpret_cast<const int32_t*>(bucket + g.bucketArrNumOff);
            for (int32_t a = 0; a < arrNum; ++a) {
                void* const arr = arrs[a];
                if (arr) {
                    void* const* const vt = *static_cast<void* const* const*>(arr);
                    reinterpret_cast<void (*)(void*, int32_t)>(vt[1])(arr, newNum);
                }
            }
            const int32_t oldNum = cacheIdx->num;
            if (u >= oldNum) {
                const int32_t added = u - oldNum + 1;
                cacheIdx->num = oldNum + added;
                if (static_cast<uint32_t>(added) > static_cast<uint32_t>(cacheIdx->max - oldNum))
                    g.pendingCacheIndexGrow(cacheIdx, oldNum);
                CacheIndexElem* const d = cacheIdx->data;
                for (int32_t k = oldNum; k < oldNum + added; ++k) d[k].isSet = 0;
            }
            cacheIdx->data[u].val = elemIdx;
            cacheIdx->data[u].isSet = 1;
        }
        (*reinterpret_cast<uint8_t**>(bucket + g.bucketHasBoundsOff))[elemIdx] = s.hasBounds;
        memcpy(*reinterpret_cast<uint8_t**>(bucket + g.bucketBoundsOff) + static_cast<size_t>(elemIdx) * 0x30,
               s.bounds, 0x30);
        memcpy(*reinterpret_cast<uint8_t**>(bucket + g.bucketPayloadsOff) + static_cast<size_t>(elemIdx) * 0x38,
               s.rawOp, 0x38);
    }
}

DWORD WINAPI PreDrainWorker(LPVOID arg)
{
    const int id = static_cast<int>(reinterpret_cast<intptr_t>(arg));
    const HANDLE go = g_go[id], done = g_done[id];
    WorkerJob& job = g_jobs[id];
    int priority = THREAD_PRIORITY_NORMAL;
    for (;;) {
        if (WaitForSingleObject(go, INFINITE) != WAIT_OBJECT_0) return 0;
        if (job.priority != priority) SetThreadPriority(GetCurrentThread(), priority = job.priority);
        HelperThreadCache();
        const int hold = g_testHoldMs.load(std::memory_order_relaxed);
        if (hold > 0) Sleep(static_cast<DWORD>(hold));
        const uint64_t t0 = NowUs();
        if (id < 2) {
            BulkBatchBegin(job.count);
            RunCollectionPass(job.copy, job.ops, job.count);
            BulkBatchEnd();
        } else {
            RunPendingCachePass(job.ev, job.ops, job.count);
        }
        job.us = NowUs() - t0;
        SetEvent(done);
    }
}

// Join active pre-drain if it belongs to `ev` (or unconditionally if `ev == nullptr`).
// Caller holds g_stateLock exclusively.
void JoinLocked(uint8_t* ev, bool fromWaitHook)
{
    if (!g_active || (ev && g_activeEv != ev)) return;
    const uint64_t t0 = NowUs();
    WaitForMultipleObjects(3, g_done, TRUE, INFINITE);
    const uint64_t waitUs = NowUs() - t0;
    g_active = false;
    g_activeFlag.store(false, std::memory_order_release);
    g_activeEv = nullptr;
    s_joinWaitUs.fetch_add(waitUs, std::memory_order_relaxed);
    AtomicMax(s_maxJoinWaitUs, waitUs);
    AtomicMax(s_maxW0Us, g_jobs[0].us);
    AtomicMax(s_maxW1Us, g_jobs[1].us);
    AtomicMax(s_maxW2Us, g_jobs[2].us);
    if (fromWaitHook) s_waitJoins.fetch_add(1, std::memory_order_relaxed);
    if (g_snap.capacity() > kMaxKeepSnap) std::vector<SnapOp>().swap(g_snap);
}

void WaitHook(uint8_t* evolution)
{
    if (g_activeFlag.load(std::memory_order_acquire)) {
        AcquireSRWLockExclusive(&g_stateLock);
        JoinLocked(evolution, true);
        ReleaseSRWLockExclusive(&g_stateLock);
    }
    g_waitOrig(evolution);
}

// Pre-flight & POD snapshot of all queued ops on the physics thread before mutating any evolution state.
// Returns false (fail-closed, zero mutations) if any op cannot be cleanly executed off-thread.
bool SnapshotOps(const uint8_t* ev, uint8_t* ops, int count)
{
    if (!ops || count <= 0) return false;
    g_snap.resize(static_cast<size_t>(count));
    uint16_t cachedIdx = 0xFFFF;
    void* cachedBucket = nullptr;
    for (int i = 0; i < count; ++i) {
        const uint8_t* const op = ops + static_cast<size_t>(i) * kOpSize;
        SnapOp& s = g_snap[static_cast<size_t>(i)];
        const int32_t uniqueIdx = *reinterpret_cast<const int32_t*>(op + kOpUnique);
        if (uniqueIdx < 0) return false;
        const uint16_t spatialIdx = *reinterpret_cast<const uint16_t*>(op + kOpIndex);
        void* bucket = (spatialIdx == cachedIdx) ? cachedBucket : FindCacheBucket(ev, spatialIdx);
        if (!bucket) return false;  // new spatialIdx bucket not yet allocated in PendingCacheMap: let stock create it
        cachedIdx = spatialIdx;
        cachedBucket = bucket;

        memcpy(s.rawOp, op, 0x38);
        s.bucket = bucket;
        s.uniqueIdx = uniqueIdx;
        s.spatialIdx = spatialIdx;
        s.isUpdate = op[kOpOperation] != 0 ? 1 : 0;
        s.skipDyn = SkipDynamic(spatialIdx) ? 1 : 0;
        if (!s.isUpdate) continue;

        void* const particle = *reinterpret_cast<void* const*>(op + kOpParticle);
        if (!particle) return false;
        const uint8_t* const container = *static_cast<uint8_t* const*>(particle);
        if (!container) return false;
        const int64_t k = *reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(particle) + 8);
        if (k < 0) return false;
        s.hasBounds = (*reinterpret_cast<const uint8_t* const*>(container + g.hasBoundsOff))[k];
        memcpy(s.bounds, *reinterpret_cast<const uint8_t* const*>(container + g.boundsOff) + k * 0x30, 0x30);
        if (!s.skipDyn) {
            PreAccelHandle& h = s.updateHandle;
            h.gtParticle = (*reinterpret_cast<void* const* const*>(container + g.gtParticleOff))[k];
            h.particle = particle;
            h.uniqueIdx = (*reinterpret_cast<const uint32_t* const*>(container + g.uniqueOff))[k];
            memset(h.query, 0, sizeof h.query);
            memset(h.sim, 0, sizeof h.sim);
            g.query(particle, h.query);
            g.sim(particle, h.sim);
            h.canPreFilter = 1;
        }
    }
    return true;
}

bool Discover(const GameModule& game, PreDrainSites* out, const char** why)
{
    if (!FindPhysicsFlush()) {
        *why = "PhysicsFlushParallel sites unavailable";
        return false;
    }
    PhysicsFlushInfoOut pf{};
    if (!PhysicsFlushInfo(&pf) || !pf.flush || !pf.step) {
        *why = "FlushAsyncAccelerationQueue or ComputeIntermediateSpatialAcceleration missing";
        return false;
    }
    PreDrainSites s{};
    s.dataOff = pf.data;
    s.numOff = pf.num;
    s.internalCopyOff = pf.internalCopy;
    s.externalCopyOff = pf.externalCopy;
    s.removeSlot = pf.removeSlot;
    s.updateSlot = pf.updateSlot;
    s.hasBoundsOff = pf.hasBounds;
    s.boundsOff = pf.bounds;
    s.gtParticleOff = pf.gtParticle;
    s.uniqueOff = pf.unique;
    s.dynamicTreeFlag = reinterpret_cast<const volatile int32_t*>(pf.dynamicTreeFlag);
    s.query = reinterpret_cast<FilterFn>(const_cast<uint8_t*>(pf.query));
    s.sim = reinterpret_cast<FilterFn>(const_cast<uint8_t*>(pf.sim));

    // 1. ComputeIntermediateSpatialAcceleration swap gate
    uint8_t* const gate = FindPatternIn(pf.step, 0x200, kCisaGate);
    if (!gate) { *why = "CISA swap gate not recognised"; return false; }
    if (RipTarget(gate + kCisaFlushCall, 1, 5) != pf.flush) { *why = "CISA swap flush target mismatch"; return false; }
    if (Disp32(gate + kCisaInternalDisp) != s.internalCopyOff) { *why = "CISA internal copy offset mismatch"; return false; }
    s.asyncLockedOff = Disp32(gate + kCisaLockedDisp);
    s.builderReadyOff = gate[kCisaReadyOff];
    s.waitFn = RipTarget(gate + kCisaWaitCall, 1, 5);
    if (!game.text.Contains(s.waitFn) || !MatchesAt(s.waitFn, ParsePattern(kWaitEntry))) {
        *why = "WaitOnAccelerationStructure entry not recognised";
        return false;
    }
    const uint8_t* const cookie = RipTarget(s.waitFn + kWaitCookieInsn, 3, 7);
    if (!game.data.Contains(cookie)) { *why = "WaitOnAccelerationStructure security cookie outside .data"; return false; }
    s.asyncTaskOff = Disp32(s.waitFn + kWaitTaskDisp);
    // Cross-check lea rsi,[rdi+asyncTaskOff] earlier in CISA
    uint8_t* const taskLea = FindPatternIn(pf.step, static_cast<size_t>(gate - pf.step), kCisaTaskLea);
    if (!taskLea || Disp32(taskLea + 3) != s.asyncTaskOff) {
        *why = "CISA asyncTask offset disagrees with WaitOnAccelerationStructure";
        return false;
    }

    // 2. FlushAsyncAccelerationQueue PendingCache + PendingDataIndices layout
    uint8_t* const ciLea = FindPatternIn(pf.flush, 0x100, kCacheIndexLea);
    if (!ciLea) { *why = "CacheIndex lea not found"; return false; }
    s.cacheIndexOff = Disp32(ciLea + 3);

    uint8_t* const mapLookup = FindPatternIn(pf.flush + 0x80, 0x200, kCacheMapLookup);
    if (!mapLookup) { *why = "PendingCacheMap lookup not found"; return false; }
    const uint32_t mapData = Disp32(mapLookup + kMapDataDisp);
    const uint32_t mapNum = Disp32(mapLookup + kMapNumDisp);
    const uint32_t mapFree = Disp32(mapLookup + kMapFreeDisp);
    const uint32_t mapHash = Disp32(mapLookup + kMapHashDisp);
    const uint32_t mapHashSize = Disp32(mapLookup + kMapHashSizeDisp);
    if (mapNum != mapData + 8 || mapFree != mapData + 0x34 || mapHash != mapData + 0x38 || mapHashSize != mapData + 0x48) {
        *why = "PendingCacheMap TMap field layout unexpected";
        return false;
    }
    s.cacheMapOff = mapData;

    uint8_t* const delCall = FindPatternIn(mapLookup, 0x100, kCacheDeleteCall);
    if (!delCall) { *why = "PendingCache delete sequence not found"; return false; }
    s.bucketNumOff = delCall[kDelBucketNum];
    s.bucketPayloadsOff = delCall[kDelBucketPayloads];
    uint8_t* const remFn = RipTarget(delCall + kDelRemoveCall, 1, 5);
    if (!game.text.Contains(remFn) || !MatchesAt(remFn, ParsePattern(kCacheRemovePrologue))) {
        *why = "PendingCacheRemove function not recognised";
        return false;
    }
    s.pendingCacheRemove = reinterpret_cast<CacheRemoveFn>(remFn);

    uint8_t* const growBlk = FindPatternIn(pf.flush + 0x200, 0x380, kCacheBucketGrow);
    if (!growBlk) { *why = "PendingCache bucket grow loop not found"; return false; }
    if (growBlk[kGrowBucketNum1] != s.bucketNumOff || growBlk[kGrowBucketNum2] != s.bucketNumOff) {
        *why = "PendingCache bucket Num offset disagrees";
        return false;
    }
    s.bucketArrDataOff = growBlk[kGrowArrData];
    s.bucketArrNumOff = growBlk[kGrowArrNum];

    uint8_t* const growCall = FindPatternIn(growBlk, 0x100, kCacheIndexGrowCall);
    if (!growCall) { *why = "CacheIndex ResizeGrow call not found"; return false; }
    uint8_t* const growFn = RipTarget(growCall + 9, 1, 5);
    if (!game.text.Contains(growFn) || !MatchesAt(growFn, ParsePattern(kCacheIndexGrowPrologue))) {
        *why = "CacheIndex ResizeGrow function not recognised";
        return false;
    }
    s.pendingCacheIndexGrow = reinterpret_cast<CacheIndexGrowFn>(growFn);

    uint8_t* const hbPat = FindPatternIn(growCall, 0x100, kBucketHasBoundsPat);
    uint8_t* const bdPat = FindPatternIn(growCall, 0x140, kBucketBoundsPat);
    uint8_t* const plPat = FindPatternIn(growCall, 0x180, kBucketPayloadsPat);
    if (!hbPat || !bdPat || !plPat || plPat[3] != s.bucketPayloadsOff) {
        *why = "PendingCache bucket payload offsets not recognised";
        return false;
    }
    s.bucketHasBoundsOff = hbPat[3];
    s.bucketBoundsOff = bdPat[3];

    uint8_t* const idxReset = FindPatternIn(pf.flush + 0x500, 0x280, kPendingIndicesReset);
    if (!idxReset) { *why = "PendingDataIndices reset not found"; return false; }
    s.pendingIndicesOff = Disp32(idxReset + 3);
    if (s.pendingIndicesOff != s.dataOff + 0x10) {
        *why = "PendingDataIndices not immediately after PendingData";
        return false;
    }

    *out = s;
    return true;
}

bool EnsureWorkers()
{
    for (int i = 0; i < 3; ++i) {
        if (!g_go[i]) g_go[i] = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!g_done[i]) g_done[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);  // manual-reset: polls never consume completion
        if (!g_go[i] || !g_done[i]) return false;
        if (!g_threads[i]) {
            g_threads[i] = CreateThread(nullptr, 0, PreDrainWorker, reinterpret_cast<LPVOID>(static_cast<intptr_t>(i)), 0, nullptr);
            if (!g_threads[i]) return false;
        }
    }
    return true;
}

// Build relocated 11-byte trampoline for WaitOnAccelerationStructure (relocating mov rax,[rip+__security_cookie]).
bool PrepareWaitDetour(uint8_t* fn, void* hook, uint8_t* slot)
{
    if (fn[0] != 0x48 || fn[1] != 0x83 || fn[2] != 0xEC || fn[3] != 0x68 ||
        fn[4] != 0x48 || fn[5] != 0x8B || fn[6] != 0x05)
        return false;
    const uint8_t* const cookieAddr = RipTarget(fn + kWaitCookieInsn, 3, 7);
    const int64_t newDisp = cookieAddr - (slot + kWaitPrologueSize);
    if (newDisp != static_cast<int32_t>(newDisp)) return false;

    memcpy(slot, fn, kWaitPrologueSize);
    const int32_t disp32 = static_cast<int32_t>(newDisp);
    memcpy(slot + kWaitCookieDisp, &disp32, 4);

    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    uint8_t* const resume = fn + kWaitPrologueSize;
    memcpy(slot + kWaitPrologueSize, jmpAbs, 6);
    memcpy(slot + kWaitPrologueSize + 6, &resume, 8);

    memcpy(slot + 32, jmpAbs, 6);
    memcpy(slot + 32 + 6, &hook, 8);
    return true;
}

bool EncodeWaitDetour(const uint8_t* fn, const uint8_t* slot, uint8_t patch[kWaitPrologueSize])
{
    const int64_t rel = (slot + 32) - (fn + 5);
    if (rel != static_cast<int32_t>(rel)) return false;
    memset(patch, 0x90, kWaitPrologueSize);
    patch[0] = 0xE9;
    const int32_t rel32 = static_cast<int32_t>(rel);
    memcpy(patch + 1, &rel32, 4);
    return true;
}

void RunDeferredStep(uint8_t* ev, void (*cisaOrig)(uint8_t*, uint8_t))
{
    const uint8_t savedLocked = ev[g.asyncLockedOff];
    ev[g.asyncLockedOff] = 1;
    cisaOrig(ev, 0);
    ev[g.asyncLockedOff] = savedLocked;
}

}  // namespace

bool InstallPhysicsPreDrain(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[predrain] PhysicsPreSwapDrain: start-up only (loaded late), not installed");
        return false;
    }
    const GameModule& game = Game();
    const char* why = "unknown";
    PreDrainSites s{};
    if (!Discover(game, &s, &why)) {
        Log("[predrain] PhysicsPreSwapDrain unavailable: %s", why);
        return false;
    }
    if (!EnsureWorkers()) {
        Log("[predrain] PhysicsPreSwapDrain unavailable: could not start 3 helper threads");
        return false;
    }
    if (g_region) {
        Log("[predrain] PhysicsPreSwapDrain unavailable: prior installation attempt retained trampoline");
        return false;
    }
    uint8_t* const region = AllocNearGame(0x1000);
    if (!region) {
        Log("[predrain] PhysicsPreSwapDrain unavailable: no memory near the game's code");
        return false;
    }
    uint8_t waitPatch[kWaitPrologueSize]{};
    if (!PrepareWaitDetour(s.waitFn, reinterpret_cast<void*>(&WaitHook), region) ||
        !EncodeWaitDetour(s.waitFn, region, waitPatch)) {
        FreeOwnCode(region);
        Log("[predrain] PhysicsPreSwapDrain unavailable: WaitOnAccelerationStructure relocation failed");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(region, 0x1000, "predrain", {}, nullptr, region, 64)) {
        return false;
    }
    g = s;
    g_discovered = true;
    g_waitOrig = reinterpret_cast<WaitFn>(region);
    const rollback::PatchSite waitSite = rollback::PatchSite::MakeCode(g.waitFn, waitPatch, sizeof waitPatch);
    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&waitSite, 1), region, {}, /*liveExposed=*/false, "predrain");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_waitOrig = nullptr;
        } else {
            g_region = region;
        }
        Log("[predrain] PhysicsPreSwapDrain unavailable: could not patch WaitOnAccelerationStructure");
        return false;
    }
    g_region = region;
    g_installed = true;
    Log("[predrain] installed: WaitOnAccelerationStructure exe+0x%X, PendingCacheRemove exe+0x%X, "
        "CacheIndexGrow exe+0x%X (indices +0x%X, cacheIdx +0x%X, cacheMap +0x%X, task +0x%X, locked +0x%X, ready +0x%X)",
        static_cast<unsigned>(g.waitFn - game.base),
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(g.pendingCacheRemove) - game.base),
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(g.pendingCacheIndexGrow) - game.base),
        g.pendingIndicesOff, g.cacheIndexOff, g.cacheMapOff, g.asyncTaskOff, g.asyncLockedOff, g.builderReadyOff);
    return true;
}

void SetPhysicsPreDrain(bool enabled)
{
    g_on.store(enabled && g_installed, std::memory_order_release);
}

bool PhysicsPreDrainStep(uint8_t* evolution, uint8_t block, void (*cisaOrig)(uint8_t*, uint8_t))
{
    if (!g_installed || !evolution || !cisaOrig) return false;

    // Case 1: a pre-drain is already active.
    if (g_activeFlag.load(std::memory_order_acquire)) {
        bool deferNow = false;
        AcquireSRWLockExclusive(&g_stateLock);
        if (g_active) {
            if (g_activeEv != evolution) {
                // Different physics scene while main scene is draining: pass through untouched.
                ReleaseSRWLockExclusive(&g_stateLock);
                return false;
            }
            if (block == 0 && g_deferSteps < kMaxDeferSteps &&
                WaitForMultipleObjects(3, g_done, TRUE, 0) == WAIT_TIMEOUT) {
                ++g_deferSteps;
                s_defers.fetch_add(1, std::memory_order_relaxed);
                deferNow = true;
            } else {
                JoinLocked(evolution, false);
            }
        }
        ReleaseSRWLockExclusive(&g_stateLock);
        if (deferNow) {
            RunDeferredStep(evolution, cisaOrig);
            return true;
        }
        // Workers are joined. Fall through below: if a second huge wave arrived in the meantime and we have wave budget,
        // we may launch one follow-up pre-drain; otherwise reset wave/defer counters and let stock finish the swap!
    }

    if (!g_on.load(std::memory_order_acquire) || block != 0) {
        g_deferSteps = 0;
        g_waves = 0;
        return false;
    }

    // Case 2: check if a swap is due right now and has enough queued ops to justify off-thread pre-drain.
    const int minOps = g_waves == 0 ? kPreDrainMinOps : kWave2MinOps;
    const int count = *reinterpret_cast<const int32_t*>(evolution + g.numOff);
    if (count < minOps || g_waves >= kMaxWavesPerSwap || g_deferSteps >= kMaxDeferSteps) {
        g_deferSteps = 0;
        g_waves = 0;
        return false;
    }

    // Verify exact stock swap preconditions before touching anything.
    void* const asyncTask = *reinterpret_cast<void* const*>(evolution + g.asyncTaskOff);
    if (!asyncTask) { g_deferSteps = 0; g_waves = 0; return false; }
    // Atomic 64-bit acquire load matching stock `lock cmpxchg [rcx], 0; shr rax, 1Ah; test al, 1`.
    const LONG64 taskState = InterlockedCompareExchange64(reinterpret_cast<volatile LONG64*>(asyncTask), 0, 0);
    if (((static_cast<uint64_t>(taskState) >> 26) & 1u) == 0) {
        // Builder still running (not ready to swap yet): let stock run normally.
        return false;
    }
    if (evolution[g.asyncLockedOff] != 0) return false;
    uint8_t* const asyncInt = *reinterpret_cast<uint8_t* const*>(evolution + g.internalCopyOff);
    uint8_t* const asyncExt = *reinterpret_cast<uint8_t* const*>(evolution + g.externalCopyOff);
    if (!asyncInt || asyncInt[g.builderReadyOff] == 0 || !asyncExt) {
        g_deferSteps = 0;
        g_waves = 0;
        return false;
    }

    // Try acquiring state lock so WaitHook cannot race with launch.
    AcquireSRWLockExclusive(&g_stateLock);
    if (g_active) {
        ReleaseSRWLockExclusive(&g_stateLock);
        return false;
    }
    uint8_t* const ops = *reinterpret_cast<uint8_t* const*>(evolution + g.dataOff);
    const uint64_t t0 = NowUs();
    if (!SnapshotOps(evolution, ops, count)) {
        ReleaseSRWLockExclusive(&g_stateLock);
        s_preflightReject.fetch_add(1, std::memory_order_relaxed);
        g_deferSteps = 0;
        g_waves = 0;
        return false;
    }
    const uint64_t snapUs = NowUs() - t0;

    // Reset AsyncAccelerationQueue counts to 0 (O(1), keeps allocations; PendingFreeHandles +0x338 stays intact).
    *reinterpret_cast<int32_t*>(evolution + g.numOff) = 0;
    *reinterpret_cast<int32_t*>(evolution + g.pendingIndicesOff + 8) = 0;

    int prio = GetThreadPriority(GetCurrentThread());
    if (prio == THREAD_PRIORITY_ERROR_RETURN) prio = THREAD_PRIORITY_NORMAL;
    g_jobs[0] = WorkerJob{evolution, asyncInt, g_snap.data(), count, prio, 0};
    g_jobs[1] = WorkerJob{evolution, asyncExt, g_snap.data(), count, prio, 0};
    g_jobs[2] = WorkerJob{evolution, nullptr, g_snap.data(), count, prio, 0};

    g_active = true;
    g_activeEv = evolution;
    g_activeOps = count;
    g_launchUs = NowUs();
    ++g_deferSteps;
    ++g_waves;
    for (int i = 0; i < 3; ++i) ResetEvent(g_done[i]);
    g_activeFlag.store(true, std::memory_order_release);
    for (int i = 0; i < 3; ++i) SetEvent(g_go[i]);
    ReleaseSRWLockExclusive(&g_stateLock);

    s_launched.fetch_add(1, std::memory_order_relaxed);
    s_ops.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    s_snapUs.fetch_add(snapUs, std::memory_order_relaxed);
    AtomicMax(s_maxOps, static_cast<uint64_t>(count));
    AtomicMax(s_maxSnapUs, snapUs);

    RunDeferredStep(evolution, cisaOrig);
    return true;
}

void LogPhysicsPreDrainStats()
{
    const uint64_t launched = s_launched.exchange(0);
    const uint64_t ops = s_ops.exchange(0);
    const uint64_t defers = s_defers.exchange(0);
    const uint64_t waitJoins = s_waitJoins.exchange(0);
    const uint64_t rejects = s_preflightReject.exchange(0);
    const uint64_t snapUs = s_snapUs.exchange(0);
    const uint64_t joinUs = s_joinWaitUs.exchange(0);
    const uint64_t maxOps = s_maxOps.exchange(0);
    const uint64_t maxSnap = s_maxSnapUs.exchange(0);
    const uint64_t maxJoin = s_maxJoinWaitUs.exchange(0);
    const uint64_t maxW0 = s_maxW0Us.exchange(0);
    const uint64_t maxW1 = s_maxW1Us.exchange(0);
    const uint64_t maxW2 = s_maxW2Us.exchange(0);
    if (!launched && !rejects) return;
    Log("[predrain] since last report: %llu pre-drained (%llu ops, max %llu), %llu extra defers, %llu wait-joins, %llu fallbacks; "
        "snap %.2f ms (max %.2f), join-wait %.2f ms (max %.2f), workers max int=%.2f ext=%.2f cache=%.2f ms",
        static_cast<unsigned long long>(launched), static_cast<unsigned long long>(ops),
        static_cast<unsigned long long>(maxOps), static_cast<unsigned long long>(defers),
        static_cast<unsigned long long>(waitJoins), static_cast<unsigned long long>(rejects),
        snapUs / 1000.0, maxSnap / 1000.0, joinUs / 1000.0, maxJoin / 1000.0,
        maxW0 / 1000.0, maxW1 / 1000.0, maxW2 / 1000.0);
}

// ---- Self-test hooks ----
bool PhysicsPreDrainTestDiscover(const GameModule& game, PhysicsPreDrainInfoOut* out, const char** why)
{
    PreDrainSites s{};
    if (!Discover(game, &s, why)) return false;
    if (out) {
        out->waitFn = s.waitFn;
        out->pendingCacheRemove = reinterpret_cast<uint8_t*>(s.pendingCacheRemove);
        out->pendingCacheIndexGrow = reinterpret_cast<uint8_t*>(s.pendingCacheIndexGrow);
        out->pendingIndicesOff = s.pendingIndicesOff;
        out->cacheIndexOff = s.cacheIndexOff;
        out->cacheMapOff = s.cacheMapOff;
        out->asyncTaskOff = s.asyncTaskOff;
        out->asyncLockedOff = s.asyncLockedOff;
        out->builderReadyOff = s.builderReadyOff;
    }
    return true;
}

const uint8_t* PhysicsPreDrainTestTrampolineCookie()
{
    if (!g_region || !g_installed) return nullptr;
    return RipTarget(g_region + kWaitCookieInsn, 3, 7);
}

namespace {
// Self-test differential harness (fake evolution, fake AsyncInternal/AsyncExternal, fake PendingCache TMap/Buckets).
struct FakeLogEntry {
    bool isUpdate;
    uint16_t spatialIdx;
    uint32_t uniqueIdx;
    uint8_t hasBounds;
    double b0;
    uint8_t q0, s0;
    bool operator==(const FakeLogEntry& o) const
    {
        return isUpdate == o.isUpdate && spatialIdx == o.spatialIdx && uniqueIdx == o.uniqueIdx &&
               hasBounds == o.hasBounds && b0 == o.b0 && q0 == o.q0 && s0 == o.s0;
    }
};

struct FakeCollection {
    void** vtable;
    uint8_t pad[0x11];
    uint8_t ready;  // +0x19
    std::vector<FakeLogEntry>* log;
};

bool FakeRemove(void* col, const void* handle, uint16_t idx)
{
    auto* c = static_cast<FakeCollection*>(col);
    const uint32_t u = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(handle) + 0x10);
    c->log->push_back(FakeLogEntry{false, idx, u, 0, 0.0, 0, 0});
    return true;
}

bool FakeUpdate(void* col, const PreAccelHandle* h, const void* bounds, uint8_t hasBounds, uint16_t idx)
{
    auto* c = static_cast<FakeCollection*>(col);
    double b0 = 0.0;
    memcpy(&b0, bounds, 8);
    c->log->push_back(FakeLogEntry{true, idx, h->uniqueIdx, hasBounds, b0, h->query[0], h->sim[0]});
    return true;
}

void FakeQuery(void* particle, void* out)
{
    const auto k = static_cast<uint8_t>(*reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(particle) + 8));
    static_cast<uint8_t*>(out)[0] = static_cast<uint8_t>(k ^ 0x5A);
}

void FakeSim(void* particle, void* out)
{
    const auto k = static_cast<uint8_t>(*reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(particle) + 8));
    static_cast<uint8_t*>(out)[0] = static_cast<uint8_t>(k ^ 0xA5);
}

// Fake parallel array inside a PendingCache bucket (vt[1] = SetNum, vt[3] = RemoveAtSwap).
template <size_t ElemSize>
struct FakeArray {
    void** vt;
    std::vector<uint8_t> storage;
    uint8_t** dataSlot;  // points to bucket's data pointer field (+0x28 / +0x40 / +0x58)
    static void SetNum(void* self, int32_t n)
    {
        auto* a = static_cast<FakeArray*>(self);
        a->storage.resize(static_cast<size_t>(n) * ElemSize);
        *a->dataSlot = a->storage.data();
    }
    static void RemoveAtSwap(void* self, int32_t idx)
    {
        auto* a = static_cast<FakeArray*>(self);
        const size_t cnt = a->storage.size() / ElemSize;
        if (static_cast<size_t>(idx) + 1 < cnt) {
            memcpy(a->storage.data() + static_cast<size_t>(idx) * ElemSize,
                   a->storage.data() + (cnt - 1) * ElemSize, ElemSize);
        }
        a->storage.resize((cnt - 1) * ElemSize);
        *a->dataSlot = a->storage.empty() ? nullptr : a->storage.data();
    }
};

struct alignas(16) FakeBucket {
    uint8_t pad0[8];
    void** arrData;        // +0x08
    int32_t arrNum;        // +0x10
    int32_t arrMax;        // +0x14
    int32_t num;           // +0x18
    uint8_t pad1[0x0C];
    uint8_t* hasBounds;    // +0x28
    uint8_t pad2[0x10];
    uint8_t* bounds;       // +0x40
    uint8_t pad3[0x10];
    uint8_t* payloads;     // +0x58
};
static_assert(offsetof(FakeBucket, arrData) == 0x08 && offsetof(FakeBucket, arrNum) == 0x10 &&
              offsetof(FakeBucket, num) == 0x18 && offsetof(FakeBucket, hasBounds) == 0x28 &&
              offsetof(FakeBucket, bounds) == 0x40 && offsetof(FakeBucket, payloads) == 0x58,
              "FakeBucket layout");

void FakeCacheRemove(void* bucketPtr, int32_t elemIdx)
{
    auto* b = static_cast<FakeBucket*>(bucketPtr);
    for (int32_t i = 0; i < b->arrNum; ++i) {
        void* arr = b->arrData[i];
        void* const* vt = *static_cast<void* const* const*>(arr);
        reinterpret_cast<void (*)(void*, int32_t)>(vt[3])(arr, elemIdx);
    }
    --b->num;
}

std::vector<CacheIndexElem> g_testCacheIdxBuf;
void FakeCacheIndexGrow(void* arrPtr, int32_t /*oldNum*/)
{
    auto* a = static_cast<CacheIndexArray*>(arrPtr);
    const int32_t newMax = (a->num + 64) * 2;
    g_testCacheIdxBuf.resize(static_cast<size_t>(newMax));
    a->data = g_testCacheIdxBuf.data();
    a->max = newMax;
}

int g_fakeCisaCalls = 0;
int g_fakeCisaLockedSeen = 0;
int g_fakeWaitCalls = 0;
bool g_fakeWaitSawActive = false;

void FakeCisaOrig(uint8_t* ev, uint8_t /*block*/)
{
    ++g_fakeCisaCalls;
    if (ev[g.asyncLockedOff] != 0) ++g_fakeCisaLockedSeen;
}

void FakeWaitOrig(uint8_t* /*ev*/)
{
    ++g_fakeWaitCalls;
    if (g_activeFlag.load(std::memory_order_acquire)) g_fakeWaitSawActive = true;
}

}  // namespace

int PhysicsPreDrainTestUnit()
{
    int fails = 0;
    const PreDrainSites savedG = g;
    const bool savedInst = g_installed;
    const bool savedOn = g_on.load();
    const WaitFn savedWait = g_waitOrig;

    if (!EnsureWorkers()) return 1;

    // Configure exact known offsets for fake layout
    g = PreDrainSites{};
    g.dataOff = 0x380;
    g.numOff = 0x388;
    g.pendingIndicesOff = 0x390;
    g.cacheIndexOff = 0x3A0;
    g.cacheMapOff = 0x3B0;
    g.internalCopyOff = 0x2E0;
    g.externalCopyOff = 0x2E8;
    g.asyncTaskOff = 0x400;
    g.asyncLockedOff = 0x420;
    g.builderReadyOff = 0x19;
    g.removeSlot = 0x80;
    g.updateSlot = 0x88;
    g.hasBoundsOff = 0x188;
    g.boundsOff = 0x170;
    g.gtParticleOff = 0xE0;
    g.uniqueOff = 0x50;
    g.bucketArrDataOff = 0x08;
    g.bucketArrNumOff = 0x10;
    g.bucketNumOff = 0x18;
    g.bucketHasBoundsOff = 0x28;
    g.bucketBoundsOff = 0x40;
    g.bucketPayloadsOff = 0x58;
    static int32_t fakeDynFlag = 1;
    g.dynamicTreeFlag = &fakeDynFlag;
    g.query = &FakeQuery;
    g.sim = &FakeSim;
    g.pendingCacheRemove = &FakeCacheRemove;
    g.pendingCacheIndexGrow = &FakeCacheIndexGrow;
    g_waitOrig = &FakeWaitOrig;
    g_installed = true;
    g_on.store(true, std::memory_order_release);
    g_deferSteps = 0;
    g_waves = 0;

    // Set up fake evolution + fake collections + fake PendingCache TMap with 2 buckets (spatialIdx 0 = static, 8 = dynamic skip!)
    alignas(16) uint8_t ev[0x480]{};
    uint64_t fakeTask = (1ull << 26);  // completed bit 26 set
    *reinterpret_cast<void**>(ev + 0x400) = &fakeTask;

    void* colVt[20]{};
    colVt[0x80 / 8] = reinterpret_cast<void*>(&FakeRemove);
    colVt[0x88 / 8] = reinterpret_cast<void*>(&FakeUpdate);
    std::vector<FakeLogEntry> logInt, logExt;
    FakeCollection colInt{colVt, {}, 1, &logInt};
    FakeCollection colExt{colVt, {}, 1, &logExt};
    *reinterpret_cast<void**>(ev + 0x2E0) = &colInt;
    *reinterpret_cast<void**>(ev + 0x2E8) = &colExt;

    // Fake buckets for spatialIdx 0 (static) and 8 (dynamic: (8>>3)-1 = 0 -> SkipDynamic == true!)
    FakeBucket b0{}, b8{};
    void* vt1[4]{nullptr, reinterpret_cast<void*>(&FakeArray<1>::SetNum), nullptr, reinterpret_cast<void*>(&FakeArray<1>::RemoveAtSwap)};
    void* vt48[4]{nullptr, reinterpret_cast<void*>(&FakeArray<0x30>::SetNum), nullptr, reinterpret_cast<void*>(&FakeArray<0x30>::RemoveAtSwap)};
    void* vt56[4]{nullptr, reinterpret_cast<void*>(&FakeArray<0x38>::SetNum), nullptr, reinterpret_cast<void*>(&FakeArray<0x38>::RemoveAtSwap)};
    FakeArray<1> a0_hb{vt1, {}, &b0.hasBounds}, a8_hb{vt1, {}, &b8.hasBounds};
    FakeArray<0x30> a0_bd{vt48, {}, &b0.bounds}, a8_bd{vt48, {}, &b8.bounds};
    FakeArray<0x38> a0_pl{vt56, {}, &b0.payloads}, a8_pl{vt56, {}, &b8.payloads};
    void* arrs0[3]{&a0_hb, &a0_bd, &a0_pl};
    void* arrs8[3]{&a8_hb, &a8_bd, &a8_pl};
    b0.arrData = arrs0; b0.arrNum = 3; b0.arrMax = 3;
    b8.arrData = arrs8; b8.arrNum = 3; b8.arrMax = 3;

    // Fake TMap at ev+0x3B0: HashSize = 16, SecondaryData = hashTbl
    struct TMapElem { uint16_t key; uint8_t pad[6]; void* val; int32_t next; int32_t hashIdx; };
    static_assert(sizeof(TMapElem) == 0x18, "TMapElem");
    TMapElem mapElems[2] = {{0, {}, &b0, -1, 0}, {8, {}, &b8, -1, 8}};
    int32_t hashTbl[16];
    for (int& h : hashTbl) h = -1;
    hashTbl[0] = 0;
    hashTbl[8] = 1;
    *reinterpret_cast<void**>(ev + 0x3B0) = mapElems;
    *reinterpret_cast<int32_t*>(ev + 0x3B8) = 2;    // mapNum
    *reinterpret_cast<int32_t*>(ev + 0x3E4) = 0;    // mapFree
    *reinterpret_cast<void**>(ev + 0x3F0) = hashTbl; // secondary hash
    *reinterpret_cast<uint32_t*>(ev + 0x3F8) = 16;   // hashSize

    g_testCacheIdxBuf.clear();
    auto* const cacheIdx = reinterpret_cast<CacheIndexArray*>(ev + 0x3A0);
    cacheIdx->data = nullptr; cacheIdx->num = 0; cacheIdx->max = 0;

    // Fake particle container + 600 particles
    constexpr int kN = 600;
    std::vector<uint8_t> hasBoundsArr(kN);
    std::vector<double> boundsArr(kN * 6);
    std::vector<void*> gtParticles(kN);
    std::vector<uint32_t> uniqueArr(kN);
    alignas(16) uint8_t container[0x200]{};
    *reinterpret_cast<uint8_t**>(container + 0x188) = hasBoundsArr.data();
    *reinterpret_cast<double**>(container + 0x170) = boundsArr.data();
    *reinterpret_cast<void***>(container + 0xE0) = gtParticles.data();
    *reinterpret_cast<uint32_t**>(container + 0x50) = uniqueArr.data();

    struct FakeParticle { uint8_t* container; int32_t idx; int32_t pad; };
    std::vector<FakeParticle> particles(kN);
    for (int i = 0; i < kN; ++i) {
        hasBoundsArr[i] = static_cast<uint8_t>(i & 1);
        boundsArr[i * 6] = static_cast<double>(i) * 1.5;
        gtParticles[i] = reinterpret_cast<void*>(static_cast<uintptr_t>(0x10000 + i));
        uniqueArr[i] = static_cast<uint32_t>(i);
        particles[i] = FakeParticle{container, i, 0};
    }

    // Build 600 ops:
    //  - 0..499: updates on spatialIdx 0 (static)
    //  - 500..549: updates on spatialIdx 8 (dynamic: MUST be skipped on AsyncInternal/AsyncExternal, MUST update PendingCache!)
    //  - 550..599: deletes of uniqueIdx 10..59 on spatialIdx 0 (tests swap-remove + CacheIndex remapping!)
    std::vector<uint8_t> opBuf(static_cast<size_t>(kN) * kOpSize, 0);
    for (int i = 0; i < kN; ++i) {
        uint8_t* op = opBuf.data() + static_cast<size_t>(i) * kOpSize;
        if (i < 550) {
            *reinterpret_cast<void**>(op + kOpParticle) = &particles[i];
            *reinterpret_cast<int32_t*>(op + kOpUnique) = i;
            *reinterpret_cast<uint16_t*>(op + kOpIndex) = (i < 500) ? 0 : 8;
            op[kOpOperation] = 1;
        } else {
            const int delU = 10 + (i - 550);
            *reinterpret_cast<int32_t*>(op + kOpUnique) = delU;
            *reinterpret_cast<uint16_t*>(op + kOpIndex) = 0;
            op[kOpOperation] = 0;
        }
    }
    *reinterpret_cast<uint8_t**>(ev + 0x380) = opBuf.data();
    *reinterpret_cast<int32_t*>(ev + 0x388) = kN;
    *reinterpret_cast<int32_t*>(ev + 0x398) = kN;  // PendingDataIndices.Num

    // Test 1: Step N launches pre-drain, zeroes queue counts, defers via +0x420=1 (restored to 0)
    g_fakeCisaCalls = 0; g_fakeCisaLockedSeen = 0;
    g_testHoldMs.store(60, std::memory_order_relaxed);
    const bool deferred1 = PhysicsPreDrainStep(ev, 0, &FakeCisaOrig);
    const bool queueReset = (*reinterpret_cast<int32_t*>(ev + 0x388) == 0 && *reinterpret_cast<int32_t*>(ev + 0x398) == 0);
    const bool lockedRestored = (ev[0x420] == 0);
    if (!deferred1 || !queueReset || !lockedRestored || g_fakeCisaCalls != 1 || g_fakeCisaLockedSeen != 1) fails |= 1;

    // Test 2: Immediate Step N+1 while workers are held (60 ms) MUST defer non-blocking
    const uint64_t tDef = NowUs();
    const bool deferred2 = PhysicsPreDrainStep(ev, 0, &FakeCisaOrig);
    const uint64_t defUs = NowUs() - tDef;
    if (!deferred2 || defUs > 25000 || g_fakeCisaCalls != 2 || g_fakeCisaLockedSeen != 2) fails |= 2;

    // Test 3: WaitOnAccelerationStructure joins cleanly before calling stock WaitOrig
    g_fakeWaitCalls = 0; g_fakeWaitSawActive = false;
    WaitHook(ev);
    if (g_fakeWaitCalls != 1 || g_fakeWaitSawActive || g_activeFlag.load()) fails |= 4;
    g_testHoldMs.store(0, std::memory_order_relaxed);

    // Verify exact differential output on AsyncInternal, AsyncExternal, and PendingCache!
    // AsyncInternal & AsyncExternal must have 500 static updates + 50 deletes = 550 entries, identical!
    if (logInt.size() != 550 || logExt.size() != 550) fails |= 8;
    else {
        for (size_t i = 0; i < 550; ++i) {
            if (!(logInt[i] == logExt[i])) { fails |= 16; break; }
            if (i < 500 && (!logInt[i].isUpdate || logInt[i].uniqueIdx != i || logInt[i].spatialIdx != 0 ||
                            logInt[i].q0 != static_cast<uint8_t>(i ^ 0x5A) || logInt[i].s0 != static_cast<uint8_t>(i ^ 0xA5))) {
                fails |= 32; break;
            }
            if (i >= 500 && (logInt[i].isUpdate || logInt[i].uniqueIdx != static_cast<uint32_t>(10 + (i - 500)))) {
                fails |= 64; break;
            }
        }
    }
    // PendingCache: bucket 0 must have 500 - 50 = 450 elements; bucket 8 (dynamic-skipped!) MUST have 50 elements!
    if (b0.num != 450 || b8.num != 50 || cacheIdx->num != 550) fails |= 128;
    else {
        // Every surviving element in b0 must round-trip through CacheIndex[uniqueIdx] -> elemIdx -> payloads[elemIdx].uniqueIdx!
        int liveB0 = 0, liveB8 = 0;
        for (int u = 0; u < 550; ++u) {
            const bool shouldLive = !(u >= 10 && u < 60);
            if ((cacheIdx->data[u].isSet != 0) != shouldLive) { fails |= 256; break; }
            if (!shouldLive) continue;
            const int32_t idx = cacheIdx->data[u].val;
            if (u < 500) {
                ++liveB0;
                const int32_t storedU = *reinterpret_cast<const int32_t*>(b0.payloads + static_cast<size_t>(idx) * 0x38 + 0x10);
                double storedB0 = 0.0;
                memcpy(&storedB0, b0.bounds + static_cast<size_t>(idx) * 0x30, 8);
                if (storedU != u || b0.hasBounds[idx] != static_cast<uint8_t>(u & 1) || storedB0 != static_cast<double>(u) * 1.5) {
                    fails |= 512; break;
                }
            } else {
                ++liveB8;
                const int32_t storedU = *reinterpret_cast<const int32_t*>(b8.payloads + static_cast<size_t>(idx) * 0x38 + 0x10);
                if (storedU != u) { fails |= 1024; break; }
            }
        }
        if (liveB0 != 450 || liveB8 != 50) fails |= 2048;
    }

    // Test 4: Pre-flight fail-closed on missing bucket (spatialIdx = 99) leaves queue untouched and returns false
    *reinterpret_cast<int32_t*>(ev + 0x388) = kN;
    *reinterpret_cast<int32_t*>(ev + 0x398) = kN;
    *reinterpret_cast<uint16_t*>(opBuf.data() + kOpIndex) = 99;
    g_deferSteps = 0; g_waves = 0;
    const bool rejectMissing = PhysicsPreDrainStep(ev, 0, &FakeCisaOrig);
    if (rejectMissing || *reinterpret_cast<int32_t*>(ev + 0x388) != kN) fails |= 4096;

    // Test 5: block == 1 joins any active pre-drain before returning false for stock sync swap
    *reinterpret_cast<uint16_t*>(opBuf.data() + kOpIndex) = 0;
    g_testHoldMs.store(20, std::memory_order_relaxed);
    if (!PhysicsPreDrainStep(ev, 0, &FakeCisaOrig)) fails |= 8192;
    const bool blockPassthrough = PhysicsPreDrainStep(ev, 1, &FakeCisaOrig);
    if (blockPassthrough || g_activeFlag.load()) fails |= 16384;
    g_testHoldMs.store(0, std::memory_order_relaxed);

    // Test 6: Normal happy path — Step N launches with hold=0, workers finish completely BEFORE Step N+1,
    // Step N+1 polls (block == 0) -> sees WAIT_OBJECT_0 -> joins immediately without deadlocking and returns false!
    *reinterpret_cast<int32_t*>(ev + 0x388) = kN;
    *reinterpret_cast<int32_t*>(ev + 0x398) = kN;
    g_deferSteps = 0; g_waves = 0;
    if (!PhysicsPreDrainStep(ev, 0, &FakeCisaOrig)) fails |= 32768;
    Sleep(30);  // ensure all 3 workers have signaled g_done before Step N+1 polls
    const uint64_t tJoin = NowUs();
    const bool readySwap = PhysicsPreDrainStep(ev, 0, &FakeCisaOrig);
    const uint64_t joinUs = NowUs() - tJoin;
    if (readySwap || g_activeFlag.load() || joinUs > 10000) fails |= 65536;

    // Restore global state cleanly
    AcquireSRWLockExclusive(&g_stateLock);
    JoinLocked(nullptr, false);
    g_deferSteps = 0;
    g_waves = 0;
    ReleaseSRWLockExclusive(&g_stateLock);
    g = savedG;
    g_installed = savedInst;
    g_on.store(savedOn, std::memory_order_release);
    g_waitOrig = savedWait;
    return fails;
}

}  // namespace opf
