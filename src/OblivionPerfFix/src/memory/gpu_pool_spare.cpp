// GpuPoolSpareAhead (worker poolahead, 2026-11-23; S-001): a spare D3D12 memory pool is made ahead on our own thread, so a texture
// or buffer allocator that runs out of room takes a ready pool instead of making one with its lock held.
//
// UE 5.3's D3D12 RHI sub-allocates textures and buffers from memory pools (FD3D12PoolAllocator: 64 MB pools for streamed
// read-only textures, 32 MB for buffers). When no pool has room, FRHIPoolAllocator::TryAllocateInternal calls CreateNewPool with
// the allocator's critical section held. CreateNewPool makes the pool's video memory (ID3D12Device::CreateHeap or a committed
// buffer), and Windows makes it resident before the call returns: in play, 34.7-43.4 ms of paging-fence wait on a texture
// streaming worker for each new 64 MB texture pool at Kvatch / Shetcombe (findings play112b), while the RHI thread (its end-of-frame
// clean-up takes the same lock) and then the render thread and the game thread waited behind it: 3 of that play's 5 red drops.
// GpuPoolKeepMB keeps EMPTY pools for the next burst; this is the other half, real growth (a new area's textures).
//
// Epic's own design, adopted here: Unreal Engine ue5-main commit 982b0cbcab (CL 50684724, 2026-02-09, "asynchronous pool
// allocation strategy for D3D12 buffer allocators"; not in any 5.x release up to 5.7.4) keeps one "overflow" pool per allocator,
// made by CreateNewPool with an invalid pool index on a background task outside the lock; on a miss under the lock the ready pool
// gets the index and its free list (SetPoolIndex + InitFreeBlocks) and goes where the new pool would have gone; after each such
// allocation another one is requested. Epic covers upload and default-buffer allocators; the stalls in our data are texture pools,
// so this key covers every allocator whose pools are video memory (the DEFAULT heap: textures and buffers).
//
// How: the allocator class's vtable slot for CreateNewPool (its only caller is TryAllocateInternal, with the lock held) points to
// our hook. Hook: if the allocator's pools are video memory and the game's size for this call is the allocator's default pool size,
// and our spare for (allocator, resource type) is ready, the spare is checked to be untouched (vtable, our sentinel index 0x7FFF in
// the pool, its head block and its one free block, size, free size, resource type, the free block linked to the head, nothing
// allocated, LastUsedFrameFence 0), gets the index the game asked for written into those three fields (the only places
// FRHIMemoryPool::Init puts it) and is returned; otherwise the game's own call runs (timed for the stats line). After either, one
// spare for (allocator, type) is requested if there is none. Our thread (OPF-PoolAhead) makes requested spares with the game's
// own CreateNewPool (index 0x7FFF, minimum size 0 = the default size), outside every allocator lock: the function reads only the
// allocator's constant configuration (checked in the exe: no lock, no pool list), as in Epic's design.
//
// Identical results: the pool the game gets is the one its own CreateNewPool would have made for that call (same allocator and
// configuration, same size, same resource type, same index, a fresh free list, empty, never used), and the game's own code puts it
// into the slot it chose and places the allocation in it, so offsets, pool indices and the pool's later life (defragmentation,
// GpuPoolKeepMB, the 20-frame clean-up) are as in the game. What differs: the pool's memory was made earlier, on our thread (the
// driver's wait no longer holds the lock), and up to one extra pool per growing allocator is held.
// Bound: at most one spare per (allocator, resource type); the spares' bytes stay within half of GpuPoolKeepMB's budget as it is
// now (0 under MemoryRelief or while video memory is tight, as the keep), and the keep's budget is reduced by them, so kept plus
// spare pools stay within GpuPoolKeepMB. A request that does not fit gives back the spare of the allocator that grew least recently.
// Given back (destroyed on our thread, as the game's clean-up does: Destroy, then the deleting destructor): over the cap, off.
// The game's end (fix-up poolfix, review S1):
// Every DEFAULT-heap (HeapType == 1) FD3D12PoolAllocator in shipping build 19115871 is heap-allocated (0x100 bytes)
// and destroyed solely through vtable slot 0 (deleting destructor exe+0x25172A0). Big UPLOAD-heap menu-spare requests
// (HeapType == 2, minSize > defaultPoolSize) are handled separately via UpHook/UpWork (g_up) and drained together in
// DtorHook when device-side allocators tear down ahead of the adapter's embedded upload allocator.
// DtorHook marks g_ending, cancels all pending spares, waits unconditionally on a CONDITION_VARIABLE (NO timeout-to-free
// race) until every in-flight worker call finishes, and retires ALL ready/in-flight spares across ALL allocators before
// calling OrigDtor. Failed Untouched() uses a documented fail-closed quarantine policy (at most 1 rejected pool untouched,
// feature permanently disabled) rather than invoking vtable methods on an unverified layout.
// Quiet wait (review S3, hidden GpuPoolSpareQuietMs, 0 = at once): a spare is made only once no video-memory pool was made
// or taken for that many ms (the burst's paging work first).
//
// [Fixes] GpuPoolSpareAhead = 0: not installed (start-up); 1: installed (needs GpuPoolKeepMB > 0), then live (0 = give back).
// Hidden GpuPoolSpareQuietMs (0..2000, default 0; live).
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <windows.h>

#include <atomic>
#include <cstring>

namespace opf {
namespace {

// FD3D12PoolAllocator::CreateNewPool(int16 PoolIndex, uint32 MinimumAllocationSize, ERHIPoolResourceTypes Type), exe+0x251FAE0 in
// build 19115871: push rbp, r12-r15; sub rsp,30h; mov r15d,[rcx+8] (DefaultPoolSize); mov r12d,r9d; movzx r13d,dx; mov rbp,rcx;
// cmp r8d,r15d; jbe (the default size); mov r15d,[rcx+18h] (MaxAllocationSize: the power-of-two case)
constexpr char kCreate[] = "40 55 41 54 41 55 41 56 41 57 48 83 EC 30 44 8B 79 08 45 8B E1 44 0F B7 EA 48 8B E9 45 3B C7 76 ?? 44 8B 79 18";
// ... its body: mov ecx,0E8h; call (new: the pool's size)
constexpr char kCreateNew[] = "B9 E8 00 00 00 E8";
// ... InitConfig from the allocator (+98h; HeapType its first dword) copied to the pool (+0A0h)
constexpr char kCreateConfig[] = "0F 10 85 98 00 00 00 41 0F 11 86 A0 00 00 00";
// ... the pool's vtable: lea rax,[rip+x]; mov [r14+9Ch],ebx; mov [r14],rax
constexpr char kCreateVtbl[] = "48 8D 05 ?? ?? ?? ?? 41 89 9E 9C 00 00 00 49 89 06";
// ... LastUsedFrameFence (+0D8h) = 0; then Init (vtable +8) and the pool returned
constexpr char kCreateTail[] = "49 89 86 D8 00 00 00 EB 03 4C 8B F0 49 8B 16 49 8B CE FF 52 08 49 8B C6";
constexpr size_t kCreateBody = 0x140;  // all of the above lie within this many bytes of the start (0x12A in build 19115871)
// FRHIMemoryPool::Init: mov rax,[rcx+10h] (PoolSize); lea rdi,[rcx+80h] (AllocationDataPool); mov [rcx+28h],rax (FreeSize)
constexpr char kPoolInit[] = "40 57 41 56 48 83 EC 28 48 8B 41 10 48 8D B9 80 00 00 00 48 89 41 28 4C 8B F1";
// ... the head block: movzx ecx,word [r14+8] (PoolIndex); lea rsi,[r14+40h] (HeadBlock) ... mov word [rsi+0Ch],cx
constexpr char kPoolInitHead[] = "41 0F B7 4E 08 49 8D 76 40";
constexpr char kPoolInitHeadIdx[] = "66 89 4E 0C";
// ... the free block: movzx edx,word [r14+8]; ... mov word [rbx+0Ch],dx; ... FreeBlocks.Add (+70h data, +78h num)
constexpr char kPoolInitFreeIdx[] = "66 89 53 0C";
constexpr char kPoolInitFreeAdd[] = "49 63 7E 78";
constexpr size_t kPoolInitBody = 0x1E0;  // 0x1D7 in build 19115871
// FRHIPoolAllocator::TryAllocateInternal: lea rbx,[rcx+28h] (the CS); mov r15,rcx; mov rcx,rbx; mov r14d,r9d; mov r13d,edx;
// call [EnterCriticalSection]
constexpr char kTryAlloc[] = "48 8D 59 28 4C 8B F9 48 8B CB 45 8B F1 44 8B EA FF 15";
// ... its two CreateNewPool calls through the vtable (+8): new slot at the end, and a free slot
constexpr char kTryAllocCall1[] = "49 8B 07 45 8B CE 0F BF F9 45 8B C5 0F B7 D7 49 8B CF FF 50 08";
constexpr char kTryAllocCall2[] = "49 8B 07 45 8B CE 45 8B C5 0F B7 D7 49 8B CF FF 50 08";
constexpr size_t kTryAllocBody = 0x1B0;  // the calls at +0xA3 / +0x168 from the lea in build 19115871
// FD3D12PoolAllocator's deleting destructor, slot 0 of the same vtable (exe+0x25172A0): mov [rsp+8],rbx; push rdi; sub rsp,20h;
// lea rax,[rip+x] (x = this vtable); mov edi,edx (the flags); mov [rcx],rax; mov rbx,rcx
constexpr char kAllocDtor[] = "48 89 5C 24 08 57 48 83 EC 20 48 8D 05 ?? ?? ?? ?? 8B FA 48 89 01 48 8B D9";
// ... then FRHIPoolAllocator::Destroy (its pools: Destroy + delete each), the members, and: test dil,1 (delete this)
constexpr char kAllocDtorDelete[] = "40 F6 C7 01";
constexpr size_t kAllocDtorBody = 0xA0;  // 0x78 in build 19115871
// FD3D12PoolAllocator::~FD3D12PoolAllocator (non-deleting destructor, exe+0x2515230 in build 19115871):
// push rbx; sub rsp,20h; lea rax,[rip+vtbl]; mov rbx,rcx; mov [rcx],rax; lea rax,[rip+baseVtbl]; mov [rcx+80h],rax; call
// Used by embedded FD3D12PoolAllocator members (FD3D12UploadHeapAllocator::BigBlockAllocator at [owner+0xE8], single E8 call
// site exe+0x24EFA87 in build 19115871, zero E9 callers and zero .rdata refs).
constexpr char kAllocNonDelDtor[] =
    "40 53 48 83 EC 20 48 8D 05 ?? ?? ?? ?? 48 8B D9 48 89 01 48 8D 05 ?? ?? ?? ?? 48 89 81 80 00 00 00 E8";

// allocator (FRHIPoolAllocator + FD3D12PoolAllocator) and pool (FRHIMemoryPool + FD3D12MemoryPool) fields, build 19115871
constexpr uint32_t kDefaultPoolSize = 0x08, kHeapType = 0x98;
constexpr uint32_t kPoolIndex = 0x08, kPoolSize = 0x10, kPoolTypes = 0x1C, kFreeSize = 0x28, kWaste = 0x30, kAllocated = 0x38,
                   kHead = 0x40, kFreeBlocks = 0x70, kFreeBlocksNum = 0x78, kLastUsed = 0xD8;
constexpr uint32_t kBlkSize = 0x00, kBlkOffset = 0x08, kBlkBits = 0x0C, kBlkPrev = 0x10, kBlkNext = 0x18;
constexpr uint32_t kHeapDefault = 1;  // D3D12_HEAP_TYPE_DEFAULT: video memory
constexpr uint16_t kSpareIndex = 0x7FFF;  // our "not placed yet" index (the game's indices are Pools.Num() at most)
constexpr int kMaxSpares = 64;
constexpr int kMaxUpStream = 16;
constexpr int kMaxEndRetire = kMaxSpares + kMaxUpStream + 4;

using CreateFn = void* (*)(void* allocator, uint16_t index, uint32_t minSize, uint32_t type);
using DestroyFn = void (*)(void* pool);
using DeleteFn = void* (*)(void* pool, uint32_t flags);
using NonDelDtorFn = void (*)(void* allocator);

CreateFn g_orig = nullptr;
DeleteFn g_origDtor = nullptr;
NonDelDtorFn g_origNonDelDtor = nullptr;
bool g_nonDeletingDtorHooked = false;         // exe+0x24EFA87 -> 0x2515230 call patched (required for streaming UPLOAD spares)
const void* g_poolVtbl = nullptr;
bool g_installed = false;      // the CreateNewPool slot is ours (GpuPoolSpareAhead)
bool g_hostInstalled = false;  // the OPF-PoolAhead thread and the allocator destructor's end hook (also UploadPagePreGrow's host)
std::atomic<PoolAheadWorkFn> g_extraWork{nullptr};  // UploadPagePreGrow's work item (s083build), run on the same thread after the spares
#ifdef OPF_SELFTEST
CreateFn g_testOrig = nullptr;  // self-test only
DeleteFn g_testOrigDtor = nullptr;  // self-test only
NonDelDtorFn g_testOrigNonDelDtor = nullptr;  // self-test only
bool g_testNonDeletingDtor = false;           // self-test only: simulates g_nonDeletingDtorHooked
bool g_testNoThread = false;  // self-test: requests are made by GpuPoolSpareTestWork, not by the thread
bool g_testBusyFlag = false;   // under g_lock: self-test GpuPoolSpareTestBusy latch
#else
constexpr bool g_testNoThread = false;
#endif
std::atomic<bool> g_on{false};
std::atomic<uint64_t> g_cap{0};  // bytes the video-memory spares may hold now (half of GpuPoolKeepMB's budget now)
std::atomic<uint64_t> g_bytes{0};  // video-memory spare bytes held or being made (returned by GpuPoolSpareBytes)
std::atomic<bool> g_broken{false};  // a spare did not look as Init leaves it: off until the game restarts
std::atomic<bool> g_ending{false};  // an allocator was deleted (the device's teardown): our thread calls no game code any more
std::atomic<uint32_t> g_quietMs{0};  // GpuPoolSpareQuietMs: make a spare only once no pool was made or taken for this long
std::atomic<uint64_t> g_lastGrowth{0};  // QPC of the last video-memory CreateNewPool call (taken or made)

enum State : uint8_t { kFree, kPending, kMaking, kReady };
struct Spare {
    void* alloc;
    uint32_t type, size, defSize;
    void* pool;
    uint64_t grew;   // order of the allocator's last growth (for the give-back when a request does not fit)
    State state;
    bool cancel;     // given back while ready: destroyed when our thread runs
};
SRWLOCK g_lock = SRWLOCK_INIT;  // taken inside an allocator's CS by the hook; under it only the residency manager's lock
                                // (ResidencyFreshNew's stamp of held spares), which the game itself takes inside an allocator's CS
CONDITION_VARIABLE g_cv = CONDITION_VARIABLE_INIT;  // unconditional quiescence for DtorHook (zero timeout-to-free race)
Spare g_sp[kMaxSpares];
void* g_endRetire[kMaxEndRetire] = {};  // under g_lock: valid fresh pools finished after g_ending, retired before OrigDtor
int g_endRetireCount = 0;
uint64_t g_growth = 0;
uint32_t g_inFlightCount = 0;  // under g_lock: active OPF-PoolAhead game calls (OrigCreate, DestroyPool, or PoolAheadEnterGame)
uint32_t g_endDestroying = 0;  // under g_lock: DtorHook threads actively destroying drained spares before OrigDtor
HANDLE g_wake = nullptr;

std::atomic<uint64_t> g_taken{0}, g_made{0}, g_madeUs{0}, g_madeMaxUs{0}, g_under{0}, g_underUs{0}, g_underMaxUs{0}, g_big{0},
    g_givenBack{0}, g_noRoom{0}, g_bad{0};
bool g_brokenLogged = false;

inline uint64_t Now() noexcept { return util::NowTicks(); }
inline uint64_t Us(uint64_t ticks) noexcept { return QpcToMicroseconds(ticks, util::QpcFreq()); }
inline uint64_t MsToTicks(uint64_t ms) noexcept { return ms * (util::QpcFreq() / 1000); }

template <class T> T& F(void* p, uint32_t off) { return *reinterpret_cast<T*>(static_cast<uint8_t*>(p) + off); }

// The spare as FRHIMemoryPool::Init left it (our index everywhere it puts one, one free block covering the pool, nothing used).
bool Untouched(void* pool, uint32_t size, uint32_t type)
{
    __try {
        if (*static_cast<const void* const*>(pool) != g_poolVtbl) return false;
        uint8_t* const head = static_cast<uint8_t*>(pool) + kHead;
        if (F<uint16_t>(pool, kPoolIndex) != kSpareIndex || F<uint64_t>(pool, kPoolSize) != size || F<uint64_t>(pool, kFreeSize) != size ||
            F<uint32_t>(pool, kPoolTypes) != type || F<uint64_t>(pool, kWaste) != 0 || F<uint32_t>(pool, kAllocated) != 0 ||
            F<uint64_t>(pool, kLastUsed) != 0 || F<int32_t>(pool, kFreeBlocksNum) != 1)
            return false;
        const uint32_t hb = F<uint32_t>(head, kBlkBits);
        if ((hb & 0xFFFF) != kSpareIndex || ((hb >> 16) & 0xF) != 3) return false;  // the head block (type Head)
        uint8_t* const fb = *F<uint8_t**>(pool, kFreeBlocks);
        if (!fb) return false;
        const uint32_t fbits = F<uint32_t>(fb, kBlkBits);
        if ((fbits & 0xFFFF) != kSpareIndex || ((fbits >> 16) & 0xF) != 1 || F<uint32_t>(fb, kBlkSize) != size || F<uint32_t>(fb, kBlkOffset) != 0)
            return false;  // the free block (type Free) covering the pool from offset 0
        return F<uint8_t*>(head, kBlkNext) == fb && F<uint8_t*>(head, kBlkPrev) == fb && F<uint8_t*>(fb, kBlkNext) == head &&
               F<uint8_t*>(fb, kBlkPrev) == head;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Epic's SetPoolIndex + InitFreeBlocks for a pool made with our index: the game's index where Init put ours.
void Place(void* pool, uint16_t index)
{
    uint8_t* const head = static_cast<uint8_t*>(pool) + kHead;
    uint8_t* const fb = *F<uint8_t**>(pool, kFreeBlocks);
    F<uint16_t>(pool, kPoolIndex) = index;
    F<uint16_t>(head, kBlkBits) = index;
    F<uint16_t>(fb, kBlkBits) = index;
}

void DestroyPool(void* pool)
{
    void* const* const vt = *static_cast<void* const* const*>(pool);
    reinterpret_cast<DestroyFn>(vt[2])(pool);      // FD3D12MemoryPool::Destroy
    reinterpret_cast<DeleteFn>(vt[0])(pool, 1);    // the deleting destructor (the game's clean-up does the same two calls)
}

#ifdef OPF_SELFTEST
CreateFn Orig() { return g_testOrig ? g_testOrig : g_orig; }
DeleteFn OrigDtor() { return g_testOrigDtor ? g_testOrigDtor : g_origDtor; }
NonDelDtorFn OrigNonDelDtor() { return g_testOrigNonDelDtor ? g_testOrigNonDelDtor : g_origNonDelDtor; }
bool NonDeletingDtorCovered() { return g_nonDeletingDtorHooked || g_testNonDeletingDtor; }
#else
CreateFn Orig() { return g_orig; }
DeleteFn OrigDtor() { return g_origDtor; }
NonDelDtorFn OrigNonDelDtor() { return g_origNonDelDtor; }
bool NonDeletingDtorCovered() { return g_nonDeletingDtorHooked; }
#endif

// Exact size rule of FD3D12PoolAllocator::CreateNewPool (exe+0x251FAE0..0x251FB2C):
// DefaultPoolSize when minSize <= DefaultPoolSize, else min(MaxAllocationSize, RoundUpToPowerOfTwo(minSize)).
uint32_t PoolSizeFor(uint32_t defSize, uint32_t maxAlloc, uint32_t minSize)
{
    if (minSize <= defSize) return defSize;
    if (minSize > 0x80000000u) return maxAlloc;
    uint32_t p2 = 1;
    while (p2 < minSize) p2 <<= 1;
    return p2 < maxAlloc ? p2 : maxAlloc;
}

// Under g_lock: the slot of (alloc, type, size), or -1.
int FindSlot(const void* alloc, uint32_t type, uint32_t size)
{
    for (int i = 0; i < kMaxSpares; ++i)
        if (g_sp[i].state != kFree && g_sp[i].alloc == alloc && g_sp[i].type == type && g_sp[i].size == size) return i;
    return -1;
}

// Under g_lock: room for `size` more bytes, giving back (cancel) oldest DEFAULT video-memory spares.
bool MakeRoom(uint64_t size, const void* except, bool* evicted)
{
    const uint64_t cap = g_cap.load(std::memory_order_relaxed);
    if (size > cap) return false;
    uint64_t pinned = 0;
    for (int i = 0; i < kMaxSpares; ++i) {
        const Spare& s = g_sp[i];
        if (s.state == kFree || s.cancel) continue;
        const bool evictable = (s.state == kReady && s.alloc != except);
        if (!evictable) pinned += s.size;
    }
    if (pinned + size > cap) return false;
    while (g_bytes.load(std::memory_order_relaxed) + size > cap) {
        int old = -1;
        for (int i = 0; i < kMaxSpares; ++i) {
            const Spare& s = g_sp[i];
            if (s.state != kReady || s.cancel || s.alloc == except) continue;
            if (old < 0 || s.grew < g_sp[old].grew) old = i;
        }
        if (old < 0) return false;
        g_bytes.fetch_sub(g_sp[old].size, std::memory_order_relaxed);
        g_sp[old].cancel = true;  // our thread destroys it and frees the bytes
        g_sp[old].size = 0;
        if (evicted) *evicted = true;
    }
    return true;
}

// Under g_lock: queue one DEFAULT video-memory spare of (alloc, type, size) if absent.
bool RequestLocked(void* alloc, uint32_t type, uint32_t size, uint32_t defSize, bool countNoRoom, bool* wake)
{
    if (g_ending.load(std::memory_order_acquire) || !size) return false;
    const uint64_t order = ++g_growth;
    const int at = FindSlot(alloc, type, size);
    if (at >= 0) {
        g_sp[at].grew = order;
        return false;
    }
    bool evicted = false;
    if (MakeRoom(size, alloc, &evicted)) {
        for (int i = 0; i < kMaxSpares; ++i) {
            if (g_sp[i].state != kFree) continue;
            g_sp[i] = {alloc, type, size, defSize, nullptr, order, kPending, false};
            g_bytes.fetch_add(size, std::memory_order_relaxed);
            if (wake) *wake = true;
            return true;
        }
    }
    if (evicted && wake) *wake = true;
    if (countNoRoom) g_noRoom.fetch_add(1, std::memory_order_relaxed);
    return false;
}

void Request(void* alloc, uint32_t type, uint32_t size, uint32_t defSize, bool countNoRoom)
{
    bool wake = false;
    AcquireSRWLockExclusive(&g_lock);
    RequestLocked(alloc, type, size, defSize, countNoRoom, &wake);
    ReleaseSRWLockExclusive(&g_lock);
    if (wake && g_wake && !g_testNoThread) SetEvent(g_wake);
}

// ---- The menu spare's upload pool made ahead (spareup, S-051, 2026-12-17) ----
// GpuMenuShotSpare's make (CreateTexture2DFromImage -> UpdateResource) writes the 31.6 MB zero block of a 4K placeholder through
// RHILockTexture2D (write-only): the upload heap's big-block allocator (8 MB pools, up to 64 MB) has no pool for it, so on the
// render thread CreateNewPool makes a 32 MB upload pool (the next power of two) and FD3D12MemoryPool::Init maps it (the D3DKMT
// Lock2): 35-40 ms whenever UploadMemoryKeep's kept pool was handed back at a door (LoadPeakKeepsBack), 0.5 s into the map open
// (findings mapgap: 24 of 24 indoor first opens). Here that pool is made ahead on OPF-PoolAhead when the spare's zero block starts
// being prepared in a menu (GpuPoolSpareUploadAhead, ~0.3 s before the make), with the game's own CreateNewPool and the minimum size
// the game's own call for that upload used before (learned from it: allocator, resource type, minimum size); the hook hands it out
// only to a call of the same allocator and type whose pool size (default, or the minimum rounded up to a power of two, at most the
// allocator's maximum: UE 5.3 FD3D12PoolAllocator::CreateNewPool) is the same, after the same untouched check as the video spares.
// Identical as those: the pool the game gets is the one its own call would have made (same allocator, configuration, size, type,
// index, fresh free list). Requested only when the game may not hold that pool any more (review S2-1): never seen made, or an upload
// clean-up since the game last made or took it ran with a lag other than UploadMemoryKeep's session keep (LoadPeakKeepsBack's
// hand-back, MemoryRelief, the keep off, the game's 20 frames; UploadPoolFreeingCleanups). Upload memory is counted where the driver
// puts it (with AMD SAM / ReBAR often video memory: findings longsess), so a held one is given back with our other keeps (review
// S2-4): MemoryRelief / LoadPeakKeepsBack (the monitor's relief.upload) and LoadPeakDrain's loading screen near the budget. It is
// not in the video spares' bytes (a different allocator, outside their cap). Bound: one, held until 2 s after the menu's make or
// the end of the menu run that asked for it, at most kUpHoldCapMs.
// spareup2 (2026-12-17, run spareup-S1: our make in the menu still stalled the render thread on 2 of 7 first opens, 25-40 ms): the
// pool is made BEHIND THE DOOR'S LOADING SCREEN instead (GpuPoolSpareUploadBehindScreen, from the game thread after the screen's
// streaming started: StreamBehindDestinationUp, 576-1692 ms before the fade-in in spareup-S1's 33 screens), and only once the new
// place's arrival is over by the game thread's samples (review S1-1, gpu_menu_shot.cpp SpareUpScreenRule: use not rising and the
// pool 1.5 GB under the screen's highest; exits, whose arrival comes after that moment, are refused and left to the in-menu path).
// The game thread keeps sampling after the request until 1 s after the fade-in and gives the pool back (GpuPoolSpareUploadScreenBack)
// if the use climbs back toward the screen's highest. A screen request not made within kUpScreenMakeMs, or still pending when the
// fade-in begins (GpuPoolSpareUploadScreenFade), is dropped, never made in play (review S2-1). Such a pool ("screen" pool) belongs to
// that screen: LoadPeakKeepsBack's episode and LoadPeakDrain of THAT screen do not give it back (they are the reason it is needed: the
// hand-back took the game's own pool); at any later screen they give it back at once (review S2-2); MemoryRelief (RAM short) and
// VramDemote always do. It is held until the game takes it (the menu's make, or any upload of that pool size), 2 s after a menu make
// that did not take it, or until the next loading screen has been up for kUpNextScreenMs (given back behind that screen: it never
// rides through a later load). No time cap: only while UploadMemoryKeep keeps empty upload pools for the session (its shipped default), which
// would have kept the game's own pool through play had the door not been near the budget; otherwise the path is off. The in-menu
// request above stays as the fallback when no pool of ours is held (no screen make happened). Epic's ue5-main 982b0cbcab makes overflow pools for upload
// allocators too (default size); this one is sized for the one known big upload. At the game's end it is left as it is (review
// S3-1): the upload allocator is a member of the adapter's upload heap allocator, whose destructor is not a vtable call, so
// DtorHook never sees it; the devices' pool allocators go first (~FD3D12Adapter), which sets g_ending and stops our thread.
constexpr uint32_t kHeapUpload = 2;       // D3D12_HEAP_TYPE_UPLOAD
constexpr uint32_t kMaxAllocSize = 0x18;  // the allocator's MaxAllocationSize (kCreate: mov r15d,[rcx+18h] in the power-of-two case)
constexpr uint64_t kUpHoldCapMs = 20000;  // a ready upload spare is never held longer than this after its request
constexpr uint64_t kUpAfterMs = 2000;     // ... nor longer than this after the menu's make or the end of its menu run
// review S2-1: a screen request is made by our thread within this long or dropped (requested <= 350 ms after the area was in, the
// fade-in came >= 576 ms after it in spareup-S1's 33 screens, the make ~40 ms: it ends before the fade-in)
constexpr uint64_t kUpScreenMakeMs = 150;
// review S2-2: a screen pool goes back once a later loading screen has been up this long (a loading-state flicker of a frame or
// two does not give it back); at once when that screen hands our keeps back (LoadPeakKeepsBack's episode, LoadPeakDrain)
constexpr uint64_t kUpNextScreenMs = 200;
constexpr int kUpSeenN = 8;  // firstbuild2 (T5): was 4, filled by one door's own 16 MB calls (see UpLearn)
struct UpSeen {
    void* alloc;
    uint32_t type, minSize;
};
struct UpSpare {
    void* alloc;
    uint32_t type, minSize, size;
    void* pool;
    State state;
    uint64_t reqAt, madeAt, madeUs;
    uint64_t holdUntil;  // QPC: given back (ready) or dropped (pending) from then on
    bool screen;         // spareup2: requested behind a loading screen (belongs to it; see above)
};
UpSeen g_upSeen[kUpSeenN] = {};  // under g_lock: the last big upload pool calls, newest first (review4 S3-6: a repeat moves to the front)
UpSeen g_upPrefer = {};          // under g_lock (review4 S3-6): the allocator / type of the last call that took ours (a confirmed kind)
UpSpare g_up = {};               // under g_lock
std::atomic<bool> g_upOn{false};  // GpuMenuShotSpareUploadAhead (live, from GpuMenuShotSpare's monitor call)
std::atomic<bool> g_upRelief{false};  // MemoryRelief's own (RAM short) or VramDemote: our keeps go back, none is made (any pool of ours)
std::atomic<bool> g_upLoadPeak{false};  // spareup2: LoadPeakKeepsBack's episode: a pool made before this screen goes back (review S2-4)
// spareup2 fixes (game thread writes, our thread reads): the screen that requested is still behind its picture (the fade-in has not
// begun, review S2-1); the game thread's samples ask for the screen pool back (review S1-1); the fade-in's QPC (0 = not yet)
std::atomic<bool> g_upBehind{false}, g_upBackAsk{false};
std::atomic<uint64_t> g_upFadeQpc{0}, g_upScreenMadeQpc{0};
// review S2-1: the pool the game last made or took for a big upload (under g_lock) and the freeing clean-ups counted then
void* g_upHaveAlloc = nullptr;
uint32_t g_upHaveSize = 0, g_upHaveMark = 0;
#ifdef OPF_SELFTEST
int64_t g_testSince = -1;              // self-test: LoadingScreenSince() as if this many ms ago (0 = not loading); -1 real
int g_testKeepSession = -1;            // self-test: UploadKeepIsSession() as if 0 / 1; -1 real
int g_testUpKeep = -1;                 // self-test: -1 real; 0 the keep not hooked; 1 hooked with g_testUpMark freeing clean-ups
uint32_t g_testUpMark = 0;
uint64_t ScreenSinceQpc()
{
    if (g_testSince < 0) return LoadingScreenSince();
    return g_testSince == 0 ? 0 : Now() - MsToTicks(static_cast<uint64_t>(g_testSince));
}
bool KeepIsSession() { return g_testKeepSession >= 0 ? g_testKeepSession == 1 : UploadKeepIsSession(); }
bool UpFreeing(uint32_t* n)
{
    if (g_testUpKeep >= 0) return *n = g_testUpMark, g_testUpKeep == 1;
    return UploadPoolFreeingCleanups(n);
}
#else
uint64_t ScreenSinceQpc() { return LoadingScreenSince(); }
bool KeepIsSession() { return UploadKeepIsSession(); }
bool UpFreeing(uint32_t* n) { return UploadPoolFreeingCleanups(n); }
#endif
// events of the hook (render thread, under the allocator's lock), logged by our thread
std::atomic<uint64_t> g_upTakeAt{0}, g_upTakeMadeAt{0}, g_upTakeMadeUs{0}, g_upTakeSize{0};
std::atomic<uint64_t> g_upUnderAt{0}, g_upUnderUs{0}, g_upUnderSize{0}, g_upUnderWhy{0};
std::atomic<uint64_t> s_upTaken{0}, s_upUnder{0}, s_upMade{0}, s_upBack{0}, s_upScreenMade{0};

// ---- Streaming overflow UPLOAD pool spares (BigBlockAllocator: 16/32/64/96 MiB overflow pools) ----
// Standard UE 5.3 D3D12 RHI FD3D12UploadHeapAllocator::BigBlockAllocator (DefaultPoolSize 8 MiB, MaxAllocationSize 64 MiB)
// creates 16/32/64 MiB committed UPLOAD pools synchronously under its allocator CS on RenderThread whenever a streamed mesh,
// texture upload, or FRayTracingScene::InstanceUploadBuffer exceeds 8 MiB, blocking in D3D12/dxgmms2.sys (~8-38 ms on NVIDIA,
// ~35-40 ms on AMD SAM/ReBAR via VIDMM_CPU_HOST_APERTURE::MapRange on the single-threaded VidMmWorkerThreadProc).
// Enabled ONLY when the embedded non-deleting destructor call site (exe+0x24EFA87 -> 0x2515230) is verified and hooked so
// teardown quiescence covers 100% of FD3D12PoolAllocator destruction paths.
// Quiet-window scheduling: in play, new Lock2 maps and non-relief evictions/destroys wait for a quiet window after RT scene
// growth / upload pool activity and are paced apart so OPF-PoolAhead never contends with RenderThread's SceneBuffer residency
// or CreatePlacedResource VA updates on VidMmWorkerThreadProc. Behind loading screens (when not draining), spares build at once
// including session-peak pre-warm. On 16 GB+ GPUs with >= 2 GiB VRAM headroom, BigBlockAllocator's MaxAllocationSize is safely
// raised from 64 -> 96 MiB so dense RT scenes (>2.39M instances) remain pooled instead of hitting every-frame standalone maps.
constexpr uint32_t kUpStreamBaseMaxPoolSize = 64u << 20;
constexpr uint32_t kUpStreamRaisedMaxPoolSize = 96u << 20;
constexpr uint64_t kUpStreamCapMaxBase = 192ull << 20;
constexpr uint64_t kUpStreamCapMaxHigh = 320ull << 20;
constexpr uint64_t kUpStreamCapMaxUltra = 480ull << 20;
constexpr uint64_t kUpStreamIdleTtlMs = 180000;  // 3 minutes idle TTL
constexpr uint32_t kUpStreamDefaultQuietMs = 1000;
constexpr uint32_t kUpStreamDefaultPaceMs = 350;
constexpr uint64_t kUpStreamHighVramMinBudget = 14000ull << 20;  // 16 GB+ class GPU
constexpr uint64_t kUpStreamHighVramMinFree = 2048ull << 20;     // >= 2 GiB free VRAM -> 320 MiB ladder
constexpr uint64_t kUpStreamUltraVramMinFree = 4096ull << 20;    // >= 4 GiB free VRAM -> 480 MiB 4-frame-in-flight ladder

struct UpStreamSpare {
    void* alloc;
    uint32_t type, minSize, size;
    void* pool;
    uint64_t touched;  // QPC of last request/ready/refresh (for LRU eviction and idle TTL)
    State state;
    bool cancel;
};
struct UpStreamLearned {
    void* alloc;
    uint32_t type, defSize, maxAlloc;
};
UpStreamSpare g_upStream[kMaxUpStream] = {};     // under g_lock
UpStreamLearned g_upStreamLearned = {};          // under g_lock: learned BigBlockAllocator for proactive hints
std::atomic<bool> g_upStreamOn{false};           // GpuPoolSpareUploadStream (live; off by default in self-test until enabled)
std::atomic<bool> g_upStreamRelief{false};       // MemoryRelief / VramDemote / LoadPeakKeepsBack -> cap 0, drain immediately
std::atomic<uint64_t> g_upStreamCap{0};          // bytes streaming upload spares may hold now
std::atomic<uint64_t> g_upStreamBytes{0};        // bytes held or pending/making (excluding cancelled slots)
std::atomic<uint64_t> g_upStreamBurstAt{0};      // QPC of last RT scene create or upload overflow pool call
std::atomic<uint64_t> g_upStreamLastOpAt{0};     // QPC of last OPF-PoolAhead upload spare create/destroy completion
std::atomic<uint32_t> g_upStreamQuietMs{kUpStreamDefaultQuietMs};
std::atomic<uint32_t> g_upStreamPaceMs{kUpStreamDefaultPaceMs};
std::atomic<uint32_t> g_upStreamMaxAlloc{kUpStreamBaseMaxPoolSize};
std::atomic<uint32_t> g_upStreamPeakBucket{0};
std::atomic<bool> g_upStreamHighVram{false};
std::atomic<bool> g_upStreamRaisedMax{false};
bool g_upStreamRaisedLogged = false;
std::atomic<uint64_t> s_upStreamTaken{0}, s_upStreamMade{0}, s_upStreamMadeUs{0}, s_upStreamMadeMaxUs{0};
std::atomic<uint64_t> s_upStreamUnder{0}, s_upStreamUnderUs{0}, s_upStreamUnderMaxUs{0};
std::atomic<uint64_t> s_upStreamBack{0}, s_upStreamHints{0}, s_upStreamNoRoom{0};
std::atomic<uint64_t> s_upStreamBktTaken[4]{}, s_upStreamBktUnder[4]{};  // 0:16M, 1:32M, 2:64M, 3:96M
#ifdef OPF_SELFTEST
int g_testUpStreamLoading = -100;  // -100 = real LoadingScreenNow(); else override (0/1/-1)
int g_testUpStreamHighVram = -1;   // -1 = real LatestGameVram(); 0 = base(192); 1 = high(320); 2 = ultra(480)
#endif

inline int UpStreamBucketIdx(uint32_t size)
{
    if (size <= (16u << 20)) return 0;
    if (size <= (32u << 20)) return 1;
    if (size <= (64u << 20)) return 2;
    return 3;
}

inline int UpStreamLoadingNow()
{
#ifdef OPF_SELFTEST
    if (g_testUpStreamLoading != -100) return g_testUpStreamLoading;
#endif
    return LoadingScreenNow();
}

bool UpStreamEnabled()
{
    return g_on.load(std::memory_order_relaxed) && !g_broken.load(std::memory_order_relaxed) &&
           !g_ending.load(std::memory_order_acquire) && g_upStreamOn.load(std::memory_order_relaxed) &&
           NonDeletingDtorCovered();
}

int UpStreamTargetDepth(uint32_t want, uint64_t cap)
{
    if (want == 0 || want > kUpStreamRaisedMaxPoolSize || cap < want) return 0;
    if (want <= (16u << 20)) return cap >= (448ull << 20) ? 6 : (cap >= (96ull << 20) ? 2 : 1);
    if (want <= (32u << 20)) return cap >= (448ull << 20) ? 4 : (cap >= (256ull << 20) ? 3 : (cap >= (80ull << 20) ? 2 : 1));
    if (want <= (64u << 20)) return cap >= (448ull << 20) ? 4 : (cap >= (256ull << 20) ? 3 : (cap >= (192ull << 20) ? 2 : 1));
    return cap >= (256ull << 20) ? 2 : 1;  // 96 MiB raised bucket: depth 2 at 320+ MiB cap
}

// Target depth when refilling on-the-fly during active play vs behind a loading screen:
// A 64-96 MiB Lock2 map blocks Windows' single-threaded VidMmWorkerThreadProc for 30-55 ms (>2 real frames), causing a
// guaranteed GPU stall if run during active play. When loading-screen pre-warm is active (cap >= 320 MiB), the 3-4 frame
// in-flight ring of 64 MiB pools is pre-warmed behind loading screens (0 ms in play) and retained by UploadMemoryKeep for
// the session, so active play never speculatively triggers >=64 MiB Lock2 maps (loading screens replenish them for free).
// Smaller 16/32 MiB buckets refill to at most depth 1 during quiet play windows.
int UpStreamPlayRefillDepth(uint32_t want, uint64_t cap)
{
    const int full = UpStreamTargetDepth(want, cap);
    if (full <= 0) return 0;
    if (UpStreamLoadingNow() != 1 && g_upStreamQuietMs.load(std::memory_order_relaxed) > 0 && cap >= kUpStreamCapMaxHigh) {
        if (want >= (64u << 20)) return 0;
        return 1;
    }
    return full;
}

// Under g_lock: count active (pending/making/ready, non-cancelled) spares of (alloc, type, size).
int UpStreamCountLocked(const void* alloc, uint32_t type, uint32_t size)
{
    int n = 0;
    for (const UpStreamSpare& s : g_upStream)
        if (s.state != kFree && !s.cancel && s.alloc == alloc && s.type == type && s.size == size) ++n;
    return n;
}

// Under g_lock: make room for `need` bytes by cancelling oldest ready spares of OTHER sizes (never cancelling same bucket or in-flight).
bool UpStreamMakeRoomLocked(uint64_t need, uint32_t keepSize, bool* evicted)
{
    const uint64_t cap = g_upStreamCap.load(std::memory_order_relaxed);
    if (need == 0 || need > cap) return false;
    uint64_t pinned = 0;
    for (const UpStreamSpare& s : g_upStream) {
        if (s.state == kFree || s.cancel) continue;
        const bool evictable = (s.state == kReady && s.size != keepSize);
        if (!evictable) pinned += s.size;
    }
    if (pinned + need > cap) return false;
    while (g_upStreamBytes.load(std::memory_order_relaxed) + need > cap) {
        int old = -1;
        for (int i = 0; i < kMaxUpStream; ++i) {
            const UpStreamSpare& s = g_upStream[i];
            if (s.state != kReady || s.cancel || s.size == keepSize) continue;
            if (old < 0 || s.touched < g_upStream[old].touched) old = i;
        }
        if (old < 0) return false;
        g_upStreamBytes.fetch_sub(g_upStream[old].size, std::memory_order_relaxed);
        g_upStream[old].cancel = true;
        g_upStream[old].size = 0;
        if (evicted) *evicted = true;
    }
    return true;
}

// Under g_lock: queue streaming overflow upload spares of (alloc, type, size) up to `targetDepth`.
bool UpStreamQueueLocked(void* alloc, uint32_t type, uint32_t size, int targetDepth, bool countNoRoom, bool* wake)
{
    if (g_ending.load(std::memory_order_acquire) || g_upStreamRelief.load(std::memory_order_relaxed) || LoadPeakDrainNow())
        return false;
    if (!alloc || !size || size > kUpStreamRaisedMaxPoolSize || targetDepth <= 0) return false;
    const uint64_t now = Now();
    // Refresh timestamp of existing spares of this bucket so active buckets stay warm against TTL and LRU.
    for (UpStreamSpare& s : g_upStream)
        if (s.state != kFree && !s.cancel && s.alloc == alloc && s.type == type && s.size == size) s.touched = now;
    bool queuedAny = false;
    while (UpStreamCountLocked(alloc, type, size) < targetDepth) {
        bool evicted = false;
        if (!UpStreamMakeRoomLocked(size, size, &evicted)) {
            if (evicted && wake) *wake = true;
            if (countNoRoom && !queuedAny) s_upStreamNoRoom.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        int freeIdx = -1;
        for (int i = 0; i < kMaxUpStream; ++i)
            if (g_upStream[i].state == kFree) {
                freeIdx = i;
                break;
            }
        if (freeIdx < 0) {
            if (evicted && wake) *wake = true;
            break;
        }
        g_upStream[freeIdx] = {alloc, type, size, size, nullptr, now, kPending, false};
        g_upStreamBytes.fetch_add(size, std::memory_order_relaxed);
        queuedAny = true;
        if (wake) *wake = true;
    }
    return queuedAny;
}

uint32_t PoolSizeFor(const void* alloc, uint32_t minSize)
{
    const uint32_t def = F<uint32_t>(const_cast<void*>(alloc), kDefaultPoolSize);
    if (minSize <= def) return def;
    uint64_t s = 1;
    while (s < minSize) s <<= 1;
    const uint32_t mx = F<uint32_t>(const_cast<void*>(alloc), kMaxAllocSize);
    return s < mx ? static_cast<uint32_t>(s) : mx;
}

// Under g_lock: remember a big upload pool call. firstbuild2 (T5, the session's first door): one entry per allocator, type and POOL
// size (the newest minimum kept), not per minimum: in all six T5 launches the door's own load made four 16 MB pool calls of other
// minimums after the save load's 32 MB ones and pushed them out of the 4 entries, so the first menu's spare found "no upload of this
// size seen yet" and the game made its 32 MB pool under its lock in the open (42-45 ms)
void UpLearn(void* alloc, uint32_t type, uint32_t minSize)
{
    const uint32_t size = PoolSizeFor(alloc, minSize);
    int at = kUpSeenN - 1;  // review4 S3-6: newest first; a repeat (same allocator, type, pool size) moves to the front, else the oldest goes
    for (int i = 0; i < kUpSeenN; ++i)
        if (g_upSeen[i].alloc == alloc && g_upSeen[i].type == type && PoolSizeFor(alloc, g_upSeen[i].minSize) == size) {
            at = i;
            break;
        }
    for (int i = at; i > 0; --i) g_upSeen[i] = g_upSeen[i - 1];
    g_upSeen[0] = {alloc, type, minSize};
}

void UpWake()
{
    if (g_wake && !g_testNoThread) SetEvent(g_wake);
}

// review S2-1: under g_lock: the game now holds a pool of this size in this allocator (made or taken); kept pools go only at a
// freeing clean-up, counted from here
void UpHave(void* alloc, uint32_t size)
{
    uint32_t n = 0;
    UpFreeing(&n);
    g_upHaveAlloc = alloc;
    g_upHaveSize = size;
    g_upHaveMark = n;
}

// The hook's path for a big upload pool (larger than the allocator's default): our ready menu spare, or a ready
// streaming overflow upload spare, or the game's call.
// why codes for the log: 1 none made ahead, 2 ours of another allocator / type / size, 3 ours still being made,
// 4 GpuMenuShotSpareUploadAhead off, 5 GpuPoolSpareAhead off (no log for 4 and 5: review S3-3)
void* UpHook(void* self, uint16_t index, uint32_t minSize, uint32_t type, bool on)
{
    const bool upOn = on && g_upOn.load(std::memory_order_relaxed);
    const bool streamOn = on && g_upStreamOn.load(std::memory_order_relaxed) && NonDeletingDtorCovered();
    const uint32_t defSize = F<uint32_t>(self, kDefaultPoolSize);
    uint32_t maxAlloc = F<uint32_t>(self, kMaxAllocSize);
    // On 16 GB+ GPUs with >= 2 GiB VRAM headroom, safely raise the stock 64 MiB BigBlockAllocator ceiling to 96 MiB
    // so dense RT scenes (>2.39M instances, >64 MiB InstanceUploadBuffer) remain pooled instead of standalone-mapping every frame.
    if (streamOn && !g_upStreamRelief.load(std::memory_order_relaxed) && !LoadPeakDrainNow() &&
        g_upStreamHighVram.load(std::memory_order_relaxed) && defSize == (8u << 20) &&
        F<uint64_t>(self, kMaxAllocSize) == static_cast<uint64_t>(kUpStreamBaseMaxPoolSize)) {
        F<uint64_t>(self, kMaxAllocSize) = kUpStreamRaisedMaxPoolSize;
        maxAlloc = kUpStreamRaisedMaxPoolSize;
        g_upStreamMaxAlloc.store(kUpStreamRaisedMaxPoolSize, std::memory_order_release);
        g_upStreamRaisedMax.store(true, std::memory_order_relaxed);
    }
    const uint32_t want = PoolSizeFor(self, minSize);
    if (streamOn) g_upStreamBurstAt.store(Now(), std::memory_order_relaxed);
    void* pool = nullptr;
    bool fromMenuSpare = false;
    bool fromStreamSpare = false;
    uint64_t madeAt = 0, madeUs = 0, why = upOn ? 1 : on ? 4 : 5;
    AcquireSRWLockExclusive(&g_lock);
    UpLearn(self, type, minSize);
    if (streamOn && want > defSize && maxAlloc > defSize && want <= kUpStreamRaisedMaxPoolSize) {
        g_upStreamLearned = {self, type, defSize, maxAlloc};
        util::AtomicMax(g_upStreamPeakBucket, want);
    }
    if (upOn && g_up.state == kReady) {
        if (g_up.alloc == self && g_up.type == type && g_up.size == want) {
            pool = g_up.pool;
            madeAt = g_up.madeAt;
            madeUs = g_up.madeUs;
            g_up = {};
            g_upPrefer = {self, type, minSize};  // review4 S3-6: the kind a make of ours was taken by: asked first from now on
            fromMenuSpare = true;
        } else why = 2;
    } else if (upOn && (g_up.state == kPending || g_up.state == kMaking)) why = 3;
    if (!pool && streamOn && !g_ending.load(std::memory_order_acquire)) {
        int best = -1;
        for (int i = 0; i < kMaxUpStream; ++i) {
            const UpStreamSpare& s = g_upStream[i];
            if (s.state == kReady && !s.cancel && s.alloc == self && s.type == type && s.size == want) {
                if (best < 0 || s.touched < g_upStream[best].touched) best = i;
            }
        }
        if (best >= 0) {
            pool = g_upStream[best].pool;
            g_upStreamBytes.fetch_sub(g_upStream[best].size, std::memory_order_relaxed);
            g_upStream[best] = {};
            fromStreamSpare = true;
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (pool && !Untouched(pool, want, type)) {  // never seen: left alone, the key goes off (as for the video spares)
        g_bad.fetch_add(1, std::memory_order_relaxed);
        g_broken.store(true, std::memory_order_relaxed);
        pool = nullptr;
        fromMenuSpare = false;
        fromStreamSpare = false;
    }
    bool wake = false;
    if (pool) {
        Place(pool, index);
        AcquireSRWLockExclusive(&g_lock);
        UpHave(self, want);
        if (streamOn && !g_broken.load(std::memory_order_relaxed) && !g_ending.load(std::memory_order_acquire) &&
            !g_upStreamRelief.load(std::memory_order_relaxed) && want > defSize && want <= maxAlloc &&
            want <= kUpStreamRaisedMaxPoolSize) {
            const uint64_t cap = g_upStreamCap.load(std::memory_order_relaxed);
            UpStreamQueueLocked(self, type, want, UpStreamPlayRefillDepth(want, cap), true, &wake);
            // Proactive ladder: seeing a 16 MiB upload surge warms 32 MiB ahead so even the first 32 MiB surge is 0 ms.
            if (want == (16u << 20) && (32u << 20) <= maxAlloc && cap >= (64ull << 20)) {
                const int d32 = cap >= (256ull << 20) ? UpStreamPlayRefillDepth(32u << 20, cap) : 1;
                if (UpStreamCountLocked(self, type, 32u << 20) < d32)
                    UpStreamQueueLocked(self, type, 32u << 20, d32, false, &wake);
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
        if (fromMenuSpare) {
            g_upTakeMadeAt.store(madeAt, std::memory_order_relaxed);
            g_upTakeMadeUs.store(madeUs, std::memory_order_relaxed);
            g_upTakeSize.store(want, std::memory_order_relaxed);
            g_upTakeAt.store(Now(), std::memory_order_release);
            s_upTaken.fetch_add(1, std::memory_order_relaxed);
            wake = true;
        } else if (fromStreamSpare) {
            s_upStreamTaken.fetch_add(1, std::memory_order_relaxed);
            s_upStreamBktTaken[UpStreamBucketIdx(want)].fetch_add(1, std::memory_order_relaxed);
        }
        if (wake) UpWake();
        return pool;
    }
    const uint64_t t0 = Now();
    pool = Orig()(self, index, minSize, type);
    const uint64_t t1 = Now();
    const uint64_t us = Us(t1 - t0);
    if (streamOn) g_upStreamBurstAt.store(t1, std::memory_order_relaxed);
    AcquireSRWLockExclusive(&g_lock);
    if (pool) UpHave(self, want);
    if (streamOn && !g_broken.load(std::memory_order_relaxed) && !g_ending.load(std::memory_order_acquire) &&
        !g_upStreamRelief.load(std::memory_order_relaxed) && want > defSize && want <= maxAlloc &&
        want <= kUpStreamRaisedMaxPoolSize) {
        const uint64_t cap = g_upStreamCap.load(std::memory_order_relaxed);
        UpStreamQueueLocked(self, type, want, UpStreamPlayRefillDepth(want, cap), true, &wake);
        if (want == (16u << 20) && (32u << 20) <= maxAlloc && cap >= (64ull << 20)) {
            const int d32 = cap >= (256ull << 20) ? UpStreamPlayRefillDepth(32u << 20, cap) : 1;
            if (UpStreamCountLocked(self, type, 32u << 20) < d32)
                UpStreamQueueLocked(self, type, 32u << 20, d32, false, &wake);
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    s_upUnder.fetch_add(1, std::memory_order_relaxed);
    if (streamOn) {
        s_upStreamUnder.fetch_add(1, std::memory_order_relaxed);
        s_upStreamBktUnder[UpStreamBucketIdx(want)].fetch_add(1, std::memory_order_relaxed);
        s_upStreamUnderUs.fetch_add(us, std::memory_order_relaxed);
        util::AtomicMax(s_upStreamUnderMaxUs, us);
    }
    if (upOn) {  // review S3-3: logged (and our thread woken) only while the switch is on
        g_upUnderUs.store(us, std::memory_order_relaxed);
        g_upUnderSize.store(want, std::memory_order_relaxed);
        g_upUnderWhy.store(why, std::memory_order_relaxed);
        g_upUnderAt.store(Now(), std::memory_order_release);
        wake = true;
    }
    if (wake) UpWake();
    return pool;
}

// Our thread: the hook's events as log lines (one per event; the last one wins if two fall between wakes).
void UpLogEvents()
{
    if (const uint64_t at = g_upTakeAt.exchange(0, std::memory_order_acquire)) {
        const uint64_t made = g_upTakeMadeAt.load(std::memory_order_relaxed);
        Log("[poolspare] upload pool for the menu spare: TAKEN from ours by the game's allocation (no pool made on its thread); %llu MB, "
            "made %.0f ms before on OPF-PoolAhead in %.1f ms",
            static_cast<unsigned long long>(g_upTakeSize.load(std::memory_order_relaxed) >> 20),
            made && at > made ? Us(at - made) / 1000.0 : -1.0, g_upTakeMadeUs.load(std::memory_order_relaxed) / 1000.0);
    }
    if (g_upUnderAt.exchange(0, std::memory_order_acquire)) {
        static const char* const kWhy[] = {"-", "none made ahead", "ours is for another allocator, type or size", "ours still being made",
                                           "GpuMenuShotSpareUploadAhead off", "GpuPoolSpareAhead off"};
        const uint64_t w = g_upUnderWhy.load(std::memory_order_relaxed);
        Log("[poolspare] upload pool of %llu MB made by the game under its lock (the calling thread waited %.1f ms): %s",
            static_cast<unsigned long long>(g_upUnderSize.load(std::memory_order_relaxed) >> 20),
            g_upUnderUs.load(std::memory_order_relaxed) / 1000.0, kWhy[w < 6 ? w : 0]);
    }
}

// Our thread: give back an old or unwanted ready upload spare, or make a requested one. True: did something (call again).
bool UpWork(DWORD* retryMs)
{
    UpLogEvents();
    void* destroy = nullptr;
    void* alloc = nullptr;
    uint32_t type = 0, minSize = 0, size = 0;
    const char* why = nullptr;
    const char* dropWhy = nullptr;
    AcquireSRWLockExclusive(&g_lock);
    if (g_ending.load(std::memory_order_relaxed)) {
        ReleaseSRWLockExclusive(&g_lock);
        return false;
    }
    const bool on = g_on.load(std::memory_order_relaxed) && !g_broken.load(std::memory_order_relaxed) && g_upOn.load(std::memory_order_relaxed);
    // review S2-4: upload memory may be video memory (SAM / ReBAR): given back with our other keeps (MemoryRelief, LoadPeakKeepsBack)
    // and behind LoadPeakDrain's loading screen near the budget. spareup2: a screen pool (made behind a screen once its arrival was
    // over) is not given back by THAT screen's LoadPeakKeepsBack / LoadPeakDrain (review S2-2: only that one: own), only by
    // MemoryRelief, the game thread's samples (the use climbing back toward the screen's highest, review S1-1), UploadMemoryKeep no
    // longer keeping for the session (review S3-1), and a later loading screen (at once when it hands our keeps back, else 200 ms up)
    const bool relief = g_upRelief.load(std::memory_order_relaxed);
    const bool screen = g_up.state != kFree && g_up.screen;
    const uint64_t now = Now();
    const uint64_t since = screen ? ScreenSinceQpc() : 0;  // the loading screen up now began then (0 = none)
    const bool later = screen && since && since > g_up.reqAt;  // ... and it is a later screen than the one that asked
    const bool own = screen && !later;                         // the screen that asked (or play after it)
    const bool loadPeak = !own && g_upLoadPeak.load(std::memory_order_relaxed);
    const bool drain = g_up.state != kFree && !own && LoadPeakDrainNow();
    const uint64_t nextMs = MsToTicks(kUpNextScreenMs);
    const bool nextScreen = later && now >= since + nextMs;
    const bool backAsk = screen && g_upBackAsk.load(std::memory_order_relaxed);
    // review S3-1: UploadMemoryKeep no longer keeping for the session; review S3-2: the loading state no longer tracked (the next-screen
    // bound needs it): both give a screen pool back
#ifdef OPF_SELFTEST
    const bool noKeep = screen && (!KeepIsSession() || (g_testSince < 0 && LoadingScreenNow() < 0));
#else
    const bool noKeep = screen && (!KeepIsSession() || LoadingScreenNow() < 0);
#endif
    if (g_up.state == kReady) {
        if (!on || relief || loadPeak || drain || nextScreen || backAsk || noKeep || now >= g_up.holdUntil) {
            destroy = g_up.pool;
            why = !on         ? "switched off"
                  : relief   ? (screen ? "our keeps are given back (MemoryRelief)" : "our keeps are given back (MemoryRelief or LoadPeakKeepsBack)")
                  : loadPeak ? (screen ? "a later loading screen gives our keeps back (LoadPeakKeepsBack)" : "our keeps are given back (LoadPeakKeepsBack)")
                  : drain    ? "a loading screen near the video memory budget (LoadPeakDrain)"
                  : backAsk  ? "the video memory use climbed back toward this loading screen's highest (the new place's arrival came after our make)"
                  : noKeep   ? "UploadMemoryKeep no longer keeps upload pools for the session, or the loading state is no longer tracked"
                  : nextScreen ? "the next loading screen began (made behind the last one; it never rides through a later load)"
                               : "not taken by the menu's make (a kept pool of that size fitted, or no make came)";
            g_up = {};
        } else if (retryMs) {
            uint64_t left = Us(g_up.holdUntil - now) / 1000 + 1;
            if (screen) {  // spareup2: look again for the next loading screen (the game thread also wakes us at its start)
                const uint64_t toNext = later ? Us(since + nextMs - now) / 1000 + 1 : 1000;
                if (left > toNext) left = toNext;
            }
            if (*retryMs > left) *retryMs = static_cast<DWORD>(left);
        }
    } else if (g_up.state == kPending) {
        // review S2-1: a screen request is made only while its screen is still behind the picture and within kUpScreenMakeMs
        const bool late = screen && (!g_upBehind.load(std::memory_order_relaxed) || now >= g_up.holdUntil);
        if (!on || relief || loadPeak || nextScreen || backAsk || noKeep || late || now >= g_up.holdUntil) {
            if (screen)  // logged after the lock
                dropWhy = late ? (!g_upBehind.load(std::memory_order_relaxed) ? "the fade-in began before our thread got to it"
                                                                               : "not made within 150 ms of the request (our thread was busy)")
                          : backAsk ? "the video memory use climbed back toward the screen's highest"
                          : noKeep ? "UploadMemoryKeep no longer keeps upload pools for the session" : "switched off or our keeps given back";
            g_up = {};
        } else if (drain) {
            if (retryMs && *retryMs > 250) *retryMs = 250;
        } else {
            g_up.state = kMaking;
            alloc = g_up.alloc;
            type = g_up.type;
            minSize = g_up.minSize;
            size = g_up.size;
        }
    }
    if (destroy || alloc) ++g_inFlightCount;  // DtorHook waits unconditionally until g_inFlightCount == 0
    ReleaseSRWLockExclusive(&g_lock);
    if (dropWhy) Log("[poolspare] upload pool request behind the loading screen dropped, never made: %s", dropWhy);
    if (destroy) {
        DestroyPool(destroy);
        s_upBack.fetch_add(1, std::memory_order_relaxed);
        AcquireSRWLockExclusive(&g_lock);
        if (g_inFlightCount > 0) --g_inFlightCount;
        const bool wakeEnd = (g_inFlightCount == 0);
        ReleaseSRWLockExclusive(&g_lock);
        if (wakeEnd) WakeAllConditionVariable(&g_cv);
        Log("[poolspare] upload pool for the menu spare given back unused: %s", why);
        return true;
    }
    if (!alloc) return false;
    const uint64_t t0 = Now();
    void* const pool = Orig()(alloc, kSpareIndex, minSize, type);  // the game's own call, with the minimum size its call used
    const uint64_t t1 = Now();
    const uint64_t us = Us(t1 - t0);
    const bool fresh = pool && Untouched(pool, size, type);
    bool keep = false, wasScreen = false;
    bool wakeEnd = false;
    AcquireSRWLockExclusive(&g_lock);
    const bool ending = g_ending.load(std::memory_order_acquire);
    if (g_up.state == kMaking && g_up.alloc == alloc) {
        wasScreen = g_up.screen;
        keep = fresh && !ending && g_on.load(std::memory_order_relaxed) && g_upOn.load(std::memory_order_relaxed) &&
               !g_upRelief.load(std::memory_order_relaxed) &&
               (g_up.screen ? !g_upBackAsk.load(std::memory_order_relaxed) && KeepIsSession()
                            : !g_upLoadPeak.load(std::memory_order_relaxed));
        if (keep) {
            g_up.pool = pool;
            g_up.state = kReady;
            g_up.madeAt = Now();
            g_up.madeUs = us;
            if (g_up.screen) {
                g_up.holdUntil = ~0ull;  // review S2-1: the 150 ms bound was for the make only
                g_upScreenMadeQpc.store(g_up.madeAt, std::memory_order_relaxed);
            }
        } else {
            g_up = {};
        }
    }
    bool destroy2 = false;
    if (pool && fresh && !keep) {
        if (ending && g_endRetireCount < kMaxEndRetire) {
            g_endRetire[g_endRetireCount++] = pool;
        } else {
            destroy2 = true;
        }
    }
    if (!destroy2) {
        if (g_inFlightCount > 0) --g_inFlightCount;
        wakeEnd = (g_inFlightCount == 0);
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (wakeEnd) WakeAllConditionVariable(&g_cv);
    if (pool && !fresh) {
        g_bad.fetch_add(1, std::memory_order_relaxed);
        g_broken.store(true, std::memory_order_relaxed);
    } else if (destroy2) {
        DestroyPool(pool);
        s_upBack.fetch_add(1, std::memory_order_relaxed);
        AcquireSRWLockExclusive(&g_lock);
        if (g_inFlightCount > 0) --g_inFlightCount;
        const bool wakeAfter = (g_inFlightCount == 0);
        ReleaseSRWLockExclusive(&g_lock);
        if (wakeAfter) WakeAllConditionVariable(&g_cv);
    }
    if (wasScreen && pool) {  // review S2-1: the make's end against the fade-in (the game thread logs it at the fade-in too)
        const uint64_t fade = g_upFadeQpc.load(std::memory_order_relaxed);
        if (fade || !g_upBehind.load(std::memory_order_relaxed))
            Log("[poolspare] upload pool behind the loading screen: the make ended %.1f ms AFTER the fade-in began (%s)",
                fade && t1 > fade ? Us(t1 - fade) / 1000.0 : -1.0, keep ? "kept" : "given back");
    }
    if (keep) {
        s_upMade.fetch_add(1, std::memory_order_relaxed);
        if (wasScreen) s_upScreenMade.fetch_add(1, std::memory_order_relaxed);
        Log("[poolspare] upload pool for the menu spare made ahead %son OPF-PoolAhead (tid %lu): %u MB in %.1f ms (minimum %u bytes, as "
            "the game's own call); ready for the spare's upload", wasScreen ? "behind the loading screen " : "", GetCurrentThreadId(),
            size >> 20, us / 1000.0, minSize);
    }
    return true;
}

// Our thread: retire cancelled / over-cap / relief / idle-expired streaming overflow UPLOAD spares first,
// then make one pending spare outside every allocator lock. In play, non-emergency Lock2 maps and destroys wait
// for a quiet window after RT scene / upload burst activity and are paced apart so OPF-PoolAhead never contends
// with RenderThread on the single-threaded VidMmWorkerThreadProc. Behind loading screens, spares build at once
// including session-peak pre-warm. True: did something (call again).
bool UpStreamWork(DWORD* retryMs)
{
    if (g_upStreamRaisedMax.load(std::memory_order_relaxed) && !g_upStreamRaisedLogged) {
        g_upStreamRaisedLogged = true;
        Log("[poolspare] upload stream: raised BigBlockAllocator MaxAllocationSize 64 -> 96 MiB (16 GB+ VRAM headroom)");
    }
    void* toDestroy = nullptr;
    void* alloc = nullptr;
    uint32_t type = 0, minSize = 0, size = 0;
    int slot = -1;
    AcquireSRWLockExclusive(&g_lock);
    if (g_ending.load(std::memory_order_acquire)) {
        ReleaseSRWLockExclusive(&g_lock);
        return false;
    }
    const bool effOn = g_on.load(std::memory_order_relaxed) && !g_broken.load(std::memory_order_relaxed) &&
                       g_upStreamOn.load(std::memory_order_relaxed) && NonDeletingDtorCovered() &&
                       !g_upStreamRelief.load(std::memory_order_relaxed);
    const bool drain = LoadPeakDrainNow();
    const bool emergency = !effOn || drain;
    const uint64_t effCap = emergency ? 0 : g_upStreamCap.load(std::memory_order_relaxed);
    const uint64_t now = Now();
    const uint64_t ttlTicks = MsToTicks(kUpStreamIdleTtlMs);
    const bool inLoad = (UpStreamLoadingNow() == 1);

    // Compute remaining quiet/pace delay in play (0 behind a loading screen or when quiet/pace elapsed).
    uint64_t quietWaitMs = 0;
    if (!inLoad) {
        const uint32_t qMs = g_upStreamQuietMs.load(std::memory_order_relaxed);
        if (qMs > 0) {
            const uint64_t lastBurst = g_upStreamBurstAt.load(std::memory_order_relaxed);
            if (lastBurst) {
                const uint64_t until = lastBurst + MsToTicks(qMs);
                if (now < until) {
                    const uint64_t left = Us(until - now) / 1000 + 1;
                    if (left > quietWaitMs) quietWaitMs = left;
                }
            }
        }
        const uint32_t pMs = g_upStreamPaceMs.load(std::memory_order_relaxed);
        if (pMs > 0) {
            const uint64_t lastOp = g_upStreamLastOpAt.load(std::memory_order_relaxed);
            if (lastOp) {
                const uint64_t until = lastOp + MsToTicks(pMs);
                if (now < until) {
                    const uint64_t left = Us(until - now) / 1000 + 1;
                    if (left > quietWaitMs) quietWaitMs = left;
                }
            }
        }
    }
    const bool quietOk = (quietWaitMs == 0);
    bool needQuietRetry = false;

    // Pass 1: drop cancelled/disabled/draining pending slots (no D3D work); destroy ready spares immediately on
    // emergency (off / relief / load drain), or after quiet/pace for non-emergency cancelled/TTL expirations.
    for (int i = 0; i < kMaxUpStream && !toDestroy; ++i) {
        UpStreamSpare& s = g_upStream[i];
        if (s.state == kPending && (s.cancel || emergency)) {
            if (!s.cancel) g_upStreamBytes.fetch_sub(s.size, std::memory_order_relaxed);
            s = {};
        } else if (s.state == kReady && emergency) {
            if (!s.cancel) g_upStreamBytes.fetch_sub(s.size, std::memory_order_relaxed);
            toDestroy = s.pool;
            s = {};
        } else if (s.state == kReady && s.cancel) {
            if (quietOk) {
                toDestroy = s.pool;
                s = {};
            } else {
                needQuietRetry = true;
            }
        } else if (s.state == kReady && ttlTicks > 0 && now >= s.touched + ttlTicks) {
            if (quietOk) {
                g_upStreamBytes.fetch_sub(s.size, std::memory_order_relaxed);
                toDestroy = s.pool;
                s = {};
            } else {
                needQuietRetry = true;
            }
        }
    }
    // Pass 2: enforce effCap (oldest touched first; ready destroys gated on quietOk unless emergency).
    while (!toDestroy && g_upStreamBytes.load(std::memory_order_relaxed) > effCap) {
        int old = -1;
        for (int i = 0; i < kMaxUpStream; ++i) {
            const UpStreamSpare& s = g_upStream[i];
            if ((s.state == kReady || s.state == kPending) && !s.cancel && (old < 0 || s.touched < g_upStream[old].touched))
                old = i;
        }
        if (old < 0) break;  // only in-flight kMaking slots left; discarded when Orig() returns
        if (g_upStream[old].state == kReady && !emergency && !quietOk) {
            needQuietRetry = true;
            break;
        }
        g_upStreamBytes.fetch_sub(g_upStream[old].size, std::memory_order_relaxed);
        if (g_upStream[old].state == kReady) toDestroy = g_upStream[old].pool;
        g_upStream[old] = {};
    }
    // Pass 2.5: behind loading screens, pre-warm the full upload ladder (2x16 + 3x32 + 3x64 = 320 MiB on 16 GB+ GPUs,
    // or session peak on smaller caps) strictly within remaining free cap (NEVER evicting existing spares, e.g. 96 MiB,
    // so loading-screen pre-warm can never ping-pong with reactive buckets).
    if (!toDestroy && !emergency && inLoad && g_upStreamLearned.alloc) {
        void* const la = g_upStreamLearned.alloc;
        const uint32_t lt = g_upStreamLearned.type;
        const uint32_t defSz = g_upStreamLearned.defSize;
        const uint32_t liveMax = F<uint32_t>(la, kMaxAllocSize);
        auto queueNoEvict = [&](uint32_t sz, int target) {
            while (UpStreamCountLocked(la, lt, sz) < target &&
                   g_upStreamBytes.load(std::memory_order_relaxed) + sz <= effCap) {
                int freeIdx = -1;
                for (int i = 0; i < kMaxUpStream; ++i)
                    if (g_upStream[i].state == kFree) { freeIdx = i; break; }
                if (freeIdx < 0) break;
                g_upStream[freeIdx] = {la, lt, sz, sz, nullptr, now, kPending, false};
                g_upStreamBytes.fetch_add(sz, std::memory_order_relaxed);
            }
        };
        if (effCap >= kUpStreamCapMaxHigh && defSz < (16u << 20) && liveMax >= (64u << 20)) {
            queueNoEvict(16u << 20, UpStreamTargetDepth(16u << 20, effCap));
            queueNoEvict(32u << 20, UpStreamTargetDepth(32u << 20, effCap));
            queueNoEvict(64u << 20, UpStreamTargetDepth(64u << 20, effCap));
        } else {
            const uint32_t peak = g_upStreamPeakBucket.load(std::memory_order_relaxed);
            if (peak > defSz && peak <= liveMax && peak <= kUpStreamRaisedMaxPoolSize) {
                queueNoEvict(peak, UpStreamTargetDepth(peak, effCap));
            }
        }
    }
    // Schedule wake for idle TTL if any ready spare remains.
    if (!toDestroy && retryMs && ttlTicks > 0) {
        for (const UpStreamSpare& s : g_upStream) {
            if (s.state == kReady && !s.cancel) {
                const uint64_t expAt = s.touched + ttlTicks;
                const uint64_t leftMs = expAt > now ? Us(expAt - now) / 1000 + 1 : 1;
                if (*retryMs > leftMs) *retryMs = static_cast<DWORD>(leftMs);
            }
        }
    }
    // Pass 3: pick the first pending spare (FIFO: active bucket before speculative next rung) when quietOk.
    if (!toDestroy && !emergency) {
        int pick = -1;
        for (int i = 0; i < kMaxUpStream; ++i) {
            if (g_upStream[i].state == kPending && !g_upStream[i].cancel) {
                pick = i;
                break;
            }
        }
        if (pick >= 0) {
            if (quietOk) {
                g_upStream[pick].state = kMaking;
                slot = pick;
                alloc = g_upStream[pick].alloc;
                type = g_upStream[pick].type;
                minSize = g_upStream[pick].minSize;
                size = g_upStream[pick].size;
            } else {
                needQuietRetry = true;
            }
        }
    }
    if (needQuietRetry && retryMs && quietWaitMs > 0 && *retryMs > quietWaitMs)
        *retryMs = static_cast<DWORD>(quietWaitMs);
    if (toDestroy || slot >= 0) ++g_inFlightCount;  // QuiesceAndDrainAtEnd waits unconditionally until g_inFlightCount == 0
    ReleaseSRWLockExclusive(&g_lock);

    if (toDestroy) {
        DestroyPool(toDestroy);
        g_upStreamLastOpAt.store(Now(), std::memory_order_relaxed);
        s_upStreamBack.fetch_add(1, std::memory_order_relaxed);
        AcquireSRWLockExclusive(&g_lock);
        if (g_inFlightCount > 0) --g_inFlightCount;
        const bool wakeEnd = (g_inFlightCount == 0);
        ReleaseSRWLockExclusive(&g_lock);
        if (wakeEnd) WakeAllConditionVariable(&g_cv);
        return true;
    }
    if (slot < 0) return false;

    const uint64_t t0 = Now();
    void* const pool = Orig()(alloc, kSpareIndex, minSize, type);
    const uint64_t doneAt = Now();
    const uint64_t us = Us(doneAt - t0);
    g_upStreamLastOpAt.store(doneAt, std::memory_order_relaxed);
    const bool fresh = pool && Untouched(pool, size, type);
    bool keep = false;
    bool destroyNow = false;
    bool wakeEnd = false;
    AcquireSRWLockExclusive(&g_lock);
    UpStreamSpare& s = g_upStream[slot];
    const bool ending = g_ending.load(std::memory_order_acquire);
    const bool curOn = g_on.load(std::memory_order_relaxed) && !g_broken.load(std::memory_order_relaxed) &&
                       g_upStreamOn.load(std::memory_order_relaxed) && NonDeletingDtorCovered() &&
                       !g_upStreamRelief.load(std::memory_order_relaxed);
    const uint64_t curCap = (curOn && !LoadPeakDrainNow()) ? g_upStreamCap.load(std::memory_order_relaxed) : 0;
    if (s.state == kMaking && s.alloc == alloc && s.type == type && s.size == size) {
        keep = fresh && !ending && !s.cancel && curOn && curCap >= size &&
               g_upStreamBytes.load(std::memory_order_relaxed) <= curCap;
        if (keep) {
            s.pool = pool;
            s.state = kReady;
            s.touched = Now();
        } else {
            if (!s.cancel) g_upStreamBytes.fetch_sub(s.size, std::memory_order_relaxed);
            s = {};
        }
    }
    if (pool && fresh && !keep) {
        if (ending && g_endRetireCount < kMaxEndRetire) {
            g_endRetire[g_endRetireCount++] = pool;
        } else {
            destroyNow = true;
        }
    }
    if (!destroyNow) {
        if (g_inFlightCount > 0) --g_inFlightCount;
        wakeEnd = (g_inFlightCount == 0);
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (wakeEnd) WakeAllConditionVariable(&g_cv);
    if (pool && !fresh) {
        g_bad.fetch_add(1, std::memory_order_relaxed);
        g_broken.store(true, std::memory_order_relaxed);
    } else if (destroyNow) {
        DestroyPool(pool);
        g_upStreamLastOpAt.store(Now(), std::memory_order_relaxed);
        s_upStreamBack.fetch_add(1, std::memory_order_relaxed);
        AcquireSRWLockExclusive(&g_lock);
        if (g_inFlightCount > 0) --g_inFlightCount;
        const bool wakeAfter = (g_inFlightCount == 0);
        ReleaseSRWLockExclusive(&g_lock);
        if (wakeAfter) WakeAllConditionVariable(&g_cv);
    } else if (keep) {
        s_upStreamMade.fetch_add(1, std::memory_order_relaxed);
        s_upStreamMadeUs.fetch_add(us, std::memory_order_relaxed);
        util::AtomicMax(s_upStreamMadeMaxUs, us);
    }
    return true;
}

// The hook: the game's CreateNewPool call (TryAllocateInternal, the allocator's lock held).
// Big UPLOAD-heap requests (minSize > defSize) dispatch to UpHook; DEFAULT-heap requests use the video-memory spare
// table. All other UPLOAD allocations pass straight through with zero state retained.
void* Hook(void* self, uint16_t index, uint32_t minSize, uint32_t type)
{
    const uint32_t defSize = F<uint32_t>(self, kDefaultPoolSize);
    const uint32_t heapType = F<uint32_t>(self, kHeapType);
    if (heapType == kHeapUpload && minSize > defSize)  // spareup: a big upload pool (never a video spare's call)
        return UpHook(self, index, minSize, type,
                      g_on.load(std::memory_order_relaxed) && !g_broken.load(std::memory_order_relaxed) &&
                          !g_ending.load(std::memory_order_acquire));
    const bool video = heapType == kHeapDefault;
    const bool on = g_on.load(std::memory_order_relaxed) && !g_broken.load(std::memory_order_relaxed) &&
                    !g_ending.load(std::memory_order_acquire);
    const bool canTake = on && video && defSize > 0 && minSize <= defSize;
    void* pool = nullptr;
    if (on && video) g_lastGrowth.store(Now(), std::memory_order_relaxed);  // the quiet wait counts from here
    if (canTake) {
        AcquireSRWLockExclusive(&g_lock);
        if (!g_ending.load(std::memory_order_acquire)) {
            const int at = FindSlot(self, type, defSize);
            if (at >= 0 && g_sp[at].state == kReady && !g_sp[at].cancel && g_sp[at].size == defSize) {
                pool = g_sp[at].pool;
                g_sp[at] = {};
                g_bytes.fetch_sub(defSize, std::memory_order_relaxed);
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
        if (pool && !Untouched(pool, defSize, type)) {
            // Documented safety-containment policy (fail-closed quarantine):
            // An Untouched() mismatch indicates an unexpected/corrupted FRHIMemoryPool layout; invoking virtual
            // Destroy/Delete through an unverified object is unsafe. Permanently disable spare-ahead (g_broken=true)
            // and quarantine at most this single rejected pool without touching it again.
            g_bad.fetch_add(1, std::memory_order_relaxed);
            g_broken.store(true, std::memory_order_relaxed);
            pool = nullptr;
        }
    }
    if (pool) {
        Place(pool, index);
        ResidencyFreshTouchPool(pool, false);  // ResidencyFreshNew: the take is a use (resident for its first use)
        g_taken.fetch_add(1, std::memory_order_relaxed);
    } else {
        const uint64_t t0 = Now();
        pool = Orig()(self, index, minSize, type);
        if (on && video) g_lastGrowth.store(Now(), std::memory_order_relaxed);  // the quiet time counts from its end too (F3)
        if (video) {
            const uint64_t us = Us(Now() - t0);
            g_under.fetch_add(1, std::memory_order_relaxed);
            g_underUs.fetch_add(us, std::memory_order_relaxed);
            util::AtomicMax(g_underMaxUs, us);
            if (minSize > defSize) g_big.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (on && video && defSize > 0 && !g_broken.load(std::memory_order_relaxed) && !g_ending.load(std::memory_order_acquire)) {
        Request(self, type, defSize, defSize, true);  // Epic: after each new pool, one ahead
    }
    return pool;
}

// One round of our thread's work: give back what is cancelled or over the cap, then make one requested spare. True: more to do.
// *retryMs: a spare waits for the quiet time; wake again after this many ms (else unchanged).
bool Work(DWORD* retryMs)
{
    if (UpWork(retryMs)) return true;        // spareup: the menu spare's upload pool first (requested ~0.3 s before it is needed)
    if (UpStreamWork(retryMs)) return true;  // streaming overflow UPLOAD spares (16/32/64 MiB) before DEFAULT spares
    void* toDestroy = nullptr;
    void* alloc = nullptr;
    uint32_t type = 0, size = 0;
    int slot = -1;
    AcquireSRWLockExclusive(&g_lock);
    if (g_ending.load(std::memory_order_acquire)) {  // the device's teardown: no game call any more
        ReleaseSRWLockExclusive(&g_lock);
        return false;
    }
    const bool on = g_on.load(std::memory_order_relaxed) && !g_broken.load(std::memory_order_relaxed);
    const uint64_t vCap = on ? g_cap.load(std::memory_order_relaxed) : 0;
    for (int i = 0; i < kMaxSpares && !toDestroy; ++i) {  // off or over the cap: the least recently grown first
        Spare& s = g_sp[i];
        if (s.state == kPending && (s.cancel || !on)) {
            if (!s.cancel) g_bytes.fetch_sub(s.size, std::memory_order_relaxed);
            s = {};
        } else if (s.state == kReady && s.cancel) {
            toDestroy = s.pool;
            s = {};
        }
    }
    while (!toDestroy && g_bytes.load(std::memory_order_relaxed) > vCap) {
        int old = -1;
        for (int i = 0; i < kMaxSpares; ++i)
            if ((g_sp[i].state == kReady || g_sp[i].state == kPending) && !g_sp[i].cancel &&
                (old < 0 || g_sp[i].grew < g_sp[old].grew))
                old = i;
        if (old < 0) break;  // only spares being made: they are discarded below when OrigCreate finishes
        g_bytes.fetch_sub(g_sp[old].size, std::memory_order_relaxed);
        if (g_sp[old].state == kReady) toDestroy = g_sp[old].pool;
        g_sp[old] = {};
    }
    bool quiet = true;
    if (!toDestroy) {
        const uint32_t q = g_quietMs.load(std::memory_order_relaxed);
        if (q) {  // GpuPoolSpareQuietMs: not while pools are still being made (the burst's own paging work goes first)
            const uint64_t last = g_lastGrowth.load(std::memory_order_relaxed), now = Now();
            const uint64_t since = now > last ? Us(now - last) / 1000 : 0;  // a newer stamp than now: not quiet
            if (since < q) {
                quiet = false;
                if (retryMs && *retryMs > q - since + 1) *retryMs = static_cast<DWORD>(q - since + 1);  // review S3-4: only sooner (UpWork's hold)
            }
        }
    }
    if (!toDestroy && quiet && LoadPeakDrainNow()) {  // LoadPeakDrain: no spare made behind a loading screen near the budget
        quiet = false;
        if (retryMs && *retryMs > 250) *retryMs = 250;
    }
    if (!toDestroy && quiet) {
        for (int i = 0; i < kMaxSpares; ++i)
            if (g_sp[i].state == kPending && !g_sp[i].cancel) {
                g_sp[i].state = kMaking;
                slot = i;
                alloc = g_sp[i].alloc;
                type = g_sp[i].type;
                size = g_sp[i].size;
                break;
            }
    }
    if (toDestroy || slot >= 0) ++g_inFlightCount;  // DtorHook waits unconditionally until g_inFlightCount == 0
    ReleaseSRWLockExclusive(&g_lock);
    if (toDestroy) {
        DestroyPool(toDestroy);
        g_givenBack.fetch_add(1, std::memory_order_relaxed);
        AcquireSRWLockExclusive(&g_lock);
        if (g_inFlightCount > 0) --g_inFlightCount;
        const bool wakeEnd = (g_inFlightCount == 0);
        ReleaseSRWLockExclusive(&g_lock);
        if (wakeEnd) WakeAllConditionVariable(&g_cv);
        return true;
    }
    if (slot < 0) return false;
    // the game's own CreateNewPool, outside every allocator lock (it reads only the allocator's constant configuration)
    const uint64_t t0 = Now();
    void* const pool = Orig()(alloc, kSpareIndex, 0, type);
    const uint64_t us = Us(Now() - t0);
    g_made.fetch_add(1, std::memory_order_relaxed);
    g_madeUs.fetch_add(us, std::memory_order_relaxed);
    util::AtomicMax(g_madeMaxUs, us);
    const bool fresh = pool && Untouched(pool, size, type);
    bool keep = false;
    bool destroyNow = false;
    bool wakeEnd = false;
    AcquireSRWLockExclusive(&g_lock);
    Spare& s = g_sp[slot];
    const bool ending = g_ending.load(std::memory_order_acquire);
    if (s.state == kMaking && s.alloc == alloc && s.type == type && s.size == size) {
        const uint64_t curCap = g_cap.load(std::memory_order_relaxed);
        keep = fresh && !ending && !s.cancel && g_on.load(std::memory_order_relaxed) && curCap >= size;
        if (keep) {
            s.pool = pool;
            s.state = kReady;
        } else {
            if (!s.cancel) g_bytes.fetch_sub(s.size, std::memory_order_relaxed);
            s = {};
        }
    }
    // Every valid fresh pool that is NOT kept is ALWAYS retired exactly once (NEVER abandoned on ending or cap-zero):
    // - On ending: queued onto g_endRetire so the blocked DtorHook destroys it on the deleting thread before OrigDtor.
    // - Otherwise (cap-zero / MemoryRelief / off / cancelled): destroyed right now while g_inFlightCount stays held.
    if (pool && fresh && !keep) {
        if (ending && g_endRetireCount < kMaxEndRetire) {
            g_endRetire[g_endRetireCount++] = pool;
        } else {
            destroyNow = true;
        }
    }
    if (!destroyNow) {
        if (g_inFlightCount > 0) --g_inFlightCount;
        wakeEnd = (g_inFlightCount == 0);
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (wakeEnd) WakeAllConditionVariable(&g_cv);
    if (pool && !fresh) {
        // Documented safety-containment policy (fail-closed quarantine): never destroy an unverified layout.
        g_bad.fetch_add(1, std::memory_order_relaxed);
        g_broken.store(true, std::memory_order_relaxed);
    } else if (destroyNow) {
        DestroyPool(pool);
        g_givenBack.fetch_add(1, std::memory_order_relaxed);
        AcquireSRWLockExclusive(&g_lock);
        if (g_inFlightCount > 0) --g_inFlightCount;
        const bool wakeAfterDestroy = (g_inFlightCount == 0);
        ReleaseSRWLockExclusive(&g_lock);
        if (wakeAfterDestroy) WakeAllConditionVariable(&g_cv);
    }
    return true;
}

// Shared unconditional teardown barrier invoked by BOTH vtable slot 0 (DtorHook, heap-allocated DEFAULT allocators)
// and the patched non-deleting destructor call site (NonDeletingDtorHook, embedded BigBlockAllocator at [owner+0xE8]).
// ZERO timeout-to-free race. Waits unconditionally on g_cv until every in-flight worker call has completed,
// then drains and retires ALL pending, ready, and g_endRetire spares across ALL allocators BEFORE OrigDtor/OrigNonDelDtor.
void QuiesceAndDrainAtEnd(void* self, const char* pathTag)
{
    bool waited = false;
    AcquireSRWLockExclusive(&g_lock);
    const bool first = !g_ending.exchange(true, std::memory_order_acq_rel);
    for (;;) {
        while (g_inFlightCount > 0) {
            waited = true;
            SleepConditionVariableSRW(&g_cv, &g_lock, INFINITE, 0);
        }
        void* mine[kMaxSpares + kMaxUpStream + kMaxEndRetire + 4];
        int n = 0;
        for (Spare& s : g_sp) {
            if (s.state == kFree) continue;
            if (s.state == kReady && s.pool) mine[n++] = s.pool;
            if (!s.cancel && s.size) g_bytes.fetch_sub(s.size, std::memory_order_relaxed);
            s = {};
        }
        if (g_up.state != kFree) {
            if (g_up.state == kReady && g_up.pool) mine[n++] = g_up.pool;
            g_up = {};
        }
        for (UpStreamSpare& s : g_upStream) {
            if (s.state == kFree) continue;
            if (s.state == kReady && s.pool) mine[n++] = s.pool;
            if (!s.cancel && s.size) g_upStreamBytes.fetch_sub(s.size, std::memory_order_relaxed);
            s = {};
        }
        for (int i = 0; i < g_endRetireCount; ++i) {
            if (g_endRetire[i]) {
                mine[n++] = g_endRetire[i];
                g_endRetire[i] = nullptr;
            }
        }
        g_endRetireCount = 0;
        if (n > 0) {
            ++g_endDestroying;
            ReleaseSRWLockExclusive(&g_lock);
            for (int i = 0; i < n; ++i) DestroyPool(mine[i]);
            g_givenBack.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
            AcquireSRWLockExclusive(&g_lock);
            if (g_endDestroying > 0) --g_endDestroying;
            if (g_endDestroying == 0) WakeAllConditionVariable(&g_cv);
            continue;
        }
        if (g_endDestroying > 0) {
            waited = true;
            SleepConditionVariableSRW(&g_cv, &g_lock, INFINITE, 0);
            continue;
        }
        break;
    }
    for (UpSeen& u : g_upSeen)
        if (u.alloc == self) u = {};  // a deleted allocator is never requested again
    if (g_upPrefer.alloc == self) g_upPrefer = {};
    if (g_upHaveAlloc == self) g_upHaveAlloc = nullptr;
    if (g_upStreamLearned.alloc == self) g_upStreamLearned = {};
    ReleaseSRWLockExclusive(&g_lock);
    if (first)
        Log("[poolspare] the game is ending (%s): no more spares; %s", pathTag,
            waited ? "waited for our thread to finish and drained all spares" : "our thread was idle");
}

void* DtorHook(void* self, uint32_t flags)
{
    if (!g_hostInstalled && !g_testNoThread) return OrigDtor()(self, flags);
    QuiesceAndDrainAtEnd(self, "pool allocator deleting destructor");
    return OrigDtor()(self, flags);
}

void NonDeletingDtorHook(void* self)
{
    if (!g_hostInstalled && !g_testNoThread) {
        if (NonDelDtorFn fn = OrigNonDelDtor()) fn(self);
        return;
    }
    QuiesceAndDrainAtEnd(self, "embedded pool allocator non-deleting destructor");
    if (NonDelDtorFn fn = OrigNonDelDtor()) fn(self);
}

// ResidencyFreshNew (s089fix): the ready spares count as used now, so the residency manager's trim (grace 1 s at the full budget)
// never evicts one while it waits for the game; under g_lock, so none is taken or destroyed meanwhile. Only with room (near the
// budget not stamped: they may go first in the over-budget loop, as in stock); the residency lock is only tried (a submission's
// paging work may hold it through a GPU wait: then the next wake, 0.5 s later).
void TouchReady()
{
    if (!ResidencyFreshHeldRoom()) return;
    AcquireSRWLockExclusive(&g_lock);
    if (!g_ending.load(std::memory_order_acquire))
        for (const Spare& s : g_sp)
            if (s.state == kReady && !s.cancel && s.pool) ResidencyFreshTouchPool(s.pool, true);
    ReleaseSRWLockExclusive(&g_lock);
}

DWORD WINAPI Thread(void*)
{
    DWORD wait = 1000;
    for (;;) {
        WaitForSingleObject(g_wake, wait);  // a request, the quiet time, or once a second for the cap (twice with ResidencyFreshNew)
        TouchReady();
        wait = ResidencyFreshActive() ? 500 : 1000;
        while (Work(&wait)) {}
        if (PoolAheadWorkFn extra = g_extraWork.load(std::memory_order_acquire)) {  // UploadPagePreGrow: at most one page per wake, it says when to wake again
            const DWORD w = static_cast<DWORD>(extra());
            if (w < wait) wait = w;
        }
    }
}

struct Found {
    uint8_t* create = nullptr;
    void** slot = nullptr;
    const void* poolVtbl = nullptr;
    uint8_t* poolInit = nullptr;
    uint8_t* tryAlloc = nullptr;
    uint8_t* dtor = nullptr;
    uint8_t* nonDelDtor = nullptr;
    uint8_t* nonDelDtorCall = nullptr;
};

bool DiscoverNonDeletingDtor(const GameModule& game, void** vtblBase, uint8_t** outDtor, uint8_t** outCallSite)
{
    if (outDtor) *outDtor = nullptr;
    if (outCallSite) *outCallSite = nullptr;
    const auto matches = FindAll(game.text, ParsePattern(kAllocNonDelDtor));
    uint8_t* nonDel = nullptr;
    int vtblHits = 0;
    for (uint8_t* m : matches) {
        if (RipTarget(m + 6, 3, 7) == reinterpret_cast<uint8_t*>(vtblBase)) {
            nonDel = m;
            ++vtblHits;
        }
    }
    if (vtblHits != 1 || !nonDel) return false;
    // Verify EVERY direct caller in .text (must be exactly 1 E8 call, 0 E9 tail jumps) and 0 .rdata pointer refs.
    uint8_t* callSite = nullptr;
    int e8Count = 0;
    int e9Count = 0;
    for (uint8_t* q = game.text.begin; q + 5 <= game.text.end; ++q) {
        if (q[0] == 0xE8 && RipTarget(q, 1, 5) == nonDel) {
            callSite = q;
            ++e8Count;
        } else if (q[0] == 0xE9 && RipTarget(q, 1, 5) == nonDel) {
            ++e9Count;
        }
    }
    if (e8Count != 1 || e9Count != 0 || !callSite) return false;
    for (uint8_t* q = game.rdata.begin; q + 8 <= game.rdata.end; q += 8) {
        if (*reinterpret_cast<uint8_t**>(q) == nonDel) return false;
    }
    if (outDtor) *outDtor = nonDel;
    if (outCallSite) *outCallSite = callSite;
    return true;
}

bool Within(uint8_t* fn, size_t span, const char* pattern, uint8_t** at = nullptr)
{
    const Pattern p = ParsePattern(pattern);
    for (uint8_t* q = fn; q + p.size() <= fn + span; ++q)
        if (MatchesAt(q, p)) {
            if (at) *at = q;
            return true;
        }
    return false;
}

bool Discover(const GameModule& game, Found* f, const char** why)
{
    const auto c = FindAll(game.text, ParsePattern(kCreate));
    if (c.size() != 1) { *why = "CreateNewPool's start not found once"; return false; }
    uint8_t* const fn = c[0];
    uint8_t* vt = nullptr;
    if (!Within(fn, kCreateBody, kCreateNew) || !Within(fn, kCreateBody, kCreateConfig) || !Within(fn, kCreateBody, kCreateVtbl, &vt) ||
        !Within(fn, kCreateBody, kCreateTail)) {
        *why = "CreateNewPool's body (pool size, heap config, vtable, Init call) does not match";
        return false;
    }
    const auto* poolVtbl = reinterpret_cast<uint8_t* const*>(RipTarget(vt, 3, 7));
    if (!game.rdata.Contains(poolVtbl) || !game.rdata.Contains(reinterpret_cast<const uint8_t*>(poolVtbl + 3) - 1) ||
        !game.text.Contains(poolVtbl[0]) || !game.text.Contains(poolVtbl[1]) || !game.text.Contains(poolVtbl[2])) {
        *why = "the memory pool's vtable is not where CreateNewPool puts it";
        return false;
    }
    // FD3D12MemoryPool::Init (vtable +8) ends in FRHIMemoryPool::Init, which puts the pool index where Place writes it
    const auto pi = FindAll(game.text, ParsePattern(kPoolInit));
    if (pi.size() != 1 || !Within(pi[0], kPoolInitBody, kPoolInitHead) || !Within(pi[0], kPoolInitBody, kPoolInitHeadIdx) ||
        !Within(pi[0], kPoolInitBody, kPoolInitFreeIdx) || !Within(pi[0], kPoolInitBody, kPoolInitFreeAdd)) {
        *why = "FRHIMemoryPool::Init (the pool index's places) does not match";
        return false;
    }
    bool calls = false;
    for (uint8_t* q = poolVtbl[1]; q < poolVtbl[1] + 0x500 && !calls; ++q)
        calls = q[0] == 0xE8 && RipTarget(q, 1, 5) == pi[0];
    if (!calls) { *why = "the pool's Init does not call FRHIMemoryPool::Init"; return false; }
    // the allocator class's vtable slot that holds CreateNewPool: exactly one qword in the exe's read-only data
    void** slot = nullptr;
    int n = 0;
    for (uint8_t* q = game.rdata.begin; q + 8 <= game.rdata.end; q += 8)
        if (*reinterpret_cast<uint8_t**>(q) == fn) slot = reinterpret_cast<void**>(q), ++n;
    if (n != 1) { *why = "CreateNewPool's vtable slot not found once"; return false; }
    if (!game.text.Contains(static_cast<uint8_t*>(slot[-1])) || !game.text.Contains(static_cast<uint8_t*>(slot[1]))) {
        *why = "CreateNewPool's vtable neighbours are not code";
        return false;
    }
    // slot 0 of the same vtable: the allocator's deleting destructor (it stores this vtable, then deletes when flags & 1)
    uint8_t* const dtor = static_cast<uint8_t*>(slot[-1]);
    if (!MatchesAt(dtor, ParsePattern(kAllocDtor)) || RipTarget(dtor + 10, 3, 7) != reinterpret_cast<uint8_t*>(slot - 1) ||
        !Within(dtor, kAllocDtorBody, kAllocDtorDelete)) {
        *why = "the pool allocator's destructor (vtable slot 0) does not match";
        return false;
    }
    // its caller: TryAllocateInternal, the allocator's lock (+28h) taken, two calls through vtable +8 with the index in dx
    const auto ta = FindAll(game.text, ParsePattern(kTryAlloc));
    if (ta.size() != 1 || !Within(ta[0], kTryAllocBody, kTryAllocCall1) || !Within(ta[0], kTryAllocBody, kTryAllocCall2)) {
        *why = "TryAllocateInternal (lock, CreateNewPool calls) does not match";
        return false;
    }
    f->create = fn;
    f->slot = slot;
    f->poolVtbl = poolVtbl;
    f->poolInit = pi[0];
    f->tryAlloc = ta[0];
    f->dtor = dtor;
    DiscoverNonDeletingDtor(game, slot - 1, &f->nonDelDtor, &f->nonDelDtorCall);  // optional: enables streaming UPLOAD spares
    return true;
}

}  // namespace

namespace {
Found g_found;  // the host's discovery (InstallPoolAheadHost), reused by InstallGpuPoolSpare
}  // namespace

// The OPF-PoolAhead thread and the pool allocator destructor's end hook (the game's end protocol below): GpuPoolSpareAhead's host,
// and UploadPagePreGrow's (s083build) when GpuPoolSpareAhead is off. Start-up only.
bool InstallPoolAheadHost(bool beforeGameCode, const char* who)
{
    if (g_hostInstalled) return true;
    if (!beforeGameCode) { Log("[poolspare] %s: only installed while the game starts", who); return false; }
    const GameModule& game = Game();
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { Log("[poolspare] %s: %s: not installed", who, why); return false; }
    if (*f.slot != f.create) { Log("[poolspare] %s: CreateNewPool's vtable slot changed: not installed", who); return false; }
    (void)util::QpcFreq();
    g_wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g_wake) { Log("[poolspare] %s: no event: not installed", who); return false; }
    g_orig = reinterpret_cast<CreateFn>(f.create);
    g_origDtor = reinterpret_cast<DeleteFn>(f.dtor);
    g_poolVtbl = f.poolVtbl;
    HANDLE th = CreateThread(nullptr, 0, &Thread, nullptr, 0, nullptr);
    if (!th) { Log("[poolspare] %s: no thread: not installed", who); return false; }
    DescribeThread(th, L"OPF-PoolAhead");
    CloseHandle(th);
    // the destructor first: once CreateNewPool is ours, every admitted DEFAULT allocator is deleted through our hook
    const rollback::PatchSite dtorSite = rollback::PatchSite::MakePointer(f.slot - 1, reinterpret_cast<void*>(&DtorHook));
    const rollback::RollbackOutcome dtorOutcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&dtorSite, 1), nullptr, {}, /*liveExposed=*/!beforeGameCode, "poolspare");
    if (!dtorOutcome.applied) {
        Log("[poolspare] %s: could not write the allocator destructor's vtable slot (%s): not installed (our thread stays idle)",
            who, dtorOutcome.allRestored ? "verified rolled back" : "rollback INCOMPLETE");
        return false;  // the thread waits for requests that never come
    }
    // Also hook the unique non-deleting destructor call site (embedded BigBlockAllocator in ~FD3D12UploadHeapAllocator)
    // before CreateNewPool is exposed. Optional for DEFAULT spares; required for streaming overflow UPLOAD spares.
    if (f.nonDelDtor && f.nonDelDtorCall && f.nonDelDtorCall[0] == 0xE8) {
        const hook::HookResult ndHr = hook::InstallCallRedirect("poolspare", f.nonDelDtorCall, &NonDeletingDtorHook,
                                                                &g_origNonDelDtor, !beforeGameCode);
        if (ndHr.ok) {
            g_nonDeletingDtorHooked = true;
        } else {
            Log("[poolspare] %s: could not patch embedded allocator non-deleting destructor call (%s): streaming upload spares disabled",
                who, ndHr.rollback.allRestored ? "verified rolled back" : "rollback INCOMPLETE");
        }
    }
    g_found = f;
    g_hostInstalled = true;
    return true;
}

void SetPoolAheadWork(PoolAheadWorkFn work)
{
    g_extraWork.store(work, std::memory_order_release);
    if (g_wake && !g_testNoThread) SetEvent(g_wake);
}

void PoolAheadWake()
{
    if (g_wake && !g_testNoThread) SetEvent(g_wake);
}

// Our thread is about to call game code (outside every lock): false = the game's end has begun, call nothing.
bool PoolAheadEnterGame()
{
    AcquireSRWLockExclusive(&g_lock);
    const bool ok = !g_ending.load(std::memory_order_acquire);
    if (ok) ++g_inFlightCount;  // DtorHook waits unconditionally until PoolAheadLeaveGame
    ReleaseSRWLockExclusive(&g_lock);
    return ok;
}

void PoolAheadLeaveGame()
{
    AcquireSRWLockExclusive(&g_lock);
    if (g_inFlightCount > 0) --g_inFlightCount;
    const bool wake = (g_inFlightCount == 0);
    ReleaseSRWLockExclusive(&g_lock);
    if (wake) WakeAllConditionVariable(&g_cv);
}

bool PoolAheadEnding() { return g_ending.load(std::memory_order_acquire); }

bool InstallGpuPoolSpare(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!InstallPoolAheadHost(beforeGameCode, "GpuPoolSpareAhead")) return false;
    const GameModule& game = Game();
    const Found& f = g_found;
    const rollback::PatchSite createSite = rollback::PatchSite::MakePointer(f.slot, reinterpret_cast<void*>(&Hook));
    const rollback::RollbackOutcome createOutcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&createSite, 1), nullptr, {}, /*liveExposed=*/!beforeGameCode, "poolspare");
    if (!createOutcome.applied) {
        Log("[poolspare] GpuPoolSpareAhead: could not write CreateNewPool's vtable slot (%s): not installed (our thread stays idle)",
            createOutcome.allRestored ? "verified rolled back" : "rollback INCOMPLETE");
        return false;  // the destructor hook only runs the end protocol (nothing is ever requested)
    }
    g_installed = true;
    if (g_nonDeletingDtorHooked) {
        Log("[poolspare] GpuPoolSpareAhead installed: CreateNewPool exe+0x%X (vtable slot exe+0x%X), deleting dtor exe+0x%X, "
            "embedded non-deleting dtor exe+0x%X (call exe+0x%X), FRHIMemoryPool::Init exe+0x%X, TryAllocateInternal exe+0x%X; "
            "DEFAULT + streaming UPLOAD spare pools made ahead on OPF-PoolAhead",
            static_cast<unsigned>(f.create - game.base), static_cast<unsigned>(reinterpret_cast<uint8_t*>(f.slot) - game.base),
            static_cast<unsigned>(f.dtor - game.base), static_cast<unsigned>(f.nonDelDtor - game.base),
            static_cast<unsigned>(f.nonDelDtorCall - game.base), static_cast<unsigned>(f.poolInit - game.base),
            static_cast<unsigned>(f.tryAlloc - game.base));
    } else {
        Log("[poolspare] GpuPoolSpareAhead installed: CreateNewPool exe+0x%X (vtable slot exe+0x%X), the allocator's destructor exe+0x%X, "
            "FRHIMemoryPool::Init exe+0x%X, TryAllocateInternal exe+0x%X; DEFAULT spare pools made ahead on OPF-PoolAhead (embedded dtor not hooked)",
            static_cast<unsigned>(f.create - game.base), static_cast<unsigned>(reinterpret_cast<uint8_t*>(f.slot) - game.base),
            static_cast<unsigned>(f.dtor - game.base), static_cast<unsigned>(f.poolInit - game.base),
            static_cast<unsigned>(f.tryAlloc - game.base));
    }
    return true;
}

void SetGpuPoolSpare(bool on, int keepBudgetMB, int quietMs)
{
    const uint64_t cap = keepBudgetMB > 0 ? (static_cast<uint64_t>(keepBudgetMB) << 20) / 2 : 0;
    g_quietMs.store(quietMs > 0 ? static_cast<uint32_t>(quietMs) : 0, std::memory_order_relaxed);
    const bool was = g_on.exchange(on);
    const uint64_t oldCap = g_cap.exchange(cap);
    if (!g_installed) return;
    if (was != on) Log(on ? "[poolspare] spare pools made ahead (up to half of GpuPoolKeepMB's budget)" : "[poolspare] spare pools given back");
    if ((cap < oldCap || !on) && g_wake && !g_testNoThread) SetEvent(g_wake);
}

uint64_t GpuPoolSpareBytes() { return g_bytes.load(std::memory_order_relaxed); }

// spareup (S-051): GpuMenuShotSpareUploadAhead's live switch (monitor thread, with GpuMenuShotSpare's call); relief = MemoryRelief's
// own (RAM short) or VramDemote: any pool of ours goes back, none is made; loadPeak (spareup2) = LoadPeakKeepsBack's episode: a pool
// made before this screen goes back, none is made in a menu (review S2-4); a request behind this screen still goes ahead
void SetGpuPoolSpareUploadAhead(bool on, bool relief, bool loadPeak)
{
    static int logged = -1;
    const bool was = g_upOn.exchange(on);
    const bool wasRelief = g_upRelief.exchange(relief);
    const bool wasPeak = g_upLoadPeak.exchange(loadPeak);
    if ((was && !on) || (relief && !wasRelief) || (loadPeak && !wasPeak)) UpWake();  // a ready one is given back
    if (logged != static_cast<int>(on)) {  // the arm, once per change (bench reads it back)
        logged = on ? 1 : 0;
        Log("[poolspare] GpuMenuShotSpareUploadAhead %d (the menu spare's upload pool made ahead, behind the door's loading screen first%s)",
            logged, g_installed ? "" : "; GpuPoolSpareAhead is not installed: nothing is made");
    }
}
namespace {
// The request of both paths (game thread). screen: behind a loading screen after its load work (spareup2).
int UpRequest(uint64_t bytes, bool screen)
{
    if ((!g_installed && !g_testNoThread) || !g_on.load(std::memory_order_relaxed) || !g_upOn.load(std::memory_order_relaxed) ||
        g_broken.load(std::memory_order_relaxed) || g_ending.load(std::memory_order_acquire) || g_upRelief.load(std::memory_order_relaxed) ||
        (!screen && g_upLoadPeak.load(std::memory_order_relaxed)))
        return 3;
    if (screen && !KeepIsSession()) return 5;
    int r = 2;
    AcquireSRWLockExclusive(&g_lock);
    if (g_ending.load(std::memory_order_acquire)) r = 3;
    else if (g_up.state != kFree) r = 1;
    else
        for (int k = 0; k < 2 * kUpSeenN; ++k) {  // newest first; review4 S3-6: first pass only the kind that last took ours
            const UpSeen& u = g_upSeen[k % kUpSeenN];
            if (k < kUpSeenN && (!g_upPrefer.alloc || u.alloc != g_upPrefer.alloc || u.type != g_upPrefer.type)) continue;
            if (!u.alloc || bytes > 0xFFFFFFFFull) continue;
            const uint32_t size = PoolSizeFor(u.alloc, u.minSize);
            if (bytes <= F<uint32_t>(u.alloc, kDefaultPoolSize) || PoolSizeFor(u.alloc, static_cast<uint32_t>(bytes)) != size) continue;
            uint32_t n = 0;
            if (g_upHaveAlloc == u.alloc && g_upHaveSize == size && UpFreeing(&n) && n == g_upHaveMark) {
                r = 4;
                break;
            }
            const uint64_t now = Now();
            g_up = {u.alloc, u.type, u.minSize, size, nullptr, kPending, now, 0, 0,
                    now + MsToTicks(screen ? kUpScreenMakeMs : kUpHoldCapMs), screen};  // review S2-1: a screen one is made soon or never
            if (screen) {
                g_upBehind.store(true, std::memory_order_relaxed);
                g_upBackAsk.store(false, std::memory_order_relaxed);
                g_upFadeQpc.store(0, std::memory_order_relaxed);
                g_upScreenMadeQpc.store(0, std::memory_order_relaxed);
            }
            r = 0;
            break;
        }
    ReleaseSRWLockExclusive(&g_lock);
    if (r == 0) UpWake();
    return r;
}
}  // namespace
int GpuPoolSpareUploadAhead(uint64_t bytes) { return UpRequest(bytes, false); }
int GpuPoolSpareUploadBehindScreen(uint64_t bytes) { return UpRequest(bytes, true); }
void GpuPoolSpareUploadDone()
{
    AcquireSRWLockExclusive(&g_lock);
    const uint64_t until = Now() + MsToTicks(kUpAfterMs);
    if (g_up.state == kPending) g_up = {};
    else if (g_up.state != kFree && g_up.holdUntil > until) g_up.holdUntil = until;
    ReleaseSRWLockExclusive(&g_lock);
    UpWake();
}
int GpuPoolSpareUploadScreenFade(double* madeBeforeMs)
{
    const uint64_t now = Now();
    AcquireSRWLockExclusive(&g_lock);
    g_upFadeQpc.store(now, std::memory_order_relaxed);
    g_upBehind.store(false, std::memory_order_relaxed);
    const int s = !g_up.screen || g_up.state == kFree ? 0 : g_up.state == kPending ? 1 : g_up.state == kMaking ? 2 : 3;
    const uint64_t made = g_upScreenMadeQpc.load(std::memory_order_relaxed);
    ReleaseSRWLockExclusive(&g_lock);
    if (madeBeforeMs) *madeBeforeMs = s == 3 && made && now >= made ? Us(now - made) / 1000.0 : -1.0;
    if (s == 1) UpWake();
    return s;
}
void GpuPoolSpareUploadScreenBack()
{
    g_upBackAsk.store(true, std::memory_order_relaxed);
    UpWake();
}
void GpuPoolSpareUploadScreenBegan()
{
    g_upBehind.store(false, std::memory_order_relaxed);
    AcquireSRWLockShared(&g_lock);
    const bool held = (g_up.state != kFree && g_up.screen) ||
                      (g_upStreamOn.load(std::memory_order_relaxed) && g_upStreamLearned.alloc != nullptr);
    ReleaseSRWLockShared(&g_lock);
    if (held) UpWake();
}
int GpuPoolSpareUploadState()
{
    AcquireSRWLockShared(&g_lock);
    const int s = g_up.state == kReady ? 2 : g_up.state == kFree ? 0 : 1;
    ReleaseSRWLockShared(&g_lock);
    return s;
}
#ifdef OPF_SELFTEST
void GpuPoolSpareTestUpScreen(int64_t sinceMs, int keepSession)
{
    g_testSince = sinceMs;
    g_testKeepSession = keepSession;
}
uint64_t GpuPoolSpareTestUpScreenMade() { return s_upScreenMade.load(); }
void GpuPoolSpareTestUpCounts(uint64_t* taken, uint64_t* under, uint64_t* made, uint64_t* back)
{
    *taken = s_upTaken.load(); *under = s_upUnder.load(); *made = s_upMade.load(); *back = s_upBack.load();
}
void GpuPoolSpareTestUpAge(uint64_t ms)
{
    AcquireSRWLockExclusive(&g_lock);
    if (g_up.state != kFree) {
        const uint64_t d = MsToTicks(ms);
        g_up.madeAt -= d; g_up.holdUntil -= d; g_up.reqAt -= d;
    }
    ReleaseSRWLockExclusive(&g_lock);
}
void GpuPoolSpareTestUpKeep(int hooked, uint32_t freeing)
{
    g_testUpKeep = hooked;
    g_testUpMark = freeing;
}
void GpuPoolSpareTestUpMaking(bool making)
{
    AcquireSRWLockExclusive(&g_lock);
    if (making && g_up.state == kPending) g_up.state = kMaking;
    else if (!making && g_up.state == kMaking) g_up.state = kPending;
    ReleaseSRWLockExclusive(&g_lock);
}
#endif

void SetGpuPoolSpareUploadStream(bool on, int keepBudgetMB, bool relief)
{
    static int logged = -1;
    int vramTier = 0;  // 0: base (192 MiB); 1: 16 GB+ >=2 GiB free (320 MiB); 2: 16 GB+ >=4 GiB free (480 MiB)
#ifdef OPF_SELFTEST
    if (g_testUpStreamHighVram >= 0) {
        vramTier = relief ? 0 : (g_testUpStreamHighVram >= 2 ? 2 : (g_testUpStreamHighVram >= 1 ? 1 : 0));
    } else
#endif
    {
        uint64_t used = 0, budget = 0;
        if (!relief && LatestGameVram(&used, &budget) && budget >= kUpStreamHighVramMinBudget && budget > used) {
            const uint64_t free = budget - used;
            if (free >= kUpStreamUltraVramMinFree) vramTier = 2;
            else if (free >= kUpStreamHighVramMinFree) vramTier = 1;
        }
    }
    const bool highVram = (vramTier >= 1);
    g_upStreamHighVram.store(highVram, std::memory_order_relaxed);
    const bool usable = on && NonDeletingDtorCovered() && !relief && keepBudgetMB > 0;
    const uint64_t capMax = (vramTier >= 2) ? kUpStreamCapMaxUltra : (vramTier >= 1 ? kUpStreamCapMaxHigh : kUpStreamCapMaxBase);
    uint64_t cap = usable ? (static_cast<uint64_t>(keepBudgetMB) << 20) / 2 : 0;
    if (usable && highVram && keepBudgetMB >= 384 && cap < capMax) cap = capMax;
    if (cap > capMax) cap = capMax;
    const bool wasOn = g_upStreamOn.exchange(on);
    const bool wasRelief = g_upStreamRelief.exchange(relief);
    const uint64_t oldCap = g_upStreamCap.exchange(cap);
    if ((wasOn && !on) || (relief && !wasRelief) || cap < oldCap || (cap > oldCap && UpStreamLoadingNow() == 1)) UpWake();
    if (g_installed && logged != static_cast<int>(on)) {
        logged = on ? 1 : 0;
        Log("[poolspare] GpuPoolSpareUploadStream %d (streaming overflow UPLOAD spares up to %.0f MB, quiet-scheduled in play%s)",
            logged, cap / 1048576.0, g_nonDeletingDtorHooked ? "" : "; embedded dtor not hooked: disabled");
    }
}

void GpuPoolSpareNoteRtBurst()
{
    if (g_upStreamOn.load(std::memory_order_relaxed))
        g_upStreamBurstAt.store(Now(), std::memory_order_relaxed);
}

uint32_t GpuPoolSpareUploadMaxAlloc()
{
    return g_upStreamMaxAlloc.load(std::memory_order_acquire);
}

// Proactive upload-pool hint from FRayTracingScene::InstanceUploadBuffer stepped growth.
// Pre-warms the matching overflow bucket (and the next rung up to live MaxAllocationSize once >= 75% of the current
// bucket) ONLY when streaming upload spares and the non-deleting destructor hook are active and healthy.
// Guards raw `bytes` against live MaxAllocationSize BEFORE clamping so an oversize request never queues an unusable spare.
void GpuPoolSpareHintUpload(uint32_t bytes)
{
    if ((!g_installed && !g_testNoThread) || !bytes || !UpStreamEnabled() || g_upStreamRelief.load(std::memory_order_relaxed) ||
        LoadPeakDrainNow())
        return;
    bool wake = false;
    bool hinted = false;
    AcquireSRWLockExclusive(&g_lock);
    if (!g_ending.load(std::memory_order_acquire) && g_upStreamLearned.alloc) {
        void* const alloc = g_upStreamLearned.alloc;
        const uint32_t type = g_upStreamLearned.type;
        const uint32_t defSize = g_upStreamLearned.defSize;
        const uint32_t liveMax = F<uint32_t>(alloc, kMaxAllocSize);
        if (bytes <= liveMax && bytes <= kUpStreamRaisedMaxPoolSize) {
            const uint32_t want = PoolSizeFor(defSize, liveMax, bytes);
            const uint64_t cap = g_upStreamCap.load(std::memory_order_relaxed);
            if (want > defSize && want <= kUpStreamRaisedMaxPoolSize && want <= liveMax) {
                hinted = true;
                util::AtomicMax(g_upStreamPeakBucket, want);
                UpStreamQueueLocked(alloc, type, want, UpStreamPlayRefillDepth(want, cap), false, &wake);
                const uint32_t nextRung = want * 2;
                const uint64_t minCapForNext = (nextRung >= (64u << 20)) ? (128ull << 20) : (64ull << 20);
                // Speculatively pre-warm next rung up to 64 MiB once >= 62.5% of current bucket (covers the 23.84 MiB
                // quantum rung inside 32 MiB). Never speculatively pre-warm 96 MiB in play (~50 ms Lock2 for a rung
                // rarely reached); 96 MiB is pooled reactively if a scene actually exceeds 64 MiB.
                if (bytes >= (want / 8) * 5 && want <= (32u << 20) && nextRung > want && nextRung <= liveMax &&
                    nextRung <= kUpStreamBaseMaxPoolSize && cap >= minCapForNext) {
                    const int nextDepth = (nextRung >= (64u << 20) || cap >= (256ull << 20))
                                              ? UpStreamPlayRefillDepth(nextRung, cap)
                                              : 1;
                    if (UpStreamCountLocked(alloc, type, nextRung) < nextDepth)
                        UpStreamQueueLocked(alloc, type, nextRung, nextDepth, false, &wake);
                }
            } else if (want == defSize && bytes >= (defSize / 8) * 5 && (defSize * 2) <= liveMax && (defSize * 2) <= (32u << 20)) {
                hinted = true;
                if (UpStreamCountLocked(alloc, type, defSize * 2) == 0)
                    UpStreamQueueLocked(alloc, type, defSize * 2, 1, false, &wake);
            }
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (hinted) s_upStreamHints.fetch_add(1, std::memory_order_relaxed);
    if (wake) UpWake();
}

// Relief-aware throttle query for rt_scene_keep.cpp's stepped InstanceUploadBuffer sizing:
// false under normal play (keeping stepped sizing intact), true when MemoryRelief / tight VRAM zeros the spare budget.
bool GpuPoolSpareUploadThrottled()
{
    return (g_installed || g_testNoThread) && g_on.load(std::memory_order_relaxed) &&
           g_cap.load(std::memory_order_relaxed) == 0;
}

void LogGpuPoolSpareStats()
{
    if (!g_installed) return;
    if (g_broken.load() && !g_brokenLogged) {
        g_brokenLogged = true;
        Log("[poolspare] GpuPoolSpareAhead: a spare pool did not look as the game's Init leaves it (%llu): off until the game restarts",
            static_cast<unsigned long long>(g_bad.load()));
    }
    const uint64_t taken = g_taken.exchange(0), made = g_made.exchange(0), madeUs = g_madeUs.exchange(0), madeMax = g_madeMaxUs.exchange(0),
                   under = g_under.exchange(0), underUs = g_underUs.exchange(0), underMax = g_underMaxUs.exchange(0), big = g_big.exchange(0),
                   back = g_givenBack.exchange(0), noRoom = g_noRoom.exchange(0);
    if (taken || made || under || back || noRoom) {
        int ready = 0;
        AcquireSRWLockShared(&g_lock);
        for (const Spare& s : g_sp) ready += s.state == kReady && !s.cancel;
        ReleaseSRWLockShared(&g_lock);
        Log("[poolspare] %llu new pools taken from a spare (no wait under the lock); %llu made under the lock as the game does, "
            "%.1f ms waited there (longest %.1f; %llu larger than the default size); %llu spares made ahead, %.1f ms on our thread "
            "(longest %.1f); %d ready, %.0f MB (cap %.0f MB); %llu given back; %llu requests without room",
            static_cast<unsigned long long>(taken), static_cast<unsigned long long>(under), underUs / 1000.0, underMax / 1000.0,
            static_cast<unsigned long long>(big), static_cast<unsigned long long>(made), madeUs / 1000.0, madeMax / 1000.0, ready,
            g_bytes.load() / 1048576.0, g_cap.load() / 1048576.0, static_cast<unsigned long long>(back), static_cast<unsigned long long>(noRoom));
    }
    const uint64_t uTaken = s_upStreamTaken.exchange(0), uMade = s_upStreamMade.exchange(0),
                   uMadeUs = s_upStreamMadeUs.exchange(0), uMadeMax = s_upStreamMadeMaxUs.exchange(0),
                   uUnder = s_upStreamUnder.exchange(0), uUnderUs = s_upStreamUnderUs.exchange(0),
                   uUnderMax = s_upStreamUnderMaxUs.exchange(0), uBack = s_upStreamBack.exchange(0),
                   uHints = s_upStreamHints.exchange(0), uNoRoom = s_upStreamNoRoom.exchange(0);
    if (uTaken || uMade || uUnder || uBack || uNoRoom) {
        uint64_t bt[4], bu[4];
        for (int i = 0; i < 4; ++i) {
            bt[i] = s_upStreamBktTaken[i].exchange(0);
            bu[i] = s_upStreamBktUnder[i].exchange(0);
        }
        int uReady = 0;
        AcquireSRWLockShared(&g_lock);
        for (const UpStreamSpare& s : g_upStream) uReady += s.state == kReady && !s.cancel;
        ReleaseSRWLockShared(&g_lock);
        Log("[poolspare] upload stream: %llu overflow pools taken from a spare (0 ms under lock); %llu made under lock, "
            "%.1f ms waited (longest %.1f); %llu spares made ahead, %.1f ms on our thread (longest %.1f); %d ready, %.0f MB (cap %.0f MB); "
            "%llu given back; %llu hints; %llu without room (buckets taken/lock 16:%llu/%llu 32:%llu/%llu 64:%llu/%llu 96:%llu/%llu)",
            static_cast<unsigned long long>(uTaken), static_cast<unsigned long long>(uUnder), uUnderUs / 1000.0, uUnderMax / 1000.0,
            static_cast<unsigned long long>(uMade), uMadeUs / 1000.0, uMadeMax / 1000.0, uReady,
            g_upStreamBytes.load() / 1048576.0, g_upStreamCap.load() / 1048576.0,
            static_cast<unsigned long long>(uBack), static_cast<unsigned long long>(uHints), static_cast<unsigned long long>(uNoRoom),
            static_cast<unsigned long long>(bt[0]), static_cast<unsigned long long>(bu[0]),
            static_cast<unsigned long long>(bt[1]), static_cast<unsigned long long>(bu[1]),
            static_cast<unsigned long long>(bt[2]), static_cast<unsigned long long>(bu[2]),
            static_cast<unsigned long long>(bt[3]), static_cast<unsigned long long>(bu[3]));
    }
}

#ifdef OPF_SELFTEST
// ---- self-test ----
uint32_t GpuPoolSparePoolSizeFor(uint32_t defSize, uint32_t maxAlloc, uint32_t minSize) { return PoolSizeFor(defSize, maxAlloc, minSize); }
uint64_t GpuPoolSpareUploadBytes() { return g_upStreamBytes.load(std::memory_order_relaxed); }
uint64_t GpuPoolSpareUploadCap() { return g_upStreamCap.load(std::memory_order_relaxed); }
bool GpuPoolSpareTestDiscoverNonDeletingDtor(const GameModule& game, uint32_t* nonDelDtor, uint32_t* callSite)
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why) || !f.nonDelDtor || !f.nonDelDtorCall) return false;
    if (nonDelDtor) *nonDelDtor = static_cast<uint32_t>(f.nonDelDtor - game.base);
    if (callSite) *callSite = static_cast<uint32_t>(f.nonDelDtorCall - game.base);
    return true;
}
bool GpuPoolSpareTestDiscover(const GameModule& game, uint32_t* create, uint32_t* slot, uint32_t* poolVtbl, uint32_t* poolInit,
                              uint32_t* tryAlloc, uint32_t* dtor)
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { printf("    poolspare discovery: %s\n", why); return false; }
    *create = static_cast<uint32_t>(f.create - game.base);
    *slot = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(f.slot) - game.base);
    *poolVtbl = static_cast<uint32_t>(static_cast<const uint8_t*>(f.poolVtbl) - game.base);
    *poolInit = static_cast<uint32_t>(f.poolInit - game.base);
    *tryAlloc = static_cast<uint32_t>(f.tryAlloc - game.base);
    *dtor = static_cast<uint32_t>(f.dtor - game.base);
    return true;
}

// Fake allocators and pools: `orig` builds a pool as FRHIMemoryPool::Init does; `vtbl` is the fake pool vtable.
void GpuPoolSpareTestSetup(void* orig, const void* vtbl, void* origDtor)
{
    AcquireSRWLockExclusive(&g_lock);
    for (Spare& s : g_sp) s = {};
    for (UpStreamSpare& s : g_upStream) s = {};
    g_upStreamLearned = {};
    g_up = {};
    for (UpSeen& u : g_upSeen) u = {};
    g_upPrefer = {};
    g_upHaveAlloc = nullptr;
    g_upHaveSize = g_upHaveMark = 0;
    g_testUpKeep = -1;
    g_upRelief = false;
    g_upLoadPeak = false;
    g_upBehind = false;
    g_upBackAsk = false;
    g_upFadeQpc = 0;
    g_upScreenMadeQpc = 0;
    g_testSince = -1;
    g_testKeepSession = -1;
    for (void*& p : g_endRetire) p = nullptr;
    g_endRetireCount = 0;
    g_growth = 0;
    g_inFlightCount = 0;
    g_endDestroying = 0;
    g_testBusyFlag = false;
    ReleaseSRWLockExclusive(&g_lock);
    s_upTaken = 0; s_upUnder = 0; s_upMade = 0; s_upBack = 0; s_upScreenMade = 0;
    g_upStreamOn = false;
    g_upStreamRelief = false;
    g_upStreamCap = 0;
    g_upStreamBytes = 0;
    g_upStreamBurstAt = 0;
    g_upStreamLastOpAt = 0;
    g_upStreamQuietMs = 0;
    g_upStreamPaceMs = 0;
    g_upStreamMaxAlloc = kUpStreamBaseMaxPoolSize;
    g_upStreamPeakBucket = 0;
    g_upStreamHighVram = false;
    g_upStreamRaisedMax = false;
    g_upStreamRaisedLogged = false;
    g_testUpStreamLoading = -100;
    g_testUpStreamHighVram = -1;
    s_upStreamTaken = 0; s_upStreamMade = 0; s_upStreamMadeUs = 0; s_upStreamMadeMaxUs = 0;
    s_upStreamUnder = 0; s_upStreamUnderUs = 0; s_upStreamUnderMaxUs = 0;
    s_upStreamBack = 0; s_upStreamHints = 0; s_upStreamNoRoom = 0;
    for (auto& x : s_upStreamBktTaken) x = 0;
    for (auto& x : s_upStreamBktUnder) x = 0;
    g_testOrigNonDelDtor = nullptr;
    g_testNonDeletingDtor = false;
    g_ending = false;
    g_quietMs = 0;
    g_lastGrowth = 0;
    g_testOrigDtor = reinterpret_cast<DeleteFn>(origDtor);
    g_testOrig = reinterpret_cast<CreateFn>(orig);
    g_poolVtbl = vtbl;
    g_testNoThread = true;
    g_bytes = 0;
    g_broken = false;
    g_taken = 0; g_made = 0; g_under = 0; g_big = 0; g_givenBack = 0; g_noRoom = 0; g_bad = 0;
}
void* GpuPoolSpareTestCall(void* allocator, uint16_t index, uint32_t minSize, uint32_t type) { return Hook(allocator, index, minSize, type); }
bool GpuPoolSpareTestWork(uint32_t* retryMs)
{
    DWORD r = 1000;  // as the thread's wait before its work (the work only shortens it)
    const bool more = Work(&r);
    if (retryMs) *retryMs = r;
    return more;
}
void* GpuPoolSpareTestDtor(void* allocator, uint32_t flags) { return DtorHook(allocator, flags); }
void GpuPoolSpareTestNonDeletingDtor(void* allocator) { NonDeletingDtorHook(allocator); }
void GpuPoolSpareTestSetNonDeletingDtor(void* origNonDelDtor, bool hooked)
{
    g_testOrigNonDelDtor = reinterpret_cast<NonDelDtorFn>(origNonDelDtor);
    g_testNonDeletingDtor = hooked;
}
void GpuPoolSpareTestUploadStreamAge(uint64_t ms)
{
    AcquireSRWLockExclusive(&g_lock);
    const uint64_t ticks = MsToTicks(ms);
    for (UpStreamSpare& s : g_upStream)
        if (s.state != kFree) s.touched -= ticks;
    ReleaseSRWLockExclusive(&g_lock);
}
void GpuPoolSpareTestSetUploadQuiet(uint32_t quietMs, uint32_t paceMs)
{
    g_upStreamQuietMs.store(quietMs, std::memory_order_relaxed);
    g_upStreamPaceMs.store(paceMs, std::memory_order_relaxed);
}
void GpuPoolSpareTestSetUploadEnv(int loadingNow, int highVram)
{
    g_testUpStreamLoading = loadingNow;
    g_testUpStreamHighVram = highVram;
}
void GpuPoolSpareTestUploadAgeClocks(uint64_t ms)
{
    const uint64_t ticks = MsToTicks(ms);
    if (const uint64_t b = g_upStreamBurstAt.load(std::memory_order_relaxed))
        g_upStreamBurstAt.store(b > ticks ? b - ticks : 1, std::memory_order_relaxed);
    if (const uint64_t o = g_upStreamLastOpAt.load(std::memory_order_relaxed))
        g_upStreamLastOpAt.store(o > ticks ? o - ticks : 1, std::memory_order_relaxed);
}
int GpuPoolSpareTestUploadReady(const void* allocator, uint32_t size)
{
    int n = 0;
    AcquireSRWLockShared(&g_lock);
    for (const UpStreamSpare& s : g_upStream)
        n += s.state == kReady && !s.cancel && (!allocator || s.alloc == allocator) && (!size || s.size == size);
    ReleaseSRWLockShared(&g_lock);
    return n;
}
void GpuPoolSpareTestBusy(bool busy)
{
    bool wake = false;
    AcquireSRWLockExclusive(&g_lock);
    if (busy && !g_testBusyFlag) {
        g_testBusyFlag = true;
        ++g_inFlightCount;
    } else if (!busy && g_testBusyFlag) {
        g_testBusyFlag = false;
        if (g_inFlightCount > 0) --g_inFlightCount;
        wake = (g_inFlightCount == 0);
    }
    ReleaseSRWLockExclusive(&g_lock);
    if (wake) WakeAllConditionVariable(&g_cv);
}
bool GpuPoolSpareTestEnding() { return g_ending.load(std::memory_order_acquire); }
bool GpuPoolSpareTestEndTimedOut() { return false; }
void GpuPoolSpareTestEndWait(uint32_t) {}
bool GpuPoolSpareTestUntouched(void* pool, uint32_t size, uint32_t type) { return Untouched(pool, size, type); }
void GpuPoolSpareTestCounts(uint64_t* taken, uint64_t* made, uint64_t* under, uint64_t* back, uint64_t* noRoom, bool* broken)
{
    *taken = g_taken.load(); *made = g_made.load(); *under = g_under.load(); *back = g_givenBack.load(); *noRoom = g_noRoom.load();
    *broken = g_broken.load();
}
void GpuPoolSpareTestUploadCounts(uint64_t* taken, uint64_t* made, uint64_t* under, uint64_t* back, uint64_t* hints)
{
    *taken = s_upStreamTaken.load(); *made = s_upStreamMade.load(); *under = s_upStreamUnder.load();
    *back = s_upStreamBack.load(); *hints = s_upStreamHints.load();
}
int GpuPoolSpareTestReady(const void* allocator)
{
    int n = 0;
    AcquireSRWLockShared(&g_lock);
    for (const Spare& s : g_sp) n += s.state == kReady && !s.cancel && (!allocator || s.alloc == allocator);
    ReleaseSRWLockShared(&g_lock);
    return n;
}
int GpuPoolSpareTestReadySize(const void* allocator, uint32_t size)
{
    int n = 0;
    AcquireSRWLockShared(&g_lock);
    for (const Spare& s : g_sp) n += s.state == kReady && !s.cancel && (!allocator || s.alloc == allocator) && s.size == size;
    ReleaseSRWLockShared(&g_lock);
    return n;
}
void GpuPoolSpareTestEnd()
{
    g_upOn = false;
    g_upStreamOn = false;
    g_upStreamCap = 0;
    g_on = false;
    g_cap = 0;
    while (Work(nullptr)) {}
    AcquireSRWLockExclusive(&g_lock);
    for (UpStreamSpare& s : g_upStream) s = {};
    g_upStreamLearned = {};
    for (void*& p : g_endRetire) p = nullptr;
    g_endRetireCount = 0;
    g_inFlightCount = 0;
    g_endDestroying = 0;
    g_testBusyFlag = false;
    ReleaseSRWLockExclusive(&g_lock);
    g_upStreamBytes = 0;
    g_upStreamBurstAt = 0;
    g_upStreamLastOpAt = 0;
    g_upStreamQuietMs = kUpStreamDefaultQuietMs;
    g_upStreamPaceMs = kUpStreamDefaultPaceMs;
    g_upStreamMaxAlloc = kUpStreamBaseMaxPoolSize;
    g_upStreamPeakBucket = 0;
    g_upStreamHighVram = false;
    g_upStreamRaisedMax = false;
    g_upStreamRaisedLogged = false;
    g_testUpStreamLoading = -100;
    g_testUpStreamHighVram = -1;
    g_testOrig = nullptr;
    g_testOrigDtor = nullptr;
    g_testOrigNonDelDtor = nullptr;
    g_testNonDeletingDtor = false;
    g_ending = false;
    g_quietMs = 0;
    g_testNoThread = false;
}
#endif  // OPF_SELFTEST


}  // namespace opf
