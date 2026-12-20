// OsPageCache: the allocator's OS page churn.
//
// UE 5.3's FMallocBinned2 gets every 64 KB small-pool page and every large block (up to 16 MB) through one shared cache
// of freed OS blocks (FCachedOSPageAllocator: at most 64 blocks, 128 for threads with TLS caches; exact-size reuse).
// That cache is always full by count, so the game makes ~1,350 VirtualAlloc + VirtualFree pairs a second even at 480p,
// and every block from VirtualAlloc is fresh, demand-zero memory.
//
// This file detours the two OS entry points (FPlatformMemory::BinnedAllocFromOS = VirtualAlloc(MEM_COMMIT|MEM_RESERVE,
// PAGE_READWRITE), BinnedFreeToOS = VirtualFree(MEM_RELEASE); both two-instruction thunks through the exe's imports).
// With the cache off the detours call the same import slots with the same arguments (the game's behaviour).
//
// Concurrency & hit-rate design:
// - 64-way per-size sharded cache: each shard has its own cache-line-aligned SRWLOCK, node pool, bucket table, and
//   lock-free empty/age hints. GameThread, RenderThread, OblivionThread, Chaos workers, and helper threads allocating or
//   freeing different sizes never contend on a single global cache lock. Never holds two shard locks at once (deadlock-free).
// - AsyncQueue salvage: on an AllocateImpl cache miss, checks the pending OsPageCacheAsyncRelease FIFO (non-blocking
//   TryAcquireSRWLockExclusive, newest-first bounded scan) to recycle an exact-size block before it is VirtualFree'd,
//   eliminating paired VirtualAlloc + VirtualFree VAD lock churn while keeping memory bounds strictly identical.
// - 64 KB working-set protection: shards 0..7 are dedicated to <= 64 KiB blocks (shard 0 = exact 64 KiB)
//   and shards 8..63 to > 64 KiB blocks. Total > 64 KiB cached bytes are capped at cap - min(32 MiB, cap / 4),
//   leaving an exclusive <= 64 KiB floor (32 MiB = 512 x 64 KiB pages at 256 MiB cap) that multi-MB bursts can never evict,
//   while still flushing 100% under MemoryRelief or cache disable.
// - Provenance-tracked 1/4-octave size-class bucketing: rounds (64 KiB, 16 MiB] AllocateImpl requests up to
//   4 sub-buckets per power-of-two (< 25% max slack, 32 bucket sizes) and records exact (ptr -> actualBytes) in a 64-way
//   sharded open-addressed provenance table (backward-shift deletion, fail-closed on shard full, unconditional drain on free).
//   Unknown / pre-OPF / relief-era / non-AllocateImpl blocks are never relabeled to a larger bucket.
#include "common.h"
#include "../core/rollback_safe.h"

#include <intrin.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#pragma intrinsic(_ReturnAddress)
#pragma intrinsic(__rdtsc)

namespace opf {
namespace {

// BinnedAllocFromOS: mov rdx,rcx; mov r9d,4; xor ecx,ecx; mov r8d,3000h; rex.W jmp [rip+VirtualAlloc slot]
const char kAllocThunk[] = "48 8B D1 41 B9 04 00 00 00 33 C9 41 B8 00 30 00 00 48 FF 25 ?? ?? ?? ??";
// BinnedFreeToOS: xor edx,edx; mov r8d,8000h; rex.W jmp [rip+VirtualFree slot]
const char kFreeThunk[] = "33 D2 41 B8 00 80 00 00 48 FF 25 ?? ?? ?? ??";

using VAllocFn = void*(WINAPI*)(void*, SIZE_T, DWORD, DWORD);
using VFreeFn = BOOL(WINAPI*)(void*, SIZE_T, DWORD);

void** g_allocSlot = nullptr;  // the exe's import slots the thunks jump through (read at every call, as the thunks do)
void** g_freeSlot = nullptr;
uint8_t* g_allocFn = nullptr;
uint8_t* g_freeFn = nullptr;
std::atomic<bool> g_installed{false};

uint8_t* FindOne(const char* pattern, const char* what)
{
    const auto hits = FindAll(Game().text, ParsePattern(pattern));
    if (hits.size() != 1) {
        Log("[oscache] %s not found (%zu matches)", what, hits.size());
        return nullptr;
    }
    return hits[0];
}

// ---- the sharded cache (OsPageCache) ----
// An exact-size cache of the blocks Binned2 releases, handed out again for Binned2's own cache misses.
// - Who gets a recycled block: only AllocateImpl's two cache-miss calls (the sizes FCachedOSPageAllocator caches, <= its
//   byte limit / 4); there the game's own cache already hands out recycled blocks of the same exact size with old
//   contents, so no caller can depend on zeroed pages. Binned2's tables, TLS blocks, the OOM reserve and the OS-sized
//   (> 16 MB) path keep getting fresh blocks from VirtualAlloc.
// - What is kept: releases of at most min(16 MB, cap / 8).
// - Bounds: cap bytes (oldest block released first), at most cap / 2 of one size, blocks unused for TrimSeconds are
//   released by the monitor thread, and everything is released while MemoryRelief reports RAM or commit short, after a failed
//   VirtualAlloc (then retried), or when the key is switched off.
using OsAllocFn = void* (*)(SIZE_T);
using OsFreeFn = BOOL (*)(void*);
using OsReserveFn = void* (*)(SIZE_T);
using OsCommitFn = void* (*)(void*, SIZE_T);
void* RealAlloc(SIZE_T size) { return reinterpret_cast<VAllocFn>(*g_allocSlot)(nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); }
BOOL RealFree(void* p) { return reinterpret_cast<VFreeFn>(*g_freeSlot)(p, 0, MEM_RELEASE); }
void* RealReserve(SIZE_T size) { return reinterpret_cast<VAllocFn>(*g_allocSlot)(nullptr, size, MEM_RESERVE, PAGE_READWRITE); }
void* RealCommit(void* addr, SIZE_T size) { return reinterpret_cast<VAllocFn>(*g_allocSlot)(addr, size, MEM_COMMIT, PAGE_READWRITE); }
uint64_t RealNowMs() { return GetTickCount64(); }
OsAllocFn g_osAlloc = &RealAlloc;
OsFreeFn g_osFree = &RealFree;
OsReserveFn g_osReserve = &RealReserve;
OsCommitFn g_osCommit = &RealCommit;
uint64_t (*g_nowMs)() = &RealNowMs;

// ---- Lumen zero-copy in-place virtual-reserve arena ----
// Fixed 16-slot table of large (>16 MiB, created at >= 32 MiB) VirtualAlloc(MEM_RESERVE) arenas for Lumen PrimitiveGroups.
// Invariants (Rules 1-5):
//   1. Enabled only after PE verification of all four 0x4000000 cache limits, both >16 MiB bypasses, and both direct OS alloc returns.
//   2. Keep-Free handshake: FreeHook looks up ptr in table with growingTid == curTid, sets freeAcked, returns without releasing/caching.
//   3. Normal free: removes table entry under lock BEFORE synchronous VirtualFree(MEM_RELEASE); never cached, salvaged, or async-queued.
//   4. Reissue handshake: AllocHook returns expectedBase once, only to arming thread, only at direct OS alloc returns, only for exact OS bytes.
//   5. Tail commit happens before handshake; arena checks sit ahead of g_on/MemoryRelief; hot path pays one TLS/size check.
constexpr uint32_t kArenaMaxSlots = 16;
constexpr size_t kArenaDefaultMinBytes = 32ull << 20;        // 32 MiB (strictly > 16 MiB Binned2 cache bypass)
constexpr size_t kArenaDefaultReserveBytes = 0x54000000ull;  // 1.3125 GiB (64 KiB aligned; covers 16,777,267 * 80 = 0x50001000 + slack)
constexpr uint32_t kBinned2CacheLimit = 0x4000000u;          // 64 MiB -> limit / 4 = 16 MiB bypass

struct ArenaSlot {
    void* base = nullptr;
    size_t reservedBytes = 0;
    size_t committedBytes = 0;
    DWORD growingTid = 0;
    bool freeAcked = false;
};
enum class ArenaTlsMode : uint8_t { None = 0, Create = 1, Reissue = 2 };
struct ArenaTls {
    ArenaTlsMode mode = ArenaTlsMode::None;
    bool consumed = false;
    size_t expectedOsBytes = 0;
    size_t reserveBytes = 0;
    void* expectedBase = nullptr;
    void* createdBase = nullptr;
};
thread_local ArenaTls g_arenaTls{};

SRWLOCK g_arenaLock = SRWLOCK_INIT;
ArenaSlot g_arenas[kArenaMaxSlots]{};
alignas(64) std::atomic<uint32_t> g_arenaCount{0};
std::atomic<bool> g_arenaEnabled{false};
std::atomic<size_t> g_arenaMinBytes{kArenaDefaultMinBytes};
std::atomic<size_t> g_arenaReserveBytes{kArenaDefaultReserveBytes};
std::atomic<const void*> g_directAllocRet[2] = {};
LumenArenaVerifyOut g_arenaVerify{};
size_t g_pageSize = 4096;
size_t g_allocGran = 65536;
INIT_ONCE g_arenaSysInfoOnce = INIT_ONCE_STATIC_INIT;
std::atomic<uint64_t> g_arenaCreates{0}, g_arenaInPlaceGrows{0}, g_arenaBytesAvoided{0}, g_arenaNormalFrees{0}, g_arenaFallbacks{0};

BOOL CALLBACK InitArenaSystemInfoOnce(PINIT_ONCE, PVOID, PVOID*)
{
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    if (si.dwPageSize >= 4096 && (si.dwPageSize & (si.dwPageSize - 1)) == 0) g_pageSize = si.dwPageSize;
    if (si.dwAllocationGranularity >= g_pageSize && (si.dwAllocationGranularity & (si.dwAllocationGranularity - 1)) == 0)
        g_allocGran = si.dwAllocationGranularity;
    return TRUE;
}

void InitArenaSystemInfo()
{
    InitOnceExecuteOnce(&g_arenaSysInfoOnce, &InitArenaSystemInfoOnce, nullptr, nullptr);
}

void ResetArenaTable()
{
    AcquireSRWLockExclusive(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) g_arenas[i] = ArenaSlot{};
    g_arenaCount.store(0, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_arenaLock);
    g_arenaTls = ArenaTls{};
    for (auto* s : {&g_arenaCreates, &g_arenaInPlaceGrows, &g_arenaBytesAvoided, &g_arenaNormalFrees, &g_arenaFallbacks})
        s->store(0, std::memory_order_relaxed);
}

void* TryArenaAlloc(SIZE_T size, const void* ret)
{
    if (g_arenaTls.mode == ArenaTlsMode::None || g_arenaTls.consumed) return nullptr;
    const void* const dr0 = g_directAllocRet[0].load(std::memory_order_acquire);
    const void* const dr1 = g_directAllocRet[1].load(std::memory_order_acquire);
    if (!ret || (ret != dr0 && ret != dr1)) return nullptr;
    if (size != g_arenaTls.expectedOsBytes) return nullptr;

    if (g_arenaTls.mode == ArenaTlsMode::Create) {
        const size_t minB = g_arenaMinBytes.load(std::memory_order_relaxed);
        if (size < minB || size > g_arenaTls.reserveBytes) return nullptr;
        if (g_arenaCount.load(std::memory_order_acquire) >= kArenaMaxSlots) return nullptr;
        g_arenaTls.consumed = true;
        void* const base = g_osReserve(g_arenaTls.reserveBytes);
        if (!base) {
            g_arenaFallbacks.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        if ((reinterpret_cast<uintptr_t>(base) & 0xFFFFu) != 0) {
            g_osFree(base);
            g_arenaFallbacks.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        void* const committed = g_osCommit(base, size);
        if (!committed) {
            g_osFree(base);
            g_arenaFallbacks.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        bool inserted = false;
        AcquireSRWLockExclusive(&g_arenaLock);
        for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
            if (!g_arenas[i].base) {
                g_arenas[i] = ArenaSlot{base, g_arenaTls.reserveBytes, size, 0, false};
                g_arenaCount.fetch_add(1, std::memory_order_release);
                inserted = true;
                break;
            }
        }
        ReleaseSRWLockExclusive(&g_arenaLock);
        if (!inserted) {
            g_osFree(base);
            g_arenaFallbacks.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        g_arenaTls.createdBase = base;
        g_arenaCreates.fetch_add(1, std::memory_order_relaxed);
        return base;
    }

    if (g_arenaTls.mode == ArenaTlsMode::Reissue) {
        void* const target = g_arenaTls.expectedBase;
        if (!target) return nullptr;
        const DWORD curTid = GetCurrentThreadId();
        bool matched = false;
        AcquireSRWLockExclusive(&g_arenaLock);
        for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
            ArenaSlot& s = g_arenas[i];
            if (s.base == target && s.growingTid == curTid && s.freeAcked && size <= s.reservedBytes) {
                s.committedBytes = size;
                s.growingTid = 0;
                s.freeAcked = false;
                matched = true;
                break;
            }
        }
        ReleaseSRWLockExclusive(&g_arenaLock);
        if (!matched) return nullptr;
        g_arenaTls.consumed = true;
        return target;
    }

    return nullptr;
}

bool TryArenaFree(void* ptr, BOOL* outRes)
{
    if (!ptr) return false;
    const DWORD curTid = GetCurrentThreadId();
    bool isArena = false;
    bool keepForGrow = false;
    AcquireSRWLockExclusive(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
        ArenaSlot& s = g_arenas[i];
        if (s.base != ptr) continue;
        isArena = true;
        if (s.growingTid == curTid) {
            s.freeAcked = true;
            keepForGrow = true;
        } else {
            s = ArenaSlot{};
            g_arenaCount.fetch_sub(1, std::memory_order_release);
        }
        break;
    }
    ReleaseSRWLockExclusive(&g_arenaLock);
    if (!isArena) return false;
    if (keepForGrow) {
        *outRes = TRUE;
        return true;
    }
    g_arenaNormalFrees.fetch_add(1, std::memory_order_relaxed);
    *outRes = g_osFree(ptr);
    return true;
}

constexpr uint32_t kShards = 64;
constexpr uint32_t kSmallShards = 8;                  // shard 0 = exact 64 KiB; shards 1..7 = < 64 KiB
constexpr uint32_t kLargeShards = kShards - kSmallShards;  // shards 8..63 = > 64 KiB (disjoint from <= 64 KiB!)
constexpr uint32_t kShardNodes = 4096;                // 64 * 4096 = 262,144 total node slots (kShard64K holds up to 256 MB with 0 no-slot evictions)
constexpr uint32_t kShardBuckets = 128;               // 64 * 128 = 8,192 total size-class buckets
constexpr uint16_t kNil16 = 0xFFFFu;
constexpr int kMaxEvict = 32;
constexpr uint64_t kTscEmpty = UINT64_MAX;
constexpr size_t kMinBucketSize = 65536;              // <= 64 KiB stays exact (never rounded)
constexpr size_t kMaxBucketSize = 16ull << 20;        // <= 16 MiB (FCachedOSPageAllocator limit / 4); > 16 MiB stays exact (LumenArena untouched)
constexpr uint64_t kSmallReserveMaxBytes = 32ull << 20;
constexpr uint64_t kMaxLiveRoundingSlack = 512ull << 20;  // 512 MiB cap on live physical rounding slack (disabled under relief)

// 64-way sharded open-addressed provenance table (exact actualBytes for rounded AllocateImpl blocks; zero global locks).
constexpr uint32_t kProvShards = 64;
constexpr uint32_t kProvSlots = 2048;                 // 64 * 2048 = 131,072 slots (~2 MiB virtual)
constexpr uint32_t kProvDefaultMaxPerShard = 1536;    // <= 75% max load -> >= 512 empty slots guaranteed, O(1) probe

constexpr uint32_t kShard64K = 0;
constexpr uint32_t ShardOf(uint64_t size)
{
    if (size == 65536) return kShard64K;
    uint64_t x = size >> 12;
    x ^= x >> 7;
    const uint64_t h = (x * 0x9E3779B97F4A7C15ull) >> 32;
    if (size < 65536) return 1u + static_cast<uint32_t>(h % (kSmallShards - 1));
    return kSmallShards + static_cast<uint32_t>(h % kLargeShards);
}

struct ProvEntry {
    void* ptr;
    uint32_t actualBytes;
    uint32_t slackBytes;  // exact (actualBytes - requestedBytes) for live rounding slack accounting
};
struct alignas(64) ProvShard {
    SRWLOCK lock = SRWLOCK_INIT;
    uint32_t count = 0;
    std::atomic<uint32_t> countHint{0};
    uint8_t pad[48]{};
    ProvEntry slots[kProvSlots]{};
};
static_assert(sizeof(ProvEntry) == 16 && (sizeof(ProvShard) % 64) == 0, "ProvShard 64B cache-line layout");

struct Node {
    void* ptr;
    uint64_t freedMs;
    uint64_t tsc;                   // monotonic insertion order across all shards for global oldest-first eviction
    uint32_t bytes;                 // <= 16 MB (fits in uint32_t)
    uint16_t older, newer;          // shard age list (head = oldest)
    uint16_t sizeOlder, sizeNewer;  // bucket list (head = newest)
    uint16_t bucket;
    uint16_t pad;
};
struct Bucket {
    uint64_t key;  // block size (0 = unused slot)
    uint64_t bytes;
    uint16_t newest, oldest;
    uint32_t count;
};
struct alignas(64) Shard {
    SRWLOCK lock = SRWLOCK_INIT;
    uint16_t freeNodes = kNil16;
    uint16_t oldest = kNil16, newest = kNil16;
    uint16_t pad0 = 0;
    uint32_t count = 0;
    uint32_t pad1 = 0;
    uint64_t held = 0;
    std::atomic<uint64_t> oldestTsc{kTscEmpty};  // lock-free hint: oldest node's tsc, or kTscEmpty when empty
    std::atomic<uint64_t> heldHint{0};           // lock-free hint: shard bytes held
    std::atomic<uint32_t> countHint{0};          // lock-free hint: skip empty shards without acquiring lock
    uint32_t pad2 = 0;
    uint64_t pad3 = 0;
    Node nodes[kShardNodes];
    Bucket buckets[kShardBuckets];
};
static_assert(sizeof(Node) == 40 && sizeof(Bucket) == 24 && (sizeof(Shard) % 64) == 0, "Shard 64B cache-line layout");
struct Cache {
    Shard shards[kShards];
    ProvShard prov[kProvShards];
};

Cache* g_cache = nullptr;  // allocated at install (~12.7 MB virtual; cold shards stay unfaulted)
alignas(64) std::atomic<uint64_t> g_held{0};
alignas(64) std::atomic<uint64_t> g_heldSmall{0};
alignas(64) std::atomic<uint64_t> g_heldLarge{0};
alignas(64) std::atomic<uint64_t> g_peak{0};
alignas(64) std::atomic<uint32_t> g_count{0};
alignas(64) std::atomic<uint32_t> g_provLive{0};
alignas(64) std::atomic<uint32_t> g_provPeak{0};
alignas(64) std::atomic<uint64_t> g_liveSlackBytes{0};
alignas(64) std::atomic<uint64_t> g_peakSlackBytes{0};
alignas(64) std::atomic<uint64_t> g_reliefGen{1};  // odd = rounding off/relief, even = rounding allowed
std::atomic<uint64_t> g_slackCapBytes{kMaxLiveRoundingSlack};
std::atomic<uint64_t> g_slackCapHits{0};
std::atomic<uint32_t> g_provMaxPerShard{kProvDefaultMaxPerShard};

std::atomic<bool> g_on{false};             // the key (and no relief)
std::atomic<bool> g_relief{false};
std::atomic<uint64_t> g_cap{64ull << 20}, g_trimMs{5000};
std::atomic<uint64_t> g_hits{0}, g_hitBytes{0}, g_misses{0}, g_missBytes{0}, g_puts{0}, g_passed{0}, g_evictCap{0},
    g_evictSize{0}, g_evictRoom{0}, g_trimmed{0}, g_flushed{0}, g_allocFails{0};
std::atomic<uint64_t> g_bucketRoundedAllocs{0}, g_bucketHits{0}, g_bucketHitBytes{0}, g_provFull{0};
std::atomic<const void*> g_cacheRet[2] = {};  // AllocateImpl's two cache-miss calls (return addresses)
int g_mode = 0;

uint64_t MaxBlock(uint64_t cap) { return (std::min)(16ull << 20, cap / 8); }

uint64_t HashProvPtr(const void* ptr)
{
    uint64_t x = reinterpret_cast<uintptr_t>(ptr) >> 6;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}
uint32_t ProvShardOf(uint64_t h) { return static_cast<uint32_t>(h & (kProvShards - 1u)); }
uint32_t ProvSlotOf(uint64_t h) { return static_cast<uint32_t>((h >> 6) & (kProvSlots - 1u)); }

void ResetProvShard(ProvShard& sh)
{
    sh.lock = SRWLOCK_INIT;
    sh.count = 0;
    sh.countHint.store(0, std::memory_order_relaxed);
    memset(sh.slots, 0, sizeof sh.slots);
}

void SetRoundingGen(bool allowed) noexcept
{
    uint64_t cur = g_reliefGen.load(std::memory_order_acquire);
    for (;;) {
        const bool curAllowed = (cur & 1ull) == 0ull;
        if (curAllowed == allowed) return;
        const uint64_t next = cur + 1ull;
        if (g_reliefGen.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire))
            return;
    }
}

void ReleaseLiveSlack(uint64_t slack) noexcept
{
    if (!slack) return;
    uint64_t cur = g_liveSlackBytes.load(std::memory_order_acquire);
    for (;;) {
        const uint64_t next = cur >= slack ? (cur - slack) : 0ull;
        if (g_liveSlackBytes.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire))
            return;
    }
}

// Atomic bounded reservation of live rounding slack across all 64 shards.
// Checks rounding state (even g_reliefGen, g_on && !g_relief) and atomically CAS-adds addSlack
// ONLY IF cur + addSlack <= cap. Peak is updated only after bounded CAS succeeds and gen stays valid,
// guaranteeing neither liveSlack nor peakSlack can ever exceed cap.
bool TryReserveLiveSlack(uint64_t addSlack, uint64_t* outGen, bool* outCapHit) noexcept
{
    if (outCapHit) *outCapHit = false;
    if (!addSlack) return false;
    const uint64_t gen = g_reliefGen.load(std::memory_order_acquire);
    if ((gen & 1ull) != 0ull) return false;
    if (!g_on.load(std::memory_order_acquire) || g_relief.load(std::memory_order_acquire)) return false;
    const uint64_t cap = g_slackCapBytes.load(std::memory_order_acquire);
    uint64_t cur = g_liveSlackBytes.load(std::memory_order_acquire);
    for (;;) {
        if (cur > cap || addSlack > cap - cur) {
            if (outCapHit) *outCapHit = true;
            return false;
        }
        const uint64_t next = cur + addSlack;
        if (g_liveSlackBytes.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (g_reliefGen.load(std::memory_order_acquire) != gen) {
                ReleaseLiveSlack(addSlack);
                return false;
            }
            uint64_t peak = g_peakSlackBytes.load(std::memory_order_relaxed);
            while (next > peak && !g_peakSlackBytes.compare_exchange_weak(peak, next, std::memory_order_relaxed)) {}
            if (outGen) *outGen = gen;
            return true;
        }
    }
}

// Takes ownership of caller's ALREADY-RESERVED `slackBytes` on success (returns 0).
// Returns 1 on shard full, 2 if relief/disable changed g_reliefGen (caller still owns slackBytes and must release it).
int ProvInsertReserved(void* ptr, uint32_t actualBytes, uint32_t slackBytes, uint64_t expectedGen)
{
    if (!g_cache || !ptr || !actualBytes) return 1;
    const uint64_t h = HashProvPtr(ptr);
    ProvShard& sh = g_cache->prov[ProvShardOf(h)];
    const uint32_t maxCap = (std::min)(g_provMaxPerShard.load(std::memory_order_relaxed), kProvSlots - 1u);
    AcquireSRWLockExclusive(&sh.lock);
    if (g_reliefGen.load(std::memory_order_acquire) != expectedGen) {
        ReleaseSRWLockExclusive(&sh.lock);
        return 2;
    }
    if (sh.count >= maxCap) {
        ReleaseSRWLockExclusive(&sh.lock);
        return 1;
    }
    constexpr uint32_t kMask = kProvSlots - 1u;
    uint32_t idx = ProvSlotOf(h);
    for (uint32_t step = 0; step < kProvSlots; ++step) {
        ProvEntry& e = sh.slots[idx];
        if (e.ptr == nullptr) {
            e.ptr = ptr;
            e.actualBytes = actualBytes;
            e.slackBytes = slackBytes;
            ++sh.count;
            sh.countHint.store(sh.count, std::memory_order_release);
            const uint32_t live = g_provLive.fetch_add(1, std::memory_order_release) + 1;
            ReleaseSRWLockExclusive(&sh.lock);
            uint32_t peak = g_provPeak.load(std::memory_order_relaxed);
            while (live > peak && !g_provPeak.compare_exchange_weak(peak, live, std::memory_order_relaxed)) {}
            return 0;
        }
        if (e.ptr == ptr) {
            const uint32_t oldSlack = e.slackBytes;
            e.actualBytes = actualBytes;
            e.slackBytes = slackBytes;
            ReleaseSRWLockExclusive(&sh.lock);
            // Caller already reserved new slackBytes; release the replaced entry's prior slack charge.
            if (oldSlack) ReleaseLiveSlack(oldSlack);
            return 0;
        }
        idx = (idx + 1u) & kMask;
    }
    ReleaseSRWLockExclusive(&sh.lock);
    return 1;
}

uint32_t ProvRemove(void* ptr)
{
    if (!g_cache || !ptr) return 0;
    const uint64_t h = HashProvPtr(ptr);
    ProvShard& sh = g_cache->prov[ProvShardOf(h)];
    if (!sh.countHint.load(std::memory_order_acquire)) return 0;
    AcquireSRWLockExclusive(&sh.lock);
    uint32_t foundBytes = 0;
    if (sh.count) {
        constexpr uint32_t kMask = kProvSlots - 1u;
        uint32_t idx = ProvSlotOf(h);
        for (uint32_t step = 0; step < kProvSlots; ++step) {
            ProvEntry& e = sh.slots[idx];
            if (e.ptr == nullptr) break;
            if (e.ptr == ptr) {
                foundBytes = e.actualBytes;
                const uint32_t foundSlack = e.slackBytes;
                // Knuth Algorithm R backward-shift deletion: zero tombstones, preserves all probe chains.
                uint32_t hole = idx;
                uint32_t cur = (hole + 1u) & kMask;
                while (sh.slots[cur].ptr != nullptr) {
                    const uint32_t home = ProvSlotOf(HashProvPtr(sh.slots[cur].ptr));
                    if (((cur - home) & kMask) >= ((cur - hole) & kMask)) {
                        sh.slots[hole] = sh.slots[cur];
                        hole = cur;
                    }
                    cur = (cur + 1u) & kMask;
                }
                sh.slots[hole] = ProvEntry{nullptr, 0, 0};
                --sh.count;
                sh.countHint.store(sh.count, std::memory_order_release);
                g_provLive.fetch_sub(1, std::memory_order_release);
                if (foundSlack) ReleaseLiveSlack(foundSlack);
                break;
            }
            idx = (idx + 1u) & kMask;
        }
    }
    ReleaseSRWLockExclusive(&sh.lock);
    return foundBytes;
}

uint32_t ProvLookupReadOnly(void* ptr)
{
    if (!g_cache || !ptr) return 0;
    const uint64_t h = HashProvPtr(ptr);
    ProvShard& sh = g_cache->prov[ProvShardOf(h)];
    if (!sh.countHint.load(std::memory_order_acquire)) return 0;
    AcquireSRWLockShared(&sh.lock);
    uint32_t foundBytes = 0;
    if (sh.count) {
        constexpr uint32_t kMask = kProvSlots - 1u;
        uint32_t idx = ProvSlotOf(h);
        for (uint32_t step = 0; step < kProvSlots; ++step) {
            const ProvEntry& e = sh.slots[idx];
            if (e.ptr == nullptr) break;
            if (e.ptr == ptr) {
                foundBytes = e.actualBytes;
                break;
            }
            idx = (idx + 1u) & kMask;
        }
    }
    ReleaseSRWLockShared(&sh.lock);
    return foundBytes;
}

void AddHeld(uint32_t shardIdx, uint64_t bytes)
{
    g_held.fetch_add(bytes, std::memory_order_relaxed);
    if (shardIdx < kSmallShards) g_heldSmall.fetch_add(bytes, std::memory_order_relaxed);
    else g_heldLarge.fetch_add(bytes, std::memory_order_relaxed);
}

void SubHeld(uint32_t shardIdx, uint64_t bytes)
{
    g_held.fetch_sub(bytes, std::memory_order_relaxed);
    if (shardIdx < kSmallShards) g_heldSmall.fetch_sub(bytes, std::memory_order_relaxed);
    else g_heldLarge.fetch_sub(bytes, std::memory_order_relaxed);
}

// ---- OsPageCacheAsyncRelease: the releases the game's threads make, handed to one background thread ----
constexpr uint32_t kAsyncBlocks = 8192;
constexpr uint64_t kAsyncBytes = 128ull << 20;  // larger async release queue avoids synchronous VirtualFree stalls
constexpr uint32_t kSalvageScanLimit = 64;     // bounded newest-first scan under TryAcquire (<100 ns)
struct AsyncEntry {
    void* ptr;
    uint64_t bytes;
    uint64_t qpc;  // when it was queued
};
struct AsyncQueue {
    SRWLOCK lock = SRWLOCK_INIT;
    AsyncEntry e[kAsyncBlocks];
    uint32_t head = 0, count = 0;  // head = the oldest entry
    uint64_t bytes = 0;
};
AsyncQueue g_q;
std::atomic<uint32_t> g_qLen{0};  // g_q.count, readable without the lock
std::atomic<bool> g_asyncKey{false};  // the ini key
std::atomic<bool> g_asyncOn{false};   // the key, the cache on, no relief, the thread running, not paused
std::atomic<bool> g_asyncPaused{false};
std::atomic<bool> g_asyncHold{false};  // self-test only: the thread takes nothing
std::atomic<bool> g_asyncLow{false};   // memory low (OsPageCacheMemoryLow): releases at once
std::atomic<uint32_t> g_inFlight{0};   // entries taken off the queue and not yet released (0 or 1: the thread takes one at a time)
std::atomic<uint64_t> g_inFlightBytes{0};  // bytes currently in-flight on ReleaseThread
std::atomic<bool> g_asyncStop{false};
HANDLE g_asyncWake = nullptr;
HANDLE g_asyncThreadHandle = nullptr;
bool g_asyncThread = false;
bool g_asyncEverOn = false;
LARGE_INTEGER g_asyncFreq{};
std::atomic<uint64_t> g_aQueued{0}, g_aQueuedBytes{0}, g_aReleased{0}, g_aDrained{0}, g_aFullBlocks{0}, g_aFullBytes{0},
    g_aBusy{0}, g_aPaused{0}, g_aMaxBlocks{0}, g_aMaxBytes{0}, g_aMaxWaitUs{0}, g_aDrains{0}, g_aDrainBusy{0}, g_aOffWait{0},
    g_aLow{0}, g_aThreadUs{0}, g_aThreadMaxUs{0}, g_aSalvaged{0}, g_aSalvagedBytes{0};

void StoreMax(std::atomic<uint64_t>& m, uint64_t v)
{
    uint64_t c = m.load(std::memory_order_relaxed);
    while (v > c && !m.compare_exchange_weak(c, v, std::memory_order_relaxed)) {}
}

// The queue's lock for a game thread: a few microseconds of tries, never a wait.
bool TryLockQueue()
{
    for (int i = 0; i < 256; ++i) {
        if (TryAcquireSRWLockExclusive(&g_q.lock)) return true;
        YieldProcessor();
    }
    return false;
}

uint64_t QpcNow()
{
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return static_cast<uint64_t>(t.QuadPart);
}

// A block the game's thread is done with: queued for the release thread, or released now. Same result as g_osFree for
// every argument (a null pointer is passed on: VirtualFree fails for it as it does for the game).
BOOL OsRelease(void* ptr, uint64_t bytes)
{
    if (!ptr) return g_osFree(ptr);
    if (!g_asyncOn.load(std::memory_order_relaxed)) {
        if (g_asyncPaused.load(std::memory_order_relaxed)) g_aPaused.fetch_add(1, std::memory_order_relaxed);
        return g_osFree(ptr);
    }
    if (g_asyncLow.load(std::memory_order_relaxed)) {
        g_aLow.fetch_add(1, std::memory_order_relaxed);
        return g_osFree(ptr);
    }
    if (!TryLockQueue()) {
        g_aBusy.fetch_add(1, std::memory_order_relaxed);
        return g_osFree(ptr);
    }
    bool wake = false, queued = false;
    if (!g_asyncOn.load(std::memory_order_relaxed)) {
        // switched off (or paused) while waiting for the lock: as the game
        if (!g_asyncPaused.load(std::memory_order_relaxed)) g_aOffWait.fetch_add(1, std::memory_order_relaxed);
    } else if (g_q.count >= kAsyncBlocks) {
        g_aFullBlocks.fetch_add(1, std::memory_order_relaxed);
    } else if (g_q.bytes + bytes > kAsyncBytes &&
               !(g_q.count == 0 && g_inFlightBytes.load(std::memory_order_acquire) == 0 && bytes <= (512ull << 20))) {
        g_aFullBytes.fetch_add(1, std::memory_order_relaxed);
    } else {
        AsyncEntry& e = g_q.e[(g_q.head + g_q.count) % kAsyncBlocks];
        e.ptr = ptr;
        e.bytes = bytes;
        e.qpc = QpcNow();
        wake = g_q.count == 0;
        ++g_q.count;
        g_q.bytes += bytes;
        g_qLen.store(g_q.count, std::memory_order_relaxed);
        StoreMax(g_aMaxBlocks, g_q.count);
        StoreMax(g_aMaxBytes, g_q.bytes);
        queued = true;
    }
    ReleaseSRWLockExclusive(&g_q.lock);
    if (!queued) {
        if (g_asyncPaused.load(std::memory_order_relaxed)) g_aPaused.fetch_add(1, std::memory_order_relaxed);
        return g_osFree(ptr);
    }
    g_aQueued.fetch_add(1, std::memory_order_relaxed);
    g_aQueuedBytes.fetch_add(bytes, std::memory_order_relaxed);
    if (wake && g_asyncWake) SetEvent(g_asyncWake);
    return TRUE;  // VirtualFree(MEM_RELEASE) of a block the manager allocated succeeds; the manager ignores the result
}

// Non-blocking recycle of a matching exact-size block already queued for async VirtualFree (only on AllocateImpl cache
// misses, sizes <= MaxBlock(cap), never while paused or memory-low). Preserves exact FIFO order of remaining entries.
void* SalvageFromAsyncQueue(uint64_t size)
{
    if (!g_qLen.load(std::memory_order_relaxed)) return nullptr;
    if (!g_asyncOn.load(std::memory_order_relaxed) || g_asyncPaused.load(std::memory_order_relaxed) ||
        g_asyncLow.load(std::memory_order_relaxed))
        return nullptr;
    const uint64_t cap = g_cap.load(std::memory_order_relaxed);
    if (size < 4096 || (size & 4095) || size > MaxBlock(cap)) return nullptr;
    if (!TryAcquireSRWLockExclusive(&g_q.lock)) return nullptr;
    void* found = nullptr;
    if (g_q.count && g_asyncOn.load(std::memory_order_relaxed) && !g_asyncPaused.load(std::memory_order_relaxed)) {
        const uint32_t limit = (std::min)(g_q.count, kSalvageScanLimit);
        for (uint32_t step = 0; step < limit; ++step) {
            const uint32_t k = g_q.count - 1 - step;  // newest first: warmest in TLB/cache, smallest shift
            const uint32_t idx = (g_q.head + k) % kAsyncBlocks;
            if (g_q.e[idx].bytes == size && g_q.e[idx].ptr != nullptr) {
                found = g_q.e[idx].ptr;
                for (uint32_t j = k; j + 1 < g_q.count; ++j)
                    g_q.e[(g_q.head + j) % kAsyncBlocks] = g_q.e[(g_q.head + j + 1) % kAsyncBlocks];
                --g_q.count;
                g_q.bytes -= size;
                g_qLen.store(g_q.count, std::memory_order_relaxed);
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_q.lock);
    if (found) {
        g_aSalvaged.fetch_add(1, std::memory_order_relaxed);
        g_aSalvagedBytes.fetch_add(size, std::memory_order_relaxed);
    }
    return found;
}

// Takes the oldest entry (lock held by the caller).
AsyncEntry PopLocked()
{
    AsyncEntry e = g_q.e[g_q.head];
    g_q.head = (g_q.head + 1) % kAsyncBlocks;
    --g_q.count;
    g_q.bytes -= e.bytes;
    g_qLen.store(g_q.count);
    return e;
}

void NoteWait(const AsyncEntry& e)
{
    const uint64_t now = QpcNow();
    if (g_asyncFreq.QuadPart && now > e.qpc)
        StoreMax(g_aMaxWaitUs, QpcToMicroseconds(now - e.qpc, static_cast<uint64_t>(g_asyncFreq.QuadPart)));
}

// Everything queued, released now on the calling thread, oldest first.
uint64_t DrainQueue(bool failedRequest)
{
    uint64_t n = 0;
    for (;;) {
        AsyncEntry batch[64];
        int k = 0;
        if (!failedRequest) AcquireSRWLockExclusive(&g_q.lock);
        else if (!TryLockQueue()) {
            g_aDrainBusy.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        while (k < 64 && g_q.count) batch[k++] = PopLocked();
        ReleaseSRWLockExclusive(&g_q.lock);
        for (int i = 0; i < k; ++i) {
            NoteWait(batch[i]);
            g_osFree(batch[i].ptr);
        }
        n += k;
        if (k < 64) break;
    }
    if (failedRequest)
        for (int i = 0; i < 100 && g_inFlight.load(std::memory_order_acquire); ++i) Sleep(1);
    if (n) {
        g_aDrained.fetch_add(n, std::memory_order_relaxed);
        g_aDrains.fetch_add(1, std::memory_order_relaxed);
    }
    return n;
}

DWORD WINAPI ReleaseThread(void*)
{
    for (;;) {
        WaitForSingleObject(g_asyncWake, 1000);
        if (g_asyncStop.load(std::memory_order_acquire)) break;
        while (!g_asyncPaused.load(std::memory_order_relaxed) && !g_asyncHold.load(std::memory_order_relaxed)) {
            AcquireSRWLockExclusive(&g_q.lock);
            if (!g_q.count) {
                ReleaseSRWLockExclusive(&g_q.lock);
                break;
            }
            const AsyncEntry e = PopLocked();
            g_inFlightBytes.store(e.bytes, std::memory_order_release);
            g_inFlight.store(1, std::memory_order_release);  // before releasing lock (WaitIdle & oversized cap)
            ReleaseSRWLockExclusive(&g_q.lock);
            NoteWait(e);
            const uint64_t t0 = QpcNow();
            g_osFree(e.ptr);
            const uint64_t t1 = QpcNow();
            if (g_asyncFreq.QuadPart && t1 > t0) {
                const uint64_t us = QpcToMicroseconds(t1 - t0, static_cast<uint64_t>(g_asyncFreq.QuadPart));
                g_aThreadUs.fetch_add(us, std::memory_order_relaxed);
                StoreMax(g_aThreadMaxUs, us);
            }
            g_aReleased.fetch_add(1, std::memory_order_relaxed);
            g_inFlightBytes.store(0, std::memory_order_release);
            g_inFlight.store(0, std::memory_order_release);
        }
    }
    return 0;
}

bool StartReleaseThread()
{
    if (g_asyncThread) return true;
    g_asyncStop.store(false, std::memory_order_release);
    QueryPerformanceFrequency(&g_asyncFreq);
    if (!g_asyncWake) g_asyncWake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g_asyncWake) return false;
    HANDLE t = CreateThread(nullptr, 64 * 1024, ReleaseThread, nullptr, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (!t) return false;
    DescribeThread(t, L"OblivionPerfFix OS release");
    g_asyncThreadHandle = t;
    g_asyncThread = true;
    return true;
}

// Applies the key with the cache's own state (SetOsPageCache); a switch-off drains on the calling thread (the 1-second tick).
void ApplyAsync(bool cacheOn)
{
    const bool want = g_asyncKey.load() && cacheOn && !g_asyncPaused.load();
    if (want && !g_asyncThread && !StartReleaseThread()) {
        static bool logged = false;
        if (!logged) Log("[oscache] OsPageCacheAsyncRelease: the release thread could not be started, releases stay on the calling thread");
        logged = true;
        return;
    }
    g_asyncOn.store(want);
    if (want) g_asyncEverOn = true;
    if ((!want || g_asyncLow.load()) && !g_asyncPaused.load())
        DrainQueue(false);
}

void ResetShard(Shard& sh)
{
    sh.lock = SRWLOCK_INIT;
    sh.freeNodes = kNil16;
    for (uint32_t i = kShardNodes; i-- > 0;) {
        sh.nodes[i].older = sh.freeNodes;
        sh.freeNodes = static_cast<uint16_t>(i);
    }
    memset(sh.buckets, 0, sizeof sh.buckets);
    sh.oldest = sh.newest = kNil16;
    sh.held = 0;
    sh.count = 0;
    sh.oldestTsc.store(kTscEmpty, std::memory_order_relaxed);
    sh.heldHint.store(0, std::memory_order_relaxed);
    sh.countHint.store(0, std::memory_order_relaxed);
}

void ResetCache(Cache& c)
{
    for (uint32_t s = 0; s < kShards; ++s) ResetShard(c.shards[s]);
    for (uint32_t s = 0; s < kProvShards; ++s) ResetProvShard(c.prov[s]);
    g_held.store(0, std::memory_order_relaxed);
    g_heldSmall.store(0, std::memory_order_relaxed);
    g_heldLarge.store(0, std::memory_order_relaxed);
    g_peak.store(0, std::memory_order_relaxed);
    g_count.store(0, std::memory_order_relaxed);
    g_provLive.store(0, std::memory_order_relaxed);
    g_provPeak.store(0, std::memory_order_relaxed);
    g_liveSlackBytes.store(0, std::memory_order_relaxed);
    g_peakSlackBytes.store(0, std::memory_order_relaxed);
}

uint16_t FindBucket(Shard& sh, uint64_t size, bool create)
{
    uint32_t h = static_cast<uint32_t>(((size >> 12) * 0xBF58476D1CE4E5B9ull) >> 57) & (kShardBuckets - 1);
    for (uint32_t n = 0; n < kShardBuckets; ++n, h = (h + 1) & (kShardBuckets - 1)) {
        Bucket& b = sh.buckets[h];
        if (b.key == size) return static_cast<uint16_t>(h);
        if (!b.key) {
            if (!create) return kNil16;
            b.key = size;
            b.bytes = 0;
            b.newest = b.oldest = kNil16;
            b.count = 0;
            return static_cast<uint16_t>(h);
        }
    }
    return kNil16;
}

void UpdateShardHints(Shard& sh)
{
    sh.countHint.store(sh.count, std::memory_order_release);
    sh.heldHint.store(sh.held, std::memory_order_relaxed);
    sh.oldestTsc.store(sh.oldest != kNil16 ? sh.nodes[sh.oldest].tsc : kTscEmpty, std::memory_order_relaxed);
}

// Unlink node i from both lists in sh (sh.lock held). Does NOT touch global g_held / g_count (caller updates cleanly).
void Unlink(Shard& sh, uint16_t i)
{
    Node& n = sh.nodes[i];
    if (n.older != kNil16) sh.nodes[n.older].newer = n.newer; else sh.oldest = n.newer;
    if (n.newer != kNil16) sh.nodes[n.newer].older = n.older; else sh.newest = n.older;
    Bucket& b = sh.buckets[n.bucket];
    if (n.sizeOlder != kNil16) sh.nodes[n.sizeOlder].sizeNewer = n.sizeNewer; else b.oldest = n.sizeNewer;
    if (n.sizeNewer != kNil16) sh.nodes[n.sizeNewer].sizeOlder = n.sizeOlder; else b.newest = n.sizeOlder;
    b.bytes -= n.bytes;
    --b.count;
    sh.held -= n.bytes;
    --sh.count;
    n.older = sh.freeNodes;
    sh.freeNodes = i;
}

void* Take(uint64_t size)
{
    if (size < 4096) return nullptr;
    const uint32_t shardIdx = ShardOf(size);
    Shard& sh = g_cache->shards[shardIdx];
    if (!sh.countHint.load(std::memory_order_acquire)) return nullptr;
    void* p = nullptr;
    uint32_t tookBytes = 0;
    AcquireSRWLockExclusive(&sh.lock);
    const uint16_t bi = sh.count ? FindBucket(sh, size, false) : kNil16;
    if (bi != kNil16 && sh.buckets[bi].count) {
        const uint16_t i = sh.buckets[bi].newest;  // the most recently released block: the warmest
        p = sh.nodes[i].ptr;
        tookBytes = sh.nodes[i].bytes;
        Unlink(sh, i);
        UpdateShardHints(sh);
        SubHeld(shardIdx, tookBytes);
        g_count.fetch_sub(1, std::memory_order_relaxed);
    }
    ReleaseSRWLockExclusive(&sh.lock);
    return p;
}

// Picks the shard holding the oldest block in [beginShard, endShard) via lock-free oldestTsc hints.
uint32_t PickOldestShardInRange(uint32_t beginShard, uint32_t endShard)
{
    uint32_t best = kShards;
    uint64_t bestTsc = kTscEmpty;
    for (uint32_t s = beginShard; s < endShard; ++s) {
        const uint64_t tsc = g_cache->shards[s].oldestTsc.load(std::memory_order_relaxed);
        if (tsc < bestTsc) {
            bestTsc = tsc;
            best = s;
        }
    }
    return best;
}

// Picks the shard holding the globally oldest block while protecting the <= 64 KiB floor (min(32 MiB, cap / 4)).
// When <= 64 KiB cached bytes are at or below the protected floor, evicts > 64 KiB shards (8..63) exclusively,
// falling back to <= 64 KiB shards only if all > 64 KiB shards are empty.
uint32_t PickOldestShard(uint64_t cap, bool protectSmall)
{
    if (protectSmall && g_heldSmall.load(std::memory_order_relaxed) <= OsPageCacheSmallReserveBytes(cap)) {
        const uint32_t largeBest = PickOldestShardInRange(kSmallShards, kShards);
        if (largeBest != kShards) return largeBest;
    }
    return PickOldestShardInRange(0, kShards);
}

// Evicts oldest blocks strictly from shards in [beginShard, endShard) until heldMetric <= cap.
uint64_t EvictRangeToCap(uint32_t beginShard, uint32_t endShard, std::atomic<uint64_t>& heldMetric, uint64_t cap,
                         bool toAsync, bool countAsTrim)
{
    uint64_t evictedTotal = 0;
    void* evict[kMaxEvict];
    uint64_t evictBytes[kMaxEvict];
    int ne = 0;
    int emptyPasses = 0;
    while (heldMetric.load(std::memory_order_relaxed) > cap) {
        const uint32_t s = PickOldestShardInRange(beginShard, endShard);
        if (s == kShards) break;
        Shard& sh = g_cache->shards[s];
        void* p = nullptr;
        uint32_t bytes = 0;
        AcquireSRWLockExclusive(&sh.lock);
        if (heldMetric.load(std::memory_order_relaxed) > cap && sh.oldest != kNil16) {
            p = sh.nodes[sh.oldest].ptr;
            bytes = sh.nodes[sh.oldest].bytes;
            Unlink(sh, sh.oldest);
            UpdateShardHints(sh);
            SubHeld(s, bytes);
            g_count.fetch_sub(1, std::memory_order_relaxed);
        }
        ReleaseSRWLockExclusive(&sh.lock);
        if (p) {
            emptyPasses = 0;
            evict[ne] = p;
            evictBytes[ne] = bytes;
            ++ne;
            ++evictedTotal;
            if (!countAsTrim) g_evictCap.fetch_add(1, std::memory_order_relaxed);
            if (ne == kMaxEvict) {
                for (int k = 0; k < ne; ++k) {
                    if (toAsync) OsRelease(evict[k], evictBytes[k]);
                    else g_osFree(evict[k]);
                }
                ne = 0;
            }
        } else {
            if (++emptyPasses > static_cast<int>(endShard - beginShard)) break;
        }
    }
    for (int k = 0; k < ne; ++k) {
        if (toAsync) OsRelease(evict[k], evictBytes[k]);
        else g_osFree(evict[k]);
    }
    return evictedTotal;
}

// Brings global g_held down to <= cap by evicting globally oldest blocks, acquiring at most ONE shard lock at a time.
uint64_t EvictGlobalToCap(uint64_t cap, bool toAsync, bool countAsTrim)
{
    uint64_t evictedTotal = 0;
    void* evict[kMaxEvict];
    uint64_t evictBytes[kMaxEvict];
    int ne = 0;
    int emptyPasses = 0;
    while (g_held.load(std::memory_order_relaxed) > cap) {
        const uint32_t s = PickOldestShard(cap, !countAsTrim);
        if (s == kShards) break;
        Shard& sh = g_cache->shards[s];
        void* p = nullptr;
        uint32_t bytes = 0;
        AcquireSRWLockExclusive(&sh.lock);
        if (g_held.load(std::memory_order_relaxed) > cap && sh.oldest != kNil16) {
            p = sh.nodes[sh.oldest].ptr;
            bytes = sh.nodes[sh.oldest].bytes;
            Unlink(sh, sh.oldest);
            UpdateShardHints(sh);
            SubHeld(s, bytes);
            g_count.fetch_sub(1, std::memory_order_relaxed);
        }
        ReleaseSRWLockExclusive(&sh.lock);
        if (p) {
            emptyPasses = 0;
            evict[ne] = p;
            evictBytes[ne] = bytes;
            ++ne;
            ++evictedTotal;
            if (!countAsTrim) g_evictCap.fetch_add(1, std::memory_order_relaxed);
            if (ne == kMaxEvict) {
                for (int k = 0; k < ne; ++k) {
                    if (toAsync) OsRelease(evict[k], evictBytes[k]);
                    else g_osFree(evict[k]);
                }
                ne = 0;
            }
        } else {
            if (++emptyPasses > static_cast<int>(kShards)) break;
        }
    }
    for (int k = 0; k < ne; ++k) {
        if (toAsync) OsRelease(evict[k], evictBytes[k]);
        else g_osFree(evict[k]);
    }
    return evictedTotal;
}

// Keeps a released block; false = release it to the OS as the game does.
bool Put(void* ptr, uint64_t size)
{
    const uint64_t cap = g_cap.load(std::memory_order_relaxed);
    if (!ptr || size < 4096 || (size & 4095) || size > MaxBlock(cap)) return false;
    const uint32_t shardIdx = ShardOf(size);
    Shard& sh = g_cache->shards[shardIdx];
    void* evict[kMaxEvict + 2];
    uint64_t evictBytes[kMaxEvict + 2];
    int ne = 0;
    uint64_t localEvictBytes = 0;
    uint32_t localEvictCount = 0;
    bool kept = true;
    const uint64_t now = g_nowMs();
    const uint64_t tsc = __rdtsc();
    AcquireSRWLockExclusive(&sh.lock);
    // Re-check admission under the shard lock so a Put paused across g_on off cannot publish after Release(0).
    if (!g_on.load(std::memory_order_acquire)) {
        ReleaseSRWLockExclusive(&sh.lock);
        return false;
    }
    const uint16_t bi = FindBucket(sh, size, true);
    if (bi == kNil16) {
        kept = false;
    } else {
        if (sh.freeNodes == kNil16) {  // shard full by count: oldest block in this shard goes
            const uint32_t eb = sh.nodes[sh.oldest].bytes;
            evictBytes[ne] = eb;
            evict[ne++] = sh.nodes[sh.oldest].ptr;
            localEvictBytes += eb;
            ++localEvictCount;
            Unlink(sh, sh.oldest);
            g_evictRoom.fetch_add(1, std::memory_order_relaxed);
        }
        Bucket& b = sh.buckets[bi];
        const uint16_t i = sh.freeNodes;
        Node& n = sh.nodes[i];
        sh.freeNodes = n.older;
        n.ptr = ptr;
        n.bytes = static_cast<uint32_t>(size);
        n.freedMs = now;
        n.tsc = tsc;
        n.bucket = bi;
        n.older = sh.newest;
        n.newer = kNil16;
        if (sh.newest != kNil16) sh.nodes[sh.newest].newer = i; else sh.oldest = i;
        sh.newest = i;
        n.sizeOlder = b.newest;
        n.sizeNewer = kNil16;
        if (b.newest != kNil16) sh.nodes[b.newest].sizeNewer = i; else b.oldest = i;
        b.newest = i;
        b.bytes += size;
        ++b.count;
        sh.held += size;
        ++sh.count;
        // one size holds at most half the cap: its oldest blocks go first (local to this shard!)
        while (b.bytes > cap / 2 && b.oldest != i && ne < kMaxEvict) {
            const uint32_t eb = sh.nodes[b.oldest].bytes;
            evictBytes[ne] = eb;
            evict[ne++] = sh.nodes[b.oldest].ptr;
            localEvictBytes += eb;
            ++localEvictCount;
            Unlink(sh, b.oldest);
            g_evictSize.fetch_add(1, std::memory_order_relaxed);
        }
        if (b.bytes > cap / 2) {  // still over per-size limit: this block is not kept either
            Unlink(sh, i);
            kept = false;
        }
        UpdateShardHints(sh);
        // Add before subtract while holding sh.lock so global counters never transiently underflow.
        if (kept) {
            AddHeld(shardIdx, size);
            g_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (localEvictBytes) SubHeld(shardIdx, localEvictBytes);
        if (localEvictCount) g_count.fetch_sub(localEvictCount, std::memory_order_relaxed);
    }
    ReleaseSRWLockExclusive(&sh.lock);
    for (int k = 0; k < ne; ++k) OsRelease(evict[k], evictBytes[k]);
    if (kept) {
        // Protected <= 64 KiB floor: > 64 KiB blocks may never exceed cap - min(32 MiB, cap / 4),
        // leaving 32 MiB (at 256 MiB cap) exclusively available for hot 64 KiB small-pool pages.
        if (shardIdx >= kSmallShards) {
            const uint64_t largeCap = cap - OsPageCacheSmallReserveBytes(cap);
            if (g_heldLarge.load(std::memory_order_relaxed) > largeCap)
                EvictRangeToCap(kSmallShards, kShards, g_heldLarge, largeCap, /*toAsync=*/true, /*countAsTrim=*/false);
        }
        uint64_t heldNow = g_held.load(std::memory_order_relaxed);
        if (heldNow > cap) {
            EvictGlobalToCap(cap, /*toAsync=*/true, /*countAsTrim=*/false);
            heldNow = g_held.load(std::memory_order_relaxed);
        }
        StoreMax(g_peak, heldNow);
    }
    return kept;
}

// Releases blocks older than maxAgeMs (all with maxAgeMs = 0) to the OS, outside all locks, one shard at a time.
uint64_t Release(uint64_t maxAgeMs)
{
    if (!g_cache) return 0;
    uint64_t total = 0;
    for (uint32_t s = 0; s < kShards; ++s) {
        Shard& sh = g_cache->shards[s];
        // On full drain (maxAgeMs == 0), acquire EVERY shard lock even if countHint == 0 so an in-progress Put
        // that passed the outer check before g_on cleared is serialized with the sweep and cannot strand a block.
        if (maxAgeMs != 0 && !sh.countHint.load(std::memory_order_acquire)) continue;
        for (;;) {
            void* batch[256];
            int n = 0;
            uint64_t freedBytes = 0;
            const uint64_t now = maxAgeMs ? g_nowMs() : 0;
            AcquireSRWLockExclusive(&sh.lock);
            while (n < 256 && sh.oldest != kNil16 && (!maxAgeMs || now - sh.nodes[sh.oldest].freedMs >= maxAgeMs)) {
                batch[n++] = sh.nodes[sh.oldest].ptr;
                freedBytes += sh.nodes[sh.oldest].bytes;
                Unlink(sh, sh.oldest);
            }
            if (n) {
                UpdateShardHints(sh);
                SubHeld(s, freedBytes);
                g_count.fetch_sub(static_cast<uint32_t>(n), std::memory_order_relaxed);
            }
            ReleaseSRWLockExclusive(&sh.lock);
            for (int k = 0; k < n; ++k) g_osFree(batch[k]);
            total += static_cast<uint64_t>(n);
            if (n < 256) break;
        }
    }
    return total;
}

void* AllocExactOs(SIZE_T size)
{
    void* p = g_osAlloc(size);
    if (!p && (g_count.load(std::memory_order_relaxed) || g_qLen.load(std::memory_order_relaxed) ||
               g_inFlight.load(std::memory_order_relaxed))) {
        g_allocFails.fetch_add(1, std::memory_order_relaxed);
        DrainQueue(true);
        g_flushed.fetch_add(Release(0), std::memory_order_relaxed);
        p = g_osAlloc(size);
    }
    return p;
}

void* AllocCore(SIZE_T size, bool cachePath, bool allowBucket = false, bool unlockedPath = false)
{
    const bool cacheOn = g_on.load(std::memory_order_acquire);
    const uint64_t cap = g_cap.load(std::memory_order_relaxed);
    const uint64_t maxBlk = MaxBlock(cap);

    // 1/4-octave size-class bucketing (with atomic live rounding slack cap):
    // Only for verified AllocateImpl callers (0xDF1B4F, 0xDF1B65, 0xDF1BC1, 0xDF1C2F) while cacheOn (!g_relief),
    // for page-aligned sizes strictly in (64 KiB, 16 MiB] whose rounded size fits MaxBlock(cap).
    // Reserve rounding slack ATOMICALLY via CAS BEFORE selecting a rounded block; undo on every failure,
    // exact fallback, shard-full, or concurrent MemoryRelief/disable transition.
    bool useBucket = false;
    SIZE_T wantBytes = size;
    uint64_t reservedSlack = 0;
    uint64_t reserveGen = 0;
    if (allowBucket && cacheOn && !g_relief.load(std::memory_order_acquire) &&
        size > kMinBucketSize && size <= kMaxBucketSize && (size & 4095) == 0) {
        const size_t rounded = OsPageCacheBucketSize(size);
        if (rounded <= maxBlk) {
            if (rounded == size) {
                wantBytes = rounded;
                useBucket = true;
            } else {
                const uint64_t addSlack = static_cast<uint64_t>(rounded - size);
                bool capHit = false;
                if (TryReserveLiveSlack(addSlack, &reserveGen, &capHit)) {
                    wantBytes = rounded;
                    useBucket = true;
                    reservedSlack = addSlack;
                } else if (capHit) {
                    g_slackCapHits.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }

    if (cacheOn && (cachePath || useBucket)) {
        void* p = Take(wantBytes);
        if (!p) p = SalvageFromAsyncQueue(wantBytes);
        if (p) {
            if (wantBytes > size) {
                if (g_reliefGen.load(std::memory_order_acquire) != reserveGen) {
                    ReleaseLiveSlack(reservedSlack);
                    reservedSlack = 0;
                    g_osFree(p);
                    return AllocExactOs(size);
                }
                const int insRes =
                    ProvInsertReserved(p, static_cast<uint32_t>(wantBytes), static_cast<uint32_t>(reservedSlack), reserveGen);
                if (insRes != 0) {
                    ReleaseLiveSlack(reservedSlack);
                    reservedSlack = 0;
                    if (insRes == 1) {
                        // Fail-closed: provenance shard full -> release cached block & allocate exact size without rounding.
                        g_provFull.fetch_add(1, std::memory_order_relaxed);
                        OsRelease(p, wantBytes);
                    } else {
                        // MemoryRelief or cache disable struck -> release directly to OS & allocate exact size.
                        g_osFree(p);
                    }
                    return AllocExactOs(size);
                }
                reservedSlack = 0;  // ownership transferred to ProvEntry exactly once
                g_bucketHits.fetch_add(1, std::memory_order_relaxed);
                g_bucketHitBytes.fetch_add(wantBytes, std::memory_order_relaxed);
                g_bucketRoundedAllocs.fetch_add(1, std::memory_order_relaxed);
            }
            g_hits.fetch_add(1, std::memory_order_relaxed);
            g_hitBytes.fetch_add(wantBytes, std::memory_order_relaxed);
            return p;
        }
        g_misses.fetch_add(1, std::memory_order_relaxed);
        g_missBytes.fetch_add(wantBytes, std::memory_order_relaxed);
    }

    // If MemoryRelief or disable struck before slow OS VirtualAlloc, drop rounding and release slack immediately.
    if (reservedSlack && g_reliefGen.load(std::memory_order_acquire) != reserveGen) {
        ReleaseLiveSlack(reservedSlack);
        reservedSlack = 0;
        wantBytes = size;
    }

    void* p = g_osAlloc(wantBytes);
    // Out of memory or address space: release any reserved slack, drain/flush kept blocks, and retry with exact size.
    if (!p) {
        if (reservedSlack) {
            ReleaseLiveSlack(reservedSlack);
            reservedSlack = 0;
        }
        const bool canFlush = g_count.load(std::memory_order_relaxed) || g_qLen.load(std::memory_order_relaxed) ||
                              g_inFlight.load(std::memory_order_relaxed);
        if (canFlush) {
            g_allocFails.fetch_add(1, std::memory_order_relaxed);
            DrainQueue(true);
            g_flushed.fetch_add(Release(0), std::memory_order_relaxed);
        }
        if (canFlush || wantBytes > size) {
            wantBytes = size;
            p = g_osAlloc(size);
        }
    }
    if (p && wantBytes > size) {
        // If MemoryRelief or disable struck while g_osAlloc was in flight, never publish new rounding slack:
        // free the rounded block, undo the slack reservation, and serve exact size.
        if (g_reliefGen.load(std::memory_order_acquire) != reserveGen) {
            ReleaseLiveSlack(reservedSlack);
            reservedSlack = 0;
            g_osFree(p);
            return AllocExactOs(size);
        }
        const int insRes =
            ProvInsertReserved(p, static_cast<uint32_t>(wantBytes), static_cast<uint32_t>(reservedSlack), reserveGen);
        if (insRes != 0) {
            ReleaseLiveSlack(reservedSlack);
            reservedSlack = 0;
            if (insRes == 1) g_provFull.fetch_add(1, std::memory_order_relaxed);
            g_osFree(p);
            return AllocExactOs(size);
        }
        reservedSlack = 0;  // ownership transferred to ProvEntry exactly once
        g_bucketRoundedAllocs.fetch_add(1, std::memory_order_relaxed);
    } else if (reservedSlack) {
        ReleaseLiveSlack(reservedSlack);
        reservedSlack = 0;
    }
    // Pre-fault fresh 64 KiB OS blocks ONLY on the confirmed unlocked AllocateImpl return path
    // (g_cacheRet[0], exe+0xDF1B4A — never g_cacheRet[1] which executes under held FMallocBinned2::Mutex) and
    // ONLY while OsPageCache is active (and real OS alloc, never selftest FakeAlloc).
    if (p && unlockedPath && cacheOn && wantBytes == 65536 && g_osAlloc == &RealAlloc) {
        auto* const bytes = static_cast<volatile uint8_t*>(p);
        for (size_t off = 0; off < 65536; off += 4096) bytes[off] = 0;
    }
    return p;
}

BOOL FreeCore(void* ptr, SIZE_T size)
{
    // Rule 5: arena check sits ahead of provenance / g_on / MemoryRelief / OsPageCache Put / salvage / async queue.
    // Hot path (small-pool 64 KiB .. 16 MiB frees) pays at most one count + size compare with zero locks.
    if (g_arenaCount.load(std::memory_order_acquire) != 0 &&
        (size >= g_arenaMinBytes.load(std::memory_order_relaxed) || size == 0)) {
        BOOL arenaRes = TRUE;
        if (TryArenaFree(ptr, &arenaRes)) return arenaRes;
    }

    // Exact provenance removal: runs UNCONDITIONALLY (including during MemoryRelief or cache disable)
    // so rounded blocks drain cleanly with zero leaks and zero stale-address reuse.
    // Hot 64 KiB small-pool frees (size == 65536) and > 16 MiB frees never enter provenance (0 locks).
    SIZE_T trueSize = size;
    if (ptr && g_provLive.load(std::memory_order_acquire) != 0 &&
        ((size > kMinBucketSize && size <= kMaxBucketSize) || size == 0)) {
        const uint32_t actual = ProvRemove(ptr);
        if (actual != 0) {
            if (actual < size) return g_osFree(ptr);  // defensive fail-closed: never cache if invariant violated
            trueSize = actual;
        }
    }

    if (g_on.load(std::memory_order_acquire)) {
        // Exact-origin invariant: never relabel an un-provenanced block to a larger bucket.
        // Only cache trueSize if it is <= 64 KiB, > 16 MiB (Put rejects > MaxBlock anyway), or already on an exact
        // bucket boundary (either provenanced or allocated on an exact boundary such as 128K/256K/1M).
        const bool bucketAligned =
            trueSize <= kMinBucketSize || trueSize > kMaxBucketSize || trueSize == OsPageCacheBucketSize(trueSize);
        if (bucketAligned && Put(ptr, trueSize)) {
            g_puts.fetch_add(1, std::memory_order_relaxed);
            return TRUE;
        }
        // If g_on turned off before Put entered its shard lock, release directly outside all locks.
        if (!g_on.load(std::memory_order_acquire)) return g_osFree(ptr);
        g_passed.fetch_add(1, std::memory_order_relaxed);
        return OsRelease(ptr, trueSize);  // OsPageCacheAsyncRelease (as g_osFree while it is off), charging trueSize
    }
    return g_osFree(ptr);
}

// ---- the detours ----
void* AllocHook(SIZE_T size)
{
    const void* const ret = _ReturnAddress();
    if (g_arenaTls.mode != ArenaTlsMode::None) {
        if (void* p = TryArenaAlloc(size, ret)) return p;
    }
    const void* const cr0 = g_cacheRet[0].load(std::memory_order_acquire);
    const void* const cr1 = g_cacheRet[1].load(std::memory_order_acquire);
    const void* const dr0 = g_directAllocRet[0].load(std::memory_order_acquire);
    const void* const dr1 = g_directAllocRet[1].load(std::memory_order_acquire);
    const bool unlockedPath = ret == cr0;
    const bool cachePath = unlockedPath || ret == cr1;
    const bool directAlloc = (dr0 && ret == dr0) || (dr1 && ret == dr1);
    return AllocCore(size, cachePath, /*allowBucket=*/cachePath || directAlloc, unlockedPath);
}

BOOL FreeHook(void* ptr, SIZE_T size)
{
    return FreeCore(ptr, size);
}

constexpr uint8_t kShortBack[2] = {0xEB, 0xF9};  // jmp at - 5

bool HotPatchFits(const uint8_t* at)
{
    for (int i = 1; i <= 5; ++i)
        if (at[-i] != 0xCC) return false;
    return WriteCodeAtomicFits(at, 2);
}

bool PatchJmp(uint8_t* at, const uint8_t* stub)
{
    const bool hot = CurrentLoadStage() != LoadStage::InDllMain;
    uint8_t* const jmpAt = hot ? at - 5 : at;
    const int64_t rel = stub - (jmpAt + 5);
    if (rel != static_cast<int32_t>(rel)) return false;
    uint8_t code[5] = {0xE9};
    const int32_t r32 = static_cast<int32_t>(rel);
    memcpy(code + 1, &r32, 4);
    if (!hot) {
        const rollback::PatchSite site = rollback::PatchSite::MakeCode(at, code, sizeof code);
        const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
            std::span<const rollback::PatchSite>(&site, 1), nullptr, {}, /*liveExposed=*/false, "oscache");
        return ro.applied;
    }
    if (!HotPatchFits(at)) {
        Log("[oscache] exe+0x%llX: no 5 bytes of padding before it, so it cannot be switched in one step while other threads "
            "may allocate: not patched", static_cast<unsigned long long>(at - Game().base));
        return false;
    }
    const rollback::PatchSite padSite = rollback::PatchSite::MakeCode(jmpAt, code, sizeof code);
    const rollback::RollbackOutcome roPad = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&padSite, 1), nullptr, {}, /*liveExposed=*/false, "oscache");
    if (!roPad.applied) return false;
    const rollback::PatchSite entrySite = rollback::PatchSite::MakeCodeAtomic(at, kShortBack, sizeof kShortBack);
    const rollback::RollbackOutcome roEntry = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&entrySite, 1), nullptr, {}, /*liveExposed=*/true, "oscache");
    return roEntry.applied;
}

// AllocateImpl's cache-miss calls: "test r14,r14; je; mov rcx,r14; call [LeaveCriticalSection]; mov rcx,rbp; call
// BinnedAllocFromOS; mov rcx,r14; mov rdi,rax; call [EnterCriticalSection]; jmp; mov rcx,rbp; call BinnedAllocFromOS;
// mov rdi,rax; test rdi,rdi" (the mutex-released call and the one without a mutex, UE 5.3 CachedOSPageAllocator.cpp).
const char kAllocateImpl[] =
    "4D 85 F6 74 1F 49 8B CE FF 15 ?? ?? ?? ?? 48 8B CD E8 ?? ?? ?? ?? 49 8B CE 48 8B F8 FF 15 ?? ?? ?? ?? EB 0B 48 8B CD "
    "E8 ?? ?? ?? ?? 48 8B F8 48 85 FF";
constexpr size_t kCall1 = 17, kCall2 = 39;

// Rule 1 verification patterns for Lumen zero-copy virtual-reserve arena:
// - AllocateImpl entry (0xDF1AE0) through >16 MiB bypass (0xDF1B08: shr rax,2; cmp rdx,rax; ja 0xDF1BAB)
const char kAllocImplBypass[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 48 89 7C 24 20 41 56 48 83 EC 20 "
    "4C 8B 74 24 68 49 8B D9 41 8B C0 48 8B EA "
    "48 C1 E8 02 48 3B D0 0F 87 ?? ?? ?? ??";
const char kDirectAllocMutex[] =
    "4D 85 F6 74 ?? 49 8B CE FF 15 ?? ?? ?? ?? 48 8B CD E8 ?? ?? ?? ??";
const char kDirectAllocNoMutex[] = "48 8B CD E8 ?? ?? ?? ??";
// - FreeImpl entry (0xDF6DA0) through >16 MiB bypass (0xDF6DC0: shr rax,2; cmp r12,rax; ja 0xDF6EB4)
const char kFreeImplBypass[] =
    "48 89 54 24 10 53 57 41 54 41 55 48 83 EC 28 4D 8B E0 45 8B E9 44 8B 44 24 70 48 8B FA 41 8B C0 "
    "48 C1 E8 02 4C 3B E0 0F 87 ?? ?? ?? ??";
const char kDirectFreeMutex[] =
    "48 8B 9C 24 90 00 00 00 48 85 DB 74 ?? 48 8B CB FF 15 ?? ?? ?? ?? 49 8B D4 48 8B CF E8 ?? ?? ?? ??";
const char kDirectFreeNoMutex[] =
    "49 8B D4 48 8B CF 48 83 C4 28 41 5D 41 5C 5F 5B E9 ?? ?? ?? ??";
// - All four 0x4000000 (64 MiB) FCachedOSPageAllocator cache-budget immediates
const char kLimitMallocLarge[] = "41 B8 00 00 00 04 48 89 54 24 20 48 8B D6 E8 ?? ?? ?? ??";
const char kLimitMallocSmall[] = "41 B8 00 00 00 04 48 89 54 24 20 41 8B D7 E8 ?? ?? ?? ??";
const char kLimitFreeCallers[] = "C7 44 24 20 00 00 00 04 E8 ?? ?? ?? ??";

bool VerifyLumenArenaInvariants(const uint8_t* allocFn, const uint8_t* freeFn, const uint8_t* ai, LumenArenaVerifyOut& out)
{
    out = {};
    InitArenaSystemInfo();
    if (g_pageSize < 4096 || (g_pageSize & (g_pageSize - 1)) != 0) return false;
    if (g_allocGran < 65536 || (kArenaDefaultReserveBytes % g_allocGran) != 0) return false;
    if (kArenaDefaultMinBytes <= (kBinned2CacheLimit >> 2)) return false;

    const Section& text = Game().text;
    // 1. AllocateImpl entry + >16 MiB bypass + both direct OS alloc call return addresses
    const Pattern pAllocBypass = ParsePattern(kAllocImplBypass);
    if (ai < text.begin + 0x59) return false;
    const uint8_t* const allocImpl = ai - 0x59;
    if (allocImpl + pAllocBypass.size() > text.end || !MatchesAt(allocImpl, pAllocBypass)) return false;
    const uint8_t* const allocBypass = allocImpl + 0x28;
    const uint8_t* const directAlloc = RipTarget(allocImpl + 0x2F, 2, 6);
    const Pattern pDirAllocM = ParsePattern(kDirectAllocMutex);
    const Pattern pDirAllocN = ParsePattern(kDirectAllocNoMutex);
    if (!text.Contains(directAlloc) || directAlloc + pDirAllocM.size() > text.end || !MatchesAt(directAlloc, pDirAllocM))
        return false;
    if (RipTarget(directAlloc + 17, 1, 5) != allocFn) return false;
    const uint8_t* const directRet0 = directAlloc + 22;
    const uint8_t* const noMutexAlloc = directAlloc + 5 + static_cast<int8_t>(directAlloc[4]);
    if (!text.Contains(noMutexAlloc) || noMutexAlloc + pDirAllocN.size() > text.end || !MatchesAt(noMutexAlloc, pDirAllocN))
        return false;
    if (RipTarget(noMutexAlloc + 3, 1, 5) != allocFn) return false;
    const uint8_t* const directRet1 = noMutexAlloc + 8;

    // 2. FreeImpl entry + >16 MiB bypass + both direct OS free calls
    const auto freeHits = FindAll(text, ParsePattern(kFreeImplBypass));
    if (freeHits.size() != 1) return false;
    const uint8_t* const freeImpl = freeHits[0];
    const uint8_t* const freeBypass = freeImpl + 0x20;
    const uint8_t* const directFree = RipTarget(freeImpl + 0x27, 2, 6);
    const Pattern pDirFreeM = ParsePattern(kDirectFreeMutex);
    const Pattern pDirFreeN = ParsePattern(kDirectFreeNoMutex);
    if (!text.Contains(directFree) || directFree + pDirFreeM.size() > text.end || !MatchesAt(directFree, pDirFreeM))
        return false;
    if (RipTarget(directFree + 28, 1, 5) != freeFn) return false;
    const uint8_t* const noMutexFree = directFree + 13 + static_cast<int8_t>(directFree[12]);
    if (!text.Contains(noMutexFree) || noMutexFree + pDirFreeN.size() > text.end || !MatchesAt(noMutexFree, pDirFreeN))
        return false;
    if (RipTarget(noMutexFree + 16, 1, 5) != freeFn) return false;

    // 3. All four 0x4000000 (64 MiB) cache-budget immediates calling AllocateImpl / FreeImpl
    const auto limLarge = FindAll(text, ParsePattern(kLimitMallocLarge));
    const auto limSmall = FindAll(text, ParsePattern(kLimitMallocSmall));
    const auto limFree = FindAll(text, ParsePattern(kLimitFreeCallers));
    if (limLarge.size() != 1 || limSmall.size() != 1 || limFree.size() != 2) return false;
    auto readU32 = [](const uint8_t* p) -> uint32_t {
        uint32_t v = 0;
        memcpy(&v, p, sizeof v);
        return v;
    };
    if (readU32(limLarge[0] + 2) != kBinned2CacheLimit || RipTarget(limLarge[0] + 14, 1, 5) != allocImpl) return false;
    if (readU32(limSmall[0] + 2) != kBinned2CacheLimit || RipTarget(limSmall[0] + 14, 1, 5) != allocImpl) return false;
    if (readU32(limFree[0] + 4) != kBinned2CacheLimit || RipTarget(limFree[0] + 8, 1, 5) != freeImpl) return false;
    if (readU32(limFree[1] + 4) != kBinned2CacheLimit || RipTarget(limFree[1] + 8, 1, 5) != freeImpl) return false;

    out.limitSites[0] = limLarge[0];
    out.limitSites[1] = limSmall[0];
    out.limitSites[2] = limFree[0];
    out.limitSites[3] = limFree[1];
    out.bypassSites[0] = allocBypass;
    out.bypassSites[1] = freeBypass;
    out.directRet[0] = directRet0;
    out.directRet[1] = directRet1;
    out.verified = true;
    return true;
}

struct OsCacheInstallOps {
    Cache* (*allocCache)() = []() -> Cache* {
        return static_cast<Cache*>(VirtualAlloc(nullptr, sizeof(Cache), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    };
    void (*freeCache)(Cache* c) = [](Cache* c) {
        if (c) VirtualFree(c, 0, MEM_RELEASE);
    };
    uint8_t* (*allocNear)(size_t bytes) = &AllocNearGame;
    bool (*hotPatchFits)(const uint8_t* at) = &HotPatchFits;
    rollback::RollbackOps rb{};
    bool hot = false;
};

bool InstallOsPageCacheCore(uint8_t* a, uint8_t* f, void** as, void** fs, const void* cacheRet0, const void* cacheRet1,
                            const LumenArenaVerifyOut& arenaVerify, const OsCacheInstallOps& ops)
{
    // Check hot-patch prerequisites BEFORE allocating 0xC32000 cache+provenance memory or near relay.
    if (ops.hot && (!ops.hotPatchFits(a) || !ops.hotPatchFits(f))) {
        Log("[oscache] an OS thunk has no 5 bytes of padding before it: it cannot be switched in one step while other "
            "threads may allocate (loaded before WinMain): not installed");
        return false;
    }

    // Initialize page size / allocation granularity once before publishing any callable hook.
    InitArenaSystemInfo();

    Cache* const cache = ops.allocCache();
    if (!cache) {
        Log("[oscache] no memory for the cache's table: not installed");
        return false;
    }
    new (cache) Cache();
    ResetCache(*cache);

    uint8_t* const region = ops.allocNear(64);
    if (!region) {
        ops.freeCache(cache);
        Log("[oscache] no memory near the game's code: not installed");
        return false;
    }

    const auto freeFn = ops.rb.freeCode ? ops.rb.freeCode : &FreeOwnCode;
    uint8_t* const aJmpAt = ops.hot ? a - 5 : a;
    uint8_t* const fJmpAt = ops.hot ? f - 5 : f;
    const int64_t relA = region - (aJmpAt + 5);
    const int64_t relF = (region + 16) - (fJmpAt + 5);
    if (relA != static_cast<int32_t>(relA) || relF != static_cast<int32_t>(relF)) {
        (void)freeFn(region);
        ops.freeCache(cache);
        Log("[oscache] detour relay rel32 out of range: not installed");
        return false;
    }

    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    void* const ah = reinterpret_cast<void*>(&AllocHook);
    void* const fh = reinterpret_cast<void*>(&FreeHook);
    memcpy(region, jmpAbs, 6);
    memcpy(region + 6, &ah, 8);
    memcpy(region + 16, jmpAbs, 6);
    memcpy(region + 22, &fh, 8);

    // Seal relay to PAGE_EXECUTE_READ and flush icache BEFORE publishing AllocHook/FreeHook thunks; free both on failure.
    if (!rollback::SealExecMemoryOrFree(region, 64, "oscache", ops.rb)) {
        ops.freeCache(cache);
        Log("[oscache] could not mark detour relay executable: not installed");
        return false;
    }

    uint8_t codeA[5] = {0xE9};
    uint8_t codeF[5] = {0xE9};
    const int32_t r32A = static_cast<int32_t>(relA);
    const int32_t r32F = static_cast<int32_t>(relF);
    memcpy(codeA + 1, &r32A, 4);
    memcpy(codeF + 1, &r32F, 4);

    // Publish ALL immutable slots, cache table, and verified return PCs BEFORE writing any EXE bytes so a
    // concurrent caller entering AllocHook/FreeHook on the early hot-patch route never races initialization.
    g_allocSlot = as;
    g_freeSlot = fs;
    g_cache = cache;
    g_cacheRet[0].store(cacheRet0, std::memory_order_release);
    g_cacheRet[1].store(cacheRet1, std::memory_order_release);
    g_directAllocRet[0].store(arenaVerify.verified ? arenaVerify.directRet[0] : nullptr, std::memory_order_release);
    g_directAllocRet[1].store(arenaVerify.verified ? arenaVerify.directRet[1] : nullptr, std::memory_order_release);
    g_arenaMinBytes.store(kArenaDefaultMinBytes, std::memory_order_relaxed);
    g_arenaReserveBytes.store(kArenaDefaultReserveBytes, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    const auto clearUnpublishedAndFreeCache = [&]() {
        g_directAllocRet[0].store(nullptr, std::memory_order_release);
        g_directAllocRet[1].store(nullptr, std::memory_order_release);
        g_cacheRet[0].store(nullptr, std::memory_order_release);
        g_cacheRet[1].store(nullptr, std::memory_order_release);
        g_cache = nullptr;
        g_allocSlot = nullptr;
        g_freeSlot = nullptr;
        ops.freeCache(cache);
    };

    if (!ops.hot) {
        const rollback::PatchSite sites[2] = {
            rollback::PatchSite::MakeCode(a, codeA, sizeof codeA),
            rollback::PatchSite::MakeCode(f, codeF, sizeof codeF),
        };
        const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
            std::span<const rollback::PatchSite>(sites, 2), region, {}, /*liveExposed=*/false, "oscache", ops.rb);
        if (!ro.applied) {
            if (ro.canClearOriginals) clearUnpublishedAndFreeCache();
            Log("[oscache] could not patch the OS thunks: not installed");
            return false;
        }
    } else {
        // Stage 1 (unpublished): populate both 5-byte padding caves while thunk entries remain stock.
        const rollback::PatchSite padSites[2] = {
            rollback::PatchSite::MakeCode(a - 5, codeA, sizeof codeA),
            rollback::PatchSite::MakeCode(f - 5, codeF, sizeof codeF),
        };
        const rollback::RollbackOutcome roPad = rollback::ApplyPatchTransaction(
            std::span<const rollback::PatchSite>(padSites, 2), region, {}, /*liveExposed=*/false, "oscache", ops.rb);
        if (!roPad.applied) {
            if (roPad.canClearOriginals) clearUnpublishedAndFreeCache();
            Log("[oscache] could not patch the OS thunks: not installed");
            return false;
        }
        // Stage 2 (live): atomically flip both 2-byte short-back entries; on failure, never revert the caves to 0xCC
        // and never free the live-exposed relay or cache table.
        const rollback::PatchSite liveSites[2] = {
            rollback::PatchSite::MakeCodeAtomic(a, kShortBack, sizeof kShortBack),
            rollback::PatchSite::MakeCodeAtomic(f, kShortBack, sizeof kShortBack),
        };
        const rollback::RollbackOutcome roLive = rollback::ApplyPatchTransaction(
            std::span<const rollback::PatchSite>(liveSites, 2), region, {}, /*liveExposed=*/true, "oscache", ops.rb);
        if (!roLive.applied) {
            if (roLive.canClearOriginals) clearUnpublishedAndFreeCache();
            Log("[oscache] could not patch the OS thunks: not installed");
            return false;
        }
    }

    g_allocFn = a;
    g_freeFn = f;
    g_arenaVerify = arenaVerify;
    g_arenaEnabled.store(arenaVerify.verified, std::memory_order_release);
    g_installed.store(true, std::memory_order_release);
    return true;
}

}  // namespace

// self-test: the thunk patch on a fake thunk as the current stage writes it (review 2, R1: the hot-patch path)
bool OsPageCacheTestPatchThunk(uint8_t* thunk, const uint8_t* stub) { return PatchJmp(thunk, stub); }

bool InstallOsPageCache(bool beforeGameCode, const wchar_t* traceDir, int trace)
{
    if (g_installed.load(std::memory_order_acquire)) return true;
    if (!beforeGameCode) {
        Log("[oscache] only installed while the game starts (loaded late here), not installed");
        return false;
    }
    uint8_t* const a = FindOne(kAllocThunk, "BinnedAllocFromOS");
    uint8_t* const f = FindOne(kFreeThunk, "BinnedFreeToOS");
    uint8_t* const ai = FindOne(kAllocateImpl, "FCachedOSPageAllocator::AllocateImpl's OS calls");
    if (!a || !f || !ai) return false;
    if (RipTarget(ai + kCall1, 1, 5) != a || RipTarget(ai + kCall2, 1, 5) != a) {
        Log("[oscache] AllocateImpl's calls do not go to BinnedAllocFromOS: not installed");
        return false;
    }
    void** const as = reinterpret_cast<void**>(RipTarget(a + 17, 3, 7));
    void** const fs = reinterpret_cast<void**>(RipTarget(f + 8, 3, 7));
    void** const impA = FindImportSlot(Game().base, "KERNEL32.dll", "VirtualAlloc");
    void** const impF = FindImportSlot(Game().base, "KERNEL32.dll", "VirtualFree");
    if (as != impA || fs != impF || !as || !fs) {
        Log("[oscache] the OS thunks do not jump through the exe's VirtualAlloc / VirtualFree imports: not installed");
        return false;
    }
    (void)traceDir;
    (void)trace;

    // Verify Lumen arena invariants (and initialize system page sizes via InitOnceExecuteOnce) BEFORE patching.
    LumenArenaVerifyOut arenaVerify{};
    (void)VerifyLumenArenaInvariants(a, f, ai, arenaVerify);

    OsCacheInstallOps ops{};
    ops.hot = CurrentLoadStage() != LoadStage::InDllMain;
    if (!InstallOsPageCacheCore(a, f, as, fs, ai + kCall1 + 5, ai + kCall2 + 5, arenaVerify, ops)) return false;

    Log("[oscache] installed (%u shards, async salvage): BinnedAllocFromOS exe+0x%llX, BinnedFreeToOS exe+0x%llX, AllocateImpl's "
        "cache-miss calls exe+0x%llX / exe+0x%llX",
        kShards, static_cast<unsigned long long>(a - Game().base), static_cast<unsigned long long>(f - Game().base),
        static_cast<unsigned long long>(ai + kCall1 - Game().base), static_cast<unsigned long long>(ai + kCall2 - Game().base));
    if (g_arenaVerify.verified) {
        const auto rva = [](const uint8_t* p) -> unsigned long long {
            return static_cast<unsigned long long>(p - Game().base);
        };
        Log("[lumen_arena] verified (limits exe+0x%llX/0x%llX/0x%llX/0x%llX, >16 MiB bypass exe+0x%llX/0x%llX, "
            "direct alloc ret exe+0x%llX/0x%llX; min %zu MiB, reserve %.4f GiB, page %zu B)",
            rva(g_arenaVerify.limitSites[0]), rva(g_arenaVerify.limitSites[1]), rva(g_arenaVerify.limitSites[2]),
            rva(g_arenaVerify.limitSites[3]), rva(g_arenaVerify.bypassSites[0]), rva(g_arenaVerify.bypassSites[1]),
            rva(g_arenaVerify.directRet[0]), rva(g_arenaVerify.directRet[1]), kArenaDefaultMinBytes >> 20,
            static_cast<double>(kArenaDefaultReserveBytes) / (1024.0 * 1024.0 * 1024.0), g_pageSize);
    } else {
        Log("[lumen_arena] Binned2 >16 MiB bypass verification failed: zero-copy arena disabled (falling back to parallel copy)");
    }
    return true;
}

// Live (main's 1-second tick): the key, the hidden cap / trim keys, MemoryRelief's RAM/commit relief; trims old blocks.
void SetOsPageCache(int mode, int capMB, int trimSeconds, bool relief)
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    const uint64_t cap = static_cast<uint64_t>((std::clamp)(capMB, 4, 1024)) << 20;
    g_cap.store(cap, std::memory_order_relaxed);
    g_trimMs.store(static_cast<uint64_t>((std::clamp)(trimSeconds, 1, 600)) * 1000, std::memory_order_relaxed);
    const bool on = mode != 0 && !relief;
    if (relief != g_relief.exchange(relief) && mode)
        Log("[oscache] %s", relief ? "Windows is short of RAM or commit: the kept blocks go back, released blocks go to Windows"
                                   : "memory recovered: released blocks are kept again");
    static int lastCap = -1, lastTrim = -1;
    if (mode != g_mode || (mode && (capMB != lastCap || trimSeconds != lastTrim)))
        Log("[oscache] %s (cap %llu MB, unused blocks released after %llu s)", mode ? "on: released OS blocks are kept for reuse" : "off: as the game",
            static_cast<unsigned long long>(cap >> 20), static_cast<unsigned long long>(g_trimMs.load() / 1000));
    lastCap = capMB;
    lastTrim = trimSeconds;
    if (!on) {
        // Invalidate all in-flight rounding reservations (even -> odd) before turning cache off / draining.
        SetRoundingGen(false);
        g_on.store(false, std::memory_order_seq_cst);
    } else {
        g_on.store(true, std::memory_order_seq_cst);
        SetRoundingGen(true);
    }
    g_mode = mode;
    {  // OsPageCacheAsyncRelease follows the cache: off (and drained) while the cache is off or relieved
        const bool was = g_asyncOn.load();
        ApplyAsync(on);
        if (was != g_asyncOn.load())
            Log("[oscache] OsPageCacheAsyncRelease %s", g_asyncOn.load() ? "on: released blocks go to Windows from a background thread"
                                                                         : "off: released blocks go to Windows at once, as the game");
    }
    if (!on) g_flushed.fetch_add(Release(0), std::memory_order_relaxed);
    else {
        g_trimmed.fetch_add(Release(g_trimMs.load()), std::memory_order_relaxed);
        if (g_cache) {
            const uint64_t largeCap = cap - OsPageCacheSmallReserveBytes(cap);
            if (g_heldLarge.load(std::memory_order_relaxed) > largeCap)
                g_trimmed.fetch_add(
                    EvictRangeToCap(kSmallShards, kShards, g_heldLarge, largeCap, /*toAsync=*/false, /*countAsTrim=*/true),
                    std::memory_order_relaxed);
            if (g_held.load(std::memory_order_relaxed) > cap)
                g_trimmed.fetch_add(EvictGlobalToCap(cap, /*toAsync=*/false, /*countAsTrim=*/true), std::memory_order_relaxed);
        }
    }
}

void LogOsPageCacheStats()
{
    if (!g_installed.load(std::memory_order_acquire) || !g_cache) return;
    static uint64_t last = 0;
    const uint64_t sum = g_hits.load() + g_puts.load() + g_misses.load() + g_passed.load();
    if (sum == last) return;
    last = sum;
    Log("[oscache] hits %llu (%.0f MB), misses %llu (%.0f MB), kept %llu, passed %llu; released: over cap %llu, one size over "
        "half %llu, no slot %llu, unused %llu, flushed %llu, failed allocations %llu; holding %u blocks %.1f MB (peak %.1f MB)",
        static_cast<unsigned long long>(g_hits.load()), g_hitBytes.load() / 1048576.0, static_cast<unsigned long long>(g_misses.load()),
        g_missBytes.load() / 1048576.0, static_cast<unsigned long long>(g_puts.load()), static_cast<unsigned long long>(g_passed.load()),
        static_cast<unsigned long long>(g_evictCap.load()), static_cast<unsigned long long>(g_evictSize.load()),
        static_cast<unsigned long long>(g_evictRoom.load()), static_cast<unsigned long long>(g_trimmed.load()),
        static_cast<unsigned long long>(g_flushed.load()), static_cast<unsigned long long>(g_allocFails.load()),
        g_count.load(std::memory_order_relaxed), g_held.load(std::memory_order_relaxed) / 1048576.0,
        g_peak.load(std::memory_order_relaxed) / 1048576.0);
    Log("[oscache] bucket/prov: rounded allocs %llu, bucket hits %llu (%.0f MB), prov live %u (peak %u, full %llu), "
        "liveSlack %.1f MB (peak %.1f MB, cap %.0f MB, capHits %llu); held <=64K %.1f MB (floor %.1f MB), >64K %.1f MB",
        static_cast<unsigned long long>(g_bucketRoundedAllocs.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_bucketHits.load(std::memory_order_relaxed)),
        g_bucketHitBytes.load(std::memory_order_relaxed) / 1048576.0,
        g_provLive.load(std::memory_order_relaxed), g_provPeak.load(std::memory_order_relaxed),
        static_cast<unsigned long long>(g_provFull.load(std::memory_order_relaxed)),
        g_liveSlackBytes.load(std::memory_order_relaxed) / 1048576.0,
        g_peakSlackBytes.load(std::memory_order_relaxed) / 1048576.0,
        g_slackCapBytes.load(std::memory_order_relaxed) / 1048576.0,
        static_cast<unsigned long long>(g_slackCapHits.load(std::memory_order_relaxed)),
        g_heldSmall.load(std::memory_order_relaxed) / 1048576.0,
        OsPageCacheSmallReserveBytes(g_cap.load(std::memory_order_relaxed)) / 1048576.0,
        g_heldLarge.load(std::memory_order_relaxed) / 1048576.0);
    if (g_asyncEverOn)
        Log("[oscache] async release: queued %llu (%.0f MB), released by the thread %llu (in VirtualFree %.1f ms, longest call "
            "%.2f ms), salvaged %llu (%.0f MB), drained %llu (%llu drains), at once: queue full %llu, bytes full %llu, lock busy %llu, "
            "memory low %llu, key off %llu, paused %llu, drain lock busy %llu; queue now %u, largest %llu blocks %.1f MB, longest wait %.2f ms",
            static_cast<unsigned long long>(g_aQueued.load()), g_aQueuedBytes.load() / 1048576.0,
            static_cast<unsigned long long>(g_aReleased.load()), g_aThreadUs.load() / 1000.0, g_aThreadMaxUs.load() / 1000.0,
            static_cast<unsigned long long>(g_aSalvaged.load()), g_aSalvagedBytes.load() / 1048576.0,
            static_cast<unsigned long long>(g_aDrained.load()), static_cast<unsigned long long>(g_aDrains.load()),
            static_cast<unsigned long long>(g_aFullBlocks.load()), static_cast<unsigned long long>(g_aFullBytes.load()),
            static_cast<unsigned long long>(g_aBusy.load()), static_cast<unsigned long long>(g_aLow.load()),
            static_cast<unsigned long long>(g_aOffWait.load()), static_cast<unsigned long long>(g_aPaused.load()),
            static_cast<unsigned long long>(g_aDrainBusy.load()), g_qLen.load(), static_cast<unsigned long long>(g_aMaxBlocks.load()),
            g_aMaxBytes.load() / 1048576.0, g_aMaxWaitUs.load() / 1000.0);
    {
        static uint64_t lastArena = 0;
        const uint64_t creates = g_arenaCreates.load(std::memory_order_relaxed);
        const uint64_t grows = g_arenaInPlaceGrows.load(std::memory_order_relaxed);
        const uint64_t frees = g_arenaNormalFrees.load(std::memory_order_relaxed);
        const uint64_t fallbacks = g_arenaFallbacks.load(std::memory_order_relaxed);
        const uint64_t total = creates + grows + frees + fallbacks;
        if (total != lastArena) {
            lastArena = total;
            Log("[lumen_arena] creates %llu, in-place grows %llu (%.1f MB copies avoided), normal frees %llu, fallbacks %llu, active %u",
                static_cast<unsigned long long>(creates), static_cast<unsigned long long>(grows),
                g_arenaBytesAvoided.load(std::memory_order_relaxed) / 1048576.0,
                static_cast<unsigned long long>(frees), static_cast<unsigned long long>(fallbacks),
                g_arenaCount.load(std::memory_order_relaxed));
        }
    }
}

// [Fixes] OsPageCacheAsyncRelease, live (main's 1-second tick, before SetOsPageCache, which applies it).
void SetOsPageCacheAsyncRelease(int mode)
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    g_asyncKey.store(mode != 0);
}

// MemoryRelief's monitor, every one-second sample: true while RAM or commit room is under twice its relief thresholds.
void OsPageCacheMemoryLow(bool low) { g_asyncLow.store(low); }

// A crash is being written: the release thread stops (after the one block it may be releasing at that moment) and
// releases are made at once again; the queued ranges stay reserved and untouched, so a dump that reads them sees what
// it saw a moment before. Safe from any thread, no lock, no wait.
void OsPageCacheAsyncPause()
{
    g_asyncPaused.store(true);
    g_asyncOn.store(false);
}

bool OsPageCacheInfo(OsPageCacheInfoOut* out)
{
    if (!g_allocFn) return false;
    out->allocFn = g_allocFn;
    out->freeFn = g_freeFn;
    out->cacheRet[0] = static_cast<const uint8_t*>(g_cacheRet[0].load(std::memory_order_acquire));
    out->cacheRet[1] = static_cast<const uint8_t*>(g_cacheRet[1].load(std::memory_order_acquire));
    return true;
}

// ---- Lumen zero-copy virtual-reserve arena API (used by stream_churn.cpp & self-tests) ----
bool LumenArenaAvailable()
{
    return g_installed.load(std::memory_order_acquire) && g_arenaEnabled.load(std::memory_order_acquire);
}
size_t LumenArenaPageSize()
{
    InitArenaSystemInfo();
    return g_pageSize;
}
size_t LumenArenaMinBytes() { return g_arenaMinBytes.load(std::memory_order_relaxed); }
size_t LumenArenaReserveBytes() { return g_arenaReserveBytes.load(std::memory_order_relaxed); }

void LumenArenaArmCreate(size_t expectedOsBytes, size_t reserveBytes)
{
    g_arenaTls = ArenaTls{};
    g_arenaTls.mode = ArenaTlsMode::Create;
    g_arenaTls.expectedOsBytes = expectedOsBytes;
    g_arenaTls.reserveBytes = reserveBytes;
}

void* LumenArenaDisarmCreate()
{
    void* const created = g_arenaTls.createdBase;
    g_arenaTls = ArenaTls{};
    return created;
}

bool LumenArenaLookup(void* base, size_t* outCommitted, size_t* outReserved)
{
    if (!base || g_arenaCount.load(std::memory_order_acquire) == 0) return false;
    bool found = false;
    AcquireSRWLockShared(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
        const ArenaSlot& s = g_arenas[i];
        if (s.base == base && s.growingTid == 0) {
            if (outCommitted) *outCommitted = s.committedBytes;
            if (outReserved) *outReserved = s.reservedBytes;
            found = true;
            break;
        }
    }
    ReleaseSRWLockShared(&g_arenaLock);
    return found;
}

bool LumenArenaCommitTail(void* base, size_t oldCommitted, size_t newOsBytes)
{
    if (!base || newOsBytes < oldCommitted) return false;
    if (newOsBytes == oldCommitted) return true;
    const size_t delta = newOsBytes - oldCommitted;
    void* const tail = static_cast<uint8_t*>(base) + oldCommitted;
    if (g_osCommit(tail, delta) != nullptr) return true;
    if (g_count.load(std::memory_order_relaxed) || g_qLen.load(std::memory_order_relaxed) ||
        g_inFlight.load(std::memory_order_relaxed)) {
        g_allocFails.fetch_add(1, std::memory_order_relaxed);
        DrainQueue(true);
        g_flushed.fetch_add(Release(0), std::memory_order_relaxed);
        if (g_osCommit(tail, delta) != nullptr) return true;
    }
    return false;
}

bool LumenArenaBeginKeepFree(void* base)
{
    if (!base) return false;
    const DWORD curTid = GetCurrentThreadId();
    bool ok = false;
    AcquireSRWLockExclusive(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
        ArenaSlot& s = g_arenas[i];
        if (s.base == base && s.growingTid == 0) {
            s.growingTid = curTid;
            s.freeAcked = false;
            ok = true;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_arenaLock);
    return ok;
}

bool LumenArenaCheckFreeAcked(void* base)
{
    if (!base) return false;
    const DWORD curTid = GetCurrentThreadId();
    bool acked = false;
    AcquireSRWLockShared(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
        const ArenaSlot& s = g_arenas[i];
        if (s.base == base && s.growingTid == curTid) {
            acked = s.freeAcked;
            break;
        }
    }
    ReleaseSRWLockShared(&g_arenaLock);
    return acked;
}

void LumenArenaAbortKeepFree(void* base)
{
    if (!base) return;
    const DWORD curTid = GetCurrentThreadId();
    AcquireSRWLockExclusive(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
        ArenaSlot& s = g_arenas[i];
        // Never clear keep-free state after FreeHook has already acknowledged a completed logical free!
        if (s.base == base && s.growingTid == curTid && !s.freeAcked) {
            s.growingTid = 0;
            s.freeAcked = false;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_arenaLock);
}

// Finalize a post-free growth where reallocFn returned oldData directly without consuming Reissue TLS.
// Keeps the live arena mapping intact, updates committedBytes, and clears keep-free state (never frees live ptr).
bool LumenArenaCompleteSameAddr(void* base, size_t committedBytes)
{
    if (!base) return false;
    const DWORD curTid = GetCurrentThreadId();
    bool found = false;
    AcquireSRWLockExclusive(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
        ArenaSlot& s = g_arenas[i];
        if (s.base == base && (s.growingTid == curTid || s.growingTid == 0)) {
            if (committedBytes > s.committedBytes && committedBytes <= s.reservedBytes)
                s.committedBytes = committedBytes;
            s.growingTid = 0;
            s.freeAcked = false;
            found = true;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_arenaLock);
    return found;
}

void LumenArenaArmReissue(void* base, size_t expectedOsBytes)
{
    g_arenaTls = ArenaTls{};
    g_arenaTls.mode = ArenaTlsMode::Reissue;
    g_arenaTls.expectedBase = base;
    g_arenaTls.expectedOsBytes = expectedOsBytes;
}

bool LumenArenaDisarmReissue()
{
    const bool ok = g_arenaTls.mode == ArenaTlsMode::Reissue && g_arenaTls.consumed;
    g_arenaTls = ArenaTls{};
    return ok;
}

void LumenArenaRetireAndFree(void* base)
{
    if (!base) return;
    bool removed = false;
    AcquireSRWLockExclusive(&g_arenaLock);
    for (uint32_t i = 0; i < kArenaMaxSlots; ++i) {
        if (g_arenas[i].base == base) {
            g_arenas[i] = ArenaSlot{};
            g_arenaCount.fetch_sub(1, std::memory_order_release);
            removed = true;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_arenaLock);
    if (removed) {
        g_arenaNormalFrees.fetch_add(1, std::memory_order_relaxed);
        g_osFree(base);
    }
}

void LumenArenaNoteInPlaceGrow(uint64_t bytesAvoided)
{
    g_arenaInPlaceGrows.fetch_add(1, std::memory_order_relaxed);
    g_arenaBytesAvoided.fetch_add(bytesAvoided, std::memory_order_relaxed);
}

void LumenArenaNoteFallback() { g_arenaFallbacks.fetch_add(1, std::memory_order_relaxed); }

void LumenArenaStats(LumenArenaStatsOut* out)
{
    if (!out) return;
    out->creates = g_arenaCreates.load(std::memory_order_relaxed);
    out->inPlaceGrows = g_arenaInPlaceGrows.load(std::memory_order_relaxed);
    out->bytesAvoided = g_arenaBytesAvoided.load(std::memory_order_relaxed);
    out->normalFrees = g_arenaNormalFrees.load(std::memory_order_relaxed);
    out->fallbacks = g_arenaFallbacks.load(std::memory_order_relaxed);
    out->activeSlots = g_arenaCount.load(std::memory_order_relaxed);
    out->verified = g_arenaVerify.verified;
}

bool LumenArenaVerifyInfo(LumenArenaVerifyOut* out)
{
    if (!out || !g_arenaVerify.verified) return false;
    *out = g_arenaVerify;
    return true;
}

void OsPageCacheTestSetArena(void* (*osReserve)(SIZE_T), void* (*osCommit)(void*, SIZE_T), const void* directRet0,
                             const void* directRet1, int enableOverride, size_t minBytes, size_t reserveBytes)
{
    ResetArenaTable();
    g_osReserve = osReserve ? osReserve : &RealReserve;
    g_osCommit = osCommit ? osCommit : &RealCommit;
    if (directRet0 || directRet1) {
        g_directAllocRet[0].store(directRet0, std::memory_order_release);
        g_directAllocRet[1].store(directRet1, std::memory_order_release);
    } else {
        g_directAllocRet[0].store(g_arenaVerify.directRet[0], std::memory_order_release);
        g_directAllocRet[1].store(g_arenaVerify.directRet[1], std::memory_order_release);
    }
    g_arenaMinBytes.store(minBytes ? minBytes : kArenaDefaultMinBytes, std::memory_order_relaxed);
    g_arenaReserveBytes.store(reserveBytes ? reserveBytes : kArenaDefaultReserveBytes, std::memory_order_relaxed);
    if (enableOverride >= 0) g_arenaEnabled.store(enableOverride != 0, std::memory_order_release);
    else g_arenaEnabled.store(g_arenaVerify.verified, std::memory_order_release);
}

size_t OsPageCacheBucketSize(size_t requested)
{
    if (requested <= kMinBucketSize || requested >= kMaxBucketSize) return requested;
    unsigned long bit = 0;
    _BitScanReverse64(&bit, static_cast<unsigned __int64>(requested));
    const size_t pow2Floor = size_t{1} << bit;
    const size_t step = (std::max)(size_t{4096}, pow2Floor >> 2);
    const size_t rounded = (requested + step - 1) & ~(step - 1);
    return rounded > kMaxBucketSize ? kMaxBucketSize : rounded;
}

uint64_t OsPageCacheSmallReserveBytes(uint64_t capBytes)
{
    return (std::min)(kSmallReserveMaxBytes, capBytes / 4);
}

void OsPageCacheTestBucketStats(OsPageCacheBucketStatsOut* out)
{
    if (!out) return;
    out->bucketRoundedAllocs = g_bucketRoundedAllocs.load(std::memory_order_relaxed);
    out->bucketHits = g_bucketHits.load(std::memory_order_relaxed);
    out->bucketHitBytes = g_bucketHitBytes.load(std::memory_order_relaxed);
    out->provFull = g_provFull.load(std::memory_order_relaxed);
    out->heldSmall = g_heldSmall.load(std::memory_order_relaxed);
    out->heldLarge = g_heldLarge.load(std::memory_order_relaxed);
    out->provLive = g_provLive.load(std::memory_order_relaxed);
    out->provPeak = g_provPeak.load(std::memory_order_relaxed);
}

uint32_t OsPageCacheTestProvLookup(void* ptr) { return ProvLookupReadOnly(ptr); }

void OsPageCacheTestSetProvCap(uint32_t maxPerShard)
{
    if (maxPerShard == 0) g_provMaxPerShard.store(kProvDefaultMaxPerShard, std::memory_order_relaxed);
    else g_provMaxPerShard.store((std::min)(maxPerShard, kProvSlots - 1u), std::memory_order_relaxed);
}

void* OsPageCacheTestAllocRet(size_t size, const void* retAddr)
{
    if (g_arenaTls.mode != ArenaTlsMode::None) {
        if (void* p = TryArenaAlloc(size, retAddr)) return p;
    }
    const void* const cr0 = g_cacheRet[0].load(std::memory_order_acquire);
    const void* const cr1 = g_cacheRet[1].load(std::memory_order_acquire);
    const void* const dr0 = g_directAllocRet[0].load(std::memory_order_acquire);
    const void* const dr1 = g_directAllocRet[1].load(std::memory_order_acquire);
    const bool unlockedPath = retAddr && retAddr == cr0;
    const bool cachePath = unlockedPath || (retAddr && retAddr == cr1);
    const bool directAlloc = retAddr && ((dr0 && retAddr == dr0) || (dr1 && retAddr == dr1));
    return AllocCore(size, cachePath, /*allowBucket=*/cachePath || directAlloc, unlockedPath);
}

// ---- self-test hooks: the cache core with fake OS functions (no game) ----
void OsPageCacheTestInit(void* (*osAlloc)(SIZE_T), BOOL (*osFree)(void*), uint64_t (*nowMs)())
{
    static Cache* testCache = nullptr;
    if (!testCache) testCache = static_cast<Cache*>(VirtualAlloc(nullptr, sizeof(Cache), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    new (testCache) Cache();
    ResetCache(*testCache);
    g_cache = testCache;
    g_osAlloc = osAlloc;
    g_osFree = osFree;
    g_osReserve = &RealReserve;
    g_osCommit = &RealCommit;
    g_nowMs = nowMs;
    g_installed.store(true, std::memory_order_release);
    ResetArenaTable();
    g_directAllocRet[0].store(g_arenaVerify.directRet[0], std::memory_order_release);
    g_directAllocRet[1].store(g_arenaVerify.directRet[1], std::memory_order_release);
    g_arenaMinBytes.store(kArenaDefaultMinBytes, std::memory_order_relaxed);
    g_arenaReserveBytes.store(kArenaDefaultReserveBytes, std::memory_order_relaxed);
    g_arenaEnabled.store(g_arenaVerify.verified, std::memory_order_release);
    g_on.store(false, std::memory_order_seq_cst);
    g_relief = false;
    g_reliefGen.store(1, std::memory_order_release);
    g_mode = 0;
    g_provMaxPerShard.store(kProvDefaultMaxPerShard, std::memory_order_relaxed);
    g_slackCapBytes.store(kMaxLiveRoundingSlack, std::memory_order_relaxed);
    for (auto* s : {&g_hits, &g_hitBytes, &g_misses, &g_missBytes, &g_puts, &g_passed, &g_evictCap, &g_evictSize, &g_evictRoom,
                    &g_trimmed, &g_flushed, &g_allocFails, &g_bucketRoundedAllocs, &g_bucketHits, &g_bucketHitBytes, &g_provFull,
                    &g_slackCapHits})
        s->store(0);
    // OsPageCacheAsyncRelease: off, an empty queue (a release thread of an earlier init stays, idle)
    g_asyncKey = false;
    g_asyncOn = false;
    g_asyncPaused = false;
    g_asyncHold = false;
    g_asyncLow = false;
    AcquireSRWLockExclusive(&g_q.lock);
    g_q.head = g_q.count = 0;
    g_q.bytes = 0;
    g_qLen = 0;
    ReleaseSRWLockExclusive(&g_q.lock);
    for (auto* s : {&g_aQueued, &g_aQueuedBytes, &g_aReleased, &g_aDrained, &g_aFullBlocks, &g_aFullBytes, &g_aBusy, &g_aPaused,
                    &g_aMaxBlocks, &g_aMaxBytes, &g_aMaxWaitUs, &g_aDrains, &g_aDrainBusy, &g_aOffWait, &g_aLow, &g_aThreadUs,
                    &g_aThreadMaxUs, &g_aSalvaged, &g_aSalvagedBytes})
        s->store(0);
}
BOOL OsPageCacheTestRelease(void* ptr, size_t bytes) { return OsRelease(ptr, bytes); }
void OsPageCacheTestHold(bool hold)
{
    g_asyncHold = hold;
    if (!hold && g_asyncWake) SetEvent(g_asyncWake);
}
void OsPageCacheTestResume() { g_asyncPaused = false; }
bool OsPageCacheTestWaitIdle(uint32_t ms)
{
    for (uint32_t t = 0; t < ms; ++t) {
        if (!g_qLen.load() && !g_inFlight.load()) return true;
        Sleep(1);
    }
    return !g_qLen.load() && !g_inFlight.load();
}
void OsPageCacheTestLockQueue(bool lock)
{
    if (lock) AcquireSRWLockExclusive(&g_q.lock);
    else ReleaseSRWLockExclusive(&g_q.lock);
}
bool OsPageCacheTestAsyncOn() { return g_asyncOn.load(); }
uint64_t OsPageCacheTestSalvaged() { return g_aSalvaged.load(); }
void OsPageCacheTestAsyncStats(OsPageCacheAsyncStatsOut* out)
{
    out->queued = g_aQueued.load();
    out->released = g_aReleased.load();
    out->drained = g_aDrained.load();
    out->fullBlocks = g_aFullBlocks.load();
    out->fullBytes = g_aFullBytes.load();
    out->busy = g_aBusy.load();
    out->paused = g_aPaused.load();
    out->drainBusy = g_aDrainBusy.load();
    out->maxBlocks = g_aMaxBlocks.load();
    out->maxBytes = g_aMaxBytes.load();
    out->offWait = g_aOffWait.load();
    out->low = g_aLow.load();
    out->threadUs = g_aThreadUs.load();
    out->queuedNow = g_qLen.load();
}
void* OsPageCacheTestAlloc(size_t size, bool cachePath) { return AllocCore(size, cachePath, /*allowBucket=*/cachePath); }
BOOL OsPageCacheTestFree(void* ptr, size_t size) { return FreeCore(ptr, size); }
void OsPageCacheTestStats(OsPageCacheStatsOut* out)
{
    out->hits = g_hits.load();
    out->misses = g_misses.load();
    out->kept = g_puts.load();
    out->passed = g_passed.load();
    out->evictCap = g_evictCap.load();
    out->evictSize = g_evictSize.load();
    out->trimmed = g_trimmed.load();
    out->flushed = g_flushed.load();
    out->allocFails = g_allocFails.load();
    out->blocks = g_cache ? g_count.load(std::memory_order_relaxed) : 0;
    out->held = g_cache ? g_held.load(std::memory_order_relaxed) : 0;
}

// Hardening test helpers, forward-declared by tests/selftest_oscache_bucketing.h.
void OsPageCacheTestSlackStats(uint64_t* liveSlack, uint64_t* peakSlack, uint64_t* capBytes, uint64_t* capHits)
{
    if (liveSlack) *liveSlack = g_liveSlackBytes.load(std::memory_order_relaxed);
    if (peakSlack) *peakSlack = g_peakSlackBytes.load(std::memory_order_relaxed);
    if (capBytes) *capBytes = g_slackCapBytes.load(std::memory_order_relaxed);
    if (capHits) *capHits = g_slackCapHits.load(std::memory_order_relaxed);
}

void OsPageCacheTestSetSlackCap(uint64_t capBytes)
{
    g_slackCapBytes.store(capBytes, std::memory_order_relaxed);
}

void OsPageCacheTestLockShard(uint64_t size, bool lock)
{
    if (!g_cache) return;
    Shard& sh = g_cache->shards[ShardOf(size)];
    if (lock) AcquireSRWLockExclusive(&sh.lock);
    else ReleaseSRWLockExclusive(&sh.lock);
}

bool OsPageCacheTestIsOn() { return g_on.load(std::memory_order_acquire); }

// Deterministic self-test for early publication before first EXE write, VirtualProtect check + early free of
// 0xC32000 cache and unpublished relay), and memcmp-verified rollback & hot-patch survival.
bool OsPageCacheTestInstallHardening()
{
    // Save live globals so running after production install leaves state completely untouched.
    void** const savedAllocSlot = g_allocSlot;
    void** const savedFreeSlot = g_freeSlot;
    uint8_t* const savedAllocFn = g_allocFn;
    uint8_t* const savedFreeFn = g_freeFn;
    Cache* const savedCache = g_cache;
    const bool savedInstalled = g_installed.load(std::memory_order_acquire);
    const void* const savedCr0 = g_cacheRet[0].load(std::memory_order_acquire);
    const void* const savedCr1 = g_cacheRet[1].load(std::memory_order_acquire);
    const void* const savedDr0 = g_directAllocRet[0].load(std::memory_order_acquire);
    const void* const savedDr1 = g_directAllocRet[1].load(std::memory_order_acquire);
    const LumenArenaVerifyOut savedVerify = g_arenaVerify;
    const bool savedArenaEn = g_arenaEnabled.load(std::memory_order_acquire);
    const size_t savedMinB = g_arenaMinBytes.load(std::memory_order_relaxed);
    const size_t savedResB = g_arenaReserveBytes.load(std::memory_order_relaxed);
    const uint64_t savedHeld = g_held.load(std::memory_order_relaxed);
    const uint64_t savedHeldSmall = g_heldSmall.load(std::memory_order_relaxed);
    const uint64_t savedHeldLarge = g_heldLarge.load(std::memory_order_relaxed);
    const uint64_t savedPeak = g_peak.load(std::memory_order_relaxed);
    const uint32_t savedCount = g_count.load(std::memory_order_relaxed);
    const uint32_t savedProvLive = g_provLive.load(std::memory_order_relaxed);
    const uint32_t savedProvPeak = g_provPeak.load(std::memory_order_relaxed);
    const uint64_t savedLiveSlack = g_liveSlackBytes.load(std::memory_order_relaxed);
    const uint64_t savedPeakSlack = g_peakSlackBytes.load(std::memory_order_relaxed);

    auto* const scratchCache =
        static_cast<Cache*>(VirtualAlloc(nullptr, sizeof(Cache), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    auto* const page = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!scratchCache || !page) {
        if (scratchCache) VirtualFree(scratchCache, 0, MEM_RELEASE);
        if (page) VirtualFree(page, 0, MEM_RELEASE);
        return false;
    }

    static constexpr uint8_t kOrigA[5] = {0x48, 0x8B, 0xD1, 0x41, 0xB9};
    static constexpr uint8_t kOrigF[5] = {0x33, 0xD2, 0x41, 0xB8, 0x00};

    struct MockInstall {
        Cache* cacheBuf = nullptr;
        uint8_t* relaySlot = nullptr;
        uint8_t* thunkA = nullptr;
        uint8_t* thunkF = nullptr;
        const void* expectCr0 = nullptr;
        const void* expectCr1 = nullptr;
        const void* expectDr0 = nullptr;
        const void* expectDr1 = nullptr;
        bool failNear = false;
        bool failProtect = false;
        bool failFlush = false;
        bool failPatchF = false;
        bool failPatchFCave = false;
        bool failRestoreA = false;
        int cacheAllocs = 0;
        int cacheFrees = 0;
        int nearAllocs = 0;
        int nearFrees = 0;
        int writeCalls = 0;
        int aWrites = 0;
        bool publishedBeforeFirstWrite = false;
        bool sawFirstWrite = false;
    };
    static MockInstall* s_mi = nullptr;

    auto makeOps = [](bool hot) -> OsCacheInstallOps {
        OsCacheInstallOps ops{};
        ops.hot = hot;
        ops.allocCache = []() -> Cache* {
            ++s_mi->cacheAllocs;
            return s_mi->cacheBuf;
        };
        ops.freeCache = [](Cache* c) {
            if (c == s_mi->cacheBuf) ++s_mi->cacheFrees;
        };
        ops.allocNear = [](size_t n) -> uint8_t* {
            ++s_mi->nearAllocs;
            return (!s_mi->failNear && n <= 256) ? s_mi->relaySlot : nullptr;
        };
        ops.hotPatchFits = [](const uint8_t* at) -> bool {
            for (int i = 1; i <= 5; ++i)
                if (at[-i] != 0xCC) return false;
            return true;
        };
        ops.rb.freeCode = [](void* p) -> BOOL {
            if (p == s_mi->relaySlot) ++s_mi->nearFrees;
            return TRUE;
        };
        ops.rb.protectMem = [](void*, size_t, DWORD, DWORD* old) -> BOOL {
            if (old) *old = PAGE_READWRITE;
            return s_mi->failProtect ? FALSE : TRUE;
        };
        ops.rb.flushCache = [](HANDLE, const void*, size_t) -> BOOL {
            return s_mi->failFlush ? FALSE : TRUE;
        };
        ops.rb.writeCode = [](void* at, std::span<const uint8_t> bytes) -> bool {
            if (!s_mi->sawFirstWrite) {
                s_mi->sawFirstWrite = true;
                s_mi->publishedBeforeFirstWrite =
                    g_cache == s_mi->cacheBuf &&
                    g_cacheRet[0].load(std::memory_order_acquire) == s_mi->expectCr0 &&
                    g_cacheRet[1].load(std::memory_order_acquire) == s_mi->expectCr1 &&
                    g_directAllocRet[0].load(std::memory_order_acquire) == s_mi->expectDr0 &&
                    g_directAllocRet[1].load(std::memory_order_acquire) == s_mi->expectDr1 &&
                    g_pageSize >= 4096;
            }
            ++s_mi->writeCalls;
            if (at == s_mi->thunkF && s_mi->failPatchF) return false;
            if (at == s_mi->thunkF - 5 && s_mi->failPatchFCave) return false;
            if (at == s_mi->thunkA) {
                ++s_mi->aWrites;
                if (s_mi->aWrites >= 2 && s_mi->failRestoreA) return false;
            }
            memcpy(at, bytes.data(), bytes.size());
            return true;
        };
        ops.rb.writeCodeAtomic = [](void* at, std::span<const uint8_t> bytes) -> bool {
            ++s_mi->writeCalls;
            if (at == s_mi->thunkF && s_mi->failPatchF) return false;
            if (at == s_mi->thunkA) {
                ++s_mi->aWrites;
                if (s_mi->aWrites >= 2 && s_mi->failRestoreA) return false;
            }
            memcpy(at, bytes.data(), bytes.size());
            return true;
        };
        return ops;
    };

    void* dummyA = nullptr;
    void* dummyF = nullptr;
    LumenArenaVerifyOut fakeVerify{};
    fakeVerify.verified = true;
    fakeVerify.directRet[0] = page + 0x300;
    fakeVerify.directRet[1] = page + 0x310;
    const void* const fakeCr0 = page + 0x320;
    const void* const fakeCr1 = page + 0x330;

    auto resetCase = [&](MockInstall& mi) {
        memset(page, 0xCC, 4096);
        mi = MockInstall{};
        mi.cacheBuf = scratchCache;
        mi.thunkA = page + 0x040;  // 16-byte aligned with >=5 preceding 0xCC bytes
        mi.thunkF = page + 0x080;
        mi.relaySlot = page + 0x200;
        mi.expectCr0 = fakeCr0;
        mi.expectCr1 = fakeCr1;
        mi.expectDr0 = fakeVerify.directRet[0];
        mi.expectDr1 = fakeVerify.directRet[1];
        memcpy(mi.thunkA, kOrigA, 5);
        memcpy(mi.thunkF, kOrigF, 5);
        g_installed.store(false, std::memory_order_release);
        g_cache = nullptr;
        g_allocFn = nullptr;
        g_freeFn = nullptr;
        g_allocSlot = nullptr;
        g_freeSlot = nullptr;
        g_cacheRet[0].store(nullptr, std::memory_order_release);
        g_cacheRet[1].store(nullptr, std::memory_order_release);
        g_directAllocRet[0].store(nullptr, std::memory_order_release);
        g_directAllocRet[1].store(nullptr, std::memory_order_release);
        g_arenaEnabled.store(false, std::memory_order_release);
        s_mi = &mi;
    };

    bool ok = true;

    // Case 1: failed AllocNearGame -> frees 0xC32000 cache cleanly, 0 EXE writes.
    {
        MockInstall mi{};
        resetCase(mi);
        mi.failNear = true;
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/false));
        ok &= !res && mi.cacheAllocs == 1 && mi.cacheFrees == 1 && mi.nearFrees == 0 && mi.writeCalls == 0 &&
              memcmp(mi.thunkA, kOrigA, 5) == 0 && memcmp(mi.thunkF, kOrigF, 5) == 0;
    }

    // Case 2: failed VirtualProtect(RX) -> frees BOTH relay and cache cleanly BEFORE any EXE write.
    {
        MockInstall mi{};
        resetCase(mi);
        mi.failProtect = true;
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/false));
        ok &= !res && mi.cacheAllocs == 1 && mi.cacheFrees == 1 && mi.nearAllocs == 1 && mi.nearFrees == 1 &&
              mi.writeCalls == 0 && memcmp(mi.thunkA, kOrigA, 5) == 0 && memcmp(mi.thunkF, kOrigF, 5) == 0;
    }

    // Case 2b: failed FlushInstructionCache -> frees BOTH relay and cache cleanly BEFORE any EXE write.
    {
        MockInstall mi{};
        resetCase(mi);
        mi.failFlush = true;
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/false));
        ok &= !res && mi.cacheAllocs == 1 && mi.cacheFrees == 1 && mi.nearAllocs == 1 && mi.nearFrees == 1 &&
              mi.writeCalls == 0 && memcmp(mi.thunkA, kOrigA, 5) == 0 && memcmp(mi.thunkF, kOrigF, 5) == 0;
    }

    // Case 3: InDllMain patch f fails, rollback of a succeeds & verifies via memcmp -> frees relay & cache;
    // also verifies immutable PCs + cache + page size were already published BEFORE the first EXE write!
    {
        MockInstall mi{};
        resetCase(mi);
        mi.failPatchF = true;
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/false));
        ok &= !res && mi.publishedBeforeFirstWrite && mi.cacheFrees == 1 && mi.nearFrees == 1 &&
              memcmp(mi.thunkA, kOrigA, 5) == 0 && memcmp(mi.thunkF, kOrigF, 5) == 0;
    }

    // Case 4: InDllMain patch f fails AND rollback of a fails (memcmp mismatch) -> MUST keep relay & cache alive!
    {
        MockInstall mi{};
        resetCase(mi);
        mi.failPatchF = true;
        mi.failRestoreA = true;
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/false));
        ok &= !res && mi.cacheFrees == 0 && mi.nearFrees == 0 && mi.thunkA[0] == 0xE9 && g_cache == scratchCache;
    }

    // Case 5 (hot-patch): BeforeWinMain hot-patch succeeds on a (now live under concurrent threads), fails on f ->
    // restores a entry bytes, yet MUST keep relay & cache alive (never free live hot-patch targets), and published before write!
    {
        MockInstall mi{};
        resetCase(mi);
        mi.failPatchF = true;
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/true));
        ok &= !res && mi.publishedBeforeFirstWrite && mi.cacheFrees == 0 && mi.nearFrees == 0 &&
              memcmp(mi.thunkA, kOrigA, 2) == 0 && memcmp(mi.thunkF, kOrigF, 2) == 0;
    }

    // Case 5b (hot-patch cave failure): padding cave write fails on f - 5 BEFORE either live entry flips ->
    // restores a - 5 padding cave and frees BOTH relay and cache cleanly!
    {
        MockInstall mi{};
        resetCase(mi);
        mi.failPatchFCave = true;
        static constexpr uint8_t kPadCc[5] = {0xCC, 0xCC, 0xCC, 0xCC, 0xCC};
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/true));
        ok &= !res && mi.publishedBeforeFirstWrite && mi.cacheFrees == 1 && mi.nearFrees == 1 &&
              memcmp(mi.thunkA - 5, kPadCc, 5) == 0 && memcmp(mi.thunkF - 5, kPadCc, 5) == 0 &&
              memcmp(mi.thunkA, kOrigA, 5) == 0 && memcmp(mi.thunkF, kOrigF, 5) == 0;
    }

    // Case 6 (happy path): hot-patch succeeds -> all immutable PCs published before first write and g_installed == true.
    {
        MockInstall mi{};
        resetCase(mi);
        const bool res = InstallOsPageCacheCore(mi.thunkA, mi.thunkF, &dummyA, &dummyF, fakeCr0, fakeCr1, fakeVerify,
                                                makeOps(/*hot=*/true));
        ok &= res && mi.publishedBeforeFirstWrite && g_installed.load(std::memory_order_acquire) &&
              g_arenaEnabled.load(std::memory_order_acquire) &&
              mi.thunkA[0] == 0xEB && mi.thunkA[1] == 0xF9 && mi.thunkF[0] == 0xEB && mi.thunkF[1] == 0xF9;
    }

    // Restore live globals verbatim and free our temporary scratch allocations.
    s_mi = nullptr;
    g_allocSlot = savedAllocSlot;
    g_freeSlot = savedFreeSlot;
    g_allocFn = savedAllocFn;
    g_freeFn = savedFreeFn;
    g_cache = savedCache;
    g_cacheRet[0].store(savedCr0, std::memory_order_release);
    g_cacheRet[1].store(savedCr1, std::memory_order_release);
    g_directAllocRet[0].store(savedDr0, std::memory_order_release);
    g_directAllocRet[1].store(savedDr1, std::memory_order_release);
    g_arenaVerify = savedVerify;
    g_arenaEnabled.store(savedArenaEn, std::memory_order_release);
    g_arenaMinBytes.store(savedMinB, std::memory_order_relaxed);
    g_arenaReserveBytes.store(savedResB, std::memory_order_relaxed);
    g_held.store(savedHeld, std::memory_order_relaxed);
    g_heldSmall.store(savedHeldSmall, std::memory_order_relaxed);
    g_heldLarge.store(savedHeldLarge, std::memory_order_relaxed);
    g_peak.store(savedPeak, std::memory_order_relaxed);
    g_count.store(savedCount, std::memory_order_relaxed);
    g_provLive.store(savedProvLive, std::memory_order_relaxed);
    g_provPeak.store(savedProvPeak, std::memory_order_relaxed);
    g_liveSlackBytes.store(savedLiveSlack, std::memory_order_relaxed);
    g_peakSlackBytes.store(savedPeakSlack, std::memory_order_relaxed);
    g_installed.store(savedInstalled, std::memory_order_release);

    VirtualFree(page, 0, MEM_RELEASE);
    VirtualFree(scratchCache, 0, MEM_RELEASE);
    return ok;
}

}  // namespace opf
