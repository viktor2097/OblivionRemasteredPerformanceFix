// PhysicsFlushParallel & PhysicsTreeTimeSlicing adaptive copy slice:
// Runs external AABB tree catch-up on a helper thread alongside internal catch-up in FlushAsyncAccelerationQueue.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cstddef>
#include <cstring>

namespace opf {
namespace {

constexpr char kEntry[] =
    "48 8B C4 55 41 55 48 8D 68 A1 48 81 EC C8 00 00 00 48 89 58 E8 45 33 D2 48 8B 99 ?? ?? 00 00 4C 8B E9 "
    "48 89 70 E0 48 89 78 D8 4C 89 60 D0 4C 89 70 C8 4C 89 78 C0 48 63 81 ?? ?? 00 00 48 89 5D 77 48 8D 14 C0 "
    "48 8D 04 D3 48 89 45 C7 48 3B D8 0F 84 ?? ?? ?? ?? 4C 8D A1 ?? ?? 00 00 BF FD FF 00 00 4C 8D 7B 38";
constexpr size_t kEntryData = 0x1B, kEntryNum = 0x39;
constexpr uint8_t kEntryPrologue[6] = {0x48, 0x8B, 0xC4, 0x55, 0x41, 0x55};
constexpr char kExternalBlock[] =
    "41 80 7F 08 00 49 8B 8D ?? ?? 00 00 75 32 83 3D ?? ?? ?? ?? 00 74 14 41 0F B7 07 66 C1 E8 03 66 FF C8 66 85 C7 "
    "0F 84 ?? ?? 00 00 48 8B 01 48 8B D3 45 0F B7 07 FF 90 ?? ?? 00 00 E9 ?? ?? 00 00 83 3D ?? ?? ?? ?? 00 4D 8B 4F D0 "
    "74 14 41 0F B7 07 66 C1 E8 03 66 FF C8 66 85 C7 0F 84 ?? ?? 00 00 49 8B 11 48 8B 01 4D 63 41 08 41 0F B7 1F "
    "4C 8B B0 ?? ?? 00 00 48 8B 82 ?? ?? 00 00 4B 8D 34 40 48 C1 E6 04 48 03 B2 ?? ?? 00 00 41 0F B6 3C 00 "
    "48 8B 82 ?? ?? 00 00 4A 8B 0C C0 48 89 4D DF 49 8B C9 4C 89 4D E7 48 8B 42 ?? 42 8B 14 80 33 C0 89 55 EF "
    "48 8D 55 F3 48 89 45 FB 48 89 45 F3 48 89 45 0B 48 89 45 03 88 45 13 E8 ?? ?? ?? ?? 49 8B 4F D0 48 8D 55 03 "
    "E8 ?? ?? ?? ?? 49 8B 8D ?? ?? 00 00 48 8D 55 DF 44 0F B6 CF C6 45 13 01 4C 8B C6 66 89 5C 24 20 41 FF D6 "
    "48 8B 5D 77 48 83 C3 48 49 83 C7 48";
constexpr size_t kBlkCopy = 0x08, kBlkFlag = 0x0E, kBlkFlag2 = 0x40, kBlkRemoveSlot = 0x37, kBlkUpdateSlot = 0x72,
                 kBlkHasBounds = 0x79, kBlkBounds = 0x88, kBlkGtParticle = 0x94, kBlkUnique = 0xAA, kBlkQuery = 0xCB,
                 kBlkSim = 0xD8, kBlkCopy2 = 0xE0;
constexpr char kTail[] =
    "49 8B 8D ?? ?? 00 00 41 8B 85 ?? ?? 00 00 89 41 0C 49 8B 8D ?? ?? 00 00 41 8B 85 ?? ?? 00 00 89 41 0C "
    "48 81 C4 C8 00 00 00 41 5D 5D C3";
constexpr size_t kTailInternal = 0x03, kTailStamp = 0x0A, kTailExternal = 0x14, kTailStamp2 = 0x1B, kTailSearch = 0x800;
constexpr uint32_t kCopyStampOffset = 0x0C;
constexpr char kCisaEntry[] = "40 53 55 56 57 41 56 41 57 48 83 EC 78 48 8D 05 ?? ?? ?? ?? 0F B6 DA 48 89 44 24 48 48 8B F9 E8";
constexpr uint8_t kCisaPrologue[5] = {0x40, 0x53, 0x55, 0x56, 0x57};
constexpr char kCisaSwapCall[] = "48 8B CF 40 B5 01 E8";
constexpr size_t kCisaSearch = 0x400, kOpSize = 0x48, kOpParticle = 0x08, kOpIndex = 0x38, kOpOperation = 0x40;
constexpr int kBoostSteps = 8, kBoostChanges = 2048, kSinkSlots = 64;

struct AccelHandle {
    void *gtParticle, *particle;
    uint32_t uniqueIdx;
    uint8_t query[16], sim[16], canPreFilter;
};
static_assert(offsetof(AccelHandle, uniqueIdx) == 0x10 && offsetof(AccelHandle, query) == 0x14 &&
              offsetof(AccelHandle, sim) == 0x24 && offsetof(AccelHandle, canPreFilter) == 0x34, "handle layout");

using FlushFn = void (*)(uint8_t* evolution);
using CisaFn = void (*)(uint8_t* evolution, uint8_t block);
using RemoveFn = bool (*)(void* collection, const void* handle, uint16_t index);
using UpdateFn = bool (*)(void* collection, const AccelHandle* handle, const void* bounds, uint8_t hasBounds, uint16_t index);
using FilterFn = void (*)(void* particle, void* out);

struct Sites {
    uint8_t* flush = nullptr;
    uint32_t data = 0, num = 0, internalCopy = 0, externalCopy = 0, stamp = 0;
    uint32_t removeSlot = 0, updateSlot = 0, hasBounds = 0, bounds = 0, gtParticle = 0, unique = 0;
    const volatile int32_t* dynamicTreeFlag = nullptr;
    FilterFn query = nullptr, sim = nullptr;
};
Sites g;

FlushFn g_original = nullptr;
uint8_t *g_region = nullptr, *g_cisa = nullptr;
CisaFn g_cisaOriginal = nullptr;
bool g_installed = false, g_stepHooked = false;
std::atomic<int> g_steps{0}, g_minOps{1024};
std::atomic<volatile LONG*> g_copyVar{nullptr};
std::atomic<LONG> g_copyNormal{0}, g_copyBoost{0};
std::atomic<bool> g_adaptOn{false}, g_on{false};
std::atomic<uint64_t> s_boostSteps{0}, s_steps{0}, s_split{0}, s_ops{0}, s_passThrough{0}, s_maxOps{0}, s_maxUs{0},
    s_maxHelperUs{0}, s_sumUs{0};

uint8_t SinkNoop() { return 0; }
void* g_sinkVtable[kSinkSlots];
struct alignas(16) Sink { void** vtable; uint8_t rest[0x38]; } g_sink;

SRWLOCK g_jobLock = SRWLOCK_INIT;
HANDLE g_go = nullptr, g_done = nullptr, g_thread = nullptr;
struct Job { void* copy; uint8_t* ops; int count, priority; uint64_t us; } g_job;

bool SkipDynamic(uint16_t index)
{
    return *g.dynamicTreeFlag != 0 && static_cast<uint16_t>(static_cast<uint16_t>((index >> 3) - 1) & 0xFFFD) == 0;
}

void ExternalPass(void* copy, uint8_t* ops, int count)
{
    void* const* vtable = *static_cast<void* const* const*>(copy);
    const auto remove = reinterpret_cast<RemoveFn>(vtable[g.removeSlot / 8]);
    const auto update = reinterpret_cast<UpdateFn>(vtable[g.updateSlot / 8]);
    for (int i = 0; i < count; ++i) {
        uint8_t* const op = ops + static_cast<size_t>(i) * kOpSize;
        const uint16_t index = *reinterpret_cast<const uint16_t*>(op + kOpIndex);
        if (SkipDynamic(index)) continue;
        if (op[kOpOperation] == 0) { remove(copy, op, index); continue; }
        void* const particle = *reinterpret_cast<void* const*>(op + kOpParticle);
        const uint8_t* const container = *static_cast<uint8_t* const*>(particle);
        const int64_t k = *reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(particle) + 8);
        const uint8_t hasBounds = (*reinterpret_cast<const uint8_t* const*>(container + g.hasBounds))[k];
        const uint8_t* const bounds = *reinterpret_cast<const uint8_t* const*>(container + g.bounds) + k * 0x30;
        AccelHandle h{};
        h.gtParticle = (*reinterpret_cast<void* const* const*>(container + g.gtParticle))[k];
        h.particle = particle;
        h.uniqueIdx = (*reinterpret_cast<const uint32_t* const*>(container + g.unique))[k];
        g.query(particle, h.query);
        g.sim(particle, h.sim);
        h.canPreFilter = 1;
        update(copy, &h, bounds, hasBounds, index);
    }
}

DWORD WINAPI HelperThread(LPVOID)
{
    int priority = THREAD_PRIORITY_NORMAL;
    for (;;) {
        if (WaitForSingleObject(g_go, INFINITE) != WAIT_OBJECT_0) return 0;
        if (g_job.priority != priority) SetThreadPriority(GetCurrentThread(), priority = g_job.priority);
        HelperThreadCache();
        const uint64_t t0 = util::NowUs();
        BulkBatchBegin(g_job.count);
        ExternalPass(g_job.copy, g_job.ops, g_job.count);
        BulkBatchEnd();
        g_job.us = util::NowUs() - t0;
        SetEvent(g_done);
    }
}

void CisaHook(uint8_t* evolution, uint8_t block)
{
    if (g_adaptOn.load(std::memory_order_relaxed)) {
        if (volatile LONG* var = g_copyVar.load(std::memory_order_relaxed)) {
            const int count = *reinterpret_cast<const int32_t*>(evolution + g.num);
            const bool boost = g_steps.load(std::memory_order_relaxed) >= kBoostSteps || count >= kBoostChanges;
            const LONG want = boost ? g_copyBoost.load(std::memory_order_relaxed) : g_copyNormal.load(std::memory_order_relaxed);
            if (want > 0 && *var != want) InterlockedExchange(var, want);
            s_steps.fetch_add(1, std::memory_order_relaxed);
            if (boost) s_boostSteps.fetch_add(1, std::memory_order_relaxed);
        }
    }
    g_steps.fetch_add(1, std::memory_order_relaxed);
    if (!PhysicsPreDrainStep(evolution, block, g_cisaOriginal)) g_cisaOriginal(evolution, block);
}

void FlushSplit(uint8_t* evolution, int count)
{
    const uint64_t t0 = util::NowUs();
    void** const copySlot = reinterpret_cast<void**>(evolution + g.externalCopy);
    void* const copy = *copySlot;
    g_job.copy = copy;
    g_job.ops = *reinterpret_cast<uint8_t**>(evolution + g.data);
    g_job.count = count;
    g_job.priority = GetThreadPriority(GetCurrentThread());
    if (g_job.priority == THREAD_PRIORITY_ERROR_RETURN) g_job.priority = THREAD_PRIORITY_NORMAL;
    SetEvent(g_go);
    *copySlot = &g_sink;
    BulkBatchBegin(count);
    g_original(evolution);
    BulkBatchEnd();
    *copySlot = copy;
    WaitForSingleObject(g_done, INFINITE);
    *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(copy) + kCopyStampOffset) = *reinterpret_cast<const int32_t*>(evolution + g.stamp);
    const uint64_t us = util::NowUs() - t0;
    ReleaseSRWLockExclusive(&g_jobLock);
    s_split.fetch_add(1, std::memory_order_relaxed);
    s_ops.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    s_sumUs.fetch_add(us, std::memory_order_relaxed);
    util::AtomicMax(s_maxOps, static_cast<uint64_t>(count));
    util::AtomicMax(s_maxUs, us);
    util::AtomicMax(s_maxHelperUs, g_job.us);
}

void FlushHook(uint8_t* evolution)
{
    g_steps.store(0, std::memory_order_relaxed);
    const int count = *reinterpret_cast<const int32_t*>(evolution + g.num);
    BulkFlushAsyncBegin(evolution);
    if (!g_on.load(std::memory_order_relaxed) || count < g_minOps.load(std::memory_order_relaxed) || !g_thread ||
        !TryAcquireSRWLockExclusive(&g_jobLock)) {
        if (count > 0) s_passThrough.fetch_add(1, std::memory_order_relaxed);
        BulkBatchBegin(count);
        g_original(evolution);
        BulkBatchEnd();
    } else {
        FlushSplit(evolution, count);
    }
    BulkFlushAsyncEnd();
}

bool Fail(const char* why) { Log("[chaos] parallel flush: %s: PhysicsFlushParallel unavailable", why); return false; }

bool PrepareDetour(uint8_t* fn, const uint8_t* prologue, size_t n, void* hook, uint8_t* slot)
{
    if (memcmp(fn, prologue, n) != 0) return false;
    x64::Emitter e(slot, 64);
    e.raw(prologue, n);
    e.jmpAbs(fn + n);
    e.alignCC(32);
    e.jmpAbs(hook);
    return true;
}

rollback::RollbackOutcome PatchDetour(uint8_t* fn, const uint8_t* prologue, size_t n, uint8_t* slot, bool beforeGameCode, void* codeBase)
{
    const int64_t rel = (slot + 32) - (fn + 5);
    if (!util::FitsRel32(rel) || n < 5 || n > 8) {
        rollback::RollbackOutcome out{};
        rollback::SafeDeregisterAndFree(codeBase, true, false, {}, &out, {}, "chaos");
        return out;
    }
    uint8_t jmp[8] = {0xE9, 0, 0, 0, 0, 0x90, 0x90, 0x90};
    util::WriteUnaligned<int32_t>(jmp + 1, static_cast<int32_t>(rel));
    return rollback::CommitSingleSiteAtomic(fn, prologue, jmp, n, beforeGameCode, codeBase, {}, "chaos");
}

}  // namespace

bool FindPhysicsFlush()
{
    if (g.flush) return true;
    const GameModule& game = Game();
    const auto entries = FindAll(game.text, ParsePattern(kEntry));
    if (entries.size() != 1) {
        Log("[chaos] parallel flush: FlushAsyncAccelerationQueue found %zu times (expected 1): PhysicsFlushParallel unavailable", entries.size());
        return false;
    }
    uint8_t* const fn = entries[0];
    const Pattern block = ParsePattern(kExternalBlock), tail = ParsePattern(kTail);
    uint8_t *blk = nullptr, *end = nullptr;
    for (uint8_t* p = fn + 0x80; p < fn + 0x800 && !blk; ++p) if (MatchesAt(p, block)) blk = p;
    if (!blk) return Fail("the game-thread copy's update was not recognised");
    for (uint8_t* p = blk + block.size(); p < blk + kTailSearch && !end; ++p) if (MatchesAt(p, tail)) end = p;
    if (!end) return Fail("the end of the function was not recognised");

    Sites s;
    s.flush = fn;
    s.data = util::ReadUnaligned<uint32_t>(fn + kEntryData);
    s.num = util::ReadUnaligned<uint32_t>(fn + kEntryNum);
    s.externalCopy = util::ReadUnaligned<uint32_t>(blk + kBlkCopy);
    s.internalCopy = util::ReadUnaligned<uint32_t>(end + kTailInternal);
    s.stamp = util::ReadUnaligned<uint32_t>(end + kTailStamp);
    s.removeSlot = util::ReadUnaligned<uint32_t>(blk + kBlkRemoveSlot);
    s.updateSlot = util::ReadUnaligned<uint32_t>(blk + kBlkUpdateSlot);
    s.hasBounds = util::ReadUnaligned<uint32_t>(blk + kBlkHasBounds);
    s.bounds = util::ReadUnaligned<uint32_t>(blk + kBlkBounds);
    s.gtParticle = util::ReadUnaligned<uint32_t>(blk + kBlkGtParticle);
    s.unique = blk[kBlkUnique];
    const uint8_t* const flag = RipTarget(blk + kBlkFlag, 2, 7);
    s.query = reinterpret_cast<FilterFn>(RipTarget(blk + kBlkQuery, 1, 5));
    s.sim = reinterpret_cast<FilterFn>(RipTarget(blk + kBlkSim, 1, 5));
    if (s.num != s.data + 8) return Fail("queue count not next to its data");
    if (util::ReadUnaligned<uint32_t>(blk + kBlkCopy2) != s.externalCopy ||
        util::ReadUnaligned<uint32_t>(end + kTailExternal) != s.externalCopy ||
        util::ReadUnaligned<uint32_t>(end + kTailStamp2) != s.stamp || s.internalCopy + 8 != s.externalCopy)
        return Fail("copy offsets disagree");
    if (RipTarget(blk + kBlkFlag2, 2, 7) != flag || !game.data.Contains(flag)) return Fail("dynamic-tree flag not found");
    if (s.removeSlot % 8 || s.updateSlot % 8 || s.removeSlot >= kSinkSlots * 8 || s.updateSlot >= kSinkSlots * 8)
        return Fail("unexpected vtable slots");
    if (!game.text.Contains(reinterpret_cast<const void*>(s.query)) || !game.text.Contains(reinterpret_cast<const void*>(s.sim)))
        return Fail("filter helpers not in the game's code");
    s.dynamicTreeFlag = reinterpret_cast<const volatile int32_t*>(flag);
    g = s;
    g_cisa = nullptr;
    const auto steps = FindAll(game.text, ParsePattern(kCisaEntry));
    if (steps.size() == 1) {
        const Pattern call = ParsePattern(kCisaSwapCall);
        for (uint8_t* p = steps[0]; p < steps[0] + kCisaSearch && !g_cisa; ++p)
            if (MatchesAt(p, call) && RipTarget(p + 6, 1, 5) == fn) g_cisa = steps[0];
    }
    if (!g_cisa) Log("[chaos] ComputeIntermediateSpatialAcceleration not recognised (%zu matches): PhysicsTreeTimeSlicing's copy slice stays fixed",
                     steps.size());
    Log("[chaos] parallel flush: FlushAsyncAccelerationQueue exe+0x%X (queue +0x%X, copies +0x%X/+0x%X, timestamp +0x%X, "
        "slots +0x%X/+0x%X, dynamic-tree flag exe+0x%X)",
        static_cast<unsigned>(fn - game.base), g.data, g.internalCopy, g.externalCopy, g.stamp, g.removeSlot, g.updateSlot,
        static_cast<unsigned>(flag - game.base));
    return true;
}

bool InstallPhysicsFlush(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!g.flush && !FindPhysicsFlush()) return false;
    for (void*& slot : g_sinkVtable) slot = reinterpret_cast<void*>(&SinkNoop);
    g_sink.vtable = g_sinkVtable;
    if (!g_go) g_go = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g_done) g_done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g_go || !g_done) return Fail("no events");
    if (!g_thread) g_thread = CreateThread(nullptr, 0, HelperThread, nullptr, 0, nullptr);
    if (!g_thread) return Fail("no helper thread");
    if (g_region) return Fail("already tried");
    uint8_t* const region = AllocNearGame(0x10000);
    if (!region) return Fail("no free memory near the game's code");
    uint8_t *const flushSlot = region, *const stepSlot = region + 64;
    if (!PrepareDetour(g.flush, kEntryPrologue, sizeof kEntryPrologue, reinterpret_cast<void*>(&FlushHook), flushSlot)) {
        FreeOwnCode(region);
        return Fail("the function's first instructions changed");
    }
    const bool step = g_cisa && PrepareDetour(g_cisa, kCisaPrologue, sizeof kCisaPrologue, reinterpret_cast<void*>(&CisaHook), stepSlot);
    if (!rollback::SealExecMemoryOrFree(region, 0x10000, "chaos", {}, nullptr, region, 128))
        return Fail("could not make detours executable");
    g_region = region;
    g_original = reinterpret_cast<FlushFn>(flushSlot);
    g_cisaOriginal = reinterpret_cast<CisaFn>(stepSlot);
    const rollback::RollbackOutcome flushOut =
        PatchDetour(g.flush, kEntryPrologue, sizeof kEntryPrologue, flushSlot, beforeGameCode, region);
    if (!flushOut.applied) {
        if (flushOut.canClearOriginals) { g_region = nullptr; g_original = nullptr; g_cisaOriginal = nullptr; }
        return Fail("could not place the detour");
    }
    g_installed = true;
    Log("[chaos] parallel flush installed (FlushAsyncAccelerationQueue detoured)");
    if (step && PatchDetour(g_cisa, kCisaPrologue, sizeof kCisaPrologue, stepSlot, beforeGameCode, nullptr).applied) {
        g_stepHooked = true;
        Log("[chaos] physics step hooked (ComputeIntermediateSpatialAcceleration exe+0x%X): PhysicsTreeTimeSlicing's copy slice adapts per step",
            static_cast<unsigned>(g_cisa - Game().base));
    } else {
        Log("[chaos] physics step not hooked: PhysicsTreeTimeSlicing's copy slice is a fixed size");
    }
    return true;
}

bool PhysicsStepHooked() { return g_stepHooked; }

void SetPhysicsCopyAdaptive(volatile LONG* var, LONG normal, LONG boost, bool on)
{
    if (!g_stepHooked || !var) return;
    if (on) {
        g_copyNormal = normal;
        g_copyBoost = boost > normal ? boost : normal;
        g_copyVar = var;
        if (!g_adaptOn.exchange(true))
            Log("[chaos] physics tree copy slice: %ld bytes per frame while a rebuild runs %d+ frames or %d+ changes wait, "
                "else the game's %ld", static_cast<long>(g_copyBoost.load()), kBoostSteps, kBoostChanges, normal);
    } else if (g_adaptOn.exchange(false)) {
        const LONG cur = *var;
        if (cur == g_copyBoost.load() || cur == g_copyNormal.load()) InterlockedExchange(var, normal);
        Log("[chaos] physics tree copy slice: fixed again");
    }
}

void SetPhysicsFlushParallel(bool enabled, int minOps)
{
    g_minOps = minOps < 1 ? 1 : minOps;
    if (!g_installed || g_on.load() == enabled) return;
    g_on = enabled;
    Log("[chaos] %s", enabled ? "collision changes queued during a rebuild: the game-thread copy's updates run on a helper thread "
                                "(queues of at least the threshold)"
                              : "collision changes queued during a rebuild applied on one thread, as before");
}

void LogPhysicsFlushStats()
{
    const uint64_t split = s_split.exchange(0), ops = s_ops.exchange(0), sum = s_sumUs.exchange(0);
    const uint64_t maxOps = s_maxOps.exchange(0), maxUs = s_maxUs.exchange(0), maxHelper = s_maxHelperUs.exchange(0);
    const uint64_t steps = s_steps.exchange(0), boosted = s_boostSteps.exchange(0);
    s_passThrough.exchange(0);
    if (split)
        Log("[chaos] parallel flush since last report: %llu split (%llu changes, %.1f ms in all); largest %llu changes, "
            "longest %.1f ms (helper %.1f ms)", split, ops, sum / 1000.0, maxOps, maxUs / 1000.0, maxHelper / 1000.0);
    if (boosted) Log("[chaos] physics tree copy slice: the bigger slice in %llu of %llu steps", boosted, steps);
}

bool PhysicsFlushInfo(PhysicsFlushInfoOut* out)
{
    if (!g.flush) return false;
    *out = {g.flush, g.data, g.num, g.internalCopy, g.externalCopy, g.stamp, g.removeSlot, g.updateSlot, g.hasBounds,
            g.bounds, g.gtParticle, g.unique, reinterpret_cast<const uint8_t*>(const_cast<const int32_t*>(g.dynamicTreeFlag)),
            reinterpret_cast<const uint8_t*>(g.query), reinterpret_cast<const uint8_t*>(g.sim), g_cisa};
    return true;
}

#ifdef OPF_SELFTEST
void PhysicsFlushTestSetup(void* fakeOriginal, void* fakeQuery, void* fakeSim, const int32_t* fakeFlag)
{
    g_original = reinterpret_cast<FlushFn>(fakeOriginal);
    g.query = reinterpret_cast<FilterFn>(fakeQuery);
    g.sim = reinterpret_cast<FilterFn>(fakeSim);
    g.dynamicTreeFlag = fakeFlag;
    for (void*& slot : g_sinkVtable) slot = reinterpret_cast<void*>(&SinkNoop);
    g_sink.vtable = g_sinkVtable;
    if (!g_go) g_go = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g_done) g_done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g_thread) g_thread = CreateThread(nullptr, 0, HelperThread, nullptr, 0, nullptr);
    g_installed = true;
}

void PhysicsFlushTestCall(uint8_t* evolution) { FlushHook(evolution); }
void PhysicsStepTestSetup(void* fakeStep) { g_cisaOriginal = reinterpret_cast<CisaFn>(fakeStep); g_stepHooked = true; }
void PhysicsStepTestCall(uint8_t* evolution, uint8_t block) { CisaHook(evolution, block); }
#endif

}  // namespace opf
