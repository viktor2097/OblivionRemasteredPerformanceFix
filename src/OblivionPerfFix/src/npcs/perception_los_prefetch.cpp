// PerceptionLosPrefetch ([Fixes] PerceptionLosPrefetch: 0 off, 1 on, 2 verify):
// Precomputes an NPC perception round's line-of-sight traces on helper threads (with FOV filter, eye-point &
// lightweight-instance guards, optional round-end overlap, optional ignore-list cache, and optional cross-round batching).
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <xmmintrin.h>

namespace opf {
namespace {

constexpr char kRound[] =
    "48 89 87 48 0C 00 00 E8 ?? ?? ?? ?? 48 8B CF 48 8B D8 E8 ?? ?? ?? ?? 4C 8D 44 24 60 48 8B D3 48 8B C8 E8 ?? ?? ?? ?? "
    "E8 ?? ?? ?? ?? 4C 8B 74 24 60 48 63 4C 24 68 4D 8D 2C CE 4D 3B F5 0F 84 ?? ?? ?? ?? 0F 29 BC 24 20 01 00 00 48 8B F0 "
    "F3 0F 10 3D ?? ?? ?? ??";
constexpr size_t kRClassCall = 0x07, kRSettingsCall = 0x27, kRConst = 0x4E, kRLoop = 0x5E, kRSelfRoot = 0x145, kRCall = 0x1CC;
constexpr char kLoop[] =
    "49 8B 1E 48 85 DB 0F 84 ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8B 53 10 4C 8D 40 30 48 63 40 38 3B 42 38 0F 8F ?? ?? ?? ?? 48 8B C8 "
    "48 8B 42 30 4C 39 04 C8 0F 85 ?? ?? ?? ?? 48 3B DF 0F 84 ?? ?? ?? ?? 48 8B 83 B8 07 00 00 48 83 B8 20 01 00 00 00 0F 84 "
    "?? ?? ?? ?? F3 0F 10 8E E8 04 00 00 41 B7 03 F3 0F 10 86 EC 04 00 00 0F 28 F1 48 8B 07 48 8B D3 F3 0F 59 F7 48 8B CF 45 "
    "32 E4 44 88 7C 24 30 F3 0F 59 C8 F3 0F 59 F0 F3 0F 59 F1 FF 90 90 0A 00 00 84 C0 0F 84 ?? ?? ?? ?? 48 8B 83 A0 01 00 00 "
    "F2 0F 10 15 ?? ?? ?? ?? 0F 10 1D ?? ?? ?? ?? 48 85 C0 74 1D 0F 10 80 80 02 00 00";
constexpr size_t kLClassCall = 0x0C;
constexpr char kSelfRoot[] = "48 8B 87 A0 01 00 00";
constexpr char kCall[] =
    "66 0F 2F E0 73 25 41 B9 03 00 00 00 C6 44 24 20 01 4C 8D 44 24 30 48 8B D3 48 8B CF E8 ?? ?? ?? ?? 44 0F B6 7C 24 30 "
    "44 0F B6 E0";
constexpr size_t kCCall = 0x1C;
constexpr char kJoin[] = "F3 0F 10 35 ?? ?? ?? ?? 48 8B CF F3 0F 5E B7 3C 0C 00 00 E8 ?? ?? ?? ?? 4C 8D B7 40 0C 00 00";
constexpr size_t kRJoin = 0x2E9, kJCall = 0x13, kREmptyJump = 0x3D;
constexpr char kHelper[] =
    "4C 8B DC 55 53 56 57 41 57 49 8D AB A8 FE FF FF 48 81 EC 30 02 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 85 10 01 00 00 "
    "41 8B F9 49 8B F0 48 8B DA 4C 8B F9 48 85 D2 0F 84 ?? ?? ?? ?? 48 83 BA B8 07 00 00 00 0F 84 ?? ?? ?? ?? 4D 89 63 D0 48 "
    "8D 4D B0 4D 89 73 C8 41 C6 00 03";

constexpr char kFov[] =
    "48 89 5C 24 10 48 89 7C 24 18 55 48 8B EC 48 83 EC 70 48 8B 81 A0 01 00 00 48 8B FA 0F 29 74 24 60 48 8B D9 0F 29 7C 24 "
    "50 48 85 C0 74 18 48 8D 55 C8 48 8B C8 E8 ?? ?? ?? ?? 4C 8B C0 48 8B 83 A0 01 00 00 EB 1C 0F 10 05 ?? ?? ?? ?? 4C 8D 45 "
    "B0 F2 0F 10 0D ?? ?? ?? ?? 0F 11 45 B0 F2 0F 11 4D C0 41 0F 10 30 F2 41 0F 10 40 10 F2 0F 11 45 D8 0F 28 EE 66 0F 15 EE "
    "0F 28 C6 0F 28 CD F2 0F 59 C6 F2 0F 59 CD F2 0F 58 C8 66 0F 2F 0D ?? ?? ?? ?? 76 1F F2 0F 10 1D ?? ?? ?? ?? 0F 57 D2 F2 0F "
    "10 D1 F2 0F 51 CA F2 0F 5E D9 F2 0F 59 F3 F2 0F 59 EB 48 8B 8F A0 01 00 00";
constexpr size_t kFovGetterCall = 0x35, kFovAcosCall = 0x19E, kFovTail = 0x1CF;
constexpr char kFovGetter[] = "4C 8B DC 48 81 EC 88 00 00 00 0F 10 A1 60 02 00 00 0F 57 C0";
constexpr char kFovTailBytes[] = "0F 92 C0 49 8B E3 5D C3";

constexpr char kGather[] =
    "41 B0 01 4C 89 74 24 50 48 8D 54 24 50 4C 89 74 24 58 49 8B CF E8 ?? ?? ?? ?? 48 8D 54 24 50 48 8D 8D A0 00 00 00 E8 "
    "?? ?? ?? ?? 41 B0 01 48 8D 54 24 50 48 8B CB E8 ?? ?? ?? ?? 48 8D 54 24 50 48 8D 8D A0 00 00 00 E8 ?? ?? ?? ?? 45 33 C9 "
    "4C 89 74 24 40 41 B0 01 4C 89 74 24 48 48 8D 54 24 40 49 8B CF E8 ?? ?? ?? ?? 48 8D 54 24 40 48 8D 8D A0 00 00 00 E8 ?? "
    "?? ?? ?? 45 33 C9 48 8D 54 24 40 41 B0 01 48 8B CB E8 ?? ?? ?? ??";
constexpr size_t kHGather = 0xDB, kGSelfAtt = 0x15, kGOtherAtt = 0x36, kGSelfChild = 0x64, kGOtherChild = 0x88;
constexpr char kMalloc[] =
    "48 89 5C 24 08 57 48 83 EC 20 48 8B F9 8B DA 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 ?? E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? "
    "48 8B 01 44 8B C3 48 8B D7 48 8B 5C 24 30 48 83 C4 20 5F 48 FF 60 28";
constexpr size_t kMallocG1 = 15, kMallocG2 = 32;

constexpr size_t kHGetActorCalls[] = {0x214, 0x302, 0x39A};
constexpr size_t kHEyeCall = 0x18B;
constexpr char kEyeCall[] = "FF 90 98 0A 00 00";
constexpr char kGetActor[] =
    "40 53 48 83 EC 20 48 8B D9 E8 ?? ?? ?? ?? 84 C0 74 0D 48 8B CB 48 83 C4 20 5B E9 ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8B D3 48 8B "
    "C8 48 83 C4 20 5B E9 ?? ?? ?? ??";
constexpr size_t kGaSubsystemCall = 0x1F, kGaFetchJmp = 0x2F;
constexpr char kLwiGet[] =
    "48 83 EC 38 48 8B 05 ?? ?? ?? ?? 48 85 C0 0F 85 ?? ?? ?? ?? 48 8D 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? 48 83 3D ?? ?? ?? ?? 00";
constexpr size_t kLgStatic = 0x04, kLgStatic2 = 0x21;
constexpr char kLwiFetch[] =
    "48 89 5C 24 08 57 48 83 EC 20 48 8B F9 48 8B DA 48 8B CA E8 ?? ?? ?? ?? 84 C0 0F 85 ?? ?? ?? ?? 48 8B D3 48 8B CF E8";
constexpr size_t kLfFindCall = 0x26;
constexpr char kLwiFindList[] = "48 8D 5F 10 48 8B CB FF 15 ?? ?? ?? ?? 4C 8B 37 48 63 47 08";
constexpr size_t kLwiFindListAt = 0x77, kLwiCount = 0x08;
constexpr char kEye[] =
    "48 89 5C 24 08 57 48 83 EC 40 48 8B 81 30 03 00 00 48 8B DA 48 8B F9 0F 10 80 80 02 00 00 0F 11 02 0F 10 88 90 02 00 00 "
    "F2 0F 11 4A 10 45 84 C0";

constexpr size_t kClassPtr = 0x10, kChain = 0x30, kDepth = 0x38, kPaired = 0x7B8, kPairedObj = 0x120, kRoot = 0x1A0, kLoc = 0x280,
                 kRangeA = 0x4E8, kRangeB = 0x4EC, kFilterSlot = 0xA90, kEyesSlot = 0xA98;
constexpr int kTries = 3, kMaxJobs = 1024, kMaxRanges = 64, kSched = 1024, kSchedMax = kSched * 3 / 4;
constexpr uint8_t kFlag = 1, kOutInit = 3;

template <class T> T Rd(const void* p, size_t off) { return util::ReadUnaligned<T>(static_cast<const uint8_t*>(p) + off); }

using HelperFn = uint8_t (*)(uint8_t* self, uint8_t* other, uint8_t* out, int tries, uint8_t flag);
using ClassFn = const uint8_t* (*)();
using FovFn = uint8_t (*)(uint8_t* self, uint8_t* other);
struct TArr { void** data; int32_t num, max; };
using AttachedFn = void (*)(uint8_t* actor, TArr* out, uint8_t flag);
using ChildFn = void (*)(uint8_t* actor, TArr* out, uint8_t flag, uint8_t descend);
using MallocFn = void* (*)(size_t count, uint32_t alignment);

HelperFn g_helper = nullptr;
ClassFn g_class = nullptr;
const void* g_fov = nullptr;
const void* g_eye = nullptr;
uint8_t* const* g_lwiStatic = nullptr;
uint32_t g_csr = 0x1F80;
AttachedFn g_attached = nullptr;
ChildFn g_child = nullptr;
MallocFn g_malloc = nullptr;
bool g_cacheInstalled = false, g_cacheValid = false, g_installed = false, g_joinInstalled = false, g_open = false, g_lwiLogged = false;
std::atomic<int> g_cacheOn{0}, g_mode{0}, g_min{4};
std::atomic<bool> g_overlap{false}, g_cross{false};
TArr g_cacheAtt{}, g_cacheChild{};
float g_rangeConst = 1.0f;
int g_threads = 4;

struct Job { uint8_t *self, *other; std::atomic<int> state; uint8_t ret, out; bool used; };
struct Range { uint8_t* self; int begin, end; };
struct Sched { uint8_t* npc; double lastUs, periodUs; uint64_t lastFrame; };

Job g_jobs[kMaxJobs];
Range g_ranges[kMaxRanges];
Sched g_sched[kSched];
int g_jobCount = 0, g_roundBegin = 0, g_roundEnd = 0, g_cursor = 0, g_rangeCount = 0, g_schedCount = 0, g_dispatchStart = 0;
uint8_t* g_roundSelf = nullptr;
DWORD g_roundThread = 0;
bool g_roundCross = false, g_crossWas = false, g_helpersTried = false;
uint64_t g_batchFrame = ~0ull, g_seenFrame = ~0ull, g_statFrame = 0;
double g_frameUs = 16667.0, g_frameStartUs = 0;
uint64_t (*g_frameFn)() = &NpcPacingFrame;
std::atomic<uint64_t> g_word{0};
uint32_t g_gen = 0;
HANDLE g_sem = nullptr;
int g_helpers = 0;

struct Stats {
    std::atomic<uint64_t> rounds{0}, batches{0}, jobs{0}, served{0}, verified{0}, diff{0}, fallback{0}, unused{0}, wallUs{0},
        maxWallUs{0}, outOfView{0}, otherFilter{0}, overlapped{0}, cacheRounds{0}, cacheUs{0}, cacheServed{0},
        cacheVerified{0}, cacheDiff{0}, crossNpcs{0}, crossRounds{0}, crossVerified{0}, crossDiff{0}, crossServed{0},
        lwi{0}, otherEye{0};
} g_s;

const void* g_seenVt[16];
int g_seenCount = 0;

void Inc(std::atomic<uint64_t>& c, uint64_t n = 1) { c.fetch_add(n, std::memory_order_relaxed); }
double QpcUs() { return util::TicksToUs(util::NowTicks()); }

int Claim()
{
    uint64_t w = g_word.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t next = static_cast<uint32_t>(w >> 16) & 0xFFFF, count = static_cast<uint32_t>(w) & 0xFFFF;
        if (next >= count) return -1;
        const uint64_t nw = (w & ~0xFFFF0000ull) | (static_cast<uint64_t>(next + 1) << 16);
        if (g_word.compare_exchange_weak(w, nw, std::memory_order_acq_rel, std::memory_order_acquire)) return static_cast<int>(next);
    }
}

void RunJob(Job& j)
{
    if (GetCurrentThreadId() != g_roundThread && _mm_getcsr() != g_csr) _mm_setcsr(g_csr);
    uint8_t out = kOutInit;
    j.ret = g_helper(j.self, j.other, &out, kTries, kFlag);
    j.out = out;
    j.state.store(1, std::memory_order_release);
    WakeWordAll(&j.state);
}

DWORD WINAPI Helper(void*)
{
    for (;;) {
        WaitForSingleObject(g_sem, INFINITE);
        int i;
        while ((i = Claim()) >= 0) RunJob(g_jobs[i]);
    }
}

void StartHelpers()
{
    g_helpersTried = true;
    g_sem = CreateSemaphoreW(nullptr, 0, 1 << 20, nullptr);
    if (!g_sem) return;
    for (int i = 0; i < g_threads; ++i) {
        HANDLE t = CreateThread(nullptr, 1 << 20, Helper, nullptr, 0, nullptr);
        if (!t) break;
        DescribeThread(t, L"OPF PerceptionLosPrefetch");
        CloseHandle(t);
        ++g_helpers;
    }
    Log("[perclos] PerceptionLosPrefetch: %d helper threads started", g_helpers);
}

bool IsA(const uint8_t* obj, const uint8_t* cls)
{
    const auto* const oc = Rd<const uint8_t*>(obj, kClassPtr);
    if (!oc) return false;
    const int depth = Rd<int>(cls, kDepth);
    if (depth > Rd<int>(oc, kDepth)) return false;
    const auto* const chain = Rd<const uint8_t*>(oc, kChain);
    return chain && Rd<const uint8_t*>(chain, static_cast<size_t>(depth) * 8) == cls + kChain;
}

void Dispatch(int start)
{
    if (!g_helpersTried) StartHelpers();
    ++g_gen;
    g_dispatchStart = start;
    g_csr = _mm_getcsr();
    g_word.store((static_cast<uint64_t>(g_gen) << 32) | (static_cast<uint64_t>(start) << 16) | static_cast<uint64_t>(g_jobCount),
                 std::memory_order_release);
    if (g_sem && g_helpers > 0) ReleaseSemaphore(g_sem, std::min(g_helpers, g_jobCount - start), nullptr);
}

void WaitJob(Job& j)
{
    int spin = 0;
    uint64_t deadline = 0;
    while (j.state.load(std::memory_order_acquire) == 0) {
        if (const int i = Claim(); i >= 0) { RunJob(g_jobs[i]); continue; }
        if (SpinPhase(spin, deadline)) continue;
        const int seen = 0;
        BlockOnWord(&j.state, &seen, sizeof seen);
    }
}

void WaitAll()
{
    int i;
    while ((i = Claim()) >= 0) RunJob(g_jobs[i]);
    for (int k = g_dispatchStart; k < g_jobCount; ++k) WaitJob(g_jobs[k]);
    g_word.store(static_cast<uint64_t>(g_gen) << 32, std::memory_order_release);
}

void AddJob(uint8_t* self, uint8_t* other)
{
    Job& j = g_jobs[g_jobCount++];
    j.self = self; j.other = other;
    j.state.store(0, std::memory_order_relaxed);
    j.ret = 0; j.out = kOutInit; j.used = false;
}

void NoteVtable(const uint8_t* self)
{
    if (g_seenCount >= 16) return;
    const auto* const vt = Rd<const uint8_t*>(self, 0);
    for (int i = 0; i < g_seenCount; ++i)
        if (g_seenVt[i] == vt) return;
    g_seenVt[g_seenCount++] = vt;
    const GameModule& game = Game();
    if (!game.base || !game.rdata.Contains(vt)) {
        Log("[perclos] NPC vtable %p is outside the exe's read-only data", static_cast<const void*>(vt));
        return;
    }
    Log("[perclos] NPC vtable exe+0x%X: filter (+0xA90) exe+0x%llX, eye point (+0xA98) exe+0x%llX",
        static_cast<unsigned>(npc::RvaOf(game, vt)),
        static_cast<unsigned long long>(npc::RvaOf(game, Rd<const uint8_t*>(vt, kFilterSlot))),
        static_cast<unsigned long long>(npc::RvaOf(game, Rd<const uint8_t*>(vt, kEyesSlot))));
}

void AddWait(double t0)
{
    const uint64_t us = static_cast<uint64_t>(QpcUs() - t0);
    Inc(g_s.wallUs, us);
    util::AtomicMax(g_s.maxWallUs, us);
}

void Fill(TArr* out, const TArr& src)
{
    if (src.num <= 0) return;
    auto** const d = static_cast<void**>(g_malloc(static_cast<size_t>(src.num) * sizeof(void*), 0));
    memcpy(d, src.data, static_cast<size_t>(src.num) * sizeof(void*));
    out->data = d; out->num = out->max = src.num;
}
bool SameArr(const TArr& a, const TArr& b)
{
    return a.num == b.num && (a.num == 0 || memcmp(a.data, b.data, static_cast<size_t>(a.num) * sizeof(void*)) == 0);
}
bool CacheServes(const uint8_t* actor, const TArr* out)
{
    return g_cacheValid && actor == g_roundSelf && out && !out->data && out->num == 0 && out->max == 0;
}

void AttachedHook(uint8_t* actor, TArr* out, uint8_t flag)
{
    if (flag == 1 && CacheServes(actor, out)) {
        if (g_mode.load(std::memory_order_relaxed) == 2) {
            g_attached(actor, out, flag);
            Inc(g_s.cacheVerified);
            if (!SameArr(*out, g_cacheAtt)) Inc(g_s.cacheDiff);
            return;
        }
        Fill(out, g_cacheAtt);
        Inc(g_s.cacheServed);
        return;
    }
    g_attached(actor, out, flag);
}

void ChildHook(uint8_t* actor, TArr* out, uint8_t flag, uint8_t descend)
{
    if (flag == 1 && descend == 0 && CacheServes(actor, out)) {
        if (g_mode.load(std::memory_order_relaxed) == 2) {
            g_child(actor, out, flag, descend);
            Inc(g_s.cacheVerified);
            if (!SameArr(*out, g_cacheChild)) Inc(g_s.cacheDiff);
            return;
        }
        Fill(out, g_cacheChild);
        Inc(g_s.cacheServed);
        return;
    }
    g_child(actor, out, flag, descend);
}

void BuildCache(uint8_t* self)
{
    const double t0 = QpcUs();
    g_cacheAtt.num = 0; g_attached(self, &g_cacheAtt, 1);
    g_cacheChild.num = 0; g_child(self, &g_cacheChild, 1, 0);
    g_cacheValid = true;
    Inc(g_s.cacheRounds);
    Inc(g_s.cacheUs, static_cast<uint64_t>(QpcUs() - t0));
}

void Join()
{
    if (g_open) {
        const double t0 = QpcUs();
        WaitAll();
        g_open = false;
        AddWait(t0);
    }
    g_cacheValid = false;
}

void ClearSched()
{
    memset(g_sched, 0, sizeof g_sched);
    g_schedCount = 0;
    g_seenFrame = ~0ull;
    g_frameStartUs = 0;
}

Sched* SchedFor(uint8_t* npc, bool insert)
{
    const size_t h = (reinterpret_cast<uintptr_t>(npc) >> 4) * 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < kSched; ++k) {
        Sched& s = g_sched[(h + static_cast<size_t>(k)) & (kSched - 1)];
        if (s.npc == npc) return &s;
        if (!s.npc) {
            if (!insert) return nullptr;
            if (g_schedCount >= kSchedMax) { memset(g_sched, 0, sizeof g_sched); g_schedCount = 0; return SchedFor(npc, true); }
            ++g_schedCount;
            s = {npc, 0, 0, ~0ull};
            return &s;
        }
    }
    return nullptr;
}

void NoteRound(uint8_t* npc, double now, uint64_t frame)
{
    if (frame != g_seenFrame) {
        if (frame == g_seenFrame + 1 && g_frameStartUs > 0) {
            const double dt = now - g_frameStartUs;
            if (dt > 1000.0 && dt < 500000.0) g_frameUs = 0.8 * g_frameUs + 0.2 * dt;
        }
        g_seenFrame = frame;
        g_frameStartUs = now;
    }
    Sched* const s = SchedFor(npc, true);
    if (!s) return;
    if (s->lastUs > 0) {
        const double p = now - s->lastUs;
        if (p > 20000.0 && p < 2000000.0) s->periodUs = s->periodUs > 0 ? 0.7 * s->periodUs + 0.3 * p : p;
    }
    s->lastUs = now;
    s->lastFrame = frame;
}

bool DueThisFrame(uint8_t* npc, double now, uint64_t frame)
{
    const Sched* const s = SchedFor(npc, false);
    return s && s->periodUs > 0 && s->lastFrame != frame && s->lastUs + s->periodUs <= now + g_frameUs;
}

const Range* FindRange(const uint8_t* self)
{
    for (int i = 0; i < g_rangeCount; ++i)
        if (g_ranges[i].self == self) return &g_ranges[i];
    return nullptr;
}

void DiscardBatch()
{
    for (int k = 0; k < g_jobCount; ++k)
        if (!g_jobs[k].used) Inc(g_s.unused);
    g_jobCount = 0;
    g_rangeCount = 0;
    g_batchFrame = ~0ull;
}

struct RoundIn { uint8_t* const* data; int n; const uint8_t* settings; const uint8_t* cls; };

bool AddJobsFor(uint8_t* npc, const RoundIn& in, bool isRoundSelf)
{
    const auto* const sroot = Rd<const uint8_t*>(npc, kRoot);
    if (!sroot || g_rangeCount >= kMaxRanges) return false;
    const auto* const vt = Rd<const uint8_t*>(npc, 0);
    const FovFn fov = g_fov && vt && Rd<const void*>(vt, kFilterSlot) == g_fov ? reinterpret_cast<FovFn>(const_cast<void*>(g_fov)) : nullptr;
    if (g_fov && !fov) { if (isRoundSelf) Inc(g_s.otherFilter); return false; }
    if (g_eye && (!vt || Rd<const void*>(vt, kEyesSlot) != g_eye)) { if (isRoundSelf) Inc(g_s.otherEye); return false; }
    const double sx = Rd<double>(sroot, kLoc), sy = Rd<double>(sroot, kLoc + 8), sz = Rd<double>(sroot, kLoc + 16);
    const float a = Rd<float>(in.settings, kRangeA), b = Rd<float>(in.settings, kRangeB);
    float x6 = a, x1 = a;
    x6 *= g_rangeConst; x1 *= b; x6 *= b; x6 *= x1;
    const double range = static_cast<double>(x6);
    const int begin = g_jobCount;
    for (int i = 0; i < in.n && g_jobCount < kMaxJobs; ++i) {
        uint8_t* const other = in.data[i];
        if (!other || !IsA(other, in.cls) || other == npc) continue;
        const auto* const paired = Rd<const uint8_t*>(other, kPaired);
        if (!paired || !Rd<const void*>(paired, kPairedObj)) continue;
        const auto* const oroot = Rd<const uint8_t*>(other, kRoot);
        if (!oroot) continue;
        const double dx = Rd<double>(oroot, kLoc) - sx, dy = Rd<double>(oroot, kLoc + 8) - sy, dz = Rd<double>(oroot, kLoc + 16) - sz;
        double d = dx * dx; d += dy * dy; d += dz * dz;
        if (!(d < range)) continue;
        if (fov && !fov(npc, other)) { Inc(g_s.outOfView); continue; }
        AddJob(npc, other);
    }
    g_ranges[g_rangeCount++] = {npc, begin, g_jobCount};
    return true;
}

void StartRound(uint8_t* self, const Range& r, bool cross)
{
    g_roundSelf = self;
    g_roundThread = GetCurrentThreadId();
    g_roundBegin = r.begin; g_roundEnd = r.end; g_cursor = r.begin;
    g_roundCross = cross;
}

void Prefetch(uint8_t* self, const uint8_t* list, const uint8_t* settings)
{
    Join();
    g_roundSelf = nullptr;
    g_roundBegin = g_roundEnd = g_cursor = 0;
    g_roundCross = false;
    Inc(g_s.rounds);
    const double now = QpcUs();
    const uint64_t frame = g_frameFn();
    const bool crossOn = g_cross.load(std::memory_order_relaxed);
    if (crossOn != g_crossWas) { g_crossWas = crossOn; if (crossOn) ClearSched(); }
    if (self && crossOn) NoteRound(self, now, frame);
    const bool cross = crossOn && frame != 0 && now - g_frameStartUs < 100000.0;
    if (g_mode.load(std::memory_order_relaxed) == 0 || !self || !list || !settings) { DiscardBatch(); return; }
    if (g_lwiStatic) {
        const uint8_t* const sub = *g_lwiStatic;
        if (sub && Rd<int32_t>(sub, kLwiCount) != 0) {
            DiscardBatch();
            Inc(g_s.lwi);
            if (!g_lwiLogged) {
                g_lwiLogged = true;
                Log("[perclos] the engine lists lightweight-instance managers (%d): rounds run as in the game while it does",
                    Rd<int32_t>(sub, kLwiCount));
            }
            return;
        }
    }
    if (g_installed) NoteVtable(self);
    const bool sameFrame = cross && g_jobCount > 0 && g_batchFrame == frame;
    if (sameFrame) {
        if (const Range* r = FindRange(self)) {
            StartRound(self, *r, true);
            Inc(g_s.crossRounds);
            if (g_cacheInstalled && g_joinInstalled && g_cacheOn.load(std::memory_order_relaxed)) BuildCache(self);
            return;
        }
    } else DiscardBatch();
    RoundIn in{Rd<uint8_t* const*>(list, 0), Rd<int>(list, 8), settings, nullptr};
    if (!in.data || in.n <= 0) return;
    in.cls = g_class();
    if (!in.cls) return;
    const int start = g_jobCount, rangesBefore = g_rangeCount;
    if (!AddJobsFor(self, in, true)) return;
    const Range selfRange = g_ranges[g_rangeCount - 1];
    if (cross)
        for (int i = 0; i < in.n && g_jobCount < kMaxJobs && g_rangeCount < kMaxRanges; ++i) {
            uint8_t* const p = in.data[i];
            if (!p || p == self || !IsA(p, in.cls) || FindRange(p) || !DueThisFrame(p, now, frame)) continue;
            if (AddJobsFor(p, in, false)) Inc(g_s.crossNpcs);
        }
    if (g_jobCount - start < std::max(1, g_min.load(std::memory_order_relaxed))) {
        g_jobCount = start; g_rangeCount = rangesBefore;
        return;
    }
    const double t0 = QpcUs();
    StartRound(self, selfRange, false);
    if (cross) g_batchFrame = frame;
    if (g_cacheInstalled && g_joinInstalled && g_cacheOn.load(std::memory_order_relaxed)) BuildCache(self);
    Dispatch(start);
    Inc(g_s.batches);
    Inc(g_s.jobs, static_cast<uint64_t>(g_jobCount - start));
    if (!cross && g_overlap.load(std::memory_order_relaxed) && g_joinInstalled) {
        g_open = true;
        Inc(g_s.overlapped);
    } else WaitAll();
    AddWait(t0);
}

uint8_t HelperHook(uint8_t* self, uint8_t* other, uint8_t* out, int tries, uint8_t flag)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    const int n = g_roundEnd - g_roundBegin;
    if (mode != 0 && n > 0 && self == g_roundSelf && tries == kTries && flag == kFlag && out && *out == kOutInit &&
        GetCurrentThreadId() == g_roundThread) {
        Job* hit = nullptr;
        for (int k = 0; k < n && !hit; ++k) {
            Job& j = g_jobs[g_roundBegin + (g_cursor - g_roundBegin + k) % n];
            if (!j.used && j.other == other) hit = &j;
        }
        if (hit) {
            hit->used = true;
            g_cursor = g_roundBegin + static_cast<int>((hit - g_jobs) - g_roundBegin + 1) % n;
            if (g_open && hit->state.load(std::memory_order_acquire) == 0) {
                const double t0 = QpcUs();
                WaitJob(*hit);
                AddWait(t0);
            }
            if (mode == 2) {
                const uint8_t r = g_helper(self, other, out, tries, flag);
                const bool differs = r != hit->ret || *out != hit->out;
                Inc(g_s.verified);
                if (differs) Inc(g_s.diff);
                if (g_roundCross) { Inc(g_s.crossVerified); if (differs) Inc(g_s.crossDiff); }
                return r;
            }
            *out = hit->out;
            Inc(g_s.served);
            if (g_roundCross) Inc(g_s.crossServed);
            return hit->ret;
        }
    }
    Inc(g_s.fallback);
    return g_helper(self, other, out, tries, flag);
}

struct Sites {
    uint8_t *round, *settingsCall, *callSite, *helper, *settings, *classFn, *fov, *joinCall, *world;
    uint8_t *selfAttCall, *selfChildCall, *attachedFn, *childFn, *mallocFn;
    uint8_t *eye, *lwiStatic;
    float rangeConst;
};

uint8_t* DiscoverFov(const GameModule& game)
{
    uint8_t* const fn = pat::FindUnique(game.text, kFov);
    if (!fn) return nullptr;
    const uint8_t* const getter = pat::FollowCall(fn + kFovGetterCall);
    if (!getter || !game.text.Contains(getter) || !MatchesAt(getter, ParsePattern(kFovGetter))) return nullptr;
    const uint8_t* const acosFn = pat::FollowCall(fn + kFovAcosCall);
    if (!acosFn || !game.text.Contains(acosFn)) return nullptr;
    return MatchesAt(fn + kFovTail, ParsePattern(kFovTailBytes)) ? fn : nullptr;
}

const char* Discover(const GameModule& game, Sites& s)
{
    s.round = pat::FindUnique(game.text, kRound);
    if (!s.round) return "the perception round's list and settings calls not found exactly once";
    if (!MatchesAt(s.round + kRLoop, ParsePattern(kLoop))) return "the round's loop checks differ";
    if (!MatchesAt(s.round + kRSelfRoot, ParsePattern(kSelfRoot))) return "the NPC's own root load differs";
    if (!MatchesAt(s.round + kRCall, ParsePattern(kCall))) return "the line-of-sight call site differs";
    s.classFn = pat::FollowCall(s.round + kRClassCall);
    if (!s.classFn || pat::FollowCall(s.round + kRLoop + kLClassCall) != s.classFn) return "the loop's class getter is another function";
    s.settingsCall = s.round + kRSettingsCall;
    s.settings = pat::FollowCall(s.settingsCall);
    const uint8_t* const cst = RipTarget(s.round + kRConst, 4, 8);
    if (!game.rdata.Contains(cst) && !game.data.Contains(cst)) return "the range constant is not in the exe's data";
    s.rangeConst = util::ReadUnaligned<float>(cst);
    s.callSite = s.round + kRCall + kCCall;
    s.helper = pat::FollowCall(s.callSite);
    if (!s.helper || !game.text.Contains(s.helper) || !MatchesAt(s.helper, ParsePattern(kHelper))) return "the line-of-sight helper differs";
    if (!s.settings || !game.text.Contains(s.settings) || !game.text.Contains(s.classFn)) return "a getter is outside the exe's code";

    uint8_t* getActor = nullptr;
    for (const size_t off : kHGetActorCalls) {
        uint8_t* const t = pat::FollowCall(s.helper + off);
        if (!t) return "the helper's hit-actor calls differ";
        if (getActor && t != getActor) return "the helper's hit-actor calls reach different functions";
        getActor = t;
    }
    if (!game.text.Contains(getActor) || !MatchesAt(getActor, ParsePattern(kGetActor))) return "the hit's actor getter differs";
    uint8_t* const lwiGet = pat::FollowCall(getActor + kGaSubsystemCall);
    uint8_t* const lwiFetch = pat::FollowRelJmp(getActor + kGaFetchJmp);
    if (!lwiGet || !game.text.Contains(lwiGet) || !MatchesAt(lwiGet, ParsePattern(kLwiGet)) ||
        !lwiFetch || !game.text.Contains(lwiFetch) || !MatchesAt(lwiFetch, ParsePattern(kLwiFetch)))
        return "the lightweight-instance subsystem's getter or actor fetch differs";
    uint8_t* const lwiStatic = RipTarget(lwiGet + kLgStatic, 3, 7);
    if (lwiStatic != RipTarget(lwiGet + kLgStatic2, 3, 8) || !game.data.Contains(lwiStatic))
        return "the lightweight-instance subsystem's static differs";
    uint8_t* const lwiFind = pat::FollowCall(lwiFetch + kLfFindCall);
    if (!lwiFind || !game.text.Contains(lwiFind) || !MatchesAt(lwiFind + kLwiFindListAt, ParsePattern(kLwiFindList)))
        return "the lightweight-instance manager lookup differs";
    s.lwiStatic = lwiStatic;
    if (!MatchesAt(s.helper + kHEyeCall, ParsePattern(kEyeCall))) return "the helper's eye-point call differs";
    s.eye = pat::FindUnique(game.text, kEye);
    if (!s.eye) return "the NPC eye point not found exactly once";
    s.fov = DiscoverFov(game);

    uint8_t* const join = s.round + kRJoin;
    if (MatchesAt(join, ParsePattern(kJoin)) && RipTarget(s.round + kREmptyJump, 2, 6) == join) {
        s.joinCall = join + kJCall;
        s.world = pat::FollowCall(s.joinCall);
        if (!s.world || !game.text.Contains(s.world)) s.joinCall = s.world = nullptr;
    }
    uint8_t* const g = s.helper + kHGather;
    if (MatchesAt(g, ParsePattern(kGather))) {
        uint8_t* const att = pat::FollowCall(g + kGSelfAtt);
        uint8_t* const child = pat::FollowCall(g + kGSelfChild);
        const auto mallocs = FindAllCallable(game.text, ParsePattern(kMalloc), "FMemory::Malloc", kMallocG1);
        bool sameG = !mallocs.empty();
        for (uint8_t* m : mallocs)
            sameG = sameG && RipTarget(m + kMallocG1, 3, 7) == RipTarget(mallocs[0] + kMallocG1, 3, 7) &&
                    RipTarget(m + kMallocG2, 3, 7) == RipTarget(mallocs[0] + kMallocG1, 3, 7);
        if (att && child && att == pat::FollowCall(g + kGOtherAtt) && child == pat::FollowCall(g + kGOtherChild) &&
            game.text.Contains(att) && game.text.Contains(child) && sameG) {
            s.selfAttCall = g + kGSelfAtt; s.selfChildCall = g + kGSelfChild;
            s.attachedFn = att; s.childFn = child; s.mallocFn = mallocs[0];
        }
    }
    return nullptr;
}

const char* ModeText(int mode)
{
    return mode == 1 ? "a perception round's line-of-sight checks are precomputed on helper threads and served in the game's order"
         : mode == 2 ? "verify: the game's line-of-sight helper also runs and is compared with the precomputed answer"
                     : "every line-of-sight check runs on the game thread, as in the game";
}

}  // namespace

bool InstallPerceptionLosPrefetch(bool beforeGameCode, int threads, bool ignoreCache)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[perclos] PerceptionLosPrefetch: only installed when the game starts (loaded late here): not installed");
        return false;
    }
    const GameModule& game = Game();
    Sites s{};
    if (const char* why = Discover(game, s)) {
        Log("[perclos] %s: PerceptionLosPrefetch not installed", why);
        return false;
    }
    uint8_t* const region = AllocNearGame(192);
    if (!region) { Log("[perclos] no memory near the game's code: PerceptionLosPrefetch not installed"); return false; }

    x64::Emitter em(region, 192);
    uint8_t* const roundStub = em.cursor();
    em.bytes({0x48, 0x83, 0xEC, 0x28})
        .movRax(reinterpret_cast<uint64_t>(s.settings))
        .bytes({0xFF, 0xD0, 0x48, 0x89, 0x44, 0x24, 0x20, 0x48, 0x8B, 0xCF, 0x48, 0x8D, 0x94, 0x24, 0x90, 0x00, 0x00, 0x00, 0x4C, 0x8B, 0xC0})
        .movRax(reinterpret_cast<uint64_t>(&Prefetch))
        .bytes({0xFF, 0xD0, 0x48, 0x8B, 0x44, 0x24, 0x20, 0x48, 0x83, 0xC4, 0x28, 0xC3});
    em.alignCC(16);
    uint8_t* const jmp = em.cursor();
    em.jmpAbs(reinterpret_cast<const void*>(&HelperHook));

    uint8_t* joinStub = nullptr;
    if (s.joinCall) {
        em.alignCC(16);
        joinStub = em.cursor();
        em.bytes({0x51, 0x48, 0x83, 0xEC, 0x20})
            .movRax(reinterpret_cast<uint64_t>(&Join))
            .bytes({0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x20, 0x59})
            .movRax(reinterpret_cast<uint64_t>(s.world))
            .bytes({0xFF, 0xE0});
    }
    uint8_t *attJmp = nullptr, *childJmp = nullptr;
    if (s.selfAttCall) {
        em.alignCC(16); attJmp = em.cursor(); em.jmpAbs(reinterpret_cast<const void*>(&AttachedHook));
        em.alignCC(16); childJmp = em.cursor(); em.jmpAbs(reinterpret_cast<const void*>(&ChildHook));
    }

    rollback::PatchSite coreSites[2]{};
    if (!em.ok() || !npc::MakeRel5Patch(s.callSite, 0xE8, jmp, &coreSites[0]) ||
        !npc::MakeRel5Patch(s.settingsCall, 0xE8, roundStub, &coreSites[1])) {
        FreeOwnCode(region);
        Log("[perclos] stubs out of reach: PerceptionLosPrefetch not installed");
        return false;
    }
    rollback::PatchSite joinSite{};
    const bool joinReady = s.joinCall && joinStub && npc::MakeRel5Patch(s.joinCall, 0xE8, joinStub, &joinSite);
    rollback::PatchSite cacheSites[2]{};
    const bool cacheReady = joinReady && s.selfAttCall && ignoreCache &&
                            npc::MakeRel5Patch(s.selfAttCall, 0xE8, attJmp, &cacheSites[0]) &&
                            npc::MakeRel5Patch(s.selfChildCall, 0xE8, childJmp, &cacheSites[1]);
    if (!rollback::SealExecMemoryOrFree(region, 192, "perclos")) {
        Log("[perclos] could not make the stubs executable: PerceptionLosPrefetch not installed");
        return false;
    }
    g_helper = reinterpret_cast<HelperFn>(s.helper);
    g_class = reinterpret_cast<ClassFn>(s.classFn);
    g_rangeConst = s.rangeConst;
    g_fov = s.fov;
    g_eye = s.eye;
    g_lwiStatic = reinterpret_cast<uint8_t* const*>(s.lwiStatic);
    g_threads = std::clamp(threads, 0, 8);

    const rollback::RollbackOutcome coreRo = rollback::ApplyPatchTransaction(
        coreSites, region, {}, /*liveExposed=*/!beforeGameCode, "perclos");
    if (!coreRo.applied) {
        if (coreRo.canClearOriginals) {
            g_helper = nullptr; g_class = nullptr; g_fov = nullptr; g_eye = nullptr; g_lwiStatic = nullptr;
        }
        Log("[perclos] could not patch %s: PerceptionLosPrefetch not installed",
            coreRo.failedSite == 0 ? "the line-of-sight call" : "the round's settings call");
        return false;
    }
    if (joinReady && rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&joinSite, 1), nullptr, {},
                                                     /*liveExposed=*/!beforeGameCode, "perclos").applied) {
        g_joinInstalled = true;
    } else {
        Log("[perclos] the round's exit %s: PerceptionLosPrefetchOverlap stays off",
            s.joinCall ? "could not be patched" : "differs");
    }
    if (g_joinInstalled && s.selfAttCall && ignoreCache) {
        if (!cacheReady) {
            Log("[perclos] could not patch the helper's gathers: PerceptionLosIgnoreCache stays off");
        } else {
            g_attached = reinterpret_cast<AttachedFn>(s.attachedFn);
            g_child = reinterpret_cast<ChildFn>(s.childFn);
            g_malloc = reinterpret_cast<MallocFn>(s.mallocFn);
            const rollback::RollbackOutcome cacheRo = rollback::ApplyPatchTransaction(
                cacheSites, nullptr, {}, /*liveExposed=*/!beforeGameCode, "perclos");
            if (cacheRo.applied) {
                g_cacheInstalled = true;
            } else {
                if (cacheRo.canClearOriginals) { g_attached = nullptr; g_child = nullptr; g_malloc = nullptr; }
                Log("[perclos] could not patch the helper's gathers: PerceptionLosIgnoreCache stays off");
            }
        }
    } else if (ignoreCache && !s.selfAttCall) {
        Log("[perclos] the helper's gathers differ: PerceptionLosIgnoreCache stays off");
    }
    g_installed = true;
    Log("[perclos] perception round exe+0x%X (settings call exe+0x%X), line-of-sight call exe+0x%X -> helper exe+0x%X hooked; "
        "range constant %g; field-of-view filter %s exe+0x%X; eye point exe+0x%X; lightweight-instance guard exe+0x%X; round-end "
        "join %s; ignore-list cache %s; %d helper threads (on first use); live",
        static_cast<unsigned>(npc::RvaOf(game, s.round)), static_cast<unsigned>(npc::RvaOf(game, s.settingsCall)),
        static_cast<unsigned>(npc::RvaOf(game, s.callSite)), static_cast<unsigned>(npc::RvaOf(game, s.helper)),
        static_cast<double>(s.rangeConst),
        s.fov ? "found at" : "not found (every pawn in range is precomputed); expected at",
        s.fov ? static_cast<unsigned>(npc::RvaOf(game, s.fov)) : 0x485A900u,
        static_cast<unsigned>(npc::RvaOf(game, s.eye)), static_cast<unsigned>(npc::RvaOf(game, s.lwiStatic)),
        g_joinInstalled ? "hooked" : "not hooked", g_cacheInstalled ? "hooked" : "not hooked", g_threads);
    g_statFrame = NpcPacingFrame();
    return true;
}

void SetPerceptionLosPrefetch(int mode, int minJobs, bool helpersAllowed, bool overlap, bool ignoreCache, bool crossRound)
{
    if (!g_installed) return;
    if (g_cross.load() != crossRound) {
        g_cross = crossRound;
        Log("[perclos] PerceptionLosCrossRound=%d (experimental: the first round of a frame also precomputes the NPCs expected later "
            "in it)", crossRound ? 1 : 0);
    }
    if ((g_cacheOn.load() != 0) != ignoreCache) {
        g_cacheOn = ignoreCache ? 1 : 0;
        Log("[perclos] PerceptionLosIgnoreCache=%d%s", ignoreCache ? 1 : 0, ignoreCache && !g_cacheInstalled ? " (not hooked: stays off)" : "");
    }
    mode = mode == 1 ? 1 : mode == 2 ? 2 : 0;
    if (!helpersAllowed) mode = 0;
    g_min = std::clamp(minJobs, 1, kMaxJobs);
    if (g_overlap.load() != overlap) {
        g_overlap = overlap;
        Log("[perclos] PerceptionLosPrefetchOverlap=%d%s", overlap ? 1 : 0, overlap && !g_joinInstalled ? " (no round-end join: stays off)" : "");
    }
    if (g_mode.load() == mode) return;
    g_mode = mode;
    Log("[perclos] PerceptionLosPrefetch=%d: %s%s", mode, ModeText(mode), helpersAllowed ? "" : " (ParallelHelpersAllowed: no)");
}

void LogPerceptionLosPrefetchStats()
{
    if (!g_installed) return;
    const uint64_t frame = NpcPacingFrame();
    const double frames = static_cast<double>(frame - g_statFrame);
    g_statFrame = frame;
    const uint64_t rounds = g_s.rounds.exchange(0), batches = g_s.batches.exchange(0), jobs = g_s.jobs.exchange(0),
                   served = g_s.served.exchange(0), verified = g_s.verified.exchange(0), diff = g_s.diff.exchange(0),
                   fallback = g_s.fallback.exchange(0), unused = g_s.unused.exchange(0), wallUs = g_s.wallUs.exchange(0),
                   maxWallUs = g_s.maxWallUs.exchange(0), outOfView = g_s.outOfView.exchange(0),
                   otherFilter = g_s.otherFilter.exchange(0), overlapped = g_s.overlapped.exchange(0),
                   lwi = g_s.lwi.exchange(0), otherEye = g_s.otherEye.exchange(0);
    const uint64_t cacheRounds = g_s.cacheRounds.exchange(0), cacheUs = g_s.cacheUs.exchange(0),
                   cacheServed = g_s.cacheServed.exchange(0), cacheVerified = g_s.cacheVerified.exchange(0),
                   cacheDiff = g_s.cacheDiff.exchange(0);
    if (cacheRounds)
        Log("[perclos] ignore-list cache: %llu rounds (the NPC's two gathers took %.2f us per round on the game thread), %llu gathers "
            "served from it, %llu verified (%llu different)",
            static_cast<unsigned long long>(cacheRounds), static_cast<double>(cacheUs) / static_cast<double>(cacheRounds),
            static_cast<unsigned long long>(cacheServed), static_cast<unsigned long long>(cacheVerified),
            static_cast<unsigned long long>(cacheDiff));
    const uint64_t crossNpcs = g_s.crossNpcs.exchange(0), crossRounds = g_s.crossRounds.exchange(0),
                   crossServed = g_s.crossServed.exchange(0), crossVerified = g_s.crossVerified.exchange(0),
                   crossDiff = g_s.crossDiff.exchange(0);
    if (crossNpcs || crossRounds)
        Log("[perclos] cross-round: %llu NPCs precomputed ahead (frame estimate %.1f ms), %llu rounds took their checks from an earlier "
            "round's batch: %llu served, %llu verified (%llu different)",
            static_cast<unsigned long long>(crossNpcs), g_frameUs / 1000.0, static_cast<unsigned long long>(crossRounds),
            static_cast<unsigned long long>(crossServed), static_cast<unsigned long long>(crossVerified),
            static_cast<unsigned long long>(crossDiff));
    if (!rounds) return;
    Log("[perclos] since last report (%.0f frames): %llu perception rounds (%llu with another filter, %llu another eye point, %llu "
        "with lightweight-instance managers: as in the game), %llu batched (%llu overlapped with the loop) "
        "(%llu checks precomputed, %llu pawns out of view skipped, %.1f per batch, game thread blocked %.2f ms in total, max %.3f ms), "
        "%llu served, %llu verified (%llu different), %llu ran as in the game, %llu precomputed but not asked (PerceptionLosPrefetch=%d)",
        frames, static_cast<unsigned long long>(rounds), static_cast<unsigned long long>(otherFilter),
        static_cast<unsigned long long>(otherEye), static_cast<unsigned long long>(lwi), static_cast<unsigned long long>(batches),
        static_cast<unsigned long long>(overlapped), static_cast<unsigned long long>(jobs),
        static_cast<unsigned long long>(outOfView),
        batches ? static_cast<double>(jobs) / static_cast<double>(batches) : 0.0, static_cast<double>(wallUs) / 1000.0,
        static_cast<double>(maxWallUs) / 1000.0, static_cast<unsigned long long>(served),
        static_cast<unsigned long long>(verified), static_cast<unsigned long long>(diff),
        static_cast<unsigned long long>(fallback), static_cast<unsigned long long>(unused), g_mode.load());
}

#ifdef OPF_SELFTEST
const char* PerceptionLosTestDiscover(const GameModule& game, uint32_t* round, uint32_t* callSite, uint32_t* helper, uint32_t* fov)
{
    Sites s{};
    const char* why = Discover(game, s);
    if (!why) {
        if (round) *round = static_cast<uint32_t>(npc::RvaOf(game, s.round));
        if (callSite) *callSite = static_cast<uint32_t>(npc::RvaOf(game, s.callSite));
        if (helper) *helper = static_cast<uint32_t>(npc::RvaOf(game, s.helper));
        if (fov) *fov = static_cast<uint32_t>(npc::RvaOf(game, s.fov));
    }
    return why;
}
void PerceptionLosTestSetup(void* fakeHelper, void* fakeClass, void* fakeFov, float rangeConst, int mode, int minJobs, int threads)
{
    g_helper = reinterpret_cast<HelperFn>(fakeHelper);
    g_class = reinterpret_cast<ClassFn>(fakeClass);
    g_fov = fakeFov;
    g_rangeConst = rangeConst;
    g_mode = mode;
    g_min = minJobs;
    g_threads = threads;
}
void PerceptionLosTestPrefetch(uint8_t* self, const uint8_t* list, const uint8_t* settings) { Prefetch(self, list, settings); }
uint8_t PerceptionLosTestCall(uint8_t* self, uint8_t* other, uint8_t* out, int tries, uint8_t flag)
{
    return HelperHook(self, other, out, tries, flag);
}
void PerceptionLosTestCounts(uint64_t* served, uint64_t* verified, uint64_t* diff, uint64_t* fallback, uint64_t* jobs)
{
    if (served) *served = g_s.served.load();
    if (verified) *verified = g_s.verified.load();
    if (diff) *diff = g_s.diff.load();
    if (fallback) *fallback = g_s.fallback.load();
    if (jobs) *jobs = g_s.jobs.load();
}
void PerceptionLosTestGuardSites(const GameModule& game, uint32_t* eye, uint32_t* lwiStatic)
{
    Sites s{};
    *eye = *lwiStatic = 0;
    if (Discover(game, s)) return;
    *eye = static_cast<uint32_t>(npc::RvaOf(game, s.eye));
    *lwiStatic = static_cast<uint32_t>(npc::RvaOf(game, s.lwiStatic));
}
void PerceptionLosTestSetLwi(void* fakeStatic) { g_lwiStatic = static_cast<uint8_t* const*>(fakeStatic); }
void PerceptionLosTestSetEye(const void* fakeEye) { g_eye = fakeEye; }
uint64_t PerceptionLosTestOtherEyeRounds() { return g_s.otherEye.load(); }
uint64_t PerceptionLosTestLwiRounds() { return g_s.lwi.load(); }
uint32_t PerceptionLosTestJoinSite(const GameModule& game)
{
    Sites s{};
    return (Discover(game, s) || !s.joinCall) ? 0u : static_cast<uint32_t>(npc::RvaOf(game, s.joinCall));
}
void PerceptionLosTestGatherSites(const GameModule& game, uint32_t* att, uint32_t* child)
{
    Sites s{};
    *att = *child = 0;
    if (Discover(game, s) || !s.selfAttCall) return;
    *att = static_cast<uint32_t>(npc::RvaOf(game, s.selfAttCall));
    *child = static_cast<uint32_t>(npc::RvaOf(game, s.selfChildCall));
}
void PerceptionLosTestSetCache(void* fakeAttached, void* fakeChild, void* fakeMalloc, bool on)
{
    g_attached = reinterpret_cast<AttachedFn>(fakeAttached);
    g_child = reinterpret_cast<ChildFn>(fakeChild);
    g_malloc = reinterpret_cast<MallocFn>(fakeMalloc);
    g_cacheInstalled = on;
    g_cacheOn = on ? 1 : 0;
}
void PerceptionLosTestGather(uint8_t* actor, void* out, bool child)
{
    if (child) ChildHook(actor, static_cast<TArr*>(out), 1, 0);
    else AttachedHook(actor, static_cast<TArr*>(out), 1);
}
void PerceptionLosTestCacheCounts(uint64_t* served, uint64_t* verified, uint64_t* diff)
{
    *served = g_s.cacheServed.load();
    *verified = g_s.cacheVerified.load();
    *diff = g_s.cacheDiff.load();
}
void PerceptionLosTestSetOverlap(bool on) { g_overlap = on; g_joinInstalled = on; }
void PerceptionLosTestSetCross(bool on, uint64_t (*frameFn)())
{
    g_cross = on;
    g_frameFn = frameFn ? frameFn : &NpcPacingFrame;
    ClearSched();
    g_crossWas = on;
    g_frameUs = 16667.0;
}
int PerceptionLosTestSchedCount() { return g_schedCount; }
void PerceptionLosTestFlipCross(bool on) { g_cross = on; }
void PerceptionLosTestCrossCounts(uint64_t* npcs, uint64_t* rounds, uint64_t* served)
{
    *npcs = g_s.crossNpcs.load();
    *rounds = g_s.crossRounds.load();
    *served = g_s.crossServed.load();
}
bool PerceptionLosTestJoin()
{
    const bool wasOpen = g_open;
    Join();
    return wasOpen;
}
#endif

}  // namespace opf
