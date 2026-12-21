// Diagnostic HitchLedger ([Fixes] HitchLedger=0 default, HitchLedgerMs=25): records every slow game-thread
// frame and 10 s summaries into OblivionPerfFix-ledger.csv with phase/tick-group/sync/grid/PSO/GPU attribution.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>

namespace opf {
namespace {

constexpr char kTgEntry[] =
    "40 53 55 56 57 41 54 41 55 41 56 48 81 EC A0 00 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 90 00 00 00 41 0F B6 E8 "
    "4C 63 E2 4C 8B E9 E8";
constexpr size_t kTgPrologue = 5, kGridPrologue = 5, kSyncCallAt = 0x14, kPsoTasksInsn = 0x0B, kPsoTimeInsn = 0x1C, kPsoGetterFlag = 0x0F;
constexpr char kGridEntry[] =
    "44 88 44 24 18 53 56 57 41 56 48 83 EC 58 48 8B F9 45 0F B6 F0 48 8B 89 ?? ?? 00 00 48 8B F2 48 85 C9 74";
constexpr char kSyncCall[] = "48 8B 05 ?? ?? ?? ?? 48 8D 0D ?? ?? ?? ?? 83 38 00 0F 95 C2 E8";
constexpr char kSyncFn[] =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 48 8B D9 0F B6 FA 48 63 49 20 B2 01 48 C1 E1 04 48 03 CB E8";
constexpr char kPsoCounters[] =
    "48 8D 4C 24 ?? FF 15 ?? ?? ?? ?? F0 48 FF 05 ?? ?? ?? ?? 48 8B 4C 24 ?? 48 2B 4D ?? F0 48 01 0D";
constexpr char kPsoGetter[] = "48 8B 05 ?? ?? ?? ?? 48 85 C0 74 09 0F B6 80 ?? ?? 00 00 90 C3 C3";
constexpr char kBlockTillLevel[] =
    "49 8B 8F C0 02 00 00 F6 81 3C 01 00 00 40 74 20 48 8B D1 49 8B CC E8 ?? ?? ?? ?? 49 8B 87 C0 02 00 00 80 A0 3C 01 00 00 BF";
constexpr size_t kBlockTillLevelCallOff = 0x16, kCondGcPrologue = 11, kForceGcPrologue = 6;
constexpr char kCondGcEntry[] = "4C 8B DC 56 48 81 EC E0 00 00 00 48 8B 81 50 0D 00 00 48 8B F1 48 39 05 ?? ?? ?? ?? 0F 84";
constexpr char kForceGcEntry[] = "48 89 5C 24 08 57 48 83 EC 20 48 8B 01 0F B6 FA 33 D2 48 8B D9 FF 90 A0 03 00 00 80 BB 5C 0D 00 00 00";
constexpr char kOldEngGate1[] = "48 8B 05 ?? ?? ?? ?? 80 B8 1B 01 00 00 00 0F 85 ?? ?? ?? ?? E8 ?? ?? ?? ?? 0F B6 C8 E8";
constexpr char kOldEngGate2[] =
    "E8 ?? ?? ?? ?? 84 C0 0F 85 ?? ?? ?? ?? 48 8B 15 ?? ?? ?? ?? 44 38 BA 68 0B 00 00 0F 85 ?? ?? ?? ?? 48 83 C2 64 41 B0 01 48 8B 0D ?? ?? ?? ?? E8";

constexpr int kGroups = 8, kBins = 6;
constexpr size_t kRing = 1024, kProbeRing = 128;
constexpr uint64_t kSummaryUs = 10000000;
constexpr long kMaxFileBytes = 48L << 20;
constexpr uint32_t kSat16 = 65535;
constexpr uint32_t kBinEdgeUs[kBins - 1] = {16667, 25000, 33333, 50000, 100000};

using TgFn = void (*)(void* sequencer, int group, uint8_t block);
using SyncFn = void (*)(void* self, uint8_t lag);
using GridFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t);
using BlockStreamFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t);
using CondGcFn = void (*)(void* engine);
using ForceGcFn = void (*)(void* engine, uint8_t fullPurge);

enum StateClass { kPlay, kMenu, kLoading, kOther, kStates };
constexpr const char* kStateName[kStates] = {"play", "menu", "loading", "other"};
enum Flag : uint32_t { kHasPre = 1, kHasPost = 2, kFade = 4, kGrid = 8, kUnfocused = 16, kTravel = 32, kPsoActive = 64 };

struct Summary {
    uint32_t n[kStates], hist[kStates][kBins], slowN[kStates];
    uint64_t us[kStates], slowExcessUs[kStates], unfocusedPlayUs, frames;
};
struct Record {
    uint32_t kind, flags;
    uint64_t frame, endUs;
    uint32_t periodUs, sleepUs, preUs, actorUs, postUs, syncUs, tgUs[kGroups];
    uint32_t pairUs, flowUs, unitUs, units, gridUs, gridN, bodiesUs, fadeUs;
    int32_t gpuUs, gcUs, psoTasks, psoUs, named, mode;
    uint32_t sinceChange, sinceFade, capUs, state;
    float px, py, pz;
    Summary sum;
    uint32_t dropped;
};
struct FrameAcc {
    uint64_t startUs = 0, preTs = 0, postTs = 0, sleepTs = 0, syncUs = 0, fadeUs = 0;
    uint32_t tg[kGroups] = {};
    bool fade = false;
};
struct Sites {
    uint8_t *tg = nullptr, *syncCall = nullptr, *sync = nullptr, *grid = nullptr, *region = nullptr;
    volatile int64_t *psoTasks = nullptr, *psoTime = nullptr;
    uint8_t* const* psoSingleton = nullptr;
    uint32_t psoFlag = 0;
    const volatile uint32_t* gpu = nullptr;
    uint8_t* const *tesGlobal = nullptr, *const *playerGlobal = nullptr, *const *imGlobal = nullptr;
} st;

TgFn g_tgOrig = nullptr;
SyncFn g_syncOrig = nullptr;
GridFn g_gridOrig = nullptr;
BlockStreamFn g_blockStreamOrig = nullptr;
CondGcFn g_condGcOrig = nullptr;
ForceGcFn g_forceGcOrig = nullptr;
const uint8_t* g_gameBase = nullptr;
std::atomic<uint64_t> g_gridCumN{0}, g_gridUs{0}, g_gridN{0}, g_head{0}, g_tail{0};
struct ProbeEvt { uint32_t kind; uint64_t frame, endUs, durUs, a, b; } g_probeRing[kProbeRing]{};
uint64_t g_probeHead = 0, g_probeTail = 0;
SRWLOCK g_probeLock = SRWLOCK_INIT;

bool g_installed = false, g_pacing = false, g_wasOn = false, g_fileFull = false, g_fileFailed = false, g_noFramesLogged = false;
std::atomic<bool> g_on{false}, g_focused{true};
std::atomic<uint32_t> g_thresholdUs{25000}, g_dropped{0}, g_fsFrames{0}, g_fsMaxUs{0};
std::atomic<DWORD> g_gtId{0};
double g_cycleUs = 0;
std::wstring g_path;
#ifdef OPF_SELFTEST
uint64_t (*g_testClock)() = nullptr;
#endif

FrameAcc f;
int g_tgDepth = 0, g_lastState = -1;
uint64_t g_frames = 0, g_lastBodies = 0, g_summaryStart = 0, g_written = 0, g_fsLastUs = 0;
LedgerPacing g_lastPacing{};
int64_t g_lastPsoTasks = 0, g_lastPsoTime = 0;
uint32_t g_sinceChange = kSat16, g_sinceFade = kSat16;
Summary g_sum{};
Record g_ring[kRing];
FILE* g_file = nullptr;
long g_fileBytes = 0;

uint64_t Us()
{
#ifdef OPF_SELFTEST
    if (g_testClock) return g_testClock();
#endif
    return util::NowUs();
}
bool OnGt() { return GetCurrentThreadId() == g_gtId.load(std::memory_order_relaxed); }
uint32_t U32(uint64_t v) { return v > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(v); }
double Ms(uint64_t us) { return static_cast<double>(us) / 1000.0; }
double MsI(int32_t us) { return us < 0 ? -1.0 : us / 1000.0; }

void PushProbe(uint32_t kind, uint64_t frame, uint64_t endUs, uint64_t durUs, uint64_t a, uint64_t b)
{
    AcquireSRWLockExclusive(&g_probeLock);
    g_probeRing[g_probeHead++ % kProbeRing] = {kind, frame, endUs, durUs, a, b};
    ReleaseSRWLockExclusive(&g_probeLock);
}

void Push(const Record& r)
{
    const uint64_t h = g_head.load(std::memory_order_relaxed);
    if (h - g_tail.load(std::memory_order_acquire) >= kRing) { g_dropped.fetch_add(1, std::memory_order_relaxed); return; }
    g_ring[h % kRing] = r;
    g_head.store(h + 1, std::memory_order_release);
}

void TgHook(void* sequencer, int group, uint8_t block)
{
    if (!g_on.load(std::memory_order_relaxed) || g_tgDepth || !OnGt()) { g_tgOrig(sequencer, group, block); return; }
    ++g_tgDepth;
    TickSplitGroup(group, true);
    const uint64_t t0 = Us();
    g_tgOrig(sequencer, group, block);
    const uint64_t dt = Us() - t0;
    --g_tgDepth;
    TickSplitGroup(group, false);
    if (g_on.load(std::memory_order_relaxed) && g_tgDepth == 0 && group >= 0 && group < kGroups) f.tg[group] += U32(dt);
}

void SyncHook(void* self, uint8_t lag)
{
    if (!g_on.load(std::memory_order_relaxed) || !OnGt()) { g_syncOrig(self, lag); return; }
    const uint64_t t0 = Us();
    g_syncOrig(self, lag);
    f.syncUs += Us() - t0;
}

uint64_t GridHook(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    if (!g_on.load(std::memory_order_relaxed)) return g_gridOrig(a, b, c, d);
    const uint64_t t0 = Us();
    const uint64_t r = g_gridOrig(a, b, c, d);
    g_gridUs.fetch_add(Us() - t0, std::memory_order_relaxed);
    g_gridN.fetch_add(1, std::memory_order_relaxed);
    g_gridCumN.fetch_add(1, std::memory_order_relaxed);
    return r;
}

uint64_t BlockStreamHook(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    if (!g_on.load(std::memory_order_relaxed)) return g_blockStreamOrig(a, b, c, d);
    const uint64_t t0 = Us(), r = g_blockStreamOrig(a, b, c, d), t1 = Us();
    if (t1 - t0 >= 1000) PushProbe(1, g_frames, t1, t1 - t0, 0, 0);
    return r;
}

void CondGcHook(void* engine)
{
    if (!g_on.load(std::memory_order_relaxed) || !OnGt()) { g_condGcOrig(engine); return; }
    const uint8_t fullBefore = engine ? *(static_cast<const uint8_t*>(engine) + 0xD5C) : 0;
    const uint64_t t0 = Us();
    g_condGcOrig(engine);
    const uint64_t t1 = Us();
    const uint8_t fullAfter = engine ? *(static_cast<const uint8_t*>(engine) + 0xD5C) : 0;
    if (t1 - t0 >= 5000) PushProbe(2, g_frames, t1, t1 - t0, fullBefore, fullAfter);
}

void ForceGcHook(void* engine, uint8_t fullPurge)
{
    if (g_on.load(std::memory_order_relaxed)) {
        const auto* const ret = static_cast<const uint8_t*>(_ReturnAddress());
        const uint64_t rva = (g_gameBase && ret >= g_gameBase) ? static_cast<uint64_t>(ret - g_gameBase) : 0ull;
        PushProbe(3, g_frames, Us(), 0, fullPurge, rva);
    }
    g_forceGcOrig(engine, fullPurge);
}

rollback::PatchSite MakeJmpSite(uint8_t* fn, size_t n, uint8_t* target)
{
    if (!util::FitsRel32(fn + 5, target) || n < 5 || n > 16) return {};
    uint8_t jmp[16];
    memset(jmp, 0x90, sizeof jmp);
    jmp[0] = 0xE9;
    util::WriteUnaligned<int32_t>(jmp + 1, static_cast<int32_t>(target - (fn + 5)));
    return rollback::PatchSite::MakeCode(fn, jmp, n);
}

rollback::PatchSite MakeCallRel32Site(uint8_t* call, uint8_t* target)
{
    if (!util::FitsRel32(call + 5, target)) return {};
    const auto rel32 = static_cast<int32_t>(target - (call + 5));
    return rollback::PatchSite::MakeCode(call + 1, &rel32, 4);
}

uint8_t* Trampoline(uint8_t* fn, size_t n, void* hook, uint8_t* slot)
{
    x64::Emitter em(slot, 64);
    em.bytes(fn, n).jmpAbs(fn + n).alignCC(32).jmpAbs(hook);
    return slot;
}

uint8_t* FindOne(const GameModule& game, const char* pattern, const char* what)
{
    const auto hits = FindAll(game.text, ParsePattern(pattern));
    if (hits.size() == 1) return hits[0];
    Log("[ledger] %s %s: its column is -1", what, hits.empty() ? "not found" : "ambiguous");
    return nullptr;
}

bool ReadOldEngGates(int* tes11B, int* playerB68, int* im30, int* im10)
{
    *tes11B = *playerB68 = *im30 = *im10 = -1;
    __try {
        if (st.tesGlobal && *st.tesGlobal) *tes11B = (*st.tesGlobal)[0x11B];
        if (st.playerGlobal && *st.playerGlobal) *playerB68 = (*st.playerGlobal)[0xB68];
        if (st.imGlobal && *st.imGlobal) {
            *im30 = *reinterpret_cast<const uint64_t*>(*st.imGlobal + 0x30) != 0 ? 1 : 0;
            *im10 = (*st.imGlobal)[0x10];
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void FindPso(const GameModule& game)
{
    if (uint8_t* const c = FindOne(game, kPsoCounters, "the shader pipeline cache's precompile counters")) {
        uint8_t *const tasks = RipTarget(c + kPsoTasksInsn, 4, 8), *const time = RipTarget(c + kPsoTimeInsn, 4, 8);
        if (game.data.Contains(tasks) && game.data.Contains(time) && ((reinterpret_cast<uintptr_t>(tasks) | reinterpret_cast<uintptr_t>(time)) & 7) == 0) {
            st.psoTasks = reinterpret_cast<volatile int64_t*>(tasks);
            st.psoTime = reinterpret_cast<volatile int64_t*>(time);
        } else Log("[ledger] the precompile counters are not in the game's data: pso columns -1");
    }
    if (uint8_t* const g = FindOne(game, kPsoGetter, "the shader pipeline cache's precompiling flag")) {
        uint8_t* const single = RipTarget(g, 3, 7);
        const uint32_t flag = util::ReadUnaligned<uint32_t>(g + kPsoGetterFlag);
        if (game.data.Contains(single) && flag < 0x1000) { st.psoSingleton = reinterpret_cast<uint8_t* const*>(single); st.psoFlag = flag; }
    }
}

int32_t PsoActive()
{
    if (!st.psoSingleton) return -1;
    __try {
        const uint8_t* const s = *st.psoSingleton;
        return s ? (s[st.psoFlag] ? 1 : 0) : 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return -1;
    }
}

int StateOf(int32_t named, int32_t mode, bool travel, bool known)
{
    if (travel) return kLoading;
    if (!known) return kOther;
    if (named > 0) return kMenu;
    return mode == 1 ? kLoading : mode == 0 ? kPlay : kOther;
}

void FlushSummary(uint64_t now)
{
    Record r{};
    r.kind = 2; r.frame = g_frames; r.endUs = now; r.sum = g_sum;
    r.dropped = g_dropped.exchange(0, std::memory_order_relaxed);
    Push(r);
    g_sum = {}; g_summaryStart = now;
}

constexpr char kFrameColumns[] =
    "F,frame,end_ms,period_ms,sleep_ms,pre_ms,actor_ms,post_ms,sync_ms,tg0_ms,tg1_ms,tg2_ms,tg3_ms,tg4_ms,tg5_ms,tg6_ms,tg7_ms,"
    "pair_ms,flow_ms,unit_ms,units,grid_ms,grid_n,bodies_ms,fade_ms,gpu_ms,gc_ms,pso_tasks,pso_ms,named,mode,state,"
    "since_change,since_fade,cap_ms,flags,x,y,z";
constexpr char kSummaryColumns[] =
    "S,frame,end_ms,frames,unfocused_play_s,dropped,"
    "play_n,play_s,play_slow,play_excess_ms,play_h0,play_h1,play_h2,play_h3,play_h4,play_h5,"
    "menu_n,menu_s,menu_slow,menu_excess_ms,menu_h0,menu_h1,menu_h2,menu_h3,menu_h4,menu_h5,"
    "loading_n,loading_s,loading_slow,loading_excess_ms,loading_h0,loading_h1,loading_h2,loading_h3,loading_h4,loading_h5,"
    "other_n,other_s,other_slow,other_excess_ms,other_h0,other_h1,other_h2,other_h3,other_h4,other_h5";

int FormatRecord(const Record& r, char* buf, size_t size)
{
    if (r.kind == 1) {
        return snprintf(
            buf, size,
            "F,%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%.3f,%u,%.3f,"
            "%.3f,%.3f,%.3f,%d,%.3f,%d,%d,%s,%u,%u,%.3f,%u,%.0f,%.0f,%.0f\n",
            static_cast<unsigned long long>(r.frame), Ms(r.endUs), Ms(r.periodUs), Ms(r.sleepUs), Ms(r.preUs), Ms(r.actorUs),
            Ms(r.postUs), Ms(r.syncUs), Ms(r.tgUs[0]), Ms(r.tgUs[1]), Ms(r.tgUs[2]), Ms(r.tgUs[3]), Ms(r.tgUs[4]),
            Ms(r.tgUs[5]), Ms(r.tgUs[6]), Ms(r.tgUs[7]), Ms(r.pairUs), Ms(r.flowUs), Ms(r.unitUs), r.units, Ms(r.gridUs),
            r.gridN, Ms(r.bodiesUs), Ms(r.fadeUs), MsI(r.gpuUs), MsI(r.gcUs), r.psoTasks, MsI(r.psoUs), r.named, r.mode,
            r.state < kStates ? kStateName[r.state] : "?", r.sinceChange, r.sinceFade, Ms(r.capUs), r.flags, r.px, r.py, r.pz);
    }
    int k = snprintf(buf, size, "S,%llu,%.3f,%llu,%.3f,%u", static_cast<unsigned long long>(r.frame), Ms(r.endUs),
                     static_cast<unsigned long long>(r.sum.frames), r.sum.unfocusedPlayUs / 1e6, r.dropped);
    for (int s = 0; s < kStates && k > 0 && static_cast<size_t>(k) < size; ++s) {
        k += snprintf(buf + k, size - k, ",%u,%.3f,%u,%.3f", r.sum.n[s], r.sum.us[s] / 1e6, r.sum.slowN[s], Ms(r.sum.slowExcessUs[s]));
        for (int b = 0; b < kBins && static_cast<size_t>(k) < size; ++b) k += snprintf(buf + k, size - k, ",%u", r.sum.hist[s][b]);
    }
    if (k > 0 && static_cast<size_t>(k) + 1 < size) { buf[k++] = '\n'; buf[k] = 0; }
    return k;
}

void WriteLine(const char* line, int n)
{
    if (!g_file || g_fileFull || n <= 0) return;
    if (g_fileBytes + n > kMaxFileBytes) {
        g_fileFull = true;
        fputs("# size limit reached: no more rows\n", g_file);
        fflush(g_file);
        Log("[ledger] OblivionPerfFix-ledger.csv reached %ld MB: no more rows this session", kMaxFileBytes >> 20);
        return;
    }
    fwrite(line, 1, static_cast<size_t>(n), g_file);
    g_fileBytes += n;
}

bool OpenFile()
{
    if (g_file) return true;
    if (g_fileFailed || g_path.empty()) return false;
    const std::wstring prev = g_path.substr(0, g_path.size() - 4) + L".1.csv";
    MoveFileExW(g_path.c_str(), prev.c_str(), MOVEFILE_REPLACE_EXISTING);
    g_file = _wfsopen(g_path.c_str(), L"w", _SH_DENYWR);
    if (!g_file) { g_fileFailed = true; Log("[ledger] could not create %ls: no ledger this session", g_path.c_str()); return false; }
    char head[1024];
    const int n = snprintf(head, sizeof head,
                           "# OblivionPerfFix-ledger v1, OblivionPerfFix " OPF_VERSION ", qpc_freq=%llu, pid=%lu, threshold_ms=%.1f, "
                           "signals=tg:%d,sync:%d,grid:%d,pso:%d,gpu:%d,pacing:%d,gc:0\n"
                           "# times: end_ms = QueryPerformanceCounter / frequency in ms (the lab log's qpc base); see docs/stutter-ledger.md\n#%s\n#%s\n",
                           static_cast<unsigned long long>(util::QpcFreq()), GetCurrentProcessId(), g_thresholdUs.load() / 1000.0,
                           st.tg != nullptr, st.sync != nullptr, st.grid != nullptr, st.psoTasks != nullptr, st.gpu != nullptr, g_pacing,
                           kFrameColumns, kSummaryColumns);
    WriteLine(head, n);
    fflush(g_file);
    Log("[ledger] writing slow frames (>= %.0f ms) to %ls", g_thresholdUs.load() / 1000.0, g_path.c_str());
    return true;
}

}  // namespace

const volatile uint32_t* FindGpuFrameTime()
{
    static const volatile uint32_t* found = nullptr;
    static bool searched = false;
    if (searched) return found;
    searched = true;
    const GameModule& game = Game();
    static constexpr wchar_t kCvar[] = L"r.D3D12.GPUTimeFromTimestamps";
    const uint8_t* const name = pat::FindWideString(game.rdata, kCvar);
    const Section rest{const_cast<uint8_t*>(name ? name + 2 : game.rdata.end), game.rdata.end};
    if (!name || pat::FindWideString(rest, kCvar) != nullptr) { Log("[gputime] cvar name not found once: GPU time unavailable"); return nullptr; }
    const uint8_t* site = nullptr;
    int sites = 0;
    for (uint8_t* q : pat::FindRipLeaXrefs(game.text, name))
        if (q[0] == 0x48 && q[2] == 0x15) { site = q; ++sites; }
    if (sites != 1) { Log("[gputime] registration found %d times: GPU time unavailable", sites); return nullptr; }
    const uint8_t* slot = nullptr;
    for (const uint8_t* q = site; q < site + 0x100 && !slot; ++q)
        if (q[0] == 0xFF && q[1] == 0x50 && q[2] == 0x58)
            for (const uint8_t* r = q + 3; r < q + 24; ++r)
                if (r[0] == 0x48 && r[1] == 0x89 && r[2] == 0x05) { slot = RipTarget(r, 3, 7); break; }
    if (!slot || !game.data.Contains(slot)) { Log("[gputime] value pointer not found: GPU time unavailable"); return nullptr; }
    const uint8_t* reader = nullptr;
    int readers = 0;
    for (const uint8_t* q = game.text.begin; q + 7 <= game.text.end; ++q)
        if ((q[0] == 0x48 || q[0] == 0x4C) && q[1] == 0x8B && (q[2] & 0xC7) == 0x05 && RipTarget(q, 3, 7) == slot) { reader = q; ++readers; }
    if (readers != 1) { Log("[gputime] value pointer read %d times (expected once): GPU time unavailable", readers); return nullptr; }
    for (const uint8_t* q = reader; q < reader + 0x80; ++q)
        if (q[0] == 0x89 && q[1] == 0x05) {
            uint8_t* const t = RipTarget(q, 2, 6);
            if (!game.data.Contains(t)) break;
            found = reinterpret_cast<volatile uint32_t*>(t);
            Log("[gputime] GGPUFrameTime at exe+0x%X (ProcessTimestamps reads the cvar at exe+0x%X)",
                static_cast<unsigned>(t - game.base), static_cast<unsigned>(reader - game.base));
            return found;
        }
    Log("[gputime] no store after the cvar read: GPU time unavailable");
    return nullptr;
}

bool InstallHitchLedger(bool beforeGameCode, const wchar_t* dir, bool pacingInstalled)
{
    if (g_installed) return true;
    g_cycleUs = 1e6 / static_cast<double>(util::QpcFreq());
    g_pacing = pacingInstalled;
    if (dir) g_path = std::wstring(dir) + L"\\OblivionPerfFix-ledger.csv";
    if (!beforeGameCode) { Log("[ledger] HitchLedger: can only be installed at start-up (loaded late here), not installed"); return false; }
    const GameModule& game = Game();
    g_gameBase = game.base;
    st.region = AllocNearGame(512);
    if (!st.region) { Log("[ledger] no memory near the game's code: not installed"); return false; }

    if (uint8_t* tg = FindOne(game, kTgEntry, "FTickTaskSequencer::ReleaseTickGroup")) {
        g_tgOrig = reinterpret_cast<TgFn>(Trampoline(tg, kTgPrologue, reinterpret_cast<void*>(&TgHook), st.region));
        st.tg = tg;
    }
    if (uint8_t* call = FindOne(game, kSyncCall, "FEngineLoop::Tick's FFrameEndSync::Sync call")) {
        call += kSyncCallAt;
        uint8_t* const target = pat::FollowCall(call);
        if (target && game.text.Contains(target) && MatchesAt(target, ParsePattern(kSyncFn))) {
            x64::Emitter(st.region + 64, 32).jmpAbs(reinterpret_cast<void*>(&SyncHook));
            g_syncOrig = reinterpret_cast<SyncFn>(target);
            st.syncCall = call; st.sync = target;
        } else Log("[ledger] the frame-end sync call's target is not FFrameEndSync::Sync as expected: sync column -1");
    }
    uint8_t* blockStreamCall = nullptr;
    if (uint8_t* const bh = pat::FindUnique(game.text, kBlockTillLevel)) {
        uint8_t* const call = bh + kBlockTillLevelCallOff;
        uint8_t* const tgt = pat::FollowCall(call);
        if (tgt && game.text.Contains(tgt)) {
            x64::Emitter(st.region + 96, 32).jmpAbs(reinterpret_cast<void*>(&BlockStreamHook));
            g_blockStreamOrig = reinterpret_cast<BlockStreamFn>(tgt);
            blockStreamCall = call;
        }
    }
    uint8_t* condGcFn = pat::FindUnique(game.text, kCondGcEntry);
    if (condGcFn) g_condGcOrig = reinterpret_cast<CondGcFn>(Trampoline(condGcFn, kCondGcPrologue, reinterpret_cast<void*>(&CondGcHook), st.region + 128));
    uint8_t* forceGcFn = pat::FindUnique(game.text, kForceGcEntry);
    if (forceGcFn) g_forceGcOrig = reinterpret_cast<ForceGcFn>(Trampoline(forceGcFn, kForceGcPrologue, reinterpret_cast<void*>(&ForceGcHook), st.region + 192));
    if (uint8_t* const g1 = pat::FindUnique(game.text, kOldEngGate1)) {
        uint8_t* const tesG = RipTarget(g1, 3, 7);
        if (game.data.Contains(tesG)) st.tesGlobal = reinterpret_cast<uint8_t* const*>(tesG);
    }
    if (uint8_t* const g2 = pat::FindUnique(game.text, kOldEngGate2)) {
        uint8_t* const plG = RipTarget(g2 + 0x0D, 3, 7);
        if (game.data.Contains(plG)) st.playerGlobal = reinterpret_cast<uint8_t* const*>(plG);
        if (uint8_t* const isMenu = pat::FollowCall(g2); isMenu && game.text.Contains(isMenu)) {
            if (uint8_t* const getIm = pat::FollowCall(isMenu + 8);
                getIm && game.text.Contains(getIm) && getIm[9] == 0x48 && getIm[10] == 0x8B && getIm[11] == 0x05) {
                uint8_t* const imG = RipTarget(getIm + 9, 3, 7);
                if (game.data.Contains(imG)) st.imGlobal = reinterpret_cast<uint8_t* const*>(imG);
            }
        }
    }
    FindPso(game);
    st.gpu = FindGpuFrameTime();
    if (!rollback::SealExecMemoryOrFree(st.region, 512, "ledger")) {
        st.region = nullptr;
        Log("[ledger] could not make stubs executable: not installed");
        return false;
    }
    auto applyOne = [&](const rollback::PatchSite& s, auto& orig) {
        const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&s, 1), nullptr, {}, !beforeGameCode, "ledger");
        if (!ro.applied && ro.canClearOriginals) orig = nullptr;
        return ro.applied;
    };
    if (st.tg && !applyOne(MakeJmpSite(st.tg, kTgPrologue, st.region + 32), g_tgOrig)) {
        Log("[ledger] could not place the tick-group detour: tg columns -1"); st.tg = nullptr;
    }
    if (st.syncCall && !applyOne(MakeCallRel32Site(st.syncCall, st.region + 64), g_syncOrig)) {
        Log("[ledger] could not redirect the frame-end sync call: sync column -1"); st.syncCall = st.sync = nullptr;
    }
    const bool pBlk = blockStreamCall && applyOne(MakeCallRel32Site(blockStreamCall, st.region + 96), g_blockStreamOrig);
    const bool pCgc = condGcFn && applyOne(MakeJmpSite(condGcFn, kCondGcPrologue, st.region + 160), g_condGcOrig);
    const bool pFgc = forceGcFn && applyOne(MakeJmpSite(forceGcFn, kForceGcPrologue, st.region + 224), g_forceGcOrig);
    g_installed = true;
    Log("[ledger] HitchLedger installed: tick groups %s, frame-end sync %s, precompile counters %s, GPU time %s, frames %s; "
        "probes(blockStream=%d condGC=%d forceGC=%d oldEngGates=%d/3) (the OblivionThread's grid change is added last)",
        st.tg ? "timed" : "-", st.sync ? "timed" : "-", st.psoTasks ? (st.psoSingleton ? "read" : "read (no flag)") : "-",
        st.gpu ? "read" : "-", g_pacing ? "from NpcCreationPacing's frame hooks" : "UNAVAILABLE (needs NpcCreationPacing=1 at start-up)",
        pBlk ? 1 : 0, pCgc ? 1 : 0, pFgc ? 1 : 0, (st.tesGlobal ? 1 : 0) + (st.playerGlobal ? 1 : 0) + (st.imGlobal ? 1 : 0));
    return true;
}

bool InstallHitchLedgerGrid(bool beforeGameCode)
{
    if (!g_installed || !beforeGameCode || st.grid) return st.grid != nullptr;
    const GameModule& game = Game();
    uint8_t* const fn = FindOne(game, kGridEntry, "the OblivionThread's cell-grid transition");
    if (!fn) return false;
    uint8_t* const slot = AllocNearGame(64);
    if (!slot) return false;
    const GridFn prevOrig = g_gridOrig;
    g_gridOrig = reinterpret_cast<GridFn>(Trampoline(fn, kGridPrologue, reinterpret_cast<void*>(&GridHook), slot));
    if (!rollback::SealExecMemoryOrFree(slot, 64, "ledger")) {
        g_gridOrig = prevOrig;
        Log("[ledger] could not make grid-transition stub executable: grid columns 0");
        return false;
    }
    const rollback::PatchSite site = MakeJmpSite(fn, kGridPrologue, slot + 32);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), slot, {}, !beforeGameCode, "ledger");
    if (!ro.applied) {
        if (ro.canClearOriginals) g_gridOrig = prevOrig;
        Log("[ledger] could not place the grid-transition detour: grid columns 0");
        return false;
    }
    st.grid = fn;
    Log("[ledger] the OblivionThread's cell-grid transition timed (exe+0x%X)", static_cast<unsigned>(fn - game.base));
    return true;
}

void SetHitchLedger(bool on, int thresholdMs)
{
    const int ms = thresholdMs < 5 ? 5 : thresholdMs > 1000 ? 1000 : thresholdMs;
    g_thresholdUs.store(static_cast<uint32_t>(ms) * 1000, std::memory_order_relaxed);
    if (!g_installed) {
        static bool logged = false;
        if (on && !logged) { logged = true; Log("[ledger] HitchLedger=1 but the ledger was not installed at start-up: restart the game to record"); }
        return;
    }
    if (g_on.exchange(on) != on) Log("[ledger] %s", on ? "recording slow frames" : "stopped");
}

void HitchLedgerDrain()
{
    if (!g_installed) return;
    using ForegroundFn = HWND(WINAPI*)();
    using WindowPidFn = DWORD(WINAPI*)(HWND, LPDWORD);
    static ForegroundFn foreground = nullptr;
    static WindowPidFn windowPid = nullptr;
    if (!foreground)
        if (HMODULE user32 = GetModuleHandleW(L"user32.dll")) {
            windowPid = reinterpret_cast<WindowPidFn>(GetProcAddress(user32, "GetWindowThreadProcessId"));
            foreground = reinterpret_cast<ForegroundFn>(GetProcAddress(user32, "GetForegroundWindow"));
        }
    DWORD pid = 0;
    if (foreground && windowPid) if (HWND fg = foreground()) windowPid(fg, &pid);
    g_focused.store(!foreground || pid == GetCurrentProcessId(), std::memory_order_relaxed);
    TickSplitDrain();

    {
        ProbeEvt batch[kProbeRing]{};
        size_t n = 0;
        AcquireSRWLockExclusive(&g_probeLock);
        if (g_probeHead > g_probeTail + kProbeRing) g_probeTail = g_probeHead - kProbeRing;
        while (g_probeTail < g_probeHead && n < kProbeRing) batch[n++] = g_probeRing[g_probeTail++ % kProbeRing];
        ReleaseSRWLockExclusive(&g_probeLock);
        for (size_t i = 0; i < n; ++i) {
            const ProbeEvt& e = batch[i];
            if (e.kind == 1) Log("[ledger-probe] BlockTillLevelStreamingCompleted frame=%llu end_ms=%.3f dur=%.3f ms", static_cast<unsigned long long>(e.frame), Ms(e.endUs), Ms(e.durUs));
            else if (e.kind == 2) Log("[ledger-probe] ConditionalCollectGarbage frame=%llu end_ms=%.3f dur=%.3f ms fullBefore=%llu fullAfter=%llu",
                                      static_cast<unsigned long long>(e.frame), Ms(e.endUs), Ms(e.durUs), static_cast<unsigned long long>(e.a), static_cast<unsigned long long>(e.b));
            else if (e.kind == 3) Log("[ledger-probe] ForceGarbageCollection frame=%llu end_ms=%.3f bFullPurge=%llu caller=exe+0x%llX",
                                      static_cast<unsigned long long>(e.frame), Ms(e.endUs), static_cast<unsigned long long>(e.a), static_cast<unsigned long long>(e.b));
        }
        if (g_on.load(std::memory_order_relaxed) && (st.tesGlobal || st.playerGlobal || st.imGlobal)) {
            int tes11B = -1, plB68 = -1, im30 = -1, im10 = -1;
            if (ReadOldEngGates(&tes11B, &plB68, &im30, &im10)) {
                static uint64_t s_lastGridCum = 0;
                static int s_lastTes = -2, s_lastPl = -2, s_lastIm30 = -2, s_lastIm10 = -2, s_lastActive = -1;
                const uint64_t curGrid = g_gridCumN.load(std::memory_order_relaxed), dGrid = curGrid - s_lastGridCum;
                s_lastGridCum = curGrid;
                const int activeNow = dGrid > 0 ? 1 : 0;
                if (tes11B != s_lastTes || plB68 != s_lastPl || im30 != s_lastIm30 || im10 != s_lastIm10 || activeNow != s_lastActive) {
                    s_lastTes = tes11B; s_lastPl = plB68; s_lastIm30 = im30; s_lastIm10 = im10; s_lastActive = activeNow;
                    Log("[ledger-probe] oldeng-gate end_ms=%.3f frame=%llu grid_1s=%llu tes11B=%d playerB68=%d im30=%d im10=%d",
                        Ms(Us()), static_cast<unsigned long long>(g_frames), static_cast<unsigned long long>(dGrid), tes11B, plB68, im30, im10);
                }
            }
        }
    }
    if (!g_on.load(std::memory_order_relaxed) && g_head.load() == g_tail.load(std::memory_order_relaxed)) {
        if (g_file) fflush(g_file);
        return;
    }
    static unsigned idle = 0;
    if (!g_pacing && !g_noFramesLogged && ++idle == 30) {
        g_noFramesLogged = true;
        Log("[ledger] no frames: the ledger needs NpcCreationPacing's frame hooks (NpcCreationPacing=1 at start-up)");
    }
    if (!OpenFile()) { g_tail.store(g_head.load(std::memory_order_acquire), std::memory_order_release); return; }
    char line[1600];
    for (uint64_t t = g_tail.load(std::memory_order_relaxed); t != g_head.load(std::memory_order_acquire);) {
        const Record r = g_ring[t % kRing];
        g_tail.store(++t, std::memory_order_release);
        WriteLine(line, FormatRecord(r, line, sizeof line));
        ++g_written;
    }
    fflush(g_file);
}

void LedgerPreActorTick() { if (g_on.load(std::memory_order_relaxed) && !f.preTs && OnGt()) { f.preTs = Us(); TickSplitPreActor(); } }
void LedgerPostActorTick() { if (g_on.load(std::memory_order_relaxed) && f.preTs && !f.postTs && OnGt()) f.postTs = Us(); }
void LedgerSleepBegin() { if (g_on.load(std::memory_order_relaxed) && OnGt()) f.sleepTs = Us(); }
void LedgerSleepWork(uint64_t us) { if (g_on.load(std::memory_order_relaxed) && f.sleepTs && OnGt()) f.sleepTs = std::min(f.sleepTs + us, Us()); }
void LedgerFadeToGame(uint64_t us) { if (g_on.load(std::memory_order_relaxed) && OnGt()) { f.fade = true; f.fadeUs += us; } }
uint64_t LedgerClockUs() { return g_installed ? Us() : 0; }
uint64_t LedgerSyncUsNow() { return g_installed && st.sync && g_on.load(std::memory_order_relaxed) && OnGt() ? f.syncUs : ~0ull; }
bool LedgerIsGameThread() { return g_installed && OnGt(); }

bool LedgerFrameStats(uint32_t* frames, uint32_t* maxUs)
{
    if (!g_installed) return false;
    *frames = g_fsFrames.exchange(0, std::memory_order_relaxed);
    *maxUs = g_fsMaxUs.exchange(0, std::memory_order_relaxed);
    return true;
}

void LedgerFrameEnd(const LedgerPacing& p)
{
    if (!g_installed) return;
    if (!g_gtId.load(std::memory_order_relaxed)) g_gtId.store(GetCurrentThreadId(), std::memory_order_relaxed);
    if (!OnGt()) return;
    {
        const uint64_t t = Us();
        if (g_fsLastUs && t > g_fsLastUs) {
            const uint32_t d32 = U32(t - g_fsLastUs);
            g_fsFrames.fetch_add(1, std::memory_order_relaxed);
            util::AtomicMax(g_fsMaxUs, d32);
        }
        g_fsLastUs = t;
    }
    const bool on = g_on.load(std::memory_order_relaxed);
    const uint64_t now = Us(), bodies = StaticBodiesGtUs();
    if (!on) {
        g_wasOn = false; f = {}; f.startUs = now;
        g_lastPacing = p; g_lastBodies = bodies;
        g_gridUs.store(0, std::memory_order_relaxed); g_gridN.store(0, std::memory_order_relaxed);
        if (st.psoTasks) { g_lastPsoTasks = *st.psoTasks; g_lastPsoTime = *st.psoTime; }
        TickSplitFrameEnd(TickSplitFrame{});
        return;
    }
    const bool first = !g_wasOn;
    if (first) { g_wasOn = true; g_summaryStart = now; g_sum = {}; if (!f.startUs) f.startUs = now; }
    ++g_frames;
    const uint64_t period = now - f.startUs, sleepTs = f.sleepTs && f.sleepTs >= f.startUs ? f.sleepTs : now;
    int32_t named = -1, mode = -1;
    const bool known = ReadMenuFreeze(&named, &mode);
    const int state = StateOf(named, mode, p.travel, known);
    if (state != g_lastState) g_sinceChange = 0; else if (g_sinceChange < kSat16) ++g_sinceChange;
    g_lastState = state;
    if (f.fade) g_sinceFade = 0; else if (g_sinceFade < kSat16) ++g_sinceFade;
    const bool focused = g_focused.load(std::memory_order_relaxed);
    g_sum.frames++; g_sum.n[state]++; g_sum.us[state] += period;
    if (!focused && state == kPlay) g_sum.unfocusedPlayUs += period;
    int bin = 0;
    while (bin < kBins - 1 && period >= kBinEdgeUs[bin]) ++bin;
    g_sum.hist[state][bin]++;
    const uint64_t capUs = p.capPeriodUs > 1000 ? static_cast<uint64_t>(p.capPeriodUs) : 16667;
    const uint32_t threshold = g_thresholdUs.load(std::memory_order_relaxed);
    const uint64_t gridUs = g_gridUs.exchange(0, std::memory_order_relaxed), gridN = g_gridN.exchange(0, std::memory_order_relaxed);
    int64_t psoTasks = -1, psoTime = -1;
    if (st.psoTasks) {
        const int64_t t = *st.psoTasks, c = *st.psoTime;
        psoTasks = t - g_lastPsoTasks; psoTime = c - g_lastPsoTime; g_lastPsoTasks = t; g_lastPsoTime = c;
    }
    const bool hasPre = f.preTs >= f.startUs && f.preTs && f.preTs <= sleepTs;
    const bool hasPost = hasPre && f.postTs >= f.preTs && f.postTs <= sleepTs;
    const uint32_t actorUs = hasPost ? U32(f.postTs - f.preTs) : hasPre ? U32(sleepTs - f.preTs) : 0;
    const uint32_t pairUs = U32(p.pairCumUs - g_lastPacing.pairCumUs);
    if (period >= threshold && !first) {
        g_sum.slowN[state]++;
        g_sum.slowExcessUs[state] += period > capUs ? period - capUs : 0;
        Record r{};
        r.kind = 1; r.frame = g_frames; r.endUs = now; r.periodUs = U32(period); r.sleepUs = U32(now - sleepTs);
        r.preUs = U32((hasPre ? f.preTs : sleepTs) - f.startUs); r.actorUs = actorUs; r.postUs = hasPost ? U32(sleepTs - f.postTs) : 0;
        r.syncUs = st.sync ? U32(f.syncUs) : 0xFFFFFFFFu;
        for (int i = 0; i < kGroups; ++i) r.tgUs[i] = f.tg[i];
        r.pairUs = pairUs; r.flowUs = U32(p.flowCumUs - g_lastPacing.flowCumUs);
        r.unitUs = U32(p.unitCumUs - g_lastPacing.unitCumUs); r.units = U32(p.unitCumN - g_lastPacing.unitCumN);
        r.gridUs = U32(gridUs); r.gridN = U32(gridN); r.bodiesUs = U32(bodies - g_lastBodies); r.fadeUs = U32(f.fadeUs);
        r.gpuUs = st.gpu ? static_cast<int32_t>(*st.gpu * g_cycleUs) : -1; r.gcUs = -1;
        r.psoTasks = static_cast<int32_t>(psoTasks); r.psoUs = psoTime < 0 ? -1 : static_cast<int32_t>(static_cast<double>(psoTime) * g_cycleUs);
        r.named = named; r.mode = mode; r.state = static_cast<uint32_t>(state);
        r.sinceChange = g_sinceChange; r.sinceFade = g_sinceFade;
        r.capUs = U32(p.capPeriodUs > 0 ? static_cast<uint64_t>(p.capPeriodUs) : 0);
        r.flags = (hasPre ? kHasPre : 0) | (hasPost ? kHasPost : 0) | (f.fade ? kFade : 0) | (gridUs >= 1000 ? kGrid : 0) |
                  (focused ? 0 : kUnfocused) | (p.travel ? kTravel : 0) | (PsoActive() > 0 ? kPsoActive : 0);
        double x = 0, y = 0, z = 0;
        if (NpcPacingPlayerPos(&x, &y, &z)) { r.px = static_cast<float>(x); r.py = static_cast<float>(y); r.pz = static_cast<float>(z); }
        Push(r);
    }
    TickSplitFrame tf{};
    tf.recording = !first; tf.slow = period >= threshold && !first; tf.frame = g_frames; tf.endUs = now;
    tf.periodUs = U32(period); tf.actorUs = actorUs; tf.pairUs = pairUs;
    for (int i = 0; i < kGroups; ++i) tf.tgUs[i] = f.tg[i];
    TickSplitFrameEnd(tf);
    if (now - g_summaryStart >= kSummaryUs) FlushSummary(now);
    g_lastPacing = p; g_lastBodies = bodies; f = {}; f.startUs = now;
}

#ifdef OPF_SELFTEST
bool HitchLedgerInfo(HitchLedgerInfoOut* out)
{
    if (!out) return false;
    *out = {g_installed, st.tg, st.syncCall, st.sync, st.grid, const_cast<int64_t*>(st.psoTasks),
            const_cast<int64_t*>(st.psoTime), const_cast<uint8_t**>(st.psoSingleton), st.psoFlag,
            const_cast<uint32_t*>(st.gpu), reinterpret_cast<void*>(&TgHook), reinterpret_cast<void*>(&SyncHook),
            reinterpret_cast<void*>(&GridHook), sizeof(Record)};
    return true;
}

void HitchLedgerTestSetup(uint64_t (*clock)(), void* fakeTg, void* fakeSync, const wchar_t* path)
{
    g_testClock = clock;
    if (fakeTg) g_tgOrig = reinterpret_cast<TgFn>(fakeTg);
    if (fakeSync) g_syncOrig = reinterpret_cast<SyncFn>(fakeSync);
    if (path) {
        if (g_file) { fclose(g_file); g_file = nullptr; }
        g_path = path; g_fileBytes = 0; g_fileFull = g_fileFailed = false;
    }
    g_gtId.store(GetCurrentThreadId());
}

void HitchLedgerTestGridAdd(uint64_t us) { g_gridUs.fetch_add(us); g_gridN.fetch_add(1); }
void HitchLedgerTestClose() { if (g_file) { fclose(g_file); g_file = nullptr; } }
#endif

}  // namespace opf
