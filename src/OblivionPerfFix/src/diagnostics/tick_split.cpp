// Diagnostic TickSplit ([Fixes] HitchLedgerTickSplit=0 default): attributes game-thread tick time by
// FTickFunction kind, UClass, tick group, tickables, timers, and UWorld::Tick buckets into OblivionPerfFix-ticksplit.csv.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "ue_reflect.h"
#include "util.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>

namespace opf {
namespace {

constexpr char kExecSite[] = "F3 0F 11 4A 24 48 8D BB ?? ?? ?? ?? 0F 28 CA 48 89 7C 24 20 44 8B CE 41 FF D2 EB";
constexpr size_t kExecAt = 0x14;
constexpr char kTickableSite[] = "48 8B 03 48 8D 55 ?? 48 8B CB FF 50 20 48 8B 03 0F 28 CE 48 8B CB FF 10 48 83 3F 00";
constexpr size_t kTickableAt = 0x0D;
constexpr char kSetupSite[] = "0F 28 CE 48 8B CF E8 ?? ?? ?? ?? 44 88 A7 ?? ?? 00 00 E8";
constexpr size_t kSetupAt = 0x06;
constexpr char kCollSite[] = "80 A7 ?? ?? 00 00 FB E8 ?? ?? ?? ?? 80 8F ?? ?? 00 00 04";
constexpr size_t kCollAt = 0x07;
constexpr char kLatentSite[] = "0F 28 D6 33 D2 48 8B CE E8 ?? ?? ?? ?? 8B 5C 24";
constexpr size_t kLatentAt = 0x08;
constexpr char kTimerSite[] =
    "48 8B CF E8 ?? ?? ?? ?? 0F 28 CE 48 8B C8 E8 ?? ?? ?? ?? 0F 28 DE 45 0F B6 C5 8B D3 48 8B CF E8 ?? ?? ?? ?? 48 8D 55";
constexpr size_t kTimerAt = 0x0E, kTickObjAt = 0x1F;
constexpr char kStreamSite[] = "45 84 ED 75 ?? 48 8B CF E8 ?? ?? ?? ?? 84 C0 74 08 48 8B CF E8";
constexpr size_t kStreamAt = 0x14;
constexpr char kTimerNative[] = "83 7B 18 00 74 ?? 48 8B 4B 10 48 8B 01 FF 50 58 E9";
constexpr size_t kTimerNativeAt = 0x06;
constexpr char kTimerDynamic[] = "4C 8B 0B 45 33 C0 48 8B D0 48 8B CB 41 FF 91 ?? ?? 00 00 41 8B FE";
constexpr size_t kTimerDynamicAt = 0x0C;
constexpr char kTimerCallback[] = "48 8B 01 FF 50 08 48 8B C8 FF D6 49 8D 74 24 08";
constexpr size_t kTimerCallbackAt = 0x06, kTimerObjectOffset = 0x78;

constexpr size_t kTargetOffset = 0x28, kInternalOffset = 0x20, kSlots = 4096, kTouched = 2048, kTRing = 512;
constexpr int kDepth = 32, kOffKinds = 64;
constexpr uint32_t kGroupOutside = 15, kGroupTickable = 16, kGroupTimerNative = 17, kGroupTimerDynamic = 18, kGroupTimerCallback = 19;
constexpr uint64_t kWindowUs = 2000000;
constexpr long kMaxFileBytes = 64L << 20;

enum Bucket { kActorStart, kSetup, kStartFrame, kCollTree, kLatent, kTimers, kTickables, kCamera, kStreaming, kBuckets };

using ExecFn = void (*)(void* tf, float dt, int type, int thread, const void* ev);
using TickableFn = void (*)(void* obj, float dt);
using WorldFloatFn = void (*)(void* world, float dt);
using WorldFn = void (*)(void* world);
using LatentFn = void (*)(void* manager, void* object, float dt);
using TickObjectsFn = void (*)(void* world, int type, bool paused, float dt);
using DelegateExecFn = void (*)(void* instance);
using ProcessEventFn = void (*)(void* obj, void* func, void* parms);
using InvokerFn = void (*)(void* callable);

struct Entry {
    const void *fn, *cls;
    uint32_t grp, calls;
    uint64_t ticks, maxTicks, frameTicks, frameStamp;
};
struct Window {
    Entry e[kSlots];
    uint32_t used;
    uint64_t overflowCalls, overflowTicks, frames, slowFrames, startUs, endUs;
    uint64_t tgUs[8], actorUs, pairUs, periodUs, bucket[kBuckets], execCalls, execTicks;
};
struct OffKind {
    std::atomic<const void*> fn{nullptr};
    std::atomic<uint64_t> calls{0}, ticks{0};
};
struct Top { const void *fn, *cls; uint32_t grp, us; };
struct TRec {
    uint64_t frame, endUs;
    uint32_t periodUs, bucketUs[kBuckets], execUs, execCalls;
    Top top[3];
};
struct Sites {
    uint8_t *exec, *tickable, *setup, *coll, *latent, *timer, *tickObj, *stream, *tNative, *tDynamic, *tCallback, *region;
} st{};

bool g_installed = false;
std::atomic<bool> g_on{false};
#ifdef OPF_SELFTEST
uint64_t (*g_testClock)() = nullptr;
#endif
WorldFloatFn g_setupOrig = nullptr, g_timerOrig = nullptr;
WorldFn g_collOrig = nullptr, g_streamOrig = nullptr;
LatentFn g_latentOrig = nullptr;
TickObjectsFn g_tickObjOrig = nullptr;
uint32_t g_nativeSlot = 0x58, g_peSlot = 0x268;
std::wstring g_path;

Window g_win[2];
int g_active = 0, g_depth = 0;
uint64_t g_frameNo = 1, g_preTs = 0, g_setupEnd = 0, g_camTs = 0, g_frameBucket[kBuckets], g_frameExecTicks = 0, g_frameExecCalls = 0, g_child[kDepth];
Entry* g_touched[kTouched];
uint32_t g_nTouched = 0, g_curGroup = kGroupOutside;
struct KindState { const void* fn; int state; } g_kinds[256];

std::atomic<int> g_pending{-1};
OffKind g_off[kOffKinds];
std::atomic<uint64_t> g_offOverflowCalls{0}, g_offOverflowTicks{0}, g_thead{0}, g_ttail{0};
TRec g_tring[kTRing];
std::atomic<uint32_t> g_tdropped{0};

FILE* g_file = nullptr;
bool g_fileFailed = false, g_poolLogged = false, g_capLogged = false;
long g_fileBytes = 0;
uint64_t g_offLastCalls[kOffKinds], g_offLastTicks[kOffKinds];
std::unordered_map<const void*, std::string> g_names;

inline uint64_t Now()
{
#ifdef OPF_SELFTEST
    if (g_testClock) return g_testClock();
#endif
    return util::NowTicks();
}
uint32_t TicksUs(uint64_t t) { const double us = util::TicksToUs(t); return us > 4e9 ? 0xFFFFFFFFu : static_cast<uint32_t>(us); }
inline bool Active() { return g_on.load(std::memory_order_relaxed) && LedgerIsGameThread(); }

int ProbeKind(void* tf)
{
    __try {
        const uint8_t* const obj = *reinterpret_cast<uint8_t* const*>(static_cast<uint8_t*>(tf) + kTargetOffset);
        if (!obj) return 0;
        if (!ReadableRange(obj + ue::kObjClass, 8)) return 2;
        const uint8_t* c = *reinterpret_cast<uint8_t* const*>(obj + ue::kObjClass);
        for (int i = 0; i < 4 && c; ++i) {
            if (!ReadableRange(c + ue::kObjClass, 8)) return 2;
            const uint8_t* const next = *reinterpret_cast<uint8_t* const*>(c + ue::kObjClass);
            if (next == c) return 1;
            c = next;
        }
        return 2;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 2;
    }
}

const void* ClassOf(void* tf, const void* fn)
{
    size_t h = (reinterpret_cast<uintptr_t>(fn) >> 4) & 255;
    for (int i = 0; i < 256; ++i, h = (h + 1) & 255) {
        KindState& k = g_kinds[h];
        if (k.fn == fn || !k.fn) {
            if (!k.fn) k.fn = fn;
            if (!k.state) k.state = ProbeKind(tf);
            if (k.state != 1) return nullptr;
            __try {
                const uint8_t* const obj = *reinterpret_cast<uint8_t* const*>(static_cast<uint8_t*>(tf) + kTargetOffset);
                return obj ? *reinterpret_cast<const void* const*>(obj + ue::kObjClass) : nullptr;
            } __except (EXCEPTION_EXECUTE_HANDLER) {
                return nullptr;
            }
        }
    }
    return nullptr;
}

Entry* Slot(const void* fn, const void* cls, uint32_t grp)
{
    Window& w = g_win[g_active];
    size_t h = (((reinterpret_cast<uintptr_t>(fn) >> 3) * 0x9E3779B97F4A7C15ull ^
                 (reinterpret_cast<uintptr_t>(cls) >> 3) * 0xC2B2AE3D27D4EB4Full ^ grp) >> 52) & (kSlots - 1);
    for (int probe = 0; probe < 64; ++probe, h = (h + 1) & (kSlots - 1)) {
        Entry& e = w.e[h];
        if (e.fn == fn && e.cls == cls && e.grp == grp) return &e;
        if (!e.fn) {
            if (w.used >= kSlots * 3 / 4) break;
            e.fn = fn; e.cls = cls; e.grp = grp;
            ++w.used;
            return &e;
        }
    }
    return nullptr;
}

void Add(const void* fn, const void* cls, uint32_t grp, uint64_t dt)
{
    Window& w = g_win[g_active];
    w.execCalls++; w.execTicks += dt;
    g_frameExecTicks += dt; g_frameExecCalls++;
    Entry* const e = Slot(fn, cls, grp);
    if (!e) { w.overflowCalls++; w.overflowTicks += dt; return; }
    e->calls++; e->ticks += dt;
    if (dt > e->maxTicks) e->maxTicks = dt;
    if (e->frameStamp != g_frameNo) {
        e->frameStamp = g_frameNo;
        e->frameTicks = 0;
        if (g_nTouched < kTouched) g_touched[g_nTouched++] = e;
    }
    e->frameTicks += dt;
}

void OffAdd(const void* fn, uint64_t dt)
{
    size_t h = (reinterpret_cast<uintptr_t>(fn) >> 4) & (kOffKinds - 1);
    for (int i = 0; i < kOffKinds; ++i, h = (h + 1) & (kOffKinds - 1)) {
        OffKind& k = g_off[h];
        const void* cur = k.fn.load(std::memory_order_acquire);
        if (!cur) {
            const void* expected = nullptr;
            cur = k.fn.compare_exchange_strong(expected, fn, std::memory_order_acq_rel) ? fn : expected;
        }
        if (cur == fn) {
            k.calls.fetch_add(1, std::memory_order_relaxed);
            k.ticks.fetch_add(dt, std::memory_order_relaxed);
            return;
        }
    }
    g_offOverflowCalls.fetch_add(1, std::memory_order_relaxed);
    g_offOverflowTicks.fetch_add(dt, std::memory_order_relaxed);
}

template <typename F>
void Timed(const void* fn, const void* cls, uint32_t grp, F&& call)
{
    if (!Active() || g_depth >= kDepth) { call(); return; }
    const int d = g_depth++;
    g_child[d] = 0;
    const uint64_t t0 = Now();
    call();
    const uint64_t incl = Now() - t0;
    g_depth = d;
    const uint64_t child = g_child[d];
    if (d > 0) g_child[d - 1] += incl;
    Add(fn, cls, grp, incl > child ? incl - child : 0);
}

void ExecHook(void* tf, float dt, int type, int thread, const void* ev)
{
    const ExecFn fn = (*reinterpret_cast<ExecFn* const*>(tf))[1];
    if (!g_on.load(std::memory_order_relaxed)) { fn(tf, dt, type, thread, ev); return; }
    if (!LedgerIsGameThread()) {
        const uint64_t t0 = Now();
        fn(tf, dt, type, thread, ev);
        OffAdd(reinterpret_cast<const void*>(fn), Now() - t0);
        return;
    }
    const void* const cls = ClassOf(tf, reinterpret_cast<const void*>(fn));
    const uint8_t* const internal = *reinterpret_cast<uint8_t* const*>(static_cast<uint8_t*>(tf) + kInternalOffset);
    const uint32_t grp = g_curGroup | ((internal ? static_cast<uint32_t>(internal[1]) : 0xFFu) << 8);
    Timed(reinterpret_cast<const void*>(fn), cls, grp, [&] { fn(tf, dt, type, thread, ev); });
}

void TickableHook(void* obj, float dt)
{
    const TickableFn fn = (*reinterpret_cast<TickableFn* const*>(obj))[0];
    Timed(reinterpret_cast<const void*>(fn), *reinterpret_cast<void* const*>(obj), kGroupTickable | 0xFF00u, [&] { fn(obj, dt); });
}

void SetupHook(void* world, float dt)
{
    if (!Active()) { g_setupOrig(world, dt); return; }
    const uint64_t t0 = Now();
    if (g_preTs) { g_frameBucket[kActorStart] += t0 - g_preTs; g_preTs = 0; }
    g_setupOrig(world, dt);
    const uint64_t t1 = Now();
    g_frameBucket[kSetup] += t1 - t0;
    g_setupEnd = t1;
}
void CollHook(void* world)
{
    if (!Active()) { g_collOrig(world); return; }
    const uint64_t t0 = Now(); g_collOrig(world); g_frameBucket[kCollTree] += Now() - t0;
}
void LatentHook(void* manager, void* object, float dt)
{
    if (!Active()) { g_latentOrig(manager, object, dt); return; }
    const uint64_t t0 = Now(); g_latentOrig(manager, object, dt); g_frameBucket[kLatent] += Now() - t0;
}
void TimerHook(void* manager, float dt)
{
    if (!Active()) { g_timerOrig(manager, dt); return; }
    const uint64_t t0 = Now(); g_timerOrig(manager, dt); g_frameBucket[kTimers] += Now() - t0;
}
void TickObjectsHook(void* world, int type, bool paused, float dt)
{
    if (!Active()) { g_tickObjOrig(world, type, paused, dt); return; }
    const uint64_t t0 = Now(); g_tickObjOrig(world, type, paused, dt);
    const uint64_t t1 = Now(); g_frameBucket[kTickables] += t1 - t0; g_camTs = t1;
}
void StreamHook(void* world)
{
    if (!Active()) { g_streamOrig(world); return; }
    const uint64_t t0 = Now();
    if (g_camTs) { g_frameBucket[kCamera] += t0 - g_camTs; g_camTs = 0; }
    g_streamOrig(world);
    g_frameBucket[kStreaming] += Now() - t0;
}

const void* SafeClass(const void* obj)
{
    const auto a = reinterpret_cast<uintptr_t>(obj);
    return (!obj || (a & 7) || a < 0x10000 || (a >> 47)) ? nullptr : ue::ClassOf(obj);
}
const void* TimerClass(const void* timerData)
{
    return Active() ? SafeClass(*reinterpret_cast<const void* const*>(static_cast<const uint8_t*>(timerData) + kTimerObjectOffset)) : nullptr;
}
const void* BoundMethod(const void* instance)
{
    const void* const m = util::SafeReadPtr(instance, 0x20);
    return m && Game().text.Contains(m) ? m : nullptr;
}

void TimerNativeHook(void* instance, void*, void* timerData)
{
    const auto fn = *reinterpret_cast<DelegateExecFn*>(*static_cast<uint8_t**>(instance) + g_nativeSlot);
    const void* key = *static_cast<void**>(instance);
    if (Active()) if (const void* m = BoundMethod(instance)) key = m;
    Timed(key, TimerClass(timerData), kGroupTimerNative | 0xFF00u, [&] { fn(instance); });
}
void TimerDynamicHook(void* obj, void* func, void* parms)
{
    const auto fn = *reinterpret_cast<ProcessEventFn*>(*static_cast<uint8_t**>(obj) + g_peSlot);
    Timed(func, Active() ? SafeClass(obj) : nullptr, kGroupTimerDynamic | 0xFF00u, [&] { fn(obj, func, parms); });
}
void TimerCallbackHook(void* callable, void* invoker, void* timerData)
{
    Timed(invoker, TimerClass(timerData), kGroupTimerCallback | 0xFF00u, [&] { reinterpret_cast<InvokerFn>(invoker)(callable); });
}

uint8_t* FindOne(const GameModule& game, const char* pattern, const char* what)
{
    const auto hits = FindAll(game.text, ParsePattern(pattern));
    if (hits.size() == 1) return hits[0];
    Log("[ticksplit] %s %s: not timed", what, hits.empty() ? "not found" : "ambiguous");
    return nullptr;
}

uint8_t* PrepareCall(const GameModule& game, uint8_t* call, uint8_t* slot, void* hook)
{
    uint8_t* const target = pat::FollowCall(call);
    if (!target || !game.text.Contains(target)) return nullptr;
    x64::Emitter em(slot, 16);
    em.jmpAbs(hook);
    return em.ok() ? target : nullptr;
}

rollback::RollbackOutcome RedirectCall(uint8_t* call, uint8_t* slot, bool liveExposed)
{
    rollback::PatchSite site{};
    if (util::FitsRel32(call + 5, slot)) {
        const auto rel32 = static_cast<int32_t>(slot - (call + 5));
        site = rollback::PatchSite::MakeCode(call + 1, &rel32, 4);
    }
    return rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), nullptr, {}, liveExposed, "ticksplit");
}

const std::string& NameOf(const void* cls, bool isVtable)
{
    if (const auto it = g_names.find(cls); it != g_names.end()) return it->second;
    char buf[160];
    const GameModule& game = Game();
    if (!cls) snprintf(buf, sizeof buf, "-");
    else if (isVtable) {
        const auto* const p = static_cast<const uint8_t*>(cls);
        if (p >= game.base && p < game.base + game.sizeOfImage) snprintf(buf, sizeof buf, "vt:exe+0x%X", static_cast<unsigned>(p - game.base));
        else snprintf(buf, sizeof buf, "vt:%p", cls);
    } else {
        if (!g_poolLogged) {
            g_poolLogged = true;
            if (const uint8_t* pool = ue::GetFNamePool())
                Log("[ticksplit] FName pool at exe+0x%X", static_cast<unsigned>(pool - game.base));
            else
                Log("[ticksplit] FName pool not found: classes written as addresses");
        }
        const ue::NameId id = ue::NameOf(cls);
        const size_t n = id.valid() ? ue::ReadFName(id.index, buf, sizeof buf - 12) : 0;
        if (n > 0) {
            for (size_t i = 0; i < n; ++i)
                if (static_cast<unsigned char>(buf[i]) < 32 || buf[i] == ',') buf[i] = '?';
            if (id.number) snprintf(buf + n, sizeof buf - n, "_%u", id.number - 1);
        } else {
            snprintf(buf, sizeof buf, "cls:%p", cls);
        }
    }
    return g_names.emplace(cls, buf).first->second;
}

uint32_t Rva(const void* p)
{
    const GameModule& game = Game();
    const auto* const b = static_cast<const uint8_t*>(p);
    return b >= game.base && b < game.base + game.sizeOfImage ? static_cast<uint32_t>(b - game.base) : 0;
}

void Write(const char* s, int n)
{
    if (!g_file || n <= 0) return;
    if (g_fileBytes + n > kMaxFileBytes) {
        if (!g_capLogged) { g_capLogged = true; Log("[ticksplit] the csv reached its %ld MB cap: no more rows this session", kMaxFileBytes >> 20); }
        return;
    }
    fwrite(s, 1, static_cast<size_t>(n), g_file);
    g_fileBytes += n;
}

bool OpenFile()
{
    if (g_file) return true;
    if (g_fileFailed || g_path.empty()) return false;
    const std::wstring prev = g_path.substr(0, g_path.size() - 4) + L".1.csv";
    MoveFileExW(g_path.c_str(), prev.c_str(), MOVEFILE_REPLACE_EXISTING);
    g_file = _wfsopen(g_path.c_str(), L"w", _SH_DENYWR);
    if (!g_file) { g_fileFailed = true; Log("[ticksplit] could not create %ls", g_path.c_str()); return false; }
    char head[3072];
    const int n = snprintf(
        head, sizeof head,
        "# OblivionPerfFix-ticksplit v1, OblivionPerfFix " OPF_VERSION ", pid=%lu, qpc_freq=%llu; read with tools/tick_split.py; "
        "2 s windows; groups: 0-7 TG_PrePhysics..TG_NewlySpawned (the group being released), 15 outside a release, 16 tickable, "
        "17-19 timer delegates (17 native: fn = the bound method, else the delegate vtable; 18 dynamic: class::function; 19 TFunction: fn = invoker)\n"
        "#W,end_ms,seconds,frames,slow_frames,period_ms,actor_ms,pair_ms,tg0_ms,tg1_ms,tg2_ms,tg3_ms,tg4_ms,tg5_ms,tg6_ms,tg7_ms,"
        "exec_calls,exec_ms,overflow_calls,overflow_ms,entries,b_actorstart_ms,b_setup_ms,b_startframe_ms,b_colltree_ms,"
        "b_latent_ms,b_timers_ms,b_tickables_ms,b_camera_ms,b_streaming_ms\n"
        "#E,end_ms,group,actual_group,fn_rva,class,calls,ms,max_ms\n"
        "#O,end_ms,fn_rva,calls,ms\n"
        "#T,frame,end_ms,period_ms,exec_calls,exec_ms,{group,fn_rva,class,ms}x3,b_actorstart_ms..b_streaming_ms\n"
        "#P,end_ms,enabled_frames,stage,calls,ms,max_ms (whole/los inclusive; rest derived per call; ignore=9 gather/add calls)\n"
        "#Q,end_ms,enabled_frames,checks_0traces,checks_1trace,checks_2traces,checks_3traces,visible,invisible,"
        "trace1_hits,trace1_blocking,trace1_penetrating,trace2_hits,trace2_blocking,trace2_penetrating,"
        "trace3_hits,trace3_blocking,trace3_penetrating\n",
        GetCurrentProcessId(), static_cast<unsigned long long>(util::QpcFreq()));
    Write(head, n);
    fflush(g_file);
    Log("[ticksplit] writing the tick split to %ls", g_path.c_str());
    return true;
}

void WriteWindow(Window& w)
{
    char line[1024];
    const double endMs = static_cast<double>(w.endUs) / 1000.0;
    int n = snprintf(line, sizeof line, "W,%.3f,%.3f,%llu,%llu,%.3f,%.3f,%.3f", endMs, (w.endUs - w.startUs) / 1e6,
                     static_cast<unsigned long long>(w.frames), static_cast<unsigned long long>(w.slowFrames),
                     w.periodUs / 1000.0, w.actorUs / 1000.0, w.pairUs / 1000.0);
    for (int i = 0; i < 8; ++i) n += snprintf(line + n, sizeof line - n, ",%.3f", w.tgUs[i] / 1000.0);
    n += snprintf(line + n, sizeof line - n, ",%llu,%.3f,%llu,%.3f,%u", static_cast<unsigned long long>(w.execCalls),
                  util::TicksToMs(w.execTicks), static_cast<unsigned long long>(w.overflowCalls), util::TicksToMs(w.overflowTicks), w.used);
    for (int b = 0; b < kBuckets; ++b) n += snprintf(line + n, sizeof line - n, ",%.3f", util::TicksToMs(w.bucket[b]));
    n += snprintf(line + n, sizeof line - n, "\n");
    Write(line, n);
    for (size_t i = 0; i < kSlots; ++i) {
        const Entry& e = w.e[i];
        if (!e.fn || !e.calls) continue;
        const uint32_t g = e.grp & 0xFF, a = (e.grp >> 8) & 0xFF;
        std::string name = NameOf(e.cls, g == kGroupTickable);
        if (g == kGroupTimerDynamic) name += "::" + NameOf(e.fn, false);
        n = snprintf(line, sizeof line, "E,%.3f,%u,%d,0x%X,%s,%u,%.4f,%.4f\n", endMs, g, a == 0xFF ? -1 : static_cast<int>(a),
                     Rva(e.fn), name.c_str(), e.calls, util::TicksToMs(e.ticks), util::TicksToMs(e.maxTicks));
        Write(line, n);
    }
    for (int k = 0; k < kOffKinds; ++k) {
        const void* const fn = g_off[k].fn.load(std::memory_order_acquire);
        if (!fn) continue;
        const uint64_t c = g_off[k].calls.load(std::memory_order_relaxed), t = g_off[k].ticks.load(std::memory_order_relaxed);
        if (c == g_offLastCalls[k]) continue;
        n = snprintf(line, sizeof line, "O,%.3f,0x%X,%llu,%.4f\n", endMs, Rva(fn),
                     static_cast<unsigned long long>(c - g_offLastCalls[k]), util::TicksToMs(t - g_offLastTicks[k]));
        g_offLastCalls[k] = c; g_offLastTicks[k] = t;
        Write(line, n);
    }
}

void WriteTop(const TRec& r)
{
    char line[1024];
    int n = snprintf(line, sizeof line, "T,%llu,%.3f,%.3f,%u,%.3f", static_cast<unsigned long long>(r.frame),
                     r.endUs / 1000.0, r.periodUs / 1000.0, r.execCalls, r.execUs / 1000.0);
    for (const Top& t : r.top) {
        if (t.fn) {
            const uint32_t g = t.grp & 0xFF;
            n += snprintf(line + n, sizeof line - n, ",%u,0x%X,%s,%.3f", g, Rva(t.fn), NameOf(t.cls, g == kGroupTickable).c_str(), t.us / 1000.0);
        } else n += snprintf(line + n, sizeof line - n, ",,,,");
    }
    for (int b = 0; b < kBuckets; ++b) n += snprintf(line + n, sizeof line - n, ",%.3f", r.bucketUs[b] / 1000.0);
    n += snprintf(line + n, sizeof line - n, "\n");
    Write(line, n);
}

}  // namespace

bool InstallTickSplit(bool beforeGameCode, const wchar_t* dir)
{
    if (g_installed) return true;
    if (dir) g_path = std::wstring(dir) + L"\\OblivionPerfFix-ticksplit.csv";
    if (!beforeGameCode) { Log("[ticksplit] HitchLedgerTickSplit: can only be installed at start-up (loaded late here), not installed"); return false; }
#ifdef OPF_SELFTEST
    const bool hasClock = LedgerClockUs() != 0 || g_testClock != nullptr;
#else
    const bool hasClock = LedgerClockUs() != 0;
#endif
    if (!hasClock) { Log("[ticksplit] HitchLedgerTickSplit needs HitchLedger=1 at start-up: not installed"); return false; }
    const GameModule& game = Game();
    st.region = AllocNearGame(256);
    if (!st.region) { Log("[ticksplit] no memory near the game's code: not installed"); return false; }
    uint8_t* const r = st.region;
    if (uint8_t* p = FindOne(game, kExecSite, "the tick task's ExecuteTick call")) {
        st.exec = p + kExecAt;
        x64::Emitter(r, 32).bytes({0x44, 0x8B, 0xCE}).jmpAbs(reinterpret_cast<void*>(&ExecHook));
    }
    if (uint8_t* p = FindOne(game, kTickableSite, "TickObjects' Tick call")) {
        st.tickable = p + kTickableAt;
        x64::Emitter(r + 32, 32).bytes({0x48, 0x8B, 0xCB, 0x0F, 0x28, 0xCE}).jmpAbs(reinterpret_cast<void*>(&TickableHook));
    }
    if (uint8_t* p = FindOne(game, kTimerNative, "the timer manager's delegate call")) {
        st.tNative = p + kTimerNativeAt;
        g_nativeSlot = st.tNative[9];
        x64::Emitter(r + 160, 32).bytes({0x48, 0x8B, 0x4B, 0x10, 0x4C, 0x8B, 0xC3}).jmpAbs(reinterpret_cast<void*>(&TimerNativeHook));
    }
    if (uint8_t* p = FindOne(game, kTimerDynamic, "the timer manager's ProcessEvent call")) {
        st.tDynamic = p + kTimerDynamicAt;
        g_peSlot = util::ReadUnaligned<uint32_t>(st.tDynamic + 3);
        if (g_peSlot > 0x1000 || (g_peSlot & 7)) st.tDynamic = nullptr;
        else x64::Emitter(r + 192, 32).jmpAbs(reinterpret_cast<void*>(&TimerDynamicHook));
    }
    if (uint8_t* p = FindOne(game, kTimerCallback, "the timer manager's TFunction call")) {
        st.tCallback = p + kTimerCallbackAt;
        x64::Emitter(r + 224, 32).bytes({0x48, 0x8B, 0xC8, 0x48, 0x8B, 0xD6, 0x4C, 0x8B, 0xC3}).jmpAbs(reinterpret_cast<void*>(&TimerCallbackHook));
    }
    struct CallSite { const char* pattern; size_t at; const char* what; uint8_t** site; void* hook; void** orig; size_t slot; };
    uint8_t* const timerBase = FindOne(game, kTimerSite, "UWorld::Tick's timer and tickables calls");
    const CallSite calls[] = {
        {kSetupSite, kSetupAt, "UWorld::Tick's SetupPhysicsTickFunctions call", &st.setup, reinterpret_cast<void*>(&SetupHook), reinterpret_cast<void**>(&g_setupOrig), 64},
        {kCollSite, kCollAt, "UWorld::Tick's EnsureCollisionTreeIsBuilt call", &st.coll, reinterpret_cast<void*>(&CollHook), reinterpret_cast<void**>(&g_collOrig), 80},
        {kLatentSite, kLatentAt, "UWorld::Tick's ProcessLatentActions call", &st.latent, reinterpret_cast<void*>(&LatentHook), reinterpret_cast<void**>(&g_latentOrig), 96},
        {nullptr, kTimerAt, "timer", &st.timer, reinterpret_cast<void*>(&TimerHook), reinterpret_cast<void**>(&g_timerOrig), 112},
        {nullptr, kTickObjAt, "tickobjects", &st.tickObj, reinterpret_cast<void*>(&TickObjectsHook), reinterpret_cast<void**>(&g_tickObjOrig), 128},
        {kStreamSite, kStreamAt, "UWorld::Tick's InternalUpdateStreamingState call", &st.stream, reinterpret_cast<void*>(&StreamHook), reinterpret_cast<void**>(&g_streamOrig), 144},
    };
    for (const CallSite& c : calls) {
        uint8_t* const base = c.pattern ? FindOne(game, c.pattern, c.what) : timerBase;
        if (!base) continue;
        uint8_t* const target = PrepareCall(game, base + c.at, r + c.slot, c.hook);
        if (!target) { Log("[ticksplit] %s: not a call to the game's code: not timed", c.what); continue; }
        *c.orig = target;
        *c.site = base + c.at;
    }
    if (!rollback::SealExecMemoryOrFree(r, 256, "ticksplit")) {
        st.region = nullptr;
        Log("[ticksplit] could not make stubs executable: not installed");
        return false;
    }
    auto place = [&](uint8_t*& site, uint8_t* stub, size_t n, const char* what, const uint8_t* pad = nullptr) {
        if (!site) return;
        uint8_t code[16] = {0xE8};
        rollback::PatchSite patchSite{};
        if (util::FitsRel32(site + 5, stub)) {
            util::WriteUnaligned<int32_t>(code + 1, static_cast<int32_t>(stub - (site + 5)));
            if (pad) memcpy(code + 5, pad, n - 5); else memset(code + 5, 0x90, n - 5);
            patchSite = rollback::PatchSite::MakeCode(site, code, n);
        }
        if (!rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&patchSite, 1), nullptr, {}, !beforeGameCode, "ticksplit").applied) {
            Log("[ticksplit] could not redirect %s", what);
            site = nullptr;
        }
    };
    static constexpr uint8_t kNop6[6] = {0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00};
    place(st.exec, r, 6, "the ExecuteTick call: tick functions not timed");
    place(st.tickable, r + 32, 11, "the tickables' Tick call: tickables not split", kNop6);
    for (const CallSite& c : calls)
        if (*c.site) {
            const rollback::RollbackOutcome ro = RedirectCall(*c.site, r + c.slot, !beforeGameCode);
            if (!ro.applied) { if (ro.canClearOriginals) *c.orig = nullptr; Log("[ticksplit] could not redirect %s", c.what); *c.site = nullptr; }
        }
    place(st.tNative, r + 160, 10, "the timers' delegate call");
    place(st.tDynamic, r + 192, 7, "the timers' ProcessEvent call");
    place(st.tCallback, r + 224, 5, "the timers' TFunction call");
    g_installed = st.exec != nullptr;
    Log("[ticksplit] %s: tick functions %s, tickables %s, buckets setup %s, colltree %s, latent %s, timers %s, tickobjects %s, "
        "streaming %s, timers' calls %s/%s/%s",
        g_installed ? "installed" : "NOT installed (the ExecuteTick call was not found)", st.exec ? "timed" : "-",
        st.tickable ? "timed" : "-", st.setup ? "timed" : "-", st.coll ? "timed" : "-", st.latent ? "timed" : "-",
        st.timer ? "timed" : "-", st.tickObj ? "timed" : "-", st.stream ? "timed" : "-",
        st.tNative ? "timed" : "-", st.tDynamic ? "timed" : "-", st.tCallback ? "timed" : "-");
    return g_installed;
}

void SetTickSplit(bool on)
{
    if (!g_installed) {
        static bool logged = false;
        if (on && !logged) { logged = true; Log("[ticksplit] HitchLedgerTickSplit=1 but the split was not installed at start-up (needs HitchLedger=1 too): restart"); }
        return;
    }
    if (g_on.exchange(on) != on) Log("[ticksplit] %s", on ? "splitting tick time" : "stopped");
}

void TickSplitGroup(int group, bool entering)
{
    if (!g_installed || !g_on.load(std::memory_order_relaxed)) return;
    if (!entering) { g_curGroup = kGroupOutside; return; }
    g_curGroup = group >= 0 && group < 8 ? static_cast<uint32_t>(group) : kGroupOutside;
    const uint64_t now = Now();
    if (group == 0 && g_setupEnd) { g_frameBucket[kStartFrame] += now - g_setupEnd; g_setupEnd = 0; }
    if (group == 5 && g_camTs) { g_frameBucket[kCamera] += now - g_camTs; g_camTs = 0; }
}

void TickSplitPreActor() { if (g_installed && g_on.load(std::memory_order_relaxed)) g_preTs = Now(); }

void TickSplitFrameEnd(const TickSplitFrame& fr)
{
    if (!g_installed) return;
    Window& w = g_win[g_active];
    const bool on = g_on.load(std::memory_order_relaxed);
    if (on && fr.recording) {
        if (!w.startUs) w.startUs = fr.endUs - fr.periodUs;
        w.endUs = fr.endUs; w.frames++; w.periodUs += fr.periodUs; w.actorUs += fr.actorUs; w.pairUs += fr.pairUs;
        for (int i = 0; i < 8; ++i) w.tgUs[i] += fr.tgUs[i];
        for (int b = 0; b < kBuckets; ++b) w.bucket[b] += g_frameBucket[b];
        if (fr.slow) {
            w.slowFrames++;
            TRec r{};
            r.frame = fr.frame; r.endUs = fr.endUs; r.periodUs = fr.periodUs;
            r.execUs = TicksUs(g_frameExecTicks); r.execCalls = static_cast<uint32_t>(g_frameExecCalls);
            for (uint32_t i = 0; i < g_nTouched; ++i) {
                const Entry* const e = g_touched[i];
                if (e->frameStamp != g_frameNo) continue;
                for (int k = 0; k < 3; ++k) {
                    if (!r.top[k].fn || TicksUs(e->frameTicks) > r.top[k].us) {
                        for (int m = 2; m > k; --m) r.top[m] = r.top[m - 1];
                        r.top[k] = {e->fn, e->cls, e->grp, TicksUs(e->frameTicks)};
                        break;
                    }
                }
            }
            for (int b = 0; b < kBuckets; ++b) r.bucketUs[b] = TicksUs(g_frameBucket[b]);
            const uint64_t h = g_thead.load(std::memory_order_relaxed);
            if (h - g_ttail.load(std::memory_order_acquire) < kTRing) { g_tring[h % kTRing] = r; g_thead.store(h + 1, std::memory_order_release); }
            else g_tdropped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (on && fr.recording && w.endUs - w.startUs >= kWindowUs) TickSplitWindowEnd();
    ++g_frameNo; g_nTouched = 0; g_frameExecTicks = g_frameExecCalls = 0;
    memset(g_frameBucket, 0, sizeof g_frameBucket);
    g_preTs = g_setupEnd = g_camTs = 0; g_depth = 0; g_curGroup = kGroupOutside;
}

void TickSplitWindowEnd()
{
    if (!g_installed || !g_on.load(std::memory_order_relaxed)) return;
    if (g_pending.load(std::memory_order_acquire) != -1) return;
    const int done = g_active;
    g_active ^= 1;
    g_pending.store(done, std::memory_order_release);
}

void TickSplitDrain()
{
    if (!g_installed) return;
    const int p = g_pending.load(std::memory_order_acquire);
    if (p < 0 && g_thead.load(std::memory_order_acquire) == g_ttail.load(std::memory_order_relaxed)) return;
    if (!OpenFile()) {
        g_ttail.store(g_thead.load());
        if (p >= 0) { memset(&g_win[p], 0, sizeof(Window)); g_pending.store(-1, std::memory_order_release); }
        return;
    }
    for (uint64_t t = g_ttail.load(std::memory_order_relaxed); t != g_thead.load(std::memory_order_acquire);) {
        const TRec r = g_tring[t % kTRing];
        g_ttail.store(++t, std::memory_order_release);
        WriteTop(r);
    }
    if (p >= 0) {
        WriteWindow(g_win[p]);
        memset(&g_win[p], 0, sizeof(Window));
        g_pending.store(-1, std::memory_order_release);
    }
    fflush(g_file);
}

#ifdef OPF_SELFTEST
bool TickSplitInfo(TickSplitInfoOut* out)
{
    if (!out) return false;
    *out = {g_installed, st.exec, st.tickable, st.setup, st.coll, st.latent, st.timer, st.tickObj, st.stream, st.region,
            st.tNative, st.tDynamic, st.tCallback, reinterpret_cast<void*>(&ExecHook), reinterpret_cast<void*>(&TickableHook)};
    return true;
}

void TickSplitTestSetup(uint64_t (*clock)(), const wchar_t* path)
{
    g_testClock = clock;
    if (path) {
        if (g_file) { fclose(g_file); g_file = nullptr; }
        g_path = path; g_fileBytes = 0; g_fileFailed = false;
    }
}

void TickSplitTestClose() { if (g_file) { fclose(g_file); g_file = nullptr; } }
#endif

}  // namespace opf
