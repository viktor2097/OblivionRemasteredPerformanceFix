// WaterLineGate (S-012 / S-029): skips FindWaterLine line traces when no APhysicsVolume water brush AABB touches the line.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace opf {
namespace {

constexpr char kEntry[] =
    "4C 8B DC 55 53 49 8D 6B D8 48 81 EC 18 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 00 C7 81 30 12 00 00 00 00 80 BF "
    "4C 8D 45 88 49 89 7B 18 48 8D 55 8C 4D 89 7B E8 4C 8B F9 48 8B 89 80 01 00 00 48 8B 01 FF 90 40 06 00 00 49 8B 8F 80 01 "
    "00 00 48 8B 81 A0 01 00 00 48 85 C0 74 1B 0F 10 80 80 02 00 00";
constexpr size_t kPrologue = 9, kMidAt = 0x93, kLenAt = 0x1A2, kWaterAt = 0x26D, kStoreAt = 0x28B;
constexpr char kMid[] =
    "49 8B BF B0 00 00 00 48 8D 44 24 58 0F 10 00 F2 0F 10 48 10 F2 0F 11 4D 80 0F 57 C9 0F 11 44 24 70 48 8B 81 30 03 00 00 "
    "0F 10 80 B0 02 00 00 F2 0F 5A C8 F2 0F 11 44 24 68 0F 57 C0 F3 0F 59 88 C0 05 00 00 33 C0 48 89 44 24 48 48 89 44 24 50 "
    "F3 41 0F 58 8F 48 11 00 00";
constexpr char kLen[] = "F3 41 0F 10 87 44 11 00 00";
constexpr char kWater[] = "F6 80 DC 02 00 00 01 75 15";
constexpr char kStore[] = "8B 43 08 41 89 87 30 12 00 00";
constexpr char kAddVolume[] =
    "48 89 5C 24 08 57 48 83 EC 20 48 8B FA 48 8B D9 48 85 D2 74 24 E8 ?? ?? ?? ?? 4C 8B 47 10 4C 8D 48 30 48 63 40 38 41 3B "
    "40 38 7F 0D 48 8B D0 49 8B 40 30 4C 39 0C D0 74 4A 33 C0 48 8D 4C 24 38 48 8B D7 48 89 44 24 38 E8 ?? ?? ?? ?? 48 63 BB "
    "20 02 00 00 8D 47 01 89 83 20 02 00 00 3B 83 24 02 00 00";
constexpr char kEndPlay[] =
    "40 55 56 48 83 EC 28 8B EA 48 8B F1 E8 ?? ?? ?? ?? 48 85 C0 0F 84 ?? ?? ?? ?? 48 8B D6 48 8B C8 E8 ?? ?? ?? ?? 83 FD 03 "
    "74 08 85 ED 0F 85 ?? ?? ?? ?? 48 89 5C 24 40 33 D2 48 89 7C 24 48 4C 89 74 24 50 4C 8B B6 B0 02 00 00";
constexpr char kBounds[] =
    "F6 83 A2 01 00 00 01 75 ?? 48 8B 03 4C 8D 83 60 02 00 00 48 8D 54 24 20 48 8B CB FF 90 68 05 00 00 0F 10 00 0F 11 83 "
    "08 01 00 00 0F 10 48 10 0F 11 8B 18 01 00 00 0F 10 40 20 0F 11 83 28 01 00 00";

constexpr uint32_t kWaterLine = 0x1230, kOwner = 0x180, kRoot = 0x1A0, kLoc = 0x280, kCapsule = 0x330, kScaleZ = 0x2B0,
                   kHalfHeight = 0x5C0, kOffStart = 0x1148, kOffLen = 0x1144, kWorld = 0xB0, kOwnerVt = 0x640,
                   kList = 0x218, kWaterFlag = 0x2DC, kBrush = 0x2B0, kBoundsOff = 0x108, kAttachBound = 0x1A2,
                   kMinusOne = 0xBF800000u, kSampleEvery = 64;
constexpr double kPad = 10.0;
constexpr int32_t kMaxVolumes = 1024;
constexpr size_t kArrayChunks = 0x10, kArrayNum = 0x24, kItemSize = 24, kItemFlags = 8, kItemSerial = 16, kChunkItems = 65536;
constexpr int32_t kItemDead = 0x60000000;

using FindFn = void (*)(uint8_t* mc);
using CylFn = void (*)(void* owner, float* radius, float* halfHeight);

struct State {
    FindFn orig = nullptr;
    uint8_t* objArray = nullptr;
    uint32_t pending = 0;
    bool installed = false;
#ifdef OPF_SELFTEST
    bool testThread = false, testOffThread = false;
    uint64_t testFrame = 0;
#endif
};
State s;
std::atomic<int> g_mode{0};
std::atomic<bool> g_selfOff{false};
bool g_ranOnce = false;

struct Cache {
    bool valid = false, unknown = false;
    uint64_t frame = 0;
    const uint8_t *world = nullptr, *data = nullptr;
    int32_t num = 0;
    uint8_t entries[8 * kMaxVolumes];
    uint32_t water = 0;
    const uint8_t* brush[kMaxVolumes];
};
Cache g_cache;

std::atomic<uint64_t> c_calls{0}, c_skips{0}, c_runNear{0}, c_runPending{0}, c_runOther{0}, c_runThread{0}, c_runFirst{0},
    c_sampled{0}, c_sampledDiff{0}, c_verified{0}, c_verifyDiff{0}, c_verifyRunDry{0}, c_verifyWet{0}, c_volumes{0},
    c_waterVolumes{0}, c_traceTicks{0}, c_traced{0}, c_gateTicks{0}, c_rebuilds{0};
std::atomic<int> g_described{0};

enum class Decision { Skip, Near, Pending, Other, Thread, First };

template <class T> T Rd(const uint8_t* p) { return util::ReadUnaligned<T>(p); }

uint8_t* ResolveWeak(const uint8_t* weak, bool* dead)
{
    *dead = false;
    const int32_t idx = Rd<int32_t>(weak), serial = Rd<int32_t>(weak + 4);
    if (idx < 0 || serial == 0 || idx >= Rd<int32_t>(s.objArray + kArrayNum)) return nullptr;
    uint8_t* const* const chunks = Rd<uint8_t* const*>(s.objArray + kArrayChunks);
    if (!chunks) return nullptr;
    const uint8_t* const chunk = chunks[idx / kChunkItems];
    if (!chunk) return nullptr;
    const uint8_t* const item = chunk + kItemSize * (idx % kChunkItems);
    uint8_t* const obj = Rd<uint8_t*>(item);
    if (!obj || Rd<int32_t>(item + kItemSerial) != serial) return nullptr;
    *dead = (Rd<int32_t>(item + kItemFlags) & kItemDead) != 0;
    return obj;
}

uint64_t Frame()
{
#ifdef OPF_SELFTEST
    if (s.testThread) return s.testFrame;
#endif
    return NpcPacingFrame();
}

void Rebuild(const uint8_t* world, const uint8_t* data, int32_t num, uint64_t frame)
{
    Cache& c = g_cache;
    c.valid = false; c.unknown = false; c.water = 0;
    for (int32_t i = 0; i < num; ++i) {
        bool dead = false;
        const uint8_t* const vol = ResolveWeak(data + 8 * static_cast<size_t>(i), &dead);
        if (!vol) continue;
        if (dead) { c.unknown = true; break; }
        if (!(vol[kWaterFlag] & 1)) continue;
        const uint8_t* const brush = Rd<const uint8_t*>(vol + kBrush);
        if (!brush) { c.unknown = true; break; }
        c.brush[c.water++] = brush;
    }
    memcpy(c.entries, data, 8 * static_cast<size_t>(num));
    c.world = world; c.data = data; c.num = num; c.frame = frame; c.valid = true;
    c_rebuilds.fetch_add(1, std::memory_order_relaxed);
}

Decision DecideInner(uint8_t* mc, uint32_t* volumes, uint32_t* water)
{
    const uint8_t* const world = Rd<const uint8_t*>(mc + kWorld);
    const uint8_t* const owner = Rd<const uint8_t*>(mc + kOwner);
    if (!world || !owner || !s.objArray || !s.pending) return Decision::Other;
    if (Rd<const void*>(world + s.pending)) return Decision::Pending;
    const uint8_t* const root = Rd<const uint8_t*>(owner + kRoot);
    const uint8_t* const cap = Rd<const uint8_t*>(owner + kCapsule);
    if (!cap) return Decision::Other;
    double x = 0, y = 0, z = 0;
    if (root) { x = Rd<double>(root + kLoc); y = Rd<double>(root + kLoc + 8); z = Rd<double>(root + kLoc + 16); }
    float t = static_cast<float>(Rd<double>(cap + kScaleZ)) * Rd<float>(cap + kHalfHeight);
    t = t + Rd<float>(mc + kOffStart);
    const double z0 = z + static_cast<double>(-t);
    const double z1 = z0 - static_cast<double>(Rd<float>(mc + kOffLen));
    const double zlo = z0 < z1 ? z0 : z1, zhi = z0 < z1 ? z1 : z0;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(zlo) || !std::isfinite(zhi)) return Decision::Other;
    const uint8_t* const data = Rd<const uint8_t*>(world + kList);
    const int32_t num = Rd<int32_t>(world + kList + 8);
    if (num < 0 || num > kMaxVolumes || (num && !data)) return Decision::Other;
    *volumes = static_cast<uint32_t>(num);
    const uint64_t frame = Frame();
    Cache& c = g_cache;
    if (!c.valid || c.frame != frame || c.world != world || c.data != data || c.num != num ||
        (num && memcmp(c.entries, data, 8 * static_cast<size_t>(num)) != 0))
        Rebuild(world, data, num, frame);
    if (c.unknown) return Decision::Other;
    *water = c.water;
    for (uint32_t i = 0; i < c.water; ++i) {
        const uint8_t* const brush = c.brush[i];
        if (brush[kAttachBound] & 1) return Decision::Other;
        const uint8_t* const b = brush + kBoundsOff;
        const double ox = Rd<double>(b), oy = Rd<double>(b + 8), oz = Rd<double>(b + 16);
        const double ex = Rd<double>(b + 24), ey = Rd<double>(b + 32), ez = Rd<double>(b + 40);
        if (!(ex >= 0 && ey >= 0 && ez >= 0) || (ex == 0 && ey == 0 && ez == 0)) return Decision::Other;
        if (!(x < ox - ex - kPad || x > ox + ex + kPad || y < oy - ey - kPad || y > oy + ey + kPad ||
              zhi < oz - ez - kPad || zlo > oz + ez + kPad))
            return Decision::Near;
    }
    return Decision::Skip;
}

Decision Decide(uint8_t* mc, uint32_t* volumes, uint32_t* water)
{
#ifdef OPF_SELFTEST
    if (s.testThread ? s.testOffThread : !NpcPacingOnGameThread()) return Decision::Thread;
#else
    if (!NpcPacingOnGameThread()) return Decision::Thread;
#endif
    if (!g_ranOnce) return Decision::First;
    __try { return DecideInner(mc, volumes, water); } __except (EXCEPTION_EXECUTE_HANDLER) {
        g_cache.valid = false;
        return Decision::Other;
    }
}

uint32_t LineBits(const uint8_t* mc) { return Rd<uint32_t>(mc + kWaterLine); }

void SkipLikeGame(uint8_t* mc)
{
    util::WriteUnaligned<uint32_t>(mc + kWaterLine, kMinusOne);
    void* const owner = Rd<void*>(mc + kOwner);
    const uint8_t* const vt = Rd<const uint8_t*>(static_cast<const uint8_t*>(owner));
    float radius = 0, halfHeight = 0;
    Rd<CylFn>(vt + kOwnerVt)(owner, &radius, &halfHeight);
}

void Count(Decision d)
{
    switch (d) {
    case Decision::Skip: break;
    case Decision::Near: c_runNear.fetch_add(1, std::memory_order_relaxed); break;
    case Decision::Pending: c_runPending.fetch_add(1, std::memory_order_relaxed); break;
    case Decision::Thread: c_runThread.fetch_add(1, std::memory_order_relaxed); break;
    case Decision::First: c_runFirst.fetch_add(1, std::memory_order_relaxed); break;
    default: c_runOther.fetch_add(1, std::memory_order_relaxed); break;
    }
}

void Describe(const uint8_t* mc)
{
#ifdef OPF_SELFTEST
    if (s.testThread) return;
#endif
    if (g_described.load(std::memory_order_relaxed) >= 4) return;
    __try {
        const uint8_t* const owner = Rd<const uint8_t*>(mc + kOwner);
        const uint8_t* const comp = Rd<const uint8_t*>(mc + 0xB8);
        const uint8_t* const base = Game().base;
        const uint8_t* const cyl = owner ? Rd<const uint8_t*>(Rd<const uint8_t*>(owner) + kOwnerVt) : nullptr;
        const uint8_t* const chan = comp ? Rd<const uint8_t*>(Rd<const uint8_t*>(comp) + 0x5C0) : nullptr;
        static const uint8_t* seen[4] = {};
        for (const uint8_t* p : seen) if (p == cyl) return;
        const int k = g_described.fetch_add(1);
        if (k >= 4) return;
        seen[k] = cyl;
        Log("[waterline] character %d: owner's +0x640 -> exe+0x%llX, channel getter +0x5C0 -> exe+0x%llX, line start offset "
            "%.1f, length %.1f", k + 1, (unsigned long long)(cyl - base), (unsigned long long)(chan - base),
            static_cast<double>(Rd<float>(mc + kOffStart)), static_cast<double>(Rd<float>(mc + kOffLen)));
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        g_described = 4;
    }
}

void Hook(uint8_t* mc)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode == 0 || g_selfOff.load(std::memory_order_relaxed)) { s.orig(mc); return; }
    c_calls.fetch_add(1, std::memory_order_relaxed);
    uint32_t volumes = 0, water = 0;
    const uint64_t g0 = mode == 2 ? util::NowTicks() : 0;
    const Decision d = Decide(mc, &volumes, &water);
    if (d != Decision::Thread) Describe(mc);
    c_volumes.fetch_add(volumes, std::memory_order_relaxed);
    c_waterVolumes.fetch_add(water, std::memory_order_relaxed);
    if (mode == 2) {
        const uint64_t t0 = util::NowTicks();
        s.orig(mc);
        const uint64_t t1 = util::NowTicks();
        if (d != Decision::Thread) g_ranOnce = true;
        c_gateTicks.fetch_add(t0 - g0, std::memory_order_relaxed);
        c_traceTicks.fetch_add(t1 - t0, std::memory_order_relaxed);
        c_traced.fetch_add(1, std::memory_order_relaxed);
        c_verified.fetch_add(1, std::memory_order_relaxed);
        Count(d);
        const bool wet = LineBits(mc) != kMinusOne;
        if (wet) c_verifyWet.fetch_add(1, std::memory_order_relaxed);
        if (d == Decision::Skip) {
            c_skips.fetch_add(1, std::memory_order_relaxed);
            if (wet && c_verifyDiff.fetch_add(1, std::memory_order_relaxed) < 5)
                Log("[waterline] check: the gate would have skipped a trace that found water (line %.2f; owner %p, %u volumes, "
                    "%u water)", static_cast<double>(Rd<float>(mc + kWaterLine)), Rd<const void*>(mc + kOwner), volumes, water);
        } else if (!wet) {
            c_verifyRunDry.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    Count(d);
    if (d != Decision::Skip) { s.orig(mc); if (d != Decision::Thread) g_ranOnce = true; return; }
    if (c_skips.fetch_add(1, std::memory_order_relaxed) % kSampleEvery == kSampleEvery - 1) {
        s.orig(mc);
        c_sampled.fetch_add(1, std::memory_order_relaxed);
        if (LineBits(mc) != kMinusOne) {
            c_sampledDiff.fetch_add(1, std::memory_order_relaxed);
            if (!g_selfOff.exchange(true))
                Log("[waterline] self-check: a trace the gate would have skipped found water (line %.2f, %u volumes, %u water): "
                    "WaterLineGate off for the rest of the session", static_cast<double>(Rd<float>(mc + kWaterLine)), volumes, water);
        }
        return;
    }
    SkipLikeGame(mc);
}

const char* ModeText(int mode)
{
    return mode == 1 ? "a character's water-line trace is skipped when no water volume can be on its line (result -1, as the game's)"
         : mode == 2 ? "check only: every water-line trace runs; the gate's answer is compared with it"
                     : "every water-line trace runs, as in the game";
}

uint8_t* Detour(uint8_t* site, size_t prologue, void* hook)
{
    uint8_t* const region = AllocNearGame(64);
    if (!region) { Log("[waterline] no memory near the game's code"); return nullptr; }
    if (!util::FitsRel32(region - (site + 5))) { FreeOwnCode(region); Log("[waterline] trampoline out of reach"); return nullptr; }
    x64::Emitter e(region, 64);
    e.jmpAbs(hook);
    e.alignCC(16);
    e.raw(site, prologue);
    e.jmpAbs(site + prologue);
    if (!rollback::SealExecMemoryOrFree(region, 64, "waterline")) { Log("[waterline] could not make the trampoline executable"); return nullptr; }
    return region;
}

uint64_t g_statFrame = 0;

}  // namespace

uint8_t* WaterLineGateFind(const GameModule& game, char* why, size_t whySize)
{
    auto fail = [&](const char* text) -> uint8_t* { snprintf(why, whySize, "%s", text); return nullptr; };
    uint8_t* const f = pat::FindUnique(game.text, kEntry);
    if (!f) return fail("FindWaterLine not found once");
    if (!MatchesAt(f + kMidAt, ParsePattern(kMid)) || !MatchesAt(f + kLenAt, ParsePattern(kLen)) ||
        !MatchesAt(f + kWaterAt, ParsePattern(kWater)) || !MatchesAt(f + kStoreAt, ParsePattern(kStore)))
        return fail("FindWaterLine's body not as expected");
    if (!pat::FindUnique(game.text, kAddVolume)) return fail("UWorld::AddPhysicsVolume not found once");
    if (!pat::FindUnique(game.text, kEndPlay)) return fail("APhysicsVolume::EndPlay not found once");
    if (FindAll(game.text, ParsePattern(kBounds)).empty()) return fail("USceneComponent::UpdateBounds not found");
    return f;
}

bool InstallWaterLineGate(bool beforeGameCode)
{
    if (s.installed) return true;
    if (!beforeGameCode) { Log("[waterline] WaterLineGate: start-up only (loaded late here), not installed"); return false; }
    char why[128] = "";
    uint8_t* const site = WaterLineGateFind(Game(), why, sizeof why);
    if (!site) { Log("[waterline] %s: WaterLineGate not installed", why); return false; }
    uint8_t* const objArray = FindObjectArrayFromDtor();
    if (!objArray) { Log("[waterline] GUObjectArray not found: WaterLineGate not installed"); return false; }
    StreamHeavySkipFields hf;
    uint8_t* const add = FindAddToWorld(false);
    if (!add || !StreamHeavySkipFindFields(add, 0x4000, &hf) || !hf.ok) {
        Log("[waterline] UWorld's pending-visibility field not found: WaterLineGate not installed");
        return false;
    }
    char hook[160];
    if (const char* d = ForeignHookOverlap(site, 5, hook, sizeof hook)) { Log("[waterline] %s: not installed", d); return false; }
    uint8_t* const region = Detour(site, kPrologue, reinterpret_cast<void*>(&Hook));
    if (!region) { Log("[waterline] WaterLineGate not installed"); return false; }
    s.orig = reinterpret_cast<FindFn>(region + 16);
    s.objArray = objArray;
    s.pending = hf.pending;
    uint8_t bytes[5] = {0xE9};
    util::WriteUnaligned<int32_t>(bytes + 1, static_cast<int32_t>(region - (site + 5)));
    const rollback::PatchSite patchSite = rollback::PatchSite::MakeCode(site, bytes, sizeof bytes);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&patchSite, 1), region, {}, !beforeGameCode, "waterline");
    if (!ro.applied) {
        if (ro.canClearOriginals) { s.orig = nullptr; s.objArray = nullptr; s.pending = 0; }
        Log("[waterline] could not patch FindWaterLine: WaterLineGate not installed");
        return false;
    }
    s.installed = true;
    g_statFrame = NpcPacingFrame();
    Log("[waterline] FindWaterLine exe+0x%X hooked (WaterLineGate installed, live; CurrentLevelPendingVisibility +0x%X)",
        static_cast<unsigned>(site - Game().base), s.pending);
    return true;
}

void SetWaterLineGate(int mode)
{
    mode = mode == 1 ? 1 : mode == 2 ? 2 : 0;
    if (!s.installed || g_mode.load() == mode) return;
    g_mode = mode;
    Log("[waterline] WaterLineGate=%d: %s%s", mode, ModeText(mode), g_selfOff.load() ? " (but off after a self-check difference)" : "");
}

void LogWaterLineGateStats()
{
    if (!s.installed) return;
    const uint64_t frame = NpcPacingFrame();
    const double frames = static_cast<double>(frame - g_statFrame);
    g_statFrame = frame;
    const uint64_t calls = c_calls.exchange(0), skips = c_skips.exchange(0), nearRuns = c_runNear.exchange(0),
                   pend = c_runPending.exchange(0), other = c_runOther.exchange(0), sampled = c_sampled.exchange(0),
                   sdiff = c_sampledDiff.exchange(0), ver = c_verified.exchange(0), vdiff = c_verifyDiff.exchange(0),
                   dry = c_verifyRunDry.exchange(0), vols = c_volumes.exchange(0), water = c_waterVolumes.exchange(0),
                   tt = c_traceTicks.exchange(0), traced = c_traced.exchange(0), gt = c_gateTicks.exchange(0),
                   thr = c_runThread.exchange(0), first = c_runFirst.exchange(0), wet = c_verifyWet.exchange(0),
                   rebuilds = c_rebuilds.exchange(0);
    if (!calls) return;
    const double fr = frames > 0 ? frames : 1.0, c = static_cast<double>(calls);
    const double ttUs = util::TicksToUs(tt), gtUs = util::TicksToUs(gt);
    Log("[waterline] since last report (%.0f frames): %llu water-line calls (%.1f/frame), gate says no water %.1f%% "
        "(%llu), runs: near a water volume %llu, level pending %llu, other %llu, off thread %llu, first %llu; volumes in the "
        "list %.1f (water %.1f) per call, list resolved %llu times; self-checks %llu (%llu different) (WaterLineGate=%d%s)",
        frames, (unsigned long long)calls, c / fr, 100.0 * skips / c, (unsigned long long)skips, (unsigned long long)nearRuns,
        (unsigned long long)pend, (unsigned long long)other, (unsigned long long)thr, (unsigned long long)first, vols / c,
        water / c, (unsigned long long)rebuilds, (unsigned long long)sampled, (unsigned long long)sdiff, g_mode.load(),
        g_selfOff.load() ? ", self-off" : "");
    if (ver)
        Log("[waterline] check: %llu compared, %llu where the gate would skip and the game found water (must be 0); ran and "
            "found none %llu; found water %llu; the game's function %.2f us a call (%.3f ms/frame), the gate's test %.2f us a call",
            (unsigned long long)ver, (unsigned long long)vdiff, (unsigned long long)dry, (unsigned long long)wet,
            traced ? ttUs / traced : 0.0, ttUs / 1000.0 / fr, gtUs / c);
}

#ifdef OPF_SELFTEST
void WaterLineGateTestSetup(void* fakeOrig, uint8_t* fakeObjArray, uint32_t pendingOffset)
{
    s.orig = reinterpret_cast<FindFn>(fakeOrig);
    s.objArray = fakeObjArray;
    s.pending = pendingOffset;
    s.testThread = fakeOrig != nullptr;
    s.testOffThread = false;
    s.testFrame = 0;
    s.installed = fakeOrig != nullptr;
    g_selfOff = false; g_ranOnce = true; g_cache.valid = false; c_skips = 0;
}
void WaterLineGateTestSetFrame(uint64_t frame) { s.testFrame = frame; }
void WaterLineGateTestSetOffThread(bool off) { s.testOffThread = off; }
void WaterLineGateTestSetRanOnce(bool ran) { g_ranOnce = ran; }
void WaterLineGateTestSetMode(int mode) { g_mode = mode; }
void WaterLineGateTestCall(uint8_t* mc) { Hook(mc); }
bool WaterLineGateTestSelfOff() { return g_selfOff.load(); }
uint64_t WaterLineGateTestVerifyDiff() { return c_verifyDiff.exchange(0); }
#endif

}  // namespace opf
