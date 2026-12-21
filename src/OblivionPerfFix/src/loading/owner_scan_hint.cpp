// OwnerScanHint (S-058): caches last owning dialogue topic for start-up topic-info reset scans (ends after >2 s gap).
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <intrin.h>

namespace opf {
namespace {

constexpr char kScan[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 48 89 7C 24 20 48 8B 3D ?? ?? ?? ?? 48 8B E9 48 81 C7 F8 00 00 00 74 66 "
    "48 8B 37 48 85 F6 74 5E 48 8B 7F 08 4C 8D 5E 50 8B 5D 10 4D 85 DB 74 41 90 4D 8B 13 4D 85 D2 74 38 45 8B 4A 1C 4D 8B "
    "5B 08 45 85 C9 74 26 33 C0 45 85 C9 74 1F 41 3B C1 73 13 49 8B 4A 10 4C 8B 04 C1 4D 85 C0 74 06 41 39 58 10 74 0F FF "
    "C0 41 3B C1 72 E6 4D 85 DB 75 C0 45 33 C0 4C 3B C5 74 1C 48 85 FF 75 9A 33 C0 48 8B 5C 24 08 48 8B 6C 24 10 48 8B 74 "
    "24 18 48 8B 7C 24 20 C3 48 8B C6 EB E6";
constexpr size_t kHandlerMov = 0x14, kPrologue = 10;
constexpr char kResetSite[] =
    "48 8B D9 8B 41 0C C1 E8 0E A8 01 75 ?? B8 FF FF 00 00 66 39 41 40 74 15 E8 ?? ?? ?? ?? 48 85 C0 74 0B 48 8B D0 48 8B CB E8";
constexpr size_t kResetCall = 0x18;
constexpr uint32_t kTopicArrays = 0x50, kItems = 0x10, kCount = 0x1C, kFormId = 0x10;

struct LinkNode { uint8_t* item; LinkNode* next; };
using ScanFn = uint8_t* (*)(uint8_t* info);

bool g_installed = false;
std::atomic<int> g_mode{0};
ScanFn g_orig = nullptr;
void* g_site = nullptr;
std::atomic<bool> g_open{true};
std::atomic<int64_t> g_lastQpc{0};
int64_t g_gapTicks = 0;
thread_local uint8_t* t_hint = nullptr;
std::atomic<uint64_t> s_calls{0}, s_hits{0}, s_misses{0}, s_other{0};

bool TopicHolds(const uint8_t* topic, const uint8_t* info)
{
    const uint32_t id = *reinterpret_cast<const uint32_t*>(info + kFormId);
    const LinkNode* n = reinterpret_cast<const LinkNode*>(topic + kTopicArrays);
    for (;;) {
        const uint8_t* const arr = n->item;
        if (!arr) return false;
        const uint32_t count = *reinterpret_cast<const uint32_t*>(arr + kCount);
        const LinkNode* const next = n->next;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t* const e = (*reinterpret_cast<uint8_t* const* const*>(arr + kItems))[i];
            if (e && *reinterpret_cast<const uint32_t*>(e + kFormId) == id) return e == info;
        }
        if (!next) return false;
        n = next;
    }
}

}  // namespace

uint8_t* OwnerScanHintCall(uint8_t* info, void* returnAddress)
{
    if (g_mode.load(std::memory_order_relaxed) == 0) return g_orig(info);
    if (returnAddress != g_site) {
        t_hint = nullptr;
        s_other.fetch_add(1, std::memory_order_relaxed);
        return g_orig(info);
    }
    const int64_t now = static_cast<int64_t>(util::NowTicks());
    const int64_t last = g_lastQpc.exchange(now, std::memory_order_relaxed);
    if (last && now - last > g_gapTicks && g_open.load(std::memory_order_relaxed)) {
        g_open = false;
        Log("[ownerhint] the start-up burst of info resets is over (a gap of %.1f s): the game's walk from now on",
            static_cast<double>(now - last) / static_cast<double>(g_gapTicks) * 2.0);
    }
    if (!g_open.load(std::memory_order_relaxed)) { t_hint = nullptr; return g_orig(info); }
    s_calls.fetch_add(1, std::memory_order_relaxed);
    if (uint8_t* const hint = t_hint; hint && TopicHolds(hint, info)) {
        s_hits.fetch_add(1, std::memory_order_relaxed);
        return hint;
    }
    uint8_t* const r = g_orig(info);
    s_misses.fetch_add(1, std::memory_order_relaxed);
    t_hint = r;
    return r;
}

namespace {

uint8_t* ScanHook(uint8_t* info) { return OwnerScanHintCall(info, _ReturnAddress()); }

struct Found { uint8_t* fn = nullptr; uint8_t* site = nullptr; uint8_t** handler = nullptr; };

bool Discover(const GameModule& game, Found* f, const char** why)
{
    uint8_t* const fn = pat::FindUnique(game.text, kScan);
    if (!fn) { *why = "the topic-of-info walk was not found once"; return false; }
    auto** const handler = reinterpret_cast<uint8_t**>(RipTarget(fn + kHandlerMov, 3, 7));
    if (!game.data.Contains(handler)) { *why = "its data handler pointer is not in .data"; return false; }
    uint8_t* site = nullptr;
    int n = 0;
    for (uint8_t* s : FindAll(game.text, ParsePattern(kResetSite)))
        if (RipTarget(s + kResetCall, 1, 5) == fn) site = s + kResetCall + 5, ++n;
    if (n != 1) { *why = "the info reset's call of the walk was not found once"; return false; }
    *f = {fn, site, handler};
    return true;
}

bool Patch(const Found& f, const char** why)
{
    uint8_t* const region = AllocNearGame(64);
    if (!region) { *why = "no memory near the game's code"; return false; }
    uint8_t* const stub = region + 32;
    const int64_t rel = stub - (f.fn + 5);
    if (!util::FitsRel32(rel)) { FreeOwnCode(region); *why = "out of reach"; return false; }
    x64::Emitter e(region, 64);
    e.raw(f.fn, kPrologue);
    e.jmpAbs(f.fn + kPrologue);
    e.alignCC(32);
    e.jmpAbs(reinterpret_cast<const void*>(&ScanHook));
    if (!rollback::SealExecMemoryOrFree(region, 64, "ownerhint")) { *why = "could not make the stubs executable"; return false; }
    g_orig = reinterpret_cast<ScanFn>(region);
    uint8_t bytes[5] = {0xE9};
    util::WriteUnaligned<int32_t>(bytes + 1, static_cast<int32_t>(rel));
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(f.fn, bytes, sizeof bytes);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), region, {}, false, "ownerhint");
    if (!ro.applied) {
        if (ro.canClearOriginals) g_orig = nullptr;
        *why = "could not write the entry";
        return false;
    }
    return true;
}

int ModeOf(int key) { return key == 1 ? 1 : 0; }
void InitClock() { g_gapTicks = 2 * util::QpcFreq(); }

}  // namespace

bool InstallOwnerScanHint(bool beforeGameCode, int key)
{
    if (g_installed) return true;
    if (key == 0) { Log("[ownerhint] OwnerScanHint off in OblivionPerfFix.ini (takes a restart to switch on)"); return false; }
    if (!beforeGameCode) { Log("[ownerhint] OwnerScanHint: only installed when the game starts (loaded late here), not installed"); return false; }
    const GameModule& game = Game();
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { Log("[ownerhint] OwnerScanHint not installed: %s", why); return false; }
    InitClock();
    g_site = f.site;
    g_mode = ModeOf(key);
    if (!Patch(f, &why)) { Log("[ownerhint] OwnerScanHint not installed: %s", why); return false; }
    g_installed = true;
    Log("[ownerhint] topic-of-info walk exe+0x%X (info reset's call returns to exe+0x%X): installed, %s",
        static_cast<unsigned>(f.fn - game.base), static_cast<unsigned>(f.site - game.base),
        g_mode == 1 ? "last topic checked first" : "compare (the game's walk kept, the hint compared)");
    return true;
}

void SetOwnerScanHint(int key)
{
    const int mode = ModeOf(key);
    if (!g_installed || g_mode.load() == mode) return;
    g_mode = mode;
    if (g_open.exchange(false)) Log("[ownerhint] OwnerScanHint now %d (the start-up hints are over: the game's walk from now on)", mode);
    else Log("[ownerhint] OwnerScanHint now %d", mode);
}

void LogOwnerScanHintStats()
{
    if (!g_installed) return;
    const uint64_t calls = s_calls.exchange(0), hits = s_hits.exchange(0), misses = s_misses.exchange(0), other = s_other.exchange(0);
    if (!calls && !other) return;
    Log("[ownerhint] since last report: %llu info resets (%llu answered by the hint, %llu by the game's walk), %llu other callers",
        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses),
        static_cast<unsigned long long>(other));
}

#ifdef OPF_SELFTEST
bool OwnerScanHintInstalled() { return g_installed; }

bool OwnerScanHintTestDiscover(const GameModule& game, uint32_t rva[3])
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { printf("    OwnerScanHint discover: %s\n", why); return false; }
    rva[0] = static_cast<uint32_t>(f.fn - game.base);
    rva[1] = static_cast<uint32_t>(f.site - game.base);
    rva[2] = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(f.handler) - game.base);
    return true;
}

bool OwnerScanHintTestInstall(const GameModule& game, int mode, void** site)
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) return false;
    InitClock();
    g_site = f.site;
    *site = f.site;
    g_mode = ModeOf(mode);
    if (!g_installed) {
        if (!Patch(f, &why)) return false;
        g_installed = true;
    }
    return true;
}

uint8_t* OwnerScanHintTestOrig(uint8_t* info) { return g_orig(info); }

void OwnerScanHintTestReset(int mode)
{
    g_mode = ModeOf(mode);
    t_hint = nullptr;
    g_open = true;
    g_lastQpc = 0;
}

void OwnerScanHintTestCounts(uint64_t* hits, uint64_t* misses, uint64_t* compared, uint64_t* mismatch)
{
    *hits = s_hits.exchange(0);
    *misses = s_misses.exchange(0);
    *compared = 0;
    *mismatch = 0;
    s_calls = 0;
    s_other = 0;
}

bool OwnerScanHintTestOpen() { return g_open.load(); }
void OwnerScanHintTestAge(int64_t ticks) { g_lastQpc = g_lastQpc.load() - ticks; }
#endif

}  // namespace opf
