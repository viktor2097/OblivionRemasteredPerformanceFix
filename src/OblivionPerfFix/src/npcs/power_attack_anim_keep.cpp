// PowerAttackAnimKeep ([Fixes] PowerAttackAnimKeep, default 0; 1 = on).
// Installed at start-up when != 0 (version.dll route), then live 0/1.
//
// Keeps power-attack .kf entries (animation groups 0x16..0x1A) in the old engine's animation map at count 0 when their
// last holder releases them, matching the state the game already leaves them in after person builds and keeps across
// loading purges. Prevents foreground reloads with background-loader pauses on the old-engine thread.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

constexpr char kRelease[] =
    "48 8B 44 24 30 F0 FF 48 18 40 84 F6 74 2D 48 8B 44 24 30 8B 48 18 85 C9 75 21 48 8B 4F 08 48 8B D3 48 8B 01 FF 50 28 "
    "48 8B 4C 24 30 48 85 C9 74 0A BA 01 00 00 00 E8 ?? ?? ?? ??";
constexpr size_t kPatch = 14;         // "mov rax,[rsp+30h]; mov ecx,[rax+18h]" (8 bytes)
constexpr size_t kReleaseDestroy = 54;
constexpr char kPurge[] =
    "8B 41 18 85 C0 75 ?? 48 8B 5D 28 48 8B 4B 10 48 85 C9 74 ?? E8 ?? ?? ?? ?? 83 F8 16 7C ?? 48 8B 4B 10 E8 ?? ?? ?? ?? "
    "83 F8 1B 7C ?? 48 8B 4E 08 48 8B 01 48 8B D7 FF 50 28 BA 01 00 00 00 48 8B CB E8 ?? ?? ?? ??";
constexpr size_t kPurgeGroup1 = 20, kPurgeGroup2 = 34, kPurgeDestroy = 65;
constexpr char kGetter[] = "0F B7 41 10 0F B6 C0 C3";

constexpr size_t kEntrySequence = 0x10, kEntryCount = 0x18, kSequenceGroup = 0x10;
constexpr uint8_t kPowerFirst = 0x16, kPowerLast = 0x1A;

std::atomic<int> g_on{0};
std::atomic<uint64_t> g_kept{0};
bool g_installed = false;
uint8_t* g_site = nullptr;

uint32_t __fastcall CountHook(const uint8_t* entry)
{
    const uint32_t count = *reinterpret_cast<const volatile uint32_t*>(entry + kEntryCount);
    if (count != 0 || !g_on.load(std::memory_order_relaxed)) return count;
    const uint8_t* const sequence = *reinterpret_cast<const uint8_t* const*>(entry + kEntrySequence);
    if (!sequence) return 0;
    const uint8_t group = static_cast<uint8_t>(*reinterpret_cast<const uint16_t*>(sequence + kSequenceGroup));
    if (group < kPowerFirst || group > kPowerLast) return 0;
    g_kept.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

bool Discover(const GameModule& game, PowerAttackAnimKeepDiscovery* out, const char** why)
{
    *out = {};
    const auto rel = FindAll(game.text, ParsePattern(kRelease));
    out->releases = static_cast<int>(rel.size());
    if (rel.size() != 1) {
        *why = rel.empty() ? "the animation release's tail was not found" : "the animation release's tail is not unique";
        return false;
    }
    const auto purge = FindAll(game.text, ParsePattern(kPurge));
    out->purges = static_cast<int>(purge.size());
    if (purge.size() != 1) {
        *why = purge.empty() ? "the loading purge's power-attack rule was not found"
                             : "the loading purge's power-attack rule is not unique";
        return false;
    }
    uint8_t* const getter = pat::FollowCall(purge[0] + kPurgeGroup1);
    if (!getter || getter != pat::FollowCall(purge[0] + kPurgeGroup2) || !game.text.Contains(getter) ||
        !game.text.Contains(getter + 8) || !MatchesAt(getter, ParsePattern(kGetter))) {
        *why = "the purge's group getter is not the one expected";
        return false;
    }
    uint8_t* const destroy = pat::FollowCall(rel[0] + kReleaseDestroy);
    if (!destroy || !game.text.Contains(destroy) || destroy != pat::FollowCall(purge[0] + kPurgeDestroy)) {
        *why = "the release and the purge do not destroy an entry with the same function";
        return false;
    }
    out->site = rel[0] + kPatch;
    out->purge = purge[0];
    out->getter = getter;
    out->destroy = destroy;
    return true;
}

bool Install(const GameModule& game, const char** why, bool liveExposed = false)
{
    PowerAttackAnimKeepDiscovery d{};
    if (!Discover(game, &d, why)) return false;
    uint8_t* const mem = AllocNearGame(64);
    if (!mem) { *why = "no memory near the game's code"; return false; }
    if (!util::FitsRel32(d.site + 5, mem)) {
        FreeOwnCode(mem);
        *why = "out of reach";
        return false;
    }
    // stub: mov rcx, rax (the entry); jmp [rip] -> CountHook
    x64::Emitter em(mem, 64);
    em.bytes({0x48, 0x89, 0xC1}).jmpAbs(reinterpret_cast<void*>(&CountHook));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(mem, 64, "poweranim")) {
        *why = "could not make the stub executable";
        return false;
    }
    uint8_t b[8] = {0xE8, 0, 0, 0, 0, 0x8B, 0xC8, 0x90};  // call stub; mov ecx, eax; nop
    util::WriteUnaligned<int32_t>(b + 1, static_cast<int32_t>(mem - (d.site + 5)));
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(d.site, b, sizeof b);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), mem, {}, liveExposed, "poweranim");
    if (!ro.applied) { *why = "write failed"; return false; }
    g_site = d.site;
    g_installed = true;
    return true;
}

}  // namespace

void SetPowerAttackAnimKeep(int mode) { g_on.store(mode ? 1 : 0, std::memory_order_relaxed); }

bool InstallPowerAttackAnimKeep(bool beforeGameCode, int mode)
{
    if (g_installed) return true;
    if (!mode) {
        Log("[poweranim] PowerAttackAnimKeep off in OblivionPerfFix.ini (takes a restart to switch on)");
        return false;
    }
    if (!beforeGameCode) {
        Log("[poweranim] PowerAttackAnimKeep: only installed when the game starts (loaded late here), not installed");
        return false;
    }
    const char* why = "";
    if (!Install(Game(), &why, /*liveExposed=*/!beforeGameCode)) {
        Log("[poweranim] PowerAttackAnimKeep: %s, not installed (nothing changed)", why);
        return false;
    }
    SetPowerAttackAnimKeep(mode);
    Log("[poweranim] PowerAttackAnimKeep installed (animation release exe+0x%X: a power-attack file whose last holder lets go "
        "stays in the animation map at count 0): PowerAttackAnimKeep=%d",
        static_cast<unsigned>(npc::RvaOf(Game(), g_site)), g_on.load());
    return true;
}

void LogPowerAttackAnimKeepStats()
{
    if (!g_installed) return;
    static uint64_t last = 0;
    const uint64_t k = g_kept.load();
    if (k != last) {
        Log("[poweranim] power-attack animation files left loaded when their last holder let go: %llu (total %llu)",
            static_cast<unsigned long long>(k - last), static_cast<unsigned long long>(k));
        last = k;
    }
}

#ifdef OPF_SELFTEST
bool PowerAttackAnimKeepDiscover(const GameModule& game, PowerAttackAnimKeepDiscovery* out)
{
    const char* why = "";
    return Discover(game, out, &why);
}

bool PowerAttackAnimKeepTestInstall()
{
    const char* why = "";
    return g_installed || Install(Game(), &why);
}

uint32_t PowerAttackAnimKeepTestCount(const uint8_t* entry) { return CountHook(entry); }
uint64_t PowerAttackAnimKeepKept() { return g_kept.load(); }
#endif

}  // namespace opf
