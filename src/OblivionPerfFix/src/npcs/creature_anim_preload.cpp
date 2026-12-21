// CreatureAnimPreload ([Fixes] CreatureAnimPreload, default 0; 1 = on). Located at start-up, then live 0/1 (one byte).
//
// When a returning creature's skeleton is still cached after all its instances unloaded, QueuedCreature's queue step
// passes flag7 = 0 to QueueModelAnims, skipping background queuing of .kf animation files and causing foreground loads
// with background-loader pauses on the old-engine thread. Summoned creatures pass flag7 = 1. Flipping that one immediate
// byte from 0 to 1 queues missing .kf files on the background loader just like summons and first loads.
#include "common.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"

#include <atomic>

namespace opf {
namespace {

constexpr char kSite[] =
    "8B 43 10 4C 8B CB 48 8B 0D ?? ?? ?? ?? 48 8B D7 48 C1 F8 10 44 0F B6 C0 48 8B 43 28 C6 44 24 30 ?? "
    "C6 44 24 28 01 48 89 44 24 20 E8 ?? ?? ?? ??";
constexpr size_t kFlag7 = 32;  // immediate of "mov byte [rsp+30h], imm8"
constexpr size_t kCall = 43;   // E8 rel32 -> QueueModelAnims
constexpr char kQueuePrologue[] =
    "40 55 53 57 41 54 41 55 41 56 41 57 48 8D AC 24 60 FE FF FF 48 81 EC A0 02 00 00";
constexpr char kDecision[] = "40 38 B5 10 02 00 00 0F 84 ?? ?? ?? ?? 40 38 B5 08 02 00 00 0F 84";
constexpr size_t kDecisionSearch = 0x400;

uint8_t* g_site = nullptr;
std::atomic<int> g_on{-1};  // -1 = not written yet

}  // namespace

uint8_t* CreatureAnimPreloadLocate(const GameModule& game, const char** why)
{
    const auto hits = FindAll(game.text, ParsePattern(kSite));
    if (hits.size() != 1) {
        *why = hits.empty() ? "the creature queue step was not found" : "the creature queue step is not unique";
        return nullptr;
    }
    uint8_t* const at = hits[0];
    uint8_t* const fn = pat::FollowCall(at + kCall);
    if (!fn || !game.text.Contains(fn) || !game.text.Contains(fn + kDecisionSearch) ||
        !MatchesAt(fn, ParsePattern(kQueuePrologue))) {
        *why = "the queue step's call target is not the animation queue function";
        return nullptr;
    }
    const Pattern decision = ParsePattern(kDecision);
    int found = 0;
    for (size_t i = 0; i < kDecisionSearch; ++i)
        if (MatchesAt(fn + i, decision)) ++found;
    if (found != 1) {
        *why = "the animation queue function's flag test is not where expected";
        return nullptr;
    }
    if (at[kFlag7] != 0) {
        *why = at[kFlag7] == 1 ? "the game already queues creature animation files (flag byte 1)"
                               : "the flag byte holds an unexpected value";
        return nullptr;
    }
    return at + kFlag7;
}

bool FindCreatureAnimPreload()
{
    if (g_site) return true;
    const GameModule& game = Game();
    const char* why = "";
    uint8_t* const site = CreatureAnimPreloadLocate(game, &why);
    if (!site) {
        Log("[creatureanim] %s: CreatureAnimPreload unavailable (nothing changed)", why);
        return false;
    }
    g_site = site;
    Log("[creatureanim] creature queue step's flag byte at exe+0x%X (%u)",
        static_cast<unsigned>(npc::RvaOf(game, site)), *site);
    return true;
}

void SetCreatureAnimPreload(bool enabled)
{
    if (!g_site) return;
    const uint8_t v = enabled ? 1 : 0;
    uint8_t cur = 0;
    if (!rollback::SafeCopyBytes(&cur, g_site, 1) || (cur != 0 && cur != 1)) {
        Log("[creatureanim] unexpected flag byte: CreatureAnimPreload not switched");
        return;
    }
    if (cur == v && g_on.load() == static_cast<int>(enabled)) return;
    if (cur != v) {
        const bool beforeGameCode = g_on.load() < 0 && CurrentLoadStage() != LoadStage::Late;
        const rollback::RollbackOutcome ro = rollback::CommitSingleSiteAtomic(
            g_site, &cur, &v, 1, beforeGameCode, nullptr, {}, "creatureanim");
        if (!ro.applied) {
            uint8_t after = 0;
            if (rollback::SafeCopyBytes(&after, g_site, 1) && (after == 0 || after == 1))
                g_on = static_cast<int>(after);
            Log("[creatureanim] atomic flag-byte write failed: CreatureAnimPreload not switched");
            return;
        }
    }
    const bool first = g_on.exchange(enabled ? 1 : 0) < 0;
    if (enabled || !first)
        Log("[creatureanim] %s", enabled ? "a creature's missing animation files are loaded in the background (as for summons)"
                                         : "creature animation files as before (a returning creature type may load them in the foreground)");
}

#ifdef OPF_SELFTEST
uint8_t* CreatureAnimPreloadSite() { return g_site; }
#endif

}  // namespace opf
