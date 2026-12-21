// AutosaveFollowsMenu: suppresses level-up and scripted autosaves when all four menu autosave toggles
// (rest, wait, travel, interior/exterior) are off. Redirects the two autosave call sites through a gate.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr const char* kMenu =
    "41 0F B6 F1 41 0F B6 F8 0F B6 DA 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 90 88 1D ?? ?? ?? ?? 48 8D 15 ?? ?? ?? ?? "
    "48 8D 0D ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? FF 50 20 40 88 3D ?? ?? ?? ?? 48 8D 15 ?? ?? ?? ?? 48 8D 0D ?? ?? ?? ?? "
    "48 8B 05 ?? ?? ?? ?? FF 50 20 40 88 35 ?? ?? ?? ?? 48 8D 15 ?? ?? ?? ?? 48 8D 0D ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? "
    "FF 50 20 0F B6 44 24 60 88 05 ?? ?? ?? ?? 48 8D 15";
struct Store { size_t at, disp, len; };
constexpr Store kStores[4] = {{0x18, 2, 6}, {0x36, 3, 7}, {0x55, 3, 7}, {0x79, 2, 6}};

constexpr const char* kLevelUp =
    "44 38 35 ?? ?? ?? ?? 74 0C 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8B 5C 24 68 48 8B 6C 24 70 48 83 C4 40 41 5E 5F 5E C3";
constexpr size_t kLevelUpCall = 0x10;
constexpr const char* kScripted =
    "48 83 EC 28 80 3D ?? ?? ?? ?? 00 74 0C 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? B0 01 48 83 C4 28 C3";
constexpr size_t kScriptedCall = 0x14;

using AutosaveFn = void (*)(void* manager);

uint8_t *g_levelUpCall = nullptr, *g_scriptedCall = nullptr, *g_stub = nullptr;
AutosaveFn g_autosave = nullptr;
const uint8_t* g_switches[4] = {};
std::atomic<bool> g_enabled{true};
std::atomic<uint64_t> g_skippedLevelUp{0}, g_skippedScripted{0}, g_made{0};
uint64_t g_skippedLogged = 0;

bool AllMenuSwitchesOff()
{
    for (const uint8_t* s : g_switches)
        if (*s) return false;
    return true;
}

void Gate(void* manager, const char* what, std::atomic<uint64_t>& skipped)
{
    if (g_enabled.load(std::memory_order_relaxed) && AllMenuSwitchesOff()) {
        skipped.fetch_add(1, std::memory_order_relaxed);
        Log("[autosave] %s autosave not made: every autosave option in the menu is off", what);
        return;
    }
    g_made.fetch_add(1, std::memory_order_relaxed);
    g_autosave(manager);
}

void LevelUpHook(void* manager) { Gate(manager, "level-up", g_skippedLevelUp); }
void ScriptedHook(void* manager) { Gate(manager, "scripted", g_skippedScripted); }
bool Fail(const char* why) { Log("[autosave] %s: fix not installed", why); return false; }

}  // namespace

bool ApplyAutosaveFollowsMenu()
{
    if (g_stub) {
        Log("[autosave] fix already installed");
        return true;
    }
    const GameModule& game = Game();
    const auto menus = FindAll(game.text, ParsePattern(kMenu));
    const auto levelUps = FindAll(game.text, ParsePattern(kLevelUp));
    const auto scripteds = FindAll(game.text, ParsePattern(kScripted));
    if (menus.size() != 1 || levelUps.size() != 1 || scripteds.size() != 1) {
        Log("[autosave] the autosave code not found (%zu / %zu / %zu matches): fix not installed", menus.size(), levelUps.size(), scripteds.size());
        return false;
    }
    const uint8_t* switches[4];
    for (int i = 0; i < 4; ++i) {
        const Store& s = kStores[i];
        switches[i] = RipTarget(menus[0] + s.at, s.disp, s.len);
        if (!game.data.Contains(switches[i]) || RipTarget(menus[0] + s.at + s.len, 3, 7) != switches[i])
            return Fail("a menu switch's setting is not where the handler stores and saves it");
        for (int j = 0; j < i; ++j)
            if (switches[j] == switches[i]) return Fail("two menu switches share a setting");
    }
    uint8_t* const levelUpCall = levelUps[0] + kLevelUpCall;
    uint8_t* const scriptedCall = scripteds[0] + kScriptedCall;
    uint8_t* const autosave = pat::FollowCall(levelUpCall);
    if (!autosave || !game.text.Contains(autosave) || pat::FollowCall(scriptedCall) != autosave)
        return Fail("the two calls do not reach the same autosave function");
    if (RipTarget(levelUps[0] + 9, 3, 7) != RipTarget(scripteds[0] + 13, 3, 7))
        return Fail("the two calls do not pass the same save manager");
    const uint8_t* const levelUpSetting = RipTarget(levelUps[0], 3, 7);
    const uint8_t *lo = switches[0], *hi = switches[0];
    for (const uint8_t* s : switches) {
        if (s < lo) lo = s;
        if (s > hi) hi = s;
    }
    if (!game.data.Contains(levelUpSetting) || levelUpSetting < lo - 0x100 || levelUpSetting > hi + 0x100)
        return Fail("the level-up's setting is not among the menu's autosave settings");

    uint8_t* const stub = AllocNearGame(32);
    if (!stub) return Fail("no memory near the game's code");
    if (!util::FitsRel32(levelUpCall + 5, stub) || !util::FitsRel32(scriptedCall + 5, stub + 16)) {
        FreeOwnCode(stub);
        return Fail("stub out of reach");
    }
    x64::Emitter em(stub, 32);
    em.jmpAbs(reinterpret_cast<void*>(&LevelUpHook)).alignCC(16).jmpAbs(reinterpret_cast<void*>(&ScriptedHook));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(stub, 32, "autosave")) return Fail("stub protection");

    g_autosave = reinterpret_cast<AutosaveFn>(autosave);
    memcpy(g_switches, switches, sizeof switches);
    uint8_t levelUpPatch[5]{0xE8}, scriptedPatch[5]{0xE8};
    util::WriteUnaligned<int32_t>(levelUpPatch + 1, static_cast<int32_t>(stub - (levelUpCall + 5)));
    util::WriteUnaligned<int32_t>(scriptedPatch + 1, static_cast<int32_t>((stub + 16) - (scriptedCall + 5)));
    const rollback::PatchSite sites[2] = {
        rollback::PatchSite::MakeCode(levelUpCall, levelUpPatch, 5),
        rollback::PatchSite::MakeCode(scriptedCall, scriptedPatch, 5),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        sites, stub, {}, CurrentLoadStage() == LoadStage::Late, "autosave");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_autosave = nullptr;
            memset(g_switches, 0, sizeof g_switches);
        }
        return Fail(outcome.failedSite == 0 ? "could not write the level-up's call" : "could not write the scripted autosave's call");
    }
    g_levelUpCall = levelUpCall;
    g_scriptedCall = scriptedCall;
    g_stub = stub;
    Log("[autosave] level-up (exe+0x%llX) and scripted (exe+0x%llX) autosaves (exe+0x%llX) follow the menu's four autosave "
        "options (exe+0x%llX, 0x%llX, 0x%llX, 0x%llX): fix installed",
        static_cast<unsigned long long>(levelUpCall - game.base), static_cast<unsigned long long>(scriptedCall - game.base),
        static_cast<unsigned long long>(autosave - game.base), static_cast<unsigned long long>(switches[0] - game.base),
        static_cast<unsigned long long>(switches[1] - game.base), static_cast<unsigned long long>(switches[2] - game.base),
        static_cast<unsigned long long>(switches[3] - game.base));
    return true;
}

void SetAutosaveFollowsMenuEnabled(bool enabled) { g_enabled = enabled; }

void LogAutosaveFollowsMenuStats()
{
    const uint64_t skipped = g_skippedLevelUp.load() + g_skippedScripted.load();
    if (!g_stub || skipped == g_skippedLogged) return;
    Log("[autosave] autosaves not made with every menu option off: %llu after a level-up, %llu scripted (%llu made)",
        static_cast<unsigned long long>(g_skippedLevelUp.load()), static_cast<unsigned long long>(g_skippedScripted.load()),
        static_cast<unsigned long long>(g_made.load()));
    g_skippedLogged = skipped;
}

#ifdef OPF_SELFTEST
bool AutosaveFollowsMenuInfo(AutosaveMenuInfo* out)
{
    if (!g_stub) return false;
    out->levelUpCall = g_levelUpCall;
    out->scriptedCall = g_scriptedCall;
    out->stub = g_stub;
    out->autosave = reinterpret_cast<void*>(g_autosave);
    memcpy(out->switches, g_switches, sizeof g_switches);
    out->levelUpHook = reinterpret_cast<void*>(&LevelUpHook);
    out->scriptedHook = reinterpret_cast<void*>(&ScriptedHook);
    out->skippedLevelUp = g_skippedLevelUp.load();
    out->skippedScripted = g_skippedScripted.load();
    out->made = g_made.load();
    return true;
}

void AutosaveFollowsMenuTestSetup(void* fakeAutosave, const uint8_t* const* fakeSwitches)
{
    static AutosaveFn realAutosave = nullptr;
    static const uint8_t* realSwitches[4] = {};
    if (fakeAutosave) {
        realAutosave = g_autosave;
        memcpy(realSwitches, g_switches, sizeof g_switches);
        g_autosave = reinterpret_cast<AutosaveFn>(fakeAutosave);
        memcpy(g_switches, fakeSwitches, sizeof g_switches);
    } else {
        g_autosave = realAutosave;
        memcpy(g_switches, realSwitches, sizeof g_switches);
    }
}
#endif

}  // namespace opf
