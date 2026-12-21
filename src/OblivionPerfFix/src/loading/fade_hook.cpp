// Fade-to-game delegate hook & VFreezeInMenuSubsystem reader (used by collision_prepare, load_fast, stream_behind_loading, etc.).
#include "common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

using ExecFn = void (*)(void* delegateInstance);
using ExecIfSafeFn = bool (*)(void* delegateInstance);

const char* const kUnfreeze =
    "40 53 48 83 EC 20 48 8B 59 18 80 BB ?? ?? 00 00 00 74 ?? 33 C9 E8 ?? ?? ?? ?? 33 D2 48 8B C8 E8 ?? ?? ?? ?? "
    "C6 83 ?? ?? 00 00 00 C6 83 ?? ?? 00 00 00 48 83 C4 20 5B C3";
const char* const kFadeToGame =
    "48 8B C4 48 89 58 10 48 89 70 18 48 89 78 20 55 41 54 41 55 41 56 41 57 48 8D A8 18 FF FF FF 48 81 EC C0 01 00 00 "
    "0F 29 70 C8 0F 29 78 B8 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 85 90 00 00 00 4C 8B F1 48 8B 09 48 8B 01 FF 90 88 01 00 00 "
    "48 8B C8 E8 ?? ?? ?? ?? 49 8B 1E 48 8B C8 48 8B F8 48 8D 93 ?? ?? 00 00 E8 ?? ?? ?? ?? 48 85 C0 74 ?? "
    "48 8B 93 ?? ?? 00 00 48 8B CF E8 ?? ?? ?? ?? 33 F6 48 89 B3 ?? ?? 00 00";
constexpr size_t kFadeTimerLea = 0x5F, kFadeTimerMov = 0x70, kFadeTimerClear = 0x81, kFadeGetWorld = 0x48;
const char* const kExec = "48 83 C1 ?? E9 ?? ?? ?? ??";
const char* const kExecIfSafe = "48 83 EC 28 48 83 C1 ?? E8 ?? ?? ?? ?? B0 01 48 83 C4 28 C3";

struct State {
    bool found = false, installed = false, tried = false;
    uint8_t *unfreeze = nullptr, *fadeToGame = nullptr, *exec = nullptr, *execIfSafe = nullptr, *getFreeze = nullptr;
    void **execSlot = nullptr, **execIfSafeSlot = nullptr;
    uint32_t fadeCapture = 0, flagOffset = 0, flag2Offset = 0, timerOffset = 0, modeOffset = 0, stackNumOffset = 0, getWorldSlot = 0;
    ExecFn origExec = nullptr;
    ExecIfSafeFn origExecIfSafe = nullptr;
};
State g;
std::atomic<uint32_t> g_fadeToGameCalls{0};

uint32_t FindFreezeStackNumOffset(const GameModule& game)
{
    static const char kName[] = "IsFreezing";
    const Pattern impl = ParsePattern("83 B9 ?? ?? 00 00 00 0F 95 C0 C3");
    uint32_t found = 0;
    int distinct = 0;
    for (uint8_t* p = game.rdata.begin + 1; p + sizeof kName <= game.rdata.end; ++p) {
        if (p[-1] != 0 || memcmp(p, kName, sizeof kName) != 0) continue;
        const uintptr_t name = reinterpret_cast<uintptr_t>(p);
        for (uint8_t* q = game.rdata.begin; q + 16 <= game.rdata.end; q += 8) {
            if (*reinterpret_cast<const uintptr_t*>(q) != name) continue;
            uint8_t* thunk = *reinterpret_cast<uint8_t**>(q + 8);
            if (!game.text.Contains(thunk) || !game.text.Contains(thunk + 0x40)) continue;
            for (int k = 0; k < 0x3B; ++k) {
                uint8_t* target = pat::FollowCall(thunk + k);
                if (!target || !game.text.Contains(target) || !MatchesAt(target, impl)) continue;
                const uint32_t off = util::ReadUnaligned<uint32_t>(target + 2);
                if (off != found) { found = off; ++distinct; }
            }
        }
    }
    return distinct == 1 ? found : 0;
}

void** FindSlot(const GameModule& game, const uint8_t* target)
{
    void** found = nullptr;
    int hits = 0;
    const uintptr_t want = reinterpret_cast<uintptr_t>(target);
    for (uint8_t* p = game.rdata.begin; p + 8 <= game.rdata.end; p += 8)
        if (*reinterpret_cast<const uintptr_t*>(p) == want) { found = reinterpret_cast<void**>(p); ++hits; }
    return hits == 1 ? found : nullptr;
}

bool Find(const GameModule& game)
{
    auto rva = [&](const void* p) { return static_cast<unsigned>(static_cast<const uint8_t*>(p) - game.base); };
    const auto unfreezeHits = FindAll(game.text, ParsePattern(kUnfreeze));
    const auto fadeHits = FindAll(game.text, ParsePattern(kFadeToGame));
    if (unfreezeHits.size() != 1 || fadeHits.size() != 1) {
        Log("[fade] game code not recognised (unfreeze timer %zu, fade-to-game %zu matches): hook not installed",
            unfreezeHits.size(), fadeHits.size());
        return false;
    }
    uint8_t* const u = unfreezeHits[0];
    uint8_t* const f = fadeHits[0];
    g.flagOffset = util::ReadUnaligned<uint32_t>(u + 12);
    g.flag2Offset = util::ReadUnaligned<uint32_t>(u + 45);
    if (util::ReadUnaligned<uint32_t>(u + 38) != g.flagOffset || g.flagOffset > 0x1000 || g.flag2Offset > 0x1000 || u[9] != 0x18) {
        Log("[fade] unfreeze timer at exe+0x%X does not clear its own flag (+0x%X / +0x%X): hook not installed", rva(u),
            g.flagOffset, util::ReadUnaligned<uint32_t>(u + 38));
        return false;
    }
    g.timerOffset = util::ReadUnaligned<uint32_t>(f + kFadeTimerLea + 3);
    g.getWorldSlot = (f[kFadeGetWorld] == 0xFF && f[kFadeGetWorld + 1] == 0x90) ? util::ReadUnaligned<uint32_t>(f + kFadeGetWorld + 2) : 0;
    if (g.getWorldSlot == 0 || g.getWorldSlot > 0x800 || g.getWorldSlot % 8) {
        Log("[fade] fade-to-game at exe+0x%X: GetWorld call not recognised: hook not installed", rva(f));
        return false;
    }
    if (util::ReadUnaligned<uint32_t>(f + kFadeTimerMov + 3) != g.timerOffset ||
        util::ReadUnaligned<uint32_t>(f + kFadeTimerClear + 3) != g.timerOffset || g.timerOffset > 0x1000) {
        Log("[fade] fade-to-game at exe+0x%X: gate timer handle offsets differ: hook not installed", rva(f));
        return false;
    }
    for (uint8_t* t : FindAll(game.text, ParsePattern(kExec))) if (RipTarget(t, 5, 9) == f) { g.exec = t; break; }
    for (uint8_t* t : FindAll(game.text, ParsePattern(kExecIfSafe))) if (RipTarget(t, 9, 13) == f) { g.execIfSafe = t; break; }
    if (!g.exec || !g.execIfSafe || g.exec[3] != g.execIfSafe[7]) {
        Log("[fade] fade-to-game delegate thunks not found: hook not installed");
        return false;
    }
    g.fadeCapture = g.exec[3];
    g.execSlot = FindSlot(game, g.exec);
    g.execIfSafeSlot = FindSlot(game, g.execIfSafe);
    if (!g.execSlot || !g.execIfSafeSlot || g.execIfSafeSlot != g.execSlot + 1) {
        Log("[fade] fade-to-game delegate vtable not found: hook not installed");
        return false;
    }
    g.unfreeze = u;
    g.fadeToGame = f;
    g.getFreeze = RipTarget(u + 0x15, 1, 5);
    const uint8_t* requestMode = RipTarget(u + 0x1F, 1, 5);
    g.stackNumOffset = FindFreezeStackNumOffset(game);
    if (!game.text.Contains(requestMode) || !MatchesAt(requestMode, ParsePattern("39 51 ?? 74 03 89 51 ?? C3")) || !g.stackNumOffset ||
        g.stackNumOffset > 0x1000) {
        Log("[fade] freeze subsystem layout not recognised (RequestMode exe+0x%X, freeze stack +0x%X): hook not installed",
            rva(requestMode), g.stackNumOffset);
        return false;
    }
    g.modeOffset = requestMode[2];
    g.origExec = reinterpret_cast<ExecFn>(g.exec);
    g.origExecIfSafe = reinterpret_cast<ExecIfSafeFn>(g.execIfSafe);
    g.found = true;
    Log("[fade] fade-to-game exe+0x%X (gate timer handle +0x%X), unfreeze timer exe+0x%X (flags +0x%X, +0x%X), "
        "delegate slots exe+0x%X/+0x%X, freeze subsystem mode +0x%X, freeze stack +0x%X",
        rva(f), g.timerOffset, rva(u), g.flagOffset, g.flag2Offset, rva(g.execSlot), rva(g.execIfSafeSlot), g.modeOffset,
        g.stackNumOffset);
    return true;
}

const uint8_t* FreezeSubsystem()
{
    using GetFreezeFn = void* (*)(void*);
    return g.getFreeze ? static_cast<const uint8_t*>(reinterpret_cast<GetFreezeFn>(g.getFreeze)(nullptr)) : nullptr;
}

bool ReadFreezeState(int32_t* mode, int32_t* stack)
{
    __try {
        const uint8_t* sub = FreezeSubsystem();
        if (!sub) return false;
        *mode = *reinterpret_cast<const int32_t*>(sub + g.modeOffset);
        *stack = *reinterpret_cast<const int32_t*>(sub + g.stackNumOffset);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool TransitionFrozen(const uint8_t* lcd)
{
    if (lcd[g.flagOffset] == 0 || *reinterpret_cast<const uint64_t*>(lcd + g.timerOffset) == 0) return false;
    int32_t mode = -1, stack = -1;
    return ReadFreezeState(&mode, &stack) && mode == 1 && stack == 0;
}

void* WorldOf(uint8_t* lcd)
{
    using GetWorldFn = void* (*)(void*);
    __try {
        void** vtable = *reinterpret_cast<void***>(lcd);
        return reinterpret_cast<GetWorldFn>(vtable[g.getWorldSlot / sizeof(void*)])(lcd);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

bool PrepareFirst(void* delegateInstance)
{
    if (!CollisionPrepareEnabled()) return false;
    uint8_t* const lcd = *reinterpret_cast<uint8_t**>(static_cast<uint8_t*>(delegateInstance) + g.fadeCapture);
    if (!lcd || !TransitionFrozen(lcd)) return false;
    void* const world = WorldOf(lcd);
    return world && PrepareCollisionBegin(world);
}

bool BeginFade(void* delegateInstance, uint64_t kind, uint64_t* t0Out)
{
    *t0Out = LedgerClockUs();
    void* const lcd = *reinterpret_cast<void**>(static_cast<uint8_t*>(delegateInstance) + g.fadeCapture);
    const bool earlyDone = LoadFastEarlyCollisionAlreadyDone();
    const bool prepared = !earlyDone && (PrepareCollisionActive() || PrepareFirst(delegateInstance));
    LoadFastOnFadeToGame(lcd);
    g_fadeToGameCalls.fetch_add(1, std::memory_order_relaxed);
    CrashEvent(kEvKey, prepared, kind, 0, "screen end");
    return prepared;
}

void ExecHook(void* delegateInstance)
{
    uint64_t t0 = 0;
    const bool prepared = BeginFade(delegateInstance, 0, &t0);
    g.origExec(delegateInstance);
    if (prepared) PrepareCollisionEnd();
    if (t0) LedgerFadeToGame(LedgerClockUs() - t0);
}

bool ExecIfSafeHook(void* delegateInstance)
{
    uint64_t t0 = 0;
    const bool prepared = BeginFade(delegateInstance, 1, &t0);
    const bool result = g.origExecIfSafe(delegateInstance);
    if (prepared) PrepareCollisionEnd();
    if (t0) LedgerFadeToGame(LedgerClockUs() - t0);
    return result;
}

}  // namespace

bool InstallFadeHook()
{
    if (g.installed) return true;
    g.tried = true;
    if (!g.found && !Find(Game())) return false;
    const rollback::PatchSite sites[2] = {
        rollback::PatchSite::MakePointer(g.execSlot, reinterpret_cast<void*>(&ExecHook)),
        rollback::PatchSite::MakePointer(g.execIfSafeSlot, reinterpret_cast<void*>(&ExecIfSafeHook)),
    };
    if (!rollback::ApplyPatchTransaction(sites, nullptr, {}, CurrentLoadStage() == LoadStage::Late, "fade").applied) {
        Log("[fade] writing the delegate vtable failed: hook not installed");
        return false;
    }
    g.installed = true;
    Log("[fade] fade-to-game hook installed");
    return true;
}

bool FindFreezeSubsystem()
{
    if (!g.found && !g.tried) { g.tried = true; Find(Game()); }
    return g.found;
}

bool ReadMenuFreeze(int32_t* namedFreezes, int32_t* mode) { return g.found && ReadFreezeState(mode, namedFreezes); }

bool FadeHookInfo(FadeHookSites* out)
{
    if (!g.found || !out) return false;
    *out = {g.fadeToGame, g.unfreeze, g.exec, g.execIfSafe, g.execSlot, g.execIfSafeSlot,
            g.flagOffset, g.flag2Offset, g.timerOffset, g.fadeCapture, g.modeOffset, g.stackNumOffset,
            g.getWorldSlot, reinterpret_cast<void*>(&ExecHook), reinterpret_cast<void*>(&ExecIfSafeHook)};
    return true;
}

uint32_t FadeToGameCalls(bool* hooked)
{
    if (hooked) *hooked = g.installed;
    return g_fadeToGameCalls.load(std::memory_order_relaxed);
}

#ifdef OPF_SELFTEST
void FadeHookTestFunctions(void* fakeExec, void* fakeExecIfSafe, void* fakeGetFreeze)
{
    g.getFreeze = static_cast<uint8_t*>(fakeGetFreeze);
    if (fakeExec) g.origExec = reinterpret_cast<ExecFn>(fakeExec);
    if (fakeExecIfSafe) g.origExecIfSafe = reinterpret_cast<ExecIfSafeFn>(fakeExecIfSafe);
}
#endif

}  // namespace opf
