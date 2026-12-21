// NpcBodiesOneLock ([Fixes] NpcBodiesOneLock, default 1): builds a character's physics bodies and constraints under one
// recursive hold of the Chaos scene write lock instead of ~550 per-body/per-constraint lock acquires.
// Pinned to build 19115871 via whole-function FNV-1a hashes of InitArticulated and its callees.
#include "common.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

constexpr char kInitArticulated[] =
    "40 53 57 41 55 48 81 EC ?? ?? 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 ?? ?? 00 00 48 8B FA 48 89 54 24 ?? 48 8B D9 E8";
struct Pinned {
    const char* name;
    uint32_t size;
    uint64_t fnv;
};
constexpr Pinned kIa = {"InitArticulated", 0x38B, 0x113BE8D723F05B6Aull};
constexpr Pinned kIpa = {"InstantiatePhysicsAsset_Internal", 0x642, 0x661ADBE1D446E9C0ull};
constexpr Pinned kBodies = {"InstantiatePhysicsAssetBodies_Internal", 0x3A9, 0xB3C79B05F9A5BD52ull};
constexpr Pinned kConstraint = {"FConstraintInstance::InitConstraint", 0x25A, 0xE02B38F67CB3F05Dull};
constexpr size_t kIaCallIpa = 0x25F, kIpaCallBodies = 0x120, kIpaCallConstraint = 0x492;

constexpr char kExecWrite[] =
    "40 53 48 83 EC 40 48 8B DA 48 85 C9 0F 84 ?? ?? ?? ?? 48 8B 41 ?? 48 8D 4C 24 20 48 89 44 24 28 48 89 74 24 50 C6 44 24 20 00 "
    "C6 44 24 30 01 E8";
constexpr size_t kExecWriteSolver = 0x15, kExecWriteCall = 0x2F;

constexpr char kLockScope[] =
    "40 56 48 83 EC 20 48 8B F1 48 8B 49 08 48 85 C9 0F 84 ?? ?? ?? ?? 0F B6 56 10 48 89 6C 24 38 85 D2 74 ?? 83 FA 01 75 ?? "
    "48 8B A9 ?? ?? 00 00 48 89 5C 24 30 48 89 7C 24 40 8B 4D 08 FF 15 ?? ?? ?? ?? 8B 4D 08 8B F8 48 C1 E8 20 8D 58 01 8B D3 48 C1 E2 20 "
    "48 0B D7 FF 15 ?? ?? ?? ?? 8D 04 3B 48 8B 7C 24 40 48 8B 5C 24 30 83 F8 01 75 ?? 48 8B CD FF 15";
constexpr size_t kLockScopeLockOff = 0x2B;

using IpaFn = void (*)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint8_t*, uintptr_t, uintptr_t, uintptr_t);
IpaFn g_orig = nullptr;
uint8_t* g_site = nullptr;
uint32_t g_solverOff = 0, g_lockOff = 0;
bool g_installed = false;
std::atomic<int> g_mode{0};
std::atomic<uint64_t> s_calls{0}, s_wrapped{0}, s_nested{0}, s_waitTicks{0}, s_innerTicks{0};
std::atomic<uint64_t> s_maxHold{0}, s_holds60{0}, s_holdTicks60{0};

bool LockWrite(uint8_t* lock)
{
    const DWORD idx = *reinterpret_cast<const uint32_t*>(lock + 8);
    const uint64_t v = reinterpret_cast<uint64_t>(TlsGetValue(idx));
    const uint32_t w = static_cast<uint32_t>(v >> 32) + 1;
    TlsSetValue(idx, reinterpret_cast<void*>((static_cast<uint64_t>(w) << 32) | (v & 0xFFFFFFFFull)));
    if (w + static_cast<uint32_t>(v) != 1) return false;
    AcquireSRWLockExclusive(reinterpret_cast<PSRWLOCK>(lock));
    return true;
}

void UnlockWrite(uint8_t* lock)
{
    const DWORD idx = *reinterpret_cast<const uint32_t*>(lock + 8);
    const uint64_t v = reinterpret_cast<uint64_t>(TlsGetValue(idx));
    const uint32_t w = static_cast<uint32_t>(v >> 32) - 1;
    TlsSetValue(idx, reinterpret_cast<void*>((static_cast<uint64_t>(w) << 32) | (v & 0xFFFFFFFFull)));
    if (w + static_cast<uint32_t>(v) == 0) ReleaseSRWLockExclusive(reinterpret_cast<PSRWLOCK>(lock));
}

void IpaHook(uintptr_t self, uintptr_t asset, uintptr_t scale, uintptr_t bodies, uintptr_t constraints, uintptr_t boneTm,
             uint8_t* scene, uintptr_t owner, uintptr_t root, uintptr_t aggregate)
{
    uint8_t* const solver = scene ? *reinterpret_cast<uint8_t**>(scene + g_solverOff) : nullptr;
    uint8_t* const lock = solver ? *reinterpret_cast<uint8_t**>(solver + g_lockOff) : nullptr;
    if (g_mode.load(std::memory_order_relaxed) == 0 || !lock) {
        g_orig(self, asset, scale, bodies, constraints, boneTm, scene, owner, root, aggregate);
        return;
    }
    s_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t t0 = util::NowTicks();
    const bool first = LockWrite(lock);
    const uint64_t t1 = util::NowTicks();
    g_orig(self, asset, scale, bodies, constraints, boneTm, scene, owner, root, aggregate);
    const uint64_t t2 = util::NowTicks();
    UnlockWrite(lock);
    (first ? s_wrapped : s_nested).fetch_add(1, std::memory_order_relaxed);
    s_waitTicks.fetch_add(t1 - t0, std::memory_order_relaxed);
    s_innerTicks.fetch_add(t2 - t1, std::memory_order_relaxed);
    if (first) {
        util::AtomicMax(s_maxHold, t2 - t1);
        s_holds60.fetch_add(1, std::memory_order_relaxed);
        s_holdTicks60.fetch_add(t2 - t1, std::memory_order_relaxed);
    }
}

bool Fail(const char* what)
{
    Log("[npcbodies] %s: NpcBodiesOneLock unavailable", what);
    return false;
}

uint8_t* PinnedCallee(const GameModule& game, uint8_t* site, const Pinned& want)
{
    uint8_t* const f = pat::FollowCall(site);
    if (!f || !game.text.Contains(f) || !game.text.Contains(f + want.size - 1) || npc::Fnv1a64(f, want.size) != want.fnv)
        return nullptr;
    return f;
}

bool Find(uint8_t** site, IpaFn* fn, uint32_t* solverOff, uint32_t* lockOff)
{
    const GameModule& game = Game();
    uint8_t* const ia = pat::FindUnique(game.text, kInitArticulated);
    if (!ia) return Fail("InitArticulated not found");
    if (!game.text.Contains(ia + kIa.size - 1) || npc::Fnv1a64(ia, kIa.size) != kIa.fnv)
        return Fail("InitArticulated differs from build 19115871's");
    uint8_t* const ipa = PinnedCallee(game, ia + kIaCallIpa, kIpa);
    if (!ipa) return Fail("InstantiatePhysicsAsset_Internal (called by InitArticulated) differs from build 19115871's");
    if (!PinnedCallee(game, ipa + kIpaCallBodies, kBodies)) return Fail("InstantiatePhysicsAssetBodies_Internal differs from build 19115871's");
    if (!PinnedCallee(game, ipa + kIpaCallConstraint, kConstraint)) return Fail("InitConstraint differs from build 19115871's");

    uint32_t sOff = 0, lOff = 0;
    int ew = 0;
    const Pattern lockPat = ParsePattern(kLockScope);
    for (uint8_t* m : FindAll(game.text, ParsePattern(kExecWrite))) {
        const uint8_t* scope = pat::FollowCall(m + kExecWriteCall);
        if (!scope || !game.text.Contains(scope) || !MatchesAt(scope, lockPat)) continue;
        const uint32_t s = m[kExecWriteSolver];
        const uint32_t l = util::ReadUnaligned<uint32_t>(scope + kLockScopeLockOff);
        if (ew++ && (s != sOff || l != lOff)) return Fail("ExecuteWrite variants disagree on the lock's place");
        sOff = s;
        lOff = l;
    }
    if (ew == 0 || sOff == 0 || lOff == 0 || lOff > 0x2000) return Fail("ExecuteWrite / the scene lock scope not as expected");
    *site = ia + kIaCallIpa;
    *fn = reinterpret_cast<IpaFn>(ipa);
    *solverOff = sOff;
    *lockOff = lOff;
    return true;
}

}  // namespace

bool InstallNpcBodiesOneLock(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) return Fail("only installed while the game starts (loaded late here)");
    uint8_t* site = nullptr;
    IpaFn fn = nullptr;
    if (!Find(&site, &fn, &g_solverOff, &g_lockOff)) return false;
    uint8_t* const stub = AllocNearGame(16);
    if (!stub) return Fail("no stub memory near the game");
    npc::WriteJumpStub(stub, reinterpret_cast<void*>(&IpaHook));
    rollback::PatchSite patchSite{};
    if (!npc::MakeDisp4Patch(site, stub, &patchSite)) {
        FreeOwnCode(stub);
        return Fail("stub out of reach");
    }
    if (!rollback::SealExecMemoryOrFree(stub, 16, "npcbodies"))
        return Fail("could not make stub executable");
    g_orig = fn;
    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&patchSite, 1), stub, {}, /*liveExposed=*/false, "npcbodies");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) g_orig = nullptr;
        return Fail("could not redirect the call");
    }
    g_site = site;
    g_installed = true;
    Log("[npcbodies] installed: InitArticulated's InstantiatePhysicsAsset_Internal call exe+0x%X -> exe+0x%X (call tree pinned to "
        "build 19115871); scene lock = [[scene+0x%X]+0x%X]",
        static_cast<unsigned>(npc::RvaOf(Game(), site)),
        static_cast<unsigned>(npc::RvaOf(Game(), reinterpret_cast<void*>(fn))), g_solverOff, g_lockOff);
    return true;
}

void SetNpcBodiesOneLock(int mode)
{
    if (!g_installed) return;
    const int m = mode ? 1 : 0;
    if (g_mode.exchange(m) == m) return;
    Log("[npcbodies] %s", m ? "on: a character's physics bodies and constraints made under one hold of the scene lock"
                            : "off: every body and constraint takes the scene lock on its own, as in the game");
}

void LogNpcBodiesOneLockStats()
{
    if (!g_installed) return;
    static uint64_t last[5] = {};
    const uint64_t now[5] = {s_calls.load(), s_wrapped.load(), s_nested.load(), s_waitTicks.load(), s_innerTicks.load()};
    uint64_t d[5];
    for (int i = 0; i < 5; ++i) { d[i] = now[i] - last[i]; last[i] = now[i]; }
    if (d[0])
        Log("[npcbodies] since last report: %llu InstantiatePhysicsAsset calls under one lock (%llu first holds, %llu already held); "
            "outer acquire %.3f ms each, inside %.3f ms each",
            d[0], d[1], d[2], util::TicksToMs(d[3]) / static_cast<double>(d[0]), util::TicksToMs(d[4]) / static_cast<double>(d[0]));
    static uint64_t last60 = 0;
    const uint64_t t = util::NowTicks();
    if (!last60) last60 = t;
    if (util::TicksToMs(t - last60) < 59500.0) return;
    last60 = t;
    const uint64_t holds = s_holds60.exchange(0), holdTicks = s_holdTicks60.exchange(0), mx = s_maxHold.exchange(0);
    if (holds)
        Log("[npcbodies] 60 s: %llu holds of the scene lock, mean %.3f ms, longest %.3f ms",
            holds, util::TicksToMs(holdTicks) / static_cast<double>(holds), util::TicksToMs(mx));
}

#ifdef OPF_SELFTEST
void NpcBodiesTestSetup(void* fakeIpa, uint32_t solverOff, uint32_t lockOff)
{
    g_orig = reinterpret_cast<IpaFn>(fakeIpa);
    g_solverOff = solverOff;
    g_lockOff = lockOff;
    g_installed = true;
}
void* NpcBodiesTestHook() { return reinterpret_cast<void*>(&IpaHook); }
bool NpcBodiesTestFind(void** site, void** fn, uint32_t* solverOff, uint32_t* lockOff)
{
    uint8_t* s = nullptr;
    IpaFn f = nullptr;
    if (!Find(&s, &f, solverOff, lockOff)) return false;
    *site = s;
    *fn = reinterpret_cast<void*>(f);
    return true;
}
#endif

}  // namespace opf
