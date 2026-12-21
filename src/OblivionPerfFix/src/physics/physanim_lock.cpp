// PhysAnimNoEmptyLock: skips UPhysicalAnimationComponent::UpdateTargetActors write lock when DriveData is empty and no parallel anim task is pending.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

constexpr char kUpdate[] =
    "88 54 24 10 53 48 83 EC 60 48 8B D9 48 8B 89 ?? ?? ?? ?? 48 85 C9 0F 84 ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 89 44 24 70 "
    "48 85 C0 0F 84 ?? ?? ?? ?? 48 8B 8B ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 85 C0 0F 84 ?? ?? ?? ?? 48 8B 8B ?? ?? ?? ?? "
    "E8 ?? ?? ?? ?? 48 8B C8 48 8B 10 FF 92 ?? ?? ?? ?? 48 8B 93 ?? ?? ?? ?? 48 8D 4C 24 20 48 89 44 24 40 41 B0 01 "
    "48 8D 44 24 70 48 89 5C 24 38 48 89 44 24 48";
constexpr size_t kPrologue = 9, kLambdaCall = 0xAC;
constexpr char kLambda[] =
    "4C 8B DC 48 81 EC ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 ?? ?? ?? ?? 49 89 6B 18 48 8D 54 24 ?? "
    "4D 89 73 E0 4C 8B F1 48 8B 09 48 8B 89 ?? ?? ?? ?? E8 ?? ?? ?? ?? 49 8B 16 45 33 C0 41 8B E8 44 39 82 ?? ?? ?? ?? 0F 8E";
constexpr size_t kNumOff = 71, kBoneCall = 0x36, kMeshOff = 15;
constexpr char kBoneSpace[] = "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 48 83 B9 ?? ?? ?? ?? 00";
constexpr size_t kTaskOff = 18;

using UpdateFn = void (*)(uint8_t* self, uint8_t teleport);

uint32_t g_numOff = 0, g_meshOff = 0, g_taskOff = 0;
UpdateFn g_game = nullptr;
#ifdef OPF_SELFTEST
uint8_t* g_tramp = nullptr;
#endif
bool g_installed = false;
std::atomic<bool> g_on{false};
std::atomic<uint64_t> s_calls{0}, s_empty{0}, s_skipped{0}, s_pending{0}, s_emptyTicks{0}, s_fullTicks{0}, s_fullCalls{0};

bool NothingToDo(const uint8_t* self)
{
    if (*reinterpret_cast<const int32_t*>(self + g_numOff) > 0) return false;
    const uint8_t* const mesh = *reinterpret_cast<const uint8_t* const*>(self + g_meshOff);
    if (mesh && *reinterpret_cast<const void* const*>(mesh + g_taskOff) != nullptr) {
        s_pending.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

void UpdateHook(uint8_t* self, uint8_t teleport)
{
    s_calls.fetch_add(1, std::memory_order_relaxed);
    const bool empty = NothingToDo(self);
    if (empty) {
        s_empty.fetch_add(1, std::memory_order_relaxed);
        if (g_on.load(std::memory_order_relaxed)) { s_skipped.fetch_add(1, std::memory_order_relaxed); return; }
    }
    const uint64_t a = util::NowTicks();
    g_game(self, teleport);
    (empty ? s_emptyTicks : s_fullTicks).fetch_add(util::NowTicks() - a, std::memory_order_relaxed);
    if (!empty) s_fullCalls.fetch_add(1, std::memory_order_relaxed);
}

bool Fail(const char* why)
{
    Log("[physanim] %s: PhysAnimNoEmptyLock unavailable", why);
    return false;
}

}  // namespace

bool InstallPhysAnimNoEmptyLock(bool beforeGameCode)
{
    if (g_installed) return true;
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kUpdate));
    if (hits.size() != 1) {
        Log("[physanim] UpdateTargetActors found %zu times (expected 1): PhysAnimNoEmptyLock unavailable", hits.size());
        return false;
    }
    uint8_t* const site = hits[0];
    uint8_t* const lambda = pat::FollowCall(site + kLambdaCall);
    if (!lambda) return Fail("no lambda call where expected");
    if (!game.text.Contains(lambda) || !MatchesAt(lambda, ParsePattern(kLambda))) return Fail("the lambda does not match");
    const uint32_t numOff = util::ReadUnaligned<uint32_t>(lambda + kNumOff);
    if (numOff < 0x40 || numOff > 0x400) return Fail("unexpected DriveData offset");
    const uint32_t meshOff = util::ReadUnaligned<uint32_t>(site + kMeshOff);
    if (meshOff < 0x40 || meshOff > 0x400) return Fail("unexpected SkeletalMeshComponent offset");
    uint8_t* const bone = pat::FollowCall(lambda + kBoneCall);
    if (!bone) return Fail("no GetBoneSpaceTransforms call where expected");
    if (!game.text.Contains(bone) || !MatchesAt(bone, ParsePattern(kBoneSpace)))
        return Fail("GetBoneSpaceTransforms does not start with the pending-task check");
    const uint32_t taskOff = util::ReadUnaligned<uint32_t>(bone + kTaskOff);
    if (taskOff < 0x100 || taskOff > 0x4000) return Fail("unexpected parallel evaluation task offset");
    if (!beforeGameCode) return Fail("only installed when the game starts (loaded late here)");
    uint8_t* const region = AllocNearGame(64);
    if (!region) return Fail("no free memory near the game's code");
    const int64_t rel = region - (site + 5);
    if (!util::FitsRel32(rel)) { FreeOwnCode(region); return Fail("the hook is out of reach"); }
    x64::Emitter e(region, 64);
    e.jmpAbs(reinterpret_cast<const void*>(&UpdateHook));
    e.alignCC(16);
    uint8_t* const tramp = e.cursor();
    e.raw(site, kPrologue);
    e.jmpAbs(site + kPrologue);
    if (!rollback::SealExecMemoryOrFree(region, 64, "physanim")) return Fail("could not make the trampoline executable");
    g_numOff = numOff;
    g_meshOff = meshOff;
    g_taskOff = taskOff;
    g_game = reinterpret_cast<UpdateFn>(tramp);
#ifdef OPF_SELFTEST
    g_tramp = tramp;
#endif
    uint8_t bytes[5] = {0xE9};
    util::WriteUnaligned<int32_t>(bytes + 1, static_cast<int32_t>(rel));
    const rollback::PatchSite patchSite = rollback::PatchSite::MakeCode(site, bytes, 5);
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&patchSite, 1), region, {}, !beforeGameCode, "physanim");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_game = nullptr;
#ifdef OPF_SELFTEST
            g_tramp = nullptr;
#endif
        }
        return Fail("could not patch the function");
    }
    g_installed = true;
    Log("[physanim] UpdateTargetActors exe+0x%X (lambda exe+0x%X, DriveData.Num +0x%X, mesh +0x%X; GetBoneSpaceTransforms "
        "exe+0x%X, pending parallel evaluation task +0x%X): installed",
        static_cast<unsigned>(site - game.base), static_cast<unsigned>(lambda - game.base), numOff, meshOff,
        static_cast<unsigned>(bone - game.base), taskOff);
    return true;
}

void SetPhysAnimNoEmptyLock(bool enabled)
{
    if (!g_installed || g_on.load() == enabled) return;
    g_on = enabled;
    Log("[physanim] %s", enabled ? "physical animation components that drive no bodies skip the scene write lock"
                               : "every physical animation component takes the scene write lock each frame, as before");
}

void LogPhysAnimNoEmptyLockStats()
{
    const uint64_t calls = s_calls.exchange(0), empty = s_empty.exchange(0), skipped = s_skipped.exchange(0);
    const uint64_t et = s_emptyTicks.exchange(0), ft = s_fullTicks.exchange(0), fc = s_fullCalls.exchange(0);
    if (!calls) return;
    const double ems = util::TicksToMs(et), fms = util::TicksToMs(ft);
    const uint64_t emptyRun = empty - skipped;
    const uint64_t pending = s_pending.exchange(0);
    Log("[physanim] since last report: %llu UpdateTargetActors calls, %llu with nothing to do (%llu skipped; the %llu run "
        "took %.3f ms, %.1f us each), %llu with driven bodies or a pending animation task (%llu pending; %.3f ms, %.1f us each)",
        calls, empty, skipped, emptyRun, ems, emptyRun ? ems * 1000.0 / emptyRun : 0.0, fc, pending, fms,
        fc ? fms * 1000.0 / fc : 0.0);
}

#ifdef OPF_SELFTEST
void PhysAnimTestCall(uint8_t* self, uint8_t teleport, void* fakeGame)
{
    const UpdateFn real = g_game;
    g_game = reinterpret_cast<UpdateFn>(fakeGame);
    UpdateHook(self, teleport);
    g_game = real;
}

const uint8_t* PhysAnimTestTrampoline() { return g_tramp; }
uint32_t PhysAnimTestOffset(int which) { return which == 0 ? g_numOff : which == 1 ? g_meshOff : g_taskOff; }
#endif

}  // namespace opf
