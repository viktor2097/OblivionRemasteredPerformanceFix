// PreloadCompleteFast (UVAltarPreloadSubsystem::OnPreloadComplete optimization):
// Fixes 4 shipping-build inefficiencies in OnPreloadComplete:
//  1. Single TSoftObjectPtr::Get() per asset without FString by-value copies (Loop 1).
//  2. Skips dead OwnerName FString alloc + dead Loop 2 StaticFindObject re-scan (stripped Shipping UE_LOG).
//  3. Read-only TSet<TUniquePtr<FStrongObjectPtr>> hash probe without temp FGCObject alloc / global GC lock churn.
//  4. Eliminates redundant double TMap<UObject*, FRefInfo> hash lookups on already-matched slots.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr char kLoop1Head[] =
    "4C 89 6C 24 28 41 8B F5 4C 89 6C 24 30 "
    "48 8B 5F 10 44 8B 67 18 49 63 C4 48 8D 0C 80 4C 8D 34 CB 49 3B DE 0F 84 9C 00 00 00 48 8D 7B 08";
constexpr size_t kLoop1PatchOff = 0x0D, kLoop1SoftGet1 = 0x74, kLoop1SoftGet2 = 0x85, kLoop1ArrAdd = 0x97;

constexpr char kLoop2Head[] =
    "41 3B F4 74 7A 48 8B 5F 10 48 63 47 18 48 8D 0C 80 48 8D 34 CB 48 3B DE 74 65 48 8D 7B 08";
constexpr size_t kLoop2DeadGet = 0x5C, kAfterLoop2Off = 0x7F;
constexpr char kAfterLoop2Bytes[] = "48 8B 74 24 20 49 8B FD";

constexpr char kProbeExisting[] =
    "48 8B 31 4D 8D 7C 24 08 48 89 74 24 68 48 85 F6 0F 84 FF 00 00 00 "
    "41 83 CE 04 B9 18 00 00 00 44 89 B5 A8 02 00 00 E8";
constexpr size_t kProbeExistingPatchOff = 0x16, kProbeExistingResumeOff = 0x13B;
constexpr char kProbeExistingResumeBytes[] = "40 84 F6 0F 84 1D 02 00 00";

constexpr size_t kMapHitExistingOff = 0x236, kMapPatchExistingOff = 0x263, kMapJoinExistingOff = 0x333;
constexpr char kMapHitExistingBytes[] = "4D 39 34 CF 74 27";
constexpr char kMapPatchExistingBytes[] = "45 8B E2 4C 89 75 30";
constexpr char kMapJoinExistingBytes[] = "48 8B 8D 90 02 00 00 45 33 ED";

constexpr char kNewLoopHead[] =
    "49 8B 37 48 89 75 E0 48 85 F6 0F 84 87 02 00 00 B9 18 00 00 00 E8 ?? ?? ?? ?? 48 8B D8 48 85 C0 74 20";
constexpr size_t kNewLoopPatchOff = 0x10, kNewLoopSkipOff = 0x71;
constexpr char kNewLoopSkipBytes[] = "48 8B 5D E0 4C 8B B5 90 02 00 00";

constexpr size_t kMapHitNewOff = 0xE9, kMapPatchNewOff = 0x134, kMapJoinNewOff = 0x278;
constexpr char kMapHitNewBytes[] = "48 39 1C CA 74 45";
constexpr char kMapPatchNewBytes[] = "41 8B C1 41 8B C9 48 C1 E9 10";
constexpr char kMapJoinNewBytes[] = "48 8B 8D 90 02 00 00 40 0F B6 C6";

using SoftGetFn = void* (*)(void* softPtr);
using ArrayAddFn = int32_t (*)(void* array, void* const* itemPtr);

SoftGetFn g_softGet = nullptr;
ArrayAddFn g_arrayAdd = nullptr;
std::atomic<bool> g_installed{false};
std::atomic<uint64_t> g_batches{0}, g_assetsScanned{0}, g_deadLoopsSkipped{0}, g_tempProbesSaved{0}, g_newDupsSaved{0};
uint64_t g_loggedBatches = 0;

uint32_t HashStrongObjPtr(const void* obj)
{
    uint32_t h = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(obj) >> 4);
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

uint8_t ProbeStrongSetNotFoundCore(const uint8_t* set, const void* obj)
{
    if (!set || !obj) return 0;
    const auto* const data = util::ReadUnaligned<const uint8_t*>(set + 0x00);
    const int32_t arrayNum = util::ReadUnaligned<int32_t>(set + 0x08);
    const int32_t numFree = util::ReadUnaligned<int32_t>(set + 0x34);
    const auto* const hashSecondary = util::ReadUnaligned<const int32_t*>(set + 0x40);
    const uint32_t hashSize = util::ReadUnaligned<uint32_t>(set + 0x48);
    if (!data || arrayNum <= 0 || arrayNum == numFree || hashSize == 0) return 1;
    const int32_t* const hashArr = hashSecondary ? hashSecondary : reinterpret_cast<const int32_t*>(set + 0x38);
    int32_t idx = hashArr[HashStrongObjPtr(obj) & (hashSize - 1u)];
    for (int32_t steps = 0; idx >= 0 && idx < arrayNum && steps < arrayNum; ++steps) {
        const uint8_t* const slot = data + static_cast<size_t>(idx) * 0x10u;
        const auto* const gcObj = util::ReadUnaligned<const uint8_t*>(slot + 0x00);
        if (gcObj && util::ReadUnaligned<const void*>(gcObj + 0x10) == obj) return 0;
        idx = util::ReadUnaligned<int32_t>(slot + 0x08);
    }
    return 1;
}

uint8_t ProbeStrongSetExisting(const uint8_t* set, const void* obj)
{
    g_tempProbesSaved.fetch_add(1, std::memory_order_relaxed);
    return ProbeStrongSetNotFoundCore(set, obj);
}

uint8_t ProbeStrongSetNew(const uint8_t* set, const void* obj)
{
    const uint8_t notFound = ProbeStrongSetNotFoundCore(set, obj);
    if (!notFound) g_newDupsSaved.fetch_add(1, std::memory_order_relaxed);
    return notFound;
}

void ResolvePreloadAssetsFast(uint8_t* request, void* loadedObjectsArray)
{
    if (!request || !loadedObjectsArray) return;
    auto* const data = util::ReadUnaligned<uint8_t*>(request + 0x10);
    const int32_t num = util::ReadUnaligned<int32_t>(request + 0x18);
    g_batches.fetch_add(1, std::memory_order_relaxed);
    if (!data || num <= 0) return;
    g_assetsScanned.fetch_add(static_cast<uint64_t>(num), std::memory_order_relaxed);
    const SoftGetFn softGet = g_softGet;
    const ArrayAddFn arrAdd = g_arrayAdd;
    uint64_t resolved = 0;
    for (int32_t i = 0; i < num; ++i) {
        const uint8_t* const elem = data + static_cast<size_t>(i) * 0x28u;
        if (util::ReadUnaligned<uint64_t>(elem + 0x08) == 0) continue;
        alignas(8) uint8_t tmp[0x28];
        memcpy(tmp, elem, 0x28);
        if (void* obj = softGet(tmp)) {
            arrAdd(loadedObjectsArray, &obj);
            ++resolved;
        }
    }
    if (resolved != static_cast<uint64_t>(num))
        g_deadLoopsSkipped.fetch_add(1, std::memory_order_relaxed);
}

bool InstallPatches(const PreloadCompleteFastInfo& d, bool liveExposed)
{
    const int64_t newSkipRel = d.newLoopSkip - (d.newLoopPatch + 9);
    if (newSkipRel < -128 || newSkipRel > 127) return false;

    uint8_t* const page = AllocNearGame(4096);
    if (!page) return false;
    memset(page, 0xCC, 4096);
    x64::Emitter em(page, 4096);

    // Genuine x64 call-entered adapters with registered RUNTIME_FUNCTION + UNWIND_INFO (UWOP_ALLOC_SMALL 0x28).
    // Adapter 1: ResolvePreloadAssetsFast(rdi, [parent_rsp+28h])
    uint8_t* const adapter1 = em.cursor();
    em.bytes({0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xF9, 0x48, 0x8D, 0x54, 0x24, 0x58})
        .movRax(reinterpret_cast<uint64_t>(&ResolvePreloadAssetsFast))
        .bytes({0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3});
    const size_t len1 = static_cast<size_t>(em.cursor() - adapter1);

    // Adapter 2: al = ProbeStrongSetExisting(r15, rsi)
    em.alignCC(16);
    uint8_t* const adapter2 = em.cursor();
    em.bytes({0x48, 0x83, 0xEC, 0x28, 0x4C, 0x89, 0xF9, 0x48, 0x89, 0xF2})
        .movRax(reinterpret_cast<uint64_t>(&ProbeStrongSetExisting))
        .bytes({0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3});
    const size_t len2 = static_cast<size_t>(em.cursor() - adapter2);

    // Adapter 3: ProbeStrongSetNew(&[r12+8], rsi); if not duplicate, call d.fnOpNew(0x18)
    em.alignCC(16);
    uint8_t* const adapter3 = em.cursor();
    em.bytes({0x48, 0x83, 0xEC, 0x28, 0x49, 0x8D, 0x4C, 0x24, 0x08, 0x48, 0x89, 0xF2})
        .movRax(reinterpret_cast<uint64_t>(&ProbeStrongSetNew))
        .bytes({0xFF, 0xD0, 0x84, 0xC0, 0x75, 0x09, 0xB1, 0x01, 0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3,
                0xB9, 0x18, 0x00, 0x00, 0x00})
        .movRax(reinterpret_cast<uint64_t>(d.fnOpNew))
        .bytes({0xFF, 0xD0, 0x31, 0xC9, 0x48, 0x83, 0xC4, 0x28, 0xC3});
    const size_t len3 = static_cast<size_t>(em.cursor() - adapter3);

    em.alignCC(16);
    uint8_t* const unwindMem = em.cursor();
    em.bytes({0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00});
    em.alignCC(16);
    auto* const funcTable = reinterpret_cast<RUNTIME_FUNCTION*>(em.cursor());
    if (!em.reserve(3 * sizeof(RUNTIME_FUNCTION))) { FreeOwnCode(page); return false; }
    funcTable[0] = {static_cast<DWORD>(adapter1 - page), static_cast<DWORD>((adapter1 - page) + len1),
                    static_cast<DWORD>(unwindMem - page)};
    funcTable[1] = {static_cast<DWORD>(adapter2 - page), static_cast<DWORD>((adapter2 - page) + len2),
                    static_cast<DWORD>(unwindMem - page)};
    funcTable[2] = {static_cast<DWORD>(adapter3 - page), static_cast<DWORD>((adapter3 - page) + len3),
                    static_cast<DWORD>(unwindMem - page)};

    uint8_t p1[32] = {
        0xE8, 0, 0, 0, 0, 0x45, 0x31, 0xF6,
        0x48, 0xC7, 0x44, 0x24, 0x60, 0, 0, 0, 0,
        0xC7, 0x85, 0xA8, 0x02, 0, 0, 0, 0, 0, 0,
        0xE9, 0, 0, 0, 0
    };
    uint8_t p2[13] = {0xE8, 0, 0, 0, 0, 0x0F, 0xB6, 0xF0, 0xE9, 0, 0, 0, 0};
    uint8_t p3[10] = {0xE8, 0, 0, 0, 0, 0x84, 0xC9, 0x75, static_cast<uint8_t>(static_cast<int8_t>(newSkipRel)), 0x90};
    uint8_t p4a[20] = {0x41, 0x0F, 0xB6, 0x74, 0xCF, 0x0C, 0x41, 0xFF, 0x44, 0xCF, 0x08, 0x4C, 0x8B, 0x65, 0x40, 0xE9, 0, 0, 0, 0};
    uint8_t p4b[14] = {0x0F, 0xB6, 0x74, 0xCA, 0x0C, 0xFF, 0x44, 0xCA, 0x08, 0xE9, 0, 0, 0, 0};

    auto fillRel = [](uint8_t* dstRel, const uint8_t* siteAfterRel, const uint8_t* target) -> bool {
        if (!util::FitsRel32(siteAfterRel, target)) return false;
        util::WriteUnaligned<int32_t>(dstRel, static_cast<int32_t>(target - siteAfterRel));
        return true;
    };
    if (!fillRel(p1 + 1, d.loop1Patch + 5, adapter1) ||
        !fillRel(p1 + 28, d.loop1Patch + 32, d.afterLoop2) ||
        !fillRel(p2 + 1, d.probeExistingPatch + 5, adapter2) ||
        !fillRel(p2 + 9, d.probeExistingPatch + 13, d.probeExistingResume) ||
        !fillRel(p3 + 1, d.newLoopPatch + 5, adapter3) ||
        !fillRel(p4a + 16, d.mapPatchExisting + 20, d.mapJoinExisting) ||
        !fillRel(p4b + 10, d.mapPatchNew + 14, d.mapJoinNew)) {
        FreeOwnCode(page);
        return false;
    }

    if (!rollback::SealExecMemoryOrFree(page, 4096, "preloadfast")) return false;
    if (!rollback::RegisterUnwindOrFree(page, funcTable, 3, "preloadfast")) return false;

    g_softGet = reinterpret_cast<SoftGetFn>(d.fnSoftGet);
    g_arrayAdd = reinterpret_cast<ArrayAddFn>(d.fnArrayAdd);

    const rollback::PatchSite sites[5] = {
        rollback::PatchSite::MakeCode(d.loop1Patch, p1, sizeof p1),
        rollback::PatchSite::MakeCode(d.probeExistingPatch, p2, sizeof p2),
        rollback::PatchSite::MakeCode(d.newLoopPatch, p3, sizeof p3),
        rollback::PatchSite::MakeCode(d.mapPatchExisting, p4a, sizeof p4a),
        rollback::PatchSite::MakeCode(d.mapPatchNew, p4b, sizeof p4b),
    };
    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(sites, page, {funcTable, true}, liveExposed, "preloadfast");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_softGet = nullptr;
            g_arrayAdd = nullptr;
        }
        return false;
    }

    g_installed.store(true, std::memory_order_release);
    return true;
}

}  // namespace

bool PreloadCompleteFastDiscover(const GameModule& game, PreloadCompleteFastInfo* out, const char** missing)
{
    PreloadCompleteFastInfo d{};
    auto fail = [&](const char* what) {
        if (missing && !*missing) *missing = what;
        return false;
    };
    auto one = [&](const char* pat, const char* what) -> uint8_t* {
        uint8_t* const p = pat::FindUnique(game.text, pat);
        if (!p) fail(what);
        return p;
    };

    uint8_t* const loop1Init = one(kLoop1Head, "OnPreloadComplete Loop 1");
    uint8_t* const loop2 = one(kLoop2Head, "OnPreloadComplete dead Loop 2");
    uint8_t* const probe = one(kProbeExisting, "OnPreloadComplete existing-group probe");
    uint8_t* const newLoop = one(kNewLoopHead, "OnPreloadComplete new-group loop");
    if (!loop1Init || !loop2 || !probe || !newLoop) return false;

    d.loop1Patch = loop1Init + kLoop1PatchOff;
    d.afterLoop2 = loop2 + kAfterLoop2Off;
    d.probeExistingPatch = probe + kProbeExistingPatchOff;
    d.probeExistingResume = probe + kProbeExistingResumeOff;
    d.mapPatchExisting = probe + kMapPatchExistingOff;
    d.mapJoinExisting = probe + kMapJoinExistingOff;
    d.newLoopPatch = newLoop + kNewLoopPatchOff;
    d.newLoopSkip = newLoop + kNewLoopSkipOff;
    d.mapPatchNew = newLoop + kMapPatchNewOff;
    d.mapJoinNew = newLoop + kMapJoinNewOff;

    if (loop2 <= d.loop1Patch || probe <= loop2 || newLoop <= probe)
        return fail("OnPreloadComplete block ordering");
    if (loop2 - d.loop1Patch != 0x171 || probe - d.loop1Patch != 0x339 || newLoop - d.loop1Patch != 0xA39)
        return fail("OnPreloadComplete block offsets");

    d.fnSoftGet = pat::FollowCall(loop1Init + kLoop1SoftGet1);
    d.fnArrayAdd = pat::FollowCall(loop1Init + kLoop1ArrAdd);
    if (!d.fnSoftGet || !d.fnArrayAdd) return fail("Loop 1 call opcodes");
    if (pat::FollowCall(loop1Init + kLoop1SoftGet2) != d.fnSoftGet)
        return fail("Loop 1 duplicate TSoftObjectPtr::Get mismatch");
    if (pat::FollowCall(loop2 + kLoop2DeadGet) != d.fnSoftGet)
        return fail("dead Loop 2 TSoftObjectPtr::Get mismatch");

    d.fnOpNew = pat::FollowCall(d.newLoopPatch + 5);
    if (!d.fnOpNew) return fail("new-group operator new call opcode");
    if (!game.text.Contains(d.fnOpNew)) return fail("new-group operator new target out of text");

    if (!MatchesAt(d.afterLoop2, ParsePattern(kAfterLoop2Bytes))) return fail("post-Loop-2 target bytes");
    if (!MatchesAt(d.probeExistingResume, ParsePattern(kProbeExistingResumeBytes)))
        return fail("existing-group probe resume bytes");
    if (!MatchesAt(probe + kMapHitExistingOff, ParsePattern(kMapHitExistingBytes)) ||
        !MatchesAt(d.mapPatchExisting, ParsePattern(kMapPatchExistingBytes)) ||
        !MatchesAt(d.mapJoinExisting, ParsePattern(kMapJoinExistingBytes)))
        return fail("existing-group TMap triple-lookup bytes");
    if (!MatchesAt(d.newLoopSkip, ParsePattern(kNewLoopSkipBytes)))
        return fail("new-group duplicate skip target bytes");
    if (!MatchesAt(newLoop + kMapHitNewOff, ParsePattern(kMapHitNewBytes)) ||
        !MatchesAt(d.mapPatchNew, ParsePattern(kMapPatchNewBytes)) ||
        !MatchesAt(d.mapJoinNew, ParsePattern(kMapJoinNewBytes)))
        return fail("new-group TMap triple-lookup bytes");

    if (out) *out = d;
    return true;
}

bool InstallPreloadCompleteFast(bool beforeGameCode)
{
    if (!beforeGameCode) {
        Log("[preloadfast] PreloadCompleteFast: start-up only (loaded late here), not installed");
        return false;
    }
    PreloadCompleteFastInfo d{};
    const char* missing = nullptr;
    if (!PreloadCompleteFastDiscover(Game(), &d, &missing)) {
        Log("[preloadfast] PreloadCompleteFast: game code not recognised (%s): off", missing ? missing : "?");
        return false;
    }
    if (!InstallPatches(d, /*liveExposed=*/!beforeGameCode)) {
        Log("[preloadfast] PreloadCompleteFast: patch failed: off");
        return false;
    }
    const auto& g = Game();
    Log("[preloadfast] PreloadCompleteFast installed: Loop1/DeadLoop2=exe+0x%X->0x%X, StrongProbe=exe+0x%X/0x%X, "
        "RefMapFast=exe+0x%X/0x%X (SoftGet=0x%X, ArrayAdd=0x%X)",
        static_cast<unsigned>(npc::RvaOf(g, d.loop1Patch)), static_cast<unsigned>(npc::RvaOf(g, d.afterLoop2)),
        static_cast<unsigned>(npc::RvaOf(g, d.probeExistingPatch)), static_cast<unsigned>(npc::RvaOf(g, d.newLoopPatch)),
        static_cast<unsigned>(npc::RvaOf(g, d.mapPatchExisting)), static_cast<unsigned>(npc::RvaOf(g, d.mapPatchNew)),
        static_cast<unsigned>(npc::RvaOf(g, d.fnSoftGet)), static_cast<unsigned>(npc::RvaOf(g, d.fnArrayAdd)));
    return true;
}

void LogPreloadCompleteFastStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    const uint64_t b = g_batches.load(std::memory_order_relaxed);
    if (b == g_loggedBatches) return;
    g_loggedBatches = b;
    Log("[preloadfast] batches=%llu, assets=%llu, deadLoop2Skipped=%llu, tempFGCObjectProbesSaved=%llu, newBatchDupsSaved=%llu",
        static_cast<unsigned long long>(b),
        static_cast<unsigned long long>(g_assetsScanned.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_deadLoopsSkipped.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_tempProbesSaved.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_newDupsSaved.load(std::memory_order_relaxed)));
}

#ifdef OPF_SELFTEST
uint8_t PreloadCompleteFastTestProbe(const uint8_t* set, const void* obj)
{
    return ProbeStrongSetNotFoundCore(set, obj);
}

void PreloadCompleteFastTestResolve(uint8_t* request, void* loadedObjectsArray,
                                    void* (*fakeSoftGet)(void*), int32_t (*fakeArrayAdd)(void*, void* const*))
{
    const SoftGetFn prevGet = g_softGet;
    const ArrayAddFn prevAdd = g_arrayAdd;
    g_softGet = fakeSoftGet;
    g_arrayAdd = fakeArrayAdd;
    ResolvePreloadAssetsFast(request, loadedObjectsArray);
    g_softGet = prevGet;
    g_arrayAdd = prevAdd;
}
#endif

}  // namespace opf
