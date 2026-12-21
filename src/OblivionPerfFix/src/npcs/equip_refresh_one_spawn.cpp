// EquipRefreshOneSpawn & EquipRefreshKeepActor ([Fixes] EquipRefreshOneSpawn=1, EquipRefreshKeepActor=0):
//  - EquipRefreshOneSpawn: skips redundant SetChildActorClass on same-class live child actors during equipment-slot
//    refresh because the immediately following CreateChildActor() already destroys and rebuilds the clothing actor once.
//  - EquipRefreshKeepActor: inside a real SwitchPOV view change, skips both SetChildActorClass and CreateChildActor()
//    for same-class pieces whose Root Skeletal Mesh is still live (S-102 mesh guard).
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cstring>
#include <intrin.h>

namespace opf {
namespace {

constexpr char kRefreshBody[] =
    "57 48 83 EC 60 0F B6 F2 48 8B D9 44 8B C6 41 83 E8 02 74 ?? 41 83 E8 02 74 ?? 41 83 E8 03 74 ?? 41 83 F8 01 74 ?? "
    "33 FF EB ?? 48 8B B9 ?? ?? 00 00 EB ?? 48 8B B9 ?? ?? 00 00 EB ?? 48 8B B9 ?? ?? 00 00 EB ?? 48 8B B9 ?? ?? 00 00 "
    "40 0F B6 D6 E8 ?? ?? ?? ?? 45 33 C0 48 8B CF 48 8B 90 ?? ?? 00 00 E8 ?? ?? ?? ?? "
    "48 8B 07 48 8D 54 24 20 48 8B CF 48 C7 44 24 20 00 00 00 00 48 C7 44 24 30 00 00 00 00 FF 90 ?? ?? ?? ??";
constexpr size_t kBodyAt = 0x0A, kSetClassCall = 0x6C, kVcallDisp = 0x90, kVcall = 0x8E;
constexpr char kSetClassTail[] =
    "48 8B 9E ?? ?? 00 00 48 8D 54 24 60 4C 89 BE ?? ?? 00 00 48 8B CE 48 8B 06 4C 89 74 24 60 4C 89 74 24 70 "
    "FF 90 ?? ?? ?? ?? 48 89 9E ?? ?? 00 00";
constexpr size_t kTailTpl1 = 3, kTailTpl2 = 15, kTailVcall = 37, kTailTpl3 = 44;
constexpr char kStoreClass[] = "48 89 91 ?? ?? 00 00";
constexpr char kLoadChild[] = "48 8B BF ?? ?? 00 00 48 85 FF";
constexpr char kDeadTest[] = "8B 47 08 A9 00 00 00 60 75";
constexpr char kMeshUse[] =
    "8B 47 08 A9 00 00 00 60 75 ?? 48 8B 8F ?? ?? 00 00 33 D2 E8 ?? ?? ?? ?? "
    "48 8B 93 ?? ?? 00 00 48 8B CF E8 ?? ?? ?? ?? 44 0F B6 8B ?? ?? 00 00 48 8B CF 4C 8B 83 ?? ?? 00 00 "
    "48 8B 93 ?? ?? 00 00 E8 ?? ?? ?? ?? 48 8B CF E8";
constexpr size_t kMeshDisp = 13, kMeshJne = 8;
constexpr uint32_t kDeadFlags = 0x60000000u;

constexpr char kSwitchBody[] =
    "57 48 83 EC 20 80 B9 ?? ?? 00 00 00 41 0F B6 E8 0F B6 F2 48 8B F9 0F 85 ?? ?? ?? ?? "
    "0F B6 81 ?? ?? 00 00 88 81 ?? ?? 00 00 3A C2 75 ?? 80 B9 ?? ?? 00 00 00 0F 84";
constexpr uint8_t kSwitchPrologue[10] = {0x48, 0x89, 0x6C, 0x24, 0x18, 0x48, 0x89, 0x74, 0x24, 0x20};
constexpr size_t kSwitchAt = 0x0A;

using SetClassFn = void (*)(uint8_t* cac, void* cls, void* tmpl);
using SwitchFn = uint64_t (*)(uint8_t* ctrl, uint64_t pov, uint64_t remember, uint64_t r9);
using CreateFn = void (*)(uint8_t* cac, void* customizer);

SetClassFn g_setClass = nullptr;
uint8_t* g_call = nullptr;
uint32_t g_classOff = 0, g_childOff = 0, g_tplOff = 0;
std::atomic<bool> g_on{false};
std::atomic<uint64_t> s_once{0}, s_game{0};

SwitchFn g_switchOrig = nullptr;
uint8_t* g_switch = nullptr;
uint8_t* g_vcallSite = nullptr;
uint32_t g_vslot = 0, g_meshOff = 0;
std::atomic<bool> g_keepOn{false}, g_povLab{false};
DWORD g_povThread = 0, g_skipThread = 0;
int g_povDepth = 0;
uint32_t g_curOff = 0, g_skipOff = 0;
bool g_lastScope = false;
void* g_lastCaller = nullptr;
const uint8_t* g_skipCac = nullptr;
std::atomic<uint64_t> s_kept{0}, s_keepNot{0}, s_keepNoMesh{0}, s_keepNoMeshTotal{0};
constexpr int kMaxKept = 16;
const uint8_t* g_keptActors[kMaxKept];
int g_numKept = 0;
uint32_t g_switchSerial = 0;
const char* g_keepWhy = "";

template <typename T>
T ReadAt(const uint8_t* p, size_t off)
{
    T v{};
    return util::SafeReadAt(p, static_cast<ptrdiff_t>(off), v) ? v : T{};
}

bool InViewSwitch() { return g_povDepth > 0 && GetCurrentThreadId() == g_povThread; }

void ArmSkip(const uint8_t* cac)
{
    g_skipThread = GetCurrentThreadId();
    g_skipCac = cac;
}

bool RealViewChange(const uint8_t* ctrl, uint64_t pov)
{
    if (!ctrl || !g_curOff) return false;
    __try {
        return ctrl[g_skipOff] == 0 && static_cast<uint8_t>(pov) != ctrl[g_curOff];
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

uint64_t CallSwitch(uint8_t* ctrl, uint64_t pov, uint64_t remember, uint64_t r9)
{
    return g_switchOrig(ctrl, pov, remember, r9);
}

uint64_t SwitchHook(uint8_t* ctrl, uint64_t pov, uint64_t remember, uint64_t r9)
{
    const DWORD tid = GetCurrentThreadId();
    if (g_povDepth > 0 && tid != g_povThread) return g_switchOrig(ctrl, pov, remember, r9);
    const bool real = RealViewChange(ctrl, pov);
    g_lastScope = real;
    g_lastCaller = _ReturnAddress();
    if (!real) return CallSwitch(ctrl, pov, remember, r9);
    g_povThread = tid;
    if (g_povDepth == 0) { g_numKept = 0; ++g_switchSerial; }
    ++g_povDepth;
    uint64_t r = 0;
    __try {
        r = CallSwitch(ctrl, pov, remember, r9);
    } __finally {
        if (--g_povDepth == 0) g_numKept = 0;
    }
    return r;
}

void VcallHook(uint8_t* cac, void* customizer)
{
    const DWORD tid = GetCurrentThreadId();
    const bool skip = g_skipCac && cac == g_skipCac && tid == g_skipThread;
    if (g_skipThread == tid) g_skipCac = nullptr;
    if (skip) return;
    const uint8_t* const vt = *reinterpret_cast<uint8_t* const*>(cac);
    reinterpret_cast<CreateFn>(*reinterpret_cast<void* const*>(vt + g_vslot))(cac, customizer);
}

bool KeepMeshOk(const uint8_t* cac)
{
    if (!g_meshOff || !g_childOff) return false;
    const uint8_t* const child = ReadAt<const uint8_t*>(cac, g_childOff);
    if (!child) return false;
    const uint8_t* const mesh = ReadAt<const uint8_t*>(child, g_meshOff);
    if (!mesh) return false;
    return (ReadAt<uint32_t>(mesh, 8) & kDeadFlags) == 0;
}

void Hook(uint8_t* cac, void* cls, void* tmpl)
{
    const bool redundant = EquipRefreshOneSpawnRedundant(cac, cls, tmpl);
    const bool keepOn = g_vcallSite && g_keepOn.load(std::memory_order_relaxed) && InViewSwitch();
    bool noMesh = false;
    if (redundant && keepOn && !KeepMeshOk(cac)) {
        noMesh = true;
        s_keepNoMesh.fetch_add(1, std::memory_order_relaxed);
        if (s_keepNoMeshTotal.fetch_add(1, std::memory_order_relaxed) == 0)
            Log("[onespawn] EquipRefreshKeepActor: a clothing piece without its mesh is rebuilt instead of kept (first case; counted "
                "in the stats line)");
    }
    if (redundant && keepOn && !noMesh) {
        ArmSkip(cac);
        s_kept.fetch_add(1, std::memory_order_relaxed);
        if (g_numKept < kMaxKept) g_keptActors[g_numKept++] = ReadAt<const uint8_t*>(cac, g_childOff);
        return;
    }
    if (keepOn && !noMesh) s_keepNot.fetch_add(1, std::memory_order_relaxed);
    if (g_on.load(std::memory_order_relaxed) && redundant) {
        s_once.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    s_game.fetch_add(1, std::memory_order_relaxed);
    g_setClass(cac, cls, tmpl);
}

bool Fail(const char* why)
{
    Log("[onespawn] %s: EquipRefreshOneSpawn off", why);
    return false;
}

bool InstallKeep(const EquipOneSpawnSites& s, bool lab)
{
    const GameModule& game = Game();
    auto off = [](const char* why) {
        g_keepWhy = why;
        Log("[onespawn] %s: EquipRefreshKeepActor off", why);
        return false;
    };
    if (s.meshOff < 0x100 || s.meshOff > 0x2000 || (s.meshOff & 7))
        return off("the refresh's body-part mesh read (before SetCastShadow) not found");
    if (!s.switchPov) return off("SwitchPOV not found once");
    if (memcmp(s.switchPov, kSwitchPrologue, sizeof kSwitchPrologue) != 0) return off("SwitchPOV's first bytes changed");
    if (!s.switchCur || !s.switchSkip || s.switchCur > 0x2000 || s.switchSkip > 0x2000) return off("SwitchPOV's view fields odd");
    const uint8_t* const v = s.vcall;
    if (v[0] != 0xFF || v[1] != 0x90 || util::ReadUnaligned<uint32_t>(v + 2) != s.vslot)
        return off("the refresh's CreateChildActor call not as expected");
    uint8_t* const region = AllocNearGame(64);
    if (!region) return off("no memory near the game's code");
    uint8_t* const swStub = region + 32;
    uint8_t* const vcStub = region + 48;
    rollback::PatchSite sites[2]{};
    if (!npc::MakeRel5Patch(s.vcall, 0xE8, vcStub, &sites[0], 6) ||
        !npc::MakeRel5Patch(s.switchPov, 0xE9, swStub, &sites[1], 5)) {
        FreeOwnCode(region);
        return off("stub out of reach");
    }
    x64::Emitter em(region, 32);
    em.bytes(s.switchPov, sizeof kSwitchPrologue).jmpAbs(s.switchPov + sizeof kSwitchPrologue);
    npc::WriteJumpStub(swStub, reinterpret_cast<void*>(&SwitchHook));
    npc::WriteJumpStub(vcStub, reinterpret_cast<void*>(&VcallHook));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, 64, "onespawn-keep")) return off("stub protection");
    g_vslot = s.vslot;
    g_meshOff = s.meshOff;
    g_curOff = s.switchCur;
    g_skipOff = s.switchSkip;
    g_switchOrig = reinterpret_cast<SwitchFn>(region);
    g_vcallSite = s.vcall;
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(sites, region, {}, /*liveExposed=*/false, "onespawn-keep");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_vcallSite = nullptr;
            g_switchOrig = nullptr;
        }
        return off(ro.failedSite == 0 ? "CreateChildActor call patch" : "SwitchPOV patch");
    }
    g_switch = s.switchPov;
    Log("[onespawn] keep installed: SwitchPOV exe+0x%X (entry; real view changes only: view +0x%X, skip flag +0x%X), the refresh's "
        "CreateChildActor call exe+0x%X (slot +0x%X), body-part mesh +0x%X (a piece without it is rebuilt, not kept)%s",
        static_cast<unsigned>(npc::RvaOf(game, s.switchPov)), s.switchCur, s.switchSkip,
        static_cast<unsigned>(npc::RvaOf(game, s.vcall)), s.vslot, s.meshOff, lab ? " (lab: verify / probe only)" : "");
    return true;
}

}  // namespace

bool EquipRefreshOneSpawnRedundant(const uint8_t* cac, const void* cls, const void* tmpl)
{
    if (tmpl || !cac || !cls || !g_childOff) return false;
    if (ReadAt<const void*>(cac, g_classOff) != cls) return false;
    const uint8_t* const t = ReadAt<const uint8_t*>(cac, g_tplOff);
    if (t && ReadAt<const void*>(t, 0x10) != cls) return false;
    const uint8_t* const child = ReadAt<const uint8_t*>(cac, g_childOff);
    if (!child || (ReadAt<uint32_t>(child, 8) & kDeadFlags)) return false;
    return ReadAt<const void*>(child, 0x10) == cls;
}

bool EquipRefreshOneSpawnLocate(const GameModule& game, EquipOneSpawnSites* out, const char** why)
{
    *out = {};
    uint8_t* const body = pat::FindUnique(game.text, kRefreshBody);
    if (!body) { *why = "the equipment-slot refresh not found once"; return false; }
    uint8_t* const fn = body - kBodyAt;
    uint8_t* const call = fn + kSetClassCall;
    uint8_t* const target = pat::FollowCall(call);
    if (!target) { *why = "the refresh's SetChildActorClass call is not a direct call"; return false; }
    if (!game.text.Contains(target)) { *why = "the refresh's SetChildActorClass call is already redirected"; return false; }
    const int32_t slot = util::ReadUnaligned<int32_t>(fn + kVcallDisp);
    const uint8_t* const st = npc::FindFirstNearPattern(target, 0x30, kStoreClass);
    int tails = 0;
    const uint8_t* const tail = npc::FindNearPattern(target, 0x600, kSetClassTail, &tails);
    if (!st || tails != 1) { *why = "SetChildActorClass not recognised"; return false; }
    const int32_t tailSlot = util::ReadUnaligned<int32_t>(tail + kTailVcall);
    const uint32_t tpl0 = util::ReadUnaligned<uint32_t>(tail + kTailTpl1);
    const uint32_t tpl1 = util::ReadUnaligned<uint32_t>(tail + kTailTpl2);
    const uint32_t tpl2 = util::ReadUnaligned<uint32_t>(tail + kTailTpl3);
    if (tailSlot != slot || slot <= 0 || slot > 0x2000 || (slot & 7)) {
        *why = "the refresh's virtual call after SetChildActorClass is not SetChildActorClass's own CreateChildActor call";
        return false;
    }
    const uint32_t cls = util::ReadUnaligned<uint32_t>(st + 3);
    const uint8_t* const lc = npc::FindFirstNearPattern(call, 0x90, kLoadChild);
    if (!lc || !npc::FindFirstNearPattern(lc, 0x40, kDeadTest)) { *why = "the refresh's child actor test not found"; return false; }
    const uint32_t child = util::ReadUnaligned<uint32_t>(lc + 3);
    int meshUses = 0;
    const Pattern meshPat = ParsePattern(kMeshUse);
    const uint8_t* const mu = npc::FindNearPattern(lc, 0xA0, meshPat, &meshUses);
    out->meshOff = 0;
    if (mu && meshUses == 1 && mu + kMeshJne + 2 + static_cast<int8_t>(mu[kMeshJne + 1]) == mu + meshPat.size() + 4)
        out->meshOff = util::ReadUnaligned<uint32_t>(mu + kMeshDisp);
    if (tpl0 != tpl1 || tpl0 != tpl2 || child != cls + 8 || tpl0 != cls + 0x10 || cls > 0x1000) {
        *why = "odd component offsets";
        return false;
    }
    uint8_t* const sw = pat::FindUnique(game.text, kSwitchBody);
    out->switchPov = sw ? sw - kSwitchAt : nullptr;
    out->switchCur = out->switchSkip = 0;
    if (out->switchPov) {
        out->switchSkip = util::ReadUnaligned<uint32_t>(out->switchPov + 0x11);
        out->switchCur = util::ReadUnaligned<uint32_t>(out->switchPov + 0x29);
    }
    out->vcall = fn + kVcall;
    out->refresh = fn;
    out->call = call;
    out->setClass = target;
    out->vslot = static_cast<uint32_t>(slot);
    out->classOff = cls;
    out->childOff = child;
    out->templateOff = tpl0;
    return true;
}

bool InstallEquipRefreshOneSpawn(bool beforeGameCode, int mode, int keep, bool labPov)
{
    if (g_call) return true;
    if (mode == 0 && keep == 0 && !labPov) {
        Log("[onespawn] EquipRefreshOneSpawn and EquipRefreshKeepActor off in OblivionPerfFix.ini (take a restart to switch on)");
        return false;
    }
    if (!beforeGameCode) return Fail("installation requires game startup");
    const GameModule& game = Game();
    EquipOneSpawnSites s{};
    const char* why = "";
    if (!EquipRefreshOneSpawnLocate(game, &s, &why)) return Fail(why);
    uint8_t* const stub = AllocNearGame(16);
    if (!stub) return Fail("no memory near the game's code");
    rollback::PatchSite site{};
    if (!npc::MakeDisp4Patch(s.call, stub, &site)) {
        FreeOwnCode(stub);
        return Fail("stub out of reach");
    }
    npc::WriteJumpStub(stub, reinterpret_cast<void*>(&Hook));
    if (!rollback::SealExecMemoryOrFree(stub, 16, "onespawn")) return Fail("stub protection");
    g_setClass = reinterpret_cast<SetClassFn>(s.setClass);
    g_classOff = s.classOff;
    g_childOff = s.childOff;
    g_tplOff = s.templateOff;
    g_on.store(mode != 0);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), stub, {}, /*liveExposed=*/!beforeGameCode, "onespawn");
    if (!ro.applied) {
        if (ro.canClearOriginals) g_setClass = nullptr;
        return Fail("call patch");
    }
    g_call = s.call;
    if (keep != 0 || labPov) InstallKeep(s, labPov && keep == 0);
    g_keepOn.store(keep != 0 && g_switch);
    Log("[onespawn] installed: the equipment-slot refresh exe+0x%X's SetChildActorClass call exe+0x%X (-> exe+0x%X, CreateChildActor "
        "slot +0x%X after it and inside it; class +0x%X, child +0x%X, template +0x%X); EquipRefreshOneSpawn %d",
        static_cast<unsigned>(npc::RvaOf(game, s.refresh)), static_cast<unsigned>(npc::RvaOf(game, s.call)),
        static_cast<unsigned>(npc::RvaOf(game, s.setClass)), s.vslot, s.classOff, s.childOff, s.templateOff, mode != 0 ? 1 : 0);
    if (keep != 0 || labPov) Log("[onespawn] EquipRefreshKeepActor %d", g_keepOn.load() ? 1 : 0);
    return true;
}

void SetEquipRefreshKeepActor(int keep)
{
    if (!g_call || !g_switch) return;
    const bool on = keep != 0;
    if (g_keepOn.exchange(on) != on) Log("[onespawn] EquipRefreshKeepActor %d", on ? 1 : 0);
}

bool EquipRefreshKeepIsKeptActor(const void* obj)
{
    if (!obj || !InViewSwitch()) return false;
    for (int i = 0; i < g_numKept; ++i)
        if (g_keptActors[i] == obj) return true;
    return false;
}

uint32_t EquipRefreshKeepSwitchSerial() { return g_switchSerial; }
bool EquipRefreshKeepLastScope() { return g_lastScope; }
void* EquipRefreshPovCaller() { return g_lastCaller; }
bool EquipRefreshKeepIsOn() { return g_switch && g_keepOn.load(std::memory_order_relaxed); }
void EquipRefreshKeepArmSkip(const uint8_t* cac) { if (g_vcallSite) ArmSkip(cac); }
void EquipRefreshSetPovLab(bool on) { g_povLab.store(on && g_switch); }
uint64_t EquipRefreshPovGame(uint8_t* ctrl, uint64_t pov, uint64_t remember, uint64_t r9) { return g_switchOrig(ctrl, pov, remember, r9); }
bool EquipRefreshOneSpawnIsOn() { return g_call && g_on.load(std::memory_order_relaxed); }
uint8_t* EquipRefreshOneSpawnSetClass() { return g_call ? reinterpret_cast<uint8_t*>(g_setClass) : nullptr; }
void EquipRefreshOneSpawnGameCall(uint8_t* cac, void* cls, void* tmpl) { g_setClass(cac, cls, tmpl); }

void SetEquipRefreshOneSpawn(int mode)
{
    if (!g_call) return;
    const bool on = mode != 0;
    if (g_on.exchange(on) != on) Log("[onespawn] EquipRefreshOneSpawn %d", on ? 1 : 0);
}

void LogEquipRefreshOneSpawnStats()
{
    const uint64_t kept = s_kept.exchange(0), keepNot = s_keepNot.exchange(0), noMesh = s_keepNoMesh.exchange(0);
    if (kept || keepNot || noMesh)
        Log("[onespawn] %llu same-class refreshes in a view switch kept their clothing actor (EquipRefreshKeepActor), %llu others in a "
            "view switch left to the game, %llu not kept because the piece had lost its mesh (rebuilt as in the game)",
            static_cast<unsigned long long>(kept), static_cast<unsigned long long>(keepNot), static_cast<unsigned long long>(noMesh));
    const uint64_t once = s_once.exchange(0), game = s_game.exchange(0);
    if (!once && !game) return;
    Log("[onespawn] %llu same-class equipment refreshes built their clothing once (the game builds it twice), %llu the game's way",
        static_cast<unsigned long long>(once), static_cast<unsigned long long>(game));
}

#ifdef OPF_SELFTEST
bool EquipRefreshKeepMeshOk(const uint8_t* cac) { return KeepMeshOk(cac); }
uint64_t EquipRefreshKeepTestNoMesh() { return s_keepNoMeshTotal.load(); }
uint32_t EquipRefreshKeepTestMeshOff() { return g_meshOff; }
bool EquipRefreshKeepTestInstall(const EquipOneSpawnSites& s, const char** why)
{
    g_keepWhy = "";
    const bool ok = InstallKeep(s, false);
    *why = g_keepWhy;
    return ok;
}
bool EquipRefreshKeepInViewSwitch() { return g_switch && InViewSwitch(); }
bool EquipRefreshPovHooked() { return g_switch != nullptr; }

void* EquipRefreshOneSpawnTestSetup(void* fakeSetClass, uint32_t classOff, uint32_t childOff, uint32_t tplOff)
{
    void* const prev = reinterpret_cast<void*>(g_setClass);
    g_setClass = reinterpret_cast<SetClassFn>(fakeSetClass);
    g_classOff = classOff;
    g_childOff = childOff;
    g_tplOff = tplOff;
    return prev;
}
void* EquipRefreshOneSpawnTestHook() { return reinterpret_cast<void*>(&Hook); }
void EquipRefreshKeepTestScope(bool in)
{
    if (in) {
        g_povThread = GetCurrentThreadId();
        if (g_povDepth == 0) { g_numKept = 0; ++g_switchSerial; }
        ++g_povDepth;
    } else if (g_povDepth > 0 && --g_povDepth == 0) {
        g_numKept = 0;
    }
}
void EquipRefreshKeepTestKept(const void* actor)
{
    if (g_numKept < kMaxKept) g_keptActors[g_numKept++] = static_cast<const uint8_t*>(actor);
}
void* EquipRefreshKeepTestVcallHook() { return reinterpret_cast<void*>(&VcallHook); }
void* EquipRefreshKeepTestSwitchHook() { return reinterpret_cast<void*>(&SwitchHook); }
void* EquipRefreshKeepTestSwitchOrig(void* fake)
{
    void* const prev = reinterpret_cast<void*>(g_switchOrig);
    g_switchOrig = reinterpret_cast<SwitchFn>(fake);
    return prev;
}
uint32_t EquipRefreshKeepTestViewOff() { return g_curOff; }
uint32_t EquipRefreshKeepTestSkipOff() { return g_skipOff; }
uint8_t* EquipRefreshKeepTestSwitchTrampoline() { return reinterpret_cast<uint8_t*>(g_switchOrig); }
#endif

}  // namespace opf
