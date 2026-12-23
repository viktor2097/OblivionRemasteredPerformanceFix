// FrameRateLimitAtStart: re-applies the player's saved Frame Rate Limit after FSR frame generation's first
// start-up off->on switch (on non-NVIDIA GPUs without Reflex and with no menu open), fixing the stock bug where
// Altar's FG switch clears FrameRateLimit to 0 at launch.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <cstring>
#include <intrin.h>

namespace opf {
namespace {

constexpr const char* kSwitch =
    "40 55 53 57 48 8B EC 48 83 EC 50 65 48 8B 04 25 58 00 00 00 0F B6 FA 8B 0D ?? ?? ?? ?? BA ?? ?? 00 00 48 8B 1C C8 "
    "48 03 DA 8B 03 39 05 ?? ?? ?? ?? 0F 8F ?? ?? ?? ?? 8B 03 39 05 ?? ?? ?? ?? 0F 8F ?? ?? ?? ?? 8B 03 39 05 ?? ?? ?? ?? "
    "0F 8F ?? ?? ?? ?? 40 38 3D ?? ?? ?? ?? 0F 84 ?? ?? ?? ?? 8B 03 39 05 ?? ?? ?? ?? 4C 89 64 24 78 4C 89 B4 24 80 00 00 00 "
    "4C 8D 35 ?? ?? ?? ?? 4C 89 BC 24 88 00 00 00 0F 8F ?? ?? ?? ?? 8B 03 4C 8D 3D ?? ?? ?? ?? 39 05";
constexpr size_t kInitJg = 0x3F, kStateCmp = 0x53, kStashLea = 0x8C, kNameLea = 0x12C, kSetCallA = 0x1CB, kSetCallB = 0x23F;
constexpr size_t kInitStrLea = 0x19, kInitNameLea = 0x20, kReflexCmpA = 0x26E, kReflexCmpB = 0x3C6;
constexpr uint8_t kFirstInsns[7] = {0x40, 0x55, 0x53, 0x57, 0x48, 0x8B, 0xEC};

constexpr const char* kReflexInit =
    "48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 83 3D ?? ?? ?? ?? FF 0F 85 ?? ?? ?? ?? E8 ?? ?? ?? ?? 84 C0 74 19 E8 ?? ?? ?? ?? 84 C0 74 10 "
    "E8 ?? ?? ?? ?? 84 C0 74 07 B0 01 E9 ?? ?? ?? ?? 32 C0 E9";
constexpr size_t kInitBack = 0x13, kInitVendorCall = 0x22, kInitStoreJmpA = 0x36, kInitStoreJmpB = 0x3D;
constexpr uint8_t kVendorFn[14] = {0x81, 0x3D, 0, 0, 0, 0, 0xDE, 0x10, 0x00, 0x00, 0x0F, 0x94, 0xC0, 0xC3};
constexpr uint32_t kNvidia = 0x10DE;

constexpr const char* kFsrSink =
    "48 89 74 24 10 57 48 83 EC 20 48 8B F1 48 8B 0D ?? ?? ?? ?? 48 8B 01 FF 90 88 00 00 00 84 C0 74 19 48 8B 0D ?? ?? ?? ?? "
    "48 8B 01 FF 90 88 00 00 00 84 C0 74 05 40 B7 01 EB 03 40 32 FF 40 38 3D ?? ?? ?? ?? 74 ?? 48 89 5C 24 30 48 8B 1D ?? ?? ?? ?? "
    "48 8B CB 40 88 3D ?? ?? ?? ?? 48 8B 03 FF 50 18 4C 8B 0B 48 8D 0D ?? ?? ?? ?? 25 00 00 00 FF 48 8D 15 ?? ?? ?? ?? 40 84 FF "
    "44 8B C0 48 0F 45 D1 48 8B CB 41 FF 91 80 00 00 00 40 0F B6 D7 48 8B CE E8";
constexpr size_t kFsrCallT = 0x93;

constexpr const char* kSink =
    "40 53 48 83 EC 20 E8 ?? ?? ?? ?? 48 8B D8 48 85 C0 74 ?? 8B 48 08 F7 C1 00 00 00 60 75 ?? 48 8B 0D ?? ?? ?? ?? 44 8B 01 "
    "44 3B 05 ?? ?? ?? ?? 74 ?? 48 8B 15 ?? ?? ?? ?? 33 C9 B8 10 00 00 00 66 41 0F 6E C8 45 85 C0 44 89 05 ?? ?? ?? ?? "
    "0F 5B C9 0F 44 C8 8B 82 ?? ?? ?? ?? 83 E0 EF 0B C8 89 8A ?? ?? ?? ?? 48 8B CB E8 ?? ?? ?? ?? 48 8B 03 B2 01 48 8B CB "
    "48 83 C4 20 5B 48 FF A0 ?? ?? ?? ??";
constexpr size_t kSinkGetter = 6, kSinkValue = 0x1E;

constexpr const char* kLookup =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 48 83 EC 40 8B 42 08 48 8D B9 ?? ?? ?? ?? 48 8D 35 ?? ?? ?? ?? 48 8B DA "
    "85 C0 74 05 48 8B 12 EB 03 48 8B D6 33 ED 8D 48 FF 85 C0 0F 44 CD E8 ?? ?? ?? ?? 4C 8B C3 8B D0 48 8B CF E8 ?? ?? ?? ?? "
    "83 F8 FF 74 ?? 48 98 48 8D 0C 80 48 8B 07 48 8D 14 C8 48 85 D2 48 8D 42 10 48 0F 44 C5 48 85 C0 75 ?? "
    "48 8D 15 ?? ?? ?? ?? 48 8D 4C 24 30 E8";
constexpr size_t kLookupMap = 0x1A, kLookupHash = 0x3E, kLookupFind = 0x4B;
constexpr size_t kElementSize = 0x28, kValueOffset = 0x10;

struct FStr {
    const wchar_t* data;
    int32_t num, max;
};
struct CmdPair { FStr name, value; };
using SwitchFn = void (*)(void* self, bool on);
using GetterFn = void* (*)();
using HashFn = uint32_t (*)(uint32_t len, const wchar_t* chars);
using FindFn = int32_t (*)(void* map, uint32_t hash, const FStr* key);
using SetFn = bool (*)(const CmdPair* pair, bool force);

uint8_t* g_switch = nullptr;
SwitchFn g_orig = nullptr;
GetterFn g_getter = nullptr;
HashFn g_hash = nullptr;
FindFn g_find = nullptr;
SetFn g_set = nullptr;
const FStr* g_name = nullptr;
const FStr* g_stash = nullptr;
const uint8_t* g_state = nullptr;
const uint8_t* g_reflex = nullptr;
const uint8_t* g_fsrRet = nullptr;
const uint32_t* g_vendor = nullptr;
int32_t* const* g_valueSlot = nullptr;
uint32_t g_mapOffset = 0;
bool g_freeze = false;
int g_mode = 0;
bool g_seen = false;
#ifdef OPF_SELFTEST
int g_testMenu = -1;
int g_testCaller = -1;
#endif
wchar_t g_value[64];

void Narrow(const FStr* s, char* out, size_t size)
{
    size_t i = 0;
    if (s && s->data && s->num > 0)
        for (; i + 1 < size && i + 1 < static_cast<size_t>(s->num) && s->data[i]; ++i)
            out[i] = static_cast<char>(s->data[i] & 0x7F);
    out[i] = 0;
}

int32_t CvarValue()
{
    __try {
        return g_valueSlot && *g_valueSlot ? **g_valueSlot : -1;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return -1;
    }
}

uint32_t VendorId() { return util::SafeReadOr<uint32_t>(g_vendor, 0); }

bool MenuOpen()
{
#ifdef OPF_SELFTEST
    if (g_testMenu >= 0) return g_testMenu != 0;
#endif
    int32_t named = 0, mode = 0;
    return g_freeze && ReadMenuFreeze(&named, &mode) && named != 0;
}

bool SavedValue(void* settings, const FStr* name, FStr* out)
{
    __try {
        if (!settings || (*reinterpret_cast<const uint32_t*>(static_cast<uint8_t*>(settings) + 8) & 0x60000000) != 0) return false;
        uint8_t* const map = static_cast<uint8_t*>(settings) + g_mapOffset;
        const uint32_t hash = g_hash(name->num ? static_cast<uint32_t>(name->num - 1) : 0u, name->num ? name->data : L"");
        const int32_t index = g_find(map, hash, name);
        if (index < 0) return false;
        const uint8_t* const elements = *reinterpret_cast<uint8_t* const*>(map);
        const FStr* const v = reinterpret_cast<const FStr*>(elements + static_cast<size_t>(index) * kElementSize + kValueOffset);
        if (!v->data || v->num < 2 || v->num > static_cast<int32_t>(sizeof g_value / sizeof g_value[0])) return false;
        memcpy(g_value, v->data, static_cast<size_t>(v->num) * sizeof(wchar_t));
        g_value[v->num - 1] = 0;
        out->data = g_value;
        out->num = out->max = v->num;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void SwitchHook(void* self, bool on)
{
#ifdef OPF_SELFTEST
    const bool fromFsr = g_testCaller >= 0 ? g_testCaller == 1 : _ReturnAddress() == g_fsrRet;
#else
    const bool fromFsr = _ReturnAddress() == g_fsrRet;
#endif
    const bool wasOn = *g_state != 0;
    g_orig(self, on);
    if (g_seen || !on || wasOn) return;
    g_seen = true;
    if (!fromFsr) {
        Log("[fpscap] frame generation's first switch on did not come from FSR frame generation's sink (DLSS frame generation's sinks "
            "or another caller; Frame Rate Limit now %d): left to the game (only FSR frame generation on AMD and Intel GPUs is verified)",
            CvarValue());
        return;
    }
    const uint32_t vendor = VendorId();
    if (vendor == kNvidia || vendor == 0) {
        Log("[fpscap] frame generation's first switch on with GPU vendor 0x%04X (%s; Frame Rate Limit now %d): left to the game "
            "(only FSR frame generation on AMD and Intel GPUs is verified)",
            vendor, vendor ? "NVIDIA" : "not known", CvarValue());
        return;
    }
    if (g_reflex && *g_reflex) {
        Log("[fpscap] frame generation's first switch on also switched NVIDIA Reflex on (Frame Rate Limit now %d): left to the game "
            "(with Reflex the limit goes to Reflex's own limiter, not verified)", CvarValue());
        return;
    }
    if (MenuOpen()) {
        Log("[fpscap] frame generation's first switch came with a menu open: left to the game");
        return;
    }
    if (CvarValue() > 0) {
        Log("[fpscap] frame generation on at start-up left the Frame Rate Limit at %d: nothing to do", CvarValue());
        return;
    }
    char stash[64], saved[64];
    Narrow(g_stash, stash, sizeof stash);
    FStr value{};
    if (!g_name || !g_name->data || g_name->num < 2 || !SavedValue(g_getter(), g_name, &value)) {
        Log("[fpscap] frame generation on at start-up (Frame Rate Limit now %d, was \"%s\"); no saved Frame Rate Limit found: left to the game",
            CvarValue(), stash);
        return;
    }
    Narrow(&value, saved, sizeof saved);
    const int32_t before = CvarValue();
    const CmdPair pair{*g_name, value};
    g_set(&pair, false);
    Log("[fpscap] frame generation on at start-up set the Frame Rate Limit to %d (stored \"%s\"); the saved \"%s\" applied again as the "
        "Graphics page does: now %d%s",
        before, stash, saved, CvarValue(), strcmp(stash, saved) != 0 ? " (stored and saved values differ)" : "");
}

rollback::RollbackOutcome PatchEntry(uint8_t* fn, uint8_t* stub, bool beforeGameCode, void* codeBase)
{
    if (!util::FitsRel32(fn + 5, stub)) {
        rollback::RollbackOutcome out{};
        rollback::SafeDeregisterAndFree(codeBase, /*allRestored=*/true, /*liveExposed=*/false, {}, &out, {}, "fpscap");
        return out;
    }
    uint8_t insn[5] = {0xE9};
    util::WriteUnaligned<int32_t>(insn + 1, static_cast<int32_t>(stub - (fn + 5)));
    return rollback::CommitSingleSiteAtomic(fn, kFirstInsns, insn, sizeof insn, beforeGameCode, codeBase, {}, "fpscap");
}

}  // namespace

bool FindFrameCapStart()
{
    if (g_switch) return true;
    const GameModule& game = Game();
    const auto sw = FindAll(game.text, ParsePattern(kSwitch));
    const auto sink = FindAll(game.text, ParsePattern(kSink));
    const auto look = FindAll(game.text, ParsePattern(kLookup));
    const auto fsr = FindAll(game.text, ParsePattern(kFsrSink));
    const auto rinit = FindAll(game.text, ParsePattern(kReflexInit));
    if (sw.size() != 1 || sink.size() != 1 || look.size() != 1 || fsr.size() != 1 || rinit.size() != 1) {
        Log("[fpscap] frame generation switch / Frame Rate Limit sink / saved-settings lookup / FSR frame generation sink / Reflex "
            "flag's initialisation not found (%zu / %zu / %zu / %zu / %zu matches): fix not installed",
            sw.size(), sink.size(), look.size(), fsr.size(), rinit.size());
        return false;
    }
    uint8_t* const t = sw[0];
    const auto inData = [&](const void* p, uintptr_t align) {
        return (game.data.Contains(p) || game.rdata.Contains(p)) && (reinterpret_cast<uintptr_t>(p) & (align - 1)) == 0;
    };
    uint8_t* const init = RipTarget(t + kInitJg, 2, 6);
    const bool initOk = game.text.Contains(init) && init[kInitStrLea] == 0x48 && init[kInitStrLea + 1] == 0x8D &&
                        init[kInitStrLea + 2] == 0x15 && init[kInitNameLea] == 0x48 && init[kInitNameLea + 1] == 0x8D &&
                        init[kInitNameLea + 2] == 0x0D;
    const auto* const str = initOk ? reinterpret_cast<const wchar_t*>(RipTarget(init + kInitStrLea, 3, 7)) : nullptr;
    const auto* const name = reinterpret_cast<const FStr*>(RipTarget(t + kNameLea, 3, 7));
    const bool nameAgrees = initOk && RipTarget(init + kInitNameLea, 3, 7) == reinterpret_cast<const uint8_t*>(name);
    const auto* const stash = reinterpret_cast<const FStr*>(RipTarget(t + kStashLea, 3, 7));
    const uint8_t* const state = RipTarget(t + kStateCmp, 3, 7);
    const bool reflexOk = t[kReflexCmpA] == 0x40 && t[kReflexCmpA + 1] == 0x38 && t[kReflexCmpA + 2] == 0x35 &&
                          t[kReflexCmpB] == 0x80 && t[kReflexCmpB + 1] == 0x3D && t[kReflexCmpB + 6] == 0x00 &&
                          RipTarget(t + kReflexCmpA, 3, 7) == RipTarget(t + kReflexCmpB, 2, 7);
    const uint8_t* const reflex = reflexOk ? RipTarget(t + kReflexCmpB, 2, 7) : nullptr;
    const bool fsrOk = RipTarget(fsr[0] + kFsrCallT, 1, 5) == t;
    const uint8_t* const ri = rinit[0];
    const uint8_t* const back = RipTarget(ri + kInitBack, 2, 6);
    const uint8_t* const store = RipTarget(ri + kInitStoreJmpA, 1, 5);
    const uint8_t* const vfn = RipTarget(ri + kInitVendorCall, 1, 5);
    const bool vfnOk = game.text.Contains(vfn) && memcmp(vfn, kVendorFn, 2) == 0 &&
                       memcmp(vfn + 6, kVendorFn + 6, sizeof kVendorFn - 6) == 0;
    const auto* const vendor = vfnOk ? reinterpret_cast<const uint32_t*>(RipTarget(vfn, 2, 10)) : nullptr;
    const bool initOwn = back > t && back < t + 0x500 && store > t && store < t + 0x500 &&
                         RipTarget(ri + kInitStoreJmpB, 1, 5) == store && store[0] == 0x48 && store[1] == 0x8D && store[2] == 0x0D &&
                         RipTarget(store, 3, 7) == RipTarget(ri, 3, 7) && store[7] == 0x88 && store[8] == 0x05 && reflex &&
                         RipTarget(store + 7, 2, 6) == reflex;
    const bool vendorOk = initOwn && vendor && inData(vendor, 4);
    uint8_t* const setA = pat::FollowCall(t + kSetCallA);
    uint8_t* const setB = pat::FollowCall(t + kSetCallB);
    const bool strOk = str && inData(str, 2) && wcscmp(str, L"Altar.GraphicsOptions.FrameRateLimit") == 0;
    const uint32_t mapOffset = util::ReadUnaligned<uint32_t>(look[0] + kLookupMap);
    uint8_t* const getter = RipTarget(sink[0] + kSinkGetter, 1, 5);
    auto* const valueSlot = reinterpret_cast<int32_t* const*>(RipTarget(sink[0] + kSinkValue, 3, 7));
    uint8_t* const hash = RipTarget(look[0] + kLookupHash, 1, 5);
    uint8_t* const find = RipTarget(look[0] + kLookupFind, 1, 5);
    if (!strOk || !nameAgrees || !inData(name, 8) || !inData(stash, 8) || !inData(state, 1) || !setA || setA != setB ||
        !game.text.Contains(setA) || !game.text.Contains(getter) || !game.text.Contains(hash) || !game.text.Contains(find) ||
        !inData(valueSlot, 8) || mapOffset == 0 || mapOffset > 0x1000 || (mapOffset & 7) ||
        memcmp(t, kFirstInsns, sizeof kFirstInsns) != 0 || !reflex || !inData(reflex, 1) || !fsrOk || !vendorOk) {
        Log("[fpscap] unexpected code (name string %s, name %s, setter calls %s, map +0x%X, Reflex flag %s, FSR sink %s, Reflex flag's "
            "initialisation %s, vendor check %s): fix not installed",
            strOk ? "ok" : "differs", nameAgrees ? "agrees" : "differs", setA && setA == setB ? "agree" : "differ", mapOffset,
            reflex ? "ok" : "differs", fsrOk ? "calls the switch" : "differs", initOwn ? "ok" : "differs", vfnOk ? "ok" : "differs");
        return false;
    }
    g_name = name;
    g_stash = stash;
    g_state = state;
    g_reflex = reflex;
    g_vendor = vendor;
    g_fsrRet = fsr[0] + kFsrCallT + 5;
    g_set = reinterpret_cast<SetFn>(setA);
    g_getter = reinterpret_cast<GetterFn>(getter);
    g_hash = reinterpret_cast<HashFn>(hash);
    g_find = reinterpret_cast<FindFn>(find);
    g_valueSlot = valueSlot;
    g_mapOffset = mapOffset;
    g_switch = t;
    return true;
}

uint8_t* AltarCommandSetter()
{
    uint8_t* const sw = pat::FindUnique(Game().text, kSwitch);
    if (!sw) return nullptr;
    uint8_t* const a = pat::FollowCall(sw + kSetCallA);
    return a && a == pat::FollowCall(sw + kSetCallB) && Game().text.Contains(a) ? a : nullptr;
}

bool InstallFrameCapStart(bool beforeGameCode, int mode)
{
    if (!FindFrameCapStart()) return false;
    if (g_orig) return true;
    if (*g_state != 0) {
        Log("[fpscap] the game has already switched frame generation on%s: fix not installed",
            beforeGameCode ? "" : " (loaded late)");
        return false;
    }
    uint8_t* const region = AllocNearGame(0x40);
    if (!region) {
        Log("[fpscap] no free memory near the game's code: fix not installed");
        return false;
    }
    if (!util::FitsRel32(g_switch + 5, region)) {
        FreeOwnCode(region);
        Log("[fpscap] stub out of rel32 reach: fix not installed");
        return false;
    }
    // Layout: [0x00] jmpAbs(SwitchHook), [0x20] stolen kFirstInsns + jmpAbs(g_switch + 7)
    x64::Emitter em(region, 0x40);
    em.jmpAbs(reinterpret_cast<void*>(&SwitchHook)).alignCC(0x20).bytes(kFirstInsns, sizeof kFirstInsns).jmpAbs(g_switch + sizeof kFirstInsns);
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, 0x40, "fpscap")) return false;
    g_orig = reinterpret_cast<SwitchFn>(region + 0x20);
    g_freeze = FindFreezeSubsystem();
    g_mode = mode;
    const rollback::RollbackOutcome outcome = PatchEntry(g_switch, region, beforeGameCode, region);
    if (!outcome.applied) {
        if (outcome.canClearOriginals) g_orig = nullptr;
        Log("[fpscap] could not patch the frame generation switch at exe+0x%llX: fix not installed",
            static_cast<unsigned long long>(g_switch - Game().base));
        return false;
    }
    Log("[fpscap] frame generation switch exe+0x%llX detoured (setter exe+0x%llX, SavedSettings +0x%X%s%s): %s",
        static_cast<unsigned long long>(g_switch - Game().base),
        static_cast<unsigned long long>(reinterpret_cast<uint8_t*>(g_set) - Game().base),
        g_mapOffset, g_freeze ? "" : ", no freeze subsystem: menus not checked", beforeGameCode ? "" : ", loaded late",
        mode == 1 ? "the saved Frame Rate Limit is applied after FSR frame generation's start-up switch on AMD and Intel GPUs"
                  : "log only");
    return true;
}

// Production-called by render/rvt_rt_fast.cpp as well as self-tests.
const uint32_t* FrameCapStartTestVendor() { return g_vendor; }

// Read-only query of Altar's global Frame Generation flag (discovered by FindFrameCapStart).
bool FrameCapStartFgActive()
{
    return util::SafeReadOr<uint8_t>(g_state, 0) != 0;
}

#ifdef OPF_SELFTEST
bool FrameCapStartTestPatched()
{
    if (!g_switch || !g_orig || g_switch[0] != 0xE9) return false;
    const uint8_t* const stub = RipTarget(g_switch, 1, 5);
    const uint8_t* const tramp = reinterpret_cast<const uint8_t*>(g_orig);
    return stub + 0x20 == tramp && stub[0] == 0xFF && stub[1] == 0x25 && memcmp(tramp, kFirstInsns, sizeof kFirstInsns) == 0 &&
           tramp[sizeof kFirstInsns] == 0xFF && memcmp(g_switch + 5, kFirstInsns + 5, 2) == 0;
}

bool FrameCapStartTestRun(void* fakeOrig, void* fakeGetter, void* fakeHash, void* fakeFind, void* fakeSet, const void* name,
                          const uint8_t* state, int menu, int mode, bool on, bool reset, int caller, const uint8_t* reflex,
                          int32_t* const* valueSlot, const uint32_t* vendor)
{
    if (reset) g_seen = false;
    g_state = state;
    g_reflex = reflex;
    g_vendor = vendor;
    g_testCaller = caller;
    g_orig = reinterpret_cast<SwitchFn>(fakeOrig);
    g_getter = reinterpret_cast<GetterFn>(fakeGetter);
    g_hash = reinterpret_cast<HashFn>(fakeHash);
    g_find = reinterpret_cast<FindFn>(fakeFind);
    g_set = reinterpret_cast<SetFn>(fakeSet);
    g_name = static_cast<const FStr*>(name);
    g_stash = nullptr;
    g_valueSlot = valueSlot;
    g_mapOffset = 0x1C8;
    g_testMenu = menu;
    g_mode = mode;
    SwitchHook(nullptr, on);
    return g_seen;
}
#endif

}  // namespace opf
