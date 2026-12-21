// SaveThumbLeftoverFix: removes a save's thumbnail callback binding from Altar's screenshot service delegate
// once its callback finishes, fixing the stock leak where removal only runs against the engine delegate.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <atomic>
#include <cstring>
#include <mutex>

namespace opf {
namespace {

constexpr char kServiceBind[] =
    "80 BB 88 03 00 00 00 0F 84 ?? ?? ?? ?? 4C 8D 0D ?? ?? ?? ?? 4D 8B C6 48 8D 54 24 ?? 48 8D 8B 70 03 00 00 E8 ?? ?? ?? ?? "
    "4C 8B 00 4C 89 87 98 01 00 00";
constexpr size_t kSbCallbackLea = 0x0D, kSbAddRawCall = 0x23;
constexpr char kEngineBind[] = "4C 8D 0D ?? ?? ?? ?? 4D 8B C6 48 8D 54 24 ?? 48 8D 0D ?? ?? ?? ?? E8";
constexpr size_t kEbDelegateLea = 0x0F, kEbAddRawCall = 0x16, kEngineBindSearch = 0x600;
constexpr char kCallback[] =
    "48 89 5C 24 10 48 89 74 24 18 57 48 83 EC 20 89 54 24 30 48 8B F9 44 89 44 24 34 49 8B D9 48 8B 44 24 30 48 89 01 "
    "48 8D 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? 48 8D 4F 08 48 8B D3 E8 ?? ?? ?? ?? 48 8D 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? "
    "48 8B 57 18 48 85 D2 74 0C 48 8D 0D ?? ?? ?? ?? E8";
constexpr size_t kCbDelegateLea = 0x55, kCbRemoveCall = 0x5C;
constexpr char kRawExec[] =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 48 83 EC 20 48 8B 41 18 8B F2 48 8B E9 48 89 44 24 30 48 8D 54 24 30 "
    "49 8B D9 48 8D 4C 24 30 41 8B F8 E8 ?? ?? ?? ?? 4C 8B CB 44 8B C7 8B D6 48 8B C8 FF 55 20 48 8B 5C 24 38 B0 01 48 8B 6C "
    "24 40 48 8B 74 24 48 48 83 C4 20 5F C3";
constexpr size_t kRawExecAnchor = 0x42, kDelegateExecuteIfSafe = 0x60, kInstanceHandle = 0x10;

using AddRawFn = uint64_t* (*)(void* delegate, uint64_t* outHandle, void* object, void* fn);
using RemoveFn = bool (*)(void* delegate, uint64_t handle);

AddRawFn g_addRaw = nullptr;
RemoveFn g_remove = nullptr;
const uint8_t* g_rawExec = nullptr;
uint8_t *g_removeThunk = nullptr, *g_engineDelegate = nullptr;
bool g_installed = false;
std::atomic<bool> g_on{false};
std::mutex g_lock;
uint8_t* g_bindDelegate = nullptr;
uint64_t g_bindHandle = 0;
DWORD g_bindThread = 0;
std::atomic<uint64_t> s_bound{0}, s_removed{0}, s_notFound{0};

uint8_t* JumpThunk(void* target)
{
    uint8_t* const region = AllocNearGame(16);
    if (!region) return nullptr;
    x64::Emitter em(region, 16);
    em.jmpAbs(target);
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, 16, "thumbleft")) return nullptr;
    return region;
}

bool MakeCallSite(uint8_t* call, const uint8_t* thunk, rollback::PatchSite* out)
{
    if (call[0] != 0xE8 || !util::FitsRel32(call + 5, thunk)) return false;
    const auto rel32 = static_cast<int32_t>(thunk - (call + 5));
    *out = rollback::PatchSite::MakeCode(call + 1, &rel32, 4);
    return out->snapshotOk;
}

uint64_t* AddRawHook(void* delegate, uint64_t* outHandle, void* object, void* fn)
{
    uint64_t* const r = g_addRaw(delegate, outHandle, object, fn);
    if (g_on.load(std::memory_order_relaxed) && r && *r) {
        std::lock_guard<std::mutex> lk(g_lock);
        g_bindDelegate = static_cast<uint8_t*>(delegate);
        g_bindHandle = *r;
        g_bindThread = GetCurrentThreadId();
        s_bound.fetch_add(1, std::memory_order_relaxed);
    }
    return r;
}

}  // namespace

uint8_t* SaveThumbLeftoverFind(const uint8_t* delegate, uint64_t handle)
{
    if (!delegate || handle == 0) return nullptr;
    uint8_t* const* const list = *reinterpret_cast<uint8_t* const* const*>(delegate);
    const int32_t num = *reinterpret_cast<const int32_t*>(delegate + 8);
    for (int32_t i = 0; i < num; ++i) {
        const uint8_t* const e = reinterpret_cast<const uint8_t*>(list) + 16ll * i;
        uint8_t* const inst = *reinterpret_cast<uint8_t* const*>(e);
        if (*reinterpret_cast<const int32_t*>(e + 8) != 0 && inst && *reinterpret_cast<const uint64_t*>(inst + kInstanceHandle) == handle)
            return inst;
    }
    return nullptr;
}

bool SaveThumbLeftoverShouldRemove(bool on, uint64_t handle, uint64_t boundHandle, DWORD boundThread, DWORD thread, bool foundRawExec)
{
    return on && handle != 0 && handle == boundHandle && boundThread == thread && foundRawExec;
}

namespace {
bool RemoveHook(void* delegate, uint64_t handle)
{
    const bool r = g_remove(delegate, handle);
    if (!g_on.load(std::memory_order_relaxed) || handle == 0) return r;
    uint8_t* svc = nullptr;
    uint64_t bh = 0;
    DWORD bt = 0;
    {
        std::lock_guard<std::mutex> lk(g_lock);
        svc = g_bindDelegate; bh = g_bindHandle; bt = g_bindThread;
    }
    if (handle != bh || bt != GetCurrentThreadId() || !svc) return r;
    uint8_t* const inst = SaveThumbLeftoverFind(svc, handle);
    const bool raw = inst && g_rawExec &&
                     *reinterpret_cast<uint8_t* const*>(*reinterpret_cast<uint8_t* const*>(inst) + kDelegateExecuteIfSafe) == g_rawExec;
    if (!SaveThumbLeftoverShouldRemove(true, handle, bh, bt, GetCurrentThreadId(), raw)) {
        s_notFound.fetch_add(1, std::memory_order_relaxed);
        return r;
    }
    {
        std::lock_guard<std::mutex> lk(g_lock);
        if (g_bindHandle == handle) { g_bindDelegate = nullptr; g_bindHandle = 0; g_bindThread = 0; }
    }
    if (g_remove(svc, handle)) s_removed.fetch_add(1, std::memory_order_relaxed);
    return r;
}
}  // namespace

uint8_t* SaveThumbLeftoverResolve(uint8_t* p)
{
    return (g_removeThunk && p == g_removeThunk) ? reinterpret_cast<uint8_t*>(g_remove) : p;
}

const char* SaveThumbLeftoverDiscover(const GameModule& game, SaveThumbLeftoverSites* out)
{
    uint8_t* const site = pat::FindUnique(game.text, kServiceBind);
    if (!site) return "the save function's service binding";
    uint8_t* const callback = RipTarget(site + kSbCallbackLea, 3, 7);
    uint8_t* const addRawCall = site + kSbAddRawCall;
    uint8_t* const addRaw = pat::FollowCall(addRawCall);
    if (!game.text.Contains(callback) || !MatchesAt(callback, ParsePattern(kCallback))) return "the save's thumbnail callback";
    if (!addRaw || !game.text.Contains(addRaw)) return "the service binding's AddRaw call";
    uint8_t* const engine = RipTarget(callback + kCbDelegateLea, 3, 7);
    uint8_t* const removeCall = callback + kCbRemoveCall;
    uint8_t* const removeTarget = pat::FollowCall(removeCall);
    uint8_t* const remove = removeTarget ? SaveThumbLeftoverResolve(removeTarget) : nullptr;
    if (!game.data.Contains(engine) || !remove || !game.text.Contains(remove)) return "the callback's Remove call";

    bool same = false;
    const Pattern eb = ParsePattern(kEngineBind);
    for (uint8_t* q = site; q < site + kEngineBindSearch && q + 0x1B <= game.text.end && !same; ++q)
        if (MatchesAt(q, eb) && RipTarget(q, 3, 7) == callback && RipTarget(q + kEbDelegateLea, 3, 7) == engine &&
            pat::FollowCall(q + kEbAddRawCall) == addRaw)
            same = true;
    if (!same) return "the engine branch's binding with the same AddRaw";

    uint8_t* rawExec = nullptr;
    {
        const Pattern full = ParsePattern(kRawExec);
        Pattern tail{{full.bytes.begin() + kRawExecAnchor, full.bytes.end()},
                     {full.care.begin() + kRawExecAnchor, full.care.end()}};
        int n = 0;
        for (uint8_t* h : FindAll(game.text, tail))
            if (h - kRawExecAnchor >= game.text.begin && MatchesAt(h - kRawExecAnchor, full)) { rawExec = h - kRawExecAnchor; ++n; }
        if (n != 1) rawExec = nullptr;
    }
    if (!rawExec) return "the raw delegate's ExecuteIfSafe";
    if (out) *out = {site, addRawCall, callback, removeCall, engine, rawExec};
    return nullptr;
}

bool InstallSaveThumbLeftoverFix(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) { Log("[thumbleft] can only be installed at start-up (loaded late here), not installed"); return false; }
    const GameModule& game = Game();
    SaveThumbLeftoverSites s{};
    if (const char* why = SaveThumbLeftoverDiscover(game, &s)) {
        Log("[thumbleft] %s not found: SaveThumbLeftoverFix not installed (the game's leftover bindings stay)", why);
        return false;
    }
    g_addRaw = reinterpret_cast<AddRawFn>(pat::FollowCall(s.addRawCall));
    g_remove = reinterpret_cast<RemoveFn>(SaveThumbLeftoverResolve(pat::FollowCall(s.removeCall)));
    g_engineDelegate = s.engineDelegate;
    g_rawExec = s.rawExec;
    uint8_t* const addThunk = JumpThunk(reinterpret_cast<void*>(&AddRawHook));
    uint8_t* const removeThunk = JumpThunk(reinterpret_cast<void*>(&RemoveHook));
    if (!addThunk || !removeThunk) {
        if (addThunk) FreeOwnCode(addThunk);
        if (removeThunk) FreeOwnCode(removeThunk);
        Log("[thumbleft] no memory near the game's code: SaveThumbLeftoverFix not installed");
        return false;
    }
    rollback::PatchSite patchSites[2]{};
    if (!MakeCallSite(s.removeCall, removeThunk, &patchSites[0]) || !MakeCallSite(s.addRawCall, addThunk, &patchSites[1])) {
        FreeOwnCode(addThunk);
        FreeOwnCode(removeThunk);
        Log("[thumbleft] a call could not be redirected: SaveThumbLeftoverFix not installed");
        return false;
    }
    g_removeThunk = removeThunk;
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        patchSites, removeThunk, {}, /*liveExposed=*/false, "thumbleft", {}, addThunk);
    if (!outcome.applied) {
        if (outcome.canClearOriginals) g_removeThunk = nullptr;
        Log("[thumbleft] %s: SaveThumbLeftoverFix not installed",
            outcome.failedSite == 0 ? "the callback's Remove call could not be redirected"
                                    : "the service binding's AddRaw call could not be redirected");
        return false;
    }
    g_installed = true;
    Log("[thumbleft] save function's service binding exe+0x%X (AddRaw call exe+0x%X), callback exe+0x%X (Remove call exe+0x%X), "
        "engine delegate exe+0x%X: installed", static_cast<unsigned>(s.serviceBind - game.base),
        static_cast<unsigned>(s.addRawCall - game.base), static_cast<unsigned>(s.callback - game.base),
        static_cast<unsigned>(s.removeCall - game.base), static_cast<unsigned>(s.engineDelegate - game.base));
    return true;
}

void SetSaveThumbLeftoverFix(bool on)
{
    if (!g_installed) return;
    if (g_on.exchange(on) != on)
        Log("[thumbleft] SaveThumbLeftoverFix %s", on ? "on: a save's thumbnail binding on the menus' screenshot service is removed once its callback ran"
                                                       : "off: those bindings stay for the session, as in the game");
}

void LogSaveThumbLeftoverStats()
{
    if (!g_installed) return;
    const uint64_t b = s_bound.exchange(0), r = s_removed.exchange(0), x = s_notFound.exchange(0);
    if (b || r || x)
        Log("[thumbleft] service bindings: %llu made, %llu removed after their callback, %llu not found where expected",
            static_cast<unsigned long long>(b), static_cast<unsigned long long>(r), static_cast<unsigned long long>(x));
}

#ifdef OPF_SELFTEST
void SaveThumbLeftoverTestSetup(void* addRaw, void* remove, const uint8_t* rawExec, bool on)
{
    std::lock_guard<std::mutex> lk(g_lock);
    g_addRaw = reinterpret_cast<AddRawFn>(addRaw);
    g_remove = reinterpret_cast<RemoveFn>(remove);
    g_rawExec = rawExec;
    g_on.store(on);
    g_bindDelegate = nullptr;
    g_bindHandle = 0;
    g_bindThread = 0;
}
uint64_t* SaveThumbLeftoverTestAddRaw(void* delegate, uint64_t* out, void* object, void* fn) { return AddRawHook(delegate, out, object, fn); }
bool SaveThumbLeftoverTestRemove(void* delegate, uint64_t handle) { return RemoveHook(delegate, handle); }
uint64_t SaveThumbLeftoverTestNoted()
{
    std::lock_guard<std::mutex> lk(g_lock);
    return g_bindHandle;
}
#endif

}  // namespace opf
