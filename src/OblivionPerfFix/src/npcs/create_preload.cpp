// CreatePreload / CreatePreloadNear / CreatePreloadEarly ([Fixes] CreatePreload=1, CreatePreloadNear=12):
// Preloads a deferred create-actor command's form asset and actor class packages via LoadPackageAsync so the game
// thread does not block in FlushAsyncLoading when the actor spawns.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cmath>
#include <cstring>

namespace opf {
namespace {

constexpr char kLookupPrologue[] = "40 57 48 83 EC 50";
constexpr char kLookupMap1[] =
    "8B 81 20 01 00 00 4C 8B C9 8B FA 44 8B DA 3B 81 4C 01 00 00 74 ?? 48 8D 91 50 01 00 00 44 8B D7 48 8B 42 08 8B 89 60 01 00 00 "
    "48 85 C0 48 0F 45 D0 FF C9 48 23 CF 44 8B 04 8A 41 83 F8 FF 74 ?? 49 8B 91 18 01 00 00";
constexpr size_t kLookupMap1At = 6, kLookupMap2At = 0x75, kLookupSetPathCall = 0x14B;
constexpr char kLookupMap2[] =
    "41 8B 41 30 41 3B 41 5C 74 ?? 49 8B 41 68 49 8D 51 60 41 8B 49 70 48 85 C0 48 0F 45 D0 FF C9 49 23 CA 8B 04 8A 83 F8 FF 74 ?? "
    "49 8B 51 28";
constexpr char kSetPath[] = "48 89 5C 24 20 55 56 57 41 56 41 57 48 8B EC 48 83 EC 40 48 63 42 08";
constexpr char kResolve[] = "48 83 39 00 74 0D 80 3D ?? ?? ?? ?? 00 0F 84 ?? ?? ?? ?? 33 C0 C3";
constexpr char kToString[] = "40 55 53 56 57 48 8D AC 24 88 F8 FF FF 48 81 EC 78 08 00 00";
constexpr char kFree[] =
    "48 85 C9 74 2E 53 48 83 EC 20 48 8B D9 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 0C E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? 48 8B 01 48 8B "
    "D3 FF 50 48 48 83 C4 20 5B C3";
constexpr char kLoadAsync[] =
    "48 89 5C 24 10 48 89 74 24 18 55 57 41 56 48 8B EC 48 81 EC 80 00 00 00 48 8B 01 45 33 F6 48 89 45 D0 48 8B DA 8B 41 08 48 8D "
    "55 C0 85 C0 0F 29 74 24 70 41 8B F9";
constexpr char kCmdForms[] = "0F B6 47 20 F3 0F 10 47 30 F3 0F 10 4F 38 44 8B 4F 68 44 8B 47 70 8B 57 78 48 8B 4F 10";
constexpr size_t kCmdFormsSpan = 0x80;
constexpr uint32_t kCmdForm = 0x70;
constexpr char kRule58[] = "49 8D 4F 58 48 8D 55 ?? E8 ?? ?? ?? ?? 48 8D 15 ?? ?? ?? ?? 48 8D 4C 24 ?? E8";
constexpr char kRule80[] = "40 84 FF 0F 84 ?? ?? ?? ?? 41 0F 10 87 80 00 00 00 49 8D 97 90 00 00 00";
constexpr char kRule2C8[] = "49 8B 07 48 8D 54 24 ?? 49 8B CF FF 90 C8 02 00 00";
constexpr size_t kRuleSpan = 0x400;
constexpr uint32_t kPathSet = 0x58, kClassPath = 0x80, kClassGetter = 0x2C8;
constexpr char kGetterPrologue[] = "40 53 48 83 EC 20";
constexpr char kLoadingTest[] = "48 85 C0 74 ?? 8B 40 08 A9 00 34 00 08 0F 84";
constexpr size_t kObjFlags = 0x08;
constexpr uint32_t kLoadingFlags = 0x08003400;
constexpr int32_t kAheadPriority = -1;

using F8 = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
using SetPathFn = void (*)(void* sp, const void* view);
using ResolveFn = void* (*)(const void* sp);
using ToStringFn = void* (*)(const void* sp, void* outStr);
using FreeFn = void (*)(void*);
using LoadAsyncFn = int32_t (*)(const void* name, void* delegate, int32_t priority, uint32_t flags, int32_t pie);

struct FStr { wchar_t* data; int32_t num, max; };
struct FView { const wchar_t* data; int32_t len; };
struct SoftPath { uint64_t pkg, asset; FStr sub; };
struct Req { uint64_t pkg, tick; };
struct Head { const void* cmd; int waited; uint64_t frame; };
struct Getter { uintptr_t fn; int off; };

constexpr int kMaxReq = 512, kMaxHeads = 8, kPathChars = 512;
constexpr uint64_t kHeadStale = 60, kGiveUpMs = 3000, kRetryMs = 20000;

struct State {
    uint8_t* base = nullptr;
    void* origLookup = nullptr;
    SetPathFn setPath = nullptr;
    ResolveFn resolve = nullptr;
    ToStringFn toString = nullptr;
    FreeFn free = nullptr;
    LoadAsyncFn loadAsync = nullptr;
    std::atomic<int> mode{0}, nearFrames{0};
    std::atomic<bool> early{false};
    std::atomic<const uint8_t*> holder{nullptr};
    std::atomic<bool> holderChanged{false};
    Req req[kMaxReq];
    int nReq = 0;
    Head heads[kMaxHeads] = {};
    double nearAngle = -1;
    std::atomic<uint64_t> waits{0}, waitFrames{0}, timeouts{0}, requests{0}, formWaits{0}, classWaits{0};
    std::atomic<uint64_t> nearAsks{0}, nearNoCamera{0}, nearWaits{0}, nearWaitFrames{0}, nearBound{0}, nearToView{0};
    std::atomic<uint64_t> headsFull{0}, earlyAsks{0}, earlyRequests{0};
#ifdef OPF_SELFTEST
    int testWaits = 0, testDeferAsks = 0;
#endif
} g;

Getter g_getters[64];
int g_nGetters = 0;

const void* CachedAsset(const uint8_t* h, uint32_t form)
{
    if (!h) return nullptr;
    __try {
        if (*reinterpret_cast<const int32_t*>(h + 0x120) == *reinterpret_cast<const int32_t*>(h + 0x14C)) return nullptr;
        const uint8_t* buckets = *reinterpret_cast<const uint8_t* const*>(h + 0x158);
        if (!buckets) buckets = h + 0x150;
        const int32_t size = *reinterpret_cast<const int32_t*>(h + 0x160);
        if (size <= 0) return nullptr;
        int32_t i = *reinterpret_cast<const int32_t*>(buckets + static_cast<size_t>((static_cast<uint32_t>(size) - 1u) & form) * 4);
        const uint8_t* e = *reinterpret_cast<const uint8_t* const*>(h + 0x118);
        for (int guard = 0; i != -1 && guard < 4096; ++guard) {
            const uint8_t* x = e + static_cast<size_t>(i) * 0x18;
            if (*reinterpret_cast<const uint32_t*>(x) == form) return *reinterpret_cast<const void* const*>(x + 8);
            i = *reinterpret_cast<const int32_t*>(x + 0x10);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return nullptr;
}

int AssetPath(const uint8_t* h, uint32_t form, wchar_t* buf, int cap)
{
    if (!h) return 0;
    __try {
        if (*reinterpret_cast<const int32_t*>(h + 0x30) == *reinterpret_cast<const int32_t*>(h + 0x5C)) return 0;
        const uint8_t* buckets = *reinterpret_cast<const uint8_t* const*>(h + 0x68);
        if (!buckets) buckets = h + 0x60;
        const int32_t size = *reinterpret_cast<const int32_t*>(h + 0x70);
        if (size <= 0) return 0;
        int32_t i = *reinterpret_cast<const int32_t*>(buckets + static_cast<size_t>((static_cast<uint32_t>(size) - 1u) & form) * 4);
        const uint8_t* e = *reinterpret_cast<const uint8_t* const*>(h + 0x28);
        for (int guard = 0; i != -1 && guard < 4096; ++guard) {
            const uint8_t* x = e + static_cast<size_t>(i) * 0x20;
            if (*reinterpret_cast<const uint32_t*>(x) == form) {
                const wchar_t* s = *reinterpret_cast<const wchar_t* const*>(x + 8);
                const int32_t num = *reinterpret_cast<const int32_t*>(x + 0x10);
                if (!s || num < 2 || num > cap) return 0;
                memcpy(buf, s, static_cast<size_t>(num - 1) * sizeof(wchar_t));
                buf[num - 1] = 0;
                return num - 1;
            }
            i = *reinterpret_cast<const int32_t*>(x + 0x18);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return 0;
}

int WaitFor(uint64_t pkg)
{
    const uint64_t now = GetTickCount64();
    Req* r = nullptr;
    for (int i = 0; i < g.nReq && !r; ++i)
        if (g.req[i].pkg == pkg) r = &g.req[i];
    if (r && now - r->tick < kGiveUpMs) return 1;
    if (r && now - r->tick < kRetryMs) return 0;
    if (r) r->tick = now;
    else if (g.nReq < kMaxReq) g.req[g.nReq++] = {pkg, now};
    else { memmove(g.req, g.req + 1, sizeof(Req) * (kMaxReq - 1)); g.req[kMaxReq - 1] = {pkg, now}; }
    return 2;
}

void RequestPath(const wchar_t* s, int32_t len, int32_t priority = 0x7FFFFFFF)
{
    wchar_t buf[kPathChars];
    int32_t n = 0;
    while (n < len && n < kPathChars - 2 && s[n] && s[n] != L'.' && s[n] != L':') { buf[n] = s[n]; ++n; }
    if (n < 2) return;
    buf[n] = 0;
    FStr name{buf, n + 1, n + 1};
    uint64_t delegate[2] = {0, 0};
    g.loadAsync(&name, delegate, priority, 0, -1);
    g.requests.fetch_add(1, std::memory_order_relaxed);
}

int SoftPathString(const void* sp, wchar_t* buf, int cap)
{
    FStr out{};
    int n = 0;
    __try {
        g.toString(sp, &out);
        if (out.data && out.num > 1 && out.num <= cap) {
            n = out.num - 1;
            memcpy(buf, out.data, static_cast<size_t>(n) * sizeof(wchar_t));
            buf[n] = 0;
        }
        if (out.data) g.free(out.data);
    } __except (EXCEPTION_EXECUTE_HANDLER) { n = 0; }
    return n;
}

const void* ResolveString(const wchar_t* s, int32_t len, uint64_t* pkg)
{
    SoftPath sp{};
    FView v{s, len};
    const void* r = nullptr;
    __try {
        g.setPath(&sp, &v);
        *pkg = sp.pkg;
        r = g.resolve(&sp);
        if (sp.sub.data) g.free(sp.sub.data);
    } __except (EXCEPTION_EXECUTE_HANDLER) { *pkg = 0; r = nullptr; }
    return r;
}

bool NotResident(const uint8_t* sp, uint64_t* pkg)
{
    __try {
        *pkg = *reinterpret_cast<const uint64_t*>(sp);
        return *pkg && g.resolve(sp) == nullptr;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

int GetterOffset(const uint8_t* fn)
{
    static const Pattern kPrologue = ParsePattern(kGetterPrologue);
    if (!MatchesAt(fn, kPrologue)) return -1;
    for (int i = 6; i < 40; ++i) {
        if (fn[i] == 0x0F && fn[i + 1] == 0x10 && fn[i + 2] == 0x81) {
            const int32_t d = util::ReadUnaligned<int32_t>(fn + i + 3);
            return d > 0 && d < 0x2000 ? d : -1;
        }
        if (fn[i] == 0x0F && fn[i + 1] == 0x10 && fn[i + 2] == 0x41) return fn[i + 3];
    }
    return -1;
}

int ClassPathOffset(const void* asset)
{
    __try {
        const auto* a = static_cast<const uint8_t*>(asset);
        if (*reinterpret_cast<const uint64_t*>(a + kPathSet) || *reinterpret_cast<const uint64_t*>(a + kPathSet + 8)) return kClassPath;
        const uintptr_t fn = reinterpret_cast<const uintptr_t*>(*reinterpret_cast<const uintptr_t*>(a))[kClassGetter / 8];
        for (int i = 0; i < g_nGetters; ++i)
            if (g_getters[i].fn == fn) return g_getters[i].off;
        const GameModule& game = Game();
        const int off = game.text.Contains(reinterpret_cast<const void*>(fn)) ? GetterOffset(reinterpret_cast<const uint8_t*>(fn)) : -1;
        if (g_nGetters < 64) g_getters[g_nGetters++] = {fn, off};
        return off;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return -1; }
}

int Predict(const uint8_t* holder, uint32_t form)
{
    const void* asset = CachedAsset(holder, form);
    if (!asset) {
        wchar_t path[kPathChars];
        const int len = AssetPath(holder, form, path, kPathChars);
        if (!len) return 0;
        uint64_t pkg = 0;
        asset = ResolveString(path, len, &pkg);
        if (!asset) {
            if (!pkg) return 0;
            const int w = WaitFor(pkg);
            if (w == 0) return 0;
            if (w == 2) { RequestPath(path, len); g.formWaits.fetch_add(1, std::memory_order_relaxed); }
            return 1;
        }
    }
    const int off = ClassPathOffset(asset);
    if (off < 0) return 0;
    const auto* sp = static_cast<const uint8_t*>(asset) + off;
    uint64_t pkg = 0;
    if (!NotResident(sp, &pkg)) return 0;
    const int w = WaitFor(pkg);
    if (w == 0) return 0;
    if (w == 2) {
        wchar_t path[kPathChars];
        const int len = SoftPathString(sp, path, kPathChars);
        if (len) RequestPath(path, len);
        g.classWaits.fetch_add(1, std::memory_order_relaxed);
    }
    return 1;
}

void* ClassOf(const uint8_t* holder, uint32_t form)
{
    const void* asset = CachedAsset(holder, form);
    if (!asset) {
        wchar_t path[kPathChars];
        const int len = AssetPath(holder, form, path, kPathChars);
        if (!len) return nullptr;
        uint64_t pkg = 0;
        asset = ResolveString(path, len, &pkg);
        if (!asset) return nullptr;
    }
    const int off = ClassPathOffset(asset);
    if (off < 0) return nullptr;
    const auto* sp = static_cast<const uint8_t*>(asset) + off;
    __try {
        return *reinterpret_cast<const uint64_t*>(sp) ? g.resolve(sp) : nullptr;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return nullptr; }
}

uint64_t LookupHook(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7, uint64_t a8)
{
    const auto* h = reinterpret_cast<const uint8_t*>(a1);
    const uint8_t* expect = nullptr;
    if (!g.holder.compare_exchange_strong(expect, h) && expect != h && !g.holderChanged.exchange(true))
        Log("[createpreload] the form-asset lookup has a second map holder: CreatePreload off for this session");
    return reinterpret_cast<F8>(g.origLookup)(a1, a2, a3, a4, a5, a6, a7, a8);
}

int TakeHead(const void* cmd, uint64_t frame)
{
    for (Head& h : g.heads)
        if (h.cmd == cmd) {
            const int waited = frame - h.frame > kHeadStale ? 0 : h.waited;
            h.cmd = nullptr;
            return waited;
        }
    return 0;
}

bool PutHead(const void* cmd, int waited, uint64_t frame)
{
    for (Head& h : g.heads)
        if (!h.cmd || frame - h.frame > kHeadStale) { h = {cmd, waited, frame}; return true; }
    return false;
}

struct Found {
    uint8_t *lookup = nullptr, *setPath = nullptr, *resolve = nullptr, *toString = nullptr, *free = nullptr, *loadAsync = nullptr;
};

bool Discover(const GameModule& game, const uint8_t* createExec, Found* f, const char** missing)
{
    const auto fail = [&](const char* what) { *missing = what; return false; };
    uint8_t* const m1 = pat::FindUnique(game.text, kLookupMap1);
    if (!m1) return fail("the form-asset lookup");
    f->lookup = m1 - kLookupMap1At;
    if (!MatchesAt(f->lookup, ParsePattern(kLookupPrologue)) || !MatchesAt(f->lookup + kLookupMap2At, ParsePattern(kLookupMap2)) ||
        !(f->setPath = pat::FollowCall(f->lookup + kLookupSetPathCall)))
        return fail("the form-asset lookup's maps");
    if (!game.text.Contains(f->setPath) || !MatchesAt(f->setPath, ParsePattern(kSetPath))) return fail("FSoftObjectPath::SetPath");
    if (!(f->resolve = pat::FindUnique(game.text, kResolve))) return fail("FSoftObjectPath::ResolveObject");
    if (!(f->toString = pat::FindUnique(game.text, kToString))) return fail("FSoftObjectPath::ToString");
    if (!(f->free = pat::FindUnique(game.text, kFree))) return fail("FMemory::Free");
    if (!(f->loadAsync = pat::FindUnique(game.text, kLoadAsync))) return fail("LoadPackageAsync");
    const uint8_t* const forms = pat::FindUnique(game.text, kCmdForms);
    if (!forms || (createExec && (forms < createExec || forms >= createExec + kCmdFormsSpan)))
        return fail("the create command's form id");
    const uint8_t *r58 = pat::FindUnique(game.text, kRule58), *r80 = pat::FindUnique(game.text, kRule80),
                  *r2c8 = pat::FindUnique(game.text, kRule2C8);
    if (!r58 || !r80 || !r2c8 || r80 < r58 || r2c8 < r80 || r2c8 - r58 > static_cast<ptrdiff_t>(kRuleSpan))
        return fail("Altar's create's class path rule");
    return true;
}

bool StillLoading(const void* obj)
{
    uint32_t flags = 0;
    return !util::SafeReadAt(obj, static_cast<ptrdiff_t>(kObjFlags), flags) || (flags & kLoadingFlags) != 0;
}

}  // namespace

bool FindSoftLoadApi(const GameModule& game, SoftLoadApi* out)
{
    *out = {};
    out->resolve = pat::FindUnique(game.text, kResolve);
    out->toString = pat::FindUnique(game.text, kToString);
    out->free = pat::FindUnique(game.text, kFree);
    out->loadAsync = pat::FindUnique(game.text, kLoadAsync);
    return out->resolve && out->toString && out->free && out->loadAsync;
}

bool InstallCreatePreload(bool beforeGameCode)
{
    if (g.base) return true;
    if (!beforeGameCode) { Log("[createpreload] CreatePreload: start-up only (loaded late here), not installed"); return false; }
    NpcPacingInfoOut pi{};
    if (!NpcPacingInfo(&pi) || !pi.createExec) {
        Log("[createpreload] CreatePreload: needs NpcCreationPacing, not installed");
        return false;
    }
    const GameModule& game = Game();
    Found f;
    const char* missing = nullptr;
    if (!Discover(game, pi.createExec, &f, &missing)) {
        Log("[createpreload] CreatePreload: %s not recognised, not installed", missing);
        return false;
    }
    g.setPath = reinterpret_cast<SetPathFn>(f.setPath);
    g.resolve = reinterpret_cast<ResolveFn>(f.resolve);
    g.toString = reinterpret_cast<ToStringFn>(f.toString);
    g.free = reinterpret_cast<FreeFn>(f.free);
    g.loadAsync = reinterpret_cast<LoadAsyncFn>(f.loadAsync);

    constexpr size_t kN = 6;
    uint8_t* const region = AllocNearGame(96);
    if (!region) { Log("[createpreload] CreatePreload: no memory near the game, not installed"); return false; }
    x64::Emitter em(region, 96);
    uint8_t* tramp = nullptr;
    uint8_t* const relay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&LookupHook), f.lookup, kN, &tramp);
    rollback::PatchSite site{};
    if (!relay || !npc::MakeRel5Patch(f.lookup, 0xE9, relay, &site, kN)) {
        FreeOwnCode(region);
        Log("[createpreload] CreatePreload: trampoline out of jump range, not installed");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(region, 96, "createpreload")) {
        Log("[createpreload] CreatePreload: could not make trampoline executable, not installed");
        return false;
    }
    g.origLookup = tramp;
    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), region, {}, /*liveExposed=*/false, "createpreload");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) g.origLookup = nullptr;
        Log("[createpreload] CreatePreload: could not patch the form-asset lookup, not installed");
        return false;
    }
    g.base = game.base;
    Log("[createpreload] CreatePreload installed (form-asset lookup exe+0x%llX, LoadPackageAsync exe+0x%llX)",
        static_cast<unsigned long long>(npc::RvaOf(game, f.lookup)), static_cast<unsigned long long>(npc::RvaOf(game, f.loadAsync)));
    return true;
}

void SetCreatePreload(int mode) { g.mode.store(mode ? 1 : 0, std::memory_order_relaxed); }
bool CreatePreloadInstalled() { return g.base != nullptr; }

void* CreatePreloadClassFor(uint32_t form, bool request)
{
    if (!g.base) return nullptr;
    const uint8_t* holder = g.holder.load(std::memory_order_relaxed);
    if (g.mode.load(std::memory_order_relaxed) == 0 || !holder || g.holderChanged.load(std::memory_order_relaxed)) return nullptr;
    if (request) Predict(holder, form);
    return ClassOf(holder, form);
}

bool CreatePreloadAheadDiscover(const GameModule& game, const char** missing)
{
    *missing = nullptr;
    const auto hits = FindAll(game.text, ParsePattern(kLoadingTest));
    if (hits.empty() || hits.size() > 4) {
        *missing = "StaticLoadObject's still-loading flag test";
        return false;
    }
    return true;
}

int CreatePreloadAheadStep(uint32_t form, uint32_t ask, uint32_t* requested)
{
    *requested = 0;
    if (!g.base || g.mode.load(std::memory_order_relaxed) == 0) return -1;
    const uint8_t* holder = g.holder.load(std::memory_order_relaxed);
    if (!holder || g.holderChanged.load(std::memory_order_relaxed)) return -1;
    const void* asset = CachedAsset(holder, form);
    if (!asset) {
        wchar_t path[kPathChars];
        const int len = AssetPath(holder, form, path, kPathChars);
        if (!len) return 0;
        uint64_t pkg = 0;
        asset = ResolveString(path, len, &pkg);
        if (!asset) {
            if (!pkg) return 0;
            if (ask & 1) { RequestPath(path, len, kAheadPriority); *requested |= 1; }
            return 1;
        }
        if (StillLoading(asset)) return 1;
    }
    const int off = ClassPathOffset(asset);
    if (off < 0) return 0;
    const auto* sp = static_cast<const uint8_t*>(asset) + off;
    uint64_t pkg = 0;
    if (NotResident(sp, &pkg)) {
        if (ask & 2) {
            wchar_t path[kPathChars];
            const int len = SoftPathString(sp, path, kPathChars);
            if (len) { RequestPath(path, len, kAheadPriority); *requested |= 2; }
        }
        return 2;
    }
    if (!pkg) return 0;
    const void* cls = nullptr;
    __try { cls = g.resolve(sp); } __except (EXCEPTION_EXECUTE_HANDLER) { return 0; }
    return cls && StillLoading(cls) ? 2 : 3;
}

void SetCreatePreloadEarly(bool on)
{
    if (g.early.exchange(on) != on && g.base)
        Log("[createpreload] a far create held back by the pacing budget requests its loads %s (CreatePreloadEarly %d)",
            on ? "at once" : "only when it may run (as before)", on);
}

void CreatePreloadOnDefer(const void* cmd)
{
    if (!g.early.load(std::memory_order_relaxed)) return;
    if (!g.base) {
#ifdef OPF_SELFTEST
        ++g.testDeferAsks;
#endif
        return;
    }
    const uint8_t* holder = g.holder.load(std::memory_order_relaxed);
    if (g.mode.load(std::memory_order_relaxed) == 0 || !holder || g.holderChanged.load(std::memory_order_relaxed)) return;
    uint32_t form = 0;
    if (!util::SafeReadAt(cmd, static_cast<ptrdiff_t>(kCmdForm), form)) return;
    g.earlyAsks.fetch_add(1, std::memory_order_relaxed);
    const uint64_t r0 = g.requests.load(std::memory_order_relaxed);
    Predict(holder, form);
    g.earlyRequests.fetch_add(g.requests.load(std::memory_order_relaxed) - r0, std::memory_order_relaxed);
}

void SetCreatePreloadNear(int frames) { g.nearFrames.store(frames < 0 ? 0 : (frames > 30 ? 30 : frames), std::memory_order_relaxed); }

bool CreatePreloadNearMayWait(double x, double y, double z)
{
    constexpr double kNearAngleDeg = 75.0;
    g.nearAngle = -1;
    if (!g.base || g.mode.load(std::memory_order_relaxed) != 1 || g.nearFrames.load(std::memory_order_relaxed) <= 0) return false;
    g.nearAsks.fetch_add(1, std::memory_order_relaxed);
    float pos[3], fwd[3];
    if (!FrameGenLastCamera(pos, fwd, 250)) { g.nearNoCamera.fetch_add(1, std::memory_order_relaxed); return false; }
    const double d[3] = {x - pos[0], y - pos[1], z - pos[2]};
    const double len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (len < 1.0) return false;
    double c = (d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2]) / len;
    c = c > 1 ? 1 : (c < -1 ? -1 : c);
    g.nearAngle = std::acos(c) * 57.29577951308232;
    return g.nearAngle > kNearAngleDeg;
}

bool CreatePreloadBefore(const void* cmd, bool mayWait, uint64_t lag, uint64_t maxLag, bool nearCreate)
{
    if (!g.base) {
#ifdef OPF_SELFTEST
        if (mayWait && g.testWaits > 0) { --g.testWaits; return true; }
#endif
        return false;
    }
    const uint64_t frame = NpcPacingFrame();
    const int waited = TakeHead(cmd, frame);
    const uint8_t* holder = g.holder.load(std::memory_order_relaxed);
    if (g.mode.load(std::memory_order_relaxed) == 0 || !holder || g.holderChanged.load(std::memory_order_relaxed)) return false;
    if (waited > 0 && !mayWait) g.nearToView.fetch_add(1, std::memory_order_relaxed);
    if (!mayWait) return false;
    uint32_t form = 0;
    if (!util::SafeReadAt(cmd, static_cast<ptrdiff_t>(kCmdForm), form)) return false;
    if (Predict(holder, form) == 0) return false;
    if (nearCreate && waited >= g.nearFrames.load(std::memory_order_relaxed)) {
        g.nearBound.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (lag >= maxLag) { g.timeouts.fetch_add(1, std::memory_order_relaxed); return false; }
    if (!PutHead(cmd, waited + 1, frame)) { g.headsFull.fetch_add(1, std::memory_order_relaxed); return false; }
    g.waitFrames.fetch_add(1, std::memory_order_relaxed);
    if (waited == 0) g.waits.fetch_add(1, std::memory_order_relaxed);
    if (nearCreate) {
        g.nearWaitFrames.fetch_add(1, std::memory_order_relaxed);
        if (waited == 0) g.nearWaits.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

void LogCreatePreloadStats()
{
    if (!g.base) return;
    static uint64_t last[3] = {};
    const uint64_t w = g.waitFrames.load(), r = g.requests.load(), ea = g.earlyAsks.load();
    if (w == last[0] && r == last[1] && ea == last[2]) return;
    last[0] = w; last[1] = r; last[2] = ea;
    Log("[createpreload] waits %llu (form asset %llu, class %llu requests; %llu frames; %llu ran at the lag bound), async "
        "requests %llu; CreatePreloadNear %d: near asked %llu (no camera %llu), waited %llu (%llu frames), at its bound %llu, "
        "ran on coming into view %llu; ran with every entry in use %llu; CreatePreloadEarly: asked at %llu budget deferrals, "
        "%llu requests there",
        static_cast<unsigned long long>(g.waits.load()), static_cast<unsigned long long>(g.formWaits.load()),
        static_cast<unsigned long long>(g.classWaits.load()), static_cast<unsigned long long>(w),
        static_cast<unsigned long long>(g.timeouts.load()), static_cast<unsigned long long>(r), g.nearFrames.load(),
        static_cast<unsigned long long>(g.nearAsks.load()), static_cast<unsigned long long>(g.nearNoCamera.load()),
        static_cast<unsigned long long>(g.nearWaits.load()), static_cast<unsigned long long>(g.nearWaitFrames.load()),
        static_cast<unsigned long long>(g.nearBound.load()), static_cast<unsigned long long>(g.nearToView.load()),
        static_cast<unsigned long long>(g.headsFull.load()), static_cast<unsigned long long>(ea),
        static_cast<unsigned long long>(g.earlyRequests.load()));
}

#ifdef OPF_SELFTEST
bool CreatePreloadDiscover(const GameModule& game, const uint8_t* createExec, const char** missing)
{
    Found f;
    *missing = nullptr;
    return Discover(game, createExec, &f, missing);
}

const void* CreatePreloadTestCached(const void* holder, uint32_t form) { return CachedAsset(static_cast<const uint8_t*>(holder), form); }
int CreatePreloadTestPath(const void* holder, uint32_t form, wchar_t* buf, int cap)
{
    return AssetPath(static_cast<const uint8_t*>(holder), form, buf, cap);
}
int CreatePreloadTestGetter(const uint8_t* fn) { return GetterOffset(fn); }
int CreatePreloadTestFake(int waits)
{
    if (waits >= 0) g.testWaits = waits;
    const int asks = g.testDeferAsks;
    g.testDeferAsks = 0;
    return asks;
}
int CreatePreloadTestHeads(const void* cmd, uint64_t frame, bool deferAgain)
{
    if (!cmd) { memset(g.heads, 0, sizeof g.heads); return 0; }
    const int waited = TakeHead(cmd, frame);
    if (deferAgain && !PutHead(cmd, waited + 1, frame)) return -1;
    return waited;
}
#endif

}  // namespace opf
