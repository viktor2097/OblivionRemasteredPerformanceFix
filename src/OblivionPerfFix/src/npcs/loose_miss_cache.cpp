// LooseMissCache ([Fixes] LooseMissCache, default 1; 0 = off). Installed at start-up when != 0, then live 0/1.
//
// Redirects both `_access` calls in the old engine's FileFinder::Find: missing loose voice paths
// (`Sound\Voice\...` or `...\Data\Sound\Voice\...`) whose first real `_access` fails with ENOENT are cached
// (up to 65536 exact paths, mode 0 only) to avoid repeated failing filesystem queries on OblivionThread during combat barks.
#include "common.h"
#include "npc_common.h"
#include "rollback_safe.h"

#include <errno.h>  // ENOENT

#include <atomic>
#include <cstring>
#include <string>
#include <unordered_set>

namespace opf {
namespace {

constexpr char kFind[] =
    "40 53 57 41 56 48 81 EC 50 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 30 01 00 00 41 8B F8 48 8B DA 4C 8B F1 "
    "41 F6 C0 01 75 19 41 8B D1 48 8B CB E8 ?? ?? ?? ?? 84 C0 74 0A B8 02 00 00 00 E9 ?? ?? ?? ?? 48 89 AC 24 48 01 00 00 "
    "48 89 B4 24 40 01 00 00 40 F6 C7 02 75 14 33 D2 48 8B CB FF 15 ?? ?? ?? ?? 83 F8 FF";
constexpr size_t kSite1 = 0x61;
constexpr char kSecond[] = "33 D2 48 8D 4C 24 20 FF 15 ?? ?? ?? ?? 83 F8 FF";
constexpr size_t kSecondAt = 0x110, kSite2 = 0x117;

using AccessFn = int(__cdecl*)(const char*, int);
using ErrnoFn = int*(__cdecl*)();
void** g_slot = nullptr;
uint8_t* g_find = nullptr;
ErrnoFn g_gameErrno = nullptr;  // ucrtbase's _errno (this DLL links its own static CRT)
std::atomic<int> g_mode{0};
bool g_installed = false;
SRWLOCK g_lock = SRWLOCK_INIT;
std::unordered_set<std::string>* g_miss = nullptr;
constexpr size_t kMaxEntries = 65536;
std::atomic<uint64_t> g_cached{0}, g_stored{0};

bool VoicePath(const char* p)
{
    auto sep = [](char c) { return c == 0x5C || c == '/'; };
    auto word = [&](const char* q, const char* w) -> const char* {
        for (; *w; ++q, ++w)
            if ((*q | 0x20) != *w) return nullptr;
        return sep(*q) ? q + 1 : nullptr;
    };
    if (p[0] == '.' && sep(p[1])) p += 2;
    auto soundVoice = [&](const char* at) { const char* q = word(at, "sound"); return q && word(q, "voice") != nullptr; };
    if (soundVoice(p)) return true;
    for (const char* q = p; *q; ++q)
        if (q == p || sep(q[-1]))
            if (const char* r = word(q, "data"); r && soundVoice(r)) return true;
    return false;
}

bool Cached(const char* path)
{
    AcquireSRWLockShared(&g_lock);
    const bool hit = g_miss->count(path) != 0;
    ReleaseSRWLockShared(&g_lock);
    return hit;
}

int __cdecl AccessHook(const char* path, int mode)
{
    const auto real = reinterpret_cast<AccessFn>(*g_slot);
    if (g_mode.load(std::memory_order_relaxed) != 1 || !path || mode != 0 || !VoicePath(path)) return real(path, mode);
    if (Cached(path)) {
        g_cached.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    const int r = real(path, mode);
    if (r != -1) return r;
    if (!g_gameErrno)
        if (const HMODULE ucrt = GetModuleHandleW(L"ucrtbase.dll"))
            g_gameErrno = reinterpret_cast<ErrnoFn>(GetProcAddress(ucrt, "_errno"));
    if (!g_gameErrno || *g_gameErrno() != ENOENT) return r;
    AcquireSRWLockExclusive(&g_lock);
    if (g_miss->size() < kMaxEntries && g_miss->insert(path).second) g_stored.fetch_add(1, std::memory_order_relaxed);
    ReleaseSRWLockExclusive(&g_lock);
    return r;
}

bool Discover(const GameModule& game, LooseMissDiscovery* d, const char** why)
{
    const auto f = FindAll(game.text, ParsePattern(kFind));
    d->finds = static_cast<int>(f.size());
    if (f.size() != 1) { *why = "code not recognised (pattern count)"; return false; }
    if (!MatchesAt(f[0] + kSecondAt, ParsePattern(kSecond))) { *why = "the second check is not where expected"; return false; }
    void** const slot = FindImportSlot(game.base, "api-ms-win-crt-filesystem-l1-1-0.dll", "_access");
    if (!slot || RipTarget(f[0] + kSite1, 2, 6) != reinterpret_cast<uint8_t*>(slot) ||
        RipTarget(f[0] + kSite2, 2, 6) != reinterpret_cast<uint8_t*>(slot)) {
        *why = "the two calls do not go through the _access import";
        return false;
    }
    d->find = f[0];
    d->slot = slot;
    return true;
}

bool Install(const GameModule& game, const char** why, bool liveExposed = false)
{
    LooseMissDiscovery d{};
    if (!Discover(game, &d, why)) return false;
    uint8_t* const mem = AllocNearGame(64);
    if (!mem) { *why = "no memory near the game's code"; return false; }
    const size_t offsets[2] = {kSite1, kSite2};
    rollback::PatchSite patchSites[2]{};
    for (int i = 0; i < 2; ++i) {
        if (!npc::MakeRel5Patch(d.find + offsets[i], 0xE8, mem, &patchSites[i], 6)) {
            FreeOwnCode(mem);
            *why = "out of reach";
            return false;
        }
    }
    npc::WriteJumpStub(mem, reinterpret_cast<void*>(&AccessHook));
    if (!rollback::SealExecMemoryOrFree(mem, 64, "loosemiss")) {
        *why = "could not make the stub executable";
        return false;
    }
    g_slot = d.slot;
    g_find = d.find;
    if (!g_miss) g_miss = new std::unordered_set<std::string>();
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(patchSites, mem, {}, liveExposed, "loosemiss");
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_slot = nullptr;
            g_find = nullptr;
        }
        *why = "write failed";
        return false;
    }
    g_installed = true;
    return true;
}

}  // namespace

void SetLooseMissCache(int mode) { g_mode.store(mode ? 1 : 0, std::memory_order_relaxed); }

bool InstallLooseMissCache(bool beforeGameCode, int mode)
{
    if (g_installed) return true;
    if (!beforeGameCode) { Log("[loosemiss] LooseMissCache: start-up only (loaded late here), not installed"); return false; }
    const char* why = "";
    if (!Install(Game(), &why, /*liveExposed=*/!beforeGameCode)) {
        Log("[loosemiss] LooseMissCache: %s, not installed", why);
        return false;
    }
    SetLooseMissCache(mode);
    Log("[loosemiss] LooseMissCache installed (file finder exe+0x%X, both _access calls): LooseMissCache=%d",
        static_cast<unsigned>(npc::RvaOf(Game(), g_find)), g_mode.load());
    return true;
}

void LogLooseMissCacheStats()
{
    if (!g_installed) return;
    static uint64_t last = 0;
    const uint64_t c = g_cached.load();
    if (c == last) return;
    Log("[loosemiss] missing loose voice files answered from memory: %llu (total %llu, %llu paths remembered)",
        static_cast<unsigned long long>(c - last), static_cast<unsigned long long>(c),
        static_cast<unsigned long long>(g_stored.load()));
    last = c;
}

#ifdef OPF_SELFTEST
bool LooseMissDiscover(const GameModule& game, LooseMissDiscovery* out)
{
    const char* why = "";
    return Discover(game, out, &why);
}

bool LooseMissTestInstall()
{
    const char* why = "";
    return Install(Game(), &why);
}

bool LooseMissTestVoicePath(const char* path) { return VoicePath(path); }

void LooseMissTestStats(uint64_t* cached, uint64_t* stored)
{
    *cached = g_cached.load();
    *stored = g_stored.load();
}
#endif

}  // namespace opf
