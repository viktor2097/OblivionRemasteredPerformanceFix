// FormCastCache (S-058): caches per-vtable component-table dynamic_cast offsets for non-virtual-inheritance form classes.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

constexpr char kFill[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 48 89 7C 24 20 41 56 48 83 EC 30 48 8B F2 41 B8 D0 00 00 00 33 D2 48 8B D9 "
    "E8 ?? ?? ?? ?? 33 ED 4C 8D 35 ?? ?? ?? ?? 8B FD 0F 1F 84 00 00 00 00 00 83 FF 19 0F 87 ?? ?? ?? ?? 48 63 C7 41 8B 8C 86 "
    "?? ?? ?? ?? 49 03 CE FF E1 FF C7 48 89 33 48 83 C3 08 EB DC";
constexpr size_t kMemsetCall = 0x28, kLeaBase = 0x2F, kLoop = 0x40, kJumpDisp = 0x50, kCase0 = 0x59, kPrologue = 10, kCaseLen = 28;
constexpr int kEntries = 26;
constexpr char kCase[] = "4C 8D 0D ?? ?? ?? ?? 89 6C 24 20 4C 8D 05 ?? ?? ?? ?? 33 D2 48 8B CE E8 ?? ?? ?? ??";
constexpr char kCaseNext[] = "FF C7 48 89 03 48 83 C3 08";
constexpr char kCaseLast[] = "48 89 03 48 8B 5C 24 40";

using FillFn = uint64_t (*)(void** table, uint8_t* form);

struct Entry {
    std::atomic<uintptr_t> key{0};
    bool refused = false;
    uint32_t nullMask = 0;
    int32_t delta[kEntries] = {};
};
constexpr uintptr_t kBusy = 1;
constexpr size_t kSlots = 1024;
Entry g_cache[kSlots];

bool g_installed = false;
std::atomic<int> g_mode{0};
FillFn g_orig = nullptr;
const GameModule* g_game = nullptr;
std::atomic<uint64_t> s_hits{0}, s_firsts{0}, s_uncacheable{0}, s_full{0}, s_nulls{0};

size_t SlotOf(uintptr_t key) { return static_cast<size_t>((key >> 3) * 0x9E3779B97F4A7C15ull >> 54) & (kSlots - 1); }

const Entry* Find(uintptr_t key)
{
    size_t i = SlotOf(key);
    for (size_t n = 0; n < kSlots; ++n, i = (i + 1) & (kSlots - 1)) {
        const uintptr_t k = g_cache[i].key.load(std::memory_order_acquire);
        if (k == key) return &g_cache[i];
        if (k == 0) return nullptr;
    }
    return nullptr;
}

template <class T> const T* At(uintptr_t imageBase, uint32_t rva) { return reinterpret_cast<const T*>(imageBase + rva); }

bool Cacheable(const void* vptr)
{
    const GameModule& g = *g_game;
    if (!g.rdata.Contains(vptr)) return false;
    const uint8_t* const col = *(reinterpret_cast<const uint8_t* const*>(vptr) - 1);
    if (!g.rdata.Contains(col) || !g.rdata.Contains(col + 0x18)) return false;
    const uint32_t sig = util::ReadUnaligned<uint32_t>(col);
    const uint32_t cdOffset = util::ReadUnaligned<uint32_t>(col + 0x08);
    const uint32_t chdRva = util::ReadUnaligned<uint32_t>(col + 0x10);
    const uint32_t selfRva = util::ReadUnaligned<uint32_t>(col + 0x14);
    if (sig != 1 || cdOffset != 0) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(col) - selfRva;
    if (base != reinterpret_cast<uintptr_t>(g.base)) return false;
    const uint8_t* const chd = At<uint8_t>(base, chdRva);
    if (!g.rdata.Contains(chd) || !g.rdata.Contains(chd + 0x0F)) return false;
    const uint32_t attributes = util::ReadUnaligned<uint32_t>(chd + 0x04);
    const uint32_t numBases = util::ReadUnaligned<uint32_t>(chd + 0x08);
    const uint32_t bcaRva = util::ReadUnaligned<uint32_t>(chd + 0x0C);
    if ((attributes & 2) || numBases == 0 || numBases > 256) return false;
    const uint32_t* const bca = At<uint32_t>(base, bcaRva);
    if (!g.rdata.Contains(bca) || !g.rdata.Contains(reinterpret_cast<const uint8_t*>(bca + numBases) - 1)) return false;
    for (uint32_t i = 0; i < numBases; ++i) {
        const uint8_t* const bcd = At<uint8_t>(base, bca[i]);
        if (!g.rdata.Contains(bcd) || !g.rdata.Contains(bcd + 0x13)) return false;
        if (util::ReadUnaligned<int32_t>(bcd + 0x0C) >= 0) return false;
    }
    return true;
}

void Remember(uintptr_t key, const uint8_t* form, void* const* table)
{
    bool refused = !Cacheable(reinterpret_cast<const void*>(key)) || table[0] != form;
    uint32_t mask = 0;
    int32_t delta[kEntries] = {};
    for (int i = 0; i < kEntries && !refused; ++i) {
        if (!table[i]) { mask |= 1u << i; continue; }
        const int64_t d = static_cast<const uint8_t*>(table[i]) - form;
        if (!util::FitsRel32(d)) refused = true;
        else delta[i] = static_cast<int32_t>(d);
    }
    if (refused) s_uncacheable.fetch_add(1, std::memory_order_relaxed);
    size_t i = SlotOf(key);
    for (size_t n = 0; n < kSlots; ++n, i = (i + 1) & (kSlots - 1)) {
        uintptr_t k = g_cache[i].key.load(std::memory_order_acquire);
        if (k == key) return;
        if (k != 0) continue;
        if (!g_cache[i].key.compare_exchange_strong(k, kBusy, std::memory_order_acq_rel)) {
            if (k == key) return;
            continue;
        }
        g_cache[i].refused = refused;
        g_cache[i].nullMask = mask;
        memcpy(g_cache[i].delta, delta, sizeof delta);
        g_cache[i].key.store(key, std::memory_order_release);
        if (!refused) s_firsts.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    s_full.fetch_add(1, std::memory_order_relaxed);
}

uint64_t WriteFrom(const Entry& e, void** table, uint8_t* form)
{
    for (int i = 0; i < kEntries; ++i) table[i] = (e.nullMask >> i) & 1 ? nullptr : form + e.delta[i];
    return reinterpret_cast<uint64_t>(table[kEntries - 1]);
}

}  // namespace

uint64_t FormCastCacheFill(void** table, uint8_t* form)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode == 0 || !form) {
        if (!form && mode != 0) s_nulls.fetch_add(1, std::memory_order_relaxed);
        return g_orig(table, form);
    }
    const uintptr_t key = *reinterpret_cast<const uintptr_t*>(form);
    if (const Entry* const e = Find(key)) {
        if (e->refused) { s_uncacheable.fetch_add(1, std::memory_order_relaxed); return g_orig(table, form); }
        s_hits.fetch_add(1, std::memory_order_relaxed);
        return WriteFrom(*e, table, form);
    }
    const uint64_t r = g_orig(table, form);
    Remember(key, form, table);
    return r;
}

namespace {

struct Found { uint8_t* fn = nullptr; void** castSlot = nullptr; };

bool Discover(const GameModule& game, Found* f, const char** why)
{
    uint8_t* const fn = pat::FindUnique(game.text, kFill);
    if (!fn) { *why = "the form component table was not found once"; return false; }
    {
        const uint8_t* const w = RipTarget(fn + kMemsetCall, 1, 5);
        const uint8_t* const t = game.text.Contains(w) && w[0] == 0x0F && w[1] == 0xB6 && w[2] == 0xD2 && w[3] == 0xE9 ? RipTarget(w + 3, 1, 5) : nullptr;
        void* const* const ms = t && game.text.Contains(t) && t[0] == 0xFF && t[1] == 0x25 ? reinterpret_cast<void* const*>(RipTarget(t, 2, 6)) : nullptr;
        if (!ms || ms != FindImportSlot(game.base, "vcruntime140.dll", "memset")) { *why = "its table is not cleared with vcruntime140's memset"; return false; }
    }
    if (RipTarget(fn + kLeaBase, 3, 7) != game.base) { *why = "its switch base is not the image base"; return false; }
    const uint8_t* const table = game.base + util::ReadUnaligned<int32_t>(fn + kJumpDisp);
    if (!game.text.Contains(table) && !game.rdata.Contains(table)) { *why = "its switch table is out of the image"; return false; }
    const Pattern pc = ParsePattern(kCase), pn = ParsePattern(kCaseNext), pl = ParsePattern(kCaseLast);
    const uint8_t* srcType = nullptr;
    uint8_t* thunk = nullptr;
    for (int i = 0; i < kEntries; ++i) {
        uint8_t* const c = game.base + util::ReadUnaligned<uint32_t>(table + 4 * i);
        if (i == 0) { if (c != fn + kCase0) { *why = "its case 0 is not the form itself"; return false; } continue; }
        if (!game.text.Contains(c) || !MatchesAt(c, pc)) { *why = "a case is not a dynamic cast"; return false; }
        const uint8_t* const src = RipTarget(c + 11, 3, 7);
        uint8_t* const call = RipTarget(c + 23, 1, 5);
        if (!srcType) srcType = src, thunk = call;
        if (src != srcType || call != thunk) { *why = "the casts do not share one source type and one cast function"; return false; }
        const bool last = i == kEntries - 1;
        if (!MatchesAt(c + kCaseLen, last ? pl : pn)) { *why = "a case does not store its result in order"; return false; }
        if (!last) {
            const uint8_t* const j = c + kCaseLen + 9;
            const uint8_t* const back = j[0] == 0xEB ? j + 2 + static_cast<int8_t>(j[1])
                                      : j[0] == 0xE9 ? j + 5 + util::ReadUnaligned<int32_t>(j + 1) : nullptr;
            if (back != fn + kLoop) { *why = "a case does not go back to the loop"; return false; }
        }
    }
    if (!game.data.Contains(srcType) && !game.rdata.Contains(srcType)) { *why = "the source type is out of the image"; return false; }
    if (!thunk || thunk[0] != 0xFF || thunk[1] != 0x25) { *why = "the cast is not an import thunk"; return false; }
    auto** const slot = reinterpret_cast<void**>(RipTarget(thunk, 2, 6));
    if (!slot || slot != FindImportSlot(game.base, "vcruntime140.dll", "__RTDynamicCast")) {
        *why = "the cast is not vcruntime140's __RTDynamicCast";
        return false;
    }
    *f = {fn, slot};
    return true;
}

bool Patch(const Found& f, const char** why)
{
    uint8_t* const region = AllocNearGame(64);
    if (!region) { *why = "no memory near the game's code"; return false; }
    uint8_t* const stub = region + 32;
    const int64_t rel = stub - (f.fn + 5);
    if (!util::FitsRel32(rel)) { FreeOwnCode(region); *why = "out of reach"; return false; }
    x64::Emitter e(region, 64);
    e.raw(f.fn, kPrologue);
    e.jmpAbs(f.fn + kPrologue);
    e.alignCC(32);
    e.jmpAbs(reinterpret_cast<const void*>(&FormCastCacheFill));
    if (!rollback::SealExecMemoryOrFree(region, 64, "castcache")) { *why = "could not make the stubs executable"; return false; }
    g_orig = reinterpret_cast<FillFn>(region);
    uint8_t bytes[5] = {0xE9};
    util::WriteUnaligned<int32_t>(bytes + 1, static_cast<int32_t>(rel));
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(f.fn, bytes, sizeof bytes);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), region, {}, false, "castcache");
    if (!ro.applied) {
        if (ro.canClearOriginals) g_orig = nullptr;
        *why = "could not write the entry";
        return false;
    }
    return true;
}

int ModeOf(int key) { return key == 1 ? 1 : 0; }

}  // namespace

bool InstallFormCastCache(bool beforeGameCode, int key)
{
    if (g_installed) return true;
    if (key == 0) { Log("[castcache] FormCastCache off in OblivionPerfFix.ini (takes a restart to switch on)"); return false; }
    if (!beforeGameCode) { Log("[castcache] FormCastCache: only installed when the game starts (loaded late here), not installed"); return false; }
    const GameModule& game = Game();
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { Log("[castcache] FormCastCache not installed: %s", why); return false; }
    g_game = &game;
    g_mode = ModeOf(key);
    if (!Patch(f, &why)) { Log("[castcache] FormCastCache not installed: %s", why); return false; }
    g_installed = true;
    Log("[castcache] form component table exe+0x%X (26 entries, __RTDynamicCast import exe+0x%X): installed, %s",
        static_cast<unsigned>(f.fn - game.base), static_cast<unsigned>(reinterpret_cast<uint8_t*>(f.castSlot) - game.base),
        g_mode == 1 ? "cache per form class" : "compare (the game's casts kept, the cache compared)");
    return true;
}

void SetFormCastCache(int key)
{
    const int mode = ModeOf(key);
    if (!g_installed || g_mode.load() == mode) return;
    g_mode = mode;
    Log("[castcache] FormCastCache now %d", mode);
}

void LogFormCastCacheStats()
{
    if (!g_installed) return;
    const uint64_t hits = s_hits.exchange(0), firsts = s_firsts.exchange(0), unc = s_uncacheable.exchange(0),
                   full = s_full.exchange(0), nulls = s_nulls.exchange(0);
    if (!hits && !firsts && !unc && !full && !nulls) return;
    Log("[castcache] since last report: %llu tables from the cache, %llu new form classes, %llu by the game (class not cacheable or cache full)",
        static_cast<unsigned long long>(hits), static_cast<unsigned long long>(firsts),
        static_cast<unsigned long long>(unc + full + nulls));
}

#ifdef OPF_SELFTEST
bool FormCastCacheTestInstall(const GameModule& game, int mode, uint32_t* fnRva, uint32_t* slotRva)
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { printf("    FormCastCache discover: %s\n", why); return false; }
    *fnRva = static_cast<uint32_t>(f.fn - game.base);
    *slotRva = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(f.castSlot) - game.base);
    g_game = &game;
    g_mode = ModeOf(mode);
    if (!g_installed) {
        if (!Patch(f, &why)) return false;
        g_installed = true;
    }
    return true;
}
void FormCastCacheTestMode(int mode) { g_mode = ModeOf(mode); }
void FormCastCacheTestCompare(uint64_t* compared, uint64_t* mismatch) { *compared = 0; *mismatch = 0; }
bool FormCastCacheTestCacheable(const void* vptr) { return Cacheable(vptr); }
void FormCastCacheTestCounts(uint64_t* hits, uint64_t* firsts, uint64_t* uncacheable)
{
    *hits = s_hits.exchange(0);
    *firsts = s_firsts.exchange(0);
    *uncacheable = s_uncacheable.exchange(0);
}
#endif

}  // namespace opf
