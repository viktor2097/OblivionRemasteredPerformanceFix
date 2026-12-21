// CellBufferPacedEvict ([Fixes] CellBufferPacedEvict, CellBufferEvictDelayMs):
// Adds spare headroom to uExterior Cell Buffer at TES construction, tears down overflow cells one per OblivionThread
// frame after a crossing (respecting CellBufferEvictDelayMs and CellEvictSplit), and preserves the player's
// Oblivion.ini value during INISettingCollection::WriteSetting.
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <intrin.h>

#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr char kClamp[] =
    "8B 0D ?? ?? ?? ?? 8D 41 02 0F AF C1 FF C0 39 05 ?? ?? ?? ?? 73 0E 8D 41 02 0F AF C1 FF C0 89 05 ?? ?? ?? ?? "
    "8B 05 ?? ?? ?? ?? 83 F8 01";
constexpr size_t kClampLen = 0x24;
constexpr char kDefault[] = "8B 05 ?? ?? ?? ?? 8D 48 02 0F AF C8 FF C1 89 0D ?? ?? ?? ??";
constexpr char kInsert[] =
    "57 48 83 EC 20 0F B6 42 7B 4C 8B CA 44 8B 05 ?? ?? ?? ?? 2C 05 3C 01 48 8B F9 8B 05 ?? ?? ?? ?? 49 8B "
    "D9 48 8B 49 60 41 0F 96 C2 0F AF C0 8D 50 FF 48 83 3C D1 00 74 0A 45 84 D2 75 05 41 3B C0 72 0E 33 C0 0F 1F 80 00 00 "
    "00 00 41 3B C0 73 1F 48 8B 4F 60 4C 8B 04 C1 48 89 1C C1 4D 3B C1 74 40 49 8B D8 FF C0 44 8B 05 ?? ?? ?? ?? EB DC 48 "
    "85 DB 74 2D 48 8B CB E8 ?? ?? ?? ?? 48 85 C0 74 0A 48 8B CB E8 ?? ?? ?? ?? 66 90 48 8B 0D ?? ?? ?? ?? 48 8B D3 E8 ?? "
    "?? ?? ?? C6 87 A1 00 00 00 01";
constexpr size_t kInsBound1 = 0x11, kInsGrids = 0x1F, kInsBound2 = 0x6B, kInsDh = 0x90, kInsTear = 0x9A;
constexpr char kSite1[] = "3C 06 74 ?? 41 B0 01 48 8D 54 24 30 48 8B 0D ?? ?? ?? ?? E8";
constexpr size_t kSite1Tes = 0x0C, kSite1Call = 0x13;
constexpr char kSite2[] = "48 8B 15 ?? ?? ?? ?? 44 38 BA ?? ?? 00 00 0F 85 ?? ?? ?? ?? 48 83 C2 64 41 B0 01 48 8B 0D ?? ?? ?? ?? E8";
constexpr size_t kSite2Tes = 0x1B, kSite2Call = 0x22;
constexpr char kGridEntry[] =
    "44 88 44 24 18 53 56 57 41 56 48 83 EC 58 48 8B F9 45 0F B6 F0 48 8B 89 ?? ?? 00 00 48 8B F2 48 85 C9 74";
constexpr char kGridRest[] = "53 56 57 41 56 48 83 EC 58 48 8B F9 45 0F B6 F0 48 8B 89 ?? ?? 00 00 48 8B F2 48 85 C9 74";
constexpr char kGridFlags[] =
    "48 8B 0D ?? ?? ?? ?? 8B 41 30 C1 E8 0B A8 01 0F 85 ?? ?? ?? ?? 80 3D ?? ?? ?? ?? 00 0F 84 ?? ?? ?? ?? E8 ?? ?? ?? ?? "
    "84 C0 0F 85 ?? ?? ?? ?? 48 83 7F 50 00";
constexpr char kWriteSetting[] =
    "40 55 53 57 41 56 48 8D AC 24 38 FF FF FF 48 81 EC C8 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 85 B0 00 00 00 "
    "32 DB 4C 8B F2 48 83 7A 08 00 48 8B F9 0F 84";
constexpr size_t kWriteSettingPrologue = 6;

constexpr uint32_t kTesInterior = 0x50, kTesBuffer = 0x60, kTesFlag = 0xA1, kTesGridX = 0x38, kTesGridY = 0x3C;
constexpr uint32_t kCellState = 0x7B, kFlagsOff = 0x30, kFlagsBusy = 0x801;

using GridFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t);
using TearFn = uint64_t (*)(uint64_t, uint64_t);
using WriteFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t);

struct State {
    bool found = false, installed = false;
    uint8_t* clamp = nullptr;
    uint32_t* grids = nullptr;
    uint32_t* bound = nullptr;
    uint8_t* insert = nullptr;
    uint64_t* dataHandler = nullptr;
    TearFn teardown = nullptr;
    uint8_t* grid = nullptr;
    GridFn gridOrig = nullptr;
    uint8_t* site1Ret = nullptr;
    uint8_t* site2Ret = nullptr;
    uint64_t* tesSlot = nullptr;
    uint64_t* flagsSlot = nullptr;
    uint8_t* writeSetting = nullptr;
    WriteFn writeOrig = nullptr;
    volatile uint32_t* base = nullptr;
    volatile uint32_t* cap = nullptr;
    volatile uint8_t* done = nullptr;
    std::atomic<int> mode{0};
} s;

std::atomic<uint64_t> g_trimmed{0}, g_paced{0}, g_immediate{0}, g_blocked{0}, g_crossings{0}, g_full{0}, g_trimUs{0},
    g_maxTrimUs{0}, g_maxOverflow{0}, g_returned{0}, g_iniWrites{0};
uint64_t g_logged = ~0ull;
bool g_site1Shift = false, g_yieldTrimToPreload = false;
struct Drain { uint32_t cells, frames, overflow; uint64_t us, maxUs; } g_drain{};
std::atomic<uint32_t> g_delayUs{0};
uint64_t g_crossUs = 0, g_drainStartUs = 0;
bool g_noDelay = false;
std::atomic<uint64_t> g_delayFrames{0}, g_crossTail{0}, g_insertTorn{0}, g_drains{0}, g_drainDelayUs{0}, g_drainDelayMaxUs{0};

bool Fail(const char* why)
{
    Log("[cellbuf] CellBufferPacedEvict not available: %s", why);
    return false;
}

uint32_t Bound()
{
    const uint32_t b = *s.bound, c = *s.cap;
    return b < c ? b : c;
}

uint32_t Overflow(uint8_t* tes)
{
    uint8_t** const buf = *reinterpret_cast<uint8_t***>(tes + kTesBuffer);
    if (!buf) return 0;
    uint32_t n = 0;
    for (uint32_t i = *s.base; i < Bound(); ++i) n += buf[i] != nullptr;
    return n;
}

uint32_t Trim(uint8_t* tes, uint32_t maxCells, bool paced)
{
    uint8_t** const buf = *reinterpret_cast<uint8_t***>(tes + kTesBuffer);
    if (!buf) return 0;
    const uint32_t base = *s.base;
    uint32_t n = 0;
    if (!paced) CellEvictSplitForget();
    for (uint32_t i = Bound(); i-- > base && n < maxCells;) {
        uint8_t* const cell = buf[i];
        if (!cell) continue;
        const uint8_t st = cell[kCellState];
        if (st == 5 || st == 6) {
            g_blocked.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        const uint64_t dh = *s.dataHandler;
        if (!dh) break;
        if (paced && CellEvictSplitStep(cell)) break;
        buf[i] = nullptr;
        const uint64_t t0 = util::NowUs();
        s.teardown(dh, reinterpret_cast<uint64_t>(cell));
        const uint64_t us = util::NowUs() - t0;
        tes[kTesFlag] = 1;
        ++n;
        g_trimmed.fetch_add(1, std::memory_order_relaxed);
        (paced ? g_paced : g_immediate).fetch_add(1, std::memory_order_relaxed);
        g_trimUs.fetch_add(us, std::memory_order_relaxed);
        util::AtomicMax(g_maxTrimUs, us);
        if (paced) {
            ++g_drain.cells;
            ++g_drain.frames;
            g_drain.us += us;
            if (us > g_drain.maxUs) g_drain.maxUs = us;
        }
    }
    return n;
}

bool SafeForPaced(uint8_t* tes)
{
    if (*reinterpret_cast<uint64_t*>(tes + kTesInterior)) return false;
    const uint64_t flags = *s.flagsSlot;
    return flags && !(*reinterpret_cast<uint32_t*>(flags + kFlagsOff) & kFlagsBusy);
}

uint64_t GridHookAt(const uint8_t* ret, uint64_t tesArg, uint64_t pos, uint64_t flag, uint64_t r9)
{
    uint8_t* const tes = reinterpret_cast<uint8_t*>(tesArg);
    if (!tes || !*s.done) return s.gridOrig(tesArg, pos, flag, r9);
    const int32_t x0 = *reinterpret_cast<int32_t*>(tes + kTesGridX), y0 = *reinterpret_cast<int32_t*>(tes + kTesGridY);
    const uint32_t before = Overflow(tes);
    uint8_t* tailBefore[256];
    uint32_t nTail = 0;
    const bool perFrame = ret == s.site1Ret || ret == s.site2Ret;
    const int mode = s.mode.load(std::memory_order_relaxed);
    if (before && perFrame && mode != 0) {
        uint8_t** const buf = *reinterpret_cast<uint8_t***>(tes + kTesBuffer);
        for (uint32_t i = *s.base; buf && i < Bound() && nTail < 256; ++i)
            if (buf[i]) tailBefore[nTail++] = buf[i];
    }
    const uint64_t r = s.gridOrig(tesArg, pos, flag, r9);
    const int32_t x1 = *reinterpret_cast<int32_t*>(tes + kTesGridX), y1 = *reinterpret_cast<int32_t*>(tes + kTesGridY);
    const bool shifted = static_cast<uint8_t>(r) != 0;
    const bool jump = x0 == 0x7FFFFFFF || y0 == 0x7FFFFFFF || x1 - x0 > 1 || x0 - x1 > 1 || y1 - y0 > 1 || y0 - y1 > 1;
    RowPreloadGridCall(tes, shifted);
    if (shifted && nTail && !jump) {
        g_crossTail.fetch_add(1, std::memory_order_relaxed);
        uint8_t** const buf = *reinterpret_cast<uint8_t***>(tes + kTesBuffer);
        const uint32_t end = Bound();
        uint64_t gone = 0;
        for (uint32_t k = 0; k < nTail; ++k) {
            bool found = false;
            for (uint32_t i = 0; buf && i < end && !found; ++i) found = buf[i] == tailBefore[k];
            gone += !found;
        }
        if (gone) g_insertTorn.fetch_add(gone, std::memory_order_relaxed);
    }
    if (mode == 0 || !perFrame || (shifted && jump)) {
        if (Trim(tes, 0xFFFFFFFF, false)) { g_drain = {}; g_drainStartUs = 0; }
        g_yieldTrimToPreload = false;
        if (ret == s.site1Ret) g_site1Shift = false;
        return r;
    }
    if (shifted) {
        const uint32_t ov = Overflow(tes);
        g_crossings.fetch_add(1, std::memory_order_relaxed);
        util::AtomicMax(g_maxOverflow, static_cast<uint64_t>(ov));
        if (ov >= *s.cap - *s.base) g_full.fetch_add(1, std::memory_order_relaxed);
        if (ov < before) g_returned.fetch_add(before - ov, std::memory_order_relaxed);
        if (!g_drain.overflow) g_drain = {0, 0, ov, 0, 0};
        else g_drain.overflow = ov;
        if (ret == s.site1Ret) g_site1Shift = true;
        g_crossUs = util::NowUs();
        g_noDelay = before > 0;
        g_drainStartUs = 0;
        g_yieldTrimToPreload = false;
        return r;
    }
    if (ret == s.site2Ret) {
        bool skip = g_site1Shift;
        const bool shiftedHere = skip;
        bool trimmed = false;
        g_site1Shift = false;
        const uint64_t delayUs = g_delayUs.load(std::memory_order_relaxed);
        if (!skip && delayUs && !g_noDelay && g_crossUs && util::NowUs() - g_crossUs < delayUs && Overflow(tes)) {
            skip = true;
            g_delayFrames.fetch_add(1, std::memory_order_relaxed);
        }
        bool yieldedToPreload = false;
        if (!skip && SafeForPaced(tes)) {
            const uint32_t spare = (*s.cap > *s.base) ? (*s.cap - *s.base) : 0;
            const uint32_t grids = s.grids ? *s.grids : 5u;
            const uint32_t minSafeFree = (grids >= 1 && grids <= 15) ? (2u * grids) : 10u;
            const uint32_t tailFree = CellBufferTailFree(tes);
            if (g_yieldTrimToPreload && spare > minSafeFree && tailFree >= minSafeFree && Overflow(tes) && RowPreloadCanStep(tes)) {
                yieldedToPreload = true;
                g_yieldTrimToPreload = false;
            }
        }
        if (!skip && !yieldedToPreload && SafeForPaced(tes)) {
            const uint64_t t0 = util::NowUs();
            if (Trim(tes, 1, true)) {
                trimmed = true;
                g_yieldTrimToPreload = true;
                if (!g_drainStartUs) g_drainStartUs = t0;
                if (!Overflow(tes) && g_drain.cells) {
                    g_drains.fetch_add(1, std::memory_order_relaxed);
                    if (g_crossUs && g_drainStartUs >= g_crossUs) {
                        const uint64_t d = g_drainStartUs - g_crossUs;
                        g_drainDelayUs.fetch_add(d, std::memory_order_relaxed);
                        util::AtomicMax(g_drainDelayMaxUs, d);
                    }
                    g_drain = {};
                    g_drainStartUs = 0;
                }
            }
        }
        if (CellEvictSplitTookFrame()) { trimmed = true; g_yieldTrimToPreload = true; }
        RowPreloadOtStep(tes, shiftedHere || trimmed, CellBufferTailFree(tes));
    }
    return r;
}

uint64_t GridHook(uint64_t tes, uint64_t pos, uint64_t flag, uint64_t r9)
{
    return GridHookAt(static_cast<const uint8_t*>(_ReturnAddress()), tes, pos, flag, r9);
}

uint64_t WriteSettingHook(uint64_t coll, uint64_t setting, uint64_t r8, uint64_t r9)
{
    if (setting == reinterpret_cast<uint64_t>(s.bound) && s.done && *s.done) {
        uint64_t copy[2] = {*s.base, reinterpret_cast<const uint64_t*>(s.bound)[1]};
        if (g_iniWrites.fetch_add(1, std::memory_order_relaxed) == 0)
            Log("[cellbuf] the ini is written with uExterior Cell Buffer=%u (the player's value; the buffer has %u slots)", *s.base, *s.cap);
        return s.writeOrig(coll, reinterpret_cast<uint64_t>(copy), r8, r9);
    }
    uint64_t fgCopy[2];
    if (LegacyFaceGenRestoreForWrite(setting, fgCopy))
        return s.writeOrig(coll, reinterpret_cast<uint64_t>(fgCopy), r8, r9);
    return s.writeOrig(coll, setting, r8, r9);
}

}  // namespace

uint32_t CellBufferTailFree(const uint8_t* tes)
{
    if (!s.installed || !tes || !*s.done) return 0;
    uint8_t* const* const buf = *reinterpret_cast<uint8_t* const* const*>(tes + kTesBuffer);
    const uint32_t bound = Bound();
    if (!buf || !bound) return 0;
    const uint32_t spare = *s.cap > *s.base ? (*s.cap - *s.base) : 0;
    uint32_t trailing = 0;
    while (trailing < bound && trailing < spare && buf[bound - 1 - trailing] == nullptr) ++trailing;
    return trailing;
}

bool CellBufferPacedEvictInstalled() { return s.installed; }

uint32_t CellBufferSpareMultiplier(uint64_t totalRamMB)
{
    if (totalRamMB >= 24576) return 4;
    if (totalRamMB >= 16384) return 3;
    return 2;
}

bool BuildCellBufferClampStub(uint8_t* mem, const void* grids, const void* bound, const void* back, uint32_t spareMultiplier)
{
    const uint32_t mult = spareMultiplier < 1 ? 1u : (spareMultiplier > 4 ? 4u : spareMultiplier);
    uint8_t* const data = mem + 4096;
    x64::Emitter em(mem, 4096);
    bool ok = true;
    auto rip = [&](std::initializer_list<uint8_t> pre, const void* target, std::initializer_list<uint8_t> imm = {}) {
        em.bytes(pre);
        const auto* const next = em.cursor() + 4 + imm.size();
        const int64_t d = static_cast<const uint8_t*>(target) - next;
        if (d != static_cast<int32_t>(d)) { ok = false; return; }
        em.i32(static_cast<int32_t>(d)).bytes(imm);
    };
    rip({0x8B, 0x0D}, grids);
    em.bytes({0x8D, 0x41, 0x02, 0x0F, 0xAF, 0xC1, 0xFF, 0xC0});
    rip({0x39, 0x05}, bound);
    em.bytes({0x73, 0x06});
    rip({0x89, 0x05}, bound);
    rip({0x80, 0x3D}, data + 8, {0x00});
    uint8_t* const j1 = em.cursor();
    em.bytes({0x75, 0x00, 0x83, 0xF9, 0x01});
    uint8_t* const j2 = em.cursor();
    em.bytes({0x72, 0x00, 0x83, 0xF9, 0x0F});
    uint8_t* const j3 = em.cursor();
    em.bytes({0x77, 0x00});
    rip({0x8B, 0x05}, bound);
    rip({0x89, 0x05}, data + 0);
    em.bytes({0x8D, 0x4C, 0x09, 0xFF});
    if (mult > 1) em.bytes({0x6B, 0xC9, static_cast<uint8_t>(mult)});
    em.bytes({0x01, 0xC8});
    rip({0x89, 0x05}, bound);
    rip({0x89, 0x05}, data + 4);
    rip({0xC6, 0x05}, data + 8, {0x01});
    uint8_t* const end = em.cursor();
    em.jmpAbs(back);
    for (uint8_t* j : {j1, j2, j3}) j[1] = static_cast<uint8_t>(end - (j + 2));
    return ok && em.ok();
}

bool FindCellBufferPacedEvict()
{
    if (s.found) return true;
    const GameModule& game = Game();
    auto one = [&](const char* pat, const char* what) -> uint8_t* {
        const auto hits = FindAll(game.text, ParsePattern(pat));
        if (hits.size() != 1) {
            Log("[cellbuf] %s %s", what, hits.empty() ? "not found" : "ambiguous");
            return nullptr;
        }
        return hits[0];
    };
    uint8_t* const clamp = one(kClamp, "the TES constructor's cell buffer clamp");
    uint8_t* const dflt = one(kDefault, "uExterior Cell Buffer's default");
    uint8_t* const insHit = one(kInsert, "the exterior cell buffer's insert");
    uint8_t* const ins = insHit ? insHit - 5 : nullptr;
    uint8_t* const site1 = one(kSite1, "the OT frame's first grid-change call");
    uint8_t* const site2 = one(kSite2, "the OT frame's second grid-change call");
    uint8_t* const ws = one(kWriteSetting, "the ini collection's WriteSetting");
    if (!clamp || !dflt || !ins || !site1 || !site2 || !ws) return Fail("a shape was not found");
    if (ins[0] != 0xE9 && !MatchesAt(ins, ParsePattern("48 89 5C 24 08"))) return Fail("the insert's entry is not as expected");
    auto* const grids = reinterpret_cast<uint32_t*>(RipTarget(clamp, 2, 6));
    auto* const bound = reinterpret_cast<uint32_t*>(RipTarget(clamp + 0x0E, 2, 6));
    if (RipTarget(clamp + 0x1E, 2, 6) != reinterpret_cast<uint8_t*>(bound) ||
        RipTarget(dflt, 2, 6) != reinterpret_cast<uint8_t*>(grids) || RipTarget(dflt + 0x0E, 2, 6) != reinterpret_cast<uint8_t*>(bound) ||
        RipTarget(ins + kInsBound1, 3, 7) != reinterpret_cast<uint8_t*>(bound) ||
        RipTarget(ins + kInsBound2, 3, 7) != reinterpret_cast<uint8_t*>(bound) ||
        RipTarget(ins + kInsGrids, 2, 6) != reinterpret_cast<uint8_t*>(grids) || !game.data.Contains(bound) || !game.data.Contains(grids))
        return Fail("the constructor, the default and the insert do not use the same settings");
    uint8_t* const grid = pat::FollowCall(site2 + kSite2Call);
    if (!grid || pat::FollowCall(site1 + kSite1Call) != grid ||
        RipTarget(site1 + kSite1Tes, 3, 7) != RipTarget(site2 + kSite2Tes, 3, 7))
        return Fail("the two OT frame calls differ");
    const bool stockEntry = MatchesAt(grid, ParsePattern(kGridEntry));
    const bool chained = grid[0] == 0xE9 && MatchesAt(grid + 5, ParsePattern(kGridRest));
    if (!stockEntry && !chained) return Fail("the grid change's entry is not as expected");
    uint8_t* const flags = npc::FindFirstNearPattern(grid, 0x400, kGridFlags);
    if (!flags) return Fail("the grid change's no-shift branch is not as expected");
    s.clamp = clamp;
    s.grids = grids;
    s.bound = bound;
    s.insert = ins;
    s.dataHandler = reinterpret_cast<uint64_t*>(RipTarget(ins + kInsDh, 3, 7));
    s.teardown = reinterpret_cast<TearFn>(pat::FollowCall(ins + kInsTear));
    s.grid = grid;
    s.site1Ret = site1 + kSite1Call + 5;
    s.site2Ret = site2 + kSite2Call + 5;
    s.tesSlot = reinterpret_cast<uint64_t*>(RipTarget(site2 + kSite2Tes, 3, 7));
    s.flagsSlot = reinterpret_cast<uint64_t*>(RipTarget(flags, 3, 7));
    s.writeSetting = ws;
    s.found = true;
    Log("[cellbuf] found: clamp exe+0x%X (uGridsToLoad exe+0x%X, uExterior Cell Buffer exe+0x%X), insert exe+0x%X "
        "(teardown exe+0x%X, DataHandler exe+0x%X), grid change exe+0x%X%s (calls exe+0x%X / exe+0x%X), TES exe+0x%X, "
        "flags exe+0x%X, WriteSetting exe+0x%X",
        static_cast<unsigned>(npc::RvaOf(game, clamp)), static_cast<unsigned>(npc::RvaOf(game, grids)),
        static_cast<unsigned>(npc::RvaOf(game, bound)), static_cast<unsigned>(npc::RvaOf(game, ins)),
        static_cast<unsigned>(npc::RvaOf(game, reinterpret_cast<void*>(s.teardown))),
        static_cast<unsigned>(npc::RvaOf(game, s.dataHandler)), static_cast<unsigned>(npc::RvaOf(game, grid)),
        chained ? " (after another detour)" : "", static_cast<unsigned>(npc::RvaOf(game, site1 + kSite1Call)),
        static_cast<unsigned>(npc::RvaOf(game, site2 + kSite2Call)), static_cast<unsigned>(npc::RvaOf(game, s.tesSlot)),
        static_cast<unsigned>(npc::RvaOf(game, s.flagsSlot)), static_cast<unsigned>(npc::RvaOf(game, ws)));
    return true;
}

bool InstallCellBufferPacedEvict(bool beforeGameCode)
{
    if (s.installed) return true;
    if (!beforeGameCode) return Fail("only installed while the game starts (before its cell buffer is made)");
    if (!FindCellBufferPacedEvict()) return false;
    if (*s.tesSlot) return Fail("the cell buffer already exists");
    uint8_t* const mem = AllocNearGame(3 * 4096);
    if (!mem) return Fail("no free memory near the game's code");
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    const uint64_t ramMB = GlobalMemoryStatusEx(&ms) ? (ms.ullTotalPhys >> 20) : 16384;
    const uint32_t spareMult = CellBufferSpareMultiplier(ramMB);
    if (!BuildCellBufferClampStub(mem, s.grids, s.bound, s.clamp + kClampLen, spareMult)) {
        FreeOwnCode(mem);
        return Fail("the clamp stub is out of reach");
    }
    uint8_t* const t = mem + 2 * 4096;
    x64::Emitter em(t, 4096);
    uint8_t* const gridTramp = em.cursor();
    if (s.grid[0] == 0xE9) {
        em.jmpAbs(pat::FollowRelJmp(s.grid));
    } else {
        em.bytes(s.grid, 5).jmpAbs(s.grid + 5);
    }
    em.alignCC(16);
    uint8_t* const gridRelay = em.cursor();
    em.jmpAbs(reinterpret_cast<void*>(&GridHook));
    uint8_t* wsTramp = nullptr;
    uint8_t* const wsRelay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&WriteSettingHook), s.writeSetting, kWriteSettingPrologue, &wsTramp);

    // Note: kClampLen (0x24 = 36) > PatchSite::kMaxBytes (32), so build clamp patch directly.
    uint8_t clampCode[kClampLen];
    memset(clampCode, 0x90, sizeof clampCode);
    clampCode[0] = 0xE9;
    rollback::PatchSite sites[3]{};
    const bool ok = wsRelay && em.ok() && util::FitsRel32(s.clamp + 5, mem) &&
                    npc::MakeRel5Patch(s.writeSetting, 0xE9, wsRelay, &sites[0], kWriteSettingPrologue) &&
                    npc::MakeRel5Patch(s.grid, 0xE9, gridRelay, &sites[1], 5);
    if (!ok) {
        FreeOwnCode(mem);
        return Fail("a stub is out of reach");
    }
    util::WriteUnaligned<int32_t>(clampCode + 1, static_cast<int32_t>(mem - (s.clamp + 5)));
    sites[2] = rollback::PatchSite::MakeCode(s.clamp, clampCode, sizeof clampCode);
    if (!rollback::SealExecMemory(mem, 4096) || !rollback::SealExecMemory(t, 4096)) {
        FreeOwnCode(mem);
        return Fail("could not make stubs executable");
    }
    s.base = reinterpret_cast<uint32_t*>(mem + 4096);
    s.cap = reinterpret_cast<uint32_t*>(mem + 4096 + 4);
    s.done = mem + 4096 + 8;
    s.gridOrig = reinterpret_cast<GridFn>(gridTramp);
    s.writeOrig = reinterpret_cast<WriteFn>(wsTramp);
    const rollback::RollbackOutcome outcome =
        rollback::ApplyPatchTransaction(sites, mem, {}, /*liveExposed=*/false, "cellbuf");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            s.base = nullptr;
            s.cap = nullptr;
            s.done = nullptr;
            s.gridOrig = nullptr;
            s.writeOrig = nullptr;
        }
        return Fail(outcome.failedSite == 0 ? "could not patch WriteSetting"
                    : outcome.failedSite == 1 ? "could not patch the grid change"
                                              : "could not patch the clamp");
    }
    s.installed = true;
    Log("[cellbuf] installed: the cell buffer gets %u x (2 x uGridsToLoad - 1) spare slots for %.1f GiB RAM when the game makes it; grid change and "
        "WriteSetting detoured", spareMult, static_cast<double>(ramMB) / 1024.0);
    return true;
}

void SetCellBufferPacedEvict(int mode)
{
    if (!s.installed) return;
    const int m = mode ? 1 : 0;
    if (s.mode.exchange(m) != m)
        Log("[cellbuf] %s", m ? "outgoing cells torn down one per OblivionThread frame after a crossing"
                              : "outgoing cells torn down in the crossing frame (as the game does)");
}

void SetCellBufferEvictDelay(int ms)
{
    const uint32_t v = static_cast<uint32_t>(ms < 0 ? 0 : ms > 3000 ? 3000 : ms) * 1000u;
    if (g_delayUs.exchange(v) != v && s.installed)
        Log("[cellbuf] CellBufferEvictDelayMs=%u: %s", v / 1000u,
            v ? "the paced drain starts this long after a crossing" : "the paced drain starts right after a crossing");
}

void LogCellBufferPacedEvictStats()
{
    if (!s.installed) return;
    static bool sized = false;
    if (!sized && *s.done) {
        sized = true;
        const char* name = reinterpret_cast<const char* const*>(s.bound)[1];
        char nm[40] = "?";
        __try { if (name) strncpy_s(nm, name, _TRUNCATE); } __except (EXCEPTION_EXECUTE_HANDLER) {}
        Log("[cellbuf] cell buffer made with %u slots (\"%s\" = %u from the ini / minimum, + %u spare; uGridsToLoad %u)",
            *s.cap, nm, *s.base, *s.cap - *s.base, *s.grids);
    } else if (!sized) {
        return;
    }
    const uint64_t n = g_trimmed.load() + g_crossings.load() * 1000 + g_iniWrites.load();
    if (n == g_logged) return;
    g_logged = n;
    Log("[cellbuf] crossings %llu (max tail %llu, tail full %llu, cells back from the tail %llu); cells torn down from the "
        "tail %llu (paced %llu, at once %llu), %.1f ms (max %.2f ms); attached tail cells left %llu; ini writes with the "
        "player's value %llu",
        static_cast<unsigned long long>(g_crossings.load()), static_cast<unsigned long long>(g_maxOverflow.load()),
        static_cast<unsigned long long>(g_full.load()), static_cast<unsigned long long>(g_returned.load()),
        static_cast<unsigned long long>(g_trimmed.load()), static_cast<unsigned long long>(g_paced.load()),
        static_cast<unsigned long long>(g_immediate.load()), g_trimUs.load() / 1000.0, g_maxTrimUs.load() / 1000.0,
        static_cast<unsigned long long>(g_blocked.load()), static_cast<unsigned long long>(g_iniWrites.load()));
    const uint64_t drains = g_drains.load();
    Log("[cellbuf] CellBufferEvictDelayMs=%u: drains %llu (first cell after the crossing: mean %.0f ms, max %.0f ms; %llu OT frames "
        "waited); crossings that found tail cells %llu, tail cells the game tore down inside such a crossing frame %llu",
        g_delayUs.load() / 1000u, static_cast<unsigned long long>(drains),
        drains ? g_drainDelayUs.load() / 1000.0 / static_cast<double>(drains) : 0.0, g_drainDelayMaxUs.load() / 1000.0,
        static_cast<unsigned long long>(g_delayFrames.load()), static_cast<unsigned long long>(g_crossTail.load()),
        static_cast<unsigned long long>(g_insertTorn.load()));
}

bool CellBufferTestInfo(CellBufferInfoOut* out)
{
    if (!s.found) return false;
    out->clamp = s.clamp;
    out->grids = reinterpret_cast<uint8_t*>(s.grids);
    out->bound = reinterpret_cast<uint8_t*>(s.bound);
    out->insert = s.insert;
    out->teardown = reinterpret_cast<uint8_t*>(s.teardown);
    out->dataHandler = reinterpret_cast<uint8_t*>(s.dataHandler);
    out->grid = s.grid;
    out->site1Ret = s.site1Ret;
    out->site2Ret = s.site2Ret;
    out->tesSlot = reinterpret_cast<uint8_t*>(s.tesSlot);
    out->flagsSlot = reinterpret_cast<uint8_t*>(s.flagsSlot);
    out->writeSetting = s.writeSetting;
    return true;
}

#ifdef OPF_SELFTEST
uint64_t CellBufferEvictDelayFrames() { return g_delayFrames.load(std::memory_order_relaxed); }

void CellBufferTestSetup(const CellBufferTest& t)
{
    s.gridOrig = reinterpret_cast<GridFn>(t.grid);
    s.teardown = reinterpret_cast<TearFn>(t.teardown);
    s.dataHandler = t.dataHandler;
    s.bound = t.bound;
    s.base = t.base;
    s.cap = t.cap;
    s.done = t.done;
    s.flagsSlot = t.flagsSlot;
    s.site1Ret = static_cast<uint8_t*>(t.site1Ret);
    s.site2Ret = static_cast<uint8_t*>(t.site2Ret);
    s.installed = true;
    for (auto* c : {&g_trimmed, &g_paced, &g_immediate, &g_blocked, &g_crossings, &g_full, &g_trimUs, &g_maxTrimUs,
                    &g_maxOverflow, &g_returned, &g_iniWrites, &g_crossTail, &g_insertTorn, &g_drains, &g_drainDelayUs,
                    &g_drainDelayMaxUs})
        c->store(0);
    g_site1Shift = false;
    g_yieldTrimToPreload = false;
    g_drain = {};
}

uint64_t CellBufferTestGridHook(const void* caller, uint64_t tes, uint64_t pos, uint64_t flag)
{
    return GridHookAt(static_cast<const uint8_t*>(caller), tes, pos, flag, 0);
}

CellBufferCounts CellBufferTestCounts()
{
    return {g_trimmed.load(), g_paced.load(), g_immediate.load(), g_blocked.load(), g_crossings.load(), g_maxOverflow.load(),
            g_crossTail.load(), g_insertTorn.load()};
}
#endif

}  // namespace opf
