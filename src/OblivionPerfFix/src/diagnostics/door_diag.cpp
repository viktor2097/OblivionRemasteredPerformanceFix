// Diagnostic DoorDiag (off by default): times loading-screen transitions, stream-all calls, and render-target
// pool flushes/misses, with optional DoorDiagEarlyStream experiment on idle loading screens.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <intrin.h>

#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr char kFlushSite[] = "83 3D ?? ?? ?? ?? 00 7E 0C 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ??";
constexpr char kFreeAll[] = "40 53 57 41 55 41 57 48 83 EC 28 44 8B 79 28";
constexpr char kFindFree[] =
    "40 53 55 56 48 81 EC A0 00 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 44 24 68 48 8B DA 4C 89 4C 24 20 49 8B F0";
constexpr char kElemSize[] = "48 89 5C 24 08 57 48 83 EC 20 8B 41 54 48 8B D9 85 C0 74 ?? 83 79 58 00";
constexpr char kStreamAll[] =
    "40 53 48 83 EC 40 F3 0F 10 05 ?? ?? ?? ?? 48 8B D9 0F 29 74 24 30 0F 28 F1 0F 29 7C 24 20 F3 0F 10 3D";
constexpr char kGetViewport[] =
    "48 83 EC 28 48 8B D1 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 85 C0 74 0C 48 8B 80 ?? ?? 00 00 48 83 C4 28 C3";
constexpr char kEnableWorldRendering[] =
    "E8 ?? ?? ?? ?? 48 85 C0 74 ?? 8B 48 ?? 40 0F B6 D6 83 E1 FD 83 F2 01 03 D2 0B D1 89 50";
constexpr char kCurrentPlayWorld[] =
    "48 89 5C 24 08 48 8B 81 ?? ?? 00 00 33 DB 48 63 89 ?? ?? 00 00 44 8B D3 48 8D 0C C8 48 3B C1 74 ?? 4C 8B 00 48 85 D2 "
    "74 ?? 4D 8B 88 ?? ?? 00 00 4C 3B CA 74 ?? 4D 85 D2 75 ?? 41 80 38 01 75 ?? 4D 8B 90 ?? ?? 00 00 48 83 C0 08 48 3B C1 75 D1";
constexpr size_t kPrologue = 11, kPoolElems = 0x20, kPoolCount = 0x28, kPoolMemory = 0x40, kElemRefs = 0x68;

using PlayWorldFn = void* (*)(void* engine, void* possiblePlayWorld);
using GameViewportFn = void* (*)(void* world);
using FindFreeFn = uint64_t (*)(uint8_t* pool, void* desc, void** out, const wchar_t* name);
using FreeAllFn = void (*)(uint8_t* pool);
using ElemSizeFn = int32_t (*)(void* elem);
using StreamAllFn = void (*)(void* manager, float timeLimit);

struct State {
    bool found = false, installed = false, loading = false, heavySeen = false, idleLogged = false, earlyDone = false;
    uint8_t *pool = nullptr, *findFree = nullptr, *freeAll = nullptr, *elemSize = nullptr, *streamAll = nullptr;
    int32_t* flushFlag = nullptr;
    void** streamAllSlot = nullptr;
    FindFreeFn origFindFree = nullptr;
    FreeAllFn origFreeAll = nullptr;
    StreamAllFn origStreamAll = nullptr;
    std::atomic<void*> manager{nullptr};
    std::atomic<bool> earlyStream{false};
    int quiet = 0, drawOff = -1;
    uint64_t lastFrameUs = 0, loadStartUs = 0, idleStartUs = 0;
    std::atomic<uint64_t> findCalls{0}, findSlow{0}, findAlloc{0}, flushes{0}, streamCalls{0};
    void** gEngine = nullptr;
    PlayWorldFn playWorld = nullptr;
    GameViewportFn gameViewport = nullptr;
    uint32_t drawFlagOffset = 0;
} g;

thread_local bool t_early = false;

unsigned Rva(const void* p) { return static_cast<unsigned>(static_cast<const uint8_t*>(p) - Game().base); }
double SinceIdleMs(uint64_t now) { return g.idleStartUs ? (now - g.idleStartUs) / 1000.0 : -1.0; }

rollback::PatchSite MakeEntrySite(uint8_t* fn, uint8_t* stub, bool beforeGameCode)
{
    if (!util::FitsRel32(fn + 5, stub)) return {};
    uint8_t insn[5] = {0xE9};
    util::WriteUnaligned<int32_t>(insn + 1, static_cast<int32_t>(stub - (fn + 5)));
    if (WriteCodeAtomicFits(fn, sizeof insn)) return rollback::PatchSite::MakeCodeAtomic(fn, insn, sizeof insn);
    return beforeGameCode ? rollback::PatchSite::MakeCode(fn, insn, sizeof insn) : rollback::PatchSite{};
}

void** FindSlot(const GameModule& game, const uint8_t* target)
{
    void** found = nullptr;
    int hits = 0;
    const auto want = reinterpret_cast<uintptr_t>(target);
    for (uint8_t* p = game.rdata.begin; p + 8 <= game.rdata.end; p += 8)
        if (*reinterpret_cast<const uintptr_t*>(p) == want) { found = reinterpret_cast<void**>(p); ++hits; }
    return hits == 1 ? found : nullptr;
}

void Narrow(const wchar_t* w, char* out, size_t n)
{
    size_t i = 0;
    __try {
        for (; w && w[i] && i + 1 < n; ++i) out[i] = (w[i] >= 32 && w[i] < 127) ? static_cast<char>(w[i]) : '?';
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    out[i] = 0;
}

struct PoolStat { uint32_t count = 0, free = 0; int32_t memory = 0, freeMemory = 0; };

bool ReadPool(const uint8_t* pool, PoolStat* s, bool sizes)
{
    __try {
        s->count = *reinterpret_cast<const uint32_t*>(pool + kPoolCount);
        s->memory = *reinterpret_cast<const int32_t*>(pool + kPoolMemory);
        void* const* elems = *reinterpret_cast<void* const* const*>(pool + kPoolElems);
        for (uint32_t i = 0; elems && i < s->count && i < 100000; ++i) {
            auto* const e = static_cast<uint8_t*>(elems[i]);
            if (!e || *reinterpret_cast<const int32_t*>(e + kElemRefs) != 1) continue;
            ++s->free;
            if (sizes) s->freeMemory += reinterpret_cast<ElemSizeFn>(g.elemSize)(e);
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool SameSize(const uint8_t* pool, void* made, int32_t* size, uint32_t* freeSame, uint32_t* heldSame)
{
    __try {
        *size = reinterpret_cast<ElemSizeFn>(g.elemSize)(made);
        const uint32_t count = *reinterpret_cast<const uint32_t*>(pool + kPoolCount);
        void* const* elems = *reinterpret_cast<void* const* const*>(pool + kPoolElems);
        for (uint32_t i = 0; elems && i < count && i < 100000; ++i) {
            auto* const e = static_cast<uint8_t*>(elems[i]);
            if (!e || e == made || reinterpret_cast<ElemSizeFn>(g.elemSize)(e) != *size) continue;
            if (*reinterpret_cast<const int32_t*>(e + kElemRefs) == 1) ++*freeSame; else ++*heldSame;
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

uint64_t FindFreeHook(uint8_t* pool, void* desc, void** out, const wchar_t* name)
{
    const int32_t memBefore = util::SafeReadOr<int32_t>(pool + kPoolMemory, 0);
    const void* const before = out ? *out : nullptr;
    const uint64_t t0 = util::NowUs();
    const uint64_t result = g.origFindFree(pool, desc, out, name);
    const uint64_t t1 = util::NowUs();
    g.findCalls.fetch_add(1, std::memory_order_relaxed);
    const int32_t memAfter = util::SafeReadOr<int32_t>(pool + kPoolMemory, memBefore);
    const bool kept = (result & 0xFF) != 0, grew = memAfter > memBefore, slow = t1 - t0 >= 500;
    if (kept && !slow) return result;
    if (grew) g.findAlloc.fetch_add(1, std::memory_order_relaxed);
    if (slow) g.findSlow.fetch_add(1, std::memory_order_relaxed);
    char n[96];
    Narrow(name, n, sizeof n);
    const bool vsm = strstr(n, "Shadow.Virtual") != nullptr;
    if (!grew && !slow && !vsm) return result;
    void* const made = out ? *out : nullptr;
    int32_t size = 0;
    uint32_t freeSame = 0, heldSame = 0;
    if (vsm && made && made != before) SameSize(pool, made, &size, &freeSame, &heldSame);
    Log("[doordiag] pool %s \"%s\": %.2f ms, pool memory %+d (now %d), thread %lu%s; same-size pooled targets: %u free, %u held "
        "(size %d); %.0f ms after the idle loading screen began",
        grew ? "MISS (new target)" : (kept ? "kept" : "reused"), n, (t1 - t0) / 1000.0, memAfter - memBefore, memAfter,
        GetCurrentThreadId(), made != before ? "" : " (same target)", freeSame, heldSame, size, SinceIdleMs(t1));
    return result;
}

void FreeAllHook(uint8_t* pool)
{
    void* const caller = _ReturnAddress();
    PoolStat a{}, b{};
    const bool okA = ReadPool(pool, &a, true);
    const uint64_t t0 = util::NowUs();
    g.origFreeAll(pool);
    const uint64_t t1 = util::NowUs();
    const bool okB = ReadPool(pool, &b, false);
    g.flushes.fetch_add(1, std::memory_order_relaxed);
    if (!okA || !okB || a.free == 0) return;
    Log("[doordiag] pool flush (all unused) from exe+0x%X: %u of %u targets freed (memory %d -> %d, freed %d), %.2f ms",
        Rva(caller), a.free, a.count, a.memory, b.memory, a.freeMemory, (t1 - t0) / 1000.0);
}

void StreamAllHook(void* manager, float timeLimit)
{
    void* const caller = _ReturnAddress();
    g.manager.store(manager, std::memory_order_relaxed);
    const uint64_t t0 = util::NowUs();
    g.origStreamAll(manager, timeLimit);
    const uint64_t t1 = util::NowUs();
    g.streamCalls.fetch_add(1, std::memory_order_relaxed);
    Log("[doordiag] stream-all%s from exe+0x%X (time limit %.2f s): %.1f ms; %.0f ms after the idle loading screen began; ends at qpc %.1f ms",
        t_early ? " (DoorDiagEarlyStream)" : "", t_early ? 0u : Rva(caller), timeLimit, (t1 - t0) / 1000.0, SinceIdleMs(t1), t1 / 1000.0);
}

bool Find(const GameModule& game)
{
    const auto sites = FindAll(game.text, ParsePattern(kFlushSite));
    for (uint8_t* s : sites) {
        uint8_t* const flag = RipTarget(s, 2, 7);
        uint8_t* const pool = RipTarget(s + 9, 3, 7);
        uint8_t* const fn = pat::FollowCall(s + 16);
        if (!fn || !MatchesAt(fn, ParsePattern(kFreeAll))) continue;
        if (!g.freeAll) { g.flushFlag = reinterpret_cast<int32_t*>(flag); g.pool = pool; g.freeAll = fn; continue; }
        if (g.flushFlag != reinterpret_cast<int32_t*>(flag) || g.pool != pool || g.freeAll != fn) {
            Log("[doordiag] the world clean-up flush sites disagree (exe+0x%X): not installed", Rva(s));
            return false;
        }
    }
    if (!g.freeAll) { Log("[doordiag] world clean-up flush site not found (%zu candidates): not installed", sites.size()); return false; }
    g.findFree = pat::FindUnique(game.text, kFindFree);
    g.elemSize = pat::FindUnique(game.text, kElemSize);
    g.streamAll = pat::FindUnique(game.text, kStreamAll);
    if (!g.findFree || !g.elemSize || !g.streamAll) {
        Log("[doordiag] find-free-element %p, element size %p, stream-all %p: not all found once: not installed", g.findFree, g.elemSize, g.streamAll);
        return false;
    }
    int poolCalls = 0;
    for (uint8_t* lea : pat::FindRipLeaXrefs(game.text, g.pool)) {
        if (lea[0] != 0x48 || lea[2] != 0x0D) continue;
        for (uint8_t* p = lea + 7; p < lea + 0x60 && p + 5 <= game.text.end; ++p)
            if (pat::FollowCall(p) == g.findFree) { ++poolCalls; break; }
    }
    const bool sizeCall = !pat::FindCallsInRange(g.freeAll, g.freeAll + 0x80, g.elemSize).empty();
    g.streamAllSlot = FindSlot(game, g.streamAll);
    if (poolCalls < 5 || !sizeCall || !g.streamAllSlot) {
        Log("[doordiag] checks failed (find-free-element called with the pool %d times, size call %d, stream-all slot %p): not installed",
            poolCalls, sizeCall ? 1 : 0, static_cast<void*>(g.streamAllSlot));
        return false;
    }
    uint8_t* const vp = pat::FindUnique(game.text, kGetViewport);
    uint8_t* const pw = pat::FindUnique(game.text, kCurrentPlayWorld);
    uint8_t* const sw = pat::FindUnique(game.text, kEnableWorldRendering);
    if (vp && pw && sw && pat::FollowCall(sw) == vp && sw[0x1D] == sw[0x0C]) {
        g.gEngine = reinterpret_cast<void**>(RipTarget(vp + 7, 3, 7));
        g.playWorld = reinterpret_cast<PlayWorldFn>(pw);
        g.gameViewport = reinterpret_cast<GameViewportFn>(vp);
        g.drawFlagOffset = sw[0x0C];
        Log("[doordiag] world drawing: viewport getter exe+0x%X, GEngine exe+0x%X, bDisableWorldRendering = bit 1 of viewport+0x%X (from SetEnableWorldRendering exe+0x%X)",
            Rva(vp), Rva(g.gEngine), g.drawFlagOffset, Rva(sw));
    } else {
        Log("[doordiag] world drawing: viewport getter %p, current world %p, switch %p (or checks failed): not logged", vp, pw, sw);
    }
    g.found = true;
    Log("[doordiag] pool exe+0x%X, flush flag exe+0x%X (now %d), free-all exe+0x%X, find-free-element exe+0x%X (%d pool call "
        "sites), element size exe+0x%X, stream-all exe+0x%X (slot exe+0x%X)", Rva(g.pool), Rva(g.flushFlag), *g.flushFlag,
        Rva(g.freeAll), Rva(g.findFree), poolCalls, Rva(g.elemSize), Rva(g.streamAll), Rva(g.streamAllSlot));
    return true;
}

int ReadWorldDrawingOff()
{
    if (!g.gameViewport) return -1;
    __try {
        void* const engine = *g.gEngine;
        if (!engine) return -1;
        void* const world = g.playWorld(engine, nullptr);
        if (!world) return -1;
        auto* const vp = static_cast<uint8_t*>(g.gameViewport(world));
        if (!vp) return -1;
        return (*reinterpret_cast<const uint32_t*>(vp + g.drawFlagOffset) >> 1) & 1;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return -1;
    }
}

}  // namespace

bool FindDoorDiag(DoorDiagInfoOut* out)
{
    if (!g.found && !Find(Game())) return false;
    if (out) *out = {g.pool, g.flushFlag, g.freeAll, g.findFree, g.elemSize, g.streamAll, g.streamAllSlot};
    return true;
}

bool InstallDoorDiag(bool beforeGameCode)
{
    if (g.installed) return true;
    if (!FindDoorDiag(nullptr)) return false;
    if (!FindFreezeSubsystem()) Log("[doordiag] freeze subsystem not found: no loading-screen timeline");
    constexpr size_t kRegion = 0x1000;
    uint8_t* const region = AllocNearGame(kRegion);
    if (!region) { Log("[doordiag] no free memory near the game's code: not installed"); return false; }

    x64::Emitter em(region, kRegion);
    em.jmpAbs(reinterpret_cast<void*>(&FindFreeHook)).alignCC(0x20);
    uint8_t* const findOrig = em.cursor();
    em.bytes(g.findFree, kPrologue).jmpAbs(g.findFree + kPrologue).alignCC(0x40);
    uint8_t* const freeStub = em.cursor();
    em.jmpAbs(reinterpret_cast<void*>(&FreeAllHook)).alignCC(0x20);
    uint8_t* const freeOrig = em.cursor();
    em.bytes(g.freeAll, kPrologue).jmpAbs(g.freeAll + kPrologue);
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, kRegion, "doordiag")) {
        Log("[doordiag] could not make trampolines executable: not installed");
        return false;
    }

    const FindFreeFn prevFind = g.origFindFree;
    const FreeAllFn prevFree = g.origFreeAll;
    const StreamAllFn prevStream = g.origStreamAll;
    g.origFindFree = reinterpret_cast<FindFreeFn>(findOrig);
    g.origFreeAll = reinterpret_cast<FreeAllFn>(freeOrig);
    g.origStreamAll = reinterpret_cast<StreamAllFn>(g.streamAll);
    const rollback::PatchSite sites[3] = {
        MakeEntrySite(g.findFree, region, beforeGameCode),
        MakeEntrySite(g.freeAll, freeStub, beforeGameCode),
        rollback::PatchSite::MakePointer(g.streamAllSlot, reinterpret_cast<void*>(&StreamAllHook)),
    };
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(sites, region, {}, /*liveExposed=*/!beforeGameCode, "doordiag");
    if (!ro.applied) {
        if (ro.canClearOriginals) { g.origFindFree = prevFind; g.origFreeAll = prevFree; g.origStreamAll = prevStream; }
        Log("[doordiag] patching failed at site %zu (allRestored=%d): diagnostic not installed", ro.failedSite, ro.allRestored ? 1 : 0);
        return false;
    }
    g.installed = true;
    Log("[doordiag] installed: loading-screen timeline, stream-all timing, render-target pool misses and flushes");
    return true;
}

void SetDoorDiagEarlyStream(bool on)
{
    if (g.earlyStream.exchange(on) != on && g.installed)
        Log("[doordiag] DoorDiagEarlyStream %s", on ? "on (experiment: stream-all once when the loading screen idles)" : "off");
}

void DoorDiagFrameEnd()
{
    if (!g.installed) return;
    const uint64_t now = util::NowUs();
    const uint64_t frameUs = g.lastFrameUs ? now - g.lastFrameUs : 0;
    g.lastFrameUs = now;
    const int drawOff = ReadWorldDrawingOff();
    if (drawOff >= 0 && drawOff != g.drawOff) {
        Log("[doordiag] world drawing %s (viewport bDisableWorldRendering %d), %s%.0f ms after the freeze began; qpc %.1f ms",
            drawOff ? "OFF" : "on", drawOff, g.loading ? "" : "not frozen, ", g.loadStartUs ? (now - g.loadStartUs) / 1000.0 : 0.0, now / 1000.0);
        g.drawOff = drawOff;
    }
    int32_t named = -1, mode = -1;
    const bool frozen = ReadMenuFreeze(&named, &mode) && mode == 1 && named == 0;
    if (frozen && !g.loading) {
        g.loading = true; g.heavySeen = g.idleLogged = g.earlyDone = false; g.quiet = 0; g.loadStartUs = now; g.idleStartUs = 0;
        Log("[doordiag] transition freeze starts (loading screen)");
        return;
    }
    if (!frozen && g.loading) {
        g.loading = false;
        Log("[doordiag] transition freeze ends after %.0f ms (idle part %.0f ms)", (now - g.loadStartUs) / 1000.0,
            g.idleStartUs ? (now - g.idleStartUs) / 1000.0 : 0.0);
        return;
    }
    if (!g.loading) return;
    if (frameUs > 100000) { g.heavySeen = true; g.quiet = 0; g.idleLogged = false; g.idleStartUs = 0; return; }
    if (!g.heavySeen || g.idleLogged) return;
    if (frameUs < 30000) ++g.quiet; else g.quiet = 0;
    if (g.quiet < 5) return;
    g.idleLogged = true; g.idleStartUs = now;
    Log("[doordiag] loading screen idles from %.0f ms after the freeze began", (now - g.loadStartUs) / 1000.0);
    void* const manager = g.manager.load(std::memory_order_relaxed);
    if (!g.earlyStream.load(std::memory_order_relaxed) || g.earlyDone) return;
    g.earlyDone = true;
    if (!manager) { Log("[doordiag] DoorDiagEarlyStream: no streaming manager seen yet (needs one fade-in first): skipped"); return; }
    t_early = true;
    StreamAllHook(manager, 0.5f);
    t_early = false;
}

void LogDoorDiagStats()
{
    if (!g.installed) return;
    Log("[doordiag] so far: find-free-element %llu calls (%llu allocating, %llu slow >= 0.5 ms), %llu pool flushes, %llu stream-all calls",
        static_cast<unsigned long long>(g.findCalls.load()), static_cast<unsigned long long>(g.findAlloc.load()),
        static_cast<unsigned long long>(g.findSlow.load()), static_cast<unsigned long long>(g.flushes.load()),
        static_cast<unsigned long long>(g.streamCalls.load()));
}

}  // namespace opf
