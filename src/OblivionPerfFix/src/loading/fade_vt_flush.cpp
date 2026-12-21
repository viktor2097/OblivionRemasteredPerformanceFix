// FadeVtFlushSkip (off by default): skips the fade-in's delayed r.VT.Flush delegate call.
#include "common.h"
#include "pattern.h"
#include "rollback_safe.h"

#include <atomic>

namespace opf {
namespace {

constexpr wchar_t kName[] = L"r.VT.Flush";
constexpr char kFlush[] =
    "48 89 5C 24 18 41 56 48 83 EC 30 4C 8B F1 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 0C E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? "
    "48 8B 01 48 8D 15 ?? ?? ?? ?? 41 B0 01 FF 90 C0 00 00 00";
constexpr size_t kFlushName = 0x29;
constexpr char kExec[] = "48 83 C1 18 E9 ?? ?? ?? ??";
constexpr char kExecIfSafe[] = "48 83 EC 28 48 83 C1 18 E8 ?? ?? ?? ?? B0 01 48 83 C4 28 C3";

using ExecFn = void (*)(void* delegateInstance);
using ExecIfSafeFn = bool (*)(void* delegateInstance);

void** g_execSlot = nullptr;
void** g_execIfSafeSlot = nullptr;
ExecFn g_origExec = nullptr;
ExecIfSafeFn g_origExecIfSafe = nullptr;
bool g_installed = false;
std::atomic<bool> g_on{false};
std::atomic<uint32_t> g_skipped{0}, g_passed{0};

void** SlotOf(const GameModule& game, const uint8_t* fn)
{
    void** found = nullptr;
    int hits = 0;
    for (uint8_t* p = game.rdata.begin; fn && p + 8 <= game.rdata.end; p += 8)
        if (*reinterpret_cast<const uint8_t* const*>(p) == fn) { found = reinterpret_cast<void**>(p); ++hits; }
    return hits == 1 ? found : nullptr;
}

void Skipped()
{
    const uint32_t n = ++g_skipped;
    if (n <= 20) Log("[vtflush] skipped the fade-in's r.VT.Flush (%u so far)", n);
}

void ExecHook(void* delegateInstance)
{
    if (g_on.load(std::memory_order_relaxed)) { Skipped(); return; }
    ++g_passed;
    g_origExec(delegateInstance);
}

bool ExecIfSafeHook(void* delegateInstance)
{
    if (g_on.load(std::memory_order_relaxed)) { Skipped(); return true; }
    ++g_passed;
    return g_origExecIfSafe(delegateInstance);
}

bool Find(FadeVtFlushInfo* out)
{
    const GameModule& game = Game();
    const uint8_t* const name = pat::FindWideString(game.rdata, kName);
    if (!name) { Log("[vtflush] the name r.VT.Flush not found (once) in the game: not installed"); return false; }
    uint8_t* flush = nullptr;
    int n = 0;
    for (uint8_t* p : FindAll(game.text, ParsePattern(kFlush))) {
        if (RipTarget(p + kFlushName, 3, 7) != name) continue;
        flush = p;
        ++n;
    }
    if (n != 1) { Log("[vtflush] the fade's flush function found %d times (expected once): not installed", n); return false; }
    uint8_t* exec = nullptr;
    uint8_t* execIfSafe = nullptr;
    int ne = 0, ns = 0;
    for (uint8_t* t : FindAll(game.text, ParsePattern(kExec))) if (RipTarget(t, 5, 9) == flush) { exec = t; ++ne; }
    for (uint8_t* t : FindAll(game.text, ParsePattern(kExecIfSafe))) if (RipTarget(t, 9, 13) == flush) { execIfSafe = t; ++ns; }
    void** const es = (ne == 1) ? SlotOf(game, exec) : nullptr;
    void** const ess = (ns == 1) ? SlotOf(game, execIfSafe) : nullptr;
    if (!es || !ess || ess != es + 1) {
        Log("[vtflush] the flush timer's delegate thunks (%d/%d) or their slots (%p/%p) not as expected: not installed", ne, ns,
            static_cast<void*>(es), static_cast<void*>(ess));
        return false;
    }
    g_execSlot = es;
    g_execIfSafeSlot = ess;
    g_origExec = reinterpret_cast<ExecFn>(exec);
    g_origExecIfSafe = reinterpret_cast<ExecIfSafeFn>(execIfSafe);
    if (out) *out = {flush, exec, execIfSafe, es, ess};
    Log("[vtflush] fade-in VT flush exe+0x%X (r.VT.Flush), timer delegate thunks exe+0x%X/+0x%X in slots exe+0x%X/+0x%X",
        static_cast<unsigned>(flush - game.base), static_cast<unsigned>(exec - game.base),
        static_cast<unsigned>(execIfSafe - game.base), static_cast<unsigned>(reinterpret_cast<uint8_t*>(es) - game.base),
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(ess) - game.base));
    return true;
}

}  // namespace

bool InstallFadeVtFlushSkip()
{
    if (g_installed) return true;
    if (!g_execSlot && !Find(nullptr)) return false;
    const rollback::PatchSite sites[2] = {
        rollback::PatchSite::MakePointer(g_execSlot, reinterpret_cast<void*>(&ExecHook)),
        rollback::PatchSite::MakePointer(g_execIfSafeSlot, reinterpret_cast<void*>(&ExecIfSafeHook)),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        sites, nullptr, {}, CurrentLoadStage() == LoadStage::Late, "vtflush");
    if (!outcome.applied) {
        Log("[vtflush] writing the delegate's %s slot failed: not installed",
            outcome.failedSite == 0 ? "Execute" : "ExecuteIfSafe");
        return false;
    }
    g_installed = true;
    Log("[vtflush] installed: the fade-in's r.VT.Flush can be skipped (FadeVtFlushSkip, )");
    return true;
}

void SetFadeVtFlushSkip(bool on)
{
    if (!g_installed) return;
    if (g_on.exchange(on) != on) Log("[vtflush] FadeVtFlushSkip %s", on ? "on: the fade-in's r.VT.Flush is skipped" : "off: the game's flush runs");
}

void LogFadeVtFlushStats()
{
    if (!g_installed) return;
    Log("[vtflush] fade-in flushes skipped %u, passed to the game %u", g_skipped.load(), g_passed.load());
}

#ifdef OPF_SELFTEST
bool FindFadeVtFlush(FadeVtFlushInfo* out) { return Find(out); }

void FadeVtFlushTestCall(void* delegateInstance, bool ifSafe)
{
    if (ifSafe) ExecIfSafeHook(delegateInstance);
    else ExecHook(delegateInstance);
}

void FadeVtFlushTestSetup(void** execSlot, void** execIfSafeSlot, void* origExec, void* origExecIfSafe, bool installed)
{
    g_execSlot = execSlot;
    g_execIfSafeSlot = execIfSafeSlot;
    g_origExec = reinterpret_cast<ExecFn>(origExec);
    g_origExecIfSafe = reinterpret_cast<ExecIfSafeFn>(origExecIfSafe);
    g_installed = installed;
    g_on = false;
    g_skipped = 0;
    g_passed = 0;
}

uint32_t FadeVtFlushSkippedForTest() { return g_skipped.load(); }
#endif

}  // namespace opf
