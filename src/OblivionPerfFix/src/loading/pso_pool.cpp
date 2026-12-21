// PsoCompileThreadPool: routes startup PSO precompile/precache to UE's PSOPrecompilePool (requires TaskWaitDeadlockGuard=1).
#include "common.h"
#include "pattern.h"

#include <atomic>

namespace opf {
namespace {

constexpr wchar_t kSize[] = L"r.pso.PrecompileThreadPoolSize";
constexpr wchar_t kPercent[] = L"r.pso.PrecompileThreadPoolPercentOfHardwareThreads";
constexpr wchar_t kPriority[] = L"r.pso.PrecompileThreadPoolThreadPriority";
constexpr int32_t kUeDefaultPriority = 2;
constexpr int kWatchTicks = 120;

int32_t *g_size = nullptr, *g_percent = nullptr, *g_priority = nullptr;
int g_priorityTicks = 0, g_startupThreads = 0, g_watchTicks = 0;
bool g_priorityDone = false, g_findDone = false, g_findOk = false, g_started = false, g_restartLogged = false, g_leftAlone = false;
std::atomic<int> g_applied{0};

int32_t* FindRegistration(const GameModule& game, const std::vector<uint8_t*>& hits, const uint8_t* name)
{
    int32_t* found = nullptr;
    for (uint8_t* q : hits) {
        if (RipTarget(q + 7, 3, 7) != name) continue;
        uint8_t* var = RipTarget(q, 3, 7);
        if (!game.data.Contains(var) || (found && found != reinterpret_cast<int32_t*>(var))) return nullptr;
        found = reinterpret_cast<int32_t*>(var);
    }
    return found;
}

void SetPoolPriority(int priority)
{
    if (!g_priority || g_priorityDone || priority < 0 || ++g_priorityTicks > 60) return;
    volatile int32_t* p = g_priority;
    if (*p == priority) { g_priorityDone = true; return; }
    if (*p != kUeDefaultPriority) return;
    *p = priority;
    g_priorityDone = true;
    Log("[psopool] PSO thread pool priority %d (EThreadPriority; UE's default %d = below normal), for a pool created from now on",
        priority, kUeDefaultPriority);
}

}  // namespace

bool FindPsoCompileThreadPool()
{
    if (g_findDone) return g_findOk;
    g_findDone = true;
    const GameModule& game = Game();
    const uint8_t* sizeName = pat::FindWideString(game.rdata, kSize);
    const uint8_t* percentName = pat::FindWideString(game.rdata, kPercent);
    if (!sizeName || !percentName) {
        Log("[psopool] the PSO thread pool's console variables were not found: PsoCompileThreadPool unavailable");
        return false;
    }
    const auto hits = FindAll(game.text, ParsePattern("4C 8D 05 ?? ?? ?? ?? 48 8D 15 ?? ?? ?? ??"));
    g_size = FindRegistration(game, hits, sizeName);
    g_percent = FindRegistration(game, hits, percentName);
    if (const uint8_t* priorityName = pat::FindWideString(game.rdata, kPriority)) g_priority = FindRegistration(game, hits, priorityName);
    if (!g_size || !g_percent || g_size == g_percent) {
        Log("[psopool] the PSO thread pool's variables were not found where they are registered: PsoCompileThreadPool unavailable");
        return false;
    }
    g_findOk = true;
    Log("[psopool] r.pso.PrecompileThreadPoolSize at exe+0x%X, ...PercentOfHardwareThreads at exe+0x%X",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(g_size) - game.base),
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(g_percent) - game.base));
    return true;
}

void SetPsoCompileThreadPool(int threads, int priority)
{
    if (!g_findOk || g_started) return;
    g_started = true;
    g_startupThreads = threads;
    if (threads == 0) { Log("[psopool] PsoCompileThreadPool off (takes a restart to switch on)"); return; }
    const int guard = TaskWaitGuardMode();
    if (guard != 1) {
        Log("[psopool] PsoCompileThreadPool needs TaskWaitDeadlockGuard=1 installed at start-up (the pool alone can run into the "
            "task graph's wait deadlock); the guard is %s: not applied",
            guard < 0 ? "not installed" : "in mode 2 (measure only)");
        return;
    }
    const unsigned logical = UsableLogicalProcessors();
    const int want = threads < 0 ? static_cast<int>(logical > 3 ? logical - 2 : 1) : threads;
    volatile int32_t *size = g_size, *percent = g_percent;
    if (*size != 0 || *percent != 0) {
        g_leftAlone = true;
        Log("[psopool] the game already sets the PSO thread pool (size %d, %d %% of threads): left alone", *size, *percent);
        return;
    }
    *size = want;
    g_applied = want;
    Log("[psopool] PSO precompile and precache compile on UE's PSO thread pool: %d thread(s) (r.pso.PrecompileThreadPoolSize; start-up only)", want);
    SetPoolPriority(priority);
}

void PsoCompileThreadPoolTick(int threads, int priority)
{
    if (!g_findOk || !g_started) return;
    if (threads != g_startupThreads && !g_restartLogged) {
        g_restartLogged = true;
        Log("[psopool] PsoCompileThreadPool changed in the ini (%d, at start-up %d): takes a restart, ignored while the game runs",
            threads, g_startupThreads);
    }
    const int applied = g_applied.load();
    if (applied == 0 || g_leftAlone) return;
    volatile int32_t *size = g_size, *percent = g_percent;
    if (g_watchTicks < kWatchTicks) {
        ++g_watchTicks;
        if (*size != applied) {
            g_leftAlone = true;
            g_applied = 0;
            Log("[psopool] r.pso.PrecompileThreadPoolSize is %d, not our %d (set by Engine.ini or the game): left alone", *size, applied);
            return;
        }
        if (*percent != 0) {
            *size = 0;
            g_applied = 0;
            g_leftAlone = true;
            Log("[psopool] the player's Engine.ini sets r.pso.PrecompileThreadPoolPercentOfHardwareThreads %d: PsoCompileThreadPool "
                "given back (size set to 0 again, their setting stays)", *percent);
            return;
        }
    }
    SetPoolPriority(priority);
}

bool PsoCompileThreadPoolApplied() { return g_applied.load() > 0; }

#ifdef OPF_SELFTEST
void PsoCompileThreadPoolTestReset()
{
    g_started = false;
    g_startupThreads = 0;
    g_restartLogged = false;
    g_watchTicks = 0;
    g_priorityTicks = 0;
    g_priorityDone = false;
    g_applied = 0;
    g_leftAlone = false;
}

bool PsoCompileThreadPoolInfo(int32_t** size, int32_t** percent, int32_t** priority)
{
    if (!g_findOk) return false;
    *size = g_size;
    *percent = g_percent;
    if (priority) *priority = g_priority;
    return true;
}
#endif

}  // namespace opf
