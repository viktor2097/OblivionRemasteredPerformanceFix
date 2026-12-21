// NavQueryPriority ([Fixes] NavQueryPriority, default 0 = game's "bnn"; 1 = "nnn" normal worker priority).
//
// Sets `TaskGraph.TaskPriorities.NavTriggerAsyncQueries` to "nnn" at project-setting priority on the game thread
// (at UWorld::AddToWorld) so navigation queries run on idle Foreground/Reserve workers instead of queuing behind
// RT PSO links on Background workers. Respects higher-priority overrides (Engine.ini, console, command line).
#include "common.h"
#include "pattern.h"

#include <atomic>
#include <cstring>
#include <cwchar>

namespace opf {
namespace {

constexpr wchar_t kName[] = L"TaskGraph.TaskPriorities.NavTriggerAsyncQueries";
constexpr wchar_t kOn[] = L"nnn";
constexpr wchar_t kGame[] = L"bnn";
constexpr uint32_t kSetByMask = 0xFF000000u, kSetByConstructor = 0, kSetByProjectSetting = 0x03000000u;
constexpr size_t kGetFlags = 0x18, kIsVariableString = 0x48, kSet = 0x80, kFindVar = 0xB8;
constexpr int kMaxFindTries = 4000;

using GetFlagsFn = uint32_t (*)(void*);
using BoolFn = bool (*)(void*);
using SetFn = void (*)(void*, const wchar_t*, uint32_t);
using FindCvarFn = void* (*)(void* manager, const wchar_t* name, bool trackFrequentCalls);

std::atomic<int> g_key{0};
bool g_nameChecked = false, g_nameOk = false;
std::atomic<int> g_nameState{0};  // 0 = unchecked, 1 = found, 2 = missing

// game thread only
void* g_cvar = nullptr;
bool g_gaveUp = false;
int g_findTries = 0;
bool g_ours = false;
bool g_touched = false;
bool g_leftAloneLogged = false;
int g_decidedKey = -1;
unsigned g_sets = 0;

void** VTable(void* obj) { return *static_cast<void***>(obj); }
uint32_t CvarFlags(void* c) { return reinterpret_cast<GetFlagsFn>(VTable(c)[kGetFlags / 8])(c); }
bool CvarIsString(void* c) { return reinterpret_cast<BoolFn>(VTable(c)[kIsVariableString / 8])(c); }
void CvarSet(void* c, const wchar_t* v) { reinterpret_cast<SetFn>(VTable(c)[kSet / 8])(c, v, kSetByProjectSetting); }

bool NameInGame()
{
    if (g_nameChecked) return g_nameOk;
    g_nameChecked = true;
    const GameModule& game = Game();
    const size_t n = sizeof(kName);
    const uint8_t* name = nullptr;
    int copies = 0;
    for (const uint8_t* p = game.rdata.begin; p + n <= game.rdata.end; p += 2)
        if (memcmp(p, kName, n) == 0) { name = p; ++copies; }
    if (copies != 1) {
        Log("[navprio] the name %ls found %d times in the game (expected once): NavQueryPriority unavailable", kName, copies);
        return false;
    }
    if (pat::FindRipLeaXrefs(game.text, name).empty()) {
        Log("[navprio] no code references the name %ls: NavQueryPriority unavailable", kName);
        return false;
    }
    g_nameOk = true;
    return true;
}

bool FindCvar()
{
    if (g_cvar) return true;
    if (g_gaveUp) return false;
    __try {
        void** const slot = SeparableSkinConsoleManager();
        void* const manager = slot ? *slot : nullptr;
        if (manager) {
            void* const c = reinterpret_cast<FindCvarFn>(VTable(manager)[kFindVar / 8])(manager, kName, false);
            if (c) {
                if (!CvarIsString(c)) {
                    Log("[navprio] %ls is not a string variable here: NavQueryPriority off", kName);
                    g_gaveUp = true;
                    return false;
                }
                g_cvar = c;
                Log("[navprio] %ls found through the console manager (priority %u)", kName, (CvarFlags(c) & kSetByMask) >> 24);
                return true;
            }
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        Log("[navprio] fault while looking up the console variable: NavQueryPriority off");
        g_gaveUp = true;
        return false;
    }
    if (++g_findTries >= kMaxFindTries) {
        Log("[navprio] the console variable not found: NavQueryPriority off");
        g_gaveUp = true;
    }
    return false;
}

}  // namespace

void NavQueryPriorityOnGameThread()
{
    const int key = g_key.load(std::memory_order_relaxed);
    if (key == g_decidedKey) return;
    if (key == 0 && !g_ours) { g_decidedKey = 0; return; }
    if (g_gaveUp) { g_decidedKey = key; return; }
    const int nameState = g_nameState.load(std::memory_order_acquire);
    if (nameState == 0) return;
    if (nameState != 1) { g_gaveUp = true; g_decidedKey = key; return; }
    if (!FindCvar()) return;
    __try {
        const uint32_t pri = CvarFlags(g_cvar) & kSetByMask;
        if (key == 1) {
            if (g_ours) {
                if (pri != kSetByProjectSetting) {
                    g_ours = false;
                    Log("[navprio] %ls was set again (priority %u) after the fix: left alone", kName, pri >> 24);
                }
            } else if (pri == kSetByConstructor || (g_touched && pri == kSetByProjectSetting)) {
                CvarSet(g_cvar, kOn);
                const uint32_t after = CvarFlags(g_cvar) & kSetByMask;
                if (after == kSetByProjectSetting) {
                    g_ours = g_touched = true;
                    ++g_sets;
                    Log("[navprio] NavQueryPriority=1: %ls \"%ls\" -> \"%ls\" (the navigation query task runs on the Foreground and "
                        "Reserve workers instead of waiting for a Background one; set #%u)", kName, kGame, kOn, g_sets);
                } else {
                    Log("[navprio] %ls: Set had no effect (priority %u): left as it is", kName, after >> 24);
                }
            } else if (!g_leftAloneLogged) {
                g_leftAloneLogged = true;
                Log("[navprio] %ls was set at priority %u (Engine.ini, the console or the game's own setting): left alone", kName, pri >> 24);
            }
        } else if (g_ours) {
            g_ours = false;
            if (pri == kSetByProjectSetting) {
                CvarSet(g_cvar, kGame);
                ++g_sets;
                Log("[navprio] NavQueryPriority=0: %ls \"%ls\" put back (set #%u)", kName, kGame, g_sets);
            } else {
                Log("[navprio] NavQueryPriority=0: %ls was changed by someone else (priority %u): left alone", kName, pri >> 24);
            }
        }
        if (key == 0) g_leftAloneLogged = false;
        g_decidedKey = key;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        Log("[navprio] fault in the console variable calls: NavQueryPriority off");
        g_gaveUp = true;
    }
}

void SetNavQueryPriority(int value)
{
    if (value != 1) value = 0;
    if (value == 1 && g_nameState.load(std::memory_order_relaxed) == 0)
        g_nameState.store(NameInGame() ? 1 : 2, std::memory_order_release);
    const int before = g_key.exchange(value, std::memory_order_relaxed);
    static bool logged = false;
    if (value == 1 && before != 1 && !logged) {
        logged = true;
        if (StreamGranHookActive())
            Log("[navprio] NavQueryPriority=1: %ls is set to \"%ls\" on the game thread at the next cell load", kName, kOn);
        else
            Log("[navprio] NavQueryPriority=1: not active (needs the AddToWorld hook, installed at start-up on the version.dll route with "
                "this or a streaming key on: see the [streamgran] lines)");
    }
}

#ifdef OPF_SELFTEST
bool NavQueryPriorityNameInGame() { return NameInGame(); }

void NavQueryPriorityTestSetup(void* fakeCvar)
{
    g_cvar = fakeCvar;
    g_nameState.store(0);
    g_gaveUp = false;
    g_findTries = 0;
    g_ours = g_touched = g_leftAloneLogged = false;
    g_decidedKey = -1;
    g_sets = 0;
    g_key.store(0);
}

unsigned NavQueryPrioritySets() { return g_sets; }
int NavQueryPriorityNameState() { return g_nameState.load(); }
#endif

}  // namespace opf
