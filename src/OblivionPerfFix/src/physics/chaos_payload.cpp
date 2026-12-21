// ChaosMaxPayloadSize: raises p.MaxPayloadSize (default 100000 -> 10000000 cm) so tall/large bodies stay in Chaos AABB trees.
#include "common.h"
#include "util.h"

#include <cstring>
#include <cwchar>

namespace opf {
namespace {

float* g_var = nullptr;
float g_set = 0.0f;
float g_lastLive = 0.0f;
bool g_liveLogged = false;

void Fail(const char* why) { Log("[chaosmps] ChaosMaxPayloadSize: %s: not set (the game's p.MaxPayloadSize)", why); }

int FindWideAll(const Section& s, const wchar_t* text, const uint8_t** out, int max)
{
    const size_t n = (wcslen(text) + 1) * sizeof(wchar_t);
    int found = 0;
    for (const uint8_t* p = s.begin; p + n <= s.end && found < max; p += 2)
        if (memcmp(p, text, n) == 0) out[found++] = p;
    return found;
}

}  // namespace

float* FindChaosMaxPayloadVar()
{
    if (g_var) return g_var;
    const GameModule& game = Game();
    const uint8_t* names[4] = {};
    const int nNames = FindWideAll(game.rdata, L"p.MaxPayloadSize", names, 4);
    if (!nNames) { Fail("the name p.MaxPayloadSize not found"); return nullptr; }
    const Pattern reg = ParsePattern("4C 8D 05 ?? ?? ?? ?? C7 44 24 20 ?? ?? ?? ?? 48 8D 15");
    float* var = nullptr;
    int regs = 0;
    for (uint8_t* p = game.text.begin + 15; p + 7 <= game.text.end; ++p) {
        if (p[0] != 0x48 || p[1] != 0x8D || p[2] != 0x15) continue;
        const uint8_t* const t = RipTarget(p, 3, 7);
        bool isName = false;
        for (int i = 0; i < nNames; ++i) isName = isName || t == names[i];
        if (!isName) continue;
        ++regs;
        if (MatchesAt(p - 15, reg)) var = reinterpret_cast<float*>(RipTarget(p - 15, 3, 7));
    }
    if (regs != 1 || !var || !game.data.Contains(reinterpret_cast<uint8_t*>(var))) { Fail("its registration not as expected"); return nullptr; }
    int reads = 0;
    for (uint8_t* p = game.text.begin; p + 8 <= game.text.end; ++p) {
        if (p[0] != 0xF3) continue;
        const uint8_t* q = p + 1;
        if ((*q & 0xF0) == 0x40) ++q;
        if (q[0] != 0x0F || (q[1] != 0x10 && q[1] != 0x5A) || (q[2] & 0xC7) != 0x05) continue;
        if (q + 7 + util::ReadUnaligned<int32_t>(q + 3) == reinterpret_cast<uint8_t*>(var)) ++reads;
    }
    if (reads < 1) { Fail("no read of its value found in the code"); return nullptr; }
    g_var = var;
    Log("[chaosmps] p.MaxPayloadSize at exe+0x%X (now %g; %d read(s) in the code)",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(var) - game.base), static_cast<double>(*var), reads);
    return var;
}

bool SetChaosMaxPayloadSize(int cm, bool beforeGameCode)
{
    if (cm <= 0) { Log("[chaosmps] ChaosMaxPayloadSize=0: the game's p.MaxPayloadSize (100000 cm)"); return false; }
    if (cm <= 100000 || cm > 1000000000) { Fail("value out of range (100001..1000000000 cm)"); return false; }
    float* const var = FindChaosMaxPayloadVar();
    if (!var) return false;
    if (*var != 100000.0f) {
        Log("[chaosmps] p.MaxPayloadSize is %g, not the game's 100000: left alone", static_cast<double>(*var));
        return false;
    }
    *var = static_cast<float>(cm);
    g_set = static_cast<float>(cm);
    Log("[chaosmps] ChaosMaxPayloadSize=%d: p.MaxPayloadSize 100000 -> %g cm%s (elements up to that size go into the acceleration "
        "trees instead of the list every query walks; an Engine.ini value still wins)", cm, static_cast<double>(*var),
        beforeGameCode ? "" : " (loaded late: the engine may already have read it)");
    return true;
}

void LogChaosMaxPayloadSizeLive()
{
    if (!g_var) return;
    const float v = *g_var;
    if (g_liveLogged && v == g_lastLive) return;
    g_liveLogged = true;
    g_lastLive = v;
    Log("[chaosmps] p.MaxPayloadSize now %g cm%s", static_cast<double>(v),
        g_set == 0.0f ? " (key off)" : v == g_set ? " (as set by ChaosMaxPayloadSize)"
                                                  : " (NOT our value: changed by the game's or the player's settings)");
}

}  // namespace opf
