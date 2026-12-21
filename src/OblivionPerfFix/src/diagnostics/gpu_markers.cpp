// GpuPassMarkers: hooks RHIPushEvent/RHIPopEvent's AGS marker calls to emit PIX3 DRED breadcrumbs (bit 1)
// and/or forward AGS markers for Radeon GPU Detective (bit 2), enabling D3D12.EmitRgpFrameMarkers only after
// the game's D3D12 device exists.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <d3d12.h>

#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr wchar_t kCvarName[] = L"D3D12.EmitRgpFrameMarkers";
constexpr char kSite[] = "83 3D ?? ?? ?? ?? 00 48 8B 05 ?? ?? ?? ?? 48 8B ?? ?? ?? 00 00";
constexpr size_t kCallWindow = 0x80;
constexpr char kPushBody[] = "48 83 EC 28 48 85 C9 74 ?? 48 85 D2 74 ?? 4D 85 C0 74 ?? 48 8B 89 ?? ?? 00 00 48 85 C9";
constexpr char kPopBody[] = "48 83 EC 28 48 85 C9 74 ?? 48 85 D2 74 ?? 48 8B 89 ?? ?? 00 00 48 85 C9";

using PushFn = int (*)(void* ags, ID3D12GraphicsCommandList* list, const char* name);
using PopFn = int (*)(void* ags, ID3D12GraphicsCommandList* list);

struct Sites {
    int32_t* emit = nullptr;
    uint8_t *pushCall = nullptr, *popCall = nullptr, *push = nullptr, *pop = nullptr;
    uint8_t** rhi = nullptr;
    uint32_t agsOffset = 0;
} g_s;

PushFn g_push = nullptr;
PopFn g_pop = nullptr;
std::atomic<int> g_mode{0};
bool g_installed = false, g_playerSet = false, g_checkedAgs = false, g_hasAgs = false;
int g_applied = -1;

UINT EncodePix3(uint64_t* out, size_t words, const char* name, bool marker)
{
    out[0] = (marker ? 0x008ull : 0x002ull) << 10;
    out[1] = 0xFF7F7F7Full;
    out[2] = 8ull << 55;
    auto* const w = reinterpret_cast<wchar_t*>(out + 3);
    const size_t maxChars = (words - 3) * 4 - 1;
    size_t n = 0;
    for (; name && name[n] && n < maxChars; ++n) w[n] = static_cast<wchar_t>(static_cast<unsigned char>(name[n]));
    const size_t used = (n + 4) / 4;
    for (size_t i = n; i < used * 4; ++i) w[i] = 0;
    return static_cast<UINT>((3 + used) * 8);
}

int PushHook(void* ags, ID3D12GraphicsCommandList* list, const char* name)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode & 1) {
        uint64_t blob[3 + 24];
        list->BeginEvent(2, blob, EncodePix3(blob, sizeof blob / sizeof blob[0], name, false));
    }
    return (mode & 2) ? g_push(ags, list, name) : 0;
}

int PopHook(void* ags, ID3D12GraphicsCommandList* list)
{
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode & 1) list->EndEvent();
    return (mode & 2) ? g_pop(ags, list) : 0;
}

bool Discover(const GameModule& game, Sites* s, const char** why)
{
    const uint8_t* const namePtr = pat::FindWideString(game.rdata, kCvarName);
    const Section rest{const_cast<uint8_t*>(namePtr ? namePtr + 2 : game.rdata.end), game.rdata.end};
    if (!namePtr || pat::FindWideString(rest, kCvarName) != nullptr) {
        *why = "the variable's name not found once";
        return false;
    }
    int32_t* emit = nullptr;
    int regs = 0;
    for (uint8_t* at : FindAll(game.text, ParsePattern("4C 8D 05 ?? ?? ?? ?? 48 8D 15"))) {
        if (RipTarget(at + 7, 3, 7) != namePtr) continue;
        emit = reinterpret_cast<int32_t*>(RipTarget(at, 3, 7));
        ++regs;
    }
    if (regs != 1 || !game.data.Contains(emit)) { *why = "the variable's registration not found once"; return false; }

    const Pattern pushBody = ParsePattern(kPushBody), popBody = ParsePattern(kPopBody);
    for (uint8_t* at : FindAll(game.text, ParsePattern(kSite))) {
        if (RipTarget(at, 2, 7) != reinterpret_cast<uint8_t*>(emit)) continue;
        auto** const rhi = reinterpret_cast<uint8_t**>(RipTarget(at + 7, 3, 7));
        const uint32_t off = util::ReadUnaligned<uint32_t>(at + 17);
        if (!game.data.Contains(rhi) || off > 0x1000) { *why = "the AGS context read does not match"; return false; }
        if (s->rhi && (s->rhi != rhi || s->agsOffset != off)) { *why = "the two sites read different AGS contexts"; return false; }
        s->rhi = rhi;
        s->agsOffset = off;
        for (uint8_t* c = at + 21; c < at + 21 + kCallWindow && c + 5 <= game.text.end; ++c) {
            uint8_t* const t = pat::FollowCall(c);
            if (!t || !game.text.Contains(t)) continue;
            if (MatchesAt(t, pushBody)) {
                if (s->pushCall) { *why = "two push sites"; return false; }
                s->pushCall = c; s->push = t; break;
            }
            if (MatchesAt(t, popBody)) {
                if (s->popCall) { *why = "two pop sites"; return false; }
                s->popCall = c; s->pop = t; break;
            }
        }
    }
    if (!s->pushCall || !s->popCall) { *why = "RHIPushEvent / RHIPopEvent's AGS calls not found"; return false; }
    if (memcmp(s->push + 22, s->pop + 17, 4) != 0) { *why = "AGS push and pop use different extension slots"; return false; }
    s->emit = emit;
    return true;
}

bool ReadAgsContext(bool* has)
{
    __try {
        const uint8_t* const rhi = *g_s.rhi;
        if (!rhi) return false;
        *has = *reinterpret_cast<void* const*>(rhi + g_s.agsOffset) != nullptr;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

}  // namespace

bool InstallGpuPassMarkers(int mode, const wchar_t* ctlPath)
{
    (void)ctlPath;
    if (g_installed) return true;
    if (!mode) return false;
    const GameModule& game = Game();
    const char* why = "";
    Sites s;
    if (!Discover(game, &s, &why)) { Log("[gpucrash] GpuPassMarkers: %s (another game build?): off", why); return false; }
    uint8_t* const mem = AllocNearGame(32);
    if (!mem) { Log("[gpucrash] GpuPassMarkers: no memory near the game's code: off"); return false; }
    g_s = s;
    g_push = reinterpret_cast<PushFn>(s.push);
    g_pop = reinterpret_cast<PopFn>(s.pop);
    x64::Emitter em(mem, 32);
    em.jmpAbs(reinterpret_cast<void*>(&PushHook)).alignCC(16).jmpAbs(reinterpret_cast<void*>(&PopHook));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(mem, 32, "gpucrash")) {
        Log("[gpucrash] GpuPassMarkers: could not make stubs executable: off");
        return false;
    }
    if (!util::FitsRel32(s.pushCall + 5, mem) || !util::FitsRel32(s.popCall + 5, mem + 16)) {
        FreeOwnCode(mem);
        Log("[gpucrash] GpuPassMarkers: stub out of reach: off");
        return false;
    }
    const auto relPush = static_cast<int32_t>(mem - (s.pushCall + 5));
    const auto relPop = static_cast<int32_t>((mem + 16) - (s.popCall + 5));
    const rollback::PatchSite sites[2] = {
        rollback::PatchSite::MakeCode(s.pushCall + 1, &relPush, 4),
        rollback::PatchSite::MakeCode(s.popCall + 1, &relPop, 4),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        sites, mem, {}, CurrentLoadStage() == LoadStage::Late, "gpucrash");
    if (!outcome.applied) {
        Log("[gpucrash] GpuPassMarkers: could not patch the %s call: off", outcome.failedSite == 0 ? "push" : "pop");
        return false;
    }
    g_installed = true;
    Log("[gpucrash] GpuPassMarkers installed: D3D12.EmitRgpFrameMarkers exe+0x%X (now %d), AGS push call exe+0x%X -> exe+0x%X, pop "
        "call exe+0x%X -> exe+0x%X, AGS context at GD3D12RHI(exe+0x%X)+0x%X; markers start once the game's GPU is in use",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(s.emit) - game.base), *s.emit,
        static_cast<unsigned>(s.pushCall - game.base), static_cast<unsigned>(s.push - game.base),
        static_cast<unsigned>(s.popCall - game.base), static_cast<unsigned>(s.pop - game.base),
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(s.rhi) - game.base), s.agsOffset);
    return true;
}

void GpuPassMarkersTick(int mode, bool deviceReady)
{
    if (!g_installed || !deviceReady) return;
    if (mode < 0 || mode > 3) mode = 0;
    if (!g_checkedAgs) {
        if (!ReadAgsContext(&g_hasAgs)) return;
        g_checkedAgs = true;
        g_playerSet = *g_s.emit != 0;
        if (!g_hasAgs)
            Log("[gpucrash] GpuPassMarkers: no AMD AGS context (not an AMD GPU): the engine sends no markers here, nothing changes");
        else if (g_playerSet)
            Log("[gpucrash] GpuPassMarkers: D3D12.EmitRgpFrameMarkers is already %d (Engine.ini): left as it is, AMD markers kept", *g_s.emit);
    }
    if (!g_hasAgs || mode == g_applied) return;
    g_mode.store(g_playerSet ? (mode | 2) : mode, std::memory_order_relaxed);
    if (!g_playerSet) *g_s.emit = mode ? 1 : 0;
    Log("[gpucrash] GpuPassMarkers %d: %s", mode,
        mode == 0 ? "off (the engine's events go nowhere, as in the game)"
        : mode == 1 ? "render pass names in DRED (the GPU crash report names the pass where the GPU stopped)"
        : mode == 2 ? "AMD markers (Radeon GPU Detective / GPU Profiler see the pass names)"
                    : "pass names in DRED and AMD markers");
    g_applied = mode;
}

int GpuPassMarkersMode() { return g_installed ? g_applied : -1; }
void LogGpuPassMarkersStats() {}

#ifdef OPF_SELFTEST
UINT GpuPassMarkersTestEncode(uint64_t* out, size_t words, const char* name, bool marker) { return EncodePix3(out, words, name, marker); }

bool GpuPassMarkersTestDiscover(const GameModule& game, uint32_t* emitRva, uint32_t* pushRva, uint32_t* popRva)
{
    Sites s;
    const char* why = "";
    if (!Discover(game, &s, &why)) return false;
    *emitRva = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(s.emit) - game.base);
    *pushRva = static_cast<uint32_t>(s.pushCall - game.base);
    *popRva = static_cast<uint32_t>(s.popCall - game.base);
    return true;
}

int GpuPassMarkersTestHooks(int mode, void* fakePush, void* fakePop, void* list, const char* name)
{
    const PushFn p = g_push; const PopFn q = g_pop; const int m = g_mode.load();
    g_push = reinterpret_cast<PushFn>(fakePush); g_pop = reinterpret_cast<PopFn>(fakePop); g_mode = mode;
    const int r = PushHook(nullptr, static_cast<ID3D12GraphicsCommandList*>(list), name) +
                  PopHook(nullptr, static_cast<ID3D12GraphicsCommandList*>(list));
    g_push = p; g_pop = q; g_mode = m;
    return r;
}
#endif

}  // namespace opf
