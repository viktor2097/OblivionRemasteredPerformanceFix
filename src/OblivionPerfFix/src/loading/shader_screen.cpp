// ShaderScreenAfterDriverChange: brings back the game's first-launch shader precompile screen after a GPU or driver change.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <dxgi1_4.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>

namespace opf {
namespace {

using ExistsFn = bool (*)(const void* slotName, int32_t userIndex);

constexpr const char* kCallSite =
    "48 8D 15 ?? ?? ?? ?? 48 8D 4C 24 20 E8 ?? ?? ?? ?? 33 D2 48 8D 4C 24 20 E8 ?? ?? ?? ?? 48 8B 4C 24 20 84 C0 0F 94 C0 "
    "88 87 89 00 00 00";
constexpr size_t kNameLea = 0, kExistsCall = 24;
constexpr const char* kExistsEntry =
    "48 89 5C 24 08 57 48 83 EC 20 8B FA 48 8B D9 E8 ?? ?? ?? ?? 48 8B C8 4C 8B 00 41 FF 50 40 48 85 C0 74 ?? 83 7B 08 00 "
    "4C 8B 00 4D 8B 48 10";
constexpr wchar_t kSlot[] = L"Save_Settings";

uint8_t* g_call = nullptr;
ExistsFn g_original = nullptr;
std::wstring g_recordPath;
int g_decision = -1;
char g_pending[96] = "";
std::atomic<uint32_t> g_gpuVendorId{0};
#ifdef OPF_SELFTEST
uint8_t *g_stub = nullptr, *g_target = nullptr;
bool (*g_testGpu)(char*, size_t) = nullptr;
int g_shownUnrecorded = 0;
#endif

bool CurrentGpu(char* out, size_t size)
{
#ifdef OPF_SELFTEST
    if (g_testGpu) return g_testGpu(out, size);
#endif
    HMODULE dxgi = GetModuleHandleW(L"dxgi.dll");
    if (!dxgi) dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dxgi) return false;
    auto create = reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
    IDXGIFactory1* factory = nullptr;
    if (!create || FAILED(create(IID_PPV_ARGS(&factory))) || !factory) return false;
    bool found = false;
    SIZE_T best = 0;
    IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        LARGE_INTEGER umd{};
        if (SUCCEEDED(a->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && desc.DedicatedVideoMemory > best &&
            SUCCEEDED(a->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd))) {
            best = desc.DedicatedVideoMemory;
            g_gpuVendorId.store(desc.VendorId, std::memory_order_relaxed);
            snprintf(out, size, "%04X %04X %08X %02X %u.%u.%u.%u", desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision,
                     static_cast<unsigned>(HIWORD(umd.HighPart)), static_cast<unsigned>(LOWORD(umd.HighPart)),
                     static_cast<unsigned>(HIWORD(umd.LowPart)), static_cast<unsigned>(LOWORD(umd.LowPart)));
            found = true;
        }
        a->Release();
    }
    factory->Release();
    return found;
}

bool ReadRecord(char* out, size_t size, int* shown = nullptr, char* shownGpu = nullptr, size_t shownSize = 0)
{
    if (shown) *shown = 0;
    if (shownGpu && shownSize) shownGpu[0] = 0;
    FILE* f = nullptr;
    if (_wfopen_s(&f, g_recordPath.c_str(), L"rb") != 0 || !f) return false;
    char buf[256];
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    const size_t eol = strcspn(buf, "\r\n");
    const size_t len = eol < size - 1 ? eol : size - 1;
    memcpy(out, buf, len);
    out[len] = 0;
    for (size_t i = len; i > 0 && out[i - 1] == ' '; --i) out[i - 1] = 0;
    const char* rest = buf + eol;
    while (*rest == '\r' || *rest == '\n') ++rest;
    int count = 0;
    char gpu[96] = "";
    if (shown && shownGpu && sscanf_s(rest, "shown %d %95[^\r\n]", &count, gpu, static_cast<unsigned>(sizeof gpu)) == 2 && count > 0) {
        *shown = count;
        snprintf(shownGpu, shownSize, "%s", gpu);
    }
    return out[0] != 0;
}

bool WriteRecord(const char* gpu, int shownCount = 0, const char* shownGpu = nullptr)
{
    FILE* f = nullptr;
    if (_wfopen_s(&f, g_recordPath.c_str(), L"wb") != 0 || !f) return false;
    bool ok = fprintf(f, "%s\r\n", gpu) > 0;
    if (ok && shownCount > 0 && shownGpu) ok = fprintf(f, "shown %d %s\r\n", shownCount, shownGpu) > 0;
    return fclose(f) == 0 && ok;
}

bool ExistsWrapper(const void* slotName, int32_t userIndex)
{
    const bool exists = g_original(slotName, userIndex);
    if (g_decision != -1) return g_decision == 1 ? false : exists;
    g_decision = 0;
    char now[96] = "", before[96] = "", shownGpu[96] = "";
    int shown = 0;
    if (!exists) {
        Log("[shaderscreen] no settings save yet: the game's first launch shows its shader screen anyway");
        if (CurrentGpu(now, sizeof now)) WriteRecord(now);
        return exists;
    }
    if (!CurrentGpu(now, sizeof now)) {
        Log("[shaderscreen] the graphics card could not be read (DXGI): start-up as the game decides");
        return exists;
    }
    if (!ReadRecord(before, sizeof before, &shown, shownGpu, sizeof shownGpu)) {
        const bool ok = WriteRecord(now);
        Log("[shaderscreen] graphics card and driver recorded (%s)%s; the shader screen returns after the next change", now,
            ok ? "" : " - writing OblivionPerfFix-gpu.txt failed");
        return exists;
    }
    if (strcmp(before, now) == 0) {
        Log("[shaderscreen] graphics card and driver unchanged (%s): start-up as usual", now);
        return exists;
    }
    const int already = strcmp(shownGpu, now) == 0 ? shown : 0;
    if (already >= 2) {
        const bool ok = WriteRecord(now);
        Log("[shaderscreen] graphics card or driver changed (%s -> %s), but the shader screen was already shown twice for it "
            "without the precompile's end being recorded: start-up as the game decides; %s", before, now,
            ok ? "the card is recorded now" : "writing OblivionPerfFix-gpu.txt failed");
#ifdef OPF_SELFTEST
        g_shownUnrecorded = already;
#endif
        return exists;
    }
    if (!WriteRecord(before, already + 1, now)) {
        Log("[shaderscreen] graphics card or driver changed (%s -> %s), but OblivionPerfFix-gpu.txt cannot be written: "
            "start-up as the game decides (the shader screen would come back at every start)", before, now);
#ifdef OPF_SELFTEST
        g_shownUnrecorded = -1;
#endif
        return exists;
    }
#ifdef OPF_SELFTEST
    g_shownUnrecorded = already + 1;
#endif
    g_decision = 1;
    PsoPrecompileInfoOut pso{};
    const bool deferred = PsoPrecompileInfo(&pso);
    const bool ok = deferred || WriteRecord(now);
    if (deferred) { snprintf(g_pending, sizeof g_pending, "%s", now); SetPsoPrecompileScreenHold(true); }
    Log("[shaderscreen] graphics card or driver changed (%s -> %s): the game's shader screen is shown at this start-up%s", before,
        now, deferred ? "; recorded once the precompile has finished"
                      : ok ? "" : " (writing OblivionPerfFix-gpu.txt failed: it will show again next time)");
    return false;
}

}  // namespace

void ShaderScreenPrecompileFinished()
{
    if (!g_pending[0]) return;
    const bool ok = WriteRecord(g_pending);
    Log("[shaderscreen] the precompile has finished: %s recorded%s", g_pending, ok ? "" : " - writing OblivionPerfFix-gpu.txt failed");
    g_pending[0] = 0;
}

bool ApplyShaderScreenAfterDriverChange(bool beforeGameCode, const wchar_t* dir)
{
    if (g_call) return true;
    if (!beforeGameCode) { Log("[shaderscreen] can only be installed at start-up (loaded late here), not installed"); return false; }
    if (!dir) return false;
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kCallSite));
    uint8_t* site = nullptr;
    int named = 0;
    for (uint8_t* p : hits) {
        const auto* const name = reinterpret_cast<const wchar_t*>(RipTarget(p + kNameLea, 3, 7));
        if (!game.rdata.Contains(name) || wcscmp(name, kSlot) != 0) continue;
        site = p;
        ++named;
    }
    if (named != 1) {
        Log("[shaderscreen] the start-up's Save_Settings check not found (%zu matches, %d with the name): "
            "ShaderScreenAfterDriverChange not installed", hits.size(), named);
        return false;
    }
    uint8_t* const call = site + kExistsCall;
    uint8_t* const target = pat::FollowCall(call);
    if (!target || !game.text.Contains(target) || !MatchesAt(target, ParsePattern(kExistsEntry))) {
        Log("[shaderscreen] the call at exe+0x%llX does not go to the expected DoesSaveGameExist: ShaderScreenAfterDriverChange not "
            "installed", static_cast<unsigned long long>(call - game.base));
        return false;
    }
    uint8_t* const region = AllocNearGame(0x1000);
    if (!region) { Log("[shaderscreen] no free memory near the game's code for the call stub: ShaderScreenAfterDriverChange not installed"); return false; }
    const int64_t rel = region - (call + 5);
    if (!util::FitsRel32(rel)) { FreeOwnCode(region); Log("[shaderscreen] call stub out of reach: ShaderScreenAfterDriverChange not installed"); return false; }
    x64::Emitter(region, 0x1000).jmpAbs(reinterpret_cast<const void*>(&ExistsWrapper));
    if (!rollback::SealExecMemoryOrFree(region, 0x1000, "shaderscreen", {}, nullptr, region, 14)) {
        Log("[shaderscreen] could not make call stub executable: ShaderScreenAfterDriverChange not installed");
        return false;
    }
    g_original = reinterpret_cast<ExistsFn>(target);
    g_recordPath = std::wstring(dir) + L"\\OblivionPerfFix-gpu.txt";
    const int32_t rel32 = static_cast<int32_t>(rel);
    const rollback::PatchSite patchSite = rollback::PatchSite::MakeCode(call + 1, &rel32, 4);
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&patchSite, 1), region, {}, CurrentLoadStage() == LoadStage::Late, "shaderscreen");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) g_original = nullptr;
        Log("[shaderscreen] writing the call at exe+0x%llX failed: ShaderScreenAfterDriverChange not installed",
            static_cast<unsigned long long>(call - game.base));
        return false;
    }
    g_call = call;
#ifdef OPF_SELFTEST
    g_target = target;
    g_stub = region;
#endif
    Log("[shaderscreen] the start-up's Save_Settings check (DoesSaveGameExist exe+0x%llX, called at exe+0x%llX) goes through "
        "ShaderScreenAfterDriverChange",
        static_cast<unsigned long long>(target - game.base), static_cast<unsigned long long>(call - game.base));
    return true;
}

uint32_t ShaderScreenGpuVendorId() { return g_gpuVendorId.load(std::memory_order_relaxed); }

#ifdef OPF_SELFTEST
bool ShaderScreenInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook)
{
    if (!g_call) return false;
    *call = g_call;
    *original = reinterpret_cast<uint8_t*>(g_original);
    *stub = g_stub;
    *hook = reinterpret_cast<void*>(&ExistsWrapper);
    return true;
}

void ShaderScreenTestSetup(void* original, bool (*gpu)(char*, size_t), const wchar_t* recordPath)
{
    g_original = reinterpret_cast<ExistsFn>(original ? original : g_target);
    g_testGpu = gpu;
    if (recordPath) g_recordPath = recordPath;
    g_decision = -1;
    g_shownUnrecorded = 0;
    g_pending[0] = 0;
    g_gpuVendorId.store(0, std::memory_order_relaxed);
}

int ShaderScreenShownUnrecorded() { return g_shownUnrecorded; }
#endif

}  // namespace opf
