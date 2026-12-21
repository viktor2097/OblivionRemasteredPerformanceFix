// FrameGenAsyncCompute: sets r.FidelityFX.FI.AllowAsyncWorkloads=1 at registration so FSR 3 frame generation
// runs on the async compute queue instead of serializing on the graphics queue. Engine.ini overrides still win.
#include "common.h"
#include "pattern.h"

#include <atomic>

namespace opf {
namespace {

constexpr wchar_t kName[] = L"r.FidelityFX.FI.AllowAsyncWorkloads";
// From lea rdx,[name]: call [rax+18h]; mov rdx,rax; lea rcx,[auto]; call ctor; mov rcx,[auto+8]; ... mov [auto+10h],rax
constexpr char kRegister[] =
    "48 8D 15 ?? ?? ?? ?? FF 50 18 48 8B D0 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? 48 8D 05 ?? ?? ?? ?? "
    "48 89 05 ?? ?? ?? ?? 48 8B 01 FF 50 58 48 8D 0D ?? ?? ?? ?? 48 89 05 ?? ?? ?? ??";
constexpr size_t kAutoLea = 13, kCvarLoad = 25, kDataStore = 59;
constexpr char kDefaultAndFlags[] = "45 33 C0 C7 44 24 20 04 00 00 00";  // xor r8d,r8d; mov dword [rsp+20h],4 (ECVF_ReadOnly)
constexpr DWORD kPollMs = 1;
constexpr unsigned kMaxWaitMs = 120000;

int32_t* volatile* g_slot = nullptr;  // TConsoleVariableData<int32>*
std::atomic<int> g_state{0};          // 0 not set yet, 1 set, 2 left alone

bool FrameGenLibraryLoaded() { return GetModuleHandleW(L"amd_fidelityfx_dx12.dll") != nullptr; }

DWORD WINAPI SetWhenRegistered(LPVOID)
{
    const ULONGLONG start = GetTickCount64();
    for (;;) {
        const auto waited = static_cast<unsigned>(GetTickCount64() - start);
        if (waited >= kMaxWaitMs) break;
        if (int32_t* const value = *g_slot) {
            if (FrameGenLibraryLoaded()) {
                g_state = 2;
                Log("[fgasync] r.FidelityFX.FI.AllowAsyncWorkloads registered after AMD's FidelityFX library was loaded: "
                    "left as it is (%d)", value[0]);
                return 0;
            }
            InterlockedExchange(reinterpret_cast<volatile LONG*>(&value[0]), 1);
            InterlockedExchange(reinterpret_cast<volatile LONG*>(&value[1]), 1);
            g_state = 1;
            Log("[fgasync] r.FidelityFX.FI.AllowAsyncWorkloads set to 1 at its registration (%u ms after this DLL started): "
                "frame generation's GPU work runs on its own queue", waited);
            return 0;
        }
        Sleep(kPollMs);
    }
    Log("[fgasync] r.FidelityFX.FI.AllowAsyncWorkloads was not registered within %u s: not changed", kMaxWaitMs / 1000);
    return 0;
}

}  // namespace

bool FindFrameGenAsyncCompute()
{
    if (g_slot) return true;
    const GameModule& game = Game();
    const uint8_t* const name = pat::FindWideString(game.rdata, kName);
    const Section rest{const_cast<uint8_t*>(name ? name + 2 : game.rdata.end), game.rdata.end};
    if (!name || pat::FindWideString(rest, kName) != nullptr) {
        Log("[fgasync] the name r.FidelityFX.FI.AllowAsyncWorkloads not found (once) in the game: FrameGenAsyncCompute unavailable");
        return false;
    }
    const Pattern reg = ParsePattern(kRegister), pre = ParsePattern(kDefaultAndFlags);
    uint8_t* site = nullptr;
    int n = 0;
    for (uint8_t* p : FindAll(game.text, reg)) {
        if (RipTarget(p, 3, 7) != name) continue;
        site = p;
        ++n;
    }
    if (n != 1) {
        Log("[fgasync] its registration found %d times (expected once): FrameGenAsyncCompute unavailable", n);
        return false;
    }
    if (!MatchesAt(site - pre.size(), pre)) {
        Log("[fgasync] its registration does not have default 0 and the read-only flag: FrameGenAsyncCompute unavailable");
        return false;
    }
    uint8_t* const autoVar = RipTarget(site + kAutoLea, 3, 7);
    uint8_t* const cvarSlot = RipTarget(site + kCvarLoad, 3, 7);
    uint8_t* const dataSlot = RipTarget(site + kDataStore, 3, 7);
    if (cvarSlot != autoVar + 8 || dataSlot != autoVar + 0x10 || !game.data.Contains(dataSlot) ||
        (reinterpret_cast<uintptr_t>(dataSlot) & 7) != 0) {
        Log("[fgasync] its value pointer is not where expected: FrameGenAsyncCompute unavailable");
        return false;
    }
    g_slot = reinterpret_cast<int32_t* volatile*>(dataSlot);
    Log("[fgasync] r.FidelityFX.FI.AllowAsyncWorkloads registered at exe+0x%X, value pointer at exe+0x%X",
        static_cast<unsigned>(site - game.base), static_cast<unsigned>(dataSlot - game.base));
    return true;
}

bool ApplyFrameGenAsyncCompute(bool beforeGameCode)
{
    if (!FindFrameGenAsyncCompute()) return false;
    if (int32_t* const value = *g_slot) {
        if (!beforeGameCode || FrameGenLibraryLoaded()) {
            g_state = 2;
            Log("[fgasync] loaded after the game's start-up: r.FidelityFX.FI.AllowAsyncWorkloads left as it is (%d)", value[0]);
            return false;
        }
    }
    if (HANDLE t = CreateThread(nullptr, 0, SetWhenRegistered, nullptr, 0, nullptr)) {
        CloseHandle(t);
        return true;
    }
    Log("[fgasync] no thread: FrameGenAsyncCompute not applied");
    return false;
}

void LogFrameGenAsyncComputeState()
{
    if (!g_slot || g_state.load() != 1) return;
    static bool reported = false;
    if (reported) return;
    if (int32_t* const value = *g_slot) {
        reported = true;
        if (value[0] != 1)
            Log("[fgasync] r.FidelityFX.FI.AllowAsyncWorkloads is %d now: set by the game's or the player's config after the fix", value[0]);
    }
}

#ifdef OPF_SELFTEST
int32_t* FrameGenAsyncComputeValueForTest() { return g_slot ? *g_slot : nullptr; }
#endif

}  // namespace opf
