// FrameGenCameraInfo (off by default): attaches ffxDispatchDescFrameGenerationPrepareCameraInfo to FSR's prepare
// dispatch for AMD ML frame generation (FSR 3.1.4+ / SDK 2.x), and counts ffxDispatch prepare calls via export hook.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace opf {
namespace {

constexpr char kSite[] =
    "33 C0 0F 11 85 ?? ?? ?? ?? 48 89 85 ?? ?? ?? ?? 0F 11 85 ?? ?? ?? ?? 89 85 ?? ?? ?? ?? 4C 89 65 ?? 44 89 65 ?? "
    "48 C7 85 ?? ?? ?? ?? 04 00 02 00";
constexpr size_t kPNextStore = 9, kTypeStore = 37, kStoreLen = 7, kScaleSearch = 0x100;
constexpr char kScaleRead[] = "F3 41 0F 5E 82";  // divss xmm0,[r10+WorldToMetersScale]

// UE 5.3 FSceneView offsets relative to WorldToMetersScale
constexpr uint32_t kLocationBeforeScale = 0x68, kMatricesBeforeLocation = 0x7E0;
constexpr uint32_t kViewMatrix = 3 * 0x80, kInvViewMatrix = 4 * 0x80, kViewOrigin = 15 * 0x80 + 0x18;
constexpr uint64_t kTypePrepare = 0x00020004, kTypeCameraInfo = 0x0002000A;

struct ApiHeader {
    uint64_t type;
    ApiHeader* pNext;
};
struct CameraInfoDesc {
    ApiHeader header;
    float position[3], up[3], right[3], forward[3];
};
static_assert(sizeof(CameraInfoDesc) == 0x40);

constexpr uint32_t kRing = 64;
alignas(64) CameraInfoDesc g_ring[kRing];
std::atomic<uint32_t> g_next{0}, g_lastSeq{0};
float g_lastPos[3], g_lastFwd[3];
std::atomic<uint64_t> g_lastTick{0};

struct Layout { uint32_t matrices = 0, location = 0, scale = 0; } g_layout;
uint8_t* g_site = nullptr;
uint8_t* g_stub = nullptr;
int32_t g_descDisp = 0;
std::atomic<bool> g_on{false};
std::atomic<uint64_t> s_attached{0}, s_rejected{0};
std::atomic<bool> s_firstLogged{false}, s_rejectLogged{false};
uint64_t s_attachedLogged = 0, s_rejectedLogged = 0;

// Stub called from prepare desc's pNext store: replays original mov [rbp+desc+8],rax, saves volatile GPRs/XMM0-5/flags,
// calls AttachCamera(r10, rbp+desc), restores and returns.
constexpr uint8_t kStubCode[] = {
    0x48, 0x89, 0x85, 0, 0, 0, 0,                    // mov [rbp+desc+8],rax
    0x9C, 0x50, 0x51, 0x52,                          // pushfq; push rax/rcx/rdx
    0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,  // push r8..r11
    0x53, 0x48, 0x89, 0xE3, 0x48, 0x83, 0xE4, 0xF0,  // push rbx; mov rbx,rsp; and rsp,-16
    0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00,        // sub rsp,80h
    0x0F, 0x29, 0x44, 0x24, 0x20, 0x0F, 0x29, 0x4C, 0x24, 0x30,
    0x0F, 0x29, 0x54, 0x24, 0x40, 0x0F, 0x29, 0x5C, 0x24, 0x50,
    0x0F, 0x29, 0x64, 0x24, 0x60, 0x0F, 0x29, 0x6C, 0x24, 0x70,
    0x4C, 0x89, 0xD1,                                // mov rcx,r10
    0x48, 0x8D, 0x95, 0, 0, 0, 0,                    // lea rdx,[rbp+desc]
    0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,              // mov rax,AttachCamera
    0xFF, 0xD0,                                      // call rax
    0x0F, 0x28, 0x44, 0x24, 0x20, 0x0F, 0x28, 0x4C, 0x24, 0x30,
    0x0F, 0x28, 0x54, 0x24, 0x40, 0x0F, 0x28, 0x5C, 0x24, 0x50,
    0x0F, 0x28, 0x64, 0x24, 0x60, 0x0F, 0x28, 0x6C, 0x24, 0x70,
    0x48, 0x89, 0xDC, 0x5B,                          // mov rsp,rbx; pop rbx
    0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58,  // pop r11..r8
    0x5A, 0x59, 0x58, 0x9D, 0xC3,                    // pop rdx/rcx/rax; popfq; ret
};
constexpr size_t kStubStoreDisp = 3, kStubLeaDisp = 70, kStubFn = 76, kStubSize = 160;
static_assert(sizeof(kStubCode) <= kStubSize);
static_assert(kStubCode[kStubStoreDisp - 1] == 0x85 && kStubCode[kStubLeaDisp - 1] == 0x95 &&
              kStubCode[kStubFn - 1] == 0xB8 && kStubCode[kStubFn + 8] == 0xFF);

const double* Matrix(const uint8_t* view, uint32_t offset) { return reinterpret_cast<const double*>(view + offset); }
bool Near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

bool ReadCamera(const uint8_t* view, CameraInfoDesc* out)
{
    const Layout& L = g_layout;
    const double* const v = Matrix(view, L.matrices + kViewMatrix);
    const double* const inv = Matrix(view, L.matrices + kInvViewMatrix);
    const double* const origin = Matrix(view, L.matrices + kViewOrigin);
    const double* const location = Matrix(view, L.location);
    const float scale = util::ReadUnaligned<float>(view + L.scale);
    for (int i = 0; i < 16; ++i)
        if (!std::isfinite(v[i]) || !std::isfinite(inv[i])) return false;
    if (!(scale > 0.f) || !std::isfinite(scale)) return false;
    if (!Near(v[3], 0, 1e-9) || !Near(v[7], 0, 1e-9) || !Near(v[11], 0, 1e-9) || !Near(v[15], 1, 1e-9)) return false;
    double col[3][3];
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) col[c][r] = v[r * 4 + c];
    for (int a = 0; a < 3; ++a) {
        if (!Near(col[a][0] * col[a][0] + col[a][1] * col[a][1] + col[a][2] * col[a][2], 1, 1e-4)) return false;
        for (int b = a + 1; b < 3; ++b)
            if (!Near(col[a][0] * col[b][0] + col[a][1] * col[b][1] + col[a][2] * col[b][2], 0, 1e-4)) return false;
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            if (!Near(inv[r * 4 + c], v[c * 4 + r], 1e-4)) return false;
    const double tol = 1.0 + 1e-6 * (std::fabs(location[0]) + std::fabs(location[1]) + std::fabs(location[2]));
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(location[i]) || !Near(inv[12 + i], origin[i], tol) || !Near(origin[i], location[i], tol)) return false;
        out->position[i] = static_cast<float>(location[i]);
        out->right[i] = static_cast<float>(col[0][i]);
        out->up[i] = static_cast<float>(col[1][i]);
        out->forward[i] = static_cast<float>(col[2][i]);
    }
    return true;
}

void AttachCamera(const uint8_t* view, uint8_t* desc)
{
    if (!g_on.load(std::memory_order_relaxed) || !view) return;
    CameraInfoDesc cam{};
    if (!ReadCamera(view, &cam)) {
        const uint64_t n = s_rejected.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 600 && s_attached.load(std::memory_order_relaxed) == 0 && !s_rejectLogged.exchange(true))
            Log("[fgcam] the first 600 views did not look like the expected camera layout: no camera info sent (the game's "
                "own behaviour); FrameGenCameraInfo does nothing on this build");
        return;
    }
    g_lastSeq.fetch_add(1, std::memory_order_acq_rel);
    for (int i = 0; i < 3; ++i) {
        g_lastPos[i] = cam.position[i];
        g_lastFwd[i] = cam.forward[i];
    }
    g_lastSeq.fetch_add(1, std::memory_order_acq_rel);
    g_lastTick.store(GetTickCount64(), std::memory_order_relaxed);
    CameraInfoDesc& slot = g_ring[g_next.fetch_add(1, std::memory_order_relaxed) % kRing];
    cam.header.type = kTypeCameraInfo;
    cam.header.pNext = nullptr;
    slot = cam;
    reinterpret_cast<ApiHeader*>(desc)->pNext = &slot.header;
    s_attached.fetch_add(1, std::memory_order_relaxed);
    if (!s_firstLogged.exchange(true))
        Log("[fgcam] first camera info linked to frame generation: position (%.0f, %.0f, %.0f), forward (%.3f, %.3f, %.3f), "
            "up (%.3f, %.3f, %.3f)", cam.position[0], cam.position[1], cam.position[2], cam.forward[0], cam.forward[1],
            cam.forward[2], cam.up[0], cam.up[1], cam.up[2]);
}

using DispatchFn = int32_t (*)(void* context, const ApiHeader* desc);
std::atomic<DispatchFn> g_dispatch{nullptr};
uint8_t* g_library = nullptr;
std::atomic<uint64_t> s_prepares{0}, s_withCamera{0}, s_withOurs{0};
uint64_t s_preparesLogged = 0;
std::atomic<bool> s_libraryLogged{false};

bool InRing(const ApiHeader* h)
{
    const auto* p = reinterpret_cast<const uint8_t*>(h);
    const auto* begin = reinterpret_cast<const uint8_t*>(g_ring);
    return p >= begin && p < begin + sizeof g_ring;
}

int32_t DispatchCounter(void* context, const ApiHeader* desc)
{
    if (desc && desc->type == kTypePrepare) {
        s_prepares.fetch_add(1, std::memory_order_relaxed);
        int depth = 0;
        for (const ApiHeader* h = desc->pNext; h && depth < 8; h = h->pNext, ++depth) {
            if (h->type != kTypeCameraInfo) continue;
            s_withCamera.fetch_add(1, std::memory_order_relaxed);
            if (InRing(h)) s_withOurs.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (!s_libraryLogged.exchange(true)) {
            const FsrLibraryInfo lib = DescribeFsrLibrary(g_library);
            const char* what = "its provider gets the camera desc; whether it reads it depends on the provider";
            if (lib.kind == FsrLibrary::Game310) what = "the game's FSR 3.1.0 frame generation ignores it";
            else if (lib.kind == FsrLibrary::Sdk2) what = "its ML frame generation (amd_fidelityfx_framegeneration_dx12.dll) reads it";
            else if (lib.kind == FsrLibrary::Sdk114)
                what = "the library passes it to the provider: a driver ML frame generation (Adrenalin) reads it, the DLL's own "
                       "3.1.4 one ignores it; [fgpace] names the provider";
            Log("[fgcam] first frame generation prepare call reached amd_fidelityfx_dx12.dll, %s (%s)", lib.name, what);
        }
    }
    return g_dispatch.load(std::memory_order_relaxed)(context, desc);
}

uint32_t* ExportSlot(uint8_t* base, const char* name)
{
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!dir.VirtualAddress || !dir.Size) return nullptr;
    const auto* ex = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + dir.VirtualAddress);
    const auto* names = reinterpret_cast<const uint32_t*>(base + ex->AddressOfNames);
    const auto* ordinals = reinterpret_cast<const uint16_t*>(base + ex->AddressOfNameOrdinals);
    auto* functions = reinterpret_cast<uint32_t*>(base + ex->AddressOfFunctions);
    for (DWORD i = 0; i < ex->NumberOfNames; ++i) {
        if (strcmp(reinterpret_cast<const char*>(base + names[i]), name) != 0) continue;
        if (ordinals[i] >= ex->NumberOfFunctions) return nullptr;
        uint32_t* slot = &functions[ordinals[i]];
        if (*slot >= dir.VirtualAddress && *slot < dir.VirtualAddress + dir.Size) return nullptr;
        return slot;
    }
    return nullptr;
}

bool HookDispatch(uint8_t* base, uint32_t sizeOfImage)
{
    uint32_t* const slot = ExportSlot(base, "ffxDispatch");
    if (!slot) {
        Log("[fgcam] amd_fidelityfx_dx12.dll has no ffxDispatch export: calls not counted");
        return false;
    }
    uint8_t* const stub = AllocNear(base, sizeOfImage, 16);
    if (!stub || stub <= base || static_cast<uint64_t>(stub - base) > 0xFFFFFFF0ull) {
        if (stub) FreeOwnCode(stub);
        Log("[fgcam] no memory above amd_fidelityfx_dx12.dll for the counter: calls not counted");
        return false;
    }
    x64::Emitter em(stub, 16);
    em.jmpAbs(reinterpret_cast<void*>(&DispatchCounter));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(stub, 16, "fgcam")) return false;
    g_dispatch = reinterpret_cast<DispatchFn>(base + *slot);
    const auto rva = static_cast<uint32_t>(stub - base);
    DWORD old = 0;
    if (!VirtualProtect(slot, sizeof *slot, PAGE_READWRITE, &old)) {
        FreeOwnCode(stub);
        g_dispatch.store(nullptr, std::memory_order_release);
        return false;
    }
    InterlockedExchange(reinterpret_cast<volatile LONG*>(slot), static_cast<LONG>(rva));
    if (!VirtualProtect(slot, sizeof *slot, old, &old)) {
        g_library = base;
        Log("[fgcam] could not restore export slot protection for ffxDispatch (error %lu)", GetLastError());
        return false;
    }
    g_library = base;
    Log("[fgcam] amd_fidelityfx_dx12.dll ffxDispatch (+0x%X) counted through +0x%X",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(g_dispatch.load()) - base), rva);
    return true;
}

struct UnicodeStr { USHORT Length, MaximumLength; PWSTR Buffer; };
struct DllNotificationData { ULONG Flags; const UnicodeStr* FullDllName; const UnicodeStr* BaseDllName; PVOID DllBase; ULONG SizeOfImage; };
using DllNotificationFn = VOID(CALLBACK*)(ULONG reason, const DllNotificationData* data, PVOID context);
using RegisterFn = LONG(NTAPI*)(ULONG flags, DllNotificationFn callback, PVOID context, PVOID* cookie);
constexpr ULONG kReasonLoaded = 1;
constexpr wchar_t kLibrary[] = L"amd_fidelityfx_dx12.dll";
PVOID g_cookie = nullptr;

VOID CALLBACK OnDllLoaded(ULONG reason, const DllNotificationData* data, PVOID)
{
    if (reason != kReasonLoaded || !data || !data->BaseDllName || g_library) return;
    const UnicodeStr& n = *data->BaseDllName;
    if (n.Length != (std::size(kLibrary) - 1) * sizeof(wchar_t) || _wcsnicmp(n.Buffer, kLibrary, std::size(kLibrary) - 1) != 0) return;
    HookDispatch(static_cast<uint8_t*>(data->DllBase), data->SizeOfImage);
}

bool Fail(const char* why)
{
    Log("[fgcam] frame generation camera info not installed: %s", why);
    return false;
}

}  // namespace

bool FindFrameGenCameraSite()
{
    if (g_site) return true;
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kSite));
    if (hits.size() != 1) {
        char why[96];
        snprintf(why, sizeof why, "the prepare desc's code found %zu times (expected once)", hits.size());
        return Fail(why);
    }
    uint8_t* const site = hits[0];
    const int32_t pNextDisp = util::ReadUnaligned<int32_t>(site + kPNextStore + 3);
    const int32_t typeDisp = util::ReadUnaligned<int32_t>(site + kTypeStore + 3);
    if (pNextDisp != typeDisp + 8) return Fail("the pNext store is not next to the type store");
    const Pattern scaleRead = ParsePattern(kScaleRead);
    uint32_t scale = 0;
    for (uint8_t* p = site + kTypeStore; p < site + kTypeStore + kScaleSearch && p + 9 <= game.text.end; ++p) {
        if (!MatchesAt(p, scaleRead)) continue;
        scale = util::ReadUnaligned<uint32_t>(p + 5);
        break;
    }
    if (scale < kMatricesBeforeLocation + kLocationBeforeScale || scale > 0x4000 || scale % 4 != 0)
        return Fail("View->WorldToMetersScale not read where expected");
    g_layout = {scale - kLocationBeforeScale - kMatricesBeforeLocation, scale - kLocationBeforeScale, scale};
    g_descDisp = typeDisp;
    g_site = site + kPNextStore;
    Log("[fgcam] frame generation prepare desc filled at exe+0x%X ([rbp+0x%X]); view: WorldToMetersScale +0x%X, ViewLocation "
        "+0x%X, ViewMatrices +0x%X", static_cast<unsigned>(g_site - game.base), static_cast<unsigned>(typeDisp), g_layout.scale,
        g_layout.location, g_layout.matrices);
    return true;
}

bool ApplyFrameGenCameraInfo(bool beforeGameCode)
{
    if (g_stub) return true;
    if (!beforeGameCode) return Fail("can only be installed at start-up (loaded late here)");
    if (!FindFrameGenCameraSite()) return false;
    static constexpr uint8_t kExpected[3] = {0x48, 0x89, 0x85};
    if (memcmp(g_site, kExpected, 3) != 0) return Fail("the site was changed by something else");
    uint8_t* const stub = AllocNearGame(kStubSize);
    if (!stub) return Fail("no memory near the game's code for the stub");
    if (!util::FitsRel32(g_site + 5, stub)) {
        FreeOwnCode(stub);
        return Fail("the stub is out of rel32 reach");
    }
    uint8_t code[kStubSize] = {};
    memcpy(code, kStubCode, sizeof kStubCode);
    memcpy(code + kStubStoreDisp, g_site + 3, 4);
    util::WriteUnaligned<int32_t>(code + kStubLeaDisp, g_descDisp);
    util::WriteUnaligned<const void*>(code + kStubFn, reinterpret_cast<const void*>(&AttachCamera));
    memcpy(stub, code, sizeof code);
    if (!rollback::SealExecMemoryOrFree(stub, kStubSize, "fgcam"))
        return Fail("could not make the stub executable");

    uint8_t call[kStoreLen] = {0xE8, 0, 0, 0, 0, 0x66, 0x90};
    util::WriteUnaligned<int32_t>(call + 1, static_cast<int32_t>(stub - (g_site + 5)));
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(g_site, call, sizeof call);
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), stub, {}, /*liveExposed=*/false, "fgcam");
    if (!outcome.applied) return Fail("could not write the call to the stub");

    if (GetModuleHandleW(kLibrary)) {
        Log("[fgcam] amd_fidelityfx_dx12.dll already loaded: its calls are not counted");
    } else if (const auto reg = reinterpret_cast<RegisterFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrRegisterDllNotification"));
               !reg || reg(0, &OnDllLoaded, nullptr, &g_cookie) != 0) {
        Log("[fgcam] no DLL load notification: frame generation calls not counted");
    }

    g_stub = stub;
    g_on = true;
    Log("[fgcam] frame generation camera info installed: the prepare desc's pNext store at exe+0x%X calls the stub",
        static_cast<unsigned>(g_site - Game().base));
    return true;
}

void SetFrameGenCameraInfoEnabled(bool enabled)
{
    if (!g_stub || g_on.load() == enabled) return;
    g_on = enabled;
    Log("[fgcam] frame generation camera info %s", enabled ? "on" : "off (nothing linked, as the game does)");
}

void LogFrameGenCameraInfoStats()
{
    const uint64_t attached = s_attached.load(), rejected = s_rejected.load(), prepares = s_prepares.load();
    if (attached == s_attachedLogged && rejected == s_rejectedLogged && prepares == s_preparesLogged) return;
    Log("[fgcam] camera info linked %llu times, %llu views without a valid camera; AMD's library got %llu prepare calls, %llu "
        "with camera info (%llu of them ours)", static_cast<unsigned long long>(attached), static_cast<unsigned long long>(rejected),
        static_cast<unsigned long long>(prepares), static_cast<unsigned long long>(s_withCamera.load()),
        static_cast<unsigned long long>(s_withOurs.load()));
    s_attachedLogged = attached;
    s_rejectedLogged = rejected;
    s_preparesLogged = prepares;
}

bool FrameGenLastCamera(float pos[3], float fwd[3], uint64_t maxAgeMs)
{
    const uint64_t tick = g_lastTick.load(std::memory_order_relaxed);
    if (!tick || GetTickCount64() - tick > maxAgeMs) return false;
    for (int tries = 0; tries < 4; ++tries) {
        const uint32_t s0 = g_lastSeq.load(std::memory_order_acquire);
        if (s0 & 1) continue;
        for (int i = 0; i < 3; ++i) {
            pos[i] = g_lastPos[i];
            fwd[i] = g_lastFwd[i];
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (g_lastSeq.load(std::memory_order_relaxed) == s0) return true;
    }
    return false;
}

#ifdef OPF_SELFTEST
bool FrameGenCameraInfoTestInfo(FrameGenCameraInfoOut* out)
{
    if (!g_site) return false;
    out->site = g_site;
    out->stub = g_stub;
    out->descDisp = g_descDisp;
    out->scale = g_layout.scale;
    out->location = g_layout.location;
    out->matrices = g_layout.matrices;
    out->attached = s_attached.load();
    out->rejected = s_rejected.load();
    out->prepares = s_prepares.load();
    out->withCamera = s_withCamera.load();
    out->withOurs = s_withOurs.load();
    return true;
}

void FrameGenCameraInfoTestAttach(const void* view, void* desc)
{
    AttachCamera(static_cast<const uint8_t*>(view), static_cast<uint8_t*>(desc));
}

void* FrameGenCameraInfoTestDispatch(void* module, uint32_t sizeOfImage, void* original)
{
    if (!g_library && !HookDispatch(static_cast<uint8_t*>(module), sizeOfImage)) return nullptr;
    return reinterpret_cast<void*>(g_dispatch.exchange(reinterpret_cast<DispatchFn>(original)));
}
#endif

}  // namespace opf
