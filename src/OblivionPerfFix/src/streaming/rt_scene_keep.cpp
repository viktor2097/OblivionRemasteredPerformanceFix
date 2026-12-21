// RtSceneBufferKeep: the ray tracing scene's TLAS buffer keeps its size instead of being re-created smaller, and the three
// buffers FRayTracingScene::Create makes directly are timed (for the stats line).
//
// UE 5.3 FRayTracingScene::Create (RayTracingScene.cpp:88, exe+0x2208A30 in build 19115871) re-creates the TLAS result
// buffer ("FRayTracingScene::SceneBuffer", a committed acceleration-structure buffer, the size rounded up to 16 MiB) when
// the scene needs more than it has, or less than half of it. Riding through the world the instance count goes up and down,
// so the buffer is re-created at the same places every pass. At 4K with the process near its video memory budget, the new
// allocation's residency is the render thread waiting in D3D12 (NtGdiDdDDIWaitForSynchronizationObjectFromCpu: the paging
// fence while video memory makes room) for ~180 ms: a 180-200 ms frame and a second one behind it (measured 2026-10-20,
// docs/research.md). Mode 1 removes the "less than half" re-creation: a buffer that is big enough stays. The TLAS built
// into it is the same (it is built at the start of the buffer it is given; the layers' views use the scene's own offsets),
// so the picture is identical; only the buffer's capacity differs (at most the largest size this session already needed).
// Growth re-creates it as before (see RtSceneBufferGrowToPeak below for the lab variant).
//
// Growth.
//
// RtSceneBufferGrowToPeak (worker s001load 2026-11-25, ported to the public tree by s001port 2026-11-26, S-001; default 0 until the
// release, live; needs RtSceneBufferKeep=1): each world
// change gives the scene a new TLAS buffer from nothing (an Oblivion-plane entry re-creates it at 16 MiB, "was 112"), and the next
// world then grows it in 16 MiB steps again (64 inside the loading screen, then 80, 96, 112 in play 30-60 s later). After a load
// near the video-memory budget each such creation is the render thread waiting 100-155 ms on its own residency step (findings
// s001load: bench c2-ride 154 / 149 / 152 ms, in play 102.5 ms). With the key on, a creation that grows the buffer
// (need above the last created size) WHILE A LOADING SCREEN IS UP is made at the largest size this session has already needed,
// at most twice the need: one creation inside the loading screen instead of one per step in play. In play a growth is the
// game's own step (review revgrowpeak S2-1: a peak-size creation in a play frame could cost more than the one step it replaces).
// The loading state is LoadingScreenNow (memory/load_peak_keeps.cpp: written each game-thread frame by NpcCreationPacing's frame
// hook with the hitch ledger's rule; -1 unknown = the key does nothing; on the render thread it lags by up to a frame). The growths land in the loading screen because DrawBehindLoadingScreen renders frames there; without it the
// first growth is the first play frame and stays a stock step.
// Same argument as the keep (shipped; UE 5.3 RayTracingScene.cpp / D3D12RayTracing.cpp BindBuffer `<=` check, AS views =
// GPU VA + offset, no size): the TLAS is built at the start of the buffer it is given and the layers' views use the scene's own
// offsets, so the picture is identical; only the capacity differs. Bound (S2-2): min(this session's largest need, 2 x need), so
// the extra capacity is at most the need itself (64 needed -> 112 made: +48 MiB; 32 -> 64: +32), held until the scene drops its
// buffer (the next world change or a frame without ray tracing) or the world's own need reaches it. A need above the peak is made
// at the need, as before. The RDG desc keeps the need while the RHI buffer is larger (review s001rev: after a grow to 112 for 64,
// needs of 80-112 keep the buffer while the RDG desc says 64; no Shipping consumer reads that size for a TLAS: views and
// BindBuffer's `<=` check use the RHI buffer, UE 5.3 RHIResources.cpp FRHIViewDesc::GetViewInfo). It adds up to +need MiB in the
// load's peak second, against LoadPeakKeepsBack's 0.26-0.46 GB given back there (the first thing to drop if a play shows a
// peak second within ~50 MB over the budget).
//
// How: the check "need > size: re-create; need < size / 2: re-create" is
//   48 3B C8 (cmp rcx,rax) | 77 0C (ja re-create) | 48 D1 E8 (shr rax,1) | 48 3B C8 (cmp rcx,rax) | 0F 83 rel32 (jae keep)
// The eight bytes ja/shr/cmp become a call to a stub (5 bytes + 3-byte nop) that does the same and, in mode 1, answers
// "keep" for the shrink case (CF clear for the jae that follows). Registers are left as the game's code leaves them.
// The diagnostic: the three `call [rax+0x140]` (RHICreateBuffer) in Create, recognised by the debug names they pass
// (L"FRayTracingScene::SceneBuffer" / "InstanceUploadBuffer" / "TransformUploadBuffer"), become call [rip+slot] to timers.
// Both are installed only at start-up (key != 0); after that 1 = keep, 2 = installed but off (the game's way, still timed),
// live; 0 after the install also means the game's way.
#include "common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cstring>

namespace opf {
void GpuPoolSpareHintUpload(uint32_t bytes);
void GpuPoolSpareNoteRtBurst();
uint32_t GpuPoolSpareUploadMaxAlloc();
bool GpuPoolSpareUploadThrottled();
uint32_t RtSceneInstanceUploadStepSize(uint32_t need, uint32_t stride);
namespace {

// The size rounding (16 MiB) and the check, build 19115871 exe+0x2208B9D:
// add rcx,0FFFFFFh; and rcx,0FFFFFFFFFF000000h; mov [rbp+78h],rcx; test rax,rax; je recreate; mov eax,[rax+20h];
// cmp rcx,rax; ja recreate; shr rax,1; cmp rcx,rax; jae keep
constexpr char kCheck[] =
    "48 81 C1 FF FF FF 00 48 81 E1 00 00 00 FF 48 89 4D ?? 48 85 C0 74 ?? 8B 40 ?? 48 3B C8 77 0C 48 D1 E8 48 3B C8 0F 83 ?? ?? ?? ??";
constexpr size_t kCheckJe = 21, kCheckJa = 29, kCheckShr = 31, kCheckCmp = 34, kCheckJae = 37, kCheckEnd = 43;
// Create's prologue: mov r11,rsp; push rbp; push r15; lea rbp,[r11-...]
constexpr char kPrologue[] = "4C 8B DC 55 41 57 49 8D AB";
constexpr size_t kPrologueSearch = 0x400, kFunctionSearch = 0xC00;
// A create call: mov rcx,[rip+GDynamicRHI] ... mov rax,[rcx]; call [rax+slot]
constexpr char kCreateCall[] = "48 8B 01 FF 90 ?? ?? 00 00";
constexpr size_t kNameSearch = 0x140, kRhiSearch = 0x40;

enum Site { kScene = 0, kInstanceUpload, kTransformUpload, kSites };
const wchar_t* const kNames[kSites] = {L"FRayTracingScene::SceneBuffer", L"FRayTracingScene::InstanceUploadBuffer",
                                       L"FRayTracingScene::TransformUploadBuffer"};
const char* const kShort[kSites] = {"SceneBuffer", "InstanceUploadBuffer", "TransformUploadBuffer"};

struct BufferDesc { uint32_t size, stride, usage; };  // FRHIBufferDesc
using CreateFn = void** (*)(void* rhi, void** out, uint8_t* cmdList, const BufferDesc* desc, uint32_t access, uint8_t* createInfo);

struct Sites {
    uint8_t* check = nullptr;
    uint8_t* function = nullptr;
    uint8_t* call[kSites] = {};  // the call [rax+slot] instructions
    uint32_t slot = 0;
};
Sites g;
bool g_installed = false;
std::atomic<int> g_mode{0};  // written on the monitor thread, read on the render thread (review S3-1)
// The stub's data (read-write, near the game's code): [0] keep flag (byte), [8] kept count, [16] shrinks re-created count.
uint8_t* g_data = nullptr;
uint8_t* g_stub = nullptr;
uint8_t* g_slots = nullptr;  // three hook pointers for call [rip+disp32]

std::atomic<uint64_t> s_creates[kSites], s_us[kSites], s_maxUs[kSites], s_slow[kSites];
std::atomic<uint32_t> s_lastSize[kSites];
std::atomic<bool> g_growPeak{false};  // s001load: RtSceneBufferGrowToPeak
std::atomic<uint64_t> s_peakNeed{0};    // the largest NEED (never a created size) of any SceneBuffer creation this session
std::atomic<uint64_t> s_grown{0};       // growths made larger than the need
std::atomic<uint64_t> s_grownReplaced{0};  // a grown buffer re-created smaller right after (review S3-4: watch in play)
std::atomic<uint32_t> s_lastGrown{0};   // size of the last grown creation (0: the last creation was not grown)
std::atomic<uint64_t> s_uploadStepped{0};  // InstanceUploadBuffer creations stepped to a coarse bucket-aware rung
uint64_t s_keptLogged = 0, s_shrinkLogged = 0, s_grownLogged = ~0ull, s_replacedLogged = ~0ull;
#ifdef OPF_SELFTEST
constexpr int kNoTest = -100;
std::atomic<int> g_testLoading{kNoTest};  // self-test only: the loading state the hook sees
#endif

template <int N>
void** CreateHook(void* rhi, void** out, uint8_t* cmdList, const BufferDesc* desc, uint32_t access, uint8_t* createInfo)
{
    const CreateFn create = reinterpret_cast<CreateFn>((*reinterpret_cast<void***>(rhi))[g.slot / 8]);
    // s001load: RtSceneBufferGrowToPeak (needs the keep on, else a larger buffer could be re-created smaller at once)
    BufferDesc grown{};  // FRHIBufferDesc {Size, Stride, Usage}, 12 bytes (RHIResources.h:1147); RHICreateBuffer copies it (no pointer kept)
    const BufferDesc* use = desc;
    const uint32_t need = desc ? desc->size : 0;
    if constexpr (N == kScene) {
        const uint32_t prev = s_lastSize[N].load(std::memory_order_relaxed);
        if (desc && g_mode.load(std::memory_order_relaxed) == 1) {
            uint32_t to = need;
            if (g_growPeak.load(std::memory_order_relaxed)) {
#ifdef OPF_SELFTEST
                const int forced = g_testLoading.load(std::memory_order_relaxed);
                const int loading = forced != kNoTest ? forced : LoadingScreenNow();
#else
                const int loading = LoadingScreenNow();
#endif
                to = RtSceneGrowSize(need, prev, static_cast<uint32_t>(s_peakNeed.load(std::memory_order_relaxed)), loading);
            }
            // In play, replace 16 MiB linear ramp-up (15-22 RT stalls) with budget-gated +25% geometric steps.
            if (to == need && need > prev && !LoadPeakDrainNow() && !GpuPoolSpareUploadThrottled()) {
                uint64_t used = 0, budget = 0;
                const bool headroomOk = LatestGameVram(&used, &budget) && budget >= (14000ull << 20) && budget > used &&
                                        (budget - used) >= (2048ull << 20);
                to = RtScenePlayGrowSize(need, prev, headroomOk);
            }
            if (to > need) {
                memcpy(&grown, desc, sizeof grown);
                grown.size = to;
                use = &grown;
                s_grown.fetch_add(1, std::memory_order_relaxed);
            }
        }
        util::AtomicMax(s_peakNeed, static_cast<uint64_t>(need));  // review S3-2 (a second Create caller cannot lose a peak)
        if (need != prev) GpuPoolSpareNoteRtBurst();
    } else if constexpr (N == kInstanceUpload) {
        // Bucket-aware stepped growth for FRayTracingScene::InstanceUploadBuffer: reduces 224 KiB churn to coarse rungs
        // aligned to UE's 8192 * 28 B quantum (exact multiple of stride 28, 512, and 4096) without crossing a BigBlockAllocator
        // pool bucket (8/16/32/64/96 MiB) or triggering UE's need < size / 2 shrink. Paused under relief / load drain.
        if (desc && g_mode.load(std::memory_order_relaxed) == 1 && !LoadPeakDrainNow() && !GpuPoolSpareUploadThrottled()) {
            const uint32_t to = RtSceneInstanceUploadStepSize(need, desc->stride);
            if (to > need) {
                memcpy(&grown, desc, sizeof grown);
                grown.size = to;
                use = &grown;
                s_uploadStepped.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (need >= (1u << 20)) GpuPoolSpareNoteRtBurst();
    }
    const uint64_t t0 = util::NowUs();
    void** const r = create(rhi, out, cmdList, use, access, createInfo);
    const uint64_t us = util::NowUs() - t0;
    const uint32_t size = use ? use->size : 0;
    if constexpr (N == kScene) {
        if (use != desc) Log("[rtscene] SceneBuffer grown ahead: %.1f MiB (needed %.1f MiB)", size / 1048576.0, need / 1048576.0);
    } else if constexpr (N == kInstanceUpload) {
        if (g_mode.load(std::memory_order_relaxed) == 1 && size >= (1u << 20)) GpuPoolSpareHintUpload(size);
    }
    const uint32_t was = s_lastSize[N].exchange(size);
    if constexpr (N == kScene) {
        const uint32_t lastGrown = s_lastGrown.exchange(use != desc ? size : 0);
        if (lastGrown && was == lastGrown && size < was) s_grownReplaced.fetch_add(1, std::memory_order_relaxed);
    }
    s_creates[N].fetch_add(1, std::memory_order_relaxed);
    s_us[N].fetch_add(us, std::memory_order_relaxed);
    util::AtomicMax(s_maxUs[N], us);
    if (us >= 5000) s_slow[N].fetch_add(1, std::memory_order_relaxed);
    // Logged: TLAS buffer creations that change its size or take >= 1 ms, and any creation >= 5 ms. At the menu and on
    // loading screens the TLAS buffer is re-made every frame at the same size (up to ~126 lines/s if each were logged);
    // those are only counted (the periodic stats line), so the log's size limit is not reached in a long session.
    if (RtSceneLogCreate(N, size, was, us)) {
        Log("[rtscene] %s created: %.1f MiB (was %.1f MiB) in %.1f ms at QPC %llu ms", kShort[N], size / 1048576.0, was / 1048576.0,
            us / 1000.0, static_cast<unsigned long long>(t0 / 1000));
    }
    return r;
}

bool Fail(const char* why)
{
    Log("[rtscene] %s: RtSceneBufferKeep unavailable", why);
    return false;
}

// The stub (see the header): entered with the flags of the game's "cmp rcx,rax" (need vs size).
constexpr size_t kStubSize = 42;
bool BuildStub(uint8_t* code, const uint8_t* data, const uint8_t* shrBytes, const uint8_t* cmpBytes)
{
    uint8_t s[kStubSize] = {
        0x77, 0x25,                                // 0: ja grow (39)
        0, 0, 0,                                   // 2: shr rax,1 (the game's bytes)
        0, 0, 0,                                   // 5: cmp rcx,rax (the game's bytes)
        0x73, 0x1F,                                // 8: jae done (41): no shrink
        0x80, 0x3D, 0, 0, 0, 0, 0x00,              // 10: cmp byte [rip+flag],0
        0x74, 0x0A,                                // 17: je shrink (29)
        0xF0, 0x48, 0xFF, 0x05, 0, 0, 0, 0,        // 19: lock inc qword [rip+kept]
        0xF8, 0xC3,                                // 27: clc; ret (the jae keeps the buffer)
        0xF0, 0x48, 0xFF, 0x05, 0, 0, 0, 0,        // 29: shrink: lock inc qword [rip+shrinks]
        0xF9, 0xC3,                                // 37: stc; ret (re-created as in the game)
        0xF9, 0xC3,                                // 39: grow: stc; ret
        0xC3,                                      // 41: done: ret (CF clear from the cmp)
    };
    memcpy(s + 2, shrBytes, 3);
    memcpy(s + 5, cmpBytes, 3);
    bool ok = true;
    auto put = [&](size_t at, size_t end, const uint8_t* target) {
        if (!util::FitsRel32(code + end, target)) { ok = false; return; }
        util::WriteUnaligned<int32_t>(s + at, static_cast<int32_t>(target - (code + end)));
    };
    put(12, 17, data);
    put(23, 27, data + 8);
    put(33, 37, data + 16);
    if (!ok) return false;
    memcpy(code, s, sizeof s);
    return true;
}

}  // namespace

uint32_t RtSceneGrowSize(uint32_t need, uint32_t last, uint32_t peak, int loading)
{
    if (loading != 1 || need <= last || peak <= need) return need;
    const uint64_t cap = 2ull * need;
    return static_cast<uint32_t>(peak < cap ? peak : cap);
}

// Budget-gated geometric growth for FRayTracingScene::SceneBuffer in play: collapses 16 MiB linear stepping
// (e.g. 15-22 RenderThread stalls during open-world streaming) to +25% 16 MiB-aligned rungs when ample VRAM headroom
// is available. Keeps small buffers (< 64 MiB), first creations (last == 0), and tight-VRAM GPUs at exact stock sizes.
uint32_t RtScenePlayGrowSize(uint32_t need, uint32_t last, bool headroomOk)
{
    constexpr uint32_t kStepAlign = 16u << 20;
    constexpr uint32_t kMinNeed = 64u << 20;
    constexpr uint64_t kMaxCap = 1024ull << 20;
    if (!headroomOk || last == 0 || need <= last || need < kMinNeed || (need & (kStepAlign - 1)) != 0) return need;
    const uint64_t extra = (need / 4) > kStepAlign ? (need / 4) : kStepAlign;
    uint64_t target = (static_cast<uint64_t>(need) + extra + (kStepAlign - 1)) & ~static_cast<uint64_t>(kStepAlign - 1);
    const uint64_t twice = static_cast<uint64_t>(need) * 2u;
    if (target > twice) target = twice;
    if (target > kMaxCap) target = kMaxCap;
    return target > need ? static_cast<uint32_t>(target) : need;
}

// Coarse, pool-bucket-respecting stepped capacity for FRayTracingScene::InstanceUploadBuffer.
// Guarantees: out >= need, out % stride == 0 (preserving 8192*stride quantum when present), out <= 2 * need (no shrink bounce),
// and PoolBucket(out) == PoolBucket(need) in BigBlockAllocator (8/16/32/64 MiB, plus 96 MiB when raised on 16 GB+ GPUs).
uint32_t RtSceneInstanceUploadStepSize(uint32_t need, uint32_t stride)
{
    constexpr uint32_t kMinStepNeed = 1u << 20;  // below 1 MiB (menu / tiny interior): keep exact need
    const uint32_t maxBucket = GpuPoolSpareUploadMaxAlloc();
    if (!need || !stride || need < kMinStepNeed || need > maxBucket || (need % stride) != 0) return need;
    uint32_t bucket = 8u << 20;
    while (bucket < need && bucket < maxBucket) {
        const uint64_t doubled = static_cast<uint64_t>(bucket) * 2u;
        bucket = doubled < maxBucket ? static_cast<uint32_t>(doubled) : maxBucket;
    }
    const uint64_t q64 = 8192ull * stride;
    const uint32_t unit = (q64 <= need && (need % static_cast<uint32_t>(q64)) == 0) ? static_cast<uint32_t>(q64) : stride;
    static constexpr uint32_t kRungsKiB[] = {1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 16384,
                                             20480, 24576, 28672, 32768, 40960, 49152, 57344, 65536,
                                             73728, 81920, 90112, 98304};
    const uint64_t twice = static_cast<uint64_t>(need) * 2u;
    const uint64_t maxAllowed = twice < bucket ? twice : bucket;
    for (uint32_t kib : kRungsKiB) {
        const uint32_t raw = kib << 10;
        const uint32_t rung = (raw / unit) * unit;
        if (rung < need) continue;
        if (rung <= maxAllowed) return rung;
        break;
    }
    return need;
}

void SetRtSceneGrowPeak(bool on)
{
    // effective state (review S3-5): 0 off, 1 on, 2 the keep is not installed, 3 the keep is not in mode 1
    const int eff = !on ? 0 : !g_installed ? 2 : g_mode.load(std::memory_order_relaxed) != 1 ? 3 : 1;
    g_growPeak.store(eff == 1, std::memory_order_relaxed);
    static int logged = 0;
    if (eff == logged) return;
    logged = eff;
    static const char* const kMsg[4] = {
        "[rtscene] RtSceneBufferGrowToPeak off: the TLAS buffer grows in the game's steps",
        "[rtscene] RtSceneBufferGrowToPeak on: a TLAS buffer growth while a loading screen is up is made at this session's largest need, "
        "at most twice the need",
        "[rtscene] RtSceneBufferGrowToPeak asked for but RtSceneBufferKeep is not installed: does nothing",
        "[rtscene] RtSceneBufferGrowToPeak asked for but RtSceneBufferKeep is not in mode 1: does nothing"};
    Log("%s", kMsg[eff]);
}

bool RtSceneLogCreate(int site, uint32_t size, uint32_t was, uint64_t us)
{
    return (site == kScene && (size != was || us >= 1000)) || us >= 5000;
}

bool FindRtSceneKeep()
{
    if (g.check) return true;
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kCheck));
    if (hits.size() != 1) {
        Log("[rtscene] the TLAS buffer's size check found %zu times (expected 1): RtSceneBufferKeep unavailable", hits.size());
        return false;
    }
    Sites s;
    s.check = hits[0];
    // je and jae both leave the region: je to the re-creation right after the jae, ja to the same place
    if (s.check[kCheckJe] != 0x74 || kCheckJe + 2 + static_cast<int8_t>(s.check[kCheckJe + 1]) != static_cast<int>(kCheckEnd))
        return Fail("the null check does not go to the re-creation");
    const Pattern prologue = ParsePattern(kPrologue);
    for (uint8_t* p = s.check - 1; p > s.check - kPrologueSearch; --p)
        if (MatchesAt(p, prologue)) { s.function = p; break; }
    if (!s.function) return Fail("FRayTracingScene::Create's start not found");
    // the create calls, named by the lea of their debug name before them
    const Pattern call = ParsePattern(kCreateCall);
    uint8_t* const end = s.function + kFunctionSearch;
    void** rhi = nullptr;
    for (uint8_t* p = s.check; p < end; ++p) {
        if (!MatchesAt(p, call)) continue;
        const uint32_t slot = util::ReadUnaligned<uint32_t>(p + 5);
        // mov rcx,[rip+GDynamicRHI] shortly before
        void** r = nullptr;
        for (uint8_t* q = p - 7; q > p - kRhiSearch; --q)
            if (q[0] == 0x48 && q[1] == 0x8B && q[2] == 0x0D) { r = reinterpret_cast<void**>(RipTarget(q, 3, 7)); break; }
        if (!r || !game.data.Contains(r)) continue;
        int which = -1;
        for (uint8_t* q = p - 7; q > p - kNameSearch && which < 0; --q) {
            if (q[0] != 0x48 || q[1] != 0x8D || (q[2] & 0xC7) != 0x05) continue;
            const uint8_t* t = RipTarget(q, 3, 7);
            if (!game.rdata.Contains(t)) continue;
            for (int k = 0; k < kSites; ++k) {
                const size_t n = (wcslen(kNames[k]) + 1) * sizeof(wchar_t);
                if (game.rdata.Contains(t + n - 1) && memcmp(t, kNames[k], n) == 0) { which = k; break; }
            }
        }
        if (which < 0 || s.call[which]) continue;
        if (s.slot && s.slot != slot) return Fail("the create calls use different RHI slots");
        if (rhi && rhi != r) return Fail("the create calls read different RHI pointers");
        s.slot = slot;
        rhi = r;
        s.call[which] = p + 3;
    }
    if (!s.call[kScene]) return Fail("the TLAS buffer's creation not found after the check");
    if (s.call[kScene] < s.check + kCheckEnd || s.call[kScene] > s.check + 0x200) return Fail("the TLAS buffer's creation is not where expected");
    if (s.slot > 0x800 || (s.slot & 7)) return Fail("unexpected RHI slot");
    g = s;
    Log("[rtscene] FRayTracingScene::Create exe+0x%X: TLAS size check exe+0x%X, RHICreateBuffer (slot +0x%X) for SceneBuffer exe+0x%X, "
        "InstanceUploadBuffer exe+0x%X, TransformUploadBuffer exe+0x%X",
        static_cast<unsigned>(g.function - game.base), static_cast<unsigned>(g.check - game.base), g.slot,
        static_cast<unsigned>(g.call[kScene] - game.base), g.call[kInstanceUpload] ? static_cast<unsigned>(g.call[kInstanceUpload] - game.base) : 0u,
        g.call[kTransformUpload] ? static_cast<unsigned>(g.call[kTransformUpload] - game.base) : 0u);
    return true;
}

static rollback::RollbackOutcome PatchRtSceneSites(uint8_t* checkAt, const uint8_t checkPatch[8],
                                                   uint8_t* const callSites[kSites], const uint8_t timerPatch[kSites][6],
                                                   uint8_t* stub, uint8_t* data, uint8_t* slots,
                                                   bool liveExposed, const rollback::RollbackOps& ops)
{
    rollback::PatchSite sites[1 + kSites]{};
    size_t n = 0;
    sites[n++] = rollback::PatchSite::MakeCode(checkAt, checkPatch, 8);
    for (int k = 0; k < kSites; ++k) {
        if (!callSites[k]) continue;
        sites[n++] = rollback::PatchSite::MakeCode(callSites[k], timerPatch[k], 6);
    }
    return rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, n), stub, {}, liveExposed, "rtscene", ops, data, slots);
}

bool InstallRtSceneKeep(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!g.check && !FindRtSceneKeep()) return false;
    if (!beforeGameCode) return Fail("only installed while the game starts");
    uint8_t* const data = AllocNearGame(64);
    uint8_t* const stub = AllocNearGame(64);
    uint8_t* const slots = AllocNearGame(64);
    auto freeAll = [&]() {
        if (slots) FreeOwnCode(slots);
        if (stub) FreeOwnCode(stub);
        if (data) FreeOwnCode(data);
    };
    if (!data || !stub || !slots) { freeAll(); return Fail("no free memory near the game's code"); }
    memset(data, 0, 64);
    if (!BuildStub(stub, data, g.check + kCheckShr, g.check + kCheckCmp)) { freeAll(); return Fail("the stub's data is out of reach"); }
    DWORD old;
    if (!rollback::SealExecMemory(stub, 64)) { freeAll(); return Fail("could not make the stub executable"); }
    void* const hooks[kSites] = {reinterpret_cast<void*>(&CreateHook<kScene>), reinterpret_cast<void*>(&CreateHook<kInstanceUpload>),
                                 reinterpret_cast<void*>(&CreateHook<kTransformUpload>)};
    memcpy(slots, hooks, sizeof hooks);
    if (!VirtualProtect(slots, 64, PAGE_READONLY, &old)) { freeAll(); return Fail("could not make the timer slots read-only"); }
    // the check: ja/shr/cmp (8 bytes) -> call stub; nop dword (3 bytes)
    uint8_t* const at = g.check + kCheckJa;
    if (!util::FitsRel32(at + 5, stub)) { freeAll(); return Fail("the stub is out of reach"); }
    uint8_t patch[8] = {0xE8, 0, 0, 0, 0, 0x0F, 0x1F, 0x00};
    util::WriteUnaligned<int32_t>(patch + 1, static_cast<int32_t>(stub - (at + 5)));
    // the timers (each six bytes: call [rax+slot] -> call [rip+slot pointer]), all prepared and in reach before anything
    // is written
    uint8_t timer[kSites][6] = {};
    for (int k = 0; k < kSites; ++k) {
        uint8_t* const c = g.call[k];
        if (!c) continue;
        if (!util::FitsRel32(c + 6, slots + 8 * k)) { freeAll(); return Fail("a timer slot is out of reach"); }
        timer[k][0] = 0xFF;
        timer[k][1] = 0x15;
        util::WriteUnaligned<int32_t>(timer[k] + 2, static_cast<int32_t>((slots + 8 * k) - (c + 6)));
    }
    const rollback::RollbackOutcome outcome = PatchRtSceneSites(
        at, patch, g.call, timer, stub, data, slots, /*liveExposed=*/!beforeGameCode, rollback::RollbackOps{});
    if (!outcome.applied) {
        if (!outcome.codeFreed) {
            // Retain pointers to kept stub/data/slots so any unverified surviving redirect executes safely (mode 0 = stock).
            g_data = data;
            g_stub = stub;
            g_slots = slots;
        }
        if (outcome.failedSite == 0) {
            return Fail(outcome.allRestored ? "could not patch the size check (verified undone)"
                                            : "could not patch the size check (rollback INCOMPLETE; retaining stub/data/slots)");
        }
        return Fail(outcome.allRestored ? "could not patch a create call (all attempted patches verified undone)"
                                        : "could not patch a create call (rollback INCOMPLETE; retaining stub/data/slots)");
    }
    g_data = data;
    g_stub = stub;
    g_slots = slots;
    g_installed = true;
    Log("[rtscene] installed: TLAS buffer size check through the stub, the three buffer creations timed");
    return true;
}

void SetRtSceneKeep(int mode)
{
    if (!g_installed) return;
    const bool keep = mode == 1;
    if (g_mode == mode) return;
    g_mode = mode;
    reinterpret_cast<volatile uint8_t*>(g_data)[0] = keep ? 1 : 0;
    Log(keep ? "[rtscene] on: the TLAS buffer is not re-created smaller (grows as before)"
             : "[rtscene] timing only: the TLAS buffer is re-created as in the game");
}

void LogRtSceneKeepStats()
{
    if (!g_installed) return;
    const uint64_t kept = reinterpret_cast<volatile uint64_t*>(g_data + 8)[0];
    const uint64_t shrinks = reinterpret_cast<volatile uint64_t*>(g_data + 16)[0];
    uint64_t creates[kSites], us[kSites], mx[kSites], slow[kSites], total = 0;
    for (int k = 0; k < kSites; ++k) {
        creates[k] = s_creates[k].exchange(0);
        us[k] = s_us[k].exchange(0);
        mx[k] = s_maxUs[k].exchange(0);
        slow[k] = s_slow[k].exchange(0);
        total += creates[k];
    }
    if (!total && kept == s_keptLogged && shrinks == s_shrinkLogged) return;
    if (g_growPeak.load(std::memory_order_relaxed) && (s_grown.load() != s_grownLogged || s_grownReplaced.load() != s_replacedLogged)) {
        s_grownLogged = s_grown.load();
        s_replacedLogged = s_grownReplaced.load();
        Log("[rtscene] RtSceneBufferGrowToPeak: %llu growths made larger than the need (session peak %.0f MiB), %llu of them re-created smaller right after",
            static_cast<unsigned long long>(s_grown.load()), s_peakNeed.load() / 1048576.0, static_cast<unsigned long long>(s_grownReplaced.load()));
    }
    const uint64_t uploadStepped = s_uploadStepped.exchange(0);
    Log("[rtscene] since last report: TLAS buffer kept instead of shrinking in %llu frames, re-created smaller %llu times; creations "
        "SceneBuffer %llu (%.1f ms, longest %.1f, %llu >= 5 ms; now %.0f MiB), InstanceUpload %llu (%llu stepped, %.1f ms, longest %.1f; "
        "now %.1f MiB), TransformUpload %llu (%.1f ms, longest %.1f)",
        kept - s_keptLogged, shrinks - s_shrinkLogged, creates[0], us[0] / 1000.0, mx[0] / 1000.0, slow[0],
        s_lastSize[0].load() / 1048576.0, creates[1], static_cast<unsigned long long>(uploadStepped), us[1] / 1000.0, mx[1] / 1000.0,
        s_lastSize[1].load() / 1048576.0, creates[2], us[2] / 1000.0, mx[2] / 1000.0);
    s_keptLogged = kept;
    s_shrinkLogged = shrinks;
}

#ifdef OPF_SELFTEST
// Self-test: the stub against the game's check, executed through a small thunk that does the game's "mov rax,size;
// cmp rcx,rax" before calling it and turns the following jae into 1 (keep) / 0 (re-create).
int RtSceneKeepTestDecide(uint64_t need, uint64_t size)
{
    static uint8_t* thunk = nullptr;
    if (!g_installed) return -1;
    if (!thunk) {
        thunk = AllocNearGame(64);
        if (!thunk) return -1;
        uint8_t t[] = {0x48, 0x8B, 0xC2,              // mov rax,rdx
                       0x48, 0x3B, 0xC8,              // cmp rcx,rax
                       0xE8, 0, 0, 0, 0,              // call stub
                       0x73, 0x03,                    // jae keep
                       0x31, 0xC0, 0xC3,              // xor eax,eax; ret
                       0xB8, 0x01, 0, 0, 0, 0xC3};    // keep: mov eax,1; ret
        const int32_t rel = static_cast<int32_t>(g_stub - (thunk + 11));
        memcpy(t + 7, &rel, 4);
        memcpy(thunk, t, sizeof t);
        if (!rollback::SealExecMemoryOrFree(thunk, 64, "rtscene-test")) {
            thunk = nullptr;
            return -1;
        }
    }
    return reinterpret_cast<int (*)(uint64_t, uint64_t)>(thunk)(need, size);
}

bool RtSceneKeepTestPatched()
{
    if (!g_installed) return false;
    const uint8_t* at = g.check + kCheckJa;
    if (at[0] != 0xE8 || RipTarget(at, 1, 5) != g_stub || at[5] != 0x0F || at[6] != 0x1F || at[7] != 0x00) return false;
    if (g.check[kCheckJae] != 0x0F || g.check[kCheckJae + 1] != 0x83) return false;
    for (int k = 0; k < kSites; ++k)
        if (g.call[k] && (g.call[k][0] != 0xFF || g.call[k][1] != 0x15 || *reinterpret_cast<void**>(RipTarget(g.call[k], 2, 6)) == nullptr))
            return false;
    return g.call[kInstanceUpload] && g.call[kTransformUpload];
}

// Self-test: one SceneBuffer creation through the hook with a fake RHI whose create slot records the desc it was given.
namespace {
uint32_t g_testSeen[3] = {};
void* g_testOut = nullptr;
void** FakeCreate(void*, void** out, uint8_t*, const BufferDesc* desc, uint32_t, uint8_t*)
{
    if (desc) { g_testSeen[0] = desc->size; g_testSeen[1] = desc->stride; g_testSeen[2] = desc->usage; }
    *out = &g_testOut;
    return out;
}
}  // namespace

int64_t RtSceneTestGrowCreate(uint32_t size, uint32_t stride, uint32_t usage, int loading, uint32_t* seen)
{
    if (!g_installed || !g.slot) return -1;
    static void* vtable[0x800 / 8 + 1] = {};
    vtable[g.slot / 8] = reinterpret_cast<void*>(&FakeCreate);
    void* rhi[1] = {vtable};
    g_testSeen[0] = g_testSeen[1] = g_testSeen[2] = 0;
    g_testLoading.store(loading, std::memory_order_relaxed);
    const BufferDesc d{size, stride, usage};
    void* out = nullptr;
    CreateHook<kScene>(rhi, &out, nullptr, &d, 0, nullptr);
    g_testLoading.store(kNoTest, std::memory_order_relaxed);
    if (seen) memcpy(seen, g_testSeen, sizeof g_testSeen);
    return g_testSeen[0];
}

void RtSceneTestGrowReset()
{
    s_peakNeed = 0;
    s_lastSize[kScene] = 0;
    s_lastGrown = 0;
}

int64_t RtSceneTestUploadCreate(uint32_t size, uint32_t stride, uint32_t usage, uint32_t* seen)
{
    if (!g_installed || !g.slot) return -1;
    static void* vtable[0x800 / 8 + 1] = {};
    vtable[g.slot / 8] = reinterpret_cast<void*>(&FakeCreate);
    void* rhi[1] = {vtable};
    g_testSeen[0] = g_testSeen[1] = g_testSeen[2] = 0;
    const BufferDesc d{size, stride, usage};
    void* out = nullptr;
    CreateHook<kInstanceUpload>(rhi, &out, nullptr, &d, 0, nullptr);
    if (seen) memcpy(seen, g_testSeen, sizeof g_testSeen);
    return g_testSeen[0];
}

rollback::RollbackOutcome RtSceneKeepTestRollback(uint8_t* checkAt, const uint8_t checkPatch[8],
                                                  uint8_t* const callSites[3], const uint8_t timerPatch[3][6],
                                                  uint8_t* stub, uint8_t* data, uint8_t* slots,
                                                  bool liveExposed, const rollback::RollbackOps& ops)
{
    return PatchRtSceneSites(checkAt, checkPatch, callSites, timerPatch, stub, data, slots, liveExposed, ops);
}
#endif

}  // namespace opf
