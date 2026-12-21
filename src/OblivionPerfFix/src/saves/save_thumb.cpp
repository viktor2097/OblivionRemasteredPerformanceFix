// SaveThumbnailAsync & ScreenshotReadbackKeep: reads save and menu screenshots back off the game and render
// threads (SDR and HDR R10G10B10A2 routes), optionally reusing the staging readback object across same-size captures.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>

namespace opf {
namespace {

constexpr char kAfterReadBack[] =
    "E8 ?? ?? ?? ?? 0F B6 F0 45 32 F6 E9 ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? 83 38 00 0F 84 ?? ?? ?? ?? 48 8B 4D A7 48 8D 14 91 "
    "48 3B CA 74 18 66 66 66 0F 1F 84 00 00 00 00 00 C6 41 03 FF 48 83 C1 04 48 3B CA 75 F3 44 8B 45 9B 4C 8D 4D A7 8B 55 97 "
    "48 8D 0D ?? ?? ?? ?? E8";
constexpr size_t kCvarMov = 16, kDelegateLea = 80, kBroadcastCall = 87;
constexpr char kGetShotTail[] = "E8 ?? ?? ?? ?? 84 C0 0F 95 C0 48 83 C4 78 C3";
constexpr size_t kGetShotTailOff = 0x66, kGetShotHdrTailOff = 0x6F;
constexpr char kHdrReadBack[] =
    "45 84 ED 74 28 48 89 45 D7 4C 8D 45 D7 8B 45 97 48 8D 55 B7 89 45 DF 8B 45 9B 89 45 E3 E8 ?? ?? ?? ?? 0F B6 F0 45 32 F6 E9";
constexpr size_t kHdrReadBackBefore = 0x45, kHdrReadBackCall = 0x1D;
constexpr char kHdrLoop[] = "48 8D 55 7F 48 8B CB E8 ?? ?? ?? ?? 48 63 75 AF C6 85 82 00 00 00 FF";
constexpr size_t kHdrLoopCall = 7;
constexpr char kToFColorSrgb[] = "0F 10 19 4C 8D 05 ?? ?? ?? ?? 0F 5F 1D ?? ?? ?? ?? 0F 5D 1D ?? ?? ?? ?? 66 0F 6F CB 66 0F FA 0D";
constexpr float kR10Scale = 1.0f / 1023.0f;
constexpr char kDirectLambda[] = "E8 ?? ?? ?? ?? 48 8B D0 48 8D 4C 24 50 E8 ?? ?? ?? ?? E9";
constexpr size_t kDirectLambdaCall = 13, kCreateTaskCall = 13;
constexpr char kCreateTask[] = "33 D2 48 8D 4C 24 30 41 B8 FF 00 00 00 E8";
constexpr char kFlushCall[] = "E8 ?? ?? ?? ?? 83 7E 08 00 48 8B 9C 24 D0 00 00 00 0F 9F C0";
constexpr char kLambda[] =
    "48 8B C4 48 89 58 10 48 89 68 18 48 89 70 20 57 41 56 41 57 48 83 EC 60 0F 10 41 20 48 8B EA 0F 11 40 C8 F2 0F 10 41 30 "
    "F2 0F 11 40 08 44 8B 71 38 4C 8B 79 08 48 8B 59 10 48 8B 79 18 48 8B 09 48 8B 01 FF 50 10 33 D2 48 8B CD 48 8B 30 "
    "E8 ?? ?? ?? ?? 48 8B CD E8 ?? ?? ?? ?? 48 8B CD E8 ?? ?? ?? ?? 0F 10 44 24 40 48 8B 0D ?? ?? ?? ?? 48 8D 54 24 40 "
    "48 89 54 24 20 4C 8D 44 24 30 0F 29 44 24 40 4D 8B CF F2 0F 10 84 24 80 00 00 00 48 8B D6 48 8B 01 48 89 5C 24 30 "
    "48 89 7C 24 38 F2 0F 11 44 24 50 44 89 74 24 58 FF 90 ?? 02 00 00";
constexpr size_t kLambdaExecute = 0x4E, kLambdaInitCtx = 0x56, kLambdaRhi = 0x68, kLambdaSlot = 0xAC;
constexpr uint32_t kRhiReadColor = 0x248, kRhiReadLinear = 0x240;
constexpr char kDoTask[] = "E8 ?? ?? ?? ?? 48 8D 4F 50 48 8B D0 E8 ?? ?? ?? ?? C6 87 90 00 00 00 00";
constexpr size_t kDoTaskOffset = 0x11, kDoTaskLambdaCall = 12;
constexpr char kHzbReadback[] = "41 B8 01 00 00 00 48 8D 15 ?? ?? ?? ?? 48 8D 4C 24 30 E8 ?? ?? ?? ?? 48 8B CF 48 8B 10 E8";
constexpr size_t kHzbName = 6, kHzbCtorCall = 29;
constexpr char kFree[] = "48 8B 4D B7 48 85 C9 74 05 E8 ?? ?? ?? ?? 48 8B 4D A7 48 85 C9 74 05 E8";
constexpr size_t kFreeCall = 9;
constexpr char kSaveCallback[] =
    "48 89 5C 24 10 48 89 74 24 18 57 48 83 EC 20 89 54 24 30 48 8B F9 44 89 44 24 34 49 8B D9 48 8B 44 24 30 48 89 01 "
    "48 8D 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? 48 8D 4F 08 48 8B D3 E8 ?? ?? ?? ?? 48 8D 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? "
    "48 8B 57 18 48 85 D2 74 0C 48 8D 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 33 F6 89 35 ?? ?? ?? ?? 89 35 ?? ?? ?? ?? E8 ?? ?? ?? ?? "
    "48 8D 4F 20 C7 40 20 00 00 80 3F E8 ?? ?? ?? ?? 48 8B 98 68 01 00 00";
constexpr size_t kCbDelegateLea = 0x55, kCbRemoveCall = 0x5C, kCbCopyCall = 0x3A;
constexpr char kCacheCallback[] = "89 91 B4 01 00 00 49 8B D1 44 89 81 B8 01 00 00 48 81 C1 C0 01 00 00 E9";
constexpr size_t kCacheCopyJmp = 0x17, kWeakGetCall = 0x23;
constexpr char kExecuteIfSafeUObject[] =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 48 83 EC 20 48 8B D9 49 8B F9 48 83 C1 18 41 8B F0 8B EA E8 ?? ?? ?? ?? "
    "48 85 C0 74 24 48 8D 54 24 30 48 89 44 24 30 48 8D 4C 24 30 E8 ?? ?? ?? ?? 4C 8B CF 44 8B C6 8B D5 48 8B C8 FF 53 20 B0 01";
constexpr char kExecuteIfSafe[] =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 48 83 EC 20 48 8B 41 18 8B F2 48 8B E9 48 89 44 24 30 48 8D 54 24 30 "
    "49 8B D9 48 8D 4C 24 30 41 8B F8 E8 ?? ?? ?? ?? 4C 8B CB 44 8B C7 8B D6 48 8B C8 FF 55 20 48 8B 5C 24 38 B0 01";
constexpr char kReuse[] =
    "49 8B 0C 24 48 85 C9 74 ?? 48 8B 01 FF 50 08 48 8B F0 48 8B 44 24 ?? 48 8B C8 48 8B 10 FF 52 08 0F B6 48 32 38 4E 32 75 ??";
constexpr size_t kReuseSpan = 0x200;

constexpr size_t kDelegateExecuteIfSafe = 0x60, kInstanceHandle = 0x10, kInstanceObject = 0x18, kInstanceFn = 0x20, kHolderHandle = 0x18;
constexpr size_t kDescExtent = 0x24, kDescSamples = 0x31, kDescDimension = 0x32, kDescFormat = 0x33;
constexpr uint8_t kPfA2B10G10R10 = 18;
constexpr size_t kReadbackSize = 0x58, kReadbackFence = 0x08, kReadbackStaging = 0x18;
constexpr size_t kFencePoll = 0x18, kFencePending = 0x10, kRhiMap = 0x250, kRhiUnmap = 0x258;

struct ScriptArray { void* data; int32_t num, max; };
struct IntVec { int32_t x, y, z; };

using GetShotFn = bool (*)(void* viewport, void* bitmap, const void* rect);
using BroadcastFn = void (*)(void* delegate, int32_t w, int32_t h, const void* bitmap);
using LambdaFn = void (*)(void* ctx, void* cmdList);
using VoidFn = void (*)();
using CmdFn = void (*)(void* cmdList, int arg);
using CmdFn1 = void (*)(void* cmdList);
using FreeFn = void (*)(void* p);
using RemoveFn = bool (*)(void* delegate, uint64_t handle);
using CallbackFn = void (*)(void* obj, int32_t w, int32_t h, const ScriptArray* pixels);
using CtorFn = void* (*)(void* self, uint64_t name);
using DtorFn = void* (*)(void* self, uint32_t flags);
using EnqueueCopyFn = void (*)(void* self, void* cmdList, void* texture, const IntVec* pos, uint32_t slice, const IntVec* size);
using PollFn = bool (*)(void* fence);
using MapFn = void (*)(void* rhi, void* texture, void* fence, void** data, int32_t* width, int32_t* height, uint32_t gpu);
using UnmapFn = void (*)(void* rhi, void* texture, uint32_t gpu);
using RtTexFn = void** (*)(void* renderTarget);
using DescFn = const uint8_t* (*)(void* texture);
using ToFColorFn = uint32_t* (*)(const float* linear, uint32_t* out);
using WeakGetFn = uint8_t* (*)(const void* weak);

GetShotFn g_getShot = nullptr, g_getShotHdr = nullptr;
LambdaFn g_lambda = nullptr, g_lambdaHdr = nullptr;
ToFColorFn g_toFColorSrgb = nullptr;
uint8_t* g_hdrCall = nullptr;
uint8_t g_lutB[1024], g_lutG[1024], g_lutR[1024];
BroadcastFn g_broadcast = nullptr;
VoidFn g_flush = nullptr;
CmdFn g_executeAndReset = nullptr;
CmdFn1 g_initContexts = nullptr;
FreeFn g_free = nullptr;
CtorFn g_readbackCtor = nullptr;
void* g_readbackVtable = nullptr;
void** g_rhiGlobal = nullptr;
int* const* g_delegateCvar = nullptr;
uint8_t *g_delegate = nullptr, *g_callbackSeen = nullptr, *g_arrayCopy = nullptr, *g_cacheSeen = nullptr, *g_rawExecSeen = nullptr;
RemoveFn g_remove = nullptr;
HANDLE g_done = nullptr, g_wake = nullptr, g_thread = nullptr;
bool g_installed = false, g_reuseFound = false;
std::atomic<int> g_mode{0};
thread_local bool t_skipFlush = false;

std::vector<uint8_t*> FindAnchored(const Section& text, const char* pattern, size_t anchor)
{
    const Pattern full = ParsePattern(pattern);
    Pattern tail{{full.bytes.begin() + static_cast<std::ptrdiff_t>(anchor), full.bytes.end()},
                 {full.care.begin() + static_cast<std::ptrdiff_t>(anchor), full.care.end()}};
    std::vector<uint8_t*> out;
    for (uint8_t* h : FindAll(text, tail))
        if (h - anchor >= text.begin && MatchesAt(h - anchor, full)) out.push_back(h - anchor);
    return out;
}

constexpr int kMaxListeners = 6;
struct Listener { CallbackFn fn; void* obj; bool save; };
struct Job {
    ScriptArray marker{nullptr, 0, 0};
    int32_t w = 0, h = 0;
    bool hdr = false, reused = false, gpuShot = false;
    Listener listeners[kMaxListeners];
    int listenerCount = 0;
    std::atomic<int> state{0};
    void *readback = nullptr, *oldReadback = nullptr;
    uint64_t tEnqueue = 0, tRender = 0;
    uint32_t gpuShotGen = 0;
};
std::atomic<Job*> g_job{nullptr};
std::atomic<uint64_t> s_deferred{0}, s_async{0}, s_fallback{0}, s_skipped{0}, s_verified{0}, s_mismatch{0}, s_rbMade{0}, s_rbReused{0}, s_broadcastWaits{0};
std::atomic<bool> g_timers{false}, g_keepReadback{false};
std::atomic<void*> g_keptReadback{nullptr};
int32_t g_keptW = 0, g_keptH = 0;

void DestroyReadback(void* rb)
{
    if (!rb) return;
    reinterpret_cast<DtorFn>((*reinterpret_cast<void***>(rb))[0])(rb, 0);
    _aligned_free(rb);
}

void PutReadback(void* rb, int32_t w, int32_t h, bool usable)
{
    if (!usable || !g_keepReadback.load(std::memory_order_relaxed)) { DestroyReadback(rb); return; }
    void* const old = g_keptReadback.exchange(nullptr, std::memory_order_acquire);
    g_keptW = w; g_keptH = h;
    g_keptReadback.store(rb, std::memory_order_release);
    DestroyReadback(old);
}

void DropKeptReadback()
{
    if (!g_keepReadback.load(std::memory_order_relaxed))
        DestroyReadback(g_keptReadback.exchange(nullptr, std::memory_order_acquire));
}

template <class T> T VSlot(void* object, size_t offset) { return reinterpret_cast<T>((*reinterpret_cast<void***>(object))[offset / 8]); }
bool InText(const void* p) { return Game().text.Contains(static_cast<const uint8_t*>(p)); }

int SaveListeners(Listener* out, uint64_t* handles, void** holders, int* saveCount)
{
    *saveCount = 0;
    const uint8_t* const d = g_delegate;
    if (*reinterpret_cast<const int32_t*>(d + 0x14) != 0) return -1;
    const auto* const list = *reinterpret_cast<uint8_t* const*>(d);
    const int32_t num = *reinterpret_cast<const int32_t*>(d + 8);
    int n = 0;
    uint8_t* cacheCopy = nullptr;
    for (int32_t i = 0; i < num; ++i) {
        const uint8_t* const e = list + 16ll * i;
        uint8_t* const inst = *reinterpret_cast<uint8_t* const*>(e);
        if (*reinterpret_cast<const int32_t*>(e + 8) == 0 || !inst) continue;
        if (n == kMaxListeners) return -1;
        uint8_t* const exec = VSlot<uint8_t*>(inst, kDelegateExecuteIfSafe);
        uint8_t* const fn = *reinterpret_cast<uint8_t**>(inst + kInstanceFn);
        if (!InText(exec) || !InText(fn)) return -1;
        if (MatchesAt(exec, ParsePattern(kExecuteIfSafe))) {
            if (fn != g_callbackSeen) {
                if (!MatchesAt(fn, ParsePattern(kSaveCallback)) || RipTarget(fn + kCbDelegateLea, 3, 7) != g_delegate) return -1;
                uint8_t* const remove = SaveThumbLeftoverResolve(RipTarget(fn + kCbRemoveCall, 1, 5));
                uint8_t* const copy = HdrSaveThumbnailResolve(RipTarget(fn + kCbCopyCall, 1, 5));
                if (!InText(remove) || !InText(copy)) return -1;
                g_remove = reinterpret_cast<RemoveFn>(remove);
                g_arrayCopy = copy;
                g_callbackSeen = fn;
            }
            void* const obj = *reinterpret_cast<void**>(inst + kInstanceObject);
            const uint64_t handle = *reinterpret_cast<const uint64_t*>(inst + kInstanceHandle);
            if (!obj || handle == 0 || *reinterpret_cast<const uint64_t*>(static_cast<uint8_t*>(obj) + kHolderHandle) != handle) return -1;
            out[n] = {reinterpret_cast<CallbackFn>(fn), obj, true};
            handles[n] = handle;
            holders[n] = obj;
            ++*saveCount;
        } else if (MatchesAt(exec, ParsePattern(kExecuteIfSafeUObject))) {
            if (fn != g_cacheSeen) {
                if (!MatchesAt(fn, ParsePattern(kCacheCallback))) return -1;
                g_cacheSeen = fn;
            }
            cacheCopy = RipTarget(fn + kCacheCopyJmp, 1, 5);
            uint8_t* const obj = reinterpret_cast<WeakGetFn>(RipTarget(exec + kWeakGetCall, 1, 5))(inst + kInstanceObject);
            if (!obj) return -1;
            out[n] = {reinterpret_cast<CallbackFn>(fn), obj, false};
            handles[n] = 0;
            holders[n] = nullptr;
        } else {
            return -1;
        }
        ++n;
    }
    if (cacheCopy && cacheCopy != g_arrayCopy) { g_cacheSeen = nullptr; return -1; }
    return n;
}

void FreeGame(ScriptArray& a)
{
    if (a.data) g_free(a.data);
    a = {nullptr, 0, 0};
}

void FinishJob(Job* j)
{
    FreeGame(j->marker);
    delete j;
    g_job.store(nullptr, std::memory_order_release);
    SetEvent(g_done);
}

void Deliver(const Listener* ls, int n, int32_t w, int32_t h, const ScriptArray* arr)
{
    for (int i = n - 1; i >= 0; --i) if (!ls[i].save) ls[i].fn(ls[i].obj, w, h, arr);
    for (int i = n - 1; i >= 0; --i) if (ls[i].save) ls[i].fn(ls[i].obj, w, h, arr);
}

uint32_t* AllocPixels(size_t bytes)
{
    for (bool logged = false;; logged = true) {
        if (void* const p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)) return static_cast<uint32_t*>(p);
        if (!logged) Log("[savethumb] no memory for the save's %zu MB picture yet: retrying until there is", bytes >> 20);
        Sleep(20);
    }
}

void FillBlack(uint32_t* pixels, size_t count)
{
    for (size_t i = 0; i < count; ++i) pixels[i] = 0xFF000000u;
}

void ConvertR10ToSrgb(uint32_t w, uint32_t rows, const uint8_t* in, uint32_t pitch, uint32_t* out)
{
    for (uint32_t y = 0; y < rows; ++y) {
        const auto* const src = reinterpret_cast<const uint32_t*>(in + static_cast<size_t>(y) * pitch);
        uint32_t* const dst = out + static_cast<size_t>(y) * w;
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t p = src[x];
            dst[x] = g_lutB[(p >> 20) & 0x3FF] | (static_cast<uint32_t>(g_lutG[(p >> 10) & 0x3FF]) << 8) |
                     (static_cast<uint32_t>(g_lutR[p & 0x3FF]) << 16) | 0xFF000000u;
        }
    }
}

void ConvertLinearToSrgb(size_t from, size_t to, const float* in, uint32_t* out)
{
    for (size_t i = from; i < to; ++i) {
        uint32_t c;
        g_toFColorSrgb(in + i * 4, &c);
        out[i] = c | 0xFF000000u;
    }
}

DWORD WINAPI Worker(void*)
{
    for (;;) {
        WaitForSingleObject(g_wake, INFINITE);
        Job* const j = g_job.load(std::memory_order_acquire);
        if (!j) { DropKeptReadback(); continue; }
        int st;
        while ((st = j->state.load(std::memory_order_acquire)) == 0) WaitForSingleObject(g_wake, 50);
        const uint64_t t0 = util::NowTicks();
        const size_t count = static_cast<size_t>(j->w) * static_cast<size_t>(j->h);
        uint32_t *pixels = nullptr, *own = nullptr;
        double waitMs = 0, convertMs = 0;
        bool gpuTimedOut = false;
        if (st == 1) {
            auto* const rb = static_cast<uint8_t*>(j->readback);
            void* const fence = *reinterpret_cast<void**>(rb + kReadbackFence);
            void* const staging = *reinterpret_cast<void**>(rb + kReadbackStaging);
            for (;;) {
                if (*reinterpret_cast<volatile int32_t*>(static_cast<uint8_t*>(fence) + kFencePending) == 0 && VSlot<PollFn>(fence, kFencePoll)(fence)) break;
                if (util::TicksToMs(util::NowTicks() - t0) > 10000.0) { gpuTimedOut = true; break; }
                Sleep(1);
            }
            const uint64_t t1 = util::NowTicks();
            waitMs = util::TicksToMs(t1 - t0);
            pixels = own = AllocPixels(count * 4);
            if (gpuTimedOut) {
                Log("[savethumb] the GPU copy did not finish within 10 s: a black picture is delivered and the read-back is left alone");
                FillBlack(pixels, count);
                j->readback = nullptr;
            } else {
                void* const rhi = *g_rhiGlobal;
                void* data = nullptr;
                int32_t pitchPx = 0, rows = 0;
                VSlot<MapFn>(rhi, kRhiMap)(rhi, staging, fence, &data, &pitchPx, &rows, 0);
                if (data && pitchPx >= j->w && rows >= j->h) {
                    struct Ctx { uint32_t w; const uint8_t* in; uint32_t pitch; uint32_t* out; } const ctx{
                        static_cast<uint32_t>(j->w), static_cast<const uint8_t*>(data), static_cast<uint32_t>(pitchPx) * 4u, pixels};
                    if (j->hdr)
                        ScreenshotParallelRows(static_cast<uint32_t>(j->h), count * 4, [](const void* c, uint32_t y0, uint32_t y1) {
                            const auto* x = static_cast<const Ctx*>(c);
                            ConvertR10ToSrgb(x->w, y1 - y0, x->in + static_cast<size_t>(y0) * x->pitch, x->pitch, x->out + static_cast<size_t>(y0) * x->w);
                        }, &ctx);
                    else
                        ScreenshotParallelRows(static_cast<uint32_t>(j->h), count * 4, [](const void* c, uint32_t y0, uint32_t y1) {
                            const auto* x = static_cast<const Ctx*>(c);
                            uint32_t* const out = x->out + static_cast<size_t>(y0) * x->w;
                            ConvertR10G10B10A2ToColor(x->w, y1 - y0, x->in + static_cast<size_t>(y0) * x->pitch, x->pitch, out);
                            for (size_t i = 0, n = static_cast<size_t>(y1 - y0) * x->w; i < n; ++i) out[i] |= 0xFF000000u;
                        }, &ctx);
                } else {
                    Log("[savethumb] the readback could not be mapped (data %p, pitch %d, rows %d): the save gets a black picture this time",
                        data, pitchPx, rows);
                    FillBlack(pixels, count);
                }
                if (data) VSlot<UnmapFn>(rhi, kRhiUnmap)(rhi, staging, 0);
                PutReadback(rb, j->w, j->h, data != nullptr);
                j->readback = nullptr;
            }
            convertMs = util::TicksToMs(util::NowTicks() - t1);
        } else if (st == 2 && j->hdr && j->marker.data && static_cast<size_t>(j->marker.num) == count) {
            pixels = own = AllocPixels(count * 4);
            struct Ctx { const float* in; uint32_t* out; uint32_t w; } const ctx{static_cast<const float*>(j->marker.data), pixels, static_cast<uint32_t>(j->w)};
            ScreenshotParallelRows(static_cast<uint32_t>(j->h), count * 16, [](const void* c, uint32_t y0, uint32_t y1) {
                const auto* x = static_cast<const Ctx*>(c);
                ConvertLinearToSrgb(static_cast<size_t>(y0) * x->w, static_cast<size_t>(y1) * x->w, x->in, x->out);
            }, &ctx);
            convertMs = util::TicksToMs(util::NowTicks() - t0);
        } else if (st == 2 && !j->hdr && j->marker.data && static_cast<size_t>(j->marker.num) == count) {
            pixels = static_cast<uint32_t*>(j->marker.data);
            for (size_t i = 0; i < count; ++i) pixels[i] |= 0xFF000000u;
        }
        if (!pixels) { pixels = own = AllocPixels(count * 4); FillBlack(pixels, count); }
        const uint64_t t2 = util::NowTicks();
        const ScriptArray arr{pixels, static_cast<int32_t>(count), static_cast<int32_t>(count)};
        Deliver(j->listeners, j->listenerCount, j->w, j->h, &arr);
        const double deliverMs = util::TicksToMs(util::NowTicks() - t2);
        double menuCopyMs = -1.0;
        if (j->gpuShot && !gpuTimedOut) {
            const uint64_t t3 = util::NowTicks();
            GpuMenuShotServicePixels(j->gpuShotGen, pixels, j->w, j->h);
            menuCopyMs = util::TicksToMs(util::NowTicks() - t3);
        }
        char menuCopy[48] = "";
        if (menuCopyMs >= 0.0) snprintf(menuCopy, sizeof menuCopy, ", the menus' copy %.1f ms", menuCopyMs);
        if (own) FreeOwnCode(own);
        if (!gpuTimedOut) DestroyReadback(j->oldReadback);
        DropKeptReadback();
        Log("[savethumb] the save's %dx%d picture (%s route, %s) delivered off the game thread: GPU copy wait %.1f ms, "
            "conversion %.1f ms, the save's callbacks %.1f ms%s%s", j->w, j->h, j->hdr ? "HDR" : "SDR",
            st == 1 ? "async copy" : "read on the render thread", waitMs, convertMs, deliverMs, menuCopy,
            j->reused ? "; kept read-back used" : "");
        FinishJob(j);
    }
}

bool RecordCopy(Job* j, void** ctx, void* cmdList)
{
    void* const rt = ctx[0];
    void** const ref = VSlot<RtTexFn>(rt, 0x10)(rt);
    void* const tex = ref ? *ref : nullptr;
    if (!tex) return false;
    const uint8_t* const desc = VSlot<DescFn>(tex, 0x08)(tex);
    const auto* const rect = reinterpret_cast<const int32_t*>(ctx + 2);
    const int32_t ex = util::ReadUnaligned<int32_t>(desc + kDescExtent), ey = util::ReadUnaligned<int32_t>(desc + kDescExtent + 4);
    if (desc[kDescSamples] != 1 || desc[kDescDimension] != 0 || desc[kDescFormat] != kPfA2B10G10R10) return false;
    if (rect[0] < 0 || rect[1] < 0 || rect[2] > ex || rect[3] > ey || rect[2] - rect[0] != j->w || rect[3] - rect[1] != j->h) return false;
    void* rb = g_keepReadback.load(std::memory_order_relaxed) ? g_keptReadback.exchange(nullptr, std::memory_order_acquire) : nullptr;
    if (rb && (g_keptW != j->w || g_keptH != j->h)) { j->oldReadback = rb; rb = nullptr; }
    j->reused = rb != nullptr;
    if (!rb) {
        rb = _aligned_malloc(kReadbackSize, 16);
        if (!rb) return false;
        memset(rb, 0, kReadbackSize);
        g_readbackCtor(rb, 0);
        if (*reinterpret_cast<void**>(rb) != g_readbackVtable || !*reinterpret_cast<void**>(static_cast<uint8_t*>(rb) + kReadbackFence)) {
            DestroyReadback(rb);
            return false;
        }
    }
    (j->reused ? s_rbReused : s_rbMade).fetch_add(1, std::memory_order_relaxed);
    const IntVec pos{rect[0], rect[1], 0}, size{j->w, j->h, 1};
    reinterpret_cast<EnqueueCopyFn>((*reinterpret_cast<void***>(rb))[1])(rb, cmdList, tex, &pos, 0, &size);
    if (!*reinterpret_cast<void**>(static_cast<uint8_t*>(rb) + kReadbackStaging)) {
        DestroyReadback(rb);
        return false;
    }
    g_executeAndReset(cmdList, 0);
    g_initContexts(cmdList);
    j->readback = rb;
    return true;
}

void LambdaFor(void* ctx, void* cmdList, LambdaFn orig, bool hdr)
{
    Job* const j = g_job.load(std::memory_order_acquire);
    void** const c = static_cast<void**>(ctx);
    if (GpuMenuShotIsMarker(c[1])) { GpuMenuShotRenderThread(c, cmdList); return; }
    if (!j || j->hdr != hdr || c[1] != &j->marker || j->state.load(std::memory_order_relaxed) != 0) { orig(ctx, cmdList); return; }
    j->tRender = util::NowTicks();
    if (RecordCopy(j, c, cmdList)) {
        s_async.fetch_add(1, std::memory_order_relaxed);
        j->state.store(1, std::memory_order_release);
    } else {
        orig(ctx, cmdList);
        s_fallback.fetch_add(1, std::memory_order_relaxed);
        j->state.store(2, std::memory_order_release);
    }
    SetEvent(g_wake);
}

void LambdaHook(void* ctx, void* cmdList) { LambdaFor(ctx, cmdList, g_lambda, false); }
void LambdaHookHdr(void* ctx, void* cmdList) { LambdaFor(ctx, cmdList, g_lambdaHdr, true); }
bool HdrReadBackHook(void* viewport, void* bitmap, const void* rect) { return SaveThumbTakeOver(viewport, rect, true) ? false : g_getShotHdr(viewport, bitmap, rect); }

void BroadcastHook(void* delegate, int32_t w, int32_t h, const void* bitmap)
{
    if (g_job.load(std::memory_order_acquire)) {
        const uint64_t t0 = util::NowTicks();
        if (WaitForSingleObject(g_done, 10000) != WAIT_OBJECT_0) Log("[savethumb] the screenshot broadcast waited 10 s for the save's picture: going on");
        s_broadcastWaits.fetch_add(1, std::memory_order_relaxed);
        Log("[savethumb] a screenshot broadcast waited %.1f ms for the save's picture to be delivered first", util::TicksToMs(util::NowTicks() - t0));
    }
    g_broadcast(delegate, w, h, bitmap);
}

void FlushHook() { if (!t_skipFlush) g_flush(); }

uint8_t* MakeThunk(void* target)
{
    uint8_t* const region = AllocNearGame(16);
    if (!region) return nullptr;
    x64::Emitter em(region, 16);
    em.jmpAbs(target);
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, 16, "savethumb")) return nullptr;
    return region;
}

bool MakeCallSite(uint8_t* call, const uint8_t* thunk, rollback::PatchSite* out)
{
    if (!util::FitsRel32(call + 5, thunk)) return false;
    const auto rel32 = static_cast<int32_t>(thunk - (call + 5));
    *out = rollback::PatchSite::MakeCode(call + 1, &rel32, 4);
    return out->snapshotOk;
}

uint8_t* FindIn(uint8_t* from, size_t len, const char* pattern)
{
    return pat::FindUnique(Section{from, from + len}, pattern);
}

bool Fail(const char* why) { Log("[savethumb] %s: SaveThumbnailAsync unavailable", why); return false; }

struct ReadChain { uint8_t *lambda = nullptr, *directCall = nullptr, *doTaskCall = nullptr, *flushCall = nullptr; };

const char* FindReadChain(uint8_t* readFn, uint32_t rhiSlot, ReadChain* out)
{
    const GameModule& game = Game();
    uint8_t* const direct = FindIn(readFn, 0x260, kDirectLambda);
    uint8_t* const create = FindIn(readFn, 0x260, kCreateTask);
    uint8_t* const flush = FindIn(readFn, 0x260, kFlushCall);
    if (!direct || !create || !flush) return "its render command is not as expected";
    uint8_t* const lambda = pat::FollowCall(direct + kDirectLambdaCall);
    if (!lambda || !game.text.Contains(lambda) || !MatchesAt(lambda, ParsePattern(kLambda)) ||
        util::ReadUnaligned<uint32_t>(lambda + kLambdaSlot) != rhiSlot)
        return "the ReadSurfaceCommand lambda is not as expected";
    uint8_t* const createTask = pat::FollowCall(create + kCreateTaskCall);
    uint8_t* doTaskCall = nullptr;
    for (uint8_t* q = createTask; q && q < createTask + 0x200 && game.text.Contains(q + 7); ++q) {
        if (q[0] != 0x48 || q[1] != 0x8D || (q[2] & 0xC7) != 0x05) continue;
        uint8_t* const vt = RipTarget(q, 3, 7);
        if (vt < game.rdata.begin || vt + 16 > game.rdata.end) continue;
        uint8_t* const doTask = *reinterpret_cast<uint8_t**>(vt + 8);
        if (!game.text.Contains(doTask) || !MatchesAt(doTask + kDoTaskOffset, ParsePattern(kDoTask))) continue;
        uint8_t* const call = doTask + kDoTaskOffset + kDoTaskLambdaCall;
        if (pat::FollowCall(call) == lambda) { doTaskCall = call; break; }
    }
    if (!doTaskCall) return "the render command's DoTask was not found";
    *out = {lambda, direct + kDirectLambdaCall, doTaskCall, flush};
    return nullptr;
}

bool InstallHdrRoute(uint8_t* readBackCall, uint8_t* flushThunk)
{
    const GameModule& game = Game();
    const char* why = nullptr;
    uint8_t* const site = readBackCall - kHdrReadBackBefore;
    uint8_t* const call = site + kHdrReadBackCall;
    uint8_t* const getShot = MatchesAt(site, ParsePattern(kHdrReadBack)) ? pat::FollowCall(call) : nullptr;
    uint8_t* const loop = FindIn(readBackCall, 0x200, kHdrLoop);
    uint8_t* const toFColor = loop ? pat::FollowCall(loop + kHdrLoopCall) : nullptr;
    ReadChain chain;
    if (!getShot || !game.text.Contains(getShot)) why = "its read call is not as expected";
    else if (!MatchesAt(getShot + kGetShotHdrTailOff, ParsePattern(kGetShotTail))) why = "GetViewportScreenShotHDR is not as expected";
    else if (!toFColor || !game.text.Contains(toFColor) || !MatchesAt(toFColor, ParsePattern(kToFColorSrgb))) why = "its ToFColorSRGB loop is not as expected";
    else why = FindReadChain(pat::FollowCall(getShot + kGetShotHdrTailOff), kRhiReadLinear, &chain);
    uint8_t* const thunk = why ? nullptr : MakeThunk(reinterpret_cast<void*>(&HdrReadBackHook));
    uint8_t* const hdrLambdaThunk = why ? nullptr : MakeThunk(reinterpret_cast<void*>(&LambdaHookHdr));
    if (!why && (!thunk || !hdrLambdaThunk)) why = "no free memory near the game's code";
    if (why) {
        if (thunk) FreeOwnCode(thunk);
        if (hdrLambdaThunk) FreeOwnCode(hdrLambdaThunk);
        Log("[savethumb] the HDR screenshot route: %s: HDR saves keep the game's read-back", why);
        return false;
    }
    g_toFColorSrgb = reinterpret_cast<ToFColorFn>(toFColor);
    for (uint32_t v = 0; v < 1024; ++v) {
        const float f = static_cast<float>(v) * kR10Scale;
        const float in[4] = {f, f, f, 1.0f};
        uint32_t c = 0;
        g_toFColorSrgb(in, &c);
        g_lutB[v] = static_cast<uint8_t>(c);
        g_lutG[v] = static_cast<uint8_t>(c >> 8);
        g_lutR[v] = static_cast<uint8_t>(c >> 16);
    }
    rollback::PatchSite hdrSites[4]{};
    if (!MakeCallSite(chain.directCall, hdrLambdaThunk, &hdrSites[0]) ||
        !MakeCallSite(chain.doTaskCall, hdrLambdaThunk, &hdrSites[1]) ||
        !MakeCallSite(chain.flushCall, flushThunk, &hdrSites[2]) ||
        !MakeCallSite(call, thunk, &hdrSites[3])) {
        FreeOwnCode(thunk);
        FreeOwnCode(hdrLambdaThunk);
        Log("[savethumb] the HDR screenshot route: a call could not be redirected: HDR saves keep the game's read-back");
        return false;
    }
    g_getShotHdr = reinterpret_cast<GetShotFn>(getShot);
    g_lambdaHdr = reinterpret_cast<LambdaFn>(chain.lambda);
    const rollback::RollbackOutcome hdrOut = rollback::ApplyPatchTransaction(hdrSites, thunk, {}, /*liveExposed=*/false, "savethumb", {}, hdrLambdaThunk);
    if (!hdrOut.applied) {
        if (hdrOut.canClearOriginals) { g_getShotHdr = nullptr; g_lambdaHdr = nullptr; }
        Log("[savethumb] the HDR screenshot route: a call could not be redirected: HDR saves keep the game's read-back");
        return false;
    }
    g_hdrCall = call;
    Log("[savethumb] HDR screenshot route: GetViewportScreenShotHDR exe+0x%X (call exe+0x%X), lambda exe+0x%X, ToFColorSRGB exe+0x%X: installed",
        static_cast<unsigned>(getShot - game.base), static_cast<unsigned>(call - game.base),
        static_cast<unsigned>(chain.lambda - game.base), static_cast<unsigned>(toFColor - game.base));
    return true;
}

bool GpuShotTakeOver(void* viewport, const void* rect, bool hdr)
{
    const int mode = GpuMenuShotMode();
    if (!g_installed || mode == 0 || !*g_delegateCvar || **g_delegateCvar == 0) return false;
    uint8_t* const d = g_delegate;
    if (*reinterpret_cast<const int32_t*>(d + 0x14) != 0 || GpuMenuShotServiceDelegate() != g_delegate) return false;
    const auto* const list = *reinterpret_cast<uint8_t* const*>(d);
    const int32_t num = *reinterpret_cast<const int32_t*>(d + 8);
    uint8_t* const serviceFn = GpuMenuShotServiceFn();
    uint8_t* svcInst = nullptr;
    Listener cache{nullptr, nullptr, false};
    for (int32_t i = 0; i < num; ++i) {
        const uint8_t* const e = list + 16ll * i;
        uint8_t* const inst = *reinterpret_cast<uint8_t* const*>(e);
        if (*reinterpret_cast<const int32_t*>(e + 8) == 0 || !inst) continue;
        uint8_t* const exec = VSlot<uint8_t*>(inst, kDelegateExecuteIfSafe);
        uint8_t* const fn = *reinterpret_cast<uint8_t**>(inst + kInstanceFn);
        if (!InText(exec) || !InText(fn)) return false;
        if (fn == serviceFn) {
            if (svcInst || !GpuMenuShotIsAdjustingExec(exec)) return false;
            svcInst = inst;
        } else if (MatchesAt(exec, ParsePattern(kExecuteIfSafeUObject)) && (fn == g_cacheSeen || MatchesAt(fn, ParsePattern(kCacheCallback)))) {
            uint8_t* const obj = reinterpret_cast<WeakGetFn>(RipTarget(exec + kWeakGetCall, 1, 5))(inst + kInstanceObject);
            if (cache.fn || !obj) return false;
            g_cacheSeen = fn;
            cache = {reinterpret_cast<CallbackFn>(fn), obj, false};
        } else {
            return false;
        }
    }
    if (!svcInst) return false;
    uint64_t hWeak[4] = {};
    int32_t hAdj[4] = {};
    int handlers = 0;
    GpuMenuShotHeld leftovers{};
    {
        void* const weakGetSvc = RipTarget(VSlot<uint8_t*>(svcInst, kDelegateExecuteIfSafe) + kWeakGetCall, 1, 5);
        uint8_t* const so = reinterpret_cast<WeakGetFn>(weakGetSvc)(svcInst + kInstanceObject);
        if (!so) return false;
        uint8_t* const svcObj = so + *reinterpret_cast<const int32_t*>(svcInst + 0x28);
        const auto* const hl = *reinterpret_cast<uint8_t* const*>(svcObj + 0x370);
        const int32_t hn = *reinterpret_cast<const int32_t*>(svcObj + 0x378);
        uint8_t* const handlerFn = GpuMenuShotHandlerFn();
        for (int32_t i = 0; i < hn; ++i) {
            const uint8_t* const e = hl + 16ll * i;
            uint8_t* const inst = *reinterpret_cast<uint8_t* const*>(e);
            if (*reinterpret_cast<const int32_t*>(e + 8) == 0 || !inst) continue;
            uint8_t* const exec = VSlot<uint8_t*>(inst, kDelegateExecuteIfSafe);
            if (!InText(exec) || !GpuMenuShotIsAdjustingExec(exec) || *reinterpret_cast<uint8_t**>(inst + kInstanceFn) != handlerFn) {
                uint8_t* const hf = *reinterpret_cast<uint8_t* const*>(inst + kInstanceFn);
                const bool raw = InText(exec) && (exec == g_rawExecSeen || MatchesAt(exec, ParsePattern(kExecuteIfSafe)));
                if (raw) g_rawExecSeen = exec;
                const char* leftWhy = nullptr;
                if (InText(hf) && GpuMenuShotLeftover(hf, *reinterpret_cast<uint8_t* const*>(inst + kInstanceObject), raw, &leftWhy)) {
                    if (!GpuMenuShotHeldAdd(leftovers, inst)) {
                        static bool logged = false;
                        if (!logged) GpuMenuShotDeclined("more than 16 leftover save bindings on the screenshot service (from now on the game's way)");
                        logged = true;
                        return false;
                    }
                    continue;
                }
                const uint8_t* const base = Game().base;
                char why[300];
                _snprintf_s(why, _TRUNCATE, "%s (handler exe+0x%llX, delegate exe+0x%llX)", leftWhy ? leftWhy : "?",
                            static_cast<unsigned long long>(InText(hf) ? hf - base : 0),
                            static_cast<unsigned long long>(InText(exec) ? exec - base : 0));
                GpuMenuShotDeclined(why);
                return false;
            }
            if (handlers == 4) { GpuMenuShotDeclined("more than 4 backdrop handlers"); return false; }
            hWeak[handlers] = *reinterpret_cast<const uint64_t*>(inst + kInstanceObject);
            hAdj[handlers] = *reinterpret_cast<const int32_t*>(inst + 0x28);
            ++handlers;
        }
        if (handlers == 0) return false;
    }
    const auto* const r = static_cast<const int32_t*>(rect);
    const int32_t w = r[2] - r[0], h = r[3] - r[1];
    if (r[0] < 0 || r[1] < 0 || w <= 0 || h <= 0 || w > 16384 || h > 16384) { GpuMenuShotDeclined("unusual rectangle"); return false; }
    if (g_job.load(std::memory_order_acquire)) { GpuMenuShotDeclined("a save picture is still being delivered"); return false; }
    void* const weakGet = RipTarget(VSlot<uint8_t*>(svcInst, kDelegateExecuteIfSafe) + kWeakGetCall, 1, 5);
    if (!reinterpret_cast<WeakGetFn>(weakGet)(svcInst + kInstanceObject)) return false;
    const char* why = nullptr;
    const int job = GpuMenuShotPrepare(r[0], r[1], w, h, hdr, &why);
    if (!job) {
        GpuMenuShotDeclined(why);
        if (void* const probe = GpuMenuShotProbeMarker()) { t_skipFlush = true; g_getShot(viewport, probe, rect); t_skipFlush = false; }
        return false;
    }
    const uint64_t t0 = util::NowTicks();
    const uint64_t weak = *reinterpret_cast<const uint64_t*>(svcInst + kInstanceObject);
    const int32_t adj = *reinterpret_cast<const int32_t*>(svcInst + 0x28);
    using ExecFn = bool (*)(void* inst, int32_t w, int32_t h, const ScriptArray* pixels);
    const ScriptArray empty{nullptr, 0, 0};
    ++*reinterpret_cast<int32_t*>(d + 0x14);
    GpuMenuShotSetHandlers(job, hWeak, hAdj, handlers);
    GpuMenuShotNoteLeftovers(job, leftovers);
    GpuMenuShotHeldSwap(leftovers, true);
    GpuMenuShotBeginCapture(job);
    VSlot<ExecFn>(svcInst, kDelegateExecuteIfSafe)(svcInst, w, h, &empty);
    const int textures = GpuMenuShotEndCapture();
    GpuMenuShotHeldSwap(leftovers, false);
    --*reinterpret_cast<int32_t*>(d + 0x14);
    const uint32_t gen = GpuMenuShotServiceArm(job, weak, adj, weakGet, w, h);

    Job* const j = new Job;
    j->w = w; j->h = h; j->hdr = hdr; j->gpuShot = true; j->gpuShotGen = gen;
    if (cache.fn) { j->listeners[0] = cache; j->listenerCount = 1; }
    ResetEvent(g_done);
    j->tEnqueue = util::NowTicks();
    g_job.store(j, std::memory_order_release);
    t_skipFlush = true;
    (hdr ? g_getShotHdr : g_getShot)(viewport, &j->marker, rect);
    t_skipFlush = false;
    s_deferred.fetch_add(1, std::memory_order_relaxed);
    SetEvent(g_wake);

    if (textures >= 1 && textures <= 4) {
        t_skipFlush = true;
        g_getShot(viewport, GpuMenuShotMarker(job), rect);
        t_skipFlush = false;
    } else {
        Log("[gpushot] the handlers made %d textures: no GPU pass for them", textures);
    }
    const uint64_t gt = util::NowTicks() - t0;
    if (mode == 3) {
        ScriptArray ref{nullptr, 0, 0};
        uint32_t *refPx = nullptr, *own = nullptr;
        const size_t n = static_cast<size_t>(w) * h;
        if (!hdr) {
            g_getShot(viewport, &ref, rect);
            if (ref.data && static_cast<size_t>(ref.num) == n) {
                refPx = static_cast<uint32_t*>(ref.data);
                for (size_t i = 0; i < n; ++i) refPx[i] |= 0xFF000000u;
            }
        } else if (g_getShotHdr && g_toFColorSrgb) {
            g_getShotHdr(viewport, &ref, rect);
            if (ref.data && static_cast<size_t>(ref.num) == n) {
                own = AllocPixels(n * 4);
                ConvertLinearToSrgb(0, n, static_cast<const float*>(ref.data), own);
                refPx = own;
            }
        }
        if (refPx && textures >= 1 && textures <= 4) GpuMenuShotVerify(job, refPx, w, h);
        else Log("[gpushot] compare: nothing to compare");
        FreeGame(ref);
        if (own) FreeOwnCode(own);
    }
    GpuMenuShotTaken(job, gt);
    return true;
}

}  // namespace

bool InstallSaveThumbAsync(uint8_t* readBackCall, void* getViewportScreenShot)
{
    if (g_installed) return true;
    const uint64_t install0 = util::NowTicks();
    const GameModule& game = Game();
    if (!MatchesAt(readBackCall, ParsePattern(kAfterReadBack))) return Fail("ProcessScreenShots' delegate branch is not as expected");
    g_delegateCvar = reinterpret_cast<int* const*>(RipTarget(readBackCall + kCvarMov, 3, 7));
    g_delegate = RipTarget(readBackCall + kDelegateLea, 3, 7);
    auto* const getShot = static_cast<uint8_t*>(getViewportScreenShot);
    if (!game.text.Contains(getShot) || !MatchesAt(getShot + kGetShotTailOff, ParsePattern(kGetShotTail)))
        return Fail("GetViewportScreenShot is not as expected");
    uint8_t* const readPixels = pat::FollowCall(getShot + kGetShotTailOff);
    if (!readPixels || !game.text.Contains(readPixels)) return Fail("FRenderTarget::ReadPixels not found");
    ReadChain chain;
    if (const char* why = FindReadChain(readPixels, kRhiReadColor, &chain)) return Fail(why);
    uint8_t* const freeSite = FindIn(readBackCall, 0x100, kFree);
    if (!freeSite) return Fail("FMemory::Free not found");
    uint8_t* ctor = nullptr;
    for (uint8_t* h : FindAnchored(game.text, kHzbReadback, 1)) {
        static constexpr wchar_t kName[] = L"HZBGPUReadback";
        const uint8_t* const name = RipTarget(h + kHzbName, 3, 7);
        if (name >= game.rdata.begin && name + sizeof kName <= game.rdata.end && memcmp(name, kName, sizeof kName) == 0) {
            ctor = pat::FollowCall(h + kHzbCtorCall);
            break;
        }
    }
    if (!ctor || !game.text.Contains(ctor)) return Fail("FRHIGPUTextureReadback's constructor not found");
    void* vtable = nullptr;
    for (uint8_t* q = ctor; q < ctor + 0x20; ++q)
        if (q[0] == 0x48 && q[1] == 0x8D && q[2] == 0x05) {
            uint8_t* const vt = RipTarget(q, 3, 7);
            if (vt >= game.rdata.begin && vt + 16 <= game.rdata.end && game.text.Contains(*reinterpret_cast<uint8_t**>(vt)) &&
                game.text.Contains(*reinterpret_cast<uint8_t**>(vt + 8))) vtable = vt;
            break;
        }
    if (!vtable) return Fail("FRHIGPUTextureReadback's vtable not found");
    uint8_t* const executeAndReset = pat::FollowCall(chain.lambda + kLambdaExecute);
    uint8_t* const initContexts = pat::FollowCall(chain.lambda + kLambdaInitCtx);
    auto** const rhiGlobal = reinterpret_cast<void**>(RipTarget(chain.lambda + kLambdaRhi, 3, 7));
    uint8_t* const flushFn = pat::FollowCall(chain.flushCall);
    uint8_t* const broadcastCall = readBackCall + kBroadcastCall;
    uint8_t* const broadcastFn = pat::FollowCall(broadcastCall);
    if (!executeAndReset || !initContexts || !flushFn || !broadcastFn ||
        !game.text.Contains(executeAndReset) || !game.text.Contains(initContexts) || !game.text.Contains(flushFn) || !game.text.Contains(broadcastFn))
        return Fail("unexpected call targets");

    uint8_t* const lambdaThunk = MakeThunk(reinterpret_cast<void*>(&LambdaHook));
    uint8_t* const broadcastThunk = MakeThunk(reinterpret_cast<void*>(&BroadcastHook));
    uint8_t* const flushThunk = MakeThunk(reinterpret_cast<void*>(&FlushHook));
    auto freeThunks = [&] {
        if (lambdaThunk) FreeOwnCode(lambdaThunk);
        if (broadcastThunk) FreeOwnCode(broadcastThunk);
        if (flushThunk) FreeOwnCode(flushThunk);
    };
    if (!lambdaThunk || !flushThunk || !broadcastThunk) { freeThunks(); return Fail("no free memory near the game's code"); }
    rollback::PatchSite sdrSites[4]{};
    if (!MakeCallSite(broadcastCall, broadcastThunk, &sdrSites[0]) || !MakeCallSite(chain.directCall, lambdaThunk, &sdrSites[1]) ||
        !MakeCallSite(chain.doTaskCall, lambdaThunk, &sdrSites[2]) || !MakeCallSite(chain.flushCall, flushThunk, &sdrSites[3])) {
        freeThunks();
        return Fail("a call could not be redirected");
    }
    g_wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_done = CreateEventW(nullptr, TRUE, TRUE, nullptr);
    if (!g_done) { freeThunks(); return Fail("no event"); }
    g_thread = g_wake ? CreateThread(nullptr, 0, &Worker, nullptr, 0, nullptr) : nullptr;
    if (!g_thread) { freeThunks(); return Fail("no helper thread"); }
    DescribeThread(g_thread, L"OPF save thumbnail");
    g_getShot = reinterpret_cast<GetShotFn>(getShot);
    g_broadcast = reinterpret_cast<BroadcastFn>(broadcastFn);
    g_lambda = reinterpret_cast<LambdaFn>(chain.lambda);
    g_flush = reinterpret_cast<VoidFn>(flushFn);
    g_executeAndReset = reinterpret_cast<CmdFn>(executeAndReset);
    g_initContexts = reinterpret_cast<CmdFn1>(initContexts);
    g_free = reinterpret_cast<FreeFn>(pat::FollowCall(freeSite + kFreeCall));
    g_readbackCtor = reinterpret_cast<CtorFn>(ctor);
    g_readbackVtable = vtable;
    g_reuseFound = SaveThumbTestReuse(static_cast<uint8_t**>(vtable)[1]);
    g_rhiGlobal = rhiGlobal;
    if (!rollback::ApplyPatchTransaction(sdrSites, lambdaThunk, {}, /*liveExposed=*/false, "savethumb", {}, broadcastThunk, flushThunk).applied)
        return Fail("a call could not be redirected");
    g_installed = true;
    InstallHdrRoute(readBackCall, flushThunk);
    Log("[savethumb] ReadPixels exe+0x%X (lambda exe+0x%X, DoTask call exe+0x%X, flush exe+0x%X), screenshot delegate exe+0x%X, "
        "FRHIGPUTextureReadback ctor exe+0x%X: installed (%.1f ms)",
        static_cast<unsigned>(readPixels - game.base), static_cast<unsigned>(chain.lambda - game.base),
        static_cast<unsigned>(chain.doTaskCall - game.base), static_cast<unsigned>(chain.flushCall - game.base),
        static_cast<unsigned>(g_delegate - game.base), static_cast<unsigned>(ctor - game.base), util::TicksToMs(util::NowTicks() - install0));
    return true;
}

void SetSaveThumbAsync(int mode, bool timers)
{
    g_timers = timers;
    if (!g_installed) return;
    mode = mode != 0;
    if (g_mode.exchange(mode) != mode)
        Log("[savethumb] %s", mode == 2 ? "SaveThumbnailAsync 2: the thumbnail read back asynchronously and compared with the game's read-back"
                              : mode ? "SaveThumbnailAsync on: the save's thumbnail is read back without stopping the game"
                                     : "SaveThumbnailAsync off: the save's thumbnail is read back the game's way");
}

void SetScreenshotReadbackKeep(bool on, bool relief)
{
    static bool logged = false, said = false;
    if (!g_installed) {
        if (on && !said) Log("[savethumb] ScreenshotReadbackKeep needs SaveThumbnailAsync's read-back, which is not installed: no effect");
        said = said || on;
        return;
    }
    if (on && !g_reuseFound) {
        if (!said) Log("[savethumb] ScreenshotReadbackKeep: the engine's copy function is not as expected: no effect");
        said = true;
        return;
    }
    if (on != logged) {
        logged = on;
        Log(on ? "[savethumb] ScreenshotReadbackKeep=1: the memory a screenshot is copied into is kept for the next one"
               : "[savethumb] ScreenshotReadbackKeep=0: every screenshot makes its own memory for the copy");
    }
    const bool now = on && !relief;
    if (g_keepReadback.exchange(now) != now && !now && g_wake) SetEvent(g_wake);
}

bool SaveThumbTakeOver(void* viewport, const void* rect, bool hdr)
{
    if (GpuShotTakeOver(viewport, rect, hdr)) return true;
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (!g_installed || mode == 0) return false;
    if (g_job.load(std::memory_order_acquire)) { s_skipped.fetch_add(1, std::memory_order_relaxed); return false; }
    if (!*g_delegateCvar || **g_delegateCvar == 0) return false;
    Listener ls[kMaxListeners];
    uint64_t handles[kMaxListeners];
    void* holders[kMaxListeners];
    int saves = 0;
    const int n = SaveListeners(ls, handles, holders, &saves);
    if (n <= 0 || saves == 0) { s_skipped.fetch_add(1, std::memory_order_relaxed); return false; }
    const auto* const r = static_cast<const int32_t*>(rect);
    const int32_t w = r[2] - r[0], h = r[3] - r[1];
    if (r[0] != 0 || r[1] != 0 || w <= 0 || h <= 0 || w > 16384 || h > 16384) { s_skipped.fetch_add(1, std::memory_order_relaxed); return false; }
    Job* const j = new Job;
    j->w = w; j->h = h; j->hdr = hdr; j->listenerCount = n;
    for (int i = 0; i < n; ++i) j->listeners[i] = ls[i];
    for (int i = 0; i < n; ++i) {
        if (!ls[i].save) continue;
        *reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(holders[i]) + kHolderHandle) = 0;
        g_remove(g_delegate, handles[i]);
    }
    ResetEvent(g_done);
    j->tEnqueue = util::NowTicks();
    g_job.store(j, std::memory_order_release);
    t_skipFlush = true;
    (hdr ? g_getShotHdr : g_getShot)(viewport, &j->marker, rect);
    t_skipFlush = false;
    s_deferred.fetch_add(1, std::memory_order_relaxed);
    SetEvent(g_wake);
    return true;
}

bool SaveThumbProbe(void* viewport, void* marker)
{
    if (!g_installed || !g_getShot || !viewport || !marker) return false;
    const int32_t rect[4] = {0, 0, 1, 1};
    t_skipFlush = true;
    g_getShot(viewport, marker, rect);
    t_skipFlush = false;
    return true;
}

bool SaveThumbInternals(SaveThumbRhi* out)
{
    if (!g_installed) return false;
    *out = {reinterpret_cast<void*>(g_readbackCtor), g_readbackVtable, reinterpret_cast<void*>(g_executeAndReset),
            reinterpret_cast<void*>(g_initContexts), g_rhiGlobal, g_hdrCall != nullptr, reinterpret_cast<void*>(g_free)};
    return true;
}

// Production-called by menus/gpu_menu_shot.cpp and InstallSaveThumbAsync as well as self-tests.
void SaveThumbTestHdrConvert(const uint32_t* r10, uint32_t n, uint32_t* out)
{
    ConvertR10ToSrgb(n, 1, reinterpret_cast<const uint8_t*>(r10), n * 4, out);
}

bool SaveThumbTestReuse(const uint8_t* enqueueCopy)
{
    const Pattern p = ParsePattern(kReuse);
    int n = 0;
    for (const uint8_t* q = enqueueCopy; q < enqueueCopy + kReuseSpan; ++q) n += MatchesAt(q, p) ? 1 : 0;
    return n == 1;
}

void LogSaveThumbStats()
{
    const uint64_t d = s_deferred.exchange(0), a = s_async.exchange(0), f = s_fallback.exchange(0), s = s_skipped.exchange(0),
                   v = s_verified.exchange(0), m = s_mismatch.exchange(0), made = s_rbMade.exchange(0), reused = s_rbReused.exchange(0);
    if (reused)
        Log("[savethumb] since last report: %llu screenshots copied into kept memory, %llu made their own",
            static_cast<unsigned long long>(reused), static_cast<unsigned long long>(made));
    if (d || s || v || m)
        Log("[savethumb] since last report: %llu thumbnails taken over (%llu copied asynchronously, %llu read the game's way on the "
            "render thread), %llu left to the game; verify: %llu identical, %llu different",
            static_cast<unsigned long long>(d), static_cast<unsigned long long>(a), static_cast<unsigned long long>(f),
            static_cast<unsigned long long>(s), static_cast<unsigned long long>(v), static_cast<unsigned long long>(m));
}

#ifdef OPF_SELFTEST
bool SaveThumbHdrInfo(uint8_t** readCall, void** toFColorSrgb)
{
    *readCall = g_hdrCall;
    *toFColorSrgb = reinterpret_cast<void*>(g_toFColorSrgb);
    return g_hdrCall != nullptr;
}

namespace {
int t_rbMade = 0, t_rbGone = 0, t_rbCopies = 0, t_testCalls = 0;
int* t_testOrder = nullptr;
void *t_rbLast = nullptr, *t_rbVt[2], *t_texVt[2], *t_tex[1] = {t_texVt}, *t_texRef = t_tex, *t_rtVt[3], *t_rt[1] = {t_rtVt};
uint8_t t_rbDesc[0x40];

void* TestRbCtor(void* self, uint64_t)
{
    ++t_rbMade;
    *static_cast<void**>(self) = t_rbVt;
    *reinterpret_cast<void**>(static_cast<uint8_t*>(self) + kReadbackFence) = self;
    return self;
}
void* TestRbDtor(void* self, uint32_t) { ++t_rbGone; return self; }
void TestRbCopy(void* self, void*, void*, const IntVec*, uint32_t, const IntVec*)
{
    ++t_rbCopies; t_rbLast = self;
    *reinterpret_cast<void**>(static_cast<uint8_t*>(self) + kReadbackStaging) = self;
}
void** TestRtTex(void*) { return &t_texRef; }
const uint8_t* TestDesc(void*) { return t_rbDesc; }
void TestCmd(void*, int) {}
void TestCmd1(void*) {}
void TestRecord(void* obj, int32_t, int32_t, const ScriptArray*) { t_testOrder[t_testCalls++] = static_cast<int>(reinterpret_cast<intptr_t>(obj)); }
}  // namespace

int SaveThumbTestReadbackKeep()
{
    const CtorFn ctor = g_readbackCtor; void* const vt = g_readbackVtable;
    const CmdFn exec = g_executeAndReset; const CmdFn1 init = g_initContexts;
    const bool keep = g_keepReadback.load();
    g_readbackCtor = &TestRbCtor; g_readbackVtable = t_rbVt; g_executeAndReset = &TestCmd; g_initContexts = &TestCmd1;
    t_rbVt[0] = reinterpret_cast<void*>(&TestRbDtor); t_rbVt[1] = reinterpret_cast<void*>(&TestRbCopy);
    t_rtVt[2] = reinterpret_cast<void*>(&TestRtTex); t_texVt[1] = reinterpret_cast<void*>(&TestDesc);
    t_rbDesc[kDescSamples] = 1; t_rbDesc[kDescDimension] = 0; t_rbDesc[kDescFormat] = kPfA2B10G10R10;
    t_rbMade = t_rbGone = t_rbCopies = 0;
    int bad = 0;
    const auto want = [&](int bit, bool ok) { if (!ok) bad |= 1 << bit; };
    void* const before = g_keptReadback.exchange(nullptr);
    const auto shot = [&](int32_t w, int32_t h, bool usable) -> void* {
        Job j; j.w = w; j.h = h;
        util::WriteUnaligned(t_rbDesc + kDescExtent, w);
        util::WriteUnaligned(t_rbDesc + kDescExtent + 4, h);
        void* ctx[4] = {t_rt, &j.marker, nullptr, nullptr};
        const int32_t rect[4] = {0, 0, w, h};
        memcpy(ctx + 2, rect, sizeof rect);
        if (!RecordCopy(&j, ctx, nullptr)) return nullptr;
        want(0, j.readback == t_rbLast && !g_keptReadback.load());
        PutReadback(j.readback, w, h, usable);
        DestroyReadback(j.oldReadback);
        DropKeptReadback();
        return t_rbLast;
    };
    g_keepReadback = false;
    shot(64, 32, true); shot(64, 32, true);
    want(1, t_rbMade == 2 && t_rbGone == 2 && t_rbCopies == 2 && !g_keptReadback.load());
    g_keepReadback = true;
    void* const a = shot(64, 32, true);
    want(2, a && t_rbMade == 3 && t_rbGone == 2 && g_keptReadback.load() == a);
    want(3, shot(64, 32, true) == a && t_rbMade == 3 && t_rbCopies == 4);
    shot(32, 64, true);
    want(4, t_rbMade == 4 && t_rbGone == 3 && g_keptReadback.load());
    shot(32, 64, false);
    want(5, t_rbMade == 4 && t_rbGone == 4 && !g_keptReadback.load());
    shot(32, 64, true);
    t_rbDesc[kDescFormat] = 10;
    want(6, shot(32, 64, true) == nullptr);
    want(7, t_rbMade == 5 && g_keptReadback.load());
    g_keepReadback = false;
    DropKeptReadback();
    want(8, t_rbMade == 5 && t_rbGone == 5 && !g_keptReadback.load());
    g_keptReadback = before; g_keepReadback = keep; g_readbackCtor = ctor; g_readbackVtable = vt;
    g_executeAndReset = exec; g_initContexts = init; s_rbMade = 0; s_rbReused = 0;
    return bad;
}

int SaveThumbTestDeliverOrder(const bool* save, int n, int* order)
{
    if (n < 0 || n > kMaxListeners) return -1;
    Listener ls[kMaxListeners];
    for (int i = 0; i < n; ++i) ls[i] = {&TestRecord, reinterpret_cast<void*>(static_cast<intptr_t>(i)), save[i]};
    t_testOrder = order; t_testCalls = 0;
    const ScriptArray arr{nullptr, 0, 0};
    Deliver(ls, n, 1, 1, &arr);
    return t_testCalls;
}
#endif

}  // namespace opf
