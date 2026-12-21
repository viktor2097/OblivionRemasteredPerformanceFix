// SaveDataBulk: speeds up VBaseAltarSaveData serialization during saves by pre-reserving each object's
// output TArray<uint8> from the previous save and memoizing serialized FName bytes per save.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <atomic>
#include <cstring>
#include <iterator>
#include <unordered_map>
#include <vector>

namespace opf {
namespace {

constexpr char kSerializeSite[] =
    "48 8D 05 ?? ?? ?? ?? 48 8D 55 90 48 89 45 90 48 8D 4D 40 E8 ?? ?? ?? ?? 48 8D 05 ?? ?? ?? ?? C6 85 D8 00 00 00 01 "
    "48 89 45 40 48 8D 55 40 48 8B 07 48 8B CF FF 90 D0 00 00 00 48 8D 4D 40 E8";
constexpr size_t kWriterLea = 0, kProxyLea = 24, kCallSite = 46, kCallLen = 12, kResizeSite = 0xAE, kResizeCallOff = 9;
constexpr char kResizeCall[] = "45 33 C0 48 8D 4B 08 8B D7 E8 ?? ?? ?? ?? 48 8B 4B 08 4C 8B C7 49 8B D6 E8";
constexpr char kNameWriter[] =
    "48 89 5C 24 10 57 48 83 EC 30 F6 41 28 01 48 8B FA 48 8D 54 24 20 48 8B D9 74 ?? 48 8B 89 90 00 00 00 33 C0";
constexpr size_t kInnerOff = 0x90, kWriterOffset = 0x90, kWriterArray = 0x98, kArFlags = 0x28, kArFlags2 = 0x2A, kSerializeSlot = 0x170 / 8;

struct ByteArray { uint8_t* data; int32_t num, max; };
using SerializeObjFn = void (*)(void* obj, void* ar);
using NameWriterFn = void* (*)(void* ar, const uint64_t* name);
using ResizeToFn = void (*)(ByteArray* arr, int32_t newMax, int32_t oldMax);
using ArSerializeFn = void (*)(void* ar, const void* data, int64_t n);

NameWriterFn g_nameOrig = nullptr;
ResizeToFn g_resizeTo = nullptr;
void* g_writerVtable = nullptr;
bool g_installed = false;
std::atomic<int> g_mode{0};
std::atomic<bool> g_timers{false}, g_broken{false};
std::atomic<DWORD> g_thread{0};
#ifdef OPF_SELFTEST
uint8_t* g_site = nullptr;
#endif
thread_local void* t_proxy = nullptr;
thread_local int t_memo = 0;

struct NameBytes { uint32_t at, len; };
std::unordered_map<uint64_t, NameBytes> g_names;
std::vector<uint8_t> g_pool;
uint32_t g_memoFlags = 0;
struct LastSize { int32_t bytes; uint32_t save; };
std::unordered_map<void*, LastSize> g_lastSize;
constexpr size_t kMaxObjects = 1024;
uint32_t g_save = 0;
uint64_t g_lastCall = 0;
std::atomic<uint64_t> s_objects{0}, s_bytes{0}, s_ticks{0}, s_reserved{0}, s_hits{0}, s_misses{0}, s_verified{0}, s_different{0};

bool Counting() { return g_timers.load(std::memory_order_relaxed); }
uint32_t WriterFlags(const uint8_t* w) { return (w[kArFlags] & 0x80u) | ((w[kArFlags2] & 1u) << 8); }
uint8_t* Inner(void* proxy) { return *reinterpret_cast<uint8_t**>(static_cast<uint8_t*>(proxy) + kInnerOff); }
bool PlainWriter(const uint8_t* w) { return w && *reinterpret_cast<void* const*>(w) == g_writerVtable; }
ByteArray* WriterArray(uint8_t* w) { return *reinterpret_cast<ByteArray**>(w + kWriterArray); }
int64_t& WriterOffset(uint8_t* w) { return *reinterpret_cast<int64_t*>(w + kWriterOffset); }

void* NameWriterHook(void* ar, const uint64_t* name)
{
    if (ar != t_proxy || !t_memo || (static_cast<uint8_t*>(ar)[kArFlags] & 1)) return g_nameOrig(ar, name);
    uint8_t* const w = Inner(ar);
    if (const uint32_t f = WriterFlags(w); f != g_memoFlags) {
        g_names.clear(); g_pool.clear(); g_memoFlags = f;
    }
    if (const auto it = g_names.find(*name); it != g_names.end()) {
        reinterpret_cast<ArSerializeFn>((*reinterpret_cast<void***>(w))[kSerializeSlot])(w, g_pool.data() + it->second.at, it->second.len);
        if (Counting()) s_hits.fetch_add(1, std::memory_order_relaxed);
        return ar;
    }
    const int64_t off0 = WriterOffset(w);
    void* const r = g_nameOrig(ar, name);
    const int64_t off1 = WriterOffset(w);
    const ByteArray* const a = WriterArray(w);
    if (off1 > off0 && off1 - off0 <= 4096 && off1 == a->num) {
        const auto at = static_cast<uint32_t>(g_pool.size());
        g_pool.insert(g_pool.end(), a->data + off0, a->data + off1);
        g_names.emplace(*name, NameBytes{at, static_cast<uint32_t>(off1 - off0)});
    }
    if (Counting()) s_misses.fetch_add(1, std::memory_order_relaxed);
    return r;
}

void RunFix(void* obj, void* proxy, uint8_t* w)
{
    ByteArray* const a = WriterArray(w);
    if (const auto last = g_lastSize.find(obj); last != g_lastSize.end() && a->max < last->second.bytes && last->second.bytes > 0) {
        g_resizeTo(a, last->second.bytes, a->max);
        if (Counting()) s_reserved.fetch_add(1, std::memory_order_relaxed);
    }
    t_proxy = proxy;
    t_memo = 1;
    (*reinterpret_cast<SerializeObjFn*>(*reinterpret_cast<uint8_t**>(obj) + 0xD0))(obj, proxy);
    t_memo = 0;
    t_proxy = nullptr;
}

void SerializeThunk(void* obj, void* proxy)
{
    const auto stock = *reinterpret_cast<SerializeObjFn*>(*reinterpret_cast<uint8_t**>(obj) + 0xD0);
    const int mode = g_mode.load(std::memory_order_relaxed);
    uint8_t* const w = Inner(proxy);
    ByteArray* const a = PlainWriter(w) ? WriterArray(w) : nullptr;
    if (!mode || g_broken.load(std::memory_order_relaxed) || !a || a->num != 0 || WriterOffset(w) != 0 || t_proxy) {
        stock(obj, proxy);
        return;
    }
    const DWORD me = GetCurrentThreadId();
    DWORD owner = 0;
    if (!g_thread.compare_exchange_strong(owner, me) && owner != me) {
        stock(obj, proxy);
        return;
    }
    const uint64_t t0 = util::NowTicks();
    if (t0 - g_lastCall > util::QpcFreq()) {
        g_names.clear();
        g_pool.clear();
        ++g_save;
        for (auto it = g_lastSize.begin(); it != g_lastSize.end();)
            it = it->second.save + 1 < g_save ? g_lastSize.erase(it) : std::next(it);
        if (g_lastSize.size() > kMaxObjects) g_lastSize.clear();
    }
    RunFix(obj, proxy, w);
    g_lastSize[obj] = {a->num, g_save};
    g_lastCall = util::NowTicks();
    if (Counting()) {
        s_objects.fetch_add(1, std::memory_order_relaxed);
        s_bytes.fetch_add(static_cast<uint64_t>(a->num), std::memory_order_relaxed);
        s_ticks.fetch_add(g_lastCall - t0, std::memory_order_relaxed);
    }
}

bool Fail(const char* why) { Log("[savedata] %s: SaveDataBulk unavailable", why); return false; }

}  // namespace

bool InstallSaveDataBulk(bool beforeGameCode)
{
    if (g_installed) return true;
    const GameModule& game = Game();
    const auto sites = FindAll(game.text, ParsePattern(kSerializeSite));
    if (sites.size() != 1) {
        Log("[savedata] the save-data Serialize call found %zu times (expected 1): SaveDataBulk unavailable", sites.size());
        return false;
    }
    uint8_t* const site = sites[0];
    if (!MatchesAt(site + kResizeSite, ParsePattern(kResizeCall))) return Fail("the array ResizeTo call after it is not as expected");
    void* const writerVtable = RipTarget(site + kWriterLea, 3, 7);
    auto** const proxyVtable = reinterpret_cast<void**>(RipTarget(site + kProxyLea, 3, 7));
    uint8_t* const resizeTo = pat::FollowCall(site + kResizeSite + kResizeCallOff);
    if (!game.rdata.Contains(writerVtable) || !game.rdata.Contains(proxyVtable) || !resizeTo || !game.text.Contains(resizeTo))
        return Fail("the writer / proxy vtables or ResizeTo are not where expected");
    const Pattern nameWriter = ParsePattern(kNameWriter);
    void** slot = nullptr;
    int slots = 0;
    for (int i = 0; i < 0x80 && game.rdata.Contains(proxyVtable + i); ++i) {
        auto* const f = static_cast<uint8_t*>(proxyVtable[i]);
        if (!game.text.Contains(f)) break;
        if (game.text.Contains(f + nameWriter.size()) && MatchesAt(f, nameWriter)) { slot = proxyVtable + i; ++slots; }
    }
    if (slots != 1) {
        Log("[savedata] the proxy archive's FName writer found in %d vtable slots (expected 1): SaveDataBulk unavailable", slots);
        return false;
    }
    if (!beforeGameCode) return Fail("only installed while the game starts");

    uint8_t* const region = AllocNearGame(16);
    if (!region) return Fail("no memory near the game's code");
    uint8_t* const call = site + kCallSite;
    if (!util::FitsRel32(call + 8, region)) {
        FreeOwnCode(region);
        return Fail("the thunk is out of reach");
    }
    x64::Emitter em(region, 16);
    em.jmpAbs(reinterpret_cast<void*>(&SerializeThunk));
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, 16, "savedata"))
        return Fail("could not make thunk executable");

    uint8_t code[kCallLen] = {0x48, 0x8B, 0xCF, 0xE8, 0, 0, 0, 0, 0x0F, 0x1F, 0x40, 0x00};
    util::WriteUnaligned<int32_t>(code + 4, static_cast<int32_t>(region - (call + 8)));
    g_writerVtable = writerVtable;
    g_resizeTo = reinterpret_cast<ResizeToFn>(resizeTo);
    g_nameOrig = reinterpret_cast<NameWriterFn>(*slot);
    const rollback::PatchSite patchSites[2] = {
        rollback::PatchSite::MakePointer(slot, reinterpret_cast<void*>(&NameWriterHook)),
        rollback::PatchSite::MakeCode(call, code, kCallLen),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        patchSites, region, {}, /*liveExposed=*/!beforeGameCode, "savedata");
    if (!outcome.applied)
        return Fail(outcome.failedSite == 0 ? "the FName writer slot could not be written" : "the Serialize call could not be redirected");

    g_installed = true;
#ifdef OPF_SELFTEST
    g_site = call;
#endif
    Log("[savedata] save-data Serialize call exe+0x%llX redirected, FName writer slot exe+0x%llX (exe+0x%llX), ResizeTo exe+0x%llX: SaveDataBulk installed",
        static_cast<unsigned long long>(call - game.base), static_cast<unsigned long long>(reinterpret_cast<uint8_t*>(slot) - game.base),
        static_cast<unsigned long long>(reinterpret_cast<uint8_t*>(g_nameOrig) - game.base), static_cast<unsigned long long>(resizeTo - game.base));
    return true;
}

void SetSaveDataBulk(int mode, bool timers)
{
    if (mode) mode = 1;
    if (g_mode.exchange(mode) != mode && g_installed)
        Log("[savedata] SaveDataBulk %d%s", mode, mode == 2 ? " (verify: each object written both ways and compared)" : "");
    g_timers = timers;
}

void LogSaveDataBulkStats()
{
    const uint64_t n = s_objects.exchange(0), b = s_bytes.exchange(0), t = s_ticks.exchange(0), r = s_reserved.exchange(0),
                   h = s_hits.exchange(0), m = s_misses.exchange(0), v = s_verified.exchange(0), d = s_different.exchange(0);
    if (!n && !v && !d) return;
    if (g_timers.load(std::memory_order_relaxed) || d)
        Log("[savedata] since last report: %llu save-data objects written (%llu bytes, %.1f ms on the game thread), %llu arrays reserved, "
            "FNames %llu reused / %llu converted; verify %llu identical, %llu different; SaveDataBulk %d",
            static_cast<unsigned long long>(n), static_cast<unsigned long long>(b), util::TicksToMs(t), static_cast<unsigned long long>(r),
            static_cast<unsigned long long>(h), static_cast<unsigned long long>(m), static_cast<unsigned long long>(v),
            static_cast<unsigned long long>(d), g_broken.load() ? 0 : g_mode.load());
}

#ifdef OPF_SELFTEST
void SaveDataBulkTestSetup(void* writerVtable, void* nameOrig, void* resizeTo)
{
    g_writerVtable = writerVtable;
    g_nameOrig = reinterpret_cast<NameWriterFn>(nameOrig);
    g_resizeTo = reinterpret_cast<ResizeToFn>(resizeTo);
    g_lastSize.clear(); g_names.clear(); g_pool.clear();
    g_memoFlags = 0; g_broken = false; g_thread = 0; g_lastCall = 0;
    g_timers = writerVtable != nullptr;
}
void SaveDataBulkTestTimers(bool on) { g_timers = on; }
void SaveDataBulkTestCall(void* obj, void* proxy, int mode) { g_mode = mode; SerializeThunk(obj, proxy); }
void* SaveDataBulkTestNameHook() { return reinterpret_cast<void*>(&NameWriterHook); }
bool SaveDataBulkTestBroken() { return g_broken.load(); }
uint8_t* SaveDataBulkTestSite() { return g_site; }
void SaveDataBulkTestPeek(uint64_t& objects, uint64_t& hits, size_t& sizes) { objects = s_objects.load(); hits = s_hits.load(); sizes = g_lastSize.size(); }
void SaveDataBulkTestNewSave() { g_lastCall = 0; }
#endif

}  // namespace opf
