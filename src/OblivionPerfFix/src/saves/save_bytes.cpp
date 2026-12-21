// SaveBytesBulk & SaveBytesBulkRead: bulk-serializes plain TArray<uint8> during SaveGameToMemory and
// bulk-deserializes plain byte arrays via UE's own unversioned bulk branch on verified seekable memory archives.
// Also hooks ProcessScreenShots' read-back call for SaveThumbnailAsync.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "util.h"

#include <emmintrin.h>
#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <cstring>

namespace opf {
namespace {

constexpr char kArraySerialize[] =
    "48 89 54 24 10 55 53 56 57 41 54 41 55 41 57 48 8D AC 24 20 FF FF FF 48 81 EC E0 01 00 00 48 8B 05 ?? ?? ?? ?? "
    "48 33 C4 48 89 85 C8 00 00 00 4C 8B E9 48 89 4C 24 60 48 8D 8D 28 01 00 00 4C 89 4C 24 58 4D 8B F9 4D 8B E0 "
    "E8 ?? ?? ?? ?? 48 8D 8D 28 01 00 00 48 8B F0 E8 ?? ?? ?? ?? 49 8B 4D 78";
constexpr size_t kGetArchiveCall = 0x49;
constexpr char kByteSerialize[] =
    "48 89 5C 24 18 48 89 74 24 20 48 89 54 24 10 57 48 83 EC 30 48 8B D9 49 8B F0 48 8D 4C 24 48 E8 ?? ?? ?? ?? "
    "48 83 7B 70 00 48 8B F8 74 36 48 8B 10 48 8B C8 FF 52 78";
constexpr char kSaveToMemory[] =
    "48 89 5C 24 10 48 89 7C 24 18 55 48 8D AC 24 30 FF FF FF 48 81 EC D0 01 00 00 48 8B DA 48 8B F9 48 85 C9 0F 84";
constexpr char kReadBackCall[] = "48 8D 55 A7 89 45 EF 8B 45 9B 89 45 F3 E8 ?? ?? ?? ?? 0F B6 F0 45 32 F6";
constexpr size_t kReadBackCallOff = 13;

constexpr size_t kSerializeItemSlot = 0xB8, kArrayFlagsOff = 0x70, kInnerOff = 0x78, kElementSizeOff = 0x34;
constexpr size_t kEnumOff = 0x70, kFieldClassOff = 0x08, kCastFlagsOff = 0x10;
constexpr uint64_t kCastByteProperty = 0x40, kCastNumericProperty = 0x1000000;
constexpr size_t kFplbOff = 0x08, kFlags0 = 0x28, kFlags1 = 0x29, kFlags2 = 0x2A, kFlags3 = 0x2B;
constexpr size_t kCountBytesSlot = 0x10, kTellSlot = 0x28, kTotalSizeSlot = 0x30, kSerializeSlot = 0x170, kSeekSlot = 0x1A0;
constexpr int32_t kReadMinCount = 512;
constexpr uint8_t kFlagUnversioned = 0x40;

using ArraySerializeFn = void (*)(void* self, void* slot, void* value, const void* defaults);
using GetArchiveFn = uint8_t* (*)(void* const* slot);
using SaveToMemoryFn = bool (*)(void* saveGame, void* outBytes);
using ReadBackFn = bool (*)(void* viewport, void* bitmap, const void* rect);
using SerializeFn = void (*)(void* ar, void* data, int64_t length);
using CountBytesFn = void (*)(void* ar, size_t num, size_t max);
using TellFn = int64_t (*)(void* ar);
using SeekFn = void (*)(void* ar, int64_t pos);

struct ScriptArray { uint8_t* data; int32_t num, max; };

ArraySerializeFn g_arrayOrig = nullptr;
GetArchiveFn g_getArchive = nullptr;
void* g_byteSerialize = nullptr;
SaveToMemoryFn g_saveToMemory = nullptr;
ReadBackFn g_readBack = nullptr;
bool g_installed = false, g_bulkInstalled = false, g_readInstalled = false;
std::atomic<int> g_bulkRead{0}, g_bulk{0};
std::atomic<bool> g_timers{false}, s_anomalyLogged{false};
thread_local int t_depth = 0;
thread_local bool t_noBulk = false;
thread_local uint64_t t_bulkArrays = 0, t_bulkBytes = 0;
std::atomic<uint64_t> s_verified{0}, s_mismatch{0}, s_bulkArrays{0}, s_bulkBytes{0}, s_fallbacks{0};
std::atomic<uint64_t> s_saves{0}, s_saveTicks{0}, s_readBacks{0}, s_readBackTicks{0};
std::atomic<uint32_t> g_readBackThread{0};
std::atomic<uint64_t> s_readArrays{0}, s_readBytes{0}, s_readTicks{0}, s_rejFlags{0}, s_rejFast{0}, s_rejPeek{0}, s_rejSize{0},
                      s_readAnomalies{0}, s_readVerified{0}, s_readMismatch{0}, s_rejDishonest{0}, s_rejSeek{0};

constexpr int kBadVtables = 8;
std::atomic<void*> g_badVtable[kBadVtables] = {}, g_unprovenLogged[kBadVtables] = {};
std::atomic<int> g_numBadVtables{0}, g_numUnprovenLogged{0};

bool InList(const std::atomic<void*>* list, const std::atomic<int>& num, const void* vt)
{
    const int n = std::min(num.load(std::memory_order_acquire), kBadVtables);
    for (int i = 0; i < n; ++i)
        if (list[i].load(std::memory_order_acquire) == vt) return true;
    return false;
}

bool AddToList(std::atomic<void*>* list, std::atomic<int>& num, void* vt)
{
    const int k = num.fetch_add(1, std::memory_order_acq_rel);
    if (k >= kBadVtables) { num.store(kBadVtables, std::memory_order_release); return false; }
    list[k].store(vt, std::memory_order_release);
    return true;
}

bool PlainPositionMember(const uint8_t* c, bool load, int32_t& disp)
{
    if (c[0] != 0x48 || c[1] != (load ? 0x8B : 0x89)) return false;
    const uint8_t reg = load ? 0x01 : 0x11;
    if (c[2] == (0x80 | reg)) { disp = util::ReadUnaligned<int32_t>(c + 3); return c[7] == 0xC3; }
    if (c[2] == (0x40 | reg)) { disp = static_cast<int8_t>(c[3]); return c[4] == 0xC3; }
    return false;
}

bool ProxyForwarder(const uint8_t* c, int32_t& innerOff, int32_t& slot)
{
    if (c[0] != 0x48 || c[1] != 0x8B) return false;
    size_t i;
    if (c[2] == 0x89) { innerOff = util::ReadUnaligned<int32_t>(c + 3); i = 7; }
    else if (c[2] == 0x49) { innerOff = static_cast<int8_t>(c[3]); i = 4; }
    else return false;
    if (c[i] != 0x48 || c[i + 1] != 0x8B || c[i + 2] != 0x01) return false;
    i += 3;
    if (c[i] == 0x48) ++i;
    if (c[i] != 0xFF) return false;
    if (c[i + 1] == 0x60) { slot = c[i + 2]; return true; }
    if (c[i + 1] == 0xA0) { slot = util::ReadUnaligned<int32_t>(c + i + 2); return true; }
    return false;
}

bool SeekableByCodeUnguarded(const uint8_t* ar)
{
    for (int depth = 0; depth < 4 && ar; ++depth) {
        const uint8_t* const* const vt = *reinterpret_cast<const uint8_t* const* const*>(ar);
        const uint8_t *const tell = vt[kTellSlot / 8], *const seek = vt[kSeekSlot / 8];
        int32_t dTell = 0, dSeek = 0;
        if (PlainPositionMember(tell, true, dTell)) return PlainPositionMember(seek, false, dSeek) && dTell == dSeek && dTell >= 8;
        int32_t iTell = 0, iSeek = 0, sTell = 0, sSeek = 0;
        if (!ProxyForwarder(tell, iTell, sTell) || !ProxyForwarder(seek, iSeek, sSeek)) return false;
        if (iTell != iSeek || iTell < 8 || sTell != static_cast<int32_t>(kTellSlot) || sSeek != static_cast<int32_t>(kSeekSlot)) return false;
        ar = *reinterpret_cast<const uint8_t* const*>(ar + iTell);
    }
    return false;
}

bool SeekableByCode(const uint8_t* ar)
{
    __try {
        return SeekableByCodeUnguarded(ar);
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

template <class T> T Slot(void* object, size_t offset) { return reinterpret_cast<T>((*reinterpret_cast<void***>(object))[offset / 8]); }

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

bool IsByteArrayProp(void* self, uint64_t requiredCastMask)
{
    uint8_t* const p = static_cast<uint8_t*>(self);
    if (p[kArrayFlagsOff] & 1) return false;
    uint8_t* const inner = *reinterpret_cast<uint8_t**>(p + kInnerOff);
    if (!inner || (*reinterpret_cast<void***>(inner))[kSerializeItemSlot / 8] != g_byteSerialize) return false;
    const uint8_t* const cls = *reinterpret_cast<uint8_t**>(inner + kFieldClassOff);
    if (!cls || (*reinterpret_cast<const uint64_t*>(cls + kCastFlagsOff) & requiredCastMask) != requiredCastMask) return false;
    return *reinterpret_cast<void**>(inner + kEnumOff) == nullptr && *reinterpret_cast<int32_t*>(inner + kElementSizeOff) == 1;
}

bool CanBulk(void* self, void* slot, uint8_t*& ar)
{
    if (t_depth <= 0 || t_noBulk || g_bulk.load(std::memory_order_relaxed) <= 0) return false;
    if (!IsByteArrayProp(self, kCastByteProperty)) return false;
    void* const slotValue = slot;
    ar = g_getArchive(&slotValue);
    if (!ar || (ar[kFlags0] & 0x55) != 0x04 || (ar[kFlags2] & 1) || (ar[kFlags3] & 0x80)) return false;
    const uintptr_t* const fplb = *reinterpret_cast<const uintptr_t* const*>(ar + kFplbOff);
    return fplb && fplb[0] + 1 > fplb[1];
}

bool PlainLoadingArchive(const uint8_t* ar)
{
    return (ar[kFlags0] & 0x5D) == 0x01 && !(ar[kFlags1] & 0x02) && !(ar[kFlags2] & 0x01) && !(ar[kFlags3] & 0x84);
}

struct FlagFlip {
    uint8_t* flags;
    explicit FlagFlip(uint8_t* ar) : flags(ar + kFlags0) { *flags = static_cast<uint8_t>(*flags | kFlagUnversioned); }
    ~FlagFlip() { *flags = static_cast<uint8_t>(*flags & ~kFlagUnversioned); }
    FlagFlip(const FlagFlip&) = delete;
    FlagFlip& operator=(const FlagFlip&) = delete;
};

bool TryBulkRead(void* self, void* slot, void* value, const void* defaults)
{
    if (!IsByteArrayProp(self, kCastByteProperty | kCastNumericProperty)) return false;
    void* const slotValue = slot;
    uint8_t* const ar = g_getArchive(&slotValue);
    if (!ar) return false;
    if (!PlainLoadingArchive(ar)) {
        if ((ar[kFlags0] & 0x41) == 0x01) s_rejFlags.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    void* const vtable = *reinterpret_cast<void* const*>(ar);
    if (InList(g_badVtable, g_numBadVtables, vtable)) { s_rejDishonest.fetch_add(1, std::memory_order_relaxed); return false; }
    const uintptr_t* const fplb = *reinterpret_cast<const uintptr_t* const*>(ar + kFplbOff);
    if (!fplb || fplb[0] + 1 <= fplb[1]) { s_rejFast.fetch_add(1, std::memory_order_relaxed); return false; }
    if (!SeekableByCode(ar)) {
        s_rejSeek.fetch_add(1, std::memory_order_relaxed);
        if (!InList(g_unprovenLogged, g_numUnprovenLogged, vtable) && AddToList(g_unprovenLogged, g_numUnprovenLogged, vtable))
            Log("[savestall] SaveBytesBulkRead: an archive type (vtable exe+0x%llX) whose Tell / Seek are not a plain position member: "
                "left to the game (nothing read ahead)", static_cast<unsigned long long>(static_cast<const uint8_t*>(vtable) - Game().base));
        return false;
    }
    const int64_t pos = Slot<TellFn>(ar, kTellSlot)(ar);
    const int64_t total = Slot<TellFn>(ar, kTotalSizeSlot)(ar);
    if (pos < 0 || total - pos < 4) { s_rejPeek.fetch_add(1, std::memory_order_relaxed); return false; }
    int32_t n = 0;
    Slot<SerializeFn>(ar, kSerializeSlot)(ar, &n, 4);
    const int64_t afterPeek = Slot<TellFn>(ar, kTellSlot)(ar);
    Slot<SeekFn>(ar, kSeekSlot)(ar, pos);
    if (afterPeek != pos + 4 || Slot<TellFn>(ar, kTellSlot)(ar) != pos) {
        AddToList(g_badVtable, g_numBadVtables, vtable);
        s_rejDishonest.fetch_add(1, std::memory_order_relaxed);
        s_readAnomalies.fetch_add(1, std::memory_order_relaxed);
        Log("[savestall] SaveBytesBulkRead: an archive (vtable exe+0x%llX) did not move by 4 over the peek (Tell after the peek %lld, after the Seek %lld, "
            "wanted %lld + 4 / %lld): this archive type is left to the game from now on",
            static_cast<unsigned long long>(static_cast<const uint8_t*>(vtable) - Game().base), static_cast<long long>(afterPeek),
            static_cast<long long>(Slot<TellFn>(ar, kTellSlot)(ar)), static_cast<long long>(pos), static_cast<long long>(pos));
        return false;
    }
    if (n < kReadMinCount || static_cast<int64_t>(n) > total - pos - 4) { s_rejSize.fetch_add(1, std::memory_order_relaxed); return false; }
    auto* const arr = static_cast<ScriptArray*>(value);
    const uint64_t t0 = util::NowTicks();
    {
        FlagFlip flip(ar);
        g_arrayOrig(self, slot, value, defaults);
    }
    Slot<CountBytesFn>(ar, kCountBytesSlot)(ar, static_cast<size_t>(arr->num), static_cast<size_t>(arr->max));
    s_readArrays.fetch_add(1, std::memory_order_relaxed);
    s_readBytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
    s_readTicks.fetch_add(util::NowTicks() - t0, std::memory_order_relaxed);
    if (arr->num != n || (ar[kFlags1] & 0x02)) {
        if (arr->data && arr->num > 0) memset(arr->data, 0, static_cast<size_t>(arr->num));
        s_readAnomalies.fetch_add(1, std::memory_order_relaxed);
        if (!s_anomalyLogged.exchange(true))
            Log("[savestall] SaveBytesBulkRead anomaly: count peeked %d, array holds %d, archive error bit %d", n, arr->num, (ar[kFlags1] >> 1) & 1);
    }
    return true;
}

void ArraySerializeHook(void* self, void* slot, void* value, const void* defaults)
{
    uint8_t* ar = nullptr;
    if (!CanBulk(self, slot, ar)) {
        if (g_bulkRead.load(std::memory_order_relaxed) > 0 && TryBulkRead(self, slot, value, defaults)) return;
        if (t_depth > 0) s_fallbacks.fetch_add(1, std::memory_order_relaxed);
        g_arrayOrig(self, slot, value, defaults);
        return;
    }
    auto* const arr = static_cast<ScriptArray*>(value);
    int32_t n = arr->num;
    Slot<SerializeFn>(ar, kSerializeSlot)(ar, &n, 4);
    Slot<CountBytesFn>(ar, kCountBytesSlot)(ar, static_cast<size_t>(arr->num), static_cast<size_t>(arr->max));
    if (arr->num > 0) Slot<SerializeFn>(ar, kSerializeSlot)(ar, arr->data, arr->num);
    ++t_bulkArrays;
    t_bulkBytes += static_cast<uint64_t>(arr->num);
    s_bulkArrays.fetch_add(1, std::memory_order_relaxed);
    s_bulkBytes.fetch_add(static_cast<uint64_t>(arr->num), std::memory_order_relaxed);
}

bool SaveToMemoryHook(void* saveGame, void* outBytes)
{
    CreateAheadDropAll(0);
    ++t_depth;
    const uint64_t t0 = util::NowTicks();
    const bool ok = g_saveToMemory(saveGame, outBytes);
    const uint64_t dt = util::NowTicks() - t0;
    --t_depth;
    s_saves.fetch_add(1, std::memory_order_relaxed);
    s_saveTicks.fetch_add(dt, std::memory_order_relaxed);
    return ok;
}

bool ReadBackHook(void* viewport, void* bitmap, const void* rect)
{
    g_readBackThread.store(GetCurrentThreadId(), std::memory_order_relaxed);
    const uint64_t t0 = util::NowTicks();
    if (SaveThumbTakeOver(viewport, rect)) return false;
    const bool ok = g_readBack(viewport, bitmap, rect);
    const uint64_t dt = util::NowTicks() - t0;
    s_readBacks.fetch_add(1, std::memory_order_relaxed);
    s_readBackTicks.fetch_add(dt, std::memory_order_relaxed);
    return ok;
}

bool Fail(const char* why) { Log("[savestall] %s: SaveBytesBulk / SaveThumbnailAsync unavailable", why); return false; }

uint8_t* MakeThunk(void* target)
{
    uint8_t* const region = AllocNearGame(16);
    if (!region) return nullptr;
    x64::Emitter em(region, 16);
    em.jmpAbs(target);
    if (!em.ok() || !rollback::SealExecMemoryOrFree(region, 16, "savestall")) return nullptr;
    return region;
}

}  // namespace

bool SaveCallSiteValid(const GameModule& game, const uint8_t* call)
{
    if (!game.text.Contains(call) || !game.text.Contains(call + 5 + 8) || call[0] != 0xE8) return false;
    if (!PrimaryFunction(game, call)) return false;
    for (int i = 0; i < 7; ++i)
        if (call[5 + i] == 0x84 && call[6 + i] == 0xC0) return true;
    return false;
}

bool SaveBytesReadInstalled() { return g_readInstalled; }

bool SaveBytesReadBranchOk(const uint8_t* arrayFn)
{
    static constexpr struct { size_t off; uint8_t len; uint8_t bytes[6]; } kChecks[] = {
        {0x66, 4, {0x0F, 0xB6, 0x78, 0x28}},
        {0xA7, 6, {0x40, 0xF6, 0xC7, 0x40, 0x0F, 0x84}},
        {0xB9, 5, {0x48, 0x0F, 0xBA, 0xE1, 0x18}},
        {0x221, 6, {0xFF, 0x90, 0x70, 0x01, 0x00, 0x00}},
    };
    for (const auto& c : kChecks)
        if (memcmp(arrayFn + c.off, c.bytes, c.len) != 0) return false;
    return true;
}

bool InstallSaveBytes(bool beforeGameCode, bool bulk, bool thumb, bool bulkRead)
{
    if (g_installed) return true;
    if (!bulk && !thumb && !bulkRead) return false;
    const uint64_t install0 = util::NowTicks();
    const GameModule& game = Game();
    std::vector<uint8_t*> arrayHits, byteHits, saveHits, readHits;
    if (bulk || bulkRead) {
        arrayHits = FindAnchored(game.text, kArraySerialize, 17);
        byteHits = FindAnchored(game.text, kByteSerialize, 22);
        if (arrayHits.size() != 1 || byteHits.size() != 1) {
            Log("[savestall] FArrayProperty::SerializeItem found %zu times, FByteProperty::SerializeItem %zu "
                "(expected 1 each): SaveBytesBulk / SaveBytesBulkRead unavailable", arrayHits.size(), byteHits.size());
            bulk = bulkRead = false;
        }
    }
    if (bulk) {
        saveHits = FindAnchored(game.text, kSaveToMemory, 13);
        if (saveHits.size() != 1) {
            Log("[savestall] SaveGameToMemory found %zu times (expected 1): SaveBytesBulk unavailable", saveHits.size());
            bulk = false;
        }
    }
    if (bulkRead && !SaveBytesReadBranchOk(arrayHits[0])) {
        Log("[savestall] SaveBytesBulkRead unavailable: the array function's bulk branch is not as expected");
        bulkRead = false;
    }
    if (thumb) {
        readHits = FindAnchored(game.text, kReadBackCall, 3);
        if (readHits.size() != 1) {
            Log("[savestall] the screenshot read-back call found %zu times (expected 1): SaveThumbnailAsync unavailable", readHits.size());
            thumb = false;
        }
    }
    if (!bulk && !thumb && !bulkRead) return false;
    if (!beforeGameCode) return Fail("only installed while the game starts");

    uint8_t *arrayFn = nullptr, *getArchive = nullptr, *saveFn = nullptr;
    std::vector<void**> slots;
    std::vector<uint8_t*> calls;
    double scanMs = 0;
    if (bulk || bulkRead) {
        arrayFn = arrayHits[0];
        getArchive = pat::FollowCall(arrayFn + kGetArchiveCall);
        static constexpr uint8_t kGetArchiveBody[] = {0x48, 0x8B, 0x01, 0x48, 0x8B, 0x00, 0x48, 0x8B, 0x40, 0x08, 0xC3};
        if (getArchive && game.text.Contains(getArchive) && memcmp(getArchive, kGetArchiveBody, sizeof kGetArchiveBody) == 0) {
            for (uint8_t* q = game.rdata.begin; q + 8 <= game.rdata.end; q += 8) {
                auto** const s = reinterpret_cast<void**>(q);
                if (*s == arrayFn && game.text.Contains(s[-1]) && game.text.Contains(s[1])) slots.push_back(s);
            }
            if (slots.empty() || slots.size() > 4) {
                Log("[savestall] %zu vtable slots hold FArrayProperty::SerializeItem (expected 1-4): SaveBytesBulk / SaveBytesBulkRead unavailable", slots.size());
                bulk = bulkRead = false;
            }
        } else {
            Log("[savestall] GetUnderlyingArchive is not as expected: SaveBytesBulk / SaveBytesBulkRead unavailable");
            bulk = bulkRead = false;
        }
    }
    if (bulk) {
        saveFn = saveHits[0];
        const uint64_t scan0 = util::NowTicks();
        std::vector<uint8_t*> hits;
        const __m128i e8 = _mm_set1_epi8(static_cast<char>(0xE8));
        uint8_t* p = game.text.begin;
        for (; p + 20 <= game.text.end; p += 16) {
            unsigned m = static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), e8)));
            while (m) {
                unsigned long bit;
                _BitScanForward(&bit, m);
                m &= m - 1;
                uint8_t* const c = p + bit;
                if (util::ReadRel32(c + 1) == saveFn) hits.push_back(c);
            }
        }
        for (; p + 5 <= game.text.end; ++p)
            if (*p == 0xE8 && util::ReadRel32(p + 1) == saveFn) hits.push_back(p);
        scanMs = util::TicksToMs(util::NowTicks() - scan0);
        for (uint8_t* c : hits) {
            if (SaveCallSiteValid(game, c)) calls.push_back(c);
            else Log("[savestall] a call-like byte sequence to SaveGameToMemory at exe+0x%X is not a checked call site: left alone",
                     static_cast<unsigned>(c - game.base));
        }
        if (calls.empty() || calls.size() > 8) {
            Log("[savestall] %zu checked calls to SaveGameToMemory (expected 1-8): SaveBytesBulk unavailable", calls.size());
            bulk = false;
        }
    }
    if (!bulk && !thumb && !bulkRead) return false;
    const bool arrays = bulk || bulkRead;
    uint8_t* const saveThunk = bulk ? MakeThunk(reinterpret_cast<void*>(&SaveToMemoryHook)) : nullptr;
    uint8_t* const readThunk = thumb ? MakeThunk(reinterpret_cast<void*>(&ReadBackHook)) : nullptr;
    if ((bulk && !saveThunk) || (thumb && !readThunk)) {
        if (saveThunk) FreeOwnCode(saveThunk);
        if (readThunk) FreeOwnCode(readThunk);
        return Fail("no free memory near the game's code");
    }
    if (arrays) {
        std::vector<rollback::PatchSite> arraySites;
        arraySites.reserve((bulk ? calls.size() : 0) + slots.size());
        if (bulk) {
            for (uint8_t* c : calls) {
                if (!util::FitsRel32(c + 5, saveThunk)) {
                    FreeOwnCode(saveThunk);
                    if (readThunk) FreeOwnCode(readThunk);
                    return Fail("a SaveGameToMemory call could not be redirected");
                }
                const auto rel32 = static_cast<int32_t>(saveThunk - (c + 5));
                arraySites.push_back(rollback::PatchSite::MakeCode(c + 1, &rel32, 4));
            }
            g_saveToMemory = reinterpret_cast<SaveToMemoryFn>(saveFn);
        }
        for (void** s : slots)
            arraySites.push_back(rollback::PatchSite::MakePointer(s, reinterpret_cast<void*>(&ArraySerializeHook)));
        g_arrayOrig = reinterpret_cast<ArraySerializeFn>(arrayFn);
        g_getArchive = reinterpret_cast<GetArchiveFn>(getArchive);
        g_byteSerialize = byteHits[0];
        const rollback::RollbackOutcome arrayOut = rollback::ApplyPatchTransaction(arraySites, saveThunk, {}, /*liveExposed=*/false, "savestall");
        if (!arrayOut.applied) {
            if (readThunk) FreeOwnCode(readThunk);
            if (arrayOut.canClearOriginals) { g_arrayOrig = nullptr; g_saveToMemory = nullptr; }
            return Fail(arrayOut.failedSite < (bulk ? calls.size() : 0) ? "a SaveGameToMemory call could not be redirected" : "a vtable slot could not be written");
        }
    }
    bool thumbOn = false;
    if (thumb) {
        uint8_t* const call = readHits[0] + kReadBackCallOff;
        uint8_t* const target = pat::FollowCall(call);
        if (target && game.text.Contains(target) && util::FitsRel32(call + 5, readThunk)) {
            const auto rel32 = static_cast<int32_t>(readThunk - (call + 5));
            const rollback::PatchSite readSite = rollback::PatchSite::MakeCode(call + 1, &rel32, 4);
            g_readBack = reinterpret_cast<ReadBackFn>(target);
            const rollback::RollbackOutcome thumbOut = rollback::ApplyPatchTransaction(
                std::span<const rollback::PatchSite>(&readSite, 1), readThunk, {}, /*liveExposed=*/false, "savestall");
            if (thumbOut.applied) {
                thumbOn = InstallSaveThumbAsync(call, target);
            } else {
                if (thumbOut.canClearOriginals) g_readBack = nullptr;
                Log("[savestall] the screenshot read-back call could not be redirected: SaveThumbnailAsync unavailable");
            }
        } else {
            FreeOwnCode(readThunk);
            Log("[savestall] the screenshot read-back call could not be redirected: SaveThumbnailAsync unavailable");
        }
    }
    g_bulkInstalled = bulk;
    g_readInstalled = bulkRead;
    g_installed = arrays || g_readBack;
    if (bulkRead)
        Log("[savestall] FArrayProperty::SerializeItem exe+0x%X: the bulk branch's four byte checks hold, SaveBytesBulkRead installed (%zu vtable slots)",
            static_cast<unsigned>(arrayFn - game.base), slots.size());
    if (bulk)
        Log("[savestall] FArrayProperty::SerializeItem exe+0x%X (%zu vtable slots), FByteProperty::SerializeItem exe+0x%X, "
            "SaveGameToMemory exe+0x%X (%zu calls, found in %.1f ms): SaveBytesBulk installed",
            static_cast<unsigned>(arrayFn - game.base), slots.size(), static_cast<unsigned>(byteHits[0] - game.base),
            static_cast<unsigned>(saveFn - game.base), calls.size(), scanMs);
    Log("[savestall] read-back call %s; %.1f ms in all", g_readBack ? (thumbOn ? "redirected, SaveThumbnailAsync installed" : "redirected (timer only)")
                                                                    : "not redirected", util::TicksToMs(util::NowTicks() - install0));
    return g_installed;
}

void SetSaveBytes(int bulk, bool timers, int thumbAsync, int bulkRead)
{
    if (!g_installed) return;
    SetSaveThumbAsync(thumbAsync, timers);
    bulk = bulk != 0;
    bulkRead = bulkRead != 0;
    timers = false;
    if (!g_readInstalled) bulkRead = 0;
    if (g_bulkRead.exchange(bulkRead) != bulkRead)
        Log("[savestall] %s", bulkRead == 2 ? "SaveBytesBulkRead 2: byte arrays read in one piece, and each also read the game's way and compared"
                              : bulkRead ? "SaveBytesBulkRead on: a save's byte arrays are read in one piece"
                                         : "SaveBytesBulkRead off: a save's byte arrays are read byte by byte, as before");
    if (g_bulk.exchange(bulk) != bulk && g_bulkInstalled)
        Log("[savestall] %s", bulk == 2 ? "SaveBytesBulk 2: in one piece, and every SaveGameToMemory also written the game's way and compared"
                              : bulk ? "SaveBytesBulk on: a save's byte arrays are written in one piece"
                                     : "SaveBytesBulk off: a save's byte arrays are written byte by byte, as before");
    if (g_timers.exchange(timers) != timers) Log("[savestall] SaveStallTimers %s", timers ? "on" : "off");
}

void LogSaveBytesStats()
{
    const uint64_t saves = s_saves.exchange(0), ticks = s_saveTicks.exchange(0), arrays = s_bulkArrays.exchange(0),
                   bytes = s_bulkBytes.exchange(0), falls = s_fallbacks.exchange(0), reads = s_readBacks.exchange(0),
                   readTicks = s_readBackTicks.exchange(0), verified = s_verified.exchange(0), mismatch = s_mismatch.exchange(0);
    LogSaveThumbStats();
    {
        const uint64_t ra = s_readArrays.exchange(0), rb = s_readBytes.exchange(0), rt = s_readTicks.exchange(0), rf = s_rejFlags.exchange(0),
                       rq = s_rejFast.exchange(0), rp = s_rejPeek.exchange(0), rs = s_rejSize.exchange(0), an = s_readAnomalies.exchange(0),
                       rv = s_readVerified.exchange(0), rm = s_readMismatch.exchange(0), rd = s_rejDishonest.exchange(0), rk = s_rejSeek.exchange(0);
        if (ra || rf || rq || rp || rs || an || rd || rk)
            Log("[savestall] reads: %llu byte arrays (%llu bytes, %.1f ms) in one piece, left to the game: %llu (flags %llu, fast-path %llu, "
                "seek not plain %llu, peek %llu, size %llu, archive type refused %llu), %llu anomalies",
                static_cast<unsigned long long>(ra), static_cast<unsigned long long>(rb), util::TicksToMs(rt),
                static_cast<unsigned long long>(rf + rq + rk + rp + rs + rd), static_cast<unsigned long long>(rf),
                static_cast<unsigned long long>(rq), static_cast<unsigned long long>(rk), static_cast<unsigned long long>(rp),
                static_cast<unsigned long long>(rs), static_cast<unsigned long long>(rd), static_cast<unsigned long long>(an));
        if (rv || rm)
            Log("[savestall] read verify: %llu arrays identical, %llu different", static_cast<unsigned long long>(rv), static_cast<unsigned long long>(rm));
    }
    if (verified || mismatch)
        Log("[savestall] verify: %llu SaveGameToMemory outputs identical, %llu different",
            static_cast<unsigned long long>(verified), static_cast<unsigned long long>(mismatch));
    if (saves || reads)
        Log("[savestall] since last report: %llu SaveGameToMemory calls (%.1f ms), %llu byte arrays (%llu bytes) in one piece, "
            "%llu other arrays the game's way; %llu screenshot read-backs (%.1f ms)",
            static_cast<unsigned long long>(saves), util::TicksToMs(ticks), static_cast<unsigned long long>(arrays),
            static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(falls), static_cast<unsigned long long>(reads),
            util::TicksToMs(readTicks));
}

#ifdef OPF_SELFTEST
void SaveBytesTestSetup(void* arrayOrig, void* getArchive, void* byteSerialize, bool bulk, int bulkRead)
{
    g_arrayOrig = reinterpret_cast<ArraySerializeFn>(arrayOrig);
    g_getArchive = reinterpret_cast<GetArchiveFn>(getArchive);
    g_byteSerialize = byteSerialize;
    g_bulk = bulk ? 1 : 0;
    g_bulkRead = bulkRead;
    for (auto& v : g_badVtable) v.store(nullptr);
    g_numBadVtables = 0;
}

bool SaveBytesSeekableTest(const void* archive) { return SeekableByCode(static_cast<const uint8_t*>(archive)); }

void SaveBytesTestCall(void* self, void* slot, void* value, bool inSave)
{
    if (inSave) ++t_depth;
    ArraySerializeHook(self, slot, value, nullptr);
    if (inSave) --t_depth;
}
#endif

}  // namespace opf
