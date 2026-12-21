// Centralized UE 5.3 runtime reflection helpers (FNamePool decoding, UStruct/FField/FProperty/UFunction walking).
#include "ue_reflect.h"

#include <atomic>
#include <cctype>
#include <cstring>

namespace opf::ue {
namespace {

std::atomic<const uint8_t*> g_poolOverride{nullptr};
std::atomic<const uint8_t*> g_poolCached{nullptr};
std::atomic<bool> g_poolSearched{false};

inline bool AsciiEq(const char* a, size_t aLen, std::string_view b, bool ci) noexcept
{
    if (aLen != b.size()) return false;
    if (!ci) return std::memcmp(a, b.data(), aLen) == 0;
    for (size_t i = 0; i < aLen; ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

}  // namespace

void SetFNamePoolOverrideForTest(const uint8_t* pool) noexcept
{
    g_poolOverride.store(pool, std::memory_order_release);
}

const uint8_t* GetFNamePool() noexcept
{
    if (const uint8_t* ov = g_poolOverride.load(std::memory_order_acquire)) return ov;
    if (const uint8_t* c = g_poolCached.load(std::memory_order_acquire)) return c;
    if (g_poolSearched.load(std::memory_order_acquire)) return nullptr;
    const GameModule& g = Game();
    if (!g.data.begin) return nullptr;
    const uint8_t* found = FindFNamePool(g);
    if (found) g_poolCached.store(found, std::memory_order_release);
    g_poolSearched.store(true, std::memory_order_release);
    return found;
}

size_t ReadFName(uint32_t compIdx, char* out, size_t cap) noexcept
{
    if (!out || cap < 2) return 0;
    out[0] = '\0';
    const uint8_t* const pool = GetFNamePool();
    if (!pool) return 0;

    // FNamePool layout: [0..7] FRWLock, [8..11] CurrentBlock, [12..15] CurrentByteCursor, [16..] Blocks[8192].
    const uint32_t blockIdx = compIdx >> 16;
    const uint32_t byteOff = (compIdx & 0xFFFFu) * 2u;
    uint32_t curBlock = 0;
    if (!SafeReadAt(pool, 8, curBlock) || blockIdx > curBlock || blockIdx >= 8192u) return 0;

    const uint8_t* const block = SafeReadPtr(pool, 16 + static_cast<ptrdiff_t>(blockIdx) * 8);
    if (!block) return 0;

    uint16_t hdr = 0;
    if (!SafeReadAt(block, static_cast<ptrdiff_t>(byteOff), hdr)) return 0;
    const bool isWide = (hdr & 1u) != 0;
    const size_t len = static_cast<size_t>(hdr >> 6);
    if (len == 0 || len >= 1024u) return 0;

    const size_t copyLen = len < cap - 1 ? len : cap - 1;
    const uint8_t* const payload = block + byteOff + 2;
    if (!isWide) {
        if (!SafeCopyRead(out, payload, copyLen)) {
            out[0] = '\0';
            return 0;
        }
        out[copyLen] = '\0';
        return copyLen;
    }

    uint16_t wbuf[256];
    const size_t n = copyLen < 255 ? copyLen : 255;
    if (!SafeCopyRead(wbuf, payload, n * sizeof(uint16_t))) {
        out[0] = '\0';
        return 0;
    }
    for (size_t i = 0; i < n; ++i) {
        out[i] = wbuf[i] < 0x80u ? static_cast<char>(wbuf[i]) : '?';
    }
    out[n] = '\0';
    return n;
}

bool FNameEquals(uint32_t compIdx, std::string_view want, bool caseInsensitive) noexcept
{
    char buf[256];
    const size_t n = ReadFName(compIdx, buf, sizeof buf);
    return n > 0 && AsciiEq(buf, n, want, caseInsensitive);
}

size_t ReadObjectName(const void* uobj, char* out, size_t cap) noexcept
{
    const NameId id = NameOf(uobj);
    return ReadFName(id.index, out, cap);
}

bool ObjectNameEquals(const void* uobj, std::string_view want, bool caseInsensitive) noexcept
{
    const NameId id = NameOf(uobj);
    return FNameEquals(id.index, want, caseInsensitive);
}

const uint8_t* FindSuperById(const void* ustruct, const NameId& className, int maxDepth) noexcept
{
    if (!ustruct || !className.valid()) return nullptr;
    const auto* cur = static_cast<const uint8_t*>(ustruct);
    for (int d = 0; cur && d < maxDepth; ++d) {
        if (NameOf(cur) == className) return cur;
        cur = SuperOf(cur);
    }
    return nullptr;
}

const uint8_t* FindSuperByName(const void* ustruct, std::string_view className, int maxDepth) noexcept
{
    if (!ustruct || className.empty()) return nullptr;
    const auto* cur = static_cast<const uint8_t*>(ustruct);
    for (int d = 0; cur && d < maxDepth; ++d) {
        if (ObjectNameEquals(cur, className)) return cur;
        cur = SuperOf(cur);
    }
    return nullptr;
}

const uint8_t* FindPropertyById(const void* ustruct, const NameId& propName, bool walkSuper,
                                int maxDepth, int maxProps) noexcept
{
    if (!ustruct || !propName.valid()) return nullptr;
    const auto* cur = static_cast<const uint8_t*>(ustruct);
    const int depthLimit = walkSuper ? maxDepth : 1;
    for (int d = 0; cur && d < depthLimit; ++d) {
        const uint8_t* f = SafeReadPtr(cur, static_cast<ptrdiff_t>(kStructChildProperties));
        for (int i = 0; f && i < maxProps; ++i) {
            if (FieldNameOf(f) == propName) return f;
            f = SafeReadPtr(f, static_cast<ptrdiff_t>(kFFieldNext));
        }
        cur = SuperOf(cur);
    }
    return nullptr;
}

const uint8_t* FindPropertyByName(const void* ustruct, std::string_view propName, bool walkSuper,
                                  int maxDepth, int maxProps) noexcept
{
    if (!ustruct || propName.empty()) return nullptr;
    const auto* cur = static_cast<const uint8_t*>(ustruct);
    const int depthLimit = walkSuper ? maxDepth : 1;
    for (int d = 0; cur && d < depthLimit; ++d) {
        const uint8_t* f = SafeReadPtr(cur, static_cast<ptrdiff_t>(kStructChildProperties));
        for (int i = 0; f && i < maxProps; ++i) {
            const NameId fid = FieldNameOf(f);
            if (fid.number == 0 && FNameEquals(fid.index, propName)) return f;
            f = SafeReadPtr(f, static_cast<ptrdiff_t>(kFFieldNext));
        }
        cur = SuperOf(cur);
    }
    return nullptr;
}

static int32_t ExtractPropOffset(const uint8_t* f, int32_t expectedElemSize, int32_t maxOffset) noexcept
{
    if (!f) return -1;
    int32_t off = -1;
    if (!SafeReadAt(f, static_cast<ptrdiff_t>(kPropOffset), off) || off < 0 || off >= maxOffset) return -1;
    if (expectedElemSize > 0) {
        int32_t es = 0;
        if (!SafeReadAt(f, static_cast<ptrdiff_t>(kPropElementSize), es) || es != expectedElemSize) return -1;
    }
    return off;
}

int32_t PropOffset(const void* ustruct, const NameId& propName, int32_t expectedElemSize,
                   bool walkSuper, int32_t maxOffset) noexcept
{
    return ExtractPropOffset(FindPropertyById(ustruct, propName, walkSuper), expectedElemSize, maxOffset);
}

int32_t PropOffsetByName(const void* ustruct, std::string_view propName, int32_t expectedElemSize,
                         bool walkSuper, int32_t maxOffset) noexcept
{
    return ExtractPropOffset(FindPropertyByName(ustruct, propName, walkSuper), expectedElemSize, maxOffset);
}

const uint8_t* ObjectPropClass(const void* fprop) noexcept
{
    return SafeReadPtr(fprop, static_cast<ptrdiff_t>(kObjPropClass));
}

const uint8_t* FindFunctionById(const void* ustruct, const NameId& fnName, bool walkSuper,
                                int maxDepth, int maxFields) noexcept
{
    if (!ustruct || !fnName.valid()) return nullptr;
    const auto* cur = static_cast<const uint8_t*>(ustruct);
    const int depthLimit = walkSuper ? maxDepth : 1;
    for (int d = 0; cur && d < depthLimit; ++d) {
        const uint8_t* f = SafeReadPtr(cur, static_cast<ptrdiff_t>(kStructChildren));
        for (int i = 0; f && i < maxFields; ++i) {
            if (NameOf(f) == fnName) return f;
            f = SafeReadPtr(f, static_cast<ptrdiff_t>(kUFieldNext));
        }
        cur = SuperOf(cur);
    }
    return nullptr;
}

const uint8_t* FindFunctionByName(const void* ustruct, std::string_view fnName, bool walkSuper,
                                  int maxDepth, int maxFields) noexcept
{
    if (!ustruct || fnName.empty()) return nullptr;
    const auto* cur = static_cast<const uint8_t*>(ustruct);
    const int depthLimit = walkSuper ? maxDepth : 1;
    for (int d = 0; cur && d < depthLimit; ++d) {
        const uint8_t* f = SafeReadPtr(cur, static_cast<ptrdiff_t>(kStructChildren));
        for (int i = 0; f && i < maxFields; ++i) {
            const NameId fid = NameOf(f);
            if (fid.number == 0 && FNameEquals(fid.index, fnName)) return f;
            f = SafeReadPtr(f, static_cast<ptrdiff_t>(kUFieldNext));
        }
        cur = SuperOf(cur);
    }
    return nullptr;
}

}  // namespace opf::ue
