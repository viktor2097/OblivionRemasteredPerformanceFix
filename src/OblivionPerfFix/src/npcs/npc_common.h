// Shared internal helpers for src/npcs modules (header-only, C++20, /W4 /WX /permissive- clean).
#pragma once

#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "ue_reflect.h"
#include "util.h"

#include <cstdint>
#include <cstring>
#include <intrin.h>
#include <span>
#include <string_view>
#include <vector>

namespace opf::npc {

// UE 5.3 FUObjectArray / FUObjectItem layout (verified on Shipping build 19115871).
inline constexpr size_t kArrayChunks = 0x10;
inline constexpr size_t kArrayNum    = 0x24;
inline constexpr size_t kItemSize    = 24;
inline constexpr size_t kItemFlags   = 0x08;
inline constexpr size_t kItemSerial  = 0x10;
inline constexpr int32_t kItemDead   = (1 << 21) | (1 << 28) | (1 << 29);
inline constexpr int32_t kItemRootSet = 1 << 30;

// SEH-safe FUObjectItem* lookup in GUObjectArray; returns nullptr on invalid/OOB/unreadable index.
inline uint8_t* ObjItem(const uint8_t* objArray, int32_t index) noexcept
{
    int32_t num = 0;
    if (!objArray || index < 0 || !util::SafeReadAt(objArray, static_cast<ptrdiff_t>(kArrayNum), num) || index >= num)
        return nullptr;
    const uint8_t* const chunks = util::SafeReadPtr(objArray, static_cast<ptrdiff_t>(kArrayChunks));
    if (!chunks) return nullptr;
    uint8_t* const chunk = util::SafeReadPtr(chunks, static_cast<ptrdiff_t>(index >> 16) * 8);
    return chunk ? chunk + static_cast<size_t>(index & 0xFFFF) * kItemSize : nullptr;
}

// Release one shared reference on a UE TSharedPtr reference controller (shared +8, weak +0xC, DestroyObject[0], DeleteThis[1]).
inline void ReleaseSharedCtrl(void* ctrl) noexcept
{
    if (!ctrl) return;
    auto* c = static_cast<uint8_t*>(ctrl);
    using DestroyFn = void (*)(void*);
    using DeleteFn = void (*)(void*, uint32_t);
    if (_InterlockedDecrement(reinterpret_cast<volatile long*>(c + 8)) == 0) {
        void** const vt = *reinterpret_cast<void***>(c);
        reinterpret_cast<DestroyFn>(vt[0])(c);
        if (_InterlockedDecrement(reinterpret_cast<volatile long*>(c + 0xC)) == 0)
            reinterpret_cast<DeleteFn>(vt[1])(c, 1);
    }
}

inline uint64_t Fnv1a64(const void* data, size_t len) noexcept
{
    uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t RvaOf(const GameModule& game, const void* addr) noexcept
{
    if (!game.base || !addr) return 0;
    const auto a = reinterpret_cast<uintptr_t>(addr);
    const auto b = reinterpret_cast<uintptr_t>(game.base);
    return a >= b ? static_cast<uint64_t>(a - b) : 0;
}

inline uint8_t* FindFirstNearPattern(const uint8_t* from, size_t len, const Pattern& pat, int* outCount = nullptr)
{
    if (!from || len == 0 || pat.size() == 0) {
        if (outCount) *outCount = 0;
        return nullptr;
    }
    const Section slice{const_cast<uint8_t*>(from), const_cast<uint8_t*>(from) + len};
    const auto hits = FindAll(slice, pat);
    if (outCount) *outCount = static_cast<int>(hits.size());
    return hits.empty() ? nullptr : hits[0];
}

inline uint8_t* FindFirstNearPattern(const uint8_t* from, size_t len, std::string_view patText, int* outCount = nullptr)
{
    return FindFirstNearPattern(from, len, ParsePattern(patText), outCount);
}

inline uint8_t* FindNearPattern(const uint8_t* from, size_t len, const Pattern& pat, int* outCount = nullptr)
{
    int n = 0;
    uint8_t* const hit = FindFirstNearPattern(from, len, pat, &n);
    if (outCount) *outCount = n;
    return n == 1 ? hit : nullptr;
}

inline uint8_t* FindNearPattern(const uint8_t* from, size_t len, std::string_view patText, int* outCount = nullptr)
{
    return FindNearPattern(from, len, ParsePattern(patText), outCount);
}

// Unique null-terminated ASCII string in .rdata (returns nullptr if missing or duplicated).
inline const uint8_t* FindUniqueAsciiString(const Section& rdata, std::string_view s) noexcept
{
    const uint8_t* first = pat::FindAsciiString(rdata, s);
    if (!first) return nullptr;
    const Section rest{const_cast<uint8_t*>(first + 1), rdata.end};
    return pat::FindAsciiString(rest, s) ? nullptr : first;
}

// Unique null-terminated UTF-16LE string in .rdata (returns nullptr if missing or duplicated).
inline const uint8_t* FindUniqueWideString(const Section& rdata, std::wstring_view s) noexcept
{
    const uint8_t* first = pat::FindWideString(rdata, s);
    if (!first) return nullptr;
    const Section rest{const_cast<uint8_t*>(first + 2), rdata.end};
    return pat::FindWideString(rest, s) ? nullptr : first;
}

// Find all 8-byte-aligned pointer slots in .rdata holding `target`.
inline std::vector<void**> FindRdataSlots(const GameModule& game, const void* target)
{
    std::vector<void**> out;
    if (!game.rdata.begin || !game.rdata.end || !target) return out;
    const uintptr_t want = reinterpret_cast<uintptr_t>(target);
    const uintptr_t start = (reinterpret_cast<uintptr_t>(game.rdata.begin) + 7u) & ~uintptr_t(7u);
    const uintptr_t end = reinterpret_cast<uintptr_t>(game.rdata.end);
    for (uintptr_t p = start; p + sizeof(void*) <= end; p += sizeof(void*)) {
        if (util::ReadUnaligned<uintptr_t>(reinterpret_cast<const void*>(p)) == want) {
            out.push_back(reinterpret_cast<void**>(p));
        }
    }
    return out;
}

inline void** FindUniqueRdataSlot(const GameModule& game, const void* target)
{
    const auto slots = FindRdataSlots(game, target);
    return slots.size() == 1 ? slots[0] : nullptr;
}

// Find UE FNativeFunctionLookup { const char* Name; FNativeFuncPtr Pointer; } entries in .rdata
// whose Name pointer matches the unique ASCII literal `name` and whose Pointer lies inside game.text.
inline std::vector<uint8_t*> FindNativeThunks(const GameModule& game, std::string_view name)
{
    std::vector<uint8_t*> out;
    const uint8_t* str = FindUniqueAsciiString(game.rdata, name);
    if (!str) return out;
    for (void** slot : FindRdataSlots(game, str)) {
        const auto nextAddr = reinterpret_cast<const uint8_t*>(slot + 1);
        if (nextAddr + sizeof(void*) > game.rdata.end) continue;
        auto* fn = static_cast<uint8_t*>(slot[1]);
        if (fn >= game.text.begin && fn < game.text.end) out.push_back(fn);
    }
    return out;
}

inline void WriteJumpStub(uint8_t* dst, const void* target) noexcept
{
    x64::Emitter em(dst, 14);
    em.jmpAbs(target);
}

// Build a PatchSite writing `[opcode, rel32, 0x90...]` of length `patchLen` (5..32) at `at`.
inline bool MakeRel5Patch(uint8_t* at, uint8_t opcode, const void* target, rollback::PatchSite* out,
                          size_t patchLen = 5) noexcept
{
    if (!at || !target || !out || patchLen < 5 || patchLen > rollback::PatchSite::kMaxBytes) return false;
    if (!util::FitsRel32(at + 5, target)) return false;
    uint8_t bytes[rollback::PatchSite::kMaxBytes]{};
    bytes[0] = opcode;
    const auto d = static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(at + 5));
    util::WriteUnaligned<int32_t>(bytes + 1, d);
    if (patchLen > 5) std::memset(bytes + 5, 0x90, patchLen - 5);
    *out = rollback::PatchSite::MakeCode(at, bytes, patchLen);
    return true;
}

// Build a 4-byte displacement PatchSite at `callSite + 1` (for an existing E8/E9 instruction).
inline bool MakeDisp4Patch(uint8_t* callSite, const void* target, rollback::PatchSite* out) noexcept
{
    if (!callSite || !target || !out) return false;
    if (!util::FitsRel32(callSite + 5, target)) return false;
    const auto d = static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(callSite + 5));
    *out = rollback::PatchSite::MakeCode(callSite + 1, &d, 4);
    return true;
}

// Emit an entry detour relay (`jmpAbs(hookFn)`) + aligned trampoline (`stolenBytes + jmp back`)
// into `em`. Returns relay entry pointer (or nullptr if emitter overflowed).
inline uint8_t* EmitDetourSlot(x64::Emitter& em, const void* hookFn, const uint8_t* targetFn, size_t stolenLen,
                               uint8_t** outTramp) noexcept
{
    if (!hookFn || !targetFn || !outTramp || stolenLen < 5) return nullptr;
    em.alignCC(16);
    uint8_t* const relay = em.cursor();
    em.jmpAbs(hookFn);
    em.alignCC(16);
    uint8_t* const tramp = em.cursor();
    em.bytes(targetFn, stolenLen);
    const uint8_t* const resume = targetFn + stolenLen;
    if (util::FitsRel32(em.cursor() + 5, resume)) {
        em.jmpRel32(resume);
    } else {
        em.jmpAbs(resume);
    }
    if (!em.ok()) return nullptr;
    *outTramp = tramp;
    return relay;
}

}  // namespace opf::npc
