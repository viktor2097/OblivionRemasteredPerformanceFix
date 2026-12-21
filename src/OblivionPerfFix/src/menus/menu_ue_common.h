// Shared UE 5.3 runtime & menu helper utilities built on top of core/ue_reflect.h, util.h, pattern.h, and detour.h.
// Keeps GUObjectArray validation, FName constructor lookup, FBoolProperty decoding, and jump-stub emission in one place.
#pragma once

#include "detour.h"
#include "pattern.h"
#include "ue_reflect.h"
#include "util.h"

#include <cstdint>
#include <intrin.h>
#include <string_view>

namespace opf::menu_ue {

// UE 5.3 FUObjectArray / FUObjectItem layout (verified on Shipping build 19115871).
inline constexpr size_t kArrayObjects = 0x10;   // FUObjectItem** Objects (chunk table)
inline constexpr size_t kArrayNum     = 0x24;   // int32 NumElements
inline constexpr size_t kItemSize     = 24;     // sizeof(FUObjectItem): Object(8), Flags(4), ClusterRoot(4), Serial(4), Pad(4)
inline constexpr size_t kItemFlags    = 0x08;
inline constexpr size_t kItemSerial   = 0x10;
inline constexpr int32_t kItemDead    = (1 << 21) | (1 << 28) | (1 << 29);  // Garbage | Unreachable | PendingKill
inline constexpr int32_t kItemRootSet = 1 << 30;                            // EInternalObjectFlags::RootSet

// FBoolProperty extra fields beyond FProperty.
inline constexpr size_t kBoolByteOffset = 0x71;
inline constexpr size_t kBoolByteMask   = 0x72;

// Release one shared reference on a UE TSharedPtr reference controller (shared +8, weak +0xC, DestroyObject[0], DeleteThis[1]).
inline void ReleaseSharedCtrl(uint8_t* ctrl) noexcept
{
    if (!ctrl) return;
    using DestroyFn = void (*)(uint8_t*);
    using DeleteFn = void (*)(uint8_t*, uint32_t);
    if (_InterlockedDecrement(reinterpret_cast<volatile long*>(ctrl + 8)) == 0) {
        void** const vt = *reinterpret_cast<void***>(ctrl);
        reinterpret_cast<DestroyFn>(vt[0])(ctrl);
        if (_InterlockedDecrement(reinterpret_cast<volatile long*>(ctrl + 12)) == 0)
            reinterpret_cast<DeleteFn>(vt[1])(ctrl, 1);
    }
}

// Build a 4-byte displacement PatchSite for an existing `E8 rel32` call instruction.
inline rollback::PatchSite MakeCallSite(uint8_t* call, const uint8_t* to) noexcept
{
    if (!call || call[0] != 0xE8 || !util::FitsRel32(call + 5, to)) return rollback::PatchSite{};
    const auto r = static_cast<int32_t>(to - (call + 5));
    return rollback::PatchSite::MakeCode(call + 1, &r, 4);
}

// Build an `E9 rel32` (+ NOP pad) PatchSite of length `len` (5..16) at `at`.
inline rollback::PatchSite MakeJmpSite(uint8_t* at, size_t len, const uint8_t* to) noexcept
{
    if (!at || len < 5 || len > 16 || !util::FitsRel32(at + 5, to)) return rollback::PatchSite{};
    uint8_t code[16];
    x64::Emitter em(code, len);
    em.u8(0xE9).i32(static_cast<int32_t>(to - (at + 5))).nopPad(len - 5);
    return rollback::PatchSite::MakeCode(at, code, len);
}

// Check that `s` points to a non-empty C/UE identifier (< 100 chars) inside `game.rdata`.
inline bool IdentifierAt(const GameModule& game, const char* s) noexcept
{
    if (!s || !game.rdata.Contains(reinterpret_cast<const uint8_t*>(s))) return false;
    int n = 0;
    for (; n < 100 && game.rdata.Contains(reinterpret_cast<const uint8_t*>(s + n)) && s[n]; ++n) {
        const char c = s[n];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
    }
    return n > 0 && n < 100 && !s[n];
}

// Unique null-terminated ASCII string inside `rdata` (returns nullptr if missing or duplicated).
inline const uint8_t* FindUniqueAsciiString(const Section& rdata, std::string_view text) noexcept
{
    const uint8_t* first = pat::FindAsciiString(rdata, text);
    if (!first) return nullptr;
    const Section rest{const_cast<uint8_t*>(first + 1), rdata.end};
    return pat::FindAsciiString(rest, text) ? nullptr : first;
}

using FNameCtorFn = ue::NameId* (*)(ue::NameId* out, const wchar_t* name, int findType);

inline bool ResolveFName(FNameCtorFn ctor, ue::NameId& slot, const wchar_t* text) noexcept
{
    if (!slot.valid() && ctor && text) ctor(&slot, text, 0);  // FNAME_Find (0): never allocates a new FName
    return slot.valid();
}

inline ue::NameId LookupFName(FNameCtorFn ctor, const wchar_t* text) noexcept
{
    ue::NameId id{};
    if (ctor && text) ctor(&id, text, 0);
    return id;
}

// Resolve FUObjectItem* for `index` inside GUObjectArray (SEH-safe, returns nullptr on invalid/OOB index).
inline const uint8_t* ObjItem(const uint8_t* objArray, int32_t index) noexcept
{
    int32_t num = 0;
    if (!objArray || index < 0 || !util::SafeReadAt(objArray, static_cast<ptrdiff_t>(kArrayNum), num) || index >= num) {
        return nullptr;
    }
    const uint8_t* const chunks = util::SafeReadPtr(objArray, static_cast<ptrdiff_t>(kArrayObjects));
    if (!chunks) return nullptr;
    const uint8_t* const chunk = util::SafeReadPtr(chunks, static_cast<ptrdiff_t>(index >> 16) * 8);
    return chunk ? chunk + static_cast<size_t>(index & 0xFFFF) * kItemSize : nullptr;
}

// Extract {index, serial} for a live UObject in GUObjectArray; false if dead, missing, or unreadable.
inline bool WeakOf(const uint8_t* objArray, const void* obj, int32_t* outIndex, int32_t* outSerial,
                   int32_t deadMask = kItemDead) noexcept
{
    int32_t idx = -1;
    if (!objArray || !obj || !util::SafeReadAt(obj, static_cast<ptrdiff_t>(ue::kObjInternalIndex), idx)) return false;
    const uint8_t* const item = ObjItem(objArray, idx);
    int32_t flags = 0, serial = 0;
    if (!item || util::SafeReadPtr(item, 0) != obj ||
        !util::SafeReadAt(item, static_cast<ptrdiff_t>(kItemFlags), flags) || (flags & deadMask) != 0 ||
        !util::SafeReadAt(item, static_cast<ptrdiff_t>(kItemSerial), serial)) {
        return false;
    }
    if (outIndex) *outIndex = idx;
    if (outSerial) *outSerial = serial;
    return true;
}

// Verify an existing (obj, index, serial) triple is still live in GUObjectArray.
inline bool ObjAlive(const uint8_t* objArray, const void* obj, int32_t index, int32_t serial,
                     int32_t deadMask = kItemDead) noexcept
{
    if (!objArray || !obj || index < 0) return false;
    const uint8_t* const item = ObjItem(objArray, index);
    int32_t flags = 0, curSerial = 0;
    return item && util::SafeReadPtr(item, 0) == obj &&
           util::SafeReadAt(item, static_cast<ptrdiff_t>(kItemFlags), flags) && (flags & deadMask) == 0 &&
           util::SafeReadAt(item, static_cast<ptrdiff_t>(kItemSerial), curSerial) && curSerial == serial;
}

// Resolve an FBoolProperty's byte offset (Offset_Internal + ByteOffset) and bitmask; returns -1 on miss.
inline int32_t BoolPropOffset(const void* ustruct, const ue::NameId& propName, uint8_t* outMask) noexcept
{
    const uint8_t* const p = ue::FindPropertyById(ustruct, propName);
    int32_t off = -1;
    uint8_t byteOff = 0, mask = 0;
    if (!p || !util::SafeReadAt(p, static_cast<ptrdiff_t>(ue::kPropOffset), off) || off <= 0 || off >= 0x10000 ||
        !util::SafeReadAt(p, static_cast<ptrdiff_t>(kBoolByteOffset), byteOff) ||
        !util::SafeReadAt(p, static_cast<ptrdiff_t>(kBoolByteMask), mask) || !mask) {
        return -1;
    }
    if (outMask) *outMask = mask;
    return off + static_cast<int32_t>(byteOff);
}

}  // namespace opf::menu_ue
