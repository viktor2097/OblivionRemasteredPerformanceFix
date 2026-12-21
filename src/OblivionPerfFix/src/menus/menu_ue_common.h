// Shared UE 5.3 runtime & menu helper utilities built on top of core/ue_reflect.h, util.h, pattern.h, and detour.h.
// Keeps GUObjectArray validation, FName constructor lookup, FBoolProperty decoding, and jump-stub emission in one place.
#pragma once

#include "detour.h"
#include "pattern.h"
#include "ue_reflect.h"
#include "util.h"

#include <cstdint>

namespace opf::menu_ue {

// UE 5.3 FUObjectArray / FUObjectItem layout (verified on Shipping build 19115871).
inline constexpr size_t kArrayObjects = 0x10;   // FUObjectItem** Objects (chunk table)
inline constexpr size_t kArrayNum     = 0x24;   // int32 NumElements
inline constexpr size_t kItemSize     = 24;     // sizeof(FUObjectItem): Object(8), Flags(4), ClusterRoot(4), Serial(4), Pad(4)
inline constexpr size_t kItemFlags    = 0x08;
inline constexpr size_t kItemSerial   = 0x10;
inline constexpr int32_t kItemDead    = (1 << 21) | (1 << 28) | (1 << 29);  // Garbage | Unreachable | PendingKill

// FBoolProperty extra fields beyond FProperty.
inline constexpr size_t kBoolByteOffset = 0x71;
inline constexpr size_t kBoolByteMask   = 0x72;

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
