// Centralized UE 5.3 runtime reflection & container views for Oblivion Remastered.
// Eliminates duplicated UObject / UStruct / FField / FProperty / FNamePool walkers across modules
// and makes struct/property offsets update-resilient by resolving fields via live FProperty metadata.
#pragma once

#include "common.h"
#include "util.h"

#include <cstdint>
#include <string_view>

namespace opf::ue {
using util::SafeCopyRead;
using util::SafeReadAt;
using util::SafeReadPtr;

// Verified UE 5.3 Shipping (no editor data) object/reflection layout constants.
inline constexpr size_t kObjInternalIndex      = 0x0C;
inline constexpr size_t kObjClass              = 0x10;
inline constexpr size_t kObjName               = 0x18;
inline constexpr size_t kObjOuter              = 0x20;
inline constexpr size_t kUFieldNext            = 0x28;
inline constexpr size_t kStructSuper           = 0x40;
inline constexpr size_t kStructChildren        = 0x48;
inline constexpr size_t kStructChildProperties = 0x50;
inline constexpr size_t kStructPropertiesSize  = 0x58;
inline constexpr size_t kStructScript          = 0x60;
inline constexpr size_t kFFieldClass           = 0x08;
inline constexpr size_t kFFieldNext            = 0x18;
inline constexpr size_t kFFieldName            = 0x20;
inline constexpr size_t kPropArrayDim          = 0x30;
inline constexpr size_t kPropElementSize       = 0x34;
inline constexpr size_t kPropFlags             = 0x38;
inline constexpr size_t kPropOffset            = 0x44;
inline constexpr size_t kObjPropClass          = 0x70;
inline constexpr size_t kFuncFlags             = 0xB0;
inline constexpr size_t kFuncNumParms          = 0xB4;
inline constexpr size_t kFuncParmsSize         = 0xB6;

struct NameId {
    uint32_t index = 0;
    uint32_t number = 0;

    constexpr bool valid() const noexcept { return index != 0; }
    constexpr bool operator==(const NameId& o) const noexcept { return index == o.index && number == o.number; }
    constexpr bool operator!=(const NameId& o) const noexcept { return !(*this == o); }
};

template <class T>
struct TArrayView {
    T* data = nullptr;
    int32_t num = 0;
    int32_t max = 0;

    bool valid() const noexcept { return num >= 0 && max >= num && (num == 0 || data != nullptr); }
    int32_t size() const noexcept { return num; }
    bool empty() const noexcept { return num <= 0; }
};

// Cached FNamePool pointer (auto-discovered via FindFNamePool(Game()) on first use; overridable in self-tests).
const uint8_t* GetFNamePool() noexcept;
void SetFNamePoolOverrideForTest(const uint8_t* pool) noexcept;

// Read an FName comparison index (without number suffix) from FNamePool into `out`.
// Returns string length (0 on failure). Handles both ANSI and UTF-16LE entries safely.
size_t ReadFName(uint32_t compIdx, char* out, size_t cap) noexcept;

// Zero-allocation ASCII comparison of an FName comparison index against `want` (case-insensitive optional).
bool FNameEquals(uint32_t compIdx, std::string_view want, bool caseInsensitive = false) noexcept;

// Safe UObject / UStruct / FField accessors.
inline NameId NameOf(const void* uobj) noexcept
{
    NameId id{};
    if (!uobj || !SafeReadAt(uobj, static_cast<ptrdiff_t>(kObjName), id)) return {};
    return id;
}

inline NameId FieldNameOf(const void* ffield) noexcept
{
    NameId id{};
    if (!ffield || !SafeReadAt(ffield, static_cast<ptrdiff_t>(kFFieldName), id)) return {};
    return id;
}

inline const uint8_t* ClassOf(const void* uobj) noexcept
{
    return SafeReadPtr(uobj, static_cast<ptrdiff_t>(kObjClass));
}

inline const uint8_t* OuterOf(const void* uobj) noexcept
{
    return SafeReadPtr(uobj, static_cast<ptrdiff_t>(kObjOuter));
}

inline const uint8_t* SuperOf(const void* ustruct) noexcept
{
    return SafeReadPtr(ustruct, static_cast<ptrdiff_t>(kStructSuper));
}

// Read the UObject's own NamePrivate as a string into `out` (returns length, 0 on failure).
size_t ReadObjectName(const void* uobj, char* out, size_t cap) noexcept;

// Check whether UObject's NamePrivate equals `want`.
bool ObjectNameEquals(const void* uobj, std::string_view want, bool caseInsensitive = false) noexcept;

// Walk UStruct::SuperStruct chain checking whether `ustruct` equals or derives from `className`.
const uint8_t* FindSuperById(const void* ustruct, const NameId& className, int maxDepth = 32) noexcept;
const uint8_t* FindSuperByName(const void* ustruct, std::string_view className, int maxDepth = 32) noexcept;

inline bool IsA(const void* uobj, const NameId& className) noexcept
{
    return FindSuperById(ClassOf(uobj), className) != nullptr;
}

inline bool IsA(const void* uobj, std::string_view className) noexcept
{
    return FindSuperByName(ClassOf(uobj), className) != nullptr;
}

// Walk UStruct::ChildProperties (and optionally SuperStruct chain) to locate an FProperty* by NameId or ASCII name.
const uint8_t* FindPropertyById(const void* ustruct, const NameId& propName, bool walkSuper = true,
                                int maxDepth = 32, int maxProps = 2048) noexcept;
const uint8_t* FindPropertyByName(const void* ustruct, std::string_view propName, bool walkSuper = true,
                                  int maxDepth = 32, int maxProps = 2048) noexcept;

// Resolve FProperty::Offset_Internal (returns -1 on miss or bounds/elementSize mismatch).
int32_t PropOffset(const void* ustruct, const NameId& propName, int32_t expectedElemSize = -1,
                   bool walkSuper = true, int32_t maxOffset = 0x10000) noexcept;
int32_t PropOffsetByName(const void* ustruct, std::string_view propName, int32_t expectedElemSize = -1,
                         bool walkSuper = true, int32_t maxOffset = 0x10000) noexcept;

// Resolve FObjectProperty::PropertyClass (offset +0x70) for an object property.
const uint8_t* ObjectPropClass(const void* fprop) noexcept;

// Walk UStruct::Children (UField linked list via +0x28) to locate a UFunction* by NameId or ASCII name.
const uint8_t* FindFunctionById(const void* ustruct, const NameId& fnName, bool walkSuper = true,
                                int maxDepth = 32, int maxFields = 2048) noexcept;
const uint8_t* FindFunctionByName(const void* ustruct, std::string_view fnName, bool walkSuper = true,
                                  int maxDepth = 32, int maxFields = 2048) noexcept;

}  // namespace opf::ue
