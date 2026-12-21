// Shared helpers for src\guards\* built on src\core\{util,pattern,detour,ue_reflect,rollback_safe}.h.
// Header-only inline utilities: UE 5.3 reflection/GUObjectArray/FNamePool helpers, SEH-safe reads/writes,
// .rdata property pin verification, and x64 near-stub/detour helpers.
#pragma once

#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "ue_reflect.h"
#include "util.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cwchar>
#include <string_view>
#include <type_traits>

namespace opf::guard {

using ue::NameId;
using util::FitsRel32;
using util::ReadRel32;
using util::ReadUnaligned;
using util::SafeCopyRead;
using util::SafeRead;
using util::SafeReadAt;
using util::SafeReadPtr;
using util::WriteUnaligned;

// UE 5.3 runtime/reflection offsets complementing opf::ue::k*.
inline constexpr size_t kObjFlags = 0x08;
inline constexpr size_t kFrameNode = 0x10;
inline constexpr size_t kFrameObject = 0x18;
inline constexpr size_t kFrameCode = 0x20;
inline constexpr size_t kFrameLocals = 0x28;
inline constexpr size_t kBoolByteOffset = 0x71;
inline constexpr size_t kBoolByteMask = 0x72;
inline constexpr size_t kBoolFieldMask = 0x73;
inline constexpr size_t kFnFunc = 0xD8;
inline constexpr uint32_t kFuncNative = 0x400u;
inline constexpr uint32_t kFuncBlueprintCallable = 0x04000000u;
inline constexpr size_t kArrayChunks = 0x10;
inline constexpr size_t kArrayNum = 0x24;
inline constexpr size_t kItemSize = 24;
inline constexpr size_t kItemFlags = 8;
inline constexpr size_t kItemSerial = 16;
inline constexpr int32_t kItemDead = (1 << 21) | (1 << 28) | (1 << 29);  // Garbage | Unreachable | PendingKill
inline constexpr int32_t kItemRootSet = 1 << 30;

using FNameFn = NameId* (*)(NameId* out, const wchar_t* name, int findType);

// SEH-guarded leaf write (plain frame, no C++ destructors).
template <class T>
inline bool SafeWrite(void* dst, const T& val) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    if (!dst || reinterpret_cast<uintptr_t>(dst) < 0x10000u) return false;
    __try {
        std::memcpy(dst, &val, sizeof(T));
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// SEH-guarded raw pointer read at base+off (preserves sentinel non-null values < 0x10000 used in fakes).
inline uint8_t* ReadPtrRaw(const void* base, size_t off) noexcept
{
    uint8_t* v = nullptr;
    return SafeReadAt(base, static_cast<ptrdiff_t>(off), v) ? v : nullptr;
}

inline NameId LookupFName(FNameFn fn, const wchar_t* text) noexcept
{
    NameId n{};
    if (fn) fn(&n, text, 0);  // FNAME_Find: 0 until the name exists
    return n;
}

inline bool FieldClassIs(const uint8_t* field, const NameId& clsName) noexcept
{
    const uint8_t* const fc = SafeReadPtr(field, static_cast<ptrdiff_t>(ue::kFFieldClass));
    NameId n{};
    return fc && SafeRead(fc, n) && n == clsName;
}

inline bool HasSuperPtr(const void* cls, const void* superCls, int maxDepth = 24) noexcept
{
    if (!cls || !superCls) return false;
    const auto* c = static_cast<const uint8_t*>(cls);
    for (int d = 0; c && d < maxDepth; ++d) {
        if (c == superCls) return true;
        c = ue::SuperOf(c);
    }
    return false;
}

inline bool IsClassPtr(const void* obj, const void* cls, int maxDepth = 32) noexcept
{
    return HasSuperPtr(ue::ClassOf(obj), cls, maxDepth);
}

inline const uint8_t* FindPropertyWithOwner(const void* ustruct, const NameId& propName,
                                            const uint8_t** outOwner = nullptr, int maxDepth = 24,
                                            int maxProps = 1024) noexcept
{
    if (!ustruct || !propName.valid()) return nullptr;
    const auto* st = static_cast<const uint8_t*>(ustruct);
    for (int d = 0; st && d < maxDepth; ++d) {
        const uint8_t* f = SafeReadPtr(st, static_cast<ptrdiff_t>(ue::kStructChildProperties));
        for (int k = 0; f && k < maxProps; ++k) {
            if (ue::FieldNameOf(f) == propName) {
                if (outOwner) *outOwner = st;
                return f;
            }
            f = SafeReadPtr(f, static_cast<ptrdiff_t>(ue::kFFieldNext));
        }
        st = ue::SuperOf(st);
    }
    return nullptr;
}

inline bool ReadBoolPropBit(const uint8_t* field, uint32_t baseOff, uint32_t* outByte, uint8_t* outMask,
                            uint8_t* outFieldMask = nullptr, int32_t maxOff = 0x4000, bool allowZero = false) noexcept
{
    if (!field) return false;
    int32_t off = -1;
    uint8_t bo = 0, bm = 0, fm = 0;
    if (!SafeReadAt(field, static_cast<ptrdiff_t>(ue::kPropOffset), off) || off < (allowZero ? 0 : 1) || off >= maxOff ||
        !SafeReadAt(field, static_cast<ptrdiff_t>(kBoolByteOffset), bo) ||
        !SafeReadAt(field, static_cast<ptrdiff_t>(kBoolByteMask), bm) || !bm) {
        return false;
    }
    if (outFieldMask) {
        if (!SafeReadAt(field, static_cast<ptrdiff_t>(kBoolFieldMask), fm)) return false;
        *outFieldMask = fm ? fm : bm;
    }
    *outByte = baseOff + static_cast<uint32_t>(off) + bo;
    *outMask = bm;
    return true;
}

inline bool ReadObjectItem(const uint8_t* objArray, int32_t index, uint8_t** outObj, int32_t* outFlags,
                           int32_t* outSerial = nullptr) noexcept
{
    if (!objArray || index < 0) return false;
    int32_t num = 0;
    uint8_t* const* chunks = nullptr;
    if (!SafeReadAt(objArray, static_cast<ptrdiff_t>(kArrayNum), num) || index >= num ||
        !SafeReadAt(objArray, static_cast<ptrdiff_t>(kArrayChunks), chunks) || !chunks) {
        return false;
    }
    uint8_t* chunk = nullptr;
    if (!SafeRead(chunks + (index >> 16), chunk) || !chunk) return false;
    const uint8_t* const item = chunk + kItemSize * static_cast<size_t>(index & 0xFFFF);
    if (!SafeRead(item, *outObj) || !SafeReadAt(item, static_cast<ptrdiff_t>(kItemFlags), *outFlags)) return false;
    if (outSerial && !SafeReadAt(item, static_cast<ptrdiff_t>(kItemSerial), *outSerial)) return false;
    return true;
}

inline uint8_t* ResolveWeakObject(const uint8_t* objArray, const uint8_t* weak) noexcept
{
    int32_t idx = -1, serial = 0;
    if (!SafeReadAt(weak, 0, idx) || !SafeReadAt(weak, 4, serial) || idx < 0 || serial == 0) return nullptr;
    uint8_t* obj = nullptr;
    int32_t flags = 0, itemSerial = 0;
    if (!ReadObjectItem(objArray, idx, &obj, &flags, &itemSerial) || !obj || (flags & kItemDead) || itemSerial != serial) {
        return nullptr;
    }
    return obj;
}

// Explicit-pool FName comparison (works with both live FindFNamePool and self-test fake pools without global override).
inline bool PoolObjectNameIs(const uint8_t* pool, const void* obj, std::string_view want) noexcept
{
    if (!pool || !obj || want.empty()) return false;
    const NameId id = ue::NameOf(obj);
    if (id.number != 0) return false;
    const uint8_t* const block = SafeReadPtr(pool, 16 + static_cast<ptrdiff_t>(id.index >> 16) * 8);
    if (!block) return false;
    const uint8_t* const entry = block + static_cast<size_t>(id.index & 0xFFFFu) * 2u;
    uint16_t hdr = 0;
    if (!SafeRead(entry, hdr) || (hdr & 1u) != 0 || static_cast<size_t>(hdr >> 6) != want.size()) return false;
    char buf[128];
    if (want.size() > sizeof buf) return false;
    return SafeCopyRead(buf, entry + 2, want.size()) && std::memcmp(buf, want.data(), want.size()) == 0;
}

// Walk UStruct::SuperStruct against an explicit FNamePool with a lock-free 2-bit verdict cache (1 = yes, 2 = no, 0 = unknown).
inline int PoolClassVerdictCached(const uint8_t* pool, const void* cls, std::string_view className,
                                  std::atomic<uintptr_t>* cache, size_t cacheMask, std::atomic<uint32_t>& nextSlot,
                                  int maxDepth = 32) noexcept
{
    if (!pool || !cls) return 0;
    const uintptr_t key = reinterpret_cast<uintptr_t>(cls);
    const bool cacheable = cache && (key & 3u) == 0;
    if (cacheable) {
        for (size_t i = 0; i <= cacheMask; ++i) {
            const uintptr_t e = cache[i].load(std::memory_order_acquire);
            if ((e & ~uintptr_t{3}) == key) return static_cast<int>(e & 3u);
        }
    }
    int verdict = 2;
    const auto* c = static_cast<const uint8_t*>(cls);
    for (int d = 0; c && d < maxDepth; ++d) {
        if (PoolObjectNameIs(pool, c, className)) {
            verdict = 1;
            break;
        }
        c = ue::SuperOf(c);
    }
    if (cacheable) {
        const size_t slot = nextSlot.fetch_add(1, std::memory_order_relaxed) & cacheMask;
        cache[slot].store(key | static_cast<uintptr_t>(verdict), std::memory_order_release);
    }
    return verdict;
}

inline bool PoolClassChainHas(const uint8_t* pool, const void* obj, std::string_view className, int maxDepth = 32) noexcept
{
    const uint8_t* c = ue::ClassOf(obj);
    for (int d = 0; c && d < maxDepth; ++d) {
        if (PoolObjectNameIs(pool, c, className)) return true;
        c = ue::SuperOf(c);
    }
    return false;
}

inline uint32_t RvaOf(const void* p) noexcept
{
    const uint8_t* const b = Game().base;
    const auto* const a = static_cast<const uint8_t*>(p);
    return b && a >= b && a < b + Game().sizeOfImage ? static_cast<uint32_t>(a - b) : 0u;
}

inline uint64_t Rva64(const void* p) noexcept
{
    return static_cast<uint64_t>(static_cast<const uint8_t*>(p) - Game().base);
}

// Encode a 32-bit PC-relative displacement for an instruction that will execute at `siteAfterInsn`
// into a staging buffer `dstDisp` (NOT executing at `dstDisp`).
inline bool EncodeRel32(uint8_t* dstDisp, const void* siteAfterInsn, const void* target) noexcept
{
    if (!FitsRel32(siteAfterInsn, target)) return false;
    const auto d = static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(siteAfterInsn));
    WriteUnaligned<int32_t>(dstDisp, d);
    return true;
}

// True when the current thread was named "OblivionThread" via SetThreadDescription (cached per thread).
inline bool IsOblivionThread() noexcept
{
    thread_local int cached = -1;
    if (cached >= 0) return cached == 1;
    using DescFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const auto desc =
        reinterpret_cast<DescFn>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription"));
    PWSTR name = nullptr;
    int ot = 0;
    if (desc && SUCCEEDED(desc(GetCurrentThread(), &name)) && name) {
        ot = std::wcscmp(name, L"OblivionThread") == 0 ? 1 : 0;
        LocalFree(name);
    }
    cached = ot;
    return ot == 1;
}

// MSVC x64 RTTI (image-relative 32-bit offsets).
struct RttiCol {  // _RTTICompleteObjectLocator, at vtable[-1]
    uint32_t signature, offset, cdOffset, typeDescriptor, hierarchy, self;
};
struct RttiHierarchy {  // _RTTIClassHierarchyDescriptor
    uint32_t signature, attributes, numBases, baseArray;
};

inline const RttiCol* RttiColOf(const GameModule& game, const void* const* vtable) noexcept
{
    if (!game.rdata.Contains(vtable - 1) || !game.rdata.Contains(vtable)) return nullptr;
    const auto* col = static_cast<const RttiCol*>(vtable[-1]);
    if (!game.rdata.Contains(col) || !game.rdata.Contains(reinterpret_cast<const uint8_t*>(col) + sizeof(RttiCol) - 1)) {
        return nullptr;
    }
    if (col->signature != 1 || game.base + col->self != reinterpret_cast<const uint8_t*>(col)) return nullptr;
    return col;
}

inline const uint8_t* RttiTypeOf(const GameModule& game, const void* const* vtable) noexcept
{
    const RttiCol* col = RttiColOf(game, vtable);
    return col && col->offset == 0 ? game.base + col->typeDescriptor : nullptr;
}

// Locate the unique MSVC x64 RTTI TypeDescriptor in .data whose mangled name at +0x10 matches `mangled`.
inline const uint8_t* FindRttiTypeDescriptor(const GameModule& game, const char* mangled) noexcept
{
    if (!mangled || !*mangled || !game.data.begin || game.data.end <= game.data.begin) return nullptr;
    const size_t len = std::strlen(mangled) + 1;  // include trailing NUL
    if (static_cast<size_t>(game.data.end - game.data.begin) < len) return nullptr;
    const uint8_t* hit = nullptr;
    for (const uint8_t* p = game.data.begin; static_cast<size_t>(game.data.end - p) >= len; ++p) {
        const auto* m = static_cast<const uint8_t*>(
            std::memchr(p, static_cast<unsigned char>(mangled[0]), static_cast<size_t>(game.data.end - p - len + 1)));
        if (!m) break;
        if (std::memcmp(m, mangled, len) == 0) {
            if (hit) return nullptr;
            hit = m;
        }
        p = m;
    }
    if (!hit || static_cast<size_t>(hit - game.data.begin) < 0x10u) return nullptr;
    return hit - 0x10;
}

// Build a 5-byte entry detour into caller-allocated 64-byte near region:
//   [0..18]  trampoline: stolen 5 bytes + jmpAbs(fn + 5)
//   [32..45] relay:      jmpAbs(hook)
// Patches `fn` atomically via CommitSingleSiteAtomic after SealExecMemoryOrFree.
inline bool CommitEntryDetour5(uint8_t* fn, void* hook, uint8_t* region, bool beforeGameCode,
                               const uint8_t* expectedPrologue, const char* tag, bool* canClearOrig = nullptr)
{
    if (canClearOrig) *canClearOrig = false;
    if (!fn || !hook || !region || !expectedPrologue || std::memcmp(fn, expectedPrologue, 5) != 0 ||
        !FitsRel32(fn + 5, region + 32)) {
        if (region) FreeOwnCode(region);
        if (canClearOrig) *canClearOrig = true;
        return false;
    }
    x64::Emitter tramp(region, 32);
    tramp.bytes(expectedPrologue, 5).jmpAbs(fn + 5);
    x64::Emitter relay(region + 32, 32);
    relay.jmpAbs(hook);
    if (!tramp.ok() || !relay.ok() || !rollback::SealExecMemoryOrFree(region, 64, tag)) {
        if (canClearOrig) *canClearOrig = true;
        return false;
    }
    uint8_t jmp[5]{0xE9, 0, 0, 0, 0};
    EncodeRel32(jmp + 1, fn + 5, region + 32);
    const rollback::RollbackOutcome outcome =
        rollback::CommitSingleSiteAtomic(fn, expectedPrologue, jmp, sizeof jmp, beforeGameCode, region, {}, tag);
    if (canClearOrig) *canClearOrig = outcome.canClearOriginals;
    return outcome.applied;
}

}  // namespace opf::guard
