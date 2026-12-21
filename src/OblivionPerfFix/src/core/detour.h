// Safe, Astra-hardened x64 emitter and hook/detour/vtable/IAT installers built on top of rollback_safe.h.
// Every installer enforces:
//   - SealExecMemoryOrFree (PAGE_EXECUTE_READ + FlushInstructionCache) BEFORE publishing any hook
//   - Original function/trampoline pointer published BEFORE patching target bytes
//   - Verified ApplyPatchTransaction / CommitSingleSiteAtomic rollback & unwind/memory retention invariants
//   - Originals cleared ONLY when outcome.canClearOriginals is true
#pragma once

#include "common.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <span>

namespace opf {
namespace x64 {
using util::FitsRel32;
using util::WriteRel32;
using util::WriteUnaligned;

// Bounds-checked, zero-allocation x64 machine-code emitter over a caller-provided RW buffer.
class Emitter {
public:
    Emitter(uint8_t* buf, size_t cap) noexcept : buf_(buf), cap_(cap) {}

    bool ok() const noexcept { return ok_; }
    size_t size() const noexcept { return pos_; }
    uint8_t* cursor() const noexcept { return buf_ + pos_; }
    uint8_t* data() const noexcept { return buf_; }
    std::span<const uint8_t> span() const noexcept { return {buf_, pos_}; }

    bool reserve(size_t n) noexcept
    {
        if (!ok_ || !buf_ || n > cap_ - pos_) {
            ok_ = false;
            return false;
        }
        return true;
    }

    Emitter& u8(uint8_t v) noexcept
    {
        if (reserve(1)) buf_[pos_++] = v;
        return *this;
    }

    Emitter& u16(uint16_t v) noexcept
    {
        if (reserve(2)) {
            WriteUnaligned<uint16_t>(buf_ + pos_, v);
            pos_ += 2;
        }
        return *this;
    }

    Emitter& u32(uint32_t v) noexcept
    {
        if (reserve(4)) {
            WriteUnaligned<uint32_t>(buf_ + pos_, v);
            pos_ += 4;
        }
        return *this;
    }

    Emitter& i32(int32_t v) noexcept
    {
        if (reserve(4)) {
            WriteUnaligned<int32_t>(buf_ + pos_, v);
            pos_ += 4;
        }
        return *this;
    }

    Emitter& u64(uint64_t v) noexcept
    {
        if (reserve(8)) {
            WriteUnaligned<uint64_t>(buf_ + pos_, v);
            pos_ += 8;
        }
        return *this;
    }

    Emitter& bytes(const void* src, size_t n) noexcept
    {
        if (n == 0) return *this;
        if (!src) {
            ok_ = false;
            return *this;
        }
        if (reserve(n)) {
            std::memcpy(buf_ + pos_, src, n);
            pos_ += n;
        }
        return *this;
    }

    Emitter& bytes(std::initializer_list<uint8_t> list) noexcept
    {
        if (reserve(list.size())) {
            for (uint8_t b : list) buf_[pos_++] = b;
        }
        return *this;
    }

    Emitter& raw(const void* src, size_t n) noexcept { return bytes(src, n); }
    Emitter& raw(std::initializer_list<uint8_t> list) noexcept { return bytes(list); }

    Emitter& nopPad(size_t n) noexcept
    {
        if (reserve(n)) {
            std::memset(buf_ + pos_, 0x90, n);
            pos_ += n;
        }
        return *this;
    }

    // E9 rel32 (5 bytes)
    Emitter& jmpRel32(const void* target) noexcept
    {
        if (!reserve(5) || !FitsRel32(buf_ + pos_ + 5, target)) {
            ok_ = false;
            return *this;
        }
        buf_[pos_] = 0xE9;
        WriteRel32(buf_ + pos_ + 1, target);
        pos_ += 5;
        return *this;
    }

    // E8 rel32 (5 bytes)
    Emitter& callRel32(const void* target) noexcept
    {
        if (!reserve(5) || !FitsRel32(buf_ + pos_ + 5, target)) {
            ok_ = false;
            return *this;
        }
        buf_[pos_] = 0xE8;
        WriteRel32(buf_ + pos_ + 1, target);
        pos_ += 5;
        return *this;
    }

    // FF 25 00 00 00 00 <imm64> (14 bytes, zero register clobber)
    Emitter& jmpAbs(const void* target) noexcept
    {
        if (!reserve(14)) return *this;
        static constexpr uint8_t kOp[6] = {0xFF, 0x25, 0x00, 0x00, 0x00, 0x00};
        std::memcpy(buf_ + pos_, kOp, 6);
        WriteUnaligned<uint64_t>(buf_ + pos_ + 6, reinterpret_cast<uintptr_t>(target));
        pos_ += 14;
        return *this;
    }

    Emitter& JmpAbs(const void* target) noexcept { return jmpAbs(target); }

    // FF 15 02 00 00 00 EB 08 <imm64> (16 bytes, zero register clobber)
    Emitter& callAbs(const void* target) noexcept
    {
        if (!reserve(16)) return *this;
        static constexpr uint8_t kOp[8] = {0xFF, 0x15, 0x02, 0x00, 0x00, 0x00, 0xEB, 0x08};
        std::memcpy(buf_ + pos_, kOp, 8);
        WriteUnaligned<uint64_t>(buf_ + pos_ + 8, reinterpret_cast<uintptr_t>(target));
        pos_ += 16;
        return *this;
    }

    // 48 B8 <imm64> (mov rax, imm64; 10 bytes)
    Emitter& movRax(uint64_t imm) noexcept
    {
        return u8(0x48).u8(0xB8).u64(imm);
    }

    // Align cursor up to `align` (power of 2) with INT3 (0xCC).
    Emitter& alignCC(size_t align) noexcept
    {
        const size_t rem = pos_ & (align - 1);
        if (rem == 0) return *this;
        const size_t pad = align - rem;
        if (reserve(pad)) {
            std::memset(buf_ + pos_, 0xCC, pad);
            pos_ += pad;
        }
        return *this;
    }

private:
    uint8_t* buf_ = nullptr;
    size_t cap_ = 0;
    size_t pos_ = 0;
    bool ok_ = true;
};

}  // namespace x64

namespace hook {
using util::FitsRel32;
using util::ReadRel32;
using util::WriteUnaligned;

// Result of a high-level detour/call/vtable/IAT installation.
struct HookResult {
    bool ok = false;
    uint8_t* codePage = nullptr;  // near relay/trampoline page (if allocated)
    rollback::RollbackOutcome rollback{};
};

// Redirect a single 5-byte `E8 rel32` call instruction to `hookFn` (via a sealed RX near relay if out of rel32 range).
// Stores the original callee into `*outOrig` (with release fence) BEFORE patching; clears `*outOrig` on failure ONLY
// when `rollback.canClearOriginals` is true.
template <class FnPtr>
inline HookResult InstallCallRedirect(const char* tag, uint8_t* callSite, FnPtr hookFn, FnPtr* outOrig,
                                      bool liveExposed = false, const rollback::RollbackOps& ops = {})
{
    HookResult res{};
    if (!callSite || !hookFn || callSite[0] != 0xE8) return res;

    uint8_t origBytes[5]{};
    if (!rollback::SafeCopyBytes(origBytes, callSite, 5) || origBytes[0] != 0xE8) return res;

    const auto origTarget = reinterpret_cast<FnPtr>(ReadRel32(callSite + 1));
    void* dest = reinterpret_cast<void*>(hookFn);
    uint8_t* relay = nullptr;

    if (!FitsRel32(callSite + 5, dest)) {
        relay = AllocNear(callSite, 0x10000, 32);
        if (!relay || !FitsRel32(callSite + 5, relay)) {
            if (relay) FreeOwnCode(relay);
            return res;
        }
        x64::Emitter em(relay, 32);
        em.jmpAbs(dest);
        if (!em.ok() || !rollback::SealExecMemoryOrFree(relay, 32, tag, ops)) {
            return res;
        }
        dest = relay;
    }

    if (!FitsRel32(callSite + 5, dest)) {
        if (relay) FreeOwnCode(relay);
        return res;
    }
    uint8_t patch[5]{0xE8, 0, 0, 0, 0};
    const auto d = static_cast<int32_t>(reinterpret_cast<intptr_t>(dest) - reinterpret_cast<intptr_t>(callSite + 5));
    WriteUnaligned<int32_t>(patch + 1, d);

    const FnPtr prevOrig = outOrig ? *outOrig : FnPtr{};
    if (outOrig) {
        *outOrig = origTarget;
        std::atomic_thread_fence(std::memory_order_release);
    }

    if (liveExposed) {
        res.rollback = rollback::CommitSingleSiteAtomic(callSite, origBytes, patch, 5, /*beforeGameCode=*/false,
                                                        relay, {}, tag, ops);
    } else {
        const rollback::PatchSite site = rollback::PatchSite::MakeCodeWithOrig(callSite, origBytes, patch, 5);
        res.rollback = rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), relay, {},
                                                       /*liveExposed=*/false, tag, ops);
    }

    res.ok = res.rollback.applied;
    res.codePage = res.ok ? relay : nullptr;
    if (!res.ok && outOrig && res.rollback.canClearOriginals) {
        *outOrig = prevOrig;
    }
    return res;
}

// Install a 5-byte `E9 rel32` entry detour at `targetFn` moving `stolenLen` bytes (>= 5, <= 32, non-RIP-relative or
// caller-verified prologue) into a sealed RX trampoline + near relay.
// Sets `*outTrampoline` BEFORE patching; clears it ONLY when `rollback.canClearOriginals` is true.
template <class FnPtr>
inline HookResult InstallEntryDetour(const char* tag, uint8_t* targetFn, size_t stolenLen, FnPtr hookFn,
                                     FnPtr* outTrampoline, bool liveExposed = false,
                                     const rollback::RollbackOps& ops = {})
{
    HookResult res{};
    if (!targetFn || !hookFn || !outTrampoline || stolenLen < 5 || stolenLen > 32) return res;

    uint8_t origBytes[32]{};
    if (!rollback::SafeCopyBytes(origBytes, targetFn, stolenLen)) return res;

    uint8_t* page = AllocNear(targetFn, 0x10000, 64);
    if (!page || !FitsRel32(targetFn + 5, page)) {
        if (page) FreeOwnCode(page);
        return res;
    }

    // Layout: [0..13] relay: jmpAbs(hookFn), [16..] trampoline: stolenBytes + jmp back to targetFn + stolenLen
    x64::Emitter em(page, 64);
    em.jmpAbs(reinterpret_cast<void*>(hookFn));
    em.alignCC(16);
    uint8_t* const tramp = em.cursor();
    em.bytes(origBytes, stolenLen);
    if (FitsRel32(em.cursor() + 5, targetFn + stolenLen)) {
        em.jmpRel32(targetFn + stolenLen);
    } else {
        em.jmpAbs(targetFn + stolenLen);
    }
    if (!em.ok() || !rollback::SealExecMemoryOrFree(page, 64, tag, ops)) {
        return res;
    }

    uint8_t patch[32]{};
    patch[0] = 0xE9;
    const auto d = static_cast<int32_t>(reinterpret_cast<intptr_t>(page) - reinterpret_cast<intptr_t>(targetFn + 5));
    WriteUnaligned<int32_t>(patch + 1, d);
    if (stolenLen > 5) std::memset(patch + 5, 0x90, stolenLen - 5);

    const FnPtr prevTramp = *outTrampoline;
    *outTrampoline = reinterpret_cast<FnPtr>(tramp);
    std::atomic_thread_fence(std::memory_order_release);

    if (liveExposed && stolenLen <= 8) {
        res.rollback = rollback::CommitSingleSiteAtomic(targetFn, origBytes, patch, stolenLen, /*beforeGameCode=*/false,
                                                        page, {}, tag, ops);
    } else {
        const rollback::PatchSite site = rollback::PatchSite::MakeCodeWithOrig(targetFn, origBytes, patch, stolenLen);
        res.rollback = rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), page, {},
                                                       liveExposed, tag, ops);
    }

    res.ok = res.rollback.applied;
    res.codePage = res.ok ? page : nullptr;
    if (!res.ok && res.rollback.canClearOriginals) {
        *outTrampoline = prevTramp;
    }
    return res;
}

// Hook a single vtable or function-pointer slot with ForeignPointerSlot refusal + verified rollback.
template <class FnPtr>
inline HookResult InstallPointerHook(const char* tag, void** slot, FnPtr hookFn, FnPtr* outOrig,
                                     bool liveExposed = false, bool checkForeign = true,
                                     const rollback::RollbackOps& ops = {})
{
    HookResult res{};
    if (!slot || !hookFn) return res;
    if (checkForeign) {
        char why[256]{};
        if (ForeignPointerSlot(slot, why, sizeof why)) {
            Log("[%s] skipped pointer hook: %s", tag ? tag : "hook", why);
            return res;
        }
    }
    void* origVal = nullptr;
    if (!rollback::SafeCopyBytes(&origVal, slot, sizeof(void*))) return res;

    const FnPtr prevOrig = outOrig ? *outOrig : FnPtr{};
    if (outOrig) {
        *outOrig = reinterpret_cast<FnPtr>(origVal);
        std::atomic_thread_fence(std::memory_order_release);
    }

    const rollback::PatchSite site =
        rollback::PatchSite::MakePointerWithOrig(slot, origVal, reinterpret_cast<void*>(hookFn));
    res.rollback = rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), nullptr, {},
                                                   liveExposed, tag, ops);
    res.ok = res.rollback.applied;
    if (!res.ok && outOrig && res.rollback.canClearOriginals) {
        *outOrig = prevOrig;
    }
    return res;
}

template <class FnPtr>
inline HookResult InstallIatHook(const char* tag, uint8_t* modBase, const char* dll, const char* fn, FnPtr hookFn,
                                 FnPtr* outOrig, bool liveExposed = false, const rollback::RollbackOps& ops = {})
{
    void** const slot = FindImportSlot(modBase, dll, fn);
    if (!slot) return {};
    return InstallPointerHook(tag, slot, hookFn, outOrig, liveExposed, /*checkForeign=*/false, ops);
}

}  // namespace hook
}  // namespace opf
