// Shared C++20 self-test helpers (included once by selftest.cpp after common.h).
#pragma once

#include "common.h"
#include "rollback_safe.h"
#include "util.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>

namespace opf_test {

// ---- RAII executable page wrapper ----
// Allocates private memory via VirtualAlloc (default PAGE_EXECUTE_READWRITE), flushes I-cache on demand,
// and releases automatically via VirtualFree on destruction. Non-copyable, movable.
class ExecPage {
public:
    explicit ExecPage(size_t bytes = 4096, DWORD prot = PAGE_EXECUTE_READWRITE,
                      DWORD allocFlags = MEM_RESERVE | MEM_COMMIT) noexcept
        : size_(bytes)
    {
        if (bytes > 0) {
            ptr_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, allocFlags, prot));
            if (!ptr_) size_ = 0;
        }
    }

    ~ExecPage() noexcept { reset(); }

    static ExecPage NearGame(size_t bytes = 4096) noexcept
    {
        ExecPage p(0);
        if (bytes > 0) {
            p.ptr_ = opf::AllocNearGame(bytes);
            if (p.ptr_) p.size_ = bytes;
        }
        return p;
    }

    ExecPage(const ExecPage&) = delete;
    ExecPage& operator=(const ExecPage&) = delete;

    ExecPage(ExecPage&& other) noexcept : ptr_(other.ptr_), size_(other.size_)
    {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    ExecPage& operator=(ExecPage&& other) noexcept
    {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void reset() noexcept
    {
        if (ptr_) {
            VirtualFree(ptr_, 0, MEM_RELEASE);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    uint8_t* release() noexcept
    {
        uint8_t* const p = ptr_;
        ptr_ = nullptr;
        size_ = 0;
        return p;
    }

    uint8_t* ptr() const noexcept { return ptr_; }
    operator uint8_t*() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }
    size_t size() const noexcept { return size_; }

    void flush(size_t len = 0) const noexcept
    {
        if (ptr_) FlushInstructionCache(GetCurrentProcess(), ptr_, len ? len : size_);
    }

    void fill(uint8_t byte) noexcept
    {
        if (ptr_ && size_ > 0) std::memset(ptr_, byte, size_);
    }

    bool protect(DWORD newProt, DWORD* oldProt = nullptr, size_t len = 0) const noexcept
    {
        if (!ptr_) return false;
        DWORD tmp = 0;
        return VirtualProtect(ptr_, len ? len : size_, newProt, oldProt ? oldProt : &tmp) != FALSE;
    }

    bool sealRx(size_t len = 0) const noexcept
    {
        if (!ptr_) return false;
        DWORD old = 0;
        const size_t n = len ? len : size_;
        const bool ok = VirtualProtect(ptr_, n, PAGE_EXECUTE_READ, &old) != FALSE;
        FlushInstructionCache(GetCurrentProcess(), ptr_, n);
        return ok;
    }

    uint8_t* write(size_t offset, const void* src, size_t n) noexcept
    {
        if (!ptr_ || !src || offset > size_ || n > size_ - offset) return nullptr;
        std::memcpy(ptr_ + offset, src, n);
        return ptr_ + offset;
    }

    template <class Fn>
    Fn as(size_t offset = 0) const noexcept
    {
        return reinterpret_cast<Fn>(ptr_ + offset);
    }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
};

// ---- Common x64 test stub / emitter helpers ----
inline uint8_t* EmitRet(uint8_t* p) noexcept
{
    *p = 0xC3;
    return p + 1;
}

inline uint8_t* EmitNop(uint8_t* p, size_t count = 1) noexcept
{
    if (count > 0) std::memset(p, 0x90, count);
    return p + count;
}

// FF 25 00 00 00 00 <u64 target> (14 bytes)
inline uint8_t* EmitJmpAbs(uint8_t* p, const void* target) noexcept
{
    static constexpr uint8_t kOp[6] = {0xFF, 0x25, 0x00, 0x00, 0x00, 0x00};
    std::memcpy(p, kOp, 6);
    opf::util::WriteUnaligned<uint64_t>(p + 6, reinterpret_cast<uintptr_t>(target));
    return p + 14;
}

inline uint8_t* EmitJmpRel32(uint8_t* p, const void* target) noexcept
{
    p[0] = 0xE9;
    opf::util::WriteRel32(p + 1, target);
    return p + 5;
}

inline uint8_t* EmitCallRel32(uint8_t* p, const void* target) noexcept
{
    p[0] = 0xE8;
    opf::util::WriteRel32(p + 1, target);
    return p + 5;
}

inline void PatchRel32(uint8_t* dispAddr, const void* target, size_t bytesAfterDisp = 4) noexcept
{
    opf::util::WriteRel32(dispAddr, target, bytesAfterDisp);
}

inline void EmitBytes(uint8_t*& cur, std::initializer_list<uint8_t> bytes) noexcept
{
    for (uint8_t b : bytes) *cur++ = b;
}

inline bool BytesEq(const void* a, const void* b, size_t n) noexcept
{
    return std::memcmp(a, b, n) == 0;
}

template <class T>
inline T ReadAt(const void* base, ptrdiff_t offset = 0) noexcept
{
    return opf::util::ReadUnaligned<T>(static_cast<const uint8_t*>(base) + offset);
}

template <class T>
inline void WriteAt(void* base, ptrdiff_t offset, const T& val) noexcept
{
    opf::util::WriteUnaligned<T>(static_cast<uint8_t*>(base) + offset, val);
}

// ---- Floating-point comparison helpers ----
inline bool NearF(float a, float b, float eps = 1e-6f) noexcept
{
    return std::fabs(a - b) < eps;
}

inline bool NearD(double a, double b, double eps = 1e-9) noexcept
{
    return std::fabs(a - b) < eps;
}

// ---- Common UE fake container layouts ----
struct FakeUeArray {
    void* data = nullptr;
    int32_t num = 0;
    int32_t max = 0;
};

template <class T>
struct FakeTArrayT {
    T* data = nullptr;
    int32_t num = 0;
    int32_t max = 0;
};

struct FakeUeString {
    const wchar_t* data = nullptr;
    int32_t num = 0;
    int32_t max = 0;
};

// ---- Shared fault-injectable RollbackOps mock harness ----
// Supports both multi-site transaction tests (selftest_rollback_hardening.h) and
// atomic single-site / RX-seal tests (selftest_load_fast_and_hardening.h).
struct RollbackMock {
    // Multi-site fault injection knobs (1-based call counters; 0 = disabled).
    int failCodeOnCall = 0;
    size_t tearBytesOnFail = 0;
    int failCodeSecondCall = 0;
    int lieCodeOnCall = 0;
    int failPtrOnCall = 0;
    bool tearPtrOnFail = false;
    int failPtrSecondCall = 0;
    int liePtrOnCall = 0;
    bool addFnTableResult = true;
    bool delFnTableResult = true;

    // Atomic / RX-seal fault injection knobs.
    bool forbidWriteCode = false;
    bool protectMemResult = true;
    int protectFailOnCall = 0;
    bool flushCacheResult = true;
    int flushFailOnCall = 0;
    bool codeSiteProtectResult = true;
    bool freeCodeResult = true;
    bool simulateLostCas = false;
    LONG64 winnerWord = 0;
    bool overwriteAfterCas = false;
    LONG64 postCasWinnerWord = 0;

    // Observed call telemetry.
    int codeCalls = 0;
    int ptrCalls = 0;
    int addCalls = 0;
    int delCalls = 0;
    int freeCalls = 0;
    int tornCalls = 0;
    int protectCalls = 0;
    int flushCalls = 0;
    int casCalls = 0;
    void* freedPtrs[8]{};
    PRUNTIME_FUNCTION lastDeletedTable = nullptr;

    void Reset() noexcept { *this = RollbackMock{}; }

    static inline RollbackMock* active = nullptr;

    static bool WriteCodeCb(void* at, std::span<const uint8_t> bytes)
    {
        RollbackMock& m = *active;
        const int n = ++m.codeCalls;
        if (m.forbidWriteCode) return false;
        if (n == m.lieCodeOnCall) return true;
        if (n == m.failCodeOnCall) {
            if (m.tearBytesOnFail > 0 && at && !bytes.empty()) {
                const size_t tear = m.tearBytesOnFail < bytes.size() ? m.tearBytesOnFail : bytes.size();
                std::memcpy(at, bytes.data(), tear);
            }
            return false;
        }
        if (n == m.failCodeSecondCall) return false;
        if (at && !bytes.empty()) std::memcpy(at, bytes.data(), bytes.size());
        return true;
    }

    static bool WritePointerCb(void** slot, void* value)
    {
        RollbackMock& m = *active;
        const int n = ++m.ptrCalls;
        if (n == m.liePtrOnCall) return true;
        if (n == m.failPtrOnCall) {
            if (m.tearPtrOnFail && slot) {
                *slot = reinterpret_cast<void*>(uintptr_t{0xDEAD0000BADDCAFEull});
            }
            return false;
        }
        if (n == m.failPtrSecondCall) return false;
        if (slot) *slot = value;
        return true;
    }

    static BOOLEAN AddFnTableCb(PRUNTIME_FUNCTION, DWORD, DWORD64)
    {
        ++active->addCalls;
        return active->addFnTableResult ? TRUE : FALSE;
    }

    static BOOLEAN DelFnTableCb(PRUNTIME_FUNCTION rf)
    {
        ++active->delCalls;
        active->lastDeletedTable = rf;
        return active->delFnTableResult ? TRUE : FALSE;
    }

    static BOOL ProtectMemCb(void*, size_t, DWORD, DWORD* oldProt)
    {
        RollbackMock& m = *active;
        const int n = ++m.protectCalls;
        if (oldProt) *oldProt = PAGE_EXECUTE_READ;
        if (m.protectFailOnCall > 0 && n == m.protectFailOnCall) return FALSE;
        return m.protectMemResult ? TRUE : FALSE;
    }

    static BOOL FlushCacheCb(HANDLE, const void*, size_t)
    {
        RollbackMock& m = *active;
        const int n = ++m.flushCalls;
        if (m.flushFailOnCall > 0 && n == m.flushFailOnCall) return FALSE;
        return m.flushCacheResult ? TRUE : FALSE;
    }

    static BOOL CodeSiteProtectCb(void*, size_t, DWORD* oldProt)
    {
        if (oldProt) *oldProt = PAGE_EXECUTE_READ;
        return active->codeSiteProtectResult ? TRUE : FALSE;
    }

    static BOOL FreeCodeCb(void* base)
    {
        RollbackMock& m = *active;
        if (m.freeCalls < 8) m.freedPtrs[m.freeCalls] = base;
        ++m.freeCalls;
        return m.freeCodeResult ? TRUE : FALSE;
    }

    static LONG64 Cas64Cb(volatile LONG64* dst, LONG64 exchange, LONG64 comparand)
    {
        RollbackMock& m = *active;
        ++m.casCalls;
        if (m.simulateLostCas && m.casCalls == 1) {
            *dst = m.winnerWord;
            return m.winnerWord;
        }
        const LONG64 cur = *dst;
        if (cur == comparand) *dst = exchange;
        return cur;
    }

    static void PostCasHookCb(void*, volatile LONG64* q)
    {
        if (active->overwriteAfterCas && q) {
            *q = active->postCasWinnerWord;
        }
    }

    static void OnTornCb(const char*, const void*, size_t, void*) { ++active->tornCalls; }

    opf::rollback::RollbackOps MakeTransactionOps() noexcept
    {
        active = this;
        opf::rollback::RollbackOps ops{};
        ops.writeCode = &WriteCodeCb;
        ops.writeCodeAtomic = &WriteCodeCb;
        ops.writePointer = &WritePointerCb;
        ops.addFnTable = &AddFnTableCb;
        ops.deleteFnTable = &DelFnTableCb;
        ops.freeCode = &FreeCodeCb;
        ops.onTornInstruction = &OnTornCb;
        return ops;
    }

    opf::rollback::RollbackOps MakeAtomicOps() noexcept
    {
        active = this;
        forbidWriteCode = true;
        opf::rollback::RollbackOps ops{};
        ops.writeCode = &WriteCodeCb;
        ops.writeCodeAtomic = &WriteCodeCb;
        ops.protectMem = &ProtectMemCb;
        ops.flushCache = &FlushCacheCb;
        ops.codeSiteProtect = &CodeSiteProtectCb;
        ops.freeCode = &FreeCodeCb;
        ops.cas64 = &Cas64Cb;
        ops.postCasHook = &PostCasHookCb;
        ops.onTornInstruction = &OnTornCb;
        return ops;
    }
};

}  // namespace opf_test
