// Shared low-level utilities: QPC timing, atomic min/max, unaligned & rel32 helpers, and SEH-safe leaf reads.
#pragma once

#include <windows.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace opf::util {

inline uint64_t QpcFreq() noexcept
{
    static const uint64_t freq = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f.QuadPart > 0 ? static_cast<uint64_t>(f.QuadPart) : 10000000ull;
    }();
    return freq;
}

inline uint64_t NowTicks() noexcept
{
    LARGE_INTEGER t{};
    QueryPerformanceCounter(&t);
    return static_cast<uint64_t>(t.QuadPart);
}

inline double TicksToMs(uint64_t ticks) noexcept
{
    return static_cast<double>(ticks) * 1000.0 / static_cast<double>(QpcFreq());
}

inline double TicksToUs(uint64_t ticks) noexcept
{
    return static_cast<double>(ticks) * 1000000.0 / static_cast<double>(QpcFreq());
}

inline uint64_t NowUs() noexcept
{
    const uint64_t t = NowTicks();
    const uint64_t f = QpcFreq();
    return (t / f) * 1000000ull + (t % f) * 1000000ull / f;
}

inline double NowMs() noexcept
{
    return TicksToMs(NowTicks());
}

template <class T>
inline void AtomicMax(std::atomic<T>& dst, T val) noexcept
{
    T cur = dst.load(std::memory_order_relaxed);
    while (val > cur && !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

template <class T>
inline void AtomicMin(std::atomic<T>& dst, T val) noexcept
{
    T cur = dst.load(std::memory_order_relaxed);
    while (val < cur && !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

template <class T>
inline T ReadUnaligned(const void* p) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <class T>
inline void WriteUnaligned(void* p, const T& v) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    std::memcpy(p, &v, sizeof(T));
}

inline bool FitsRel32(int64_t d) noexcept
{
    return d >= std::numeric_limits<int32_t>::min() && d <= std::numeric_limits<int32_t>::max();
}

inline bool FitsRel32(const void* fromAfterInsn, const void* to) noexcept
{
    return FitsRel32(static_cast<int64_t>(reinterpret_cast<intptr_t>(to) - reinterpret_cast<intptr_t>(fromAfterInsn)));
}

inline uint8_t* ReadRel32(const uint8_t* dispAddr, size_t bytesAfterDisp = 4) noexcept
{
    const int32_t d = ReadUnaligned<int32_t>(dispAddr);
    return const_cast<uint8_t*>(dispAddr + bytesAfterDisp + static_cast<ptrdiff_t>(d));
}

inline bool WriteRel32(uint8_t* dispAddr, const void* target, size_t bytesAfterDisp = 4) noexcept
{
    const uint8_t* const next = dispAddr + bytesAfterDisp;
    if (!FitsRel32(next, target)) return false;
    const auto d = static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(next));
    WriteUnaligned<int32_t>(dispAddr, d);
    return true;
}

// SEH-guarded leaf copy (plain frame, no C++ destructors so /EHsc + __try compiles cleanly).
inline bool SafeCopyRead(void* dst, const void* src, size_t n) noexcept
{
    if (n == 0) return true;
    if (!dst || !src || reinterpret_cast<uintptr_t>(src) < 0x10000u) return false;
    __try {
        std::memcpy(dst, src, n);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

template <class T>
inline bool SafeRead(const void* addr, T& out) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    return SafeCopyRead(&out, addr, sizeof(T));
}

template <class T>
inline T SafeReadOr(const void* addr, T fallback = {}) noexcept
{
    static_assert(std::is_trivially_copyable_v<T>);
    T v{};
    return SafeRead(addr, v) ? v : fallback;
}

template <class T>
inline bool SafeReadAt(const void* base, ptrdiff_t offset, T& out) noexcept
{
    if (!base || reinterpret_cast<uintptr_t>(base) < 0x10000u) return false;
    return SafeRead(static_cast<const uint8_t*>(base) + offset, out);
}

inline uint8_t* SafeReadPtr(const void* base, ptrdiff_t offset = 0) noexcept
{
    uint8_t* p = nullptr;
    if (!SafeReadAt(base, offset, p)) return nullptr;
    return reinterpret_cast<uintptr_t>(p) >= 0x10000u ? p : nullptr;
}

}  // namespace opf::util
