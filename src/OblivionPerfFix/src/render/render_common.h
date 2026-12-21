// Intra-render shared helpers: unaligned offset reads/writes, x64 unwind & rel32 patch builders,
// Win32 threadpool parallel dispatch, and (under OPF_SELFTEST) the shared rollback fault harness.
#pragma once

#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <emmintrin.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace opf::render {

template <class T>
inline T Rd(const void* base, size_t off) noexcept
{
    return util::ReadUnaligned<T>(static_cast<const uint8_t*>(base) + off);
}

template <class T>
inline void Wr(void* base, size_t off, const T& v) noexcept
{
    util::WriteUnaligned<T>(static_cast<uint8_t*>(base) + off, v);
}

inline void WriteJmpAbs(uint8_t* m, const void* target) noexcept
{
    x64::Emitter em(m, 14);
    em.jmpAbs(target);
}

inline bool BuildRelJmpBytes(const uint8_t* site, size_t len, const void* target, uint8_t* out,
                             uint8_t padByte = 0x90) noexcept
{
    if (!site || !target || !out || len < 5 || len > 16 || !util::FitsRel32(site + 5, target)) return false;
    std::memset(out, padByte, len);
    out[0] = 0xE9;
    const auto rel = static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(site + 5));
    util::WriteUnaligned<int32_t>(out + 1, rel);
    return true;
}

inline rollback::PatchSite MakeRel32DispSite(uint8_t* insn, const void* target) noexcept
{
    if (!insn || !target || !util::FitsRel32(insn + 5, target)) return rollback::PatchSite{};
    const auto rel = static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(insn + 5));
    return rollback::PatchSite::MakeCode(insn + 1, &rel, 4);
}

// Lookup a function's non-chained x64 UNWIND_INFO in the image's .pdata table.
inline const uint8_t* FindUnwindInfo(const GameModule& game, const uint8_t* pc) noexcept
{
    if (!game.base || !pc || pc < game.base || pc >= game.base + game.sizeOfImage) return nullptr;
    const uint8_t* const b = game.base;
    const uint32_t pe = util::ReadUnaligned<uint32_t>(b + 0x3C);
    const uint32_t dirRva = util::ReadUnaligned<uint32_t>(b + pe + 24 + 112 + 3 * 8);
    const uint32_t dirSize = util::ReadUnaligned<uint32_t>(b + pe + 24 + 112 + 3 * 8 + 4);
    const auto* const rf = reinterpret_cast<const RUNTIME_FUNCTION*>(b + dirRva);
    const uint32_t rva = static_cast<uint32_t>(pc - b);
    size_t lo = 0, hi = dirSize / sizeof(RUNTIME_FUNCTION);
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (rva < rf[mid].BeginAddress) hi = mid;
        else if (rva >= rf[mid].EndAddress) lo = mid + 1;
        else {
            const uint8_t* const info = b + rf[mid].UnwindData;
            return ((info[0] >> 3) & 4) ? nullptr : info;  // reject UNW_FLAG_CHAININFO
        }
    }
    return nullptr;
}

inline constexpr size_t kUnwindCopyMax = 4 + 2 * 34;

// Build UNWIND_INFO for a mid-function jump stub that allocates `allocBytes` (multiple of 8, 8..128)
// on top of the enclosing game function's frame.
inline size_t BuildMidFuncUnwind(uint8_t* out, const uint8_t* info, uint8_t allocBytes = 0x20) noexcept
{
    if (!out || !info || allocBytes < 8 || allocBytes > 128 || (allocBytes & 7u) != 0) return 0;
    const uint8_t count = info[2];
    if ((info[0] & 7) != 1 || count > 32) return 0;
    out[0] = 0x01;
    out[1] = 0;
    out[2] = static_cast<uint8_t>(count + 1);
    out[3] = info[3];
    out[4] = 0;
    out[5] = static_cast<uint8_t>(2u | (((allocBytes / 8u) - 1u) << 4));  // UWOP_ALLOC_SMALL
    std::memcpy(out + 6, info + 4, count * 2u);
    for (size_t i = 0; i < count;) {
        const uint8_t op = out[6 + i * 2 + 1] & 15, opInfo = out[6 + i * 2 + 1] >> 4;
        size_t slots = 0;
        switch (op) {
        case 0: case 2: case 3: case 10: slots = 1; break;
        case 1: slots = opInfo ? 3 : 2; break;
        case 4: case 8: slots = 2; break;
        case 5: case 9: slots = 3; break;
        default: return 0;
        }
        out[6 + i * 2] = 0;
        i += slots;
    }
    return 6 + count * 2u;
}

// Build 8-byte UNWIND_INFO for a call adapter with a 4-byte `sub rsp, allocBytes` prolog.
inline void WriteAllocSmallUnwind(uint8_t out[8], uint8_t allocBytes) noexcept
{
    std::memset(out, 0, 8);
    out[0] = 0x01;  // Version=1, Flags=0
    out[1] = 4;     // SizeOfProlog = 4 (sub rsp, imm8)
    out[2] = 1;     // CountOfCodes = 1
    out[3] = 0;     // FrameRegister = 0
    out[4] = 4;     // CodeOffset = 4
    out[5] = static_cast<uint8_t>(2u | (((allocBytes / 8u) - 1u) << 4));  // UWOP_ALLOC_SMALL
}

// Exact 76-byte stock FLumenPrimitiveGroup reset (+0x4C..+0x4F preserved).
inline void ResetLumenGroup76(uint8_t* g) noexcept
{
    const __m128i kR0 = _mm_setzero_si128();
    const __m128i kR1 = _mm_setr_epi32(0, 1, -1, -1);
    const __m128i kR2 = _mm_setr_epi32(-1, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF);
    const __m128i kR3 = _mm_setr_epi32(static_cast<int>(0xFF7FFFFFu), static_cast<int>(0xFF7FFFFFu),
                                       static_cast<int>(0xFF7FFFFFu), -1);
    constexpr uint64_t kR40 = 0x000000003F800000ull;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x00), kR0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x10), kR1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x20), kR2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(g + 0x30), kR3);
    util::WriteUnaligned<uint64_t>(g + 0x40, kR40);
    util::WriteUnaligned<int32_t>(g + 0x48, -1);
}

// Shared Win32 threadpool parallel fan-out (bounded workers, RAII join guard, noexcept callback).
inline int MaxRenderParWorkers(int cap = 6) noexcept
{
    static const int halfCores = [] {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const int w = static_cast<int>(si.dwNumberOfProcessors / 2u);
        return w < 2 ? 1 : w;
    }();
    return halfCores > cap ? cap : halfCores;
}

struct ParDispatch {
    void (*fn)(int worker, void* ctx) noexcept;
    void* ctx;
    std::atomic<int> nextWorker;
};

inline void CALLBACK ParTpCallback(PTP_CALLBACK_INSTANCE, PVOID context, PTP_WORK) noexcept
{
    auto* const d = static_cast<ParDispatch*>(context);
    const int w = d->nextWorker.fetch_add(1, std::memory_order_relaxed);
    d->fn(w, d->ctx);
}

struct TpWorkJoinGuard {
    PTP_WORK work = nullptr;
    ~TpWorkJoinGuard() noexcept
    {
        if (work) {
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
};

inline void RunParallelWork(int workers, void (*fn)(int, void*) noexcept, void* ctx) noexcept
{
    if (workers <= 1) {
        fn(0, ctx);
        return;
    }
    ParDispatch d{fn, ctx, {1}};
    PTP_WORK work = CreateThreadpoolWork(ParTpCallback, &d, nullptr);
    if (!work) {
        for (int w = 0; w < workers; ++w) fn(w, ctx);
        return;
    }
    TpWorkJoinGuard joinGuard{work};
    for (int w = 1; w < workers; ++w) SubmitThreadpoolWork(work);
    fn(0, ctx);
}

// Clamped sub-section [start, min(start + maxLen, s.end)).
inline Section SubRange(const Section& s, uint8_t* start, size_t maxLen) noexcept
{
    uint8_t* const end = (start < s.end && static_cast<size_t>(s.end - start) > maxLen) ? (start + maxLen) : s.end;
    return Section{start, end};
}

// Locate the single .rdata pointer slot holding `targetFn` (returns nullptr if 0 or >1 matches).
inline void** FindUniqueRdataSlot(const GameModule& game, const void* targetFn) noexcept
{
    void** slot = nullptr;
    int n = 0;
    for (uint8_t* p = game.rdata.begin; p + 8 <= game.rdata.end; p += 8) {
        if (util::ReadUnaligned<const void*>(p) == targetFn) {
            slot = reinterpret_cast<void**>(p);
            ++n;
        }
    }
    return n == 1 ? slot : nullptr;
}

// Append MakePointer PatchSites for every .rdata slot currently pointing to `targetFn`. Returns number appended.
inline int AppendRdataPointerSites(const GameModule& game, const void* targetFn, void* hookFn,
                                   std::vector<rollback::PatchSite>& out)
{
    int count = 0;
    for (auto** slot = reinterpret_cast<void**>(game.rdata.begin); slot + 1 <= reinterpret_cast<void**>(game.rdata.end); ++slot) {
        if (*slot == targetFn) {
            out.push_back(rollback::PatchSite::MakePointer(slot, hookFn));
            ++count;
        }
    }
    return count;
}

#ifdef OPF_SELFTEST
// Shared injectable RollbackOps fault harness for render self-tests.
struct RollbackHarness {
    bool failProtect = false;
    int failProtectAt = 1;
    bool failFlush = false;
    bool failAddFn = false;
    bool failDelFn = false;
    int failWriteAt = 0;       // 1-indexed write call that tears & fails (0 = never fail writes)
    size_t partialBytes = 0;   // bytes to write on the failing call (0 = full bytes.size())
    bool failRestore = false;  // subsequent writes after failWriteAt fail
    int writeCalls = 0;
    int protectCalls = 0;
    int flushCalls = 0;
    int addFnCalls = 0;
    int delFnCalls = 0;
    int freeCalls = 0;
    int tornCalls = 0;

    static inline RollbackHarness* active = nullptr;

    static void OnTorn(const char*, const void*, size_t, void*) noexcept
    {
        if (active) ++active->tornCalls;
    }
    static BOOL Protect(void* a, size_t n, DWORD p, DWORD* o) noexcept
    {
        if (active) {
            const int call = ++active->protectCalls;
            if (active->failProtect && call >= active->failProtectAt) return FALSE;
        }
        return VirtualProtect(a, n, p, o);
    }
    static BOOL Flush(HANDLE h, const void* a, size_t n) noexcept
    {
        if (active) {
            ++active->flushCalls;
            if (active->failFlush) return FALSE;
        }
        return FlushInstructionCache(h, a, n);
    }
    static BOOLEAN AddFn(PRUNTIME_FUNCTION rf, DWORD cnt, DWORD64 base) noexcept
    {
        if (active) {
            ++active->addFnCalls;
            if (active->failAddFn) return FALSE;
        }
        return RtlAddFunctionTable(rf, cnt, base);
    }
    static BOOLEAN DelFn(PRUNTIME_FUNCTION rf) noexcept
    {
        if (active) {
            ++active->delFnCalls;
            if (active->failDelFn) return FALSE;
        }
        return RtlDeleteFunctionTable(rf);
    }
    static BOOL Free(void* base) noexcept
    {
        if (active) ++active->freeCalls;
        return FreeOwnCode(base);
    }
    static bool Write(void* at, std::span<const uint8_t> bytes) noexcept
    {
        if (!active) return WriteCode(at, bytes);
        const int call = ++active->writeCalls;
        if (active->failWriteAt > 0 && call == active->failWriteAt) {
            const size_t n = (active->partialBytes > 0 && active->partialBytes < bytes.size()) ? active->partialBytes : bytes.size();
            DWORD old = 0;
            if (VirtualProtect(at, bytes.size(), PAGE_EXECUTE_READWRITE, &old) != FALSE) {
                std::memcpy(at, bytes.data(), n);
                VirtualProtect(at, bytes.size(), old, &old);
                FlushInstructionCache(GetCurrentProcess(), at, bytes.size());
            }
            return false;
        }
        if (active->failWriteAt > 0 && call > active->failWriteAt && active->failRestore) return false;
        DWORD old = 0;
        if (VirtualProtect(at, bytes.size(), PAGE_EXECUTE_READWRITE, &old) == FALSE) return false;
        std::memcpy(at, bytes.data(), bytes.size());
        VirtualProtect(at, bytes.size(), old, &old);
        FlushInstructionCache(GetCurrentProcess(), at, bytes.size());
        return true;
    }

    rollback::RollbackOps MakeOps(bool hookProtect = true, bool hookFlush = true,
                                  bool hookUnwind = true, bool hookTorn = false) noexcept
    {
        rollback::RollbackOps ops{};
        ops.writeCode = &Write;
        ops.freeCode = &Free;
        if (hookProtect) ops.protectMem = &Protect;
        if (hookFlush) ops.flushCache = &Flush;
        if (hookUnwind) {
            ops.addFnTable = &AddFn;
            ops.deleteFnTable = &DelFn;
        }
        if (hookTorn) ops.onTornInstruction = &OnTorn;
        return ops;
    }
};

struct RollbackHarnessScope {
    explicit RollbackHarnessScope(RollbackHarness& h) noexcept { RollbackHarness::active = &h; }
    ~RollbackHarnessScope() noexcept { RollbackHarness::active = nullptr; }
    RollbackHarnessScope(const RollbackHarnessScope&) = delete;
    RollbackHarnessScope& operator=(const RollbackHarnessScope&) = delete;
};
#endif

}  // namespace opf::render
