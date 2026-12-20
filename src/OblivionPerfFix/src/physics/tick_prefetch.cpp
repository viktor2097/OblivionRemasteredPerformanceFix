// TickQueuePrefetch:
// Overlaps the two-level dependent DRAM pointer chase (FTickFunction* -> FInternalData*) inside
// FTickTaskLevel::QueueAllTicks (exe+0x37C7610 -> FTickFunction::QueueTickFunction exe+0x37C7920).
//
// Why (w59_profile 1 kHz captures):
//   exe+0x37C7949 (after `mov rcx, [rcx+20h]` reading FTickFunction::InternalData) and exe+0x37C795A
//   (after `movsxd rax, [rcx+4]` reading InternalData->LastFrameTicked) burned 27 GameThread samples
//   on slow Tamriel frames — classic serialized DRAM cache misses across thousands of scattered tick
//   functions and heap-allocated TUniquePtr<FInternalData> objects in AllEnabledTickFunctions.
//
// How (100% read-only before calling stock QueueAllTicks):
//   Redirects FTickTaskManager::StartFrame's single call site (exe+0x37CCDA8) to a small wrapper that
//   walks the level's AllEnabledTickFunctions TSet allocation bitset (TSparseArray at level+0x08) in a
//   two-stage software prefetch pipeline (prefetching FTickFunction* 8 elements ahead and
//   FTickFunction::InternalData at +0x20 once FTickFunction* has arrived), then calls stock QueueAllTicks.
//   Zero state mutations, zero behavior change, 100% identical tick ordering.
#include "common.h"
#include "rollback_safe.h"

#include <intrin.h>
#include <xmmintrin.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace opf {
namespace {

using QueueAllTicksFn = void (*)(void* level);

// FTickTaskManager::StartFrame loop calling FTickTaskLevel::QueueAllTicks (exe+0x37CCD92..0x37CCDB8)
constexpr char kStartFrameLoop[] =
    "85 C0 7E 22 "                // +00: test eax, eax; jle +22h
    "48 8B FE "                   // +04: mov rdi, rsi
    "0F 1F 80 00 00 00 00 "       // +07: nop7
    "48 8B 4B 10 "                // +0E: mov rcx, [rbx+10h]
    "48 8B 0C 39 "                // +12: mov rcx, [rcx+rdi]
    "E8 ?? ?? ?? ?? "             // +16: call FTickTaskLevel::QueueAllTicks
    "FF C6 "                      // +1B: inc esi
    "48 8D 7F 08 "                // +1D: lea rdi, [rdi+8]
    "3B 73 18 7C E8";             // +21: cmp esi, [rbx+18h]; jl -18h
constexpr size_t kCallOff = 0x16;

// Pin FTickTaskLevel::AllEnabledTickFunctions layout inside QueueAllTicks (exe+0x37C7643):
//   +0x08: TSparseArray::Data (16B TSetElement: [+0x00] FTickFunction*)
//   +0x10: TSparseArray::Data.ArrayNum
//   +0x18: AllocationFlags.InlineData[4] (16B)
//   +0x28: AllocationFlags.SecondaryData (uint32*)
//   +0x30: AllocationFlags.NumBits
constexpr char kQueueLayoutCheck[] =
    "49 8D 77 08 "                // +33: lea rsi, [r15+8]
    "44 89 45 A7 "                // +37: mov [rbp-59h], r8d
    "44 8B 5E 28 "                // +3B: mov r11d, [rsi+28h]
    "4C 8D 56 10";                // +3F: lea r10, [rsi+10h]
constexpr size_t kQueueLayoutOff = 0x33;

// Pin QueueTickFunction's InternalData (+0x20) and LastFrameTicked (+0x04) loads (exe+0x37C7945)
constexpr char kQueueFnCheck[] =
    "48 8B 49 20 "                // +25: mov rcx, [rcx+20h]
    "4D 8B E8 "                   // +29: mov r13, r8
    "4C 8B 05 ?? ?? ?? ?? "       // +2C: mov r8, [GFrameCounter]
    "48 8B EA "                   // +33: mov rbp, rdx
    "48 63 41 04 "                // +36: movsxd rax, [rcx+4]
    "49 3B C0";                   // +3A: cmp rax, r8
constexpr size_t kQueueFnOff = 0x25;
constexpr size_t kQueueCallInAllTicks = 0x14E;  // exe+0x37C775E: call QueueTickFunction

QueueAllTicksFn g_origQueueAllTicks = nullptr;
uint8_t* g_callSite = nullptr;
uint8_t* g_stub = nullptr;
bool g_installed = false;
std::atomic<uint64_t> g_calls{0};
std::atomic<uint64_t> g_prefetched{0};

void PrefetchLevelTickFunctions(const uint8_t* level)
{
    if (!level) return;
    const uint8_t* const data = *reinterpret_cast<const uint8_t* const*>(level + 0x08);
    const int32_t arrayNum = *reinterpret_cast<const int32_t*>(level + 0x10);
    const int32_t numBits = *reinterpret_cast<const int32_t*>(level + 0x30);
    const int32_t limit = (std::min)(arrayNum, numBits);
    if (!data || limit < 64 || limit > 262144) return;

    const uint32_t* const secondary = *reinterpret_cast<const uint32_t* const*>(level + 0x28);
    const uint32_t* const bits = secondary ? secondary : reinterpret_cast<const uint32_t*>(level + 0x18);
    const uint32_t words = static_cast<uint32_t>((limit + 31) >> 5);
    const uint32_t tailBits = static_cast<uint32_t>(limit) & 31u;
    const uint32_t lastMask = tailBits ? ((1u << tailBits) - 1u) : 0xFFFFFFFFu;

    constexpr size_t kLag = 8;
    const uint8_t* ring[kLag] = {};
    size_t pos = 0;

    for (uint32_t w = 0; w < words; ++w) {
        uint32_t mask = bits[w];
        if (w + 1 == words) mask &= lastMask;
        while (mask) {
            unsigned long bit = 0;
            _BitScanForward(&bit, mask);
            mask &= mask - 1u;
            const size_t idx = (static_cast<size_t>(w) << 5) | static_cast<size_t>(bit);
            const uint8_t* const ft = *reinterpret_cast<const uint8_t* const*>(data + idx * 16);
            if (ft) _mm_prefetch(reinterpret_cast<const char*>(ft), _MM_HINT_T0);
            const uint8_t* const prev = ring[pos & (kLag - 1)];
            if (prev) {
                const char* const idata = *reinterpret_cast<const char* const*>(prev + 0x20);
                _mm_prefetch(idata, _MM_HINT_T0);
            }
            ring[pos & (kLag - 1)] = ft;
            ++pos;
        }
    }

    const size_t drain = pos < kLag ? pos : kLag;
    for (size_t i = 0; i < drain; ++i) {
        const uint8_t* const prev = ring[(pos - drain + i) & (kLag - 1)];
        if (prev) {
            const char* const idata = *reinterpret_cast<const char* const*>(prev + 0x20);
            _mm_prefetch(idata, _MM_HINT_T0);
        }
    }

    g_calls.fetch_add(1, std::memory_order_relaxed);
    g_prefetched.fetch_add(static_cast<uint64_t>(pos), std::memory_order_relaxed);
}

void QueueAllTicksHook(void* level)
{
    PrefetchLevelTickFunctions(static_cast<const uint8_t*>(level));
    g_origQueueAllTicks(level);
}

}  // namespace

void TickQueuePrefetchRunDirect(const void* level)
{
    PrefetchLevelTickFunctions(static_cast<const uint8_t*>(level));
}

bool InstallTickQueuePrefetch(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[tickpf] only at start-up: TickQueuePrefetch not installed");
        return false;
    }
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kStartFrameLoop));
    if (hits.size() != 1) {
        Log("[tickpf] StartFrame QueueAllTicks call site not uniquely found (%zu): not installed", hits.size());
        return false;
    }
    uint8_t* const callSite = hits[0] + kCallOff;
    uint8_t* const queueAll = RipTarget(callSite, 1, 5);
    if (!game.text.Contains(queueAll) || queueAll + 0x180 > game.text.end ||
        !MatchesAt(queueAll + kQueueLayoutOff, ParsePattern(kQueueLayoutCheck)) ||
        queueAll[kQueueCallInAllTicks] != 0xE8) {
        Log("[tickpf] QueueAllTicks layout mismatch: not installed");
        return false;
    }
    uint8_t* const queueFn = RipTarget(queueAll + kQueueCallInAllTicks, 1, 5);
    if (!game.text.Contains(queueFn) || queueFn + 0x50 > game.text.end ||
        !MatchesAt(queueFn + kQueueFnOff, ParsePattern(kQueueFnCheck))) {
        Log("[tickpf] QueueTickFunction layout mismatch: not installed");
        return false;
    }

    uint8_t* const stub = AllocNearGame(16);
    if (!stub) {
        Log("[tickpf] AllocNearGame failed: not installed");
        return false;
    }
    uint8_t stubCode[16];
    memset(stubCode, 0xCC, sizeof stubCode);
    stubCode[0] = 0xFF;
    stubCode[1] = 0x25;
    memset(stubCode + 2, 0, 4);
    const uintptr_t hookAddr = reinterpret_cast<uintptr_t>(&QueueAllTicksHook);
    memcpy(stubCode + 6, &hookAddr, 8);
    memcpy(stub, stubCode, sizeof stubCode);
    const int64_t disp = stub - (callSite + 5);
    if (disp != static_cast<int32_t>(disp)) {
        FreeOwnCode(stub);
        Log("[tickpf] rel32 out of range: not installed");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(stub, 16, "tickpf")) {
        Log("[tickpf] SealExecMemory failed: not installed");
        return false;
    }
    g_origQueueAllTicks = reinterpret_cast<QueueAllTicksFn>(queueAll);
    uint8_t patch[5] = {0xE8, 0, 0, 0, 0};
    const int32_t rel = static_cast<int32_t>(disp);
    memcpy(patch + 1, &rel, 4);
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(callSite, patch, 5);
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), stub, {}, /*liveExposed=*/!beforeGameCode, "tickpf");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) g_origQueueAllTicks = nullptr;
        Log("[tickpf] WriteCode failed: not installed");
        return false;
    }

    g_callSite = callSite;
    g_stub = stub;
    g_installed = true;
    Log("[tickpf] TickQueuePrefetch installed: call exe+0x%X -> QueueAllTicks exe+0x%X (QueueTickFunction exe+0x%X)",
        static_cast<unsigned>(callSite - game.base),
        static_cast<unsigned>(queueAll - game.base),
        static_cast<unsigned>(queueFn - game.base));
    return true;
}

void LogTickQueuePrefetchStats()
{
    static uint64_t lastCalls = 0, lastPf = 0;
    const uint64_t c = g_calls.load(std::memory_order_relaxed);
    const uint64_t p = g_prefetched.load(std::memory_order_relaxed);
    if (c == lastCalls) return;
    Log("[tickpf] since last report: %llu levels, %llu tick functions prefetched",
        static_cast<unsigned long long>(c - lastCalls),
        static_cast<unsigned long long>(p - lastPf));
    lastCalls = c;
    lastPf = p;
}

bool TickQueuePrefetchInfo(uint8_t** callSiteOut, uint8_t** origOut)
{
    if (!g_installed) return false;
    if (callSiteOut) *callSiteOut = g_callSite;
    if (origOut) *origOut = reinterpret_cast<uint8_t*>(g_origQueueAllTicks);
    return true;
}

}  // namespace opf
