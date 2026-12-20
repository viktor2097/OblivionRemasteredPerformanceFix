// NavLayersFast:
// Replaces the O(N^4) region-merging loop (Phase 3, exe+0x4181873..0x4181A97) and O(N^2) ID-compaction loop
// (Phase 4, exe+0x4181A97..0x4181B39) inside UE 5.3 Recast's rcBuildHeightfieldLayers (exe+0x41810C0) with a
// 100% bit-exact O(N + B^2 * group) algorithm.
//
// Why (w59_profile 1 kHz captures):
//   In Tamriel traversal, rcBuildHeightfieldLayers's inner Phase 3 conflict scan (exe+0x4181935..0x4181973)
//   was the #1 background worker hotspot across the entire game (3,862 samples FG0, 3,752 samples FG2X,
//   509 samples Hotspot #1), running concurrently during 71% of GameThread ReleaseTickGroup waits.
//   Stock Recast iterates every region k in [0, nregs) to find regs[k].id == oldId and linearly scans
//   regs[i].layers for k on every candidate (i, j) pair, restarting j = 0 on every merge (O(nregs^4)).
//
// Binary verification against build 19115871:
//   - Entry: exe+0x4181873 (fallthrough from Phase 2 at 0x418186D; no jumps into 0x4181874..0x4181B43 from
//     earlier phases; 0x4181520 jumps to 0x4181B44 when nregs == 0, which is untouched).
//   - Stack / ABI: rcBuildHeightfieldLayers frame is 4 pushes + sub rsp, 0x178 => rsp % 16 == 0,
//     [rsp+0..0x1F] is call shadow space, single .pdata UNWIND_INFO covers 0x418122E..0x4181B6B.
//   - Live inputs at 0x4181873: r12 = regs ([rsp+0x80]), [rsp+0xB8] = nregs, [rsp+0x44] = walkableHeight.
//   - Live outputs at 0x4181B4E (Phase 5): bx = compacted nlayers, edi = 0, r14d = [rsp+0x54];
//     all other registers are reloaded from stack at 0x4181B4E..0x4181C73 (or 0x41822EB if bx == 0).
//   - regs[k].layers and regs[k].neis are never read after Phase 3 (0x4181A97..0x418241B); they are only
//     freed in the epilogue (0x4182370..0x4182395), so keeping them untouched avoids all Phase 3 rcAlloc churn.
#include "common.h"
#include "rollback_safe.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace opf {

struct RcIntArray {
    int32_t* data;
    int32_t size;
    int32_t cap;
};

struct RcLayerRegion {
    RcIntArray layers;   // +0x00
    RcIntArray neis;     // +0x10
    uint16_t id;         // +0x20
    uint16_t pad22;      // +0x22
    uint32_t ymin;       // +0x24
    uint32_t ymax;       // +0x28
    uint8_t flags;       // +0x2C: bit0=remap, bit1=visited, bit2=base, bit3=hasSpans
    uint8_t pad2D[3];    // +0x2D
};

static_assert(sizeof(RcLayerRegion) == 0x30 &&
              offsetof(RcLayerRegion, layers) == 0x00 &&
              offsetof(RcLayerRegion, neis) == 0x10 &&
              offsetof(RcLayerRegion, id) == 0x20 &&
              offsetof(RcLayerRegion, ymin) == 0x24 &&
              offsetof(RcLayerRegion, ymax) == 0x28 &&
              offsetof(RcLayerRegion, flags) == 0x2C,
              "RcLayerRegion layout must match build 19115871");

namespace {

constexpr uint8_t kFlagRemap = 0x01;
constexpr uint8_t kFlagBase = 0x04;
constexpr uint8_t kFlagHasSpans = 0x08;
constexpr uint16_t kNotConnected = 0xFFFF;

// Phase 3 entry at exe+0x4181873 (43 bytes)
constexpr char kPhase3Entry[] =
    "8B 4C 24 44 "                // +00: mov ecx, [rsp+44h]
    "49 8D 74 24 08 "             // +04: lea rsi, [r12+8]
    "4C 8B BC 24 B8 00 00 00 "    // +09: mov r15, [rsp+0B8h]
    "49 8B E8 "                   // +11: mov rbp, r8
    "66 C1 E1 02 "                // +14: shl cx, 2
    "89 4C 24 44 "                // +18: mov [rsp+44h], ecx
    "4C 89 44 24 70 "             // +1C: mov [rsp+70h], r8
    "F6 46 24 04 "                // +21: test byte ptr [rsi+24h], 4
    "0F 84 E4 01 00 00";          // +25: je +0x1E4 (0x4181A82)

// Phase 3 inner conflict check at +0xB2 (exe+0x4181925)
constexpr char kPhase3ScanCheck[] =
    "41 0F B7 5B FC "             // movzx ebx, word ptr [r11-4]
    "4D 8D 4C 24 20 "             // lea r9, [r12+20h]
    "41 8B D0 45 8B D0 "          // mov edx, r8d; mov r10d, r8d
    "66 41 39 19 75 2C";          // cmp [r9], bx; jne +2Ch

// Phase 4 entry at +0x224 (exe+0x4181A97)
constexpr char kPhase4Entry[] =
    "4D 8B C7 "                   // mov r8, r15
    "49 8D 54 24 2C "             // lea rdx, [r12+2Ch]
    "41 BF FF FF 00 00";          // mov r15d, 0FFFFh

// Phase 4 exit + nregs==0 landing + Phase 5 entry at +0x2C1 (exe+0x4181B34..0x4181B56)
constexpr char kPhase4Tail[] =
    "44 8B 74 24 54 "             // +2C1: mov r14d, [rsp+54h]
    "EB 13 "                      // +2C6: jmp +13h (Phase 5 at +2DB)
    "48 8D 7E F8 "                // +2C8: lea rdi, [rsi-8]
    "E9 BC FE FF FF "             // +2CC: jmp 0x4181A00
    "48 89 44 24 58 "             // +2D1: mov [rsp+58h], rax
    "41 8B D8 "                   // +2D6: mov ebx, r8d
    "33 FF "                      // +2D9: xor edi, edi
    "48 8B AC 24 C0 00 00 00";    // +2DB: mov rbp, [rsp+0C0h]

constexpr size_t kOffScanCheck = 0xB2;
constexpr size_t kOffPhase4 = 0x224;
constexpr size_t kOffTail = 0x2C1;
constexpr size_t kOffPhase5 = 0x2DB;

struct Scratch {
    std::vector<int32_t> idHead;
    std::vector<int32_t> idTail;
    std::vector<int32_t> idNext;
    std::vector<uint32_t> layerStamp;
    std::vector<int32_t> baseList;
    std::vector<uint16_t> touchedIds;
    std::vector<uint32_t> remapCount;
    uint32_t stamp = 0;

    // Preallocate all scratch vectors up front before any mutation.
    bool Prepare(size_t n) noexcept
    {
        try {
            if (idHead.size() != 65536) idHead.assign(65536, -1);
            if (idTail.size() != 65536) idTail.assign(65536, -1);
            if (remapCount.size() != 65536) remapCount.assign(65536, 0);
            if (idNext.size() < n) idNext.resize(n);
            if (layerStamp.size() < n) layerStamp.assign(n, 0);
            if (baseList.capacity() < n) baseList.reserve(n);
            if (touchedIds.capacity() < 65536) touchedIds.reserve(65536);
            return true;
        } catch (...) {
            return false;
        }
    }
};

// Zero-allocation stock-exact Phase 3 + Phase 4 fallback used only if scratch allocation fails (OOM).
uint32_t StockMergeAndCompactNoAlloc(RcLayerRegion* regs, size_t n, uint32_t h) noexcept
{
    for (size_t i = 0; i < n; ++i) {
        if (!(regs[i].flags & kFlagBase)) continue;
        const uint16_t newId = regs[i].id;
        for (size_t j = 0; j < n; ++j) {
            if (j == i || !(regs[j].flags & kFlagBase)) continue;
            const uint32_t iYmin = regs[i].ymin, iYmax = regs[i].ymax;
            const uint32_t jYmin = regs[j].ymin, jYmax = regs[j].ymax;
            if (iYmin > jYmax + h || iYmax + h < jYmin) continue;
            const uint32_t maxY = iYmax > jYmax ? iYmax : jYmax;
            const uint32_t minY = iYmin < jYmin ? iYmin : jYmin;
            if (static_cast<int32_t>(maxY - minY) >= 255) continue;
            const uint16_t oldId = regs[j].id;
            bool conflict = false;
            for (size_t k = 0; k < n && !conflict; ++k) {
                if (regs[k].id != oldId) continue;
                for (size_t a = 0; a < n && !conflict; ++a) {
                    if (regs[a].id != newId) continue;
                    const RcIntArray& la = regs[a].layers;
                    for (int32_t m = 0; m < la.size; ++m) {
                        if (static_cast<size_t>(la.data[m]) == k) { conflict = true; break; }
                    }
                }
            }
            if (conflict) continue;
            if (oldId == kNotConnected) break;
            uint32_t mergedMin = iYmin, mergedMax = iYmax;
            for (size_t k = 0; k < n; ++k) {
                if (regs[k].id != oldId) continue;
                regs[k].flags &= static_cast<uint8_t>(~kFlagBase);
                regs[k].id = newId;
                if (regs[k].ymin < mergedMin) mergedMin = regs[k].ymin;
                if (regs[k].ymax > mergedMax) mergedMax = regs[k].ymax;
            }
            regs[i].ymin = mergedMin;
            regs[i].ymax = mergedMax;
            j = static_cast<size_t>(-1);
        }
    }
    for (size_t k = 0; k < n; ++k) {
        if (regs[k].flags & kFlagHasSpans) {
            regs[k].flags |= kFlagRemap;
        } else {
            regs[k].flags &= static_cast<uint8_t>(~kFlagRemap);
            regs[k].id = kNotConnected;
        }
    }
    uint32_t nextId = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!(regs[i].flags & kFlagRemap)) continue;
        const uint16_t oldId = regs[i].id;
        const uint16_t assignedId = static_cast<uint16_t>(nextId++);
        for (size_t k = i; k < n; ++k) {
            if (regs[k].id == oldId) {
                regs[k].id = assignedId;
                regs[k].flags &= static_cast<uint8_t>(~kFlagRemap);
            }
        }
    }
    return nextId;
}

thread_local Scratch t_scratch;

std::atomic<uint64_t> g_calls{0};
std::atomic<uint64_t> g_regions{0};
std::atomic<uint64_t> g_merges{0};
uint8_t* g_site = nullptr;
uint8_t* g_stub = nullptr;
bool g_installed = false;

uint32_t FastMergeAndCompactImpl(RcLayerRegion* regs, intptr_t nregs, int32_t walkableHeight)
{
    if (!regs || nregs <= 0) return 0;

    g_calls.fetch_add(1, std::memory_order_relaxed);
    g_regions.fetch_add(static_cast<uint64_t>(nregs), std::memory_order_relaxed);

    const uint32_t h = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<uint16_t>(walkableHeight) << 2));
    const size_t n = static_cast<size_t>(nregs);

    Scratch& sc = t_scratch;
    if (!sc.Prepare(n)) {
        return StockMergeAndCompactNoAlloc(regs, n, h);
    }
    sc.baseList.clear();
    sc.touchedIds.clear();

    // Build per-id intrusive singly-linked lists (O(n)) and compact list of base regions.
    for (int32_t k = 0; k < static_cast<int32_t>(n); ++k) {
        const uint16_t id = regs[k].id;
        sc.idNext[static_cast<size_t>(k)] = -1;
        if (sc.idHead[id] < 0) {
            sc.idHead[id] = k;
            sc.idTail[id] = k;
            sc.touchedIds.push_back(id);
        } else {
            sc.idNext[static_cast<size_t>(sc.idTail[id])] = k;
            sc.idTail[id] = k;
        }
        if (regs[k].flags & kFlagBase) sc.baseList.push_back(k);
    }

    uint64_t localMerges = 0;
    const size_t nBase = sc.baseList.size();

    // Phase 3: merge overlapping compatible base regions (bit-exact with exe+0x4181873..0x4181A97).
    for (size_t bi = 0; bi < nBase; ++bi) {
        const int32_t i = sc.baseList[bi];
        if (!(regs[i].flags & kFlagBase)) continue;

        const uint16_t newId = regs[i].id;

        if (++sc.stamp == 0) {
            // Reset the entire stamp vector on wrap so a subsequent larger tile never sees stale stamps.
            std::fill(sc.layerStamp.begin(), sc.layerStamp.end(), 0u);
            sc.stamp = 1;
        }
        const uint32_t curStamp = sc.stamp;

        // Seed layer membership from regs[i].layers (original Phase 2 array).
        {
            const RcIntArray& li = regs[i].layers;
            for (int32_t m = 0; m < li.size; ++m) {
                const uint32_t v = static_cast<uint32_t>(li.data[m]);
                if (v < n) sc.layerStamp[v] = curStamp;
            }
        }

        for (size_t bj = 0; bj < nBase; ++bj) {
            const int32_t j = sc.baseList[bj];
            if (j == i) continue;
            if (!(regs[j].flags & kFlagBase)) continue;

            const uint32_t iYmin = regs[i].ymin;
            const uint32_t iYmax = regs[i].ymax;
            const uint32_t jYmin = regs[j].ymin;
            const uint32_t jYmax = regs[j].ymax;

            // Exact unsigned overlapRange(iYmin, iYmax + h, jYmin, jYmax + h)
            if (iYmin > jYmax + h) continue;
            if (iYmax + h < jYmin) continue;

            // Exact unsigned min/max, signed < 255 height-span check (exe+0x4181906..0x418191F)
            const uint32_t maxY = iYmax > jYmax ? iYmax : jYmax;
            const uint32_t minY = iYmin < jYmin ? iYmin : jYmin;
            if (static_cast<int32_t>(maxY - minY) >= 255) continue;

            const uint16_t oldId = regs[j].id;

            // O(|group(oldId)|) conflict check using O(1) generation-stamped membership table.
            bool conflict = false;
            for (int32_t k = sc.idHead[oldId]; k >= 0; k = sc.idNext[static_cast<size_t>(k)]) {
                if (sc.layerStamp[static_cast<size_t>(k)] == curStamp) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) continue;

            // Stock exe+0x418197E: if (oldId == 0xFFFF) break out of j loop.
            if (oldId == kNotConnected) break;

            // Merge every region k with id == oldId into newId (O(|group(oldId)|)).
            uint32_t mergedMin = iYmin;
            uint32_t mergedMax = iYmax;
            for (int32_t k = sc.idHead[oldId]; k >= 0; k = sc.idNext[static_cast<size_t>(k)]) {
                RcLayerRegion& rk = regs[k];
                rk.flags &= static_cast<uint8_t>(~kFlagBase);
                rk.id = newId;
                const RcIntArray& lk = rk.layers;
                for (int32_t m = 0; m < lk.size; ++m) {
                    const uint32_t v = static_cast<uint32_t>(lk.data[m]);
                    if (v < n) sc.layerStamp[v] = curStamp;
                }
                if (rk.ymin < mergedMin) mergedMin = rk.ymin;
                if (rk.ymax > mergedMax) mergedMax = rk.ymax;
            }
            regs[i].ymin = mergedMin;
            regs[i].ymax = mergedMax;

            // Splice oldId's list onto newId's list in O(1) (no-op if oldId == newId).
            if (oldId != newId && sc.idHead[oldId] >= 0) {
                if (sc.idHead[newId] < 0) {
                    sc.idHead[newId] = sc.idHead[oldId];
                    sc.idTail[newId] = sc.idTail[oldId];
                    sc.touchedIds.push_back(newId);
                } else {
                    sc.idNext[static_cast<size_t>(sc.idTail[newId])] = sc.idHead[oldId];
                    sc.idTail[newId] = sc.idTail[oldId];
                }
                sc.idHead[oldId] = -1;
                sc.idTail[oldId] = -1;
            }

            ++localMerges;
            // Restart j loop from 0 (matching exe+0x4181A62 -> 0x41818C0).
            bj = static_cast<size_t>(-1);
        }
    }

    // Reset only the touched idHead/idTail buckets so next call stays O(nregs).
    for (uint16_t id : sc.touchedIds) {
        sc.idHead[id] = -1;
        sc.idTail[id] = -1;
    }

    if (localMerges) g_merges.fetch_add(localMerges, std::memory_order_relaxed);

    // Phase 4 (exe+0x4181A97..0x4181B39): O(n) bit-exact ID compaction.
    // Pass 1: bit0(remap) = bit3(hasSpans); if !hasSpans, id = 0xFFFF.
    // Build per-id buckets & live remap counts so Pass 2 reproduces stock exe+0x4181AE3..0x4181B32
    // bit-for-bit, including stock's ID-aliasing quirk (k >= i matching a newly assigned nextId when
    // another later region originally held oldId == assignedId) and active 0xFFFF entries.
    sc.touchedIds.clear();
    for (int32_t k = 0; k < static_cast<int32_t>(n); ++k) {
        uint8_t fl = regs[k].flags;
        if (fl & kFlagHasSpans) {
            fl |= kFlagRemap;
        } else {
            fl &= static_cast<uint8_t>(~kFlagRemap);
            regs[k].id = kNotConnected;
        }
        regs[k].flags = fl;

        const uint16_t id = regs[k].id;
        sc.idNext[static_cast<size_t>(k)] = -1;
        if (sc.idHead[id] < 0) {
            sc.idHead[id] = k;
            sc.idTail[id] = k;
            sc.touchedIds.push_back(id);
        } else {
            sc.idNext[static_cast<size_t>(sc.idTail[id])] = k;
            sc.idTail[id] = k;
        }
        if (fl & kFlagRemap) ++sc.remapCount[id];
    }

    // Pass 2: compact IDs in ascending first-appearance order.
    uint16_t nextId = 0;
    for (int32_t i = 0; i < static_cast<int32_t>(n); ++i) {
        if (!(regs[i].flags & kFlagRemap)) continue;
        const uint16_t oldId = regs[i].id;
        const uint16_t assignedId = nextId++;

        const int32_t head = sc.idHead[oldId];
        sc.idHead[oldId] = -1;
        sc.idTail[oldId] = -1;
        sc.remapCount[oldId] = 0;

        // Only move k >= i into assignedId's bucket if some future i' > i still has remap=1 on assignedId.
        const bool keepInAssigned = (assignedId != oldId) && (sc.remapCount[assignedId] > 0);
        int32_t cur = head;
        while (cur >= 0) {
            const int32_t nxt = sc.idNext[static_cast<size_t>(cur)];
            if (cur >= i) {
                regs[cur].id = assignedId;
                regs[cur].flags &= static_cast<uint8_t>(~kFlagRemap);
                if (keepInAssigned) {
                    sc.idNext[static_cast<size_t>(cur)] = -1;
                    if (sc.idHead[assignedId] < 0) {
                        sc.idHead[assignedId] = cur;
                        sc.idTail[assignedId] = cur;
                        sc.touchedIds.push_back(assignedId);
                    } else {
                        sc.idNext[static_cast<size_t>(sc.idTail[assignedId])] = cur;
                        sc.idTail[assignedId] = cur;
                    }
                }
            }
            cur = nxt;
        }
    }
    for (uint16_t id : sc.touchedIds) {
        sc.idHead[id] = -1;
        sc.idTail[id] = -1;
        sc.remapCount[id] = 0;
    }

    return nextId;
}

uint8_t* Discover(const GameModule& game, const char** why)
{
    const auto hits = FindAll(game.text, ParsePattern(kPhase3Entry));
    if (hits.size() != 1) {
        *why = "rcBuildHeightfieldLayers Phase 3 entry not uniquely found";
        return nullptr;
    }
    uint8_t* const site = hits[0];
    if (site + kOffPhase5 + 8 > game.text.end) {
        *why = "site too close to .text end";
        return nullptr;
    }
    if (!MatchesAt(site + kOffScanCheck, ParsePattern(kPhase3ScanCheck))) {
        *why = "Phase 3 conflict scan layout mismatch";
        return nullptr;
    }
    if (!MatchesAt(site + kOffPhase4, ParsePattern(kPhase4Entry))) {
        *why = "Phase 4 compaction entry mismatch";
        return nullptr;
    }
    if (!MatchesAt(site + kOffTail, ParsePattern(kPhase4Tail))) {
        *why = "Phase 4/5 tail boundary mismatch";
        return nullptr;
    }
    return site;
}

}  // namespace

uint16_t NavLayersFastRunDirect(void* regs, intptr_t nregs, int32_t walkableHeight)
{
    return static_cast<uint16_t>(FastMergeAndCompactImpl(static_cast<RcLayerRegion*>(regs), nregs, walkableHeight));
}

bool InstallNavLayersFast(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[navlayers] only at start-up: NavLayersFast not installed");
        return false;
    }
    const GameModule& game = Game();
    const char* why = nullptr;
    uint8_t* const site = Discover(game, &why);
    if (!site) {
        Log("[navlayers] %s: NavLayersFast not installed", why);
        return false;
    }

    uint8_t* const stub = AllocNearGame(16);
    if (!stub) {
        Log("[navlayers] AllocNearGame failed: NavLayersFast not installed");
        return false;
    }
    // 36-byte inline patch at Phase 3 entry (exe+0x4181873), jumping to Phase 5 (exe+0x4181B4E).
    const int64_t callDisp = stub - (site + 0x15);
    const int64_t jmpDisp = (site + kOffPhase5) - (site + 0x24);
    if (callDisp != static_cast<int32_t>(callDisp) || jmpDisp != static_cast<int32_t>(jmpDisp)) {
        FreeOwnCode(stub);
        Log("[navlayers] rel32 out of range: NavLayersFast not installed");
        return false;
    }

    // 14-byte absolute indirect jump to FastMergeAndCompactImpl: ff 25 00 00 00 00 <addr64>
    uint8_t stubCode[16];
    memset(stubCode, 0xCC, sizeof stubCode);
    stubCode[0] = 0xFF;
    stubCode[1] = 0x25;
    memset(stubCode + 2, 0, 4);
    const uintptr_t fnAddr = reinterpret_cast<uintptr_t>(&FastMergeAndCompactImpl);
    memcpy(stubCode + 6, &fnAddr, 8);
    memcpy(stub, stubCode, sizeof stubCode);
    if (!rollback::SealExecMemoryOrFree(stub, 16, "navlayers")) {
        Log("[navlayers] SealExecMemory failed: NavLayersFast not installed");
        return false;
    }
    const int32_t callRel = static_cast<int32_t>(callDisp);
    const int32_t jmpRel = static_cast<int32_t>(jmpDisp);

    uint8_t patch[36] = {
        0x4C, 0x89, 0xE1,                               // +00: mov rcx, r12
        0x48, 0x8B, 0x94, 0x24, 0xB8, 0x00, 0x00, 0x00, // +03: mov rdx, [rsp+0B8h]
        0x44, 0x8B, 0x44, 0x24, 0x44,                   // +0B: mov r8d, [rsp+44h]
        0xE8, 0, 0, 0, 0,                               // +10: call nearStub
        0x0F, 0xB7, 0xD8,                               // +15: movzx ebx, ax
        0x31, 0xFF,                                     // +18: xor edi, edi
        0x44, 0x8B, 0x74, 0x24, 0x54,                   // +1A: mov r14d, [rsp+54h]
        0xE9, 0, 0, 0, 0,                               // +1F: jmp Phase5 (+0x2DB)
    };
    memcpy(patch + 0x11, &callRel, 4);
    memcpy(patch + 0x20, &jmpRel, 4);

    const rollback::PatchSite patchSite = rollback::PatchSite::MakeCode(site, patch, sizeof patch);
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&patchSite, 1), stub, {}, /*liveExposed=*/!beforeGameCode, "navlayers");
    if (!outcome.applied) {
        Log("[navlayers] WriteCode failed: NavLayersFast not installed");
        return false;
    }
    g_site = site;
    g_stub = stub;
    g_installed = true;
    Log("[navlayers] NavLayersFast installed: rcBuildHeightfieldLayers Phase3+4 exe+0x%X -> Phase5 exe+0x%X (stub 0x%p)",
        static_cast<unsigned>(site - game.base),
        static_cast<unsigned>((site + kOffPhase5) - game.base),
        static_cast<void*>(stub));
    return true;
}

void LogNavLayersFastStats()
{
    static uint64_t lastCalls = 0, lastRegions = 0, lastMerges = 0;
    const uint64_t c = g_calls.load(std::memory_order_relaxed);
    const uint64_t r = g_regions.load(std::memory_order_relaxed);
    const uint64_t m = g_merges.load(std::memory_order_relaxed);
    if (c == lastCalls) return;
    Log("[navlayers] since last report: %llu tiles, %llu regions, %llu merges",
        static_cast<unsigned long long>(c - lastCalls),
        static_cast<unsigned long long>(r - lastRegions),
        static_cast<unsigned long long>(m - lastMerges));
    lastCalls = c;
    lastRegions = r;
    lastMerges = m;
}

bool NavLayersFastInfo(uint8_t** siteOut, uint8_t** stubOut)
{
    if (!g_installed) return false;
    if (siteOut) *siteOut = g_site;
    if (stubOut) *stubOut = g_stub;
    return true;
}

}  // namespace opf
