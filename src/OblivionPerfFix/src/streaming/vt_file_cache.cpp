// VtFileCacheSize: scales UE 5.3's Virtual Texture global I/O file cache (fc.NumBlocks, default 256 x 64 KiB
// = 16 MiB) conservatively to the host PC's physical RAM at start-up (before FFileCache::Get() allocates it):
//   >= 24 GiB RAM -> 2048 blocks (128 MiB)
//   >= 16 GiB RAM -> 1024 blocks ( 64 MiB)
//   <  16 GiB RAM ->  512 blocks ( 32 MiB)
//
// Verified in Steam build 19115871 (FFileCache::FFileCache exe+0xDDA7C0, called once from FFileCache::Get() exe+0xDE166B):
// byte size uses signed 64-bit arithmetic (`movsxd rcx, [fc.BlockSize]; imul rcx, rbp; shl rcx, 10`) and int32 LRU indices,
// with zero VRAM cost (pure CPU page cache for VT streaming blocks). Written only when both fc.BlockSize == 64 and
// fc.NumBlocks == 256 (stock defaults), so any Engine.ini override applied later still wins.
#include "common.h"

#include <cstring>
#include <cwchar>

namespace opf {
namespace {

int32_t* g_blockSizeVar = nullptr;
int32_t* g_numBlocksVar = nullptr;
int32_t g_setBlocks = 0;
int32_t g_lastBlocks = 0;
bool g_liveLogged = false;

constexpr int32_t kStockBlockSize = 64;
constexpr int32_t kStockNumBlocks = 256;

int FindWideAll(const Section& s, const wchar_t* text, const uint8_t** out, int max)
{
    const size_t n = (wcslen(text) + 1) * sizeof(wchar_t);
    int found = 0;
    for (const uint8_t* p = s.begin; p + n <= s.end && found < max; p += 2)
        if (memcmp(p, text, n) == 0) out[found++] = p;
    return found;
}

// FileCache.cpp registration shape (build 19115871 exe+0x8E314B / 0x8E324B):
//   lea r8, [var]         (4C 8D 05 disp32)
//   lea rdx, [name]       (48 8D 15 disp32)
//   mov [rsp+30h], rdi    (48 89 7C 24 30)
//   mov dword [rsp+20h], 4
//   call [rax+38h]        (RegisterConsoleVariableRef int32)
uint8_t* FindFcCvar(const GameModule& game, const wchar_t* name, const char** why)
{
    const uint8_t* names[4] = {};
    const int nNames = FindWideAll(game.rdata, name, names, 4);
    if (!nNames) { *why = "fc.* CVar name not found in .rdata"; return nullptr; }
    const Pattern reg = ParsePattern("4C 8D 05 ?? ?? ?? ?? 48 8D 15");
    uint8_t* var = nullptr;
    int regs = 0;
    for (uint8_t* p = game.text.begin + 7; p + 7 <= game.text.end; ++p) {
        if (p[0] != 0x48 || p[1] != 0x8D || p[2] != 0x15) continue;
        const uint8_t* const t = RipTarget(p, 3, 7);
        bool isName = false;
        for (int i = 0; i < nNames; ++i) isName = isName || t == names[i];
        if (!isName) continue;
        ++regs;
        if (MatchesAt(p - 7, reg)) var = RipTarget(p - 7, 3, 7);
    }
    if (regs != 1 || !var || !game.data.Contains(var)) {
        *why = "fc.* CVar registration not unique or var outside .data";
        return nullptr;
    }
    return var;
}

int CountInt32Reads(const GameModule& game, const uint8_t* var)
{
    int reads = 0;
    for (const uint8_t* p = game.text.begin; p + 7 <= game.text.end; ++p) {
        const uint8_t* q = p;
        if ((*q & 0xF0) == 0x40) ++q;
        if (q + 6 <= game.text.end && (q[0] == 0x8B || q[0] == 0x63 || q[0] == 0x39 || q[0] == 0x3B) && (q[1] & 0xC7) == 0x05) {
            int32_t rel;
            memcpy(&rel, q + 2, 4);
            if (q + 6 + rel == var) ++reads;
        }
    }
    return reads;
}

bool Discover(const GameModule& game, int32_t** outBlockSize, int32_t** outNumBlocks, const char** why)
{
    uint8_t* const bs = FindFcCvar(game, L"fc.BlockSize", why);
    if (!bs) return false;
    uint8_t* const nb = FindFcCvar(game, L"fc.NumBlocks", why);
    if (!nb) return false;
    if (nb != bs + 4) { *why = "fc.BlockSize and fc.NumBlocks are not adjacent int32s"; return false; }
    if (CountInt32Reads(game, nb) < 1) { *why = "no code read of fc.NumBlocks found"; return false; }
    *outBlockSize = reinterpret_cast<int32_t*>(bs);
    *outNumBlocks = reinterpret_cast<int32_t*>(nb);
    return true;
}

}  // namespace

int VtFileCacheTargetBlocks(uint64_t totalRamMB)
{
    if (totalRamMB >= 24576) return 2048;  // >= 24 GiB RAM -> 128 MiB cache
    if (totalRamMB >= 16384) return 1024;  // >= 16 GiB RAM ->  64 MiB cache
    return 512;                            // <  16 GiB RAM ->  32 MiB cache
}

bool ApplyVtFileCacheSize(bool beforeGameCode)
{
    if (!beforeGameCode) {
        Log("[vtcache] loaded late: skipped (FFileCache::Get may already have allocated the cache)");
        return false;
    }
    const GameModule& game = Game();
    int32_t* bs = nullptr;
    int32_t* nb = nullptr;
    const char* why = "";
    if (!Discover(game, &bs, &nb, &why)) {
        Log("[vtcache] not applied: %s", why);
        return false;
    }
    g_blockSizeVar = bs;
    g_numBlocksVar = nb;
    if (*bs != kStockBlockSize || *nb != kStockNumBlocks) {
        Log("[vtcache] fc.BlockSize=%d, fc.NumBlocks=%d (not stock %d/%d): left alone", *bs, *nb, kStockBlockSize, kStockNumBlocks);
        return false;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    const uint64_t ramMB = GlobalMemoryStatusEx(&ms) ? (ms.ullTotalPhys >> 20) : 16384;
    const int32_t target = VtFileCacheTargetBlocks(ramMB);
    *nb = target;
    g_setBlocks = target;
    Log("[vtcache] fc.NumBlocks at exe+0x%X: %d -> %d (%d MiB CPU VT file cache for %.1f GiB RAM; Engine.ini still wins)",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(nb) - game.base), kStockNumBlocks, target,
        (target * kStockBlockSize) / 1024, static_cast<double>(ramMB) / 1024.0);
    return true;
}

void LogVtFileCacheSizeLive()
{
    if (!g_numBlocksVar || !g_blockSizeVar) return;
    const int32_t nb = *g_numBlocksVar;
    if (g_liveLogged && nb == g_lastBlocks) return;
    g_liveLogged = true;
    g_lastBlocks = nb;
    Log("[vtcache] live: fc.BlockSize=%d KiB, fc.NumBlocks=%d (%d MiB; %s)", *g_blockSizeVar, nb,
        (*g_blockSizeVar * nb) / 1024, g_setBlocks && nb == g_setBlocks ? "ours" : "game/ini");
}

#ifdef OPF_SELFTEST
bool VtFileCacheTestDiscover(const GameModule& game, uint32_t rva[2], const char** why)
{
    int32_t* bs = nullptr;
    int32_t* nb = nullptr;
    *why = "";
    if (!Discover(game, &bs, &nb, why)) return false;
    rva[0] = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(bs) - game.base);
    rva[1] = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(nb) - game.base);
    return true;
}
#endif

}  // namespace opf
