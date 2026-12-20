// LegacyFaceGenSkip: disables the 2006 Gamebryo legacy CPU FaceGen head-mesh and 9-layer DDS face-texture
// generation on OblivionThread / background loaders (`bUseFaceGenHeads:General` and `bFaceGenTexturing:General`).
//
// Why this is 100% lossless in Oblivion Remastered:
//   Altar / Unreal Engine 5 renders every NPC and player head as a MetaHuman driven directly from raw TESNPC morph floats
//   in the .esm records. Static analysis of Steam build 19115871 confirms 100% of runtime reads of bUseFaceGenHeads
//   (0x67E7057..0x6982B96) and bFaceGenTexturing (0x68469AA..0x68D7BAF) belong strictly to the legacy 2006 Gamebryo 3D
//   head/texture builders (e.g. QueuedHead::Run, which acquires a global FaceGen lock and can take up to 62 ms per NPC
//   during exterior cell crossings, causing OblivionThread stalls and grid_ms / pair_ms spikes on the game thread).
//   Zero UE5 / Altar code reads either setting or consumes the legacy Gamebryo FaceGen NiTriShape / DDS output.
//
// How it preserves the player's Oblivion.ini on disk:
//   - At start-up, saves both settings' initial values and zeroes them in memory.
//   - Detours INISettingCollection::ReadSetting (exe+0x66E05B0, 6-byte prologue) so after the engine reads Oblivion.ini,
//     we capture the player's real INI values and force both settings to 0 in memory.
//   - Restores the player's real INI values whenever INISettingCollection::WriteSetting (exe+0x66E0340) writes them,
//     cooperating cleanly with CellBufferPacedEvict's WriteSettingHook (no double-detour) or installing its own fallback
//     WriteSetting detour if CellBufferPacedEvict is not installed.
#include "common.h"
#include "../core/rollback_safe.h"

#include <atomic>
#include <cstring>

namespace opf {
namespace {

using IniSettingFn = uint64_t (*)(uint64_t coll, uint64_t setting, uint64_t r8, uint64_t r9);

// INISettingCollection::ReadSetting (exe+0x66E05B0 on Steam 19115871):
//   push rbp; push rsi; push rdi; push r15 (6-byte prologue, zero RIP-rel); lea rbp,[rsp-1E8h]; sub rsp,2E8h; ...
constexpr char kReadSetting[] =
    "40 55 56 57 41 57 48 8D AC 24 18 FE FF FF 48 81 EC E8 02 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 "
    "48 89 85 C0 01 00 00 45 32 FF 48 8B FA 48 83 7A 08 00 48 8B F1 0F 84";
constexpr size_t kReadSettingPrologue = 6;

// Fallback WriteSetting pattern (same as cell_buffer.cpp, used only if CellBufferPacedEvict is not installed)
constexpr char kWriteSetting[] =
    "48 89 5C 24 10 57 48 83 EC 40 48 8B FA 48 8B D9 48 85 D2 0F 84 ?? ?? ?? ?? 48 83 7A 08 00 0F 84";
constexpr size_t kWriteSettingPrologue = 6;

struct State {
    uint64_t* heads = nullptr;      // Setting { uint64_t val; const char* name; } for bUseFaceGenHeads:General
    uint64_t* tex = nullptr;        // Setting { uint64_t val; const char* name; } for bFaceGenTexturing:General
    uint8_t* readSetting = nullptr;
    IniSettingFn readOrig = nullptr;
    IniSettingFn writeOrig = nullptr;
    std::atomic<uint64_t> origHeads{1};
    std::atomic<uint64_t> origTex{1};
    bool installed = false;
    bool ownWriteHook = false;
} s;

std::atomic<uint64_t> g_readIntercepts{0};
std::atomic<uint64_t> g_writeRestores{0};
uint64_t g_logged = 0;

const uint8_t* FindAsciiOnce(const Section& sec, const char* text)
{
    const size_t n = strlen(text) + 1;
    const uint8_t* hit = nullptr;
    for (const uint8_t* p = sec.begin; p + n <= sec.end; ++p) {
        if (memcmp(p, text, n) == 0) {
            if (hit) return nullptr;  // ambiguous
            hit = p;
        }
    }
    return hit;
}

uint64_t* FindSettingStruct(const GameModule& game, const char* name, const char** why)
{
    const uint8_t* const str = FindAsciiOnce(game.rdata, name);
    if (!str) { *why = "FaceGen INI setting name not found uniquely in .rdata"; return nullptr; }
    const uint64_t strAddr = reinterpret_cast<uint64_t>(str);
    uint64_t* hit = nullptr;
    // Setting structs are 16 bytes { uint64_t value; const char* name; } aligned to 8 bytes in .data
    const uint8_t* p = game.data.begin + ((8 - (reinterpret_cast<uintptr_t>(game.data.begin) & 7)) & 7);
    for (; p + 16 <= game.data.end; p += 8) {
        uint64_t ptr = 0;
        memcpy(&ptr, p + 8, 8);
        if (ptr != strAddr) continue;
        if (hit) { *why = "FaceGen Setting struct ambiguous in .data"; return nullptr; }
        hit = reinterpret_cast<uint64_t*>(const_cast<uint8_t*>(p));
    }
    if (!hit) { *why = "FaceGen Setting struct not found in .data"; return nullptr; }
    return hit;
}

int CountByteSettingReads(const GameModule& game, const uint8_t* setting)
{
    int reads = 0;
    for (const uint8_t* p = game.text.begin; p + 7 <= game.text.end; ++p) {
        // cmp byte ptr [rip+disp32], imm8 (80 3D disp32 imm8)
        if (p[0] == 0x80 && p[1] == 0x3D) {
            int32_t rel;
            memcpy(&rel, p + 2, 4);
            if (p + 7 + rel == setting) ++reads;
            continue;
        }
        // movzx reg, byte ptr [rip+disp32] (0F B6 05/0D/... disp32)
        if (p[0] == 0x0F && p[1] == 0xB6 && (p[2] & 0xC7) == 0x05) {
            int32_t rel;
            memcpy(&rel, p + 3, 4);
            if (p + 7 + rel == setting) ++reads;
        }
    }
    return reads;
}

bool Discover(const GameModule& game, uint64_t** outHeads, uint64_t** outTex, uint8_t** outRead, int readsOut[2], const char** why)
{
    uint64_t* const heads = FindSettingStruct(game, "bUseFaceGenHeads:General", why);
    if (!heads) return false;
    uint64_t* const tex = FindSettingStruct(game, "bFaceGenTexturing:General", why);
    if (!tex) return false;
    const int r0 = CountByteSettingReads(game, reinterpret_cast<const uint8_t*>(heads));
    const int r1 = CountByteSettingReads(game, reinterpret_cast<const uint8_t*>(tex));
    if (r0 < 1 || r1 < 1) { *why = "code reads of FaceGen settings not found"; return false; }
    const auto rh = FindAll(game.text, ParsePattern(kReadSetting));
    if (rh.size() != 1) { *why = "INISettingCollection::ReadSetting not found once"; return false; }
    *outHeads = heads;
    *outTex = tex;
    *outRead = rh[0];
    readsOut[0] = r0;
    readsOut[1] = r1;
    return true;
}

uint64_t ReadSettingHook(uint64_t coll, uint64_t setting, uint64_t r8, uint64_t r9)
{
    const uint64_t r = s.readOrig(coll, setting, r8, r9);
    if (setting == reinterpret_cast<uint64_t>(s.heads) && s.heads) {
        s.origHeads.store(*s.heads, std::memory_order_relaxed);
        *s.heads = 0;
        g_readIntercepts.fetch_add(1, std::memory_order_relaxed);
    } else if (setting == reinterpret_cast<uint64_t>(s.tex) && s.tex) {
        s.origTex.store(*s.tex, std::memory_order_relaxed);
        *s.tex = 0;
        g_readIntercepts.fetch_add(1, std::memory_order_relaxed);
    }
    return r;
}

uint64_t FallbackWriteSettingHook(uint64_t coll, uint64_t setting, uint64_t r8, uint64_t r9)
{
    uint64_t copy[2];
    if (LegacyFaceGenRestoreForWrite(setting, copy))
        return s.writeOrig(coll, reinterpret_cast<uint64_t>(copy), r8, r9);
    return s.writeOrig(coll, setting, r8, r9);
}

bool EncodeJmpRel32(const uint8_t* at, size_t n, const uint8_t* to, uint8_t out[64])
{
    const int64_t rel = to - (at + 5);
    if (rel != static_cast<int32_t>(rel) || n < 5 || n > 64) return false;
    memset(out, 0x90, 64);
    out[0] = 0xE9;
    const int32_t r32 = static_cast<int32_t>(rel);
    memcpy(out + 1, &r32, 4);
    return true;
}

}  // namespace

bool LegacyFaceGenRestoreForWrite(uint64_t setting, uint64_t copyOut[2])
{
    if (!s.installed) return false;
    if (setting == reinterpret_cast<uint64_t>(s.heads) && s.heads) {
        copyOut[0] = s.origHeads.load(std::memory_order_relaxed);
        copyOut[1] = s.heads[1];
        g_writeRestores.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (setting == reinterpret_cast<uint64_t>(s.tex) && s.tex) {
        copyOut[0] = s.origTex.load(std::memory_order_relaxed);
        copyOut[1] = s.tex[1];
        g_writeRestores.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

bool InstallLegacyFaceGenSkip(bool beforeGameCode)
{
    if (s.installed) return true;
    if (!beforeGameCode) {
        Log("[facegen] loaded late: skipped (must install before Oblivion.ini is read)");
        return false;
    }
    const GameModule& game = Game();
    uint64_t* heads = nullptr;
    uint64_t* tex = nullptr;
    uint8_t* readFn = nullptr;
    int reads[2] = {};
    const char* why = "";
    if (!Discover(game, &heads, &tex, &readFn, reads, &why)) {
        Log("[facegen] not installed: %s", why);
        return false;
    }
    // If CellBufferPacedEvict is not installed, verify we can install our own WriteSetting guard
    uint8_t* writeFn = nullptr;
    const bool shareCellBufWrite = CellBufferPacedEvictInstalled();
    if (!shareCellBufWrite) {
        const auto wh = FindAll(game.text, ParsePattern(kWriteSetting));
        if (wh.size() != 1 || wh[0][0] == 0xE9) {
            Log("[facegen] not installed: WriteSetting guard unavailable without CellBufferPacedEvict");
            return false;
        }
        writeFn = wh[0];
    }

    uint8_t* const mem = AllocNearGame(4096);
    if (!mem) {
        Log("[facegen] not installed: no free executable memory near game code");
        return false;
    }
    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};

    // ReadSetting trampoline at mem + 0, stub at mem + 64
    uint8_t* const readResume = readFn + kReadSettingPrologue;
    memcpy(mem, readFn, kReadSettingPrologue);
    memcpy(mem + kReadSettingPrologue, jmpAbs, 6);
    memcpy(mem + kReadSettingPrologue + 6, &readResume, 8);
    void* const rh = reinterpret_cast<void*>(&ReadSettingHook);
    memcpy(mem + 64, jmpAbs, 6);
    memcpy(mem + 70, &rh, 8);

    // Optional WriteSetting trampoline at mem + 128, stub at mem + 192
    if (writeFn) {
        uint8_t* const writeResume = writeFn + kWriteSettingPrologue;
        memcpy(mem + 128, writeFn, kWriteSettingPrologue);
        memcpy(mem + 128 + kWriteSettingPrologue, jmpAbs, 6);
        memcpy(mem + 128 + kWriteSettingPrologue + 6, &writeResume, 8);
        void* const wh = reinterpret_cast<void*>(&FallbackWriteSettingHook);
        memcpy(mem + 192, jmpAbs, 6);
        memcpy(mem + 198, &wh, 8);
    }

    uint8_t writeCode[64]{};
    uint8_t readCode[64]{};
    if ((writeFn && !EncodeJmpRel32(writeFn, kWriteSettingPrologue, mem + 192, writeCode)) ||
        !EncodeJmpRel32(readFn, kReadSettingPrologue, mem + 64, readCode)) {
        FreeOwnCode(mem);
        Log("[facegen] not installed: trampoline out of rel32 reach");
        return false;
    }

    if (!rollback::SealExecMemoryOrFree(mem, 4096, "facegen")) {
        return false;
    }

    s.heads = heads;
    s.tex = tex;
    s.readSetting = readFn;
    s.readOrig = reinterpret_cast<IniSettingFn>(mem);
    if (writeFn) s.writeOrig = reinterpret_cast<IniSettingFn>(mem + 128);
    s.origHeads.store(*heads, std::memory_order_relaxed);
    s.origTex.store(*tex, std::memory_order_relaxed);

    rollback::PatchSite sites[2]{};
    size_t nSites = 0;
    if (writeFn) sites[nSites++] = rollback::PatchSite::MakeCode(writeFn, writeCode, kWriteSettingPrologue);
    sites[nSites++] = rollback::PatchSite::MakeCode(readFn, readCode, kReadSettingPrologue);

    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(sites, nSites), mem, {}, /*liveExposed=*/false, "facegen");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            s.heads = nullptr;
            s.tex = nullptr;
            s.readSetting = nullptr;
            s.readOrig = nullptr;
            s.writeOrig = nullptr;
        }
        Log("[facegen] failed to patch %s", (writeFn && outcome.failedSite == 0) ? "WriteSetting" : "ReadSetting");
        return false;
    }
    if (writeFn) s.ownWriteHook = true;
    s.installed = true;
    *heads = 0;
    *tex = 0;

    Log("[facegen] installed: legacy Gamebryo FaceGen disabled (bUseFaceGenHeads exe+0x%X [%d reads], bFaceGenTexturing exe+0x%X [%d reads]; "
        "ReadSetting exe+0x%X detoured; WriteSetting %s; Oblivion.ini preserved on disk)",
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(heads) - game.base), reads[0],
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(tex) - game.base), reads[1],
        static_cast<unsigned>(readFn - game.base),
        shareCellBufWrite ? "shared with CellBufferPacedEvict" : "own fallback guard");
    return true;
}

void LogLegacyFaceGenSkipStats()
{
    if (!s.installed) return;
    const uint64_t ri = g_readIntercepts.load(std::memory_order_relaxed);
    const uint64_t wr = g_writeRestores.load(std::memory_order_relaxed);
    const uint64_t key = ri + wr * 1000000ull + 1;
    if (key == g_logged) return;
    g_logged = key;
    Log("[facegen] live: bUseFaceGenHeads=%llu (ini=%llu), bFaceGenTexturing=%llu (ini=%llu); ReadSetting intercepts %llu, WriteSetting restores %llu",
        static_cast<unsigned long long>(s.heads ? *s.heads : 0),
        static_cast<unsigned long long>(s.origHeads.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(s.tex ? *s.tex : 0),
        static_cast<unsigned long long>(s.origTex.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(ri), static_cast<unsigned long long>(wr));
}

bool LegacyFaceGenTestDiscover(const GameModule& game, uint32_t rva[3], int reads[2], const char** why)
{
    uint64_t* heads = nullptr;
    uint64_t* tex = nullptr;
    uint8_t* readFn = nullptr;
    *why = "";
    if (!Discover(game, &heads, &tex, &readFn, reads, why)) return false;
    rva[0] = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(heads) - game.base);
    rva[1] = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(tex) - game.base);
    rva[2] = static_cast<uint32_t>(readFn - game.base);
    return true;
}

namespace {
uint64_t FakeReadSetting(uint64_t, uint64_t setting, uint64_t, uint64_t)
{
    // Simulate Oblivion.ini setting the value to 1
    *reinterpret_cast<uint64_t*>(setting) = 1;
    return 1;
}
}  // namespace

int LegacyFaceGenTestUnit()
{
    uint64_t* const savedHeads = s.heads;
    uint64_t* const savedTex = s.tex;
    uint8_t* const savedReadSetting = s.readSetting;
    const IniSettingFn savedReadOrig = s.readOrig;
    const IniSettingFn savedWriteOrig = s.writeOrig;
    const uint64_t savedOrigHeads = s.origHeads.load();
    const uint64_t savedOrigTex = s.origTex.load();
    const bool savedInstalled = s.installed;
    const bool savedOwnWriteHook = s.ownWriteHook;
    const uint64_t savedRi = g_readIntercepts.load();
    const uint64_t savedWr = g_writeRestores.load();

    static const char* const kH = "bUseFaceGenHeads:General";
    static const char* const kT = "bFaceGenTexturing:General";
    static const char* const kO = "bOtherSetting:General";
    uint64_t fakeHeads[2] = {0, reinterpret_cast<uint64_t>(kH)};
    uint64_t fakeTex[2] = {0, reinterpret_cast<uint64_t>(kT)};
    uint64_t fakeOther[2] = {0, reinterpret_cast<uint64_t>(kO)};

    s.heads = fakeHeads;
    s.tex = fakeTex;
    s.readOrig = &FakeReadSetting;
    s.origHeads.store(0);
    s.origTex.store(0);
    s.installed = true;

    int fail = 0;
    // 1. ReadSettingHook captures INI value 1 and forces in-memory value back to 0
    ReadSettingHook(0, reinterpret_cast<uint64_t>(fakeHeads), 0, 0);
    if (fakeHeads[0] != 0 || s.origHeads.load() != 1) fail |= 1;
    ReadSettingHook(0, reinterpret_cast<uint64_t>(fakeTex), 0, 0);
    if (fakeTex[0] != 0 || s.origTex.load() != 1) fail |= 2;
    // 2. Unrelated setting passes through untouched
    ReadSettingHook(0, reinterpret_cast<uint64_t>(fakeOther), 0, 0);
    if (fakeOther[0] != 1) fail |= 4;
    // 3. WriteSetting restore gives back player's real INI value (1) + name pointer without mutating in-memory 0
    uint64_t out[2] = {};
    if (!LegacyFaceGenRestoreForWrite(reinterpret_cast<uint64_t>(fakeHeads), out) || out[0] != 1 || out[1] != fakeHeads[1] || fakeHeads[0] != 0)
        fail |= 8;
    if (!LegacyFaceGenRestoreForWrite(reinterpret_cast<uint64_t>(fakeTex), out) || out[0] != 1 || out[1] != fakeTex[1] || fakeTex[0] != 0)
        fail |= 16;
    if (LegacyFaceGenRestoreForWrite(reinterpret_cast<uint64_t>(fakeOther), out))
        fail |= 32;

    s.heads = savedHeads;
    s.tex = savedTex;
    s.readSetting = savedReadSetting;
    s.readOrig = savedReadOrig;
    s.writeOrig = savedWriteOrig;
    s.origHeads.store(savedOrigHeads);
    s.origTex.store(savedOrigTex);
    s.installed = savedInstalled;
    s.ownWriteHook = savedOwnWriteHook;
    g_readIntercepts.store(savedRi);
    g_writeRestores.store(savedWr);
    return fail;
}

}  // namespace opf
