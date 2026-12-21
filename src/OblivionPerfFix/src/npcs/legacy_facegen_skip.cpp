// LegacyFaceGenSkip: disables the 2006 Gamebryo legacy CPU FaceGen head-mesh and 9-layer DDS face-texture
// generation on OblivionThread / background loaders (`bUseFaceGenHeads:General` and `bFaceGenTexturing:General`).
//
// Detours INISettingCollection::ReadSetting to capture and zero both settings in memory while restoring the player's
// real Oblivion.ini values during WriteSetting (cooperating with CellBufferPacedEvict or via a fallback detour).
#include "common.h"
#include "detour.h"
#include "npc_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

using IniSettingFn = uint64_t (*)(uint64_t coll, uint64_t setting, uint64_t r8, uint64_t r9);

constexpr char kReadSetting[] =
    "40 55 56 57 41 57 48 8D AC 24 18 FE FF FF 48 81 EC E8 02 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 "
    "48 89 85 C0 01 00 00 45 32 FF 48 8B FA 48 83 7A 08 00 48 8B F1 0F 84";
constexpr size_t kReadSettingPrologue = 6;

constexpr char kWriteSetting[] =
    "48 89 5C 24 10 57 48 83 EC 40 48 8B FA 48 8B D9 48 85 D2 0F 84 ?? ?? ?? ?? 48 83 7A 08 00 0F 84";
constexpr size_t kWriteSettingPrologue = 6;

struct State {
    uint64_t* heads = nullptr;
    uint64_t* tex = nullptr;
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

uint64_t* FindSettingStruct(const GameModule& game, const char* name, const char** why)
{
    const uint8_t* const str = npc::FindUniqueAsciiString(game.rdata, name);
    if (!str) { *why = "FaceGen INI setting name not found uniquely in .rdata"; return nullptr; }
    const uint64_t strAddr = reinterpret_cast<uint64_t>(str);
    uint64_t* hit = nullptr;
    const uint8_t* p = game.data.begin + ((8 - (reinterpret_cast<uintptr_t>(game.data.begin) & 7)) & 7);
    for (; p + 16 <= game.data.end; p += 8) {
        if (util::ReadUnaligned<uint64_t>(p + 8) != strAddr) continue;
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
        if (p[0] == 0x80 && p[1] == 0x3D) {
            if (util::ReadRel32(p + 2, 5) == setting) ++reads;
        } else if (p[0] == 0x0F && p[1] == 0xB6 && (p[2] & 0xC7) == 0x05) {
            if (util::ReadRel32(p + 3, 4) == setting) ++reads;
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
    uint8_t* const rh = pat::FindUnique(game.text, kReadSetting);
    if (!rh) { *why = "INISettingCollection::ReadSetting not found once"; return false; }
    *outHeads = heads;
    *outTex = tex;
    *outRead = rh;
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
    uint8_t* writeFn = nullptr;
    const bool shareCellBufWrite = CellBufferPacedEvictInstalled();
    if (!shareCellBufWrite) {
        writeFn = pat::FindUnique(game.text, kWriteSetting);
        if (!writeFn || writeFn[0] == 0xE9) {
            Log("[facegen] not installed: WriteSetting guard unavailable without CellBufferPacedEvict");
            return false;
        }
    }

    uint8_t* const mem = AllocNearGame(4096);
    if (!mem) {
        Log("[facegen] not installed: no free executable memory near game code");
        return false;
    }
    x64::Emitter em(mem, 4096);
    uint8_t* readTramp = nullptr;
    uint8_t* writeTramp = nullptr;
    uint8_t* const readRelay = npc::EmitDetourSlot(em, reinterpret_cast<void*>(&ReadSettingHook), readFn, kReadSettingPrologue, &readTramp);
    uint8_t* const writeRelay = writeFn
        ? npc::EmitDetourSlot(em, reinterpret_cast<void*>(&FallbackWriteSettingHook), writeFn, kWriteSettingPrologue, &writeTramp)
        : nullptr;

    rollback::PatchSite sites[2]{};
    size_t nSites = 0;
    bool patchesOk = readRelay != nullptr;
    if (writeFn) patchesOk = patchesOk && writeRelay && npc::MakeRel5Patch(writeFn, 0xE9, writeRelay, &sites[nSites++], kWriteSettingPrologue);
    patchesOk = patchesOk && npc::MakeRel5Patch(readFn, 0xE9, readRelay, &sites[nSites++], kReadSettingPrologue);
    if (!patchesOk) {
        FreeOwnCode(mem);
        Log("[facegen] not installed: trampoline out of rel32 reach");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(mem, 4096, "facegen")) return false;

    s.heads = heads;
    s.tex = tex;
    s.readSetting = readFn;
    s.readOrig = reinterpret_cast<IniSettingFn>(readTramp);
    if (writeFn) s.writeOrig = reinterpret_cast<IniSettingFn>(writeTramp);
    s.origHeads.store(*heads, std::memory_order_relaxed);
    s.origTex.store(*tex, std::memory_order_relaxed);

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
        static_cast<unsigned>(npc::RvaOf(game, heads)), reads[0],
        static_cast<unsigned>(npc::RvaOf(game, tex)), reads[1],
        static_cast<unsigned>(npc::RvaOf(game, readFn)),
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

#ifdef OPF_SELFTEST
namespace {
uint64_t FakeReadSetting(uint64_t, uint64_t setting, uint64_t, uint64_t)
{
    *reinterpret_cast<uint64_t*>(setting) = 1;
    return 1;
}
}  // namespace

bool LegacyFaceGenTestDiscover(const GameModule& game, uint32_t rva[3], int reads[2], const char** why)
{
    uint64_t* heads = nullptr;
    uint64_t* tex = nullptr;
    uint8_t* readFn = nullptr;
    *why = "";
    if (!Discover(game, &heads, &tex, &readFn, reads, why)) return false;
    rva[0] = static_cast<uint32_t>(npc::RvaOf(game, heads));
    rva[1] = static_cast<uint32_t>(npc::RvaOf(game, tex));
    rva[2] = static_cast<uint32_t>(npc::RvaOf(game, readFn));
    return true;
}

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
    ReadSettingHook(0, reinterpret_cast<uint64_t>(fakeHeads), 0, 0);
    if (fakeHeads[0] != 0 || s.origHeads.load() != 1) fail |= 1;
    ReadSettingHook(0, reinterpret_cast<uint64_t>(fakeTex), 0, 0);
    if (fakeTex[0] != 0 || s.origTex.load() != 1) fail |= 2;
    ReadSettingHook(0, reinterpret_cast<uint64_t>(fakeOther), 0, 0);
    if (fakeOther[0] != 1) fail |= 4;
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
#endif

}  // namespace opf
