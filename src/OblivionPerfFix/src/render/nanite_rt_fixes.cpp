// NaniteRtFixes: two exact 1-byte UE 5.3 engine bug fixes in Nanite::FRayTracingManager.
//
//  1. Staging buffer hysteresis bug in Nanite::FRayTracingManager::ProcessUpdateRequests (exe+0x20D1795, patch at +0x0F):
//     Stock UE 5.3 checks:
//       if (neededBytes <= currentBytes && (neededBytes >> 1) >= currentBytes) goto keep;
//     Because neededBytes <= currentBytes, (neededBytes >> 1) is ALWAYS < currentBytes for any currentBytes > 0, so the
//     keep branch can NEVER be taken and the Nanite ray-tracing staging buffer is freed and reallocated on every single
//     update frame. Changing 1 byte (`D1 EA` `shr edx, 1` -> `D1 E2` `shl edx, 1`) checks `(neededBytes * 2) >= currentBytes`,
//     retaining the existing buffer whenever usage stays within [current/2, current] and reallocating only on growth or
//     genuine >2x shrinkage (uint32 wrap for >=2 GiB safely falls through to reallocate).
//
//  2. Over-broad GPU-scene dirty flag in Nanite::FRayTracingManager::Update (exe+0x20D9E80 & exe+0x20DA546, patch at +0x05):
//     Both update loops write only Proxy->CachedRayTracingGeometryId (+0x330) and then call FGPUScene::AddPrimitiveToUpdate
//     with EPrimitiveDirtyState::ChangedOther (0x08), forcing a full GPU-scene re-upload of EVERY instance of every
//     updated Nanite ISM/HISM primitive. Changing 1 byte at each site (`41 B0 08` -> `41 B0 01`, EPrimitiveDirtyState::ChangedId)
//     re-uploads only the 160-byte primitive shader data (verified in build 19115871: 0x01=ChangedId, 0x02=ChangedTransform,
//     0x04=Added, 0x08=ChangedOther, 0x20=Removed).
//
// Zero visual difference, zero VRAM increase (strictly fewer transient staging allocations), 100% vendor/resolution agnostic.
#include "common.h"
#include "../core/rollback_safe.h"

#include <cstring>

namespace opf {
namespace {

// ProcessUpdateRequests staging buffer capacity check (exe+0x20D1795):
//   mov r8d, [rax+3Ch]; imul r8d, [rax+38h]; cmp ecx, r8d; ja +7; shr edx, 1; cmp edx, r8d; jae +1Ch
constexpr char kStagingPat[] = "44 8B 40 3C 44 0F AF 40 38 41 3B C8 77 07 D1 EA 41 3B D0 73 1C";
constexpr size_t kStagingOpOff = 0x0E;   // D1
constexpr size_t kStagingModOff = 0x0F;  // EA (shr edx,1) -> E2 (shl edx,1)

// Nanite::FRayTracingManager::Update loop 1 & loop 2 (exe+0x20D9E80 and exe+0x20DA546):
//   mov rax, [rdx]; mov r8b, 8; mov rcx, [rax+8]; mov eax, [rbx/r15+0A8h]; mov [rcx+330h], eax;
//   mov rax, [rdx]; mov rcx, [rax+170h]; mov edx, [rax+17Ch]; add rcx, <GPUSceneOff>; call AddPrimitiveToUpdate
constexpr char kDirty1Pat[] =
    "48 8B 02 41 B0 08 48 8B 48 08 8B 83 A8 00 00 00 89 81 30 03 00 00 "
    "48 8B 02 48 8B 88 70 01 00 00 8B 90 7C 01 00 00 48 81 C1 ?? ?? ?? ?? E8";
constexpr char kDirty2Pat[] =
    "48 8B 02 41 B0 08 48 8B 48 08 41 8B 87 A8 00 00 00 89 81 30 03 00 00 "
    "48 8B 02 48 8B 88 70 01 00 00 8B 90 7C 01 00 00 48 81 C1 ?? ?? ?? ?? E8";
constexpr size_t kDirtyImmOff = 5;    // immediate byte of `41 B0 08`
constexpr size_t kDirty1AddOff = 41;  // disp32 of `add rcx, disp32`
constexpr size_t kDirty1CallOff = 45; // E8 call AddPrimitiveToUpdate
constexpr size_t kDirty2AddOff = 42;  // 1 byte longer due to `41 8B 87` (REX prefix)
constexpr size_t kDirty2CallOff = 46;

struct Found {
    uint8_t* stagingByte = nullptr;
    uint8_t* dirty1Byte = nullptr;
    uint8_t* dirty2Byte = nullptr;
    uint8_t* addPrimToUpdate = nullptr;
};

bool g_installed = false;

bool Discover(const GameModule& game, Found* out, const char** why)
{
    const auto st = FindAll(game.text, ParsePattern(kStagingPat));
    if (st.size() != 1) { *why = "Nanite RT staging hysteresis site not found once"; return false; }
    if (st[0][kStagingOpOff] != 0xD1 || st[0][kStagingModOff] != 0xEA) {
        *why = "unexpected opcode at Nanite RT staging site";
        return false;
    }

    const auto d1 = FindAll(game.text, ParsePattern(kDirty1Pat));
    const auto d2 = FindAll(game.text, ParsePattern(kDirty2Pat));
    if (d1.size() != 1 || d2.size() != 1) {
        *why = "Nanite RT Update AddPrimitiveToUpdate sites not found once";
        return false;
    }

    uint32_t off1 = 0, off2 = 0;
    memcpy(&off1, d1[0] + kDirty1AddOff, 4);
    memcpy(&off2, d2[0] + kDirty2AddOff, 4);
    uint8_t* const target1 = RipTarget(d1[0] + kDirty1CallOff, 1, 5);
    uint8_t* const target2 = RipTarget(d2[0] + kDirty2CallOff, 1, 5);
    if (off1 != off2 || target1 != target2 || !game.text.Contains(target1)) {
        *why = "Nanite RT Update sites disagree on GPUScene offset or AddPrimitiveToUpdate target";
        return false;
    }

    out->stagingByte = st[0] + kStagingModOff;
    out->dirty1Byte = d1[0] + kDirtyImmOff;
    out->dirty2Byte = d2[0] + kDirtyImmOff;
    out->addPrimToUpdate = target1;
    return true;
}

}  // namespace

bool InstallNaniteRtFixes(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[nanitert] loaded late: skipped (start-up only)");
        return false;
    }
    const GameModule& game = Game();
    Found f{};
    const char* why = "";
    if (!Discover(game, &f, &why)) {
        Log("[nanitert] not installed: %s", why);
        return false;
    }

    const uint8_t shlEdx1 = 0xE2;
    const uint8_t changedId = 0x01;
    const rollback::PatchSite sites[3] = {
        rollback::PatchSite::MakeCode(f.stagingByte, &shlEdx1, 1),
        rollback::PatchSite::MakeCode(f.dirty1Byte, &changedId, 1),
        rollback::PatchSite::MakeCode(f.dirty2Byte, &changedId, 1),
    };
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        sites, nullptr, {}, /*liveExposed=*/!beforeGameCode, "nanitert");
    if (!ro.applied) {
        Log("[nanitert] failed to patch site %zu (allRestored=%d)", ro.failedSite, ro.allRestored ? 1 : 0);
        return false;
    }

    g_installed = true;
    Log("[nanitert] installed: staging hysteresis shr->shl at exe+0x%X; primitive dirty ChangedOther(8)->ChangedId(1) "
        "at exe+0x%X and exe+0x%X (AddPrimitiveToUpdate exe+0x%X)",
        static_cast<unsigned>(f.stagingByte - game.base), static_cast<unsigned>(f.dirty1Byte - game.base),
        static_cast<unsigned>(f.dirty2Byte - game.base), static_cast<unsigned>(f.addPrimToUpdate - game.base));
    return true;
}

bool NaniteRtFixesTestDiscover(const GameModule& game, uint32_t rva[4], const char** why)
{
    Found f{};
    *why = "";
    if (!Discover(game, &f, why)) return false;
    rva[0] = static_cast<uint32_t>(f.stagingByte - game.base);
    rva[1] = static_cast<uint32_t>(f.dirty1Byte - game.base);
    rva[2] = static_cast<uint32_t>(f.dirty2Byte - game.base);
    rva[3] = static_cast<uint32_t>(f.addPrimToUpdate - game.base);
    return true;
}

}  // namespace opf
