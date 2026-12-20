// RigImportTemplate ([Fixes] RigImportTemplate, default 1; worker rigimport 2026-10-30, reviews tmplrev / rev130e, guard design
// rig130h; public since 1.3.0, worker rig130i 2026-11-08; non-empty pre-state extension). Installed at start-up
// when on (version.dll route), then live 0/1 (lab: 2 verify).
//
// What it does. When a character, creature or horse appears, Altar's Control Rig anim node (FAnimNode_ControlRig::
// CacheBones_AnyThread with Altar's prefix: GetController(hierarchy, create) + URigHierarchyController::ImportBones(the mesh's
// reference skeleton, replace existing, remove obsolete)) builds or refreshes the rig's bone hierarchy from the skeleton
// (0.75-1.5 ms per fresh import, 0.2-0.4 ms per re-import). Two provably equivalent template-copy paths replace Altar's call
// (recognised by its return address and by the controller being the rig hierarchy's, with bSelectBones=0 and bSetupUndo=0):
//   1. Empty-start path (bRequiresInitExecution=1, 0 elements, topology & metadata version 0, no selection, no previous names):
//      replaced by URigHierarchy::CopyHierarchy from a rooted template captured after an earlier real import for the same rig
//      class, reference skeleton content, namespace, and import flags, while listeners match.
//   2. Non-empty pre-state path (1..512 pre-existing elements of types Bone/Null/Control, both bRequiresInitExecution=1
//      when CDO already has controls/nulls/bones AND bRequiresInitExecution=0 on subsequent CacheBones/LOD re-imports):
//      ImportBones (0x4B4B190) immediately starts with URigHierarchy::ResetPoseToInitial(ERigElementType::All=0x3F) (0x4ACE3C0),
//      wiping all Current poses/offsets/shapes/euler-angles/constraint-weights from their Initial values, and Altar's caller
//      (0x4AA9734) immediately frees the returned AddedBones TArray without reading it. So whenever the hierarchy has zero bound
//      listeners/delegates, no active notification bracket/queue, no selection/previous-name/selection-hierarchy/metadata-map,
//      and every pre-existing element is a supported metadata-free, unselected Bone/Null/Control whose COMPLETE canonical pre-state
//      (TopologyVersion, MetadataVersion, element keys/CachedNameString/indices/subindices/CreatedAt, Initial Local/Global
//      transforms + dirty flags, ElementsToDirty, Bone parent+type, MultiParent InitialWeights+Cache, Control Settings POD+6
//      TArrays + Initial Offset/Shape/Euler) matches a stored template's exact pre-state snapshot BYTE-FOR-BYTE (not just hash),
//      CopyHierarchy overwrites the destination into the mathematically identical post-import state.
//
// The guard (whose bug: ours to prevent). CopyHierarchy allocates each element type's elements in ONE block owned by the first
// element (OwnedInstances = count; UE 5.3 RigHierarchy.h NewElement) whenever it takes its reset branch (bReset=true); the game's
// import allocates one element at a time. URigHierarchy::DestroyElement of a block owner frees the whole block, so removing the
// owner from the middle of a copied hierarchy (URigHierarchyController::RemoveElement) would free live elements. The guard
// redirects RemoveElement's DestroyElement call: on a marked hierarchy, only block owners our copy actually created have
// OwnedInstances cleared to 0 first (bounded leak; after 8 kept blocks template copies switch off for the session while the guard
// stays). When CopyHierarchy takes its in-place reuse branch (bReset=false: dst already has >= src elements per type with matching
// Type and SubIndex), zero new blocks are allocated, so existing marks are pruned rather than attributing pre-existing stock blocks
// (and if dst has more elements than src with any recorded owner in the truncated tail, the copy fails closed to stock).
//
// Every address comes from a byte pattern found exactly once, every member offset this code reads is read from the game's own
// code and compared, and the call targets are cross-checked. Any mismatch installs nothing (the guard first: no copy without it),
// with one log line. Log tag [rigtmpl]; addresses below are build 19115871's (exe+0x...).
#include "common.h"
#include "rollback_safe.h"

#include <intrin.h>

#include <atomic>
#include <climits>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace opf {
namespace {

// ---- patterns ----
// Altar's CacheBones exe+0x4AA96B0: +0x15 rig member disp32, +0x24 hierarchy member disp32, +0x28 GetController call, +0x7F the
// ImportBones call (return +0x84).
constexpr char kAltarCbPat[] =
    "48 89 5C 24 10 48 89 6C 24 18 56 57 41 56 48 83 EC 50 48 8B 81 ?? ?? ?? ?? 4C 8B F2 48 8B D9 B2 01 48 8B 88 ?? ?? ?? ?? E8 ?? ?? "
    "?? ?? 33 F6 48 8B F8 48 85 C0 74 ?? 4D 8B 06 49 8B 88 ?? ?? ?? ?? 48 85 C9 74 ?? 48 8B 89 ?? ?? ?? ?? 48 8B 11 FF 92 ?? ?? ?? ?? "
    "40 88 74 24 38 4C 8D 4C 24 70 40 88 74 24 30 48 8D 54 24 40 C6 44 24 28 01 4C 8B C0 48 8B CF C6 44 24 20 01 48 89 74 24 70 E8";
// UControlRig::Execute's construction branch: +0x27 CopyHierarchy (exe+0x4AB1950), +0x33 Reset_Impl(true) (exe+0x4ACEC00)
constexpr char kCopySitePat[] =
    "48 8D 8E ?? ?? ?? ?? E8 ?? ?? ?? ?? 84 C0 74 1E 48 8D 8E ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 85 C0 74 0D 48 8B D0 48 8B CE E8 ?? ?? ?? "
    "?? EB 0A B2 01 48 8B CE E8";
// URigHierarchy::GetController's NewObject: +0x0D FStaticConstructObjectParameters(const UClass*), +0x38
// StaticConstructObject_Internal; the flags store (params + 0x18, RF_Transient) is part of the pattern
constexpr char kNewObjPat[] =
    "E8 ?? ?? ?? ?? 48 8B D0 48 8D 4C 24 30 E8 ?? ?? ?? ?? 48 8D 4C 24 30 48 89 74 24 38 48 89 5C 24 40 C7 44 24 48 40 00 00 00 48 89 "
    "7C 24 58 40 88 7C 24 50 48 89 7C 24 60 E8";
constexpr char kImportPrologue[] = "40 55 53 56 41 54";  // ImportBones exe+0x4B4B190: push rbp/rbx/rsi/r12 (6)
// RemoveElement(FRigBaseElement*) exe+0x4B5BF10, its tail at exe+0x4B5C87B: +0x03 controller bSuspendAllNotifications disp8,
// +0x17 Notify(HierarchyReset), +0x2C THE GUARDED CALL: Hierarchy->DestroyElement(InElement) (rcx = hierarchy, rdx = &element)
constexpr char kRemoveTailPat[] =
    "41 80 7F ?? 00 75 15 49 8B CC E8 ?? ?? ?? ?? 45 33 C0 B2 06 48 8B C8 E8 ?? ?? ?? ?? 49 8B CC E8 ?? ?? ?? ?? 48 8D 54 24 20 48 8B "
    "C8 E8 ?? ?? ?? ?? 49 8B CC E8";
// RemoveElement's entry (null element -> false; the last byte: the controller's weak Hierarchy disp8)
constexpr char kRemoveHeadPat[] =
    "40 55 41 57 48 8D 6C 24 E8 48 81 EC 18 01 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 45 E8 48 89 4C 24 70 4C 8B F9 48 89 54 24 20 "
    "48 85 D2 75 07 32 C0 E9 ?? ?? ?? ?? 48 89 9C 24 40 01 00 00 48 89 B4 24 10 01 00 00 48 89 BC 24 08 01 00 00 4C 89 A4 24 00 01 00 "
    "00 4C 8D 61 ??";
// ImportBones' remove-obsolete loop (ImportBones+0xE81): +0x06 Elements num disp8, +0x0F Elements disp8, +0x1C RemoveElement call
constexpr char kImportRemovePat[] = "85 C0 78 1F 3B 43 ?? 7D 1A 48 63 C8 48 8B 43 ?? 48 8B 14 C8 48 85 D2 74 0A 49 8B CD E8";
// DestroyElement exe+0x4AB3EF0: +0x14 OwnedInstances disp32, +0x24 element type disp8
constexpr char kDestroyHeadPat[] =
    "48 89 5C 24 20 41 57 48 83 EC 20 48 8B 1A 4C 8B FA 48 63 83 ?? ?? ?? ?? 85 C0 0F 84 ?? ?? ?? ?? 44 0F B6 43 ?? 41 8D 48 FF 83 F9 "
    "1F 0F 87";
// Reset_Impl+0x1B: +0x07 TopologyVersion (u32 store: TopologyVersion u16 + MetadataVersion u16) disp8, +0x15 Elements num disp8,
// +0x21 Elements disp8, +0x2F the reverse loop's DestroyElement call
constexpr char kResetHeadPat[] =
    "C6 41 ?? 01 44 89 79 ?? 48 8B F1 84 D2 0F 84 ?? ?? ?? ?? 8B 5E ?? 83 EB 01 78 24 48 63 FB 4C 8D 76 ?? 48 C1 E7 03 49 8B 16 48 8B CE "
    "48 03 D7 E8";
// Reset_Impl+0x1D2: +0x03 OrderedSelection disp32 (num at +8), +0x2A Notify(HierarchyReset)
constexpr char kResetSelPat[] =
    "48 8D 8E ?? ?? ?? ?? 8B 41 0C 44 89 79 08 85 C0 79 07 33 D2 E8 ?? ?? ?? ?? 44 38 3D ?? ?? ?? ?? 75 0D 45 33 C0 B2 06 48 8B CE E8";
// GetController+0x1D: +0x13 the hierarchy's controller member disp32
constexpr char kGetCtrlPat[] = "80 B9 ?? ?? ?? ?? 00 48 8B F1 0F 84 ?? ?? ?? ?? 48 8B 81 ?? ?? ?? ?? 48 85 C0 0F 85";
// CopyHierarchy+0x84E: PreviousNameMap +0x1E0 (its element array's num at +0x1E8); literal (the wildcard form is not unique)
constexpr char kCopyPrevPat[] = "49 8D 97 E0 01 00 00 49 8D 8E E0 01 00 00 E8";
// UControlRig::Execute+0x41: +0x10 bRequiresInitExecution disp32
constexpr char kExecInitPat[] = "FF 90 ?? ?? ?? ?? 84 C0 0F 84 ?? ?? ?? ?? 80 BF ?? ?? ?? ?? 00 C6 44 24 30 00 74";
// URigHierarchy::Notify+0x108: +0x03 ModifiedEvent's invocation list disp8 (num at +8), +0x11 ModifiedEventDynamic num disp8
constexpr char kNotifyEvtPat[] = "48 8D 4F ?? 4C 8B CE 4C 8B C7 E8 ?? ?? ?? ?? 83 7F ?? 00 7E";
// IncrementTopologyVersion exe+0x4AC42F0: inc word [rcx+TopologyVersion]
constexpr char kIncTopoPat[] = "66 FF 41 ?? 48 81 C1 ?? ?? ?? ?? E9";
// ImportBones+0x15B / +0x180 / +0x758: FReferenceSkeleton FinalRefBoneInfo num, data (FMeshBoneInfo stride 12), FinalRefBonePose
// data (FTransform stride 0x60)
constexpr char kImportSkelPat[] = "45 39 7E ?? 0F 8E ?? ?? ?? ?? 4D 8B EF 4C 89 7D 20 4C 89 7D D8 49 8B F7 49 8B FF";
constexpr char kImportInfoPat[] = "49 8B 5E ?? 4A 8D 04 6D 00 00 00 00 48 8B 4D 88 49 03 C5";
constexpr char kImportPosePat[] = "49 03 CD 49 8B 46 ?? 48 C1 E1 05 0F 28 04 01";
// Non-empty pre-state patterns: ImportBones ResetPoseToInitial(0x3F) call, Reset_Impl MetadataMap & HierarchyForSelection, Notify queue/bracket,
// CopyHierarchy ElementsByType & element fields & Key/CachedNameString, ResetPoseToInitial element offsets, FRig*Element::CopyFrom.
constexpr char kImportResetPosePat[] = "E8 ?? ?? ?? ?? B2 3F 48 8B C8 E8 ?? ?? ?? ?? 44 38 BD ?? ?? ?? ?? 0F 84";
constexpr char kResetMetaPat[] = "79 07 33 D2 E8 ?? ?? ?? ?? 48 8D 9E ?? ?? ?? ?? 8B 43 08 3B 43 34 74 2C";
constexpr char kResetSelHierPat[] = "48 8B B6 ?? ?? ?? ?? 48 85 F6 74 10 44 89 7E ?? 48 8B CE C6 46 ?? 01 E9";
constexpr char kNotifyBracketPat[] = "48 83 BF ?? ?? ?? ?? 00 0F 84 8B 00 00 00 33 ED 44 88 74 24 60";
constexpr char kNotifyQueuePat[] = "48 8B 87 ?? ?? ?? ?? 41 0F B6 D6 48 8B 08 48 85 C9 75 56 48 8D 4F ?? 4C 8B CE";
constexpr char kCopyByTypePat[] = "49 8B 8F ?? ?? ?? ?? 45 8B C4 49 8B 96 ?? ?? ?? ?? 48 83 C1 08 48 83 C2 08";
constexpr char kCopyNamePat[] = "F2 0F 10 46 ?? 48 8B 3C 07 F2 0F 11 47 ?? 4C 8D 67 ?? 8B 46 ?? 89 47 ?? 48 8D 46 ??";
constexpr char kCopyElemFieldsPat[] =
    "8B 46 ?? 48 8D 8F ?? ?? ?? ?? 89 47 ?? 8B 46 ?? 89 47 ?? 8B 86 ?? ?? ?? ?? 89 87 ?? ?? ?? ?? 8B 41 24 89 51 20 85 C0 79 09 33 D2 "
    "E8 ?? ?? ?? ?? 33 D2 C6 87 ?? ?? ?? ?? 00";
constexpr char kResetPoseMultiPat[] =
    "2C 02 A8 FD 75 5C 48 8B 81 ?? ?? ?? ?? 48 8D 91 ?? ?? ?? ?? 48 85 C0 48 0F 45 D0 48 63 81 ?? ?? ?? ??";
constexpr char kResetPoseCtrlPat[] =
    "80 7A 08 04 0F 85 31 01 00 00 48 8D 82 ?? ?? ?? ?? 0F 10 00 48 8D 8A ?? ?? ?? ?? 0F 10 48 10";
constexpr char kResetPoseShapePat[] =
    "48 8D 82 ?? ?? ?? ?? 0F 11 49 30 0F 10 48 10 0F 11 41 40 48 8D 8A ?? ?? ?? ?? 0F 10 00";
constexpr char kResetPoseEulerPat[] =
    "F2 0F 10 8A ?? ?? ?? ?? 0F 11 41 40 0F 10 82 ?? ?? ?? ?? 0F 11 82 ?? ?? ?? ?? F2 0F 11 8A ?? ?? ?? ??";
constexpr char kResetPoseTransPat[] =
    "49 0F A3 C6 0F 83 89 00 00 00 48 8D 82 ?? ?? ?? ?? 0F 10 00 48 8D 8A ?? ?? ?? ?? 0F 10 48 10";
constexpr char kBaseCopyMetaPat[] = "48 8B 71 ?? 45 33 ED 48 63 41 ?? 41 8B D5 4D 8B E0 4C 89 6D E8 4C 8B C9 44 89 6D F0";
constexpr char kTransCopyDirtyPat[] =
    "44 39 BE ?? ?? ?? ?? 0F 8E C1 00 00 00 48 89 6C 24 60 33 ED 48 89 7C 24 68 4C 89 6C 24 70 0F 1F 44 00 00 48 8B 86 ?? ?? ?? ?? "
    "4C 8D 86 ?? ?? ?? ??";
constexpr char kSingleParentPat[] = "48 B9 02 00 01 00 01 00 00 00 48 0F A3 C1 72 02 33 DB 48 8B 83 ?? ?? ?? ?? 48 85 C0 74 4E";
constexpr char kBoneCopyPat[] = "E8 ?? ?? ?? ?? 48 85 DB 74 1E 80 7B 08 01 75 18 0F B6 83 ?? ?? ?? ?? 88 87 ?? ?? ?? ??";
constexpr char kCtrlCopyPat[] =
    "49 8B D8 48 8B F9 E8 ?? ?? ?? ?? 48 85 DB 74 06 80 7B 08 04 74 02 33 DB 48 8D 93 ?? ?? ?? ?? 48 8D 8F ?? ?? ?? ??";

// ---- member offsets (each compared with the game's code at start-up) ----
constexpr size_t kNodeRig = 0x238;            // FAnimNode_ControlRig::ControlRig
constexpr size_t kRigHier = 0x398;            // UControlRig::DynamicHierarchy
constexpr size_t kRigNeedsInit = 0x2F8;       // URigVMHost::bRequiresInitExecution
constexpr size_t kObjIndex = 0x0C;            // UObjectBase::InternalIndex
constexpr size_t kObjClass = 0x10;            // UObjectBase::ClassPrivate
constexpr size_t kArrayChunks = 0x10;         // FUObjectArray::ObjObjects.Objects
constexpr size_t kArrayNum = 0x24;            // FUObjectArray::ObjObjects.NumElements
constexpr size_t kItemSize = 24;              // sizeof(FUObjectItem)
constexpr size_t kItemFlags = 8;              // FUObjectItem::Flags
constexpr int32_t kItemRootSet = 1 << 30;     // EInternalObjectFlags::RootSet
constexpr size_t kHierListeners = 0x28;       // ModifiedEvent invocation list (num +0x30, entries 0x10 with the instance first)
constexpr size_t kHierDynNum = 0x48;          // ModifiedEventDynamic num
constexpr size_t kHierTopo = 0x68;            // TopologyVersion u16, MetadataVersion u16 at +0x6A
constexpr size_t kHierElems = 0x70;           // TArray<FRigBaseElement*> Elements (num +0x78)
constexpr size_t kHierNum = 0x78;
constexpr size_t kHierByType = 0xA8;          // TArray<TArray<FRigBaseElement*>> ElementsByType (num +0xB0)
constexpr size_t kHierByTypeNum = 0xB0;
constexpr size_t kHierSelNum = 0x178;         // OrderedSelection num
constexpr size_t kHierCtrl = 0x180;           // the hierarchy's controller
constexpr size_t kHierPrevNames = 0x1E8;      // PreviousNameMap's element array num
constexpr size_t kHierForSelection = 0x2B0;   // HierarchyForSelection (Reset_Impl resets this recursively if non-null)
constexpr size_t kHierMetaMap = 0x2B8;        // cached metadata TMap (Num at +0x2C0, FreeListNum at +0x2EC)
constexpr size_t kHierMetaMapNum = 0x2C0;
constexpr size_t kHierMetaMapFree = 0x2EC;
constexpr size_t kHierNotifyBracket = 0x338;  // NotificationBracketCount (non-zero queues notifications)
constexpr size_t kHierNotifyTail = 0x348;     // NotificationQueue.Tail (TNode* whose [0] is nullptr when empty)
constexpr size_t kCtrlWeakHier = 0x2C;        // URigHierarchyController::Hierarchy (weak)
constexpr size_t kCtrlListenNum = 0x40;       // its ModifiedEvent num: the member between Hierarchy (+0x2C) and +0x50 (0x38..0x50)
constexpr size_t kCtrlSuspend = 0x50;         // bSuspendAllNotifications
constexpr size_t kElemType = 0x08;            // FRigElementKey::Type (u8)
constexpr size_t kElemName = 0x0C;            // FRigElementKey::Name (FName, 8B)
constexpr size_t kElemCachedName = 0x18;      // FRigBaseElement::CachedNameString (FString = TArray<WIDECHAR>, num +0x20)
constexpr size_t kElemIndex = 0x28;           // FRigBaseElement::Index (i32)
constexpr size_t kElemSubIndex = 0x2C;        // FRigBaseElement::SubIndex (i32)
constexpr size_t kElemMetaData = 0x30;        // MetadataStorage TArray (num +0x38)
constexpr size_t kElemMetaNum = 0x38;
constexpr size_t kElemCreatedAt = 0xB8;       // CreatedAtInstructionIndex (i32)
constexpr size_t kElemOwned = 0xBC;           // OwnedInstances (i32)
constexpr size_t kElemSelected = 0xC4;        // bSelected (u8)
constexpr size_t kElemPoseCur = 0xD0;         // FRigTransformElement::Pose.Current (0xD0 bytes)
constexpr size_t kElemPoseInit = 0x1A0;       // FRigTransformElement::Pose.Initial (0xD0 bytes)
constexpr size_t kElemDirtyInline = 0x270;    // FRigTransformElement::ElementsToDirty TInlineAllocator<3> (16B entries)
constexpr size_t kElemDirtySec = 0x2A0;
constexpr size_t kElemDirtyNum = 0x2A8;
constexpr size_t kSingleParent = 0x2B0;       // FRigSingleParentElement::ParentElement*
constexpr size_t kBoneType = 0x2B8;           // FRigBoneElement::BoneType (u8)
constexpr size_t kMultiParentsInline = 0x2B0; // FRigMultiParentElement::ParentConstraints TInlineAllocator<1> (0x90B stride)
constexpr size_t kMultiParentsSec = 0x340;
constexpr size_t kMultiParentsNum = 0x350;
constexpr size_t kCtrlSettings = 0x3B0;       // FRigControlElement::Settings (0x1C0 bytes)
constexpr size_t kCtrlOffCur = 0x570;         // Offset.Current (0xD0 bytes)
constexpr size_t kCtrlOffInit = 0x640;        // Offset.Initial (0xD0 bytes)
constexpr size_t kCtrlShapeCur = 0x710;       // Shape.Current (0xD0 bytes)
constexpr size_t kCtrlShapeInit = 0x7E0;      // Shape.Initial (0xD0 bytes)
constexpr size_t kCtrlEulerOrder = 0x8B0;     // PreferredEulerAngles.RotationOrder (u8)
constexpr size_t kCtrlEulerCur = 0x8B8;       // PreferredEulerAngles.Current (FVector, 24B)
constexpr size_t kCtrlEulerInit = 0x8D0;      // PreferredEulerAngles.Initial (FVector, 24B)
constexpr uint8_t kElemTypeBone = 1;          // ERigElementType::Bone
constexpr uint8_t kElemTypeNull = 2;          // ERigElementType::Null
constexpr uint8_t kElemTypeControl = 4;       // ERigElementType::Control
constexpr size_t kSkelInfo = 0x20, kSkelInfoNum = 0x28, kSkelPose = 0x30, kSkelPoseNum = 0x38;

constexpr int kKeepCap = 8;                              // kept blocks before template copies switch off for the session
constexpr size_t kMaxTemplates = 128;                    // total empty + non-empty pre-state templates
constexpr size_t kMaxPrePerKey = 8;                      // max distinct pre-states per (cls, skel, ns, flags)
constexpr int kMaxPreElems = 512;                        // live Oblivion max observed = 438
constexpr int kMaxElemSubArray = 128;                    // bounded per-element sub-array cap
constexpr int kMaxCachedNameChars = 256;                 // bounded FString CachedNameString cap (WCHARs)
constexpr size_t kMaxPreSnapBytes = 1024 * 1024;         // 1 MiB max canonical pre-state buffer per hierarchy
constexpr size_t kMaxPreTotalBytes = 32 * 1024 * 1024;   // 32 MiB cap across all stored pre-state snapshots

using CacheBonesFn = void (*)(uint8_t* node, uint8_t** ctx);
using ImportFn = uint64_t* (*)(uint8_t* ctrl, uint64_t* ret, const uint8_t* skel, const uint64_t* ns, int replace, int removeObsolete,
                               int select, int undo);
using CopyHierFn = void (*)(uint8_t* dst, uint8_t* src);
using ResetImplFn = void (*)(uint8_t* hier, int resetElements);
using ParamsCtorFn = void* (*)(void* params, const void* cls);
using ConstructFn = uint8_t* (*)(const void* params);
using DestroyFn = void (*)(uint8_t* hier, uint8_t** pElem);
using GetCtrlFn = uint8_t* (*)(uint8_t* hier, bool create);
using RemoveFn = bool (*)(uint8_t* ctrl, uint8_t* elem);
using TestNewHierFn = uint8_t* (*)(const void* hierClass);

CacheBonesFn g_origCb = nullptr;
ImportFn g_origImport = nullptr;
CopyHierFn g_copyHier = nullptr;
ResetImplFn g_resetImpl = nullptr;
ParamsCtorFn g_paramsCtor = nullptr;
ConstructFn g_construct = nullptr;
DestroyFn g_destroy = nullptr;
GetCtrlFn g_getCtrl = nullptr;
RemoveFn g_remove = nullptr;
TestNewHierFn g_testNewHier = nullptr;
uint8_t* g_objArray = nullptr;
uint8_t* g_verifyScratch = nullptr;
const uint8_t* g_importRet = nullptr;  // the return address of Altar's ImportBones call
std::atomic<int> g_tmplMode{0};
std::atomic<bool> g_capHit{false};
bool g_installed = false;
bool g_guardOn = false;
bool g_testing = false;  // self-test: Set acts without the hooks
DWORD g_gameThread = 0;
uint64_t g_freq = 1;
thread_local int t_cbDepth = 0;
thread_local uint8_t* t_cbRig = nullptr;
thread_local std::vector<uint8_t> t_preBuf;
thread_local std::vector<uint8_t> t_verifyBufA;
thread_local std::vector<uint8_t> t_verifyBufB;

struct Listeners {  // who would hear the hierarchy's notifications
    int native = -1, dynamic = -1, ctrl = -1;
    uint64_t vt[4] = {};  // the native delegates' instance vtables
    bool operator==(const Listeners& o) const
    {
        return native == o.native && dynamic == o.dynamic && ctrl == o.ctrl && !memcmp(vt, o.vt, sizeof vt);
    }
    bool Empty() const { return native == 0 && dynamic == 0 && ctrl == 0; }
};
struct Template {
    const void* cls = nullptr;
    uint64_t skelHash = 0;
    uint64_t nsVal = 0;
    uint8_t flags = 0;  // bit0=replace, bit1=removeObsolete
    bool hasPreState = false;
    uint64_t preHash = 0;
    std::vector<uint8_t> preBytes;  // exact canonical pre-state snapshot (non-empty iff hasPreState)
    uint8_t* hier = nullptr;        // rooted URigHierarchy holding post-import state
    int bones = 0;
    int preElems = 0;
    int preBones = 0;
    Listeners lis;
};
SRWLOCK g_tmplLock = SRWLOCK_INIT;
std::vector<Template> g_templates;
size_t g_maxTemplates = kMaxTemplates;
size_t g_preBytesTotal = 0;
// Hierarchies made by a template copy (batch-allocated), each with the block owners its copy made. A mark is dropped when
// Altar's first import finds that address empty again (a new hierarchy there); a stale mark acts only on an element that is
// one of the recorded owners (the copy's own blocks), so another hierarchy's blocks at a reused address stay stock.
SRWLOCK g_markLock = SRWLOCK_INIT;
std::unordered_map<const uint8_t*, std::vector<const uint8_t*>> g_marks;
std::atomic<size_t> g_markCount{0};
size_t g_maxMarks = 65536;

std::atomic<long long> g_copies{0}, g_copyTicks{0}, g_imports{0}, g_importTicks{0};
std::atomic<long long> g_preStateCopies{0}, g_preStateCopyTicks{0}, g_preStateCopiesNoInit{0}, g_preStateCopiesNoInitBones{0};
std::atomic<long long> g_removesOnCopied{0}, g_blocksKept{0}, g_elemsKept{0}, g_stockOwnerRemoves{0};
std::atomic<long long> g_listenerMismatch{0}, g_notClean{0}, g_notAltar{0}, g_marksFull{0};
// Telemetry on remaining skips & verify mode
std::atomic<long long> g_skipNoInit{0}, g_skipNoInitEmpty{0}, g_skipNoInitWithBones{0}, g_skipNotEmpty{0};
std::atomic<long long> g_skipPreMismatch{0}, g_skipUnsupportedPre{0}, g_verifyOk{0}, g_verifyDiff{0};
std::atomic<uint32_t> g_unsupportedTypeMask{0};
std::atomic<int> g_preElemMin{INT_MAX}, g_preElemMax{-1};
std::atomic<int> g_preBoneMin{INT_MAX}, g_preBoneMax{-1};

void AtomicMinInt(std::atomic<int>& a, int v)
{
    int cur = a.load(std::memory_order_relaxed);
    while (v < cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}
void AtomicMaxInt(std::atomic<int>& a, int v)
{
    int cur = a.load(std::memory_order_relaxed);
    while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}
// Read-only bounded count of pre-import elements & bones in a live Altar URigHierarchy.
int RecordPreCounts(const uint8_t* hier, int* outBones = nullptr)
{
    if (!hier) return -1;
    const int n = *reinterpret_cast<const int*>(hier + kHierNum);
    if (n < 0 || n > 65536) return -1;
    int bones = 0;
    if (n > 0) {
        const uint8_t* const* const elems = *reinterpret_cast<const uint8_t* const* const*>(hier + kHierElems);
        if (elems) {
            for (int i = 0; i < n; ++i)
                if (elems[i] && elems[i][kElemType] == kElemTypeBone) ++bones;
        }
    }
    AtomicMinInt(g_preElemMin, n);
    AtomicMaxInt(g_preElemMax, n);
    AtomicMinInt(g_preBoneMin, bones);
    AtomicMaxInt(g_preBoneMax, bones);
    if (outBones) *outBones = bones;
    return n;
}

uint64_t Now()
{
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return static_cast<uint64_t>(c.QuadPart);
}

bool IsMarked(const uint8_t* hier)
{
    if (!hier || g_markCount.load(std::memory_order_acquire) == 0) return false;
    AcquireSRWLockShared(&g_markLock);
    const bool m = g_marks.count(hier) != 0;
    ReleaseSRWLockShared(&g_markLock);
    return m;
}
// Whether elem is one of the block owners recorded for the marked hierarchy (the guard's test).
bool IsCopiedOwner(const uint8_t* hier, const uint8_t* elem)
{
    AcquireSRWLockShared(&g_markLock);
    const auto it = g_marks.find(hier);
    bool m = false;
    if (it != g_marks.end())
        for (const uint8_t* o : it->second) m = m || o == elem;
    ReleaseSRWLockShared(&g_markLock);
    return m;
}
bool Mark(const uint8_t* hier)  // false: the table is full
{
    AcquireSRWLockExclusive(&g_markLock);
    bool ok = g_marks.count(hier) != 0;
    if (ok) g_marks[hier].clear();  // a new copy at a marked address: its owners are recorded after it
    if (!ok && g_marks.size() < g_maxMarks) {
        g_marks.emplace(hier, std::vector<const uint8_t*>{});
        ok = true;
    }
    g_markCount.store(g_marks.size(), std::memory_order_release);
    ReleaseSRWLockExclusive(&g_markLock);
    return ok;
}
// After the copy: the elements that own a block (OwnedInstances > 1; one per element type the template holds).
constexpr int kMaxOwners = 32;
int ReadOwners(const uint8_t* hier, const uint8_t** out)
{
    int k = 0;
    __try {
        const uint8_t* const* elems = *reinterpret_cast<const uint8_t* const* const*>(hier + kHierElems);
        const int n = *reinterpret_cast<const int*>(hier + kHierNum);
        for (int i = 0; elems && i < n && i < 65536 && k < kMaxOwners; ++i)
            if (elems[i] && *reinterpret_cast<const int*>(elems[i] + kElemOwned) > 1) out[k++] = elems[i];
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
    return k;
}
void RecordOwners(const uint8_t* hier)
{
    const uint8_t* buf[kMaxOwners];
    const int k = ReadOwners(hier, buf);
    std::vector<const uint8_t*> owners(buf, buf + k);
    AcquireSRWLockExclusive(&g_markLock);
    const auto it = g_marks.find(hier);
    if (it != g_marks.end()) it->second = std::move(owners);
    ReleaseSRWLockExclusive(&g_markLock);
}
// In-place CopyHierarchy (bReset=false) creates zero new batch blocks: retain only owners that were ALREADY ours and still exist.
void PruneOwners(const uint8_t* hier)
{
    if (!IsMarked(hier)) return;
    const uint8_t* buf[kMaxOwners];
    const int k = ReadOwners(hier, buf);
    AcquireSRWLockExclusive(&g_markLock);
    const auto it = g_marks.find(hier);
    if (it != g_marks.end()) {
        std::vector<const uint8_t*> kept;
        for (const uint8_t* prev : it->second) {
            for (int i = 0; i < k; ++i) {
                if (buf[i] == prev) {
                    kept.push_back(prev);
                    break;
                }
            }
        }
        if (kept.empty())
            g_marks.erase(it);
        else
            it->second = std::move(kept);
        g_markCount.store(g_marks.size(), std::memory_order_release);
    }
    ReleaseSRWLockExclusive(&g_markLock);
}
void Unmark(const uint8_t* hier)
{
    if (!IsMarked(hier)) return;
    AcquireSRWLockExclusive(&g_markLock);
    g_marks.erase(hier);
    g_markCount.store(g_marks.size(), std::memory_order_release);
    ReleaseSRWLockExclusive(&g_markLock);
}

// Mirrors URigHierarchy::CopyHierarchy (0x4AB1990..0x4AB1A4D) to determine whether CopyHierarchy will reset & batch-allocate new
// elements (true) or reuse dst's existing allocations in place (false).
bool WillCopyReset(const uint8_t* dst, const uint8_t* src)
{
    __try {
        const int dn = *reinterpret_cast<const int*>(dst + kHierNum);
        const int sn = *reinterpret_cast<const int*>(src + kHierNum);
        if (dn == 0 || sn == 0) return true;  // empty dst (or synthetic empty src in guard self-test)
        if (dn < sn) return true;
        const int dt = *reinterpret_cast<const int*>(dst + kHierByTypeNum);
        const int st = *reinterpret_cast<const int*>(src + kHierByTypeNum);
        const uint8_t* const dBy = *reinterpret_cast<const uint8_t* const*>(dst + kHierByType);
        const uint8_t* const sBy = *reinterpret_cast<const uint8_t* const*>(src + kHierByType);
        if (!dBy || !sBy || dt < st || st <= 0) return true;
        for (int t = 0; t < st; ++t) {
            const int dc = *reinterpret_cast<const int*>(dBy + static_cast<size_t>(t) * 16 + 8);
            const int sc = *reinterpret_cast<const int*>(sBy + static_cast<size_t>(t) * 16 + 8);
            if (dc < sc) return true;
        }
        const uint8_t* const* const de = *reinterpret_cast<const uint8_t* const* const*>(dst + kHierElems);
        const uint8_t* const* const se = *reinterpret_cast<const uint8_t* const* const*>(src + kHierElems);
        if (!de || !se) return true;
        for (int i = 0; i < sn; ++i) {
            if (!de[i] || !se[i]) return true;
            if (de[i][kElemType] != se[i][kElemType]) return true;
            if (*reinterpret_cast<const int*>(de[i] + kElemSubIndex) != *reinterpret_cast<const int*>(se[i] + kElemSubIndex)) return true;
        }
        return false;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return true;
    }
}

// When CopyHierarchy runs in-place (bReset=false) with dn > sn, it directly calls DestroyElement on dst->Elements[dn-1..sn]
// (bypassing RemoveElement's guarded call). Fail closed if any of our recorded batch owners sits in that tail.
bool HasTailCopiedOwnerRaw(const uint8_t* dst, const uint8_t* src, const uint8_t* const* owners, size_t nOwners)
{
    __try {
        const int dn = *reinterpret_cast<const int*>(dst + kHierNum);
        const int sn = *reinterpret_cast<const int*>(src + kHierNum);
        if (dn <= sn) return false;
        const uint8_t* const* const de = *reinterpret_cast<const uint8_t* const* const*>(dst + kHierElems);
        if (!de) return true;
        for (int i = sn; i < dn; ++i) {
            const uint8_t* const e = de[i];
            if (!e) continue;
            for (size_t j = 0; j < nOwners; ++j)
                if (owners[j] == e) return true;
        }
        return false;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return true;
    }
}
bool HasTailCopiedOwner(const uint8_t* dst, const uint8_t* src)
{
    if (!IsMarked(dst)) return false;
    const uint8_t* owners[kMaxOwners];
    size_t nOwners = 0;
    AcquireSRWLockShared(&g_markLock);
    const auto it = g_marks.find(dst);
    if (it != g_marks.end()) {
        for (const uint8_t* o : it->second)
            if (nOwners < kMaxOwners) owners[nOwners++] = o;
    }
    ReleaseSRWLockShared(&g_markLock);
    return nOwners > 0 && HasTailCopiedOwnerRaw(dst, src, owners, nOwners);
}

// The guard: RemoveElement's call of URigHierarchy::DestroyElement(FRigBaseElement*& InElement) (rcx = hierarchy, rdx = &element).
void RemoveDestroyHook(uint8_t* hier, uint8_t** pElem)
{
    uint8_t* const e = pElem ? *pElem : nullptr;
    if (e) {
        int* const owned = reinterpret_cast<int*>(e + kElemOwned);
        if (IsMarked(hier)) {
            ++g_removesOnCopied;
            const int n = *owned;
            if (n > 1 && !IsCopiedOwner(hier, e)) {
                ++g_stockOwnerRemoves;  // not a block our copy made (a stale mark): stock behaviour, counted only
            } else if (n > 1) {  // a batch owner: its free would take the block from under the elements still in the hierarchy
                *owned = 0;  // DestroyElement then returns before the destructors and the free
                const long long k = ++g_blocksKept;
                g_elemsKept += n;
                if (k <= 3 || (k & (k - 1)) == 0)
                    Log("[rigtmpl] a batch owner was removed from a copied hierarchy: its block of %d elements is kept (not freed); "
                        "%lld block(s) kept so far", n, k);
                if (k >= kKeepCap && !g_capHit.exchange(true)) {
                    g_tmplMode.store(0);
                    Log("[rigtmpl] %lld blocks kept: template copies off for this session (the game's import runs; the guard stays)", k);
                }
            }
        } else if (*owned > 1) {
            ++g_stockOwnerRemoves;  // a block the game itself copied: stock behaviour, counted only
        }
    }
    g_destroy(hier, pElem);
}

// FReferenceSkeleton (UE 5.3, no editor data): FinalRefBoneInfo TArray<FMeshBoneInfo{FName, int32 parent}>, FinalRefBonePose
// TArray<FTransform> (what ImportBones reads). 0 = not usable (no copy).
uint64_t SkelHash(const uint8_t* skel, int* bones)
{
    uint64_t h = 1469598103934665603ull;
    __try {
        const uint8_t* info = *reinterpret_cast<const uint8_t* const*>(skel + kSkelInfo);
        const int ni = *reinterpret_cast<const int*>(skel + kSkelInfoNum);
        const uint8_t* pose = *reinterpret_cast<const uint8_t* const*>(skel + kSkelPose);
        const int np = *reinterpret_cast<const int*>(skel + kSkelPoseNum);
        if (ni <= 0 || ni > 4096 || np != ni || !info || !pose) return 0;
        for (int i = 0; i < ni * 12; ++i) h = (h ^ info[i]) * 1099511628211ull;
        for (int i = 0; i < np; ++i) {
            const uint8_t* t = pose + static_cast<size_t>(i) * 0x60;
            for (int b = 0; b < 32; ++b) h = (h ^ t[b]) * 1099511628211ull;   // rotation
            for (int b = 32; b < 56; ++b) h = (h ^ t[b]) * 1099511628211ull;  // translation xyz
            for (int b = 64; b < 88; ++b) h = (h ^ t[b]) * 1099511628211ull;  // scale xyz
        }
        *bones = ni;
        return h ^ static_cast<uint64_t>(ni);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0;
    }
}

uint64_t HashBytes(const uint8_t* p, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ull ^ static_cast<uint64_t>(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0x100000001B3ull;
        h ^= h >> 33;
    }
    for (; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    return h ? h : 1ull;
}

// ---- Exact canonical pre-state serializer (pure POD / SEH-safe, zero heap allocations) ----
inline bool AppendBytes(uint8_t* dst, size_t cap, size_t& pos, const void* src, size_t n)
{
    if (n > cap - pos) return false;
    if (n) memcpy(dst + pos, src, n);
    pos += n;
    return true;
}
template <typename T> inline bool AppendPod(uint8_t* dst, size_t cap, size_t& pos, const T& v)
{
    return AppendBytes(dst, cap, pos, &v, sizeof(T));
}
// FTransform (0x60 bytes): skip SIMD pad lanes [56..63] and [88..95] (exact same 80 value bytes as SkelHash).
inline bool AppendFTransform(uint8_t* dst, size_t cap, size_t& pos, const uint8_t* t)
{
    return AppendBytes(dst, cap, pos, t, 56) && AppendBytes(dst, cap, pos, t + 64, 24);
}
// FRigLocalAndGlobalTransform (0xD0 bytes): Local (+0x00), Global (+0x60), bLocalDirty (+0xC0), bGlobalDirty (+0xC1).
inline bool AppendLocalGlobal(uint8_t* dst, size_t cap, size_t& pos, const uint8_t* lg)
{
    const uint8_t ld = lg[0xC0] ? 1 : 0;
    const uint8_t gd = lg[0xC1] ? 1 : 0;
    if (ld && gd) return false;  // neither Local nor Global valid -> fail closed
    if (!AppendPod(dst, cap, pos, ld) || !AppendPod(dst, cap, pos, gd)) return false;
    if (!ld && !AppendFTransform(dst, cap, pos, lg + 0x00)) return false;
    if (!gd && !AppendFTransform(dst, cap, pos, lg + 0x60)) return false;
    return true;
}
// TArray<FRigElementKey> (12-byte elements: Type u8 + 3B pad + FName 8B -> serialize 9 value bytes per entry).
inline bool AppendKeyArray(uint8_t* dst, size_t cap, size_t& pos, const uint8_t* arr)
{
    const int n = *reinterpret_cast<const int*>(arr + 8);
    if (n < 0 || n > kMaxElemSubArray) return false;
    if (!AppendPod(dst, cap, pos, n)) return false;
    if (n == 0) return true;
    const uint8_t* const data = *reinterpret_cast<const uint8_t* const*>(arr);
    if (!data) return false;
    for (int i = 0; i < n; ++i) {
        const uint8_t* k = data + static_cast<size_t>(i) * 12;
        if (!AppendPod(dst, cap, pos, k[0]) || !AppendBytes(dst, cap, pos, k + 4, 8)) return false;
    }
    return true;
}
// Pure-POD SEH-protected serializer of all hierarchy state that affects or survives ImportBones.
// includeCurrent=false: omits fields unconditionally overwritten by ResetPoseToInitial(0x3F) at ImportBones entry.
// includeCurrent=true:  includes all Current fields too (for verify mode post-import full equivalence check).
bool SerializeHierarchyStateRaw(const uint8_t* hier, uint8_t* dst, size_t cap, size_t* outLen, int* outBones, uint32_t* outBadTypeMask,
                                bool includeCurrent)
{
    size_t pos = 0;
    int bones = 0;
    uint32_t badMask = 0;
    __try {
        const int n = *reinterpret_cast<const int*>(hier + kHierNum);
        if (n < 0 || n > kMaxPreElems) return false;
        if (!includeCurrent && n == 0) return false;
        // Hierarchy-level invariants required for CopyHierarchy equivalence
        if (*reinterpret_cast<const int*>(hier + kHierSelNum) != 0) return false;
        if (*reinterpret_cast<const int*>(hier + kHierPrevNames) != 0) return false;
        if (*reinterpret_cast<const void* const*>(hier + kHierForSelection) != nullptr) return false;
        if (*reinterpret_cast<const int*>(hier + kHierMetaMapNum) != *reinterpret_cast<const int*>(hier + kHierMetaMapFree)) return false;
        if (*reinterpret_cast<const uint64_t*>(hier + kHierNotifyBracket) != 0) return false;
        const void* const tail = *reinterpret_cast<const void* const*>(hier + kHierNotifyTail);
        if (tail && *reinterpret_cast<const void* const*>(tail) != nullptr) return false;

        const uint16_t topo = *reinterpret_cast<const uint16_t*>(hier + kHierTopo);
        const uint16_t meta = *reinterpret_cast<const uint16_t*>(hier + kHierTopo + 2);
        if (!AppendPod(dst, cap, pos, topo) || !AppendPod(dst, cap, pos, meta) || !AppendPod(dst, cap, pos, n)) return false;
        if (n == 0) {
            *outLen = pos;
            if (outBones) *outBones = 0;
            return true;
        }
        const uint8_t* const* const elems = *reinterpret_cast<const uint8_t* const* const*>(hier + kHierElems);
        if (!elems) return false;

        for (int i = 0; i < n; ++i) {
            const uint8_t* const e = elems[i];
            if (!e) return false;
            const uint8_t type = e[kElemType];
            if (type != kElemTypeBone && type != kElemTypeNull && type != kElemTypeControl) {
                badMask |= 1u << (type < 32 ? type : 31);
                if (outBadTypeMask) *outBadTypeMask = badMask;
                return false;
            }
            if (type == kElemTypeBone) ++bones;
            // Reject any element with metadata, selection, or broken index invariant
            if (*reinterpret_cast<const int*>(e + kElemMetaNum) != 0) return false;
            if (e[kElemSelected] != 0) return false;
            if (*reinterpret_cast<const int*>(e + kElemIndex) != i) return false;

            const uint64_t name = *reinterpret_cast<const uint64_t*>(e + kElemName);
            const int32_t subIdx = *reinterpret_cast<const int32_t*>(e + kElemSubIndex);
            const int32_t createdAt = *reinterpret_cast<const int32_t*>(e + kElemCreatedAt);
            if (!AppendPod(dst, cap, pos, type) || !AppendPod(dst, cap, pos, name) || !AppendPod(dst, cap, pos, subIdx) ||
                !AppendPod(dst, cap, pos, createdAt))
                return false;

            // FRigBaseElement::CachedNameString (+0x18, FString = TArray<WIDECHAR>, num +0x20)
            const int cnNum = *reinterpret_cast<const int*>(e + kElemCachedName + 8);
            if (cnNum < 0 || cnNum > kMaxCachedNameChars || !AppendPod(dst, cap, pos, cnNum)) return false;
            if (cnNum > 0) {
                const uint8_t* const cnData = *reinterpret_cast<const uint8_t* const*>(e + kElemCachedName);
                if (!cnData || !AppendBytes(dst, cap, pos, cnData, static_cast<size_t>(cnNum) * 2)) return false;
            }

            // FRigTransformElement::Pose
            if (!AppendLocalGlobal(dst, cap, pos, e + kElemPoseInit)) return false;
            if (includeCurrent && !AppendLocalGlobal(dst, cap, pos, e + kElemPoseCur)) return false;

            // FRigTransformElement::ElementsToDirty (TInlineAllocator<3>, 16B entries: { elem*, int32 weightIdx })
            const int dirtyNum = *reinterpret_cast<const int*>(e + kElemDirtyNum);
            if (dirtyNum < 0 || dirtyNum > kMaxElemSubArray) return false;
            if (!AppendPod(dst, cap, pos, dirtyNum)) return false;
            if (dirtyNum > 0) {
                const uint8_t* dPtr = *reinterpret_cast<const uint8_t* const*>(e + kElemDirtySec);
                if (!dPtr) {
                    if (dirtyNum > 3) return false;
                    dPtr = e + kElemDirtyInline;
                }
                for (int j = 0; j < dirtyNum; ++j) {
                    const uint8_t* const tgt = *reinterpret_cast<const uint8_t* const*>(dPtr + static_cast<size_t>(j) * 16);
                    int32_t tgtIdx = -1;
                    if (tgt) {
                        tgtIdx = *reinterpret_cast<const int32_t*>(tgt + kElemIndex);
                        if (tgtIdx < 0 || tgtIdx >= n || elems[tgtIdx] != tgt) return false;
                    }
                    const int32_t wIdx = *reinterpret_cast<const int32_t*>(dPtr + static_cast<size_t>(j) * 16 + 8);
                    if (!AppendPod(dst, cap, pos, tgtIdx) || !AppendPod(dst, cap, pos, wIdx)) return false;
                }
            }

            if (type == kElemTypeBone) {
                const uint8_t* const par = *reinterpret_cast<const uint8_t* const*>(e + kSingleParent);
                int32_t parIdx = -1;
                if (par) {
                    parIdx = *reinterpret_cast<const int32_t*>(par + kElemIndex);
                    if (parIdx < 0 || parIdx >= n || elems[parIdx] != par) return false;
                }
                const uint8_t boneType = e[kBoneType];
                if (!AppendPod(dst, cap, pos, parIdx) || !AppendPod(dst, cap, pos, boneType)) return false;
            } else {
                // Null (2) or Control (4): FRigMultiParentElement::ParentConstraints (TInlineAllocator<1>, 0x90B stride)
                const int pcNum = *reinterpret_cast<const int*>(e + kMultiParentsNum);
                if (pcNum < 0 || pcNum > kMaxElemSubArray) return false;
                if (!AppendPod(dst, cap, pos, pcNum)) return false;
                if (pcNum > 0) {
                    const uint8_t* pcPtr = *reinterpret_cast<const uint8_t* const*>(e + kMultiParentsSec);
                    if (!pcPtr) {
                        if (pcNum > 1) return false;
                        pcPtr = e + kMultiParentsInline;
                    }
                    for (int j = 0; j < pcNum; ++j) {
                        const uint8_t* const c = pcPtr + static_cast<size_t>(j) * 0x90;
                        const uint8_t* const par = *reinterpret_cast<const uint8_t* const*>(c);
                        int32_t parIdx = -1;
                        if (par) {
                            parIdx = *reinterpret_cast<const int32_t*>(par + kElemIndex);
                            if (parIdx < 0 || parIdx >= n || elems[parIdx] != par) return false;
                        }
                        if (!AppendPod(dst, cap, pos, parIdx)) return false;
                        if (includeCurrent && !AppendBytes(dst, cap, pos, c + 0x08, 12)) return false;  // CurrentWeight
                        if (!AppendBytes(dst, cap, pos, c + 0x14, 12)) return false;                   // InitialWeight
                        const uint8_t cDirty = c[0x80] ? 1 : 0;
                        if (!AppendPod(dst, cap, pos, cDirty)) return false;
                        if (!cDirty && !AppendFTransform(dst, cap, pos, c + 0x20)) return false;
                    }
                }
                if (type == kElemTypeControl) {
                    // FRigControlSettings (+0x3B0, 0x1C0 bytes): exact non-padding POD slices & 6 TArrays (from 0x4A7D5E0)
                    const uint8_t* const s = e + kCtrlSettings;
                    if (!AppendBytes(dst, cap, pos, s + 0x00, 2) || !AppendBytes(dst, cap, pos, s + 0x04, 10)) return false;
                    // LimitEnabled TArray (stride 2B)
                    const int limNum = *reinterpret_cast<const int*>(s + 0x18);
                    if (limNum < 0 || limNum > kMaxElemSubArray || !AppendPod(dst, cap, pos, limNum)) return false;
                    if (limNum > 0) {
                        const uint8_t* const limData = *reinterpret_cast<const uint8_t* const*>(s + 0x10);
                        if (!limData || !AppendBytes(dst, cap, pos, limData, static_cast<size_t>(limNum) * 2)) return false;
                    }
                    if (!AppendBytes(dst, cap, pos, s + 0x20, 1) || !AppendBytes(dst, cap, pos, s + 0x24, 0x108) ||
                        !AppendBytes(dst, cap, pos, s + 0x12C, 2) || !AppendBytes(dst, cap, pos, s + 0x130, 25) ||
                        !AppendBytes(dst, cap, pos, s + 0x150, 8))
                        return false;
                    if (!AppendKeyArray(dst, cap, pos, s + 0x158) || !AppendKeyArray(dst, cap, pos, s + 0x168) ||
                        !AppendKeyArray(dst, cap, pos, s + 0x178) || !AppendKeyArray(dst, cap, pos, s + 0x188))
                        return false;
                    if (!AppendBytes(dst, cap, pos, s + 0x198, 2)) return false;
                    // FilteredChannels TArray (stride 1B)
                    const int fcNum = *reinterpret_cast<const int*>(s + 0x1A8);
                    if (fcNum < 0 || fcNum > kMaxElemSubArray || !AppendPod(dst, cap, pos, fcNum)) return false;
                    if (fcNum > 0) {
                        const uint8_t* const fcData = *reinterpret_cast<const uint8_t* const*>(s + 0x1A0);
                        if (!fcData || !AppendBytes(dst, cap, pos, fcData, static_cast<size_t>(fcNum))) return false;
                    }
                    if (!AppendBytes(dst, cap, pos, s + 0x1B0, 2)) return false;
                    // Offset / Shape / PreferredEulerAngles
                    if (!AppendLocalGlobal(dst, cap, pos, e + kCtrlOffInit)) return false;
                    if (includeCurrent && !AppendLocalGlobal(dst, cap, pos, e + kCtrlOffCur)) return false;
                    if (!AppendLocalGlobal(dst, cap, pos, e + kCtrlShapeInit)) return false;
                    if (includeCurrent && !AppendLocalGlobal(dst, cap, pos, e + kCtrlShapeCur)) return false;
                    if (!AppendPod(dst, cap, pos, e[kCtrlEulerOrder])) return false;
                    if (!AppendBytes(dst, cap, pos, e + kCtrlEulerInit, 24)) return false;
                    if (includeCurrent && !AppendBytes(dst, cap, pos, e + kCtrlEulerCur, 24)) return false;
                }
            }
        }
        *outLen = pos;
        if (outBones) *outBones = bones;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool SerializeHierarchyState(const uint8_t* hier, std::vector<uint8_t>& buf, size_t* outLen, uint64_t* outHash, int* outBones,
                             uint32_t* outBadTypeMask, bool includeCurrent)
{
    if (buf.size() < kMaxPreSnapBytes) buf.resize(kMaxPreSnapBytes);
    size_t len = 0;
    if (!SerializeHierarchyStateRaw(hier, buf.data(), buf.size(), &len, outBones, outBadTypeMask, includeCurrent)) return false;
    *outLen = len;
    if (outHash) *outHash = HashBytes(buf.data(), len);
    return true;
}

// Leaf SEH helper (no C++ destructors in frame): clears EInternalObjectFlags::RootSet in GUObjectArray for obj.
bool UnrootHierarchyRaw(uint8_t* objArray, uint8_t* obj) noexcept
{
    if (!objArray || !obj) return false;
    __try {
        const int32_t idx = *reinterpret_cast<const int32_t*>(obj + kObjIndex);
        const int32_t num = *reinterpret_cast<const int32_t*>(objArray + kArrayNum);
        if (idx < 0 || idx >= num) return false;
        uint8_t* const* const chunks = *reinterpret_cast<uint8_t* const* const*>(objArray + kArrayChunks);
        if (!chunks) return false;
        uint8_t* const chunk = chunks[idx >> 16];
        if (!chunk) return false;
        uint8_t* const item = chunk + static_cast<size_t>(idx & 0xFFFF) * kItemSize;
        if (*reinterpret_cast<uint8_t* const*>(item) != obj) return false;
        _InterlockedAnd(reinterpret_cast<volatile long*>(item + kItemFlags), ~kItemRootSet);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void UnrootHierarchy(uint8_t* obj)
{
    (void)UnrootHierarchyRaw(g_objArray, obj);
}

// A rooted URigHierarchy: the game's own NewObject path (GetController's), Outer = the transient package (the params
// constructor's default), Name None (a unique one is made), RF_Transient | RF_MarkAsRootSet. Game thread only.
uint8_t* NewRootedHierarchy(const void* hierClass)
{
    if (g_testing && g_testNewHier) return g_testNewHier(hierClass);
    if (!hierClass || GetCurrentThreadId() != g_gameThread || !g_paramsCtor || !g_construct) return nullptr;
    alignas(16) uint8_t params[0x100] = {};
    g_paramsCtor(params, hierClass);
    *reinterpret_cast<uint32_t*>(params + 0x18) = 0x40 | 0x80;
    return g_construct(params);
}
// The constructed state of a hierarchy: what the empty-start import and a copy both start from in the verified cases.
bool CleanStart(const uint8_t* hier)
{
    return *reinterpret_cast<const int*>(hier + kHierNum) == 0 && *reinterpret_cast<const uint16_t*>(hier + kHierTopo) == 0 &&
           *reinterpret_cast<const uint16_t*>(hier + kHierTopo + 2) == 0 && *reinterpret_cast<const int*>(hier + kHierSelNum) == 0 &&
           *reinterpret_cast<const int*>(hier + kHierPrevNames) == 0;
}
Listeners ReadListeners(const uint8_t* hier)
{
    Listeners l;
    l.native = *reinterpret_cast<const int*>(hier + kHierListeners + 8);
    l.dynamic = *reinterpret_cast<const int*>(hier + kHierDynNum);
    const uint8_t* ctrl = *reinterpret_cast<uint8_t* const*>(hier + kHierCtrl);
    l.ctrl = ctrl ? *reinterpret_cast<const int*>(ctrl + kCtrlListenNum) : -1;
    const uint8_t* list = *reinterpret_cast<uint8_t* const*>(hier + kHierListeners);
    for (int i = 0; i < l.native && i < 4 && list; ++i) {
        const uint8_t* inst = *reinterpret_cast<uint8_t* const*>(list + i * 0x10);
        l.vt[i] = inst ? *reinterpret_cast<const uint64_t*>(inst) : 0;
    }
    return l;
}
// The copy, with mark management matching CopyHierarchy's reset vs in-place reuse branch; a full table on reset -> false.
bool TryCopy(uint8_t* hier, uint8_t* tmpl, bool isPreState = false)
{
    if (!g_copyHier) return false;
    const bool willReset = WillCopyReset(hier, tmpl);
    if (willReset) {
        if (!Mark(hier)) {
            if (g_marksFull.fetch_add(1) == 0)
                Log("[rigtmpl] the copied-hierarchy table is full (%zu): new rigs get the game's import from now on", g_maxMarks);
            return false;
        }
    } else if (HasTailCopiedOwner(hier, tmpl)) {
        return false;  // in-place tail destroy would bypass RemoveElement's guard on our batch owner -> fail closed to stock
    }
    const uint64_t t0 = Now();
    g_copyHier(hier, tmpl);
    if (willReset)
        RecordOwners(hier);
    else
        PruneOwners(hier);
    const long long dt = static_cast<long long>(Now() - t0);
    if (isPreState) {
        g_preStateCopyTicks += dt;
        ++g_preStateCopies;
    } else {
        g_copyTicks += dt;
        ++g_copies;
    }
    return true;
}

bool PrepareVerifyScratch(uint8_t* preHier, const void* hierClass, bool hasPre)
{
    if (!g_copyHier) return false;
    if (!g_verifyScratch) g_verifyScratch = NewRootedHierarchy(hierClass);
    if (!g_verifyScratch) return false;
    if (hasPre && preHier) {
        g_copyHier(g_verifyScratch, preHier);  // seed exact pre-state so CopyHierarchy exercises the same bReset branch
    } else if (g_resetImpl) {
        g_resetImpl(g_verifyScratch, 1);
    }
    return true;
}

void VerifyAgainstTemplate(const uint8_t* postHier, uint8_t* tmpl, bool hasPre, int preElems)
{
    if (!g_copyHier || !postHier || !tmpl || !g_verifyScratch) return;
    g_copyHier(g_verifyScratch, tmpl);
    size_t lenA = 0, lenB = 0;
    uint64_t hA = 0, hB = 0;
    const bool okA = SerializeHierarchyState(postHier, t_verifyBufA, &lenA, &hA, nullptr, nullptr, true);
    const bool okB = SerializeHierarchyState(g_verifyScratch, t_verifyBufB, &lenB, &hB, nullptr, nullptr, true);
    if (okA && okB && lenA == lenB && memcmp(t_verifyBufA.data(), t_verifyBufB.data(), lenA) == 0) {
        ++g_verifyOk;
    } else {
        const long long d = ++g_verifyDiff;
        if (d <= 5)
            Log("[rigtmpl] verify diff #%lld (hasPre=%d, preElems=%d, okA=%d lenA=%zu, okB=%d lenB=%zu)", d, hasPre ? 1 : 0, preElems,
                okA ? 1 : 0, lenA, okB ? 1 : 0, lenB);
    }
}

void CacheBonesHook(uint8_t* node, uint8_t** ctx)
{
    uint8_t* const rig = node ? *reinterpret_cast<uint8_t* const*>(node + kNodeRig) : nullptr;
    uint8_t* const prevRig = t_cbRig;
    ++t_cbDepth;
    t_cbRig = rig;
    g_origCb(node, ctx);
    t_cbRig = prevRig;
    --t_cbDepth;
}

uint64_t* ImportHook(uint8_t* ctrl, uint64_t* ret, const uint8_t* skel, const uint64_t* ns, int replace, int removeObsolete, int select,
                     int undo)
{
    uint8_t* const rig = t_cbRig;
    // Fail closed on invalid args, selection requests, or undo transactions (CopyHierarchy clears selection and skips undo).
    if (t_cbDepth <= 0 || !rig || !skel || !ret || !ctrl || (select & 0xFF) || (undo & 0xFF))
        return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    uint8_t* const hier = *reinterpret_cast<uint8_t* const*>(rig + kRigHier);
    const bool isAltar = (g_testing || static_cast<const uint8_t*>(_ReturnAddress()) == g_importRet) && hier &&
                         *reinterpret_cast<uint8_t* const*>(hier + kHierCtrl) == ctrl;
    const bool needsInit = rig[kRigNeedsInit] != 0;
    if (!isAltar) {
        if (needsInit) ++g_notAltar;
        return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    }

    const int preNum = *reinterpret_cast<const int*>(hier + kHierNum);
    if (preNum < 0 || preNum > 65536) return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    const uint64_t nsVal = ns ? *ns : 0ull;
    const uint8_t flags = static_cast<uint8_t>(((replace & 0xFF) ? 1 : 0) | ((removeObsolete & 0xFF) ? 2 : 0));

    // ---- Empty-start path (preNum == 0) ----
    if (preNum == 0) {
        if (!needsInit) {
            g_skipNoInit.fetch_add(1, std::memory_order_relaxed);
            if (RecordPreCounts(hier) == 0) g_skipNoInitEmpty.fetch_add(1, std::memory_order_relaxed);
            return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
        }
        // an empty hierarchy holds no batch block any more: a mark at this address belonged to an earlier hierarchy
        Unmark(hier);
        const int mode = g_tmplMode.load(std::memory_order_relaxed);
        if (!mode || !g_copyHier) return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
        if (!CleanStart(hier)) {
            ++g_notClean;
            return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
        }
        int bones = 0;
        const uint64_t sh = SkelHash(skel, &bones);
        const void* const cls = *reinterpret_cast<const void* const*>(rig + kObjClass);
        const bool gt = GetCurrentThreadId() == g_gameThread;
        uint8_t* tmpl = nullptr;
        Listeners tlis;
        AcquireSRWLockShared(&g_tmplLock);
        for (const Template& t : g_templates)
            if (sh && !t.hasPreState && t.cls == cls && t.skelHash == sh && t.nsVal == nsVal && t.flags == flags) {
                tmpl = t.hier;
                tlis = t.lis;
                break;
            }
        const bool full = g_templates.size() >= g_maxTemplates;
        ReleaseSRWLockShared(&g_tmplLock);
        const Listeners lis = ReadListeners(hier);
        if (mode == 1 && tmpl) {
            if (!(lis == tlis)) {
                ++g_listenerMismatch;
            } else if (TryCopy(hier, tmpl, false)) {
                ret[0] = 0;  // Altar's caller only frees the AddedBones array: return it empty
                ret[1] = 0;
                return ret;
            }
        }
        const bool doVerify = gt && mode == 2 && tmpl && (lis == tlis) &&
                              PrepareVerifyScratch(nullptr, *reinterpret_cast<const void* const*>(hier + kObjClass), false);
        const uint64_t t0 = Now();
        uint64_t* const r = g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
        const uint64_t t1 = Now();
        ++g_imports;
        g_importTicks += static_cast<long long>(t1 - t0);
        if (!gt || !sh) return r;
        if (doVerify) {
            VerifyAgainstTemplate(hier, tmpl, false, 0);
            return r;
        }
        if (!tmpl && !full) {
            uint8_t* const t = NewRootedHierarchy(*reinterpret_cast<const void* const*>(hier + kObjClass));
            if (!t || !CleanStart(t)) {
                if (t) UnrootHierarchy(t);
                Log("[rigtmpl] a template was not made (new hierarchy %p not empty or not created)", static_cast<void*>(t));
                return r;
            }
            g_copyHier(t, hier);
            AcquireSRWLockExclusive(&g_tmplLock);
            bool dup = false;
            for (const Template& ex : g_templates) {
                if (!ex.hasPreState && ex.cls == cls && ex.skelHash == sh && ex.nsVal == nsVal && ex.flags == flags) {
                    dup = true;
                    break;
                }
            }
            bool inserted = false;
            if (!dup && g_templates.size() < g_maxTemplates) {
                Template entry;
                entry.cls = cls;
                entry.skelHash = sh;
                entry.nsVal = nsVal;
                entry.flags = flags;
                entry.hasPreState = false;
                entry.hier = t;
                entry.bones = bones;
                entry.lis = lis;
                g_templates.push_back(std::move(entry));
                inserted = true;
            }
            ReleaseSRWLockExclusive(&g_tmplLock);
            if (!inserted) UnrootHierarchy(t);
        }
        return r;
    }

    // ---- Non-empty pre-state path (preNum > 0, both needsInit=1 and needsInit=0) ----
    auto recordSkip = [&](bool countSkip) {
        int preBones = 0;
        RecordPreCounts(hier, &preBones);
        if (!countSkip) return;
        if (!needsInit) {
            g_skipNoInit.fetch_add(1, std::memory_order_relaxed);
            if (preBones > 0) g_skipNoInitWithBones.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_skipNotEmpty.fetch_add(1, std::memory_order_relaxed);
        }
    };

    const int mode = g_tmplMode.load(std::memory_order_relaxed);
    int bones = 0;
    const uint64_t sh = mode ? SkelHash(skel, &bones) : 0;
    if (!mode || !sh || !g_copyHier) {
        recordSkip(true);
        return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    }

    // Require zero bound listeners/delegates for non-empty pre-state copies (CopyHierarchy emits HierarchyReset, not per-bone events).
    const Listeners lis = ReadListeners(hier);
    if (!lis.Empty()) {
        ++g_listenerMismatch;
        recordSkip(true);
        return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    }

    size_t preLen = 0;
    uint64_t preHash = 0;
    int preBones = 0;
    uint32_t badTypeMask = 0;
    if (!SerializeHierarchyState(hier, t_preBuf, &preLen, &preHash, &preBones, &badTypeMask, false)) {
        if (badTypeMask) g_unsupportedTypeMask.fetch_or(badTypeMask, std::memory_order_relaxed);
        g_skipUnsupportedPre.fetch_add(1, std::memory_order_relaxed);
        recordSkip(true);
        return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    }

    const void* const cls = *reinterpret_cast<const void* const*>(rig + kObjClass);
    const bool gt = GetCurrentThreadId() == g_gameThread;
    uint8_t* tmpl = nullptr;
    size_t sameKeyPreCount = 0;
    bool full = false;
    bool memFull = false;
    AcquireSRWLockShared(&g_tmplLock);
    for (const Template& t : g_templates) {
        if (!t.hasPreState || t.cls != cls || t.skelHash != sh || t.nsVal != nsVal || t.flags != flags) continue;
        ++sameKeyPreCount;
        if (t.preHash == preHash && t.preBytes.size() == preLen && memcmp(t.preBytes.data(), t_preBuf.data(), preLen) == 0) {
            tmpl = t.hier;
            break;
        }
    }
    full = g_templates.size() >= g_maxTemplates;
    memFull = g_preBytesTotal + preLen > kMaxPreTotalBytes;
    ReleaseSRWLockShared(&g_tmplLock);

    if (mode == 1 && tmpl) {
        if (TryCopy(hier, tmpl, true)) {
            if (!needsInit) {
                g_preStateCopiesNoInit.fetch_add(1, std::memory_order_relaxed);
                if (preBones > 0) g_preStateCopiesNoInitBones.fetch_add(1, std::memory_order_relaxed);
            }
            ret[0] = 0;  // Altar's caller only frees the AddedBones array: return it empty
            ret[1] = 0;
            return ret;
        }
        // Mark table full (or tail owner safety fallback) -> ran stock
        recordSkip(true);
        return g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    }

    if (!tmpl && sameKeyPreCount > 0) g_skipPreMismatch.fetch_add(1, std::memory_order_relaxed);

    // Save exact pre-state snapshot before stock ImportBones mutates hier (only when capture is permitted).
    const bool wantCapture = gt && !tmpl && !full && !memFull && sameKeyPreCount < kMaxPrePerKey;
    std::vector<uint8_t> capturedPre;
    if (wantCapture) capturedPre.assign(t_preBuf.data(), t_preBuf.data() + preLen);
    if (!wantCapture && !tmpl) recordSkip(true);

    const bool doVerify = gt && mode == 2 && tmpl &&
                          PrepareVerifyScratch(hier, *reinterpret_cast<const void* const*>(hier + kObjClass), true);
    const uint64_t t0 = Now();
    uint64_t* const r = g_origImport(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    const uint64_t t1 = Now();
    ++g_imports;
    g_importTicks += static_cast<long long>(t1 - t0);

    if (doVerify) {
        VerifyAgainstTemplate(hier, tmpl, true, preNum);
        return r;
    }
    if (wantCapture) {
        uint8_t* const t = NewRootedHierarchy(*reinterpret_cast<const void* const*>(hier + kObjClass));
        if (!t || !CleanStart(t)) {
            if (t) UnrootHierarchy(t);
            Log("[rigtmpl] a pre-state template was not made (new hierarchy %p not empty or not created)", static_cast<void*>(t));
            return r;
        }
        g_copyHier(t, hier);
        AcquireSRWLockExclusive(&g_tmplLock);
        bool dup = false;
        size_t keyCount = 0;
        for (const Template& ex : g_templates) {
            if (!ex.hasPreState || ex.cls != cls || ex.skelHash != sh || ex.nsVal != nsVal || ex.flags != flags) continue;
            ++keyCount;
            if (ex.preHash == preHash && ex.preBytes.size() == capturedPre.size() &&
                memcmp(ex.preBytes.data(), capturedPre.data(), capturedPre.size()) == 0) {
                dup = true;
                break;
            }
        }
        bool inserted = false;
        if (!dup && g_templates.size() < g_maxTemplates && keyCount < kMaxPrePerKey &&
            g_preBytesTotal + capturedPre.size() <= kMaxPreTotalBytes) {
            g_preBytesTotal += capturedPre.size();
            Template entry;
            entry.cls = cls;
            entry.skelHash = sh;
            entry.nsVal = nsVal;
            entry.flags = flags;
            entry.hasPreState = true;
            entry.preHash = preHash;
            entry.preBytes = std::move(capturedPre);
            entry.hier = t;
            entry.bones = bones;
            entry.preElems = preNum;
            entry.preBones = preBones;
            entry.lis = lis;
            g_templates.push_back(std::move(entry));
            inserted = true;
        }
        ReleaseSRWLockExclusive(&g_tmplLock);
        if (!inserted) UnrootHierarchy(t);
    }
    return r;
}

// One entry hook: region[0,16) jmp [hook]; region[16,...) trampoline = the prologue (or a jump to an earlier detour) + jmp back.
// When moving the 6-byte stack-adjusting ImportBones prologue (40 55 53 56 41 54: push rbp/rbx/rsi/r12), emits x64 UNWIND_INFO
// + RUNTIME_FUNCTION in a 128-byte block, seals RX first, and registers via RtlAddFunctionTable (fail-closed) before returning.
uint8_t* Detour(uint8_t* site, size_t prologue, void* hook, const char* what,
                rollback::UnwindReg* unwindOut = nullptr, const rollback::RollbackOps& ops = {})
{
    if (unwindOut) *unwindOut = {};
    if (!site || prologue == 0 || prologue > 16) return nullptr;
    static constexpr uint8_t kImportProBytes[6] = {0x40, 0x55, 0x53, 0x56, 0x41, 0x54};
    const bool needUnwind = (site[0] != 0xE9 && prologue == 6);
    if (needUnwind && memcmp(site, kImportProBytes, sizeof kImportProBytes) != 0) {
        Log("[rigtmpl] %s: unexpected 6-byte prologue, refusing without unwind coverage", what);
        return nullptr;
    }
    const size_t regionSize = needUnwind ? 128 : 64;
    uint8_t* const region = AllocNearGame(regionSize);
    if (!region) {
        Log("[rigtmpl] %s: no memory near the game's code", what);
        return nullptr;
    }
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    const int64_t rel = region - (site + 5);
    if (rel != static_cast<int32_t>(rel)) {
        (void)freeFn(region);
        Log("[rigtmpl] %s: out of reach", what);
        return nullptr;
    }
    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    memcpy(region, jmpAbs, sizeof jmpAbs);
    memcpy(region + sizeof jmpAbs, &hook, sizeof hook);
    uint8_t* const tramp = region + 16;
    if (site[0] == 0xE9) {  // already detoured by another module: chain to it
        uint8_t* const target = RipTarget(site, 1, 5);
        memcpy(tramp, jmpAbs, sizeof jmpAbs);
        memcpy(tramp + sizeof jmpAbs, &target, sizeof target);
    } else if (needUnwind) {
        // Use `mov r11, back; jmp r11` instead of `jmp [rip+0]`: Windows RtlVirtualUnwind treats FF 25 as a tail-call
        // epilogue and would skip the moved prologue's unwind codes if interrupted at that instruction. r11 is volatile
        // and dead at function entry.
        memcpy(tramp, site, prologue);
        uint8_t* const back = site + prologue;
        tramp[prologue + 0] = 0x49;
        tramp[prologue + 1] = 0xBB;
        memcpy(tramp + prologue + 2, &back, sizeof back);
        tramp[prologue + 10] = 0x41;
        tramp[prologue + 11] = 0xFF;
        tramp[prologue + 12] = 0xE3;
    } else {
        memcpy(tramp, site, prologue);
        memcpy(tramp + prologue, jmpAbs, sizeof jmpAbs);
        uint8_t* const back = site + prologue;
        memcpy(tramp + prologue + sizeof jmpAbs, &back, sizeof back);
    }
    PRUNTIME_FUNCTION rf = nullptr;
    if (needUnwind) {
        // Moved ImportBones prologue: +0 push rbp (2B), +2 push rbx (1B), +3 push rsi (1B), +4 push r12 (2B) -> SizeOfProlog=6.
        // UNWIND_CODEs in descending CodeOffset order (byte0 = CodeOffset, byte1 = (Reg << 4) | UWOP_PUSH_NONVOL(0)):
        //   +6 R12 (12): {0x06, 0xC0} | +4 RSI (6): {0x04, 0x60} | +3 RBX (3): {0x03, 0x30} | +2 RBP (5): {0x02, 0x50}
        constexpr uint8_t kUnwindInfo[12] = {
            0x01, 0x06, 0x04, 0x00,
            0x06, 0xC0,
            0x04, 0x60,
            0x03, 0x30,
            0x02, 0x50,
        };
        constexpr size_t kOffUnwind = 0x40;
        constexpr size_t kOffTable = 0x50;
        memcpy(region + kOffUnwind, kUnwindInfo, sizeof kUnwindInfo);
        rf = reinterpret_cast<PRUNTIME_FUNCTION>(region + kOffTable);
        rf->BeginAddress = 16u;
        rf->EndAddress = static_cast<DWORD>(16u + prologue + 13u);
        rf->UnwindData = static_cast<DWORD>(kOffUnwind);
    }
    if (!rollback::SealExecMemoryOrFree(region, regionSize, "rigtmpl", ops)) {
        Log("[rigtmpl] %s: could not make trampoline executable", what);
        return nullptr;
    }
    if (needUnwind) {
        if (!rollback::RegisterUnwindOrFree(region, rf, 1, "rigtmpl", ops)) {
            Log("[rigtmpl] %s: could not register unwind table", what);
            return nullptr;
        }
        if (unwindOut) *unwindOut = rollback::UnwindReg{rf, true};
    }
    return tramp;
}
// A rel32 call redirected to hook through a "jmp [rip+0]" stub near the game's code (start-up only).
bool RedirectCall(uint8_t* call, void* hook, const rollback::RollbackOps& ops = {})
{
    uint8_t* const stub = AllocNearGame(16);
    if (!stub) return false;
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    const int64_t rel = stub - (call + 5);
    if (rel != static_cast<int32_t>(rel)) {
        (void)freeFn(stub);
        return false;
    }
    const uint8_t jmpAbs[6] = {0xFF, 0x25, 0, 0, 0, 0};
    memcpy(stub, jmpAbs, sizeof jmpAbs);
    memcpy(stub + sizeof jmpAbs, &hook, sizeof hook);
    if (!rollback::SealExecMemoryOrFree(stub, 16, "rigtmpl", ops)) return false;
    const int32_t rel32 = static_cast<int32_t>(rel);
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(call + 1, &rel32, 4);
    const rollback::RollbackOutcome ro =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(&site, 1), stub, rollback::UnwindReg{},
                                        /*liveExposed=*/false, "rigtmpl", ops);
    return ro.applied;
}

// ---- discovery (also the self-test's) ----
struct Sites {
    uint8_t* cb = nullptr;
    uint8_t* import = nullptr;
    uint8_t* copyHier = nullptr;
    uint8_t* resetImpl = nullptr;
    uint8_t* paramsCtor = nullptr;
    uint8_t* construct = nullptr;
    uint8_t* getCtrl = nullptr;
    uint8_t* remove = nullptr;
    uint8_t* destroySite = nullptr;  // RemoveElement's DestroyElement call (the guard)
    uint8_t* destroy = nullptr;
    const uint8_t* importRet = nullptr;
    const char* missing = nullptr;
    char detail[160] = {};
};
uint8_t* CallTarget(uint8_t* call) { return call && call[0] == 0xE8 ? RipTarget(call, 1, 5) : nullptr; }
uint32_t D8(const uint8_t* p) { return *p; }
uint32_t D32(const uint8_t* p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
bool Inside(const uint8_t* at, const uint8_t* fn, size_t len) { return at && fn && at > fn && at < fn + len; }

Sites Discover(const GameModule& game)
{
    Sites s;
    auto one = [&](const char* pat) -> uint8_t* {
        const auto v = FindAll(game.text, ParsePattern(pat));
        return v.size() == 1 ? v[0] : nullptr;
    };
    uint8_t* const cb = one(kAltarCbPat);
    uint8_t* const cs = one(kCopySitePat);
    uint8_t* const no = one(kNewObjPat);
    uint8_t* const tail = one(kRemoveTailPat);
    uint8_t* const head = one(kRemoveHeadPat);
    uint8_t* const imRem = one(kImportRemovePat);
    uint8_t* const dHead = one(kDestroyHeadPat);
    uint8_t* const rHead = one(kResetHeadPat);
    uint8_t* const rSel = one(kResetSelPat);
    uint8_t* const gCtl = one(kGetCtrlPat);
    uint8_t* const cPrev = one(kCopyPrevPat);
    uint8_t* const exIn = one(kExecInitPat);
    uint8_t* const nEvt = one(kNotifyEvtPat);
    uint8_t* const incT = one(kIncTopoPat);
    uint8_t* const iSkel = one(kImportSkelPat);
    uint8_t* const iInfo = one(kImportInfoPat);
    uint8_t* const iPose = one(kImportPosePat);
    // Non-empty pre-state patterns
    uint8_t* const iResetPose = one(kImportResetPosePat);
    uint8_t* const rMeta = one(kResetMetaPat);
    uint8_t* const rSelH = one(kResetSelHierPat);
    uint8_t* const nBrk = one(kNotifyBracketPat);
    uint8_t* const nQue = one(kNotifyQueuePat);
    uint8_t* const cByT = one(kCopyByTypePat);
    uint8_t* const cName = one(kCopyNamePat);
    uint8_t* const cElF = one(kCopyElemFieldsPat);
    uint8_t* const rpMulti = one(kResetPoseMultiPat);
    uint8_t* const rpCtrl = one(kResetPoseCtrlPat);
    uint8_t* const rpShape = one(kResetPoseShapePat);
    uint8_t* const rpEuler = one(kResetPoseEulerPat);
    uint8_t* const rpTrans = one(kResetPoseTransPat);
    uint8_t* const bcMeta = one(kBaseCopyMetaPat);
    uint8_t* const tcDirty = one(kTransCopyDirtyPat);
    uint8_t* const spPat = one(kSingleParentPat);
    uint8_t* const boneCp = one(kBoneCopyPat);
    uint8_t* const ctrlCp = one(kCtrlCopyPat);
    const struct {
        uint8_t* at;
        const char* what;
    } need[] = {{cb, "Altar's Control Rig CacheBones"},
                {cs, "UControlRig::Execute's construction copy"},
                {no, "URigHierarchy::GetController's NewObject"},
                {tail, "RemoveElement's DestroyElement call"},
                {head, "URigHierarchyController::RemoveElement"},
                {imRem, "ImportBones' remove-obsolete loop"},
                {dHead, "URigHierarchy::DestroyElement"},
                {rHead, "URigHierarchy::Reset_Impl's element loop"},
                {rSel, "URigHierarchy::Reset_Impl's selection reset"},
                {gCtl, "URigHierarchy::GetController's member read"},
                {cPrev, "CopyHierarchy's previous-name map"},
                {exIn, "UControlRig::Execute's init check"},
                {nEvt, "URigHierarchy::Notify's listeners"},
                {incT, "IncrementTopologyVersion"},
                {iSkel, "ImportBones' skeleton read"},
                {iInfo, "ImportBones' bone info read"},
                {iPose, "ImportBones' reference pose read"},
                {iResetPose, "ImportBones' ResetPoseToInitial(0x3F) call"},
                {rMeta, "URigHierarchy::Reset_Impl's metadata map reset"},
                {rSelH, "URigHierarchy::Reset_Impl's selection hierarchy loop"},
                {nBrk, "URigHierarchy::Notify's bracket check"},
                {nQue, "URigHierarchy::Notify's queue tail read"},
                {cByT, "CopyHierarchy's ElementsByType compare"},
                {cName, "CopyHierarchy's element key/CachedNameString copy"},
                {cElF, "CopyHierarchy's element field copy"},
                {rpMulti, "ResetPoseToInitial's multi-parent constraints loop"},
                {rpCtrl, "ResetPoseToInitial's control offset reset"},
                {rpShape, "ResetPoseToInitial's control shape reset"},
                {rpEuler, "ResetPoseToInitial's control preferred euler reset"},
                {rpTrans, "ResetPoseToInitial's transform pose reset"},
                {bcMeta, "FRigBaseElement::CopyFrom metadata read"},
                {tcDirty, "FRigTransformElement::CopyFrom ElementsToDirty read"},
                {spPat, "FRigSingleParentElement::CopyFrom parent read"},
                {boneCp, "FRigBoneElement::CopyFrom bone type read"},
                {ctrlCp, "FRigControlElement::CopyFrom settings read"}};
    for (const auto& n : need)
        if (!n.at) {
            s.missing = n.what;
            return s;
        }
    s.cb = cb;
    s.import = CallTarget(cb + 0x7F);
    s.importRet = cb + 0x84;
    s.getCtrl = CallTarget(cb + 0x28);
    s.copyHier = CallTarget(cs + 0x27);
    s.resetImpl = CallTarget(cs + 0x33);
    s.paramsCtor = CallTarget(no + 0x0D);
    s.construct = CallTarget(no + 0x38);
    s.remove = head;
    s.destroySite = tail + 0x2C;
    s.destroy = CallTarget(s.destroySite);
    uint8_t* const notifyFn = CallTarget(tail + 0x17);
    uint8_t* const resetPoseFn = CallTarget(iResetPose + 0x0A);
    uint8_t* const singleParentCopyFn = CallTarget(boneCp);
    uint8_t* const transformCopyFn = singleParentCopyFn ? CallTarget(singleParentCopyFn + 0x18) : nullptr;
    uint8_t* const baseCopyFn = transformCopyFn ? CallTarget(transformCopyFn + 0x14) : nullptr;
    uint8_t* const multiParentCopyFn = CallTarget(ctrlCp + 0x06);
    if (!s.import || !(MatchesAt(s.import, ParsePattern(kImportPrologue)) || s.import[0] == 0xE9)) {
        s.missing = "URigHierarchyController::ImportBones";
        return s;
    }
    if (!s.copyHier || !s.resetImpl || !s.paramsCtor || !s.construct || !s.getCtrl || !s.destroy || !resetPoseFn ||
        !singleParentCopyFn || !transformCopyFn || !baseCopyFn || !multiParentCopyFn) {
        s.missing = "a call target";
        return s;
    }
    // where each piece must be (cross-checks)
    const struct {
        bool ok;
        const char* what;
    } where[] = {
        {s.destroy == dHead && CallTarget(rHead + 0x2F) == dHead, "the guarded call's target is not Reset_Impl's DestroyElement"},
        {CallTarget(imRem + 0x1C) == head && Inside(s.destroySite, head, 0x1000), "the guarded call is not in ImportBones' RemoveElement"},
        {notifyFn && notifyFn == CallTarget(rSel + 0x2A), "RemoveElement's and Reset_Impl's Notify differ"},
        {Inside(nEvt, notifyFn, 0x400) && Inside(nBrk, notifyFn, 0x400) && Inside(nQue, notifyFn, 0x400),
         "the listener/queue reads are not in Notify"},
        {Inside(rHead, s.resetImpl, 0x400) && Inside(rSel, s.resetImpl, 0x400) && Inside(rMeta, s.resetImpl, 0x400) &&
             Inside(rSelH, s.resetImpl, 0x400),
         "the reset reads are not in Reset_Impl"},
        {Inside(gCtl, s.getCtrl, 0x100), "the controller read is not in GetController"},
        {Inside(cPrev, s.copyHier, 0x1000) && Inside(cByT, s.copyHier, 0x1000) && Inside(cName, s.copyHier, 0x1000) &&
             Inside(cElF, s.copyHier, 0x1000),
         "the CopyHierarchy field reads are not in CopyHierarchy"},
        {Inside(cs, exIn, 0x1000), "the init check is not in UControlRig::Execute"},
        {Inside(imRem, s.import, 0x2000) && Inside(iSkel, s.import, 0x2000) && Inside(iInfo, s.import, 0x2000) &&
             Inside(iPose, s.import, 0x2000) && Inside(iResetPose, s.import, 0x200),
         "the skeleton/ResetPose reads are not in ImportBones"},
        {Inside(rpMulti, resetPoseFn, 0x800) && Inside(rpCtrl, resetPoseFn, 0x800) && Inside(rpShape, resetPoseFn, 0x800) &&
             Inside(rpEuler, resetPoseFn, 0x800) && Inside(rpTrans, resetPoseFn, 0x800),
         "the ResetPoseToInitial element offsets are not in ResetPoseToInitial"},
        {Inside(spPat, singleParentCopyFn, 0x100) && Inside(tcDirty, transformCopyFn, 0x200) && Inside(bcMeta, baseCopyFn, 0x80),
         "the FRig*Element::CopyFrom reads are not in the verified CopyFrom call chain"}};
    for (const auto& w : where)
        if (!w.ok) {
            s.missing = "a cross-check";
            snprintf(s.detail, sizeof s.detail, "%s", w.what);
            return s;
        }
    // every member offset this code reads, from the game's code
    const struct {
        uint32_t got, want;
        const char* what;
    } pins[] = {{D32(cb + 0x15), kNodeRig, "anim node: ControlRig"},
                {D32(cb + 0x24), kRigHier, "rig: DynamicHierarchy"},
                {D32(exIn + 0x10), kRigNeedsInit, "rig: bRequiresInitExecution"},
                {D8(rHead + 0x07), kHierTopo, "hierarchy: TopologyVersion (Reset_Impl)"},
                {D8(incT + 0x03), kHierTopo, "hierarchy: TopologyVersion (IncrementTopologyVersion)"},
                {D8(rSelH + 0x0F), kHierTopo, "hierarchy: TopologyVersion (Reset_Impl loop)"},
                {D8(rHead + 0x21), kHierElems, "hierarchy: Elements (Reset_Impl)"},
                {D8(rHead + 0x15), kHierNum, "hierarchy: Elements num (Reset_Impl)"},
                {D8(imRem + 0x0F), kHierElems, "hierarchy: Elements (ImportBones)"},
                {D8(imRem + 0x06), kHierNum, "hierarchy: Elements num (ImportBones)"},
                {D32(cByT + 0x03), kHierByType, "hierarchy: ElementsByType (src)"},
                {D32(cByT + 0x0D), kHierByType, "hierarchy: ElementsByType (dst)"},
                {D32(rSel + 0x03) + 8, kHierSelNum, "hierarchy: OrderedSelection num"},
                {D32(gCtl + 0x13), kHierCtrl, "hierarchy: controller"},
                {D32(cPrev + 0x03) + 8, kHierPrevNames, "hierarchy: PreviousNameMap num"},
                {D32(rSelH + 0x03), kHierForSelection, "hierarchy: HierarchyForSelection"},
                {D32(rMeta + 0x0C), kHierMetaMap, "hierarchy: MetadataMap"},
                {D32(nBrk + 0x03), kHierNotifyBracket, "hierarchy: NotificationBracketCount"},
                {D32(nQue + 0x03), kHierNotifyTail, "hierarchy: NotificationQueue.Tail"},
                {D8(nEvt + 0x03), kHierListeners, "hierarchy: ModifiedEvent"},
                {D8(nQue + 0x16), kHierListeners, "hierarchy: ModifiedEvent (Notify queue)"},
                {D8(nEvt + 0x11), kHierDynNum, "hierarchy: ModifiedEventDynamic num"},
                {D8(head + ParsePattern(kRemoveHeadPat).size() - 1), kCtrlWeakHier, "controller: Hierarchy"},
                {D8(tail + 0x03), kCtrlSuspend, "controller: bSuspendAllNotifications"},
                {D32(dHead + 0x14), kElemOwned, "element: OwnedInstances"},
                {D8(dHead + 0x24), kElemType, "element: type"},
                {D8(cName + 0x04), kElemType, "element: Key (CopyHierarchy)"},
                {D8(cName + 0x14), kElemName + 4, "element: Key.Name hi (CopyHierarchy)"},
                {D8(cName + 0x11), kElemCachedName, "element: CachedNameString (CopyHierarchy)"},
                {D8(cElF + 0x0F), kElemIndex, "element: Index"},
                {D8(cElF + 0x02), kElemSubIndex, "element: SubIndex"},
                {D8(bcMeta + 0x03), kElemMetaData, "element: MetadataStorage"},
                {D8(bcMeta + 0x0A), kElemMetaNum, "element: MetadataStorage num"},
                {D32(cElF + 0x15), kElemCreatedAt, "element: CreatedAtInstructionIndex"},
                {D32(cElF + 0x34), kElemSelected, "element: bSelected"},
                {D32(rpTrans + 0x17), kElemPoseCur, "transform: Pose.Current"},
                {D32(rpTrans + 0x0D), kElemPoseInit, "transform: Pose.Initial"},
                {D32(tcDirty + 0x2D), kElemDirtyInline, "transform: ElementsToDirty inline"},
                {D32(tcDirty + 0x26), kElemDirtySec, "transform: ElementsToDirty secondary"},
                {D32(tcDirty + 0x03), kElemDirtyNum, "transform: ElementsToDirty num"},
                {D32(spPat + 0x15), kSingleParent, "single-parent: ParentElement"},
                {D32(boneCp + 0x13), kBoneType, "bone: BoneType"},
                {D32(rpMulti + 0x10), kMultiParentsInline, "multi-parent: ParentConstraints inline"},
                {D32(rpMulti + 0x09), kMultiParentsSec, "multi-parent: ParentConstraints secondary"},
                {D32(rpMulti + 0x1E), kMultiParentsNum, "multi-parent: ParentConstraints num"},
                {D32(ctrlCp + 0x1B), kCtrlSettings, "control: Settings"},
                {D32(rpCtrl + 0x17), kCtrlOffCur, "control: Offset.Current"},
                {D32(rpCtrl + 0x0D), kCtrlOffInit, "control: Offset.Initial"},
                {D32(rpShape + 0x16), kCtrlShapeCur, "control: Shape.Current"},
                {D32(rpShape + 0x03), kCtrlShapeInit, "control: Shape.Initial"},
                {D32(rpEuler + 0x16), kCtrlEulerCur, "control: PreferredEulerAngles.Current"},
                {D32(rpEuler + 0x0F), kCtrlEulerInit, "control: PreferredEulerAngles.Initial"},
                {D8(iSkel + 0x03), kSkelInfoNum, "skeleton: FinalRefBoneInfo num"},
                {D8(iInfo + 0x03), kSkelInfo, "skeleton: FinalRefBoneInfo"},
                {D8(iPose + 0x06), kSkelPose, "skeleton: FinalRefBonePose"}};
    for (const auto& p : pins)
        if (p.got != p.want) {
            s.missing = "the member offsets this code reads";
            snprintf(s.detail, sizeof s.detail, "%s at +0x%X, expected +0x%X", p.what, p.got, p.want);
            return s;
        }
    return s;
}

}  // namespace


void SetRigImportTemplate(int mode)
{
    const int want = mode == 2 ? 2 : (mode ? 1 : 0);
    if (!g_installed && !g_testing) return;
    if (want && g_capHit.load()) {
        static bool s_said = false;
        if (!s_said) {
            s_said = true;
            Log("[rigtmpl] RigImportTemplate %d: stays off for this session (the kept-block limit was reached)", want);
        }
        return;
    }
    const int old = g_tmplMode.exchange(want);
    if (old != want && !g_testing)
        Log("[rigtmpl] RigImportTemplate %d (%s)", want,
            want == 1 ? "empty-start and exact non-empty pre-state bone imports copy a stored, identical import"
            : want == 2 ? "verify: the game's import runs, a template copy is compared with it"
                        : "the game's import runs; the guard stays");
}

bool RigImportTemplateDiscover(const GameModule& game, const char** missing, const char** detail)
{
    static Sites s;  // the detail text outlives the call
    s = Discover(game);
    if (missing) *missing = s.missing;
    if (detail) *detail = s.detail;
    return !s.missing;
}

bool InstallRigImportTemplate(bool beforeGameCode)
{
    if (g_installed) return true;
    if (!beforeGameCode) {
        Log("[rigtmpl] RigImportTemplate: only installed while the game starts (loaded late here), not installed");
        return false;
    }
    g_gameThread = GetCurrentThreadId();  // DllMain of the statically imported version.dll runs on the main (= game) thread
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    g_freq = f.QuadPart ? static_cast<uint64_t>(f.QuadPart) : 1;
    const GameModule& game = Game();
    const Sites s = Discover(game);
    if (s.missing) {
        Log("[rigtmpl] RigImportTemplate: %s not found as expected in this game build%s%s: off", s.missing, s.detail[0] ? " - " : "",
            s.detail);
        return false;
    }
    g_copyHier = reinterpret_cast<CopyHierFn>(s.copyHier);
    g_resetImpl = reinterpret_cast<ResetImplFn>(s.resetImpl);
    g_paramsCtor = reinterpret_cast<ParamsCtorFn>(s.paramsCtor);
    g_construct = reinterpret_cast<ConstructFn>(s.construct);
    g_getCtrl = reinterpret_cast<GetCtrlFn>(s.getCtrl);
    g_remove = reinterpret_cast<RemoveFn>(s.remove);
    g_importRet = s.importRet;
    g_objArray = FindObjectArrayFromDtor();
    // the guard first: no copy without it
    g_destroy = reinterpret_cast<DestroyFn>(s.destroy);
    if (!RedirectCall(s.destroySite, reinterpret_cast<void*>(&RemoveDestroyHook))) {
        Log("[rigtmpl] RigImportTemplate: RemoveElement's DestroyElement call could not be guarded: off");
        return false;
    }
    g_guardOn = true;
    uint8_t* const cbTramp = Detour(s.cb, 5, reinterpret_cast<void*>(&CacheBonesHook), "the Control Rig node's CacheBones");
    if (!cbTramp) return false;
    rollback::UnwindReg imUnwind{};
    uint8_t* const imTramp = Detour(s.import, 6, reinterpret_cast<void*>(&ImportHook), "ImportBones", &imUnwind);
    if (!imTramp) {
        FreeOwnCode(cbTramp - 16);
        return false;
    }
    g_origCb = reinterpret_cast<CacheBonesFn>(cbTramp);
    g_origImport = reinterpret_cast<ImportFn>(imTramp);
    const bool chained = s.import[0] == 0xE9;
    uint8_t impJmp[5] = {0xE9}, cbJmp[5] = {0xE9};
    const int32_t impRel = static_cast<int32_t>((imTramp - 16) - (s.import + 5));
    const int32_t cbRel = static_cast<int32_t>((cbTramp - 16) - (s.cb + 5));
    memcpy(impJmp + 1, &impRel, 4);
    memcpy(cbJmp + 1, &cbRel, 4);
    const rollback::PatchSite patchSites[2] = {
        rollback::PatchSite::MakeCode(s.import, impJmp, sizeof impJmp),
        rollback::PatchSite::MakeCode(s.cb, cbJmp, sizeof cbJmp),
    };
    const rollback::RollbackOutcome ro =
        rollback::ApplyPatchTransaction(patchSites, imTramp - 16, imUnwind, /*liveExposed=*/false, "rigtmpl",
                                        rollback::RollbackOps{}, cbTramp - 16);
    if (!ro.applied) {
        if (ro.canClearOriginals) {
            g_origCb = nullptr;
            g_origImport = nullptr;
        }
        Log("[rigtmpl] RigImportTemplate: could not patch");
        return false;
    }
    g_installed = true;
    auto rva = [&](const uint8_t* p) { return static_cast<unsigned>(p - game.base); };
    Log("[rigtmpl] installed: node CacheBones exe+0x%X, ImportBones exe+0x%X%s, CopyHierarchy exe+0x%X; guard: RemoveElement "
        "exe+0x%X's DestroyElement call exe+0x%X -> exe+0x%X (35 patterns, 55 offsets checked; non-empty pre-state enabled)",
        rva(s.cb), rva(s.import), chained ? " (chained)" : "", rva(s.copyHier), rva(s.remove), rva(s.destroySite), rva(s.destroy));
    return true;
}

void LogRigImportTemplateStats()
{
    if (!g_guardOn) return;
    static long long s_last[20] = {-1};
    size_t emptyTemplates = 0, preStateTemplates = 0, preBytesTotal = 0;
    AcquireSRWLockShared(&g_tmplLock);
    for (const Template& t : g_templates) {
        if (t.hasPreState)
            ++preStateTemplates;
        else
            ++emptyTemplates;
    }
    preBytesTotal = g_preBytesTotal;
    ReleaseSRWLockShared(&g_tmplLock);
    const long long preCopies = g_preStateCopies.load(std::memory_order_relaxed);
    const long long preNoInit = g_preStateCopiesNoInit.load(std::memory_order_relaxed);
    const long long preNoInitBones = g_preStateCopiesNoInitBones.load(std::memory_order_relaxed);
    const long long skipNoInit = g_skipNoInit.load(std::memory_order_relaxed);
    const long long skipNoInitEmpty = g_skipNoInitEmpty.load(std::memory_order_relaxed);
    const long long skipNoInitWithBones = g_skipNoInitWithBones.load(std::memory_order_relaxed);
    const long long skipNotEmpty = g_skipNotEmpty.load(std::memory_order_relaxed);
    const long long skipPreMismatch = g_skipPreMismatch.load(std::memory_order_relaxed);
    const long long skipUnsupportedPre = g_skipUnsupportedPre.load(std::memory_order_relaxed);
    const long long verifyOk = g_verifyOk.load(std::memory_order_relaxed);
    const long long verifyDiff = g_verifyDiff.load(std::memory_order_relaxed);
    const long long now[20] = {g_copies.load(),
                               preCopies,
                               g_imports.load(),
                               static_cast<long long>(emptyTemplates),
                               static_cast<long long>(preStateTemplates),
                               static_cast<long long>(g_markCount.load()),
                               g_removesOnCopied.load(),
                               g_blocksKept.load(),
                               g_stockOwnerRemoves.load(),
                               g_listenerMismatch.load(),
                               g_notClean.load(),
                               g_notAltar.load(),
                               g_marksFull.load(),
                               skipNoInit,
                               skipNoInitWithBones,
                               skipNotEmpty,
                               skipPreMismatch,
                               skipUnsupportedPre,
                               verifyOk,
                               verifyDiff};
    if (!memcmp(now, s_last, sizeof now)) return;
    memcpy(s_last, now, sizeof now);
    const int eMax = g_preElemMax.load(std::memory_order_relaxed);
    const int eMin = eMax >= 0 ? g_preElemMin.load(std::memory_order_relaxed) : 0;
    const int bMax = g_preBoneMax.load(std::memory_order_relaxed);
    const int bMin = bMax >= 0 ? g_preBoneMin.load(std::memory_order_relaxed) : 0;
    const uint32_t badMask = g_unsupportedTypeMask.load(std::memory_order_relaxed);
    const double toMs = 1000.0 / static_cast<double>(g_freq);
    const long long c = now[0];
    char verifyText[64] = {};
    if (verifyOk || verifyDiff) snprintf(verifyText, sizeof verifyText, " | verify ok=%lld diff=%lld", verifyOk, verifyDiff);
    char badMaskText[32] = {};
    if (badMask) snprintf(badMaskText, sizeof badMaskText, " (typeMask=0x%X)", badMask);
    Log("[rigtmpl] emptyCopies %lld (%.3f ms each), preStateCopies %lld (%.3f ms each; noInit %lld, withBones %lld), game imports %lld, "
        "templates %lld empty + %lld preState (%zu KiB), copied hierarchies %lld | removes on copied hierarchies %lld (expect 0), "
        "batch blocks kept %lld (%lld elements), stock batch-owner removes %lld | listener mismatches %lld, not a clean start %lld, "
        "not Altar's call %lld, table full %lld | skips: skipNoInit=%lld (empty %lld, skipNoInitWithBones=%lld), skipNotEmpty=%lld, "
        "skipPreMismatch=%lld, skipUnsupportedPre=%lld%s, preElem=%d..%d, preBone=%d..%d%s%s",
        c, c ? static_cast<double>(g_copyTicks.load()) * toMs / static_cast<double>(c) : 0.0, preCopies,
        preCopies ? static_cast<double>(g_preStateCopyTicks.load()) * toMs / static_cast<double>(preCopies) : 0.0, preNoInit,
        preNoInitBones, now[2], now[3], now[4], preBytesTotal / 1024, now[5], now[6], now[7], g_elemsKept.load(), now[8], now[9], now[10],
        now[11], now[12], skipNoInit, skipNoInitEmpty, skipNoInitWithBones, skipNotEmpty, skipPreMismatch, skipUnsupportedPre,
        badMaskText, eMin, eMax < 0 ? 0 : eMax, bMin, bMax < 0 ? 0 : bMax, verifyText,
        g_capHit.load() ? " (copies off: kept-block limit)" : "");
}

// ---- self-test ----
void RigTmplTestBegin(void* fakeDestroy, void* fakeCopy, size_t maxMarks)
{
    g_testing = true;
    g_gameThread = GetCurrentThreadId();
    AcquireSRWLockExclusive(&g_tmplLock);
    g_templates.clear();
    g_preBytesTotal = 0;
    g_maxTemplates = kMaxTemplates;
    ReleaseSRWLockExclusive(&g_tmplLock);
    AcquireSRWLockExclusive(&g_markLock);
    g_marks.clear();
    g_markCount.store(0);
    ReleaseSRWLockExclusive(&g_markLock);
    for (auto* a : {&g_copies, &g_copyTicks, &g_preStateCopies, &g_preStateCopyTicks, &g_preStateCopiesNoInit,
                    &g_preStateCopiesNoInitBones, &g_imports, &g_importTicks, &g_removesOnCopied, &g_blocksKept, &g_elemsKept,
                    &g_stockOwnerRemoves, &g_listenerMismatch, &g_notClean, &g_notAltar, &g_marksFull, &g_skipNoInit,
                    &g_skipNoInitEmpty, &g_skipNoInitWithBones, &g_skipNotEmpty, &g_skipPreMismatch, &g_skipUnsupportedPre, &g_verifyOk,
                    &g_verifyDiff})
        a->store(0);
    g_unsupportedTypeMask.store(0);
    g_preElemMin.store(INT_MAX);
    g_preElemMax.store(-1);
    g_preBoneMin.store(INT_MAX);
    g_preBoneMax.store(-1);
    g_capHit.store(false);
    g_destroy = reinterpret_cast<DestroyFn>(fakeDestroy);
    g_copyHier = reinterpret_cast<CopyHierFn>(fakeCopy);
    g_testNewHier = nullptr;
    g_verifyScratch = nullptr;
    g_maxMarks = maxMarks;
    g_tmplMode.store(1);
}
void RigTmplTestEnd()
{
    RigTmplTestBegin(nullptr, nullptr, 65536);
    g_tmplMode.store(0);
    g_testing = false;
}
void RigTmplTestDestroy(uint8_t* hier, uint8_t** pElem) { RemoveDestroyHook(hier, pElem); }
bool RigTmplTestCopy(uint8_t* hier, uint8_t* tmpl) { return TryCopy(hier, tmpl, false); }
void RigTmplTestNewImport(const uint8_t* hier) { Unmark(hier); }
RigTmplTestCounts RigTmplTestGet()
{
    RigTmplTestCounts c;
    c.removesOnCopied = g_removesOnCopied.load();
    c.blocksKept = g_blocksKept.load();
    c.elemsKept = g_elemsKept.load();
    c.stockOwnerRemoves = g_stockOwnerRemoves.load();
    c.copies = g_copies.load();
    c.marksFull = g_marksFull.load();
    c.mode = g_tmplMode.load();
    c.marks = g_markCount.load();
    return c;
}

uint64_t* RigTmplTestCallImport(uint8_t* rig, uint8_t* ctrl, uint64_t* ret, const uint8_t* skel, const uint64_t* ns, int replace,
                                int removeObsolete, int select, int undo, void* fakeOrigImport)
{
    const ImportFn savedOrig = g_origImport;
    uint8_t* const savedRig = t_cbRig;
    const int savedDepth = t_cbDepth;
    g_origImport = reinterpret_cast<ImportFn>(fakeOrigImport);
    t_cbRig = rig;
    t_cbDepth = rig ? 1 : 0;
    uint64_t* const r = ImportHook(ctrl, ret, skel, ns, replace, removeObsolete, select, undo);
    t_cbDepth = savedDepth;
    t_cbRig = savedRig;
    g_origImport = savedOrig;
    return r;
}

void RigTmplTestGetPreCounts(long long outCounts[3], int outRange[4])
{
    outCounts[0] = g_skipNoInit.load(std::memory_order_relaxed);
    outCounts[1] = g_skipNoInitEmpty.load(std::memory_order_relaxed);
    outCounts[2] = g_skipNotEmpty.load(std::memory_order_relaxed);
    const int eMax = g_preElemMax.load(std::memory_order_relaxed);
    const int bMax = g_preBoneMax.load(std::memory_order_relaxed);
    outRange[0] = eMax >= 0 ? g_preElemMin.load(std::memory_order_relaxed) : 0;
    outRange[1] = eMax >= 0 ? eMax : 0;
    outRange[2] = bMax >= 0 ? g_preBoneMin.load(std::memory_order_relaxed) : 0;
    outRange[3] = bMax >= 0 ? bMax : 0;
}

void RigTmplTestSetFactory(uint8_t* (*fakeNewHier)(const void*), size_t maxTemplates)
{
    g_testNewHier = fakeNewHier;
    AcquireSRWLockExclusive(&g_tmplLock);
    g_maxTemplates = maxTemplates ? maxTemplates : kMaxTemplates;
    ReleaseSRWLockExclusive(&g_tmplLock);
}

void RigTmplTestGetPreStateStats(long long out[13])
{
    size_t emptyTmpl = 0, preTmpl = 0;
    AcquireSRWLockShared(&g_tmplLock);
    for (const Template& t : g_templates) {
        if (t.hasPreState)
            ++preTmpl;
        else
            ++emptyTmpl;
    }
    ReleaseSRWLockShared(&g_tmplLock);
    out[0] = g_copies.load(std::memory_order_relaxed);
    out[1] = g_preStateCopies.load(std::memory_order_relaxed);
    out[2] = static_cast<long long>(emptyTmpl);
    out[3] = static_cast<long long>(preTmpl);
    out[4] = g_imports.load(std::memory_order_relaxed);
    out[5] = g_skipNoInitWithBones.load(std::memory_order_relaxed);
    out[6] = g_skipPreMismatch.load(std::memory_order_relaxed);
    out[7] = g_skipUnsupportedPre.load(std::memory_order_relaxed);
    out[8] = g_skipNotEmpty.load(std::memory_order_relaxed);
    out[9] = g_listenerMismatch.load(std::memory_order_relaxed);
    out[10] = g_verifyOk.load(std::memory_order_relaxed);
    out[11] = g_verifyDiff.load(std::memory_order_relaxed);
    out[12] = g_preStateCopiesNoInit.load(std::memory_order_relaxed);
}

bool RigTmplTestSerializeFull(const uint8_t* hier, std::vector<uint8_t>* outBytes)
{
    if (!hier || !outBytes) return false;
    size_t len = 0;
    if (!SerializeHierarchyState(hier, t_verifyBufA, &len, nullptr, nullptr, nullptr, true)) return false;
    outBytes->assign(t_verifyBufA.data(), t_verifyBufA.data() + len);
    return true;
}

namespace {
struct RigRbState {
    bool failProtect = false;
    bool failFlush = false;
    bool failAddFn = false;
    int addFnCalls = 0;
    int freeCalls = 0;
    int writeCalls = 0;
};
RigRbState* g_rigRb = nullptr;
BOOL RigRbProtect(void* a, size_t n, DWORD p, DWORD* o)
{
    if (g_rigRb && g_rigRb->failProtect) return FALSE;
    return VirtualProtect(a, n, p, o);
}
BOOL RigRbFlush(HANDLE h, const void* a, size_t n)
{
    if (g_rigRb && g_rigRb->failFlush) return FALSE;
    return FlushInstructionCache(h, a, n);
}
BOOLEAN RigRbAddFn(PRUNTIME_FUNCTION rf, DWORD cnt, DWORD64 base)
{
    if (g_rigRb) {
        ++g_rigRb->addFnCalls;
        if (g_rigRb->failAddFn) return FALSE;
    }
    return RtlAddFunctionTable(rf, cnt, base);
}
BOOL RigRbFree(void* base)
{
    if (g_rigRb) ++g_rigRb->freeCalls;
    return FreeOwnCode(base);
}
bool RigRbWrite(void* at, std::span<const uint8_t> bytes)
{
    if (g_rigRb) ++g_rigRb->writeCalls;
    return WriteCode(at, bytes);
}
}  // namespace

// Self-test (rollback + x64 unwind + unroot): exercises real Detour, RedirectCall, RtlVirtualUnwind on the moved
// 6-byte ImportBones prologue, and UnrootHierarchy on a synthetic GUObjectArray. Returns nullptr on pass.
const char* RigTmplTestRollbackAndUnwind()
{
    uint8_t* const fakeSite = AllocNearGame(4096);
    if (!fakeSite) return "rigtmpl rollback: AllocNearGame failed";
    static constexpr uint8_t kPro[6] = {0x40, 0x55, 0x53, 0x56, 0x41, 0x54};
    memcpy(fakeSite, kPro, sizeof kPro);
    fakeSite[64] = 0xE8;
    const char* fail = nullptr;

    // 1. RX VirtualProtect failure, FlushInstructionCache failure, and RtlAddFunctionTable failure in Detour
    for (int mode = 0; mode < 3 && !fail; ++mode) {
        RigRbState st{};
        st.failProtect = (mode == 0);
        st.failFlush = (mode == 1);
        st.failAddFn = (mode == 2);
        g_rigRb = &st;
        rollback::RollbackOps ops{};
        ops.protectMem = &RigRbProtect;
        ops.flushCache = &RigRbFlush;
        ops.addFnTable = &RigRbAddFn;
        ops.freeCode = &RigRbFree;
        rollback::UnwindReg uw{};
        uint8_t* const tramp = Detour(fakeSite, 6, reinterpret_cast<void*>(&ImportHook), "self-test rollback", &uw, ops);
        g_rigRb = nullptr;
        if (tramp != nullptr || uw.registered || st.freeCalls != 1)
            fail = "rigtmpl rollback Detour: preparation failure must return null, leave unwind unregistered, and free region";
        else if (mode < 2 && st.addFnCalls != 0)
            fail = "rigtmpl rollback Detour: RX/flush failure must abort BEFORE RtlAddFunctionTable";
    }

    // 2. Real Detour on ImportBones 6-byte prologue + real OS RtlVirtualUnwind at every instruction boundary
    if (!fail) {
        rollback::UnwindReg uw{};
        uint8_t* const tramp = Detour(fakeSite, 6, reinterpret_cast<void*>(&ImportHook), "self-test unwind", &uw);
        if (!tramp || !uw.registered || !uw.table) {
            fail = "rigtmpl unwind: Detour did not register unwind info for 6-byte ImportBones prologue";
        } else {
            uint8_t* const region = tramp - 16;
            static uint64_t stack[32] = {};
            constexpr uint64_t kRet = 0x0000123456789ABCull;
            constexpr uint64_t kRbp = 0x1111222233334444ull, kRbx = 0x2222333344445555ull,
                               kRsi = 0x3333444455556666ull, kR12 = 0x4444555566667777ull;
            struct Step { size_t off; size_t pushes; };
            const Step steps[] = {{0, 0}, {2, 1}, {3, 2}, {4, 3}, {6, 4}, {16, 4}};
            for (const Step& s : steps) {
                memset(stack, 0, sizeof stack);
                stack[10] = kRet;
                stack[9] = kRbp;
                stack[8] = kRbx;
                stack[7] = kRsi;
                stack[6] = kR12;
                DWORD64 imgBase = 0;
                const DWORD64 pc = reinterpret_cast<DWORD64>(tramp + s.off);
                RUNTIME_FUNCTION* const rf = RtlLookupFunctionEntry(pc, &imgBase, nullptr);
                if (!rf || imgBase != reinterpret_cast<DWORD64>(region)) {
                    fail = "rigtmpl unwind: RtlLookupFunctionEntry missed moved prologue";
                    break;
                }
                CONTEXT ctx{};
                ctx.Rip = pc;
                ctx.Rsp = reinterpret_cast<DWORD64>(&stack[10 - s.pushes]);
                void* handler = nullptr;
                DWORD64 est = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, imgBase, pc, rf, &ctx, &handler, &est, nullptr);
                if (ctx.Rip != kRet || ctx.Rsp != reinterpret_cast<DWORD64>(&stack[11])) {
                    fail = "rigtmpl unwind: RtlVirtualUnwind recovered wrong Rip/Rsp";
                    break;
                }
                if ((s.pushes >= 1 && ctx.Rbp != kRbp) || (s.pushes >= 2 && ctx.Rbx != kRbx) ||
                    (s.pushes >= 3 && ctx.Rsi != kRsi) || (s.pushes >= 4 && ctx.R12 != kR12)) {
                    fail = "rigtmpl unwind: RtlVirtualUnwind recovered wrong non-volatile register";
                    break;
                }
            }
            if (RtlDeleteFunctionTable(uw.table) != FALSE) FreeOwnCode(region);
        }
    }

    // 3. RedirectCall RX & flush failures abort before any write and free stub
    for (int mode = 0; mode < 2 && !fail; ++mode) {
        RigRbState st{};
        st.failProtect = (mode == 0);
        st.failFlush = (mode == 1);
        g_rigRb = &st;
        rollback::RollbackOps ops{};
        ops.protectMem = &RigRbProtect;
        ops.flushCache = &RigRbFlush;
        ops.freeCode = &RigRbFree;
        ops.writeCode = &RigRbWrite;
        const bool ok = RedirectCall(fakeSite + 64, reinterpret_cast<void*>(&RemoveDestroyHook), ops);
        g_rigRb = nullptr;
        if (ok || st.writeCalls != 0 || st.freeCalls != 1)
            fail = "rigtmpl rollback RedirectCall: RX/flush failure must abort before write and free stub";
    }

    // 4. Unroot helper clears EInternalObjectFlags::RootSet (1<<30) cleanly on matching GUObjectArray slot
    if (!fail) {
        alignas(16) uint8_t fakeObj[0x40] = {};
        alignas(16) uint8_t fakeChunk[kItemSize * 4] = {};
        uint8_t* chunks[1] = {fakeChunk};
        alignas(16) uint8_t fakeArr[0x40] = {};
        const int32_t objIdx = 2, numElems = 4;
        memcpy(fakeObj + kObjIndex, &objIdx, 4);
        uint8_t* const objPtr = fakeObj;
        const int32_t initFlags = kItemRootSet | 0x15;
        memcpy(fakeChunk + objIdx * kItemSize, &objPtr, 8);
        memcpy(fakeChunk + objIdx * kItemSize + kItemFlags, &initFlags, 4);
        uint8_t** const chunksPtr = chunks;
        memcpy(fakeArr + kArrayChunks, &chunksPtr, 8);
        memcpy(fakeArr + kArrayNum, &numElems, 4);
        uint8_t* const savedArr = g_objArray;
        g_objArray = fakeArr;
        UnrootHierarchy(fakeObj);
        g_objArray = savedArr;
        int32_t afterFlags = 0;
        memcpy(&afterFlags, fakeChunk + objIdx * kItemSize + kItemFlags, 4);
        if ((afterFlags & kItemRootSet) != 0 || (afterFlags & 0x15) != 0x15)
            fail = "rigtmpl unroot: failed to clear only EInternalObjectFlags::RootSet";
    }

    FreeOwnCode(fakeSite);
    return fail;
}

}  // namespace opf
