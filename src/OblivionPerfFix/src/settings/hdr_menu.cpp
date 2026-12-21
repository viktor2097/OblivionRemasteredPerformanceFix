// HdrMenuRows, DlssRayReconstruction, and HudAspectRow (all off by default): injects menu sections/rows into
// the PC Graphics settings data tables via UE 5.3 reflection, preserves saved options across launch, applies
// upscaler row lock for DLSS Ray Reconstruction, and pads the non-vignette HUD widgets to a centred aspect box.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "ue_reflect.h"
#include "util.h"

#include <intrin.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>

namespace opf {
namespace {

using ue::NameId;
using util::ReadUnaligned;
using util::WriteUnaligned;

constexpr char kStringToTextExec[] =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 50 33 FF 49 8B F0 48 89 7C 24 20 48 8B DA 48 89 7C 24 28 E8 ?? ?? ?? ?? "
    "48 8B CB 48 39 7B 20 74 ?? 48 8B 53 18 4C 8D 44 24 20 E8 ?? ?? ?? ?? EB ?? 4C 8B 83 88 00 00 00 48 8D 54 24 20 "
    "49 8B 40 18 48 89 83 88 00 00 00 E8 ?? ?? ?? ?? 48 8B 43 20 48 8D 54 24 20 48 85 C0 48 8D 4C 24 30 40 0F 95 C7 "
    "48 03 F8 48 89 7B 20 E8 ?? ?? ?? ?? 0F 10 0E 0F 10 00 0F 11 06 0F 11 08 48 8B 5C 24 38 8B 40 10 89 46 10";
constexpr size_t kExecCall = 0x77, kWrapperCall = 9;
constexpr char kWrapper[] = "40 53 48 83 EC 20 48 8B D9 E8 ?? ?? ?? ?? 48 8B C3 48 83 C4 20 5B C3";
constexpr char kFromString[] =
    "48 89 5C 24 18 48 89 6C 24 20 57 48 83 EC 60 33 C0 48 89 74 24 78 48 63 72 08 48 8B F9 89 44 24 70 83 FE 01 7F";
constexpr char kFNameCtor[] =
    "48 89 5C 24 08 57 48 83 EC 30 48 8B D9 48 89 54 24 20 33 C9 41 8B F8 4C 8B D2 44 8B C9 48 85 D2 74 ?? 0F B7 02 "
    "66 85 C0 74 ?? 66 0F 1F 44 00 00 48 83 C2 02 0F B7 C0 44 0B C8 0F B7 02 66 85 C0 75 ?? 41 F7 C1 80 FF FF FF "
    "0F 95 44 24 2C";
constexpr char kMalloc[] =
    "48 89 5C 24 08 57 48 83 EC 20 48 8B F9 8B DA 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 ?? E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? "
    "48 8B 01 44 8B C3 48 8B D7 48 8B 5C 24 30 48 83 C4 20 5F 48 FF 60 28";
constexpr size_t kMallocG1 = 15, kMallocG2 = 32;
constexpr char kFree[] =
    "48 85 C9 74 ?? 53 48 83 EC 20 48 8B D9 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 ?? E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? "
    "48 8B 01 48 8B D3 FF 50 48 48 83 C4 20 5B C3";
constexpr size_t kFreeG1 = 13, kFreeG2 = 30;

constexpr char kAddOrUpdateExec[] =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 40 48 8B DA 48 8B F1 33 FF 48 8D 15 ?? ?? ?? ?? 48 8D 4C 24 30 48 89 7C 24 20 "
    "E8 ?? ?? ?? ?? 48 8B 4C 24 20 48 85 C9 74 05 E8 ?? ?? ?? ?? 48 8B CB 48 8B 44 24 30 48 89 44 24 20 8B 44 24 38 89 44 24 28 "
    "8B 44 24 3C 89 44 24 2C 48 89 7B 38 48 89 7B 40 48 39 7B 20 74 10 48 8B 53 18 4C 8D 44 24 20 E8 ?? ?? ?? ?? EB 1C "
    "4C 8B 83 88 00 00 00 48 8D 54 24 20 49 8B 40 18 48 89 83 88 00 00 00 E8 ?? ?? ?? ?? 48 8B 43 38 48 8D 54 24 20 48 85 C0 "
    "48 8B CE 48 0F 45 D0 48 8B 43 20 48 85 C0 40 0F 95 C7 48 03 F8 48 89 7B 20 E8";
constexpr size_t kAddOrUpdateCall = 0xB8, kAddOrUpdateMap = 0x2A;
constexpr char kAddOrUpdate[] =
    "48 89 5C 24 10 48 89 74 24 18 57 48 83 EC 50 48 8B F9 48 8D 4C 24 30 E8 ?? ?? ?? ?? 8B 4C 24 38 48 8D 35 ?? ?? ?? ?? "
    "48 81 C7 ?? ?? ?? ??";
constexpr char kSaveWriter[] =
    "48 89 5C 24 18 48 89 7C 24 20 55 48 8D AC 24 70 FF FF FF 48 81 EC 90 01 00 00 48 8B D9 E8 ?? ?? ?? ?? E8 ?? ?? ?? ?? "
    "48 8B C8 48 8B 10 FF 52 40 48 8B F8 48 85 C0 0F 84";
constexpr char kSaveWriterSlot[] =
    "39 35 ?? ?? ?? ?? 48 8D 4C 24 30 48 8B 07 4C 8D 05 ?? ?? ?? ?? 4C 0F 45 05 ?? ?? ?? ?? 45 33 C9 48 89 4C 24 20 33 D2 "
    "48 8B CF FF 50 28";
constexpr size_t kSaveWriterSlotAt = 0x111, kSaveWriterSlotLoad = 0x15;
constexpr char kSpawnObjectExec[] =
    "48 89 5C 24 08 48 89 74 24 20 57 48 83 EC 20 33 FF 49 8B F0 48 89 7C 24 40 48 8B DA E8 ?? ?? ?? ?? 48 8B CB "
    "48 39 7B 20 74 10 48 8B 53 18 4C 8D 44 24 40 E8 ?? ?? ?? ?? EB 1C 4C 8B 83 88 00 00 00 48 8D 54 24 40 49 8B 40 18 "
    "48 89 83 88 00 00 00 E8 ?? ?? ?? ?? 48 89 7C 24 38 E8 ?? ?? ?? ?? 48 8B CB 48 39 7B 20 74 10 48 8B 53 18 4C 8D 44 24 38 "
    "E8 ?? ?? ?? ?? EB 1C 4C 8B 83 88 00 00 00 48 8D 54 24 38 49 8B 40 18 48 89 83 88 00 00 00 E8 ?? ?? ?? ?? 48 8B 43 20 "
    "48 8B 54 24 38 48 85 C0 48 8B 4C 24 40 40 0F 95 C7 48 03 F8 48 89 7B 20 E8 ?? ?? ?? ?? 48 8B 5C 24 30 48 89 06";
constexpr size_t kSpawnObjectCall = 0xB1, kSpawnObjectScan = 0x300;
constexpr wchar_t kNewObjectMessage[] = L"NewObject with empty name";

// UE 5.3 reflection offsets (shared constants from ue_reflect.h + struct-specific fields)
constexpr size_t kObjFlags = 0x08;
constexpr size_t kStructPropStruct = 0x70, kArrayPropInner = 0x78, kBoolByteOffset = 0x71, kBoolFieldMask = 0x73;
constexpr size_t kArrayLastNonGc = 0x04, kArrayChunks = 0x10, kArrayNum = 0x24;
constexpr size_t kSoftObjectSize = 0x28, kSoftSubPath = 0x18, kFnReturnOffset = 0xB8;
constexpr uint32_t kChunkItems = 64 * 1024, kRfClassDefaultObject = 0x10, kRfArchetype = 0x20, kScanPerFrame = 16384;

struct Item { uint8_t* object; int32_t flags, clusterRoot, serial, pad; };
struct FStr { wchar_t* data; int32_t num, max; };
struct TArr { uint8_t* data; int32_t num, max; };
struct CmdPair { FStr name, value; };

using SetFn = bool (*)(const CmdPair* pair, bool force);
using AddOrUpdateFn = void (*)(void* settings, const FStr* command);
using SaveWriterFn = void (*)(void* settings);
using SpawnFn = uint8_t* (*)(uint8_t* cls, uint8_t* outer);
using FromStringFn = void* (*)(void* text, const FStr* str);
using FNameFn = NameId* (*)(NameId* out, const wchar_t* name, int findType);
using MallocFn = void* (*)(size_t count, uint32_t alignment);

constexpr int kToggleTemplate = 15, kSliderTemplate = 10, kHdrRows = 5, kResolutionRow = 2, kVSyncRow = 5;
constexpr int32_t kAllPlatforms = 255;
constexpr size_t kMaxStride = 0x400;
constexpr uint8_t kSubNone = 0, kSubResolution = 1, kSubHdrOptions = 6, kSubSdrOptions = 8, kSubVSync = 17;

struct Names {
    NameId arrayProp, structProp, textProp, strProp, intProp, floatProp, enumProp, boolProp, objectProp;
    NameId byteProp, doubleProp, nameProp, classProp, int64Prop, uint32Prop, int8Prop, int16Prop, uint16Prop, uint64Prop;
    NameId weakObjectProp, softObjectProp, softClassProp;
    NameId tableClass, tableName, catClass, catName, gusClass, upName;
    NameId settings, categories, name, description, descImage, descObject, type, subType, platformFlag, stepProps, sliderProps;
    NameId index, defaultIndex, steps, command, consoleCommand, label;
    NameId value, defaultValue, cvar, maxFrac, visFrac, scroll, minValue, maxValue, stepSize, jumpSize;
    NameId hdrOn, hdrNits;
};

struct Layout {
    const uint8_t* rowStruct = nullptr;
    uint32_t settings = 0, stride = 0;
    uint32_t name = 0, description = 0, descImage = 0, descObject = 0, type = 0, subType = 0, platformFlag = 0, steps = 0, slider = 0;
    uint32_t stepIndex = 0, stepDefault = 0, stepArray = 0, cmdStride = 0, cmdCommand = 0;
    const uint8_t* stepStruct = nullptr;
    uint32_t stepLabel = UINT32_MAX;
    uint32_t value = 0, defaultValue = 0, cvar = 0, maxFrac = 0, visFrac = 0, scroll = 0;
    uint32_t scMin = 0, scMax = 0, scStep = 0, scJump = 0;
    uint32_t hdrOn = 0, hdrNits = 0;
    uint8_t hdrOnMask = 0;
    const uint8_t* catStruct = nullptr;
    uint32_t categories = 0, catStride = 0, catName = 0, catSettings = 0;
};

struct State {
    bool found = false, installed = false, failed = false;
    bool hdrWanted = false, rrWanted = false, hudWanted = false, hudFailed = false, rrFailed = false;
    uint8_t* hudPatched = nullptr;
    int32_t hudPatchedIndex = -1;
    int hudPatches = 0;
    Layout hudLayout, rrLayout;
    FromStringFn fromString = nullptr;
    FNameFn fname = nullptr;
    MallocFn malloc = nullptr;
    SetFn set = nullptr;
    AddOrUpdateFn addOrUpdate = nullptr;
    SaveWriterFn saveWriter = nullptr;
    SpawnFn spawn = nullptr;
    const FStr* saveSlot = nullptr;
    uint8_t *fromStringAt = nullptr, *fnameAt = nullptr, *mallocAt = nullptr, *freeAt = nullptr, *gmalloc = nullptr, *objectArray = nullptr;
    bool namesReady = false, firstPass = false;
    Names n;
    uint32_t cursor = 0, frames = 0, syncAt = 0;
    uint8_t *table = nullptr, *catTable = nullptr, *gus = nullptr, *patched = nullptr, *hdrTable = nullptr, *upTable = nullptr, *rrPatched = nullptr;
    int32_t patchedIndex = -1, rrPatchedIndex = -1, syncNits = 0;
    int patches = 0, rrPatches = 0, keepCount = 0;
    std::string save;
    std::atomic<bool> saveRead{false}, keepWaiting{false}, gameWrote{false};
    std::wstring savePath;
    uint64_t saveTime = 0, keepSinceMs = 0;
    uint8_t* keepGus = nullptr;
    struct KeepItem { const char* const* keys; size_t count; const char* what; } keepItems[3] = {};
    bool syncOff = false;
} s;

bool Fail(const char* why) { Log("[hdrmenu] %s: HdrMenuRows not installed", why); return false; }
void Disable(const char* why) { Log("[hdrmenu] %s: HdrMenuRows disabled, nothing written", why); s.failed = true; }
template <class T> T At(const uint8_t* p, size_t off) { return ReadUnaligned<T>(p + off); }
uint8_t* Ptr(const uint8_t* p, size_t off) { return At<uint8_t*>(p, off); }

NameId MakeName(const wchar_t* text)
{
    NameId id{};
    s.fname(&id, text, 0);
    return id;
}

bool MakeNames()
{
    Names& n = s.n;
    struct { NameId* id; const wchar_t* text; } all[] = {
        {&n.arrayProp, L"ArrayProperty"}, {&n.structProp, L"StructProperty"}, {&n.textProp, L"TextProperty"},
        {&n.strProp, L"StrProperty"}, {&n.intProp, L"IntProperty"}, {&n.floatProp, L"FloatProperty"},
        {&n.enumProp, L"EnumProperty"}, {&n.boolProp, L"BoolProperty"}, {&n.objectProp, L"ObjectProperty"},
        {&n.byteProp, L"ByteProperty"}, {&n.doubleProp, L"DoubleProperty"}, {&n.nameProp, L"NameProperty"},
        {&n.classProp, L"ClassProperty"}, {&n.int64Prop, L"Int64Property"}, {&n.uint32Prop, L"UInt32Property"},
        {&n.int8Prop, L"Int8Property"}, {&n.int16Prop, L"Int16Property"}, {&n.uint16Prop, L"UInt16Property"},
        {&n.uint64Prop, L"UInt64Property"}, {&n.weakObjectProp, L"WeakObjectProperty"},
        {&n.softObjectProp, L"SoftObjectProperty"}, {&n.softClassProp, L"SoftClassProperty"},
        {&n.tableClass, L"VModernSettingTable"}, {&n.tableName, L"DT_Modern_Settings_GraphicsGeneral"},
        {&n.catClass, L"VModernSettingCategoryTable"}, {&n.catName, L"DT_Modern_Setting_GraphicsTable"},
        {&n.gusClass, L"AltarGameUserSetting"}, {&n.upName, L"DT_Modern_Settings_GraphicsUpscaler"},
        {&n.settings, L"Settings"}, {&n.categories, L"Categories"}, {&n.name, L"Name"}, {&n.description, L"Description"},
        {&n.descImage, L"DescriptionImage"}, {&n.descObject, L"DescriptionObject"},
        {&n.type, L"Type"}, {&n.subType, L"SubType"}, {&n.platformFlag, L"PlatformFlag"}, {&n.stepProps, L"StepProperties"},
        {&n.sliderProps, L"SliderProperties"}, {&n.index, L"Index"}, {&n.defaultIndex, L"DefaultIndex"}, {&n.steps, L"Steps"},
        {&n.command, L"Command"}, {&n.consoleCommand, L"ConsoleCommand"}, {&n.label, L"Label"}, {&n.value, L"Value"},
        {&n.defaultValue, L"DefaultValue"}, {&n.cvar, L"CVAR"}, {&n.maxFrac, L"MaximumFractionalDigits"},
        {&n.visFrac, L"VisualMaximumLabelFractionalDigits"}, {&n.scroll, L"ScrollbarValueProperties"},
        {&n.minValue, L"MinValue"}, {&n.maxValue, L"MaxValue"}, {&n.stepSize, L"StepSize"}, {&n.jumpSize, L"JumpSize"},
        {&n.hdrOn, L"bUseHDRDisplayOutput"}, {&n.hdrNits, L"HDRDisplayOutputNits"},
    };
    for (auto& e : all) {
        *e.id = MakeName(e.text);
        if (!e.id->valid()) return false;
    }
    return true;
}

NameId ObjName(const uint8_t* obj) { return At<NameId>(obj, ue::kObjName); }
NameId ClassName(const uint8_t* obj) { const uint8_t* c = Ptr(obj, ue::kObjClass); return c ? ObjName(c) : NameId{}; }
NameId FieldClass(const uint8_t* prop) { const uint8_t* fc = Ptr(prop, ue::kFFieldClass); return fc ? At<NameId>(fc, 0) : NameId{}; }

const uint8_t* FindProp(const uint8_t* st, const NameId& name, const NameId& type, uint32_t size, bool super = false)
{
    for (int depth = 0; st && depth < 16; ++depth, st = super ? Ptr(st, ue::kStructSuper) : nullptr) {
        for (const uint8_t* f = Ptr(st, ue::kStructChildProperties); f; f = Ptr(f, ue::kFFieldNext)) {
            if (!(At<NameId>(f, ue::kFFieldName) == name)) continue;
            if (!(FieldClass(f) == type)) return nullptr;
            if (size && At<int32_t>(f, ue::kPropElementSize) != static_cast<int32_t>(size)) return nullptr;
            return f;
        }
    }
    return nullptr;
}

uint32_t Off(const uint8_t* prop) { return static_cast<uint32_t>(At<int32_t>(prop, ue::kPropOffset)); }
uint32_t Size(const uint8_t* prop) { return static_cast<uint32_t>(At<int32_t>(prop, ue::kPropElementSize)); }
const uint8_t* InnerStruct(const uint8_t* structProp) { return Ptr(structProp, kStructPropStruct); }

bool OwnStruct(const uint8_t* st, uint8_t* dst);

bool OwnString(uint8_t* field)
{
    FStr str = ReadUnaligned<FStr>(field);
    if (str.num <= 0 || !str.data) {
        str = {nullptr, 0, 0};
    } else {
        auto* const copy = static_cast<wchar_t*>(s.malloc(static_cast<size_t>(str.num) * sizeof(wchar_t), 0));
        if (!copy) return false;
        memcpy(copy, str.data, static_cast<size_t>(str.num) * sizeof(wchar_t));
        str.data = copy;
        str.max = str.num;
    }
    WriteUnaligned(field, str);
    return true;
}

bool OwnValue(const uint8_t* prop, uint8_t* dst)
{
    const Names& n = s.n;
    const NameId c = FieldClass(prop);
    if (c == n.intProp || c == n.floatProp || c == n.boolProp || c == n.byteProp || c == n.enumProp || c == n.nameProp ||
        c == n.objectProp || c == n.classProp || c == n.doubleProp || c == n.int64Prop || c == n.uint32Prop || c == n.int8Prop ||
        c == n.int16Prop || c == n.uint16Prop || c == n.uint64Prop || c == n.weakObjectProp)
        return true;
    if (c == n.textProp) {
        if (Size(prop) != 0x18) return false;
        if (uint8_t* const controller = Ptr(dst, 8))
            _InterlockedIncrement(reinterpret_cast<volatile long*>(controller + 8));
        return true;
    }
    if (c == n.strProp) return Size(prop) == 0x10 && OwnString(dst);
    if (c == n.softObjectProp || c == n.softClassProp) return Size(prop) == kSoftObjectSize && OwnString(dst + kSoftSubPath);
    if (c == n.structProp) return OwnStruct(InnerStruct(prop), dst);
    if (c == n.arrayProp) {
        const uint8_t* const inner = Ptr(prop, kArrayPropInner);
        if (!inner || Size(prop) != 0x10) return false;
        const uint32_t esz = Size(inner);
        TArr a = ReadUnaligned<TArr>(dst);
        if (a.num <= 0 || !a.data) {
            a = {nullptr, 0, 0};
        } else {
            auto* const copy = static_cast<uint8_t*>(s.malloc(static_cast<size_t>(a.num) * esz, 0));
            if (!copy) return false;
            memcpy(copy, a.data, static_cast<size_t>(a.num) * esz);
            for (int32_t i = 0; i < a.num; ++i)
                if (!OwnValue(inner, copy + static_cast<size_t>(i) * esz)) return false;
            a.data = copy;
            a.max = a.num;
        }
        WriteUnaligned(dst, a);
        return true;
    }
    return false;
}

bool OwnStruct(const uint8_t* st, uint8_t* dst)
{
    for (int depth = 0; st && depth < 16; ++depth, st = Ptr(st, ue::kStructSuper)) {
        for (const uint8_t* f = Ptr(st, ue::kStructChildProperties); f; f = Ptr(f, ue::kFFieldNext)) {
            const int32_t dim = At<int32_t>(f, ue::kPropArrayDim);
            if (dim < 1 || dim > 64) return false;
            for (int32_t i = 0; i < dim; ++i)
                if (!OwnValue(f, dst + Off(f) + static_cast<size_t>(i) * Size(f))) {
                    Log("[hdrmenu] a copied row has a property this cannot copy (%u bytes at +0x%X)", Size(f), Off(f));
                    return false;
                }
        }
    }
    return true;
}

bool CopyStruct(const uint8_t* st, uint32_t size, uint8_t* dst, const uint8_t* src)
{
    memcpy(dst, src, size);
    return OwnStruct(st, dst);
}

bool ResolveLayout(const uint8_t* table, const uint8_t* catTable, const uint8_t* gus, Layout& l)
{
    const Names& n = s.n;
    const uint8_t* const settings = FindProp(Ptr(table, ue::kObjClass), n.settings, n.arrayProp, 0x10, true);
    if (!settings) return Log("[hdrmenu] the table class has no Settings array"), false;
    const uint8_t* const inner = Ptr(settings, kArrayPropInner);
    if (!inner || !(FieldClass(inner) == n.structProp)) return Log("[hdrmenu] Settings is not an array of structs"), false;
    l.rowStruct = InnerStruct(inner);
    l.settings = Off(settings);
    l.stride = Size(inner);
    if (!l.rowStruct || l.stride < 0x40 || l.stride > kMaxStride) return Log("[hdrmenu] the row struct's size %u is unexpected", l.stride), false;

    const uint8_t* const row = l.rowStruct;
    const uint8_t *pName = FindProp(row, n.name, n.textProp, 0x18), *pDesc = FindProp(row, n.description, n.textProp, 0x18),
                  *pType = FindProp(row, n.type, n.enumProp, 1), *pFlag = FindProp(row, n.platformFlag, n.intProp, 4),
                  *pSteps = FindProp(row, n.stepProps, n.structProp, 0), *pSlider = FindProp(row, n.sliderProps, n.structProp, 0),
                  *pImage = FindProp(row, n.descImage, n.softObjectProp, kSoftObjectSize), *pObject = FindProp(row, n.descObject, n.classProp, 8),
                  *pSubType = FindProp(row, n.subType, n.enumProp, 1);
    if (!pName || !pDesc || !pType || !pFlag || !pSteps || !pSlider || !pImage || !pObject || !pSubType)
        return Log("[hdrmenu] a row field is missing or of another type"), false;
    l.name = Off(pName); l.description = Off(pDesc); l.type = Off(pType); l.subType = Off(pSubType); l.platformFlag = Off(pFlag);
    l.descImage = Off(pImage); l.descObject = Off(pObject); l.steps = Off(pSteps); l.slider = Off(pSlider);

    const uint8_t* const steps = InnerStruct(pSteps);
    const uint8_t *pIndex = FindProp(steps, n.index, n.intProp, 4), *pDefIndex = FindProp(steps, n.defaultIndex, n.intProp, 4),
                  *pArray = FindProp(steps, n.steps, n.arrayProp, 0x10);
    if (!pIndex || !pDefIndex || !pArray) return Log("[hdrmenu] a step field is missing or of another type"), false;
    l.stepIndex = Off(pIndex); l.stepDefault = Off(pDefIndex); l.stepArray = Off(pArray);
    const uint8_t* const cmdInner = Ptr(pArray, kArrayPropInner);
    if (!cmdInner || !(FieldClass(cmdInner) == n.structProp)) return Log("[hdrmenu] Steps is not an array of structs"), false;
    l.cmdStride = Size(cmdInner);
    l.stepStruct = InnerStruct(cmdInner);
    const uint8_t* const pCommand = FindProp(l.stepStruct, n.command, n.structProp, 0);
    const uint8_t* const pConsole = pCommand ? FindProp(InnerStruct(pCommand), n.consoleCommand, n.strProp, 0x10) : nullptr;
    if (!pConsole || l.cmdStride < 0x20 || l.cmdStride > 0x100) return Log("[hdrmenu] a step's console command is missing"), false;
    l.cmdCommand = Off(pCommand) + Off(pConsole);
    if (const uint8_t* const pLabel = FindProp(l.stepStruct, n.label, n.textProp, 0x18))
        if (Off(pLabel) + 0x18 <= l.cmdStride) l.stepLabel = Off(pLabel);

    const uint8_t* const slider = InnerStruct(pSlider);
    const uint8_t *pValue = FindProp(slider, n.value, n.floatProp, 4), *pDefault = FindProp(slider, n.defaultValue, n.floatProp, 4),
                  *pCvar = FindProp(slider, n.cvar, n.strProp, 0x10), *pFrac = FindProp(slider, n.maxFrac, n.intProp, 4),
                  *pVis = FindProp(slider, n.visFrac, n.intProp, 4), *pScroll = FindProp(slider, n.scroll, n.structProp, 0);
    if (!pValue || !pDefault || !pCvar || !pFrac || !pVis || !pScroll) return Log("[hdrmenu] a slider field is missing or of another type"), false;
    l.value = Off(pValue); l.defaultValue = Off(pDefault); l.cvar = Off(pCvar); l.maxFrac = Off(pFrac); l.visFrac = Off(pVis); l.scroll = Off(pScroll);
    const uint8_t* const scroll = InnerStruct(pScroll);
    const uint8_t *pMin = FindProp(scroll, n.minValue, n.floatProp, 4), *pMax = FindProp(scroll, n.maxValue, n.floatProp, 4),
                  *pStep = FindProp(scroll, n.stepSize, n.floatProp, 4), *pJump = FindProp(scroll, n.jumpSize, n.floatProp, 4);
    if (!pMin || !pMax || !pStep || !pJump) return Log("[hdrmenu] a scroll bar field is missing or of another type"), false;
    l.scMin = Off(pMin); l.scMax = Off(pMax); l.scStep = Off(pStep); l.scJump = Off(pJump);

    const uint32_t ends[] = {l.name + 0x18, l.description + 0x18, l.descImage + kSoftObjectSize, l.descObject + 8, l.type + 1,
                             l.subType + 1, l.platformFlag + 4, l.steps + l.stepArray + 0x10,
                             l.slider + l.scroll + l.scJump + 4, l.slider + l.cvar + 0x10};
    for (uint32_t e : ends)
        if (e > l.stride) return Log("[hdrmenu] a row field lies outside the row (%u > %u)", e, l.stride), false;
    if (l.cmdCommand + 0x10 > l.cmdStride) return Log("[hdrmenu] the console command lies outside its step"), false;

    const uint8_t* const cats = FindProp(Ptr(catTable, ue::kObjClass), n.categories, n.arrayProp, 0x10, true);
    const uint8_t* const catInner = cats ? Ptr(cats, kArrayPropInner) : nullptr;
    if (!catInner || !(FieldClass(catInner) == n.structProp)) return Log("[hdrmenu] the category table has no Categories array of structs"), false;
    l.catStruct = InnerStruct(catInner);
    l.categories = Off(cats);
    l.catStride = Size(catInner);
    const uint8_t *pCatName = FindProp(l.catStruct, n.name, n.textProp, 0x18), *pCatSettings = FindProp(l.catStruct, n.settings, n.objectProp, 8);
    if (!pCatName || !pCatSettings || l.catStride < 0x20 || l.catStride > 0x100) return Log("[hdrmenu] a category field is missing or of another type"), false;
    l.catName = Off(pCatName); l.catSettings = Off(pCatSettings);
    if (l.catName + 0x18 > l.catStride || l.catSettings + 8 > l.catStride) return Log("[hdrmenu] a category field lies outside its row"), false;

    const uint8_t* const gusClass = Ptr(gus, ue::kObjClass);
    const uint8_t *pOn = FindProp(gusClass, n.hdrOn, n.boolProp, 0, true), *pNits = FindProp(gusClass, n.hdrNits, n.intProp, 4, true);
    if (!pOn || !pNits) return Log("[hdrmenu] the settings object's HDR fields are missing"), false;
    l.hdrOn = Off(pOn) + At<uint8_t>(pOn, kBoolByteOffset);
    l.hdrOnMask = At<uint8_t>(pOn, kBoolFieldMask);
    l.hdrNits = Off(pNits);
    if (!l.hdrOnMask) return Log("[hdrmenu] the HDR switch's bit mask is 0"), false;
    return true;
}

void SetText(uint8_t* field, const wchar_t* text)
{
    const auto len = static_cast<int32_t>(wcslen(text)) + 1;
    const FStr str{const_cast<wchar_t*>(text), len, len};
    alignas(8) uint8_t made[0x18] = {};
    s.fromString(made, &str);
    memcpy(field, made, sizeof made);
}

wchar_t* SetString(uint8_t* field, const wchar_t* text)
{
    FStr str = ReadUnaligned<FStr>(field);
    const auto len = static_cast<int32_t>(wcslen(text)) + 1;
    if (!str.data || str.max < len) {
        str.data = static_cast<wchar_t*>(s.malloc(static_cast<size_t>(len) * sizeof(wchar_t), 0));
        if (!str.data) return nullptr;
        str.max = len;
    }
    memcpy(str.data, text, static_cast<size_t>(len) * sizeof(wchar_t));
    str.num = len;
    WriteUnaligned(field, str);
    return str.data;
}

bool StrIs(const uint8_t* field, const wchar_t* text)
{
    const FStr str = ReadUnaligned<FStr>(field);
    return str.data && str.num == static_cast<int32_t>(wcslen(text)) + 1 && wcscmp(str.data, text) == 0;
}

struct SliderSpec {
    const wchar_t *name, *description, *cvar;
    float value, def, mn, mx, step, jump;
    int32_t fractionDigits;
    bool calibrationPicture;
};

void SetSlider(uint8_t* row, const Layout& l, const SliderSpec& v)
{
    SetText(row + l.name, v.name);
    SetText(row + l.description, v.description);
    uint8_t* const sl = row + l.slider;
    SetString(sl + l.cvar, v.cvar);
    WriteUnaligned(sl + l.value, v.value);
    WriteUnaligned(sl + l.defaultValue, v.def);
    WriteUnaligned(sl + l.maxFrac, v.fractionDigits);
    WriteUnaligned(sl + l.visFrac, v.fractionDigits);
    uint8_t* const sc = sl + l.scroll;
    WriteUnaligned(sc + l.scMin, v.mn);
    WriteUnaligned(sc + l.scMax, v.mx);
    WriteUnaligned(sc + l.scStep, v.step);
    WriteUnaligned(sc + l.scJump, v.jump);
    TArr steps = ReadUnaligned<TArr>(row + l.steps + l.stepArray);
    steps.num = 0;
    WriteUnaligned(row + l.steps + l.stepArray, steps);
    WriteUnaligned<int32_t>(row + l.steps + l.stepIndex, 0);
    WriteUnaligned<int32_t>(row + l.steps + l.stepDefault, 0);
    row[l.type] = 2;
    WriteUnaligned(row + l.platformFlag, kAllPlatforms);
    if (!v.calibrationPicture) {
        memset(row + l.descImage, 0, kSoftObjectSize);
        memset(row + l.descObject, 0, 8);
    }
}

uint8_t* FindNativeByName(const char* name, const char* shape)
{
    const GameModule& game = Game();
    const uint8_t* const str = pat::FindAsciiString(game.rdata, name);
    const Section rest{const_cast<uint8_t*>(str ? str + 1 : game.rdata.end), game.rdata.end};
    if (!str || pat::FindAsciiString(rest, name) != nullptr) return nullptr;
    const Pattern pattern = ParsePattern(shape);
    uint8_t* fn = nullptr;
    int pairs = 0;
    for (const Section* sec : {&game.rdata, &game.data}) {
        for (const uint8_t* q = sec->begin; q + 16 <= sec->end; q += 8) {
            if (At<const uint8_t*>(q, 0) != str || !game.text.Contains(Ptr(q, 8)) || !MatchesAtCallable(Ptr(q, 8), pattern, name)) continue;
            fn = Ptr(q, 8);
            ++pairs;
        }
    }
    return pairs == 1 ? fn : nullptr;
}

bool MentionsNewObject(const uint8_t* fn)
{
    const GameModule& game = Game();
    for (const uint8_t* p = fn; p + 7 <= fn + kSpawnObjectScan; ++p) {
        if (p[0] != 0x48 || p[1] != 0x8D || p[2] != 0x15) continue;
        const auto* const str = reinterpret_cast<const wchar_t*>(RipTarget(p, 3, 7));
        if ((game.rdata.Contains(str) || game.data.Contains(str)) &&
            wcsncmp(str, kNewObjectMessage, wcslen(kNewObjectMessage)) == 0)
            return true;
    }
    return false;
}

bool Saved(const std::string& file, const char* name, double* out);
const std::string& SavedFile()
{
    static const std::string kNone;
    return s.saveRead.load(std::memory_order_acquire) ? s.save : kNone;
}

constexpr const char* kSavedKeys[] = {"Altar.GraphicsOptions.HDR", "Altar.GraphicsOptions.HDRWhitePoint", "r.HDR.UI.Luminance",
                                      "r.HDR.Display.MinLuminanceLog10", "r.HDR.Display.MidLuminance"};
constexpr const char* kRrKey = "r.NGX.DLSS.DenoiserMode";
constexpr uint64_t kKeepGiveUpMs = 600000;

int AddSavedOptions(uint8_t* gus, const char* const* keys, size_t count)
{
    int kept = 0;
    wchar_t line[96];
    for (size_t k = 0; k < count; ++k) {
        double d = 0;
        if (!Saved(s.save, keys[k], &d)) continue;
        const int n = swprintf(line, 96, L"%hs %g", keys[k], d);
        if (n <= 0) continue;
        const FStr cmd{line, n + 1, n + 1};
        s.addOrUpdate(gus, &cmd);
        ++kept;
    }
    return kept;
}

bool SlotIsSettings()
{
    const FStr* const slot = s.saveSlot;
    return slot && slot->data && slot->num == 14 && wcscmp(slot->data, L"Save_Settings") == 0;
}

void KeepPendingTick()
{
    if (!s.keepCount) return;
    if (!s.gameWrote.load(std::memory_order_acquire)) {
        if (GetTickCount64() - s.keepSinceMs < kKeepGiveUpMs) return;
        Log("[hdrmenu] the game did not write its settings save within %llu s: saved menu options not kept (nothing written)",
            static_cast<unsigned long long>(kKeepGiveUpMs / 1000));
        s.keepCount = 0;
        s.keepWaiting.store(false, std::memory_order_relaxed);
        return;
    }
    int kept = 0;
    char what[96] = "";
    for (int i = 0; i < s.keepCount; ++i) {
        const int n = AddSavedOptions(s.keepGus, s.keepItems[i].keys, s.keepItems[i].count);
        if (n && strlen(what) + strlen(s.keepItems[i].what) + 4 < sizeof what) {
            if (*what) strcat_s(what, " + ");
            strcat_s(what, s.keepItems[i].what);
        }
        kept += n;
    }
    s.keepCount = 0;
    s.keepWaiting.store(false, std::memory_order_relaxed);
    if (!kept) return;
    s.saveWriter(s.keepGus);
    Log("[hdrmenu] %d saved %s option(s) put back into the saved options and the settings save written, after the game's own "
        "write (the game drops options of rows it does not have yet when it loads the file)", kept, what);
}

void KeepSavedOptions(uint8_t* gus, const char* const* keys, size_t count, const char* what)
{
    if (!s.saveRead.load(std::memory_order_acquire) || s.save.empty() || !s.addOrUpdate || !s.saveWriter) return;
    if (!SlotIsSettings()) {
        Log("[hdrmenu] the settings save's slot name is not \"Save_Settings\": saved %s options not kept", what);
        return;
    }
    bool any = false;
    double d = 0;
    for (size_t k = 0; k < count && !any; ++k) any = Saved(s.save, keys[k], &d);
    if (!any || s.keepCount >= static_cast<int>(sizeof s.keepItems / sizeof *s.keepItems)) return;
    if (s.keepGus && s.keepGus != gus) {
        Log("[hdrmenu] another settings object than the waiting options': saved %s options not kept", what);
        return;
    }
    s.keepGus = gus;
    s.keepItems[s.keepCount++] = {keys, count, what};
    if (!s.keepWaiting.exchange(true, std::memory_order_relaxed)) s.keepSinceMs = GetTickCount64();
    if (!s.gameWrote.load(std::memory_order_acquire))
        Log("[hdrmenu] saved %s options wait until the game has written its settings save itself", what);
    KeepPendingTick();
}

void RunSetter(const wchar_t* name, const wchar_t* value)
{
    const auto n = static_cast<int32_t>(wcslen(name)) + 1, v = static_cast<int32_t>(wcslen(value)) + 1;
    const CmdPair pair{{const_cast<wchar_t*>(name), n, n}, {const_cast<wchar_t*>(value), v, v}};
    s.set(&pair, false);
}

constexpr uint32_t kSyncFrames = 10;

void SyncCvars(bool on, int32_t nits, bool outputOn, int32_t objectNits)
{
    wchar_t v[16];
    const bool nudge = objectNits != nits, offAgain = !on && outputOn;
    swprintf(v, 16, L"%d", nudge ? (nits < 4000 ? nits + 50 : nits - 50) : nits);
    if (on || offAgain) RunSetter(L"Altar.GraphicsOptions.HDR", L"1");
    RunSetter(L"Altar.GraphicsOptions.HDRWhitePoint", v);
    if (nudge || offAgain) {
        s.syncNits = nudge ? nits : 0;
        s.syncOff = offAgain;
        s.syncAt = s.frames + kSyncFrames;
    }
}

void FinishSync()
{
    wchar_t v[16];
    if (s.syncNits) {
        swprintf(v, 16, L"%d", s.syncNits);
        RunSetter(L"Altar.GraphicsOptions.HDRWhitePoint", v);
    }
    if (s.syncOff) RunSetter(L"Altar.GraphicsOptions.HDR", L"0");
    s.syncAt = 0; s.syncNits = 0; s.syncOff = false;
}

std::string ReadSettingsSave()
{
    std::wstring path = GameUserFolder();
    if (!path.empty()) path += L"Saved\\SaveGames\\Save_Settings.sav";
    std::string data;
    if (path.empty()) return data;
    s.savePath = path;
    const HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return data;
    FILETIME written{};
    if (GetFileTime(f, nullptr, nullptr, &written))
        s.saveTime = (static_cast<uint64_t>(written.dwHighDateTime) << 32) | written.dwLowDateTime;
    LARGE_INTEGER size{};
    if (GetFileSizeEx(f, &size) && size.QuadPart > 0 && size.QuadPart < (4 << 20)) {
        data.resize(static_cast<size_t>(size.QuadPart));
        DWORD got = 0;
        if (!ReadFile(f, data.data(), static_cast<DWORD>(data.size()), &got, nullptr) || got != data.size()) data.clear();
    }
    CloseHandle(f);
    return data;
}

bool Saved(const std::string& file, const char* name, double* out)
{
    const auto len = static_cast<int32_t>(strlen(name)) + 1;
    std::string key(reinterpret_cast<const char*>(&len), 4);
    key.append(name, static_cast<size_t>(len));
    const size_t at = file.find(key);
    if (at == std::string::npos || at + key.size() + 4 > file.size()) return false;
    const int32_t n = ReadUnaligned<int32_t>(file.data() + at + key.size());
    if (n < 2 || n > 32 || at + key.size() + 4 + static_cast<size_t>(n) > file.size()) return false;
    const std::string value(file.data() + at + key.size() + 4, static_cast<size_t>(n - 1));
    char* end = nullptr;
    const double d = strtod(value.c_str(), &end);
    if (end == value.c_str() || *end) return false;
    *out = d;
    return true;
}

const Item* ItemOf(int32_t index)
{
    if (index < 0 || index >= At<int32_t>(s.objectArray, kArrayNum)) return nullptr;
    auto** const chunks = reinterpret_cast<Item**>(Ptr(s.objectArray, kArrayChunks));
    Item* const chunk = chunks ? chunks[static_cast<uint32_t>(index) / kChunkItems] : nullptr;
    return chunk ? chunk + static_cast<uint32_t>(index) % kChunkItems : nullptr;
}

bool ValidObj(uint8_t* obj, int32_t index)
{
    const Item* const item = ItemOf(index);
    return item && item->object == obj;
}

int FindCategory(const uint8_t* catTable, const Layout& l, const uint8_t* table, TArr* rows)
{
    *rows = ReadUnaligned<TArr>(catTable + l.categories);
    if (!rows->data || rows->num <= 0 || rows->num > 64) return -1;
    for (int32_t i = 0; i < rows->num; ++i)
        if (Ptr(rows->data + static_cast<size_t>(i) * l.catStride, l.catSettings) == table) return i;
    return -1;
}

int FindStepRow(const TArr& rows, const Layout& l, const wchar_t* const* cmds, int count)
{
    for (int32_t i = 0; i < rows.num; ++i) {
        const uint8_t* const row = rows.data + static_cast<size_t>(i) * l.stride;
        const TArr steps = ReadUnaligned<TArr>(row + l.steps + l.stepArray);
        if (row[l.type] != 1 || steps.num < count || !steps.data) continue;
        bool all = true;
        for (int k = 0; k < count && all; ++k) all = StrIs(steps.data + static_cast<size_t>(k) * l.cmdStride + l.cmdCommand, cmds[k]);
        if (all) return i;
    }
    return -1;
}

void Patch(uint8_t* table, uint8_t* catTable, uint8_t* gus)
{
    Layout l;
    if (!ResolveLayout(table, catTable, gus, l)) return Disable("the settings menu's data differs from build 19115871");
    TArr cats;
    const int general = FindCategory(catTable, l, table, &cats);
    if (general < 0) return Disable("the Graphics categories do not contain the General table");
    if (s.hdrTable && FindCategory(catTable, l, s.hdrTable, &cats) >= 0) {
        s.patched = catTable;
        s.patchedIndex = At<int32_t>(catTable, ue::kObjInternalIndex);
        return;
    }
    const int32_t catIndex = At<int32_t>(catTable, ue::kObjInternalIndex), lastNonGc = At<int32_t>(s.objectArray, kArrayLastNonGc);
    if (catIndex <= lastNonGc) {
        Log("[hdrmenu] the Graphics category table (object %d) is in the never-collected pool (up to %d)", catIndex, lastNonGc);
        return Disable("a new HDR table could not be kept alive by it");
    }
    const TArr rows = ReadUnaligned<TArr>(table + l.settings);
    if (!rows.data || rows.num <= kToggleTemplate || rows.num > 64) return Disable("the General table has fewer rows than expected");
    static const wchar_t* const kSsrCmds[2] = {L"Altar.GraphicsOptions.ScreenSpaceReflection 0", L"Altar.GraphicsOptions.ScreenSpaceReflection 1"};
    int toggleAt = kToggleTemplate, sliderAt = kSliderTemplate;
    for (int32_t i = 0; i < rows.num; ++i) {
        const uint8_t* const r = rows.data + static_cast<size_t>(i) * l.stride;
        if (r[l.type] == 2 && (At<int32_t>(r, l.platformFlag) & 1) && StrIs(r + l.slider + l.cvar, L"Altar.GraphicsOptions.Brightness")) sliderAt = i;
    }
    for (int32_t i = 0; i < rows.num; ++i) {
        const uint8_t* const r = rows.data + static_cast<size_t>(i) * l.stride;
        const TArr st = ReadUnaligned<TArr>(r + l.steps + l.stepArray);
        if (r[l.type] == 1 && (At<int32_t>(r, l.platformFlag) & 1) && st.num == 2 && st.data &&
            StrIs(st.data + l.cmdCommand, kSsrCmds[0]) && StrIs(st.data + l.cmdStride + l.cmdCommand, kSsrCmds[1]))
            toggleAt = i;
    }
    const uint8_t* const toggleTpl = rows.data + static_cast<size_t>(toggleAt) * l.stride;
    uint8_t* const sliderTpl = rows.data + static_cast<size_t>(sliderAt) * l.stride;
    const TArr tplSteps = ReadUnaligned<TArr>(toggleTpl + l.steps + l.stepArray);
    if (toggleTpl[l.type] != 1 || !(At<int32_t>(toggleTpl, l.platformFlag) & 1) || tplSteps.num != 2 || !tplSteps.data ||
        !StrIs(tplSteps.data + l.cmdCommand, kSsrCmds[0]) || !StrIs(tplSteps.data + l.cmdStride + l.cmdCommand, kSsrCmds[1]))
        return Disable("General has no PC Screen Space Reflections row as in build 19115871");
    if (sliderTpl[l.type] != 2 || !(At<int32_t>(sliderTpl, l.platformFlag) & 1) ||
        !StrIs(sliderTpl + l.slider + l.cvar, L"Altar.GraphicsOptions.Brightness"))
        return Disable("General has no Brightness Intensity slider as in build 19115871");

    const bool outputOn = (gus[l.hdrOn] & l.hdrOnMask) != 0;
    bool on = outputOn;
    int32_t nits = At<int32_t>(gus, l.hdrNits);
    constexpr float kPeakDefault = 1000.f, kPaperDefault = 200.f, kBlackDefault = -4.f, kMidDefault = 15.f;
    float paper = kPaperDefault, black = kBlackDefault, mid = kMidDefault;
    double d = 0;
    const std::string& save = SavedFile();
    const bool savedOn = Saved(save, "Altar.GraphicsOptions.HDR", &d);
    if (savedOn) on = d != 0;
    const bool savedNits = Saved(save, "Altar.GraphicsOptions.HDRWhitePoint", &d) && d >= 400 && d <= 4000;
    if (savedNits) nits = static_cast<int32_t>(d);
    if (nits < 400 || nits > 4000) nits = 1000;
    const bool savedPaper = Saved(save, "r.HDR.UI.Luminance", &d) && d >= 80 && d <= 400;
    if (savedPaper) paper = static_cast<float>(d);
    if (Saved(save, "r.HDR.Display.MinLuminanceLog10", &d)) HdrBlackFloorFromSaved(d, &black);
    if (Saved(save, "r.HDR.Display.MidLuminance", &d) && d >= 5 && d <= 50) mid = static_cast<float>(d);

    auto* const hdrRows = static_cast<uint8_t*>(s.malloc(static_cast<size_t>(l.stride) * kHdrRows, 0));
    if (!hdrRows) return Disable("no memory for the HDR rows");
    for (int i = 0; i < kHdrRows; ++i)
        if (!CopyStruct(l.rowStruct, l.stride, hdrRows + static_cast<size_t>(i) * l.stride, i == 0 ? toggleTpl : sliderTpl))
            return Disable("a template row could not be copied");
    SetText(hdrRows + l.name, L"HDR");
    SetText(hdrRows + l.description, L"Toggles HDR output on or off. Requires HDR to be on in Windows display settings.");
    const TArr hdrSteps = ReadUnaligned<TArr>(hdrRows + l.steps + l.stepArray);
    if (!SetString(hdrSteps.data + l.cmdCommand, L"Altar.GraphicsOptions.HDR 0") ||
        !SetString(hdrSteps.data + l.cmdStride + l.cmdCommand, L"Altar.GraphicsOptions.HDR 1"))
        return Disable("no memory for a step's command");
    WriteUnaligned<int32_t>(hdrRows + l.steps + l.stepIndex, on ? 1 : 0);
    WriteUnaligned<int32_t>(hdrRows + l.steps + l.stepDefault, 0);
    WriteUnaligned(hdrRows + l.platformFlag, kAllPlatforms);
    const SliderSpec sliders[kHdrRows - 1] = {
        {L"Peak Brightness", L"Sets the brightest highlight in nits. Match it to your display's peak brightness.",
         L"Altar.GraphicsOptions.HDRWhitePoint", static_cast<float>(nits), kPeakDefault, 400.f, 4000.f, 50.f, 100.f, 0, false},
        {L"Paper White", L"Adjusts the brightness of menus, subtitles and the HUD in nits.", L"r.HDR.UI.Luminance", paper,
         kPaperDefault, 80.f, 400.f, 10.f, 20.f, 0, false},
        {L"Black Floor",
         L"Sets the darkest black. -4 is recommended for OLED, -2 for LED/LCD. From about -6 the darkest shadows turn fully black.",
         L"r.HDR.Display.MinLuminanceLog10", black, kBlackDefault, kHdrBlackFloorMin, kHdrBlackFloorMax, 1.f, 1.f, 0, true},
        {L"Mid-Tone", L"Adjusts the overall brightness of the scene in nits.", L"r.HDR.Display.MidLuminance", mid, kMidDefault, 5.f,
         50.f, 1.f, 5.f, 0, false},
    };
    for (int i = 1; i < kHdrRows; ++i) SetSlider(hdrRows + static_cast<size_t>(i) * l.stride, l, sliders[i - 1]);

    uint8_t* const hdrTable = s.spawn(Ptr(table, ue::kObjClass), catTable);
    if (!hdrTable || Ptr(hdrTable, ue::kObjClass) != Ptr(table, ue::kObjClass)) return Disable("the engine did not create the HDR table");
    WriteUnaligned(hdrTable + l.settings, TArr{hdrRows, kHdrRows, kHdrRows});

    auto* const newCats = static_cast<uint8_t*>(s.malloc(static_cast<size_t>(cats.num + 1) * l.catStride, 0));
    if (!newCats) return Disable("no memory for the categories");
    const size_t head = static_cast<size_t>(general + 1) * l.catStride;
    memcpy(newCats, cats.data, head);
    uint8_t* const hdrCat = newCats + head;
    if (!CopyStruct(l.catStruct, l.catStride, hdrCat, cats.data + static_cast<size_t>(general) * l.catStride))
        return Disable("the General category could not be copied");
    SetText(hdrCat + l.catName, L"HDR");
    WriteUnaligned(hdrCat + l.catSettings, hdrTable);
    memcpy(hdrCat + l.catStride, cats.data + head, static_cast<size_t>(cats.num - general - 1) * l.catStride);
    WriteUnaligned(catTable + l.categories, TArr{newCats, cats.num + 1, cats.num + 1});

    const char* locks = "rows lock with HDR";
    const uint8_t* const resRow = rows.data + static_cast<size_t>(kResolutionRow) * l.stride;
    const uint8_t* const vsyncRow = rows.data + static_cast<size_t>(kVSyncRow) * l.stride;
    if (rows.num > kVSyncRow && resRow[l.subType] == kSubResolution && vsyncRow[l.subType] == kSubVSync &&
        (sliderTpl[l.subType] == kSubNone || sliderTpl[l.subType] == kSubSdrOptions)) {
        for (int i = 1; i < kHdrRows; ++i) hdrRows[static_cast<size_t>(i) * l.stride + l.subType] = kSubHdrOptions;
        hdrRows[l.subType] = kSubNone;
        sliderTpl[l.subType] = kSubSdrOptions;
    } else {
        locks = "rows do not lock (General's sub-types are not build 19115871's)";
    }

    s.hdrTable = hdrTable;
    s.patched = catTable;
    s.patchedIndex = catIndex;
    if (++s.patches == 1) {
        SyncCvars(on, nits, outputOn, At<int32_t>(gus, l.hdrNits));
        if (!savedPaper) RunSetter(L"r.HDR.UI.Luminance", L"200");
        KeepSavedOptions(gus, kSavedKeys, sizeof kSavedKeys / sizeof *kSavedKeys, "HDR");
    }
    Log("[hdrmenu] HDR section made after General (category %d of %d): HDR %s (%s), peak %d nits (%s), paper white %.0f, black "
        "floor %.1f, mid-tone %.0f; %s; table object %d, row stride 0x%X, category stride 0x%X (patch #%d)%s",
        general + 2, cats.num + 1, on ? "On" : "Off", savedOn ? "saved options" : "settings object", nits,
        savedNits ? "saved options" : "settings object", paper, black, mid, locks, At<int32_t>(hdrTable, ue::kObjInternalIndex), l.stride,
        l.catStride, s.patches, s.patches == 1 ? "; HDR variables set to that state" : "");
}

bool StillPatched()
{
    if (!ValidObj(s.patched, s.patchedIndex) || !(ObjName(s.patched) == s.n.catName)) return false;
    const uint8_t* const cats = FindProp(Ptr(s.patched, ue::kObjClass), s.n.categories, s.n.arrayProp, 0x10, true);
    const uint8_t* const catInner = cats ? Ptr(cats, kArrayPropInner) : nullptr;
    const uint8_t* const pCatSettings = catInner ? FindProp(InnerStruct(catInner), s.n.settings, s.n.objectProp, 8) : nullptr;
    if (!pCatSettings) return false;
    Layout l;
    l.categories = Off(cats); l.catStride = Size(catInner); l.catSettings = Off(pCatSettings);
    TArr rows;
    return FindCategory(s.patched, l, s.hdrTable, &rows) >= 0;
}

// --- Ray Reconstruction row ---
constexpr wchar_t kRrName[] = L"DLSS - Ray Reconstruction";
constexpr wchar_t kRrDescription[] = L"Uses AI to improve ray-traced lighting and reflections for a sharper, more stable image.";
constexpr wchar_t kRrOff[] = L"r.NGX.DLSS.DenoiserMode 0", kRrOn[] = L"r.NGX.DLSS.DenoiserMode 1";
constexpr const wchar_t* kFgCmds[3] = {L"Altar.DLSS.FG.Enabled 0", L"Altar.DLSS.FG.Enabled 1", L"Altar.DLSS.FG.Enabled 2"};
constexpr const wchar_t* kRrCmds[2] = {kRrOff, kRrOn};

void DisableRr(const char* why) { Log("[rrrow] %s: DlssRayReconstruction disabled, nothing written", why); s.rrFailed = true; }

void PatchRr(uint8_t* table, uint8_t* catTable, uint8_t* gus)
{
    Layout l;
    if (!ResolveLayout(table, catTable, gus, l)) return DisableRr("the settings menu's data differs from build 19115871");
    const TArr rows = ReadUnaligned<TArr>(table + l.settings);
    if (!rows.data || rows.num <= 0 || rows.num > 64) return DisableRr("the upscaler table's rows are not as expected");
    if (FindStepRow(rows, l, kRrCmds, 2) >= 0) {
        s.rrPatched = table; s.rrPatchedIndex = At<int32_t>(table, ue::kObjInternalIndex); s.rrLayout = l;
        return;
    }
    const int fg = FindStepRow(rows, l, kFgCmds, 3);
    if (fg < 0) return DisableRr("the upscaler table has no \"DLSS - Frame Generation\" row of build 19115871");
    const uint8_t* const fgRow = rows.data + static_cast<size_t>(fg) * l.stride;
    if (!(At<int32_t>(fgRow, l.platformFlag) & 1)) return DisableRr("the Frame Generation row is not a PC row");

    double d = 0;
    const bool saved = Saved(SavedFile(), kRrKey, &d);
    const int32_t idx = saved && d != 0 ? 1 : 0;

    const size_t stride = l.stride, head = static_cast<size_t>(fg + 1) * stride;
    auto* const newRows = static_cast<uint8_t*>(s.malloc(static_cast<size_t>(rows.num + 1) * stride, 0));
    if (!newRows) return DisableRr("no memory for the upscaler rows");
    memcpy(newRows, rows.data, head);
    uint8_t* const rr = newRows + head;
    if (!CopyStruct(l.rowStruct, l.stride, rr, fgRow)) return DisableRr("the Frame Generation row could not be copied");
    memcpy(rr + stride, rows.data + head, static_cast<size_t>(rows.num - fg - 1) * stride);
    SetText(rr + l.name, kRrName);
    SetText(rr + l.description, kRrDescription);
    TArr steps = ReadUnaligned<TArr>(rr + l.steps + l.stepArray);
    if (!SetString(steps.data + l.cmdCommand, kRrOff) || !SetString(steps.data + l.cmdStride + l.cmdCommand, kRrOn))
        return DisableRr("no memory for a step's command");
    steps.num = 2;
    WriteUnaligned(rr + l.steps + l.stepArray, steps);
    WriteUnaligned(rr + l.steps + l.stepIndex, idx);
    WriteUnaligned<int32_t>(rr + l.steps + l.stepDefault, 0);
    WriteUnaligned(table + l.settings, TArr{newRows, rows.num + 1, rows.num + 1});

    s.rrPatched = table; s.rrPatchedIndex = At<int32_t>(table, ue::kObjInternalIndex); s.rrLayout = l;
    if (++s.rrPatches == 1 && saved) {
        RunSetter(L"r.NGX.DLSS.DenoiserMode", idx ? L"1" : L"0");
        KeepSavedOptions(gus, &kRrKey, 1, "Ray Reconstruction");
    }
    Log("[rrrow] \"DLSS - Ray Reconstruction\" made after \"DLSS - Frame Generation\" (row %d of %d): %s (%s); sub-type %u, "
        "platform flag %d as Frame Generation's; table object %d (patch #%d)",
        fg + 2, rows.num + 1, idx ? "On" : "Off", saved ? "saved option" : "no saved option", rr[l.subType],
        At<int32_t>(rr, l.platformFlag), s.rrPatchedIndex, s.rrPatches);
}

bool TableHasStepRow(uint8_t* table, int32_t idx, const NameId& name, const Layout& l, const wchar_t* const* cmds, int count)
{
    if (!ValidObj(table, idx) || !(ObjName(table) == name)) return false;
    const TArr rows = ReadUnaligned<TArr>(table + l.settings);
    return rows.data && rows.num > 0 && rows.num <= 65 && FindStepRow(rows, l, cmds, count) >= 0;
}

constexpr char kLockFn[] =
    "48 89 6C 24 18 48 89 74 24 20 41 56 48 83 EC 30 4C 8B F2 49 8B F0 49 8B D0 48 8B E9 E8 ?? ?? ?? ?? 48 85 C0 "
    "0F 84 ?? ?? ?? ?? 44 0F B6 8D D8 00 00 00 44 3A 08";
constexpr size_t kLockCall = 0x1C;
constexpr char kLockLookup[] = "48 89 5C 24 08 48 89 7C 24 18 55 48 8D AC 24 30 FF FF FF 48 81 EC D0 01 00 00";
constexpr uint8_t kUpscalerDlss = 1;

using LookupFn = const uint8_t* (*)(void* settings, const FStr* cvar);
struct LockState {
    uint8_t *call = nullptr, *stub = nullptr;
    LookupFn original = nullptr;
    std::atomic<uint64_t> answered{0};
} g_lock;

const uint8_t* LockLookupWrapper(void* settings, const FStr* cvar)
{
    const uint8_t* const r = g_lock.original(settings, cvar);
    static const auto keyLen = static_cast<int32_t>(strlen(kRrKey)) + 1;
    if (r || !cvar || !cvar->data || cvar->num != keyLen) return r;
    for (int32_t i = 0; i < cvar->num; ++i)
        if (cvar->data[i] != static_cast<wchar_t>(kRrKey[i])) return r;
    static const uint8_t dlss = kUpscalerDlss;
    g_lock.answered.fetch_add(1, std::memory_order_relaxed);
    return &dlss;
}

bool ApplyRrLock(bool beforeGameCode)
{
    if (g_lock.call) return true;
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kLockFn));
    if (hits.size() != 1) {
        Log("[rrrow] the settings widgets' upscaler lock not found (%zu matches): the row is not greyed with the other DLSS rows", hits.size());
        return false;
    }
    uint8_t* const call = hits[0] + kLockCall;
    uint8_t* const target = pat::FollowCall(call);
    if (!target || !game.text.Contains(target) || !MatchesAt(target, ParsePattern(kLockLookup))) {
        Log("[rrrow] the lock's lookup at exe+0x%llX differs: the row is not greyed with the other DLSS rows",
            static_cast<unsigned long long>(call - game.base));
        return false;
    }
    const auto res = hook::InstallCallRedirect("rrrow", call, &LockLookupWrapper, &g_lock.original, !beforeGameCode);
    if (!res.ok) {
        Log("[rrrow] the lock's call at exe+0x%llX could not be switched%s (%s): the row is not greyed with the other DLSS rows",
            static_cast<unsigned long long>(call - game.base), beforeGameCode ? "" : " while the game runs",
            res.rollback.lostCas ? "concurrent modification" : res.rollback.allRestored ? "rolled back" : "retained");
        return false;
    }
    g_lock.call = call;
    g_lock.stub = res.codePage ? res.codePage : reinterpret_cast<uint8_t*>(&LockLookupWrapper);
    Log("[rrrow] the settings widgets' upscaler lock (exe+0x%llX) looks rows up through the wrapper at exe+0x%llX: the row "
        "is greyed with the other DLSS rows", static_cast<unsigned long long>(hits[0] - game.base),
        static_cast<unsigned long long>(call - game.base));
    return true;
}

// --- HUD aspect row & padding ---
constexpr wchar_t kHudName[] = L"HUD Aspect Ratio";
constexpr wchar_t kHudDescription[] = L"Places the HUD within a 4:3, 16:9, 21:9 or 32:9 area in the middle of the screen. Wide uses the whole screen.";
constexpr const char* kHudKey = "OPF.HudAspect";
constexpr wchar_t kHudVar[] = L"OPF.HudAspect";
constexpr wchar_t kHudHelp[] = L"(OblivionPerfFix HudAspectRow): the HUD's area. 0 = Wide (the whole screen), 1 = 4:3, 2 = 16:9, 3 = 21:9, 4 = 32:9.";
constexpr int kHudSteps = 5;
constexpr const wchar_t* kHudLabels[kHudSteps] = {L"Wide", L"4:3", L"16:9", L"21:9", L"32:9"};
constexpr const wchar_t* kHudCmds[kHudSteps] = {L"OPF.HudAspect 0", L"OPF.HudAspect 1", L"OPF.HudAspect 2", L"OPF.HudAspect 3", L"OPF.HudAspect 4"};
constexpr int32_t kHudValues[kHudSteps] = {0, 1, 2, 3, 4}, kHudWideStep = 0;
constexpr const wchar_t* kShowFpsCmds[2] = {L"Altar.GraphicsOptions.ShowFPS 0", L"Altar.GraphicsOptions.ShowFPS 1"};

bool RegisterHudVar();
void DisableHud(const char* why) { Log("[hudaspect] %s: HudAspectRow disabled, nothing written", why); s.hudFailed = true; }

void PatchHud(uint8_t* table, uint8_t* catTable, uint8_t* gus)
{
    Layout l;
    if (!ResolveLayout(table, catTable, gus, l)) return DisableHud("the settings menu's data differs from build 19115871");
    if (l.stepLabel == UINT32_MAX) return DisableHud("a step has no Label text");
    const TArr rows = ReadUnaligned<TArr>(table + l.settings);
    if (!rows.data || rows.num <= 0 || rows.num > 64) return DisableHud("the General table's rows are not as expected");
    if (FindStepRow(rows, l, kHudCmds, kHudSteps) >= 0) {
        s.hudPatched = table; s.hudPatchedIndex = At<int32_t>(table, ue::kObjInternalIndex); s.hudLayout = l;
        return;
    }
    const int fps = FindStepRow(rows, l, kShowFpsCmds, 2);
    if (fps < 0) return DisableHud("the General table has no \"Show FPS\" row of build 19115871");
    const uint8_t* const fpsRow = rows.data + static_cast<size_t>(fps) * l.stride;
    if (!(At<int32_t>(fpsRow, l.platformFlag) & 1)) return DisableHud("the Show FPS row is not a PC row");
    const TArr fpsSteps = ReadUnaligned<TArr>(fpsRow + l.steps + l.stepArray);
    if (!fpsSteps.data || fpsSteps.num < 1) return DisableHud("the Show FPS row has no steps");

    double d = 0;
    const bool saved = Saved(SavedFile(), kHudKey, &d);
    int32_t idx = kHudWideStep;
    if (saved)
        for (int k = 0; k < kHudSteps; ++k)
            if (kHudValues[k] == static_cast<int32_t>(d)) idx = k;

    auto* const steps = static_cast<uint8_t*>(s.malloc(static_cast<size_t>(kHudSteps) * l.cmdStride, 0));
    if (!steps) return DisableHud("no memory for the steps");
    for (int k = 0; k < kHudSteps; ++k) {
        uint8_t* const st = steps + static_cast<size_t>(k) * l.cmdStride;
        if (!CopyStruct(l.stepStruct, l.cmdStride, st, fpsSteps.data)) return DisableHud("a step could not be copied");
        SetText(st + l.stepLabel, kHudLabels[k]);
        if (!SetString(st + l.cmdCommand, kHudCmds[k])) return DisableHud("no memory for a step's command");
    }
    const size_t stride = l.stride, head = static_cast<size_t>(fps) * stride;
    auto* const newRows = static_cast<uint8_t*>(s.malloc(static_cast<size_t>(rows.num + 1) * stride, 0));
    if (!newRows) return DisableHud("no memory for the General rows");
    memcpy(newRows, rows.data, head);
    uint8_t* const hud = newRows + head;
    if (!CopyStruct(l.rowStruct, l.stride, hud, fpsRow)) return DisableHud("the Show FPS row could not be copied");
    memcpy(hud + stride, rows.data + head, static_cast<size_t>(rows.num - fps) * stride);
    SetText(hud + l.name, kHudName);
    SetText(hud + l.description, kHudDescription);
    WriteUnaligned(hud + l.steps + l.stepArray, TArr{steps, kHudSteps, kHudSteps});
    WriteUnaligned(hud + l.steps + l.stepIndex, idx);
    WriteUnaligned(hud + l.steps + l.stepDefault, kHudWideStep);
    WriteUnaligned(table + l.settings, TArr{newRows, rows.num + 1, rows.num + 1});

    s.hudPatched = table; s.hudPatchedIndex = At<int32_t>(table, ue::kObjInternalIndex); s.hudLayout = l;
    if (++s.hudPatches == 1 && saved) {
        if (!RegisterHudVar())
            Log("[hudaspect] OPF.HudAspect not registered yet: the saved choice shows in the menu but is not applied until picked again");
        wchar_t v[8];
        swprintf(v, 8, L"%d", kHudValues[idx]);
        RunSetter(kHudVar, v);
        KeepSavedOptions(gus, &kHudKey, 1, "HUD aspect");
    }
    Log("[hudaspect] \"HUD Aspect Ratio\" made before \"Show FPS\" (row %d of %d): %ls (%s); table object %d (patch #%d)",
        fps + 1, rows.num + 1, kHudLabels[idx], saved ? "saved option" : "no saved option", s.hudPatchedIndex, s.hudPatches);
}

constexpr char kProcessEvent[] =
    "40 55 56 57 41 54 41 55 41 56 41 57 48 81 EC 10 01 00 00 48 8D 6C 24 30 48 89 9D 38 01 00 00 48 8B 05 ?? ?? ?? ?? "
    "48 33 C5 48 89 85 D0 00 00 00 4D 8B E0 48 8B F2 4C 8B F9 48 85 C9 0F 84 ?? ?? ?? ?? 8B 41 08 A9 00 00 00 60 0F 85 "
    "?? ?? ?? ?? 45 33 F6 F7 82 B0 00 00 00 00 04 00 00";
constexpr int kHudMaxWidgets = 2, kHudMaxParts = 24;
constexpr uint32_t kHudApplyFrames = 30, kCmFind = 0xB8, kCmRegisterInt = 0x18, kCvAsInt = 0x58;
constexpr uint64_t kHudRescanMs = 10000;

using ProcessEventFn = void (*)(void* obj, void* fn, void* parms);
using FindCvarFn = void* (*)(void* manager, const wchar_t* name, bool trackFrequentCalls);
using RegisterIntFn = void* (*)(void* manager, const wchar_t* name, int32_t def, const wchar_t* help, uint32_t flags);
using AsIntFn = int32_t* (*)(void* cvar);

struct HudNames {
    NameId hudClass, vignetteClass, widgetTree, rootWidget, slots, content, padding, setPadding, viewportSize, viewportScale,
        wllDefault, owningPlayer;
};
struct Part { uint8_t* slot = nullptr; int32_t index = -1; float original[4] = {}; };
struct HudState {
    ProcessEventFn processEvent = nullptr;
    bool namesReady = false, registerFailed = false, offsetsReady = false, offsetsFailed = false;
    HudNames n;
    int32_t* value = nullptr;
    uint8_t* huds[kHudMaxWidgets] = {};
    int32_t hudIndex[kHudMaxWidgets] = {}, wllIndex = -1;
    int hudCount = 0, foundCount = 0, partCount = 0;
    uint8_t *wll = nullptr, *fnSetPadding = nullptr, *fnViewportSize = nullptr, *fnViewportScale = nullptr, *fnOwner = nullptr;
    uint32_t treeOff = 0, rootOff = 0, slotsOff = 0, contentOff = 0, paddingOff = 0, cursor = 0;
    uint64_t scanStartMs = 0;
    uint8_t *found[kHudMaxWidgets] = {}, *foundWll = nullptr;
    Part parts[kHudMaxParts];
    float lastPad = -1.f;
    long applied = 0;
} h;

void** VTab(void* obj) { return *static_cast<void***>(obj); }

bool MakeHudNames()
{
    HudNames& n = h.n;
    struct { NameId* id; const wchar_t* text; } all[] = {
        {&n.hudClass, L"WBP_ModernHud_PrimaryLayout_C"}, {&n.vignetteClass, L"WBP_Modern_Hud_Vignette_C"},
        {&n.widgetTree, L"WidgetTree"}, {&n.rootWidget, L"RootWidget"}, {&n.slots, L"Slots"}, {&n.content, L"Content"},
        {&n.padding, L"Padding"}, {&n.setPadding, L"SetPadding"}, {&n.viewportSize, L"GetViewportSize"},
        {&n.viewportScale, L"GetViewportScale"}, {&n.wllDefault, L"Default__WidgetLayoutLibrary"}, {&n.owningPlayer, L"GetOwningPlayer"},
    };
    for (auto& e : all) {
        *e.id = MakeName(e.text);
        if (!e.id->valid()) return false;
    }
    return true;
}

uint8_t* FindFunction(const uint8_t* cls, const NameId& name, uint8_t parms, uint16_t size, uint16_t size2, uint16_t retOff)
{
    for (int depth = 0; cls && depth < 16; ++depth, cls = Ptr(cls, ue::kStructSuper))
        for (uint8_t* f = Ptr(cls, ue::kStructChildren); f; f = Ptr(f, ue::kUFieldNext)) {
            if (!(ObjName(f) == name)) continue;
            if (At<uint8_t>(f, ue::kFuncNumParms) != parms) return nullptr;
            const uint16_t ps = At<uint16_t>(f, ue::kFuncParmsSize);
            if (ps != size && ps != size2) return nullptr;
            if (retOff != 0xFFFF && At<uint16_t>(f, kFnReturnOffset) != retOff) return nullptr;
            return f;
        }
    return nullptr;
}

bool RegisterHudVar()
{
    if (h.value) return true;
    if (h.registerFailed) return false;
    void** const slot = HdrConsoleManager();
    void* const manager = slot ? *slot : nullptr;
    if (!manager) return false;
    void* var = reinterpret_cast<FindCvarFn>(VTab(manager)[kCmFind / 8])(manager, kHudVar, false);
    if (!var) var = reinterpret_cast<RegisterIntFn>(VTab(manager)[kCmRegisterInt / 8])(manager, kHudVar, 0, kHudHelp, 0);
    int32_t* const data = var ? reinterpret_cast<AsIntFn>(VTab(var)[kCvAsInt / 8])(var) : nullptr;
    if (!data) {
        Log("[hudaspect] OPF.HudAspect could not be registered as an int variable: the HUD stays as the game places it");
        h.registerFailed = true;
        return false;
    }
    h.value = data;
    Log("[hudaspect] console variable OPF.HudAspect registered (now %d)", data[0]);
    return true;
}

void HudScan()
{
    const int32_t num = At<int32_t>(s.objectArray, kArrayNum);
    auto** const chunks = reinterpret_cast<Item**>(Ptr(s.objectArray, kArrayChunks));
    if (!chunks || num <= 0) return;
    const uint32_t end = h.cursor + kScanPerFrame < static_cast<uint32_t>(num) ? h.cursor + kScanPerFrame : static_cast<uint32_t>(num);
    for (uint32_t i = h.cursor; i < end; ++i) {
        Item* const chunk = chunks[i / kChunkItems];
        if (!chunk) continue;
        uint8_t* const obj = chunk[i % kChunkItems].object;
        if (!obj || !Ptr(obj, ue::kObjClass)) continue;
        if (ObjName(obj) == h.n.wllDefault) h.foundWll = obj;
        else if (ClassName(obj) == h.n.hudClass && h.foundCount < kHudMaxWidgets &&
                 !(At<uint32_t>(obj, kObjFlags) & (kRfClassDefaultObject | kRfArchetype)))
            h.found[h.foundCount++] = obj;
    }
    h.cursor = end;
    if (h.cursor < static_cast<uint32_t>(num)) return;
    h.cursor = 0;
    h.hudCount = h.foundCount;
    for (int i = 0; i < h.foundCount; ++i) {
        h.huds[i] = h.found[i];
        h.hudIndex[i] = At<int32_t>(h.found[i], ue::kObjInternalIndex);
    }
    if (h.foundWll) { h.wll = h.foundWll; h.wllIndex = At<int32_t>(h.foundWll, ue::kObjInternalIndex); }
    static int passes = 0;
    if (++passes <= 3 || (h.hudCount == 0 && passes <= 20))
        Log("[hudaspect] object search %d: %d HUD widget(s), layout library %s (%d objects)", passes, h.hudCount, h.wll ? "found" : "not found", num);
    h.foundCount = 0;
    h.foundWll = nullptr;
    h.scanStartMs = GetTickCount64();
}

bool HudOffsets(uint8_t* hud)
{
    if (h.offsetsReady) return true;
    if (h.offsetsFailed) return false;
    const uint8_t* const pTree = FindProp(Ptr(hud, ue::kObjClass), h.n.widgetTree, s.n.objectProp, 8, true);
    uint8_t* const tree = pTree ? Ptr(hud, Off(pTree)) : nullptr;
    if (!tree) return false;
    const uint8_t* const pRoot = FindProp(Ptr(tree, ue::kObjClass), h.n.rootWidget, s.n.objectProp, 8, true);
    uint8_t* const root = pRoot ? Ptr(tree, Off(pRoot)) : nullptr;
    if (!root) return false;
    const uint8_t* const pSlots = FindProp(Ptr(root, ue::kObjClass), h.n.slots, s.n.arrayProp, 0x10, true);
    TArr slots{};
    if (pSlots) slots = ReadUnaligned<TArr>(root + Off(pSlots));
    uint8_t* const slot0 = slots.data && slots.num > 0 ? Ptr(slots.data, 0) : nullptr;
    const uint8_t* const pContent = slot0 ? FindProp(Ptr(slot0, ue::kObjClass), h.n.content, s.n.objectProp, 8, true) : nullptr;
    const uint8_t* const pPad = slot0 ? FindProp(Ptr(slot0, ue::kObjClass), h.n.padding, s.n.structProp, 16, true) : nullptr;
    h.fnSetPadding = slot0 ? FindFunction(Ptr(slot0, ue::kObjClass), h.n.setPadding, 1, 16, 16, 0xFFFF) : nullptr;
    h.fnViewportSize = FindFunction(Ptr(h.wll, ue::kObjClass), h.n.viewportSize, 2, 24, 24, 8);
    h.fnViewportScale = FindFunction(Ptr(h.wll, ue::kObjClass), h.n.viewportScale, 2, 12, 16, 8);
    h.fnOwner = FindFunction(Ptr(hud, ue::kObjClass), h.n.owningPlayer, 1, 8, 8, 0);
    if (!pSlots || !pContent || !pPad || !h.fnSetPadding || !h.fnViewportSize || !h.fnViewportScale || !h.fnOwner) {
        Log("[hudaspect] the HUD's parts, their padding or the layout functions are not as in build 19115871 (slots %d, content %d, "
            "padding %d, SetPadding %d, GetViewportSize %d, GetViewportScale %d, GetOwningPlayer %d): the HUD stays as the game places it",
            pSlots != nullptr, pContent != nullptr, pPad != nullptr, h.fnSetPadding != nullptr, h.fnViewportSize != nullptr,
            h.fnViewportScale != nullptr, h.fnOwner != nullptr);
        h.offsetsFailed = true;
        return false;
    }
    h.treeOff = Off(pTree); h.rootOff = Off(pRoot); h.slotsOff = Off(pSlots); h.contentOff = Off(pContent); h.paddingOff = Off(pPad);
    h.offsetsReady = true;
    return true;
}

Part* PartOf(uint8_t* slot)
{
    const int32_t index = At<int32_t>(slot, ue::kObjInternalIndex);
    for (int i = 0; i < h.partCount; ++i)
        if (h.parts[i].slot == slot && h.parts[i].index == index) return &h.parts[i];
    for (int i = 0; i < h.partCount; ++i)
        if (!ValidObj(h.parts[i].slot, h.parts[i].index)) {
            h.parts[i] = {slot, index, {}};
            memcpy(h.parts[i].original, slot + h.paddingOff, sizeof h.parts[i].original);
            return &h.parts[i];
        }
    if (h.partCount >= kHudMaxParts) return nullptr;
    Part& p = h.parts[h.partCount++];
    p = {slot, index, {}};
    memcpy(p.original, slot + h.paddingOff, sizeof p.original);
    return &p;
}

void HudTick()
{
    if (!h.processEvent || h.offsetsFailed) return;
    if (!h.namesReady) {
        if (s.frames % 30 != 0 || !MakeHudNames()) return;
        h.namesReady = true;
    }
    if (!RegisterHudVar()) return;
    bool valid = h.hudCount > 0 && ValidObj(h.wll, h.wllIndex);
    for (int i = 0; valid && i < h.hudCount; ++i) valid = ValidObj(h.huds[i], h.hudIndex[i]);
    if (!valid || GetTickCount64() - h.scanStartMs >= kHudRescanMs || h.cursor != 0) {
        if (!valid) h.hudCount = 0;
        HudScan();
        if (!valid) return;
    }
    if (s.frames % kHudApplyFrames != 0) return;
    const int32_t v = h.value[0];
    static constexpr float kAspects[5] = {0.f, 4.f / 3.f, 16.f / 9.f, 21.f / 9.f, 32.f / 9.f};
    const float aspect = (v >= 0 && v < 5) ? kAspects[v] : 0.f;
    for (int i = 0; i < h.hudCount; ++i) {
        uint8_t* const hud = h.huds[i];
        if (!HudOffsets(hud)) {
            if (h.offsetsFailed) return;
            continue;
        }
        uint8_t* const tree = Ptr(hud, h.treeOff);
        uint8_t* const root = tree ? Ptr(tree, h.rootOff) : nullptr;
        if (!root) continue;
        struct { void* player; } owner{nullptr};
        h.processEvent(hud, h.fnOwner, &owner);
        if (!owner.player) continue;
        struct { void* ctx; double x, y; } size{owner.player, 0, 0};
        struct { void* ctx; float scale, pad; } scale{owner.player, 0, 0};
        h.processEvent(h.wll, h.fnViewportSize, &size);
        h.processEvent(h.wll, h.fnViewportScale, &scale);
        const float pad = HudPadding(static_cast<float>(size.x), static_cast<float>(size.y), scale.scale, aspect);
        if (pad < 0) continue;
        const TArr slots = ReadUnaligned<TArr>(root + h.slotsOff);
        if (!slots.data || slots.num <= 0 || slots.num > kHudMaxParts) continue;
        int changed = 0;
        for (int32_t k = 0; k < slots.num; ++k) {
            uint8_t* const slot = Ptr(slots.data, static_cast<size_t>(k) * 8);
            if (!slot || Ptr(slot, ue::kObjClass) != Ptr(Ptr(slots.data, 0), ue::kObjClass)) continue;
            uint8_t* const content = Ptr(slot, h.contentOff);
            if (!content || ClassName(content) == h.n.vignetteClass) continue;
            Part* const part = PartOf(slot);
            if (!part) continue;
            float want[4] = {part->original[0] + pad, part->original[1], part->original[2] + pad, part->original[3]}, cur[4];
            memcpy(cur, slot + h.paddingOff, sizeof cur);
            bool same = true;
            for (int c = 0; c < 4; ++c) same = same && std::fabs(cur[c] - want[c]) < 0.5f;
            if (same) continue;
            h.processEvent(slot, h.fnSetPadding, want);
            ++changed;
        }
        if (!changed) continue;
        ++h.applied;
        if (h.applied <= 10 || pad != h.lastPad)
            Log("[hudaspect] HUD area %s: %d HUD part(s) padded %.0f each side, the vignette left full screen (viewport %.0fx%.0f at scale %.3f)",
                v == 1 ? "4:3" : v == 2 ? "16:9" : v == 3 ? "21:9" : v == 4 ? "32:9" : "Wide", changed, pad, size.x, size.y, scale.scale);
        h.lastPad = pad;
    }
}

bool RayReconstructionLibrary(std::wstring* where)
{
    wchar_t exe[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        std::wstring root(exe, n);
        for (int up = 0; up < 4 && !root.empty(); ++up)
            root.resize(root.find_last_of(L'\\') == std::wstring::npos ? 0 : root.find_last_of(L'\\'));
        const std::wstring dll = root + L"\\Engine\\Plugins\\Marketplace\\nvidia\\DLSS\\DLSS\\Binaries\\ThirdParty\\Win64\\nvngx_dlssd.dll";
        const DWORD a = GetFileAttributesW(dll.c_str());
        if (a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY)) { *where = dll; return true; }
    }
    return false;
}

constexpr wchar_t kIntRegName[] = L"r.VT.MaxUploadsPerFrame.Streaming";
constexpr char kIntRegister[] =
    "48 8D 15 ?? ?? ?? ?? 45 33 C0 48 89 7C 24 30 C7 44 24 20 60 00 00 00 FF 50 18 48 8D 0D ?? ?? ?? ?? 48 89 05 ?? ?? ?? ?? "
    "48 89 0D ?? ?? ?? ??";

bool IntRegistrationAsExpected()
{
    const GameModule& game = Game();
    int n = 0;
    for (uint8_t* p : FindAll(game.text, ParsePattern(kIntRegister))) {
        const auto* const name = reinterpret_cast<const wchar_t*>(RipTarget(p, 3, 7));
        if (game.rdata.Contains(name) && wcscmp(name, kIntRegName) == 0) ++n;
    }
    return n == 1;
}

}  // namespace

float HudPadding(float w, float hgt, float scale, float aspect)
{
    if (!(w > 0) || !(hgt > 0) || !(scale > 0)) return -1.f;
    if (!(aspect > 0)) return 0.f;
    const float pad = (w / scale - (hgt / scale) * aspect) / 2.f;
    return pad > 0.f ? pad : 0.f;
}

bool HdrBlackFloorFromSaved(double d, float* out)
{
    if (!(d >= kHdrBlackFloorMin && d <= kHdrBlackFloorMax)) return false;
    *out = static_cast<float>(static_cast<int>(d - 0.5));
    return true;
}

std::wstring GameUserFolder()
{
    using GetFolderFn = HRESULT(WINAPI*)(const GUID&, DWORD, HANDLE, PWSTR*);
    using FreeFn = void(WINAPI*)(void*);
    static const GUID kLocalAppData = {0xF1B32785, 0x6FBA, 0x4FCF, {0x9D, 0x55, 0x7B, 0x8E, 0x7F, 0x15, 0x70, 0x91}};
    HMODULE shell = LoadLibraryW(L"shell32.dll");
    HMODULE ole = LoadLibraryW(L"ole32.dll");
    const auto getFolder = shell ? reinterpret_cast<GetFolderFn>(GetProcAddress(shell, "SHGetKnownFolderPath")) : nullptr;
    const auto taskFree = ole ? reinterpret_cast<FreeFn>(GetProcAddress(ole, "CoTaskMemFree")) : nullptr;
    std::wstring path;
    PWSTR docs = nullptr;
    if (getFolder && taskFree && SUCCEEDED(getFolder(kLocalAppData, 0, nullptr, &docs)) && docs)
        path = std::wstring(docs) + L"\\..\\..\\Documents\\My Games\\Oblivion Remastered\\";
    if (docs && taskFree) taskFree(docs);
    return path;
}

uint8_t* FindFNameCtor()
{
    static uint8_t* const found = pat::FindUniqueCallable(Game().text, kFNameCtor, "FName's TCHAR constructor");
    return found;
}

uint8_t* FindProcessEvent()
{
    static uint8_t* const found = pat::FindUniqueCallable(Game().text, kProcessEvent, "UObject::ProcessEvent");
    return found;
}

bool FindHdrMenu(HdrMenuInfoOut* out)
{
    if (!s.found) {
        const GameModule& game = Game();
        uint8_t* impl = nullptr;
        for (uint8_t* e : FindAll(game.text, ParsePattern(kStringToTextExec))) {
            uint8_t* const wrapper = RipTarget(e + kExecCall, 1, 5);
            if (!game.text.Contains(wrapper) || !MatchesAt(wrapper, ParsePattern(kWrapper))) return Fail("Conv_StringToText's wrapper differs");
            uint8_t* const fn = RipTarget(wrapper + kWrapperCall, 1, 5);
            if (impl && fn != impl) return Fail("two FString -> FText exec functions lead to different functions");
            impl = fn;
        }
        if (!impl) return Fail("Conv_StringToText's exec function not found");
        if (!game.text.Contains(impl) || !MatchesAtCallable(impl, ParsePattern(kFromString), "FText::FromString")) return Fail("FText::FromString differs");
        const auto ctors = FindAllCallable(game.text, ParsePattern(kFNameCtor), "FName's TCHAR constructor");
        if (ctors.size() != 1) {
            Log("[hdrmenu] FName's TCHAR constructor: %zu matches", ctors.size());
            return Fail("FName's constructor not found");
        }
        const auto mallocs = FindAllCallable(game.text, ParsePattern(kMalloc), "FMemory::Malloc", kMallocG1);
        const auto frees = FindAllCallable(game.text, ParsePattern(kFree), "FMemory::Free", kFreeG1);
        if (mallocs.empty() || frees.empty()) return Fail("FMemory::Malloc / Free not found");
        uint8_t* const gm = RipTarget(mallocs[0] + kMallocG1, 3, 7);
        for (uint8_t* m : mallocs)
            if (RipTarget(m + kMallocG1, 3, 7) != gm || RipTarget(m + kMallocG2, 3, 7) != gm) return Fail("FMemory::Malloc's GMalloc differs");
        for (uint8_t* f : frees)
            if (RipTarget(f + kFreeG1, 3, 7) != gm || RipTarget(f + kFreeG2, 3, 7) != gm) return Fail("FMemory::Free's GMalloc differs");
        if (!game.data.Contains(gm)) return Fail("GMalloc is not in the game's data");
        uint8_t* const array = FindObjectArrayFromDtor();
        if (!array) return Fail("GUObjectArray not found");
        uint8_t* const setter = AltarCommandSetter();
        if (!setter) return Fail("Altar's command setter not found (FrameRateLimitAtStart's frame generation switch)");
        s.set = reinterpret_cast<SetFn>(setter);

        uint8_t* const exec = FindNativeByName("AddOrUpdateSettingsToSave", kAddOrUpdateExec);
        if (!exec) return Fail("AddOrUpdateSettingsToSave's exec function not found");
        uint8_t* const addOrUpdate = RipTarget(exec + kAddOrUpdateCall, 1, 5);
        if (!game.text.Contains(addOrUpdate) || !MatchesAtCallable(addOrUpdate, ParsePattern(kAddOrUpdate), "AddOrUpdateSettingsToSave", kAddOrUpdateMap) ||
            At<uint32_t>(addOrUpdate, kAddOrUpdateMap) != 0x1C8)
            return Fail("AddOrUpdateSettingsToSave differs (SavedSettings at +0x1C8 expected)");
        uint8_t* writer = nullptr;
        for (uint8_t* w : FindAll(game.text, ParsePattern(kSaveWriter)))
            if (MatchesAt(w + kSaveWriterSlotAt, ParsePattern(kSaveWriterSlot))) {
                if (writer) return Fail("two settings save writers");
                writer = w;
            }
        if (!writer) return Fail("the settings save's writer not found");
        uint8_t* const slot = RipTarget(writer + kSaveWriterSlotAt + kSaveWriterSlotLoad, 4, 8);
        if (RipTarget(writer + kSaveWriterSlotAt, 2, 6) != slot + 8 || !game.data.Contains(slot))
            return Fail("the settings save's slot name differs");
        uint8_t* const spawnExec = FindNativeByName("SpawnObject", kSpawnObjectExec);
        uint8_t* const spawn = spawnExec ? RipTarget(spawnExec + kSpawnObjectCall, 1, 5) : nullptr;
        if (!spawn || !game.text.Contains(spawn) || !MentionsNewObject(spawn)) return Fail("UGameplayStatics::SpawnObject not found");

        s.addOrUpdate = reinterpret_cast<AddOrUpdateFn>(addOrUpdate);
        s.saveWriter = reinterpret_cast<SaveWriterFn>(writer);
        s.saveSlot = reinterpret_cast<const FStr*>(slot);
        s.spawn = reinterpret_cast<SpawnFn>(spawn);
        s.fromStringAt = impl; s.fnameAt = ctors[0]; s.mallocAt = mallocs[0]; s.freeAt = frees[0];
        s.gmalloc = gm; s.objectArray = array;
        s.fromString = reinterpret_cast<FromStringFn>(impl);
        s.fname = reinterpret_cast<FNameFn>(ctors[0]);
        s.malloc = reinterpret_cast<MallocFn>(mallocs[0]);
        s.found = true;
        Log("[hdrmenu] FText::FromString exe+0x%llX, FName(TCHAR*) exe+0x%llX, FMemory::Malloc exe+0x%llX (GMalloc exe+0x%llX), "
            "GUObjectArray exe+0x%llX, SpawnObject exe+0x%llX",
            static_cast<unsigned long long>(impl - game.base), static_cast<unsigned long long>(ctors[0] - game.base),
            static_cast<unsigned long long>(mallocs[0] - game.base), static_cast<unsigned long long>(gm - game.base),
            static_cast<unsigned long long>(array - game.base), static_cast<unsigned long long>(spawn - game.base));
    }
    if (out) {
        out->fromString = s.fromStringAt; out->fnameCtor = s.fnameAt; out->malloc = s.mallocAt; out->free = s.freeAt;
        out->gmalloc = s.gmalloc; out->objectArray = s.objectArray; out->setter = reinterpret_cast<uint8_t*>(s.set);
        out->addOrUpdate = reinterpret_cast<uint8_t*>(s.addOrUpdate); out->saveWriter = reinterpret_cast<uint8_t*>(s.saveWriter);
        out->saveSlot = reinterpret_cast<const uint8_t*>(s.saveSlot); out->spawnObject = reinterpret_cast<uint8_t*>(s.spawn);
    }
    return true;
}

void HdrMenuMonitorTick()
{
    if (!s.installed) return;
    if (s.saveRead.load(std::memory_order_acquire)) {
        if (s.keepWaiting.load(std::memory_order_relaxed) && !s.gameWrote.load(std::memory_order_relaxed) && s.saveTime) {
            WIN32_FILE_ATTRIBUTE_DATA a{};
            if (GetFileAttributesExW(s.savePath.c_str(), GetFileExInfoStandard, &a)) {
                const uint64_t t = (static_cast<uint64_t>(a.ftLastWriteTime.dwHighDateTime) << 32) | a.ftLastWriteTime.dwLowDateTime;
                if (t != s.saveTime) {
                    s.gameWrote.store(true, std::memory_order_release);
                    Log("[hdrmenu] the game has written its settings save: the waiting saved options are kept now");
                }
            }
        }
        return;
    }
    s.save = ReadSettingsSave();
    s.saveRead.store(true, std::memory_order_release);
    Log("[hdrmenu] saved options: Save_Settings.sav %s (%zu bytes): %ls", s.save.empty() ? "not read" : "read", s.save.size(),
        s.savePath.empty() ? L"(no path)" : s.savePath.c_str());
}

bool InstallHdrMenu(bool hdrRows, bool rayReconstruction, bool hudAspect, bool beforeGameCode)
{
    if (!hdrRows && !rayReconstruction && !hudAspect) return false;
    if (!FindHdrMenu(nullptr)) return false;
    if (hudAspect) {
        uint8_t* const pe = FindProcessEvent();
        if (!pe) {
            Log("[hudaspect] UObject::ProcessEvent not found (once) by its prologue: HudAspectRow not installed");
            hudAspect = false;
        } else if (!IntRegistrationAsExpected()) {
            Log("[hudaspect] the console manager's int registration (r.VT.MaxUploadsPerFrame.Streaming's) not as in build 19115871: HudAspectRow not installed");
            hudAspect = false;
        } else {
            h.processEvent = reinterpret_cast<ProcessEventFn>(pe);
            Log("[hudaspect] installed: UObject::ProcessEvent exe+0x%llX; the row is made before Show FPS once the Graphics tables exist",
                static_cast<unsigned long long>(pe - Game().base));
        }
    }
    s.hudWanted = hudAspect;
    std::wstring where;
    if (rayReconstruction && !RayReconstructionLibrary(&where)) {
        Log("[rrrow] NVIDIA's Ray Reconstruction library not found (nvngx_dlssd.dll in the game's DLSS plugin folder, "
            "Engine\\Plugins\\Marketplace\\nvidia\\DLSS\\DLSS\\Binaries\\ThirdParty\\Win64): DlssRayReconstruction not installed");
        rayReconstruction = false;
    }
    if (!hdrRows && !rayReconstruction && !hudAspect) return false;
    s.hdrWanted = hdrRows; s.rrWanted = rayReconstruction; s.installed = true;
    if (hdrRows) Log("[hdrmenu] installed: the HDR section is made on the game thread once the Graphics tables exist");
    if (rayReconstruction) {
        Log("[rrrow] installed (%ls): \"DLSS - Ray Reconstruction\" is added to the Advanced section once the Graphics tables exist", where.c_str());
        ApplyRrLock(beforeGameCode);
    }
    return true;
}

void HdrMenuFrameEnd()
{
    if (!s.installed) return;
    ++s.frames;
    if (s.hudWanted) HudTick();
    if (s.failed) return;
    if (s.syncAt && s.frames >= s.syncAt) FinishSync();
    if (s.keepCount) KeepPendingTick();
    const bool hdrDone = !s.hdrWanted || s.patched, rrDone = !s.rrWanted || s.rrFailed || s.rrPatched, hudDone = !s.hudWanted || s.hudFailed || s.hudPatched;
    if (hdrDone && rrDone && hudDone) {
        if (s.frames % 300 != 0) return;
        bool lost = false;
        if (s.hdrWanted && !StillPatched()) {
            Log("[hdrmenu] the Graphics category table was reloaded: looking for it again");
            s.patched = nullptr; s.patchedIndex = -1; lost = true;
        }
        if (s.rrWanted && !s.rrFailed && !TableHasStepRow(s.rrPatched, s.rrPatchedIndex, s.n.upName, s.rrLayout, kRrCmds, 2)) {
            Log("[rrrow] the upscaler table was reloaded: looking for it again");
            s.rrPatched = nullptr; s.rrPatchedIndex = -1; lost = true;
        }
        if (s.hudWanted && !s.hudFailed && !TableHasStepRow(s.hudPatched, s.hudPatchedIndex, s.n.tableName, s.hudLayout, kHudCmds, kHudSteps)) {
            Log("[hudaspect] the General table was reloaded: looking for it again");
            s.hudPatched = nullptr; s.hudPatchedIndex = -1; lost = true;
        }
        if (!lost) return;
        s.table = s.catTable = s.upTable = nullptr;
        s.cursor = 0;
    }
    if (!s.namesReady) {
        if (s.frames % 4 != 0 || !MakeNames()) return;
        s.namesReady = true; s.firstPass = true;
        Log("[hdrmenu] the Graphics tables' names exist (frame %u): looking for them", s.frames);
    }
    const int32_t num = At<int32_t>(s.objectArray, kArrayNum);
    auto** const chunks = reinterpret_cast<Item**>(Ptr(s.objectArray, kArrayChunks));
    if (!chunks || num <= 0) return;
    const uint32_t per = s.firstPass ? static_cast<uint32_t>(num) : kScanPerFrame;
    const uint32_t end = s.cursor + per < static_cast<uint32_t>(num) ? s.cursor + per : static_cast<uint32_t>(num);
    for (uint32_t i = s.cursor; i < end; ++i) {
        Item* const chunk = chunks[i / kChunkItems];
        if (!chunk) continue;
        uint8_t* const obj = chunk[i % kChunkItems].object;
        if (!obj || !Ptr(obj, ue::kObjClass)) continue;
        const NameId name = ObjName(obj);
        if (name == s.n.tableName && ClassName(obj) == s.n.tableClass) s.table = obj;
        else if (name == s.n.upName && ClassName(obj) == s.n.tableClass) s.upTable = obj;
        else if (name == s.n.catName && ClassName(obj) == s.n.catClass) s.catTable = obj;
        else if (ClassName(obj) == s.n.gusClass && !(At<uint32_t>(obj, kObjFlags) & kRfClassDefaultObject)) s.gus = obj;
    }
    s.cursor = end;
    if (s.cursor < static_cast<uint32_t>(num)) return;
    s.cursor = 0;
    s.firstPass = false;
    if (s.hdrWanted && !s.patched && s.table && s.catTable && s.gus) Patch(s.table, s.catTable, s.gus);
    if (s.rrWanted && !s.rrFailed && !s.rrPatched && s.upTable && s.catTable && s.gus) PatchRr(s.upTable, s.catTable, s.gus);
    if (s.hudWanted && !s.hudFailed && !s.hudPatched && s.table && s.catTable && s.gus) PatchHud(s.table, s.catTable, s.gus);
    s.table = s.catTable = s.upTable = nullptr;
}

#ifdef OPF_SELFTEST
bool RrLockInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook)
{
    if (!g_lock.call && !ApplyRrLock(true)) return false;
    *call = g_lock.call;
    *original = reinterpret_cast<uint8_t*>(g_lock.original);
    *stub = g_lock.stub;
    *hook = reinterpret_cast<void*>(&LockLookupWrapper);
    return true;
}

void RrLockTestSetup(void* original) { g_lock.original = reinterpret_cast<LookupFn>(original); }
bool HudAspectIntRegistrationFound() { return IntRegistrationAsExpected(); }
#endif

}  // namespace opf
