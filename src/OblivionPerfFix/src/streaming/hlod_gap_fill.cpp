// HlodGapFill ([Fixes] HlodGapFill=1):
// Automatically eliminates Oblivion Remastered's open-world pop-in across ALL World Partition maps
// (L_Tamriel, L_SEWorld, and any modded WP map) while keeping MainGrid at its stock 128 m radius
// (zero extra ticking actors, zero AI/physics/Wwise overhead).
//
// How it works (v5):
//  1. On entering any World Partition map, snapshots live MainGrid L0 & HLOD0 cell metadata plus live
//     UClass::ChildProperties unversioned schemas on the Game Thread (< 1 ms, zero hardcoded offsets).
//  2. A single BELOW_NORMAL background worker (OPF-HlodGap) loads a per-map binary cache keyed to the
//     game's .utoc/.ucas timestamps + filter policy tag (2-5 ms on cache hit). On cache miss (first launch
//     or game patch), it reads cooked Zen packages directly from OblivionRemastered-Windows.utoc/.ucas using
//     the game's own statically-linked OodleLZ_Decompress, diffs MainGrid L0 geometry against all existing
//     HLOD instances with cross-cell deduplication and quest/alpha-card filtering, precomputes quaternions,
//     and classifies into two tiers:
//       - Landmark tier (768 m): buildings, ruins, arches, bridges, rune stones, obelisks, docks, shrines
//         (>= 3.5 m) and giant cliffs (>= 8.0 m).
//       - Detail tier (320 m): fences, boardwalks, railings, sidewalks, small ruins (>= 1.2 m) and medium
//         rocks (>= 3.5 m), with CastShadow=0, bHasNoStreamableTextures=1, and 350 m draw-distance cull.
//  3. At runtime on the Game Thread (QPC microsecond time budget 350 us/calm frame, zero synchronous disk
//     loads, predictive velocity-lead async prefetch ring):
//      - Case A (landmark batch, cell has AWorldPartitionHLOD): attaches batched ISMs to the HLOD actor's
//        RootComponent so UE5's UHLODSubsystem natively hides, shows, and destroys them in lockstep.
//      - Case B (landmark batch, orphan cell with no HLOD0): attaches batched ISMs to WorldSettings within
//        768 m (teardown at 860 m) and toggles visibility from our OnLevelShown / OnLevelHidden hooks.
//      - Case D (detail batch, any cell): attaches batched ISMs to WorldSettings within 320 m (teardown at
//        380 m, renderer cull at 350 m) and toggles visibility from OnLevelShown / OnLevelHidden.
#include "common.h"
#include "detour.h"
#include "../guards/guard_common.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "ue_reflect.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace opf {
namespace {

// ---- Binary patterns (all verified 1 unique match in OblivionRemastered-Win64-Shipping.exe) ----
// AWorldPartitionHLOD::PostRegisterAllComponents (RegisterHLODActor, exe+0x3885E80, stolenLen=5)
constexpr char kPatRegisterHlod[] =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 41 56 41 57 48 83 EC 20 48 8B D9 E8 ?? ?? ?? ?? "
    "48 8B CB E8 ?? ?? ?? ?? 48 8D B0 40 08 00 00 E8 ?? ?? ?? ?? 45 33 FF";

// AWorldPartitionHLOD::EndPlay (UnregisterHLODActor, exe+0x388A3E0, stolenLen=5)
constexpr char kPatUnregisterHlod[] =
    "89 54 24 10 53 57 41 55 41 56 48 83 EC 38 4C 8B F1 E8 ?? ?? ?? ?? 48 8D B8 40 08 00 00 E8 ?? ?? ?? ?? 48 8B D8";

// UWorldPartitionLevelStreamingDynamic::OnLevelShown -> UHLODSubsystem hide (exe+0x3891920, stolenLen=5)
constexpr char kPatOnLevelShown[] =
    "48 89 6C 24 18 57 48 83 EC 20 48 8B 41 58 48 8B EA 48 8B F9 48 85 C0 75 05 E8 ?? ?? ?? ?? 48 8B C8 "
    "E8 ?? ?? ?? ?? 84 C0 0F 84 ?? ?? ?? ?? 80 7F 50 00";

// UWorldPartitionLevelStreamingDynamic::OnLevelHidden -> UHLODSubsystem show (exe+0x3891790, stolenLen=8)
constexpr char kPatOnLevelHidden[] =
    "40 56 41 54 48 83 EC 48 48 8B 41 58 4C 8B E2 48 8B F1 48 85 C0 75 05 E8 ?? ?? ?? ?? 48 8B C8 "
    "E8 ?? ?? ?? ?? 84 C0 0F 84 ?? ?? ?? ?? 80 7E 50 00";

// Reuse proven asset-loading patterns (same as npcs/create_preload.cpp)
constexpr char kPatSetPath[] = "48 89 5C 24 20 55 56 57 41 56 41 57 48 8B EC 48 83 EC 40 48 63 42 08";
constexpr char kPatResolve[] = "48 83 39 00 74 0D 80 3D ?? ?? ?? ?? 00 0F 84 ?? ?? ?? ?? 33 C0 C3";
constexpr char kPatFree[] =
    "48 85 C9 74 2E 53 48 83 EC 20 48 8B D9 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 0C E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? 48 8B 01 48 8B "
    "D3 FF 50 48 48 83 C4 20 5B C3";
constexpr char kPatLoadAsync[] =
    "48 89 5C 24 10 48 89 74 24 18 55 57 41 56 48 8B EC 48 81 EC 80 00 00 00 48 8B 01 45 33 F6 48 89 45 D0 48 8B DA 8B 41 08 48 8D "
    "55 C0 85 C0 0F 29 74 24 70 41 8B F9";

using RegisterHlodFn = void (*)(void* hlod);
using UnregisterHlodFn = void (*)(void* hlod, uint8_t reason);
using LevelEventFn = void (*)(void* self, void* cell);
using ProcessEventFn = void (*)(void* obj, void* fn, void* parms);
using SetPathFn = void (*)(void* sp, const void* view);
using ResolveFn = void* (*)(const void* sp);
using FreeFn = void (*)(void*);
using LoadAsyncFn = int32_t (*)(const void* name, void* delegate, int32_t priority, uint32_t flags, int32_t pie);
using OodleDecompressFn = int64_t (*)(const void* compBuf, int64_t compBufSize, void* rawBuf, int64_t rawLen,
                                      int fuzzSafe, int checkCRC, int verbosity,
                                      void* decBufBase, int64_t decBufSize, void* fpCallback, void* cbUserData,
                                      void* decoderMem, int64_t decoderMemSize, int threadPhase);

struct FGuidKey {
    uint32_t a = 0, b = 0, c = 0, d = 0;
    bool valid() const noexcept { return (a | b | c | d) != 0; }
    bool operator==(const FGuidKey& o) const noexcept { return a == o.a && b == o.b && c == o.c && d == o.d; }
};

struct FGuidHash {
    size_t operator()(const FGuidKey& g) const noexcept
    {
        uint64_t h1 = (static_cast<uint64_t>(g.a) << 32) | g.b;
        uint64_t h2 = (static_cast<uint64_t>(g.c) << 32) | g.d;
        h1 ^= h2 * 0x9E3779B97F4A7C15ULL;
        h1 ^= h1 >> 33;
        h1 *= 0xFF51AFD7ED558CCDULL;
        h1 ^= h1 >> 33;
        return static_cast<size_t>(h1);
    }
};

struct FStr { wchar_t* data = nullptr; int32_t num = 0, max = 0; };
struct FView { const wchar_t* data = nullptr; int32_t len = 0; };
struct SoftPath { uint64_t pkg = 0, asset = 0; FStr sub{}; };

struct alignas(16) FQuat4d { double x = 0, y = 0, z = 0, w = 1; };
struct FVec3d { double x = 0, y = 0, z = 0; };
struct alignas(16) FTransform64 {
    FQuat4d rot{};
    FVec3d trans{};
    double pad0 = 0;
    FVec3d scale{1.0, 1.0, 1.0};
    double pad1 = 0;
};
static_assert(sizeof(FTransform64) == 0x60, "UE 5.3 LWC FTransform must be 96 bytes");

// ---- Tunables & cache format ----
constexpr uint32_t kCacheMagic = 0x4846504Fu;       // "OPFH"
constexpr uint32_t kCacheVersion = 5u;
constexpr uint32_t kFilterPolicyTag = 0x56350001u;  // "V5\0\1" — auto-invalidates cache on filter changes
constexpr uint64_t kCalmBudgetUs = 350;             // max Game-Thread drain budget per calm frame (us)
constexpr int kMaxProbesPerFrame = 48;              // cap unresolved soft-path probes per frame
constexpr int kMaxPrefetchReqsPerTick = 24;         // cap predictive LoadPackageAsync bursts per 15-frame tick
constexpr uint64_t kProbeBackoffMs = 80;            // re-probe cadence while an asset is streaming asynchronously
constexpr uint64_t kAsyncRetryMs = 4000;            // re-request quickly if GC evicted an unattached package
constexpr int32_t kAsyncLowPriority = -2;

// Two-tier size thresholds (cm): Landmarks (768 m) vs Detail (320 m)
constexpr double kLandmarkStructMaxCm = 350.0;      // 3.5 m structural landmark max dimension
constexpr double kLandmarkStructMidCm = 100.0;      // 1.0 m second dimension
constexpr double kLandmarkStructMinCm = 20.0;       // 0.20 m thickness
constexpr double kLandmarkRockMaxCm = 800.0;        // 8.0 m giant cliff / rock max dimension
constexpr double kLandmarkRockMidCm = 300.0;        // 3.0 m second dimension
constexpr double kLandmarkRockMinCm = 100.0;        // 1.0 m thickness
constexpr double kDetailStructMaxCm = 120.0;        // 1.2 m detail structure / fence / boardwalk / railing
constexpr double kDetailStructMidCm = 30.0;         // 0.30 m second dimension
constexpr double kDetailStructMinCm = 5.0;          // 0.05 m thickness (rejects paper-thin alpha cards)
constexpr double kDetailRockMaxCm = 350.0;          // 3.5 m medium rock max dimension
constexpr double kDetailRockMidCm = 120.0;          // 1.2 m second dimension
constexpr double kDetailRockMinCm = 50.0;           // 0.50 m thickness

// Activation, hysteresis teardown, renderer cull, and predictive prefetch radii (cm)
constexpr double kOrphanShowDistCm = 76800.0;       // 768 m (matches HLOD0_256m_767m)
constexpr double kOrphanHideDistCm = 86000.0;       // 860 m hysteresis
constexpr double kDetailShowDistCm = 32000.0;       // 320 m detail activation radius (~5x smaller live set)
constexpr double kDetailHideDistCm = 38000.0;       // 380 m detail teardown hysteresis
constexpr float kDetailCullDistCm = 35000.0f;       // 350 m renderer draw-distance cull (seamless teardown)
constexpr double kPrefetchLandmarkDistCm = 105000.0;// 1,050 m landmark predictive prefetch radius
constexpr double kPrefetchDetailDistCm = 48000.0;   // 480 m detail predictive prefetch radius
constexpr double kPrefetchLeadSec = 2.0;            // velocity projection horizon (s)
constexpr double kPrefetchMaxLeadCm = 60000.0;      // clamp projection at 600 m

// ---- Schema structures captured on Game Thread for background Zen decoding ----
enum class PropKind : uint8_t {
    Unknown = 0,
    Bool,
    U8,
    U16,
    I32,
    U32,
    F32,
    F64,
    I64,
    Object,
    Name,
    Str,
    SoftObject,
    Struct,
    Array,
};

struct PropDef {
    PropKind kind = PropKind::Unknown;
    PropKind innerKind = PropKind::Unknown;
    int32_t elemSize = 0;
    std::string name;
    std::string structName;       // for Struct or Array<Struct>
};

using SchemaMap = std::unordered_map<std::string, std::vector<PropDef>>;

struct CellMeta {
    std::string cellName;         // e.g. "6AMBW3FLOOOXD76LYPWLSNBLI"
    FGuidKey guid{};
    double posX = 0, posY = 0, posZ = 0;
    float extent = 6400.0f;
};

struct ScanJob {
    uint64_t serial = 0;
    std::string mapName;          // e.g. "L_Tamriel"
    std::string mapPkgPath;       // e.g. "/Game/Maps/World/L_Tamriel"
    std::wstring paksDir;
    std::wstring cachePath;
    std::vector<CellMeta> mainL0Cells;
    std::vector<std::string> hlodCells;
    SchemaMap schemas;
};

struct GapInstance {
    float lx = 0, ly = 0, lz = 0;
    float qx = 0, qy = 0, qz = 0, qw = 1;  // precomputed unit quaternion (zero trig on Game Thread)
    float sx = 1, sy = 1, sz = 1;
};

struct GapBatch {
    std::string meshAssetPath;              // "/Game/.../SM_foo.SM_foo"
    std::string meshPkgPath;                // "/Game/.../SM_foo"
    std::wstring meshAssetW;                // pre-converted UTF-16 (zero GT allocation on probe)
    std::wstring meshPkgW;
    std::vector<std::string> ovMatAsset;    // "" = no override at slot
    std::vector<std::string> ovMatPkg;
    std::vector<std::wstring> ovMatAssetW;
    std::vector<std::wstring> ovMatPkgW;
    uint8_t isDetailTier = 0;               // 0 = landmark (768 m), 1 = detail (320 m)
    float maxDimCm = 0.0f;
    std::vector<GapInstance> instances;
};

struct GapCellData {
    FGuidKey guid{};
    double centerX = 0, centerY = 0, centerZ = 0;
    float extent = 6400.0f;
    bool hasExistingHlod0 = false;
    bool hasLandmarkBatches = false;
    bool hasDetailBatches = false;
    std::vector<GapBatch> batches;
};

struct GapIndex {
    std::string mapName;
    std::unordered_map<FGuidKey, size_t, FGuidHash> byGuid;
    std::vector<GapCellData> cells;
    std::vector<size_t> orphanLandmarkCellIndices;  // !hasExistingHlod0 && hasLandmarkBatches (768 m)
    std::vector<size_t> detailCellIndices;          // hasDetailBatches (320 m, any cell)
    uint64_t totalInstances = 0;
    uint64_t totalBatches = 0;
    uint64_t landmarkBatches = 0;
    uint64_t landmarkInstances = 0;
    uint64_t detailBatches = 0;
    uint64_t detailInstances = 0;
    bool fromCache = false;
    uint64_t buildMs = 0;
};

// ---- Small helpers ----
std::string ToLowerAscii(std::string_view s)
{
    std::string out;
    out.resize(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

std::wstring Utf8ToWide(std::string_view s)
{
    std::wstring out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<wchar_t>(c));
    return out;
}

std::string MakeAssetPath(std::string_view pkgPath)
{
    const size_t sl = pkgPath.rfind('/');
    const std::string_view asset = sl == std::string_view::npos ? pkgPath : pkgPath.substr(sl + 1);
    std::string out;
    out.reserve(pkgPath.size() + 1 + asset.size());
    out.append(pkgPath);
    out.push_back('.');
    out.append(asset);
    return out;
}

bool ContainsAsciiCI(std::string_view hay, std::string_view needle)
{
    if (needle.empty() || hay.size() < needle.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        bool eq = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (std::tolower(static_cast<unsigned char>(hay[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                eq = false;
                break;
            }
        }
        if (eq) return true;
    }
    return false;
}

// ---- Math: UE5 FRotator <-> 3x3 matrix <-> FQuat4d & FTransform composition ----
constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg2Rad = kPi / 180.0;
constexpr double kRad2Deg = 180.0 / kPi;

struct Mat3 {
    double m[3][3];
};

Mat3 RotToMat3(double pitchDeg, double yawDeg, double rollDeg) noexcept
{
    const double sp = std::sin(pitchDeg * kDeg2Rad), cp = std::cos(pitchDeg * kDeg2Rad);
    const double sy = std::sin(yawDeg * kDeg2Rad), cy = std::cos(yawDeg * kDeg2Rad);
    const double sr = std::sin(rollDeg * kDeg2Rad), cr = std::cos(rollDeg * kDeg2Rad);
    Mat3 r{};
    r.m[0][0] = cp * cy;
    r.m[0][1] = cp * sy;
    r.m[0][2] = sp;
    r.m[1][0] = sr * sp * cy - cr * sy;
    r.m[1][1] = sr * sp * sy + cr * cy;
    r.m[1][2] = -sr * cp;
    r.m[2][0] = -(cr * sp * cy + sr * sy);
    r.m[2][1] = cy * sr - cr * sp * sy;
    r.m[2][2] = cr * cp;
    return r;
}

Mat3 Mat3Mul(const Mat3& a, const Mat3& b) noexcept
{
    Mat3 c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            c.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
    return c;
}

void Mat3ToRot(const Mat3& m, double& pitch, double& yaw, double& roll) noexcept
{
    const double clamped = m.m[0][2] < -1.0 ? -1.0 : (m.m[0][2] > 1.0 ? 1.0 : m.m[0][2]);
    pitch = std::asin(clamped) * kRad2Deg;
    yaw = std::atan2(m.m[0][1], m.m[0][0]) * kRad2Deg;
    const double cp = std::cos(pitch * kDeg2Rad);
    roll = std::fabs(cp) > 1e-4 ? std::atan2(-m.m[1][2], m.m[2][2]) * kRad2Deg : 0.0;
}

FQuat4d RotToQuat(double pitchDeg, double yawDeg, double rollDeg) noexcept
{
    const double sp = std::sin(pitchDeg * kDeg2Rad * 0.5), cp = std::cos(pitchDeg * kDeg2Rad * 0.5);
    const double sy = std::sin(yawDeg * kDeg2Rad * 0.5), cy = std::cos(yawDeg * kDeg2Rad * 0.5);
    const double sr = std::sin(rollDeg * kDeg2Rad * 0.5), cr = std::cos(rollDeg * kDeg2Rad * 0.5);
    FQuat4d q{};
    q.x = cr * sp * sy - sr * cp * cy;
    q.y = -cr * sp * cy - sr * cp * sy;
    q.z = cr * cp * sy - sr * sp * cy;
    q.w = cr * cp * cy + sr * sp * sy;
    return q;
}

struct TRS {
    FVec3d loc{0, 0, 0};
    FVec3d rot{0, 0, 0};  // pitch, yaw, roll
    FVec3d scale{1, 1, 1};
};

TRS ComposeTRS(const TRS& child, const TRS& parent) noexcept
{
    const Mat3 pm = RotToMat3(parent.rot.x, parent.rot.y, parent.rot.z);
    const Mat3 cm = RotToMat3(child.rot.x, child.rot.y, child.rot.z);
    const double sx = child.loc.x * parent.scale.x;
    const double sy = child.loc.y * parent.scale.y;
    const double sz = child.loc.z * parent.scale.z;
    TRS w{};
    w.loc.x = parent.loc.x + sx * pm.m[0][0] + sy * pm.m[1][0] + sz * pm.m[2][0];
    w.loc.y = parent.loc.y + sx * pm.m[0][1] + sy * pm.m[1][1] + sz * pm.m[2][1];
    w.loc.z = parent.loc.z + sx * pm.m[0][2] + sy * pm.m[1][2] + sz * pm.m[2][2];
    const Mat3 wm = Mat3Mul(cm, pm);
    Mat3ToRot(wm, w.rot.x, w.rot.y, w.rot.z);
    w.scale.x = child.scale.x * parent.scale.x;
    w.scale.y = child.scale.y * parent.scale.y;
    w.scale.z = child.scale.z * parent.scale.z;
    return w;
}

TRS Matrix44dToTRS(const double m[16]) noexcept
{
    TRS r{};
    r.loc = {m[12], m[13], m[14]};
    const double sx = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    const double sy = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
    const double sz = std::sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
    r.scale = {sx > 1e-6 ? sx : 1.0, sy > 1e-6 ? sy : 1.0, sz > 1e-6 ? sz : 1.0};
    Mat3 rotM{};
    for (int j = 0; j < 3; ++j) {
        rotM.m[0][j] = m[j] / r.scale.x;
        rotM.m[1][j] = m[4 + j] / r.scale.y;
        rotM.m[2][j] = m[8 + j] / r.scale.z;
    }
    // Handle reflection determinant < 0 by flipping Z scale
    const double det =
        rotM.m[0][0] * (rotM.m[1][1] * rotM.m[2][2] - rotM.m[1][2] * rotM.m[2][1]) -
        rotM.m[0][1] * (rotM.m[1][0] * rotM.m[2][2] - rotM.m[1][2] * rotM.m[2][0]) +
        rotM.m[0][2] * (rotM.m[1][0] * rotM.m[2][1] - rotM.m[1][1] * rotM.m[2][0]);
    if (det < 0.0) {
        r.scale.z = -r.scale.z;
        for (int j = 0; j < 3; ++j) rotM.m[2][j] = -rotM.m[2][j];
    }
    Mat3ToRot(rotM, r.rot.x, r.rot.y, r.rot.z);
    return r;
}

// ---- IoStore + UE 5.3 Zen Decoder (runs exclusively on background worker thread) ----
template <class T>
bool RdBuf(const uint8_t* buf, size_t len, size_t off, T& out) noexcept
{
    if (off > len || sizeof(T) > len - off) return false;
    std::memcpy(&out, buf + off, sizeof(T));
    return true;
}

uint64_t ReadU40BE(const uint8_t* p) noexcept
{
    return (static_cast<uint64_t>(p[0]) << 32) | (static_cast<uint64_t>(p[1]) << 24) |
           (static_cast<uint64_t>(p[2]) << 16) | (static_cast<uint64_t>(p[3]) << 8) | p[4];
}

uint64_t ReadU40LE(const uint8_t* p) noexcept
{
    return static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) | (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32);
}

uint32_t ReadU24LE(const uint8_t* p) noexcept
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
}

bool ReadNameBatch(const uint8_t* buf, size_t len, size_t off, std::vector<std::string>& out, size_t* endOff = nullptr)
{
    out.clear();
    uint32_t nNames = 0, nStrBytes = 0;
    uint64_t hashVer = 0;
    if (!RdBuf(buf, len, off, nNames) || !RdBuf(buf, len, off + 4, nStrBytes) || !RdBuf(buf, len, off + 8, hashVer))
        return false;
    if (nNames > 2000000u) return false;
    const size_t hp = off + 16u + static_cast<size_t>(nNames) * 8u;
    const size_t sp = hp + static_cast<size_t>(nNames) * 2u;
    if (sp > len) return false;
    out.reserve(nNames);
    size_t cur = sp;
    for (uint32_t i = 0; i < nNames; ++i) {
        const uint8_t h0 = buf[hp + i * 2u];
        const uint8_t h1 = buf[hp + i * 2u + 1u];
        const bool isWide = (h0 & 0x80u) != 0;
        const size_t sl = (static_cast<size_t>(h0 & 0x7Fu) << 8) | h1;
        if (isWide) {
            if (cur + sl * 2u > len) return false;
            std::string s;
            s.reserve(sl);
            for (size_t k = 0; k < sl; ++k) {
                uint16_t ch = 0;
                std::memcpy(&ch, buf + cur + k * 2u, 2);
                s.push_back(ch < 0x80u ? static_cast<char>(ch) : '?');
            }
            out.push_back(std::move(s));
            cur += sl * 2u;
        } else {
            if (cur + sl > len) return false;
            out.emplace_back(reinterpret_cast<const char*>(buf + cur), sl);
            cur += sl;
        }
    }
    if (endOff) *endOff = cur;
    return true;
}

class IoStoreReader {
public:
    OodleDecompressFn oodle_ = nullptr;
    HANDLE ucas_ = INVALID_HANDLE_VALUE;
    uint32_t cblkBytes_ = 0;
    std::vector<uint8_t> offLens_;
    std::vector<uint8_t> cblksRaw_;
    std::vector<std::string> gnames_;
    std::unordered_map<uint64_t, std::string> soNames_;
    std::unordered_map<std::string, uint32_t> pkgToIdx_;
    std::vector<uint8_t> compScratch_;

    ~IoStoreReader()
    {
        if (ucas_ != INVALID_HANDLE_VALUE) CloseHandle(ucas_);
    }

    static bool ReadWholeFile(const std::wstring& path, std::vector<uint8_t>& out)
    {
        HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0 || sz.QuadPart > (512LL << 20)) {
            CloseHandle(h);
            return false;
        }
        out.resize(static_cast<size_t>(sz.QuadPart));
        size_t done = 0;
        while (done < out.size()) {
            const DWORD want = static_cast<DWORD>(std::min<size_t>(out.size() - done, 16u << 20));
            DWORD got = 0;
            if (!ReadFile(h, out.data() + done, want, &got, nullptr) || got == 0) {
                CloseHandle(h);
                out.clear();
                return false;
            }
            done += got;
        }
        CloseHandle(h);
        return true;
    }

    bool Open(const std::wstring& paksDir, OodleDecompressFn oodle)
    {
        oodle_ = oodle;
        if (!oodle_) return false;
        std::vector<uint8_t> gbuf;
        if (!ReadWholeFile(paksDir + L"\\global.ucas", gbuf)) return false;
        size_t cur = 0;
        if (!ReadNameBatch(gbuf.data(), gbuf.size(), 0, gnames_, &cur)) return false;
        uint32_t nSo = 0;
        if (!RdBuf(gbuf.data(), gbuf.size(), cur, nSo)) return false;
        cur += 4;
        soNames_.reserve(nSo);
        for (uint32_t k = 0; k < nSo; ++k) {
            uint32_t onIdx = 0, onNum = 0;
            uint64_t gidx = 0;
            if (!RdBuf(gbuf.data(), gbuf.size(), cur + k * 32u, onIdx) ||
                !RdBuf(gbuf.data(), gbuf.size(), cur + k * 32u + 4u, onNum) ||
                !RdBuf(gbuf.data(), gbuf.size(), cur + k * 32u + 8u, gidx)) {
                return false;
            }
            const uint32_t ni = onIdx & 0x3FFFFFFFu;
            if (ni < gnames_.size()) soNames_[gidx] = gnames_[ni];
        }

        std::vector<uint8_t> utoc;
        if (!ReadWholeFile(paksDir + L"\\OblivionRemastered-Windows.utoc", utoc) || utoc.size() < 144) return false;
        uint32_t hdrSz = 0, entryCnt = 0, cblkCnt = 0, cblkSz = 0, cmethCnt = 0, cmethLen = 0, cblkBytes = 0, dirSz = 0;
        uint32_t phSeeds = 0, noPh = 0;
        RdBuf(utoc.data(), utoc.size(), 20, hdrSz);
        RdBuf(utoc.data(), utoc.size(), 24, entryCnt);
        RdBuf(utoc.data(), utoc.size(), 28, cblkCnt);
        RdBuf(utoc.data(), utoc.size(), 32, cblkSz);
        RdBuf(utoc.data(), utoc.size(), 36, cmethCnt);
        RdBuf(utoc.data(), utoc.size(), 40, cmethLen);
        RdBuf(utoc.data(), utoc.size(), 44, cblkBytes);
        RdBuf(utoc.data(), utoc.size(), 48, dirSz);
        RdBuf(utoc.data(), utoc.size(), 84, phSeeds);
        RdBuf(utoc.data(), utoc.size(), 96, noPh);
        if (cblkBytes == 0 || cblkSz != 12u) return false;
        cblkBytes_ = cblkBytes;

        const size_t offLensPos = static_cast<size_t>(hdrSz) + static_cast<size_t>(entryCnt) * 12u;
        const size_t cblksPos = offLensPos + static_cast<size_t>(entryCnt) * 10u +
                                static_cast<size_t>(phSeeds) * 4u + static_cast<size_t>(noPh) * 4u;
        const size_t dirPos = cblksPos + static_cast<size_t>(cblkCnt) * 12u +
                              static_cast<size_t>(cmethCnt) * static_cast<size_t>(cmethLen);
        if (dirPos + dirSz > utoc.size()) return false;

        offLens_.assign(utoc.begin() + static_cast<ptrdiff_t>(offLensPos),
                        utoc.begin() + static_cast<ptrdiff_t>(offLensPos + static_cast<size_t>(entryCnt) * 10u));
        cblksRaw_.assign(utoc.begin() + static_cast<ptrdiff_t>(cblksPos),
                         utoc.begin() + static_cast<ptrdiff_t>(cblksPos + static_cast<size_t>(cblkCnt) * 12u));

        // Parse directory index
        const uint8_t* db = utoc.data() + dirPos;
        size_t pos = 0;
        auto readFStr = [&](std::string& s) -> bool {
            s.clear();
            int32_t n = 0;
            if (!RdBuf(db, dirSz, pos, n)) return false;
            pos += 4;
            if (n == 0) return true;
            if (n < 0) {
                const size_t cnt = static_cast<size_t>(-n);
                if (pos + cnt * 2u > dirSz) return false;
                s.reserve(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    uint16_t ch = 0;
                    std::memcpy(&ch, db + pos + i * 2u, 2);
                    if (ch == 0) break;
                    s.push_back(ch < 0x80u ? static_cast<char>(ch) : '?');
                }
                pos += cnt * 2u;
                return true;
            }
            const size_t cnt = static_cast<size_t>(n);
            if (pos + cnt > dirSz) return false;
            size_t sl = cnt;
            while (sl > 0 && db[pos + sl - 1] == 0) --sl;
            s.assign(reinterpret_cast<const char*>(db + pos), sl);
            pos += cnt;
            return true;
        };

        std::string mount;
        if (!readFStr(mount)) return false;
        uint32_t nDirs = 0;
        if (!RdBuf(db, dirSz, pos, nDirs)) return false;
        pos += 4;
        struct DirEnt { uint32_t nameIdx, firstChild, nextSib, firstFile; };
        if (pos + static_cast<size_t>(nDirs) * 16u > dirSz) return false;
        std::vector<DirEnt> dirs(nDirs);
        std::memcpy(dirs.data(), db + pos, static_cast<size_t>(nDirs) * 16u);
        pos += static_cast<size_t>(nDirs) * 16u;

        uint32_t nFiles = 0;
        if (!RdBuf(db, dirSz, pos, nFiles)) return false;
        pos += 4;
        struct FileEnt { uint32_t nameIdx, nextFile, userData; };
        if (pos + static_cast<size_t>(nFiles) * 12u > dirSz) return false;
        std::vector<FileEnt> files(nFiles);
        std::memcpy(files.data(), db + pos, static_cast<size_t>(nFiles) * 12u);
        pos += static_cast<size_t>(nFiles) * 12u;

        uint32_t nStrs = 0;
        if (!RdBuf(db, dirSz, pos, nStrs)) return false;
        pos += 4;
        std::vector<std::string> strs(nStrs);
        for (uint32_t i = 0; i < nStrs; ++i) {
            if (!readFStr(strs[i])) return false;
        }

        pkgToIdx_.reserve(nFiles);
        struct Frame { uint32_t di; std::string path; };
        std::vector<Frame> st;
        if (nDirs > 0) st.push_back({0, ""});
        while (!st.empty()) {
            const Frame fr = std::move(st.back());
            st.pop_back();
            if (fr.di >= nDirs) continue;
            const DirEnt& de = dirs[fr.di];
            std::string curP = fr.path;
            if (fr.di != 0 && de.nameIdx < nStrs) {
                if (!curP.empty()) curP.push_back('/');
                curP.append(strs[de.nameIdx]);
            }
            uint32_t fi = de.firstFile;
            while (fi != 0xFFFFFFFFu && fi < nFiles) {
                const FileEnt& fe = files[fi];
                if (fe.nameIdx < nStrs) {
                    const std::string& fn = strs[fe.nameIdx];
                    const bool isUasset = fn.size() > 7 && fn.compare(fn.size() - 7, 7, ".uasset") == 0;
                    const bool isUmap = !isUasset && fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".umap") == 0;
                    if (isUasset || isUmap) {
                        const size_t stemLen = fn.size() - (isUasset ? 7u : 5u);
                        constexpr std::string_view kContentPrefix = "OblivionRemastered/Content/";
                        std::string pkg;
                        if (curP.size() >= kContentPrefix.size() &&
                            curP.compare(0, kContentPrefix.size(), kContentPrefix) == 0) {
                            pkg = "/Game/" + curP.substr(kContentPrefix.size()) + "/" + fn.substr(0, stemLen);
                        } else {
                            pkg = "/" + curP + "/" + fn.substr(0, stemLen);
                        }
                        pkgToIdx_[ToLowerAscii(pkg)] = fe.userData;
                    }
                }
                fi = fe.nextFile;
            }
            uint32_t ch = de.firstChild;
            while (ch != 0xFFFFFFFFu && ch < nDirs) {
                st.push_back({ch, curP});
                ch = dirs[ch].nextSib;
            }
        }

        ucas_ = CreateFileW((paksDir + L"\\OblivionRemastered-Windows.ucas").c_str(), GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        return ucas_ != INVALID_HANDLE_VALUE;
    }

    bool ReadChunk(uint32_t tocIdx, std::vector<uint8_t>& out)
    {
        out.clear();
        const size_t olPos = static_cast<size_t>(tocIdx) * 10u;
        if (olPos + 10u > offLens_.size()) return false;
        const uint64_t uoff = ReadU40BE(offLens_.data() + olPos);
        const uint64_t ulen = ReadU40BE(offLens_.data() + olPos + 5u);
        if (ulen == 0 || ulen > (128ULL << 20)) return false;

        const uint64_t blk0 = uoff / cblkBytes_;
        const uint64_t blk1 = (uoff + ulen - 1u) / cblkBytes_;
        std::vector<uint8_t> rawBlocks;
        rawBlocks.reserve(static_cast<size_t>((blk1 - blk0 + 1u) * cblkBytes_));

        for (uint64_t bi = blk0; bi <= blk1; ++bi) {
            const size_t cbPos = static_cast<size_t>(bi) * 12u;
            if (cbPos + 12u > cblksRaw_.size()) return false;
            const uint8_t* cb = cblksRaw_.data() + cbPos;
            const uint64_t co = ReadU40LE(cb);
            const uint32_t csz = ReadU24LE(cb + 5);
            const uint32_t usz = ReadU24LE(cb + 8);
            const uint8_t cm = cb[11];
            if (usz == 0 || usz > (16u << 20) || csz > (16u << 20)) return false;

            compScratch_.resize(csz);
            LARGE_INTEGER li{};
            li.QuadPart = static_cast<LONGLONG>(co);
            if (!SetFilePointerEx(ucas_, li, nullptr, FILE_BEGIN)) return false;
            DWORD got = 0;
            if (!ReadFile(ucas_, compScratch_.data(), csz, &got, nullptr) || got != csz) return false;

            const size_t oldSz = rawBlocks.size();
            rawBlocks.resize(oldSz + usz);
            if (cm == 0) {
                if (csz < usz) return false;
                std::memcpy(rawBlocks.data() + oldSz, compScratch_.data(), usz);
            } else {
                const int64_t ret = oodle_(compScratch_.data(), csz, rawBlocks.data() + oldSz, usz,
                                           1, 0, 0, nullptr, 0, nullptr, nullptr, nullptr, 0, 3);
                if (ret != static_cast<int64_t>(usz)) return false;
            }
        }
        const size_t skip = static_cast<size_t>(uoff - blk0 * cblkBytes_);
        if (skip + ulen > rawBlocks.size()) return false;
        out.assign(rawBlocks.begin() + static_cast<ptrdiff_t>(skip),
                   rawBlocks.begin() + static_cast<ptrdiff_t>(skip + ulen));
        return true;
    }

    bool ReadPkg(std::string_view pkgPath, std::vector<uint8_t>& out)
    {
        const auto it = pkgToIdx_.find(ToLowerAscii(pkgPath));
        if (it == pkgToIdx_.end()) return false;
        return ReadChunk(it->second, out);
    }
};

struct ZenExport {
    uint32_t idx = 0;
    uint64_t serOff = 0, serSz = 0;
    std::string name;
    uint64_t outer = 0;
    std::string cls;
};

struct ParsedProps {
    bool hasStaticMesh = false;
    std::string staticMesh;
    bool hasLoc = false, hasRot = false, hasScale = false;
    FVec3d loc{0, 0, 0}, rot{0, 0, 0}, scale{1, 1, 1};
    bool hasAttachParent = false;
    uint32_t attachParentExp = 0;
    bool bVisible = true;
    bool bHiddenInGame = false;
    bool bHidden = false;
    uint32_t lodLevel = 0;
    bool hasSourceCellGuid = false;
    FGuidKey sourceCellGuid{};
    std::vector<std::string> ovMats;
};

class ZenPackage {
public:
    const IoStoreReader* store_ = nullptr;
    const uint8_t* buf_ = nullptr;
    size_t len_ = 0;
    uint32_t hdrSz_ = 0;
    std::vector<std::string> names_;
    std::vector<std::string> ipns_;
    std::vector<uint64_t> imports_;
    std::vector<ZenExport> exports_;

    bool Parse(const IoStoreReader& store, const std::vector<uint8_t>& data)
    {
        store_ = &store;
        buf_ = data.data();
        len_ = data.size();
        if (len_ < 52) return false;
        uint32_t hasVer = 0;
        int32_t impOff = 0, expOff = 0, ebeOff = 0, ipnOff = 0;
        RdBuf(buf_, len_, 0, hasVer);
        RdBuf(buf_, len_, 4, hdrSz_);
        RdBuf(buf_, len_, 28, impOff);
        RdBuf(buf_, len_, 32, expOff);
        RdBuf(buf_, len_, 36, ebeOff);
        RdBuf(buf_, len_, 48, ipnOff);
        if (hdrSz_ > len_ || impOff < 0 || expOff < impOff || ebeOff < expOff ||
            static_cast<size_t>(ebeOff) > hdrSz_) {
            return false;
        }
        const size_t nameOff = hasVer ? 76u : 52u;
        if (!ReadNameBatch(buf_, len_, nameOff, names_)) return false;
        if (ipnOff > 0 && static_cast<uint32_t>(ipnOff) < hdrSz_) {
            ReadNameBatch(buf_, len_, static_cast<size_t>(ipnOff), ipns_);
        }
        const size_t nImp = static_cast<size_t>(expOff - impOff) / 8u;
        imports_.resize(nImp);
        if (nImp > 0) std::memcpy(imports_.data(), buf_ + impOff, nImp * 8u);

        const size_t nExp = static_cast<size_t>(ebeOff - expOff) / 72u;
        exports_.reserve(nExp);
        for (size_t i = 0; i < nExp; ++i) {
            const size_t eo = static_cast<size_t>(expOff) + i * 72u;
            ZenExport ex{};
            ex.idx = static_cast<uint32_t>(i);
            uint32_t onIdx = 0;
            uint64_t clsPoi = 0;
            RdBuf(buf_, len_, eo + 0, ex.serOff);
            RdBuf(buf_, len_, eo + 8, ex.serSz);
            RdBuf(buf_, len_, eo + 16, onIdx);
            RdBuf(buf_, len_, eo + 24, ex.outer);
            RdBuf(buf_, len_, eo + 32, clsPoi);
            ex.name = GetName(onIdx);
            ex.cls = ResolvePoiName(clsPoi);
            exports_.push_back(std::move(ex));
        }
        return true;
    }

    std::string GetName(uint32_t idx) const
    {
        const uint32_t i = idx & 0x3FFFFFFFu;
        if ((idx & 0xC0000000u) == 0) return i < names_.size() ? names_[i] : std::string();
        return i < store_->gnames_.size() ? store_->gnames_[i] : std::string();
    }

    std::string ResolvePoiName(uint64_t poi) const
    {
        if (poi == ~uint64_t{0}) return "None";
        const uint64_t t = poi >> 62;
        if (t == 1) {
            const auto it = store_->soNames_.find(poi);
            return it != store_->soNames_.end() ? it->second : std::string();
        }
        if (t == 2) {
            const uint32_t pidx = static_cast<uint32_t>((poi >> 32) & 0x3FFFFFFFu);
            return pidx < ipns_.size() ? ipns_[pidx] : std::string();
        }
        return std::string();
    }

    bool ResolveFPackageIndex(int32_t fpi, bool& isExp, uint32_t& expIdx, std::string& pkgPath) const
    {
        isExp = false;
        expIdx = 0;
        pkgPath.clear();
        if (fpi == 0) return false;
        if (fpi > 0) {
            isExp = true;
            expIdx = static_cast<uint32_t>(fpi - 1);
            return true;
        }
        const size_t ii = static_cast<size_t>(-fpi - 1);
        if (ii >= imports_.size()) return false;
        const uint64_t poi = imports_[ii];
        if ((poi >> 62) == 2u) {
            const uint32_t pidx = static_cast<uint32_t>((poi >> 32) & 0x3FFFFFFFu);
            if (pidx < ipns_.size()) {
                pkgPath = ipns_[pidx];
                return true;
            }
        }
        return false;
    }

    // Decode unversioned properties for a component/actor export using live-captured SchemaMap.
    void ReadProps(const ZenExport& exp, const std::string& schemaCls, const SchemaMap& schemas,
                   ParsedProps& out) const
    {
        const auto sit = schemas.find(schemaCls);
        if (sit == schemas.end()) return;
        const auto& schema = sit->second;
        const size_t p0 = static_cast<size_t>(hdrSz_) + static_cast<size_t>(exp.serOff);
        const size_t end = p0 + static_cast<size_t>(exp.serSz);
        if (p0 > len_ || end > len_) return;

        size_t p = p0;
        struct Frag { uint32_t skip, vn; bool hz; };
        std::vector<Frag> frags;
        bool hasZeros = false;
        while (p + 2 <= end) {
            uint16_t packed = 0;
            RdBuf(buf_, len_, p, packed);
            p += 2;
            const Frag f{static_cast<uint32_t>(packed & 0x7Fu), static_cast<uint32_t>((packed >> 9) & 0x7Fu),
                         (packed & 0x80u) != 0};
            frags.push_back(f);
            if (f.hz) hasZeros = true;
            if ((packed & 0x100u) != 0) break;
        }
        std::vector<uint8_t> zbits;
        if (hasZeros) {
            uint32_t tz = 0;
            for (const auto& f : frags)
                if (f.hz) tz += f.vn;
            const size_t zbytes = tz <= 8 ? 1u : (tz <= 16 ? 2u : static_cast<size_t>((tz + 31u) / 32u) * 4u);
            if (p + zbytes > end) return;
            zbits.resize(tz);
            for (uint32_t bi = 0; bi < tz; ++bi) zbits[bi] = (buf_[p + bi / 8u] >> (bi % 8u)) & 1u;
            p += zbytes;
        }

        size_t curIdx = 0;
        size_t zi = 0;
        for (const auto& f : frags) {
            curIdx += f.skip;
            for (uint32_t k = 0; k < f.vn; ++k) {
                const bool isZero = f.hz ? (zi < zbits.size() && zbits[zi] != 0) : false;
                if (f.hz) ++zi;
                if (curIdx >= schema.size()) return;
                const PropDef& pd = schema[curIdx++];
                if (isZero) {
                    if (pd.name == "bVisible") out.bVisible = false;
                    else if (pd.name == "bHiddenInGame") out.bHiddenInGame = false;
                    else if (pd.name == "bHidden") out.bHidden = false;
                    else if (pd.name == "LODLevel") out.lodLevel = 0;
                    continue;
                }
                if (!ReadPropValue(p, end, pd, schemas, &out)) return;
            }
        }
    }

private:
    bool SkipStruct(size_t& p, size_t end, const std::string& st, const SchemaMap& schemas,
                    FVec3d* outVec = nullptr, FGuidKey* outGuid = nullptr) const
    {
        if (st == "Vector" || st == "Rotator") {
            if (p + 24 > end) return false;
            if (outVec) {
                RdBuf(buf_, len_, p, outVec->x);
                RdBuf(buf_, len_, p + 8, outVec->y);
                RdBuf(buf_, len_, p + 16, outVec->z);
            }
            p += 24;
            return true;
        }
        if (st == "Quat") { if (p + 32 > end) return false; p += 32; return true; }
        if (st == "Color") { if (p + 4 > end) return false; p += 4; return true; }
        if (st == "LinearColor") { if (p + 16 > end) return false; p += 16; return true; }
        if (st == "Guid") {
            if (p + 16 > end) return false;
            if (outGuid) {
                RdBuf(buf_, len_, p, outGuid->a);
                RdBuf(buf_, len_, p + 4, outGuid->b);
                RdBuf(buf_, len_, p + 8, outGuid->c);
                RdBuf(buf_, len_, p + 12, outGuid->d);
            }
            p += 16;
            return true;
        }
        if (st == "BoxSphereBounds") { if (p + 56 > end) return false; p += 56; return true; }
        if (st == "IntVector") { if (p + 12 > end) return false; p += 12; return true; }
        if (st == "IntPoint") { if (p + 8 > end) return false; p += 8; return true; }
        if (st == "Matrix" || st == "InstancedStaticMeshInstanceData") {
            if (p + 128 > end) return false;
            p += 128;
            return true;
        }
        if (st == "LightingChannels") { if (p + 1 > end) return false; p += 1; return true; }
        if (st == "StreamingTextureBuildInfo") { if (p + 12 > end) return false; p += 12; return true; }
        if (st == "CustomPrimitiveData") {
            int32_t cnt = 0;
            if (!RdBuf(buf_, len_, p, cnt) || cnt < 0 || cnt > 4096) return false;
            p += 4;
            if (p + static_cast<size_t>(cnt) * 4u > end) return false;
            p += static_cast<size_t>(cnt) * 4u;
            return true;
        }
        // Fallback: unversioned struct if we captured its schema (e.g. BodyInstance)
        const auto sit = schemas.find(st);
        if (sit == schemas.end()) return false;
        const auto& sc = sit->second;
        struct Frag { uint32_t skip, vn; bool hz; };
        std::vector<Frag> frags;
        bool hasZeros = false;
        while (p + 2 <= end) {
            uint16_t packed = 0;
            RdBuf(buf_, len_, p, packed);
            p += 2;
            const Frag f{static_cast<uint32_t>(packed & 0x7Fu), static_cast<uint32_t>((packed >> 9) & 0x7Fu),
                         (packed & 0x80u) != 0};
            frags.push_back(f);
            if (f.hz) hasZeros = true;
            if ((packed & 0x100u) != 0) break;
        }
        std::vector<uint8_t> zbits;
        if (hasZeros) {
            uint32_t tz = 0;
            for (const auto& f : frags)
                if (f.hz) tz += f.vn;
            const size_t zbytes = tz <= 8 ? 1u : (tz <= 16 ? 2u : static_cast<size_t>((tz + 31u) / 32u) * 4u);
            if (p + zbytes > end) return false;
            zbits.resize(tz);
            for (uint32_t bi = 0; bi < tz; ++bi) zbits[bi] = (buf_[p + bi / 8u] >> (bi % 8u)) & 1u;
            p += zbytes;
        }
        size_t ci = 0, zi = 0;
        for (const auto& f : frags) {
            ci += f.skip;
            for (uint32_t k = 0; k < f.vn; ++k) {
                const bool z = f.hz ? (zi < zbits.size() && zbits[zi] != 0) : false;
                if (f.hz) ++zi;
                if (ci >= sc.size()) return false;
                const PropDef& pd = sc[ci++];
                if (z) continue;
                if (!ReadPropValue(p, end, pd, schemas, nullptr)) return false;
            }
        }
        return true;
    }

    bool ReadPropValue(size_t& p, size_t end, const PropDef& pd, const SchemaMap& schemas, ParsedProps* out) const
    {
        if (p >= end) return false;
        switch (pd.kind) {
        case PropKind::Bool: {
            const bool v = buf_[p++] != 0;
            if (out) {
                if (pd.name == "bVisible") out->bVisible = v;
                else if (pd.name == "bHiddenInGame") out->bHiddenInGame = v;
                else if (pd.name == "bHidden") out->bHidden = v;
            }
            return true;
        }
        case PropKind::U8: {
            const size_t sz = (pd.elemSize == 2 || pd.elemSize == 4 || pd.elemSize == 8)
                                  ? static_cast<size_t>(pd.elemSize)
                                  : 1u;
            if (p + sz > end) return false;
            p += sz;
            return true;
        }
        case PropKind::U16:
            if (p + 2 > end) return false;
            p += 2;
            return true;
        case PropKind::I32:
        case PropKind::U32:
        case PropKind::F32: {
            if (p + 4 > end) return false;
            if (out && pd.name == "LODLevel") RdBuf(buf_, len_, p, out->lodLevel);
            p += 4;
            return true;
        }
        case PropKind::F64:
        case PropKind::I64:
            if (p + 8 > end) return false;
            p += 8;
            return true;
        case PropKind::Object: {
            int32_t fpi = 0;
            if (!RdBuf(buf_, len_, p, fpi)) return false;
            p += 4;
            if (out) {
                bool isExp = false;
                uint32_t eidx = 0;
                std::string pkg;
                if (ResolveFPackageIndex(fpi, isExp, eidx, pkg)) {
                    if (pd.name == "StaticMesh" && !isExp && !pkg.empty()) {
                        out->hasStaticMesh = true;
                        out->staticMesh = std::move(pkg);
                    } else if (pd.name == "AttachParent" && isExp) {
                        out->hasAttachParent = true;
                        out->attachParentExp = eidx;
                    }
                }
            }
            return true;
        }
        case PropKind::Name:
            if (p + 8 > end) return false;
            p += 8;
            return true;
        case PropKind::Str: {
            int32_t n = 0;
            if (!RdBuf(buf_, len_, p, n)) return false;
            p += 4;
            if (n < -100000 || n > 100000) return false;
            const size_t bytes = n < 0 ? static_cast<size_t>(-n) * 2u : static_cast<size_t>(n);
            if (p + bytes > end) return false;
            p += bytes;
            return true;
        }
        case PropKind::SoftObject: {
            if (p + 16 > end) return false;
            p += 16;
            PropDef strPd{};
            strPd.kind = PropKind::Str;
            return ReadPropValue(p, end, strPd, schemas, nullptr);
        }
        case PropKind::Struct: {
            FVec3d vec{};
            FGuidKey guid{};
            const bool wantVec = out && (pd.name == "RelativeLocation" || pd.name == "RelativeRotation" ||
                                         pd.name == "RelativeScale3D");
            const bool wantGuid = out && pd.name == "SourceCellGuid";
            if (!SkipStruct(p, end, pd.structName, schemas, wantVec ? &vec : nullptr, wantGuid ? &guid : nullptr))
                return false;
            if (wantVec) {
                if (pd.name == "RelativeLocation") { out->hasLoc = true; out->loc = vec; }
                else if (pd.name == "RelativeRotation") { out->hasRot = true; out->rot = vec; }
                else if (pd.name == "RelativeScale3D") { out->hasScale = true; out->scale = vec; }
            } else if (wantGuid) {
                out->hasSourceCellGuid = true;
                out->sourceCellGuid = guid;
            }
            return true;
        }
        case PropKind::Array: {
            int32_t cnt = 0;
            if (!RdBuf(buf_, len_, p, cnt) || cnt < 0 || cnt > 200000) return false;
            p += 4;
            const bool wantOv = out && pd.name == "OverrideMaterials" && pd.innerKind == PropKind::Object;
            if (wantOv) out->ovMats.reserve(static_cast<size_t>(cnt));
            PropDef elem{};
            elem.kind = pd.innerKind;
            elem.structName = pd.structName;
            elem.elemSize = 1;
            for (int32_t i = 0; i < cnt; ++i) {
                if (wantOv) {
                    int32_t fpi = 0;
                    if (!RdBuf(buf_, len_, p, fpi)) return false;
                    p += 4;
                    bool isExp = false;
                    uint32_t eidx = 0;
                    std::string pkg;
                    if (ResolveFPackageIndex(fpi, isExp, eidx, pkg) && !isExp) out->ovMats.push_back(std::move(pkg));
                    else out->ovMats.emplace_back();
                } else {
                    if (!ReadPropValue(p, end, elem, schemas, nullptr)) return false;
                }
            }
            return true;
        }
        default:
            return false;
        }
    }
};

// Extract PerInstanceSMData bulk-serialized 128-byte FMatrix44d array from an ISM export.
void ExtractIsmBulkMatrices(const ZenPackage& zp, const ZenExport& exp, std::vector<TRS>& outTrs)
{
    const size_t start = static_cast<size_t>(zp.hdrSz_) + static_cast<size_t>(exp.serOff);
    const size_t end = start + static_cast<size_t>(exp.serSz);
    if (start > zp.len_ || end > zp.len_ || end - start < 136) return;
    for (size_t off = start; off + 136 <= end; ++off) {
        uint32_t esz = 0, cnt = 0;
        RdBuf(zp.buf_, zp.len_, off, esz);
        RdBuf(zp.buf_, zp.len_, off + 4, cnt);
        if (esz == 128u && cnt >= 1u && cnt <= 30000u && off + 8u + static_cast<size_t>(cnt) * 128u <= end) {
            double m0[16]{};
            std::memcpy(m0, zp.buf_ + off + 8u, 128);
            if (std::fabs(m0[3]) < 1e-4 && std::fabs(m0[7]) < 1e-4 && std::fabs(m0[11]) < 1e-4 &&
                std::fabs(m0[15] - 1.0) < 1e-4) {
                outTrs.reserve(outTrs.size() + cnt);
                for (uint32_t k = 0; k < cnt; ++k) {
                    double m[16]{};
                    std::memcpy(m, zp.buf_ + off + 8u + static_cast<size_t>(k) * 128u, 128);
                    outTrs.push_back(Matrix44dToTRS(m));
                }
                return;
            }
        }
    }
}

// Extract tail FStaticMeshRenderData::Bounds (56-byte FBoxSphereBounds) from a cooked StaticMesh package.
bool ExtractStaticMeshExtent(IoStoreReader& store, std::string_view meshPkg,
                             std::unordered_map<std::string, FVec3d>& cache, FVec3d& outExt)
{
    const std::string key = ToLowerAscii(meshPkg);
    const auto it = cache.find(key);
    if (it != cache.end()) {
        outExt = it->second;
        return outExt.x >= 0.0;
    }
    FVec3d fail{-1.0, -1.0, -1.0};
    std::vector<uint8_t> raw;
    if (!store.ReadPkg(meshPkg, raw)) {
        cache[key] = fail;
        return false;
    }
    ZenPackage zp;
    if (!zp.Parse(store, raw)) {
        cache[key] = fail;
        return false;
    }
    for (const auto& exp : zp.exports_) {
        if (exp.cls != "StaticMesh") continue;
        const size_t p0 = static_cast<size_t>(zp.hdrSz_) + static_cast<size_t>(exp.serOff);
        const size_t end = p0 + static_cast<size_t>(exp.serSz);
        if (p0 > zp.len_ || end > zp.len_ || end - p0 < 56) continue;
        const size_t lo = end > p0 + 360u ? end - 360u : p0;
        const size_t hi = end > p0 + 100u ? end - 100u : (end - 56u);
        for (size_t off = hi;; --off) {
            if (off + 56u <= end) {
                double vals[7]{};
                std::memcpy(vals, zp.buf_ + off, 56);
                const double rad = vals[6];
                if (rad >= 0.5 && rad <= 200000.0) {
                    const double ox = vals[0], oy = vals[1], oz = vals[2];
                    const double ex = vals[3], ey = vals[4], ez = vals[5];
                    auto okE = [](double e) { return e == 0.0 || (e >= 0.05 && e <= 200000.0); };
                    auto okO = [](double o) { return o == 0.0 || (std::fabs(o) >= 1e-4 && std::fabs(o) <= 100000.0); };
                    if (okE(ex) && okE(ey) && okE(ez) && okO(ox) && okO(oy) && okO(oz)) {
                        const double diag = std::sqrt(ex * ex + ey * ey + ez * ez);
                        const double maxE = std::max({ex, ey, ez});
                        if (diag >= 0.5 && rad >= maxE * 0.98 && rad <= diag * 1.02) {
                            outExt = {ex, ey, ez};
                            cache[key] = outExt;
                            return true;
                        }
                    }
                }
            }
            if (off == lo) break;
        }
    }
    cache[key] = fail;
    return false;
}

struct BpMeshTmpl {
    std::string compName;
    std::string meshPkg;
    TRS trs;
    std::vector<std::string> ovMats;
    std::vector<TRS> ismLocalInsts;
};

const std::vector<BpMeshTmpl>& GetBlueprintMeshes(IoStoreReader& store, std::string_view bpPkg,
                                                  const SchemaMap& schemas,
                                                  std::unordered_map<std::string, std::vector<BpMeshTmpl>>& cache)
{
    const std::string key = ToLowerAscii(bpPkg);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::vector<BpMeshTmpl> list;
    std::vector<uint8_t> raw;
    if (store.ReadPkg(bpPkg, raw)) {
        ZenPackage zp;
        if (zp.Parse(store, raw)) {
            for (const auto& exp : zp.exports_) {
                if (exp.cls != "StaticMeshComponent" && exp.cls != "InstancedStaticMeshComponent" &&
                    exp.cls != "HierarchicalInstancedStaticMeshComponent") {
                    continue;
                }
                ParsedProps pr{};
                zp.ReadProps(exp, exp.cls, schemas, pr);
                if (!pr.hasStaticMesh || !pr.bVisible || pr.bHiddenInGame) continue;
                BpMeshTmpl tmpl{};
                tmpl.compName = exp.name;
                constexpr std::string_view kGenSfx = "_GEN_VARIABLE";
                if (tmpl.compName.size() > kGenSfx.size() &&
                    tmpl.compName.compare(tmpl.compName.size() - kGenSfx.size(), kGenSfx.size(), kGenSfx) == 0) {
                    tmpl.compName.resize(tmpl.compName.size() - kGenSfx.size());
                }
                tmpl.meshPkg = std::move(pr.staticMesh);
                tmpl.trs = {pr.loc, pr.rot, pr.scale};
                tmpl.ovMats = std::move(pr.ovMats);
                if (exp.cls != "StaticMeshComponent") ExtractIsmBulkMatrices(zp, exp, tmpl.ismLocalInsts);
                list.push_back(std::move(tmpl));
            }
        }
    }
    return cache.emplace(key, std::move(list)).first->second;
}

// Two-tier category / quest-safety / size classifier:
//  - Rejects foliage, clutter, FX, alpha cards (thatch/lilypads/bedrolls/moss), collision/proxy meshes,
//    and quest/enable-parent/destructible/trap ghost risks (Oblivion-plane lava rocks, Kvatch siege pieces,
//    fracture chunks, traps/switches/levers).
//  - Classifies remaining solid geometry into:
//      Tier 0 (Landmark, 768 m): buildings, ruins, arches, bridges, rune stones, obelisks, docks, shrines
//                                (>= 3.5 m) and giant cliffs (>= 8.0 m).
//      Tier 1 (Detail,   320 m): fences, boardwalks, railings, sidewalks, planks, small ruins (>= 1.2 m)
//                                and medium rocks (>= 3.5 m).
enum class TierClass : uint8_t { Skip = 0, Landmark = 1, Detail = 2 };

TierClass ClassifyCandidate(std::string_view meshPkg, std::string_view actorCls, const double dims[3])
{
    const std::string lo = ToLowerAscii(meshPkg);
    const std::string ac = ToLowerAscii(actorCls);
    if (ac.find("cvista") != std::string::npos || ac.find("vista") != std::string::npos ||
        ac.find("obliviongate") != std::string::npos || ac.find("siegecrawler") != std::string::npos ||
        ac.find("vtrap") != std::string::npos || ac.find("_trap") != std::string::npos ||
        ac.find("trap_") != std::string::npos) {
        return TierClass::Skip;
    }

    const size_t sl = lo.rfind('/');
    const std::string_view bn = sl == std::string_view::npos ? std::string_view(lo) : std::string_view(lo).substr(sl + 1);
    if (bn == "cube" || bn == "sphere" || bn == "plane" || bn == "planemesh" || bn == "cylinder" ||
        bn == "cone" || bn == "sm_cube" || bn == "sm_plane") {
        return TierClass::Skip;
    }

    static constexpr std::string_view kSkipDirs[] = {
        "/plants/", "/foliage/", "/trees/", "/grass/", "/clutter/", "/fx/", "/vfx/",
        "/decals/", "/volumes/", "/water/", "/vista", "/debris/",
        "/oblivion/", "/oblivionplane/", "/oblivion_plane/", "/kvatch/siege", "/siege/",
    };
    for (std::string_view d : kSkipDirs) {
        if (lo.find(d) != std::string::npos) return TierClass::Skip;
    }

    static constexpr std::string_view kSkipBase[] = {
        "_col", "collision", "vfx", "fx_", "_fx", "fog", "cloud", "waterplane", "waterfall",
        "decal", "trigger", "volume", "occluder", "lightcone", "godray", "smoke", "dust",
        "mist", "fire", "flame", "spark", "sm_proxy_", "proxy_", "candle", "flora", "grass",
        "fern", "shrub", "bush", "vine", "kelp", "cypressknee", "mushroom",
        "subplane", "thatchcard", "thatch_card", "cards_", "_cards", "lilypad",
        "sleepingmat", "bedroll", "landscapelog", "mosspile", "moss_pile",
        "rock_lava", "lavarock", "kvatchspiked", "woodbarricade", "_chunk0", "_chunk1", "_chunk_",
        "fracture", "siegecrawler", "traprotten", "trap_", "_trap", "switch", "lever",
        "portcullis", "obliviongate", "obgate",
    };
    for (std::string_view s : kSkipBase) {
        if (bn.find(s) != std::string::npos) return TierClass::Skip;
    }

    const bool isRock = lo.find("/rocks/") != std::string::npos || lo.find("/landscape/") != std::string::npos ||
                        bn.find("rock") != std::string::npos || bn.find("cliff") != std::string::npos ||
                        bn.find("boulder") != std::string::npos;
    if (isRock) {
        if (dims[2] >= kLandmarkRockMaxCm && dims[1] >= kLandmarkRockMidCm && dims[0] >= kLandmarkRockMinCm) {
            return TierClass::Landmark;
        }
        if (dims[2] >= kDetailRockMaxCm && dims[1] >= kDetailRockMidCm && dims[0] >= kDetailRockMinCm) {
            return TierClass::Detail;
        }
        return TierClass::Skip;
    }

    // Thin surface / linear architecture pieces (fences, boardwalks, railings, sidewalks, planks) stay in the
    // 320 m Detail tier so they never pop at 128 m without bloating the 768 m landmark ring.
    static constexpr std::string_view kDetailOnlyStruct[] = {
        "board_walk", "boardwalk", "plank", "fence", "railing", "handrail", "sidewalk",
    };
    bool forceDetail = false;
    for (std::string_view s : kDetailOnlyStruct) {
        if (bn.find(s) != std::string::npos) {
            forceDetail = true;
            break;
        }
    }

    if (!forceDetail && dims[2] >= kLandmarkStructMaxCm && dims[1] >= kLandmarkStructMidCm &&
        dims[0] >= kLandmarkStructMinCm) {
        return TierClass::Landmark;
    }

    if (dims[2] >= kDetailStructMaxCm && dims[1] >= kDetailStructMidCm && dims[0] >= kDetailStructMinCm) {
        // Skip small interactive doors/gates in detail tier unless they are static frames/arches/walls/fences
        if (bn.find("door") != std::string::npos || bn.find("gate") != std::string::npos) {
            const bool isStaticFrame =
                bn.find("frame") != std::string::npos || bn.find("arch") != std::string::npos ||
                bn.find("house") != std::string::npos || bn.find("wall") != std::string::npos ||
                bn.find("pillar") != std::string::npos || bn.find("post") != std::string::npos ||
                bn.find("fence") != std::string::npos || bn.find("castlegate") != std::string::npos;
            if (!isStaticFrame) return TierClass::Skip;
        }
        return TierClass::Detail;
    }
    return TierClass::Skip;
}

// ---- Spatial hash for HLOD0/HLOD1/Persistent deduplication ----
struct SpatialKey {
    uint64_t meshHash = 0;
    int32_t bx = 0, by = 0;
    bool operator==(const SpatialKey& o) const noexcept { return meshHash == o.meshHash && bx == o.bx && by == o.by; }
};

struct SpatialKeyHash {
    size_t operator()(const SpatialKey& k) const noexcept
    {
        uint64_t h = k.meshHash ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.bx)) * 0x9E3779B185EBCA87ULL);
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.by)) * 0xC2B2AE3D27D4EB4FULL;
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

uint64_t HashString64(std::string_view s) noexcept
{
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(std::tolower(c));
        h *= 1099511628211ULL;
    }
    return h;
}

// ---- Atomic Binary Disk Cache (OblivionPerfFix-hlodgap-<MapName>.bin) ----
struct FileStamp {
    uint64_t size = 0;
    uint64_t mtime = 0;
    bool ok = false;
};

FileStamp GetFileStamp(const std::wstring& path)
{
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fad)) return {};
    FileStamp st{};
    st.size = (static_cast<uint64_t>(fad.nFileSizeHigh) << 32) | fad.nFileSizeLow;
    st.mtime = (static_cast<uint64_t>(fad.ftLastWriteTime.dwHighDateTime) << 32) | fad.ftLastWriteTime.dwLowDateTime;
    st.ok = true;
    return st;
}

struct CacheHeader {
    uint32_t magic = kCacheMagic;
    uint32_t version = kCacheVersion;
    uint64_t utocSize = 0, utocMtime = 0;
    uint64_t gucasSize = 0, gucasMtime = 0;
    uint32_t mainCellCount = 0;
    uint32_t hlodCellCount = 0;
    uint32_t numGapCells = 0;
    uint32_t filterTag = kFilterPolicyTag;
};

template <class T>
void BinWrite(std::vector<uint8_t>& out, const T& v)
{
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

void BinWriteStr(std::vector<uint8_t>& out, std::string_view s)
{
    const uint32_t n = static_cast<uint32_t>(s.size());
    BinWrite(out, n);
    out.insert(out.end(), reinterpret_cast<const uint8_t*>(s.data()),
               reinterpret_cast<const uint8_t*>(s.data()) + n);
}

template <class T>
bool BinRead(const uint8_t* buf, size_t len, size_t& pos, T& v)
{
    if (pos + sizeof(T) > len) return false;
    std::memcpy(&v, buf + pos, sizeof(T));
    pos += sizeof(T);
    return true;
}

bool BinReadStr(const uint8_t* buf, size_t len, size_t& pos, std::string& s)
{
    uint32_t n = 0;
    if (!BinRead(buf, len, pos, n) || n > 65536u || pos + n > len) return false;
    s.assign(reinterpret_cast<const char*>(buf + pos), n);
    pos += n;
    return true;
}

bool SaveCacheAtomic(const std::wstring& path, const CacheHeader& hdr, const GapIndex& idx)
{
    std::vector<uint8_t> buf;
    buf.reserve(512 * 1024);
    BinWrite(buf, hdr);
    for (const auto& c : idx.cells) {
        BinWrite(buf, c.guid);
        BinWrite(buf, c.centerX);
        BinWrite(buf, c.centerY);
        BinWrite(buf, c.centerZ);
        BinWrite(buf, c.extent);
        const uint8_t hasH = c.hasExistingHlod0 ? 1u : 0u;
        BinWrite(buf, hasH);
        const uint32_t nb = static_cast<uint32_t>(c.batches.size());
        BinWrite(buf, nb);
        for (const auto& b : c.batches) {
            BinWriteStr(buf, b.meshPkgPath);
            BinWrite(buf, b.isDetailTier);
            BinWrite(buf, b.maxDimCm);
            const uint32_t nm = static_cast<uint32_t>(b.ovMatPkg.size());
            BinWrite(buf, nm);
            for (const auto& m : b.ovMatPkg) BinWriteStr(buf, m);
            const uint32_t ni = static_cast<uint32_t>(b.instances.size());
            BinWrite(buf, ni);
            for (const auto& inst : b.instances) BinWrite(buf, inst);
        }
    }
    const std::wstring tmp = path + L".tmp";
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const BOOL ok = WriteFile(h, buf.data(), static_cast<DWORD>(buf.size()), &written, nullptr) &&
                    written == buf.size();
    CloseHandle(h);
    if (!ok) {
        DeleteFileW(tmp.c_str());
        return false;
    }
    if (!MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmp.c_str());
        return false;
    }
    return true;
}

std::shared_ptr<GapIndex> TryLoadCache(const std::wstring& path, const std::string& mapName,
                                       const FileStamp& utocSt, const FileStamp& gucasSt,
                                       uint32_t mainCnt, uint32_t hlodCnt)
{
    std::vector<uint8_t> buf;
    if (!IoStoreReader::ReadWholeFile(path, buf)) return nullptr;
    size_t pos = 0;
    CacheHeader hdr{};
    if (!BinRead(buf.data(), buf.size(), pos, hdr)) return nullptr;
    if (hdr.magic != kCacheMagic || hdr.version != kCacheVersion || hdr.filterTag != kFilterPolicyTag ||
        hdr.utocSize != utocSt.size || hdr.utocMtime != utocSt.mtime ||
        hdr.gucasSize != gucasSt.size || hdr.gucasMtime != gucasSt.mtime ||
        hdr.mainCellCount != mainCnt || hdr.hlodCellCount != hlodCnt || hdr.numGapCells > 100000u) {
        return nullptr;
    }
    auto idx = std::make_shared<GapIndex>();
    idx->mapName = mapName;
    idx->fromCache = true;
    idx->cells.reserve(hdr.numGapCells);
    idx->byGuid.reserve(hdr.numGapCells);
    for (uint32_t ci = 0; ci < hdr.numGapCells; ++ci) {
        GapCellData c{};
        uint8_t hasH = 0;
        uint32_t nb = 0;
        if (!BinRead(buf.data(), buf.size(), pos, c.guid) ||
            !BinRead(buf.data(), buf.size(), pos, c.centerX) ||
            !BinRead(buf.data(), buf.size(), pos, c.centerY) ||
            !BinRead(buf.data(), buf.size(), pos, c.centerZ) ||
            !BinRead(buf.data(), buf.size(), pos, c.extent) ||
            !BinRead(buf.data(), buf.size(), pos, hasH) ||
            !BinRead(buf.data(), buf.size(), pos, nb) || nb > 4096u) {
            return nullptr;
        }
        c.hasExistingHlod0 = hasH != 0;
        c.batches.resize(nb);
        for (uint32_t bi = 0; bi < nb; ++bi) {
            auto& b = c.batches[bi];
            uint32_t nm = 0, ni = 0;
            if (!BinReadStr(buf.data(), buf.size(), pos, b.meshPkgPath) ||
                !BinRead(buf.data(), buf.size(), pos, b.isDetailTier) ||
                !BinRead(buf.data(), buf.size(), pos, b.maxDimCm) ||
                !BinRead(buf.data(), buf.size(), pos, nm) || nm > 64u) {
                return nullptr;
            }
            b.meshAssetPath = MakeAssetPath(b.meshPkgPath);
            b.meshPkgW = Utf8ToWide(b.meshPkgPath);
            b.meshAssetW = Utf8ToWide(b.meshAssetPath);
            b.ovMatPkg.resize(nm);
            b.ovMatAsset.resize(nm);
            b.ovMatPkgW.resize(nm);
            b.ovMatAssetW.resize(nm);
            for (uint32_t mi = 0; mi < nm; ++mi) {
                if (!BinReadStr(buf.data(), buf.size(), pos, b.ovMatPkg[mi])) return nullptr;
                if (!b.ovMatPkg[mi].empty()) {
                    b.ovMatAsset[mi] = MakeAssetPath(b.ovMatPkg[mi]);
                    b.ovMatPkgW[mi] = Utf8ToWide(b.ovMatPkg[mi]);
                    b.ovMatAssetW[mi] = Utf8ToWide(b.ovMatAsset[mi]);
                }
            }
            if (!BinRead(buf.data(), buf.size(), pos, ni) || ni > 65536u) return nullptr;
            b.instances.resize(ni);
            for (uint32_t ii = 0; ii < ni; ++ii) {
                if (!BinRead(buf.data(), buf.size(), pos, b.instances[ii])) return nullptr;
            }
            if (b.isDetailTier) {
                c.hasDetailBatches = true;
                idx->detailBatches += 1;
                idx->detailInstances += ni;
            } else {
                c.hasLandmarkBatches = true;
                idx->landmarkBatches += 1;
                idx->landmarkInstances += ni;
            }
            idx->totalBatches += 1;
            idx->totalInstances += ni;
        }
        const size_t cellIdx = idx->cells.size();
        idx->byGuid[c.guid] = cellIdx;
        if (!c.hasExistingHlod0 && c.hasLandmarkBatches) idx->orphanLandmarkCellIndices.push_back(cellIdx);
        if (c.hasDetailBatches) idx->detailCellIndices.push_back(cellIdx);
        idx->cells.push_back(std::move(c));
    }
    return idx;
}

// ---- Runtime Game-Thread Reflection & UFunction Cache ----
struct FuncBinding {
    uint8_t* fn = nullptr;
    uint16_t parmsSize = 0;
    int32_t off[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint8_t boolMask[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    bool ok() const noexcept { return fn != nullptr && parmsSize <= 256; }
};

struct ObjectRef {
    uint8_t* ptr = nullptr;
    const uint8_t* cls = nullptr;
    const uint8_t* outer = nullptr;
    int32_t idx = -1;
};

enum class WorkKind : uint8_t { CaseA = 0, CaseB = 1, CaseD = 2 };

struct ActiveBatchWork {
    WorkKind kind = WorkKind::CaseA;
    FGuidKey guid{};
    ObjectRef hostActor{};
    ObjectRef attachRoot{};
    size_t cellIdx = 0;
    size_t batchIdx = 0;
    uint64_t nextProbeTick = 0;
};

struct ActiveManagedCell {
    FGuidKey guid{};
    std::vector<ObjectRef> comps;
    bool visible = true;
};

struct State {
    bool installed = false;
    std::atomic<bool> enabled{false};
    std::atomic<bool> stopWorker{false};
    std::atomic<uint64_t> activeSerial{0};
    std::wstring modDir;
    std::wstring paksDir;

    // Hooked / resolved game functions
    RegisterHlodFn origRegisterHlod = nullptr;
    UnregisterHlodFn origUnregisterHlod = nullptr;
    LevelEventFn origOnLevelShown = nullptr;
    LevelEventFn origOnLevelHidden = nullptr;
    OodleDecompressFn oodleDecompress = nullptr;
    ProcessEventFn processEvent = nullptr;
    guard::FNameFn fnameCtor = nullptr;
    uint8_t* objArray = nullptr;
    SetPathFn setPath = nullptr;
    ResolveFn resolveObj = nullptr;
    FreeFn fmemFree = nullptr;
    LoadAsyncFn loadAsync = nullptr;

    // Live reflected UClass pointers & property offsets (Game Thread only)
    bool reflResolved = false;
    const uint8_t* clsWorld = nullptr;
    const uint8_t* clsLevel = nullptr;
    const uint8_t* clsActor = nullptr;
    const uint8_t* clsHlod = nullptr;
    const uint8_t* clsIsm = nullptr;
    const uint8_t* clsSceneComp = nullptr;
    const uint8_t* clsPrimComp = nullptr;
    const uint8_t* clsStaticMeshComp = nullptr;
    const uint8_t* clsActorComp = nullptr;
    const uint8_t* clsWpCell = nullptr;
    const uint8_t* clsWpCellDataSH = nullptr;
    const uint8_t* clsPlayerController = nullptr;

    int32_t offLevelOwningWorld = -1;
    int32_t offLevelWorldSettings = -1;
    uint32_t offLevelVisByte = 0;
    uint8_t offLevelVisMask = 0;
    int32_t offWorldPersistentLevel = -1;
    int32_t offActorRootComp = -1;
    int32_t offSceneMobility = -1;
    uint32_t offSceneVisByte = 0;
    uint8_t offSceneVisMask = 0;
    uint32_t offSceneAbsLocByte = 0;
    uint8_t offSceneAbsLocMask = 0;
    uint32_t offSceneAbsRotByte = 0;
    uint8_t offSceneAbsRotMask = 0;
    uint32_t offSceneAbsScaleByte = 0;
    uint8_t offSceneAbsScaleMask = 0;
    uint32_t offPrimDfByte = 0;
    uint8_t offPrimDfMask = 0;
    uint32_t offPrimRtByte = 0;
    uint8_t offPrimRtMask = 0;
    uint32_t offPrimCastShadowByte = 0;
    uint8_t offPrimCastShadowMask = 0;
    uint32_t offPrimCastDynShadowByte = 0;
    uint8_t offPrimCastDynShadowMask = 0;
    uint32_t offPrimCastContactShadowByte = 0;
    uint8_t offPrimCastContactShadowMask = 0;
    uint32_t offPrimNoStreamTexByte = 0;
    uint8_t offPrimNoStreamTexMask = 0;
    int32_t offPrimLdMaxDrawDist = -1;
    int32_t offPrimCachedMaxDrawDist = -1;
    int32_t offSmStreamDistMul = -1;
    int32_t offSceneRelLoc = -1;
    uint32_t offCompNavByte = 0;
    uint8_t offCompNavMask = 0;
    int32_t offHlodLodLevel = -1;
    int32_t offHlodSourceGuid = -1;
    int32_t offCellGuid = 0x60;
    int32_t offCellRuntimeData = -1;
    int32_t offCellLevelStreaming = -1;
    int32_t offLsLoadedLevel = -1;
    int32_t offCdPos = -1;
    int32_t offCdExtent = -1;
    int32_t offCdLevel = -1;
    int32_t offCdGridName = -1;
    int32_t offPcPawn = -1;
    int32_t offPcCamMgr = -1;

    FuncBinding fnAddCompByClass;
    FuncBinding fnFinishAddComp;
    FuncBinding fnSetMobility;
    FuncBinding fnSetCollisionEnabled;
    FuncBinding fnSetStaticMesh;
    FuncBinding fnSetMaterial;
    FuncBinding fnAttachToComp;
    FuncBinding fnSetVisibility;
    FuncBinding fnAddInstance;
    FuncBinding fnDestroyComp;
    ue::NameId nameNone{};

    // World & GapIndex state
    uint8_t* activeWorld = nullptr;
    ObjectRef activeWorldSettings{};
    std::string activeMapName;
    uint64_t worldSerial = 0;
    std::shared_ptr<const GapIndex> activeIndex;
    bool indexAppliedToExistingHlods = false;

    // Worker sync
    std::mutex workerMu;
    HANDLE workerThread = nullptr;
    std::shared_ptr<const GapIndex> completedIndex;
    uint64_t completedSerial = 0;

    // Game-Thread runtime tracking (all strictly bounded by active cells in range)
    std::unordered_map<FGuidKey, ObjectRef, FGuidHash> registeredHlod0s;        // active LOD0 HLOD actors
    std::unordered_set<FGuidKey, FGuidHash> injectedHlod0Guids;                 // already queued/injected Case A
    std::unordered_map<FGuidKey, std::vector<ObjectRef>, FGuidHash> caseAComps; // live Case A components per HLOD cell
    std::unordered_set<FGuidKey, FGuidHash> shownCellGuids;                     // MainGrid cells currently visible
    std::unordered_map<FGuidKey, ActiveManagedCell, FGuidHash> activeOrphans;   // Case B landmarks (768 m)
    std::unordered_map<FGuidKey, ActiveManagedCell, FGuidHash> activeDetails;   // Case D details (320 m)
    std::vector<ActiveBatchWork> workQueue;
    size_t queueCursor = 0;
    std::unordered_map<std::string, ObjectRef> assetCache;
    std::unordered_map<std::string, uint64_t> asyncReqTimes;
    uint64_t qpcFreq = 0;
    uint64_t lastTickQpc = 0;
    uint64_t avgFrameUs = 0;
    bool haveLastCam = false;
    FVec3d lastCamPos{};
    uint64_t lastCamTickMs = 0;
    double camVelX = 0.0;
    double camVelY = 0.0;
    bool lastEnabledState = true;
    uint32_t frameCounter = 0;
    uint32_t logDetailBudget = 8;

    // Stats (all atomics — read lock-free by MonitorThread)
    std::atomic<uint64_t> statMapsScanned{0};
    std::atomic<uint64_t> statCacheHits{0};
    std::atomic<uint64_t> statCaseAIsms{0};
    std::atomic<uint64_t> statCaseAInsts{0};
    std::atomic<uint64_t> statCaseBIsms{0};
    std::atomic<uint64_t> statCaseBInsts{0};
    std::atomic<uint64_t> statCaseDIsms{0};
    std::atomic<uint64_t> statCaseDInsts{0};
    std::atomic<uint64_t> statAsyncReqs{0};
    std::atomic<uint64_t> statPrefetchReqs{0};
    std::atomic<uint64_t> statOrphanToggles{0};
    std::atomic<uint64_t> statOrphanDestroyed{0};
    std::atomic<uint64_t> statDetailDestroyed{0};
    std::atomic<size_t> statPendingQ{0};
} g;

// ---- Safe ObjectRef helpers (Game Thread only) ----
ObjectRef MakeRef(uint8_t* obj) noexcept
{
    ObjectRef r{};
    if (!obj || !g.objArray) return r;
    int32_t idx = -1;
    if (!util::SafeReadAt(obj, static_cast<ptrdiff_t>(ue::kObjInternalIndex), idx) || idx < 0) return r;
    r.ptr = obj;
    r.cls = ue::ClassOf(obj);
    r.outer = ue::OuterOf(obj);
    r.idx = idx;
    return r;
}

uint8_t* ResolveRef(const ObjectRef& r) noexcept
{
    if (!r.ptr || r.idx < 0 || !g.objArray) return nullptr;
    uint8_t* cur = nullptr;
    int32_t flags = 0;
    if (!guard::ReadObjectItem(g.objArray, r.idx, &cur, &flags)) return nullptr;
    if (cur != r.ptr || (flags & guard::kItemDead) != 0) return nullptr;
    if (ue::ClassOf(cur) != r.cls || ue::OuterOf(cur) != r.outer) return nullptr;
    return cur;
}

bool SafeCallProcessEvent(void* obj, void* fn, void* parms) noexcept
{
    if (!obj || !fn || !g.processEvent) return false;
    __try {
        g.processEvent(obj, fn, parms);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void* ResolveWideNonBlocking(const wchar_t* w, int32_t len) noexcept
{
    SoftPath sp{};
    FView v{w, len};
    void* obj = nullptr;
    __try {
        g.setPath(&sp, &v);
        obj = g.resolveObj(&sp);
        if (sp.sub.data && g.fmemFree) g.fmemFree(sp.sub.data);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        obj = nullptr;
    }
    return obj;
}

bool LoadPkgWideAsync(const std::wstring& w) noexcept
{
    if (w.size() < 2) return false;
    const int32_t len = static_cast<int32_t>(w.size());
    FStr name{const_cast<wchar_t*>(w.c_str()), len + 1, len + 1};
    uint64_t delegate[2] = {0, 0};
    __try {
        g.loadAsync(&name, delegate, kAsyncLowPriority, 0, -1);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool RequestPkgAsync(const std::string& pkgPath, const std::wstring& pkgW)
{
    if (!g.loadAsync || pkgPath.empty() || pkgW.size() < 2) return false;
    const uint64_t now = GetTickCount64();
    auto it = g.asyncReqTimes.find(pkgPath);
    if (it != g.asyncReqTimes.end() && now - it->second < kAsyncRetryMs) return false;
    g.asyncReqTimes[pkgPath] = now;
    if (LoadPkgWideAsync(pkgW)) {
        g.statAsyncReqs.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

// ---- Live Reflection Setup (runs once on Game Thread when first HLOD/Level event arrives) ----
const uint8_t* FindClassByName(std::string_view name) noexcept
{
    if (!g.objArray) return nullptr;
    int32_t num = 0;
    if (!util::SafeReadAt(g.objArray, static_cast<ptrdiff_t>(guard::kArrayNum), num) || num <= 0) return nullptr;
    const uint8_t* const pool = ue::GetFNamePool();
    if (!pool) return nullptr;
    for (int32_t i = 0; i < num; ++i) {
        uint8_t* obj = nullptr;
        int32_t flags = 0;
        if (!guard::ReadObjectItem(g.objArray, i, &obj, &flags) || !obj || (flags & guard::kItemDead)) continue;
        if (!guard::PoolObjectNameIs(pool, obj, name)) continue;
        const uint8_t* cls = ue::ClassOf(obj);
        if (cls && (guard::PoolObjectNameIs(pool, cls, "Class") || guard::PoolObjectNameIs(pool, cls, "ScriptStruct")))
            return obj;
    }
    return nullptr;
}

bool BindFunction(const uint8_t* cls, std::string_view fnName, std::initializer_list<std::string_view> paramNames,
                  FuncBinding& out)
{
    out = {};
    if (!cls) return false;
    const uint8_t* fn = ue::FindFunctionByName(cls, fnName, true);
    if (!fn) return false;
    uint16_t psz = 0;
    if (!util::SafeReadAt(fn, static_cast<ptrdiff_t>(ue::kFuncParmsSize), psz) || psz > 256u) return false;
    out.fn = const_cast<uint8_t*>(fn);
    out.parmsSize = psz;
    int idx = 0;
    for (std::string_view pn : paramNames) {
        if (idx >= 8) break;
        const uint8_t* prop = ue::FindPropertyByName(fn, pn, false);
        if (!prop) return false;
        int32_t off = -1;
        if (!util::SafeReadAt(prop, static_cast<ptrdiff_t>(ue::kPropOffset), off) || off < 0 || off >= psz)
            return false;
        out.off[idx] = off;
        uint8_t bm = 1;
        if (util::SafeReadAt(prop, static_cast<ptrdiff_t>(guard::kBoolByteMask), bm) && bm != 0) out.boolMask[idx] = bm;
        ++idx;
    }
    return true;
}

bool EnsureReflection()
{
    if (g.reflResolved) return true;
    if (!g.objArray || !ue::GetFNamePool()) return false;

    g.clsWorld = FindClassByName("World");
    g.clsLevel = FindClassByName("Level");
    g.clsActor = FindClassByName("Actor");
    g.clsHlod = FindClassByName("WorldPartitionHLOD");
    g.clsIsm = FindClassByName("InstancedStaticMeshComponent");
    g.clsSceneComp = FindClassByName("SceneComponent");
    g.clsPrimComp = FindClassByName("PrimitiveComponent");
    g.clsStaticMeshComp = FindClassByName("StaticMeshComponent");
    g.clsActorComp = FindClassByName("ActorComponent");
    g.clsWpCell = FindClassByName("WorldPartitionRuntimeCell");
    g.clsWpCellDataSH = FindClassByName("WorldPartitionRuntimeCellDataSpatialHash");
    g.clsPlayerController = FindClassByName("PlayerController");

    if (!g.clsWorld || !g.clsLevel || !g.clsActor || !g.clsHlod || !g.clsIsm || !g.clsSceneComp ||
        !g.clsPrimComp || !g.clsStaticMeshComp || !g.clsActorComp || !g.clsWpCell || !g.clsWpCellDataSH) {
        return false;
    }

    g.offLevelOwningWorld = ue::PropOffsetByName(g.clsLevel, "OwningWorld", 8);
    g.offLevelWorldSettings = ue::PropOffsetByName(g.clsLevel, "WorldSettings", 8);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsLevel, "bIsVisible"), 0, &g.offLevelVisByte, &g.offLevelVisMask);
    g.offWorldPersistentLevel = ue::PropOffsetByName(g.clsWorld, "PersistentLevel", 8);
    g.offActorRootComp = ue::PropOffsetByName(g.clsActor, "RootComponent", 8);
    g.offSceneMobility = ue::PropOffsetByName(g.clsSceneComp, "Mobility", 1);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsSceneComp, "bVisible"), 0, &g.offSceneVisByte, &g.offSceneVisMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsSceneComp, "bAbsoluteLocation"), 0, &g.offSceneAbsLocByte, &g.offSceneAbsLocMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsSceneComp, "bAbsoluteRotation"), 0, &g.offSceneAbsRotByte, &g.offSceneAbsRotMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsSceneComp, "bAbsoluteScale"), 0, &g.offSceneAbsScaleByte, &g.offSceneAbsScaleMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsPrimComp, "bAffectDistanceFieldLighting"), 0, &g.offPrimDfByte, &g.offPrimDfMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsPrimComp, "bVisibleInRayTracing"), 0, &g.offPrimRtByte, &g.offPrimRtMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsPrimComp, "CastShadow"), 0, &g.offPrimCastShadowByte, &g.offPrimCastShadowMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsPrimComp, "bCastDynamicShadow"), 0, &g.offPrimCastDynShadowByte, &g.offPrimCastDynShadowMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsPrimComp, "bCastContactShadow"), 0, &g.offPrimCastContactShadowByte, &g.offPrimCastContactShadowMask);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsPrimComp, "bHasNoStreamableTextures"), 0, &g.offPrimNoStreamTexByte, &g.offPrimNoStreamTexMask);
    g.offPrimLdMaxDrawDist = ue::PropOffsetByName(g.clsPrimComp, "LDMaxDrawDistance", 4);
    g.offPrimCachedMaxDrawDist = ue::PropOffsetByName(g.clsPrimComp, "CachedMaxDrawDistance", 4);
    g.offSmStreamDistMul = ue::PropOffsetByName(g.clsStaticMeshComp, "StreamingDistanceMultiplier", 4);
    g.offSceneRelLoc = ue::PropOffsetByName(g.clsSceneComp, "RelativeLocation", 24);
    guard::ReadBoolPropBit(ue::FindPropertyByName(g.clsActorComp, "bCanEverAffectNavigation"), 0, &g.offCompNavByte,
                           &g.offCompNavMask);
    g.offHlodLodLevel = ue::PropOffsetByName(g.clsHlod, "LODLevel", 4);
    g.offHlodSourceGuid = ue::PropOffsetByName(g.clsHlod, "SourceCellGuid", 16);
    if (const int32_t cg = ue::PropOffsetByName(g.clsWpCell, "CellGuid", 16); cg > 0) g.offCellGuid = cg;
    g.offCellRuntimeData = ue::PropOffsetByName(g.clsWpCell, "RuntimeCellData", 8);
    if (const uint8_t* clsLsc = FindClassByName("WorldPartitionRuntimeLevelStreamingCell")) {
        g.offCellLevelStreaming = ue::PropOffsetByName(clsLsc, "LevelStreaming", 8);
    }
    if (const uint8_t* clsLs = FindClassByName("LevelStreaming")) {
        g.offLsLoadedLevel = ue::PropOffsetByName(clsLs, "LoadedLevel", 8);
    }
    g.offCdPos = ue::PropOffsetByName(g.clsWpCellDataSH, "Position", 24);
    if (g.offCdPos < 0) g.offCdPos = ue::PropOffsetByName(g.clsWpCellDataSH, "position", 24);
    g.offCdExtent = ue::PropOffsetByName(g.clsWpCellDataSH, "Extent", 4);
    g.offCdLevel = ue::PropOffsetByName(g.clsWpCellDataSH, "Level", 4);
    g.offCdGridName = ue::PropOffsetByName(g.clsWpCellDataSH, "GridName", 8);
    if (g.clsPlayerController) {
        g.offPcPawn = ue::PropOffsetByName(g.clsPlayerController, "Pawn", 8);
        g.offPcCamMgr = ue::PropOffsetByName(g.clsPlayerController, "PlayerCameraManager", 8);
    }

    const bool fnOk =
        BindFunction(g.clsActor, "AddComponentByClass",
                     {"Class", "bManualAttachment", "RelativeTransform", "bDeferredFinish", "ReturnValue"},
                     g.fnAddCompByClass) &&
        BindFunction(g.clsActor, "FinishAddComponent", {"Component", "bManualAttachment", "RelativeTransform"},
                     g.fnFinishAddComp) &&
        BindFunction(g.clsSceneComp, "SetMobility", {"NewMobility"}, g.fnSetMobility) &&
        BindFunction(g.clsPrimComp, "SetCollisionEnabled", {"NewType"}, g.fnSetCollisionEnabled) &&
        BindFunction(g.clsStaticMeshComp, "SetStaticMesh", {"NewMesh"}, g.fnSetStaticMesh) &&
        BindFunction(g.clsPrimComp, "SetMaterial", {"ElementIndex", "Material"}, g.fnSetMaterial) &&
        BindFunction(g.clsSceneComp, "K2_AttachToComponent",
                     {"Parent", "SocketName", "LocationRule", "RotationRule", "ScaleRule", "bWeldSimulatedBodies"},
                     g.fnAttachToComp) &&
        BindFunction(g.clsSceneComp, "SetVisibility", {"bNewVisibility", "bPropagateToChildren"}, g.fnSetVisibility) &&
        BindFunction(g.clsIsm, "AddInstance", {"InstanceTransform", "bWorldSpace"}, g.fnAddInstance) &&
        BindFunction(g.clsActorComp, "K2_DestroyComponent", {"Object"}, g.fnDestroyComp);

    if (g.fnameCtor) g.nameNone = guard::LookupFName(g.fnameCtor, L"None");

    if (!fnOk || g.offLevelOwningWorld < 0 || g.offActorRootComp < 0 || g.offHlodLodLevel < 0 ||
        g.offHlodSourceGuid < 0 || g.offCellRuntimeData < 0 || g.offCdGridName < 0 || g.offCdPos < 0) {
        Log("[hlodgap] reflection incomplete (fnOk=%d ow=%d root=%d lod=%d guid=%d rcd=%d gnm=%d pos=%d)",
            fnOk ? 1 : 0, g.offLevelOwningWorld, g.offActorRootComp, g.offHlodLodLevel, g.offHlodSourceGuid,
            g.offCellRuntimeData, g.offCdGridName, g.offCdPos);
        return false;
    }
    g.reflResolved = true;
    Log("[hlodgap] reflection resolved cleanly (all 10 ProcessEvent bindings + WP cell + detail culling offsets: "
        "mob=%d ldDist=%d cacheDist=%d streamMul=%d shadow=%u noStream=%u)",
        g.offSceneMobility, g.offPrimLdMaxDrawDist, g.offPrimCachedMaxDrawDist, g.offSmStreamDistMul,
        g.offPrimCastShadowByte, g.offPrimNoStreamTexByte);
    return true;
}

// Capture live flattened FUnversionedPropertySchema (derived -> base order) for a UClass/UScriptStruct.
PropKind ClassifyPropClass(std::string_view pcls) noexcept
{
    if (pcls == "BoolProperty") return PropKind::Bool;
    if (pcls == "ByteProperty" || pcls == "Int8Property" || pcls == "EnumProperty") return PropKind::U8;
    if (pcls == "Int16Property" || pcls == "UInt16Property") return PropKind::U16;
    if (pcls == "IntProperty") return PropKind::I32;
    if (pcls == "UInt32Property") return PropKind::U32;
    if (pcls == "FloatProperty") return PropKind::F32;
    if (pcls == "DoubleProperty") return PropKind::F64;
    if (pcls == "Int64Property" || pcls == "UInt64Property") return PropKind::I64;
    if (pcls == "ObjectProperty" || pcls == "ObjectPtrProperty" || pcls == "ClassProperty" ||
        pcls == "ClassPtrProperty" || pcls == "WeakObjectProperty" || pcls == "LazyObjectProperty") {
        return PropKind::Object;
    }
    if (pcls == "NameProperty") return PropKind::Name;
    if (pcls == "StrProperty") return PropKind::Str;
    if (pcls == "SoftObjectProperty") return PropKind::SoftObject;
    if (pcls == "StructProperty") return PropKind::Struct;
    if (pcls == "ArrayProperty") return PropKind::Array;
    return PropKind::Unknown;
}

void CaptureSchemaForStruct(const uint8_t* ustruct, const std::string& key, SchemaMap& out)
{
    if (!ustruct || out.count(key)) return;
    std::vector<PropDef> props;
    const uint8_t* cur = ustruct;
    char clsBuf[128]{};
    char nmBuf[128]{};
    char subBuf[128]{};
    for (int depth = 0; cur && depth < 24; ++depth) {
        const uint8_t* f = util::SafeReadPtr(cur, static_cast<ptrdiff_t>(ue::kStructChildProperties));
        for (int i = 0; f && i < 2048; ++i) {
            const uint8_t* fc = util::SafeReadPtr(f, static_cast<ptrdiff_t>(ue::kFFieldClass));
            ue::NameId fcName{};
            if (fc && util::SafeRead(fc, fcName) && ue::ReadFName(fcName.index, clsBuf, sizeof clsBuf) > 0) {
                const ue::NameId fName = ue::FieldNameOf(f);
                ue::ReadFName(fName.index, nmBuf, sizeof nmBuf);
                int32_t dim = 1, esz = 1;
                util::SafeReadAt(f, static_cast<ptrdiff_t>(ue::kPropArrayDim), dim);
                util::SafeReadAt(f, static_cast<ptrdiff_t>(ue::kPropElementSize), esz);
                if (dim < 1 || dim > 256) dim = 1;

                PropDef pd{};
                pd.kind = ClassifyPropClass(clsBuf);
                pd.elemSize = esz;
                pd.name = nmBuf;
                if (pd.kind == PropKind::Struct) {
                    const uint8_t* st = util::SafeReadPtr(f, 0x70);
                    if (st && ue::ReadObjectName(st, subBuf, sizeof subBuf) > 0) pd.structName = subBuf;
                } else if (pd.kind == PropKind::Array) {
                    // Verified in FArrayProperty::SerializeItem (exe+0x10BB6ED): +0x70=ArrayFlags, +0x78=Inner.
                    const uint8_t* inner = util::SafeReadPtr(f, 0x78);
                    const uint8_t* ifc = inner ? util::SafeReadPtr(inner, static_cast<ptrdiff_t>(ue::kFFieldClass)) : nullptr;
                    ue::NameId ifcN{};
                    if (ifc && util::SafeRead(ifc, ifcN) && ue::ReadFName(ifcN.index, subBuf, sizeof subBuf) > 0) {
                        pd.innerKind = ClassifyPropClass(subBuf);
                        if (pd.innerKind == PropKind::Struct) {
                            const uint8_t* ist = util::SafeReadPtr(inner, 0x70);
                            if (ist && ue::ReadObjectName(ist, subBuf, sizeof subBuf) > 0) pd.structName = subBuf;
                        }
                    }
                }
                for (int a = 0; a < dim; ++a) props.push_back(pd);
            }
            f = util::SafeReadPtr(f, static_cast<ptrdiff_t>(ue::kFFieldNext));
        }
        cur = ue::SuperOf(cur);
    }
    out[key] = std::move(props);
}

void CaptureLiveSchemas(SchemaMap& out)
{
    static constexpr const char* kClasses[] = {
        "StaticMeshComponent", "InstancedStaticMeshComponent", "HierarchicalInstancedStaticMeshComponent",
        "SceneComponent", "SkeletalMeshComponent", "BoxComponent", "CapsuleComponent",
        "Actor", "StaticMeshActor", "WorldPartitionHLOD", "BodyInstance",
    };
    for (const char* nm : kClasses) {
        if (const uint8_t* cls = FindClassByName(nm)) CaptureSchemaForStruct(cls, nm, out);
    }
    if (const auto it = out.find("SkeletalMeshComponent"); it != out.end()) {
        int relIdx = -1;
        for (size_t i = 0; i < it->second.size(); ++i) {
            if (it->second[i].name == "RelativeLocation") {
                relIdx = static_cast<int>(i);
                break;
            }
        }
        Log("[hlodgap] schema SkeletalMeshComponent: %zu props, RelativeLocation@%d", it->second.size(), relIdx);
    }
}

// ---- Background Worker Entry ----
std::shared_ptr<GapIndex> RunScanJob(const ScanJob& job)
{
    const uint64_t t0 = GetTickCount64();
    const FileStamp utocSt = GetFileStamp(job.paksDir + L"\\OblivionRemastered-Windows.utoc");
    const FileStamp gucasSt = GetFileStamp(job.paksDir + L"\\global.ucas");
    if (!utocSt.ok || !gucasSt.ok) {
        Log("[hlodgap] paks not found under %ls", job.paksDir.c_str());
        return nullptr;
    }

    // 1. Fast path: binary cache hit (~2-5 ms)!
    if (auto cached = TryLoadCache(job.cachePath, job.mapName, utocSt, gucasSt,
                                   static_cast<uint32_t>(job.mainL0Cells.size()),
                                   static_cast<uint32_t>(job.hlodCells.size()))) {
        cached->buildMs = GetTickCount64() - t0;
        g.statCacheHits.fetch_add(1, std::memory_order_relaxed);
        return cached;
    }

    // 2. Cache miss: scan cooked Zen IoStore directly using game's own OodleLZ_Decompress!
    IoStoreReader store;
    if (!store.Open(job.paksDir, g.oodleDecompress)) {
        Log("[hlodgap] IoStore open failed for %s", job.mapName.c_str());
        return nullptr;
    }

    std::unordered_map<SpatialKey, std::vector<FVec3d>, SpatialKeyHash> hlodHash;
    std::unordered_set<FGuidKey, FGuidHash> existingHlod0Guids;
    uint64_t existingHlodInsts = 0;

    auto indexHlodPkg = [&](const std::vector<uint8_t>& raw) {
        ZenPackage zp;
        if (!zp.Parse(store, raw)) return;
        std::unordered_map<uint32_t, std::pair<uint32_t, FGuidKey>> actors;
        for (const auto& exp : zp.exports_) {
            if (exp.cls != "WorldPartitionHLOD") continue;
            ParsedProps pr{};
            zp.ReadProps(exp, "WorldPartitionHLOD", job.schemas, pr);
            actors[exp.idx] = {pr.lodLevel, pr.sourceCellGuid};
            if (pr.lodLevel == 0 && pr.sourceCellGuid.valid()) existingHlod0Guids.insert(pr.sourceCellGuid);
        }
        if (actors.empty()) return;
        for (const auto& exp : zp.exports_) {
            if (exp.cls != "InstancedStaticMeshComponent") continue;
            if (exp.outer >= zp.exports_.size()) continue;
            if (!actors.count(static_cast<uint32_t>(exp.outer))) continue;
            ParsedProps pr{};
            zp.ReadProps(exp, "InstancedStaticMeshComponent", job.schemas, pr);
            if (!pr.hasStaticMesh) continue;
            std::vector<TRS> mats;
            ExtractIsmBulkMatrices(zp, exp, mats);
            const uint64_t mh = HashString64(pr.staticMesh);
            existingHlodInsts += mats.size();
            for (const auto& t : mats) {
                const SpatialKey sk{mh, static_cast<int32_t>(std::floor(t.loc.x / 400.0)),
                                    static_cast<int32_t>(std::floor(t.loc.y / 400.0))};
                hlodHash[sk].push_back(t.loc);
            }
        }
    };

    // Pass 1: Persistent map HLODs + all HLOD cells for this map!
    auto shouldAbort = [&]() noexcept {
        return g.stopWorker.load(std::memory_order_acquire) ||
               job.serial != g.activeSerial.load(std::memory_order_acquire);
    };

    std::vector<uint8_t> rawBuf;
    if (store.ReadPkg(job.mapPkgPath, rawBuf)) indexHlodPkg(rawBuf);
    const std::string genBase = job.mapPkgPath + "/_Generated_/";
    for (const auto& hcn : job.hlodCells) {
        if (shouldAbort()) return nullptr;
        if (store.ReadPkg(genBase + hcn, rawBuf)) indexHlodPkg(rawBuf);
    }

    // Pass 2: Scan ONLY live MainGrid L0 cells with global cross-cell deduplication!
    std::unordered_map<std::string, FVec3d> meshExtCache;
    std::unordered_map<std::string, std::vector<BpMeshTmpl>> bpCache;
    std::unordered_set<uint64_t> globalSeen;
    globalSeen.reserve(65536);

    auto idx = std::make_shared<GapIndex>();
    idx->mapName = job.mapName;
    idx->fromCache = false;

    for (const auto& cell : job.mainL0Cells) {
        if (shouldAbort()) return nullptr;
        if (!store.ReadPkg(genBase + cell.cellName, rawBuf)) continue;
        ZenPackage zp;
        if (!zp.Parse(store, rawBuf)) continue;

        bool skipCell = false;
        for (const auto& exp : zp.exports_) {
            if (exp.cls == "WorldPartitionHLOD" || exp.cls == "LandscapeStreamingProxy" ||
                exp.cls == "InstancedFoliageActor" || exp.cls == "RecastNavMesh") {
                skipCell = true;
                break;
            }
        }
        if (skipCell) continue;

        // Gather component exports grouped by owning actor export
        std::unordered_map<uint32_t, std::vector<uint32_t>> actorComps;
        std::unordered_map<uint32_t, ParsedProps> compProps;
        for (const auto& exp : zp.exports_) {
            if (exp.cls == "StaticMeshComponent" || exp.cls == "InstancedStaticMeshComponent" ||
                exp.cls == "HierarchicalInstancedStaticMeshComponent" || exp.cls == "SceneComponent" ||
                exp.cls == "SkeletalMeshComponent" || exp.cls == "BoxComponent" || exp.cls == "CapsuleComponent") {
                ParsedProps pr{};
                zp.ReadProps(exp, exp.cls, job.schemas, pr);
                compProps[exp.idx] = std::move(pr);
                if (exp.outer < zp.exports_.size()) actorComps[static_cast<uint32_t>(exp.outer)].push_back(exp.idx);
            }
        }

        // Track deduped instances per batch key: tier + "|" + meshPkgLower + "|" + ovMats...
        struct BatchAccum {
            std::string meshPkg;
            std::vector<std::string> ovMats;
            uint8_t isDetailTier = 0;
            float maxDimCm = 0.0f;
            std::vector<GapInstance> insts;
        };
        std::unordered_map<std::string, size_t> batchLookup;
        std::vector<BatchAccum> cellBatches;

        auto emitCandidate = [&](const std::string& meshPkg, const std::string& actorCls, const TRS& wt,
                                 const std::vector<std::string>& ovMats) {
            // Spatial guard: reject unplaced origin-default actors outside cell bounds (e.g. SiegeCrawler at 0,0,0)
            const double maxDelta = static_cast<double>(cell.extent) + 25600.0;
            if (std::fabs(wt.loc.x - cell.posX) > maxDelta || std::fabs(wt.loc.y - cell.posY) > maxDelta) return;
            if (std::fabs(wt.loc.x) < 1.0 && std::fabs(wt.loc.y) < 1.0 && std::fabs(wt.loc.z) < 1.0 &&
                (std::fabs(cell.posX) > 20000.0 || std::fabs(cell.posY) > 20000.0)) {
                return;
            }

            FVec3d ext{};
            if (!ExtractStaticMeshExtent(store, meshPkg, meshExtCache, ext)) return;
            double dims[3] = {
                ext.x * std::fabs(wt.scale.x) * 2.0,
                ext.y * std::fabs(wt.scale.y) * 2.0,
                ext.z * std::fabs(wt.scale.z) * 2.0,
            };
            std::sort(dims, dims + 3);  // dims[0]=min, dims[1]=mid, dims[2]=max
            const TierClass tc = ClassifyCandidate(meshPkg, actorCls, dims);
            if (tc == TierClass::Skip) return;
            const uint8_t isDetail = tc == TierClass::Detail ? 1u : 0u;

            // Precompute quaternion once during offline scan (zero trig on Game Thread!)
            FQuat4d q = RotToQuat(wt.rot.x, wt.rot.y, wt.rot.z);
            double cqx = q.x, cqy = q.y, cqz = q.z, cqw = q.w;
            if (cqw < 0.0) {
                cqx = -cqx;
                cqy = -cqy;
                cqz = -cqz;
                cqw = -cqw;
            }

            const uint64_t mh = HashString64(meshPkg);
            uint64_t matHash = 0;
            for (const auto& m : ovMats) matHash = (matHash * 1099511628211ULL) ^ HashString64(m);

            // Global cross-cell dedup (25 cm position grid + ~6 deg canonical quat + mesh + override mats)
            const int64_t qx = static_cast<int64_t>(std::llround(wt.loc.x / 25.0));
            const int64_t qy = static_cast<int64_t>(std::llround(wt.loc.y / 25.0));
            const int64_t qz = static_cast<int64_t>(std::llround(wt.loc.z / 25.0));
            const int64_t rqx = static_cast<int64_t>(std::llround(cqx * 20.0));
            const int64_t rqy = static_cast<int64_t>(std::llround(cqy * 20.0));
            const int64_t rqz = static_cast<int64_t>(std::llround(cqz * 20.0));
            const uint64_t gk = mh ^ (matHash * 0x517CC1B727220A95ULL) ^
                                (static_cast<uint64_t>(qx) * 0x9E3779B185EBCA87ULL) ^
                                (static_cast<uint64_t>(qy) * 0xC2B2AE3D27D4EB4FULL) ^
                                (static_cast<uint64_t>(qz) * 0x165667B19E3779F9ULL) ^
                                (static_cast<uint64_t>(rqx) * 0x94D049BB133111EBULL) ^
                                (static_cast<uint64_t>(rqy) * 0xBF58476D1CE4E5B9ULL) ^
                                (static_cast<uint64_t>(rqz) * 0xD6E8FEB86659FD93ULL);
            if (!globalSeen.insert(gk).second) return;

            // Existing HLOD0/HLOD1/Persistent dedup (120 cm XY, 180 cm Z)
            const int32_t bx = static_cast<int32_t>(std::floor(wt.loc.x / 400.0));
            const int32_t by = static_cast<int32_t>(std::floor(wt.loc.y / 400.0));
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    const auto hit = hlodHash.find({mh, bx + dx, by + dy});
                    if (hit == hlodHash.end()) continue;
                    for (const auto& hp : hit->second) {
                        if (std::fabs(hp.x - wt.loc.x) < 120.0 && std::fabs(hp.y - wt.loc.y) < 120.0 &&
                            std::fabs(hp.z - wt.loc.z) < 180.0) {
                            return;
                        }
                    }
                }
            }

            // Group by (tier, meshPkg, ovMats) into one ISM batch per cell!
            std::string bkey;
            bkey.reserve(meshPkg.size() + 16);
            bkey.push_back(isDetail ? 'D' : 'L');
            bkey.push_back('|');
            bkey.append(ToLowerAscii(meshPkg));
            for (const auto& m : ovMats) {
                bkey.push_back('|');
                bkey.append(ToLowerAscii(m));
            }
            size_t bi = 0;
            const auto bit = batchLookup.find(bkey);
            if (bit == batchLookup.end()) {
                bi = cellBatches.size();
                batchLookup[bkey] = bi;
                cellBatches.push_back({meshPkg, ovMats, isDetail, static_cast<float>(dims[2]), {}});
            } else {
                bi = bit->second;
                if (static_cast<float>(dims[2]) > cellBatches[bi].maxDimCm) {
                    cellBatches[bi].maxDimCm = static_cast<float>(dims[2]);
                }
            }
            cellBatches[bi].insts.push_back({
                static_cast<float>(wt.loc.x), static_cast<float>(wt.loc.y), static_cast<float>(wt.loc.z),
                static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z), static_cast<float>(q.w),
                static_cast<float>(wt.scale.x), static_cast<float>(wt.scale.y), static_cast<float>(wt.scale.z),
            });
        };

        for (const auto& [aidx, cidxs] : actorComps) {
            const ZenExport& aexp = zp.exports_[aidx];
            // Skip actors explicitly flagged bHidden=true in cooked data!
            if (aexp.cls == "StaticMeshActor" || aexp.cls == "Actor") {
                ParsedProps apr{};
                zp.ReadProps(aexp, aexp.cls, job.schemas, apr);
                if (apr.bHidden) continue;
            }

            std::unordered_map<uint32_t, TRS> compWorld;
            auto getCompWorld = [&](auto&& self, uint32_t ci, int depth) -> TRS {
                const auto wit = compWorld.find(ci);
                if (wit != compWorld.end()) return wit->second;
                if (depth > 8) return {};
                const auto pit = compProps.find(ci);
                if (pit == compProps.end()) return {};
                const ParsedProps& pr = pit->second;
                const TRS local{pr.loc, pr.rot, pr.scale};
                TRS wt = local;
                if (pr.hasAttachParent && compProps.count(pr.attachParentExp)) {
                    wt = ComposeTRS(local, self(self, pr.attachParentExp, depth + 1));
                }
                compWorld[ci] = wt;
                return wt;
            };

            std::unordered_map<std::string, const BpMeshTmpl*> bpMap;
            if (aexp.cls.size() > 6 && aexp.cls.compare(0, 6, "/Game/") == 0) {
                const auto& bms = GetBlueprintMeshes(store, aexp.cls, job.schemas, bpCache);
                for (const auto& bm : bms) bpMap[bm.compName] = &bm;
            }

            std::unordered_set<std::string> seenBpComps;
            for (uint32_t ci : cidxs) {
                const ZenExport& cexp = zp.exports_[ci];
                if (cexp.cls != "StaticMeshComponent" && cexp.cls != "InstancedStaticMeshComponent" &&
                    cexp.cls != "HierarchicalInstancedStaticMeshComponent") {
                    continue;
                }
                auto& pr = compProps[ci];
                if (!pr.bVisible || pr.bHiddenInGame) continue;

                std::string meshPkg = pr.staticMesh;
                std::vector<std::string> ovMats = pr.ovMats;
                const BpMeshTmpl* bm = nullptr;
                if (const auto bmit = bpMap.find(cexp.name); bmit != bpMap.end()) {
                    bm = bmit->second;
                    seenBpComps.insert(cexp.name);
                    if (meshPkg.empty()) meshPkg = bm->meshPkg;
                    if (ovMats.empty() && !bm->ovMats.empty()) ovMats = bm->ovMats;
                    if (!pr.hasLoc) pr.loc = bm->trs.loc;
                    if (!pr.hasRot) pr.rot = bm->trs.rot;
                    if (!pr.hasScale) pr.scale = bm->trs.scale;
                }
                if (meshPkg.empty()) continue;
                const TRS wt = getCompWorld(getCompWorld, ci, 0);
                if (cexp.cls != "StaticMeshComponent") {
                    std::vector<TRS> ismMats;
                    ExtractIsmBulkMatrices(zp, cexp, ismMats);
                    if (!ismMats.empty()) {
                        for (const auto& im : ismMats) emitCandidate(meshPkg, aexp.cls, ComposeTRS(im, wt), ovMats);
                        continue;
                    }
                    if (bm && !bm->ismLocalInsts.empty()) {
                        for (const auto& im : bm->ismLocalInsts)
                            emitCandidate(meshPkg, aexp.cls, ComposeTRS(im, wt), ovMats);
                        continue;
                    }
                }
                emitCandidate(meshPkg, aexp.cls, wt, ovMats);
            }

            if (!bpMap.empty()) {
                bool haveRoot = false;
                TRS rootT{};
                for (uint32_t ci : cidxs) {
                    const auto& cp = compProps[ci];
                    if (!cp.hasAttachParent && cp.hasLoc) {
                        rootT = getCompWorld(getCompWorld, ci, 0);
                        haveRoot = true;
                        break;
                    }
                }
                if (haveRoot) {
                    for (const auto& [cname, bm] : bpMap) {
                        if (seenBpComps.count(cname)) continue;
                        const TRS wt = ComposeTRS(bm->trs, rootT);
                        if (!bm->ismLocalInsts.empty()) {
                            for (const auto& im : bm->ismLocalInsts)
                                emitCandidate(bm->meshPkg, aexp.cls, ComposeTRS(im, wt), bm->ovMats);
                        } else {
                            emitCandidate(bm->meshPkg, aexp.cls, wt, bm->ovMats);
                        }
                    }
                }
            }
        }

        if (!cellBatches.empty()) {
            GapCellData gcd{};
            gcd.guid = cell.guid;
            gcd.centerX = cell.posX;
            gcd.centerY = cell.posY;
            gcd.centerZ = cell.posZ;
            gcd.extent = cell.extent;
            gcd.hasExistingHlod0 = existingHlod0Guids.count(cell.guid) > 0;
            gcd.batches.reserve(cellBatches.size());
            for (auto& ba : cellBatches) {
                GapBatch gb{};
                gb.meshPkgPath = std::move(ba.meshPkg);
                gb.meshAssetPath = MakeAssetPath(gb.meshPkgPath);
                gb.meshPkgW = Utf8ToWide(gb.meshPkgPath);
                gb.meshAssetW = Utf8ToWide(gb.meshAssetPath);
                gb.isDetailTier = ba.isDetailTier;
                gb.maxDimCm = ba.maxDimCm;
                gb.ovMatPkg = std::move(ba.ovMats);
                gb.ovMatAsset.resize(gb.ovMatPkg.size());
                gb.ovMatPkgW.resize(gb.ovMatPkg.size());
                gb.ovMatAssetW.resize(gb.ovMatPkg.size());
                for (size_t mi = 0; mi < gb.ovMatPkg.size(); ++mi) {
                    if (!gb.ovMatPkg[mi].empty()) {
                        gb.ovMatAsset[mi] = MakeAssetPath(gb.ovMatPkg[mi]);
                        gb.ovMatPkgW[mi] = Utf8ToWide(gb.ovMatPkg[mi]);
                        gb.ovMatAssetW[mi] = Utf8ToWide(gb.ovMatAsset[mi]);
                    }
                }
                gb.instances = std::move(ba.insts);
                if (gb.isDetailTier) {
                    gcd.hasDetailBatches = true;
                    idx->detailBatches += 1;
                    idx->detailInstances += gb.instances.size();
                } else {
                    gcd.hasLandmarkBatches = true;
                    idx->landmarkBatches += 1;
                    idx->landmarkInstances += gb.instances.size();
                }
                idx->totalBatches += 1;
                idx->totalInstances += gb.instances.size();
                gcd.batches.push_back(std::move(gb));
            }
            const size_t cidx = idx->cells.size();
            idx->byGuid[gcd.guid] = cidx;
            if (!gcd.hasExistingHlod0 && gcd.hasLandmarkBatches) idx->orphanLandmarkCellIndices.push_back(cidx);
            if (gcd.hasDetailBatches) idx->detailCellIndices.push_back(cidx);
            idx->cells.push_back(std::move(gcd));
        }
    }

    if (shouldAbort()) return nullptr;
    idx->buildMs = GetTickCount64() - t0;
    CacheHeader chdr{};
    chdr.utocSize = utocSt.size;
    chdr.utocMtime = utocSt.mtime;
    chdr.gucasSize = gucasSt.size;
    chdr.gucasMtime = gucasSt.mtime;
    chdr.mainCellCount = static_cast<uint32_t>(job.mainL0Cells.size());
    chdr.hlodCellCount = static_cast<uint32_t>(job.hlodCells.size());
    chdr.numGapCells = static_cast<uint32_t>(idx->cells.size());
    chdr.filterTag = kFilterPolicyTag;
    SaveCacheAtomic(job.cachePath, chdr, *idx);
    Log("[hlodgap] indexed %s in %llu ms (existing HLOD insts=%llu, gap cells=%zu [%zu orphan-LM / %zu detail], "
        "landmarks=%llu batches/%llu insts, details=%llu batches/%llu insts)",
        job.mapName.c_str(), static_cast<unsigned long long>(idx->buildMs),
        static_cast<unsigned long long>(existingHlodInsts), idx->cells.size(),
        idx->orphanLandmarkCellIndices.size(), idx->detailCellIndices.size(),
        static_cast<unsigned long long>(idx->landmarkBatches), static_cast<unsigned long long>(idx->landmarkInstances),
        static_cast<unsigned long long>(idx->detailBatches), static_cast<unsigned long long>(idx->detailInstances));
    return idx;
}

DWORD WINAPI WorkerProc(LPVOID param)
{
    std::unique_ptr<ScanJob> job(static_cast<ScanJob*>(param));
    DescribeThread(GetCurrentThread(), L"OPF-HlodGap");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    auto idx = RunScanJob(*job);
    if (idx && !g.stopWorker.load(std::memory_order_acquire) &&
        job->serial == g.activeSerial.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g.workerMu);
        if (job->serial == g.activeSerial.load(std::memory_order_acquire)) {
            g.completedIndex = std::move(idx);
            g.completedSerial = job->serial;
        }
    }
    return 0;
}

// ---- ProcessEvent ISM Construction & Visibility Helpers (Game Thread only) ----
bool SetCompVisibility(uint8_t* comp, bool visible) noexcept
{
    if (!comp || !g.fnSetVisibility.ok()) return false;
    uint8_t parms[32]{};
    if (visible) parms[g.fnSetVisibility.off[0]] |= g.fnSetVisibility.boolMask[0];
    // bPropagateToChildren = false
    return SafeCallProcessEvent(comp, g.fnSetVisibility.fn, parms);
}

bool DestroyComp(uint8_t* comp, uint8_t* owner) noexcept
{
    if (!comp || !g.fnDestroyComp.ok()) return false;
    uint8_t parms[32]{};
    std::memcpy(parms + g.fnDestroyComp.off[0], &owner, sizeof(void*));
    return SafeCallProcessEvent(comp, g.fnDestroyComp.fn, parms);
}

uint8_t* CreateGapIsmBatch(uint8_t* hostActor, uint8_t* attachRoot, bool initialVis, const GapBatch& batch,
                           void* meshObj, const std::vector<void*>& matObjs) noexcept
{
    if (!hostActor || !meshObj || !g.clsIsm) return nullptr;
    alignas(16) uint8_t parms[256]{};
    const FTransform64 idT{};

    // 1. AddComponentByClass(ISMClass, bManualAttachment=true, Identity, bDeferredFinish=true) -> comp
    std::memset(parms, 0, sizeof parms);
    const void* clsPtr = g.clsIsm;
    std::memcpy(parms + g.fnAddCompByClass.off[0], &clsPtr, sizeof(void*));
    parms[g.fnAddCompByClass.off[1]] |= g.fnAddCompByClass.boolMask[1];
    std::memcpy(parms + g.fnAddCompByClass.off[2], &idT, sizeof(FTransform64));
    parms[g.fnAddCompByClass.off[3]] |= g.fnAddCompByClass.boolMask[3];
    if (!SafeCallProcessEvent(hostActor, g.fnAddCompByClass.fn, parms)) return nullptr;
    uint8_t* comp = nullptr;
    std::memcpy(&comp, parms + g.fnAddCompByClass.off[4], sizeof(void*));
    if (!comp) return nullptr;

    // 2. Mobility = Static (0): direct reflected write before registration (saves a ProcessEvent round-trip)
    if (g.offSceneMobility >= 0) {
        const uint8_t mobStatic = 0;
        guard::SafeWrite(comp + g.offSceneMobility, mobStatic);
    } else {
        std::memset(parms, 0, sizeof parms);
        parms[g.fnSetMobility.off[0]] = 0;
        SafeCallProcessEvent(comp, g.fnSetMobility.fn, parms);
    }

    // 3. SetCollisionEnabled(NoCollision = 0)
    std::memset(parms, 0, sizeof parms);
    parms[g.fnSetCollisionEnabled.off[0]] = 0;
    SafeCallProcessEvent(comp, g.fnSetCollisionEnabled.fn, parms);

    // 4. Configure pre-registration flags directly (zero scene dirty rebuilds!):
    //    - Navigation, distance-field lighting, and ray-tracing off for all gap proxies (zero TLAS bloat).
    //    - Detail tier (320 m): shadows off (zero far VSM page invalidations), bHasNoStreamableTextures=1,
    //      StreamingDistanceMultiplier=0.25, and 350 m draw-distance cull for invisible teardown.
    //    - Landmark tier (768 m): keeps shadows, sets StreamingDistanceMultiplier=0.5 for lower mip churn.
    auto setBoolBit = [](uint8_t* obj, uint32_t byteOff, uint8_t mask, bool val) noexcept {
        if (byteOff == 0 || mask == 0) return;
        uint8_t b = 0;
        if (util::SafeReadAt(obj, static_cast<ptrdiff_t>(byteOff), b)) {
            b = val ? static_cast<uint8_t>(b | mask) : static_cast<uint8_t>(b & ~mask);
            guard::SafeWrite(obj + byteOff, b);
        }
    };
    setBoolBit(comp, g.offCompNavByte, g.offCompNavMask, false);
    setBoolBit(comp, g.offPrimDfByte, g.offPrimDfMask, false);
    setBoolBit(comp, g.offPrimRtByte, g.offPrimRtMask, false);
    if (batch.isDetailTier) {
        setBoolBit(comp, g.offPrimCastShadowByte, g.offPrimCastShadowMask, false);
        setBoolBit(comp, g.offPrimCastDynShadowByte, g.offPrimCastDynShadowMask, false);
        setBoolBit(comp, g.offPrimCastContactShadowByte, g.offPrimCastContactShadowMask, false);
        setBoolBit(comp, g.offPrimNoStreamTexByte, g.offPrimNoStreamTexMask, true);
        if (g.offPrimLdMaxDrawDist >= 0) guard::SafeWrite(comp + g.offPrimLdMaxDrawDist, kDetailCullDistCm);
        if (g.offPrimCachedMaxDrawDist >= 0) guard::SafeWrite(comp + g.offPrimCachedMaxDrawDist, kDetailCullDistCm);
        if (g.offSmStreamDistMul >= 0) {
            const float mul = 0.25f;
            guard::SafeWrite(comp + g.offSmStreamDistMul, mul);
        }
    } else if (g.offSmStreamDistMul >= 0) {
        const float mul = 0.5f;
        guard::SafeWrite(comp + g.offSmStreamDistMul, mul);
    }

    const bool usePreRegisterInstances =
        g.offSceneAbsLocByte > 0 && g.offSceneAbsRotByte > 0 && g.offSceneAbsScaleByte > 0;
    if (usePreRegisterInstances) {
        setBoolBit(comp, g.offSceneAbsLocByte, g.offSceneAbsLocMask, true);
        setBoolBit(comp, g.offSceneAbsRotByte, g.offSceneAbsRotMask, true);
        setBoolBit(comp, g.offSceneAbsScaleByte, g.offSceneAbsScaleMask, true);
    }

    // 5. SetStaticMesh(meshObj)
    std::memset(parms, 0, sizeof parms);
    std::memcpy(parms + g.fnSetStaticMesh.off[0], &meshObj, sizeof(void*));
    SafeCallProcessEvent(comp, g.fnSetStaticMesh.fn, parms);

    // 6. SetMaterial(slot, matObj) for any overrides
    for (size_t si = 0; si < matObjs.size(); ++si) {
        if (!matObjs[si]) continue;
        std::memset(parms, 0, sizeof parms);
        const int32_t slot = static_cast<int32_t>(si);
        std::memcpy(parms + g.fnSetMaterial.off[0], &slot, sizeof(int32_t));
        std::memcpy(parms + g.fnSetMaterial.off[1], &matObjs[si], sizeof(void*));
        SafeCallProcessEvent(comp, g.fnSetMaterial.fn, parms);
    }

    // 7. K2_AttachToComponent(attachRoot, None, KeepWorld=1, KeepWorld=1, KeepWorld=1, false)
    if (attachRoot) {
        std::memset(parms, 0, sizeof parms);
        std::memcpy(parms + g.fnAttachToComp.off[0], &attachRoot, sizeof(void*));
        std::memcpy(parms + g.fnAttachToComp.off[1], &g.nameNone, sizeof(ue::NameId));
        parms[g.fnAttachToComp.off[2]] = 1;  // KeepWorld
        parms[g.fnAttachToComp.off[3]] = 1;  // KeepWorld
        parms[g.fnAttachToComp.off[4]] = 1;  // KeepWorld
        SafeCallProcessEvent(comp, g.fnAttachToComp.fn, parms);
    }

    // 8. Initial visibility before registering in scene (direct bit write while unregistered)
    if (g.offSceneVisByte > 0 && g.offSceneVisMask != 0) {
        setBoolBit(comp, g.offSceneVisByte, g.offSceneVisMask, initialVis);
    } else {
        SetCompVisibility(comp, initialVis);
    }

    auto addInstances = [&](bool worldSpace) {
        for (const auto& inst : batch.instances) {
            FTransform64 t{};
            t.rot = {inst.qx, inst.qy, inst.qz, inst.qw};
            t.trans = {inst.lx, inst.ly, inst.lz};
            t.scale = {inst.sx, inst.sy, inst.sz};
            std::memset(parms, 0, sizeof parms);
            std::memcpy(parms + g.fnAddInstance.off[0], &t, sizeof(FTransform64));
            if (worldSpace) parms[g.fnAddInstance.off[1]] |= g.fnAddInstance.boolMask[1];
            SafeCallProcessEvent(comp, g.fnAddInstance.fn, parms);
        }
    };

    // 9. Populate ALL instances BEFORE FinishAddComponent (0 dirty rebuilds!), then register ONCE!
    if (usePreRegisterInstances) addInstances(false);

    std::memset(parms, 0, sizeof parms);
    std::memcpy(parms + g.fnFinishAddComp.off[0], &comp, sizeof(void*));
    parms[g.fnFinishAddComp.off[1]] |= g.fnFinishAddComp.boolMask[1];
    std::memcpy(parms + g.fnFinishAddComp.off[2], &idT, sizeof(FTransform64));
    SafeCallProcessEvent(hostActor, g.fnFinishAddComp.fn, parms);

    if (!usePreRegisterInstances) addInstances(true);
    return comp;
}

// ---- World Change & Live Cell Snapshot (Game Thread only) ----
bool BelongsToWorld(const uint8_t* obj, const uint8_t* world, const uint8_t* plevel) noexcept
{
    const uint8_t* cur = ue::OuterOf(obj);
    for (int hop = 0; cur && hop < 8; ++hop) {
        if (cur == world || (plevel && cur == plevel)) return true;
        cur = ue::OuterOf(cur);
    }
    return false;
}

void StartWorldScanIfNeeded(uint8_t* world)
{
    if (!world || world == g.activeWorld) return;
    if (!EnsureReflection()) return;

    // Reset previous world's tracking cleanly (UE5 destroys previous world's actors/components)
    g.activeWorld = world;
    g.activeWorldSettings = {};
    g.activeIndex.reset();
    g.indexAppliedToExistingHlods = false;
    g.registeredHlod0s.clear();
    g.injectedHlod0Guids.clear();
    g.caseAComps.clear();
    g.shownCellGuids.clear();
    g.activeOrphans.clear();
    g.activeDetails.clear();
    g.workQueue.clear();
    g.queueCursor = 0;
    g.statPendingQ.store(0, std::memory_order_relaxed);
    g.assetCache.clear();
    g.asyncReqTimes.clear();
    g.haveLastCam = false;
    g.camVelX = 0.0;
    g.camVelY = 0.0;
    ++g.worldSerial;
    g.activeSerial.store(g.worldSerial, std::memory_order_release);

    // Read map package name from UWorld->Outer (e.g. "/Game/Maps/World/L_Tamriel")
    const uint8_t* pkg = ue::OuterOf(world);
    char pkgBuf[256]{};
    if (!pkg || ue::ReadObjectName(pkg, pkgBuf, sizeof pkgBuf) == 0) return;
    const std::string pkgPath = pkgBuf;
    const size_t sl = pkgPath.rfind('/');
    const std::string mapName = sl == std::string::npos ? pkgPath : pkgPath.substr(sl + 1);
    g.activeMapName = mapName;

    uint8_t* plevel = util::SafeReadPtr(world, static_cast<ptrdiff_t>(g.offWorldPersistentLevel));
    if (plevel && g.offLevelWorldSettings >= 0) {
        if (uint8_t* ws = util::SafeReadPtr(plevel, static_cast<ptrdiff_t>(g.offLevelWorldSettings))) {
            g.activeWorldSettings = MakeRef(ws);
        }
    }

    // Snapshot all live UWorldPartitionRuntimeCell objects belonging to this UWorld!
    int32_t numObjs = 0;
    if (!util::SafeReadAt(g.objArray, static_cast<ptrdiff_t>(guard::kArrayNum), numObjs) || numObjs <= 0) return;

    auto job = std::make_unique<ScanJob>();
    job->serial = g.worldSerial;
    job->mapName = mapName;
    job->mapPkgPath = pkgPath;
    job->paksDir = g.paksDir;
    job->cachePath = g.modDir + L"\\OblivionPerfFix-hlodgap-" + Utf8ToWide(mapName) + L".bin";

    char nameBuf[128]{};
    char gridBuf[128]{};
    for (int32_t i = 0; i < numObjs; ++i) {
        uint8_t* obj = nullptr;
        int32_t flags = 0;
        if (!guard::ReadObjectItem(g.objArray, i, &obj, &flags) || !obj || (flags & guard::kItemDead)) continue;
        if (!guard::IsClassPtr(obj, g.clsWpCell)) continue;
        if (!BelongsToWorld(obj, world, plevel)) continue;

        uint8_t* rcd = util::SafeReadPtr(obj, static_cast<ptrdiff_t>(g.offCellRuntimeData));
        if (!rcd || !guard::IsClassPtr(rcd, g.clsWpCellDataSH)) continue;

        ue::NameId gname{};
        if (!util::SafeReadAt(rcd, static_cast<ptrdiff_t>(g.offCdGridName), gname)) continue;
        if (ue::ReadFName(gname.index, gridBuf, sizeof gridBuf) == 0) continue;
        int32_t lvl = 0;
        if (g.offCdLevel >= 0) util::SafeReadAt(rcd, static_cast<ptrdiff_t>(g.offCdLevel), lvl);

        if (ue::ReadObjectName(obj, nameBuf, sizeof nameBuf) == 0) continue;
        const std::string_view gridSv(gridBuf);

        if (gridSv == "MainGrid" && lvl == 0) {
            CellMeta cm{};
            cm.cellName = nameBuf;
            util::SafeReadAt(obj, static_cast<ptrdiff_t>(g.offCellGuid), cm.guid);
            FVec3d pos{};
            util::SafeReadAt(rcd, static_cast<ptrdiff_t>(g.offCdPos), pos);
            cm.posX = pos.x;
            cm.posY = pos.y;
            cm.posZ = pos.z;
            if (g.offCdExtent >= 0) util::SafeReadAt(rcd, static_cast<ptrdiff_t>(g.offCdExtent), cm.extent);
            if (cm.guid.valid()) {
                // Capture whether this MainGrid cell is already shown right now!
                if (g.offCellLevelStreaming >= 0 && g.offLsLoadedLevel >= 0 && g.offLevelVisByte > 0) {
                    if (uint8_t* ls = util::SafeReadPtr(obj, static_cast<ptrdiff_t>(g.offCellLevelStreaming))) {
                        if (uint8_t* ll = util::SafeReadPtr(ls, static_cast<ptrdiff_t>(g.offLsLoadedLevel))) {
                            uint8_t vb = 0;
                            if (util::SafeReadAt(ll, static_cast<ptrdiff_t>(g.offLevelVisByte), vb) &&
                                (vb & g.offLevelVisMask) != 0) {
                                g.shownCellGuids.insert(cm.guid);
                            }
                        }
                    }
                }
                job->mainL0Cells.push_back(std::move(cm));
            }
        } else if (ContainsAsciiCI(gridSv, "HLOD")) {
            job->hlodCells.emplace_back(nameBuf);
        }
    }

    if (job->mainL0Cells.empty()) return;  // Not a World Partition map (e.g. interior / city)

    CaptureLiveSchemas(job->schemas);
    g.statMapsScanned.fetch_add(1, std::memory_order_relaxed);
    Log("[hlodgap] entered WP map %s: %zu MainGrid L0 cells, %zu HLOD cells, %zu currently shown (launching OPF-HlodGap)",
        mapName.c_str(), job->mainL0Cells.size(), job->hlodCells.size(), g.shownCellGuids.size());

    // Detach any obsolete worker handle without stalling the Game Thread (serial check aborts it cleanly).
    {
        HANDLE prev = nullptr;
        {
            std::lock_guard<std::mutex> lk(g.workerMu);
            prev = g.workerThread;
            g.workerThread = nullptr;
            g.completedIndex.reset();
            g.completedSerial = 0;
        }
        if (prev) CloseHandle(prev);
    }

    ScanJob* rawJob = job.release();
    HANDLE th = CreateThread(nullptr, 0, WorkerProc, rawJob, 0, nullptr);
    if (th) {
        std::lock_guard<std::mutex> lk(g.workerMu);
        g.workerThread = th;
    } else {
        delete rawJob;
    }
}

void QueueCaseACell(const FGuidKey& guid, const ObjectRef& hlodRef)
{
    if (!g.activeIndex || g.injectedHlod0Guids.count(guid)) return;
    const auto it = g.activeIndex->byGuid.find(guid);
    if (it == g.activeIndex->byGuid.end()) return;
    const size_t cidx = it->second;
    const auto& cell = g.activeIndex->cells[cidx];
    if (!cell.hasLandmarkBatches) {
        g.injectedHlod0Guids.insert(guid);
        return;
    }
    uint8_t* hlod = ResolveRef(hlodRef);
    if (!hlod) return;
    uint8_t* root = util::SafeReadPtr(hlod, static_cast<ptrdiff_t>(g.offActorRootComp));
    const ObjectRef rootRef = root ? MakeRef(root) : ObjectRef{};
    g.injectedHlod0Guids.insert(guid);
    for (size_t bi = 0; bi < cell.batches.size(); ++bi) {
        if (cell.batches[bi].isDetailTier) continue;  // Detail batches use 320 m proximity (Case D)
        g.workQueue.push_back({WorkKind::CaseA, guid, hlodRef, rootRef, cidx, bi, 0});
    }
    g.statPendingQ.store(g.workQueue.size(), std::memory_order_relaxed);
}

bool GetPlayerPosition(FVec3d& outPos) noexcept
{
    auto* pc = static_cast<uint8_t*>(NpcPacingPlayerController());
    if (!pc || g.offSceneRelLoc < 0) return false;
    if (g.offPcPawn >= 0) {
        if (uint8_t* pawn = util::SafeReadPtr(pc, static_cast<ptrdiff_t>(g.offPcPawn))) {
            if (uint8_t* root = util::SafeReadPtr(pawn, static_cast<ptrdiff_t>(g.offActorRootComp))) {
                if (util::SafeReadAt(root, static_cast<ptrdiff_t>(g.offSceneRelLoc), outPos)) return true;
            }
        }
    }
    if (g.offPcCamMgr >= 0) {
        if (uint8_t* cm = util::SafeReadPtr(pc, static_cast<ptrdiff_t>(g.offPcCamMgr))) {
            if (uint8_t* root = util::SafeReadPtr(cm, static_cast<ptrdiff_t>(g.offActorRootComp))) {
                if (util::SafeReadAt(root, static_cast<ptrdiff_t>(g.offSceneRelLoc), outPos)) return true;
            }
        }
    }
    return false;
}

void PruneQueueByPredicate(auto&& shouldDrop)
{
    size_t i = 0;
    while (i < g.workQueue.size()) {
        if (shouldDrop(g.workQueue[i])) {
            if (i + 1 < g.workQueue.size()) g.workQueue[i] = std::move(g.workQueue.back());
            g.workQueue.pop_back();
        } else {
            ++i;
        }
    }
    if (g.queueCursor >= g.workQueue.size()) g.queueCursor = 0;
    g.statPendingQ.store(g.workQueue.size(), std::memory_order_relaxed);
}

void SortQueueByCameraDistance()
{
    if (!g.activeIndex || g.workQueue.size() <= 1) return;
    FVec3d cam{};
    if (!GetPlayerPosition(cam)) return;
    const auto& cells = g.activeIndex->cells;
    std::sort(g.workQueue.begin(), g.workQueue.end(), [&](const ActiveBatchWork& a, const ActiveBatchWork& b) {
        const auto& ca = cells[a.cellIdx];
        const auto& cb = cells[b.cellIdx];
        const double da = (ca.centerX - cam.x) * (ca.centerX - cam.x) + (ca.centerY - cam.y) * (ca.centerY - cam.y);
        const double db = (cb.centerX - cam.x) * (cb.centerX - cam.x) + (cb.centerY - cam.y) * (cb.centerY - cam.y);
        return da < db;
    });
    g.queueCursor = 0;
}

void UpdateProximityAndPrefetch()
{
    if (!g.activeIndex) return;
    FVec3d cam{};
    if (!GetPlayerPosition(cam)) return;
    const uint64_t nowMs = GetTickCount64();

    // Update smoothed horizontal velocity for predictive prefetching (ignore teleports > 1,000 m/s)
    if (g.haveLastCam && nowMs > g.lastCamTickMs) {
        const double dt = static_cast<double>(nowMs - g.lastCamTickMs) * 0.001;
        if (dt > 0.01 && dt < 2.0) {
            const double rvx = (cam.x - g.lastCamPos.x) / dt;
            const double rvy = (cam.y - g.lastCamPos.y) / dt;
            if (rvx * rvx + rvy * rvy < 100000.0 * 100000.0) {
                g.camVelX = g.camVelX * 0.5 + rvx * 0.5;
                g.camVelY = g.camVelY * 0.5 + rvy * 0.5;
            } else {
                g.camVelX = 0.0;
                g.camVelY = 0.0;
            }
        } else {
            g.camVelX = 0.0;
            g.camVelY = 0.0;
        }
    }
    g.haveLastCam = true;
    g.lastCamPos = cam;
    g.lastCamTickMs = nowMs;

    uint8_t* ws = ResolveRef(g.activeWorldSettings);
    const bool en = g.enabled.load(std::memory_order_relaxed);

    // 1. Case B: Orphan Landmark cells (768 m show / 860 m teardown)
    if (ws && !g.activeIndex->orphanLandmarkCellIndices.empty()) {
        const double showSq = kOrphanShowDistCm * kOrphanShowDistCm;
        const double hideSq = kOrphanHideDistCm * kOrphanHideDistCm;
        for (size_t cidx : g.activeIndex->orphanLandmarkCellIndices) {
            const auto& cell = g.activeIndex->cells[cidx];
            const double dx = cell.centerX - cam.x;
            const double dy = cell.centerY - cam.y;
            const double dSq = dx * dx + dy * dy;
            auto it = g.activeOrphans.find(cell.guid);
            if (it == g.activeOrphans.end()) {
                if (dSq <= showSq) {
                    ActiveManagedCell amc{};
                    amc.guid = cell.guid;
                    amc.visible = en && g.shownCellGuids.count(cell.guid) == 0;
                    g.activeOrphans.emplace(cell.guid, std::move(amc));
                    for (size_t bi = 0; bi < cell.batches.size(); ++bi) {
                        if (cell.batches[bi].isDetailTier) continue;
                        g.workQueue.push_back({WorkKind::CaseB, cell.guid, g.activeWorldSettings, ObjectRef{}, cidx, bi, 0});
                    }
                }
            } else if (dSq > hideSq) {
                for (const auto& cref : it->second.comps) {
                    if (uint8_t* c = ResolveRef(cref)) DestroyComp(c, ws);
                }
                const FGuidKey dropGuid = cell.guid;
                PruneQueueByPredicate([&](const ActiveBatchWork& w) {
                    return w.kind == WorkKind::CaseB && w.guid == dropGuid;
                });
                g.statOrphanDestroyed.fetch_add(1, std::memory_order_relaxed);
                g.activeOrphans.erase(it);
            }
        }
    }

    // 2. Case D: Detail-tier cells (320 m show / 380 m teardown, ~5x smaller live set than 768 m!)
    if (ws && !g.activeIndex->detailCellIndices.empty()) {
        const double dShowSq = kDetailShowDistCm * kDetailShowDistCm;
        const double dHideSq = kDetailHideDistCm * kDetailHideDistCm;
        for (size_t cidx : g.activeIndex->detailCellIndices) {
            const auto& cell = g.activeIndex->cells[cidx];
            const double dx = cell.centerX - cam.x;
            const double dy = cell.centerY - cam.y;
            const double dSq = dx * dx + dy * dy;
            auto it = g.activeDetails.find(cell.guid);
            if (it == g.activeDetails.end()) {
                if (dSq <= dShowSq) {
                    ActiveManagedCell amc{};
                    amc.guid = cell.guid;
                    amc.visible = en && g.shownCellGuids.count(cell.guid) == 0;
                    g.activeDetails.emplace(cell.guid, std::move(amc));
                    for (size_t bi = 0; bi < cell.batches.size(); ++bi) {
                        if (!cell.batches[bi].isDetailTier) continue;
                        g.workQueue.push_back({WorkKind::CaseD, cell.guid, g.activeWorldSettings, ObjectRef{}, cidx, bi, 0});
                    }
                }
            } else if (dSq > dHideSq) {
                for (const auto& cref : it->second.comps) {
                    if (uint8_t* c = ResolveRef(cref)) DestroyComp(c, ws);
                }
                const FGuidKey dropGuid = cell.guid;
                PruneQueueByPredicate([&](const ActiveBatchWork& w) {
                    return w.kind == WorkKind::CaseD && w.guid == dropGuid;
                });
                g.statDetailDestroyed.fetch_add(1, std::memory_order_relaxed);
                g.activeDetails.erase(it);
            }
        }
    }

    g.statPendingQ.store(g.workQueue.size(), std::memory_order_relaxed);

    // 3. Predictive Prefetch Ring: request packages ~2 s ahead along velocity vector so assets are already
    //    resident in memory before HLOD0 registers or a detail cell enters 320 m!
    if (!en || !g.loadAsync) return;
    double leadX = g.camVelX * kPrefetchLeadSec;
    double leadY = g.camVelY * kPrefetchLeadSec;
    const double leadLen = std::sqrt(leadX * leadX + leadY * leadY);
    if (leadLen > kPrefetchMaxLeadCm && leadLen > 1.0) {
        const double s = kPrefetchMaxLeadCm / leadLen;
        leadX *= s;
        leadY *= s;
    }
    const double predX = cam.x + leadX;
    const double predY = cam.y + leadY;
    const double lmPrefSq = kPrefetchLandmarkDistCm * kPrefetchLandmarkDistCm;
    const double dtPrefSq = kPrefetchDetailDistCm * kPrefetchDetailDistCm;

    int issued = 0;
    for (const auto& cell : g.activeIndex->cells) {
        if (issued >= kMaxPrefetchReqsPerTick) break;
        const double dcx = cell.centerX - cam.x;
        const double dcy = cell.centerY - cam.y;
        const double dpx = cell.centerX - predX;
        const double dpy = cell.centerY - predY;
        const double minSq = std::min(dcx * dcx + dcy * dcy, dpx * dpx + dpy * dpy);
        const bool wantLm = cell.hasLandmarkBatches && minSq <= lmPrefSq;
        const bool wantDt = cell.hasDetailBatches && minSq <= dtPrefSq;
        if (!wantLm && !wantDt) continue;

        for (const auto& batch : cell.batches) {
            if (issued >= kMaxPrefetchReqsPerTick) break;
            if (batch.isDetailTier ? !wantDt : !wantLm) continue;
            if (g.assetCache.find(batch.meshAssetPath) == g.assetCache.end()) {
                if (RequestPkgAsync(batch.meshPkgPath, batch.meshPkgW)) {
                    g.statPrefetchReqs.fetch_add(1, std::memory_order_relaxed);
                    if (++issued >= kMaxPrefetchReqsPerTick) break;
                }
            }
            for (size_t mi = 0; mi < batch.ovMatAsset.size(); ++mi) {
                if (batch.ovMatAsset[mi].empty()) continue;
                if (g.assetCache.find(batch.ovMatAsset[mi]) == g.assetCache.end()) {
                    if (RequestPkgAsync(batch.ovMatPkg[mi], batch.ovMatPkgW[mi])) {
                        g.statPrefetchReqs.fetch_add(1, std::memory_order_relaxed);
                        if (++issued >= kMaxPrefetchReqsPerTick) break;
                    }
                }
            }
        }
    }
}

void* ResolveAssetCached(const std::string& assetPath, const std::wstring& assetW)
{
    if (assetPath.empty() || assetW.empty()) return nullptr;
    if (auto it = g.assetCache.find(assetPath); it != g.assetCache.end()) {
        if (uint8_t* p = ResolveRef(it->second)) return p;
        g.assetCache.erase(it);
    }
    if (!g.setPath || !g.resolveObj) return nullptr;
    void* obj = ResolveWideNonBlocking(assetW.c_str(), static_cast<int32_t>(assetW.size()));
    if (obj) g.assetCache[assetPath] = MakeRef(static_cast<uint8_t*>(obj));
    return obj;
}

void DrainWorkQueue(bool calmFrame)
{
    if (!g.activeIndex || g.workQueue.empty() || !g.enabled.load(std::memory_order_relaxed)) return;
    if (!calmFrame) return;

    LARGE_INTEGER tStart{};
    QueryPerformanceCounter(&tStart);
    const uint64_t startQpc = static_cast<uint64_t>(tStart.QuadPart);
    const uint64_t now = GetTickCount64();

    int probed = 0;
    if (g.queueCursor >= g.workQueue.size()) g.queueCursor = 0;

    // QPC time-budgeted round-robin drain: self-scales across CPUs & frame rates (~350 us/calm frame =>
    // drains ~500-650 ISMs/s on fast CPUs so pendingQ stays near 0 even at 300 m/s, 0 us on spike frames).
    size_t visited = 0;
    const size_t total = g.workQueue.size();
    while (visited < total && probed < kMaxProbesPerFrame && !g.workQueue.empty()) {
        if (g.queueCursor >= g.workQueue.size()) g.queueCursor = 0;
        const size_t idx = g.queueCursor;
        auto& w = g.workQueue[idx];
        ++visited;

        auto dropCurrent = [&]() {
            if (idx + 1 < g.workQueue.size()) g.workQueue[idx] = std::move(g.workQueue.back());
            g.workQueue.pop_back();
        };

        uint8_t* host = ResolveRef(w.hostActor);
        if (!host) {
            dropCurrent();
            continue;
        }
        if (w.kind == WorkKind::CaseB && g.activeOrphans.find(w.guid) == g.activeOrphans.end()) {
            dropCurrent();
            continue;
        }
        if (w.kind == WorkKind::CaseD && g.activeDetails.find(w.guid) == g.activeDetails.end()) {
            dropCurrent();
            continue;
        }
        if (w.nextProbeTick > now) {
            ++g.queueCursor;
            continue;
        }

        if ((probed & 7) == 0 && probed > 0) {
            LARGE_INTEGER tNow{};
            QueryPerformanceCounter(&tNow);
            if (QpcToMicroseconds(static_cast<uint64_t>(tNow.QuadPart) - startQpc, g.qpcFreq) >= kCalmBudgetUs) break;
        }

        ++probed;
        const auto& cell = g.activeIndex->cells[w.cellIdx];
        const auto& batch = cell.batches[w.batchIdx];

        bool allReady = true;
        void* meshObj = ResolveAssetCached(batch.meshAssetPath, batch.meshAssetW);
        if (!meshObj) {
            RequestPkgAsync(batch.meshPkgPath, batch.meshPkgW);
            allReady = false;
        }
        std::vector<void*> matObjs(batch.ovMatAsset.size(), nullptr);
        for (size_t mi = 0; mi < batch.ovMatAsset.size(); ++mi) {
            if (batch.ovMatAsset[mi].empty()) continue;
            void* mo = ResolveAssetCached(batch.ovMatAsset[mi], batch.ovMatAssetW[mi]);
            if (!mo) {
                RequestPkgAsync(batch.ovMatPkg[mi], batch.ovMatPkgW[mi]);
                allReady = false;
            } else {
                matObjs[mi] = mo;
            }
        }

        if (!allReady) {
            w.nextProbeTick = now + kProbeBackoffMs;
            ++g.queueCursor;
            continue;
        }

        uint8_t* attachRoot = w.kind == WorkKind::CaseA ? ResolveRef(w.attachRoot) : nullptr;
        bool initVis = g.shownCellGuids.count(w.guid) == 0;
        if (w.kind == WorkKind::CaseA && attachRoot && g.offSceneVisByte > 0) {
            uint8_t vb = 0;
            if (util::SafeReadAt(attachRoot, static_cast<ptrdiff_t>(g.offSceneVisByte), vb)) {
                initVis = (vb & g.offSceneVisMask) != 0;
            }
        }

        uint8_t* comp = CreateGapIsmBatch(host, attachRoot, initVis, batch, meshObj, matObjs);
        if (comp) {
            const ObjectRef cref = MakeRef(comp);
            if (w.kind == WorkKind::CaseA) {
                g.caseAComps[w.guid].push_back(cref);
                g.statCaseAIsms.fetch_add(1, std::memory_order_relaxed);
                g.statCaseAInsts.fetch_add(batch.instances.size(), std::memory_order_relaxed);
            } else if (w.kind == WorkKind::CaseB) {
                g.activeOrphans[w.guid].comps.push_back(cref);
                g.statCaseBIsms.fetch_add(1, std::memory_order_relaxed);
                g.statCaseBInsts.fetch_add(batch.instances.size(), std::memory_order_relaxed);
            } else {
                g.activeDetails[w.guid].comps.push_back(cref);
                g.statCaseDIsms.fetch_add(1, std::memory_order_relaxed);
                g.statCaseDInsts.fetch_add(batch.instances.size(), std::memory_order_relaxed);
            }
            if (g.logDetailBudget > 0) {
                --g.logDetailBudget;
                const char kindCh = w.kind == WorkKind::CaseA ? 'A' : (w.kind == WorkKind::CaseB ? 'B' : 'D');
                Log("[hlodgap] injected Case %c ISM: %s (x%zu insts, ovMats=%zu, vis=%d, guid=%08X)",
                    kindCh, batch.meshPkgPath.c_str(), batch.instances.size(),
                    batch.ovMatAsset.size(), initVis ? 1 : 0, w.guid.a);
            }
        }
        dropCurrent();

        LARGE_INTEGER tAfter{};
        QueryPerformanceCounter(&tAfter);
        if (QpcToMicroseconds(static_cast<uint64_t>(tAfter.QuadPart) - startQpc, g.qpcFreq) >= kCalmBudgetUs) break;
    }
    g.statPendingQ.store(g.workQueue.size(), std::memory_order_relaxed);
}

// ---- Detour Callbacks (all execute on UE5 Game Thread) ----
void HookRegisterHlod(void* hlodPtr)
{
    g.origRegisterHlod(hlodPtr);
    if (!g.installed || !hlodPtr) return;
    if (!EnsureReflection()) return;

    auto* hlod = static_cast<uint8_t*>(hlodPtr);
    uint32_t lod = 99;
    if (!util::SafeReadAt(hlod, static_cast<ptrdiff_t>(g.offHlodLodLevel), lod) || lod != 0) return;

    // Detect UWorld from hlod->Outer (ULevel) -> OwningWorld
    if (const uint8_t* lvl = ue::OuterOf(hlod)) {
        if (uint8_t* w = util::SafeReadPtr(lvl, static_cast<ptrdiff_t>(g.offLevelOwningWorld))) {
            StartWorldScanIfNeeded(w);
        }
    }

    FGuidKey guid{};
    if (!util::SafeReadAt(hlod, static_cast<ptrdiff_t>(g.offHlodSourceGuid), guid) || !guid.valid()) return;
    const ObjectRef ref = MakeRef(hlod);
    g.registeredHlod0s[guid] = ref;
    if (g.enabled.load(std::memory_order_relaxed) && g.activeIndex) QueueCaseACell(guid, ref);
}

void HookUnregisterHlod(void* hlodPtr, uint8_t reason)
{
    if (g.installed && g.reflResolved && hlodPtr) {
        FGuidKey guid{};
        if (util::SafeReadAt(hlodPtr, static_cast<ptrdiff_t>(g.offHlodSourceGuid), guid) && guid.valid()) {
            auto it = g.registeredHlod0s.find(guid);
            if (it != g.registeredHlod0s.end() && it->second.ptr == hlodPtr) {
                g.registeredHlod0s.erase(it);
                g.injectedHlod0Guids.erase(guid);
                g.caseAComps.erase(guid);
            }
        }
        if (!g.workQueue.empty()) {
            PruneQueueByPredicate([&](const ActiveBatchWork& w) {
                return w.kind == WorkKind::CaseA && w.hostActor.ptr == hlodPtr;
            });
        }
    }
    g.origUnregisterHlod(hlodPtr, reason);
}

void HandleCellVisibilityEvent(void* cellPtr, bool shown)
{
    if (!g.installed || !g.reflResolved || !cellPtr) return;
    FGuidKey guid{};
    if (!util::SafeReadAt(cellPtr, static_cast<ptrdiff_t>(g.offCellGuid), guid) || !guid.valid()) return;
    if (shown) g.shownCellGuids.insert(guid);
    else g.shownCellGuids.erase(guid);

    const bool wantVis = !shown && g.enabled.load(std::memory_order_relaxed);
    auto toggleMap = [&](auto& cellMap) {
        auto it = cellMap.find(guid);
        if (it != cellMap.end() && it->second.visible != wantVis) {
            it->second.visible = wantVis;
            for (const auto& cref : it->second.comps) {
                if (uint8_t* c = ResolveRef(cref)) SetCompVisibility(c, wantVis);
            }
            g.statOrphanToggles.fetch_add(1, std::memory_order_relaxed);
        }
    };
    toggleMap(g.activeOrphans);
    toggleMap(g.activeDetails);
}

void HookOnLevelShown(void* self, void* cellPtr)
{
    g.origOnLevelShown(self, cellPtr);
    HandleCellVisibilityEvent(cellPtr, true);
}

void HookOnLevelHidden(void* self, void* cellPtr)
{
    g.origOnLevelHidden(self, cellPtr);
    HandleCellVisibilityEvent(cellPtr, false);
}

// ---- Find statically-linked OodleLZ_Decompress cleanly via "oo2::OodleLZ_Decompress" string xref ----
OodleDecompressFn FindOodleDecompress(const GameModule& game)
{
    constexpr std::string_view kNeedle = "oo2::OodleLZ_Decompress";
    if (!game.rdata.begin || game.rdata.end <= game.rdata.begin) return nullptr;
    const uint8_t* strAddr = nullptr;
    const size_t rsz = static_cast<size_t>(game.rdata.end - game.rdata.begin);
    for (size_t i = 0; i + kNeedle.size() + 1 <= rsz; ++i) {
        if (game.rdata.begin[i] == 'o' &&
            std::memcmp(game.rdata.begin + i, kNeedle.data(), kNeedle.size() + 1) == 0) {
            strAddr = game.rdata.begin + i;
            break;
        }
    }
    if (!strAddr) return nullptr;

    // Find LEA reg, [rip + disp32] in .text referencing strAddr
    const uint8_t* const tb = game.text.begin;
    const uint8_t* const te = game.text.end;
    for (const uint8_t* p = tb; p + 7 <= te; ++p) {
        if ((p[0] == 0x48 || p[0] == 0x4C) && p[1] == 0x8D && (p[2] & 0xC7u) == 0x05u) {
            if (RipTarget(p, 3, 7) == strAddr) {
                if (uint8_t* fn = PrimaryFunction(game, p)) {
                    return reinterpret_cast<OodleDecompressFn>(fn);
                }
            }
        }
    }
    return nullptr;
}

std::wstring DerivePaksDir()
{
    wchar_t exePath[MAX_PATH]{};
    const DWORD n = GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    if (!n || n >= MAX_PATH) return {};
    std::wstring p(exePath, n);
    // Strip \Binaries\Win64\OblivionRemastered-Win64-Shipping.exe (3 slashes)
    for (int k = 0; k < 3; ++k) {
        const size_t sl = p.find_last_of(L"\\/");
        if (sl == std::wstring::npos) return {};
        p.resize(sl);
    }
    return p + L"\\Content\\Paks";
}

}  // namespace

bool InstallHlodGapFill(bool beforeGameCode, bool enabled, const wchar_t* iniPath)
{
    if (g.installed) return true;
    if (!enabled) {
        Log("[hlodgap] HlodGapFill off in OblivionPerfFix.ini (takes a restart to switch on)");
        return false;
    }
    const GameModule& game = Game();
    if (!game.base || !game.text.begin) return false;

    if (iniPath && *iniPath) {
        std::wstring ip(iniPath);
        const size_t sl = ip.find_last_of(L"\\/");
        g.modDir = sl == std::wstring::npos ? L"." : ip.substr(0, sl);
    } else {
        g.modDir = L".";
    }
    g.paksDir = DerivePaksDir();

    auto findOne = [&](const char* pat, const char* lbl) -> uint8_t* {
        const auto hits = FindAll(game.text, ParsePattern(pat));
        if (hits.size() != 1) {
            Log("[hlodgap] pattern '%s' matched %zu (need 1): HlodGapFill not installed", lbl, hits.size());
            return nullptr;
        }
        return hits[0];
    };

    auto findOneCall = [&](const char* pat, const char* lbl) -> uint8_t* {
        const auto hits = FindAllCallable(game.text, ParsePattern(pat), "hlodgap");
        if (hits.size() != 1) {
            Log("[hlodgap] callable '%s' matched %zu (need 1): HlodGapFill not installed", lbl, hits.size());
            return nullptr;
        }
        return hits[0];
    };

    uint8_t* const fnReg = findOne(kPatRegisterHlod, "RegisterHLODActor");
    uint8_t* const fnUnreg = findOne(kPatUnregisterHlod, "UnregisterHLODActor");
    uint8_t* const fnShown = findOne(kPatOnLevelShown, "OnLevelShown");
    uint8_t* const fnHidden = findOne(kPatOnLevelHidden, "OnLevelHidden");
    uint8_t* const fnSetPath = findOneCall(kPatSetPath, "FSoftObjectPath::SetPath");
    uint8_t* const fnResolve = findOneCall(kPatResolve, "FSoftObjectPath::ResolveObject");
    uint8_t* const fnFree = findOneCall(kPatFree, "FMemory::Free");
    uint8_t* const fnLoadAsync = findOneCall(kPatLoadAsync, "LoadPackageAsync");
    uint8_t* const fnPe = FindProcessEvent();
    uint8_t* const fnFName = FindFNameCtor();
    uint8_t* const objArr = FindObjectArrayFromDtor();
    OodleDecompressFn fnOodle = FindOodleDecompress(game);

    if (!fnReg || !fnUnreg || !fnShown || !fnHidden || !fnSetPath || !fnResolve || !fnFree || !fnLoadAsync ||
        !fnPe || !fnFName || !objArr || !fnOodle) {
        Log("[hlodgap] missing dependency (pe=%d fn=%d oa=%d oodle=%d): HlodGapFill not installed",
            fnPe ? 1 : 0, fnFName ? 1 : 0, objArr ? 1 : 0, fnOodle ? 1 : 0);
        return false;
    }

    g.setPath = reinterpret_cast<SetPathFn>(fnSetPath);
    g.resolveObj = reinterpret_cast<ResolveFn>(fnResolve);
    g.fmemFree = reinterpret_cast<FreeFn>(fnFree);
    g.loadAsync = reinterpret_cast<LoadAsyncFn>(fnLoadAsync);
    g.processEvent = reinterpret_cast<ProcessEventFn>(fnPe);
    g.fnameCtor = reinterpret_cast<guard::FNameFn>(fnFName);
    g.objArray = objArr;
    g.oodleDecompress = fnOodle;

    const bool live = !beforeGameCode;
    const auto h1 = hook::InstallEntryDetour("hlodgap-reg", fnReg, 5, &HookRegisterHlod, &g.origRegisterHlod, live);
    const auto h2 =
        h1.ok ? hook::InstallEntryDetour("hlodgap-unreg", fnUnreg, 5, &HookUnregisterHlod, &g.origUnregisterHlod, live)
              : hook::HookResult{};
    const auto h3 =
        h2.ok ? hook::InstallEntryDetour("hlodgap-show", fnShown, 5, &HookOnLevelShown, &g.origOnLevelShown, live)
              : hook::HookResult{};
    const auto h4 =
        h3.ok ? hook::InstallEntryDetour("hlodgap-hide", fnHidden, 8, &HookOnLevelHidden, &g.origOnLevelHidden, live)
              : hook::HookResult{};

    if (!h4.ok) {
        Log("[hlodgap] hook installation failed (h1=%d h2=%d h3=%d h4=%d)", h1.ok, h2.ok, h3.ok, h4.ok);
        return false;
    }

    g.enabled.store(enabled, std::memory_order_release);
    g.lastEnabledState = enabled;
    g.installed = true;
    Log("[hlodgap] installed: Reg exe+0x%llX Unreg exe+0x%llX Shown exe+0x%llX Hidden exe+0x%llX Oodle exe+0x%llX (%s)",
        guard::Rva64(fnReg), guard::Rva64(fnUnreg), guard::Rva64(fnShown), guard::Rva64(fnHidden),
        guard::Rva64(reinterpret_cast<const void*>(fnOodle)), enabled ? "on" : "off");
    return true;
}

void SetHlodGapFill(bool enabled)
{
    g.enabled.store(enabled && g.installed, std::memory_order_release);
}

void HlodGapFillGameThreadTick()
{
    if (!g.installed) return;
    const bool en = g.enabled.load(std::memory_order_acquire);

    // Handle live toggle in INI: hide when off, restore TRUE per-cell visibility when on (never double-draw loaded cells!)
    if (en != g.lastEnabledState) {
        g.lastEnabledState = en;
        for (const auto& [guid, comps] : g.caseAComps) {
            bool wantVis = false;
            if (en) {
                wantVis = g.shownCellGuids.count(guid) == 0;
                if (auto hit = g.registeredHlod0s.find(guid); hit != g.registeredHlod0s.end()) {
                    if (uint8_t* hlod = ResolveRef(hit->second)) {
                        if (uint8_t* root = util::SafeReadPtr(hlod, static_cast<ptrdiff_t>(g.offActorRootComp))) {
                            uint8_t vb = 0;
                            if (g.offSceneVisByte > 0 &&
                                util::SafeReadAt(root, static_cast<ptrdiff_t>(g.offSceneVisByte), vb)) {
                                wantVis = (vb & g.offSceneVisMask) != 0;
                            }
                        }
                    }
                }
            }
            for (const auto& cref : comps) {
                if (uint8_t* c = ResolveRef(cref)) SetCompVisibility(c, wantVis);
            }
        }
        auto syncManaged = [&](auto& cellMap) {
            for (auto& [guid, cell] : cellMap) {
                const bool wantVis = en && g.shownCellGuids.count(guid) == 0;
                cell.visible = wantVis;
                for (const auto& cref : cell.comps) {
                    if (uint8_t* c = ResolveRef(cref)) SetCompVisibility(c, wantVis);
                }
            }
        };
        syncManaged(g.activeOrphans);
        syncManaged(g.activeDetails);
        if (en && g.activeIndex) {
            for (const auto& [guid, ref] : g.registeredHlod0s) QueueCaseACell(guid, ref);
        }
    }

    // Pick up completed background GapIndex
    {
        std::shared_ptr<const GapIndex> ready;
        uint64_t ser = 0;
        {
            std::lock_guard<std::mutex> lk(g.workerMu);
            if (g.completedIndex) {
                ready = std::move(g.completedIndex);
                ser = g.completedSerial;
            }
        }
        if (ready && ser == g.worldSerial) {
            g.activeIndex = std::move(ready);
            g.indexAppliedToExistingHlods = false;
            Log("[hlodgap] active index ready for %s (%s in %llu ms: %zu cells, LM=%llu/%llu, Detail=%llu/%llu)",
                g.activeIndex->mapName.c_str(), g.activeIndex->fromCache ? "cache hit" : "fresh scan",
                static_cast<unsigned long long>(g.activeIndex->buildMs), g.activeIndex->cells.size(),
                static_cast<unsigned long long>(g.activeIndex->landmarkBatches),
                static_cast<unsigned long long>(g.activeIndex->landmarkInstances),
                static_cast<unsigned long long>(g.activeIndex->detailBatches),
                static_cast<unsigned long long>(g.activeIndex->detailInstances));
        }
    }

    if (!en || !g.activeIndex) return;

    // Backfill any HLOD0 actors that registered before the worker finished, closest to camera first!
    if (!g.indexAppliedToExistingHlods) {
        g.indexAppliedToExistingHlods = true;
        for (const auto& [guid, ref] : g.registeredHlod0s) QueueCaseACell(guid, ref);
        UpdateProximityAndPrefetch();
        SortQueueByCameraDistance();
    }

    // Adaptive EMA calm-frame gate: skips ISM creation only during >25% frame spikes (works at any FPS / FG mode).
    LARGE_INTEGER nowQpc{};
    QueryPerformanceCounter(&nowQpc);
    if (g.qpcFreq == 0) {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        g.qpcFreq = f.QuadPart > 0 ? static_cast<uint64_t>(f.QuadPart) : 10000000ULL;
    }
    const uint64_t frameUs =
        g.lastTickQpc ? QpcToMicroseconds(static_cast<uint64_t>(nowQpc.QuadPart) - g.lastTickQpc, g.qpcFreq) : 0;
    g.lastTickQpc = static_cast<uint64_t>(nowQpc.QuadPart);
    if (frameUs > 0 && frameUs < 200000) {
        const uint64_t clamped = std::clamp<uint64_t>(frameUs, 4000, 33000);
        g.avgFrameUs = g.avgFrameUs == 0 ? clamped : (g.avgFrameUs * 15 + clamped) / 16;
    }
    const uint64_t calmLimitUs = g.avgFrameUs > 0 ? (g.avgFrameUs + g.avgFrameUs / 4 + 1500) : 20000;
    const bool calmFrame = frameUs == 0 || frameUs <= calmLimitUs;

    // Update Case B/D proximity & predictive prefetch ring every 15 frames; keep nearest-first order fresh
    ++g.frameCounter;
    if ((g.frameCounter % 15u) == 0u) UpdateProximityAndPrefetch();
    if ((g.frameCounter % 60u) == 0u && g.workQueue.size() > 16u) SortQueueByCameraDistance();

    // Drain ready ISM creations within QPC time budget on calm frames (zero Game-Thread blocking!)
    DrainWorkQueue(calmFrame);
}

void LogHlodGapFillStats()
{
    if (!g.installed) return;
    Log("[hlodgap] stats: maps=%llu cacheHits=%llu caseA=%llu (%llu) caseB=%llu (%llu) caseD=%llu (%llu) "
        "asyncReqs=%llu prefetch=%llu toggles=%llu freedB=%llu freedD=%llu pendingQ=%zu",
        static_cast<unsigned long long>(g.statMapsScanned.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statCacheHits.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statCaseAIsms.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statCaseAInsts.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statCaseBIsms.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statCaseBInsts.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statCaseDIsms.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statCaseDInsts.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statAsyncReqs.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statPrefetchReqs.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statOrphanToggles.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statOrphanDestroyed.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g.statDetailDestroyed.load(std::memory_order_relaxed)),
        g.statPendingQ.load(std::memory_order_relaxed));
}

void ShutdownHlodGapFill(bool otherThreadsEnded)
{
    g.stopWorker.store(true, std::memory_order_release);
    if (otherThreadsEnded) return;
    HANDLE th = nullptr;
    {
        std::lock_guard<std::mutex> lk(g.workerMu);
        th = g.workerThread;
        g.workerThread = nullptr;
    }
    if (th) {
        WaitForSingleObject(th, 500);
        CloseHandle(th);
    }
}

}  // namespace opf
