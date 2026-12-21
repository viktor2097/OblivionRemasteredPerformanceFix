// Reads OblivionPerfFix.ini (next to the DLL) into a Config.
// Schema defaults and straightforward INI bindings live in config_schema.def (single source of truth).
// Reads the INI file once into memory (1 ReadFile instead of ~400 GetPrivateProfileIntW calls).
#include "common.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace opf {
namespace {

std::string ToLowerAscii(std::string_view s)
{
    std::string out;
    out.resize(s.size());
    for (size_t i = 0; i < s.size(); ++i)
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    return out;
}

std::string_view TrimAscii(std::string_view s)
{
    while (!s.empty() && static_cast<unsigned char>(s.front()) <= 0x20u) s.remove_prefix(1);
    while (!s.empty() && static_cast<unsigned char>(s.back()) <= 0x20u) s.remove_suffix(1);
    return s;
}

class IniTable {
public:
    bool Load(const wchar_t* path)
    {
        if (!path || !*path) return false;
        HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0 || fsz.QuadPart > (16LL << 20)) {
            CloseHandle(h);
            return fsz.QuadPart == 0;
        }
        std::string raw(static_cast<size_t>(fsz.QuadPart), '\0');
        DWORD got = 0;
        const BOOL ok = ReadFile(h, raw.data(), static_cast<DWORD>(raw.size()), &got, nullptr);
        CloseHandle(h);
        if (!ok) return false;
        raw.resize(got);

        // Normalize UTF-16LE/BE or UTF-8 BOM to ASCII/UTF-8 text
        std::string text;
        if (raw.size() >= 2 && static_cast<uint8_t>(raw[0]) == 0xFFu && static_cast<uint8_t>(raw[1]) == 0xFEu) {
            const size_t n = (raw.size() - 2) / 2;
            text.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t ch = static_cast<uint8_t>(raw[2 + i * 2]) |
                                    (static_cast<uint16_t>(static_cast<uint8_t>(raw[3 + i * 2])) << 8);
                text.push_back(ch < 128u ? static_cast<char>(ch) : '?');
            }
        } else if (raw.size() >= 2 && static_cast<uint8_t>(raw[0]) == 0xFEu && static_cast<uint8_t>(raw[1]) == 0xFFu) {
            const size_t n = (raw.size() - 2) / 2;
            text.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t ch = (static_cast<uint16_t>(static_cast<uint8_t>(raw[2 + i * 2])) << 8) |
                                    static_cast<uint8_t>(raw[3 + i * 2]);
                text.push_back(ch < 128u ? static_cast<char>(ch) : '?');
            }
        } else {
            size_t off = 0;
            if (raw.size() >= 3 && static_cast<uint8_t>(raw[0]) == 0xEFu &&
                static_cast<uint8_t>(raw[1]) == 0xBBu && static_cast<uint8_t>(raw[2]) == 0xBFu) {
                off = 3;
            }
            text.assign(raw.data() + off, raw.size() - off);
        }

        std::string curSec;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t nl = text.find('\n', pos);
            if (nl == std::string::npos) nl = text.size();
            std::string_view line(text.data() + pos, nl - pos);
            pos = nl < text.size() ? nl + 1 : text.size();
            line = TrimAscii(line);
            if (line.empty() || line.front() == ';') continue;
            if (line.front() == '[') {
                const size_t close = line.find(']');
                if (close != std::string_view::npos) {
                    curSec = ToLowerAscii(TrimAscii(line.substr(1, close - 1)));
                }
                continue;
            }
            const size_t eq = line.find('=');
            if (eq == std::string_view::npos) continue;
            const std::string_view k = TrimAscii(line.substr(0, eq));
            if (k.empty()) continue;
            std::string_view v = TrimAscii(line.substr(eq + 1));
            if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
                v = TrimAscii(v.substr(1, v.size() - 2));
            }
            std::string fullKey;
            fullKey.reserve(curSec.size() + 1 + k.size());
            fullKey.append(curSec);
            fullKey.push_back('\x1f');
            for (unsigned char c : k) fullKey.push_back(static_cast<char>(std::tolower(c)));
            entries_.emplace(std::move(fullKey), std::string(v));  // first occurrence wins (Win32 semantics)
        }
        return true;
    }

    int GetInt(const wchar_t* section, const wchar_t* key, int def) const
    {
        if (entries_.empty() || !section || !key) return def;
        std::string fullKey;
        for (const wchar_t* p = section; *p; ++p)
            fullKey.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p & 0x7Fu))));
        fullKey.push_back('\x1f');
        for (const wchar_t* p = key; *p; ++p)
            fullKey.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p & 0x7Fu))));
        const auto it = entries_.find(fullKey);
        if (it == entries_.end() || it->second.empty()) return def;
        const char* s = it->second.c_str();
        char* end = nullptr;
        const bool isHex = (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ||
                           ((s[0] == '+' || s[0] == '-') && s[1] == '0' && (s[2] == 'x' || s[2] == 'X'));
        const long long v = std::strtoll(s, &end, isHex ? 16 : 10);
        if (end == s) return 0;  // Win32 GetPrivateProfileIntW returns 0 on non-numeric value
        return static_cast<int>(v);
    }

private:
    std::unordered_map<std::string, std::string> entries_;
};

}  // namespace

Config LoadConfig(const wchar_t* iniPath)
{
    Config c;
    IniTable ini;
    ini.Load(iniPath);
    auto get = [&](const wchar_t* section, const wchar_t* key, int def) {
        return ini.GetInt(section, key, def);
    };

    // 1. Declarative schema reads (380+ keys generated from config_schema.def).
#define OPF_CFG_BOOL(field, sec, key, def)     c.field = get(sec, key, c.field ? 1 : 0) != 0;
#define OPF_CFG_INT(field, sec, key, def)      c.field = get(sec, key, c.field);
#define OPF_CFG_INT_01(field, sec, key, def)   c.field = get(sec, key, c.field) != 0 ? 1 : 0;
#define OPF_CFG_INT_EQ1(field, sec, key, def)  c.field = get(sec, key, c.field) == 1 ? 1 : 0;
#define OPF_CFG_LOCAL(type, field, def)
#include "config_schema.def"
#undef OPF_CFG_BOOL
#undef OPF_CFG_INT
#undef OPF_CFG_INT_01
#undef OPF_CFG_INT_EQ1
#undef OPF_CFG_LOCAL

    // 2. Adaptive / custom-default / multi-rule INI reads.
    {
        const int v = get(L"Fixes", L"StartupBarFinish", c.startupBarFinish);
        c.startupBarFinish = (v == 1 || v == 2) ? v : 0;
    }
    c.topicSort = get(L"Fixes", L"TopicSort", c.topicSort) == 1 ? 1 : 0;
    c.formCastCache = get(L"Fixes", L"FormCastCache", c.formCastCache) == 1 ? 1 : 0;
    c.ownerScanHint = get(L"Fixes", L"OwnerScanHint", c.ownerScanHint) == 1 ? 1 : 0;
    c.unfreezeClothSkip = get(L"Fixes", L"UnfreezeClothSkip", c.unfreezeClothSkip) != 0 ? 1 : 0;
    {
        const int v = get(L"Fixes", L"EquipRefreshKeepCloth", c.equipRefreshKeepCloth);
        c.equipRefreshKeepCloth = (v == 1 || v == 2) ? v : 0;
    }
    c.rdgBufferPoolHoldFrames = get(L"Fixes", L"RdgBufferPoolHoldFrames", 1800);
    c.rvtDeferredInstanceCull = get(L"Fixes", L"RvtDeferredInstanceCull", 1);
    c.rvtLandTrimMode = get(L"Fixes", L"RvtLandTrimMode", 3);
    c.waterCaptureSharedVT = get(L"Fixes", L"WaterCaptureSharedVT", 1);
    c.waterCaptureNoDecals = get(L"Fixes", L"WaterCaptureNoDecals", 1) == 1;
    c.mapCaptureAnimWakeFix = get(L"Fixes", L"MapCaptureAnimWakeFix", c.mapCaptureAnimWakeFix) != 0;
    c.mapLocalCaptureLazy = get(L"Fixes", L"MapLocalCaptureLazy", c.mapLocalCaptureLazy) != 0;
    {
        const int v = get(L"Fixes", L"MapIconAhead", c.mapIconAhead);
        c.mapIconAhead = v > 0 ? ((v & 7) | 1) : (v != 0 ? 1 : 0);
    }
    {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            const uint64_t totalGB = ms.ullTotalPhys >> 30;
            if (totalGB >= 28) c.osPageCacheMB = 256;
            else if (totalGB >= 20) c.osPageCacheMB = 128;
        }
        c.osPageCacheTrimSeconds = 15;
    }
    c.osPageCache = get(L"Fixes", L"OsPageCache", c.osPageCache);
    c.osPageCacheAsyncRelease = get(L"Fixes", L"OsPageCacheAsyncRelease", c.osPageCacheAsyncRelease);
    c.osPageCacheMB = get(L"Fixes", L"OsPageCacheMB", c.osPageCacheMB);
    c.osPageCacheTrimSeconds = get(L"Fixes", L"OsPageCacheTrimSeconds", c.osPageCacheTrimSeconds);

    // 3. Normalization, mode flattening, and range clamps (identical to legacy config.cpp).
    auto inRangeOr = [](int v, int lo, int hi, int fallback) { return (v < lo || v > hi) ? fallback : v; };

    c.frameGenOffRaceFix = inRangeOr(c.frameGenOffRaceFix, 0, 2, 1);
    c.lumenGroupsPrior = std::clamp(c.lumenGroupsPrior, 0, 16 * 1024 * 1024);
    c.menuFileCache = c.menuFileCache != 0 ? 1 : 0;
    c.prePlacedRecordGuard = inRangeOr(c.prePlacedRecordGuard, 0, 2, 1);
    c.cloudEmptyLayerFix = inRangeOr(c.cloudEmptyLayerFix, 0, 2, 0);
    c.horseTurnDeadBandRead = c.horseTurnDeadBand;
    c.horseTurnDeadBand = inRangeOr(c.horseTurnDeadBand, 0, 10, 0);
    c.dfAtlasKeep = inRangeOr(c.dfAtlasKeep, 0, 2, 1);
    c.dfAddSpreadBudget = std::clamp(c.dfAddSpreadBudget, 256, 1048576);
    c.dfAddSpreadNearM = std::clamp(c.dfAddSpreadNearM, 0, 1000);

    if (c.clothRegisterLite) c.clothRegisterLite = 3;
    if (c.rigVmHashMemo) c.rigVmHashMemo = 1;
    if (c.rigLogicMapCache) c.rigLogicMapCache = 1;
    if (c.rtSceneBufferKeep != 0 && c.rtSceneBufferKeep != 2) c.rtSceneBufferKeep = 1;
    if (c.waterCaptureFastMeshScan) c.waterCaptureFastMeshScan = 1;
    if (c.frameRateLimitAtStart) c.frameRateLimitAtStart = 1;
    if (c.navLinkFast) c.navLinkFast = 1;
    if (c.saveBytesBulk) c.saveBytesBulk = 1;
    if (c.saveBytesBulkRead) c.saveBytesBulkRead = 1;
    if (c.saveRefIdIndex) c.saveRefIdIndex = 1;
    if (c.saveDataBulk) c.saveDataBulk = 1;
    if (c.saveThumbnailAsync) c.saveThumbnailAsync = 1;
    if (c.taskWaitDeadlockGuard) c.taskWaitDeadlockGuard = 1;
    if (c.psoCompileThreadPool < -1) c.psoCompileThreadPool = -1;

    c.rigTraceReuse = inRangeOr(c.rigTraceReuse, 0, 2, 1);
    c.waterLineGate = inRangeOr(c.waterLineGate, 0, 2, 0);
    c.perceptionLosPrefetch = inRangeOr(c.perceptionLosPrefetch, 0, 2, 0);
    c.parallelFileReads = std::clamp(c.parallelFileReads, 0, 16);

    if (c.monitorNativeCache) c.monitorNativeCache = 1;
    if (c.stringTableMemo) c.stringTableMemo = 1;
    if (c.itemSortMemo) c.itemSortMemo = 1;
    if (c.itemTileFast) c.itemTileFast = 1;
    if (c.mapIconBuildOnce) c.mapIconBuildOnce = 1;
    if (c.mapTileCarry == 2) c.mapTileCarry = 1;
    if (c.mapOpenSplit) c.mapOpenSplit = 1;
    c.transientHeapKeepMB = std::clamp(c.transientHeapKeepMB, 0, 1024);
    if (c.menuPreviewRefreshOnce) c.menuPreviewRefreshOnce = 1;
    if (c.waterRebuildSkip) c.waterRebuildSkip = 1;

    c.createAheadSlackMs = std::clamp(c.createAheadSlackMs, 1, 14);
    c.createAheadPool = std::clamp(c.createAheadPool, 0, 32);
    if (c.createAheadPool > 0 && c.createAheadPool < 12) c.createAheadPool = 12;
    c.createAheadDueMs = std::clamp(c.createAheadDueMs, 0, 33);
    if (c.createAheadDueMs > 0 && c.createAheadDueMs < 18) c.createAheadDueMs = 18;
    c.streamOutEndPlaySlice = std::clamp(c.streamOutEndPlaySlice, 0, 1000);
    c.gcMarkPriority = std::clamp(c.gcMarkPriority, 0, 2);
    c.gcPassAfterBusy = std::clamp(c.gcPassAfterBusy, 0, 1000);
    if (c.gcPassAfterBusy > 1 && c.gcPassAfterBusy < 100) c.gcPassAfterBusy = 100;
    c.npcDeferAnimInit = inRangeOr(c.npcDeferAnimInit, 0, 2, 0);
    if (c.pacingFadeAware > 1) c.pacingFadeAware = 1;
    c.cmdMemPregrow = std::clamp(c.cmdMemPregrow, 0, 1024);
    c.cmdMemGiveBackHeadroomMB = std::clamp(c.cmdMemGiveBackHeadroomMB, 0, 8192);
    c.gpuPoolKeepIniMB = c.gpuPoolKeepMB;
    c.gpuPoolKeepMB = std::clamp(c.gpuPoolKeepMB, 0, 4096);
    c.gpuPoolSpareQuietMs = std::clamp(c.gpuPoolSpareQuietMs, 0, 2000);
    c.allocatorTrimCopyFloor = std::clamp(c.allocatorTrimCopyFloor, 0, 512);
    c.hangReportSeconds = std::clamp(c.hangReportSeconds, 5, 120);
    return c;
}

}  // namespace opf
