// Reads OblivionPerfFix.ini (next to the DLL) into a Config.
// Schema defaults and straightforward INI bindings live in config_schema.def (single source of truth).
#include "common.h"

#include <algorithm>

namespace opf {

Config LoadConfig(const wchar_t* iniPath)
{
    Config c;
    auto get = [&](const wchar_t* section, const wchar_t* key, int def) {
        return static_cast<int>(GetPrivateProfileIntW(section, key, def, iniPath));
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
