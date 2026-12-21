// D3dShaderCacheFast (D3dShaderCacheNoCompress + D3dShaderCacheAsyncFlush):
// Eliminates Windows 11 D3DSCache.dll SQLite WAL checkpoint lockups (60-93 ms) during DX12 shader caching:
//
// Root cause proven via elevated kernel ETW + Microsoft public PDBs:
//   1. D3DSCache!ShaderDiskCacheSQLite::ShaderDiskCacheSQLite calls DeviceIoControl(FSCTL_SET_COMPRESSION,
//      COMPRESSION_FORMAT_DEFAULT) whenever a .dxcache database is not yet NTFS-compressed, saving ~1.1%
//      disk space on incompressible shader binaries while causing NtfsPrepareCompressedWriteBuffer ->
//      RtlCompressBufferLZNT1 to burn 60-93 ms of CPU on every 4 MB SQLite WAL auto-checkpoint.
//   2. D3DSCache!RWPool<ShaderDiskCacheSQLite>::RetrieveForWrite holds std::shared_mutex EXCLUSIVE across
//      the entire WAL checkpoint including FlushFileBuffers(hDb), blocking every concurrent CreatePipelineState
//      lookup (D3DSCache!RWPool::RetrieveForRead) for the entire 74-93 ms duration.
//
// Fix (generic Windows DX12 / D3DSCache.dll IAT hooks — applies to NVIDIA and AMD equally, zero visual change):
//   - Register LdrRegisterDllNotification so D3DSCache.dll's IAT is patched before its DllMain or constructor runs
//     (and patch immediately if D3DSCache.dll is already loaded).
//   - NoCompress: IAT-hook D3DSCache.dll!DeviceIoControl to swallow FSCTL_SET_COMPRESSION (0x9C040) when requesting
//     non-zero compression on tracked .dxcache/.val handles (explicit COMPRESSION_FORMAT_NONE passes through).
//   - AsyncFlush: IAT-hook D3DSCache.dll!CreateFileW/CreateFile2/FlushFileBuffers/CloseHandle so FlushFileBuffers on
//     tracked main database handles (.dxcache/.val — NEVER .dxcache-wal/.dxcache-shm/.idx) returns immediately and
//     hands off a duplicated handle to one BELOW_NORMAL mod worker thread (OPF-SCacheFlush) outside D3DSCache's
//     exclusive SRW lock, coalesced within 200 ms (bounded at 1500 ms max age), and drained cleanly on CloseHandle
//     and before process exit (TerminateProcess).
#include "common.h"
#include "../core/rollback_safe.h"

#include <winioctl.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>

namespace opf {
namespace {

constexpr DWORD kFsctlSetCompression = 0x0009C040u;  // FSCTL_SET_COMPRESSION
constexpr size_t kMaxTrackedHandles = 64;
constexpr DWORD kDefaultDebounceMs = 200;
constexpr DWORD kDefaultMaxAgeMs = 1500;

using CreateFileWFn = HANDLE(WINAPI*)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
using CreateFile2Fn = HANDLE(WINAPI*)(LPCWSTR, DWORD, DWORD, DWORD, LPCREATEFILE2_EXTENDED_PARAMETERS);
using FlushFileBuffersFn = BOOL(WINAPI*)(HANDLE);
using DeviceIoControlFn = BOOL(WINAPI*)(HANDLE, DWORD, LPVOID, DWORD, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);
using CloseHandleFn = BOOL(WINAPI*)(HANDLE);

// Minimal ntdll LdrRegisterDllNotification declarations (Windows Vista+).
struct OpfUnicodeString {
    USHORT Length;
    USHORT MaximumLength;
    PWSTR Buffer;
};
struct OpfLdrDllLoadedData {
    ULONG Flags;
    const OpfUnicodeString* FullDllName;
    const OpfUnicodeString* BaseDllName;
    PVOID DllBase;
    ULONG SizeOfImage;
};
struct OpfLdrDllUnloadedData {
    ULONG Flags;
    const OpfUnicodeString* FullDllName;
    const OpfUnicodeString* BaseDllName;
    PVOID DllBase;
    ULONG SizeOfImage;
};
union OpfLdrDllNotificationData {
    OpfLdrDllLoadedData Loaded;
    OpfLdrDllUnloadedData Unloaded;
};
constexpr ULONG kLdrDllLoaded = 1;
constexpr ULONG kLdrDllUnloaded = 2;
using LdrDllNotifyCallbackFn = VOID(CALLBACK*)(ULONG reason, const OpfLdrDllNotificationData* data, PVOID ctx);
using LdrRegisterDllNotificationFn = LONG(NTAPI*)(ULONG flags, LdrDllNotifyCallbackFn cb, PVOID ctx, PVOID* cookie);
using LdrUnregisterDllNotificationFn = LONG(NTAPI*)(PVOID cookie);

struct HandleSlot {
    HANDLE origHandle = INVALID_HANDLE_VALUE;
    HANDLE dupHandle = INVALID_HANDLE_VALUE;
    uint64_t dirtyGen = 0;
    uint64_t flushedGen = 0;
    uint64_t firstDirtyMs = 0;
    uint64_t lastDirtyMs = 0;
    bool allowAsyncFlush = false;
    bool isCompressed = false;
    bool inFlight = false;
    bool closing = false;
    bool inUse = false;
};

// Patch & module state (g_patchLock NEVER held across Log(), CreateThread(), or I/O).
SRWLOCK g_patchLock = SRWLOCK_INIT;
void* g_ldrCookie = nullptr;
uint8_t* g_hookedBase = nullptr;
std::atomic<bool> g_installed{false};
std::atomic<bool> g_everPatched{false};
std::atomic<bool> g_patchedNow{false};
std::atomic<bool> g_patchLogPending{false};
std::atomic<uint32_t> g_patchedSlotsMask{0};  // bit 0: CreateFileW, 1: CreateFile2, 2: Flush, 3: DevIo, 4: Close

// Live toggles.
std::atomic<bool> g_noCompress{true};
std::atomic<bool> g_asyncFlush{true};
std::atomic<DWORD> g_debounceMs{kDefaultDebounceMs};
std::atomic<DWORD> g_maxAgeMs{kDefaultMaxAgeMs};

// Original IAT targets (published with release before IAT write; never cleared while hooks may be active).
std::atomic<CreateFileWFn> g_origCreateFileW{nullptr};
std::atomic<CreateFile2Fn> g_origCreateFile2{nullptr};
std::atomic<FlushFileBuffersFn> g_origFlushFileBuffers{nullptr};
std::atomic<DeviceIoControlFn> g_origDeviceIoControl{nullptr};
std::atomic<CloseHandleFn> g_origCloseHandle{nullptr};

// Handle table & worker thread synchronization.
SRWLOCK g_tableLock = SRWLOCK_INIT;
CONDITION_VARIABLE g_wakeCv = CONDITION_VARIABLE_INIT;
CONDITION_VARIABLE g_doneCv = CONDITION_VARIABLE_INIT;
HandleSlot g_slots[kMaxTrackedHandles] = {};
std::atomic<int> g_activeSlots{0};

SRWLOCK g_workerInitLock = SRWLOCK_INIT;
HANDLE g_worker = nullptr;
std::atomic<bool> g_workerReady{false};
std::atomic<bool> g_stop{false};
std::atomic<bool> g_draining{false};

// Optional test overrides (null in production -> real Win32 APIs / LoadingScreenNow()).
using DupHandleFn = BOOL(WINAPI*)(HANDLE, HANDLE, HANDLE, LPHANDLE, DWORD, BOOL, DWORD);
using AttrQueryFn = DWORD (*)(HANDLE);
std::atomic<DupHandleFn> g_dupFn{nullptr};
std::atomic<AttrQueryFn> g_attrFn{nullptr};
std::atomic<int> g_loadingOverride{-2};  // -2 = use real LoadingScreenNow(), else forced -1/0/1
std::atomic<bool> g_compressedLogged{false};
std::atomic<uint64_t> g_compressedOpens{0};

// Statistics.
std::atomic<uint64_t> g_trackedOpens{0};
std::atomic<uint64_t> g_trackedCloses{0};
std::atomic<uint64_t> g_compressSwallowed{0};
std::atomic<uint64_t> g_flushesDeferred{0};
std::atomic<uint64_t> g_flushesPassthrough{0};
std::atomic<uint64_t> g_flushesCompleted{0};
std::atomic<uint64_t> g_flushesOnClose{0};
std::atomic<uint64_t> g_flushTotalUs{0};
std::atomic<uint64_t> g_flushMaxUs{0};
std::atomic<uint64_t> g_tableFull{0};
std::atomic<uint64_t> g_dupFailed{0};

bool PinSelfForCacheHooks()
{
    static std::atomic<bool> s_pinned{false};
    if (s_pinned.load(std::memory_order_acquire)) return true;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&PinSelfForCacheHooks), &mod) ||
        !mod) {
        return false;
    }
    s_pinned.store(true, std::memory_order_release);
    return true;
}

bool AsciiEqNoCaseW(const wchar_t* a, const wchar_t* b, size_t n) noexcept
{
    for (size_t i = 0; i < n; ++i) {
        wchar_t ca = a[i];
        wchar_t cb = b[i];
        if (ca >= L'A' && ca <= L'Z') ca = static_cast<wchar_t>(ca + (L'a' - L'A'));
        if (cb >= L'A' && cb <= L'Z') cb = static_cast<wchar_t>(cb + (L'a' - L'A'));
        if (ca != cb) return false;
    }
    return true;
}

// Matches exact main shader-cache DB paths ending in ".dxcache" or ".val" (case-insensitive).
// Explicitly does NOT match ".dxcache-wal", ".dxcache-shm", ".dxcache-journal", ".idx", etc.
bool IsShaderCacheDbPath(const wchar_t* path) noexcept
{
    if (!path || !path[0]) return false;
    const size_t len = wcslen(path);
    if (len > 8 && AsciiEqNoCaseW(path + len - 8, L".dxcache", 8)) return true;
    if (len > 4 && AsciiEqNoCaseW(path + len - 4, L".val", 4)) return true;
    return false;
}

bool IsD3dSCacheBaseName(const OpfUnicodeString* u) noexcept
{
    if (!u || !u->Buffer) return false;
    constexpr size_t kNameChars = 13;  // "D3DSCache.dll"
    if (u->Length != kNameChars * sizeof(wchar_t)) return false;
    return AsciiEqNoCaseW(u->Buffer, L"d3dscache.dll", kNameChars);
}

// SEH-guarded PE import scanner across ALL imported DLL descriptors of `base` (handles API-set DLLs
// like api-ms-win-core-file-l1-1-0.dll as well as KERNEL32.dll / KERNELBASE.dll).
void** FindAnyImportSlotSeh(uint8_t* base, const char* funcName) noexcept
{
    if (!base || !funcName || !funcName[0]) return nullptr;
    __try {
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew < 0) return nullptr;
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE || nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64) return nullptr;
        const uint32_t imgSize = nt->OptionalHeader.SizeOfImage;
        const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (!dir.VirtualAddress || dir.Size < sizeof(IMAGE_IMPORT_DESCRIPTOR) || dir.VirtualAddress >= imgSize) return nullptr;

        for (size_t off = dir.VirtualAddress; off + sizeof(IMAGE_IMPORT_DESCRIPTOR) <= imgSize;
             off += sizeof(IMAGE_IMPORT_DESCRIPTOR)) {
            const auto* imp = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + off);
            if (!imp->Name && !imp->FirstThunk) break;
            if (!imp->FirstThunk || imp->FirstThunk >= imgSize) continue;
            const uint32_t lookupRva = imp->OriginalFirstThunk ? imp->OriginalFirstThunk : imp->FirstThunk;
            if (!lookupRva || lookupRva >= imgSize) continue;

            for (size_t i = 0; lookupRva + (i + 1) * sizeof(IMAGE_THUNK_DATA64) <= imgSize &&
                               imp->FirstThunk + (i + 1) * sizeof(IMAGE_THUNK_DATA64) <= imgSize;
                 ++i) {
                const auto* orig = reinterpret_cast<const IMAGE_THUNK_DATA64*>(base + lookupRva) + i;
                if (!orig->u1.AddressOfData) break;
                if (IMAGE_SNAP_BY_ORDINAL64(orig->u1.Ordinal)) continue;
                const uint64_t nameRva = orig->u1.AddressOfData;
                if (nameRva + 2 >= imgSize) continue;
                const char* imported = reinterpret_cast<const char*>(base + nameRva + 2);
                if (strcmp(imported, funcName) == 0) {
                    auto** slot = reinterpret_cast<void**>(base + imp->FirstThunk + i * sizeof(void*));
                    return slot;
                }
            }
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
    return nullptr;
}

uint64_t NowUs() noexcept
{
    static uint64_t s_freq = 0;
    if (!s_freq) {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        s_freq = f.QuadPart > 0 ? static_cast<uint64_t>(f.QuadPart) : 10000000ull;
    }
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    return QpcToMicroseconds(static_cast<uint64_t>(now.QuadPart), s_freq);
}

void RaiseMaxU64(std::atomic<uint64_t>& dst, uint64_t v) noexcept
{
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

void CloseDupSafe(HANDLE h) noexcept
{
    if (h == INVALID_HANDLE_VALUE || h == nullptr) return;
    if (const CloseHandleFn origClose = g_origCloseHandle.load(std::memory_order_acquire)) origClose(h);
    else ::CloseHandle(h);
}

int EffectiveLoadingState() noexcept
{
    const int ov = g_loadingOverride.load(std::memory_order_acquire);
    return ov != -2 ? ov : LoadingScreenNow();
}

DWORD WINAPI FlusherThreadProc(LPVOID)
{
    DescribeThread(GetCurrentThread(), L"OPF-SCacheFlush");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);

    for (;;) {
        HANDLE flushDup = INVALID_HANDLE_VALUE;
        uint64_t targetGen = 0;
        size_t pickedIdx = kMaxTrackedHandles;

        AcquireSRWLockExclusive(&g_tableLock);
        for (;;) {
            const uint64_t nowMs = GetTickCount64();
            const DWORD debounce = g_debounceMs.load(std::memory_order_relaxed);
            const DWORD maxAge = g_maxAgeMs.load(std::memory_order_relaxed);
            const bool draining = g_draining.load(std::memory_order_acquire);
            const bool stopping = g_stop.load(std::memory_order_acquire);
            const int loading = EffectiveLoadingState();

            DWORD minWaitMs = INFINITE;
            pickedIdx = kMaxTrackedHandles;

            for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
                HandleSlot& s = g_slots[i];
                if (!s.inUse || s.inFlight || s.closing || s.dupHandle == INVALID_HANDLE_VALUE) continue;
                if (s.dirtyGen == s.flushedGen) continue;

                // On an NTFS-compressed .dxcache, NtfsCommonFlushBuffers holds Fcb->Resource EXCLUSIVE
                // for 80-160 ms running RtlCompressBufferLZNT1, which blocks concurrent ReadFile lookups.
                // Defer explicit FlushFileBuffers until a loading screen (loading == 1), CloseHandle, or
                // process exit; Windows' Cache Manager lazy writer persists dirty pages asynchronously in
                // small chunks meanwhile. When loading state is unknown (-1) or the file is uncompressed,
                // flush on the normal debounce/max-age schedule.
                if (s.isCompressed && !draining && !stopping && loading == 0) {
                    continue;
                }

                const uint64_t sinceLast = nowMs >= s.lastDirtyMs ? (nowMs - s.lastDirtyMs) : debounce;
                const uint64_t sinceFirst = nowMs >= s.firstDirtyMs ? (nowMs - s.firstDirtyMs) : maxAge;
                if (draining || stopping || (s.isCompressed && loading == 1) || sinceLast >= debounce || sinceFirst >= maxAge) {
                    pickedIdx = i;
                    s.inFlight = true;
                    flushDup = s.dupHandle;
                    targetGen = s.dirtyGen;
                    break;
                }
                const uint64_t remLast = debounce - sinceLast;
                const uint64_t remFirst = maxAge - sinceFirst;
                const DWORD rem = static_cast<DWORD>(remLast < remFirst ? remLast : remFirst);
                if (rem < minWaitMs) minWaitMs = rem;
            }

            if (pickedIdx < kMaxTrackedHandles) break;
            if (stopping) {
                ReleaseSRWLockExclusive(&g_tableLock);
                return 0;
            }
            if (draining) WakeAllConditionVariable(&g_doneCv);
            SleepConditionVariableSRW(&g_wakeCv, &g_tableLock, minWaitMs == 0 ? 1 : minWaitMs, 0);
        }
        ReleaseSRWLockExclusive(&g_tableLock);

        const FlushFileBuffersFn origFlush = g_origFlushFileBuffers.load(std::memory_order_acquire);
        if (origFlush && flushDup != INVALID_HANDLE_VALUE) {
            const uint64_t t0 = NowUs();
            origFlush(flushDup);
            const uint64_t dt = NowUs() - t0;
            g_flushesCompleted.fetch_add(1, std::memory_order_relaxed);
            g_flushTotalUs.fetch_add(dt, std::memory_order_relaxed);
            RaiseMaxU64(g_flushMaxUs, dt);
        }

        HANDLE orphanDup = INVALID_HANDLE_VALUE;
        AcquireSRWLockExclusive(&g_tableLock);
        HandleSlot& doneSlot = g_slots[pickedIdx];
        if (doneSlot.inUse && doneSlot.dupHandle == flushDup) {
            doneSlot.flushedGen = targetGen;
            if (doneSlot.dirtyGen == targetGen) doneSlot.firstDirtyMs = 0;
            doneSlot.inFlight = false;
            if (doneSlot.closing && doneSlot.origHandle == INVALID_HANDLE_VALUE) {
                // Retired orphan slot (reused handle closed outside D3DSCache's IAT): reclaim now.
                orphanDup = doneSlot.dupHandle;
                doneSlot = {};
                g_activeSlots.fetch_sub(1, std::memory_order_relaxed);
            }
        } else {
            doneSlot.inFlight = false;
        }
        WakeAllConditionVariable(&g_doneCv);
        ReleaseSRWLockExclusive(&g_tableLock);
        if (orphanDup != INVALID_HANDLE_VALUE) CloseDupSafe(orphanDup);
    }
}

bool EnsureFlusherStarted()
{
    if (g_workerReady.load(std::memory_order_acquire)) return true;
    if (g_stop.load(std::memory_order_acquire)) return false;

    AcquireSRWLockExclusive(&g_workerInitLock);
    bool ok = g_workerReady.load(std::memory_order_relaxed);
    if (!ok && !g_stop.load(std::memory_order_acquire) && !g_worker) {
        g_worker = CreateThread(nullptr, 64 * 1024, &FlusherThreadProc, nullptr, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
        if (g_worker) {
            g_workerReady.store(true, std::memory_order_release);
            ok = true;
        }
    }
    ReleaseSRWLockExclusive(&g_workerInitLock);
    return ok;
}

void TrackDbHandle(HANDLE hFile, const wchar_t* path, DWORD flagsAndAttrs)
{
    if (hFile == INVALID_HANDLE_VALUE || hFile == nullptr) return;
    if (!IsShaderCacheDbPath(path)) return;

    const bool canAsync = (flagsAndAttrs & FILE_FLAG_OVERLAPPED) == 0;
    HANDLE dup = INVALID_HANDLE_VALUE;
    if (canAsync) {
        const DupHandleFn dupFn = g_dupFn.load(std::memory_order_acquire);
        const BOOL ok = dupFn
                            ? dupFn(GetCurrentProcess(), hFile, GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS)
                            : ::DuplicateHandle(GetCurrentProcess(), hFile, GetCurrentProcess(), &dup, 0, FALSE,
                                                DUPLICATE_SAME_ACCESS);
        if (!ok || dup == INVALID_HANDLE_VALUE || dup == nullptr) {
            dup = INVALID_HANDLE_VALUE;
            g_dupFailed.fetch_add(1, std::memory_order_relaxed);
        }
    }

    bool isCompressed = false;
    if (dup != INVALID_HANDLE_VALUE) {
        if (const AttrQueryFn attrFn = g_attrFn.load(std::memory_order_acquire)) {
            isCompressed = (attrFn(dup) & FILE_ATTRIBUTE_COMPRESSED) != 0;
        } else {
            BY_HANDLE_FILE_INFORMATION bhfi{};
            if (GetFileInformationByHandle(dup, &bhfi)) {
                isCompressed = (bhfi.dwFileAttributes & FILE_ATTRIBUTE_COMPRESSED) != 0;
            }
        }
    }
    if (isCompressed) g_compressedOpens.fetch_add(1, std::memory_order_relaxed);

    HANDLE staleDupToClose = INVALID_HANDLE_VALUE;
    bool inserted = false;

    AcquireSRWLockExclusive(&g_tableLock);
    // Defensive cleanup if OS recycled a handle value that was closed outside D3DSCache's IAT.
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
        HandleSlot& s = g_slots[i];
        if (s.inUse && s.origHandle == hFile) {
            if (!s.inFlight) {
                staleDupToClose = s.dupHandle;
                s = {};
                g_activeSlots.fetch_sub(1, std::memory_order_relaxed);
            } else {
                // Extremely unlikely: retire its origHandle key so the new handle does not collide.
                s.origHandle = INVALID_HANDLE_VALUE;
                s.closing = true;
            }
            break;
        }
    }
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
        HandleSlot& s = g_slots[i];
        if (!s.inUse) {
            s = {};
            s.origHandle = hFile;
            s.dupHandle = dup;
            s.allowAsyncFlush = canAsync && (dup != INVALID_HANDLE_VALUE);
            s.isCompressed = isCompressed;
            s.inUse = true;
            g_activeSlots.fetch_add(1, std::memory_order_relaxed);
            inserted = true;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_tableLock);

    if (staleDupToClose != INVALID_HANDLE_VALUE) CloseDupSafe(staleDupToClose);
    if (!inserted) {
        if (dup != INVALID_HANDLE_VALUE) CloseDupSafe(dup);
        g_tableFull.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_trackedOpens.fetch_add(1, std::memory_order_relaxed);
}

bool IsTrackedHandleShared(HANDLE hFile) noexcept
{
    if (hFile == INVALID_HANDLE_VALUE || hFile == nullptr) return false;
    if (g_activeSlots.load(std::memory_order_relaxed) <= 0) return false;
    bool found = false;
    AcquireSRWLockShared(&g_tableLock);
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
        const HandleSlot& s = g_slots[i];
        if (s.inUse && !s.closing && s.origHandle == hFile) {
            found = true;
            break;
        }
    }
    ReleaseSRWLockShared(&g_tableLock);
    return found;
}

HANDLE WINAPI HookCreateFileW(LPCWSTR fileName, DWORD desiredAccess, DWORD shareMode, LPSECURITY_ATTRIBUTES secAttrs,
                              DWORD creationDisp, DWORD flagsAndAttrs, HANDLE tmpl)
{
    const CreateFileWFn orig = g_origCreateFileW.load(std::memory_order_acquire);
    const HANDLE h = orig ? orig(fileName, desiredAccess, shareMode, secAttrs, creationDisp, flagsAndAttrs, tmpl)
                          : INVALID_HANDLE_VALUE;
    if (h != INVALID_HANDLE_VALUE && fileName) TrackDbHandle(h, fileName, flagsAndAttrs);
    return h;
}

HANDLE WINAPI HookCreateFile2(LPCWSTR fileName, DWORD desiredAccess, DWORD shareMode, DWORD creationDisp,
                              LPCREATEFILE2_EXTENDED_PARAMETERS ext)
{
    const CreateFile2Fn orig = g_origCreateFile2.load(std::memory_order_acquire);
    const HANDLE h = orig ? orig(fileName, desiredAccess, shareMode, creationDisp, ext) : INVALID_HANDLE_VALUE;
    if (h != INVALID_HANDLE_VALUE && fileName) {
        const DWORD flags = ext ? ext->dwFileFlags : 0u;
        TrackDbHandle(h, fileName, flags);
    }
    return h;
}

BOOL WINAPI HookFlushFileBuffers(HANDLE hFile)
{
    const FlushFileBuffersFn orig = g_origFlushFileBuffers.load(std::memory_order_acquire);
    if (!g_asyncFlush.load(std::memory_order_relaxed) || g_draining.load(std::memory_order_acquire) ||
        g_stop.load(std::memory_order_acquire) || g_activeSlots.load(std::memory_order_relaxed) <= 0 ||
        hFile == INVALID_HANDLE_VALUE || hFile == nullptr) {
        g_flushesPassthrough.fetch_add(1, std::memory_order_relaxed);
        return orig ? orig(hFile) : FALSE;
    }

    // Check whether this handle is a tracked main DB handle BEFORE starting the worker thread
    // so WAL/other flushes never even touch g_workerInitLock.
    bool eligible = false;
    AcquireSRWLockShared(&g_tableLock);
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
        const HandleSlot& s = g_slots[i];
        if (s.inUse && !s.closing && s.origHandle == hFile && s.allowAsyncFlush && s.dupHandle != INVALID_HANDLE_VALUE) {
            eligible = true;
            break;
        }
    }
    ReleaseSRWLockShared(&g_tableLock);

    if (!eligible || !EnsureFlusherStarted()) {
        g_flushesPassthrough.fetch_add(1, std::memory_order_relaxed);
        return orig ? orig(hFile) : FALSE;
    }

    bool deferred = false;
    AcquireSRWLockExclusive(&g_tableLock);
    if (!g_draining.load(std::memory_order_acquire) && !g_stop.load(std::memory_order_acquire)) {
        for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
            HandleSlot& s = g_slots[i];
            if (s.inUse && !s.closing && s.origHandle == hFile && s.allowAsyncFlush && s.dupHandle != INVALID_HANDLE_VALUE) {
                const uint64_t nowMs = GetTickCount64();
                if (s.dirtyGen == s.flushedGen || s.firstDirtyMs == 0) s.firstDirtyMs = nowMs;
                s.lastDirtyMs = nowMs;
                ++s.dirtyGen;
                deferred = true;
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_tableLock);

    if (deferred) {
        WakeConditionVariable(&g_wakeCv);
        g_flushesDeferred.fetch_add(1, std::memory_order_relaxed);
        return TRUE;
    }
    g_flushesPassthrough.fetch_add(1, std::memory_order_relaxed);
    return orig ? orig(hFile) : FALSE;
}

BOOL WINAPI HookDeviceIoControl(HANDLE hDevice, DWORD ioControlCode, LPVOID inBuf, DWORD inBufSize, LPVOID outBuf,
                                DWORD outBufSize, LPDWORD bytesReturned, LPOVERLAPPED overlapped)
{
    if (g_noCompress.load(std::memory_order_relaxed) && ioControlCode == kFsctlSetCompression && inBuf &&
        inBufSize >= sizeof(USHORT) && !overlapped) {
        USHORT fmt = 0;
        memcpy(&fmt, inBuf, sizeof fmt);
        if (fmt != COMPRESSION_FORMAT_NONE && IsTrackedHandleShared(hDevice)) {
            if (bytesReturned) *bytesReturned = 0;
            g_compressSwallowed.fetch_add(1, std::memory_order_relaxed);
            return TRUE;
        }
    }
    const DeviceIoControlFn orig = g_origDeviceIoControl.load(std::memory_order_acquire);
    return orig ? orig(hDevice, ioControlCode, inBuf, inBufSize, outBuf, outBufSize, bytesReturned, overlapped) : FALSE;
}

BOOL WINAPI HookCloseHandle(HANDLE hObj)
{
    const CloseHandleFn origClose = g_origCloseHandle.load(std::memory_order_acquire);
    if (g_activeSlots.load(std::memory_order_relaxed) <= 0 || hObj == INVALID_HANDLE_VALUE || hObj == nullptr) {
        return origClose ? origClose(hObj) : ::CloseHandle(hObj);
    }

    HANDLE dupToClose = INVALID_HANDLE_VALUE;
    bool needSyncFlush = false;
    bool found = false;

    AcquireSRWLockExclusive(&g_tableLock);
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
        HandleSlot& s = g_slots[i];
        if (s.inUse && s.origHandle == hObj) {
            found = true;
            s.closing = true;
            while (s.inFlight) {
                SleepConditionVariableSRW(&g_doneCv, &g_tableLock, INFINITE, 0);
            }
            dupToClose = s.dupHandle;
            needSyncFlush = (s.dirtyGen != s.flushedGen) && (dupToClose != INVALID_HANDLE_VALUE);
            s = {};
            g_activeSlots.fetch_sub(1, std::memory_order_relaxed);
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_tableLock);

    if (found) {
        if (needSyncFlush) {
            if (const FlushFileBuffersFn origFlush = g_origFlushFileBuffers.load(std::memory_order_acquire)) {
                origFlush(dupToClose);
                g_flushesOnClose.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (dupToClose != INVALID_HANDLE_VALUE) CloseDupSafe(dupToClose);
        g_trackedCloses.fetch_add(1, std::memory_order_relaxed);
    }
    return origClose ? origClose(hObj) : ::CloseHandle(hObj);
}

// Patches D3DSCache.dll's IAT in one verified transaction.
// Safe under the Windows loader lock: performs zero heap allocation, zero logging, zero thread creation.
bool PatchD3dSCacheModule(uint8_t* base, bool liveExposed) noexcept
{
    if (!base) return false;
    AcquireSRWLockExclusive(&g_patchLock);
    if (g_hookedBase == base) {
        ReleaseSRWLockExclusive(&g_patchLock);
        return true;
    }

    void** slotCfW = FindAnyImportSlotSeh(base, "CreateFileW");
    void** slotCf2 = FindAnyImportSlotSeh(base, "CreateFile2");
    void** slotFlush = FindAnyImportSlotSeh(base, "FlushFileBuffers");
    void** slotDevIo = FindAnyImportSlotSeh(base, "DeviceIoControl");
    void** slotClose = FindAnyImportSlotSeh(base, "CloseHandle");

    if ((!slotCfW && !slotCf2) || (!slotFlush && !slotDevIo)) {
        ReleaseSRWLockExclusive(&g_patchLock);
        return false;
    }
    // AsyncFlush requires CloseHandle so duplicated handles are always drained & released on close.
    if (!slotClose) slotFlush = nullptr;

    // Read current IAT targets before building transaction.
    void* curCfW = nullptr;
    void* curCf2 = nullptr;
    void* curFlush = nullptr;
    void* curDevIo = nullptr;
    void* curClose = nullptr;
    if ((slotCfW && (!rollback::SafeCopyBytes(&curCfW, slotCfW, sizeof curCfW) || !curCfW)) ||
        (slotCf2 && (!rollback::SafeCopyBytes(&curCf2, slotCf2, sizeof curCf2) || !curCf2)) ||
        (slotFlush && (!rollback::SafeCopyBytes(&curFlush, slotFlush, sizeof curFlush) || !curFlush)) ||
        (slotDevIo && (!rollback::SafeCopyBytes(&curDevIo, slotDevIo, sizeof curDevIo) || !curDevIo)) ||
        (slotClose && (!rollback::SafeCopyBytes(&curClose, slotClose, sizeof curClose) || !curClose))) {
        ReleaseSRWLockExclusive(&g_patchLock);
        return false;
    }

    const CreateFileWFn prevCfW = g_origCreateFileW.load(std::memory_order_relaxed);
    const CreateFile2Fn prevCf2 = g_origCreateFile2.load(std::memory_order_relaxed);
    const FlushFileBuffersFn prevFlush = g_origFlushFileBuffers.load(std::memory_order_relaxed);
    const DeviceIoControlFn prevDevIo = g_origDeviceIoControl.load(std::memory_order_relaxed);
    const CloseHandleFn prevClose = g_origCloseHandle.load(std::memory_order_relaxed);

    // Publish originals BEFORE any IAT write so hooks can never observe a null original pointer.
    if (slotCfW && curCfW != reinterpret_cast<void*>(&HookCreateFileW))
        g_origCreateFileW.store(reinterpret_cast<CreateFileWFn>(curCfW), std::memory_order_release);
    if (slotCf2 && curCf2 != reinterpret_cast<void*>(&HookCreateFile2))
        g_origCreateFile2.store(reinterpret_cast<CreateFile2Fn>(curCf2), std::memory_order_release);
    if (slotFlush && curFlush != reinterpret_cast<void*>(&HookFlushFileBuffers))
        g_origFlushFileBuffers.store(reinterpret_cast<FlushFileBuffersFn>(curFlush), std::memory_order_release);
    if (slotDevIo && curDevIo != reinterpret_cast<void*>(&HookDeviceIoControl))
        g_origDeviceIoControl.store(reinterpret_cast<DeviceIoControlFn>(curDevIo), std::memory_order_release);
    if (slotClose && curClose != reinterpret_cast<void*>(&HookCloseHandle))
        g_origCloseHandle.store(reinterpret_cast<CloseHandleFn>(curClose), std::memory_order_release);

    rollback::PatchSite sites[5];
    size_t nSites = 0;
    uint32_t mask = 0;
    if (slotCfW) {
        sites[nSites++] = rollback::PatchSite::MakePointer(slotCfW, reinterpret_cast<void*>(&HookCreateFileW));
        mask |= 1u << 0;
    }
    if (slotCf2) {
        sites[nSites++] = rollback::PatchSite::MakePointer(slotCf2, reinterpret_cast<void*>(&HookCreateFile2));
        mask |= 1u << 1;
    }
    if (slotFlush) {
        sites[nSites++] = rollback::PatchSite::MakePointer(slotFlush, reinterpret_cast<void*>(&HookFlushFileBuffers));
        mask |= 1u << 2;
    }
    if (slotDevIo) {
        sites[nSites++] = rollback::PatchSite::MakePointer(slotDevIo, reinterpret_cast<void*>(&HookDeviceIoControl));
        mask |= 1u << 3;
    }
    if (slotClose) {
        sites[nSites++] = rollback::PatchSite::MakePointer(slotClose, reinterpret_cast<void*>(&HookCloseHandle));
        mask |= 1u << 4;
    }

    const rollback::RollbackOutcome ro =
        rollback::ApplyPatchTransaction(std::span<const rollback::PatchSite>(sites, nSites), nullptr, {}, liveExposed, "scache");
    if (!ro.applied) {
        if (ro.canClearOriginals && !g_everPatched.load(std::memory_order_relaxed)) {
            g_origCreateFileW.store(prevCfW, std::memory_order_release);
            g_origCreateFile2.store(prevCf2, std::memory_order_release);
            g_origFlushFileBuffers.store(prevFlush, std::memory_order_release);
            g_origDeviceIoControl.store(prevDevIo, std::memory_order_release);
            g_origCloseHandle.store(prevClose, std::memory_order_release);
        }
        ReleaseSRWLockExclusive(&g_patchLock);
        return false;
    }

    g_hookedBase = base;
    g_patchedSlotsMask.store(mask, std::memory_order_release);
    g_everPatched.store(true, std::memory_order_release);
    g_patchedNow.store(true, std::memory_order_release);
    g_patchLogPending.store(true, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_patchLock);
    return true;
}

VOID CALLBACK OnLdrDllNotification(ULONG reason, const OpfLdrDllNotificationData* data, PVOID)
{
    if (!data) return;
    if (reason == kLdrDllLoaded) {
        if (IsD3dSCacheBaseName(data->Loaded.BaseDllName) && data->Loaded.DllBase) {
            // Loader lock held; D3DSCache.dll's DllMain has not run yet -> not live-exposed.
            PatchD3dSCacheModule(static_cast<uint8_t*>(data->Loaded.DllBase), false);
        }
    } else if (reason == kLdrDllUnloaded) {
        if (IsD3dSCacheBaseName(data->Unloaded.BaseDllName) && data->Unloaded.DllBase) {
            AcquireSRWLockExclusive(&g_patchLock);
            if (g_hookedBase == static_cast<uint8_t*>(data->Unloaded.DllBase)) {
                g_hookedBase = nullptr;
                g_patchedNow.store(false, std::memory_order_release);
            }
            ReleaseSRWLockExclusive(&g_patchLock);
        }
    }
}

bool HasPendingWorkLocked() noexcept
{
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
        const HandleSlot& s = g_slots[i];
        if (!s.inUse) continue;
        if (s.inFlight || (s.dirtyGen != s.flushedGen && s.dupHandle != INVALID_HANDLE_VALUE)) return true;
    }
    return false;
}

}  // namespace

bool InstallD3dShaderCacheFast(bool noCompress, bool asyncFlush)
{
    g_noCompress.store(noCompress, std::memory_order_relaxed);
    g_asyncFlush.store(asyncFlush, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire)) return true;
    if (!noCompress && !asyncFlush) return false;
    if (!PinSelfForCacheHooks()) {
        Log("[scache] D3dShaderCacheFast not installed: failed to pin module");
        return false;
    }

    bool registered = false;
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        const auto regFn =
            reinterpret_cast<LdrRegisterDllNotificationFn>(GetProcAddress(ntdll, "LdrRegisterDllNotification"));
        if (regFn) {
            void* cookie = nullptr;
            if (regFn(0, &OnLdrDllNotification, nullptr, &cookie) == 0 && cookie) {
                g_ldrCookie = cookie;
                registered = true;
            }
        }
    }

    bool patchedNow = false;
    if (HMODULE sc = GetModuleHandleW(L"D3DSCache.dll")) {
        patchedNow = PatchD3dSCacheModule(reinterpret_cast<uint8_t*>(sc), CurrentLoadStage() == LoadStage::Late);
    }

    if (!registered && !patchedNow) {
        Log("[scache] D3dShaderCacheFast not installed: LdrRegisterDllNotification unavailable and D3DSCache.dll not loaded");
        return false;
    }

    g_installed.store(true, std::memory_order_release);
    if (patchedNow) {
        g_patchLogPending.store(false, std::memory_order_relaxed);
        Log("[scache] D3dShaderCacheFast installed on loaded D3DSCache.dll (slots=0x%X, NoCompress=%d, AsyncFlush=%d)",
            g_patchedSlotsMask.load(std::memory_order_relaxed), noCompress ? 1 : 0, asyncFlush ? 1 : 0);
    } else {
        Log("[scache] D3dShaderCacheFast armed via LdrRegisterDllNotification (waiting for D3DSCache.dll; NoCompress=%d, AsyncFlush=%d)",
            noCompress ? 1 : 0, asyncFlush ? 1 : 0);
    }
    return true;
}

void SetD3dShaderCacheFast(bool noCompress, bool asyncFlush)
{
    const bool prevNc = g_noCompress.exchange(noCompress, std::memory_order_relaxed);
    const bool prevAf = g_asyncFlush.exchange(asyncFlush, std::memory_order_relaxed);
    if (g_installed.load(std::memory_order_acquire) && (prevNc != noCompress || prevAf != asyncFlush)) {
        Log("[scache] live config: D3dShaderCacheNoCompress=%d, D3dShaderCacheAsyncFlush=%d",
            noCompress ? 1 : 0, asyncFlush ? 1 : 0);
    }
}

void D3dShaderCacheFastTick()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    if (g_patchLogPending.exchange(false, std::memory_order_acq_rel)) {
        Log("[scache] patched D3DSCache.dll IAT on load (slots=0x%X, NoCompress=%d, AsyncFlush=%d)",
            g_patchedSlotsMask.load(std::memory_order_relaxed), g_noCompress.load(std::memory_order_relaxed) ? 1 : 0,
            g_asyncFlush.load(std::memory_order_relaxed) ? 1 : 0);
    }
    if (g_compressedOpens.load(std::memory_order_relaxed) > 0 && !g_compressedLogged.exchange(true, std::memory_order_relaxed)) {
        Log("[scache] NTFS-compressed .dxcache detected: deferring FlushFileBuffers to loading screens, close, and exit "
            "so LZNT1 flush never locks active play");
    }
    // Whenever the game enters a loading screen, wake OPF-SCacheFlush so any deferred compressed DB flushes run now.
    if (g_workerReady.load(std::memory_order_acquire) && EffectiveLoadingState() == 1) {
        WakeConditionVariable(&g_wakeCv);
    }
}

void LogD3dShaderCacheFastStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    const uint64_t opens = g_trackedOpens.load(std::memory_order_relaxed);
    const uint64_t closes = g_trackedCloses.load(std::memory_order_relaxed);
    const uint64_t comp = g_compressSwallowed.load(std::memory_order_relaxed);
    const uint64_t def = g_flushesDeferred.load(std::memory_order_relaxed);
    const uint64_t pass = g_flushesPassthrough.load(std::memory_order_relaxed);
    const uint64_t done = g_flushesCompleted.load(std::memory_order_relaxed);
    const uint64_t onClose = g_flushesOnClose.load(std::memory_order_relaxed);
    const uint64_t totUs = g_flushTotalUs.load(std::memory_order_relaxed);
    const uint64_t maxUs = g_flushMaxUs.load(std::memory_order_relaxed);
    const uint64_t full = g_tableFull.load(std::memory_order_relaxed);
    const uint64_t dupFail = g_dupFailed.load(std::memory_order_relaxed);
    if (!opens && !comp && !def) return;
    Log("[scache] opens=%llu closes=%llu active=%d compressSwallowed=%llu deferred=%llu completed=%llu onClose=%llu "
        "passthrough=%llu bgFlushMs=%.1f maxBgMs=%.1f (tableFull=%llu dupFail=%llu)",
        static_cast<unsigned long long>(opens), static_cast<unsigned long long>(closes),
        g_activeSlots.load(std::memory_order_relaxed), static_cast<unsigned long long>(comp),
        static_cast<unsigned long long>(def), static_cast<unsigned long long>(done),
        static_cast<unsigned long long>(onClose), static_cast<unsigned long long>(pass),
        totUs / 1000.0, maxUs / 1000.0, static_cast<unsigned long long>(full),
        static_cast<unsigned long long>(dupFail));
}

void FlushD3dShaderCacheBeforeExit(uint32_t timeoutMs)
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    g_draining.store(true, std::memory_order_release);
    if (!g_workerReady.load(std::memory_order_acquire)) return;

    const uint64_t deadline = GetTickCount64() + timeoutMs;
    AcquireSRWLockExclusive(&g_tableLock);
    WakeAllConditionVariable(&g_wakeCv);
    while (HasPendingWorkLocked()) {
        const uint64_t now = GetTickCount64();
        if (now >= deadline) break;
        const DWORD waitMs = static_cast<DWORD>(deadline - now);
        SleepConditionVariableSRW(&g_doneCv, &g_tableLock, waitMs == 0 ? 1 : waitMs, 0);
    }
    ReleaseSRWLockExclusive(&g_tableLock);
}

void ShutdownD3dShaderCacheFast(bool otherThreadsEnded)
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    g_draining.store(true, std::memory_order_release);
    g_stop.store(true, std::memory_order_release);
    if (otherThreadsEnded) {
        // ExitProcess already terminated worker threads; do not acquire locks or wait.
        return;
    }

    if (g_ldrCookie) {
        if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
            if (const auto unreg = reinterpret_cast<LdrUnregisterDllNotificationFn>(
                    GetProcAddress(ntdll, "LdrUnregisterDllNotification"))) {
                unreg(g_ldrCookie);
            }
        }
        g_ldrCookie = nullptr;
    }

    WakeAllConditionVariable(&g_wakeCv);
    HANDLE w = nullptr;
    AcquireSRWLockExclusive(&g_workerInitLock);
    w = g_worker;
    g_worker = nullptr;
    g_workerReady.store(false, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_workerInitLock);

    if (w) {
        WaitForSingleObject(w, 2000);
        ::CloseHandle(w);
    }

    HANDLE dupsToClose[kMaxTrackedHandles];
    size_t nDups = 0;
    AcquireSRWLockExclusive(&g_tableLock);
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) {
        if (g_slots[i].inUse) {
            if (g_slots[i].dupHandle != INVALID_HANDLE_VALUE) dupsToClose[nDups++] = g_slots[i].dupHandle;
            g_slots[i] = {};
        }
    }
    g_activeSlots.store(0, std::memory_order_relaxed);
    ReleaseSRWLockExclusive(&g_tableLock);
    for (size_t i = 0; i < nDups; ++i) CloseDupSafe(dupsToClose[i]);
    g_installed.store(false, std::memory_order_release);
}

// ---- Self-test helpers ----
bool D3dShaderCacheTestIsDbPath(const wchar_t* path) { return IsShaderCacheDbPath(path); }

bool D3dShaderCacheTestScanPe(uint8_t* modBase, uint32_t* outSlotMask)
{
    if (!modBase) return false;
    uint32_t mask = 0;
    if (FindAnyImportSlotSeh(modBase, "CreateFileW")) mask |= 1u << 0;
    if (FindAnyImportSlotSeh(modBase, "CreateFile2")) mask |= 1u << 1;
    if (FindAnyImportSlotSeh(modBase, "FlushFileBuffers")) mask |= 1u << 2;
    if (FindAnyImportSlotSeh(modBase, "DeviceIoControl")) mask |= 1u << 3;
    if (FindAnyImportSlotSeh(modBase, "CloseHandle")) mask |= 1u << 4;
    if (outSlotMask) *outSlotMask = mask;
    return ((mask & 3u) != 0) && ((mask & (1u << 2)) != 0) && ((mask & (1u << 3)) != 0) && ((mask & (1u << 4)) != 0);
}

void D3dShaderCacheTestReset(void* origCreateW, void* origCreate2, void* origFlush, void* origDevIo, void* origClose,
                             void* dupOverride, DWORD debounceMs, DWORD maxAgeMs)
{
    // Stop any running test worker cleanly before resetting globals.
    g_draining.store(true, std::memory_order_release);
    g_stop.store(true, std::memory_order_release);
    WakeAllConditionVariable(&g_wakeCv);
    HANDLE w = nullptr;
    AcquireSRWLockExclusive(&g_workerInitLock);
    w = g_worker;
    g_worker = nullptr;
    g_workerReady.store(false, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_workerInitLock);
    if (w) {
        WaitForSingleObject(w, 5000);
        ::CloseHandle(w);
    }

    AcquireSRWLockExclusive(&g_tableLock);
    for (size_t i = 0; i < kMaxTrackedHandles; ++i) g_slots[i] = {};
    g_activeSlots.store(0, std::memory_order_relaxed);
    ReleaseSRWLockExclusive(&g_tableLock);

    g_stop.store(false, std::memory_order_release);
    g_draining.store(false, std::memory_order_release);
    g_installed.store(origFlush != nullptr || origDevIo != nullptr, std::memory_order_release);
    g_noCompress.store(true, std::memory_order_relaxed);
    g_asyncFlush.store(true, std::memory_order_relaxed);
    g_debounceMs.store(debounceMs, std::memory_order_relaxed);
    g_maxAgeMs.store(maxAgeMs, std::memory_order_relaxed);

    g_origCreateFileW.store(reinterpret_cast<CreateFileWFn>(origCreateW), std::memory_order_release);
    g_origCreateFile2.store(reinterpret_cast<CreateFile2Fn>(origCreate2), std::memory_order_release);
    g_origFlushFileBuffers.store(reinterpret_cast<FlushFileBuffersFn>(origFlush), std::memory_order_release);
    g_origDeviceIoControl.store(reinterpret_cast<DeviceIoControlFn>(origDevIo), std::memory_order_release);
    g_origCloseHandle.store(reinterpret_cast<CloseHandleFn>(origClose), std::memory_order_release);
    g_dupFn.store(reinterpret_cast<DupHandleFn>(dupOverride), std::memory_order_release);
    g_attrFn.store(nullptr, std::memory_order_release);
    g_loadingOverride.store(-2, std::memory_order_release);
    g_compressedLogged.store(false, std::memory_order_relaxed);
    g_compressedOpens.store(0, std::memory_order_relaxed);

    g_trackedOpens.store(0, std::memory_order_relaxed);
    g_trackedCloses.store(0, std::memory_order_relaxed);
    g_compressSwallowed.store(0, std::memory_order_relaxed);
    g_flushesDeferred.store(0, std::memory_order_relaxed);
    g_flushesPassthrough.store(0, std::memory_order_relaxed);
    g_flushesCompleted.store(0, std::memory_order_relaxed);
    g_flushesOnClose.store(0, std::memory_order_relaxed);
    g_flushTotalUs.store(0, std::memory_order_relaxed);
    g_flushMaxUs.store(0, std::memory_order_relaxed);
    g_tableFull.store(0, std::memory_order_relaxed);
    g_dupFailed.store(0, std::memory_order_relaxed);
}

HANDLE D3dShaderCacheTestCreateFileW(LPCWSTR path, DWORD access, DWORD share, DWORD disp, DWORD flags)
{
    return HookCreateFileW(path, access, share, nullptr, disp, flags, nullptr);
}

HANDLE D3dShaderCacheTestCreateFile2(LPCWSTR path, DWORD access, DWORD share, DWORD disp, DWORD flags)
{
    CREATEFILE2_EXTENDED_PARAMETERS ext{};
    ext.dwSize = sizeof ext;
    ext.dwFileFlags = flags;
    return HookCreateFile2(path, access, share, disp, &ext);
}

BOOL D3dShaderCacheTestFlush(HANDLE h) { return HookFlushFileBuffers(h); }

BOOL D3dShaderCacheTestDeviceIoControl(HANDLE h, DWORD code, LPVOID inBuf, DWORD inSz, LPDWORD bytesRet, LPOVERLAPPED ov)
{
    return HookDeviceIoControl(h, code, inBuf, inSz, nullptr, 0, bytesRet, ov);
}

BOOL D3dShaderCacheTestClose(HANDLE h) { return HookCloseHandle(h); }

void D3dShaderCacheTestSetCompressedAndLoading(DWORD (*attrFn)(HANDLE), int loadingOverride)
{
    g_attrFn.store(attrFn, std::memory_order_release);
    g_loadingOverride.store(loadingOverride, std::memory_order_release);
    if (loadingOverride == 1) WakeConditionVariable(&g_wakeCv);
}

void D3dShaderCacheTestGetStats(D3dShaderCacheStats* out)
{
    if (!out) return;
    out->trackedOpens = g_trackedOpens.load(std::memory_order_relaxed);
    out->trackedCloses = g_trackedCloses.load(std::memory_order_relaxed);
    out->activeSlots = g_activeSlots.load(std::memory_order_relaxed);
    out->compressSwallowed = g_compressSwallowed.load(std::memory_order_relaxed);
    out->flushesDeferred = g_flushesDeferred.load(std::memory_order_relaxed);
    out->flushesCompleted = g_flushesCompleted.load(std::memory_order_relaxed);
    out->flushesOnClose = g_flushesOnClose.load(std::memory_order_relaxed);
    out->flushesPassthrough = g_flushesPassthrough.load(std::memory_order_relaxed);
    out->tableFull = g_tableFull.load(std::memory_order_relaxed);
    out->dupFailed = g_dupFailed.load(std::memory_order_relaxed);
}

}  // namespace opf
