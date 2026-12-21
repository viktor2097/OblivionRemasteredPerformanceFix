// Self-tests for D3dShaderCacheFast (D3dShaderCacheNoCompress + D3dShaderCacheAsyncFlush).
#pragma once

#include "common.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace d3d_scache_fast {

namespace {

constexpr DWORD kTestFsctlSetCompression = 0x0009C040u;

std::atomic<uintptr_t> g_nextHandle{0x1000};
std::atomic<int> g_flushCalls{0};
std::atomic<int> g_devIoCalls{0};
std::atomic<int> g_closeCalls{0};
std::atomic<DWORD> g_lastFlushTid{0};
std::atomic<uintptr_t> g_lastFlushedHandle{0};
std::atomic<bool> g_failDup{false};
std::atomic<int> g_closeOrderStep{0};
std::atomic<int> g_dupCloseStep{0};
std::atomic<int> g_origCloseStep{0};
std::atomic<uintptr_t> g_trackedOrig{0};
std::atomic<uintptr_t> g_trackedDup{0};
HANDLE g_flushGateEnter = nullptr;
HANDLE g_flushGateRelease = nullptr;

HANDLE WINAPI FakeCreateFileW(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE)
{
    return reinterpret_cast<HANDLE>(g_nextHandle.fetch_add(4));
}

HANDLE WINAPI FakeCreateFile2(LPCWSTR, DWORD, DWORD, DWORD, LPCREATEFILE2_EXTENDED_PARAMETERS)
{
    return reinterpret_cast<HANDLE>(g_nextHandle.fetch_add(4));
}

BOOL WINAPI FakeDupHandle(HANDLE, HANDLE src, HANDLE, LPHANDLE dst, DWORD, BOOL, DWORD)
{
    if (g_failDup.load(std::memory_order_relaxed)) {
        *dst = INVALID_HANDLE_VALUE;
        return FALSE;
    }
    *dst = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(src) | 0x80000000ull);
    return TRUE;
}

BOOL WINAPI FakeFlushFileBuffers(HANDLE h)
{
    g_lastFlushTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    g_lastFlushedHandle.store(reinterpret_cast<uintptr_t>(h), std::memory_order_relaxed);
    if (g_flushGateEnter) SetEvent(g_flushGateEnter);
    if (g_flushGateRelease) WaitForSingleObject(g_flushGateRelease, 5000);
    g_flushCalls.fetch_add(1, std::memory_order_relaxed);
    return TRUE;
}

BOOL WINAPI FakeDeviceIoControl(HANDLE, DWORD, LPVOID, DWORD, LPVOID, DWORD, LPDWORD bytesRet, LPOVERLAPPED)
{
    g_devIoCalls.fetch_add(1, std::memory_order_relaxed);
    if (bytesRet) *bytesRet = 123;
    return TRUE;
}

BOOL WINAPI FakeCloseHandle(HANDLE h)
{
    const uintptr_t hv = reinterpret_cast<uintptr_t>(h);
    const int step = g_closeOrderStep.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (hv == g_trackedDup.load(std::memory_order_relaxed)) g_dupCloseStep.store(step, std::memory_order_relaxed);
    if (hv == g_trackedOrig.load(std::memory_order_relaxed)) g_origCloseStep.store(step, std::memory_order_relaxed);
    g_closeCalls.fetch_add(1, std::memory_order_relaxed);
    return TRUE;
}

DWORD FakeCompressedAttrs(HANDLE) { return FILE_ATTRIBUTE_ARCHIVE | FILE_ATTRIBUTE_COMPRESSED; }

void ResetFakes(DWORD debounceMs = 25, DWORD maxAgeMs = 120)
{
    g_flushGateEnter = nullptr;
    g_flushGateRelease = nullptr;
    g_flushCalls.store(0);
    g_devIoCalls.store(0);
    g_closeCalls.store(0);
    g_lastFlushTid.store(0);
    g_lastFlushedHandle.store(0);
    g_failDup.store(false);
    g_closeOrderStep.store(0);
    g_dupCloseStep.store(0);
    g_origCloseStep.store(0);
    g_trackedOrig.store(0);
    g_trackedDup.store(0);
    opf::D3dShaderCacheTestReset(reinterpret_cast<void*>(&FakeCreateFileW), reinterpret_cast<void*>(&FakeCreateFile2),
                                 reinterpret_cast<void*>(&FakeFlushFileBuffers), reinterpret_cast<void*>(&FakeDeviceIoControl),
                                 reinterpret_cast<void*>(&FakeCloseHandle), reinterpret_cast<void*>(&FakeDupHandle),
                                 debounceMs, maxAgeMs);
}

}  // namespace

static void Run()
{
    printf("== D3dShaderCacheFast ==\n");

    // 1. Path filter: exact .dxcache and .val only; never -wal, -shm, -journal, .idx
    Check(opf::D3dShaderCacheTestIsDbPath(L"C:\\Users\\x\\AppData\\Local\\D3DSCache\\abc\\foo.dxcache"),
          "scache: matches .dxcache");
    Check(opf::D3dShaderCacheTestIsDbPath(L"\\\\?\\C:\\cache\\FOO.DXCACHE"),
          "scache: matches uppercase .DXCACHE with \\\\?\\ prefix");
    Check(opf::D3dShaderCacheTestIsDbPath(L"C:\\cache\\legacy.val"),
          "scache: matches .val");
    Check(!opf::D3dShaderCacheTestIsDbPath(L"C:\\cache\\foo.dxcache-wal"),
          "scache: rejects .dxcache-wal");
    Check(!opf::D3dShaderCacheTestIsDbPath(L"C:\\cache\\foo.dxcache-shm"),
          "scache: rejects .dxcache-shm");
    Check(!opf::D3dShaderCacheTestIsDbPath(L"C:\\cache\\foo.dxcache-journal"),
          "scache: rejects .dxcache-journal");
    Check(!opf::D3dShaderCacheTestIsDbPath(L"C:\\cache\\legacy.idx"),
          "scache: rejects .idx");
    Check(!opf::D3dShaderCacheTestIsDbPath(nullptr) && !opf::D3dShaderCacheTestIsDbPath(L"") &&
              !opf::D3dShaderCacheTestIsDbPath(L".dxcache"),
          "scache: rejects null/empty/bare extension");

    // 2. Real System32\D3DSCache.dll PE import scan (if present on this Windows build)
    if (HMODULE sc = LoadLibraryExW(L"D3DSCache.dll", nullptr, DONT_RESOLVE_DLL_REFERENCES)) {
        uint32_t mask = 0;
        const bool ok = opf::D3dShaderCacheTestScanPe(reinterpret_cast<uint8_t*>(sc), &mask);
        FreeLibrary(sc);
        Check(ok && (mask & 0x1Cu) == 0x1Cu && (mask & 0x03u) != 0,
              "scache: PE import scanner finds CreateFile*/FlushFileBuffers/DeviceIoControl/CloseHandle on System32\\D3DSCache.dll");
    }

    // 3. NoCompress: swallows non-zero FSCTL_SET_COMPRESSION on tracked .dxcache (CreateFileW & CreateFile2),
    //    passes through COMPRESSION_FORMAT_NONE, other ioctls, overlapped, and untracked (.dxcache-wal).
    ResetFakes();
    {
        HANDLE hDb1 = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\a.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        HANDLE hDb2 = opf::D3dShaderCacheTestCreateFile2(L"C:\\cache\\b.val", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        HANDLE hWal = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\a.dxcache-wal", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);

        USHORT fmtDef = COMPRESSION_FORMAT_DEFAULT;
        USHORT fmtNone = COMPRESSION_FORMAT_NONE;
        DWORD br = 999;
        Check(opf::D3dShaderCacheTestDeviceIoControl(hDb1, kTestFsctlSetCompression, &fmtDef, sizeof fmtDef, &br, nullptr) &&
                  br == 0 && g_devIoCalls.load() == 0,
              "scache: swallows FSCTL_SET_COMPRESSION(DEFAULT) on CreateFileW .dxcache");

        br = 999;
        Check(opf::D3dShaderCacheTestDeviceIoControl(hDb2, kTestFsctlSetCompression, &fmtDef, sizeof fmtDef, &br, nullptr) &&
                  br == 0 && g_devIoCalls.load() == 0,
              "scache: swallows FSCTL_SET_COMPRESSION(DEFAULT) on CreateFile2 .val");

        Check(opf::D3dShaderCacheTestDeviceIoControl(hDb1, kTestFsctlSetCompression, &fmtNone, sizeof fmtNone, &br, nullptr) &&
                  g_devIoCalls.load() == 1,
              "scache: passes through explicit COMPRESSION_FORMAT_NONE");

        Check(opf::D3dShaderCacheTestDeviceIoControl(hDb1, 0x12345u, &fmtDef, sizeof fmtDef, &br, nullptr) &&
                  g_devIoCalls.load() == 2,
              "scache: passes through non-compression IOCTL");

        OVERLAPPED ov{};
        Check(opf::D3dShaderCacheTestDeviceIoControl(hDb1, kTestFsctlSetCompression, &fmtDef, sizeof fmtDef, &br, &ov) &&
                  g_devIoCalls.load() == 3,
              "scache: passes through overlapped IOCTL");

        Check(opf::D3dShaderCacheTestDeviceIoControl(hWal, kTestFsctlSetCompression, &fmtDef, sizeof fmtDef, &br, nullptr) &&
                  g_devIoCalls.load() == 4,
              "scache: passes through untracked .dxcache-wal handle");

        opf::D3dShaderCacheTestClose(hDb1);
        opf::D3dShaderCacheTestClose(hDb2);
        opf::D3dShaderCacheTestClose(hWal);
    }

    // 4. AsyncFlush: WAL flushes synchronously; DB flushes return immediately off-thread and coalesce.
    ResetFakes(30, 150);
    {
        HANDLE hDb = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\main.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        HANDLE hWal = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\main.dxcache-wal", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        const DWORD callerTid = GetCurrentThreadId();

        Check(opf::D3dShaderCacheTestFlush(hWal) && g_flushCalls.load() == 1 && g_lastFlushTid.load() == callerTid,
              "scache: .dxcache-wal FlushFileBuffers passes through synchronously on caller thread");

        // Rapid burst of 3 DB flushes -> all return immediately, coalesced into 1 background flush on dup handle.
        Check(opf::D3dShaderCacheTestFlush(hDb) && opf::D3dShaderCacheTestFlush(hDb) && opf::D3dShaderCacheTestFlush(hDb),
              "scache: 3 rapid .dxcache flushes succeed immediately");
        Check(g_flushCalls.load() == 1, "scache: deferred flushes did not run synchronously on caller");

        for (int i = 0; i < 60 && g_flushCalls.load() < 2; ++i) Sleep(10);
        Check(g_flushCalls.load() == 2, "scache: 3 rapid flushes coalesced into 1 background flush");
        Check(g_lastFlushTid.load() != callerTid, "scache: background flush ran on worker thread");
        Check(g_lastFlushedHandle.load() == (reinterpret_cast<uintptr_t>(hDb) | 0x80000000ull),
              "scache: background flush used duplicated handle");

        opf::D3dShaderCacheStats st{};
        opf::D3dShaderCacheTestGetStats(&st);
        Check(st.flushesDeferred == 3 && st.flushesCompleted == 1 && st.flushesPassthrough == 1,
              "scache: deferred/completed/passthrough stats accurate");

        opf::D3dShaderCacheTestClose(hDb);
        opf::D3dShaderCacheTestClose(hWal);
    }

    // 5. CloseHandle synchronization under an active in-flight background flush + second mid-flight dirty write:
    //    CloseHandle must wait for in-flight flush, flush remaining dirty gen, close dup BEFORE closing orig!
    ResetFakes(10, 80);
    {
        HANDLE evEnter = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        HANDLE evRelease = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        g_flushGateEnter = evEnter;
        g_flushGateRelease = evRelease;

        HANDLE hDb = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\race.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        g_trackedOrig.store(reinterpret_cast<uintptr_t>(hDb));
        g_trackedDup.store(reinterpret_cast<uintptr_t>(hDb) | 0x80000000ull);

        opf::D3dShaderCacheTestFlush(hDb);
        Check(WaitForSingleObject(evEnter, 2000) == WAIT_OBJECT_0,
              "scache: background worker entered in-flight FlushFileBuffers");

        // Mark dirty AGAIN while worker is blocked in-flight!
        opf::D3dShaderCacheTestFlush(hDb);

        std::atomic<bool> closeDone{false};
        std::thread closer([&] {
            opf::D3dShaderCacheTestClose(hDb);
            closeDone.store(true, std::memory_order_release);
        });

        Sleep(25);
        Check(!closeDone.load(std::memory_order_acquire),
              "scache: CloseHandle waits while background flush is in-flight");

        // Release in-flight flush -> CloseHandle must flush the 2nd dirty gen, close dup, THEN close orig.
        SetEvent(evRelease);
        closer.join();
        CloseHandle(evEnter);
        CloseHandle(evRelease);

        opf::D3dShaderCacheStats st{};
        opf::D3dShaderCacheTestGetStats(&st);
        Check(g_flushCalls.load() == 2 && st.flushesOnClose == 1 && st.activeSlots == 0,
              "scache: CloseHandle flushed remaining dirty gen and released slot");
        Check(g_dupCloseStep.load() > 0 && g_origCloseStep.load() > g_dupCloseStep.load(),
              "scache: duplicated handle closed strictly before original handle");
    }

    // 6. FlushD3dShaderCacheBeforeExit drains pending flush immediately despite long debounce.
    ResetFakes(5000, 10000);
    {
        HANDLE hDb = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\exit.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        opf::D3dShaderCacheTestFlush(hDb);
        Check(g_flushCalls.load() == 0, "scache: long debounce holds flush before exit drain");
        opf::FlushD3dShaderCacheBeforeExit(2000);
        Check(g_flushCalls.load() == 1, "scache: FlushD3dShaderCacheBeforeExit drained pending flush immediately");
        opf::D3dShaderCacheTestClose(hDb);
    }

    // 7. DuplicateHandle failure & FILE_FLAG_OVERLAPPED fail closed for AsyncFlush while keeping NoCompress.
    ResetFakes();
    {
        g_failDup.store(true);
        HANDLE hFailDup = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\nodup.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        g_failDup.store(false);
        HANDLE hOvl = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\ovl.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS,
                                                         FILE_FLAG_OVERLAPPED);

        USHORT fmtDef = COMPRESSION_FORMAT_DEFAULT;
        DWORD br = 999;
        Check(opf::D3dShaderCacheTestDeviceIoControl(hFailDup, kTestFsctlSetCompression, &fmtDef, sizeof fmtDef, &br, nullptr) &&
                  g_devIoCalls.load() == 0,
              "scache: dup-failed handle still blocks compression");
        Check(opf::D3dShaderCacheTestFlush(hFailDup) && g_flushCalls.load() == 1 &&
                  g_lastFlushTid.load() == GetCurrentThreadId(),
              "scache: dup-failed handle fails closed to synchronous flush");
        Check(opf::D3dShaderCacheTestFlush(hOvl) && g_flushCalls.load() == 2 &&
                  g_lastFlushTid.load() == GetCurrentThreadId(),
              "scache: FILE_FLAG_OVERLAPPED handle fails closed to synchronous flush");
        opf::D3dShaderCacheTestClose(hFailDup);
        opf::D3dShaderCacheTestClose(hOvl);
    }

    // 8. Live toggle off reverts both NoCompress and AsyncFlush to pass-through immediately.
    ResetFakes();
    {
        HANDLE hDb = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\live.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        opf::SetD3dShaderCacheFast(false, false);
        USHORT fmtDef = COMPRESSION_FORMAT_DEFAULT;
        DWORD br = 0;
        Check(opf::D3dShaderCacheTestDeviceIoControl(hDb, kTestFsctlSetCompression, &fmtDef, sizeof fmtDef, &br, nullptr) &&
                  g_devIoCalls.load() == 1,
              "scache: live NoCompress=0 passes FSCTL_SET_COMPRESSION through");
        Check(opf::D3dShaderCacheTestFlush(hDb) && g_flushCalls.load() == 1 &&
                  g_lastFlushTid.load() == GetCurrentThreadId(),
              "scache: live AsyncFlush=0 passes FlushFileBuffers through synchronously");
        opf::D3dShaderCacheTestClose(hDb);
    }

    // 9. NTFS-compressed .dxcache defers FlushFileBuffers during active play (loading == 0) so Ntfs's
    //    Fcb->Resource LZNT1 flush never locks gameplay ReadFile, then flushes immediately on loading screen (loading == 1).
    ResetFakes(10, 40);
    {
        opf::D3dShaderCacheTestSetCompressedAndLoading(&FakeCompressedAttrs, 0);  // compressed + active play
        HANDLE hDb = opf::D3dShaderCacheTestCreateFileW(L"C:\\cache\\comp.dxcache", GENERIC_READ | GENERIC_WRITE, 0, OPEN_ALWAYS, 0);
        Check(opf::D3dShaderCacheTestFlush(hDb), "scache: compressed .dxcache flush deferred during play");
        Sleep(80);  // Well past maxAgeMs=40: must still NOT run FlushFileBuffers during active play!
        Check(g_flushCalls.load() == 0, "scache: compressed .dxcache does NOT call FlushFileBuffers during active play");

        // Transition into loading screen -> must flush immediately!
        opf::D3dShaderCacheTestSetCompressedAndLoading(&FakeCompressedAttrs, 1);
        opf::D3dShaderCacheFastTick();
        for (int i = 0; i < 60 && g_flushCalls.load() < 1; ++i) Sleep(10);
        Check(g_flushCalls.load() == 1, "scache: compressed .dxcache flushes immediately on loading screen");
        opf::D3dShaderCacheTestClose(hDb);
    }

    // Cleanly stop worker after tests.
    opf::D3dShaderCacheTestReset(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

}  // namespace d3d_scache_fast
