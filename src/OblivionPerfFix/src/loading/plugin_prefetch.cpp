// PluginPrefetch (S-058): low-priority startup thread sequentially reads active plugins in Data\Plugins.txt into OS cache.
#include "common.h"
#include "util.h"

#include <algorithm>
#include <string>
#include <vector>

namespace opf {
namespace {

constexpr wchar_t kListLiteral[] = L"Dev/ObvData/Data/Plugins.txt";
constexpr size_t kMaxNames = 512, kBuffer = 1 << 20;
constexpr uint64_t kMaxFile = 2ull << 30, kMaxTotal = 4ull << 30;
constexpr DWORD kMaxListBytes = 64 * 1024;

std::wstring g_dataDir;

bool EndsWithI(const std::wstring& s, const wchar_t* suffix)
{
    const size_t n = wcslen(suffix);
    return s.size() >= n && _wcsicmp(s.c_str() + s.size() - n, suffix) == 0;
}

double ProcessAgeS()
{
    FILETIME c, e, k, u, now;
    if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return 0;
    GetSystemTimeAsFileTime(&now);
    const uint64_t a = (static_cast<uint64_t>(c.dwHighDateTime) << 32) | c.dwLowDateTime;
    const uint64_t b = (static_cast<uint64_t>(now.dwHighDateTime) << 32) | now.dwLowDateTime;
    return b > a ? static_cast<double>(b - a) / 1e7 : 0;
}

uint64_t ReadOnce(const std::wstring& path, uint8_t* buf, uint64_t budget, bool* opened)
{
    *opened = false;
    const HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 0;
    if (GetFileType(h) != FILE_TYPE_DISK) { CloseHandle(h); return 0; }
    *opened = true;
    FILE_IO_PRIORITY_HINT_INFO hint{IoPriorityHintLow};
    SetFileInformationByHandle(h, FileIoPriorityHintInfo, &hint, sizeof hint);
    uint64_t total = 0;
    const uint64_t cap = budget < kMaxFile ? budget : kMaxFile;
    while (total < cap) {
        DWORD got = 0;
        if (!ReadFile(h, buf, static_cast<DWORD>(kBuffer), &got, nullptr) || got == 0) break;
        total += got;
    }
    CloseHandle(h);
    return total;
}

DWORD WINAPI PrefetchThread(void*)
{
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    const double t0 = util::NowMs(), age0 = ProcessAgeS();
    std::string text;
    {
        const HANDLE h = CreateFileW((g_dataDir + L"Plugins.txt").c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            Log("[prefetch] PluginPrefetch: no Data\\Plugins.txt (error %lu), nothing read", GetLastError());
            return 0;
        }
        text.resize(kMaxListBytes);
        DWORD got = 0;
        if (!ReadFile(h, text.data(), kMaxListBytes, &got, nullptr)) got = 0;
        CloseHandle(h);
        text.resize(got);
    }
    std::vector<std::wstring> names;
    PluginPrefetchParse(text.data(), text.size(), &names);
    uint8_t* const buf = static_cast<uint8_t*>(VirtualAlloc(nullptr, kBuffer, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!buf) { Log("[prefetch] PluginPrefetch: no read buffer, nothing read"); return 0; }
    uint64_t total = 0;
    int files = 0, missing = 0;
    for (const std::wstring& n : names) {
        if (total >= kMaxTotal) break;
        const double f0 = util::NowMs();
        bool opened = false;
        const uint64_t got = ReadOnce(g_dataDir + n, buf, kMaxTotal - total, &opened);
        if (!opened) { ++missing; continue; }
        ++files;
        total += got;
        const double ms = util::NowMs() - f0;
        if (got >= (1u << 20))
            Log("[prefetch] %ls: %.1f MB in %.0f ms (%.0f MB/s)", n.c_str(), got / 1048576.0, ms,
                ms > 0 ? got / 1048576.0 / (ms / 1000.0) : 0.0);
    }
    FreeOwnCode(buf);
    Log("[prefetch] PluginPrefetch: %d plugin files read (%.1f MB) in %.0f ms (process age %.1f -> %.1f s), %d listed but missing",
        files, total / 1048576.0, util::NowMs() - t0, age0, ProcessAgeS(), missing);
    return 0;
}

}  // namespace

void PluginPrefetchParse(const char* text, size_t len, std::vector<std::wstring>* out)
{
    out->clear();
    size_t i = (len >= 3 && static_cast<uint8_t>(text[0]) == 0xEF && static_cast<uint8_t>(text[1]) == 0xBB && static_cast<uint8_t>(text[2]) == 0xBF) ? 3 : 0;
    while (i < len && out->size() < kMaxNames) {
        size_t e = i;
        while (e < len && text[e] != '\n' && text[e] != '\r') ++e;
        size_t a = i, b = e;
        while (a < b && (text[a] == ' ' || text[a] == '\t')) ++a;
        while (b > a && (text[b - 1] == ' ' || text[b - 1] == '\t')) --b;
        i = e + 1;
        if (a == b || text[a] == '#' || text[a] == ';' || b - a > 255) continue;
        std::wstring name;
        bool ok = true;
        for (size_t k = a; k < b && ok; ++k) {
            const char c = text[k];
            if (c == '\\' || c == '/' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|' ||
                static_cast<uint8_t>(c) < 0x20) ok = false;
            name.push_back(static_cast<wchar_t>(static_cast<uint8_t>(c)));
        }
        if (!ok || name.find(L"..") != std::wstring::npos) continue;
        if (!EndsWithI(name, L".esm") && !EndsWithI(name, L".esp") && !EndsWithI(name, L".esl")) continue;
        out->push_back(name);
    }
}

std::wstring PluginPrefetchDataDir(const std::wstring& exePath, const wchar_t* literal)
{
    const size_t s1 = exePath.find_last_of(L"\\/");
    if (s1 == std::wstring::npos) return {};
    const std::wstring binDir = exePath.substr(0, s1);
    const wchar_t* const suffix = EndsWithI(binDir, L"\\Binaries\\Win64") ? L"\\Binaries\\Win64"
                                : EndsWithI(binDir, L"\\Binaries\\WinGDK") ? L"\\Binaries\\WinGDK" : nullptr;
    if (!suffix) return {};
    const std::wstring project = binDir.substr(0, binDir.size() - wcslen(suffix));
    std::wstring rel(literal);
    for (wchar_t& c : rel) if (c == L'/') c = L'\\';
    if (!EndsWithI(rel, L"\\Plugins.txt")) return {};
    rel.resize(rel.size() - wcslen(L"Plugins.txt"));
    return project + L"\\Content\\" + rel;
}

bool PluginPrefetchFindLiteral(const GameModule& game)
{
    const auto* needle = reinterpret_cast<const uint8_t*>(kListLiteral);
    return std::search(game.rdata.begin, game.rdata.end, needle, needle + sizeof(kListLiteral)) != game.rdata.end;
}

void StartPluginPrefetch(int key)
{
    if (key != 1) { Log("[prefetch] PluginPrefetch off in OblivionPerfFix.ini"); return; }
    if (!PluginPrefetchFindLiteral(Game())) {
        Log("[prefetch] PluginPrefetch not started: the game's plugin list path was not found in the exe");
        return;
    }
    wchar_t exe[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    g_dataDir = n && n < MAX_PATH ? PluginPrefetchDataDir(std::wstring(exe, n), kListLiteral) : std::wstring();
    if (g_dataDir.empty()) {
        Log("[prefetch] PluginPrefetch not started: the exe is not in <project>\\Binaries\\Win64");
        return;
    }
    if (HANDLE t = CreateThread(nullptr, 0, PrefetchThread, nullptr, 0, nullptr)) {
        CloseHandle(t);
        Log("[prefetch] PluginPrefetch: reading the active plugin files of %ls once (low priority thread)", g_dataDir.c_str());
    } else {
        Log("[prefetch] PluginPrefetch not started: no thread (error %lu)", GetLastError());
    }
}

}  // namespace opf
