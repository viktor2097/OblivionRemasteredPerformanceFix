// TopicSort (S-058): replaces old-engine O(n^2) dialogue-topic linked-list bubble sort with stable merge sort using _stricmp.
#include "common.h"
#include "detour.h"
#include "pattern.h"
#include "rollback_safe.h"
#include "util.h"

#include <atomic>

namespace opf {
namespace {

constexpr char kSort[] =
    "41 56 48 83 EC 30 4C 8B F1 48 85 C9 75 0E 4C 8B 35 ?? ?? ?? ?? 49 81 C6 ?? ?? ?? ?? 33 D2 49 8B CE 4D 85 F6 74 1F 66 66 "
    "0F 1F 84 00 00 00 00 00 48 83 39 00 8D 42 01 48 8B 49 08 0F 44 C2 8B D0 48 85 C9 75 EB FF CA 85 D2 0F 8E ?? ?? ?? ?? 48 89 "
    "5C 24 40 48 89 6C 24 48 48 89 74 24 50 48 89 7C 24 28 4C 89 7C 24 20 44 8B FA 0F 1F 44 00 00 49 8B DE 4D 85 F6 74 5B 48 8B "
    "33 48 85 F6 74 53 48 8B 6B 08 48 85 ED 74 41 48 8B 6D 00 48 85 ED 74 38 48 8B 45 38 48 8D 15 ?? ?? ?? ?? 48 85 C0 48 8D 0D "
    "?? ?? ?? ?? 48 0F 45 D0 48 8B 46 38 48 85 C0 48 0F 45 C8 FF 15 ?? ?? ?? ?? 85 C0 7E 0A 48 8B 43 08 48 89 2B 48 89 30 48 8B "
    "5B 08 48 85 DB 75 A5 49 83 EF 01 75 97";
constexpr size_t kGlobalMov = 0x0E, kListAdd = 0x15, kDefNext = 0x96, kDefCur = 0xA0, kCmpCall = 0xB6, kPrologue = 9;
constexpr uint32_t kName = 0x38;

struct Node { uint8_t* item; Node* next; };
using SortFn = void (*)(Node* list);
using CmpFn = int (*)(const char*, const char*);

bool g_installed = false;
std::atomic<int> g_mode{0};
SortFn g_orig = nullptr;
void** g_cmpSlot = nullptr;
uint8_t** g_handler = nullptr;
int32_t g_listOffset = 0;
const char *g_defNext = "", *g_defCur = "";
std::atomic<uint64_t> s_calls{0}, s_items{0}, s_fallback{0};

const char* NameOf(const uint8_t* item, const char* def)
{
    const char* const p = *reinterpret_cast<const char* const*>(item + kName);
    return p ? p : def;
}

bool RightFirst(CmpFn cmp, const uint8_t* left, const uint8_t* right) { return cmp(NameOf(left, g_defCur), NameOf(right, g_defNext)) > 0; }

uint8_t** MergeSort(CmpFn cmp, uint8_t** a, uint8_t** buf, size_t n)
{
    for (size_t w = 1; w < n; w *= 2) {
        for (size_t lo = 0; lo < n; lo += 2 * w) {
            const size_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
            size_t i = lo, j = mid, k = lo;
            if (mid >= hi || !RightFirst(cmp, a[mid - 1], a[mid])) {
                while (i < hi) buf[k++] = a[i++];
                continue;
            }
            while (i < mid && j < hi) buf[k++] = RightFirst(cmp, a[i], a[j]) ? a[j++] : a[i++];
            while (i < mid) buf[k++] = a[i++];
            while (j < hi) buf[k++] = a[j++];
        }
        std::swap(a, buf);
    }
    return a;
}

bool SortList(Node* list, size_t* items)
{
    *items = 0;
    if (!list) return true;
    size_t n = 0;
    for (Node* p = list; p; p = p->next) n += p->item != nullptr;
    *items = n;
    if (n < 2) return true;
    size_t run = 0;
    for (Node* p = list; p && p->item; p = p->next) ++run;
    if (run < 2) return true;
    auto** const mem = static_cast<uint8_t**>(HeapAlloc(GetProcessHeap(), 0, 2 * run * sizeof(uint8_t*)));
    if (!mem) return false;
    size_t i = 0;
    for (Node* p = list; i < run; p = p->next) mem[i++] = p->item;
    uint8_t** const sorted = MergeSort(reinterpret_cast<CmpFn>(*g_cmpSlot), mem, mem + run, run);
    i = 0;
    for (Node* p = list; i < run; p = p->next) p->item = sorted[i++];
    HeapFree(GetProcessHeap(), 0, mem);
    return true;
}

}  // namespace

void TopicSortEntry(void* arg)
{
    Node* const list = arg ? static_cast<Node*>(arg)
                           : (g_handler && *g_handler ? reinterpret_cast<Node*>(*g_handler + g_listOffset) : nullptr);
    const int mode = g_mode.load(std::memory_order_relaxed);
    size_t items = 0;
    if (mode == 1 && SortList(list, &items)) {
        s_calls.fetch_add(1, std::memory_order_relaxed);
        s_items.fetch_add(items, std::memory_order_relaxed);
        return;
    }
    if (mode == 1) s_fallback.fetch_add(1, std::memory_order_relaxed);
    g_orig(static_cast<Node*>(arg));
}

namespace {

struct Found {
    uint8_t* fn = nullptr;
    void** cmpSlot = nullptr;
    uint8_t** handler = nullptr;
    int32_t listOffset = 0;
    const char *defNext = nullptr, *defCur = nullptr;
};

bool Discover(const GameModule& game, Found* f, const char** why)
{
    uint8_t* const fn = pat::FindUnique(game.text, kSort);
    if (!fn) { *why = "the topic list sort was not found once"; return false; }
    auto** const slot = reinterpret_cast<void**>(RipTarget(fn + kCmpCall, 2, 6));
    void** const want = FindImportSlot(game.base, "api-ms-win-crt-string-l1-1-0.dll", "_stricmp");
    void** const want2 = FindImportSlot(game.base, "ucrtbase.dll", "_stricmp");
    if (!slot || (slot != want && slot != want2)) { *why = "its comparison is not the _stricmp import"; return false; }
    const char* const dn = reinterpret_cast<const char*>(RipTarget(fn + kDefNext, 3, 7));
    const char* const dc = reinterpret_cast<const char*>(RipTarget(fn + kDefCur, 3, 7));
    if (!game.rdata.Contains(dn) || !game.rdata.Contains(dc)) { *why = "its default names are not in .rdata"; return false; }
    if (*dn != 0 || *dc != 0) { *why = "its default names are not both the empty string"; return false; }
    auto** const handler = reinterpret_cast<uint8_t**>(RipTarget(fn + kGlobalMov, 3, 7));
    if (!game.data.Contains(handler)) { *why = "its default list's owner is not in .data"; return false; }
    const int32_t off = util::ReadUnaligned<int32_t>(fn + kListAdd + 3);
    if (off < 0 || off > 0x10000) { *why = "its default list offset is out of range"; return false; }
    *f = {fn, slot, handler, off, dn, dc};
    return true;
}

bool Patch(const Found& f, const char** why)
{
    uint8_t* const region = AllocNearGame(64);
    if (!region) { *why = "no memory near the game's code"; return false; }
    uint8_t* const stub = region + 32;
    const int64_t rel = stub - (f.fn + 5);
    if (!util::FitsRel32(rel)) { FreeOwnCode(region); *why = "out of reach"; return false; }
    x64::Emitter e(region, 64);
    e.raw(f.fn, kPrologue);
    e.jmpAbs(f.fn + kPrologue);
    e.alignCC(32);
    e.jmpAbs(reinterpret_cast<const void*>(&TopicSortEntry));
    if (!rollback::SealExecMemoryOrFree(region, 64, "topicsort")) { *why = "could not make the stubs executable"; return false; }
    g_orig = reinterpret_cast<SortFn>(region);
    g_cmpSlot = f.cmpSlot;
    g_handler = f.handler;
    g_listOffset = f.listOffset;
    g_defNext = f.defNext;
    g_defCur = f.defCur;
    uint8_t bytes[5] = {0xE9};
    util::WriteUnaligned<int32_t>(bytes + 1, static_cast<int32_t>(rel));
    const rollback::PatchSite site = rollback::PatchSite::MakeCode(f.fn, bytes, sizeof bytes);
    const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&site, 1), region, {}, false, "topicsort");
    if (!ro.applied) {
        if (ro.canClearOriginals) { g_orig = nullptr; g_cmpSlot = nullptr; g_handler = nullptr; }
        *why = "could not write the entry";
        return false;
    }
    return true;
}

}  // namespace

bool InstallTopicSort(bool beforeGameCode, int key)
{
    if (g_installed) return true;
    if (key == 0) { Log("[topicsort] TopicSort off in OblivionPerfFix.ini (takes a restart to switch on)"); return false; }
    if (!beforeGameCode) { Log("[topicsort] TopicSort: only installed when the game starts (loaded late here), not installed"); return false; }
    const GameModule& game = Game();
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) { Log("[topicsort] TopicSort not installed: %s", why); return false; }
    g_mode = key == 1 ? 1 : 0;
    if (!Patch(f, &why)) { Log("[topicsort] TopicSort not installed: %s", why); return false; }
    g_installed = true;
    Log("[topicsort] dialogue topic sort exe+0x%X (_stricmp import exe+0x%X, default list [exe+0x%X]+0x%X): installed, merge sort",
        static_cast<unsigned>(f.fn - game.base), static_cast<unsigned>(reinterpret_cast<uint8_t*>(f.cmpSlot) - game.base),
        static_cast<unsigned>(reinterpret_cast<uint8_t*>(f.handler) - game.base), static_cast<unsigned>(f.listOffset));
    return true;
}

void SetTopicSort(int key)
{
    const int mode = key == 1 ? 1 : 0;
    if (!g_installed || g_mode.load() == mode) return;
    g_mode = mode;
    Log("[topicsort] TopicSort now %d", mode);
}

void LogTopicSortStats()
{
    if (!g_installed) return;
    const uint64_t calls = s_calls.exchange(0), fallback = s_fallback.exchange(0);
    if (!calls && !fallback) return;
    Log("[topicsort] since last report: %llu topic list sorts (%llu items), %llu ran the game's sort (no memory)",
        static_cast<unsigned long long>(calls), static_cast<unsigned long long>(s_items.exchange(0)),
        static_cast<unsigned long long>(fallback));
}

#ifdef OPF_SELFTEST
bool TopicSortTestDiscover(const GameModule& game, uint32_t rva[5], int32_t* listOffset)
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) return false;
    rva[0] = static_cast<uint32_t>(f.fn - game.base);
    rva[1] = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(f.cmpSlot) - game.base);
    rva[2] = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(f.handler) - game.base);
    rva[3] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(f.defCur) - game.base);
    rva[4] = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(f.defNext) - game.base);
    *listOffset = f.listOffset;
    return true;
}

bool TopicSortTestInstall(const GameModule& game, int mode)
{
    Found f;
    const char* why = "";
    if (!Discover(game, &f, &why)) return false;
    g_mode = mode;
    if (!Patch(f, &why)) return false;
    g_installed = true;
    return true;
}

void TopicSortTestMode(int mode) { g_mode = mode; }

bool TopicSortTestSort(void* list, int (*cmp)(const char*, const char*))
{
    static void* slot = nullptr;
    slot = reinterpret_cast<void*>(cmp);
    void** const keep = g_cmpSlot;
    g_cmpSlot = &slot;
    size_t items = 0;
    const bool ok = SortList(static_cast<Node*>(list), &items);
    g_cmpSlot = keep;
    return ok;
}
#endif

}  // namespace opf
