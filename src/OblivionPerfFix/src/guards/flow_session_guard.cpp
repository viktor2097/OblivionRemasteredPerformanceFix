// FlowSessionGuard:
// Fixes two cross-thread races and five unchecked null-dereference sites in Altar's FlowManager
// (vtable exe+0x7B02750, SessionMap TMap<int32, FlowSession*> at +0x80, CRITICAL_SECTION at +0xF0,
// NameMap std::map<std::string, int32> at +0x10):
//
//  1. exe+0x4593930 FindSession(&SessionMap, key):
//     - Unlocked read of SessionMap (+0x80) racing with GameThread DestroyAndRemove (0x4596C30) and
//       SelectOrCreateSession (0x458F380), both of which lock [SessionMap+0x70] ([FlowManager+0xF0]).
//     - Unconditionally dereferences *SessionMap.Find(key) at 0x4593996 (mov rax, [rcx] with rcx=0)
//       whenever key is missing -> instant null-deref AV (reproduced on both OblivionThread
//       via IsSessionOpen 0x4596560 and GameThread via CancelOneCommand 0x4597A20).
//     -> Detoured to SafeFindSessionHook: acquires [SessionMap+0x70], bounds+cycle-checked TMap lookup,
//        releases [SessionMap+0x70], returns nullptr cleanly if missing.
//
//  2. FlowManager::IsSessionOpen (vt+0x40, exe+0x4596560, slot exe+0x7B02790):
//     - Called by OblivionThread (0x6A0679F Send_Play_Active_Animation_Handler) to test [session+0x4E].
//     - Stock reads [session+0x4E] after FindSession returns without holding [FlowManager+0xF0],
//       creating a UAF race against GameThread DestroyAndRemove deleting FlowSession*.
//     -> Vtable hook holds [FlowManager+0xF0] across BOTH the TMap lookup AND the [session+0x4E] read.
//
//  3. FlowManager::CancelOneCommand (vt+0xC0, exe+0x4597A20, slot exe+0x7B02810):
//     - Called on GameThread by CancelLoop (0x489C880); dereferences FindSession() return value at
//       0x4597A42 without null-checking -> crashes if key is absent.
//     -> Vtable hook null-checks SafeFindSessionLocked() and returns 0 cleanly if missing.
//
//  4. FlowManager::DrainAndDestroy (vt+0x08, exe+0x4596CE0, slot exe+0x7B02758):
//     - Dereferences FindSession() return value without null-checking AND walks/erases NameMap (+0x10)
//       without locking against OblivionThread GetOrAssignKey (0x45967A0).
//     -> Vtable hook acquires g_nameMapCs, null-checks SafeFindSessionLocked(), and calls origDrain
//        (preserving PairReleaseOnce's counting stub at +0x2E).
//
//  5. FlowManager::NameMap ([FlowManager+0x10], std::map<std::string, int32>):
//     - OblivionThread inserts via GetOrAssignKey (vt+0x58, exe+0x45967A0, slot exe+0x7B027A8) while
//       GameThread concurrently searches/erases via 0x489FA30 (find), 0x458C0D0 (equal_range),
//       0x4597B50 (erase range), 0x489F9B0 (erase iter), and DrainAndDestroy (0x4596CE0).
//     - All four std::map helpers are exclusively used on FlowManager::NameMap in build 19115871.
//     -> Serialized under re-entrant CRITICAL_SECTION g_nameMapCs.
//
//  6. Strict acyclic lock hierarchy (zero deadlock risk):
//       g_nameMapCs -> [FlowManager+0xF0] ([SessionMap+0x70]) -> [BufferPool+0x40]
//     Neither SelectOrCreateSession, DestroyAndRemove, nor SafeFindSession ever acquires g_nameMapCs.
//
//  7. RunSession (vt+0x70, exe+0x4591010):
//     - Guarded in npc_pacing.cpp when NpcCreationPacing owns vt+0x70, and via vt+0x70 fallback here
//       if NpcCreationPacing is not installed.
//
// Log tag: [flowguard]. Always-on engine crash guard; zero new INI knobs; start-up only.
#include "common.h"
#include "rollback_safe.h"

#include <atomic>
#include <cstddef>
#include <cstring>

namespace opf {
namespace {

// exe+0x4593930: FlowManager::SessionMap FindSession (106 bytes; 14-byte alignment NOPs at +0x32..+0x3F wildcarded)
constexpr char kFindSession[] =
    "8B 41 08 45 33 DB 3B 41 34 74 4D 44 8B 41 48 4C 8D 51 38 4D 8B 4A 08 41 FF C8 8B C2 4C 23 C0 4D 85 C9 4D 0F 45 D1 "
    "43 8B 04 82 83 F8 FF 74 29 4C 8B 01 ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? "
    "48 98 48 8D 0C 40 41 39 14 C8 49 8D 04 C8 74 0B 8B 40 10 83 F8 FF 75 E8 "
    "49 8B C3 48 85 C0 48 8D 48 08 49 0F 44 CB 48 8B 01 C3";
constexpr size_t kFindSessionPatchLen = 6;  // 8B 41 08 45 33 DB

// exe+0x4596C30: FlowManager::SessionMap DestroyAndRemove(SessionMap*, int32 key)
// Acquires [SessionMap+0x70], looks up key (null-deref at +0x69 if missing!), calls sess->~VFlowSession(1) (+0x7A),
// calls TMap::Remove (+0x81 -> exe+0xFD8850), releases [SessionMap+0x70].
constexpr char kDestroyAndRemove[] =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 48 8D 59 70 8B F2 48 8B F9 48 8B CB FF 15 ?? ?? ?? ?? "
    "8B 47 08 3B 47 34 74 3E";
constexpr size_t kDestroyRemovePatchLen = 5;  // 48 89 5C 24 08
constexpr size_t kDestroyDtorOff = 0x72;      // 48 8B 01 BA 01 00 00 00 FF 10
constexpr char kDestroyDtorBytes[] = "48 8B 01 BA 01 00 00 00 FF 10";
constexpr size_t kDestroyTmapRemOff = 0x7C;   // 8B D6 48 8B CF E8 ?? ?? ?? ??
constexpr char kDestroyTmapRemBytes[] = "8B D6 48 8B CF E8";
constexpr size_t kDestroyTmapCallOff = 0x81;  // E8 rel32 -> TMap::Remove (0xFD8850)

// exe+0x4596560: FlowManager::IsSessionOpen (vt+0x40, calls FindSession at +8, reads [rax+0x4E])
constexpr char kIsSessionOpen[] =
    "48 83 EC 28 48 83 E9 80 E8 ?? ?? ?? ?? 48 85 C0 74 09 0F B6 40 4E 48 83 C4 28 C3 48 83 C4 28 C3";
constexpr size_t kIsOpenFindCall = 0x08;

// exe+0x4597A20: FlowManager::CancelOneCommand (vt+0xC0, calls FindSession at +0x18)
constexpr char kCancelOneCmd[] =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 48 8B D9 8B F2 48 83 E9 80 E8 ?? ?? ?? ?? "
    "33 D2 48 8B C8 4C 8B 00 41 FF 50 30 0F B6 F8 3C 04 75 0C 4C 8B 03 8B D6 48 8B CB 41 FF 50 08";
constexpr size_t kCancelFindCall = 0x18;

// exe+0x4596CE0: FlowManager::DrainAndDestroy prologue (+0x00..+0x2D only — stays valid after PairReleaseOnce patches +0x2E)
constexpr char kDrainPrologue[] =
    "40 53 55 56 57 41 55 41 56 48 83 EC 78 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 44 24 68 "
    "48 8B E9 44 8B EA 48 83 E9 80 E8 ?? ?? ?? ?? 48 8B F0";
constexpr size_t kDrainFindCall = 0x26;

// exe+0x45967A0: FlowManager::GetOrAssignKey prologue (vt+0x58, accesses NameMap at [r12+0x10])
constexpr char kGetOrAssignPrologue[] =
    "40 53 55 56 57 41 54 41 56 41 57 48 81 EC 90 00 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 "
    "48 89 84 24 88 00 00 00 4C 8B E1";

// exe+0x489FA30: std::map<std::string, int32>::find (6-byte prologue: mov [rsp+8],rcx; push rbp)
constexpr char kStdMapFind[] =
    "48 89 4C 24 08 55 56 41 55 41 57 48 83 EC 28 4C 8B 29 49 8B F0 48 89 5C 24 58 4C 8B FA 48 8B C1 49 8B ED 49 8B 5D 08 80 7B 19 00 75 76";
constexpr size_t kStdMapFindPatchLen = 6;

// exe+0x458C0D0: std::map<std::string, int32>::equal_range (10-byte prologue: mov [rsp+18h],rbx; mov [rsp+10h],rdx)
constexpr char kStdMapEqRange[] =
    "48 89 5C 24 18 48 89 54 24 10 55 56 57 41 54 41 55 41 56 41 57 48 83 EC 20 4C 8B 29 49 8D 40 10 4D 8B F0 4C 89 6C 24 60 4C 8B FA 49 8D 68 18";
constexpr size_t kStdMapEqRangePatchLen = 10;

// exe+0x4597B50: std::map<std::string, int32>::erase(pair) (10-byte prologue: mov [rsp+8],rbx; mov [rsp+10h],rbp)
constexpr char kStdMapEraseRange[] =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 48 89 7C 24 20 41 56 48 83 EC 20 48 8B 1A 33 ED 48 8B 7A 08 4C 8B F1 48 8B C3 48 3B DF 74 56";
constexpr size_t kStdMapEraseRangePatchLen = 10;

// exe+0x489F9B0: std::map<std::string, int32>::erase(iter) (6-byte prologue: mov [rsp+8],rbx; push rdi)
constexpr char kStdMapEraseIter[] =
    "48 89 5C 24 08 57 48 83 EC 20 48 8B 5A 10 48 8B F9 48 8B C2 80 7B 19 00 74 1F 48 8B 5A 08 80 7B 19 00 75 3B 48 3B 43 10 75 35";
constexpr size_t kStdMapEraseIterPatchLen = 6;

// exe+0x4591010: FlowManager::RunSession head (checked only when hooking vt+0x70 fallback)
constexpr char kRunSessionHead[] =
    "48 89 5C 24 18 55 56 41 54 41 56 41 57 48 83 EC 20 48 8D A9 80 00 00 00 44 8B F2 48 8B CD E8 ?? ?? ?? ?? "
    "41 8B D6 48 8B CD 48 8B F0 E8";

using DrainFn = void (*)(void* manager, int32_t key);
using GetOrAssignFn = int32_t (*)(void* manager, const char* name);
using RunSessionFn = uint8_t (*)(void* manager, int32_t key);
using TMapRemoveFn = void (*)(uint8_t* sessionMap, int32_t key);
using StdMapFindFn = void* (*)(void* map, void* outIter, const void* keyStr);
using StdMapEqRangeFn = void* (*)(void* map, void* outPair, const void* keyStr);
using StdMapEraseRangeFn = uint64_t (*)(void* map, void* pair);
using StdMapEraseIterFn = void* (*)(void* map, void* node);

INIT_ONCE g_csOnce = INIT_ONCE_STATIC_INIT;
CRITICAL_SECTION g_nameMapCs;

BOOL CALLBACK InitNameMapCsCb(PINIT_ONCE, PVOID, PVOID*)
{
    InitializeCriticalSectionAndSpinCount(&g_nameMapCs, 1000);
    return TRUE;
}

CRITICAL_SECTION* NameMapCs()
{
    InitOnceExecuteOnce(&g_csOnce, InitNameMapCsCb, nullptr, nullptr);
    return &g_nameMapCs;
}

// Per-session lifetime pin table (leaf lock under [SessionMap+0x70], zero heap allocations).
// Lock hierarchy: NameMapCs -> [SessionMap+0x70] -> g_pinLock (never held across external calls).
struct PinEntry {
    void* sess = nullptr;
    uint32_t pins = 0;
    bool destroyPending = false;
};
constexpr size_t kMaxPinEntries = 256;
SRWLOCK g_pinLock = SRWLOCK_INIT;
PinEntry g_pinTable[kMaxPinEntries]{};

// Thread-local stack of active pinned sessions so nested FindSession / DestroyAndRemove calls
// inside RunSession / DrainAndDestroy resolve the exact pinned session without UAF or key-reuse ABA.
struct ActiveSessionPin {
    uint8_t* map;
    int32_t key;
    void* sess;
    ActiveSessionPin* prev;
};
thread_local ActiveSessionPin* t_activePin = nullptr;

// MSVC x64 Release std::string layout (verified at exe+0x489C923 / 0x4899C73: SSO threshold 16, size +0x10, res +0x18).
struct alignas(8) MsvcStdString {
    union {
        char buf[16];
        const char* ptr;
    };
    size_t size;
    size_t res;
};
static_assert(sizeof(MsvcStdString) == 0x20, "MSVC x64 std::string size must be 0x20");

void ReadMsvcStdString(const void* strObj, const char*& outPtr, size_t& outLen)
{
    MsvcStdString s{};
    memcpy(&s, strObj, sizeof s);
    outLen = s.size;
    if (s.res >= 16u) {
        outPtr = s.ptr;
    } else {
        outPtr = static_cast<const char*>(strObj);
    }
}

void InitMsvcStdStringView(MsvcStdString& dst, const char* data, size_t len)
{
    memset(&dst, 0, sizeof dst);
    dst.size = len;
    if (len < 16u) {
        if (len > 0 && data) memcpy(dst.buf, data, len);
        dst.buf[len] = '\0';
        dst.res = 15u;
    } else {
        dst.ptr = data;
        dst.res = len;
    }
}

// Thread-local POD proxy nodes returned by StdMapFindHook so callers never dereference raw std::map
// heap nodes outside NameMapCs (eliminating UAF in CancelLoop 0x489C916 and RunLoop 0x4899C9F..CB6).
// Kept strictly trivial POD (zero dynamic TLS constructors/destructors for DLL safety).
struct alignas(8) FindProxyNode {
    void* left;                   // +0x00
    void* parent;                 // +0x08
    void* right;                  // +0x10
    uint8_t color;                // +0x18
    uint8_t isNil;                // +0x19
    uint8_t pad0[6];              // +0x1A
    MsvcStdString keyStrView;     // +0x20..+0x3F
    int32_t value;                // +0x40 (matches MSVC _Tree_node::_Myval.second)
    uint32_t pad1;                // +0x44
    void* map;                    // +0x48
    bool valid;                   // +0x50
    size_t nameLen;
    char nameInline[1024];

    const char* NameData() const { return nameInline; }
    bool StoreName(const char* src, size_t len)
    {
        if (len >= sizeof(nameInline)) return false;
        nameLen = len;
        if (len > 0 && src) memcpy(nameInline, src, len);
        nameInline[len] = '\0';
        InitMsvcStdStringView(keyStrView, nameInline, nameLen);
        return true;
    }
};
static_assert(offsetof(FindProxyNode, keyStrView) == 0x20, "FindProxyNode::keyStrView must be at +0x20");
static_assert(offsetof(FindProxyNode, value) == 0x40, "FindProxyNode::value must be at +0x40");

struct EqRangeProxy {
    void* map;
    bool valid;
    size_t nameLen;
    char nameInline[1024];

    const char* NameData() const { return nameInline; }
    bool StoreName(const char* src, size_t len)
    {
        if (len >= sizeof(nameInline)) return false;
        nameLen = len;
        if (len > 0 && src) memcpy(nameInline, src, len);
        nameInline[len] = '\0';
        return true;
    }
};

constexpr size_t kFindProxySlots = 4;
thread_local FindProxyNode t_findProxies[kFindProxySlots]{};
thread_local uint32_t t_findProxyCursor = 0;
thread_local EqRangeProxy t_eqProxy{};

DrainFn g_origDrain = nullptr;
GetOrAssignFn g_origGetOrAssign = nullptr;
RunSessionFn g_origRun = nullptr;
TMapRemoveFn g_tmapRemove = nullptr;
StdMapFindFn g_origMapFind = nullptr;
StdMapEqRangeFn g_origMapEqRange = nullptr;
StdMapEraseRangeFn g_origMapEraseRange = nullptr;
StdMapEraseIterFn g_origMapEraseIter = nullptr;

std::atomic<bool> g_installed{false};
std::atomic<uint64_t> g_findMiss{0};
std::atomic<uint64_t> g_isOpenMiss{0};
std::atomic<uint64_t> g_cancelMiss{0};
std::atomic<uint64_t> g_drainMiss{0};
std::atomic<uint64_t> g_runMiss{0};
std::atomic<uint64_t> g_destroyMiss{0};
std::atomic<uint64_t> g_deferredDestroys{0};
std::atomic<uint64_t> g_staleEraseSkipped{0};
uint64_t g_loggedTotal = 0;

uint32_t RvaOf(const GameModule& game, const void* p)
{
    const auto* const a = static_cast<const uint8_t*>(p);
    return a >= game.base && a < game.base + game.sizeOfImage ? static_cast<uint32_t>(a - game.base) : 0;
}

// Bounds- and cycle-checked TMap<int32, FlowSession*> lookup (caller MUST hold [sessionMap + 0x70]).
// Returns true if key exists in TMap (writing stored pointer to *outSess, which may be null).
bool SafeFindSessionSlotUnlocked(const uint8_t* sessionMap, int32_t key, void** outSess)
{
    if (outSess) *outSess = nullptr;
    if (!sessionMap) return false;
    int32_t arrayNum = 0, numFree = 0;
    uint32_t hashSize = 0;
    const uint8_t* data = nullptr;
    const int32_t* hashSecondary = nullptr;
    memcpy(&data, sessionMap + 0x00, 8);
    memcpy(&arrayNum, sessionMap + 0x08, 4);
    memcpy(&numFree, sessionMap + 0x34, 4);
    memcpy(&hashSecondary, sessionMap + 0x40, 8);
    memcpy(&hashSize, sessionMap + 0x48, 4);
    if (!data || arrayNum <= 0 || arrayNum == numFree || hashSize == 0) return false;
    const int32_t* const hashArr = hashSecondary ? hashSecondary : reinterpret_cast<const int32_t*>(sessionMap + 0x38);
    const uint32_t bucket = static_cast<uint32_t>(key) & (hashSize - 1u);
    int32_t idx = hashArr[bucket];
    for (int32_t steps = 0; idx >= 0 && idx < arrayNum && steps < arrayNum; ++steps) {
        const uint8_t* const elem = data + static_cast<size_t>(idx) * 0x18u;
        int32_t elemKey = 0;
        memcpy(&elemKey, elem + 0x00, 4);
        if (elemKey == key) {
            void* val = nullptr;
            memcpy(&val, elem + 0x08, 8);
            if (outSess) *outSess = val;
            return true;
        }
        memcpy(&idx, elem + 0x10, 4);
    }
    return false;
}

void* SafeFindSessionUnlocked(const uint8_t* sessionMap, int32_t key)
{
    void* val = nullptr;
    return SafeFindSessionSlotUnlocked(sessionMap, key, &val) ? val : nullptr;
}

void DestroySessionNow(void* sess)
{
    if (!sess) return;
    using DtorFn = void (*)(void*, uint32_t);
    auto* const vt = *reinterpret_cast<void***>(sess);
    if (vt && vt[0]) reinterpret_cast<DtorFn>(vt[0])(sess, 1);
}

void* LookupActivePin(const uint8_t* sessionMap, int32_t key)
{
    for (ActiveSessionPin* p = t_activePin; p; p = p->prev) {
        if (p->map == sessionMap && p->key == key) return p->sess;
    }
    return nullptr;
}

void* PinSession(uint8_t* sessionMap, int32_t key, bool* outPinned)
{
    if (outPinned) *outPinned = false;
    if (!sessionMap) return nullptr;
    auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(sessionMap + 0x70);
    EnterCriticalSection(cs);
    void* const sess = SafeFindSessionUnlocked(sessionMap, key);
    if (sess) {
        AcquireSRWLockExclusive(&g_pinLock);
        PinEntry* freeSlot = nullptr;
        PinEntry* found = nullptr;
        for (PinEntry& e : g_pinTable) {
            if (e.sess == sess) {
                found = &e;
                break;
            }
            if (!e.sess && !freeSlot) freeSlot = &e;
        }
        if (found) {
            ++found->pins;
            if (outPinned) *outPinned = true;
        } else if (freeSlot) {
            freeSlot->sess = sess;
            freeSlot->pins = 1;
            freeSlot->destroyPending = false;
            if (outPinned) *outPinned = true;
        }
        ReleaseSRWLockExclusive(&g_pinLock);
    }
    LeaveCriticalSection(cs);
    return sess;
}

void UnpinSession(uint8_t* sessionMap, void* sess)
{
    if (!sessionMap || !sess) return;
    bool shouldDestroy = false;
    auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(sessionMap + 0x70);
    EnterCriticalSection(cs);
    AcquireSRWLockExclusive(&g_pinLock);
    for (PinEntry& e : g_pinTable) {
        if (e.sess == sess) {
            if (e.pins > 0) --e.pins;
            if (e.pins == 0) {
                shouldDestroy = e.destroyPending;
                e = {};
            }
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_pinLock);
    LeaveCriticalSection(cs);
    if (shouldDestroy) {
        g_deferredDestroys.fetch_add(1, std::memory_order_relaxed);
        DestroySessionNow(sess);
    }
}

void* SafeFindSessionLocked(uint8_t* sessionMap, int32_t key)
{
    if (!sessionMap) return nullptr;
    auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(sessionMap + 0x70);
    EnterCriticalSection(cs);
    void* const sess = SafeFindSessionUnlocked(sessionMap, key);
    LeaveCriticalSection(cs);
    return sess;
}

void* SafeFindSessionHook(uint8_t* sessionMap, int32_t key)
{
    if (void* const pinned = LookupActivePin(sessionMap, key)) return pinned;
    void* const sess = SafeFindSessionLocked(sessionMap, key);
    if (!sess) g_findMiss.fetch_add(1, std::memory_order_relaxed);
    return sess;
}

void SafeDestroyAndRemoveHook(uint8_t* sessionMap, int32_t key)
{
    if (!sessionMap) return;
    void* const expectedSess = LookupActivePin(sessionMap, key);
    void* destroyNow = nullptr;
    auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(sessionMap + 0x70);
    EnterCriticalSection(cs);
    void* sess = nullptr;
    const bool present = SafeFindSessionSlotUnlocked(sessionMap, key, &sess);
    if (!present) {
        g_destroyMiss.fetch_add(1, std::memory_order_relaxed);
        LeaveCriticalSection(cs);
        return;
    }
    // ABA guard: if this call comes from a pinned operation on `expectedSess`, and another thread
    // already removed `expectedSess` and reused `key` for a different session, leave the new session intact.
    if (expectedSess && sess != expectedSess) {
        LeaveCriticalSection(cs);
        return;
    }
    if (g_tmapRemove) g_tmapRemove(sessionMap, key);
    if (sess) {
        AcquireSRWLockExclusive(&g_pinLock);
        PinEntry* pinned = nullptr;
        for (PinEntry& e : g_pinTable) {
            if (e.sess == sess && e.pins > 0) {
                pinned = &e;
                break;
            }
        }
        if (pinned) {
            pinned->destroyPending = true;
        } else {
            destroyNow = sess;
        }
        ReleaseSRWLockExclusive(&g_pinLock);
    }
    LeaveCriticalSection(cs);
    if (destroyNow) DestroySessionNow(destroyNow);
}

uint8_t IsSessionOpenHook(void* manager, int32_t key)
{
    if (!manager) return 0;
    auto* const sessionMap = static_cast<uint8_t*>(manager) + 0x80;
    auto* const cs = reinterpret_cast<CRITICAL_SECTION*>(sessionMap + 0x70);
    EnterCriticalSection(cs);
    const auto* const sess = static_cast<const uint8_t*>(SafeFindSessionUnlocked(sessionMap, key));
    uint8_t open = 0;
    if (sess) {
        open = sess[0x4E];
    } else {
        g_isOpenMiss.fetch_add(1, std::memory_order_relaxed);
    }
    LeaveCriticalSection(cs);
    return open;
}

uint8_t CancelOneCommandHook(void* manager, int32_t key)
{
    if (!manager) return 0;
    auto* const sessionMap = static_cast<uint8_t*>(manager) + 0x80;
    bool pinned = false;
    void* const sess = PinSession(sessionMap, key, &pinned);
    if (!sess) {
        g_cancelMiss.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    using CancelInnerFn = uint8_t (*)(void*, uint32_t);
    auto* const svt = *reinterpret_cast<void***>(sess);
    const uint8_t st = reinterpret_cast<CancelInnerFn>(svt[0x30 / 8])(sess, 0);
    if (pinned) UnpinSession(sessionMap, sess);
    if (st == 4) {
        auto* const mvt = *reinterpret_cast<void***>(manager);
        reinterpret_cast<DrainFn>(mvt[0x08 / 8])(manager, key);
    }
    return st == 1 ? 1 : 0;
}

void DrainAndDestroyHook(void* manager, int32_t key)
{
    if (!manager) return;
    auto* const sessionMap = static_cast<uint8_t*>(manager) + 0x80;
    EnterCriticalSection(NameMapCs());
    bool pinned = false;
    void* const sess = PinSession(sessionMap, key, &pinned);
    if (!sess) {
        g_drainMiss.fetch_add(1, std::memory_order_relaxed);
        LeaveCriticalSection(NameMapCs());
        return;
    }
    ActiveSessionPin pinFrame{sessionMap, key, sess, t_activePin};
    t_activePin = &pinFrame;
    if (g_origDrain) g_origDrain(manager, key);
    t_activePin = pinFrame.prev;
    LeaveCriticalSection(NameMapCs());
    if (pinned) UnpinSession(sessionMap, sess);
}

int32_t GetOrAssignKeyHook(void* manager, const char* name)
{
    EnterCriticalSection(NameMapCs());
    const int32_t key = g_origGetOrAssign ? g_origGetOrAssign(manager, name) : 0;
    LeaveCriticalSection(NameMapCs());
    return key;
}

uint8_t RunSessionPinnedCore(void* manager, int32_t key, RunSessionFn runFn)
{
    if (!runFn) return 4;
    if (!manager || key == -1 || key == -2) return runFn(manager, key);
    auto* const sessionMap = static_cast<uint8_t*>(manager) + 0x80;
    bool pinned = false;
    void* const sess = PinSession(sessionMap, key, &pinned);
    if (!sess) {
        g_runMiss.fetch_add(1, std::memory_order_relaxed);
        return 4;
    }
    ActiveSessionPin pinFrame{sessionMap, key, sess, t_activePin};
    t_activePin = &pinFrame;
    const uint8_t r = runFn(manager, key);
    t_activePin = pinFrame.prev;
    if (pinned) UnpinSession(sessionMap, sess);
    return r;
}

uint8_t RunSessionFallbackHook(void* manager, int32_t key)
{
    return RunSessionPinnedCore(manager, key, g_origRun);
}

void* StdMapFindHook(void* map, void* outIter, const void* keyStr)
{
    EnterCriticalSection(NameMapCs());
    void* realNode = nullptr;
    g_origMapFind(map, &realNode, keyStr);
    void* const head = map ? *reinterpret_cast<void* const*>(map) : nullptr;
    if (!realNode || realNode == head) {
        *reinterpret_cast<void**>(outIter) = head;
    } else {
        FindProxyNode& proxy = t_findProxies[t_findProxyCursor++ & (kFindProxySlots - 1u)];
        int32_t val = 0;
        memcpy(&val, static_cast<const uint8_t*>(realNode) + 0x40, 4);
        const char* strPtr = nullptr;
        size_t strLen = 0;
        ReadMsvcStdString(static_cast<const uint8_t*>(realNode) + 0x20, strPtr, strLen);
        if (proxy.StoreName(strPtr, strLen)) {
            proxy.color = 1;
            proxy.isNil = 0;
            proxy.value = val;
            proxy.map = map;
            proxy.valid = true;
            *reinterpret_cast<void**>(outIter) = &proxy;
        } else {
            proxy.valid = false;
            *reinterpret_cast<void**>(outIter) = realNode;
        }
    }
    LeaveCriticalSection(NameMapCs());
    return outIter;
}

void* StdMapEqRangeHook(void* map, void* outPair, const void* keyStr)
{
    EnterCriticalSection(NameMapCs());
    const char* strPtr = nullptr;
    size_t strLen = 0;
    if (keyStr) ReadMsvcStdString(keyStr, strPtr, strLen);
    if (t_eqProxy.StoreName(strPtr, strLen)) {
        t_eqProxy.map = map;
        t_eqProxy.valid = true;
        LeaveCriticalSection(NameMapCs());
        auto* const p = static_cast<void**>(outPair);
        p[0] = &t_eqProxy;
        p[1] = &t_eqProxy;
        return outPair;
    }
    t_eqProxy.valid = false;
    void* const r = g_origMapEqRange(map, outPair, keyStr);
    LeaveCriticalSection(NameMapCs());
    return r;
}

uint64_t StdMapEraseRangeHook(void* map, void* pair)
{
    EnterCriticalSection(NameMapCs());
    auto* const p = static_cast<void* const*>(pair);
    uint64_t r = 0;
    if (p && p[0] == &t_eqProxy && p[1] == &t_eqProxy && t_eqProxy.valid && t_eqProxy.map == map) {
        t_eqProxy.valid = false;
        MsvcStdString keyView{};
        InitMsvcStdStringView(keyView, t_eqProxy.NameData(), t_eqProxy.nameLen);
        void* realPair[2] = {};
        g_origMapEqRange(map, realPair, &keyView);
        r = g_origMapEraseRange(map, realPair);
    } else {
        r = g_origMapEraseRange(map, pair);
    }
    LeaveCriticalSection(NameMapCs());
    return r;
}

void* StdMapEraseIterHook(void* map, void* node)
{
    EnterCriticalSection(NameMapCs());
    FindProxyNode* proxy = nullptr;
    for (size_t i = 0; i < kFindProxySlots; ++i) {
        if (node == &t_findProxies[i]) {
            proxy = &t_findProxies[i];
            break;
        }
    }
    if (proxy) {
        void* ret = map ? *reinterpret_cast<void* const*>(map) : nullptr;
        if (proxy->valid && proxy->map == map) {
            proxy->valid = false;
            MsvcStdString keyView{};
            InitMsvcStdStringView(keyView, proxy->NameData(), proxy->nameLen);
            void* freshNode = nullptr;
            g_origMapFind(map, &freshNode, &keyView);
            void* const head = map ? *reinterpret_cast<void* const*>(map) : nullptr;
            if (freshNode && freshNode != head) {
                int32_t curVal = 0;
                memcpy(&curVal, static_cast<const uint8_t*>(freshNode) + 0x40, 4);
                if (curVal == proxy->value) {
                    ret = g_origMapEraseIter(map, freshNode);
                } else {
                    g_staleEraseSkipped.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                g_staleEraseSkipped.fetch_add(1, std::memory_order_relaxed);
            }
        }
        LeaveCriticalSection(NameMapCs());
        return ret;
    }
    void* const r = g_origMapEraseIter(map, node);
    LeaveCriticalSection(NameMapCs());
    return r;
}

void EmitAbsJump(uint8_t* dst, const void* target)
{
    dst[0] = 0xFF;
    dst[1] = 0x25;
    memset(dst + 2, 0, 4);
    const uint64_t addr = reinterpret_cast<uint64_t>(target);
    memcpy(dst + 6, &addr, 8);
}

rollback::RollbackOutcome PatchFlowSessionSites(std::span<const rollback::PatchSite> sites,
                                                uint8_t* page, PRUNTIME_FUNCTION funcTable, DWORD tableCount,
                                                bool liveExposed, const rollback::RollbackOps& ops,
                                                bool* unwindAddFailed)
{
    if (unwindAddFailed) *unwindAddFailed = false;
    rollback::RollbackOutcome out{};
    if (!rollback::RegisterUnwindOrFree(page, funcTable, tableCount, "flowguard", ops)) {
        if (unwindAddFailed) *unwindAddFailed = true;
        out.codeFreed = (page != nullptr);
        out.canClearOriginals = true;
        return out;
    }
    return rollback::ApplyPatchTransaction(sites, page, {funcTable, true}, liveExposed, "flowguard", ops);
}

bool InstallPatches(const FlowSessionGuardInfo& d, bool liveExposed)
{
    (void)NameMapCs();
    // Single 4 KB near-game page holds all 6 inbound thunks, 4 trampolines, UNWIND_INFO, and RUNTIME_FUNCTION[4].
    uint8_t* const page = AllocNearGame(4096);
    if (!page) return false;
    memset(page, 0xCC, 4096);
    uint8_t* cur = page;
    auto allocChunk = [&](size_t n) -> uint8_t* {
        uint8_t* p = cur;
        cur += (n + 15u) & ~size_t(15);
        return p;
    };

    // Prepare thunks & trampolines before protecting page RX and patching game code.
    uint8_t* const findThunk = allocChunk(14);
    EmitAbsJump(findThunk, reinterpret_cast<const void*>(&SafeFindSessionHook));

    uint8_t* const destroyThunk = allocChunk(14);
    EmitAbsJump(destroyThunk, reinterpret_cast<const void*>(&SafeDestroyAndRemoveHook));

    struct DetourSpec {
        uint8_t* fn;
        size_t patchLen;
        const void* hook;
        const uint8_t* unwindBytes;
        size_t unwindLen;
        uint8_t* thunk;
        uint8_t* tramp;
        uint8_t* unwindMem;
    };
    // Exact UNWIND_INFO for each relocated prologue:
    //  0: StdMapFind (6B):      mov [rsp+8],rcx; push rbp                  -> PUSH_NONVOL(RBP=5) at +6
    //  1: StdMapEqRange (10B):  mov [rsp+18h],rbx; mov [rsp+10h],rdx       -> SAVE_NONVOL(RBX=3, slot 3) at +5
    //  2: StdMapEraseRange(10B):mov [rsp+8],rbx; mov [rsp+10h],rbp         -> SAVE_NONVOL(RBP=5, slot 2) at +10, SAVE_NONVOL(RBX=3, slot 1) at +5
    //  3: StdMapEraseIter (6B): mov [rsp+8],rbx; push rdi                  -> PUSH_NONVOL(RDI=7) at +6, SAVE_NONVOL(RBX=3, slot 2) at +5
    static const uint8_t kUnwindFind[8] = {0x01, 0x06, 0x01, 0x00, 0x06, 0x50, 0x00, 0x00};
    static const uint8_t kUnwindEqRange[8] = {0x01, 0x05, 0x02, 0x00, 0x05, 0x34, 0x03, 0x00};
    static const uint8_t kUnwindEraseRange[12] = {0x01, 0x0A, 0x04, 0x00, 0x0A, 0x54, 0x02, 0x00, 0x05, 0x34, 0x01, 0x00};
    static const uint8_t kUnwindEraseIter[12] = {0x01, 0x06, 0x03, 0x00, 0x06, 0x70, 0x05, 0x34, 0x02, 0x00, 0x00, 0x00};

    DetourSpec mapDetours[4] = {
        {d.stdMapFind, kStdMapFindPatchLen, reinterpret_cast<const void*>(&StdMapFindHook), kUnwindFind, sizeof kUnwindFind, nullptr, nullptr, nullptr},
        {d.stdMapEqRange, kStdMapEqRangePatchLen, reinterpret_cast<const void*>(&StdMapEqRangeHook), kUnwindEqRange, sizeof kUnwindEqRange, nullptr, nullptr, nullptr},
        {d.stdMapEraseRange, kStdMapEraseRangePatchLen, reinterpret_cast<const void*>(&StdMapEraseRangeHook), kUnwindEraseRange, sizeof kUnwindEraseRange, nullptr, nullptr, nullptr},
        {d.stdMapEraseIter, kStdMapEraseIterPatchLen, reinterpret_cast<const void*>(&StdMapEraseIterHook), kUnwindEraseIter, sizeof kUnwindEraseIter, nullptr, nullptr, nullptr},
    };
    for (DetourSpec& s : mapDetours) {
        s.thunk = allocChunk(14);
        EmitAbsJump(s.thunk, s.hook);
        s.tramp = allocChunk(s.patchLen + 14);
        memcpy(s.tramp, s.fn, s.patchLen);
        EmitAbsJump(s.tramp + s.patchLen, s.fn + s.patchLen);
        s.unwindMem = allocChunk(s.unwindLen);
        memcpy(s.unwindMem, s.unwindBytes, s.unwindLen);
    }

    auto* const funcTable = reinterpret_cast<RUNTIME_FUNCTION*>(allocChunk(4 * sizeof(RUNTIME_FUNCTION)));
    for (size_t i = 0; i < 4; ++i) {
        funcTable[i].BeginAddress = static_cast<DWORD>(mapDetours[i].tramp - page);
        funcTable[i].EndAddress = static_cast<DWORD>((mapDetours[i].tramp - page) + mapDetours[i].patchLen + 14);
        funcTable[i].UnwindData = static_cast<DWORD>(mapDetours[i].unwindMem - page);
    }

    // Check rel32 reach for all 6 code sites before committing any write.
    auto relOk = [](const uint8_t* from, const uint8_t* to) {
        const int64_t r = to - (from + 5);
        return r == static_cast<int32_t>(r);
    };
    if (!relOk(d.findSession, findThunk) || !relOk(d.destroyAndRemove, destroyThunk)) {
        FreeOwnCode(page);
        return false;
    }
    for (const DetourSpec& s : mapDetours)
        if (!relOk(s.fn, s.thunk)) { FreeOwnCode(page); return false; }

    if (!rollback::SealExecMemoryOrFree(page, 4096, "flowguard")) return false;

    // Prepare and snapshot ALL code + pointer sites BEFORE registering unwind or writing a single byte.
    rollback::PatchSite sites[11]{};
    size_t nSites = 0;
    auto addJump = [&](uint8_t* fn, size_t len, const uint8_t* thunk) -> bool {
        uint8_t jmp[16]{};
        jmp[0] = 0xE9;
        const int32_t rel = static_cast<int32_t>(thunk - (fn + 5));
        memcpy(jmp + 1, &rel, 4);
        for (size_t i = 5; i < len; ++i) jmp[i] = 0x90;
        sites[nSites++] = rollback::PatchSite::MakeCode(fn, jmp, len);
        return sites[nSites - 1].snapshotOk;
    };
    auto addSlot = [&](void** slot, void* val) -> bool {
        sites[nSites++] = rollback::PatchSite::MakePointer(slot, val);
        return sites[nSites - 1].snapshotOk;
    };

    const bool hookRun = (d.runSlot && d.runSession && *d.runSlot == d.runSession);
    if (!addJump(d.findSession, kFindSessionPatchLen, findThunk) ||
        !addJump(d.destroyAndRemove, kDestroyRemovePatchLen, destroyThunk) ||
        !addJump(mapDetours[0].fn, mapDetours[0].patchLen, mapDetours[0].thunk) ||
        !addJump(mapDetours[1].fn, mapDetours[1].patchLen, mapDetours[1].thunk) ||
        !addJump(mapDetours[2].fn, mapDetours[2].patchLen, mapDetours[2].thunk) ||
        !addJump(mapDetours[3].fn, mapDetours[3].patchLen, mapDetours[3].thunk) ||
        !addSlot(d.isOpenSlot, reinterpret_cast<void*>(&IsSessionOpenHook)) ||
        !addSlot(d.cancelSlot, reinterpret_cast<void*>(&CancelOneCommandHook)) ||
        !addSlot(d.drainSlot, reinterpret_cast<void*>(&DrainAndDestroyHook)) ||
        !addSlot(d.getOrAssignSlot, reinterpret_cast<void*>(&GetOrAssignKeyHook)) ||
        (hookRun && !addSlot(d.runSlot, reinterpret_cast<void*>(&RunSessionFallbackHook)))) {
        FreeOwnCode(page);
        return false;
    }

    g_origDrain = reinterpret_cast<DrainFn>(*d.drainSlot);
    g_origGetOrAssign = reinterpret_cast<GetOrAssignFn>(*d.getOrAssignSlot);
    g_tmapRemove = reinterpret_cast<TMapRemoveFn>(d.tmapRemove);
    g_origMapFind = reinterpret_cast<StdMapFindFn>(mapDetours[0].tramp);
    g_origMapEqRange = reinterpret_cast<StdMapEqRangeFn>(mapDetours[1].tramp);
    g_origMapEraseRange = reinterpret_cast<StdMapEraseRangeFn>(mapDetours[2].tramp);
    g_origMapEraseIter = reinterpret_cast<StdMapEraseIterFn>(mapDetours[3].tramp);
    if (hookRun) g_origRun = reinterpret_cast<RunSessionFn>(*d.runSlot);

    const rollback::RollbackOutcome outcome = PatchFlowSessionSites(
        std::span<const rollback::PatchSite>(sites, nSites), page, funcTable, 4,
        liveExposed, rollback::RollbackOps{}, nullptr);
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_origDrain = nullptr;
            g_origGetOrAssign = nullptr;
            g_tmapRemove = nullptr;
            g_origMapFind = nullptr;
            g_origMapEqRange = nullptr;
            g_origMapEraseRange = nullptr;
            g_origMapEraseIter = nullptr;
            if (hookRun) g_origRun = nullptr;
        }
        return false;
    }

    g_installed.store(true, std::memory_order_release);
    return true;
}

}  // namespace

bool FlowSessionGuardDiscover(const GameModule& game, FlowSessionGuardInfo* out, const char** missing)
{
    FlowSessionGuardInfo d{};
    auto fail = [&](const char* what) {
        if (missing && !*missing) *missing = what;
        return false;
    };
    auto one = [&](const char* pat, const char* what) -> uint8_t* {
        const auto hits = FindAll(game.text, ParsePattern(pat));
        if (hits.size() != 1) {
            fail(what);
            return nullptr;
        }
        return hits[0];
    };
    auto uniqueSlot = [&](const void* target, const char* what) -> void** {
        void** found = nullptr;
        int hits = 0;
        const uintptr_t want = reinterpret_cast<uintptr_t>(target);
        for (uint8_t* p = game.rdata.begin; p + 8 <= game.rdata.end; p += 8) {
            if (*reinterpret_cast<const uintptr_t*>(p) == want) {
                found = reinterpret_cast<void**>(p);
                ++hits;
            }
        }
        if (hits != 1) {
            fail(what);
            return nullptr;
        }
        return found;
    };

    d.findSession = one(kFindSession, "FindSession (0x4593930)");
    d.destroyAndRemove = one(kDestroyAndRemove, "DestroyAndRemove (0x4596C30)");
    d.isOpen = one(kIsSessionOpen, "FlowManager::IsSessionOpen (0x4596560)");
    d.cancelCmd = one(kCancelOneCmd, "FlowManager::CancelOneCommand (0x4597A20)");
    d.stdMapFind = one(kStdMapFind, "NameMap std::map::find (0x489FA30)");
    d.stdMapEqRange = one(kStdMapEqRange, "NameMap std::map::equal_range (0x458C0D0)");
    d.stdMapEraseRange = one(kStdMapEraseRange, "NameMap std::map::erase(range) (0x4597B50)");
    d.stdMapEraseIter = one(kStdMapEraseIter, "NameMap std::map::erase(iter) (0x489F9B0)");
    if (!d.findSession || !d.destroyAndRemove || !d.isOpen || !d.cancelCmd || !d.stdMapFind || !d.stdMapEqRange ||
        !d.stdMapEraseRange || !d.stdMapEraseIter)
        return false;

    if (!game.text.Contains(d.destroyAndRemove + kDestroyTmapCallOff + 5) ||
        !MatchesAt(d.destroyAndRemove + kDestroyDtorOff, ParsePattern(kDestroyDtorBytes)) ||
        !MatchesAt(d.destroyAndRemove + kDestroyTmapRemOff, ParsePattern(kDestroyTmapRemBytes)))
        return fail("DestroyAndRemove dtor / TMap::Remove body");
    d.tmapRemove = RipTarget(d.destroyAndRemove + kDestroyTmapCallOff, 1, 5);
    if (!game.text.Contains(d.tmapRemove))
        return fail("DestroyAndRemove TMap::Remove target out of text");

    if (RipTarget(d.isOpen + kIsOpenFindCall, 1, 5) != d.findSession) return fail("IsSessionOpen -> FindSession target");
    if (RipTarget(d.cancelCmd + kCancelFindCall, 1, 5) != d.findSession) return fail("CancelOneCommand -> FindSession target");

    d.isOpenSlot = uniqueSlot(d.isOpen, "FlowManager vtable +0x40 (IsSessionOpen)");
    if (!d.isOpenSlot) return false;
    d.cancelSlot = d.isOpenSlot + 16;       // +0xC0 = +0x40 + 0x80
    d.drainSlot = d.isOpenSlot - 7;         // +0x08 = +0x40 - 0x38
    d.getOrAssignSlot = d.isOpenSlot + 3;   // +0x58 = +0x40 + 0x18
    d.runSlot = d.isOpenSlot + 6;           // +0x70 = +0x40 + 0x30
    if (!game.rdata.Contains(d.drainSlot) || !game.rdata.Contains(d.cancelSlot))
        return fail("FlowManager vtable bounds");
    if (*d.cancelSlot != d.cancelCmd) return fail("FlowManager vtable +0xC0 mismatch");

    d.drain = static_cast<uint8_t*>(*d.drainSlot);
    d.getOrAssign = static_cast<uint8_t*>(*d.getOrAssignSlot);
    if (!game.text.Contains(d.drain) || !MatchesAt(d.drain, ParsePattern(kDrainPrologue)))
        return fail("FlowManager::DrainAndDestroy prologue");
    if (RipTarget(d.drain + kDrainFindCall, 1, 5) != d.findSession)
        return fail("DrainAndDestroy -> FindSession target");
    if (!game.text.Contains(d.getOrAssign) || !MatchesAt(d.getOrAssign, ParsePattern(kGetOrAssignPrologue)))
        return fail("FlowManager::GetOrAssignKey prologue");

    // RunSession slot may already be replaced by NpcCreationPacing; only record original if untouched.
    if (game.text.Contains(*d.runSlot) && MatchesAt(static_cast<uint8_t*>(*d.runSlot), ParsePattern(kRunSessionHead)))
        d.runSession = static_cast<uint8_t*>(*d.runSlot);

    if (out) *out = d;
    return true;
}

bool InstallFlowSessionGuard(bool beforeGameCode)
{
    if (!beforeGameCode) {
        Log("[flowguard] FlowSessionGuard: start-up only (loaded late here), not installed");
        return false;
    }
    FlowSessionGuardInfo d{};
    const char* missing = nullptr;
    if (!FlowSessionGuardDiscover(Game(), &d, &missing)) {
        Log("[flowguard] FlowSessionGuard: game code not recognised (%s): off", missing ? missing : "?");
        return false;
    }
    if (!InstallPatches(d, /*liveExposed=*/!beforeGameCode)) {
        Log("[flowguard] FlowSessionGuard: patch failed: off");
        return false;
    }
    const auto& g = Game();
    Log("[flowguard] FlowSessionGuard installed: FindSession=exe+0x%X, DestroyAndRemove=exe+0x%X (TMapRemove=0x%X), "
        "IsSessionOpen=vt+0x40 (exe+0x%X), CancelOneCommand=vt+0xC0 (exe+0x%X), DrainAndDestroy=vt+0x08 (exe+0x%X), "
        "GetOrAssignKey=vt+0x58 (exe+0x%X), NameMap helpers=(0x%X,0x%X,0x%X,0x%X)",
        RvaOf(g, d.findSession), RvaOf(g, d.destroyAndRemove), RvaOf(g, d.tmapRemove), RvaOf(g, d.isOpen),
        RvaOf(g, d.cancelCmd), RvaOf(g, d.drain), RvaOf(g, d.getOrAssign),
        RvaOf(g, d.stdMapFind), RvaOf(g, d.stdMapEqRange), RvaOf(g, d.stdMapEraseRange), RvaOf(g, d.stdMapEraseIter));
    return true;
}

bool FlowSessionGuardInstalled()
{
    return g_installed.load(std::memory_order_acquire);
}

uint8_t FlowSessionGuardRunPinned(void* manager, int32_t key, uint8_t (*runFn)(void*, int32_t))
{
    if (!g_installed.load(std::memory_order_acquire)) return runFn ? runFn(manager, key) : 4;
    return RunSessionPinnedCore(manager, key, runFn);
}

void LogFlowSessionGuardStats()
{
    if (!g_installed.load(std::memory_order_acquire)) return;
    const uint64_t f = g_findMiss.load(std::memory_order_relaxed);
    const uint64_t io = g_isOpenMiss.load(std::memory_order_relaxed);
    const uint64_t cc = g_cancelMiss.load(std::memory_order_relaxed);
    const uint64_t dr = g_drainMiss.load(std::memory_order_relaxed);
    const uint64_t rn = g_runMiss.load(std::memory_order_relaxed);
    const uint64_t dm = g_destroyMiss.load(std::memory_order_relaxed);
    const uint64_t dd = g_deferredDestroys.load(std::memory_order_relaxed);
    const uint64_t se = g_staleEraseSkipped.load(std::memory_order_relaxed);
    const uint64_t total = f + io + cc + dr + rn + dm + dd + se;
    if (total == g_loggedTotal) return;
    g_loggedTotal = total;
    Log("[flowguard] guards fired: total=%llu (IsSessionOpen=%llu, CancelOneCommand=%llu, "
        "DrainAndDestroy=%llu, RunSession=%llu, DestroyMiss=%llu, DeferredDestroy=%llu, StaleEraseSkip=%llu, FindSession=%llu)",
        static_cast<unsigned long long>(total), static_cast<unsigned long long>(io), static_cast<unsigned long long>(cc),
        static_cast<unsigned long long>(dr), static_cast<unsigned long long>(rn), static_cast<unsigned long long>(dm),
        static_cast<unsigned long long>(dd), static_cast<unsigned long long>(se), static_cast<unsigned long long>(f));
}

#ifdef OPF_SELFTEST
// ---- self-test helpers ----

void* FlowSessionGuardTestFind(uint8_t* sessionMap, int32_t key)
{
    return SafeFindSessionHook(sessionMap, key);
}

uint8_t FlowSessionGuardTestIsOpen(void* manager, int32_t key)
{
    return IsSessionOpenHook(manager, key);
}

uint8_t FlowSessionGuardTestCancel(void* manager, int32_t key)
{
    return CancelOneCommandHook(manager, key);
}

void FlowSessionGuardTestDrain(void* manager, int32_t key, void (*fakeOrigDrain)(void*, int32_t))
{
    const DrainFn prev = g_origDrain;
    g_origDrain = fakeOrigDrain;
    DrainAndDestroyHook(manager, key);
    g_origDrain = prev;
}

void FlowSessionGuardTestDestroyAndRemove(uint8_t* sessionMap, int32_t key, void (*fakeTmapRemove)(uint8_t*, int32_t))
{
    const TMapRemoveFn prev = g_tmapRemove;
    g_tmapRemove = fakeTmapRemove;
    SafeDestroyAndRemoveHook(sessionMap, key);
    g_tmapRemove = prev;
}

uint8_t FlowSessionGuardTestRunPinned(void* manager, int32_t key, uint8_t (*fakeRun)(void*, int32_t))
{
    return RunSessionPinnedCore(manager, key, fakeRun);
}

void* FlowSessionGuardTestStdMapFind(void* map, void* outIter, const void* keyStr,
                                     void* (*fakeOrigFind)(void*, void*, const void*))
{
    const StdMapFindFn prev = g_origMapFind;
    g_origMapFind = fakeOrigFind;
    void* const r = StdMapFindHook(map, outIter, keyStr);
    g_origMapFind = prev;
    return r;
}

void* FlowSessionGuardTestStdMapEraseIter(void* map, void* node,
                                          void* (*fakeOrigFind)(void*, void*, const void*),
                                          void* (*fakeOrigErase)(void*, void*))
{
    const StdMapFindFn prevF = g_origMapFind;
    const StdMapEraseIterFn prevE = g_origMapEraseIter;
    g_origMapFind = fakeOrigFind;
    g_origMapEraseIter = fakeOrigErase;
    void* const r = StdMapEraseIterHook(map, node);
    g_origMapFind = prevF;
    g_origMapEraseIter = prevE;
    return r;
}

void* FlowSessionGuardTestStdMapEqRange(void* map, void* outPair, const void* keyStr)
{
    return StdMapEqRangeHook(map, outPair, keyStr);
}

uint64_t FlowSessionGuardTestStdMapEraseRange(void* map, void* pair,
                                              void* (*fakeOrigEqRange)(void*, void*, const void*),
                                              uint64_t (*fakeOrigEraseRange)(void*, void*))
{
    const StdMapEqRangeFn prevEq = g_origMapEqRange;
    const StdMapEraseRangeFn prevEr = g_origMapEraseRange;
    g_origMapEqRange = fakeOrigEqRange;
    g_origMapEraseRange = fakeOrigEraseRange;
    const uint64_t r = StdMapEraseRangeHook(map, pair);
    g_origMapEqRange = prevEq;
    g_origMapEraseRange = prevEr;
    return r;
}

rollback::RollbackOutcome FlowSessionGuardTestRollback(std::span<const rollback::PatchSite> sites,
                                                       uint8_t* page, PRUNTIME_FUNCTION funcTable, DWORD tableCount,
                                                       bool liveExposed, const rollback::RollbackOps& ops,
                                                       bool* unwindAddFailed, bool* originalsKept)
{
    const DrainFn prevDrain = g_origDrain;
    const GetOrAssignFn prevGet = g_origGetOrAssign;
    const StdMapFindFn prevFind = g_origMapFind;
    g_origDrain = reinterpret_cast<DrainFn>(uintptr_t{0x1110});
    g_origGetOrAssign = reinterpret_cast<GetOrAssignFn>(uintptr_t{0x2220});
    g_origMapFind = reinterpret_cast<StdMapFindFn>(uintptr_t{0x3330});
    const rollback::RollbackOutcome out = PatchFlowSessionSites(sites, page, funcTable, tableCount, liveExposed, ops, unwindAddFailed);
    if (!out.applied && out.canClearOriginals) {
        g_origDrain = nullptr;
        g_origGetOrAssign = nullptr;
        g_origMapFind = nullptr;
    }
    if (originalsKept) *originalsKept = (g_origDrain != nullptr && g_origGetOrAssign != nullptr && g_origMapFind != nullptr);
    g_origDrain = prevDrain;
    g_origGetOrAssign = prevGet;
    g_origMapFind = prevFind;
    return out;
}
#endif  // OPF_SELFTEST

}  // namespace opf
