// VtLockedIoPriority: eliminates the 11-31 ms RenderThread Virtual Texture stall in
// FVirtualTextureSystem::WaitForTasks -> SubmitRequestsFromLocalList -> FUploadingVirtualTexture::ReadData
// caused by a three-stage UE 5.3 IoStore priority inversion and decompression starvation:
//
//   1. Startup CVar default fix (Engine.ini still wins):
//      - r.VT.IOPriority_HighPagePri (stock 2 = AIOP_BelowNormal -> IoDispatcherPriority -1, strictly below
//        ZenLoader background package streaming >= 0) raised to 5 (AIOP_CriticalPath -> 0x7FFFFFFF).
//        Normal async VT pages (r.VT.IOPriority_NormalPagePri = 1 = AIOP_Low) remain untouched.
//      - s.IoDispatcherBufferMemoryMB (stock 8 MiB = 32 x 256 KiB buffers) scaled conservatively to physical
//        RAM (16 / 24 / 32 MiB CPU RAM; zero VRAM cost).
//      - s.IoDispatcherDecompressionWorkerCount (stock 4 decompression contexts) scaled conservatively to
//        clamp(UsableLogicalProcessors() / 2, 4, 8) so streaming bursts do not stall behind 4 contexts.
//
//   2. Priority-aware decompression queue in FFileIoStore::GetCompletedRequests:
//      - CompletedCompressedBlocks is drained strictly FIFO regardless of request priority. Right after the
//        unconditional LeaveCriticalSection(CompletedDecompressionBlocksLock) and before the dispatch loop
//        loads CompletedCompressedBlocks.Head, stably partitions CompletedCompressedBlocks in-place (O(N),
//        0 allocations, zero writes when already ordered) so blocks carrying any high-priority request
//        (Priority >= IoDispatcherPriority_High, 0x3FFFFFFF) claim free decompression contexts first.
//
//   3. High-priority ScatterBlock task dispatch in FFileIoStore::GetCompletedRequests:
//      - Stock TGraphTask<ScatterBlock>::Setup always routes decompression tasks through
//        TaskGraph.TaskPriorities.IoDispatcherAsyncTasks (BackgroundThreadPriority), causing RenderThread-
//        blocking VT tiles to queue behind NavMesh / package decompressions on congested background workers
//        while foreground workers sit idle. For blocks with MaxScatterPriority >= 0x3FFFFFFF (and null
//        prerequisites + bUnlock), dispatches on AnyHiPriThreadHiPriTask (0x5FF, or 0x1FF if HiPri threads
//        are disabled), leaving normal background streaming blocks on stock BackgroundThreadPriority.
//
// Pure UE 5.3 engine fix: zero visual compromises (r.VT.SyncProduceLockedTiles stays 1), zero VRAM cost,
// zero hardcoded addresses, .pdata-unwind-safe call-site redirects.
#include "common.h"
#include "rollback_safe.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <cwchar>

namespace opf {
namespace {

constexpr int32_t kStockVtHighPagePri = 2;       // AIOP_BelowNormal -> IoDispatcherPriority -1
constexpr int32_t kTargetVtHighPagePri = 5;      // AIOP_CriticalPath -> IoDispatcherPriority_Max (0x7FFFFFFF)
constexpr int32_t kStockIoBufferMemoryMB = 8;    // 32 x 256 KiB CPU buffers
constexpr int32_t kStockIoDecompWorkers = 4;     // 4 decompression contexts

constexpr int32_t kIoDispatcherPriorityHigh = 0x3FFFFFFF;
constexpr int32_t kAnyHiPriThreadHiPriTask = 0x5FF;    // ENamedThreads::HighThreadPriority | HighTaskPriority | AnyThread
constexpr int32_t kAnyNormalThreadHiPriTask = 0x1FF;   // ENamedThreads::NormalThreadPriority | HighTaskPriority | AnyThread
constexpr int kMaxCompletedListWalk = 4096;
constexpr int32_t kMaxScatterEntries = 4096;

using LeaveCsFn = void(WINAPI*)(LPCRITICAL_SECTION);
using ScatterSetupFn = void (*)(uint8_t* task, const void* prereqs, int32_t currentThread, bool bUnlock);
using GetTaskGraphFn = void* (*)();
using QueueTaskFn = void (*)(void* taskGraph, void* task, bool bWakeUpWorker, int32_t threadToExecuteOn, int32_t currentThreadIfKnown);

struct DiscoveredSites {
    int32_t* vtHighPagePriVar = nullptr;
    int32_t* ioBufferMemoryVar = nullptr;
    int32_t* ioDecompWorkersVar = nullptr;

    uint8_t* leaveCsCall = nullptr;       // 6-byte FF 15 disp32 in FFileIoStore::GetCompletedRequests
    void* const* leaveCsIatSlot = nullptr;
    uint8_t* setupCall1 = nullptr;        // 5-byte E8 rel32 (with non-null Subsequents branch)
    uint8_t* setupCall2 = nullptr;        // 5-byte E8 rel32 (null Subsequents branch)
    uint8_t* setupFn = nullptr;           // TGraphTask<ScatterBlock>::Setup
    uint8_t* getTaskGraphFn = nullptr;    // FTaskGraphInterface::Get
    const int32_t* useHiPriThreads = nullptr;

    uint32_t csOff = 0;                   // CompletedDecompressionBlocks critical section offset from IIoStoreBackend* (rsi)
    uint32_t headOff = 0;                 // CompletedCompressedBlocks.Head offset from rsi
    uint32_t tailOff = 0;                 // CompletedCompressedBlocks.Tail offset from rsi
    uint32_t scatterInlineOff = 0;        // FFileIoStoreCompressedBlock::ScatterList inline data (+0x58)
    uint32_t scatterHeapOff = 0;          // FFileIoStoreCompressedBlock::ScatterList secondary data (+0x98)
    uint32_t scatterNumOff = 0;           // FFileIoStoreCompressedBlock::ScatterList ArrayNum (+0xA0)
    uint32_t scatterSizeOff = 0;          // FFileIoStoreBlockScatter::Size (+0x18; 0 = cancelled entry, Request may be dangling!)
    uint32_t blockCancelledOff = 0;       // FFileIoStoreCompressedBlock::bCancelled (+0xE8)
    uint32_t blockFailedOff = 0;          // FFileIoStoreCompressedBlock::bFailed (+0xE9)
    uint32_t reqPriOff = 0;               // FFileIoStoreIoRequest::Priority (+0x30)
    uint32_t taskThreadOff = 0;           // TGraphTask::ThreadToExecuteOn (+0x48)
    uint32_t taskPrereqCountOff = 0;      // TGraphTask::NumberOfPrerequititesOutstanding (+0x4C)
    uint32_t taskBlockOff = 0;            // TGraphTask<ScatterBlock>::CompressedBlock (+0x58)
    uint32_t taskLockedOff = 0;           // TGraphTask::bLocked (+0x60)
};

DiscoveredSites g_sites{};
LeaveCsFn g_leaveCsFallback = &::LeaveCriticalSection;
ScatterSetupFn g_origSetup = nullptr;
GetTaskGraphFn g_getTaskGraph = nullptr;
const int32_t* g_useHiPriThreads = nullptr;

std::atomic<bool> g_hooksInstalled{false};
std::atomic<uint64_t> g_promotedBlocks{0};
std::atomic<uint64_t> g_hiPriScatters{0};
std::atomic<uint64_t> g_normalScatters{0};
uint64_t g_lastLoggedPromoted = 0;
uint64_t g_lastLoggedHiPri = 0;
int32_t g_setVtHighPri = 0;
int32_t g_setIoBufMB = 0;
int32_t g_setIoDecomp = 0;
bool g_cvarLiveLogged = false;

int FindWideAll(const Section& s, const wchar_t* text, const uint8_t** out, int max)
{
    const size_t n = (wcslen(text) + 1) * sizeof(wchar_t);
    int found = 0;
    for (const uint8_t* p = s.begin; p + n <= s.end && found < max; p += 2)
        if (memcmp(p, text, n) == 0) out[found++] = p;
    return found;
}

// UE 5.3 FAutoConsoleVariableRef int32 registration shape:
//   lea r8, [var]         (4C 8D 05 disp32)
//   lea rdx, [name]       (48 8D 15 disp32)
uint8_t* FindInt32CvarRef(const GameModule& game, const wchar_t* name, const char** why)
{
    const uint8_t* names[4] = {};
    const int nNames = FindWideAll(game.rdata, name, names, 4);
    if (!nNames) { *why = "CVar name not found in .rdata"; return nullptr; }
    const Pattern reg = ParsePattern("4C 8D 05 ?? ?? ?? ?? 48 8D 15");
    uint8_t* var = nullptr;
    int regs = 0;
    for (uint8_t* p = game.text.begin + 7; p + 7 <= game.text.end; ++p) {
        if (p[0] != 0x48 || p[1] != 0x8D || p[2] != 0x15) continue;
        const uint8_t* const t = RipTarget(p, 3, 7);
        bool isName = false;
        for (int i = 0; i < nNames; ++i) isName = isName || t == names[i];
        if (!isName) continue;
        ++regs;
        if (MatchesAt(p - 7, reg)) var = RipTarget(p - 7, 3, 7);
    }
    if (regs != 1 || !var || !game.data.Contains(var)) {
        *why = "CVar registration not unique or var outside .data";
        return nullptr;
    }
    return var;
}

int CountInt32Reads(const GameModule& game, const uint8_t* var)
{
    int reads = 0;
    for (const uint8_t* p = game.text.begin; p + 7 <= game.text.end; ++p) {
        const uint8_t* q = p;
        if ((*q & 0xF0) == 0x40) ++q;
        if (q + 6 <= game.text.end && (q[0] == 0x8B || q[0] == 0x63 || q[0] == 0x39 || q[0] == 0x3B) && (q[1] & 0xC7) == 0x05) {
            int32_t rel;
            memcpy(&rel, q + 2, 4);
            if (q + 6 + rel == var) ++reads;
        }
    }
    return reads;
}

uint32_t ReadU32(const uint8_t* p)
{
    uint32_t v = 0;
    memcpy(&v, p, sizeof v);
    return v;
}

bool DiscoverCvars(const GameModule& game, DiscoveredSites* out, const char** why)
{
    uint8_t* const vtHigh = FindInt32CvarRef(game, L"r.VT.IOPriority_HighPagePri", why);
    if (!vtHigh) return false;
    if (CountInt32Reads(game, vtHigh) < 1) { *why = "no code read of r.VT.IOPriority_HighPagePri"; return false; }

    // Verify FIoStoreAsyncReadFileHandle::ReadRequest maps AIOP_High -> 0x3FFFFFFF and AIOP_CriticalPath -> 0x7FFFFFFF.
    const Pattern aiopMap = ParsePattern("C7 84 24 ?? 00 00 00 FF FF FF 3F C7 84 24 ?? 00 00 00 FF FF FF 7F");
    if (FindAll(game.text, aiopMap).empty()) {
        *why = "AIOP_CriticalPath -> 0x7FFFFFFF table not found";
        return false;
    }

    uint8_t* const bufMB = FindInt32CvarRef(game, L"s.IoDispatcherBufferMemoryMB", why);
    if (!bufMB) return false;
    uint8_t* const decomp = FindInt32CvarRef(game, L"s.IoDispatcherDecompressionWorkerCount", why);
    if (!decomp) return false;
    if (decomp != bufMB + 4) {
        *why = "s.IoDispatcherBufferMemoryMB and s.IoDispatcherDecompressionWorkerCount not adjacent";
        return false;
    }
    if (CountInt32Reads(game, bufMB) < 1 || CountInt32Reads(game, decomp) < 1) {
        *why = "no code reads of IoDispatcher startup CVars";
        return false;
    }

    out->vtHighPagePriVar = reinterpret_cast<int32_t*>(vtHigh);
    out->ioBufferMemoryVar = reinterpret_cast<int32_t*>(bufMB);
    out->ioDecompWorkersVar = reinterpret_cast<int32_t*>(decomp);
    return true;
}

bool DiscoverIoStoreHooks(const GameModule& game, DiscoveredSites* out, const char** why)
{
    // 1. Locate LeaveCriticalSection in FFileIoStore::GetCompletedRequests:
    //   +0x00: 48 8D 9E <csOff>         lea rbx, [rsi + csOff]
    //   +0x07: 48 8B CB                 mov rcx, rbx
    //   +0x0A: FF 15 <EnterCS>          call [EnterCriticalSection]
    //   +0x10: 48 8B BE <doneOff>       mov rdi, [rsi + doneOff]
    //   +0x17: 4C 89 B6 <doneOff>       mov [rsi + doneOff], r14
    //   +0x1E: 48 85 DB                 test rbx, rbx
    //   +0x21: 74 09                    je +9
    //   +0x23: 48 8B CB                 mov rcx, rbx
    //   +0x26: FF 15 <LeaveCS>          call [LeaveCriticalSection]
    //   +0x2C: 4C 8D 7E F8              lea r15, [rsi - 8]
    const Pattern leavePat = ParsePattern(
        "48 8D 9E ?? ?? 00 00 48 8B CB FF 15 ?? ?? ?? ?? "
        "48 8B BE ?? ?? 00 00 4C 89 B6 ?? ?? 00 00 "
        "48 85 DB 74 09 48 8B CB FF 15 ?? ?? ?? ?? 4C 8D 7E F8");
    const auto leaveHits = FindAll(game.text, leavePat);
    if (leaveHits.size() != 1) {
        *why = "GetCompletedRequests LeaveCriticalSection site not uniquely found";
        return false;
    }
    uint8_t* const leaveSeq = leaveHits[0];
    uint8_t* const leaveCall = leaveSeq + 0x26;
    void* const* const leaveIat = reinterpret_cast<void* const*>(RipTarget(leaveCall, 2, 6));
    void** const expectedIat = FindImportSlot(game.base, "KERNEL32.dll", "LeaveCriticalSection");
    if (!expectedIat || leaveIat != expectedIat) {
        *why = "LeaveCriticalSection IAT mismatch";
        return false;
    }
    const uint32_t csOff = ReadU32(leaveSeq + 3);

    // 2. Read CompletedCompressedBlocks.Head / Tail offsets from the tail-append sequence just before leaveSeq:
    //   48 8B 86 <tailOff> 48 85 C0 75 09 48 89 9E <headOff> EB 03 48 89 18 48 89 9E <tailOff>
    const Pattern appendPat = ParsePattern(
        "48 8B 86 ?? ?? 00 00 48 85 C0 75 09 48 89 9E ?? ?? 00 00 EB 03 48 89 18 48 89 9E ?? ?? 00 00");
    Section beforeLeave{leaveSeq > game.text.begin + 0x140 ? leaveSeq - 0x140 : game.text.begin, leaveSeq};
    const auto appendHits = FindAll(beforeLeave, appendPat);
    if (appendHits.size() != 1) {
        *why = "CompletedCompressedBlocks append sequence not uniquely found";
        return false;
    }
    const uint32_t tailOff = ReadU32(appendHits[0] + 3);
    const uint32_t headOff = ReadU32(appendHits[0] + 15);
    const uint32_t tailOff2 = ReadU32(appendHits[0] + 27);
    if (tailOff != tailOff2 || tailOff != headOff + 8) {
        *why = "CompletedCompressedBlocks head/tail offsets inconsistent";
        return false;
    }

    // Verify mov r14, [rsi + headOff] and bFailed/bCancelled checks right after leaveCall.
    Section afterLeave{leaveCall, (std::min)(leaveCall + 0x140, game.text.end)};
    const Pattern loadHeadPat = ParsePattern("4C 8B B6 ?? ?? 00 00");
    bool headLoadMatched = false;
    for (uint8_t* h : FindAll(afterLeave, loadHeadPat)) {
        if (ReadU32(h + 3) == headOff) { headLoadMatched = true; break; }
    }
    if (!headLoadMatched) {
        *why = "CompletedCompressedBlocks.Head load after LeaveCriticalSection not found";
        return false;
    }

    const Pattern flagsPat = ParsePattern("41 0F B6 86 ?? ?? 00 00 41 0A 86 ?? ?? 00 00");
    const auto flagHits = FindAll(afterLeave, flagsPat);
    if (flagHits.size() != 1) {
        *why = "CompressedBlock bFailed/bCancelled check not uniquely found";
        return false;
    }
    const uint32_t blockFailedOff = ReadU32(flagHits[0] + 4);
    const uint32_t blockCancelledOff = ReadU32(flagHits[0] + 11);

    // 3. Read ScatterList offsets (+0x58 inline, +0x98 heap, +0xA0 num, stride 0x20) in GetCompletedRequests loop:
    const Pattern scatterPat = ParsePattern(
        "49 8D 5E ?? 49 89 87 ?? ?? 00 00 49 89 8E ?? ?? 00 00 "
        "49 8B 86 ?? 00 00 00 49 63 BE ?? 00 00 00 48 85 C0 48 0F 45 D8 48 C1 E7 05");
    const auto scatterHits = FindAll(afterLeave, scatterPat);
    if (scatterHits.size() != 1) {
        *why = "ScatterList loop not uniquely found in GetCompletedRequests";
        return false;
    }
    const uint32_t scatterInlineOff = scatterHits[0][3];
    const uint32_t scatterHeapOff = scatterHits[0][21];
    const uint32_t scatterNumOff = scatterHits[0][28];
    if (scatterHeapOff != scatterInlineOff + 0x40 || scatterNumOff != scatterHeapOff + 8) {
        *why = "ScatterList inline/heap/num layout unexpected";
        return false;
    }

    // Read FFileIoStoreBlockScatter::Size offset (+0x18) from the live ScatterList loop right after scatterHits[0]:
    //   48 83 7B <sizeOff> 00  cmp qword ptr [rbx + sizeOff], 0
    //   74 ??                  je  skip_cancelled_entry
    //   48 8B 13               mov rdx, qword ptr [rbx]
    // Partial-block cancellation sets Size=0 while leaving Request (+0x00) dangling; checking Size != 0 is mandatory.
    Section scatterLoop{scatterHits[0], (std::min)(scatterHits[0] + 0x60, game.text.end)};
    const Pattern scatterSizePat = ParsePattern("48 83 7B ?? 00 74 ?? 48 8B 13");
    const auto scatterSizeHits = FindAll(scatterLoop, scatterSizePat);
    if (scatterSizeHits.size() != 1) {
        *why = "FFileIoStoreBlockScatter::Size zero-check not uniquely found in GetCompletedRequests";
        return false;
    }
    const uint32_t scatterSizeOff = scatterSizeHits[0][3];
    if (scatterSizeOff < 8 || scatterSizeOff + 8 > 0x20) {
        *why = "FFileIoStoreBlockScatter::Size offset outside 0x20-byte scatter entry";
        return false;
    }

    // 4. Locate ScatterBlock task construction + both TGraphTask<ScatterBlock>::Setup calls in GetCompletedRequests:
    const Pattern taskPat = ParsePattern(
        "48 C7 41 38 00 00 00 00 C7 41 ?? FF 00 00 00 48 89 01 "
        "C7 41 ?? 01 00 00 00 C6 41 ?? 00 48 C7 41 68 00 00 00 00");
    Section taskSearch{leaveCall, (std::min)(leaveCall + 0x400, game.text.end)};
    const auto taskHits = FindAll(taskSearch, taskPat);
    if (taskHits.size() != 1) {
        *why = "ScatterBlock TGraphTask construction not uniquely found";
        return false;
    }
    uint8_t* const taskSeq = taskHits[0];
    const uint32_t taskThreadOff = taskSeq[10];
    const uint32_t taskPrereqCountOff = taskSeq[20];
    const uint32_t taskLockedOff = taskSeq[27];

    // Verify mov [rcx + taskBlockOff], r14 (4C 89 71 disp8) and the two xor edx, edx; call Setup (33 D2 E8 rel32) sites.
    Section callsSearch{taskSeq, (std::min)(taskSeq + 0xA0, game.text.end)};
    const Pattern storeBlockPat = ParsePattern("4C 89 71 ??");
    const auto blockStoreHits = FindAll(callsSearch, storeBlockPat);
    if (blockStoreHits.size() != 1) {
        *why = "ScatterBlock Task->CompressedBlock store not uniquely found";
        return false;
    }
    const uint32_t taskBlockOff = blockStoreHits[0][3];

    const Pattern setupCallPat = ParsePattern("33 D2 E8 ?? ?? ?? ??");
    const auto setupCallHits = FindAll(callsSearch, setupCallPat);
    if (setupCallHits.size() != 2) {
        *why = "expected exactly 2 TGraphTask<ScatterBlock>::Setup calls";
        return false;
    }
    uint8_t* const setupCall1 = setupCallHits[0] + 2;
    uint8_t* const setupCall2 = setupCallHits[1] + 2;
    uint8_t* const setupFn1 = RipTarget(setupCall1, 1, 5);
    uint8_t* const setupFn2 = RipTarget(setupCall2, 1, 5);
    if (setupFn1 != setupFn2 || !game.text.Contains(setupFn1)) {
        *why = "Setup call targets disagree or outside .text";
        return false;
    }

    // 5. Inspect TGraphTask<ScatterBlock>::Setup to locate FTaskGraphInterface::Get and GUseHiPriThreads:
    Section setupBody{setupFn1, (std::min)(setupFn1 + 0x280, game.text.end)};
    const Pattern queuePat = ParsePattern("F0 0F C1 47 ?? 4C 8B 7C 24 78 3B C1 75 1C E8 ?? ?? ?? ?? 44 8B 4F ?? 41 B0 01 48 8B D7");
    const auto queueHits = FindAll(setupBody, queuePat);
    if (queueHits.size() != 1) {
        *why = "FTaskGraphInterface::Get / QueueTask sequence not uniquely found in Setup";
        return false;
    }
    if (queueHits[0][4] != taskPrereqCountOff || queueHits[0][22] != taskThreadOff) {
        *why = "Setup task field offsets mismatch construction site";
        return false;
    }
    uint8_t* const getTaskGraphFn = RipTarget(queueHits[0] + 14, 1, 5);
    if (!game.text.Contains(getTaskGraphFn)) {
        *why = "FTaskGraphInterface::Get outside .text";
        return false;
    }

    // Locate GUseHiPriThreads inside Setup head: 41 81 FA 00 04 00 00 75 ?? 83 3D <disp32> 00
    Section setupHead{setupFn1, (std::min)(setupFn1 + 0x80, game.text.end)};
    const Pattern hiPriPat = ParsePattern("41 81 FA 00 04 00 00 75 ?? 83 3D ?? ?? ?? ?? 00");
    const auto hiPriHits = FindAll(setupHead, hiPriPat);
    if (hiPriHits.size() != 1) {
        *why = "GUseHiPriThreads check not uniquely found in Setup";
        return false;
    }
    uint8_t* const useHiPriThreads = RipTarget(hiPriHits[0] + 9, 2, 7);
    if (!game.data.Contains(useHiPriThreads)) {
        *why = "GUseHiPriThreads outside .data";
        return false;
    }

    // 6. Verify FFileIoStoreIoRequest::Priority offset (+0x30) in FFileIoStore::Resolve:
    const Pattern priPat = ParsePattern("8B 84 24 ?? 00 00 00 89 43 ?? 4C 89 3B 4C 89 6B 10 4C 89 6B 18");
    const auto priHits = FindAll(game.text, priPat);
    if (priHits.size() != 1) {
        *why = "FFileIoStore::Resolve Priority store not uniquely found";
        return false;
    }
    const uint32_t reqPriOff = priHits[0][9];

    out->leaveCsCall = leaveCall;
    out->leaveCsIatSlot = leaveIat;
    out->setupCall1 = setupCall1;
    out->setupCall2 = setupCall2;
    out->setupFn = setupFn1;
    out->getTaskGraphFn = getTaskGraphFn;
    out->useHiPriThreads = reinterpret_cast<const int32_t*>(useHiPriThreads);
    out->csOff = csOff;
    out->headOff = headOff;
    out->tailOff = tailOff;
    out->scatterInlineOff = scatterInlineOff;
    out->scatterHeapOff = scatterHeapOff;
    out->scatterNumOff = scatterNumOff;
    out->scatterSizeOff = scatterSizeOff;
    out->blockCancelledOff = blockCancelledOff;
    out->blockFailedOff = blockFailedOff;
    out->reqPriOff = reqPriOff;
    out->taskThreadOff = taskThreadOff;
    out->taskPrereqCountOff = taskPrereqCountOff;
    out->taskBlockOff = taskBlockOff;
    out->taskLockedOff = taskLockedOff;
    return true;
}

void EmitAbsJumpStub(uint8_t* stub, const void* target)
{
    // FF 25 00 00 00 00 <uint64_t target>: 14-byte indirect tail jump, preserves RSP and all registers.
    stub[0] = 0xFF;
    stub[1] = 0x25;
    stub[2] = 0x00;
    stub[3] = 0x00;
    stub[4] = 0x00;
    stub[5] = 0x00;
    const uint64_t addr = reinterpret_cast<uint64_t>(target);
    memcpy(stub + 6, &addr, sizeof addr);
}

bool Rel32Fits(const uint8_t* fromNext, const uint8_t* to, int32_t* outRel)
{
    const intptr_t diff = to - fromNext;
    if (diff < INT32_MIN || diff > INT32_MAX) return false;
    *outRel = static_cast<int32_t>(diff);
    return true;
}

int32_t MaxScatterPriorityImpl(const uint8_t* block, uint32_t cancelledOff, uint32_t failedOff,
                               uint32_t inlineOff, uint32_t heapOff, uint32_t numOff,
                               uint32_t sizeOff, uint32_t reqPriOff)
{
    if (!block) return INT32_MIN;
    if (block[cancelledOff] || block[failedOff]) return INT32_MIN;
    int32_t count = 0;
    memcpy(&count, block + numOff, sizeof count);
    if (count <= 0 || count > kMaxScatterEntries) return INT32_MIN;
    const uint8_t* secondary = nullptr;
    memcpy(&secondary, block + heapOff, sizeof secondary);
    const uint8_t* const base = secondary ? secondary : (block + inlineOff);
    int32_t maxPri = INT32_MIN;
    for (int32_t i = 0; i < count; ++i) {
        const uint8_t* const entry = base + static_cast<size_t>(i) * 0x20u;
        // Partial-block cancel zeroes entry->Size (+0x18) while leaving entry->Request (+0x00) dangling.
        uint64_t entrySize = 0;
        memcpy(&entrySize, entry + sizeOff, sizeof entrySize);
        if (entrySize == 0) continue;
        const uint8_t* req = nullptr;
        memcpy(&req, entry, sizeof req);
        if (!req) continue;
        int32_t pri = INT32_MIN;
        memcpy(&pri, req + reqPriOff, sizeof pri);
        if (pri > maxPri) maxPri = pri;
    }
    return maxPri;
}

uint8_t* GetNextBlock(const uint8_t* block)
{
    uint8_t* next = nullptr;
    memcpy(&next, block, sizeof next);
    return next;
}

void SetNextBlock(uint8_t* block, uint8_t* next)
{
    memcpy(block, &next, sizeof next);
}

// Anti-starvation stable in-place partition of CompletedCompressedBlocks (singly linked via offset 0):
// leaves any leading urgent blocks AND the oldest ordinary block in place, then promotes subsequent
// urgent blocks (MaxScatterPriority >= threshold) immediately after that oldest ordinary block in FIFO order.
// Because 4..8 decompression contexts drain concurrently, the oldest ordinary block and promoted urgent
// blocks dispatch in the same sweep while ordinary background streaming can never starve.
// Zero allocations, zero writes when already ordered (including empty, 1-node, L1->H1, all-normal lists).
uint32_t PartitionListImpl(uint8_t** headPtr, uint8_t** tailPtr, int32_t threshold,
                           uint32_t cancelledOff, uint32_t failedOff,
                           uint32_t inlineOff, uint32_t heapOff, uint32_t numOff,
                           uint32_t sizeOff, uint32_t reqPriOff)
{
    if (!headPtr || !tailPtr) return 0;
    uint8_t* cur = *headPtr;
    if (!cur || !GetNextBlock(cur)) return 0;

    uint8_t* insertAfter = nullptr;
    uint8_t* prev = nullptr;
    bool passedFirstOrdinary = false;
    uint32_t promoted = 0;

    for (int steps = 0; cur && steps < kMaxCompletedListWalk; ++steps) {
        uint8_t* const next = GetNextBlock(cur);
        const int32_t pri = MaxScatterPriorityImpl(cur, cancelledOff, failedOff, inlineOff, heapOff, numOff, sizeOff, reqPriOff);
        if (pri >= threshold) {
            if (prev == insertAfter) {
                insertAfter = cur;
                prev = cur;
                cur = next;
            } else {
                SetNextBlock(prev, next);
                if (cur == *tailPtr) *tailPtr = prev;
                if (!insertAfter) {
                    SetNextBlock(cur, *headPtr);
                    *headPtr = cur;
                } else {
                    SetNextBlock(cur, GetNextBlock(insertAfter));
                    SetNextBlock(insertAfter, cur);
                }
                insertAfter = cur;
                ++promoted;
                cur = next;
            }
        } else {
            if (!passedFirstOrdinary) {
                passedFirstOrdinary = true;
                insertAfter = cur;
            }
            prev = cur;
            cur = next;
        }
    }
    return promoted;
}

void WINAPI LeaveCsAndPrioritizeHook(LPCRITICAL_SECTION cs)
{
    LeaveCsFn fn = nullptr;
    if (g_sites.leaveCsIatSlot) {
        fn = reinterpret_cast<LeaveCsFn>(*g_sites.leaveCsIatSlot);
    }
    if (!fn) fn = g_leaveCsFallback;
    fn(cs);

    if (!cs) return;
    uint8_t* const storeIface = reinterpret_cast<uint8_t*>(cs) - g_sites.csOff;
    auto** const headPtr = reinterpret_cast<uint8_t**>(storeIface + g_sites.headOff);
    auto** const tailPtr = reinterpret_cast<uint8_t**>(storeIface + g_sites.tailOff);
    const uint32_t moved = PartitionListImpl(
        headPtr, tailPtr, kIoDispatcherPriorityHigh,
        g_sites.blockCancelledOff, g_sites.blockFailedOff,
        g_sites.scatterInlineOff, g_sites.scatterHeapOff, g_sites.scatterNumOff,
        g_sites.scatterSizeOff, g_sites.reqPriOff);
    if (moved) g_promotedBlocks.fetch_add(moved, std::memory_order_relaxed);
}

void DispatchScatterTaskImpl(uint8_t* task, const void* prereqs, int32_t currentThread, bool bUnlock,
                             const DiscoveredSites& s, ScatterSetupFn origSetup,
                             GetTaskGraphFn getTaskGraph, const int32_t* useHiPriThreads)
{
    if (!task || prereqs != nullptr || !bUnlock || !getTaskGraph) {
        origSetup(task, prereqs, currentThread, bUnlock);
        return;
    }
    const uint8_t* block = nullptr;
    memcpy(&block, task + s.taskBlockOff, sizeof block);
    const int32_t pri = MaxScatterPriorityImpl(
        block, s.blockCancelledOff, s.blockFailedOff,
        s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
        s.scatterSizeOff, s.reqPriOff);
    if (pri < kIoDispatcherPriorityHigh) {
        g_normalScatters.fetch_add(1, std::memory_order_relaxed);
        origSetup(task, prereqs, currentThread, bUnlock);
        return;
    }

    const int32_t threadAndPri = (!useHiPriThreads || *useHiPriThreads != 0)
                                     ? kAnyHiPriThreadHiPriTask
                                     : kAnyNormalThreadHiPriTask;
    task[s.taskLockedOff] = 1;
    memcpy(task + s.taskThreadOff, &threadAndPri, sizeof threadAndPri);
    const LONG oldCount = InterlockedExchangeAdd(
        reinterpret_cast<volatile LONG*>(task + s.taskPrereqCountOff), -1);
    if (oldCount == 1) {
        void* const tg = getTaskGraph();
        if (tg) {
            void** const vtable = *reinterpret_cast<void***>(tg);
            const auto queueTask = reinterpret_cast<QueueTaskFn>(vtable[0]);
            queueTask(tg, task, true, threadAndPri, currentThread);
        }
    }
    g_hiPriScatters.fetch_add(1, std::memory_order_relaxed);
}

void ScatterTaskSetupHook(uint8_t* task, const void* prereqs, int32_t currentThread, bool bUnlock)
{
    DispatchScatterTaskImpl(task, prereqs, currentThread, bUnlock, g_sites, g_origSetup, g_getTaskGraph, g_useHiPriThreads);
}

}  // namespace

int IoDispatcherTargetBufferMB(uint64_t totalRamMB)
{
    if (totalRamMB >= 24576) return 32;  // >= 24 GiB RAM -> 32 MiB (128 x 256 KiB buffers, CPU RAM only)
    if (totalRamMB >= 16384) return 24;  // >= 16 GiB RAM -> 24 MiB ( 96 x 256 KiB buffers)
    return 16;                           // <  16 GiB RAM -> 16 MiB ( 64 x 256 KiB buffers)
}

int IoDispatcherTargetDecompWorkers(unsigned logicalProcessors)
{
    const unsigned half = logicalProcessors / 2;
    if (half <= 4) return 4;
    if (half >= 8) return 8;
    return static_cast<int>(half);
}

bool InstallVtLockedIoPriority(bool beforeGameCode)
{
    if (!beforeGameCode) {
        Log("[vtio] loaded late: skipped (IoDispatcher / CVar defaults require start-up install)");
        return false;
    }
    const GameModule& game = Game();
    DiscoveredSites sites{};
    const char* why = "";
    const bool cvarsOk = DiscoverCvars(game, &sites, &why);
    if (!cvarsOk) {
        Log("[vtio] CVar discovery skipped: %s", why);
    }

    bool anyApplied = false;
    if (cvarsOk) {
        g_sites.vtHighPagePriVar = sites.vtHighPagePriVar;
        g_sites.ioBufferMemoryVar = sites.ioBufferMemoryVar;
        g_sites.ioDecompWorkersVar = sites.ioDecompWorkersVar;

        if (*sites.vtHighPagePriVar == kStockVtHighPagePri) {
            *sites.vtHighPagePriVar = kTargetVtHighPagePri;
            g_setVtHighPri = kTargetVtHighPagePri;
            anyApplied = true;
            Log("[vtio] r.VT.IOPriority_HighPagePri at exe+0x%X: %d (BelowNormal/-1) -> %d (CriticalPath/Max; Engine.ini still wins)",
                static_cast<unsigned>(reinterpret_cast<uint8_t*>(sites.vtHighPagePriVar) - game.base),
                kStockVtHighPagePri, kTargetVtHighPagePri);
        } else {
            Log("[vtio] r.VT.IOPriority_HighPagePri=%d (not stock %d): left alone", *sites.vtHighPagePriVar, kStockVtHighPagePri);
        }

        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        const uint64_t ramMB = GlobalMemoryStatusEx(&ms) ? (ms.ullTotalPhys >> 20) : 16384;
        const int32_t targetBufMB = IoDispatcherTargetBufferMB(ramMB);
        if (*sites.ioBufferMemoryVar == kStockIoBufferMemoryMB) {
            *sites.ioBufferMemoryVar = targetBufMB;
            g_setIoBufMB = targetBufMB;
            anyApplied = true;
            Log("[vtio] s.IoDispatcherBufferMemoryMB at exe+0x%X: %d -> %d MiB (%.1f GiB RAM; CPU RAM only, Engine.ini still wins)",
                static_cast<unsigned>(reinterpret_cast<uint8_t*>(sites.ioBufferMemoryVar) - game.base),
                kStockIoBufferMemoryMB, targetBufMB, static_cast<double>(ramMB) / 1024.0);
        } else {
            Log("[vtio] s.IoDispatcherBufferMemoryMB=%d (not stock %d): left alone", *sites.ioBufferMemoryVar, kStockIoBufferMemoryMB);
        }

        const unsigned lprocs = UsableLogicalProcessors();
        const int32_t targetDecomp = IoDispatcherTargetDecompWorkers(lprocs);
        if (*sites.ioDecompWorkersVar == kStockIoDecompWorkers && targetDecomp > kStockIoDecompWorkers) {
            *sites.ioDecompWorkersVar = targetDecomp;
            g_setIoDecomp = targetDecomp;
            anyApplied = true;
            Log("[vtio] s.IoDispatcherDecompressionWorkerCount at exe+0x%X: %d -> %d (%u logical CPUs; Engine.ini still wins)",
                static_cast<unsigned>(reinterpret_cast<uint8_t*>(sites.ioDecompWorkersVar) - game.base),
                kStockIoDecompWorkers, targetDecomp, lprocs);
        } else if (*sites.ioDecompWorkersVar != kStockIoDecompWorkers) {
            Log("[vtio] s.IoDispatcherDecompressionWorkerCount=%d (not stock %d): left alone",
                *sites.ioDecompWorkersVar, kStockIoDecompWorkers);
        }
    }

    const char* hookWhy = "";
    if (!DiscoverIoStoreHooks(game, &sites, &hookWhy)) {
        Log("[vtio] IoStore priority hooks not installed: %s", hookWhy);
        return anyApplied;
    }

    uint8_t* const stubMem = AllocNearGame(64);
    if (!stubMem) {
        Log("[vtio] IoStore priority hooks not installed: AllocNearGame failed");
        return anyApplied;
    }
    uint8_t* const leaveStub = stubMem;
    uint8_t* const setupStub = stubMem + 16;
    int32_t relLeave = 0, relSetup1 = 0, relSetup2 = 0;
    if (!Rel32Fits(sites.leaveCsCall + 5, leaveStub, &relLeave) ||
        !Rel32Fits(sites.setupCall1 + 5, setupStub, &relSetup1) ||
        !Rel32Fits(sites.setupCall2 + 5, setupStub, &relSetup2)) {
        FreeOwnCode(stubMem);
        Log("[vtio] IoStore priority hooks not installed: near stub out of rel32 range");
        return anyApplied;
    }
    EmitAbsJumpStub(leaveStub, reinterpret_cast<const void*>(&LeaveCsAndPrioritizeHook));
    EmitAbsJumpStub(setupStub, reinterpret_cast<const void*>(&ScatterTaskSetupHook));
    if (!rollback::SealExecMemoryOrFree(stubMem, 64, "vtio")) {
        Log("[vtio] IoStore priority hooks not installed: SealExecMemory stub failed");
        return anyApplied;
    }

    // Publish site state before patching any call instructions.
    g_sites = sites;
    g_origSetup = reinterpret_cast<ScatterSetupFn>(sites.setupFn);
    g_getTaskGraph = reinterpret_cast<GetTaskGraphFn>(sites.getTaskGraphFn);
    g_useHiPriThreads = sites.useHiPriThreads;

    uint8_t leaveBytes[6] = {0xE8, 0, 0, 0, 0, 0x90};
    memcpy(leaveBytes + 1, &relLeave, 4);
    uint8_t setup1Bytes[5] = {0xE8, 0, 0, 0, 0};
    memcpy(setup1Bytes + 1, &relSetup1, 4);
    uint8_t setup2Bytes[5] = {0xE8, 0, 0, 0, 0};
    memcpy(setup2Bytes + 1, &relSetup2, 4);

    const rollback::PatchSite patchSites[3] = {
        rollback::PatchSite::MakeCode(sites.leaveCsCall, leaveBytes, sizeof leaveBytes),
        rollback::PatchSite::MakeCode(sites.setupCall1, setup1Bytes, sizeof setup1Bytes),
        rollback::PatchSite::MakeCode(sites.setupCall2, setup2Bytes, sizeof setup2Bytes),
    };
    const rollback::RollbackOutcome outcome = rollback::ApplyPatchTransaction(
        patchSites, stubMem, {}, /*liveExposed=*/!beforeGameCode, "vtio");
    if (!outcome.applied) {
        if (outcome.canClearOriginals) {
            g_origSetup = nullptr;
            g_getTaskGraph = nullptr;
            g_useHiPriThreads = nullptr;
        }
        Log("[vtio] IoStore priority hooks failed at site %zu (%s)",
            outcome.failedSite, outcome.allRestored ? "verified rolled back" : "rollback INCOMPLETE; retaining stub");
        return anyApplied;
    }

    g_hooksInstalled.store(true, std::memory_order_release);
    Log("[vtio] IoStore priority-aware decomp queue (exe+0x%X) + HiPri ScatterBlock dispatch (exe+0x%X, exe+0x%X -> Setup exe+0x%X, GetTG exe+0x%X) installed",
        static_cast<unsigned>(sites.leaveCsCall - game.base),
        static_cast<unsigned>(sites.setupCall1 - game.base),
        static_cast<unsigned>(sites.setupCall2 - game.base),
        static_cast<unsigned>(sites.setupFn - game.base),
        static_cast<unsigned>(sites.getTaskGraphFn - game.base));
    return true;
}

void LogVtLockedIoPriorityStats()
{
    if (!g_cvarLiveLogged && g_sites.vtHighPagePriVar && g_sites.ioBufferMemoryVar && g_sites.ioDecompWorkersVar) {
        g_cvarLiveLogged = true;
        Log("[vtio] live CVars: r.VT.IOPriority_HighPagePri=%d (%s), s.IoDispatcherBufferMemoryMB=%d (%s), s.IoDispatcherDecompressionWorkerCount=%d (%s)",
            *g_sites.vtHighPagePriVar,
            g_setVtHighPri && *g_sites.vtHighPagePriVar == g_setVtHighPri ? "ours" : "game/ini",
            *g_sites.ioBufferMemoryVar,
            g_setIoBufMB && *g_sites.ioBufferMemoryVar == g_setIoBufMB ? "ours" : "game/ini",
            *g_sites.ioDecompWorkersVar,
            g_setIoDecomp && *g_sites.ioDecompWorkersVar == g_setIoDecomp ? "ours" : "game/ini");
    }
    if (!g_hooksInstalled.load(std::memory_order_acquire)) return;
    const uint64_t promoted = g_promotedBlocks.load(std::memory_order_relaxed);
    const uint64_t hiPri = g_hiPriScatters.load(std::memory_order_relaxed);
    if (promoted == g_lastLoggedPromoted && hiPri == g_lastLoggedHiPri) return;
    g_lastLoggedPromoted = promoted;
    g_lastLoggedHiPri = hiPri;
    Log("[vtio] stats: promoted_blocks=%llu, hipri_scatters=%llu, normal_scatters=%llu",
        static_cast<unsigned long long>(promoted),
        static_cast<unsigned long long>(hiPri),
        static_cast<unsigned long long>(g_normalScatters.load(std::memory_order_relaxed)));
}

// ---- Self-test entry points ----
bool VtLockedIoTestDiscover(const GameModule& game, VtLockedIoInfoOut* out, const char** why)
{
    *why = "";
    DiscoveredSites s{};
    if (!DiscoverCvars(game, &s, why)) return false;
    if (!DiscoverIoStoreHooks(game, &s, why)) return false;
    if (out) {
        out->vtHighPagePriRva = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(s.vtHighPagePriVar) - game.base);
        out->ioBufferMemoryRva = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(s.ioBufferMemoryVar) - game.base);
        out->ioDecompWorkersRva = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(s.ioDecompWorkersVar) - game.base);
        out->leaveCsCallRva = static_cast<uint32_t>(s.leaveCsCall - game.base);
        out->setupCall1Rva = static_cast<uint32_t>(s.setupCall1 - game.base);
        out->setupCall2Rva = static_cast<uint32_t>(s.setupCall2 - game.base);
        out->setupFnRva = static_cast<uint32_t>(s.setupFn - game.base);
        out->getTaskGraphRva = static_cast<uint32_t>(s.getTaskGraphFn - game.base);
        out->useHiPriThreadsRva = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(s.useHiPriThreads) - game.base);
        out->csOff = s.csOff;
        out->headOff = s.headOff;
        out->tailOff = s.tailOff;
        out->scatterInlineOff = s.scatterInlineOff;
        out->scatterHeapOff = s.scatterHeapOff;
        out->scatterNumOff = s.scatterNumOff;
        out->scatterSizeOff = s.scatterSizeOff;
        out->blockCancelledOff = s.blockCancelledOff;
        out->blockFailedOff = s.blockFailedOff;
        out->reqPriOff = s.reqPriOff;
        out->taskThreadOff = s.taskThreadOff;
        out->taskPrereqCountOff = s.taskPrereqCountOff;
        out->taskBlockOff = s.taskBlockOff;
        out->taskLockedOff = s.taskLockedOff;
    }
    return true;
}

namespace {

struct FakeRequest {
    uint8_t pad[0x30]{};
    int32_t priority = 0;
};

struct FakeScatter {
    FakeRequest* request = nullptr;      // +0x00
    uint64_t pad[2]{};                   // +0x08..+0x17
    uint64_t size = 0;                   // +0x18 (0 = partial-block cancelled entry!)
};
static_assert(sizeof(FakeScatter) == 0x20 && offsetof(FakeScatter, size) == 0x18, "FakeScatter layout");

struct FakeBlock {
    FakeBlock* next = nullptr;           // +0x00
    uint8_t pad1[0x50]{};                // +0x08..+0x57
    FakeScatter inlineScatters[2]{};     // +0x58..+0x97
    FakeScatter* secondary = nullptr;    // +0x98
    int32_t numScatters = 0;             // +0xA0
    uint8_t pad2[0x44]{};                // +0xA4..+0xE7
    uint8_t bCancelled = 0;              // +0xE8
    uint8_t bFailed = 0;                 // +0xE9
};
static_assert(offsetof(FakeBlock, inlineScatters) == 0x58 &&
              offsetof(FakeBlock, secondary) == 0x98 &&
              offsetof(FakeBlock, numScatters) == 0xA0 &&
              offsetof(FakeBlock, bCancelled) == 0xE8 &&
              offsetof(FakeBlock, bFailed) == 0xE9, "FakeBlock layout");

struct FakeTask {
    uint8_t pad0[0x48]{};
    int32_t threadToExecuteOn = 0xFF;    // +0x48
    int32_t prereqCount = 1;             // +0x4C
    void* store = nullptr;               // +0x50
    FakeBlock* block = nullptr;          // +0x58
    uint8_t bLocked = 0;                 // +0x60
};
static_assert(offsetof(FakeTask, threadToExecuteOn) == 0x48 &&
              offsetof(FakeTask, prereqCount) == 0x4C &&
              offsetof(FakeTask, block) == 0x58 &&
              offsetof(FakeTask, bLocked) == 0x60, "FakeTask layout");

struct FakeTaskGraph {
    void** vtable = nullptr;
    int queueCalls = 0;
    void* lastTask = nullptr;
    bool lastWake = false;
    int32_t lastThreadPri = 0;
    int32_t lastCurThread = 0;
};

FakeTaskGraph* g_testTg = nullptr;
int g_testOrigSetupCalls = 0;

void* TestGetTaskGraph() { return g_testTg; }
void TestQueueTask(void* tg, void* task, bool wake, int32_t threadPri, int32_t curThread)
{
    auto* f = static_cast<FakeTaskGraph*>(tg);
    ++f->queueCalls;
    f->lastTask = task;
    f->lastWake = wake;
    f->lastThreadPri = threadPri;
    f->lastCurThread = curThread;
}
void TestOrigSetup(uint8_t*, const void*, int32_t, bool) { ++g_testOrigSetupCalls; }

}  // namespace

int VtLockedIoTestUnit()
{
    int fail = 0;
    DiscoveredSites s{};
    s.scatterInlineOff = 0x58;
    s.scatterHeapOff = 0x98;
    s.scatterNumOff = 0xA0;
    s.scatterSizeOff = 0x18;
    s.blockCancelledOff = 0xE8;
    s.blockFailedOff = 0xE9;
    s.reqPriOff = 0x30;
    s.taskThreadOff = 0x48;
    s.taskPrereqCountOff = 0x4C;
    s.taskBlockOff = 0x58;
    s.taskLockedOff = 0x60;

    // 1. Scaling helpers
    if (IoDispatcherTargetBufferMB(8192) != 16 || IoDispatcherTargetBufferMB(16384) != 24 ||
        IoDispatcherTargetBufferMB(32768) != 32) fail |= (1 << 0);
    if (IoDispatcherTargetDecompWorkers(4) != 4 || IoDispatcherTargetDecompWorkers(8) != 4 ||
        IoDispatcherTargetDecompWorkers(12) != 6 || IoDispatcherTargetDecompWorkers(16) != 8 ||
        IoDispatcherTargetDecompWorkers(32) != 8) fail |= (1 << 1);

    // 2. MaxScatterPriority: inline (<=2), heap (>2), partial-block cancel poison pointer (Size==0), cancelled/failed
    FakeRequest rLow{}, rMed{}, rHigh{}, rCrit{};
    rLow.priority = -1;
    rMed.priority = 0;
    rHigh.priority = kIoDispatcherPriorityHigh;
    rCrit.priority = INT32_MAX;

    FakeBlock bInline{};
    bInline.numScatters = 2;
    bInline.inlineScatters[0].request = &rMed;
    bInline.inlineScatters[0].size = 64;
    bInline.inlineScatters[1].request = &rCrit;
    bInline.inlineScatters[1].size = 64;
    if (MaxScatterPriorityImpl(reinterpret_cast<const uint8_t*>(&bInline), s.blockCancelledOff, s.blockFailedOff,
                               s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff, s.scatterSizeOff, s.reqPriOff) != INT32_MAX)
        fail |= (1 << 2);

    FakeScatter heapArr[3]{};
    heapArr[0].request = &rLow;  heapArr[0].size = 128;
    heapArr[1].request = &rMed;  heapArr[1].size = 128;
    heapArr[2].request = &rHigh; heapArr[2].size = 128;
    FakeBlock bHeap{};
    bHeap.secondary = heapArr;
    bHeap.numScatters = 3;
    if (MaxScatterPriorityImpl(reinterpret_cast<const uint8_t*>(&bHeap), s.blockCancelledOff, s.blockFailedOff,
                               s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff, s.scatterSizeOff, s.reqPriOff) != kIoDispatcherPriorityHigh)
        fail |= (1 << 3);

    // Partial-block cancellation UAF guard: Size == 0 with poison/dangling Request pointer (0xDEAD) must NOT be dereferenced!
    FakeBlock bPartialCancel{};
    bPartialCancel.numScatters = 2;
    bPartialCancel.inlineScatters[0].request = reinterpret_cast<FakeRequest*>(static_cast<uintptr_t>(0xDEAD));
    bPartialCancel.inlineScatters[0].size = 0;
    bPartialCancel.inlineScatters[1].request = &rHigh;
    bPartialCancel.inlineScatters[1].size = 64;
    if (MaxScatterPriorityImpl(reinterpret_cast<const uint8_t*>(&bPartialCancel), s.blockCancelledOff, s.blockFailedOff,
                               s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff, s.scatterSizeOff, s.reqPriOff) != kIoDispatcherPriorityHigh)
        fail |= (1 << 4);

    // All entries Size == 0 with poison pointers -> must return INT32_MIN without dereferencing.
    bPartialCancel.inlineScatters[1].request = reinterpret_cast<FakeRequest*>(static_cast<uintptr_t>(0xBEEF));
    bPartialCancel.inlineScatters[1].size = 0;
    if (MaxScatterPriorityImpl(reinterpret_cast<const uint8_t*>(&bPartialCancel), s.blockCancelledOff, s.blockFailedOff,
                               s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff, s.scatterSizeOff, s.reqPriOff) != INT32_MIN)
        fail |= (1 << 5);

    bHeap.bCancelled = 1;
    if (MaxScatterPriorityImpl(reinterpret_cast<const uint8_t*>(&bHeap), s.blockCancelledOff, s.blockFailedOff,
                               s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff, s.scatterSizeOff, s.reqPriOff) != INT32_MIN)
        fail |= (1 << 6);
    bHeap.bCancelled = 0;
    bHeap.bFailed = 1;
    if (MaxScatterPriorityImpl(reinterpret_cast<const uint8_t*>(&bHeap), s.blockCancelledOff, s.blockFailedOff,
                               s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff, s.scatterSizeOff, s.reqPriOff) != INT32_MIN)
        fail |= (1 << 7);
    bHeap.bFailed = 0;

    // 3. Anti-starvation stable partition of CompletedCompressedBlocks:
    FakeBlock h0{}, l1{}, h1{}, l2{}, h2{}, l3{};
    h0.numScatters = 1; h0.inlineScatters[0] = {&rCrit, {}, 64};
    l1.numScatters = 1; l1.inlineScatters[0] = {&rMed,  {}, 64};
    h1.numScatters = 1; h1.inlineScatters[0] = {&rCrit, {}, 64};
    l2.numScatters = 1; l2.inlineScatters[0] = {&rLow,  {}, 64};
    h2.numScatters = 1; h2.inlineScatters[0] = {&rHigh, {}, 64};
    l3.numScatters = 1; l3.inlineScatters[0] = {&rMed,  {}, 64};

    // Case A: L1 -> H1 -> L2 -> H2 -> L3  ==>  L1 -> H1 -> H2 -> L2 -> L3 (oldest ordinary L1 stays at head; H2 promoted after H1)
    l1.next = &h1; h1.next = &l2; l2.next = &h2; h2.next = &l3; l3.next = nullptr;
    uint8_t* head = reinterpret_cast<uint8_t*>(&l1);
    uint8_t* tail = reinterpret_cast<uint8_t*>(&l3);
    const uint32_t movedA = PartitionListImpl(&head, &tail, kIoDispatcherPriorityHigh,
                                              s.blockCancelledOff, s.blockFailedOff,
                                              s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
                                              s.scatterSizeOff, s.reqPriOff);
    if (movedA != 1 ||
        head != reinterpret_cast<uint8_t*>(&l1) ||
        l1.next != &h1 || h1.next != &h2 || h2.next != &l2 || l2.next != &l3 || l3.next != nullptr ||
        tail != reinterpret_cast<uint8_t*>(&l3))
        fail |= (1 << 8);

    // Idempotency on Case A: 0 moved, exact links preserved
    const uint32_t movedA2 = PartitionListImpl(&head, &tail, kIoDispatcherPriorityHigh,
                                               s.blockCancelledOff, s.blockFailedOff,
                                               s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
                                               s.scatterSizeOff, s.reqPriOff);
    if (movedA2 != 0 || head != reinterpret_cast<uint8_t*>(&l1) || tail != reinterpret_cast<uint8_t*>(&l3))
        fail |= (1 << 9);

    // Case B: H0 -> L1 -> L2 -> H1  ==>  H0 -> L1 -> H1 -> L2 (leading urgent H0 + oldest ordinary L1 stay; H1 promoted after L1; tail becomes L2)
    h0.next = &l1; l1.next = &l2; l2.next = &h1; h1.next = nullptr;
    head = reinterpret_cast<uint8_t*>(&h0);
    tail = reinterpret_cast<uint8_t*>(&h1);
    const uint32_t movedB = PartitionListImpl(&head, &tail, kIoDispatcherPriorityHigh,
                                              s.blockCancelledOff, s.blockFailedOff,
                                              s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
                                              s.scatterSizeOff, s.reqPriOff);
    if (movedB != 1 ||
        head != reinterpret_cast<uint8_t*>(&h0) ||
        h0.next != &l1 || l1.next != &h1 || h1.next != &l2 || l2.next != nullptr ||
        tail != reinterpret_cast<uint8_t*>(&l2))
        fail |= (1 << 10);

    // Case C: L1 -> H1  ==>  L1 -> H1 (0 writes, 0 moved)
    l1.next = &h1; h1.next = nullptr;
    head = reinterpret_cast<uint8_t*>(&l1);
    tail = reinterpret_cast<uint8_t*>(&h1);
    const uint32_t movedC = PartitionListImpl(&head, &tail, kIoDispatcherPriorityHigh,
                                              s.blockCancelledOff, s.blockFailedOff,
                                              s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
                                              s.scatterSizeOff, s.reqPriOff);
    if (movedC != 0 || head != reinterpret_cast<uint8_t*>(&l1) || l1.next != &h1 || h1.next != nullptr ||
        tail != reinterpret_cast<uint8_t*>(&h1))
        fail |= (1 << 11);

    // Case D: L1 -> L2 -> H1  ==>  L1 -> H1 -> L2 (tail becomes L2)
    l1.next = &l2; l2.next = &h1; h1.next = nullptr;
    head = reinterpret_cast<uint8_t*>(&l1);
    tail = reinterpret_cast<uint8_t*>(&h1);
    const uint32_t movedD = PartitionListImpl(&head, &tail, kIoDispatcherPriorityHigh,
                                              s.blockCancelledOff, s.blockFailedOff,
                                              s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
                                              s.scatterSizeOff, s.reqPriOff);
    if (movedD != 1 || head != reinterpret_cast<uint8_t*>(&l1) || l1.next != &h1 || h1.next != &l2 ||
        l2.next != nullptr || tail != reinterpret_cast<uint8_t*>(&l2))
        fail |= (1 << 12);

    // Case E: Empty and 1-node edge cases
    head = nullptr; tail = nullptr;
    if (PartitionListImpl(&head, &tail, kIoDispatcherPriorityHigh,
                          s.blockCancelledOff, s.blockFailedOff,
                          s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
                          s.scatterSizeOff, s.reqPriOff) != 0)
        fail |= (1 << 13);
    l1.next = nullptr;
    head = reinterpret_cast<uint8_t*>(&l1);
    tail = reinterpret_cast<uint8_t*>(&l1);
    if (PartitionListImpl(&head, &tail, kIoDispatcherPriorityHigh,
                          s.blockCancelledOff, s.blockFailedOff,
                          s.scatterInlineOff, s.scatterHeapOff, s.scatterNumOff,
                          s.scatterSizeOff, s.reqPriOff) != 0)
        fail |= (1 << 14);

    // 4. ScatterTask dispatch routing: HiPri (0x5FF), HiPri fallback when useHiPri=0 (0x1FF), Normal -> origSetup, Prereqs != null -> origSetup
    void* fakeVtable[2] = {reinterpret_cast<void*>(&TestQueueTask), nullptr};
    FakeTaskGraph tg{};
    tg.vtable = fakeVtable;
    g_testTg = &tg;
    g_testOrigSetupCalls = 0;

    int32_t hiPriEnabled = 1;
    FakeTask tHi{};
    tHi.block = &h1;
    DispatchScatterTaskImpl(reinterpret_cast<uint8_t*>(&tHi), nullptr, 0xFF, true, s, &TestOrigSetup, &TestGetTaskGraph, &hiPriEnabled);
    if (tg.queueCalls != 1 || tg.lastTask != &tHi || !tg.lastWake || tg.lastThreadPri != kAnyHiPriThreadHiPriTask ||
        tg.lastCurThread != 0xFF || tHi.bLocked != 1 || tHi.prereqCount != 0 || tHi.threadToExecuteOn != kAnyHiPriThreadHiPriTask ||
        g_testOrigSetupCalls != 0)
        fail |= (1 << 15);

    hiPriEnabled = 0;
    FakeTask tFallback{};
    tFallback.block = &h2;
    DispatchScatterTaskImpl(reinterpret_cast<uint8_t*>(&tFallback), nullptr, 0xFF, true, s, &TestOrigSetup, &TestGetTaskGraph, &hiPriEnabled);
    if (tg.queueCalls != 2 || tg.lastThreadPri != kAnyNormalThreadHiPriTask || tFallback.threadToExecuteOn != kAnyNormalThreadHiPriTask)
        fail |= (1 << 16);

    hiPriEnabled = 1;
    FakeTask tNorm{};
    tNorm.block = &l1;
    DispatchScatterTaskImpl(reinterpret_cast<uint8_t*>(&tNorm), nullptr, 0xFF, true, s, &TestOrigSetup, &TestGetTaskGraph, &hiPriEnabled);
    if (g_testOrigSetupCalls != 1 || tg.queueCalls != 2)
        fail |= (1 << 17);

    int dummyPrereq = 0;
    FakeTask tPrereq{};
    tPrereq.block = &h1;
    DispatchScatterTaskImpl(reinterpret_cast<uint8_t*>(&tPrereq), &dummyPrereq, 0xFF, true, s, &TestOrigSetup, &TestGetTaskGraph, &hiPriEnabled);
    if (g_testOrigSetupCalls != 2 || tg.queueCalls != 2)
        fail |= (1 << 18);

    g_testTg = nullptr;
    return fail;
}

}  // namespace opf
