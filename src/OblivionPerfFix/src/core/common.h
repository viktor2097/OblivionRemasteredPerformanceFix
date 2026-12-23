// Shared declarations: the version string, the ini settings (Config, with each fix's default), the pattern
// search and memory-write helpers (mem.cpp), and the entry points each fix file exports to main.cpp.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#define OPF_VERSION "2.0.2"
// The release label after the version (the tag is v<OPF_VERSION><OPF_RELEASE_SUFFIX>): in the log's first line and the DLL's
// version resource (build.ps1 reads both lines; CI checks the tag against OPF_VERSION).
#define OPF_RELEASE_SUFFIX ""

namespace opf {

// Process affinity, QPC conversion (frequency must be nonzero), and optional thread names.
unsigned UsableLogicalProcessors();
uint64_t QpcToMicroseconds(uint64_t ticks, uint64_t frequency);
void DescribeThread(HANDLE thread, const wchar_t* name);

// Waits on a thread that may not be running (a helper preempted on a busy core): spin for about 50 us, then block until
// the word changes, so this processor goes idle and the scheduler can run the awaited thread on it. SwitchToThread
// would only yield to threads already queued on this processor. The writer calls WakeWord after its store; the wake
// costs a call only while a waiter sleeps. Blocking is WaitOnAddress (looked up at run time; Sleep(0) polling without).
struct WaitGate {
    std::atomic<int> sleepers{0};
};
bool SpinPhase(int& spin, uint64_t& deadline);                      // true while the spin phase lasts (pauses once)
void BlockOnWord(volatile void* word, const void* seen, size_t size);  // returns when *word may differ from *seen
void BlockOnWordFor(volatile void* word, const void* seen, size_t size, uint32_t timeoutMs);
void WakeWordAll(volatile void* word);
template <class T> void WakeWord(std::atomic<T>& word, WaitGate& gate)
{
    std::atomic_thread_fence(std::memory_order_seq_cst);  // the caller's store before the sleeper check
    if (gate.sleepers.load(std::memory_order_relaxed) > 0) WakeWordAll(&word);
}
// Returns once done(word's value) holds; the value that satisfied it is returned.
template <class T, class Done> T WaitWord(std::atomic<T>& word, WaitGate& gate, Done done)
{
    int spin = 0;
    uint64_t deadline = 0;
    for (;;) {
        T v = word.load(std::memory_order_acquire);
        if (done(v)) return v;
        if (SpinPhase(spin, deadline)) continue;
        gate.sleepers.fetch_add(1, std::memory_order_seq_cst);
        v = word.load(std::memory_order_seq_cst);  // after the sleeper count: a writer that missed it is seen here
        if (done(v)) {
            gate.sleepers.fetch_sub(1, std::memory_order_relaxed);
            return v;
        }
        BlockOnWord(&word, &v, sizeof v);
        gate.sleepers.fetch_sub(1, std::memory_order_relaxed);
    }
}

// ---- log.cpp ----
void LogOpen(const wchar_t* path, int keepPrevious = 0, bool enabled = true);  // keepPrevious: earlier logs kept as <name>.1.log, .2.log, ...; enabled=false ([General] LogFile=0): nothing is written or renamed until a [gpucrash] line arrives
bool LogEnabled();  // false with LogFile=0
void LogClose();    // self-test only
void Log(const char* fmt, ...);
void LogGoAsync(uint8_t* exeBase);  // end of Init: a background thread writes the lines from here on; exeBase: guard the exe's TerminateProcess import
void LogFlush();                    // everything queued so far is in the file when this returns (crash dumps, self-test)
void LogCrashMode();                // a crash: flush, and every later line is written by its caller at once
void LogSetTee(void (*tee)(const char* line));   // this thread's Log lines are also copied to tee (nullptr: off); the GPU crash report
void LogSetSink(void (*sink)(const char* line));  // this thread's Log lines go to sink (nullptr: back to the log); CrashReport
bool LogCrashTry(const char* text);  // a crash / hang record's summary line: try-locks only (200 ms), written at once
void LogBeforeExit();               // the game ends now (TerminateProcess): the same as LogCrashMode
void LogProcessExit(bool otherThreadsEnded);  // DLL_PROCESS_DETACH; true (ExitProcess): no locks, writes the rest of an ended write too
void LogTestHoldWriter(bool hold);  // self-test: the writer thread takes nothing while held
void LogTestSetCapacity(size_t bytes);  // self-test: a smaller queue (0 = the default)
bool LogTestAsync();                // self-test: lines go through the writer thread
bool LogTestEndedMidWrite(size_t written);  // self-test: the queue becomes a write that ExitProcess cut after `written` bytes

// ---- config.cpp ----
struct Config {
#define OPF_CFG_BOOL(field, sec, key, def)     bool field = (def);
#define OPF_CFG_INT(field, sec, key, def)      int field = (def);
#define OPF_CFG_INT_01(field, sec, key, def)   int field = (def);
#define OPF_CFG_INT_EQ1(field, sec, key, def)  int field = (def);
#define OPF_CFG_LOCAL(type, field, def)        type field = (def);
#include "config_schema.def"
#undef OPF_CFG_BOOL
#undef OPF_CFG_INT
#undef OPF_CFG_INT_01
#undef OPF_CFG_INT_EQ1
#undef OPF_CFG_LOCAL
};
Config LoadConfig(const wchar_t* iniPath);

// ---- streaming/nav_link_fast.cpp (NavLinkFast) ----
bool InstallNavLinkFast(bool beforeGameCode, int mode);  // findConnectingPolys' and connectExtLinks' calls redirected (start-up only)
void SetNavLinkFast(int mode);                           // live, once installed: 1 fast, else the game's (lab: 2 checked)
void LogNavLinkFastStats();
// ---- streaming/io_cell_flush.cpp (IoCellFlush) ----
bool InstallIoCellFlush(bool beforeGameCode);
void LogIoCellFlushStats();
// ---- framegen/frame_cap_start.cpp (FrameRateLimitAtStart, game bug) ----
bool FindFrameCapStart();
uint8_t* AltarCommandSetter();  // Altar's command setter, bool (const {FString name, FString value}*, bool force); nullptr if not found
bool InstallFrameCapStart(bool beforeGameCode, int mode);  // start-up only (version.dll and OBSE64 routes, while T's state is off)
const uint32_t* FrameCapStartTestVendor();                 // self-test: GRHIVendorId as found through T's vendor check
bool FrameCapStartFgActive();                              // frame_cap_start.cpp: Altar global FG active byte
// ---- streaming/nanite_stream_buffers.cpp (NaniteInitialRootPages; the probe and minimums are lab-only) ----
bool FindNaniteStreamBuffers();                   // ProcessNewResources' three resizes (the root-page variable is checked against it)
int32_t* FindNaniteRootPagesVar();                // r.Nanite.Streaming.NumInitialRootPages' value (nullptr if not found)
bool SetNaniteInitialRootPages(int pages, bool beforeGameCode);  // NaniteInitialRootPages (start-up only, both routes)
// ---- render/water_info.cpp (WaterCaptureFsrSkip / NoRhiFlush / NoOcclusionWait / FastMeshScan) ----
bool InstallWaterCapture(bool beforeGameCode, bool gtDetour);  // start-up only; gtDetour = UpdateWaterInfoRendering too (WaterInfoSkip, lab WaterInfoProbe)
void SetWaterCaptureFsrSkip(bool on);
void SetWaterCaptureNoRhiFlush(bool on);
void SetWaterCaptureNoOcclusionWait(bool on);
void SetWaterCaptureFastMeshScan(int mode);
bool InstallVtPageLookup(bool beforeGameCode, int mode);
void SetVtPageLookup(int mode);
bool InstallVtPrimitiveScan(bool beforeGameCode, int mode);
void SetVtPrimitiveScan(int mode);
bool InstallRvtAndRtFast(bool beforeGameCode);
void SetRvtAndRtFastConfig(int holdFrames, int deferredCull, int landTrimMode, int gpuDefaultCvars, int primTransformDedup);
void RvtAndRtFastGameThreadTick();
void LogRvtAndRtFastStats();
bool InstallChaosQueryFast(bool beforeGameCode);
void SetChaosQueryFast(int on);
void LogChaosQueryFastStats();
bool InstallWaterQuadTreeFast(bool beforeGameCode);
void LogWaterQuadTreeFastStats();
bool InstallIsmTransformFast(bool beforeGameCode);
void LogIsmTransformFastStats();
bool InstallEndPlayDelegateFast(bool beforeGameCode);
void LogEndPlayDelegateFastStats();
bool InstallStateCondFast(bool beforeGameCode);
void SetStateCondFast(int mode);
void LogStateCondFastStats();
bool InstallWaterCaptureSharedVT(bool,int);
void SetWaterCaptureSharedVT(int);
void LogWaterPageProbe();
bool InstallWaterCaptureNoDecals(bool beforeGameCode);
bool SetWaterCaptureNoDecals(bool on);
void LogWaterCaptureStats();
// ---- render/rt_build_batch.cpp (RayTracingBuildBatch) ----
// new meshes' ray-tracing builds (InitRHI's build requests on the render thread) queued in the engine's geometry manager
// instead of built one at a time, then all built as one batch at the start of the next scene render (Render's vtable
// slot wrapped). Same builds, same frame.
bool InstallRayTracingBuildBatch(bool beforeGameCode);   // start-up only
void SetRayTracingBuildBatch(bool on);                   // live
void LogRayTracingBuildBatchStats();
bool RayTracingBuildBatchDecide(bool on, int32_t priority, int32_t mode, bool fromInitRhi, bool renderThread, bool inRender,
                                int32_t budget, uint8_t fastBuild, uint8_t allowUpdate);   // true = queue (pure; self-test)
bool RayTracingBuildBatchFlushFirst(uint64_t queuedScratch, int32_t queued, uint64_t scratch);  // the cap's decision (pure)

// ---- view_rename_guard.cpp (ViewRenameGuard: closes UE-217692, view creation vs pool defragmentation) ----
bool FindViewRenameGuard();
bool InstallViewRenameGuard(int mode);  // start-up only; 1 repair (not counter UAVs), 2 count only, 3 repair all
void SetViewRenameGuardMode(int mode);  // 0 = pass through (switchable while the game runs)
bool ViewRenameGuardRepairing();        // installed and repairing (mode 1 or 3): RdgParallelTranslate's frame fence may be used
void LogViewRenameGuardStats();

// ---- mem.cpp ----
struct Section {
    uint8_t* begin = nullptr;
    uint8_t* end = nullptr;
    bool Contains(const void* p) const { return p >= begin && p < end; }
};
struct GameModule {
    uint8_t* base = nullptr;
    Section text, rdata, data;
    uint32_t timeDateStamp = 0;
    uint32_t sizeOfImage = 0;
};
// module = nullptr: the process exe. Tests pass a mapped copy of the game exe.
bool InitGameModule(GameModule& out, HMODULE module = nullptr);
// Whether this exe is a build we know. An unknown one gets one plain log line; nothing is switched off because of it
// (each fix checks its own code).
bool NoteGameBuild(const GameModule& game);
bool ParseModule(GameModule& out, HMODULE module);  // another module's sections (Game unchanged)
const GameModule& Game();
// Whether [p, p + n) is committed readable memory now (no guard page): one VirtualQuery per region the range touches (S-103).
bool ReadableRange(const void* p, size_t n);
// The FNamePool in the exe's .data (address of its FNameEntryAllocator), or nullptr: one scan; false candidates are answered
// with readability checks instead of a caught access violation (S-103). tick_split, menu_load_keep and the lab name readers.
const uint8_t* FindFNamePool(const GameModule& game);
bool FNamePoolAt(const uint8_t* p, const uint8_t* regionEnd);  // one candidate {CurrentBlock, CurrentByteCursor} (self-test)

// Byte pattern such as "C5 FC 28 1D ?? ?? ?? ?? 66 90".
struct Pattern {
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> care;  // 1 = byte must match
    size_t size() const { return bytes.size(); }
};
Pattern ParsePattern(std::string_view text);
std::vector<uint8_t*> FindAll(const Section& s, const Pattern& p);
// The original search (memchr for the first byte): the same results as FindAll, slower.
std::vector<uint8_t*> FindAllReference(const Section& s, const Pattern& p);
// Start-up cost of the pattern searches (FindAll calls, their time, bytes searched, ScanVerify mismatches).
struct ScanStats {
    uint64_t calls, microseconds, bytes, mismatches;
};
ScanStats GetScanStats();
// 0 = fast search; 1 = also run FindAllReference on every search, log differences and use its result; 2 = only the
// reference search (the original start-up, for timing comparisons).
void SetScanMode(int mode);
using ScanObserver = void (*)(const Section& s, const Pattern& p, const std::vector<uint8_t*>& hits, uint64_t ticks);
void SetScanObserver(ScanObserver observe);  // self-test: sees every search
bool MatchesAt(const uint8_t* at, const Pattern& p);
// Absolute target of a RIP-relative operand: disp32 at insn+dispOffset, instruction length insnLen.
uint8_t* RipTarget(const uint8_t* insn, size_t dispOffset, size_t insnLen);
uint8_t* PrimaryFunction(const GameModule& game, const uint8_t* at);  // physics/bulk_insert.cpp: the .pdata function holding a code address (nullptr if none)
bool WriteCode(void* at, std::span<const uint8_t> bytes);
bool WritePointer(void** at, void* value);
void** FindImportSlot(uint8_t* base, const char* dll, const char* function);  // the import slot of dll!function
uint8_t* AllocNearGame(size_t size);  // read-write memory within rel32 reach of the game's code (nullptr if none)
uint8_t* AllocNear(const uint8_t* module, size_t sizeOfImage, size_t size);  // ... of another module's code
// ---- mem.cpp: other mods' hooks (obseparity, 2026-11-21) ----
// The OBSE64 route scans after other injected code ran (UE4SS, OBSE64 itself, other plugins), so a function may already
// start with another mod's jump. Forms recognised: E9 rel32, EB rel8, FF 25 [rip+d32] (an import thunk, whose slot lies
// in the module's own image with d32 != 0, is not counted), mov r64,imm64 + jmp r64 (also r8-r15), push imm32 + ret and
// push imm32 + mov [rsp+4],imm32 + ret.
struct JumpInfo {
    size_t length = 0;               // bytes of the jump instruction(s); 0 = not a jump
    const uint8_t* target = nullptr;  // its target (one hop)
    bool importThunk = false;         // FF 25 whose slot lies in the jump's own module image (d32 != 0): the module's own code
};
JumpInfo DecodeJump(const uint8_t* at);
// Follows jumps from `at` (at most 6 hops, readable memory only); the address where they end.
const uint8_t* FollowJumps(const uint8_t* at);
// "dwmapi.dll+0x1234", "anonymous executable memory", "unmapped memory" (for log lines).
void DescribeAddress(const void* p, char* out, size_t size);
// A foreign hook at `at`: a jump (not an import thunk) whose chain ends outside the module that holds `at`. finalTarget
// gets where it ends.
bool ForeignJumpAt(const uint8_t* at, const uint8_t** finalTarget = nullptr);
// Look-ups for functions we only CALL: FindAll; if it finds nothing, candidates whose first bytes are another mod's jump
// and whose remaining pattern bytes (from the end of the jump, at an instruction boundary within 15 bytes after it) match.
// readFrom = the lowest pattern offset the caller reads bytes at (a candidate whose overwritten bytes reach past it is not
// taken). One "[hook]" log line per hooked function found. Never use it for a function whose entry bytes we patch.
std::vector<uint8_t*> FindAllCallable(const Section& s, const Pattern& p, const char* tag, size_t readFrom = SIZE_MAX);
bool MatchesAtCallable(const uint8_t* at, const Pattern& p, const char* tag, size_t readFrom = SIZE_MAX);
// Patch sites: the description of a foreign hook whose jump covers any of [at, at + size) (a jump starting at most 13 bytes
// before), or nullptr when there is none. WriteCode refuses such a write with one "[hook]" line and returns false.
const char* ForeignHookOverlap(const void* at, size_t size, char* why, size_t whySize);
uint64_t ForeignHooksMet();  // [hook] lines so far (call-only look-ups through a hook + refused writes)
// A slot of the game's tables (not its import table) whose current value is another mod's code, or nullptr (WritePointer).
const char* ForeignPointerSlot(void* const* slot, char* why, size_t whySize);
// Our own code memory: AllocNear registers its regions; a stub allocated another way calls RegisterOwnCode (returns p).
void* RegisterOwnCode(void* p);
bool IsOwnCode(const void* p);
void UnregisterOwnCode(const void* base);
BOOL FreeOwnCode(void* base);  // VirtualFree(base, 0, MEM_RELEASE) after taking it out of the registry
// Code ranges we wrote: writing there again (rollback, live switch) is never refused (WriteCode etc. record them).
void RecordOwnWrite(const void* at, size_t size);
bool OverlapsOwnWrite(const void* at, size_t size);
void ForgetOwnWritesForTest();
// CrashReport's owner registry (pubdiag): which key's install wrote an exe range or made a code region of ours. main.cpp wraps
// each install call in OPF_INSTALL("Key", call); RecordOwnWrite / RegisterOwnCode store that name and the installing function
// (an RVA in our DLL). TryOwnerOf: 1 = inside (or just past) a range we wrote, 2 = inside a code region of ours, 0 = neither,
// -1 = a registry lock was busy (try-locks only: safe in crash and hang reports).
struct InstallOwnerScope {
    explicit InstallOwnerScope(const char* name);
    ~InstallOwnerScope();
    InstallOwnerScope(const InstallOwnerScope&) = delete;
    InstallOwnerScope& operator=(const InstallOwnerScope&) = delete;
private:
    const char* prev_;
};
// Each install's result (1 true, 0 false, -1 no result) is noted for the crash / hang report's "installs" lines.
void NoteInstallResult(const char* name, int result);
template <class F> decltype(auto) InstallRun(const char* name, F&& call)
{
    InstallOwnerScope scope(name);
    using R = decltype(call());
    if constexpr (std::is_void_v<R>) {
        call();
        NoteInstallResult(name, -1);
    } else if constexpr (std::is_convertible_v<R, bool>) {
        R r = call();
        NoteInstallResult(name, static_cast<bool>(r) ? 1 : 0);
        return r;
    } else {
        NoteInstallResult(name, -1);
        return call();
    }
}
#define OPF_INSTALL(name, ...) (::opf::InstallRun(name, [&]() -> decltype(auto) { return __VA_ARGS__; }))
const char* CurrentInstallOwner();
int TryOwnerOf(const void* p, const char** owner, uint32_t* installerRva, const void** rangeBegin, bool returnAddress = true);
// VirtualProtect(at, size, PAGE_EXECUTE_READWRITE, old) for the fixes that write code themselves (one compare-exchange):
// refuses (FALSE, one [hook] line) when another mod's jump covers or precedes the site as ForeignHookOverlap finds.
BOOL CodeSiteProtect(void* at, size_t size, DWORD* old);
// Code bytes that lie within one aligned 8-byte word, written with one compare-exchange (another thread sees either the old
// or the new bytes): for code other threads may run while we patch (before WinMain). False if they do not fit one word.
bool WriteCodeAtomicFits(const void* at, size_t size);
bool WriteCodeAtomic(void* at, std::span<const uint8_t> bytes);
uint64_t CodeWriteRetries();  // WriteCode copies retried because the page's protection changed under them
using MemProtectHookFn = BOOL (*)(void* addr, size_t size, DWORD newProt, DWORD* oldProt);
using MemFlushHookFn = BOOL (*)(HANDLE proc, const void* addr, size_t size);
void SetMemWriteFaultHooksForTest(MemProtectHookFn protectHook, MemFlushHookFn flushHook);
// ---- mem.cpp: load stage (obseparity, 2026-11-21) ----
// Where in the game's start OblivionPerfFix was initialised. InDllMain: as version.dll, from DllMain, before any game code
// (every start-up-only fix may install). BeforeWinMain: as an OBSE64 plugin, which OBSE64 calls on the main thread before
// WinMain. What is checked at run time is weaker: called on the process's first thread and no engine thread started in the
// exe yet (UE's crash-reporting thread from static init excepted). An OBSE64 that called plugins inside WinMain but before
// the engine starts its threads would pass too (review S5); the per-key audit assumed before WinMain. Late: anything else;
// the start-up-only fixes stay off then.
enum class LoadStage { InDllMain, BeforeWinMain, Late };
LoadStage CurrentLoadStage();
void SetLoadStage(LoadStage stage);  // Init
const char* LoadStageName(LoadStage stage);
// BeforeWinMain needs both: called on the process's first thread (its start address is the exe's entry point) and no other
// thread started in the exe yet (UE's engine threads, the task graph and the RHI threads all start in the exe).
LoadStage ClassifyLoadStage(bool onMainThread, int exeThreads);
struct ThreadCensus {
    bool ok = false;              // the snapshot worked
    bool currentIsEntry = false;  // the calling thread started at `entry`
    int threads = 0;              // all threads of the process
    int exeThreads = 0;           // threads started in [exeBase, exeBase + exeSize) other than at `entry`
    int crashThreads = 0;         // of those, UE's crash-reporting thread (started by the exe's static set-up; not counted)
    struct ExeThread { uint32_t rva; int64_t createdMs; bool crash; };  // start (exe offset), created ms after the process
    std::vector<ExeThread> exeStarts;
    std::vector<std::pair<std::string, int>> others;  // the other threads by the module they started in
};
ThreadCensus TakeThreadCensus(const uint8_t* exeBase, size_t exeSize, const uint8_t* entry);
// UE 5.3's FCrashReportingThread proc (WindowsPlatformCrashContext.cpp: the global GCrashReportingThread is constructed in
// static init and CreateThread()s CrashReportingThreadProc, which loops on WaitForMultipleObjects(IE_MAX, ..., false, 500)):
// recognised by that call (mov r9d,500 then a call through the exe's WaitForMultipleObjects import within its first bytes).
bool IsCrashReportingThreadStart(const uint8_t* exeBase, const uint8_t* start);

// ---- proxy.cpp ----
bool ResolveVersionProxy();

// ---- fixes ----
bool ApplyBoneUploadFix();      // bone_upload.cpp
bool ApplyAtmosphereDirtyFix(); // atmosphere.cpp
void SetAtmosphereDirtyFilterEnabled(bool enabled);  // atmosphere.cpp, switchable live
void SetAtmosphereLightFastPathEnabled(bool enabled);  // atmosphere.cpp, switchable live
void SetAtmosphereLightCloudPathEnabled(bool enabled);  // atmosphere.cpp, switchable live
void SetAtmosphereSkyChoiceSmartEnabled(bool enabled);  // atmosphere.cpp, switchable live
void LogAtmosphereStats();      // atmosphere.cpp
bool FindRdgParallelTranslateSite();               // parallel_translate.cpp
void SetRdgParallelTranslateEnabled(bool enabled); // parallel_translate.cpp, switchable live
bool RdgParallelTranslateActive();
void SetRdgParallelTranslateAllowed(bool allowed);  // false: the fix stays off whatever the ini says
// memory_monitor.cpp: the largest dedicated video memory of the PC's hardware GPUs in MB (0 = not known yet; asked once, from
// the monitor thread: loads dxgi.dll), and its name.
uint64_t LargestGpuMemoryMB(const char** name);
// translate_defrag_guard.cpp: D3D12 buffer-pool defragmentation paused while parallel translate is on
bool FindPoolDefragSwitch();
void SetPoolDefragPaused(bool paused);           // live; paused again if the engine's settings switch it back on
bool PoolDefragPausedFor(int ms);                // paused, and for at least ms milliseconds
bool PoolDefragSwitchFound();
bool InstallDescriptorHeapGuard();               // parallel_translate.cpp; safe at any time (one vtable slot)
uint64_t DescriptorHeapGuardHits();

// Must run before the game's renderer starts (it detours a function). rhiMayBeRunning: we were not
// loaded from DllMain, so only install if the exe shows that no RHI exists yet.
bool InstallRdgSubmitBatching(bool rhiMayBeRunning);
void SetRdgSubmitBatch(int maxLists, int maxAgeUs);  // switchable live; 0 = pass everything through
void CheckRdgSubmitBatching();                   // once a second
void LogRdgSubmitStats();

// beforeGameCode: loaded from DllMain. Otherwise the call is only switched if that is one atomic write.
bool ApplyClothConfigFix(bool beforeGameCode);
void SetClothConfigCacheEnabled(bool enabled);  // switchable live; off = copy every frame as before
void LogClothConfigStats();
// frozen_cloth_lod.cpp (FrozenClothStretchFix): a suspended cloth's zero-time LOD update uses the engine's per-cloth teleport
bool InstallFrozenClothStretchFix(bool beforeGameCode);  // one call redirected (only while the game starts)
void SetFrozenClothStretchFix(bool enabled);             // live, once installed
void LogFrozenClothStats();
bool InstallNpcFadeInNoRebuild(bool beforeGameCode);  // the float setter's entry redirected (only while the game starts)
void SetNpcFadeInNoRebuild(bool enabled);             // live, once installed
void LogNpcFadeInStats();

// fade_hook.cpp (the end of a transition's loading screen; PrepareCollisionBehindLoadingScreen runs from it)
struct FadeHookSites {
    uint8_t* fadeToGame;     // VLevelChangeData fade-to-game (lambda body)
    uint8_t* unfreeze;       // the game's unfreeze timer body (read for offsets, never called)
    uint8_t* exec;           // fade-to-game delegate Execute / ExecuteIfSafe (original slot values)
    uint8_t* execIfSafe;
    void** execSlot;         // their vtable slots
    void** execIfSafeSlot;
    uint32_t flagOffset, flag2Offset, timerOffset, captureOffset, modeOffset, stackNumOffset;
    uint32_t getWorldSlot;   // UObject::GetWorld vtable offset used on the VLevelChangeData
    void* execHook;
    void* execIfSafeHook;
};
bool InstallFadeHook();                       // safe at any time (two vtable slots)
bool FadeHookInfo(FadeHookSites* out);
bool FindFreezeSubsystem();                   // locates the freeze subsystem's getter and layout (start-up, no hook)
bool ReadMenuFreeze(int32_t* namedFreezes, int32_t* mode);  // game thread; false if not available
int GcPassAfterBusyNextUnits(uint64_t elapsedUs);  // gc_pass_after_busy.cpp: units the coming frame carries (1 GC pass, 2 removal)
bool GcPassAfterBusyAddRecent();                    // gc_pass_after_busy.cpp: an AddToWorld with work in the frame that just ended
double* GcPassAfterBusyDeltaTime();                // gc_pass_after_busy.cpp: FApp::DeltaTime (null when not installed)
bool InstallCapSleepSkip(bool beforeGameCode, int key);  // npc_pacing.cpp (CapSleepSkip): start-up, after InstallNpcPacing
void SetCapSleepSkip(int bits, int maxMs, int addBack);  // monitor thread, each second (live once installed; addBack: lab only)
void LogCapSleepSkipStats();                             // stats interval (no line when nothing ran)
bool InstallMenuCloseCapSkip(bool beforeGameCode);       // npc_pacing.cpp (MenuCloseCapSkip): start-up, after NpcPacing
bool NpcPacingEnsureCapRateHook(const char* key);        // npc_pacing.cpp: patches GetMaxTickRate call once (shared)
void SetMenuCloseCapSkip(bool on);                       // monitor thread, each second (live once installed)
void LogMenuCloseCapSkipStats();                         // stats interval (no line without a new close message)
bool InstallMenuCloseMessages(bool beforeGameCode);      // menu_gpu_warm.cpp: the old engine's four close handlers counted (once, start-up)
uint64_t MenuCloseMessages();                            // the counters' sum: a change is a new close message (any thread)
int MenuCloseMessageSites();                             // 1 player menu, 2 pause, 4 container / barter, 8 book

bool FindCollisionPrepare();                  // locate everything (no patching); false = fix unavailable
void SetCollisionPrepareEnabled(bool enabled);  // switchable live (needs the fade-to-game hook installed)
bool CollisionPrepareEnabled();
bool PrepareCollisionActive();           // game thread: true while an early/fade zero-dt physics flush is in flight
bool PrepareCollisionPollComplete();     // game thread: finishes + copies acceleration structure once complete; true if idle/done
bool PrepareCollisionBegin(void* world);      // game thread, before the game's fade-to-game; true = physics work dispatched
void PrepareCollisionEnd();                   // game thread, after the game's fade-to-game
void LogCollisionPrepareStats();
uint32_t FadeToGameCalls(bool* hooked);       // fade_hook.cpp: fade-to-game calls seen so far (CmdMemPregrow, DrawBehindLoadingScreen)

bool ApplyEditorIdLookupGuard();             // safe at any time (one vtable slot)
void SetEditorIdLookupGuardEnabled(bool enabled);  // switchable live; off = the game's compare unguarded
void LogEditorIdLookupGuardStats();
int EditorIdGuardFilter(const EXCEPTION_RECORD* rec, const char* key);  // the guard's exception filter

bool ApplyObjectReplaceGuard();            // start-up (one call site in StaticAllocateObject)
void SetObjectReplaceGuardMode(int mode);  // live: 1 on; lab 2 = log only
void LogObjectReplaceGuardStats();
uint8_t* FindObjectArrayFromDtor();                    // GUObjectArray from ~UObjectBase (no patching; nullptr if not exactly one match)

// pso_pool.cpp (PsoCompileThreadPool: r.pso.PrecompileThreadPoolSize set while the game starts)
bool FindPsoCompileThreadPool();           // no patching; false = unavailable (logged)
void SetPsoCompileThreadPool(int threads, int priority); // start-up, once, after InstallTaskWaitGuard: 0 = the game's, N, -1 = logical - 2;
                                                          // applied only with the guard installed in mode 1 (else logged);
                                                          // priority: the pool threads' EThreadPriority (-1 = UE's below normal)
void PsoCompileThreadPoolTick(int threads, int priority); // once a second: later ini changes are ignored (logged once), Engine.ini check
bool PsoCompileThreadPoolApplied();        // the pool size we wrote is in force (the guard must then stay in mode 1)

// indirect_args_pool.cpp (IndirectArgBufferPool: d3d12.AllowPoolAllocateIndirectArgBuffers 1 before the engine registers it)
bool FindIndirectArgBufferPool();          // no patching; false = unavailable (logged once)
void SetIndirectArgBufferPool(int key, bool beforeGameCode);  // start-up, once (Init): 1 written while the int holds the stock 0
void IndirectArgBufferPoolTick(int key);   // once a second: later ini changes only logged; a player's Engine.ini value reported

// parallel_file_reads.cpp (ParallelFileReads: several reads of a game container file in flight; the engine's reader's vtable slot)
struct ParallelFileReadsInfo {
    uint8_t* startRequests = nullptr;  // FGenericFileIoStoreImpl::StartRequests
    void** slot = nullptr;             // its vtable slot
    uint8_t* pop = nullptr;            // FFileIoStoreRequestQueue::Pop (the call the original makes)
    uint8_t* serviceNotify = nullptr;  // the generic backend's ServiceNotify (two slots after StartRequests)
};
bool FindParallelFileReads(const GameModule& game, ParallelFileReadsInfo* info);  // no patching
bool InstallParallelFileReads(int reads);  // start-up, either route: both slots replaced when reads >= 2
void SetParallelFileReads(int reads);      // live, once a second (no-op unless installed)
void LogParallelFileReadsStats();          // one line when blocks were read since the last

bool FindTaskWaitGuard();                  // no patching; false = unavailable (logged)
bool InstallTaskWaitGuard(int mode);       // one vtable slot (start-up; afterwards the mode is live)
void SetTaskWaitGuardMode(int mode);       // 0 the game's wait, 1 on, 2 measure only (ignored while PsoCompileThreadPool runs: it needs 1)
int TaskWaitGuardMode();                   // the mode now; -1 = not installed
void TaskWaitGuardTick();                  // once a second: logs waiters left without a trigger task for 1 s or more
void LogTaskWaitGuardStats();
bool TaskWaitGuardReserveWhile(bool (*isDone)(void* ctx), void* ctx, uint32_t pollMs = 1);

bool ApplyTrapTargetGuard();                       // safe at any time (one vtable slot)
void SetTrapTargetGuardEnabled(bool enabled);      // switchable live; off = the game's update unguarded
void LogTrapTargetGuardStats();
bool ApplyHavokPickWarningGuard();                    // safe at any time (one pointer)
void SetHavokPickWarningGuardEnabled(bool enabled);   // switchable live; off = the box as in the stock game
void LogHavokPickWarningGuardStats();
// horse_fade_guard.cpp (HorseFadeCrashGuard: the third-person camera's faded-horse pointer is cleared when that horse is
// destroyed, so the camera no longer fades back a freed horse after a ride; game bug, issue #38)
struct GameModule;
struct HorseFadeGuardInfo {
    uint8_t* fade;              // the camera fade's horse branch (pattern start)
    void** faded;               // the camera's faded-horse pointer (a global in .data)
    uint8_t* alphaUpdate;       // the alpha update both camera calls go to
    uint8_t* dtor;              // TESObjectREFR's destructor (its entry jumps to the guard once installed)
    const void* const* vtable;  // TESObjectREFR's vtable (stored by the destructor, checked through RTTI)
    void* hook;                 // the guard (installed state only)
    uint8_t* trampoline;        // the destructor's first bytes and a jump back (installed state only)
};
bool ApplyHorseFadeGuard();                        // start-up only (an entry jump in a destructor every reference runs)
void SetHorseFadeGuardEnabled(bool enabled);       // switchable live; off = the game's pointer is left as it is
void LogHorseFadeGuardStats();
// starlight_world_change.cpp (StarlightWorldChangeFix: the player's Light effect is sent to the Unreal side again when the
// player's pawn arrives in a new world after a door, gate or fast travel; game bug, issue #58)
struct StarlightFixInfo {
    uint8_t* handler;           // the old engine's Reverse_Post_Seamless_Pawn handler (its entry jumps to the hook once installed)
    uint8_t* remove;            // LightEffect vtable slot 15
    uint8_t* refresh;           // the actor's Light refresh
    uint8_t* destroy;           // LightEffect's light destroy (sends the stop)
    uint8_t* create;            // LightEffect's light creator (sends the start)
    uint8_t* startSite;         // the creator's Start_Light_Effect send (pattern start)
    uint8_t* stopSite;          // the destroy's stop send (pattern start)
    uint8_t* sendStart;         // the sender with type and value
    uint8_t* sendStop;          // the sender with the type only
    void* startHandler;         // the Unreal side's start handler
    void* stopHandler;          // ... and stop handler
    const char* name;           // "Start_Light_Effect"
    const void* const* vtable;  // LightEffect's vtable (RTTI-checked)
    void* const* player;        // the old engine's player pointer (.data)
    void* hook;                 // installed state only
    uint8_t* trampoline;        // installed state only
    // other characters (fix58npc): pair null = that part not found / not installed (the player's part still is)
    uint8_t* pair;              // the pawn creation, IVPairableItem slot 1 (Spawn_Paired_Actor; entry jumps to the hook once installed)
    uint8_t* pawnClass;         // the start handler's StaticClass (its pawn test)
    const void* const* actorVt;      // Actor's own table
    const void* const* characterVt;  // Character's
    const void* const* creatureVt;   // Creature's
    void* pairHook;             // installed state only
    uint8_t* pairTrampoline;    // installed state only
    void* startGuard;           // installed state only: the handler the other characters' starts are sent with
    void* creatorHook;          // installed state only: the creator's entry jump target (null: that part not patched)
    uint8_t* creatorTrampoline; // installed state only
    uint8_t* update;            // LightEffect slot 2 (the per-frame update), as the table holds it
    void* updateHook;           // installed state only: what the table's slot 2 now holds
    void** updateSlot;          // installed state only: LightEffect's table slot 2
};
bool ApplyStarlightWorldChangeFix();                   // start-up only (an entry jump in the old engine's pawn-arrival handler)
void SetStarlightWorldChangeFixEnabled(bool enabled);  // switchable live; off = the game's behaviour (nothing sent again)
void LogStarlightWorldChangeFixStats();
void LogStarlightOthersStats();         // StarlightWorldChangeFix's other-characters part (pawns made again, carried pawns, guard)
// starlight_load.cpp (StarlightLoadFix: a status-effect stop that finds nothing to stop and has no start on its way is not
// kept to switch off the next visual of that kind; game bug, issue #58: the Light spell dark after a save load)
struct StarlightLoadFixInfo {
    uint8_t* startHandler;  // the Unreal side's status-effect start handler (its entry jumps to the hook once installed)
    uint8_t* stopHandler;   // ... and stop handler
    uint8_t* stopTail;      // the stop handler's tail jump to the stop (redirected once installed)
    uint8_t* stop;          // the stop
    uint8_t* queue;         // the remove's queue of a stop for a later add (inside the remove the stop calls)
    uint8_t* addSite;       // the load callback's call of the add (redirected once installed)
    uint8_t* add;           // the add
    uint8_t* addEnd;        // the add's end check for queued stops
    uint8_t* trampoline;    // installed state only: the start handler's first 8 bytes, then a jump back
    void* startHook;        // installed state only
    void* addHook;
    void* stopHook;
    uint8_t* shaderTrigger;     // Trigger_Magic_Shader_Hit_Effect's handler (its entry jumps to the hook once installed)
    uint8_t* shaderRemove;      // Remove_Magic_Shader_Hit_Effect's handler
    uint8_t* shaderStopCall;    // ... its call of the stop (redirected once installed)
    uint8_t* shaderTrampoline;  // installed state only: the trigger handler's first 5 bytes, then a jump back
    void* shaderTriggerHook;    // installed state only
    void* shaderStopHook;
};
bool ApplyStarlightLoadFix();                   // start-up only (two entry jumps, two calls and a jump redirected)
void SetStarlightLoadFixEnabled(bool enabled);  // switchable live; off = the game's behaviour (every such stop kept)
void LogStarlightLoadFixStats();
// subtitle_setting.cpp (the in-game Subtitle Visibility option: the cvar Altar.Subtitle.Visibility; PersuasionSubtitleFix)
bool DiscoverSubtitleOption(const GameModule& game, const uint8_t** slot, const uint8_t** read);  // patterns only (read may be null)
bool FindSubtitleOption();   // start-up, once (later calls return the first result)
int SubtitleOptionOn();      // 1 on, 0 off, -1 not found / not registered yet (the key stays the game's behaviour)
// persuasion_subtitle.cpp (PersuasionSubtitleFix: one copy of the NPC's reaction line while the persuasion wheel is open,
// the persuasion screen's, with the subtitle option on; game bug, issue #57)
struct PersuasionSubtitleInfo {
    uint8_t* gate;                 // HUDSubtitleMenu::Update's gate (pattern start; located and checked, not changed)
    uint8_t* menuTile;             // the old engine's menu look-up by type
    uint8_t* hide;                 // the gate's hide branch
    const uint8_t* optionSlot;     // Altar.Subtitle.Visibility's value slot
    void* widgetHook;              // the Func set on WBP_ModernHud_Subtitle_C "Update Subtitle Visibility"
    uint8_t* widgetFunc;           // that UFunction once set (installed state)
};
bool PersuasionSubtitleDiscover(const GameModule& game, PersuasionSubtitleInfo* out);  // patterns and checks only
bool ApplyPersuasionSubtitleFix(bool widgetPart);    // start-up only; widgetPart: NpcCreationPacing's frame hook is installed
                                                     // (without it the key is not installed)
void PersuasionSubtitleFrameEnd();                    // game thread, once per frame (NpcCreationPacing's frame hook)
void SetPersuasionSubtitleFixEnabled(bool enabled);   // switchable live; off = the game's two copies
void LogPersuasionSubtitleFixStats();
// guards/paired_ref.cpp (issue #65, S-096): PairedRefLoadedGuard (ten getter calls in the old engine's replies and pairing
// actions skip what needs a reference the old engine has already released, instead of crashing)
enum PairedRefSite : int {
    kPairedRefLoaded = 0,  // ReverseAltarRefLoadedState (exe+0x6554000): the "actor loaded" write
    kPairedRefPlaced = 1,  // NotifyPrePlacedActorLoadedOnAltar (exe+0x6553E40): the "placed actor loaded" note
    kPairedRefDoor = 2,    // ReverseDoorTeleportation (exe+0x6554080): a door teleport
    kPairedRefIdle = 3,    // PlaySpecialIdle (exe+0x6556490)
    kPairedRefDock = 4,    // RequestDockingToDockActor (exe+0x65567C0): the docking actor
    kPairedRefDock2 = 5,   // RequestDockingToDockActor: the dock actor (second entry; detour)
    kPairedRefUndock = 6,  // RequestUndockingFromDockActor (exe+0x6556CB0)
    kPairedRefGetUp = 7,   // SetKnockState_GetUp (exe+0x6558420)
    kPairedRefKnockedOut = 8,  // SetKnockState_KnockedOut (exe+0x65584C0)
    kPairedRefNormal = 9,  // SetKnockState_Normal (exe+0x65585C0)
    kPairedRefSites = 10,
};
struct PairedRefInfo {
    uint8_t* handler = nullptr;  // the handler function
    uint8_t* site = nullptr;     // the bytes we write (the getter call; detours: `mov rcx,rdi; call getter`)
    uint8_t* getter = nullptr;   // exe+0xEA20E0: mov rax,[rcx]; ret
    uint8_t* exit = nullptr;     // the handler's own exit (placed, door) / cast-failed branch (dock actor)
    uint8_t* stub = nullptr;     // installed only
    bool unwind = false;         // installed detours: the stub's unwind info registered
};
bool PairedRefDiscover(const GameModule& game, int which, PairedRefInfo* out);  // self-test (no writes)
// start-up only; sites = bit mask of PairedRefSite (the self-test installs one at a time); true = at least one of them guarded
bool InstallPairedRefLoadedGuard(bool beforeGameCode, unsigned sites = ~0u);
void LogPairedRefStats();  // a [pairedref] line when a skip count changed
// guards/gone_object_command.cpp (GitHub #67, S-125): GoneObjectCommandGuard (old-engine commands to the Unreal side that
// cast their object and use a failed cast unchecked; with the object gone the handler returns instead of crashing).
// Sites 0-3: the failed cast goes into a call (that call is skipped and the handler takes its own exit); sites 4+: it is
// dereferenced at once (a detour at the merge after the cast returns through the handler's own frame).
enum GoneCmdSite : int {
    kGoneCmdPreload = 0,       // Creature_/Character_RequestPreloadCreatureOrNPCActor (exe+0x476A890): the #67 crash
    kGoneCmdReleaseItems = 1,  // Character_ReleaseCachedCreatureOrNPCInventoryItems (exe+0x4769F20)
    kGoneCmdRemoveShader = 2,  // Remove_Magic_Shader_Hit_Effect (exe+0x476A410)
    kGoneCmdHideSubtitle = 3,  // Hide_Subtitle_Handler (exe+0x4766660)
    kGoneCmdCallSites = 4,     // the sites above: a call retargeted to a return-0 stub; below: a detour at the cast's merge
    kGoneCmdMovementMetrics = 4,  // Update_Character_Movement_Metrics (exe+0x473DA40)
    kGoneCmdWeaponDrawn = 5,      // Weapon_Drawn_Sync (exe+0x4730990)
    kGoneCmdActorValues = 6,      // Update_AllActorValues / Update_EquippedEncumbrance (exe+0x4731F70)
    kGoneCmdQuiver = 7,           // Character_WeaponsUpdate_Quiver / WeaponsPairing_MainWeaponUpdate_Unequip (exe+0x4742CC0)
    kGoneCmdAmmoCount = 8,        // Ammo_Count_Update_Removed (exe+0x4739B20)
    kGoneCmdCurrentSpell = 9,     // Update_Current_Spell / Pair_Selected_Spell_Update (exe+0x472D820)
    kGoneCmdKnockExplosion = 10,  // PairKnockExplosion (exe+0x47316D0; two casts)
    kGoneCmdStopTexture = 11,     // Force_Stop_Texture_Effect (exe+0x4763EB0)
    kGoneCmdFallTimer = 12,       // ResetFallTimer (exe+0x4731B20)
    kGoneCmdCureDisease = 13,     // Cure_All_Disease_Upon_Loading (exe+0x4727840)
    kGoneCmdResetSignal = 14,     // InitLoadGame_ResetActorSignal (exe+0x4732830)
    kGoneCmdBodyUpdate = 15,      // Character_Body_Update_* (their shared body exe+0x47386E0)
    kGoneCmdCombatSet = 16,       // Signal_Player_TargetedInCombat_* (exe+0x470BEB0; RiddenHorseRemovalFix's handler)
    // gh67sites (2026-12-08): the remaining pawn / character / actor commands of S-125 that use a failed cast on every path
    kGoneCmdShieldBashCancel = 17,  // Pair_ShieldBashAnimCancel (exe+0x472D740)
    kGoneCmdReceiveTrap = 18,  // PairReceiveTrap (exe+0x472F540)
    kGoneCmdAttackReach = 19,  // Send_Attack_Reach (exe+0x4730470)
    kGoneCmdKnockSourcePos = 20,  // PairKnockExplosion_SourcePos (exe+0x4731890)
    kGoneCmdActorValues2 = 21,  // Update_AllActorValues (second handler) (exe+0x4731D00)
    kGoneCmdGroundMaterial = 22,  // SendGroundMaterialType (exe+0x4732140)
    kGoneCmdOneActorValue = 23,  // Update_OneActorValue (exe+0x4732700)
    kGoneCmdVampirism = 24,  // Vampirism_level (exe+0x4742DF0)
    kGoneCmdEffectSettingMenu = 25,  // Destroy_EffectSetting_Menu_Handler (exe+0x4761000; a VEffectSettingsMenuViewModel)
    kGoneCmdComponentCmd = 26,  // a pawn component command (exe+0x47355B0; no registered name found)
    kGoneCmdAnimTransition = 27,  // Animation_Transition_Sync (exe+0x4735650)
    kGoneCmdGhost = 28,  // Update_Ghost (exe+0x4738610)
    kGoneCmdEmotion = 29,  // Emotion_Pairing (exe+0x4735A50)
    kGoneCmdEyeHeading = 30,  // Update_EyeHeadingAndPitch (exe+0x4739E20)
    kGoneCmdDespawnArrow = 31,  // Despawn_Arrow_Projectile (exe+0x4705850)
    kGoneCmdDoorCallback = 32,  // the door teleport callback (exe+0x4708700; the null path skips only its two teleport calls)
    kGoneCmdDisableControls = 33,  // Disable_Controls (exe+0x470A470)
    kGoneCmdDoorTeleportDoor = 34,  // Send_Door_Teleportation_Request (door) (exe+0x470AFE0)
    kGoneCmdDoorTeleportA = 35,  // Send_Door_Teleportation_Request (pawn, 1) (exe+0x470AFE0)
    kGoneCmdDoorTeleportB = 36,  // Send_Door_Teleportation_Request (pawn, 2) (exe+0x470AFE0)
    kGoneCmdContinuousTrap = 37,  // Notify_Continuous_Trap (exe+0x472D190)
    kGoneCmdForceStopCast = 38,  // Send_Force_Stop_Cast (exe+0x472D930)
    kGoneCmdShieldBashResponse = 39,  // Response_Shield_Bash_Request (exe+0x472F760)
    kGoneCmdSpellCastResponse = 40,  // Response_Spell_Cast_Request (exe+0x472F820)
    kGoneCmdIdleReverse = 41,  // Signal_Dynamic_Idle_Start_For_Reverse (exe+0x4731ED0)
    kGoneCmdLifeState = 42,  // Actor_Lifestate_Pairing (exe+0x473C7F0)
    kGoneCmdStopClairvoyance = 43,  // Stop_Clairvoyance_Effect (exe+0x4773F60)
    kGoneCmdSites = 44,
};
struct GoneCmdInfo {
    uint8_t* handler = nullptr;  // the handler function
    uint8_t* site = nullptr;     // call sites: the call we retarget (E8 rel32); detour sites: the merge after the cast (jmp)
    uint8_t* helper = nullptr;   // call sites: its target, AActor::GetWorld (exe+0x2DC0350) / the subtitle view model's test
    uint8_t* exit = nullptr;     // call sites: the handler's own exit (the je after the call); detour sites: the resume point
    uint8_t* stub = nullptr;     // installed only
    uint8_t move = 0;            // detour sites: the bytes moved into the stub (whole instructions, >= 5)
    uint8_t relocKind = 0;       // detour sites: 0 none, 1 a rel32 re-aimed, 2 a jcc rel8 widened to rel32 (in the stub)
    uint8_t relocAt = 0, relocEnd = 0;  // its offset in the moved bytes, and its instruction's end
    uint8_t stubMove = 0;        // the moved bytes' length in the stub (move, + 4 for a widened jcc)
    uint8_t* cont = nullptr;     // detour sites: where the null path goes on in the handler (nullptr = it leaves by the epilogue)
};
bool GoneCmdDiscover(const GameModule& game, int which, GoneCmdInfo* out);  // self-test (no writes)
// start-up only; sites = bit mask of GoneCmdSite (the self-test installs one at a time); true = at least one of them guarded
bool InstallGoneObjectCommandGuard(bool beforeGameCode, uint64_t sites = ~0ull);
size_t GoneCmdTestBuildStub(uint8_t* out, const uint8_t* at, const uint8_t* helper, volatile uint64_t* counter);  // the stub's bytes (at = where it runs)
size_t GoneCmdTestContinue(uint8_t* out, const uint8_t* at);  // a continuing null path's bytes: mov r11,at; jmp r11 (13)
// self-test: a detour site's way out, from the unwind codes of the game's .pdata entry at `at` (chained entries followed;
// the outermost must start at `handler`): the epilogue bytes (register restores, add rsp, pops, ret) and the stub's unwind
// info (the same codes, prolog size 0); 0 = refused (a frame register, an unknown code, a handler, `at` inside a prolog)
size_t GoneCmdTestNullExit(const uint8_t* base, const uint8_t* handler, const uint8_t* at, uint8_t* epilogue, size_t epiCap,
                           uint8_t* unwind, size_t unwindCap, size_t* unwindLen);
void LogGoneCmdStats();  // a [gonecmd] line when a skip count changed
// guards/task_map_guard.cpp (S-109): TaskMapReadGuard (the old engine's lock-free task maps: the iterator and GetAt
// copy a node's task, and Insert with replace writes one, only while the node is not being removed)
struct TaskMapGuardInfo {
    static constexpr int kMaxCopies = 2;      // the template's copies: 64-bit keys (exe+0x67E0FA0), 32-bit keys
    static constexpr int kSitesPerCopy = 5;   // first-step call, found / next inline blocks, GetAt block, replace call
    static constexpr int kMaxSites = kSitesPerCopy * kMaxCopies;
    int copies = 0;
    uint8_t* assign = nullptr;                   // NiPointer assignment exe+0x65EF040
    uint8_t* callSite[kMaxCopies] = {};          // E8 at exe+0x67E105E (and the twin's)
    uint8_t* blockFound[kMaxCopies] = {};        // inline copy exe+0x67E1138 ([rbx+30h])
    uint8_t* blockNext[kMaxCopies] = {};         // inline copy exe+0x67E11C7 ([rbx+28h])
    uint8_t* blockGetAt[kMaxCopies] = {};        // GetAt's inline copy exe+0x67425BB ([rdi+28h] -> out r14)
    uint8_t* replaceSite[kMaxCopies] = {};       // E8 at exe+0x67488C8 (Insert with replace)
    uint8_t* thunk[kMaxCopies] = {};             // installed only
    uint8_t* thunkReplace[kMaxCopies] = {};
    uint8_t* stubFound[kMaxCopies] = {};
    uint8_t* stubNext[kMaxCopies] = {};
    uint8_t* stubGetAt[kMaxCopies] = {};
    uint8_t* stubs = nullptr;
    int unwindStubs = 0;                         // stubs with registered unwind info
};
bool TaskMapGuardDiscover(const GameModule& game, TaskMapGuardInfo* out);  // self-test (no writes)
bool InstallTaskMapReadGuard(bool beforeGameCode);                         // start-up only
void** TaskMapAssignIfLive(void** holder, void* const* src, uint32_t site);  // the reader guard (self-test calls it)
void** TaskMapReplaceIfLive(void** slot, void* const* src, uint32_t site);   // the replace guard (self-test calls it)
size_t TaskMapBuildCallThunk(uint8_t* out, uint32_t site, const void* fn);  // self-test: the stubs' bytes
size_t TaskMapBuildBlockStub(uint8_t* out, int kind, uint32_t site, const void* fn, const void* back);  // 0 found 1 next 2 GetAt
const RUNTIME_FUNCTION* TaskMapGameFunction(const uint8_t* base, const uint8_t* at);  // .pdata entry of a game address
size_t TaskMapStubUnwind(const uint8_t* base, const uint8_t* at, uint8_t* out, size_t cap);  // a stub's unwind info
void LogTaskMapGuardStats();  // a [taskguard] line when the skip count changed
// guards/pad_bluetooth.cpp (S-104): PadBluetoothFix (a DualShock 4 over Bluetooth is shown to the game's Sony pad library
// as a wired one: HID imports, the library's read wrapper call and its WriteFile call)
struct PadValueCaps {
    uint8_t raw[0x48];  // HIDP_VALUE_CAPS
};
struct PadBtSites {
    uint8_t* readCall = nullptr;     // the pad reader's call of the read wrapper (exe+0x6AFACBF)
    uint8_t* readWrapper = nullptr;  // exe+0x6AFDFA0
    uint8_t* writeCall = nullptr;    // the output write's FF 15 [WriteFile] (exe+0x6AF8122)
    uint8_t* isDs4 = nullptr;        // the library's DS4 check (exe+0x6AF6BC0)
    uint32_t minVersion = 0;         // its minimum HID version (decimal of the BCD value; 23)
    const uint32_t* btFlag = nullptr;  // the DualSense Bluetooth switch (diagnostic; may be null)
    void** slots[8]{};               // HID.DLL imports: GetAttributes, GetPreparsedData, FreePreparsedData, GetCaps,
                                     // GetValueCaps, GetFeature, SetFeature, GetSerialNumberString
};
bool PadBtDiscover(const GameModule& game, PadBtSites* out);  // self-test (no writes)
bool InstallPadBluetoothFix(bool beforeGameCode);               // start-up only
void LogPadBluetoothStats();  // a [padbt] line when an error count changed
// pure translations (self-test)
uint32_t PadBtCrc32(uint8_t seed, const uint8_t* p, size_t n);  // CRC-32 (IEEE) of {seed, p[0..n)}
int PadBtDs4InputToUsb(const uint8_t* bt, size_t n, uint8_t usb[64]);  // 1 = 0x11 (CRC ok), 2 = basic 0x01, 0 = CRC bad, -1 = other
bool PadBtDs4OutputToBt(const uint8_t* usb, size_t n, uint8_t* bt, size_t btLen);  // wired 0x05 -> Bluetooth 0x11 (+CRC)
bool PadBtDs4CalibrationToUsb(const uint8_t* bt, size_t n, uint8_t usb[37], bool report05);  // 0x05 (CRC) / BT 0x02 -> wired 0x02
void PadBtDs4PairingReport(const uint8_t mac[6], uint8_t out[16]);  // wired 0x12 from an address (display order)
size_t PadBtFilterFeatureValueCaps(const PadValueCaps* in, size_t n, PadValueCaps* out, size_t cap);
// guards/ridden_horse_removal.cpp (S-066): RiddenHorseRemovalFix (Destroy_Actor on a horse the Unreal player controller still
// possesses: the game's undock request first; the player controller is never destroyed there)
struct RiddenHorseInfo {
    uint8_t* handler = nullptr;     // Destroy_Actor's handler (exe+0x47282D0)
    uint8_t* site = nullptr;        // its AActor::Destroy call (exe+0x47284F8), redirected to the stub
    uint8_t* destroy = nullptr;     // AActor::Destroy (the call's original target, shape checked)
    uint8_t* quick = nullptr;       // OTA_TriggerDismount_Quick's Unreal handler (exe+0x4736C80)
    uint8_t* dockClass = nullptr;   // the class getter it tests the character with
    uint8_t* weakValid = nullptr;   // FWeakObjectPtr::IsValid (its call)
    uint8_t* request = nullptr;     // the undock request (exe+0x48CAD40), called
    uint8_t* dockEnd = nullptr;     // the dock's end (exe+0x4854FE0): read only, for FWeakObjectPtr::Get
    uint8_t* weakGet = nullptr;     // FWeakObjectPtr::Get (the dock end's first call)
    uint8_t* undockSwap = nullptr;  // the undock's controller swap (exe+0x4853A30): read only, for the horse class getter
    uint8_t* horseClass = nullptr;  // the horse class getter (exe+0x46B3F20)
    uint8_t* travelSite = nullptr;  // FSeamlessTravelHandler::Tick's RouteEndPlay(actor, LevelTransition) call (exe+0x387176E)
    uint8_t* routeEndPlay = nullptr; // AActor::RouteEndPlay (exe+0x2DC7830)
    uint8_t* combatSite = nullptr;  // the combat-set handler's AActor::GetWorld call (exe+0x470BF1C)
    uint8_t* combatSite2 = nullptr; // its second GetWorld call, at its end (exe+0x470C050)
    uint8_t* getWorld = nullptr;    // AActor::GetWorld (exe+0x2DC0350)
    uint8_t* playWorld = nullptr;   // UEngine::GetCurrentPlayWorld (exe+0x37E3350)
    uint8_t* engine = nullptr;      // GEngine (exe+0x927E7D8)
    uint8_t* avSite = nullptr;      // Update_OneActorValue's call of the component's value set (exe+0x473276C; crash1211)
    uint8_t* avSite2 = nullptr;     // Update_AllActorValues' (second handler) call of it (exe+0x4731D6D)
    uint8_t* avSet = nullptr;       // the actor-value component's value set (exe+0x48D3D20)
    uint8_t* avSite3 = nullptr;     // Update_AllActorValues' (second handler) call after its loop (exe+0x4731D84; review S1-1)
    uint8_t* avChanged = nullptr;   // its target: the component's changed-delegate broadcast (exe+0x48C2830)
    uint8_t* avEncSite = nullptr;   // Update_EquippedEncumbrance's tail jump (exe+0x4731FC4)
    uint8_t* avEnc = nullptr;       // its target: the component's encumbrance set (exe+0x48D59F0)
    uint8_t* stub = nullptr;        // installed only
    uint32_t ctrlOff = 0, compOff = 0, stateOff = 0, weakOff = 0, pcPawnOff = 0;
    uint32_t avCompOff = 0;         // VPairedPawn's actor-value component (+0x7E8); 0 = the actor-value part not found
};
bool RiddenHorseRemovalDiscover(const GameModule& game, RiddenHorseInfo* out);  // self-test (no writes)
bool InstallRiddenHorseRemovalFix(bool beforeGameCode, bool enabled);          // start-up only, then live
void SetRiddenHorseRemovalFix(bool enabled);                                    // live: AActor::Destroy as stock when off
void LogRiddenHorseRemovalStats();                                              // a line when a ridden horse was removed
// guards/effect_shader_after_load.cpp (S-111): EffectShaderAfterLoadFix (the magic shader init's Trigger call redirected: a
// script's non-persistent shader whose timeline ended before the save is not restarted at the load)
struct EffectShaderAfterLoadInfo {
    uint8_t* site = nullptr;     // the init's Trigger call (exe+0x68ABD25)
    uint8_t* trigger = nullptr;  // Trigger_Magic_Shader_Hit_Effect's sender (exe+0x68AC0D0)
    uint8_t* gate = nullptr;     // the update's remove gate (exe+0x68AC3AE)
    uint8_t* saveFilter = nullptr;  // the save filter, vtB slot 22 (exe+0x68AB380)
    uint8_t* stub = nullptr;     // installed only
    void* hook = nullptr;        // installed only
    uint32_t ownerOff = 0, efshOff = 0, targetOff = 0, elapsedOff = 0, sentOff = 0;
    uint32_t unsavedOff = 0;     // byte the save filter requires 0 (+0x58; 1 = a process enchant-shader record, never saved)
    float k1 = 0, k2 = 0;        // the update's persistence constants (1e-5, 0.2)
    size_t tailMatches = 0, gateMatches = 0, filterMatches = 0;
};
bool EffectShaderAfterLoadDiscover(const GameModule& game, EffectShaderAfterLoadInfo* out);  // self-test (no writes)
bool InstallEffectShaderAfterLoadFix(bool beforeGameCode);  // start-up only, then live
void SetEffectShaderAfterLoadFix(bool on);                  // live: the game's call when off
void LogEffectShaderAfterLoadStats();                       // a line when a played-out shader was kept off
bool EffectShaderAfterLoadKeepOff(const uint8_t* effect, uint32_t ownerOff, uint32_t efshOff, uint32_t elapsedOff, uint32_t sentOff,
                                  uint32_t unsavedOff, float k1, float k2);  // the decision (pure)
bool ApplyBowSneakAttackFix();                     // start-up (two calls on the OblivionThread's code)
void SetBowSneakAttackFixEnabled(bool enabled);    // switchable live; off = both hits as in the stock game
void LogBowSneakAttackFixStats();
// guards/persuasion_wheel_reset.cpp (PersuasionWheelResetFix, S-130: the persuasion wheel readied for the next round also
// after a round that left the wheel data unchanged; the handler's call to SetWheelInitializingData goes to a hook)
// ---- menus/map_open_page.cpp (MapOpenPageFirst) ----
struct MapOpenPageSites {
    uint8_t* refresh = nullptr;  // the open block's call of the map's on-show refresh (exe+0x65D95BD)
    uint8_t* post = nullptr;     // the post of Show_Map_Menu (exe+0x656333B)
    uint8_t* read = nullptr;     // its handler's GetCurrentPage call (exe+0x4734F6A)
    uint8_t* update = nullptr;   // Map_Update_Page's jump into SetCurrentPage with a quest page (exe+0x473928A)
    uint8_t* page = nullptr;     // Set_Map_Page's (exe+0x4733D46)
    uint8_t* set = nullptr;      // VMapMenuViewModel::SetCurrentPage (exe+0x492D0B0)
    uint8_t* handler = nullptr;  // exe+0x4734F00
    void** player = nullptr;     // the old engine's player (exe+0x941F708), asked for its cell as the open block does
    bool (*pause)() = nullptr;   // the pause menu is closing (exe+0x6727D50)
    int32_t pageOff = 0, lastOff = 0;
    // the map widget's RequestMapPositionUpdateWithGeometryValidation (exe+0x492A1D0) and its only call, in its exec thunk (exe+0x46A6E29);
    // from its code: the canvas container (+0x4D0), its SetVisibility slot (+0x2C8), the waiting flag (+0x780) and position (+0x770)
    uint8_t* request = nullptr;
    uint8_t* requestFn = nullptr;
    int32_t reqContainer = 0, reqVisSlot = 0, reqFlag = 0, reqPos = 0;
};
const char* MapOpenPageDiscover(const GameModule& game, MapOpenPageSites* out);  // patterns only; nullptr = all found, else what not
bool InstallMapOpenPageFirst(bool beforeGameCode);  // six call / jump sites, after MapIconBuildOnce (one site is shared: ours calls its hook)
void SetMapOpenPageFirst(bool enabled);             // live; off = the game's order
void LogMapOpenPageFirstStats();
// ---- guards/map_title.cpp (MapTitleFix) ----
struct MapTitleSites {
    uint8_t* setPage;   // VMapMenuViewModel::SetCurrentPage
    uint8_t* setTitle;  // ... ::SetTitleProperties
    const uint8_t* id1; // the title's two field ids (the property, its getter function)
    const uint8_t* id2;
    int32_t pageOff;
    const uint8_t* menuRet[2];  // return addresses inside the open menu's two ways to the setter: the page change that asks for a new
                                // title right after it (RegisterSendCurrentPageUpdatedHandler), the Blueprint-callable setter
};
const char* MapTitleDiscover(const GameModule& game, MapTitleSites* out);  // patterns only; nullptr = all found, else what not
bool ApplyMapTitleFix();             // start-up (one entry detour)
void SetMapTitleFix(bool enabled);   // switchable live; off = the game's call
void LogMapTitleFixStats();

bool PersuasionWheelResetDiscover(const GameModule& game, uint8_t** site, uint8_t** setter, float* tolerance);  // patterns only
bool ApplyPersuasionWheelResetFix();                   // start-up (one call in the game's code)
void SetPersuasionWheelResetFixEnabled(bool enabled);  // switchable live; off = the game's call
void LogPersuasionWheelResetFixStats();
// guards/gate_parent_state.cpp (S-113): GateParentStateFix (Oblivion-gate enable chains: SetDisabled replaced by the same
// steps plus notes, the HUD map-marker loop's disabled test, the HUD update's vtable slot for the corrections)
struct GateParentStateInfo {
    uint8_t* setDisabled = nullptr;  // exe+0x6612310
    uint8_t* sync = nullptr;         // the engine's enable-parent sync exe+0x658D8B0
    uint8_t* getExtra = nullptr;     // BaseExtraList::GetExtraData exe+0x6617370
    uint8_t* disable = nullptr;      // TESObjectREFR::Disable exe+0x657C050
    uint8_t* enable = nullptr;       // TESObjectREFR::Enable exe+0x657C3C0
    uint8_t* loopTest = nullptr;     // the HUD map-marker loop's disabled test exe+0x66FC5C8 (12 bytes)
    uint8_t* hud = nullptr;          // the HUD update exe+0x66FC120
    void** hudSlot = nullptr;        // its one vtable slot
    uint8_t* stubs = nullptr;        // installed only
    bool unwind = false;             // installed only: the loop stub's unwind info registered (crash stacks walk through it)
    size_t syncMatches = 0, setterMatches = 0, loopMatches = 0, slotMatches = 0;
};
bool GateParentStateDiscover(const GameModule& game, GateParentStateInfo* out);  // self-test (no writes)
bool InstallGateParentStateFix(bool beforeGameCode);  // start-up only, then live
void SetGateParentStateFix(bool on);                  // live: the game's handling when off
void LogGateParentStateStats();                       // a line when a gate chain was corrected
// stuck_effect_look.cpp (StuckEffectLookFix, game bug #48): the stock status-effect blueprint puts its overlay material (a MID)
// on the owner's meshes and attached actors, weapons included, but its removal skips weapons (and cannot reach a rider that
// has dismounted): those keep the look. Every blueprint call of MeshComponent.SetOverlayMaterial is seen (its exec
// function, by name and shape); at the frame end a mesh whose overlay is still a status-effect MID whose blueprint shows no
// effect any more gets the newest look under it that is still showing, else none (as the stock removal does to the rest).
struct StuckEffectLookInfo {
    uint8_t* exec;           // MeshComponent.SetOverlayMaterial's exec function (detoured)
    uint8_t* rtExec;         // PrimitiveComponent.SetVisibleInRayTracing's exec function
    uint8_t* rtSetter;       // UPrimitiveComponent::SetVisibleInRayTracing (called from its exec)
    uint8_t* markDirty;      // UActorComponent::MarkRenderStateDirty (called from the inlined overlay setter)
    uint32_t overlayOffset;  // UMeshComponent::OverlayMaterial
    uint32_t precacheSlot;   // the vtable slot the setter calls (PrecachePSOs)
    uint8_t* objectArray;    // GUObjectArray
    uint8_t* fnameCtor;      // FName(const TCHAR*, EFindName)
    uint32_t registeredByte; // UActorComponent's bRegistered byte, from MarkRenderStateDirty's own test (0: not read)
};
bool FindStuckEffectLook(StuckEffectLookInfo* out);  // locate only; false = unavailable (logged once)
uint32_t StuckEffectLookRegisteredByteOf(const uint8_t* fn);  // self-test: the bRegistered byte read from MarkRenderStateDirty's code
bool InstallStuckEffectLook(bool beforeGameCode);    // start-up (an entry detour of the exec function); needs NpcCreationPacing's frame hook
void SetStuckEffectLookFix(bool on);                 // live
void StuckEffectLookFrameEnd();                      // game thread, once per frame (NpcCreationPacing's frame hook)
void LogStuckEffectLookStats();
// guards/switch_look_restore.cpp (SwitchLookRestoreFix, S-120, GitHub #48 follow-up): the stock status-effect blueprint's
// material switch (Chameleon, Invisibility) re-snapshots a character's materials when a second switch effect starts over the
// first, so the last restore writes the first effect's instances back. Every blueprint call of PrimitiveComponent.SetMaterial
// is seen (its exec function, by name and shape); the blueprint's own two switch calls are followed per mesh slot and a
// restore about to write back that component's own instance writes the slot's remembered original instead.
struct SwitchLookRestoreInfo {
    uint8_t* exec;         // PrimitiveComponent.SetMaterial's exec function (detoured)
    uint8_t* getExec;      // PrimitiveComponent.GetMaterial's exec function (its virtual slot only)
    uint32_t setSlot;      // UPrimitiveComponent::SetMaterial's vtable slot
    uint32_t getSlot;      // UPrimitiveComponent::GetMaterial's vtable slot (setSlot - 0x10, checked)
    uint8_t* objectArray;  // GUObjectArray
    uint8_t* fnameCtor;    // FName(const TCHAR*, EFindName)
    uint8_t* preGcExit;    // the pre-collection delegate's exit, jumped to our sweep (set at install; null = not hooked)
    uint8_t* preGcStub;    // the stub it jumps to (`add rsp,20h; pop rbx; jmp [hook]`)
    void* preGcHook;       // the sweep's entry the stub jumps to
    // Phase B (gh48b): SetVisibleInRayTracing / SetRenderCustomDepth / SetDoDither's exec functions (by name and shape;
    // each piece found or not on its own, null = that piece off) and the native setters they call
    uint8_t* bitExec[3];
    uint8_t* bitSet[3];
};
bool FindSwitchLookRestore(SwitchLookRestoreInfo* out);  // locate only; false = unavailable (logged once)
bool InstallSwitchLookRestore(bool beforeGameCode);      // start-up (an entry detour of the exec function); needs NpcCreationPacing's frame hook (game thread id)
void SetSwitchLookRestoreFix(bool on);                   // live
void SwitchLookRestoreFrameEnd();                        // game thread, once per frame (NpcCreationPacing's frame hook): releases kept originals
void LogSwitchLookRestoreStats();
int SwitchLookRestoreAll();                              // game thread: every remembered slot and flag put back now (for a later
// guards/weapon_camera_state.cpp (WeaponCameraStateFix, S-078): the player camera's state machine (it lives through save
// loads) left in State.Camera.DrawingWeapon while the player's weapon is away (a load restores it put away without a
// sheathe action) keeps the on-foot weapon view, too close on a horse; after 1 s of that state's time its component's
// Reset UFunction (by name, ProcessEvent) restarts it from its initial state. No code patched.
bool InstallWeaponCameraStateFix();                  // start-up: ProcessEvent and FName's constructor by pattern; needs NpcCreationPacing's frame hook
void SetWeaponCameraStateFix(bool on);               // live
void WeaponCameraStateFrameEnd();                    // game thread, once per frame (NpcCreationPacing's frame hook); a check every 16th
void LogWeaponCameraStateStats();                    // one line when a reset happened since the last one
// guards/inventory_script_walk.cpp (InventoryScriptWalkFix, S-080, GitHub #53; game bug fix): the old engine's walk over an
// inventory's scripted items keeps its outer node, entry and inner node across each item-script run and only recounts;
// the walk's script call goes to a stub that, after the script, makes the walk's own comparisons; only when the walk would
// follow a pointer that left the list -> its own count-changed restart (ESI = -1). Otherwise nothing is written.
// The walk would follow (outer count unchanged):
constexpr int kInvWalkOuterGone = 1;   // ... the outer node, no longer in the list (freed by the script's list change)
constexpr int kInvWalkEntryGone = 2;   // ... the kept entry, no longer in the list
constexpr int kInvWalkInnerGone = 3;   // ... the inner node (inner count unchanged), no longer in the entry's list
constexpr int kInvWalkTooLong = 4;     // a list of over 2^20 nodes: damaged, left to the stock walk
bool InstallInventoryScriptWalkFix();               // start-up only (the walk's call site)
void SetInventoryScriptWalkFix(bool on);            // live, once installed
void LogInventoryScriptWalkStats();                 // a line only when a restart happened since the last one
int InventoryScriptWalkLost(void* const* listField, const void* outer, const void* entry, const void* inner, uint32_t outerCount,
                            uint32_t innerCount);  // 0 = the stock walk would read nothing that left the list
// guards/world_sound_position.cpp (WorldSoundPositionFix, GitHub #52, a game bug fix; default off until it has been tested
// in play): while Wwise loads a SoundBank (the exported AK::SoundEngine::LoadBankMemoryView / Copy, 8 overloads, entry detours),
// listed sound containers whose positioning the game's data sets to "no 3D panning" (the NPC torch-lighting sound also without
// attenuation) get the 3D flags byte of their correctly set parents; each checked by id, type, parent, attenuation and old value
struct WorldSoundTarget {
    uint32_t id;           // the container's Wwise short id
    uint8_t type;          // HIRC object type (2 sound, 5 random/sequence container)
    uint32_t parent;       // its DirectParentID
    uint32_t attenuation;  // its AttenuationID property (the distance curve it keeps)
    uint8_t oldBits, newBits;  // uBits3d as the game ships it, and as set
    const char* what;
};
extern const WorldSoundTarget kWorldSoundTargets[];
extern const size_t kNumWorldSoundTargets;
struct WorldSoundBankResult {
    uint32_t toPatch = 0, patched = 0, already = 0, mismatch = 0;  // listed objects: to change / changed / already set / differ
    uint32_t touchedMask = 0, mismatchMask = 0, alreadyMask = 0;     // bit per kWorldSoundTargets entry
    bool otherVersion = false;                                       // BKHD names another bank version: nothing read further
};
void WorldSoundScanBank(const uint8_t* data, size_t size, WorldSoundBankResult* res, uint8_t* out);  // out = data to write, or null
bool InstallWorldSoundPosition(bool beforeGameCode);  // installed at start-up (either route), entry detours of the 8 exports
void SetWorldSoundPositionFix(bool on);               // live switch: affects banks loaded afterwards (loaded ones keep their state)
void LogWorldSoundPositionStats();
bool WorldSoundPositionInfo(uint8_t* const** fns, int* n);  // self-test: the 8 hooked exports (true = installed)
bool WwiseBankWritable(const void* p, size_t n);  // every page of [p, p + n) committed and writable
// guards/swim_sound_position.cpp (SwimSoundPositionFix, S-123, found with GitHub #64, a game bug fix; default 0 until a release): in the
// bank-loader detours above (installed when either key is on), char_fol_swim's four Perspective switch containers get the
// default ThirdPerson instead of FirstPerson, so an NPC's swim strokes (no Perspective switch on its object) play the 3D
// variant; each checked by id, type, parent, one default run, its two children and its switch list
struct SwimSoundTarget {
    uint32_t id;        // the switch container's Wwise short id
    uint32_t parent;    // its DirectParentID
    uint32_t child1st;  // the FirstPerson child (2D)
    uint32_t child3rd;  // the ThirdPerson child (3D, 40 m)
};
extern const SwimSoundTarget kSwimSoundTargets[];
extern const size_t kNumSwimSoundTargets;
void SwimSoundScanBank(const uint8_t* data, size_t size, WorldSoundBankResult* res, uint8_t* out);  // masks: bit per kSwimSoundTargets entry
bool SwimSoundPositionOn();
void SwimSoundOnBank(const void* data, uint32_t size);  // from the bank-loader detours
void SetSwimSoundPositionFix(bool on);                  // live switch (needs the bank-loader hooks installed at start-up)
void LogSwimSoundPositionStats();
bool ApplyArrowHitSoundFix();                   // start-up (two calls in the game thread's hit code)
void SetArrowHitSoundFixEnabled(bool enabled);  // live; off = both posts as in the stock game
void LogArrowHitSoundFixStats();
bool InstallWaterVolumeDryGroundFix();           // start-up (vtable slots; safe at any time)
void SetWaterVolumeDryGroundFix(bool enabled);   // switchable live; off = the game's answer
void SetWaterVolumeDryGroundShallow(int tenths); // lab key WaterVolumeDryGroundShallow: the sea-level band, tenths of a uu (0 = 2.0), live
void SetWaterVolumeDryGroundBandBody(bool needNoBody);  // lab key WaterVolumeDryGroundBandBody (default 0), live
void SetWaterVolumeDryGroundFoot(bool on);       // lab key WaterVolumeDryGroundFoot (default 1): the footsteps part, live
void WaterVolumeDryGroundTick();                 // monitor thread: finds the FName pool, a [drywater] line when the count grew
// saves/save_thumb_leftover.cpp (SaveThumbLeftoverFix, shot130q; a game bug fix, also without the mod)
struct SaveThumbLeftoverSites { uint8_t* serviceBind; uint8_t* addRawCall; uint8_t* callback; uint8_t* removeCall; uint8_t* engineDelegate; uint8_t* rawExec; };
const char* SaveThumbLeftoverDiscover(const GameModule& game, SaveThumbLeftoverSites* out);  // nullptr = all found (self-test too)
bool InstallSaveThumbLeftoverFix(bool beforeGameCode);  // start-up: two calls redirected
void SetSaveThumbLeftoverFix(bool on);                  // live once installed
void LogSaveThumbLeftoverStats();
uint8_t* SaveThumbLeftoverResolve(uint8_t* p);          // the game's Remove when p is our redirect (SaveThumbnailAsync's check)
uint8_t* SaveThumbLeftoverFind(const uint8_t* delegate, uint64_t handle);  // the bound instance with that handle, or nullptr
bool SaveThumbLeftoverShouldRemove(bool on, uint64_t handle, uint64_t boundHandle, DWORD boundThread, DWORD thread, bool foundRawExec);
// menus/menu_shot_rebind.cpp (MenuShotRebindFix, shotlistener; a game bug fix, also without the mod)
struct MenuShotRebindSites { uint8_t* request; uint8_t* addCall; uint8_t* callback; uint8_t* remove; uint8_t* engineDelegate; };
const char* MenuShotRebindDiscover(const GameModule& game, MenuShotRebindSites* out);  // nullptr = all found (self-test too)
bool InstallMenuShotRebindFix(bool beforeGameCode);  // start-up: the request's AddUObject call redirected
void SetMenuShotRebindFix(bool on);                  // live once installed
void LogMenuShotRebindStats();
bool ApplyAutosaveFollowsMenu();                   // start-up (two calls on the OblivionThread's code)
void SetAutosaveFollowsMenuEnabled(bool enabled);  // switchable live; off = both autosaves as in the stock game
void LogAutosaveFollowsMenuStats();
// FrameGenCrashGuard (framegen_guard.cpp): AMD FidelityFX frame generation's command list pool waits for a free list instead of
// crashing. Installed when amd_fidelityfx_dx12.dll loads (or at once if it is loaded before the game's code runs).
bool WatchFrameGenLibrary(bool beforeGameCode);
void SetFrameGenCrashGuardEnabled(bool enabled);  // switchable live
void LogFrameGenCrashGuardStats();
// FrameGenAsyncCompute (framegen_async.cpp): frame generation's GPU work on its own queue (r.FidelityFX.FI.AllowAsyncWorkloads 1),
// set as soon as the game registers the variable, before the renderer starts. Start-up only.
bool FindFrameGenAsyncCompute();                       // locate the registration (no change); false = unavailable (logged)
bool ApplyFrameGenAsyncCompute(bool beforeGameCode);   // the thread that sets it once registered
void LogFrameGenAsyncComputeState();                   // once: whether something set it back later
// FrameGenCameraInfo (framegen_camera.cpp, optional): the camera desc AMD's ML frame generation needs (position, up/right/forward)
// linked to the game's frame generation prepare call. Installed at start-up only; afterwards the ini switches it live.
bool FindFrameGenCameraSite();                          // locate the site and the view layout (no change)
bool ApplyFrameGenCameraInfo(bool beforeGameCode);      // the stub, the call to it, the ffxDispatch counter
void SetFrameGenCameraInfoEnabled(bool enabled);        // switchable live
void LogFrameGenCameraInfoStats();
bool FrameGenLastCamera(float pos[3], float fwd[3], uint64_t maxAgeMs);  // the last FG view's camera (FrameGenCameraInfo)
// ---- framegen_pacing.cpp (FrameGenPacingTuning) ----
bool ApplyFrameGenPacingTuning(bool beforeGameCode, int mode);  // watches AMD's library load (start-up only)
void SetFrameGenPacingTuning(int mode);                          // switchable live (re-configures the swap chain)
void LogFrameGenPacingStats();
// S-060 (CmdMemPregrow): 1 = AMD's frame generation presenter can have no presents pending (generation configured off, or never
// configured, and no configure under way); 0 = it can; -1 = can't be seen (the library is loaded, its ffxConfigure not watched).
int FrameGenPresentsQuiet();
// MapOpenSplit: 0 = AMD's frame generation is on; 1 = off: AMD's seen off and no library of another maker's loaded; 2 = another maker's
// may be on (one of those libraries loaded, or AMD's not loaded: whether theirs is switched on is not known); -1 = not seen
int FrameGenState();
int FrameGenStateRule(bool watched, bool amdLoaded, bool quiet, bool otherLoaded, int layer);  // pure (self-tested); layer = GpuMenuShotLayerSeen()
uint32_t FrameGenSwitches();                 // changes of the configured frame generation state seen so far
// FrameGenOffRaceFix (S-076): frame generation configures reach AMD one at a time, and an "on" (RHI thread) that overlaps the
// game's "off" (render thread) returns OK without reaching AMD. Live; acts only once AMD's ffxConfigure is watched
// (FrameGenPacingTuning's start-up redirection, installed whatever that key's value).
// Mode 2 also keeps out a late "on": one the render thread queued before its "off" that the RHI thread runs after the "off"
// returned (an RHI thread fence queued at each "off" tells them apart); mode 1 counts those (stats line, hang record).
bool FrameGenOffRaceFixOn();
int FrameGenOffRaceFixMode();
bool FrameGenLateOnCheckAvailable();         // the late "on" check is usable (patterns found, the list not failed its check)
void SetFrameGenOffRaceFix(int mode);        // 0 off, 1 overlapping "on"s, 2 also late "on"s (needs FindImmediateCommandList)
void PrepareFrameGenLateOnCheck();           // start-up: finds the immediate command list and RHIThreadFence (pattern only)
void LogFrameGenOffRaceFixStats();
// Hang record: the last 16 frame generation configures (oldest first); compact = one line for the summary (the last 6)
size_t FrameGenConfigureRingText(char* out, size_t cap, uint64_t nowQpc, bool compact);
// For the hang record: the thread now inside AMD's frame generation configure (false = none), since when (QPC), the game's call
// site (return address) and whether it turns generation on.
bool FrameGenConfigureInside(uint32_t* tid, uint64_t* sinceQpc, uintptr_t* caller, int* on);
// The frame generation call order (configure -> prepare -> generate per frameID) seen at AMD's exports (log only)
struct FrameGenOrderStats {
    uint64_t configures = 0, prepares = 0, dispatches = 0;          // calls seen
    uint64_t inOrder = 0, noPrepare = 0, noConfigure = 0, outOfOrder = 0;  // per generation dispatch
    uint64_t idJumps = 0;                                           // prepare frameIDs that did not step by one
};
// Which AMD FidelityFX library the game loaded as amd_fidelityfx_dx12.dll, from its version resource. The
// game ships FSR 3.1.0 (1.0.0.36604); players may drop in AMD's FSR 3.1.4 DLL (1.0.1.41314, SDK 1.1.4) or the SDK 2.x
// loader (2.x) with its component DLLs.
enum class FsrLibrary { None, Game310, Sdk11Other, Sdk114, Sdk2 };
struct FsrLibraryInfo {
    FsrLibrary kind = FsrLibrary::None;
    uint16_t version[4] = {};
    bool pacingKey = false;      // the swap chain takes FRAMEPACINGTUNING (SDK 1.1.3+; known for 3.1.4 and 2.x)
    bool providerQuery = false;  // ffxQuery answers FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION (SDK 1.1.4+)
    char name[96] = {};
};
FsrLibraryInfo DescribeFsrLibrary(const void* module);  // module nullptr = the loaded amd_fidelityfx_dx12.dll

// menus/display_native.cpp (MonitorNativeFromWindows, FullscreenAllResolutions; on by default): a
// monitor's native resolution from Windows' preferred mode instead of its EDID's first timing; the fullscreen list
// without the native-aspect filter. Start-up only.
struct DisplayNativeInfoOut {
    uint8_t* callSite;         // RebuildDisplayMetrics' call to GetMonitorsInfo
    uint8_t* getMonitorsInfo;
    uint8_t* filterJump;       // the fullscreen filter's jnz
};
bool FindDisplayNative(DisplayNativeInfoOut* out);  // locate only (true if either site is found)
bool InstallMonitorNativeFromWindows();
bool InstallFullscreenAllResolutions();
void LogDisplayNativeStats();
// MonitorNativeCache (dmskip 2026-12-10, S-071): MonitorNativeFromWindows' preferred-mode answers kept per display target
// (key: the whole display path + its source / target modes, the target's monitor name record, every monitor device's
// registry values); live 0 = always ask Windows, 1 = keep, lab 2 = ask every time and compare with the kept answer.
struct MonitorNativeCacheStatsOut {
    uint64_t asked, kept, queried, verified, mismatch, hookCalls;
    double queryMs, keyMs, hookMs;
};
void SetMonitorNativeCache(int mode);
void SampleMonitorRegistry(std::vector<uint8_t>& out);  // menus/monitor_registry.cpp: every monitor device's id + registry values (empty = not all read)

// SeparableSkinAbove4K (trade-off): separable skin scattering while the render is wider than 4K (skin_separable.cpp).
void SetSeparableSkinAbove4K(bool on);            // once per second from the monitor; live
void LogSeparableSkinAbove4KStats();
void** SeparableSkinConsoleManager();             // &GConsoleManager as found from the game's lookups (null: not found)

// 1 = installed, 0 = not available (logged), -1 = the import slot is not filled yet (requireBound): call again later.
// Safe at any time (one pointer write).
int ApplyDisplayModeCache(bool requireBound);
void SetDisplayModeCacheEnabled(bool enabled);  // switchable live; off = every read goes to Windows (copies dropped)
void LogDisplayModeCacheStats();

// image_resize.cpp (MenuScreenshotFilter: the menu's screenshot goes through a same-size FImageUtils::ImageResize, pixel by pixel)
bool ApplyImageResizeFix(bool beforeGameCode);  // redirects one call (two bytes, atomic when they share a qword)
void SetImageResizeFixEnabled(bool enabled);    // switchable live; off = the game's own loop
void LogImageResizeStats();
bool ImageResizeFixInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook);
// vram_counter.cpp (VramCounterFix): the "Show VRAM" counter's query reads two adapter fields the shipping build
// never updates (0/0); with both 0, filled from the monitor thread's DXGI sample (memory_monitor.cpp)
bool ApplyVramCounterFix(bool beforeGameCode);  // redirects the query's two calls (start-up)
void SetVramCounterFix(bool on);                // live
void LogVramCounterFixStats();
bool LatestGameVram(uint64_t* used, uint64_t* budget);  // memory_monitor.cpp: last DXGI sample (bytes); false = none yet
// memory_monitor.cpp: the last sample's commit room (available commit + page file growth room) and available commit alone
// (bytes); false = no sample yet.
bool LatestCommitRoom(uint64_t* room, uint64_t* available);
// shader_screen.cpp (ShaderScreenAfterDriverChange, game bug): the start-up's Save_Settings check (which decides the
// game's first-launch shader screen) answers "no save" once after the graphics card or driver changed
bool ApplyShaderScreenAfterDriverChange(bool beforeGameCode, const wchar_t* dir);  // start-up only; dir: the DLL's folder
void ShaderScreenPrecompileFinished();  // pso_precompile.cpp: the start-up precompile ended (records a pending card/driver)
uint32_t ShaderScreenGpuVendorId();     // DXGI VendorId observed during start-up check (0 if not yet read or under test fake)
// menu_hdr_background.cpp (HdrMenuBackground, TRADE-OFF, off by default): in HDR10 the menu's background
// screenshot holds sRGB-encoded PQ values the UI shows as colour; remapped to sRGB at the same nits
bool ApplyHdrMenuBackground(bool beforeGameCode);  // redirects the handler's one ImageResize call (start-up)
void SetHdrMenuBackground(bool on);                // live
void LogHdrMenuBackgroundStats();
void HdrMenuBackgroundTable(float uiNits, uint8_t (&table)[256]);  // screenshot byte (sRGB-encoded PQ) -> sRGB at the same nits
bool HdrMenuBackgroundShotTable(uint8_t (&table)[256]);  // GpuMenuShot: the table the handler would apply now (false: none)
// (same file) HdrSaveThumbnail (TRADE-OFF, off by default): the save's screenshot callback's pixel copy
// through a wrapper that converts the holder's bytes with the same table in HDR10
bool ApplyHdrSaveThumbnail(bool beforeGameCode);   // redirects the callback's one copy call (start-up)
void SetHdrSaveThumbnail(bool on);                 // live
void LogHdrSaveThumbnailStats();
uint8_t* HdrSaveThumbnailResolve(uint8_t* p);      // the game's copy when p is the stub, else p (SaveThumbnailAsync's check)
void** HdrConsoleManager();                        // &GConsoleManager (menu_hdr_background.cpp's lookup), or null; monitor thread
// UE's ImageResize for equal sizes (2x2 box filter, truncated, alpha 255 if forceOpaque) on 4-byte FColor pixels
void BoxFilter2x2(int32_t w, int32_t h, const uint32_t* src, uint32_t* dst, bool forceOpaque);

// readback_convert.cpp (ScreenshotReadbackConvert: the menu screenshot's readback converts R10G10B10A2 to FColor one pixel at a time)
bool ApplyReadbackConvertFix(bool beforeGameCode);  // redirects the one call in RHIReadSurfaceData (start-up only)
void SetReadbackConvertMode(int mode);              // live: 0 the game's loop, 1 fast, 2 fast + verify
void LogReadbackConvertStats();
uint32_t ConvertR10G10B10A2Pixel(uint32_t p);  // FColor::MakeRequantizeFrom1010102 as UE's conversion uses it
void ConvertR10G10B10A2ToColor(uint32_t width, uint32_t height, const uint8_t* in, uint32_t srcPitch, uint32_t* out);

// screenshot_parallel.cpp (ScreenshotParallel: the menu screenshot's copies into fresh 33 MB arrays, one thread each)
bool InstallOsPageCache(bool beforeGameCode, const wchar_t* traceDir, int trace);  // os_page_cache.cpp: the OS thunks' detours (start-up)
void SetOsPageCache(int mode, int capMB, int trimSeconds, bool relief);  // OsPageCache, live (1-second tick): also trims unused blocks
void LogOsPageCacheStats();
// OsPageCacheAsyncRelease (os_page_cache.cpp): the cache's releases to Windows from one background thread
void SetOsPageCacheAsyncRelease(int mode);  // live (1-second tick, before SetOsPageCache, which applies it); needs OsPageCache installed
void OsPageCacheAsyncPause();               // a crash is being written: the thread stops, releases are made at once (any thread)
void OsPageCacheMemoryLow(bool low);        // memory_monitor.cpp, every sample: RAM or commit under 2x the relief thresholds
// Lumen zero-copy in-place virtual-reserve arena (os_page_cache.cpp <-> stream_churn.cpp).
struct LumenArenaStatsOut {
    uint64_t creates = 0, inPlaceGrows = 0, bytesAvoided = 0, normalFrees = 0, fallbacks = 0;
    uint32_t activeSlots = 0;
    bool verified = false;
};
struct LumenArenaVerifyOut {
    const uint8_t* limitSites[4] = {};   // 0xE0BF38, 0xE0C171, 0xE0AB7D, 0xE0AED6
    const uint8_t* bypassSites[2] = {};  // 0xDF1B08, 0xDF6DC0
    const uint8_t* directRet[2] = {};    // 0xDF1BC1, 0xDF1C2F
    bool verified = false;
};
bool LumenArenaAvailable();
size_t LumenArenaPageSize();
size_t LumenArenaMinBytes();
size_t LumenArenaReserveBytes();
void LumenArenaArmCreate(size_t expectedOsBytes, size_t reserveBytes);
void* LumenArenaDisarmCreate();
bool LumenArenaLookup(void* base, size_t* outCommitted, size_t* outReserved);
bool LumenArenaCommitTail(void* base, size_t oldCommitted, size_t newOsBytes);
bool LumenArenaBeginKeepFree(void* base);
bool LumenArenaCheckFreeAcked(void* base);
void LumenArenaAbortKeepFree(void* base);
void LumenArenaArmReissue(void* base, size_t expectedOsBytes);
bool LumenArenaDisarmReissue();
void LumenArenaRetireAndFree(void* base);
void LumenArenaNoteInPlaceGrow(uint64_t bytesAvoided);
void LumenArenaNoteFallback();
void LumenArenaStats(LumenArenaStatsOut* out);
size_t OsPageCacheBucketSize(size_t requested);
uint64_t OsPageCacheSmallReserveBytes(uint64_t capBytes);
// binned2_unlock.cpp: fixes stock UE 5.3 FMallocBinned2 mutex-held-across-OS-syscall bugs and AllocateImpl OOM repair.
struct Binned2UnlockInfoOut {
    uint8_t* reallocSite = nullptr;
    uint8_t* reallocLargeTarget = nullptr;
    const void* leaveCsSlot = nullptr;
    uint8_t* mallocSmallSite = nullptr;
    uint8_t* allocateImpl = nullptr;
    uint8_t* freeBundlesSite = nullptr;
    uint8_t* freeImpl = nullptr;
    uint8_t* osGranAddr = nullptr;
    uint8_t* oomJeSite = nullptr;
    uint8_t* oomCaveSite = nullptr;
    uint8_t* oomStub = nullptr;
};
bool InstallBinned2Unlock(bool beforeGameCode);
size_t Binned2UnlockBuildOomStub(uint8_t* out, const uint8_t* loopHead, const uint8_t* zeroStore);
// pso_precompile.cpp (PsoPrecompileFast: the start-up PSO precompile at UE's Fast pace outside play)
bool InstallPsoPrecompileFast(bool beforeGameCode);  // SetBatchMode's entry detour (start-up)
void SetPsoPrecompileFast(bool enabled);             // live (the game thread's timer applies it at its next check)
// Rule R1 (user decision 2026-11-11, GitHub issue 51): the faster pace only while TaskWaitDeadlockGuard is installed and on
// (its mode 1); without it (the OBSE64 route, TaskWaitDeadlockGuard=0 or unavailable, mode 0 or 2) the game's own pace.
bool PsoPaceInstall(bool keyOn, int taskWaitGuardMode);  // start-up: detour SetBatchMode at all (key on, guard installed: mode >= 0)
bool PsoPaceAllowed(bool keyOn, int taskWaitGuardMode);  // the faster pace now (key on, guard in mode 1)
void ApplyPsoPrecompileFast(bool keyOn, int taskWaitGuardMode);  // live: SetPsoPrecompileFast(PsoPaceAllowed(..)), a log line
                                                                 // when the guard's mode turns the faster pace off or on again
void SetPsoPrecompileFastInGameMenus(bool enabled);  // live: Fast also in menus after play started (default: the game's pace)
void SetPsoPrecompileScreenHold(bool on);  // ShaderScreenAfterDriverChange: UE's Fast, no cold guard, until the main menu
void LogPsoPrecompileStats();
struct PsoPrecompileInfoOut {
    uint8_t* setBatchMode;
    uint8_t* trampoline;
    void** singleton;          // static FShaderPipelineCache*
    uint32_t flagOffset;       // bHasShaderPipelineTask
    uint32_t* batchSize;
    float* batchTime;
    void* hook;
    void* timerProc;
    int requested, applied, inPlay;
    bool timerRunning;
    uint64_t switchesFast, handBacks, replaced, fastMs, doneMs;
    bool bounded;              // the faster pace runs with the bounded render-thread budget (not UE's Fast values)
    bool cold;                 // this precompile was found slow (cold driver cache): the game's own pace until it ends
    int64_t* active;           // TotalActiveTasks (null: not found)
    const char* coldWhy;       // which cold-cache guard tripped ("" while none)
    int driverThreads;         // the driver's compile threads held now (monitor thread)
    int driverSearches;        // searches for them in this precompile
    bool driverGaveUp;         // none found in three searches: no driver-thread guard for this precompile
    double driverSearchMs;     // the last search's duration
};
bool PsoPrecompileInfo(PsoPrecompileInfoOut* out);
void SetPsoPrecompileFastBudget(float ms, int coldQueue);  // live: render-thread ms per frame at the faster pace; the queue that
                                                           // means a cold driver cache (0: no cold-cache guard at all)
void SetPsoPrecompileLoadingBatch(int batch);              // warm-cache BatchSize behind opaque loading screens (0 = off)
void PsoPrecompileLoadingTick(bool loadingActive);         // game thread, once per frame (from LoadFastFrameEnd)
void PsoPrecompileWatchDriver();               // monitor thread, once a second: the driver's compile threads (cold-cache guard)
// anim_teardown.cpp (AnimTeardownParallel, lab prototype: dying NPC animation data's interpolators on helper threads; off by default)
bool FindAnimTeardownParallel();                         // locate and verify everything (no patching)
bool InstallAnimTeardownParallel(bool beforeGameCode);   // start-up only (three calls redirected)
void SetAnimTeardownParallel(int mode);                  // live: 0 off, 1 on
void LogAnimTeardownParallelStats();
// cell_buffer.cpp (CellBufferPacedEvict CellBufferPacedEvict, lab prototype): spare exterior cell buffer slots, overflow evicted one
// cell per OT frame after a crossing
bool FindCellBufferPacedEvict();                          // locate and verify everything (no patching)
bool InstallCellBufferPacedEvict(bool beforeGameCode);   // start-up only (before the TES constructor; last: chains detours)
void SetCellBufferPacedEvict(int mode);                  // live: 0 crossing-frame teardown (as the game), 1 paced
void SetCellBufferEvictDelay(int ms);                    // CellBufferEvictDelayMs (live): the paced drain starts ms after a crossing
void LogCellBufferPacedEvictStats();
// npcs/cell_evict_split.cpp (CellEvictSplit, flightrest / evfix 2026-11-13; public 1.5.0): a paced unload's actors' 3D first
struct GameModule;
bool CellEvictSplitFind(const GameModule& game, uint32_t out[4]);  // self-test: 3D removal, lock, unlock, player (RVAs)
bool CellEvictSplitFindGates(const GameModule& game, uint32_t out[3]);  // self-test (rev96f B1): arrow count, ProcessLists, MagicHitEffect RTTI
bool InstallCellEvictSplit();                          // start-up (pattern only, no code written); false: the key stays off
void SetCellEvictSplit(int perStep);                   // live: actors cleared per OT frame (0-8), 0 = off; 0 when not found
bool CellEvictSplitStep(uint8_t* cell);                // OT, cell_buffer.cpp's paced Trim: true = a step ran, the cell stays
bool CellEvictSplitTookFrame();                        // OT, cell_buffer.cpp: a step ran in this OT frame (clears it)
void CellEvictSplitForget();                           // OT, cell_buffer.cpp (fix102 N1): a non-paced Trim ran (budget reset)
void LogCellEvictSplitStats();
// settings/hdr_menu.cpp (HdrMenuRows, off by default): an HDR section on the game's PC Graphics page
// (a new settings table and category row, in memory; game thread): HDR, peak, paper white, black floor, mid-tone
struct HdrMenuInfoOut {
    uint8_t* fromString;   // FText::FromString(const FString&)
    uint8_t* fnameCtor;    // FName(const TCHAR*, EFindName)
    uint8_t* malloc;       // FMemory::Malloc
    uint8_t* free;         // FMemory::Free (checked: the same GMalloc)
    uint8_t* gmalloc;
    uint8_t* objectArray;  // GUObjectArray
    uint8_t* setter;       // Altar's command setter (the HDR variables synced to the shown state once)
    uint8_t* addOrUpdate;  // UAltarGameUserSetting::AddOrUpdateSettingsToSave
    uint8_t* saveWriter;   // the settings save's writer (Save_Settings slot)
    const uint8_t* saveSlot;  // its slot name FString
    uint8_t* spawnObject;  // UGameplayStatics::SpawnObject (NewObject for the HDR section's table)
};
bool FindHdrMenu(HdrMenuInfoOut* out);   // locate only; false = unavailable (logged)
bool InstallHdrMenu(bool hdrRows, bool rayReconstruction, bool hudAspect, bool beforeGameCode);  // start-up, the parts that are on (needs NpcCreationPacing's frame hook)
uint8_t* FindProcessEvent();                       // HudAspectRow: UObject::ProcessEvent by its prologue, or null
uint8_t* FindFNameCtor();                          // FName(const TCHAR*, EFindName) by its pattern, or null (StuckEffectLookFix)
void MenuLoadKeepFrame();                          // MenuLoadPreload (dlgedge): game thread, once per frame (NpcCreationPacing's frame hook)
void SetMenuLoadPreload(int on);                   // MenuLoadPreload: live
bool MenuLoadPreloadLocate(const GameModule& game, uint8_t** fn, uint8_t** freeFn);
std::wstring GameUserFolder();                     // the game's own "...\Documents\My Games\Oblivion Remastered\" (via local AppData), or empty
float HudPadding(float w, float h, float scale, float aspect);  // HudAspectRow: Slate padding per side for a centred box (-1: no viewport)
constexpr float kHdrBlackFloorMin = -8.f, kHdrBlackFloorMax = -1.f;  // HdrMenuRows: Black Floor's range (log10 nits, whole steps)
bool HdrBlackFloorFromSaved(double saved, float* out);  // a saved Black Floor in range, rounded to a whole step; false outside it
void HdrMenuFrameEnd();                  // game thread, once per frame (NpcCreationPacing's frame hook)
void HdrMenuMonitorTick();               // monitor thread, every second (its first tick reads Save_Settings.sav)
// render/hdr_gamma.cpp (HdrGamma22, TRADE-OFF, off by default): the HDR tone curve's darks re-decoded as
// gamma 2.2 (an SDR monitor's) instead of sRGB, by refitting the curve's spline in its parameter block (no code patched)
struct HdrGammaInfoOut {
    uint8_t* getter;   // the tone-curve block's getter (every pass copies the block through it)
    uint8_t* block;    // the block (20 floats, .data)
    uint8_t* builder;  // the tone-scale parameter build (its 4.8 / 1.55 mid-point stores)
};
bool FindHdrGamma(HdrGammaInfoOut* out);  // locate only
bool InstallHdrGamma();                   // start-up (needs NpcCreationPacing's frame hook); nothing written while off
void SetHdrGamma22(bool on, int whiteX10);  // monitor thread (live); W = whiteX10 / 10 x the Mid-Tone
void HdrGammaFrameEnd();                  // game thread, once per frame (NpcCreationPacing's frame hook)
void HdrGammaMonitorTick();               // monitor thread, every second: fits a pending curve
void LogHdrGammaStats();

bool BuildCellBufferClampStub(uint8_t* mem, const void* grids, const void* bound, const void* back, uint32_t spareMultiplier = 1);  // mem: 2 pages
uint32_t CellBufferSpareMultiplier(uint64_t totalRamMB);  // RAM-scaled headroom multiplier (2/3/4 x (2g-1))
struct CellBufferInfoOut {
    uint8_t *clamp, *grids, *bound, *insert, *teardown, *dataHandler, *grid, *site1Ret, *site2Ret, *tesSlot, *flagsSlot,
        *writeSetting;
};
bool CellBufferTestInfo(CellBufferInfoOut* out);
bool ApplyScreenshotParallelFix(bool beforeGameCode);  // patches the copy calls, the readback row loop, the zero fill (start-up)
void SetScreenshotParallel(int mode);                  // live: 0 the game's way, 1 helpers + zero fill skipped
bool ScreenshotParallelOn();
void LogScreenshotParallelStats();
// string_table_memo.cpp (StringTableMemo, ftextmemo 2026-11-25): FStringTableEngineBridge::GetAssetReference's answers kept
uint8_t* StringTableMemoFind(const GameModule& game);  // the function by its byte pattern (nullptr unless found once)
bool InstallStringTableMemo(bool beforeGameCode);      // its entry detour (start-up; an aligned 5-byte jump, also safe late)
void SetStringTableMemo(int mode);                     // live: 0 off, 1 on (lab 2 verify)
void LogStringTableMemoStats();
// item_sort_memo.cpp (ItemSortMemo, oldmenufix 2026-12-11, S-051): the container item list sort's condition answers kept per entry
struct ItemSortMemoSites {
    uint8_t* function = nullptr;    // Update_Container_Menu_Item_List_Handler (the old engine's container list build)
    uint8_t* begin = nullptr;       // its call before the first entry (memory emptied)
    uint8_t* healthNew = nullptr;   // the insertion scan's condition call for the new item
    uint8_t* healthList = nullptr;  // ... for the list item
    uint8_t* end = nullptr;         // its call after the clean-up (memory emptied)
    uint8_t* health = nullptr;      // the condition function both calls reach
    uint8_t* beginTarget = nullptr;
    uint8_t* endTarget = nullptr;
};
bool ItemSortMemoFind(const GameModule& game, ItemSortMemoSites* out);  // all by byte pattern, in one function (false otherwise)
bool InstallItemSortMemo(bool beforeGameCode);  // the shared window + two call sites to a thunk (start-up only; late: refused)
void SetItemSortMemo(int mode);      // live (next list build): 0 off, 1 on (lab 2 verify)
void LogItemSortMemoStats();
void ItemSortMemoBuildBegins(DWORD tid);  // container_list_window.cpp's begin / end, on the build's thread
void ItemSortMemoBuildEnds();
// container_list_window.cpp (tilefastbuild 2026-12-11, S-051): the container list build's begin / end calls, shared by
// ItemSortMemo and ItemTileFast (written once; a nested build or a skipped end closes the window: both keys stock)
struct ContainerListWindowSites {
    uint8_t* function = nullptr;     // Update_Container_Menu_Item_List_Handler (exe+0x675C060 in build 19115871)
    uint8_t* begin = nullptr;        // its call of exe+0x6778B00 (exe+0x675C133)
    uint8_t* end = nullptr;          // its call of exe+0x6759970 (exe+0x675D20E)
    uint8_t* beginTarget = nullptr;
    uint8_t* endTarget = nullptr;
};
bool ContainerListWindowFind(const GameModule& game, ContainerListWindowSites* out);
bool InstallContainerListWindow(bool beforeGameCode);  // once (the second key gets the first one's result); late: refused
bool ContainerListWindowInstalled();
uint64_t ContainerListWindowsClosedEarly();
// item_tile_fast.cpp (ItemTileFast, tilefastbuild 2026-12-11, S-051): the list build's re-use walk skipped when the list
// starts empty (L9) and the scroll-bar name search remembered inside one build (L2b)
struct ItemTileFastSites {
    uint8_t* listBuild = nullptr;  // the container list build (the window's function)
    uint8_t* count = nullptr;      // the stale-marking loop's call of has-trait 0xFB8 (exe+0x675C642), one per child at the start
    uint8_t* hasTrait = nullptr;   // exe+0x66F27F0
    uint8_t* marker = nullptr;     // the stale mark constant (-99.0f) the walk compares 0xFAA with
    uint8_t* walk = nullptr;       // the re-use walk's `mov r12,[rax+70h]; test r12,r12` (exe+0x675C85F, 7 bytes)
    uint8_t* create = nullptr;     // the new-tile call (exe+0x675C94E)
    uint8_t* tileMaker = nullptr;  // exe+0x675A2F0
    uint8_t* inst = nullptr;       // its item template call (exe+0x675A41E)
    uint8_t* instFn = nullptr;     // exe+0x66F9590
    uint8_t* dfs = nullptr;        // the name look-up's search call (exe+0x66F255A)
    uint8_t* dfsFn = nullptr;      // exe+0x66F5550
    uint8_t* lookup = nullptr;     // exe+0x66F2470
};
bool ItemTileFastFind(const GameModule& game, ItemTileFastSites* out);  // all by byte pattern, cross-checked (false otherwise)
bool InstallItemTileFast(bool beforeGameCode);  // the shared window + four sites (start-up only; late: refused)
void SetItemTileFast(int mode);       // live (next list build): 0 off, 1 on (lab 2 verify)
void LogItemTileFastStats();
void ItemTileFastBuildBegins(DWORD tid);
void ItemTileFastBuildEnds();
// map_icon_build_once.cpp (MapIconBuildOnce, mapbuild4 2026-12-13, S-051): the old engine's world-map marker build runs three
// times in one map open; builds 2 and 3 keep build 1's marker tiles (teardown skipped, template calls answered from build 1)
struct MapIconBuildOnceSites {
    uint8_t* ui = nullptr;         // the old interface update (exe+0x65D74D0): entry detour (7 bytes) = the window
    uint8_t* show = nullptr;       // its open block: the map's on-show refresh call (exe+0x65D95BD -> exe+0x66FB900)
    uint8_t* page2 = nullptr;      // Set_Map_Page calls (exe+0x65D96F8 / exe+0x65D9704 -> exe+0x6563550)
    uint8_t* page4 = nullptr;
    uint8_t* all = nullptr;        // "update all player pages" (exe+0x65D9779 -> exe+0x656C200)
    uint8_t* showFn = nullptr;
    uint8_t* pageFn = nullptr;
    uint8_t* allFn = nullptr;
    uint8_t* build = nullptr;      // the marker build exe+0x6565BC0
    uint8_t* buildPage = nullptr;  // its call in Set_Map_Page (exe+0x6563690)
    uint8_t* buildCur = nullptr;   // its call in Update_Current_Page (exe+0x65638A0)
    uint8_t* tear = nullptr;       // the teardown's `mov rbx,[rax+68h]; test rbx,rbx` (exe+0x65661C3, 7 bytes)
    uint8_t* resume = nullptr;     // past the teardown's list clear (exe+0x65661FE)
    uint8_t* inst[4] = {};         // the four map_world_icon template calls (exe+0x6566271, 0x65669FD, 0x6566D02, 0x65673D1)
    uint8_t* instFn = nullptr;     // exe+0x66F9590
    uint8_t* post = nullptr;       // the icon list's post call (exe+0x6567A37)
    uint8_t* postFn = nullptr;     // exe+0x655B3B0
    // phase b, the fourth build (mapfourth 2026-12-14): found when all of these are (else only the block's builds take part)
    bool fourth = false;
    const char* fourthWhy = nullptr;  // why not found (log line)
    uint8_t* upd = nullptr;        // the page update exe+0x65633B0 (VMapMenuHandlers::UpdatePage's callee)
    uint8_t* updBuild = nullptr;   // its call of the marker build (exe+0x65634ED)
    uint8_t* setF = nullptr;       // the float trait setter exe+0x66F55C0 (entry detour, 6 bytes)
    uint8_t* setS = nullptr;       // the string trait setter exe+0x66F5630 (entry detour, 6 bytes)
    uint8_t* buildEnd = nullptr;   // the build's .pdata end (its own trait writes' return addresses)
};
bool MapIconBuildOnceFind(const GameModule& game, MapIconBuildOnceSites* out);  // all by byte pattern, cross-checked
bool InstallMapIconBuildOnce(bool beforeGameCode);  // thirteen sites + four for the fourth build (start-up only; late: refused)
void SetMapIconBuildOnce(int mode);   // live (next interface update): 0 off, 1 on (lab 2 verify, lab 3 block builds only)
void SetMapTileCarry(int mode);       // MapTileCarry (tilecarry): live, 0 off, 1 on (lab 2 verify); no effect without the fourth build
void LogMapIconBuildOnceStats();
// map_open_split.cpp (MapOpenSplit, mapopensplit 2026-12-14, S-051 D5): the map open's marker attach (the shell show's UI
// context push) held to the next frame's start, the session ended at the open command, the shell's fades held one frame
struct MapIconWork {  // map icon lists built so far by MapPopupSpread's hooks (counts and time), and lists that reused their icons
    uint64_t lists = 0, entries = 0, us = 0, reused = 0;
};
struct MapIconCarry {  // MapOpenSplitIcons: what happened to the lists that waited for the replay
    int waiting = 0;             // lists still waiting when the replay began
    int readers = 0;             // calls let through without building (their answer does not depend on the icons)
    int early = 0, earlyWhy = 0;  // lists built before the replay, and the first reason
    int gone = 0;                // lists whose map widget was gone
};
struct MapOpenSplitSites {
    uint8_t* exec = nullptr;       // the handler-call command's Execute exe+0x4590DA0
    void** execSlot = nullptr;     // ... its vtable slot (exe+0x8613408)
    uint8_t* handler = nullptr;    // the map open handler exe+0x4734F00
    uint8_t* show = nullptr;       // the shell show it calls exe+0x470F320
    uint8_t* siteCall = nullptr;   // the push's call in it exe+0x470F4B8 (the held call; return address +5)
    uint8_t* push = nullptr;       // the UI context push exe+0x45B46C0 (entry detour, 6 bytes)
    uint8_t* pop = nullptr;        // the UI context pop exe+0x45B8950 (entry detour, 5 bytes)
    uint8_t* menuMode = nullptr;   // menu mode exe+0x48CE8E0
    uint8_t* set[3] = {};          // HUD / reticle IsMenuMode, menu visibility setters (entry detours, 10 bytes)
    uint32_t setOff[3] = {};       // ... their byte fields (+0x151 / +0x129 / +0x112)
    uint8_t* tick = nullptr;       // UUMGSequencePlayer::Tick exe+0x2B559E0 (entry detour, 6 bytes)
    uint32_t tickComp = 0, tickFlags = 0, tickStatus = 0;  // BlockedDeltaTimeCompensation, the flag byte, PlayerStatus
};
const char* MapOpenSplitFindSites(const GameModule& game, MapOpenSplitSites* out);  // nullptr = all found; else what not
bool InstallMapOpenSplit(bool beforeGameCode, bool pacingHooked);  // start-up only; needs NpcCreationPacing
void SetMapOpenSplit(int mode, int marginMs);  // live: 0 off, 1 on (lab 2 every eligible open, lab 3 verify)
void SetMapOpenSplitIcons(int on);             // MapOpenSplitIcons: live 0 / 1 (needs MapOpenSplit and MapPopupSpread with 1)
void LogMapOpenSplitStats();
void MapOpenSplitFrameEdge();      // npc_pacing.cpp: MaxTickRateHook's entry, game thread (frame bookkeeping)
void MapOpenSplitEdgeReplay(uint64_t movedUs = 0, uint64_t picturesUs = 0);  // npc_pacing.cpp: MaxTickRateHook, after LedgerSleepBegin, before the cap's wait (the
bool NpcPacingCapHooked();            // npc_pacing.cpp: the frame-rate cap hook (MaxTickRateHook) is installed
void MapOpenSplitFrameStart();     // npc_pacing.cpp: FrameRun's start (fallback replay)
void MapOpenSplitBeforeSession();  // npc_pacing.cpp: another pairing session runs on the game thread (replay first)
struct MapOpenSplitPrediction {
    uint64_t f1, f2, f3, f4, stock;  // the split's frames 1-4 and the stock open frame, us
};
// render/capture_shadow_pool.cpp (CaptureShadowPoolKeep, maplocal 2026-12-15, S-051)
struct CaptureShadowPoolSites {
    uint8_t* call = nullptr;        // the deferred renderer's call of the shadow map set-up (exe+0x1D5C07E)
    uint8_t* initialize = nullptr;  // ... its target, FVirtualShadowMapArray::Initialize (exe+0x242FB10)
    uint32_t field = 0;             // the cache manager's page texture (0xB0)
};
const char* CaptureShadowPoolFind(const GameModule& game, CaptureShadowPoolSites* out);  // nullptr = all found
bool InstallCaptureShadowPool(bool beforeGameCode);
void SetCaptureShadowPool(int mode);
void CaptureShadowPoolFrameEnd();  // GT, NpcCreationPacing's frame end: a texture no world view came back for
void LogCaptureShadowPoolStats();
bool SceneCaptureFlagOffset(const GameModule& game, uint32_t* out);  // FSceneView::bIsSceneCapture's place in a view, from the same call
// render/capture_fsr_skip.cpp (CaptureFsrCopySkip, maplocal3 2026-12-16, S-051)
struct CaptureFsrSites {
    uint32_t capture = 0;           // FSceneView::bIsSceneCapture (0x1ABA)
    uint32_t viewInfo = 0;          // ... bIsViewInfo, right before it (0x1AB9)
    uint32_t family = 0;            // ... Family (0x10)
    uint32_t upscaler = 0;          // FSceneViewFamily::TemporalUpscalerInterface (0x118)
    uint8_t* passConfig = nullptr;  // GetMainTAAPassConfig (exe+0x21DA8B0)
};
const char* CaptureFsrFind(const GameModule& game, uint8_t* postRenderOpaque, CaptureFsrSites* out);  // nullptr = all found
bool InstallCaptureFsrSkip(uint8_t* postRenderOpaque, bool slotHooked);
void SetCaptureFsrSkip(int on);
bool CaptureFsrSkipNow(const void* views);  // render thread, from water_info.cpp's FsrHook
void LogCaptureFsrSkipStats();
// memory/transient_heap_keep.cpp (TransientHeapKeepMB, maplocal3 2026-12-16, S-051)
struct TransientHeapKeepSites {
    uint8_t* collect = nullptr;  // FRHITransientHeapCache::GarbageCollect (exe+0x1CBFB00)
    uint8_t* acquire = nullptr;  // ... Acquire's walk over the free list (exe+0x1CBD632)
    void** slots[8] = {};        // the vtable slots that hold GarbageCollect
    int slotCount = 0;
};
const char* TransientHeapKeepFind(const GameModule& game, TransientHeapKeepSites* out);  // nullptr = all found
bool InstallTransientHeapKeep(bool beforeGameCode);
void SetTransientHeapKeep(int mb, bool relief);  // monitor thread, once a second
int TransientHeapKeepBudgetStep(int mb, bool relief, uint64_t vram, uint64_t vramBudget);
void LogTransientHeapKeepStats();
// preview_refresh_once.cpp (MenuPreviewRefreshOnce, mapplay 2026-12-15, S-051)
struct PreviewRefreshOnceSites {
    uint8_t* call = nullptr;         // the virtual call in RefreshAppearance's exec thunk (exe+0x46B2B7E)
    uint32_t slot = 0;               // its vtable offset (0xAA8)
    uint8_t* activated = nullptr;    // the player menu shell's NativeOnActivated (exe+0x48EBDD0)
    void** activatedSlot = nullptr;  // ... its vtable slot (exe+0x7C81E10)
    uint32_t effect = 0;             // the character's running status effect (0xCF0), from its texture-effect relay exe+0x484EA90
};
const char* PreviewRefreshOnceFind(const GameModule& game, PreviewRefreshOnceSites* out);  // nullptr = all found
bool InstallPreviewRefreshOnce(bool beforeGameCode, bool pacingHooked);
void SetPreviewRefreshOnce(int mode);
void SetPreviewRefreshLater(int mode);   // MenuPreviewRefreshLater (mapmargin, S-051): monitor thread, live once the key above is installed
uint64_t PreviewRefreshFrameEdge();         // npc_pacing.cpp, game thread: the frame is handed over (or the next one's first pairing run)
void LogPreviewRefreshOnceStats();
size_t PreviewRefreshOnceStub(uint8_t* stub, void* hook);  // the call site's stub (self-test: run on test memory)
bool PreviewRefreshLaterFind(const GameModule& game, uint8_t** owner, uint8_t** service);  // the screenshot service's two getters
// map_local_capture.cpp (MapLocalCaptureLazy, mapcapbuild 2026-12-13, S-051): the local map's two scene captures
// (ULocalMapManager TriggerLocalMapMode / QuitLocalMapMode)
struct MapLocalCaptureSites {
    void** trigEntry = nullptr;    // TriggerLocalMapMode's code slot in the manager's native table (exe+0x7B44D68)
    void** quitEntry = nullptr;    // QuitLocalMapMode's (exe+0x7B44D48; found for its impl, not written)
    void** readEntry[5] = {};      // the map widget's Load/Get texture natives (LoadSecondPassRenderTarget first)
    uint8_t* trigImpl = nullptr;   // exe+0x48445A0
    uint8_t* quitImpl = nullptr;   // exe+0x483A290
    void** initEntry = nullptr;    // the map widget's InitializeMapWidget_LocalMap code slot (exe+0x7CD4088)
    uint8_t* initTrigCall = nullptr;  // InitializeMapWidget_LocalMap's own call of the Trigger impl (exe+0x4920DF2)
    uint8_t* initQuitCall = nullptr;  // ... and of the Quit impl right after it (exe+0x4920DFA; checked, not written)
    uint8_t* swapCall = nullptr;   // Trigger's per-primitive material swap call (exe+0x48446FF -> exe+0x483FA40)
    uint8_t* capCall[2] = {};      // Trigger's CaptureScene calls on the depth / base-colour component (exe+0x4844930 / +0x4844984)
    uint8_t* swapFn = nullptr;     // exe+0x483FA40
    uint8_t* restoreFn = nullptr;  // exe+0x483FD40 (the swap's way back, also QuitLocalMapMode's; per map entry)
    uint8_t* captureFn = nullptr;  // USceneCaptureComponent2D::CaptureScene (exe+0x30691B0)
    float* posX = nullptr;         // the player position Trigger reads (exe+0x8FAA488 / +0x8FAA48C)
    float* posY = nullptr;
    uint8_t* angOn = nullptr;      // its angle flag and value (exe+0x941DA39 / +0x941DA3C)
    float* ang = nullptr;
    uint32_t pageOff = 0;          // VMapMenuViewModel's current page byte (+0xE0, from GetCurrentPage's getter)
    // how Trigger tells an interior: the manager's world +0xB0, its game instance +0x1B8, exe+0x4702970 of it, the level +0x78, its byte +0xBB
    uint32_t placeWorld = 0, placeGame = 0, placeLevel = 0, placeByte = 0;
    uint8_t* placeFn = nullptr;
    uint8_t* openRet = nullptr;    // the map key's open handler after its "show" call (exe+0x4735027)
};
// nullptr = all found, else what is missing; live = also accept table entries another fix already wrapped
const char* MapLocalCaptureFind(const GameModule& game, MapLocalCaptureSites* out, bool live);
bool InstallMapLocalCapture(bool beforeGameCode);  // seven native-table entries + four call sites (start-up only; late: refused)
void SetMapLocalCapture(int lazy);    // live once installed
void SetMapLocalCaptureOnce(int mode);  // MapLocalCaptureOnce (maplocal2): live once installed
void SetMapLocalCaptureInsideLater(int on);  // MapLocalCaptureInsideLater (mapinframe): live once installed
void SetMapLocalShadersAhead(int on);  // MapLocalShadersAhead (mapinframe 2026-12-17): live once installed
void MapLocalShadersAheadFrame();      // npc_pacing.cpp, game thread, each frame's end: behind a loading screen into an interior, the map's material asked for once
uint64_t MapLocalCaptureEdge(bool cap);        // npc_pacing.cpp: the frame is handed over, before its wait: the pair the opening frame left out; its time (us)
// MapPopupSpread's window around each main pairing run (game thread): MapLocalCaptureOnce settles there what it left out
void MapLocalCaptureStep(bool begin, uint64_t frame, double busyMs, bool room);
uint64_t MapLocalPlacement();  // what the local map's marker positions are projected through, as one number (0 = not known)
void LogMapLocalCaptureStats();
// map_capture_anim.cpp (MapCaptureAnimWakeFix, menuanim 2026-12-13, S-051; game bug): the local map's scene captures do not
// mark the characters they draw as rendered (no 1 s animation burst behind the paused map)
struct MapCaptureAnimSites {
    uint8_t* lrt = nullptr;       // FPrimitiveSceneInfo::UpdateComponentLastRenderTime (exe+0x21E8EB0; entry -> our stub)
    uint8_t* rtCall = nullptr;    // UpdateSceneCaptureContent_RenderThread's call of the deferred path (exe+0x22EA96C)
    uint8_t* deferred = nullptr;  // UpdateSceneCaptureContentDeferred_RenderThread (exe+0x22E9BE0)
    uint8_t* capture = nullptr;   // USceneCaptureComponent2D::CaptureScene (exe+0x30691B0; entry detour)
    uint8_t* trigCall[2] = {};    // TriggerLocalMapMode's two CaptureScene calls (exe+0x4844930 / +0x4844984; read, not written)
    uint32_t worldOff = 0, timeOff = 0, lastOff = 0;  // component WorldPrivate +0xB0, UWorld::TimeSeconds +0x6C0, LastRenderTime +0x384
};
const char* MapCaptureAnimFind(const GameModule& game, MapCaptureAnimSites* out);  // nullptr = all found, else what is missing
bool InstallMapCaptureAnim(bool beforeGameCode);  // start-up only (three sites)
void SetMapCaptureAnim(int on);                   // live once installed
void LogMapCaptureAnimStats();
// water_rebuild_skip.cpp (WaterRebuildSkip, waterskip 2026-11-25, S-039): the visibility callback's needless water-mesh rebuilds
struct WaterRebuildSkipSites {
    uint8_t* notify = nullptr;   // UWaterSubsystem::NotifyWaterVisibilityChangedInternal (detoured)
    uint8_t* ucv = nullptr;      // UWaterBodyComponent::UpdateComponentVisibility (layout pins only)
    uint8_t* rebuild = nullptr;  // UWaterMeshComponent::RebuildWaterMesh (detoured)
    uint8_t* tickPin = nullptr;  // UWaterMeshComponent::Update inlined in UWaterSubsystem::Tick (layout pins)
    uint8_t* addPin = nullptr;   // AWaterZone::AddWaterBodyComponent (the zone's body list offset)
    uint8_t* weakGet = nullptr;  // FWeakObjectPtr::Get (called)
    uint8_t* lambda = nullptr;        // the rebuild's per-body lambda (layout pins: WaterMID, spline bounds, body type)
    uint8_t* shouldRender = nullptr;  // USceneComponent::ShouldRender (owner hidden byte +0x58)
    uint8_t* riverMids = nullptr;     // UWaterBodyRiverComponent's transition MID set-up (+0x1588, +0x1598)
    uint8_t* viewExtPin = nullptr;    // WaterViewExtension's push to the mesh's scene proxy (the anchor)
    uint32_t sceneProxyOff = 0;       // UPrimitiveComponent::SceneProxy read there (0x578)
    uint8_t* createProxy = nullptr;   // UWaterMeshComponent::CreateSceneProxy (detoured)
    bool lambdaCallsShouldRender = false;
    bool tickCallsRebuild = false;
    const char* why = nullptr;   // nullptr = all found
};
bool WaterRebuildSkipFind(const GameModule& game, WaterRebuildSkipSites* out);  // byte patterns (also on the mapped exe)
bool InstallWaterRebuildSkip(bool beforeGameCode);  // two entry detours (start-up; aligned 5-byte jumps)
void SetWaterRebuildSkip(int mode);                 // live: 0 off, 1 on (lab 2 verify); a change forgets the records
void LogWaterRebuildSkipStats();
// MenuScreenshotFilter and ScreenshotReadbackConvert: fn over row bands of an image on the helpers when ScreenshotParallel is on (else all rows on the caller)
bool ScreenshotParallelRows(uint32_t rows, size_t bytes, void (*fn)(const void* ctx, uint32_t y0, uint32_t y1), const void* ctx);
void* BigMemcpyHook(void* dst, const void* src, size_t bytes);
void RowCopyHook(uint8_t* dst, const uint8_t* src, uint64_t bytesPerLine, uint32_t pitch, uint64_t rows);

// slot_click_copy.cpp (SlotClickPayloadCopy, S-085: the Load / Save page's slot click copies the save's bytes 8 times
// through std::vector<uint8_t>'s copy constructor; three copies from dead vectors become moves, the copy into a no-op's
// capture chain becomes an empty vector)
bool InstallSlotClickPayloadCopy(bool beforeGameCode);  // start-up only
void SetSlotClickPayloadCopy(int mode);                 // live: 0 the game's copies, 1 the fix (lab: 2 observe, 3 fix timed, 4 fix + helpers)
void LogSlotClickPayloadCopyStats();
struct SlotClickCopySites {
    uint8_t *copyCtor, *otherCopyCtor, *handler, *noop, *moveStub, *emptyStub;
    uint8_t* moveSites[3];  // the handler's, the bridge's and the command builder's copy (rel32 calls to moveStub)
    uint8_t* emptySite;     // the capture chain's first copy (rel32 call to emptyStub)
    // lab probe
    uint8_t *fillCall, *lookupCopyA, *lookupCopyB, *resizeFill, *ctorStub, *copyStubA, *copyStubB, *setStub;
    uint8_t* handlerSites[4];
    int handlerSiteCount, helpers;
    void** gamePaths[4];  // the lab stubs' jump targets for small fills: memmove (ctor), memcpy (A, B), memset
};
void* SlotClickMoveHook(void* dst, void* src);   // dst, src: std::vector<uint8_t> (begin, end, capacity end); returns dst
void* SlotClickEmptyHook(void* dst, void* src);
void BoxFilter2x2Rows(int32_t w, int32_t h, const uint32_t* src, uint32_t* dst, bool forceOpaque, int32_t y0, int32_t y1);

// focus_restore.cpp (RestoreFsrAfterAltTab: after an alt-tab, FSR and frame generation stay off until the upscaler is applied again)
struct FocusRestoreInfoOut {
    uint8_t* handler;          // Altar's focus handler (now jumps to handlerHook)
    uint8_t* setter;           // VAltarUISubsystem's menu-visibility function (now jumps to setterHook)
    void** fsrCvarSlot;        // the handler's static IConsoleVariable* r.FidelityFX.FSR3.Enabled
    void** altarFsrCvarSlot;   // IConsoleVariable* Altar.FSR3.Enabled
    uint32_t getBoolOffset;    // IConsoleVariable::GetBool vtable offset
    uint32_t getFlagsOffset;   // IConsoleVariable::GetFlags vtable offset (the handler keeps the set-by priority)
    uint32_t setOffset;        // IConsoleVariable::Set(const TCHAR*, EConsoleVariableFlags) vtable offset
    const wchar_t* one;        // the handler's own L"1"
    uint32_t menuFlagOffset;   // VAltarUISubsystem::bIsMenuVisible
    bool freezeAvailable;      // the freeze subsystem was found (fade_hook.cpp)
    void* handlerHook;
    void* setterHook;
    void* timerProc;           // the game-thread timer's callback (TIMERPROC)
    uint8_t* handlerTrampoline;
    uint8_t* setterTrampoline;
    uint64_t restored, restoreCalls, restoredDirect, timerChecks;
    bool pending, timerRunning;
};
bool ApplyFocusRestoreFix(bool beforeGameCode);  // two function entries, each one atomic 8-byte write
void SetFocusRestoreEnabled(bool enabled);       // switchable live; off = the game's behaviour
void LogFocusRestoreStats();
bool FocusRestoreInfo(FocusRestoreInfoOut* out);

// physanim_lock.cpp (PhysAnimNoEmptyLock, public since 1.2.3): a physical animation component with no driven body and no
// pending parallel animation task skips UpdateTargetActors' scene write lock (the game's code otherwise; identical)
bool InstallPhysAnimNoEmptyLock(bool beforeGameCode);  // the function's entry redirected (only while the game starts)
void SetPhysAnimNoEmptyLock(bool enabled);              // live, once installed
void LogPhysAnimNoEmptyLockStats();
// chaos_payload.cpp (ChaosMaxPayloadSize, public since 1.2.3): p.MaxPayloadSize raised at start-up so that the ~730 large
// elements stay in the Chaos acceleration trees instead of the GlobalPayloads list every scene query walks (equivalent)
float* FindChaosMaxPayloadVar();                      // p.MaxPayloadSize's bound value (nullptr if not found)
bool SetChaosMaxPayloadSize(int cm, bool beforeGameCode);  // start-up, both routes; only over the game's 100000
void LogChaosMaxPayloadSizeLive();                    // periodic report: the live value once, then on change
// rig_trace_reuse.cpp (RigTraceReuse, public since 1.2.3): a Control Rig sphere
// trace repeated with bit-identical inputs inside one UControlRig::Execute reuses that run's earlier result (equivalent)
bool InstallRigTraceReuse(bool beforeGameCode, const wchar_t* iniPath);  // start-up only
void SetRigTraceReuse(int mode);                                         // live, once installed: 0 off, 1 reuse, 2 verify
void LogRigTraceReuseStats();
// physics/water_line_gate.cpp (WaterLineGate, bhlever 2026-11-30, S-029 / S-012): a character's water-line trace (FindWaterLine)
// skipped when no water physics volume's bounds touch its line (identical: the trace could only report -1)
bool InstallWaterLineGate(bool beforeGameCode);  // start-up only (version.dll route)
void SetWaterLineGate(int mode);                 // live, once installed: 0 off, 1 on, 2 check only
void LogWaterLineGateStats();
uint8_t* WaterLineGateFind(const GameModule& game, char* why, size_t whySize);  // FindWaterLine and the engine sites (no writes)
// perception_los_prefetch.cpp (PerceptionLosPrefetch, default off): a perception round's line-of-sight checks precomputed
// on helper threads at the round's start, served to the game's loop in its own order (equivalent)
bool InstallPerceptionLosPrefetch(bool beforeGameCode, int threads, bool ignoreCache);  // start-up only
void SetPerceptionLosPrefetch(int mode, int minJobs, bool helpersAllowed, bool overlap, bool ignoreCache, bool crossRound);  // live
void LogPerceptionLosPrefetchStats();
// rig_import_template.cpp (RigImportTemplate, public since 1.3.0): the first bone import of a new rig is a copy of a stored
// identical import (equivalent); RemoveElement's DestroyElement call guarded so a copied block is never freed under live elements
bool InstallRigImportTemplate(bool beforeGameCode);  // start-up only; the guard first
void SetRigImportTemplate(int mode);                 // live, once installed: 0 off, 1 on (lab: 2 verify); stays off after the cap
void LogRigImportTemplateStats();                    // one line when a counter changed
// npcs/far_pawn_move.cpp (FarPawnMoveHalfRate / FarPawnMoveHz / FarHorseMove, public since 1.3.0): calm far pawns' and horses'
// movement tick at FarPawnMoveHz with the skipped frames' steps summed (not identical: small steps far away)
struct FarPawnStep {
    float acc = 0.f;   // carried time (s)
    float thr = -1.f;  // the next threshold of carried time; -1 = not qualifying last time
    int n = 0;         // frames skipped since the last tick
};
// One movement tick's decision (pure): true = tick now with *step; false = skip this frame (its time carried).
bool FarPawnDecide(FarPawnStep& s, float dt, float period, float maxStep, bool qualifies, bool rootMotion, float phase, float* step);
struct FarPawnMoveDiscovery {
    void** pawnVtable = nullptr;   // VPairedPawnMovementComponent's
    void** horseVtable = nullptr;  // VHorseMovementComponent's (nullptr: horses not covered)
    uint8_t* tick = nullptr;       // UCharacterMovementComponent::TickComponent (slot 127 of both)
    uint8_t* getProc = nullptr;    // Altar's GetCurrentProcedureType(pawn)
    uint8_t* isRootMotion = nullptr;  // ACharacter::IsPlayingRootMotion
    uint8_t* getAttachParent = nullptr;  // USceneComponent's execGetAttachParent (pins AttachParent's offset; FP-S1)
    const char* missing = nullptr;
};
bool FarPawnMoveDiscover(const GameModule& game, uint32_t rootOffset, FarPawnMoveDiscovery* out);  // self-test (no writes)
bool InstallFarPawnMove(bool beforeGameCode, int mode, int hz, int horseMode, int minDistance, int maxStepMs);  // start-up only (needs pacing)
void SetFarPawnMove(int mode, int hz, int horseMode);  // live, once installed
void LogFarPawnMoveStats();                            // one line when anything qualified
// npcs/create_ahead.cpp (CreateAhead, aheadport 2026-11-16): the SpawnActor half of character creates built ahead in frames
// with frame-cap slack and adopted at the spawner's SpawnActor call (equivalent)
struct CreateAheadSites {
    uint8_t *spawnCall, *spawnFn, *finishCall, *finishFn, *destroyFn, *destroyThunk, *walk, *pairedScale;
    uint8_t *preSpawnCall, *spawnedCall, *broadcastFn;  // UWorld::SpawnActor's two broadcasts and their target
    uint8_t *destroyedCall, *removedCall;               // UWorld::DestroyActor's two broadcasts (same target)
    uint32_t destroySlot, spawnedDelegate, preSpawnDelegate, destroyedDelegate, removedDelegate;
    uint32_t creationTimeOff, worldTimeOff;             // AActor::CreationTime, UWorld::TimeSeconds (PostSpawnInitialize's store)
    uint8_t* pawnBox;                                   // the pawn index's box of a pawn (its inlined GetActorLocation)
    uint32_t rootOff, locOff;                           // AActor::RootComponent, the root's ComponentToWorld translation
};
bool CreateAheadDiscover(const GameModule& game, CreateAheadSites* out, const char** missing);  // self-test (no writes)
bool InstallCreateAhead(bool beforeGameCode);       // start-up only (needs NpcCreationPacing, CreatePreload)
void SetCreateAhead(int mode, int slackMs);         // live: 0 off (held actors destroyed), 1 on
void SetCreateAheadPool(int pool);                  // live: CreateAheadPool (0 = 12 held, no eviction; 12-32 = cap + idle-spare eviction)
void SetCreateAheadLevelled(int levelled);          // live: CreateAheadLevelled (1 = run-time references in the cells ahead built ahead)
void SetCreateAheadMenuKeep(int keep);              // live: CreateAheadMenuKeep (1 = held actors kept through a menu, destroyed after)
bool CreateAheadHasKept();                          // game thread: any actor kept through a menu is still held
bool CreateAheadIsKept(const void* actor);          // game thread: actor is one CreateAhead kept through a menu (never handed over)
void SetCreateAheadDue(int ms);                     // live: CreateAheadDueMs (0 off; 18-33 = the target of a build after a frame without slack)
void CreateAheadCell(const uint8_t* cell);          // row_preload.cpp, old-engine thread: a cell loaded ahead
void CreateAheadCreateBegin(uint32_t ref, uint32_t base);  // npc_pacing.cpp CreateExecHook, before the game's create
bool CreateAheadCreateEnd();                        // ... after it; true = the create took an actor built ahead
void CreateAheadFrame(uint64_t sleepUs, bool busy, bool travel);  // npc_pacing.cpp frame-end hook, after the cap's wait
void CreateAheadDropAll(int why);                   // game thread: 0 a save starts, 1 a level change
void LogCreateAheadStats();                         // one line when something changed
void* CreatePreloadClassFor(uint32_t form, bool request);  // create_preload.cpp, GT: a base form's actor class, null while not resident
// streaming/cell_preload.cpp (CellObjectPreload, preload 2026-11-18, S-008): the objects of cells RowPreload loads ahead get
// their form asset and actor class packages requested in the background (create_preload.cpp's readers and request)
bool CreatePreloadAheadDiscover(const GameModule& game, const char** missing);  // StaticLoadObject's still-loading flag test
int CreatePreloadAheadStep(uint32_t form, uint32_t ask, uint32_t* requested);   // GT (ask bit 0 form, 1 class): -1 not ready, 0 nothing, 1 form loading, 2 class loading, 3 loaded
bool CreatePreloadInstalled();                                                  // create_preload.cpp
bool RowPreloadInstalled();                                                     // row_preload.cpp
uint64_t RowPreloadShifts();                                                    // row_preload.cpp: grid shifts seen (CreateAheadDueMs)
bool CellRefWalkFound(const GameModule& game, const char** missing);            // create_ahead.cpp: the cell reference walk's layout
bool CellObjectPreloadDiscover(const GameModule& game, const char** missing);   // self-test (no writes)
bool InstallCellObjectPreload(bool beforeGameCode, bool createPreloadOn, bool rowPreloadOn);  // start-up only
void SetCellObjectPreload(int mode);                // live: 0 off (queues emptied), 1 on
void SetCellObjectPreloadRelook(int mode);          // live: 1 = look the cells ahead's base forms up again at the grid change
void CellObjectPreloadCell(const uint8_t* cell, int32_t x = 0, int32_t y = 0);  // row_preload.cpp, old-engine thread: a cell loaded ahead (its grid x, y)
void CellObjectPreloadShift(uint8_t* const* grid, uint32_t n);  // row_preload.cpp, old-engine thread, after a grid shift: the grid's n cells
void CellObjectPreloadFrame(bool travel);           // npc_pacing.cpp frame-end hook, game thread
void LogCellObjectPreloadStats();                   // one line when something changed
struct CreateAheadFakes {  // self-test: the game's functions and objects replaced
    uint8_t* (*spawn)(uint8_t* world, uint8_t* cls, const uint8_t* xf, const uint8_t* params);
    void* (*classOf)(uint32_t base, bool request);
    uint8_t* objArray;      // a fake GUObjectArray
    size_t destroySlot;     // the fake actors' vtable slot
    const double* clockS;   // seconds
    const int* freeze;      // != 0: a menu / loading screen
    const double* player;   // x, y, z (UE units)
    void (*broadcast)(void* delegate, uint8_t* actor);  // the two broadcasts at an adoption (world + 1, world + 2)
    uint32_t creationTimeOff, worldTimeOff;             // in the fake actor / world (0: not stamped)
    const int* purge;                                   // != 0: a garbage collection's purge is pending (null: never)
    uint32_t rootOff, locOff;                           // in the fake actor / its root (0: the announced place is not set)
    const uint64_t* shifts;                             // RowPreload's grid-shift count (null: 0)
    const int* gcBits;                                  // the coming frame's GC pass / removal / add bits (null: none)
    const int* uncapped;                                // != 0: no frame cap (null: capped)
};
// npcs/create_preload.cpp (CreatePreload / CreatePreloadNear, public since 1.3.0): a deferrable create waits while its form
// asset / class package loads asynchronously (equivalent)
bool InstallCreatePreload(bool beforeGameCode);  // start-up only (needs NpcCreationPacing)
void SetCreatePreload(int mode);                 // live: 0 off, 1 on
void SetCreatePreloadNear(int frames);           // live: 0..30
void SetCreatePreloadEarly(bool on);             // CreatePreloadEarly (live; drainfix 2026-11-12)
void CreatePreloadOnDefer(const void* cmd);      // npc_pacing.cpp, GT: a far create deferred for the budget (requests its loads)
bool CreatePreloadBefore(const void* cmd, bool mayWait, uint64_t lag, uint64_t maxLag, bool nearCreate);  // npc_pacing.cpp, GT
bool CreatePreloadNearMayWait(double x, double y, double z);  // npc_pacing.cpp, GT: a near create's spot is out of view
void LogCreatePreloadStats();                                 // one line when it waited or requested
struct SoftLoadApi {  // FSoftObjectPath::ResolveObject, ::ToString, FMemory::Free, LoadPackageAsync(FString) (create_preload.cpp's)
    uint8_t *resolve, *toString, *free, *loadAsync;
};
bool FindSoftLoadApi(const GameModule& game, SoftLoadApi* out);  // the same patterns as CreatePreload's; false = not found once
// loading/impact_preload.cpp (ImpactPreload, impactload 2026-11-12): the impact table's hit-effect classes (all surfaces) and the
// blood effect class are requested in the background as soon as the game's settings exist (at the main menu) and kept loaded,
// so the first hit of each surface no longer loads its effect synchronously (identical: the same classes, only loaded earlier)
bool InstallImpactPreload(bool beforeGameCode);  // start-up only (needs NpcCreationPacing's frame hook)
void SetImpactPreload(int mode);                 // live: 0 off, 1 preload, 2 log first uses only (lab watch)
void ImpactPreloadFrame();                       // npc_pacing.cpp, GT: every frame end
void LogImpactPreloadStats();                    // one line when something changed
struct ImpactPreloadSites {
    uint8_t *rowLookup, *classGetter, *pawnSparkLoad, *rowRead, *bloodRead;
    uint8_t **classGlobal;     // the settings class (StaticClass cache)
    uint8_t *rowList;          // TArray<row*> (data, num)
    int32_t *objNum;           // GUObjectArray NumElements
    uint8_t ***objChunks;      // GUObjectArray chunk table
    uint32_t cdo, table, rowClass, blood;  // 0x110, 0x240, 0x80, 0x78
};
bool ImpactPreloadDiscover(const GameModule& game, ImpactPreloadSites* out, const char** missing);  // self-test (no writes)
// streaming/row_preload.cpp (RowPreload, rowpreload 2026-11-12): the next row of exterior cells the game asks for is loaded
// ahead with the game's own cell load and parked in the cell buffer, one cell per calm old-engine frame (the 2006 game's
// background preload, which the remaster asks for but never runs); the crossing then only attaches them
bool InstallRowPreload(bool beforeGameCode);      // start-up only (needs CellBufferPacedEvict installed, NpcCreationPacing's frame hook)
void SetRowPreload(int mode);                     // live: 0 off (notes cleared), 1 on
void RowPreloadGtFrame();                         // npc_pacing.cpp, GT: every frame end (menu / loading freeze)
void RowPreloadGridCall(uint8_t* tes, bool shifted);                     // cell_buffer.cpp, OT: after every grid-change call
void RowPreloadOtStep(uint8_t* tes, bool busy, uint32_t tailFree);       // cell_buffer.cpp, OT: the per-frame call, no shift
bool RowPreloadCanStep(const uint8_t* tes);                              // cell_buffer.cpp, OT: true if RowPreload has a ready preload step
uint32_t CellBufferTailFree(const uint8_t* tes);  // cell_buffer.cpp: free spare slots (0 when not installed / not made yet)
bool CellBufferPacedEvictInstalled();             // cell_buffer.cpp
void LogRowPreloadStats();                        // one line when something changed
struct RowPreloadSites {
    uint8_t *stub, *calls[3], *lookup, *isInterior, *inExtBuffer, *load, *insert, *loadingTest, *background, *tesSlot, *flagsSlot,
        *grids;
};
bool RowPreloadDiscover(const GameModule& game, RowPreloadSites* out, const char** missing);  // self-test (no writes; needs
// npcs/ot_frame_trim.cpp (OtFrameTrim, public since 1.3.0): the OT frame's path-builder sleep wakes early (bit 1, equivalent)
// and the node profiler timer returns 0 (bit 2, identical by audit)
bool InstallOtFrameTrim(bool beforeGameCode, int mode);  // start-up only
void SetOtFrameTrim(int mode);                           // live 0..3, once installed
void LogOtFrameTrimStats();                              // one line when the frame-start sleep ran with bit 1
struct OtFrameTrimDiscovery {
    int consumers, requests, polls, lists, timers;  // pattern matches (1 each)
    uint8_t* consumer;      // exe+0x68D4090 frame-start deferred sleep
    uint8_t* timer;         // exe+0x694E170 QPC wrapper
    void** sleepSlot;       // the Sleep import slot
    void** pathObj;         // exe+0x948C200 PathBuilder object pointer
    int32_t* accumulator;   // exe+0x948D0A4 deferred sleep ms
};
// npcs/loose_miss_cache.cpp (LooseMissCache, public since 1.3.0): the file finder's failed loose voice-file checks remembered
bool InstallLooseMissCache(bool beforeGameCode, int mode);  // start-up only
void SetLooseMissCache(int mode);                           // live 0/1, once installed
void LogLooseMissCacheStats();                              // one line when it answered from memory
struct LooseMissDiscovery {
    int finds;          // pattern matches (1)
    uint8_t* find;      // exe+0x68D0270 file finder's find
    void** slot;        // the _access import slot
};
// menus/menu_file_cache.cpp (MenuFileCache, menufile 2026-11-25): the menu XML loader's output kept per path
bool InstallMenuFileCache(bool beforeGameCode, int mode);  // start-up only
void SetMenuFileCache(int mode);                           // live 0/1 (lab 0..2), once installed
void LogMenuFileCacheStats();                              // one line when files were read or copied
struct MenuFileDiscovery {
    int sites;          // call-site pattern matches (1)
    uint8_t* call;      // exe+0x66F9024 the file get's call of the loader
    uint8_t* loader;    // exe+0x66F8950
    uint8_t* opNew;     // exe+0x4702CB0 the game's operator new
};
struct MenuFileStats {
    uint64_t hits, misses, stored, passed, compared, different;
    size_t bytes;
    bool full;
};
// npcs/power_attack_anim_keep.cpp (PowerAttackAnimKeep): the animation release leaves a power-attack entry in the map at count 0
bool InstallPowerAttackAnimKeep(bool beforeGameCode, int mode);  // start-up only; the lab build installs at 0 too
void SetPowerAttackAnimKeep(int mode);                            // live 0/1, once installed
void LogPowerAttackAnimKeepStats();                               // one line when files were left loaded
struct PowerAttackAnimKeepDiscovery {
    int releases, purges;  // pattern matches (1 each)
    uint8_t* site;         // exe+0x67EC8E3: the release's re-read of the count (8 bytes)
    uint8_t* purge;        // exe+0x67E74E6: the loading purge's rule for a count-0 entry
    uint8_t* getter;       // exe+0x67E2580: the group of a sequence
    uint8_t* destroy;      // exe+0x67E51F0: an entry's destruction
};
// guards/preplaced_record_guard.cpp (PrePlacedRecordGuard, S-072): an adoption whose GUID record is missing or without value
// gets the record made by the game's own Send_State handler and goes on (mode 1); a cancelled pairing, or mode 2, leaves as
// for a missing level instead of spawning into no record (crash)
struct PrePlacedRecordGuardInfo {
    int matches;          // pattern matches (1)
    int sendStateMatches; // the record maker's pattern matches (1)
    int flowCmdMatches;   // flow commands that give the string copy and the cancel test (>= 1, all agreeing)
    int mode;             // installed: 1 recreate, 2 old exit only
    uint8_t* adopt;       // exe+0x472EFB0: the adoption
    uint8_t* site;        // exe+0x472F0EC: jz after the GUID lookup (patched to the first stub)
    uint8_t* nullSite;    // exe+0x472F112: jz when the found record has no value (patched to the second stub)
    uint8_t* recheck;     // exe+0x472F10C: the record checks, where a stub continues with r15 = the new slot
    uint8_t* restore;     // exe+0x472F4B0: the exit's r15 / r13 restores (the level-missing exit is 0x10 further)
    uint8_t* spawn;       // exe+0x472F1E8: the spawn branch with no record (xor r15d,r15d)
    uint8_t* hash;        // exe+0x0E1D570: the adoption's GUID hash
    uint8_t* findId;      // exe+0x1070E90: the adoption's record look-up
    uint8_t* sendState;   // exe+0x4732370: Send_Oblivion_State_Pre_Placed_Actors' handler (nullptr: not found)
    uint8_t* strCopy;     // exe+0x3F1D240: the game's std::string copy (nullptr: not found)
    uint32_t cancelOff;   // the pairing entry's cancel byte (0x12)
    uint8_t* stub;        // the first stub (installed only)
    uint8_t* nullStub;    // the second stub (installed only)
    uint64_t recreated;   // records made (installed only)
    uint64_t exits;       // adoptions sent to the exit (installed only)
};
bool InstallPrePlacedRecordGuard(bool beforeGameCode, int mode, int labDrop);  // start-up only; mode 0 off, 1, 2
void LogPrePlacedRecordGuardStats();                                           // one line when the counts changed
// streaming/head_cancel_nowait.cpp (HeadCancelNoWait, S-057): the composite child loop's call of the task cancel goes
// through a stub; a running QueuedHead child of a cancelled character load is held and finished later on the same thread
constexpr int kHeadCancelMax = 16;  // children held at once (then the stock wait); held and finished on the OblivionThread only
struct HeadCancelCtx {
    using CancelFn = uint64_t (*)(uint64_t mgr, uint64_t task);
    CancelFn cancel = nullptr;           // the task cancel (exe+0x67E0E00): finishes a task in state 5
    const void* headVt = nullptr;        // QueuedHead's vtable
    const void* compositeVt[8] = {};     // the QueuedReference-family vtables (slot 3 = the composite cancel)
    int composites = 0;
    int mode = 0;                        // 0 = never hold (stock)
};
struct HeadCancelNoWaitInfo {
    int matches;                         // loop*100 + composite*10 + worker run (111)
    uint8_t* loop;                       // exe+0x67E6610: the child loop
    uint8_t* site;                       // exe+0x67E6658: its call of the task cancel (patched)
    uint8_t* cancel;                     // exe+0x67E0E00: the task cancel
    uint8_t* composite;                  // exe+0x67E66E0: the composite cancel
    uint8_t* workerRun;                  // exe+0x67E0F20: the worker's run step
    const void* headVt;                  // exe+0x8646C30
    const void* compositeVt[8];
    int composites;                      // QueuedReference / Tree / Character / Creature (4)
    int playerSkipped;                   // QueuedPlayer found and left out (1; review M1)
    uint8_t* stub;                       // installed only
};
bool InstallHeadCancelNoWait(bool beforeGameCode, int mode);  // start-up only
void LogHeadCancelNoWaitStats();                              // one line when the counts changed
// streaming/flow_overlaps_once.cpp (FlowOverlapsOnce): overlap updates inside a pre-placed actor's adoption run once at its end
bool InstallFlowOverlapsOnce(bool beforeGameCode, int mode);  // start-up only; the lab build installs at 0 too
// guards/rider_bind_guard.cpp (RiderBindGuard, S-073): horse sequence items pointing into a dying rider controller's blend
// array are set to null (the game's unbound state) before the game frees it (its destructor or its reset; OT only); the
// nulled items hold a sentinel during later StoreTargets calls (stock's branch choice)
struct RiderBindGuardInfo {
    int matches;           // StoreTargets' rider step found (1)
    uint8_t* store;        // exe+0x67DB9C0: NiControllerSequence::StoreTargets
    uint8_t* riderStore;   // exe+0x67DC2BF: its store of the rider's blend pointer
    uint8_t* sites[16];    // its direct calls (4 in build 19115871)
    size_t nSites;
    void** mttVt;          // exe+0x86452D8: NiMultiTargetTransformController
    void** seqVt;          // exe+0x86478C0: BSAnimGroupSequence
    uint8_t* mttDtor;      // exe+0x67D7300: the controller's deleting destructor (original slot 0)
    uint8_t* seqDtor;      // exe+0x67EE5D0: BSAnimGroupSequence's deleting destructor (original slot 0)
    uint8_t* reset;        // exe+0x6853790: the controller's reset (frees and reallocates its blend array; nullptr: not found)
    uint8_t* resetSite;    // exe+0x67F0D17: its one direct call (in exe+0x67F0C90)
    uint8_t* stub;         // the call stub (installed only)
    uint64_t nulled;       // items cleared (installed only)
    uint32_t noted;        // sequences noted now (installed only)
};
bool InstallRiderBindGuard(bool beforeGameCode, bool enabled);  // start-up only
void SetRiderBindGuard(bool enabled);                             // live: the nulling on / off (sequences stay noted)
void LogRiderBindGuardStats();                                    // one line when the count changed
void* RiderBindGuardGroupSeqDtor(void* const* vtable);  // BSAnimGroupSequence's slot 0 as the game has it (AnimTeardownParallel's check)
// guards/arms_after_swim.cpp (ArmsAfterSwimFix, S-100, issue #37): the first-person arm pitch's after-swim blend (the
// player controller's rotation update) returns toward the normal pose and ends there (a 26-byte jump to a stub in that
// block), and looking down ends it (the down branch's jbe re-pointed to a small stub).
struct GameModule;
struct ArmsAfterSwimInfo {
    uint8_t* block = nullptr;   // the blend block (cmp byte [rdi+flag],0 ...)
    uint8_t* site = nullptr;    // +0x29: the test (26 bytes; the one patched)
    uint8_t* back = nullptr;    // +0x43: the blend step
    uint8_t* normal = nullptr;  // +0x85: the normal pose
    uint8_t* setter = nullptr;  // the block's jmp target after the game's step (the root's setter)
    uint8_t* downPose = nullptr;// +0xE5: the down-pose code (P <= 0)
    uint8_t* downJbe = nullptr; // the down branch's jbe (0F 86 rel32; rel32 re-pointed)
    uint8_t* getRoot = nullptr; // the first-person mesh root's getter
    uint8_t* k = nullptr;       // the game's 1/90
    double kValue = 0;
    uint32_t flagOff = 0, upOff = 0, speedOff = 0, rotOff = 0;
    size_t matches = 0, downMatches = 0;
};
bool InstallArmsAfterSwimFix(bool beforeGameCode);  // start-up only (installed off; SetArmsAfterSwimFix switches it)
void SetArmsAfterSwimFix(bool on);                  // live: off = the game's own test, bit for bit
void LogArmsAfterSwimStats();                       // one line when the counts changed
bool ArmsAfterSwimDiscover(const GameModule& game, ArmsAfterSwimInfo* out);  // self-test (no writes)
size_t ArmsAfterSwimBuildStub(uint8_t* code, void* data, const uint8_t* back, const uint8_t* normal, const uint8_t* setter,
                              uint32_t flagOff, uint32_t upOff, uint32_t speedOff);  // the blend stub's bytes (self-test: landing pads)
size_t ArmsAfterSwimBuildDownStub(uint8_t* code, void* data, const uint8_t* down, uint32_t flagOff);  // the down stub's bytes
// guards/scene_clock_carry.cpp (SceneClockCarry, S-116, GitHub #66): the old engine's float32 scene clock (T += dt at two
// sites of its world update) is advanced in double precision from 2^17 s on (21-byte calls to a stub), so dt is no longer
// rounded away on long saves (doors stuck after ~145 h of in-world time).
struct GameModule;
struct SceneClockCarryInfo {
    uint8_t* sites[2] = {};     // movss xmm1,[T]; addss xmm1,xmm8; movss [T],xmm1 (21 bytes each; patched to call + nops)
    float* t = nullptr;         // the clock (a .data global)
    uint8_t* saveLoad[2] = {};  // mov r8d,4; lea rdx,[T]; call: the TES block's load read and save write (in address order)
    size_t siteMatches = 0, saveLoadMatches = 0;
};
bool InstallSceneClockCarry(bool beforeGameCode);  // start-up only (installed off; SetSceneClockCarry switches it)
void SetSceneClockCarry(bool on);                  // live: off = the game's own add, bit for bit
void LogSceneClockCarryStats();                    // one line when the clock was taken from the game's value (load, reset)
bool SceneClockCarryDiscover(const GameModule& game, SceneClockCarryInfo* out);  // self-test (no writes)
size_t SceneClockCarryBuildStub(uint8_t* code, void* data, float* t);  // a site's stub (131 bytes; called, ends in ret)
// guards/cloud_empty_layer.cpp (CloudEmptyLayerFix, S-118): the clouds' second layer with a coverage of 0 stays empty
bool InstallCloudEmptyLayerFix(bool beforeGameCode);  // start-up only (installed off; SetCloudEmptyLayerFix switches it)
void SetCloudEmptyLayerFix(int mode);                 // live: 0 = the game's values, bit for bit; 1; 2 (for tests)
void CloudEmptyLayerTick();                           // monitor thread, every second: a few log lines per session
const char* CloudLayerFind(const GameModule& game, uint8_t** fill);  // nullptr = found (no writes)
// guards/compass_heading.cpp (CompassMountedHeadingFix, S-105): mounted in third person, the HUD compass's heading is taken
// from the camera at the moment the controller sets the compass offset (the game mixes the old engine's horse heading with
// the Unreal horse's yaw, two samples of a turning horse: the compass shook).
struct CompassHeadingInfo {
    uint8_t* setter = nullptr;        // VHUDMainViewModel's compass setter (value = H + offset)
    uint8_t* bridgeJmp = nullptr;     // the bridge's tail jmp to the setter (E9 rel32; re-pointed)
    uint8_t* offsetFn = nullptr;      // VAltarPlayerController's compass offset function
    uint8_t* tailCall = nullptr;      // its third-person call of the offset setter (E8 rel32; re-pointed)
    uint8_t* zeroCall = nullptr;      // its first-person call (offset 0; re-pointed)
    uint8_t* offsetSetter = nullptr;  // the offset setter
    uint8_t* isValid = nullptr;       // FWeakObjectPtr::IsValid (the function's call)
    uint8_t* weakGet = nullptr;       // FWeakObjectPtr::Get
    uint8_t* playerSlot = nullptr;    // the old engine's player singleton (.data)
    uint8_t* lookFn = nullptr;        // the player's heading-with-look vfunc
    uint32_t valueOff = 0, offsetOff = 0, povOff = 0, pawnOff = 0, camOff = 0, vmOff = 0, rootOff = 0, quatOff = 0;
    uint32_t cellOff = 0, interiorOff = 0, lookOff = 0, rotZOff = 0, vfOff = 0;
    size_t setterMatches = 0, offsetFnMatches = 0, hudMatches = 0;
};
struct CompassSample {                // one reading at the offset function (game thread)
    double pawnYaw = 0, camYaw = 0;   // the pawn's / camera's root world yaw (degrees, -180..180)
    float look = 0, rotZ = 0;         // the old engine player's look offset and heading (radians)
    uint8_t pov = 0, verdict = 0;     // POV (0 = first person); pawn class: 1 player character, 2 other, 0 not known
    bool vmOk = false, playerOk = false, interior = false;
};
bool InstallCompassMountedHeadingFix(bool beforeGameCode);  // start-up only (installed off; SetCompassMountedHeadingFix switches it)
void SetCompassMountedHeadingFix(bool on);                  // live: off = the game's values, bit for bit
void CompassMountedHeadingTick();                           // monitor thread, every second: the name pool (until found)
void LogCompassMountedHeadingStats();                       // monitor thread (stats interval): a line when the counts changed
bool CompassHeadingDiscover(const GameModule& game, CompassHeadingInfo* out);  // self-test (no writes)
double CompassYawFromQuat(double x, double y, double z, double w);  // FQuat::Rotator's yaw in degrees
float CompassTargetHeading(double camYaw, double lookRad, float offset);  // the heading passed to the setter, [0, 360)
// guards/horse_turn_deadband.cpp (HorseTurnDeadBand, S-105): the ridden horse's turn target (VHorseMovementComponent's
// ComputeOrientToMovementRotation, one vtable slot) gets play of the band's width around the horse, for the player's horse
// in gamepad mode only (a gamepad stick's small movements made the horse zigzag).
struct HorseTurnInfo {
    uint8_t* physRot = nullptr;   // UCharacterMovementComponent::PhysicsRotation
    uint8_t* horseCo = nullptr;   // VHorseMovementComponent::ComputeOrientToMovementRotation (the slot's original)
    uint8_t* horsePr = nullptr;   // VHorseMovementComponent::PhysicsRotation (calls physRot)
    uint8_t* horseAiv = nullptr;  // VHorseMovementComponent::AddInputVector (keeps the raw input vector; read only)
    void** slot = nullptr;        // the horse's vtable slot holding horseCo
    void** vtable = nullptr;      // slot - coDisp
    uint32_t ownerOff = 0, controllerOff = 0, coDisp = 0, gdrDisp = 0, accelOff = 0;
    uint32_t rawInputOff = 0;     // the component's copy of the raw input vector (X, Y, Z doubles)
    uint32_t inputTypeOff = 0;    // UCommonInputSubsystem::CurrentInputType (the band applies only in gamepad mode)
    uint32_t prDisp = 0;          // the horse's PhysicsRotation slot - vtable (== the base PhysicsRotation's slot elsewhere)
    size_t physRotMatches = 0;
    int horseCoMatches = 0, horsePrMatches = 0, slotHits = 0, horseAivMatches = 0, inputTypeMatches = 0;
    int vtableRefs = 0;           // code references (lea) to the table's start (the independent check of vtable)
    int baseTables = 0;           // other tables with the base PhysicsRotation at prDisp whose start code references
    double leaScanMs = 0;         // the time of that check's pass over .text
};
struct HorseTurnTrack {           // the player's horse (game thread)
    double trustUntil = 0;        // the raw input agreed with the game's own target; it counts until this time (seconds; 0 = no)
    double agreedAt = 0;          // when it last agreed exactly (seconds)
};
struct HorseTurnStep {
    bool changed = false;         // false = the game's value, untouched
    double turn = 0;              // changed: the turn to hand back, degrees from the horse's yaw (0 = no turn)
    int state = 0;                // 0 the game's turn, 1 held within the play, 2 stops the band short, 3 not known (the game's)
};
// the decision (self-test): e = the game's asked turn, rawErr = the raw input's angle from the horse's nose
HorseTurnStep HorseTurnDecide(HorseTurnTrack* t, double e, double rawErr, bool rawValid, double nowSec, int bandDeg);
bool HorseTurnDiscover(const GameModule& game, HorseTurnInfo* out);  // self-test (no writes)
bool InstallHorseTurnDeadBand();                     // one vtable slot (any time; start-up in practice)
void SetHorseTurnDeadBand(int degrees);              // live: 0 = the game's value, bit for bit
void HorseTurnDeadBandTick();                        // monitor thread, every second: the name pool (until found)
void LogHorseTurnDeadBandStats();                    // a line when the counts changed
void NoteHorseTurnDeadBandIni(int read);             // a log line once per out-of-range value read from the ini (any thread)
// guards/furniture_standup.cpp (FurnitureStandUpFix, S-074): a character left seated with a pending stand-up (sit state 5,
// its state machine in the main state) is led through the game's own seated state to its stand-up.
struct GameModule;
struct FurnitureStandUpInfo {
    uint8_t* thunk = nullptr;       // VPairedCharacter.IsDocked's exec function
    uint8_t* site = nullptr;        // its call of the getter (E8, the one patched)
    uint8_t* getter = nullptr;      // VPairedCharacter::IsDocked (mov rcx,[rcx+dock]; jmp)
    uint8_t* dockGetter = nullptr;  // VDockingPairingComponent::IsDocked
    uint32_t dockOff = 0, weakOff = 0, stateOff = 0;
    int thunks = 0;                 // candidates of the thunk's shape
};
bool InstallFurnitureStandUpFix(bool beforeGameCode, bool enabled);  // start-up only
void SetFurnitureStandUpFix(bool enabled);                             // live: the game's answer again when off
void LogFurnitureStandUpStats();                                       // one line when the counts changed
void SetFlowOverlapsOnce(int mode);                            // live 0/1, once installed
void LogFlowOverlapsOnceStats();                               // one line when adoptions batched since the last one
struct FlowOverlapsDiscovery {
    int adopts, changes, begins;  // pattern matches (1 each)
    uint8_t* adopt;               // exe+0x472EFB0: the level flow's pre-placed actor adoption
    uint8_t* site;                // exe+0x358850F: OnComponentCollisionSettingsChanged's call of UpdateOverlaps
    uint8_t* update;              // exe+0x3092010: USceneComponent::UpdateOverlaps
    uint32_t overlapList;         // UPrimitiveComponent::OverlappingComponents
};
using FlowOverlapsUpdateFn = uint64_t (*)(void* comp, const void* pending, uint64_t doNotifies, const void* atEnd);
uint64_t NpcPacingFrame();  // npc_pacing.cpp: its frame counter (counts while NpcCreationPacing's frame hook runs)
// tick_split.cpp (diagnostic TickSplit, [Fixes] HitchLedgerTickSplit, public since 1.2.3, needs HitchLedger=1): the game
// thread's tick time by tick-function kind, ticked class and tick group into OblivionPerfFix-ticksplit.csv.
struct TickSplitFrame {        // from LedgerFrameEnd, every frame
    bool recording, slow;
    uint64_t frame, endUs;
    uint32_t periodUs, actorUs, pairUs;
    uint32_t tgUs[8];
};
bool InstallTickSplit(bool beforeGameCode, const wchar_t* dir);  // start-up only, after InstallHitchLedger
void SetTickSplit(bool on);                                      // monitor thread, live
void TickSplitGroup(int group, bool entering);                   // game thread: the ledger's tick-group hook
void TickSplitPreActor();                                        // game thread: OnWorldPreActorTick
void TickSplitFrameEnd(const TickSplitFrame& fr);                // game thread: every frame end
void TickSplitWindowEnd();                                       // game thread: hands a 2 s window to the monitor thread
void TickSplitDrain();                                           // monitor thread: windows and slow-frame rows -> csv
bool InstallMenuOpenFlashFix(bool beforeGameCode);
void SetMenuOpenFlashFix(bool on);
void LogMenuOpenFlashStats();

bool ApplyGpuSceneKeepCapacityFix(bool beforeGameCode);
void SetGpuSceneKeepCapacityEnabled(bool enabled);  // switchable live
// beforeGameCode: loaded from DllMain. Otherwise calls are only switched where that is one atomic write.
bool ApplyLumenKeepCapacityFix(bool beforeGameCode);
void SetLumenKeepCapacityEnabled(bool enabled);     // switchable live
// LumenGroupsPrior (part of LumenKeepArrayCapacity): PrimitiveGroups grows go straight to this many entries once a scene
// holds 1/32 of it, while Windows' commit room (available + page file growth, the memory monitor's last sample) stays at
// least minCommitRoomMB above the block; 0 entries = fix 12's doubling alone. Live.
void SetLumenGroupsPrior(int64_t entries, int minCommitRoomMB);
bool ApplyUploadMemoryKeepFix(bool beforeGameCode);
// switchable live; gateLag != 0 (LoadPeakKeepsBack): while off, frames whose game-thread state is not a loading screen keep that lag
void SetUploadMemoryKeep(bool enabled, int keepFrames, int keepPages, int releaseRampFrames, uint32_t gateLag = 0);
int UploadMinPagesNow();   // the fast allocator's page floor (d3d12.FastAllocator.MinPagesToRetain) now; -1 = not found
int UploadPagesKeptNow();  // UploadMemoryKeep's page floor in force (0 = the game's)
const volatile LONG* UploadMinPagesCell();  // the console variable's cell (self-test: the page release guard reads it)
uint32_t UploadKeepLagFor(int keepFrames);  // the frame lag UploadMemoryKeep keeps with this UploadMemoryKeepFrames (0 = the game's)
bool FindChaosTimeSlicing();                      // PhysicsTreeTimeSlicing: locate the console variables (no patching)
void SetChaosTimeSlicing(bool enabled, int sliceIterations, int sliceCopyKB, bool adaptiveCopy);  // switchable live
void LogStreamChurnStats();

// ---- allocator_trim.cpp (CommandAllocatorTrim) ----
bool FindAllocatorTrim();
bool InstallAllocatorTrim(bool beforeGameCode);       // three entry detours (counting is always on once installed)
void SetAllocatorTrim(bool enabled, int windowSeconds);  // switchable live
// ---- gpu_pool_keep.cpp (GpuPoolKeepMB): empty D3D12 texture and buffer pools kept up to a budget ----
bool InstallGpuPoolKeep(bool beforeGameCode);  // the 20-frame CleanUpAllocations call sites (start-up only)
void SetGpuPoolKeep(int mb);                    // live budget; 0 = give kept pools back (one per allocator per frame)
void LogGpuPoolKeepStats();
// the budget to apply now: 0 under MemoryRelief or while video memory + the budget is over the DXGI budget (512 MB hysteresis)
bool GameImportIsEnterCriticalSection(const GameModule& game, const uint8_t* slot);  // the exe's import entry of that name
int GpuPoolKeepBudgetNow(int mb, bool relief);  // monitor thread, once a second (LatestGameVram)
int GpuPoolKeepBudgetStep(int mb, bool relief, uint64_t vram, uint64_t vramBudget);  // the same step on given values (self-test)
// ---- residency_fresh.cpp (ResidencyFreshNew, s089fix): new video memory counts as just used in the residency manager ----
bool InstallResidencyFresh(bool beforeGameCode, int key);  // BeginTrackingObject replaced (start-up only; key 0 = not installed)
void SetResidencyFresh(int key);                 // monitor thread: live switch (0 = the game's own head insert)
bool ResidencyFreshActive();
bool ResidencyFreshHeldRoom();                   // GpuPoolSpareAhead's wake (before its lock): may held spares be stamped now (room rule)
bool ResidencyFreshTouchPool(void* pool, bool held);  // GpuPoolSpareAhead: a spare's heap counts as used now (false: not stamped);
                                                 // held = a spare it holds (lock only tried), else one the game just took
void LogResidencyFreshStats();
                                                                       // objects count against one cached sample
// ---- gpu_pool_spare.cpp (GpuPoolSpareAhead): spare D3D12 pools made ahead off the allocator's lock (Epic ue5-main 982b0cbcab) ----
bool InstallGpuPoolSpare(bool beforeGameCode);  // CreateNewPool's vtable slot + the OPF-PoolAhead thread (start-up only)
void SetGpuPoolSpare(bool on, int keepBudgetMB, int quietMs);  // monitor thread: live switch; spares up to half of the keep's
                                                               // budget now; quietMs = GpuPoolSpareQuietMs
uint64_t GpuPoolSpareBytes();                    // bytes the spares hold (GpuPoolKeepMB's budget is reduced by them)
// The OPF-PoolAhead thread and the pool allocators' end hook as a host for other work (s083build: UploadPagePreGrow)
using PoolAheadWorkFn = uint32_t (*)();  // one round on OPF-PoolAhead; returns the ms until it wants to run again
bool InstallPoolAheadHost(bool beforeGameCode, const char* who);  // start-up only; InstallGpuPoolSpare calls it too
void SetPoolAheadWork(PoolAheadWorkFn work);  // the work item (nullptr = none); wakes the thread
void PoolAheadWake();
bool PoolAheadEnterGame();  // our thread is about to call game code: false = the game's end began (call nothing); true: Leave after
void PoolAheadLeaveGame();
bool PoolAheadEnding();     // the device's teardown began (a pool allocator was deleted)
void LogGpuPoolSpareStats();
// spareup (S-051): the menu spare's 32 MB upload pool made ahead on OPF-PoolAhead (GpuMenuShotSpareUploadAhead, hidden, live)
void SetGpuPoolSpareUploadAhead(bool on, bool relief, bool loadPeak);  // monitor thread; relief = MemoryRelief's own (+ VramDemote);
                                                          // loadPeak = LoadPeakKeepsBack's episode (spareup2)
int GpuPoolSpareUploadBehindScreen(uint64_t bytes);       // spareup2, game thread: behind a loading screen after its load work; answers
                                                          // as below, 5 = UploadMemoryKeep does not keep pools for the session
int GpuPoolSpareUploadAhead(uint64_t bytes);              // game thread: 0 requested, 1 one pending/made, 2 size not seen yet, 3 off,
                                                          // 4 not needed (the game holds a pool of that size: review S2-1)
void GpuPoolSpareUploadDone();                            // game thread: the menu's make issued or its run ended (held one back 2 s later)
int GpuPoolSpareUploadState();                            // 0 none, 1 pending or being made, 2 ready
int GpuPoolSpareUploadScreenFade(double* madeBeforeMs);   // spareup2 fixes, game thread: the requesting screen's fade-in began (S2-1);
                                                          // 0 none, 1 pending (dropped), 2 being made, 3 ready (made that long before)
void GpuPoolSpareUploadScreenBack();                      // game thread: the use climbed back toward the screen's highest (S1-1)
void GpuPoolSpareUploadScreenBegan();                     // game thread: a new loading screen began (S2-2: our thread looks now)
void SetGpuPoolSpareUploadStream(bool on, int keepBudgetMB, bool relief);  // monitor thread: live switch for streaming overflow UPLOAD spares
void GpuPoolSpareHintUpload(uint32_t bytes);
void GpuPoolSpareNoteRtBurst();
uint32_t GpuPoolSpareUploadMaxAlloc();
bool GpuPoolSpareUploadThrottled();
void SetAllocatorTrimCopyFloor(int floor);            // copy pool kept at >= floor outside over-budget mode; 0 = off; live
void SetImmediateAllocatorLists(int lists);           // part 2, switchable live; 0/1 = off
void SetAllocatorTrimPressure(bool pressure, bool tight);  // over budget -> copy pool, short window; tight -> copy pool
void AllocatorTrimTick();                             // monitor thread, once a second
void LogAllocatorTrimStats();
void* AllocatorTrimTestStub();                        // the stand-in allocator object (self-test; CmdMemPregrow never records on it)
// CmdMemPregrow (memory/cmd_pregrow.cpp): the direct pool brought to its working size with its command memory, before the first world
void SetCmdMemPregrow(int requested, bool poolsFound, bool beforeGameCode, int giveBackHeadroomMB, const wchar_t* iniPath);  // start-up: 0 off, 1 automatic size, else the size
void CmdMemPregrowTick(void* device, uint64_t deviceAgeMs);  // allocator_trim.cpp, once a second
void CmdMemPregrowFrame();  // game thread, once per frame (NpcCreationPacing's frame hook): sees the first loading screen for the pass
const void* NpcPacingMaxTickHookCode();  // npc_pacing.cpp: MaxTickRateHook (CmdMemPregrow self-test)
void CmdMemGiveBackTick(void* device);   // allocator_trim.cpp, once a second, on the trim's own thread: the one trim of the direct pool
struct CmdMemTrimOut {
    int swapped = 0, freeReal = 0;
    double releaseMs = 0, longestOneMs = 0;
};
int CmdMemTrimDirect(void* device, int64_t keepFree, int maxSwap, CmdMemTrimOut* out);  // allocator_trim.cpp: CommandAllocatorTrim's pass on the direct pool
void CmdMemDirectStats(int64_t* real, int64_t* inFlight, int64_t* peakEver);  // allocator_trim.cpp
bool AllocatorTrimFailed();              // allocator_trim.cpp: an exception in a trim pass: the pools are not to be touched again
void* CmdMemPopDirect(void* device);     // allocator_trim.cpp: a free direct allocator wrapper off the pool, nullptr if none
void* CmdMemObtainDirect(void* device);  // allocator_trim.cpp: the engine's obtain, uncounted
void CmdMemReleaseDirect(void* device, void* wrapper);  // allocator_trim.cpp: the engine's release (Reset, back to the pool), uncounted
void* CmdMemD3dOf(void* wrapper);        // allocator_trim.cpp: the wrapper's D3D12 allocator
int64_t CmdMemDirectCreated();           // allocator_trim.cpp: direct allocators the engine has made
uint64_t CmdMemLastObtainMs();           // allocator_trim.cpp: GetTickCount64 of the last obtain of any pool
uint64_t CmdMemDeviceAgeMs();            // allocator_trim.cpp

// physics_flush.cpp (PhysicsFlushParallel: the catch-up of collision changes after a physics tree rebuild on two threads)
struct PhysicsFlushInfoOut {
    uint8_t* flush;               // FPBDRigidsEvolutionBase::FlushAsyncAccelerationQueue
    uint32_t data, num, internalCopy, externalCopy, stamp;  // evolution offsets
    uint32_t removeSlot, updateSlot;                        // collection vtable slots
    uint32_t hasBounds, bounds, gtParticle, unique;         // particle container offsets
    const uint8_t* dynamicTreeFlag;                         // p.Chaos.AccelerationStructureUseDynamicTree
    const uint8_t *query, *sim;                             // the handle's filter helpers
    const uint8_t* step;                                    // ComputeIntermediateSpatialAcceleration (nullptr: not found)
};
bool FindPhysicsFlush();                          // locate the function (no patching); false = unavailable (logged)
bool InstallPhysicsFlush(bool beforeGameCode);    // entry detours (flush + physics step) and the helper thread, once
bool PhysicsStepHooked();                         // the step detour is in place (PhysicsTreeTimeSlicing's adaptive copy slice)
void SetPhysicsCopyAdaptive(volatile LONG* var, LONG normal, LONG boost, bool on);  // PhysicsTreeTimeSlicing: the step hook owns var
void SetPhysicsFlushParallel(bool enabled, int minChanges);  // switchable live
void LogPhysicsFlushStats();
bool PhysicsFlushInfo(PhysicsFlushInfoOut* out);

bool FindInstanceClearReserve();                  // locate the call (no patching); false = unavailable (logged)
bool InstallInstanceClearReserve(bool beforeGameCode);  // the call redirected (only while the game starts)
void SetInstanceClearReserve(bool enabled);       // switchable live
void LogInstanceClearStats();

// navmesh_wait.cpp (NavmeshBuildNoBusyWait: navmesh tile builds never run inside another task's busy wait)
bool FindNavmeshBuildNoBusyWait();                // locate the tile task's start (no patching); false = unavailable (logged)
void SetNavmeshBuildNoBusyWait(bool enabled);     // one byte, switchable live
// BusyWaitFlagCheck: the busy-wait put-back returns instead of running the next task unchecked (busywait_check.cpp).
bool FindBusyWaitFlagCheck();                      // the four put-back sites (no patching); false = unavailable (logged)
void SetBusyWaitFlagCheck(bool enabled);           // one byte per site, switchable live
size_t BusyWaitFlagCheckSites(uint8_t** out, size_t max);  // the patched bytes (self-test)
void LogBusyWaitStats();                           // lab: navmesh tile builds inside busy waits (no-op in public builds)
// creature_anim_preload.cpp (CreatureAnimPreload: a returning creature's missing animation files load in the background)
bool FindCreatureAnimPreload();                    // locate the creature queue step's flag byte (no patching); false = unavailable (logged)
void SetCreatureAnimPreload(bool enabled);         // one byte, switchable live
uint8_t* CreatureAnimPreloadLocate(const GameModule& game, const char** why);  // locate only, any image (self-test fakes)

// npc_pacing.cpp (NpcCreationPacing: far-away NPC creation spread over frames)
struct NpcPacingInfoOut {
    uint8_t *runSession, *handlerEnd, *createExec, *genericExec, *preTickReturn, *postTickReturn;
    void **runSessionSlot, **handlerEndSlot, **sessionVtable, **createSlot, **gEngine;
    int numGenericSlots;
    void *tes, *findSession, *weakGet, *getWorld, *getPc, *getPawn;
    void** delegateVtable[3];
    void* delegateExecIfSafe[3];
    size_t delegateSize[3];
    void* delegateCopyCtor[3];
    void* execIfSafeHook[3];
    uint32_t rootOffset, locationOffset;
    void *runHook, *endHook, *createHook, *genericHook;
    void* maxTickRate;
    int numMaxTickSlots;
    uint8_t* flowReturn[2];  // (c) the level flow runner's RunSession calls
    void* chooseWriter;
    uint32_t hairActorWeak;  // PacingHairActor: the hair delegate's mesh-component weak pointer in its instance (0 = not found)
};
bool FindNpcPacing();                 // locate everything (no patching); false = fix unavailable (logged)
bool InstallNpcPacing();              // vtable slot writes, safe at any time
void SetNpcPacingFadeAware(int mode);  // PacingFadeAware (live; public 0/1, lab also 2/3); no effect if the fade tick was not found
bool InstallFadeInUnseen(bool beforeGameCode);  // FadeInUnseen: start-up only (one rel32 in the fade tick's caller); needs pacing installed
void SetFadeInUnseen(int mode, int windowMs);  // live (public 0/1; lab 2 = any distance, window)
bool FadeInUnseenInfo(uint32_t* jmpRva, uint32_t* bodyRva, uint32_t* list, uint32_t* compLast, uint32_t* staticClassRva);  // self-test
void SetNpcPacing(bool enabled, int budgetMs, int minDistance, int maxLagFrames, bool useSlack, bool flowWait = true,
                  int flowWaitFrames = 8);  // switchable live
void SetNpcPacingOwnerWalk(bool on);  // PacingOwnerWalk (live; mkusm, PR #25)
void SetNpcPacingHairActor(bool on);  // PacingHairActor (live; npcunits 2026-11-12)
void SetNpcPacingLeanFlowDrain(bool on);  // PacingLeanFlowDrain (live)
void SetNpcPacingFlowProgress(bool on);   // PacingFlowProgress (live; drainfix 2026-11-12)
void SetNpcPacingGateBounds(int boundFrames, int calmMs, int nearM, int fadeHoldMs);  // PacingGateBoundFrames / CalmMs / NearM, lab FadeHoldMs (live; gate2)
void SetNpcPacingGateDueHold(int on);  // PacingGateDueHold (live; bhhold 2026-11-30)
void SetNpcPacingBaseGate(int value);     // PacingBaseGate (live; basegate 2026-11-12): 0 off, 1 = 25 ms, 18-50 = the target in ms
// PacingGateShownHoldMs (hold2 2026-11-13, npcs/shown_hold.cpp; public 1.5.0): the fade applier's entry hook
bool NpcGateHoldsActor(uintptr_t actor);  // game thread: the actor has held appearance / equipment units (gate's list, still queued)
bool NpcGateActorQueued(uintptr_t actor);  // game thread: a unit of the actor is still queued
bool NpcGateActorGated(uintptr_t actor);   // game thread: a unit of the actor that the gate holds is still queued (build97)
float ShownHoldEndValue();                 // PacingGateShownHoldEnd as a fade value
void ShownHoldCountDue(bool now);          // the gate ran a due unit (now / soft)
void ShownHoldCountDueReplay(int n);       // holdfix F2: due units run in one gate replay (the most is logged)
void ShownHoldNoteEquipFirst(uintptr_t owner);  // holdfix F4: equipment ran while the appearance is still queued
// holdfix F2: the deadline spread of the gate's due units (pure, npc_pacing.cpp): t[i] = the seconds until unit i is due
// now (its character's fade value reaches PacingGateShownHoldEnd), periodS the frame period, softS the soft window (s):
// due[i] = 1 when it must start running one a frame now so that one unit a frame clears all of them in time
// returns the soft-due units a frame needed (1 unless one a frame cannot meet the deadlines; at most 4; port102)
int ShownHoldDueSpread(const float* t, size_t n, float periodS, float softS, uint8_t* due);
bool NpcPacingFadeLayout(uint32_t out[5]);  // holdfix F8: pacing's fade layout (state, value, owner, floor, actor's comp)
bool InstallShownHold(bool beforeGameCode);  // start-up only
void SetShownHold(int ms, int endTenths);  // live: 0 off, else the hold's bound in ms; PacingGateShownHoldEnd
bool ShownHoldOn();
float ShownHoldLevel(const uint8_t* comp);  // game thread: the dither held on this fade component's meshes (0: none)
float ShownHoldSpeed(const uint8_t* comp);  // game thread: how much faster than the game's fade its shown level falls (1: as the game's)
// game thread (holdfix F4; fix102): live open holds whose equipment ran before the appearance, with the seconds left to
// their deadline (0.1 s after that unit; 0 = past it)
int ShownHoldUrgentOwners(uintptr_t* out, float* leftS, int max);
void LogShownHoldStats();
void LogNpcPacingStats();
bool NpcPacingInfo(NpcPacingInfoOut* out);
bool NpcPacingPlayerPos(double* x, double* y, double* z);  // game thread: the player's position (UE units), if known
double NpcPacingCapPeriodUs();                              // the engine's frame-rate cap period in us (0 = uncapped / not known)
uint64_t NpcPacingLastSleepUs();
int64_t NpcPacingSinceCapEndUs();  // this frame's game-thread time so far (since the cap's wait ended); -1 unknown                            // the frame-rate cap's last wait in us (0 = not installed / no wait)
void* NpcPacingPlayerController();                          // game thread: the play world's first player controller, or null
bool NpcPacingOnGameThread();                              // this is NpcCreationPacing's game thread (known after its first frame)
bool NpcPacingLastPlayerPos(double* x, double* y, double* z);  // any thread: the last one the game thread saw (crash report)
// ClothBuildDefer (game thread): inside a unit of a far, unseen actor in a frame that defers: true, that unit's owner
// (its delegate's weak object pointer) and the pacing frame; and later, whether that owner is still far and unseen. Both
// walk past an owner chain's non-actors (an equipment unit's body pairing component), which pacing's own walk does not
bool NpcPacingDistantUnit(uint64_t* ownerWeak, uint64_t* frame);
bool NpcPacingStillDistant(uint64_t ownerWeak);
// ---- npcs/cloth_defer.cpp (ClothBuildDefer) ----
// RecreateClothSimulationProxy asked for inside a far, unseen actor's NpcCreationPacing unit while the component has no
// simulation yet waits (later requests merge into it) and is made in a later frame, within the pacing budget
bool InstallClothBuildDefer(bool beforeGameCode);   // start-up only (version.dll route; after ClothRegisterLite)
void SetClothBuildDefer(bool on, int quietFrames);  // live
void LogClothBuildDeferStats();
uint64_t ClothDeferFrame(uint64_t frame, bool flushAll, uint64_t spentUs, uint64_t budgetUs, bool unitsRan,
                         int* built = nullptr);  // NpcCreationPacing's frame start (game thread): the builds due now; their time (us)
void SetClothDeferBoundsLab(bool on);                                     // lab ClothDeferBounds (0 = the bounds refresh left out); live
// hitch_ledger.cpp (diagnostic HitchLedger): per slow game-thread frame, its stage times into
// OblivionPerfFix-ledger.csv (docs/stutter-ledger.md). NpcCreationPacing's frame hooks feed it.
struct LedgerPacing {          // NpcCreationPacing's cumulative game-thread counters at a frame end (us)
    uint64_t unitCumUs = 0, unitCumN = 0;  // NPC units (NpcCreationPacing's unit time)
    uint64_t pairCumUs = 0;    // the pre-actor-tick RunSession(-1) calls without their units: the wait for the old engine
    uint64_t flowCumUs = 0;    // old-engine level flows run by the game thread (without units)
    double capPeriodUs = 0;    // the engine's frame-rate cap (0 = none)
    bool travel = false;       // the old engine's fade travel pending
};
bool InstallHitchLedger(bool beforeGameCode, const wchar_t* dir, bool pacingInstalled);  // start-up only
bool InstallHitchLedgerGrid(bool beforeGameCode);  // start-up, last (after the lab's CellRowDiag)
void SetHitchLedger(bool on, int thresholdMs);     // monitor thread, live
void HitchLedgerDrain();                           // monitor thread, once a second: ring -> csv
void LedgerPreActorTick();                         // game thread (NpcCreationPacing's hooks and the fade hook)
void LedgerPostActorTick();
void LedgerSleepBegin();
void LedgerSleepWork(uint64_t us);  // ... this much after it was our own work (MapPageAheadIdle's build), not the cap's wait
void LedgerFrameEnd(const LedgerPacing& p);
void LedgerFadeToGame(uint64_t us);
uint64_t LedgerClockUs();                          // the ledger's clock (QPC in us; 0 when not installed)
uint64_t LedgerSyncUsNow();                        // game thread: the FFrameEndSync wait of the frame being recorded (~0 when not recording)
bool LedgerIsGameThread();                         // installed and on the game thread (its id from the first frame end)
const volatile uint32_t* FindGpuFrameTime();       // GGPUFrameTime (FPlatformTime cycles), nullptr if not found
bool LedgerFrameStats(uint32_t* frames, uint32_t* maxUs);  // game-thread frames and the longest since the last call (monitor thread)
uint64_t StaticBodiesGtUs();                       // static_bodies.cpp: cumulative game-thread us in body creation / scene add
// fade_vt_flush.cpp (FadeVtFlushSkip, off by default): the r.VT.Flush the game runs 1.5 s into a door's fade-in.
struct FadeVtFlushInfo {
    uint8_t* flush = nullptr;
    uint8_t* exec = nullptr;
    uint8_t* execIfSafe = nullptr;
    void** execSlot = nullptr;
    void** execIfSafeSlot = nullptr;
};
bool InstallFadeVtFlushSkip();                     // start-up only (two .rdata slots)
void SetFadeVtFlushSkip(bool on);                  // monitor thread, live
void LogFadeVtFlushStats();
// door_diag.cpp (diagnostic DoorDiag): door / loading-screen timeline, stream-all timing, render-target pool
// misses and flushes, and the DoorDiagEarlyStream experiment.
struct DoorDiagInfoOut {
    uint8_t* pool = nullptr;
    int32_t* flushFlag = nullptr;      // r.bFlushRenderTargetsOnWorldCleanup's int
    uint8_t* freeAll = nullptr;
    uint8_t* findFree = nullptr;
    uint8_t* elemSize = nullptr;
    uint8_t* streamAll = nullptr;
    void** streamAllSlot = nullptr;
};
bool FindDoorDiag(DoorDiagInfoOut* out);           // locate only (no patching); false = unavailable (logged)
bool InstallDoorDiag(bool beforeGameCode);         // start-up only
void SetDoorDiagEarlyStream(bool on);              // monitor thread, live
void DoorDiagFrameEnd();                           // game thread, once per frame (NpcCreationPacing's frame hook)
void LogDoorDiagStats();
// stream_behind_loading.cpp (StreamBehindLoadingScreen): a new area's textures stream while its loading screen is still up
// (the stored pool size set back + the streaming manager's non-blocking update, once the gate is armed and loading is idle).
struct StreamBehindLoadingInfo {
    uint8_t* checkTimerCall = nullptr;
    uint8_t* checkTimerTarget = nullptr;
    uint8_t* gateBody = nullptr;
    uint8_t* arm = nullptr;
    void* platformGet = nullptr;  // IPlatformFeaturesModule::Get, from the settings save's writer (save loads: their save read)
    void** cvarStatic = nullptr;
    void** singleton = nullptr;
    void** asyncLoading = nullptr;
    uint8_t* travelPending = nullptr;
    uint8_t* update = nullptr;
    uint32_t poolOffset = 0, getWorldSlot = 0;
    void* armHook = nullptr;
    // the world drawing for UnfreezeBehindLoadingScreen (optional: nullptr / 0 when not found)
    void** execSlot = nullptr;
    void** execIfSafeSlot = nullptr;
    uint8_t* gameViewport = nullptr;
    uint32_t drawFlagOffset = 0;
    uint8_t* setLoadingFreeze = nullptr;  // prototype UnfreezeBehindLoadingScreen
};
bool FindStreamBehindLoading(StreamBehindLoadingInfo* out);  // locate only; false = unavailable (logged)
void SetEarlierDoorCheck(int mode);
bool InstallStreamBehindLoading(bool beforeGameCode, bool tradeOffs, bool early = false);  // one entry detour (the gate-arming function); needs the fade hook
                                                            // found; tradeOffs: also UnfreezeBehindLoadingScreen's redirections
void SetStreamBehindLoading(bool on);                       // monitor thread, live
void SetUnfreezeBehindLoading(int ms);                      // monitor thread, live (0 = off); prototype, trade-off
void SetUnfreezeBehindLoadingFastTravel(int ms);            // ... its hold for fast travels (0 = UnfreezeBehindLoadingScreen's); live
void SetDrawBehindLoading(int mode);                        // DrawBehindLoadingScreen (0 = off, 2..10 frames); monitor thread, live
void StreamBehindLoadingFrameEnd();                         // game thread, once per frame (NpcCreationPacing's frame hook)
bool StreamBehindDestinationUp();                           // game thread: this loading screen's area is in (the fade gate is armed, no travel
                                                            // or async loading left) and the fade has not begun; false without the fix
uint32_t StreamBehindLoadingUpdatesFor(const void* lcd);    // game thread: number of Update(mgr) passes completed for active lcd
void LogStreamBehindLoadingStats();
// load_fast.cpp: Save Load & Door Transition optimizations (PSO watchdog, readiness gate, VRAM texture retention, stale barrier skip, interleaved flush)
bool InstallLoadFast(bool beforeGameCode);
void SetLoadFastConfig(bool psoWatchdog, bool readinessGate, bool keepTextures, bool skipStaleBarrier, bool interleaveFlush);
bool LoadFastEarlyCollisionAlreadyDone();
void LoadFastOnFadeToGame(void* lcdPtr);
void LoadFastFrameEnd();
void LogLoadFastStats();
// an exec function (UFunction thunk) by its registered name, checked against a byte pattern (stream_behind_loading.cpp);
// nullptr unless the name, its native-table pair and the match are each exactly one
uint8_t* FindExecByName(const char* name, const char* shape);
// translate_frame_fence.cpp (RdgParallelTranslate guard): an RHI thread fence after every FRHICommandListImmediate::BeginFrame, as
// UE 5.5 orders its BeginFrame, so the buffer defragmentation can run while parallel translate is on.
bool FindFrameFence();                         // locate BeginFrame, RHIThreadFence, the event release (no patching)
bool InstallFrameFence(bool beforeGameCode);   // detour BeginFrame's entry (safe while the game runs)
bool FrameFenceAvailable();
void SetFrameFence(bool on);                   // monitor thread
bool FrameFenceReady();                        // on, and the first fence has run: every BeginFrame since is fenced
void LogFrameFenceStats();
// FrameGenOffRaceFix's late "on" check (S-076): an RHI thread fence on the immediate command list, queued on the render thread
bool FindImmediateCommandList();               // pattern only (needs FindFrameFence's RHIThreadFence); logs once when not found
// the list from the lea rcx,[list] of each engine call of RHIThreadFence: >= 2 must agree, none differ (why: the reason if not)
uint8_t* PickImmediateCommandList(uint8_t* const* targets, size_t n, size_t* agreeing, const char** why);
// 1: a command list's memory stack (readable, top <= end, writable heap); 0: empty (top = end = null, no proof yet); -1: not one
int ImmediateCommandListPlausible(const uint8_t* list, uint32_t topOff, uint32_t endOff, const char** why);
bool ImmediateFenceUnavailable();              // the list failed its check: no fence is queued (logged once)
void* QueueImmediateFence();                   // render thread: RHIThreadFence(false) on the immediate list once checked; its event (one reference) or nullptr
bool FenceEventDone(void* ev);                 // the RHI thread has run that fence (nullptr = done)
void FenceEventRelease(void* ev);              // drops the reference QueueImmediateFence returned
void SetRdgUseFrameFence(bool use);            // parallel_translate.cpp: [Fixes] RdgFrameFence
// memory_monitor.cpp (the GPU crash report and MemoryRelief MemoryRelief)
bool InstallGpuCrashReport();         // a vectored exception handler (UE's GPU-crash exception 0x8000); safe at any time
// For CrashReport / HangReport (crash_report.cpp): the GPU report's parts, written through the log's sink into the report file
void GpuReportHistoryLines();         // memory_monitor's last 60 s, one line per second, and the extremes
void GpuReportKeyLines();             // the ini's keys as the monitor last read them
void GpuReportContextLines();         // process up time, player position, GpuPassMarkers
bool GpuReportDeviceState();          // the game's device's removed reason (+ DRED if removed); false: device not found
// The last GPU crash report's facts (memory_monitor.cpp fills them while it reads DRED) for CrashReport's summary, and the
// report's text as written to the log (the 0x8000 handler's report), for the crash file (pubdiagD; S-082)
struct GpuCrashFacts {
    bool valid = false, pageFault = false;
    uint32_t reason = 0;           // GetDeviceRemovedReason
    char reasonName[96] = "";      // "DXGI_ERROR_DEVICE_HUNG (...)"
    char state[24] = "";           // DRED device state ("page fault", "hung", ...; "" without DRED)
    uint64_t va = 0;               // the page-fault VA
    char dredThere[120] = "", dredFreed[120] = "";  // DRED's own lists at the VA: the first name of each ("none")
    unsigned lists = 0, partWay = 0, notStarted = 0;
    int passKind = 0;              // 1 a list stopped part-way, 2 a finished list next to a never-started one, 0 neither
    char passQueue[80] = "", passDone[240] = "", passNext[240] = "";  // the queue; done / open markers; the next operations
    char owner[480] = "";          // GpuMemoryRecord: what was at the VA
};
const GpuCrashFacts& GpuCrashFactsNow();
const char* GpuCrashReportText(size_t* len, DWORD* tid, int* state);  // state 0 none, 1 being written (by tid), 2 written
bool GpuMemoryRecordOwner(uint64_t va, char* out, size_t cap);  // gpu_memory_record.cpp: one line, what was at va
// diagnostics/gpu_memory_record.cpp: GpuMemoryRecord (pubdiagD; S-082). The D3D12 heaps and resources made and freed, for the
// GPU crash report's page-fault address. Off: nothing installed (the report still prints the GPU and its driver).
bool InstallGpuMemoryRecord(const wchar_t* iniPath);  // [General] GpuMemoryRecord (start-up): the device-creation routes, the table
void GpuMemoryRecordTick();                // monitor thread, every second: GPU / driver / libraries facts, the late route
void GpuMemoryRecordReport(uint64_t faultVa);  // memory_monitor's DRED part (0 = no page fault): [gpucrash] lines

// ---- diagnostics/crash_report.cpp: CrashReport (crash record), HangReport (hang record), the event ring (pubdiag; S-076,
// S-077). OblivionPerfFix-crash.txt next to the DLL, written only when a record fires; never handles or changes an exception,
// never stops the game; kernel32 only (no dbghelp).
bool InstallCrashReport(const wchar_t* dir, bool beforeGameCode);  // [General] CrashReport (start-up): file, handler, watchdog
bool InstallHangReport(int seconds, bool pacingFrames);  // [General] HangReport (start-up; after InstallCrashReport, which runs
                                                         // its watchdog; pacingFrames: NpcCreationPacing's frame hook is installed)
void SetHangReportSeconds(int seconds);  // [General] HangReportSeconds (live, 5..120)
void CrashReportProcessExit(bool otherThreadsEnded);  // DLL_PROCESS_DETACH
void CrashReportFrame(const uint8_t* tes, bool travel);  // game thread: NpcCreationPacing's frame end (the TES object or null)
void CrashReportRenderFrame();  // render thread: BeginFrame (the frame fence's detour)
bool CrashReportFrameStats(uint32_t* frames, uint32_t* maxUs);  // monitor thread: frames and the longest since the last call
void CrashReportAlive();        // monitor thread, every 10 s: an "alive" event with the player's position
void CrashReportLogStats();     // the periodic stats line
void CrashReportSetGpuLine(const char* line);  // memory_monitor.cpp, once the game's adapter is known: the summary's GPU line
void CrashReportLogSystem();    // the summary's system line (Windows build, CPU, RAM) once to the log at start-up
void CrashReportNoteTestKey(const char* key);  // lab: a test key made this crash or hang (the summary says so)
// The event ring: 512 recent events, printed by every record. ~20 ns, no lock; text: up to 15 characters (copied).
enum : uint16_t {
    kEvAlive = 1,    // a, b, c = player position (UE units, rounded)
    kEvTravel,       // a = 1 begins (door, gate, fast travel), 0 ends
    kEvCell,         // a = the interior cell's form id (0 = outside), b = its address
    kEvWorld,        // a = the worldspace's form id, b = its address
    kEvFreeze,       // a = named freezes (menus, loading screens), b = the freeze mode
    kEvException,    // a = code, b = RVA in its module, text = module
    kEvKey,          // a key's event: text = what, a / b / c = its numbers
    kEvFocus,        // a = 1 lost, 0 back
    kEvHang,         // a = stage (1, 2; 0 = the frame ended), b = seconds open
    kEvNote,         // text only
    kEvGpu,          // a = 1 the lab GPU fault drill (b = the freed buffer's VA, c = the VA written), 2 a GPU crash report (b = the
                     // device-removed reason, c = the page-fault VA or 0); printed in hex with their meaning
};
void CrashEvent(uint16_t kind, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, const char* text = nullptr);
const volatile uint64_t* FindGFrameCounter();           // memory/gc_pass_after_busy.cpp: the engine's GFrameCounter (locate only)
// Once a second: samples memory and decides MemoryRelief; RAM (12/13), VRAM (13 first, then also 4).
struct MemoryRelief {
    bool lumen = false;      // LumenKeepArrayCapacity as stock (commit short)
    bool upload = false;     // UploadMemoryKeep as stock (RAM/commit short or either VRAM stage)
    bool translate = false;  // RdgParallelTranslate paused (VRAM stage 2 only)
    bool osCache = false;    // OsPageCache as stock (RAM or commit short)
    bool shared = false;     // SharedMemoryGpu: the game's GPU uses system RAM (or the ini says to act so): every keep above as
                             // stock, also GpuSceneKeepCapacity and RtSceneBufferKeep, OsPageCache off, RdgParallelTranslate=2 off
};
void UpdateMemory(const Config& cfg, MemoryRelief* relief);
// SharedMemoryGpu: what the game's GPU is, asked once on the monitor thread after the game's device exists (the adapter on
// which the game uses the most video memory; D3D12CreateDevice on it returns the game's own device, a per-adapter
// singleton; D3D12_FEATURE_ARCHITECTURE1, else D3D12_FEATURE_ARCHITECTURE). Pending until asked.
enum class GpuMemoryKind { Pending, Unknown, Dedicated, Shared };
GpuMemoryKind GameGpuMemoryKind();
GpuMemoryKind QueryGpuMemoryKind(void* d3d12Device, bool* cacheCoherent);  // the feature query alone (self-test: a fake device)
// The PC around the GPU, asked once: running under Wine (Proton, CrossOver: ntdll exports wine_get_version) and the RAM in
// MB (installed, from the firmware's table, which counts a GPU carve-out; else what Windows sees; 0 = not known).
struct SharedGpuHost {
    bool wine = false;
    uint64_t ramMB = 0;
    bool ramInstalled = false;  // ramMB is the installed RAM (GetPhysicallyInstalledSystemMemory), not Windows' total
};
SharedGpuHost SharedGpuHostFacts();
// Under Wine: ntdll's wine_get_version (the Wine version) and wine_get_host_version (the OS Wine runs on: sysname "Linux" =
// Proton / Steam Deck, "Darwin" = macOS = CrossOver). hostKnown = the export answered with a non-empty sysname.
struct WineHostInfo {
    bool wine = false;
    bool hostKnown = false;
    char version[32] = {};
    char sysname[32] = {};
    char release[64] = {};
};
WineHostInfo WineHostFacts();  // asked once from the real ntdll
// The same read from export addresses (nullptr = not exported; self-test: fakes). Never throws.
WineHostInfo ReadWineHost(const void* wineGetVersion, const void* wineGetHostVersion);
// RdgSubmitBatchMacOff's rule (S-128): true = RdgSubmitBatch acts as 0. Key 0 never; not Wine never (Windows);
// Wine on "Darwin" or with an unknown host yes; Wine on "Linux" (Proton) or any other known host no.
bool RdgSubmitBatchOffOnHost(int macOffKey, const WineHostInfo& host);
// The start-up "[host]" line (core/host_info.cpp): Windows version, or under Wine the Wine version, host OS and route.
struct HostEnv {
    bool proton = false;       // STEAM_COMPAT_TOOL_PATHS / STEAM_COMPAT_DATA_PATH / PROTON_VERSION set
    bool crossover = false;    // CX_ROOT / CX_BOTTLE set
    bool steamDeck = false;    // SteamDeck=1
    char protonName[48] = {};  // the Proton folder's or version's name only ("Proton 9.0", "GE-Proton9-20"); never a path
};
HostEnv ReadHostEnv();
void HostPlainText(const char* text, char* out, size_t size);  // printable ASCII kept, the rest "?", at most size-1 long
void HostNameTail(const char* text, char* out, size_t size);  // last path component if it is only name characters, else ""
void HostWindowsVersion(unsigned* major, unsigned* minor, unsigned* build);  // ntdll RtlGetVersion
void FormatHostLine(const WineHostInfo& h, unsigned osMajor, unsigned osMinor, unsigned osBuild, const HostEnv& env, char* out, size_t size);
int RdgSubmitBatchEffective(int configured, bool hostOff);  // 0 when hostOff, else the configured value
constexpr uint64_t kSharedGpuMaxRamMB = 20 * 1024;  // automatic mode only under this: 16 GB devices, not 24 GB+
// SharedMemoryGpu's rule: 0 never, 1 always, 2 (automatic) when the GPU is UMA, not under Wine, RAM known and under 20 GB.
bool SharedMemoryGpuWanted(int mode, GpuMemoryKind kind, bool wine, uint64_t ramMB);
// Could the automatic rule still apply while the GPU's answer is pending (mode 2, not Wine, RAM under 20 GB)?
bool SharedMemoryGpuPossible(int mode, bool wine, uint64_t ramMB);
bool SharedMemoryGpuWaitForAnswer(int mode);  // live: possible and the answer still pending (RdgParallelTranslate=2 waits)
// CommandAllocatorTrim's "tight" level, one second: within headroom of the budget (512 MB hysteresis), always with headroom 0
// or a shared-memory GPU (there the budget is a share of system RAM and does not see the CPU's use of it); unknown budget: as before.
bool AllocatorTrimTightStep(bool tight, uint64_t vram, uint64_t budget, uint64_t headroom, bool shared);
void LogMemoryStats();
// MemoryRelief's video-memory level (VramRelief): what one step (one second) did. Self-test: one step of a test instance,
// reset = start a fresh one; relief = VRAM overrides after the step (RAM/commit handled independently).
enum class VramReliefEvent { None, Engaged, Escalated, Helped, NotHelping, NoLongerHelping, Cleared, SwitchedOff, BudgetUnknown };
// diagnostics/gpu_markers.cpp ([General] GpuPassMarkers): render pass names for DRED (bit 1) and AMD's markers (bit 2)
struct GameModule;
bool InstallGpuPassMarkers(int mode, const wchar_t* ctlPath);  // start-up (either route) when the key is not 0; ctlPath: lab control file
void GpuPassMarkersTick(int mode, bool deviceReady);           // monitor thread, once a second (live); deviceReady: the game's GPU in use
int GpuPassMarkersMode();                                       // the mode in effect (-1 = not installed / not applied yet)
void LogGpuPassMarkersStats();                                  // lab: pushes per second (with the statistics)
void SetGpuCrashIniPath(const wchar_t* path);               // the ini whose [Fixes]/[General] keys the report lists (start-up)
// saves/save_bytes.cpp (SaveBytesBulk; lab: SaveStallTimers): byte arrays inside SaveGameToMemory written in one piece
// start-up only: bulk = SaveGameToMemory's calls and FArrayProperty::SerializeItem's slots, thumb = the screenshot read-back call
// bulkRead = SaveBytesBulkRead: the same array function's vtable slots (the read side; four byte checks inside the function)
bool InstallSaveBytes(bool beforeGameCode, bool bulk, bool thumb, bool bulkRead);
void SetSaveBytes(int bulk, bool timers, int thumbAsync, int bulkRead);  // live, once installed (bulk / thumbAsync / bulkRead: 0 off, 1 on; lab 2 on + verify)
bool SaveBytesReadInstalled();                       // self-test: the bulk branch's byte checks held and the slots carry the hook
bool SaveBytesReadBranchOk(const uint8_t* arrayFn);  // the four byte checks of the array function's bulk branch (self-test uses it on a copy)
bool SaveCallSiteValid(const GameModule& game, const uint8_t* call);  // an E8 hit inside a .pdata function, 84 C0 within 8 bytes after
// saves/save_thumb.cpp (SaveThumbnailAsync): the save's thumbnail read back without the game / render thread waiting
bool InstallSaveThumbAsync(uint8_t* readBackCall, void* getViewportScreenShot);  // start-up, from InstallSaveBytes
void SetSaveThumbAsync(int mode, bool timers);
void SetScreenshotReadbackKeep(bool on, bool relief);    // ScreenshotReadbackKeep (S-051): monitor thread, live
bool SaveThumbTestReuse(const uint8_t* enqueueCopy);     // the engine's EnqueueCopy uses the staging texture it has (start-up check, self-test)
bool SaveThumbTakeOver(void* viewport, const void* rect, bool hdr = false);  // game thread, in place of the read-back (hdr: the HDR route's); true = taken over
void SaveThumbTestHdrConvert(const uint32_t* r10, uint32_t n, uint32_t* out);  // self-test: the HDR route's tables on R10G10B10A2 pixels
void LogSaveThumbStats();
// saves/save_refid.cpp (SaveRefIdIndex; lab: the SaveGame timer): the old engine save's formID -> refID lookups through a hash index
bool InstallSaveRefIdIndex(bool beforeGameCode);  // start-up only (SaveGame entry, two lookup blocks)
void SetSaveRefIdIndex(int mode, bool timers);    // live: 0 linear (the game's), 1 index, 2 index + verify
void LogSaveRefIdStats();
// saves/save_data_bulk.cpp (SaveDataBulk): the save-data objects' Serialize call reserves the writer's array to the previous
// save's size and the proxy archive's FName writer reuses the bytes of a name already written in this save (same bytes)
bool InstallSaveDataBulk(bool beforeGameCode);  // start-up only (the Serialize call site, the FName writer's vtable slot)
void SetSaveDataBulk(int mode, bool timers);    // live: 0 the game's way, 1 on, 2 (lab) on + verify against the game's way
void LogSaveDataBulkStats();
void LogSaveBytesStats();

// ---- cloth_register.cpp (ClothRegisterLite; lab: ClothRegisterSkip, ClothRegisterVerify) ----
struct ClothRegisterInfoOut {
    uint8_t* recreate; uint8_t* onRegisterCall; uint8_t* setAssetCall;
    void** execRecreateSlot; void** execSuspendedSlot; void** execEnabledSlot;
    void* clothVtable; void** requiresSyncSlot; void** calcBoundsSlot;
    uint8_t* equip; void** equipSlots[4]; int numEquipSlots; uint8_t* equipCall;
    uint32_t proxyOff, registeredOff;
    void* onRegisterHook; void* setAssetHook; void* execRecreateHook; void* execSuspendedHook; void* execEnabledHook;
    void* requiresSyncHook; void* calcBoundsHook; void* equipHook;
    uint8_t* addRulesCall; void* addRulesHook;  // ClothRegisterLite (npcspawn)
    uint8_t* ccUpdateCall; uint8_t* ccEnable; void* ccUpdateHook;  // identical completion (clothfinish)
    void** onUnregisterSlot; void* onUnregisterHook;
    void* calcBoundsOrig;  // the game's CalcBounds behind calcBoundsHook (ClothBuildDefer's bounds refresh)
    uint8_t* refresh; uint8_t* refreshCalls[4]; int numRefreshCalls; void* refreshHook;  // ClothRegisterLiteRefresh (play1125)
    uint8_t* getAsset; uint8_t* getPhys; uint32_t collOff;  // EquipRefreshKeepCloth 2's record (dlgedge review S2-3)
};
bool FindClothRegisterSkip();                        // locate every site (no patching); false = unavailable (logged)
bool InstallClothRegisterSkip(bool beforeGameCode);  // start-up only (version.dll): the native table is read at class registration;
                                                     // installs the hooks of ClothRegisterLite and of the lab's ClothRegisterSkip
void SetClothRegisterLite(int mode);                 // ClothRegisterLite: 0 off, 3 all lite + completion (lab: 1 all builds of a
                                                     // call but the last lite, learned; 2 only the registration build); live
bool ClothRegisterLiteAvailable();
void SetEquipRefreshKeepCloth(int mode);             // EquipRefreshKeepCloth (dlgedge): 0 off, 1 lite rebuilds, 2 kept cloth continues; live
// ---- npcs/equip_refresh_one_spawn.cpp (EquipRefreshOneSpawn, povkeep 2026-11-25; S-050) ----
struct EquipOneSpawnSites {
    uint8_t* refresh;   // Altar's equipment-slot refresh
    uint8_t* call;      // its call of SetChildActorClass (redirected when installed)
    uint8_t* setClass;  // UChildActorComponent::SetChildActorClass
    uint32_t vslot, classOff, childOff, templateOff;  // CreateChildActor's vtable slot; ChildActorClass / ChildActor / template
    uint8_t* vcall;     // EquipRefreshKeepActor: the refresh's `call [rax+vslot]` (CreateChildActor) after SetChildActorClass
    uint8_t* switchPov; // EquipRefreshKeepActor: SwitchPOV (the player's view switch), nullptr if not found once
    uint32_t switchCur, switchSkip;  // SwitchPOV: the controller's view byte and skip flag (from its code)
    uint32_t meshOff;   // EquipRefreshKeepActor (fix102): the body part's mesh the refresh passes to SetCastShadow; 0 if not found
};
// ---- menus/unfreeze_cloth_walk.cpp (UnfreezeClothSkip, dlgedge 2026-11-26; S-050) ----
struct UnfreezeClothSites {
    uint8_t* gate;       // the restore's `test byte [world+bit],mask` before its cloth walk (7 bytes, patched)
    uint8_t* walkCall;   // the walk's call of RecreateClothingActors
    uint8_t* recreate;   // USkeletalMeshComponent::RecreateClothingActors (entry patched)
    uint8_t* getMesh;    // GetSkeletalMeshAsset (called by RecreateClothingActors)
    uint8_t* getLevels;  // the world's level array getter (lab probe)
    uint8_t* restore;    // the freeze restore function (lab probe)
    uint8_t* makeWeak;   // FWeakObjectPtr from a UObject (the walk's call)
    uint8_t* getWeak;    // FWeakObjectPtr::Get (the walk's call)
    uint8_t* getComps;   // the walk's GetComponents (read for the OwnedComponents offset)
    uint32_t bitOff, simOff, numOff, actorsOff, actorNumOff, ownedOff;
    uint8_t bitMask;
    // UnfreezeClothCarry (dlgclose3): RecreateClothingActors' own reads (0 = not found: no carry)
    uint32_t worldOff, sceneOff, allowOff, regFlagOff, ownerOff;  // WorldPrivate, PhysicsScene, bAllowClothActors (2),
                                                                   // bRegistered (1), OwnerPrivate
    uint32_t xfOff;  // USceneComponent::ComponentToWorld (dlgclose4: a piece moved or turned since its last set-up is rebuilt)
};
bool UnfreezeClothLocate(const GameModule& game, UnfreezeClothSites* out, const char** why);  // also on the mapped exe
bool InstallUnfreezeClothSkip(bool beforeGameCode, int mode, bool probe, int carry);  // start-up when mode != 0 or carry (or the lab probe)
void SetUnfreezeClothSkip(int mode, bool probe);  // live once installed
void SetUnfreezeClothCarry(int carry);            // UnfreezeClothCarry (dlgclose3): live once installed
void LogUnfreezeClothStats();
bool EquipRefreshOneSpawnLocate(const GameModule& game, EquipOneSpawnSites* out, const char** why);  // also on the mapped exe
bool InstallEquipRefreshOneSpawn(bool beforeGameCode, int mode, int keep = 0, bool labPov = false);  // start-up when either != 0
                                                                  // (labPov: lab PovSwitchProbe / verify), then live
void SetEquipRefreshKeepActor(int keep);                          // EquipRefreshKeepActor (clothkeep): live 0/1 once installed
bool EquipRefreshKeepIsOn();                                      // installed and on
bool EquipRefreshKeepLastScope();                                 // the last SwitchPOV entry was a real view change (lab)
void* EquipRefreshPovCaller();                                    // the game's caller of the last SwitchPOV call (lab)
bool EquipRefreshKeepIsKeptActor(const void* obj);                // EquipRefreshKeepCloth: obj = an actor kept by the current view switch
uint32_t EquipRefreshKeepSwitchSerial();                          // EquipRefreshKeepCloth: count of outermost view switches
void EquipRefreshKeepArmSkip(const uint8_t* cac);                 // lab verify: skip the refresh's next CreateChildActor for cac
void EquipRefreshSetPovLab(bool on);                              // lab: PovSwitchLab wraps SwitchPOV
uint64_t EquipRefreshPovGame(uint8_t* ctrl, uint64_t pov, uint64_t remember, uint64_t r9);  // the game's SwitchPOV
void SetEquipRefreshOneSpawn(int mode);                           // live 0/1 once installed
bool EquipRefreshOneSpawnRedundant(const uint8_t* cac, const void* cls, const void* tmpl);  // the skip guard
bool EquipRefreshOneSpawnIsOn();                                   // installed and on
uint8_t* EquipRefreshOneSpawnSetClass();                          // the original SetChildActorClass when installed, else nullptr
void EquipRefreshOneSpawnGameCall(uint8_t* cac, void* cls, void* tmpl);  // the game's SetChildActorClass (lab verify)
void LogEquipRefreshOneSpawnStats();
bool InstallClothRegisterRefresh();                  // ClothRegisterLiteRefresh: the equipment-slot refresh's calls in the window
                                                     // (after InstallClothRegisterSkip)
void SetClothRegisterRefresh(int mode);              // ClothRegisterLiteRefresh: 0 off, 1 on; live once installed
void** ClothRegisterUnregisterSlot();               // for ClothBuildDefer: OnUnregister's slot while this file's hook holds it
void LogClothRegisterStats();
bool ClothRegisterInfo(ClothRegisterInfoOut* out);

// ---- static_bodies.cpp (ParallelStaticBodies) ----
bool FindParallelStaticBodies();                     // locate the call (no patching); false = unavailable (logged)
bool InstallParallelStaticBodies(bool beforeGameCode, int threads, int minBodies);  // start-up only (one call redirected)
void SetParallelStaticBodies(bool enabled, int minBodies);  // switchable live
void LogParallelStaticBodiesStats();
bool FindHelperThreadCaches();                       // locate FMallocBinned2's per-thread cache set-up (no patching)
void SetHelperThreadCaches(bool enabled);            // switchable live; takes effect at each helper's next job
void HelperThreadCache();                            // on a helper thread, between jobs: give it / take away its cache
// PipelinedSceneAdd: InitStaticBodies' scene add with registration and query-structure inserts side by side.
bool FindPipelinedSceneAdd();
bool InstallPipelinedSceneAdd(bool beforeGameCode, int minBodies);  // start-up only (two calls redirected)
void SetPipelinedSceneAdd(bool enabled, int minBodies);            // switchable live
void LogPipelinedSceneAddStats();
// PipelinedBodyCreation: one component's body creation, registration and inserts side by side (ParallelStaticBodies's and
// 28b's hooks; no patch of its own).
bool FindPipelinedBodyCreation();                  // ExecuteWrite, InitBodies' lambda, its body flag (no patching)
void SetPipelinedBodyCreation(bool enabled);       // switchable live (no-op unless found and ParallelStaticBodies installed)
void LogPipelinedBodyCreationStats();
// GpuSceneParallelUpload: r.GPUScene.ParallelUpdate set to 1 (gpuscene_upload.cpp).
bool FindGpuSceneParallelUpload();                 // the console variable's registration and value pointer (no patching)
void SetGpuSceneParallelUpload(bool enabled);      // once per second from the monitor; switchable live
// VtStreamingUploads : r.VT.MaxUploadsPerFrame.Streaming set to N (vt_streaming_uploads.cpp).
bool FindVtStreamingUploads();                     // the console variable's registration and value pointer (no patching)
void SetVtStreamingUploads(int uploads);           // once per second from the monitor; 0 = the game's value; live
void LogVtStreamingUploadsStats();
// FoliageDetailTrim (optional tweak): r.Nanite.ViewMeshLODBias.Min 0.5 (2+ act as 1) (render/foliage_detail_trim.cpp).
void SetFoliageDetailTrim(int level);              // monitor thread, every second: the key (0 = the game values); live once the AddToWorld hook is in
void FoliageDetailTrimOnGameThread();              // game thread, every AddToWorld call (StreamGranBeforeAdd)
// DirtyTreeQuickInsert: greedy sibling choice for dirty-element-tree inserts ("equivalent" class).
bool InstallDirtyTreeQuickInsert(bool beforeGameCode);  // start-up only (three calls redirected)
void SetDirtyTreeQuickInsert(bool enabled);             // switchable live
void LogDirtyTreeQuickInsertStats();
int32_t QuickFindBestSibling(uint8_t* tree, const double* bounds, bool* addToLeaf, int32_t leafCapacity);  // self-test
// ... and what BulkIndexInsert uses of DirtyTreeQuickInsert's three call sites (static_bodies.cpp)
using DirtyInsertHookFn = int32_t* (*)(uint8_t* tree, int32_t* out, void* payload, const double* bounds);
bool DirtyTreeSitesInstalled();
void SetDirtyInsertHook(DirtyInsertHookFn hook);  // null: DirtyTreeQuickInsert's path
int32_t* DirtyInsertDefault(uint8_t* tree, int32_t* out, void* payload, const double* bounds);  // DirtyTreeQuickInsert's path for one insert
int32_t* InsertLeafForcedSibling(uint8_t* tree, int32_t* out, void* payload, const double* bounds, int32_t sibling);

// ---- bulk_insert.cpp (BulkIndexInsert): batched dirty-tree inserts, FlushInternal beside FlushAsync ----
bool InstallBulkIndexInsert(bool beforeGameCode);  // start-up only (DirtyTreeQuickInsert's sites + entry detours)
void SetBulkIndexInsert(bool bulk, int minOps, bool internalParallel);  // switchable live
void LogBulkIndexInsertStats();
void BulkFlushAsyncBegin(uint8_t* evolution);  // PhysicsFlushParallel's FlushAsync hook, at its start (physics step's thread)
void BulkFlushAsyncEnd();                      // ... at its end
void BulkBatchBegin(int ops);                  // a pass on this thread files `ops` changes (batched if on and enough)
void BulkBatchEnd();                           // ... done: the batched trees get their final shape
void SetPhysicsQueueShrinkOnce(bool on);               // PhysicsQueueShrinkOnce, live (no-op unless installed with BulkIndexInsert)
// ---- destroy_batch.cpp (PhysicsDestroyBatch): the step's destruction of removed bodies, same physics state ----
bool InstallPhysicsDestroyBatch(bool beforeGameCode, int minProcessors);  // start-up only; the helper from minProcessors on
void SetPhysicsDestroyBatch(int mode, int minPending);                    // live once installed (0/4 off, 1, 2, 3)
void LogPhysicsDestroyBatchStats();
// streaming/stream_granularity.cpp (StreamRegisterGranularity): smaller registration steps of streamed-in levels
int32_t* FindStreamRegisterGranularityVar();      // the cvar's bound int (also on the mapped exe)
uint8_t* FindAddToWorld(bool checkPrologue);      // UWorld::AddToWorld (the function of the int's only read)
bool InstallStreamRegisterGranularity(bool beforeGameCode, const uint8_t* probeAdd);  // start-up, key on: the AddToWorld hook
void StreamGranBeforeAdd(bool considerTimeLimit); // game thread, every AddToWorld call: sets the value it should see
void SetStreamRegisterGranularity(int value);     // monitor thread, every second: StreamRegisterGranularity (live)
void StreamGranLogStats();                        // stats interval (no-op unless active)
void SetStreamInBudget(int value);                // StreamInBudget (live; 0 off, 1 = slice 1 / async 3 ms, 2 = 2 / 3 ms)
// StreamInHeavySkipMs (heavyskip 2026-11-23, S-028): the AddToWorld call of the level already being made visible
// (UWorld::CurrentLevelPendingVisibility) left for the next frame when the frame is already long at the call (StreamInBudget 1
// or 2, outside the loading mode, only calls whose time limit stock keeps; needs NpcCreationPacing's clock)
struct StreamHeavySkipFields {  // UWorld offsets read from AddToWorld's own instructions
    uint32_t pending = 0, worldType = 0, matchStarted = 0;  // CurrentLevelPendingVisibility, WorldType, bMatchStarted's byte
    uint8_t matchMask = 0;                                   // bMatchStarted's bit
    bool ok = false;
};
bool StreamHeavySkipFindFields(const uint8_t* addToWorld, size_t searchBytes, StreamHeavySkipFields* out);  // each pattern once
void StreamHeavySkipInstallFields(const uint8_t* addToWorld);  // install: find them (one log line either way)
void SetStreamInHeavySkip(int ms, int maxPerLevel);  // monitor thread, every second (live; 0 off)
bool StreamHeavySkipBeforeAdd(const void* world, const void* level, bool considerTimeLimit);  // game thread, every AddToWorld call: true = skip
bool NpcPacingFrameClock(uint64_t* startUs, uint64_t* elapsedUs);  // npcs/npc_pacing.cpp, game thread: the frame start (cap sleep end) and time since
// npcs/nav_query_priority.cpp (NavQueryPriority): the navigation query task at normal priority
bool StreamGranHookActive();                     // the AddToWorld hook is in place (shared by StreamRegisterGranularity, StreamInBudget, NavQueryPriority)
void NavQueryPriorityOnGameThread();             // game thread, every AddToWorld call (StreamGranBeforeAdd)
void SetNavQueryPriority(int value);             // monitor thread, every second: the key (live; 1 on, else off)
// physics/physics_substep_cap.cpp (PhysicsSubstepCap): the physics settings' MaxSubstepDeltaTime 0.03 / MaxSubsteps 4
void PhysicsSubstepCapOnGameThread();            // game thread, every AddToWorld call (StreamGranBeforeAdd)
void PhysicsSubstepCapFindAtStart();             // start-up, key on: FName's constructor and GUObjectArray by pattern
void SetPhysicsSubstepCap(int value);            // monitor thread, every second: the key (live; 1 on, else off)
// physics/body_spread.cpp (BodyRemovalSpread): a streamed-out level's instance bodies terminated over frames
bool InstallBodyRemovalSpread(bool beforeGameCode, int key, int perFrame, int maxFrames, int min, int nearM, bool frameHooks,
                              const wchar_t* iniPath);  // start-up only (key != 0; lab: always); needs NpcCreationPacing's hooks
void SetBodyRemovalSpread(int key, int perFrame, int maxFrames, int min, int nearM);  // monitor thread, each second (live)
void LogBodyRemovalSpreadStats();                       // stats interval (nothing when nothing happened)
const uint8_t* BodyRemovalSpreadUnregStub();            // the stub RemoveFromWorld's unregister call was patched to (or nullptr)
// streaming/endplay_slice.cpp (StreamOutEndPlaySlice; Epic UE 5.6.0 dfeb9ecce7): a streamed-out level's EndPlay in batches
bool InstallStreamOutEndPlaySlice(bool beforeGameCode, int key);  // start-up only (key != 0; lab: always), after BodyRemovalSpread
void SetStreamOutEndPlaySlice(int key);                 // monitor thread (live once installed)
void LogStreamOutEndPlaySliceStats();                   // stats interval (nothing when no level was removed)
bool StreamOutEndPlaySliceHook(void* level, int32_t n); // the hook (self-test calls it with fakes)
// memory/gc_pass_after_busy.cpp (GcPassAfterBusy): a due timer GC pass waits through busy frames (engine's one-frame delay)
bool InstallGcPassAfterBusy(bool beforeGameCode, int key, bool sharedUse = false);  // start-up only (key != 0 or GcPrepAhead on; lab: always), then live
bool GcPassAfterBusyInstalled();                            // the timer-call hook is in place (GcPrepAhead runs from it)
bool GcTimerAsyncLoading();                                 // game thread: the engine's IsAsyncLoading (GcPrepAhead's gate)
int GcTimerBusy();                                          // game thread: GcPassAfterBusy's busy signals now (1 add, 2 remove, 4 units, 8 time)
void SetGcPassAfterBusy(int key, bool memoryShort);         // monitor thread, every second (MemoryRelief's RAM/commit signal)
void LogGcPassAfterBusyStats();                             // stats interval (nothing when no timer pass fell due)
uint8_t* FindIncrementalPurgePending(const GameModule& game);  // UE's IsIncrementalPurgePending (CreateAhead; no writes)
void GcPassAfterBusyNoteStream(int kind);                   // game thread: 0 a level's AddToWorld step, 1 its RemoveFromWorld step
void GcPassAfterBusyNoteAdd(int64_t qpcTicks);              // game thread: an AddToWorld call's own time (noted when it did work)
bool GcPassAfterBusyWatching();                             // installed (or under self-test): the AddToWorld hook times its calls
float GcPassAfterBusyInterval(void* engine, bool playersConnected);  // the hook (self-test calls it with fakes)
// memory/gc_prep_ahead.cpp (GcPrepAhead): streamed-out levels prepared for the next GC pass in calm frames just before it
struct GcTimerFrame {
    float tsl;            // UEngine::TimeSinceLastPendingKillPurge, this frame's DeltaTime already added
    float interval;       // GetTimeBetweenGarbageCollectionPasses()
    bool purgePending;    // IsIncrementalPurgePending()
    bool delayed = false; // UEngine::bDelayGarbageCollection is set (GcPassAfterBusy or engine is holding this pass)
};
bool GcPrepAheadFindable();                                 // start-up: its code and the GC lock found (InstallGcPassAfterBusy's sharedUse)
bool InstallGcPrepAhead(bool beforeGameCode, int key);     // start-up only (key != 0; lab: always; needs GcPassAfterBusy's hook), then live
void SetGcPrepAhead(int key, int minAgeMs, int maxPerFrame, int budgetUs, int windowMs);  // monitor thread, every second
void LogGcPrepAheadStats();                                // stats interval (nothing when nothing happened)
bool GcPrepAheadActive();                                  // game thread: the hook should call the step
int32_t GcPrepAheadPendingCount();                         // game thread: LevelsPendingUnload.Num when GcPrepAhead is active & on (0 otherwise)
void GcPrepAheadFrame(const GcTimerFrame& f);              // game thread: the step (GcPassAfterBusy's hook, once per frame)
void GcPrepAheadNoteAdd(const void* level);                // game thread: AddToWorld's level (the "wanted again" counter)
// memory/gc_mark_priority.cpp (GcMarkPriority): a task worker runs its part of a GC pass's mark at least at normal priority
bool InstallGcMarkPriority(bool beforeGameCode, int key);  // start-up only (key != 0; lab: always), then live
void SetGcMarkPriority(int key);                           // monitor thread, every second: 0 off, 1 normal, 2 above normal
bool GcMarkPriorityInstalled();
void LogGcMarkPriorityStats();                             // stats interval (nothing when no pass ran)
// loading/startup_bar_finish.cpp (StartupBarFinish, loader106; S-058): the loading-bar finish loops end at their first step
bool InstallStartupBarFinish(bool beforeGameCode, int key);  // start-up only (key != 0; lab: always, timing the loops)
void SetStartupBarFinish(int key);                    // monitor thread (live once installed, from the next loop)
void LogStartupBarFinishStats();                      // stats interval (nothing when no loop ran)
void StartupBarFinishStep(uint64_t arg, uint8_t* data, uint64_t site);  // the hook (self-test calls it with a fake step)
uint64_t StartupBarFinishDtor(uint64_t menu, uint64_t flags);  // the destructor-call hook (spends key 1; self-test with a fake)
// loading/topic_sort.cpp (TopicSort, gapfix; S-058): the dialogue-topic list sort (exe+0x684EC60) as a stable merge sort
bool InstallTopicSort(bool beforeGameCode, int key);  // start-up only (key != 0; lab: always, timing the sorts)
void SetTopicSort(int key);                          // monitor thread (live once installed)
void LogTopicSortStats();                            // stats interval (nothing when no sort ran)
void TopicSortEntry(void* list);                     // the entry's target (self-test calls it through the patched entry)
// loading/form_cast_cache.cpp (FormCastCache, s058cut; S-058): the per-form component table exe+0x692E4D0 from a per-class cache
bool InstallFormCastCache(bool beforeGameCode, int key);  // start-up only (key != 0)
void SetFormCastCache(int key);                           // monitor thread (live once installed)
void LogFormCastCacheStats();                             // stats interval
uint64_t FormCastCacheFill(void** table, uint8_t* form);  // the entry's target
// loading/owner_scan_hint.cpp (OwnerScanHint, s058cut; S-058): the info reset's topic-of-info walk exe+0x684DB60 with a last-topic hint
bool InstallOwnerScanHint(bool beforeGameCode, int key);  // start-up only (key != 0)
void SetOwnerScanHint(int key);                           // monitor thread (live once installed)
void LogOwnerScanHintStats();                             // stats interval
uint8_t* OwnerScanHintCall(uint8_t* info, void* returnAddress);  // the hook's body (self-test passes the return address)
// loading/plugin_prefetch.cpp (PluginPrefetch, gapfix; S-058): the active plugin files read once at start-up
void StartPluginPrefetch(int key);  // start-up (both routes); starts a thread that exits when done
void PluginPrefetchParse(const char* text, size_t len, std::vector<std::wstring>* out);  // Plugins.txt -> plain names
std::wstring PluginPrefetchDataDir(const std::wstring& exePath, const wchar_t* literal);   // "" when it does not fit
bool PluginPrefetchFindLiteral(const GameModule& game);  // the game's L"Dev/ObvData/Data/Plugins.txt" in .rdata
// menus/menu_file_prefetch.cpp (MenuFilePrefetch, s050first; S-050 / S-051): the loose menu files read once at start-up
struct MenuFilePrefetchResult {
    int files = 0;
    uint64_t bytes = 0;
    double slowestMs = 0;
    std::wstring slowest;
};
void StartMenuFilePrefetch(int key);  // start-up (both routes); starts a thread that exits when done
std::wstring MenuFilePrefetchDir(const std::wstring& exePath, const wchar_t* literal);  // <data folder>\Menus; "" when it does not fit
void MenuFilePrefetchRun(const std::wstring& dir, MenuFilePrefetchResult* r);  // the thread's work, synchronous (self-test)
// loading/reset_loaders.cpp (ResetLoadersNoFlush; Epic UE 5.4.0 0d790f0ba5): no flush for a package without a linker
bool InstallResetLoadersNoFlush(bool beforeGameCode, bool key);  // start-up only (key on; lab: always)
void SetResetLoadersNoFlush(bool on);                   // monitor thread (live once installed)
void LogResetLoadersNoFlushStats();                     // stats interval (nothing when not called)
void ResetLoadersNoFlushHook(void* obj);                // the hook (self-test calls it with fakes)
// guards/pair_race.cpp (PairReleaseOnce, game bug fix; lab also PairRaceProbe): each pairing buffer released once
bool InstallPairRace(bool beforeGameCode, int fixKey, const wchar_t* iniPath);  // start-up only (lab: PairRaceProbe's own key)
void LogPairReleaseOnceStats();   // stats interval: the skipped early releases, when the count changed
struct PairRaceDiscovery {
    uint8_t* release, *acquire, *first, *dtor, *drain, *erase, *runSession;  // pool Release, Acquire (lab); early release; destructor; manager +8; erase; RunSession
    void** releaseSlot, **acquireSlot;  // the pool vtable (lab)
    uint8_t* runCall;                   // RunSession's call of the early release (exe+0x45910F0)
    uint8_t* firstRet, *dtorRet, *drainRet;  // where the pool Release returns to at the three teardown sites
    uint8_t* stepLoop, *preTickRet, *flowRet;  // exe+0x489C880 and its two callers' return addresses (lab; may stay null)
};
bool PairRaceDiscover(const GameModule& game, PairRaceDiscovery* out, const char** missing);  // self-test (no writes)
// render/water_info_skip.cpp (WaterInfoSkip): a water zone's same-input water-info redraw skipped (equivalent)
bool InstallWaterInfoSkip(bool beforeGameCode, int key, uint8_t* gtFn, const wchar_t* iniPath);  // start-up, after InstallWaterCapture
bool WaterInfoSkipInstalled();
void SetWaterInfoSkip(int mode);                     // live: 0 off, 1 skip same-input redraws (lab: 2 proof)
bool WaterInfoSkipGt(const uint8_t* ctx);            // game thread, before UpdateWaterInfoRendering: true = skip the call
void LogWaterInfoSkipStats();
uint8_t* FsrPreAlphaHooked();                        // water_info.cpp: FSR3's PostRenderOpaque once its slot is hooked (CaptureFsrCopySkip)
uint8_t* WaterInfoGtSite();                          // water_info.cpp: UpdateWaterInfoRendering when its game-thread detour is in
uint64_t WaterInfoGtCalls();                         // ... and how often that detour was called (skipped calls too)
// render/water_spread.cpp (WaterInfoSpread): water-info updates spread over frames / merged (equivalent; port130k)
bool InstallWaterInfoSpread(bool beforeGameCode, int mode, int nearM, int perFrame, int maxFrames, int mergeMs);  // start-up only
void SetWaterInfoSpread(int mode, int nearM, int perFrame, int maxFrames, int mergeMs);  // live once installed
void LogWaterInfoSpreadStats();
// WaterInfoAfterCrossing (waterlate, S-003): a zone's water-info request held while levels are added / removed, bounded
void SetWaterInfoAfterCrossing(int afterMs, int quietMs);  // before InstallWaterInfoSpread (installs the site when on), then live
void WaterCrossingNoteStream();                     // game thread: a level add / remove step (StreamOutEndPlaySlice's hook)
bool WaterCrossingWatching();                       // installed and on: the AddToWorld hook times its calls
void WaterCrossingNoteAdd(int64_t qpcTicks);        // StreamRegisterGranularity's AddToWorld hook: the call's own time (QPC ticks)
int StreamLoadingModeNow();                         // stream_granularity.cpp, game thread: Altar's loading mode 1 / 0, -1 unknown
// menus/map_spread.cpp (MapPopupSpread): the map menu's icon build (drop lists cleared unseen, reuse equal rebuilds; port130k)
bool InstallMenuLoadKeep(bool beforeGameCode);   // menus/menu_load_keep.cpp (menubuild): start-up only
void SetMenuLoadKeep(int mode, int capMB);       // live once installed: 0 off, 1 keep, (lab) 2 observe
void MenuLoadKeepTick();                         // monitor thread, about once a second (finds the FName pool)
void LogMenuLoadKeepStats();                     // stats interval
uint8_t* MenuLoadKeepFindTryLoad(const GameModule& game);  // self-test: FSoftObjectPath::TryLoad on the mapped exe
uint8_t* MenuLoadKeepFindLoopCall(const GameModule& game);  // the exe+0x491ED70 loop's LoadSynchronous call (fix1126)
void SetMenuInputContextCache(int mode);         // MenuInputContextCache: live 0 / 1 (lab 2 = on + compare)
bool InstallMapPopupSpread(bool beforeGameCode, int mode, bool pacingHooked);  // start-up only (native tables before registration)
void SetMapPopupSpread(int mode);                 // live once installed: 0, 1 drop, 4 reuse, 5 both, + 16 once (with 4)
void SetMapOnceShapeGuard(int on);               // lab maponce: 0 = ignore the hover Blueprint shape check
void SetMapLocalListOnce(int mode);                // MapLocalListOnce (maplocal2): live
void SetMapIconKeepInOpen(bool on);               // MapIconKeepInOpen (maplocal): live; acts only while MapIconKeep is on
void SetMapIconKeep(int mode);                    // MapIconKeep: 0 off, 1 on (install at start-up when != 0; a change applies at a frame end)
void SetMapColdKeys(int playerTurnReuse, int iconAhead, int hiddenListLater);  // mapcold (S-051): MapPlayerTurnReuse, MapIconAhead
                                                 // (start-up when != 0, then live), MapHiddenListLater (live)
// map_marker_count.cpp (S-051, mapfirst): how many markers the world map will show, read from the old engine's own lists, for
// the spares MapIconAhead makes before the session's first map opening. Reads only.
struct MapMarkerSites {
    uint8_t *tes = nullptr, *worlds = nullptr;  // globals: TES; the holder of the world list
    int32_t world = 0, parent = 0, refs = 0, extras = 0;  // TES's current world; a world's parent; a cell's reference list; a reference's extra data
    uint8_t name = 0, cell = 0, head = 0, type = 0, data = 0;  // a world's name and persistent cell; the list's first node; the marker's extra-data type, its data
    uint32_t fallback = 0;                       // the form id of the world the map shows without a current world
};
bool MapMarkerCountDiscover(const GameModule& game, MapMarkerSites* out);  // patterns and checks only, nothing written
const char* MapMarkerCountInstall();             // start-up (no code changed); nullptr, or what was not found
bool MapMarkerGameUp();                          // GT: a game is loaded (not the title screen)
int MapMarkerCount(const char** why);            // GT: the count; < 0 = not known (why)
const char* MapIconsReady(int* need, int* have);  // the next map open's markers are ready (spares): nullptr, else why not (MapOpenSplit)
// the same for the map page the open shows (0 world, 1 local, -1 not known = the world list); *local: the local list's count was asked
// (MapIconAhead bit 2 with MapHiddenListLater on); MapIconAhead bit 4: up to 4 missing. usedByOpen: spares handed out since the open
// command began when a local list was built in it (they count as had on the local page)
const char* MapIconsReadyFor(int shown, int usedByOpen, int* need, int* have, bool* local);
bool MapHiddenListLaterPasses();   // MapHiddenListLater + 4 (L2) can act: bit 4, MapPopupSpread + 16, both natives' ids known (review revL2 S2-1)
uint64_t MapHiddenListOwedBuilt(); // L2: passed lists built before their clear so far ("owed")
uint64_t MapSpreadListsBuilt(int kind);          // GT: outermost map lists built so far: 0 world, 1 local (neither MapHiddenListLater's calm builds), 2 all
uint64_t MapSpreadSparesHanded();                // GT: MapIconAhead spares handed out so far
int MapSpreadHiddenPage(const void* w);           // GT: 1 = w is on a widget switcher's page that is not the active one, 0 = not, -1 = not readable
int MapIconKeepMode(int raw);                     // the ini value -> internal mode (public: 0 / 21; lab bits, see map_spread.cpp)
void SetMapOnceQuiet(int mask);                   // lab maponce: bit 16's quiet readers (-1 = the built-in set)
void SetMapPopupSpreadMouseQuiet(int on);         // MapPopupSpreadMouseQuiet (mapspreadrace): 0 / 1, live (needs MapPopupSpread + 16)
void MapPopupSpreadFrameEnd(uint64_t frame);      // GT, NpcCreationPacing's frame end
void MapPopupSpreadPairing(bool begin);           // GT, NpcCreationPacing's FrameRun: its main pairing run begins / ended
void MapPopupSpreadPostTick();                    // GT, NpcCreationPacing's post-actor-tick end call
// MapOpenSplitIcons (mapzero 2026-12-15, S-051): a split open's kept icon lists wait for MapOpenSplit's replay. GT only.
void MapPopupSpreadCarryArm(const uint8_t* objArray);  // the open's push is held: this pairing run's end leaves the lists
MapIconCarry MapPopupSpreadCarryEnd(bool drop);        // the replay begins: kept work again (drop = none comes: let it go)
MapIconWork MapPopupSpreadWork();                      // every icon list built / reused so far
const char* MapPopupSpreadReaderName(int why);         // MapIconCarry::earlyWhy for the log
void LogMapPopupSpreadStats();
// menus/gpu_menu_shot.cpp (GpuMenuShot, worker gpushot; public since 1.3.0, port130k): the menu backdrop made on the GPU
struct GpuMenuShotSites {
    uint8_t* copyTexture; void** copySlot; uint8_t* handler; uint8_t* createTexCall; uint8_t* createTex;
    uint8_t* transition; uint8_t* addBarrier; uint8_t* flush; uint8_t* residency; uint8_t* service;
    uint8_t* saveCallback; uint8_t* saveFunction; const char* leftoverWhy;  // leftover save bindings (nullptr why = handled)
};
const char* GpuMenuShotDiscover(const GameModule& game, GpuMenuShotSites* out);  // nullptr = all sites found (self-test too)
bool InstallGpuMenuShot();                                   // start-up (after SaveThumbnailAsync's and the resize hooks)
void SetGpuMenuShotSpare(int on);                            // live 0/1 once GpuMenuShot is installed (menushotspare)
bool GpuMenuShotViewBuildFound(const uint8_t* handler);         // the handler's FImageView construction (self-test too)
// GpuMenuShotProbeAhead (mapbuild13, S-051 design L1): the back buffer's format learned ahead (game thread, every frame)
struct GpuMenuShotProbeAheadView {
    bool keyOn = false, installed = false;
    int mode = 0, setup = -1;          // GpuMenuShotMode(); gh54 setup: -1 not decided, 0 allowed, 1 not on this setup
    bool inTakeover = false, svcIdle = false, jobsIdle = false, formatKnown = false, wanted = false;
    double sinceLastMs = 0;            // since the last probe ahead
    bool playSeen = false;             // mapbuild13fix (review S2-1): the session's first loading screen has ended
};
const char* GpuMenuShotProbeAheadRule(const GpuMenuShotProbeAheadView& v);  // nullptr = probe now (self-tested)
void SetGpuMenuShotProbeAhead(int on);                       // live 0/1 (monitor thread)
// GpuMenuShotBuffersAhead (firstbuild 2026-12-17, S-051): the takeover's buffers made behind a loading screen (game thread, every frame)
struct GpuMenuShotBuffersAheadView {
    bool keyOn = false, installed = false, made = false, haveBuffers = false, loading = false, relief = false, inFlight = false;
    bool loadPeak = false;             // T5 fix: LoadPeakKeepsBack's episode now (relief = MemoryRelief / VramDemote only)
    bool laterScreen = false;          // a pair made ahead, and a later loading screen than the one that made it is up now
    double laterScreenMs = 0;          // review4 S3-7: how long that later screen has been up
    int mode = 0, setup = -1;          // GpuMenuShotMode(); gh54 setup: -1 not decided, 0 allowed, 1 not on this setup
    double sinceTryMs = 1e9;           // since the last probe or memory read of this key
    int format = -1, w = 0, h = 0;     // the back buffer as probed (-1 not seen)
    int vram = -1;                     // room for the pair + LoadPeakKeepsBack's margin: -1 not read, 0 no, 1 yes
};
const char* GpuMenuShotBuffersAheadRule(const GpuMenuShotBuffersAheadView& v, int* act);  // act 0 none, 1 give back, 2 probe, 3 read memory, 4 make
void SetGpuMenuShotBuffersAhead(int on, bool relief, bool loadPeak, int marginMB);  // live (monitor thread); relief: MemoryRelief / VramDemote
void GpuMenuShotProbeAhead(void* viewport);                  // GT, every frame (menu_open_flash.cpp's ProcessScreenShots hook)
bool SaveThumbProbe(void* viewport, void* marker);           // saves/save_thumb.cpp: GetViewportScreenShot with a probe marker, no flush
void SetGpuMenuShot(int mode, bool hdrMenuBackground);       // live 0/1 (3 = the compare test; lab: 2)
int GpuMenuShotMode();
uint8_t* GpuMenuShotHandlerFn();
bool GpuMenuShotSkipResize(int32_t srcW, int32_t srcH, int32_t dstW, int32_t dstH, bool linear);  // image_resize.cpp
int GpuMenuShotPrepare(int32_t x0, int32_t y0, int32_t w, int32_t h, bool hdr, const char** why); // GT: job + 1, or 0
uint8_t* GpuMenuShotServiceFn();                // Altar's screenshot service (the engine delegate's listener)
const uint8_t* GpuMenuShotServiceDelegate();    // the engine delegate its code unbinds from (must be save_thumb's)
bool GpuMenuShotIsAdjustingExec(const uint8_t* exec);
// gh54 (GitHub issue #54): setups the takeover is not made on (self-tested rules). Layer rule: a reason, kGpuMenuShotLayerScan
// (a proxy DLL name outside the Windows system folder: its image is searched for OptiScaler's name) or nullptr.
extern const char* const kGpuMenuShotLayerScan;
const char* GpuMenuShotLayerRule(const wchar_t* moduleName, bool fromSystemFolder);
int GpuMenuShotLayerSeen();  // game thread: 1 = a swap-chain layer (OptiScaler, a DXGI proxy ...) is loaded, 0 = none, -1 = not looked yet
const char* GpuMenuShotSetupRule(uint32_t vendorId, const char* layer);  // nullptr = the takeover may run
bool GpuMenuShotImageHolds(const uint8_t* base, size_t size, const char* text);  // a loaded module's image holds the text
// Leftover save-thumbnail bindings on the screenshot service (shot130q; the game's behaviour after a save made in a menu):
struct GpuMenuShotLeftoverView {
    bool callback, rawExec, holder, saveSystem; int32_t state; bool eventSlot, eventDone, handleOnEngine;
    int32_t resX, resY; float multiplier;
};
const char* GpuMenuShotLeftoverRule(const GpuMenuShotLeftoverView& v);  // nullptr = may be held out (self-test)
bool GpuMenuShotLeftover(const uint8_t* fn, uint8_t* holder, bool rawExec, const char** why);  // GT: may it be held out?
bool GpuMenuShotEventDone(const void* ev);                                   // the callback's own test (null = done)
bool GpuMenuShotHandleOnDelegate(const uint8_t* delegate, uint64_t handle);  // what the callback's Remove would find
struct GpuMenuShotHeld {                       // leftovers held out of one call (their raw delegate's function swapped)
    static constexpr int kMax = 16;
    int n = 0; uint8_t* inst[kMax] = {}; void* fn[kMax] = {};
};
bool GpuMenuShotHeldAdd(GpuMenuShotHeld& h, uint8_t* inst);   // false = full
void GpuMenuShotHeldSwap(GpuMenuShotHeld& h, bool hold);      // hold: function slots -> no-op; false: restored
void GpuMenuShotNoteLeftovers(int job, const GpuMenuShotHeld& h);  // GT: held out of the placeholder call
void GpuMenuShotBeginCapture(int job);         // GT: around the service delegate's call with an empty picture
int GpuMenuShotEndCapture();                    // -> textures made
uint32_t GpuMenuShotServiceArm(int job, uint64_t weak, int32_t adj, void* weakGet, int32_t w, int32_t h);  // -> generation
void GpuMenuShotSetHandlers(int job, const uint64_t* weak, const int32_t* adj, int n);  // GT: the checked backdrop handlers (fallback)
void GpuMenuShotServicePixels(uint32_t gen, const uint32_t* pixels, int32_t w, int32_t h);  // helper thread: the read-back picture (copied)
void GpuMenuShotGameThreadFrame();              // GT, every frame (menu_open_flash.cpp's ProcessScreenShots hook)
// menu_prebuild.cpp (MenuPrebuildLoad, S-051 P2): the player menu's Slate built behind a loading screen
struct GameModule;
const char* MenuPrebuildDiscover(const GameModule& game, uint8_t** take, uint8_t** priv, int* gcOff, uint8_t** getSub, uint8_t** getType);
bool InstallMenuPrebuildLoad(bool beforeGameCode, int mode, bool takeOwnedElsewhere);  // start-up (TakeWidget_Private's entry)
void SetMenuPrebuildLoad(int mode, int capMb);   // monitor thread, live once installed
bool MenuPrebuildOwnsTake();                     // installed: its TakeWidget_Private detour calls the lab's MenuHoldAfterTake
void MenuPrebuildFrameEnd();                     // GT, NpcCreationPacing's frame end
void LogMenuPrebuildStats();
void SetMenuOldHintDrop(int mode);                // MenuOldHintDrop (S-051): monitor thread, live once the detour above is installed
void LogMenuOldHintStats();
bool MenuOldHintFind(const GameModule& game);    // where a hint keeps its action and that action's own text (nothing patched)
void SetMenuUnusedPageDrop(int mode);             // MenuUnusedPageDrop (S-051): monitor thread, live once the detour above is installed
void LogMenuUnusedPageStats();
int MenuPrebuildGcOffset(uint8_t** getSub, uint8_t** getType);  // MyGCWidget offset + input getters from MenuPrebuildLoad's install; -1 if not installed
int MenuPrebuildShellTakeDepth();                // GT: > 0 inside the player menu's push take (MenuPageAhead's H3)
uint32_t MenuPrebuildSettingsEpoch();            // GT: pause / settings root takes seen (MenuPageAhead's H5)
void* MenuPrebuildShellSeen();                   // GT: the player menu the game last built Slate for (alive), or nullptr
bool MenuPrebuildHoldsTree();                    // GT: a whole player-menu tree is held (MenuPageAhead makes no page then)
void MenuPrebuildServePageAhead(bool on);        // the TakeWidget_Private detour counts the two above (MenuPageAhead installed)
// menu_pageahead.cpp (MenuPageAhead, S-051 stage 2): spare player-menu pages made behind loading screens
const char* MenuPageAheadDiscover(const GameModule& game, uint8_t** create);
bool InstallMenuPageAhead(bool beforeGameCode, bool takeHooked, int mode);  // start-up (CreateInstanceInternal's entry)
void SetMenuPageAhead(int mode, int capMb, int idle, int tabs, int slate);  // monitor thread, live once installed
void SetMenuPrebuildMap(int on);
bool MenuPrebuildMapAllowed();  // MenuPrebuildMap in effect (always false in the public build; self-test)                 // lab MenuPrebuildMap (mapshell): the map page allowed for MenuPrebuildLoad
void SetMenuHintAhead(int mode);                  // MenuHintAhead (S-051): monitor thread, live once MenuPageAhead's detour is installed
void SetMapPageAhead(int mode, int idle, int slate);  // MapPageAhead (S-051 2b) + MapPageSlateAhead (P2): monitor thread, live once installed
// the held spare map page while the session had no map opening yet (else nullptr), its local player and world (MapIconAhead's first spares)
void* MapPageAheadFirstSpare(void** lp, void** world);
bool MapOpenSplitMapStock(const void* questPage, void* fnameFind);  // GT: the map pages, their maps and marker classes are the game's own
uint64_t MenuPageAheadEndUs();                   // GT: what the newest MenuPageAheadFrameEnd took (a spare page made there)
void MenuPageAheadFrameEnd();                    // GT, NpcCreationPacing's frame end (the start of the next frame, before the world ticks)
uint64_t MenuPageAheadFrameEdge();               // GT (returns the us of a build it made, else 0), MaxTickRateHook before the cap's wait: the frame's picture is handed over; idle builds run here
void LogMenuPageAheadStats();
// menu_gpu_warm.cpp (MenuGpuWarm, S-108): the card kept busy while a player menu closes (needs MenuOpenFlashFix's hooks)
constexpr int kMenuGpuWarmSignals = 6;          // close signals: player menu, pause menu, legacy CloseMenu (lab stamp), close press,
                                                 // container exit, book close
struct GameModule;
bool MenuGpuWarmDiscover(const GameModule& game, uint8_t** closeAto, uint8_t** closePause, uint8_t** legacyClose);
bool InstallMenuGpuWarm(bool beforeGameCode, bool perFrameHook);  // start-up (two function entries -> counting stubs)
void SetMenuGpuWarm(int mode, int signalMask);  // monitor thread, live: 0 off, 1 whole menu (rests), 2 (lab) close signal, 3 close press
void MenuGpuWarmMenuOpened();                   // GT: RequestCapture (a player menu with the preview box opened)
void MenuGpuWarmGameThreadFrame();              // GT, every frame, after the frame's scene was sent
void LogMenuGpuWarmStats();
bool GpuMenuShotSkipping();                     // GT: inside the service call with a placeholder (menu_hdr_background.cpp)
void* GpuMenuShotMarker(int job);
void* GpuMenuShotProbeMarker();
bool GpuMenuShotIsMarker(const void* outData);
void GpuMenuShotRenderThread(void** ctx, void* cmdList);
bool GpuMenuShotVerify(int job, const uint32_t* ref, int32_t w, int32_t h);
void GpuMenuShotTaken(int job, uint64_t gtTicks);
void GpuMenuShotDeclined(const char* why);
void LogGpuMenuShotStats();
struct SaveThumbRhi {
    void* readbackCtor; void* readbackVtable; void* executeAndReset; void* initContexts; void** rhiGlobal; bool hdrRoute;
    void* engineFree;  // FMemory::Free (any thread)
};
bool SaveThumbInternals(SaveThumbRhi* out);  // saves/save_thumb.cpp: its render-thread helpers, once installed (GpuMenuShot)
// npcs/repath_parallel.cpp (RepathParallel): a TickActor's queued re-searches' A* on helper threads, served on identical inputs
bool InstallRepathParallel(bool beforeGameCode, int key, int minQueued, int threads, bool helpersAllowed, bool labProbe,
                           int earlyKey, int deferKey);  // start-up only; earlyKey = RepathEarly, deferKey = RepathDefer
void SetRepathEarly(int key);                                          // monitor thread, each second (live once installed)
void SetRepathDefer(int key, int graceUs, int maxFrames, int toleranceUu);  // monitor thread, each second (live once installed)
void SetRepathParallel(int mode, int minQueued, bool helpersAllowed);  // monitor thread, each second (live once installed)
void LogRepathParallelStats();                                         // stats interval (no line when nothing ran)
// render/lumen_cards_narrow.cpp (LumenCardsNarrow): the Lumen mapping upload sends only the instances whose group changed (identical)
struct LumenCardsOffsets { uint32_t list, groupList, groupsData, bits, bitsNum, sceneData, primNumInst, primOffset, primGroupsNum, primIndices; };
bool LumenMeshCardsDiscover(const GameModule& game, uint8_t** call, uint8_t** fn, LumenCardsOffsets* o, const char** why);  // also the lab probe's
bool InstallLumenCardsNarrow(bool beforeGameCode, int key);  // start-up only (key != 0), then live
void SetLumenCardsNarrow(int value);                         // monitor thread, each second (live once installed)
void LogLumenCardsNarrowStats();                             // stats interval (no line when nothing ran)
// An observer called at the lists' reset (render thread, before they are emptied), through LumenCardsNarrow's reset patch, or a
// reset-only patch when that fix is not installed (start-up only). False (with why) = no reset hook.
bool LumenListsResetObserve(void (*observer)(const void* lumenSceneData), const char** why);
// render/lumen_scan_cull.cpp (LumenScanCull, lumenscan; public since 1.4.0): Lumen's CPU primitive scan reads only the blocks of groups that can emit a request
struct LumenScanBlock {   // one per 64 group indices (36 bytes): what the block's last scan saw
    float lo[3], hi[3];   // box over its candidates (MeshCardsIndex -1, valid mesh cards)
    float maxExt;         // the largest GetExtent().GetMax() of its near candidates (not far field)
    float maxExtFar;      // ... of its far-field candidates
    uint8_t flags;        // 1 empty, 2 emissive, 4 cards, 8 merged, 16 far-field candidates, 32 bad box, 64 added, 128 near candidates
    uint8_t pad[3];
};
bool InstallLumenScanCull(bool beforeGameCode, int key);  // start-up only (key != 0), then live 0 / 1 / 2
void SetLumenScanCull(int value);                         // monitor thread (live once installed)
void LogLumenScanCullStats(bool detailed);               // per stats interval (no line when nothing ran); lab: detailed = every 10 s (LumenScanCullStats=1)
LumenScanBlock* LumenScanBlocks(int32_t* count);          // the summaries (for a later GPU-side use)
void LumenScanCullTask(void* task);                       // the hooks (the self-test calls them directly)
void LumenScanCullPrep(void* lumenSceneData);
void LumenScanCullPost();
void LumenScanCullListsReset(const void* lumenSceneData);
// render/lumen_remove_fast.cpp (LumenRemoveFast): Consolidate hybrid sort, PrimitiveGroupUpload loop, capacity retention, Single-Pass Fused Loop A+B, Loop B pure-store fast path
bool InstallLumenRemoveFast(bool beforeGameCode);  // start-up only (after LumenCardsNarrow / LumenScanCull)
void SetLumenRemoveFastKeep(bool keepEnabled);     // monitor thread (live: respects LumenKeepArrayCapacity & MemoryRelief)
void LogLumenRemoveFastStats();                    // stats interval
// render/lumen_add_fast.cpp (LumenAddFast): UpdateLumenScenePrimitives unmerged ISM Add-Pass & FSpanAllocator::Allocate
bool InstallLumenAddFast(bool beforeGameCode);  // start-up only (after LumenKeepArrayCapacity & LumenRemoveFast)
void LogLumenAddFastStats();                    // stats interval
// streaming/async_work_wait.cpp (AsyncWorkNoBusyWait + PsoTaskNoBusyWait + DxrAltarPutBack):
// SkeletalMergeNoBusyWait + GrassBuildNoBusyWait + PsoTaskNoBusyWait + Exact-Depth Altar Compile Put-Back
bool InstallAsyncWorkNoBusyWait(bool beforeGameCode);  // start-up only
void LogAsyncWorkNoBusyWaitStats();                    // stats interval
// render/buffer_floor.cpp (InstanceBufferFloor; lab also SceneBufferFloorMiB): the GPU scene instance buffer at 192 MiB at its first large need
bool InstallBufferFloor(bool beforeGameCode, int instanceKey, bool gpuSceneKeep, const wchar_t* iniPath);  // start-up only
uint32_t BufferFloorGrow(int kind, uint32_t use, uint32_t need);        // GpuSceneKeep: the size a growth gets
bool BufferFloorHold(int kind, uint32_t need, uint32_t capacity);       // GpuSceneKeep: keep the capacity at this need
struct BufferFloorChoice { bool on; uint32_t instanceSlots; uint64_t sceneBytes; const char* why; };
BufferFloorChoice BufferFloorChoose(double budgetMB, double usedMB, int instanceKey, int sceneKey);  // the gate and the tiers
void BodySpreadFrame();                                 // GT, every frame start (NpcCreationPacing's cap hook)
void BodySpreadPostTick();                              // GT, every post-actor tick (NpcCreationPacing)
// ---- npc_bodies.cpp (NpcBodiesOneLock): a character's physics bodies and constraints under one hold of the scene lock ----
bool InstallNpcBodiesOneLock(bool beforeGameCode);  // start-up only (one call redirected)
void SetNpcBodiesOneLock(int mode);                 // live once installed: 0 off, 1 on
void LogNpcBodiesOneLockStats();
// ---- rig_setup.cpp (RigVmHashMemo, RigLogicMapCache): identical shortcuts in an NPC's Control Rig set-up ----
bool InstallRigSetup(bool beforeGameCode);  // start-up only
void SetRigSetup(int vmHashMemo, int mapCache);  // live once installed: 0 off, 1 on, 2 verify
void LogRigSetupStats();
// ---- render/df_atlas_keep.cpp (DfAtlasKeep, dfatlas 2026-11-26; S-001): the distance-field brick atlas is not re-created smaller ----
struct DfAtlasSites {
    const uint8_t* fn = nullptr;               // FDistanceFieldSceneData::ResizeBrickAtlasIfNeeded
    const uint8_t* registerTexture = nullptr;  // FRDGBuilder::RegisterExternalTexture (the function's own no-resize call)
    const void* xyCvar = nullptr;              // the globals it reads (cvar data pointers, the block size)
    const void* blockBricks = nullptr;
    const void* maxZCvar = nullptr;
    const void* everyCvar = nullptr;
};
bool DfAtlasKeepFind(const GameModule& game, DfAtlasSites* out);  // by byte pattern; false = not found once / a check failed
bool InstallDfAtlasKeep(bool beforeGameCode);  // entry detour (aligned 5-byte jump); start-up
void SetDfAtlasKeep(int mode);                 // live once installed: 1 keep, 0 / 2 the game's way (re-creations logged)
void LogDfAtlasKeepStats();
// render/df_scene_keep.cpp (DfObjectBufferKeep, DfMappingReserve, DfAddSpread; S-087): the distance-field scene's capacity and adds
bool InstallDfSceneKeep(bool beforeGameCode, int bufKey, int mapKey, int spreadKey, int budget, int nearM);  // start-up only
void SetDfSceneKeep(int bufKey, int mapKey, int spreadKey, int budget, int nearM);  // monitor thread (live once installed)
void LogDfSceneKeepStats();                                                         // stats interval (nothing when nothing happened)
void DfAddSpreadDfobHook(void* dfs, void* graph, void* queue, void* scene, void* assetAdds, void* assetRemoves);  // the hooks (self-test)
void DfAddSpreadAddHook(bool add, void* scene, void* prim, void* xforms, void* indices, void* assetAdds, void* assetRemoves);
int32_t DfAtlasGameZ(int32_t maxSize, int32_t blockBricks, int32_t xy, int32_t maxZ);  // the game's atlas depth in bricks (self-test)
bool DfAtlasKeepDecide(int32_t gameZ, int32_t curZ, int32_t dimX, int32_t dimY, int32_t xy, int32_t maxZ, int32_t descX,
                       int32_t descY, int32_t descDepth, int32_t everyFrame);  // true = keep the atlas (self-test)
// ---- rt_scene_keep.cpp (RtSceneBufferKeep): the ray tracing scene's TLAS buffer is not re-created smaller ----
bool FindRtSceneKeep();
bool InstallRtSceneKeep(bool beforeGameCode);  // start-up only
void SetRtSceneKeep(int mode);                 // live once installed: 1 keep, 0/2 the game's way
void LogRtSceneKeepStats();
bool RtSceneLogCreate(int site, uint32_t size, uint32_t was, uint64_t us);  // whether a buffer creation gets a log line (0 = TLAS)
uint32_t RtSceneGrowSize(uint32_t need, uint32_t last, uint32_t peak, int loading);  // RtSceneBufferGrowToPeak: the TLAS buffer size to make (loading 1 / 0 / -1 unknown)
uint32_t RtScenePlayGrowSize(uint32_t need, uint32_t last, bool headroomOk);         // budget-gated geometric TLAS growth in play
void SetRtSceneGrowPeak(bool on);
// ---- memory/local_map_destroy_fast.cpp (LocalMapDestroyBatch): O(N+M) batched ULocalMapComponent::BeginDestroy ----
bool InstallLocalMapDestroyFast(bool beforeGameCode);  // start-up only
void SetLocalMapDestroyFast(bool on);                  // monitor thread: live on/off
void LocalMapDestroyEnterPurgeSlice();                 // game thread (PurgeSliceHook): opens per-slice swept-clean cache
void LocalMapDestroyLeavePurgeSlice();                 // game thread (PurgeSliceHook): closes per-slice swept-clean cache
void LogLocalMapDestroyFastStats();
// ---- memory/load_peak_keeps.cpp (LoadPeakKeepsBack, and the loading-screen state both S-001 keys read) ----
void LoadingStateFrame(bool travelPending);  // game thread, once per frame (NpcCreationPacing's frame hook)
int LoadingStateOf(int32_t named, int32_t mode, bool travel, bool known);  // 1 loading screen, 0 not, -1 unknown (self-test)
int LoadingScreenNow();  // any thread: the last game-thread frame was a loading screen 1 / 0; -1 unknown (not wanted, no frame hook)
uint64_t LoadingScreenSince();  // spareup2, any thread: QPC of the game-thread frame the loading state turned 1; 0 = not 1 now
void SetLoadingStateWanted(bool on);  // monitor thread: a reader key is on (else the frame hook reads nothing)
bool LoadPeakKeepsTick(bool on, int marginMB);  // monitor thread: true = our video-memory keeps back now
bool LoadPeakKeepsDecide(bool on, int loading, uint64_t usedNow, uint64_t peakRecent, uint64_t budget, uint64_t marginMB);  // MB (self-test)
uint64_t LoadPeakBudgetFloor(uint64_t windowMin, uint64_t sessionMax);  // MB: the budget the decision uses (self-test)
bool LoadPeakHandBackNow();  // RHI thread (UploadMemoryKeep's clean-up): the keep's hand-back happens only while the screen is up
void SetLoadPeakHandBackGate(bool on);  // monitor thread: UploadMemoryKeep is off for LoadPeakKeepsBack (hand back only in loading frames)
bool LoadPeakDrainNow();  // any thread: LoadPeakDrain on, the game within the margin of its budget, and the loading state is 1
void SetLoadPeakDrain(bool on);  // monitor thread
// ---- memory/load_peak_drain.cpp (LoadPeakDrain: the engine's emptied upload pages / pools go back sooner behind the screen) ----
bool FindLoadPeakDrain(const GameModule& game, uint32_t* callRva, uint32_t* guardRva);
bool InstallLoadPeakDrain(bool beforeGameCode);  // start-up only
bool LoadPeakDrainRepeatDecide(bool drain, uint32_t already, int pagesPerFrame);  // self-test
void SetLoadPeakDrainPages(int pages);
void SetUploadPageScreenRelease(bool on, int capMs);  // monitor thread (live; the stub is LoadPeakDrain's)
bool UploadPageScreenReleaseDecide(bool on, int loading, uint64_t sinceCreateMs, uint64_t spentUs, uint64_t nextUs, uint64_t capUs);  // self-test
// ---- memory/upload_page_ahead.cpp (UploadPagePreGrow; S-083) ----
bool FindUploadPageAhead(const GameModule& game, uint32_t* callRva, uint32_t* requestRva, uint32_t* returnRva, uint32_t* csOff);
bool InstallUploadPageAhead(bool beforeGameCode, bool preGrow);  // start-up only: the probe; with preGrow the OPF-PoolAhead work too
// LoadStagingRam (loadpeak; S-106): memory/load_staging_ram.cpp (device hook) + the page probe in memory/upload_page_ahead.cpp
void LoadStagingRamTick(bool on);    // monitor thread: installs once the game renders, live on/off, one line per loading screen
bool LoadStagingRamActive();
void LoadStagingRamArm(bool arm);    // the probe (allocator lock held): this thread's next 4 MiB UPLOAD creation goes to system memory
bool LoadStagingRamTakeMoved();      // ... and did it? (disarms)
void LoadStagingRamSetPages(int n);  // our pages in the pool's list now
int LoadStagingRamPages();           // 0 while off
bool LoadStagingRamWants(bool armed, int heapType, int dimension, uint64_t width);  // self-test: the creation rule
struct RamSet;
int StagingFront(void** list, int len, const RamSet& set);  // self-test
int StagingBack(void** list, int len, const RamSet& set);  // self-test: LoadStagingRamGiveBack's partition (ours last)
bool StagingTestGiveBack(char* why, size_t whyLen);  // self-test: 22 staging pages on a simulated pool, tight / not, screen / play
void SetLoadStagingRamGiveBack(bool on, int tightFloor);  // monitor thread, live: LoadStagingRamGiveBack (tightFloor = UploadPagesToKeep)
bool UploadPageAheadInstalled();
bool UploadPagePreGrowReady();  // probe + OPF-PoolAhead work item installed
void SetUploadPagePreGrow(bool on, int target, int quietMs, bool stats, bool tight);  // monitor thread, live
int UploadPagePreGrowFloor(bool on, bool tight, int keepPages, int target);  // the page floor UploadMemoryKeep keeps
bool UploadPagePreGrowDecide(bool on, int keptPages, int minPages, int target, int poolNum, int loading, bool tight, uint64_t sinceCreateMs,
                             uint64_t sinceMadeMs, uint32_t quietMs, uint32_t* retryMs, int* why,
                             int replaceUpTo = 0);  // self-test; replaceUpTo: LoadStagingRamGiveBack's tight floor while our pages are in the list
uint64_t UploadPageLastCreateQpc();  // QPC of the last page the game made on demand (0 = none seen, or not installed)
void LogUploadPageStats();
extern "C" void* UploadPageRequestHook(void* pool);  // self-test: the probe
void LogLoadPeakDrainStats();
uint32_t UploadCleanupFrames();  // stream_churn.cpp: RHIEndFrame upload clean-ups so far (one a frame; 0 if UploadMemoryKeep is not installed)
// stream_churn.cpp (spareup, S-051): upload big-block clean-ups so far that ran with a lag other than UploadMemoryKeep's session keep
// (an empty kept pool may have been freed since); false = UploadMemoryKeep's clean-up is not hooked (the game's 20 frames: any may go)
bool UploadPoolFreeingCleanups(uint32_t* n);
bool UploadKeepIsSession();  // spareup2: UploadMemoryKeep keeps empty upload pools for the session in play now (stream_churn.cpp)
// ---- physics_push.cpp (PhysicsPushParallel, PhysicsPushParallel): batch creation and parallel shape set-up of new statics ----
bool FindPhysicsPush();                                                 // locate the sites (no patching)
bool InstallPhysicsPush(bool beforeGameCode, int threads, int minParallel);  // start-up only (five calls redirected)
void SetPhysicsPushParallel(int mode, int minParallel);                 // switchable live: 0 off, 1 batch + parallel, 2 batch
void LogPhysicsPushStats();

// ---- UE 5.3 / Altar engine fixes (Nanite RT, VT file cache, legacy FaceGen) ----
// render/nanite_rt_fixes.cpp: staging buffer hysteresis bug (shr->shl) + primitive-only dirty flag (ChangedOther->ChangedId)
bool InstallNaniteRtFixes(bool beforeGameCode);
// streaming/vt_file_cache.cpp: RAM-scaled Virtual Texture file cache (fc.NumBlocks 256 -> 512/1024/2048)
bool ApplyVtFileCacheSize(bool beforeGameCode);
void LogVtFileCacheSizeLive();
int VtFileCacheTargetBlocks(uint64_t totalRamMB);
// npcs/legacy_facegen_skip.cpp: disable unused 2006 Gamebryo CPU FaceGen head/texture builds while preserving Oblivion.ini
bool InstallLegacyFaceGenSkip(bool beforeGameCode);
bool LegacyFaceGenRestoreForWrite(uint64_t setting, uint64_t copyOut[2]);
void LogLegacyFaceGenSkipStats();

// ---- physics/physics_predrain.cpp (PhysicsPreSwapDrain) ----
// 3-way background pre-swap drain of Chaos AsyncAccelerationQueue (AsyncInternal, AsyncExternal, PendingCache)
// using value-copied POD snapshots while deferring only the spatial-tree swap via stock bAsyncTaskLocked.
bool InstallPhysicsPreDrain(bool beforeGameCode);
void SetPhysicsPreDrain(bool enabled);
bool PhysicsPreDrainStep(uint8_t* evolution, uint8_t block, void (*cisaOrig)(uint8_t*, uint8_t));
void LogPhysicsPreDrainStats();

// ---- streaming/vt_locked_io_priority.cpp (VtLockedIoPriority) ----
// Eliminates RenderThread locked-VT IoStore priority inversion & decompression starvation:
// r.VT.IOPriority_HighPagePri (2->5), RAM/CPU-scaled IoDispatcher buffer pool & decompression contexts,
// priority-aware CompletedCompressedBlocks queue, and HiPri ScatterBlock task dispatch.
bool InstallVtLockedIoPriority(bool beforeGameCode);
void LogVtLockedIoPriorityStats();
int IoDispatcherTargetBufferMB(uint64_t totalRamMB);
int IoDispatcherTargetDecompWorkers(unsigned logicalProcessors);

// ---- guards/flow_session_guard.cpp (FlowSessionGuard) ----
// Fixes FindSession (0x4593930) unlocked TMap read & unchecked null deref at 0x4593996,
// IsSessionOpen (vt+0x40) UAF race on [session+0x4E], CancelOneCommand (vt+0xC0) & DrainAndDestroy (vt+0x08)
// null derefs, and FlowManager::NameMap (+0x10) cross-thread std::map race with OblivionThread.
struct FlowSessionGuardInfo {
    uint8_t* findSession = nullptr;
    uint8_t* destroyAndRemove = nullptr;
    uint8_t* tmapRemove = nullptr;
    uint8_t* isOpen = nullptr;
    uint8_t* cancelCmd = nullptr;
    uint8_t* drain = nullptr;
    uint8_t* getOrAssign = nullptr;
    uint8_t* runSession = nullptr;
    uint8_t* stdMapFind = nullptr;
    uint8_t* stdMapEqRange = nullptr;
    uint8_t* stdMapEraseRange = nullptr;
    uint8_t* stdMapEraseIter = nullptr;
    void** isOpenSlot = nullptr;
    void** cancelSlot = nullptr;
    void** drainSlot = nullptr;
    void** getOrAssignSlot = nullptr;
    void** runSlot = nullptr;
};
bool FlowSessionGuardDiscover(const GameModule& game, FlowSessionGuardInfo* out, const char** missing = nullptr);
bool InstallFlowSessionGuard(bool beforeGameCode);
bool FlowSessionGuardInstalled();
uint8_t FlowSessionGuardRunPinned(void* manager, int32_t key, uint8_t (*runFn)(void*, int32_t));
void LogFlowSessionGuardStats();

// ---- npcs/preload_complete_fast.cpp (PreloadCompleteFast) ----
// Eliminates redundant by-value TSoftObjectPtr copy + 2x StaticFindObject in Loop 1, dead OwnerName FString +
// dead Loop 2 StaticFindObject re-scan, per-object heap FGCObject/GGCObjectReferencer lock churn in TSet probe,
// and triple TMap lookup in UVAltarPreloadSubsystem::OnPreloadComplete (exe+0x4960800).
struct PreloadCompleteFastInfo {
    uint8_t* loop1Patch = nullptr;
    uint8_t* afterLoop2 = nullptr;
    uint8_t* probeExistingPatch = nullptr;
    uint8_t* probeExistingResume = nullptr;
    uint8_t* mapPatchExisting = nullptr;
    uint8_t* mapJoinExisting = nullptr;
    uint8_t* newLoopPatch = nullptr;
    uint8_t* newLoopSkip = nullptr;
    uint8_t* mapPatchNew = nullptr;
    uint8_t* mapJoinNew = nullptr;
    uint8_t* fnSoftGet = nullptr;
    uint8_t* fnArrayAdd = nullptr;
    uint8_t* fnOpNew = nullptr;
};
bool PreloadCompleteFastDiscover(const GameModule& game, PreloadCompleteFastInfo* out, const char** missing = nullptr);
bool InstallPreloadCompleteFast(bool beforeGameCode);
void LogPreloadCompleteFastStats();

// ---- render/vt_gather_parallel.cpp (VtGatherParallel) ----
// Parallelizes Virtual Texture feedback analysis (r.VT.ParallelFeedbackTasks=1, r.VT.NumFeedbackTasks=N) and
// page-request gathering (r.VT.NumGatherTasks=N), fixes UE 5.3's GatherRequests WaitUntilTasksComplete named-thread
// bug (ActualRenderingThread -> AnyThread, exe+0x24A0F6D), and promotes feedback sub-tasks to 0x6FF.
bool InstallVtGatherParallel(bool beforeGameCode);
void LogVtGatherParallelStats();
int VtGatherTargetTasks(unsigned logicalProcessors);

// ---- streaming/nav_layers_fast.cpp (NavLayersFast) ----
bool InstallNavLayersFast(bool beforeGameCode);
void LogNavLayersFastStats();

// ---- npcs/pairing_sync_fast.cpp (PairingSyncFast) ----
bool InstallPairingSyncFast(bool beforeGameCode);
void LogPairingSyncFastStats();

// ---- physics/tick_prefetch.cpp (TickQueuePrefetch) ----
bool InstallTickQueuePrefetch(bool beforeGameCode);
void LogTickQueuePrefetchStats();

// ---- physics/chaos_push_keep.cpp (ChaosPushKeep) ----
struct ChaosPushKeepInfo {
    static constexpr size_t kSiteCount = 11;
    uint32_t siteRvas[kSiteCount] = {};
    uint32_t targetRvas[kSiteCount] = {};
    uint32_t pureShrinkRvas[10] = {};
    uint32_t dtorRva = 0;
};
bool ChaosPushKeepDiscover(const GameModule& game, ChaosPushKeepInfo* out, const char** why = nullptr);
bool InstallChaosPushKeep(bool beforeGameCode);
void SetChaosPushKeepRelief(bool relief);
void LogChaosPushKeepStats();

// ---- render/pso_first_bind_warm.cpp (PsoFirstBindWarm) ----
bool InstallPsoFirstBindWarm(bool beforeGameCode);
void SetPsoFirstBindWarmRelief(bool relief);
void LogPsoFirstBindWarmStats();
void ShutdownPsoFirstBindWarm(bool otherThreadsEnded);

// ---- memory/engine_thread_caches.cpp (EngineThreadCaches) ----
#ifndef OPF_ENGINE_THREAD_CACHES_TYPES
#define OPF_ENGINE_THREAD_CACHES_TYPES
struct EngineThreadCachesInfo {
    uint32_t fmemSetupRva = 0;
    uint32_t fmemClearRva = 0;
    uint32_t gMallocRva = 0;
    uint32_t binned2VtableRva = 0;
    uint32_t binned2SetupRva = 0;
    uint32_t binned2ClearRva = 0;
    uint32_t tlsSlotRva = 0;
    uint32_t oblivionVtableRva = 0;
    uint32_t oblivionRunSlotRva = 0;
    uint32_t oblivionRunRva = 0;
    uint32_t d3d12VtableRva = 0;
    uint32_t d3d12RunSlotRva = 0;
    uint32_t d3d12RunRva = 0;
    uint32_t rhiSubCbRva = 0;
    uint32_t rhiIntCbRva = 0;
    uint32_t reserveLeaRva = 0;
    uint32_t reserveThunkRva = 0;
    uint32_t reserveBodyRva = 0;
};

struct EngineThreadCachesStats {
    uint64_t oblivionInit = 0;
    uint64_t oblivionClean = 0;
    uint64_t reserveInit = 0;
    uint64_t reserveClean = 0;
    uint64_t rhiSubInit = 0;
    uint64_t rhiSubClean = 0;
    uint64_t rhiIntInit = 0;
    uint64_t rhiIntClean = 0;
    uint64_t alreadyHadCache = 0;
    uint64_t skippedUnavailable = 0;
    uint64_t skippedDetaching = 0;
    bool installed = false;
    bool enabled = false;
};
#endif
bool EngineThreadCachesDiscover(const GameModule& game, EngineThreadCachesInfo* out, const char** why = nullptr);
bool InstallEngineThreadCaches(bool beforeGameCode);
void SetEngineThreadCaches(bool enabled);
void LogEngineThreadCachesStats();
void ShutdownEngineThreadCaches(bool otherThreadsEnded);
bool EngineThreadCachesInstalled();
void EngineThreadCachesGetStats(EngineThreadCachesStats* out);

// ---- RT InstanceUploadBuffer stepped growth + Upload Pool Spare-Ahead ----
void GpuPoolSpareHintUpload(uint32_t bytes);
bool GpuPoolSpareUploadThrottled();
uint32_t RtSceneInstanceUploadStepSize(uint32_t need, uint32_t stride);

// ---- npcs/control_rig_init_fast.cpp (ControlRigInitFast) ----
bool InstallControlRigInitFast(bool beforeGameCode);
void SetControlRigInitFast(bool enabled);
void LogControlRigInitFastStats();

// ---- Parallel Anim-Eval Deferral + Deferred-Pass GC Drain + RigImportTemplate Pre-State ----
bool GcPassIsDeferredNow();
uint64_t GcPassDeferRemainingMs();

// ---- render/d3d_scache_fast.cpp (D3dShaderCacheFast) ----
bool InstallD3dShaderCacheFast(bool noCompress, bool asyncFlush);
void SetD3dShaderCacheFast(bool noCompress, bool asyncFlush);
void D3dShaderCacheFastTick();
void LogD3dShaderCacheFastStats();
void FlushD3dShaderCacheBeforeExit(uint32_t timeoutMs = 500);
void ShutdownD3dShaderCacheFast(bool otherThreadsEnded);

// ---- loading/pso_wait_fix.cpp (PsoWaitNoSpin) ----
bool InstallPsoWaitNoSpin(bool beforeGameCode, bool enabled);
void SetPsoWaitNoSpin(bool enabled);
void LogPsoWaitNoSpinStats();

// ---- menus/web_browser_idle_skip.cpp (WebBrowserIdleSkip) ----
bool InstallWebBrowserIdleSkip(bool beforeGameCode, bool enabled);
void SetWebBrowserIdleSkip(bool enabled);
void LogWebBrowserIdleSkipStats();

// ---- streaming/cell_lock_wait_fast.cpp (CellLockWaitFast) ----
bool InstallCellLockWaitFast(bool beforeGameCode, bool enabled);
void SetCellLockWaitFast(bool enabled);
void LogCellLockWaitFastStats();

// ---- framegen/frame_cap_present_pace.cpp (FrameCapPresentPace) ----
bool InstallFrameCapPresentPace(bool beforeGameCode, bool enabled);
void SetFrameCapPresentPace(bool enabled);
bool FrameCapPresentPaceOnRate(float rate, bool menuCut);
bool FrameCapPresentPaceActive();
bool FrameCapPresentPaceFgActive();
uint64_t FrameCapPresentPaceLastWaitUs();
void LogFrameCapPresentPaceStats();

// ---- streaming/hlod_gap_fill.cpp (HlodGapFill) ----
bool InstallHlodGapFill(bool beforeGameCode, bool enabled, const wchar_t* iniPath);
void SetHlodGapFill(bool enabled);
void HlodGapFillGameThreadTick();
void LogHlodGapFillStats();
void ShutdownHlodGapFill(bool otherThreadsEnded);
}  // namespace opf

#ifdef OPF_SELFTEST
#include "selftest_decls.h"
#endif
