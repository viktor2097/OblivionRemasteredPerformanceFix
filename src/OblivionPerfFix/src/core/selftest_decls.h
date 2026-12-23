// Self-test-only declarations split out of common.h (compiled only when OPF_SELFTEST is defined).
// Keeps shipping OblivionPerfFix.dll headers free of test seams, mock structs, and offline test hooks.
#pragma once

namespace opf {

// ---- streaming/nav_link_fast.cpp (NavLinkFast) ----
int NavLinkFastTestFind(int mode, void* nav, const double* va, const double* vb, void* fromTile, int fromPolyIdx, uint8_t* tile, int side,
                        void* cons);  // self-test only
int NavLinkFastTestOriginal(void* nav, const double* va, const double* vb, void* fromTile, int fromPolyIdx, uint8_t* tile, int side,
                            void* cons);  // self-test only
int NavLinkFastTestSkip(const uint8_t* tile, const uint8_t* target, int side);  // self-test only: 0 = the call is made
uint8_t* NavLinkFastTestSite(int which);   // self-test only: -1 the findConnectingPolys call, 0-3 addTile's connectExtLinks calls
bool NavLinkFastTestCoordsUnit();          // self-test
bool NavLinkFastTestUnconnectOffMeshUnit(); // self-test
// ---- streaming/io_cell_flush.cpp (IoCellFlush) ----
bool IoCellFlushTestUnit();
// ---- framegen/frame_cap_start.cpp (FrameRateLimitAtStart, game bug) ----
bool FrameCapStartTestPatched();                           // self-test: T's entry jump and trampoline
bool FrameCapStartTestRun(void* fakeOrig, void* fakeGetter, void* fakeHash, void* fakeFind, void* fakeSet, const void* name,
                          const uint8_t* state, int menu, int mode, bool on, bool reset, int caller, const uint8_t* reflex,
                          int32_t* const* valueSlot, const uint32_t* vendor);  // self-test: one hook call with fakes (caller 1 = FSR's sink)
// ---- render/water_info.cpp (WaterCaptureFsrSkip / NoRhiFlush / NoOcclusionWait / FastMeshScan) ----
bool TestVtPageLookup();
bool TestVtPrimitiveScan();
const char* WaterInfoTestScan();
bool WaterInfoTestOccTrampoline();
bool WaterInfoTestPatched();
const char* WaterInfoTestHooks();
bool WaterInfoTestTrampoline();
bool WaterInfoTestMismatch();
// ---- render/rt_build_batch.cpp (RayTracingBuildBatch) ----
struct RayTracingBuildBatchInfoOut {
    uint8_t* callSite = nullptr;   // CreateRayTracingGeometry's call, now to the gate
    uint8_t* region = nullptr;     // [0] jmp to the gate, [16] the request function's queue path
    void** slot = nullptr;         // Render's vtable slot, now the wrapper
    void* hook = nullptr;          // the wrapper
    uint8_t* request = nullptr;    // the game's RequestBuildAccelerationStructure
    void* render = nullptr;        // the game's Render
    void* immediate = nullptr;     // the immediate command list (the early batches')
};
bool RayTracingBuildBatchInfo(RayTracingBuildBatchInfoOut* out);   // self-test
bool RayTracingBuildBatchQueueForTest(const void* manager, int32_t* count, uint64_t* scratch);  // self-test: the queue reading
// ---- view_rename_guard.cpp (ViewRenameGuard: closes UE-217692, view creation vs pool defragmentation) ----
struct ViewRenameGuardInfoData {
    uint8_t* createView = nullptr;         // FD3D12View::CreateView
    uint8_t* onAllocationMoved = nullptr;  // FD3D12ResourceLocation::OnAllocationMoved
    uint64_t stale = 0, recentOnly = 0, repairs = 0, guarded = 0, moves = 0;
    uint8_t* uavUpdateDescriptor = nullptr;  // FD3D12UnorderedAccessView::UpdateDescriptor (identifies UAVs, slot 2)
    uint64_t counterLeft = 0;                // counter UAVs not repaired in mode 1
};
bool ViewRenameGuardInfo(ViewRenameGuardInfoData* out);
void ViewRenameGuardTestSetOriginals(void* createView, void* onAllocationMoved);  // self-test: fakes instead of the game
// ---- mem.cpp: other mods' hooks (obseparity, 2026-11-21) ----
bool OsPageCacheTestPatchThunk(uint8_t* thunk, const uint8_t* stub);  // memory/os_page_cache.cpp, self-test  // self-test: refusal checks at a site it has written before
// ---- fixes ----
bool AtmosphereLightFastPathInfo(uint8_t** ucab, int32_t* mobility, std::vector<uint32_t>* fields, size_t* thunks);
struct AtmosphereCloudPathInfoOut {
    uint8_t* setter = nullptr;  // FDirectionalLightSceneProxy::SetAtmosphereRelatedProperties
    void** vtable = nullptr;    // the proxy's vtable (the first of numVtables)
    int numVtables = 0, slot = -1;
    bool hooked = false;
    uint32_t compSurface = 0, compScale = 0, proxySurface = 0, proxyScale = 0;
    int32_t sceneProxy = -1;  // ULightComponent::SceneProxy, once found
    uint64_t posted = 0, applied = 0, late = 0;
    uint64_t inStep = 0, outOfStep = 0;  // before a change: the proxy held the light's previous values / other values
    uint64_t duringRebuild = 0, rebuilt = 0;  // checks skipped while a rebuild replaces the proxy; such rebuilds
    int pending = 0;
    struct Field { const char* name; uint32_t comp, size, dst; bool inLightInfo; };
    std::vector<Field> fields;  // what the path writes: component offset -> proxy (or its FLightSceneInfo) offset
    uint32_t lightInfo = 0;     // FLightSceneProxy::LightSceneInfo
    uint32_t component = 0;     // FLightSceneProxy::LightComponent (the sky-light check; 0: sky-only fields only)
    uint64_t notSky = 0;        // changes on directional lights the renderer did not draw as sky lights (rebuilt)
};
bool AtmosphereCloudPathInfo(AtmosphereCloudPathInfoOut* out);
// self-test: the game thread's part for a component (before = its bytes before the Set), without the class checks
bool AtmosphereCloudTestPost(const uint8_t* before, const uint8_t* component, int32_t size);
void AtmosphereCloudTestForget(const uint8_t* component, int32_t size);
bool AtmosphereSkyChoiceTest(const uint8_t* component, int32_t size);  // self-test: the sky light choice check
int32_t AtmosphereSunIndexOffset();
void AtmosphereCloudTestAge(uint64_t us);
// AtmosphereDirtyFilter's comparison with the last rebuild (S-118): self-test seams (fake objects).
struct AtmosphereSentInfoOut {
    uint64_t outside = 0, noCopy = 0, otherThread = 0;
    int classes = 0;
    bool reflected = false;  // the last class made: its property list was usable
    int properties = 0;
    uint64_t reused = 0, oldTest = 0, noClass = 0;  // class entries reused; Sets compared as in 2.0.0; Sets without a class entry
    uint64_t setChanged = 0;  // PostSets forwarded because their Set changed the object back to the copy's values
    bool layoutVerified = false;
    std::vector<uint32_t> tables[3];  // RelativeLocation / Rotation / Scale3D offsets from the property tables
};
bool AtmosphereSentTestSet(void* object, const uint8_t* pre);  // after a (fake) Set: true = PostSet skipped
void AtmosphereSentTestPostSet(void* object, void (*postSet)(void* object));  // a forwarded PostSet
void AtmosphereSentTestAge(uint64_t us);
void AtmosphereSentTestInfo(AtmosphereSentInfoOut* out);
void AtmosphereSentTestSetThread(DWORD tid);
void AtmosphereSentTestRelative(const uint64_t* names);  // the relative transform properties' FNames (fake)
void AtmosphereSentTestLayout(bool verified);           // the property layout verified (as by a light class)
void AtmosphereSentTestRelativeOffsets(const uint32_t* offs);  // the property tables' relative transform offsets (fake)
uint8_t* RdgParallelTranslateSite();
void PoolDefragTestAddresses(uint8_t** defrag, uint8_t** maxCopy);
bool DescriptorHeapGuardInfo(void*** vtable, size_t* blockOffset, void** hook);
// submit_batch.cpp
struct RdgSubmitInfo {
    uint8_t* submitLists;
    uint8_t* submitCommands;
    uint8_t* submitPayloads;
    void** vtableSlot;
    void** rhiVtable;
    void** gDynamicRhi;
    uint32_t queueOffset;
    int numChecks;
    uint32_t checkOffset[16];
    uint8_t checkWidth[16];
    bool checkOnQueue[16];
};
bool RdgSubmitBatchingInfo(RdgSubmitInfo* out);
void RdgSubmitBatchingTestHooks(void* fakeSubmitLists, void* fakeSubmitPayloads, void** hookLists, void** hookPayloads);
// cloth_config.cpp
struct ClothConfigInfo {
    uint8_t* callSite;    // the call in FClothSimulationProxy::InitializeConfigs' loop
    uint8_t* initialize;  // FClothingSimulationConfig::Initialize (the original target)
    uint8_t* stub;        // jmp to the hook, within rel32 reach of the call
    void* hook;
    uint32_t inputOffset, facadesOffset;           // UChaosClothComponent: PropertyCollections, CollectionPropertyFacades
    uint32_t configCollections, configProperties;  // FClothingSimulationConfig: PropertyCollections, Properties
};
struct ClothConfigStats {
    uint64_t calls, skipped, flags, values, shape, unverified, disabled, faults;
    uint64_t checked, checkFailed;  // copies re-compared afterwards: equal / not equal (the fix then switches off)
    uint64_t warmFaults;            // faults in the comparison's warm-up (ignored; the comparison then decides as before)
    uint64_t verified, verifyDiffs; // lab ClothConfigWarm=2: decisions compared without and with the warm-up, disagreements
};
bool ClothConfigFixInfo(ClothConfigInfo* out);
ClothConfigStats GetClothConfigStats();
void ClothConfigTestOriginal(void* fakeInitialize);  // self-test only: replaces the original Initialize
// The comparison's warm-up (prefetch pass): 1 = on (shipped); lab ClothConfigWarm: 0 = off, 2 = verify. Live.
void SetClothConfigWarm(int mode);
int ClothConfigTestDecide(void* config, const void* propertyCollections, int warm);  // self-test only: 0 = would skip
void* FrozenClothTestCallSite();                         // self-test only
void FrozenClothTestOriginal(void* fn);                  // self-test only
void FrozenClothTestCall(uint8_t* solver, float dt, uint8_t* proxy);  // self-test only
// npc_fade_in.cpp (NpcFadeInNoRebuild): Altar's per-primitive dither value (characters fading in) updates the GPU scene
// instead of recreating the render state
struct NpcFadeInInfoOut {
    uint8_t *setter, *markDirty, *getWorld;
    uint32_t floatOff, boolOff, sceneOff, updateSlot, proxyBoolOff, proxyFloatOff;
};
bool NpcFadeInInfo(NpcFadeInInfoOut* out);
void NpcFadeInTestSetup(void* fakeMarkDirty, void* fakeGetWorld, int32_t proxyOff);  // self-test only
void NpcFadeInTestCall(uint8_t* comp, float value);                                   // self-test only
void FadeHookTestFunctions(void* fakeExec, void* fakeExecIfSafe, void* fakeGetFreeze);  // self-test only
bool CapSleepSkipTestSite(const GameModule& game);                             // self-test: the engine's GetMaxTickRate call it patches
int CapSleepSkipTest(int which);                         // self-test: rate hook and decision on fakes (1 = as expected)
int MenuCloseCapSkipTest(int which);                     // self-test: the rules and the engine's clock on fakes (1 = as expected)
// collision_prepare.cpp (PrepareCollisionBehindLoadingScreen; called from the fade-to-game hook in fade_hook.cpp)
struct CollisionPrepareFixInfo {
    uint8_t *dispatch, *copy, *recycle, *startFrame, *endFrame, *doWork, *cisa, *setupPhysics, *freezeApply;
    void* simEnable;
    const int32_t* forceDisableAsync;
    uint32_t sceneSolver, asyncDt, rewindCallback, rewindData, shuttingDown, evolution;
    uint32_t worldPhysicsByte, worldScene, refCount;
    uint8_t worldPhysicsBit, completeShift;
};
bool CollisionPrepareInfo(CollisionPrepareFixInfo* out);
void CollisionPrepareTestFunctions(void* fakeDispatch, void* fakeCopy, void* fakeRecycle, const int32_t* fakeSimEnable,
                                   const int32_t* fakeForceDisableAsync);  // self-test only
// name_lookup_guard.cpp (NameLookupCrashGuard: crash guard for the old engine's name table)
struct EditorIdGuardInfo {
    uint8_t* map;                 // the NiTStringMap (name -> form)
    void** vtableSlot;            // its key-compare slot (now the guard)
    uint8_t* original;            // the game's compare: return _stricmp(a, b) == 0
    void* const* stricmpImport;   // the game's _stricmp import slot, called by the guard
    void* hook;
    uint64_t faults;              // compares that faulted on a freed key and were treated as "no match"
};
bool EditorIdLookupGuardInfo(EditorIdGuardInfo* out);
void EditorIdLookupGuardTestImport(void* const* fakeImport);  // self-test only: the import slot to call
// object_replace_guard.cpp (ObjectReplaceCrashGuard: StaticAllocateObject's replace-in-place destroy that keeps the slot)
struct ObjectReplaceGuardInfoOut {
    uint8_t* site;                  // the matched destroy sequence (lea rcx,[cs]; EnterCriticalSection; ...)
    uint8_t* call;                  // the patched 8 bytes (call stub; nop dword)
    uint8_t* stub;
    uint8_t* objectArray;           // GUObjectArray
    int32_t oldIndexOffset;         // OldIndex's place in StaticAllocateObject's frame ([rsp+off])
    const uint8_t* baseVtable;      // UObjectBase's vtable (written by ~UObjectBase)
    const uint8_t* objInitialized;  // GObjInitialized
    const uint8_t* criticalError;   // GIsCriticalError
    uint64_t replaced, kept, released;
};
bool ObjectReplaceGuardInfo(ObjectReplaceGuardInfoOut* out);
bool ObjectReplaceGuardTestPatched();                  // self-test only
void ObjectReplaceGuardTestArray(uint8_t* fakeArray);  // self-test only: a fake GUObjectArray
void PsoCompileThreadPoolTestReset();      // self-test only
bool PsoCompileThreadPoolInfo(int32_t** size, int32_t** percent, int32_t** priority = nullptr);
bool IndirectArgBufferPoolApplied();
int32_t* IndirectArgBufferPoolVar();       // the variable's int (nullptr if not found)
uint64_t* IndirectArgBufferPoolVtableSlot();  // its auto-object's vtable pointer (0 until registered; nullptr if not found)
void IndirectArgBufferPoolTestReset();     // self-test only
bool ParallelFileReadsTestStart(void* impl, void* queue, int reads, void* pop, void* original);  // self-test only
void ParallelFileReadsTestNotify();        // self-test only: our wake event set (what a ServiceNotify does)
bool ParallelFileReadsTestNotifyHook(void* impl, void* original);  // self-test only: the wrapped ServiceNotify itself
void ParallelFileReadsTestHooks(int failCompletions, int seekPenalty, bool anyFile);  // self-test only (-2 = ask Windows)
int ParallelFileReadsTestBusy();           // self-test only: reads in flight
int ParallelFileReadsTestSeekPenalty(void* file);  // self-test only: the real question to Windows (1 hard disk, 0 not, -1 unknown)
void ParallelFileReadsTestReset();         // self-test only
void ParallelFileReadsTestCounts(uint64_t* reads, uint64_t* inFlightMost, uint64_t* retried, uint64_t* failed, uint64_t* engineReads, int* state,
                                 uint64_t* seekQueries = nullptr);
// task_wait_guard.cpp (TaskWaitDeadlockGuard: the task graph's worker wait, woken by its reserve worker too)
struct TaskWaitGuardInfoOut {
    uint8_t* wait;                  // FTaskGraphCompatibilityImplementation::WaitUntilTasksComplete
    void** slot;                    // its vtable slot
    uint8_t* doReserve;             // FReserveScheduler::DoReserveWorkUntil
    uint8_t* trigger;               // TriggerEventWhenTasksComplete
    uint8_t* reserveScheduler;      // FReserveScheduler singleton
    uint8_t* scheduler;             // LowLevelTasks::FScheduler singleton
    const uint32_t* tlsIndex;       // the exe's TLS index (FSchedulerTls)
    uint32_t flagOffset;            // bReserveWorkersEnabled in the task graph object
    uint32_t triggerThread;         // the trigger task's thread (ENamedThreads value the game passes)
};
struct TaskWaitGuardCounters {
    uint64_t rescues = 0, lateTriggers = 0;
    int64_t orphans = 0;
};
bool TaskWaitGuardInfo(TaskWaitGuardInfoOut* out);
void TaskWaitGuardTestSet(void* doReserve, void* trigger, uint8_t* reserveScheduler, uint32_t triggerThread);  // self-test only
bool TaskWaitGuardTestWait(void* self, const void* tasks, int mode);  // self-test only: the worker branch with the fakes
TaskWaitGuardCounters TaskWaitGuardTestCounters();                    // self-test only (resets the counters it returns)
bool TaskWaitGuardTestConditionCheck(uint8_t** call);                  // self-test only: the stock-condition layout check again (call: the stock Call)
int64_t TaskWaitGuardTestLiveWaits();                                 // self-test only: wait objects alive (0 when every wait is over)
void TaskWaitGuardTestSetForceWorker(bool force);                     // self-test only
// trap_guard.cpp (TrapCrashGuard: crash guard for the old engine's trap listener, a destroyed actor still in a trap's list)
struct TrapGuardInfo {
    uint8_t* update;            // TESTrapListener's update (the original)
    uint8_t* remove;            // the game's removal of one actor from a trap node
    void** slot;                // the listener vtable's update slot (now the guard)
    void* hook;
    const uint8_t* actorType;   // RTTI type descriptor of Actor
    uint32_t nodes, actors, target, next, nodeNext, hitSlot;
    uint64_t checked, removed;
};
// havok_pick_warning.cpp (HavokPickWarningGuard: the old engine's "Havok picks" warning box, a modal MessageBoxA on the OblivionThread
// that stops the game, is held back; the pick cap iMaxPicks stays)
struct HavokPickGuardInfo {
    void** slot;                // the warning handler pointer in .data (now the guard)
    void* original;             // the game's handler (MessageBoxA)
    void* hook;
    const uint8_t* callReturn;  // the pick warning's return address: the one caller held back
    const uint32_t* picks;      // the per-frame pick counter
    const uint32_t* max;        // iMaxPicks
    uint64_t heldBack, forwarded;
};
bool HavokPickWarningGuardInfo(HavokPickGuardInfo* out);
void HavokPickWarningGuardTestFunctions(void* fakeHandler, const void* returnAddress);  // self-test only
bool TrapTargetGuardInfo(TrapGuardInfo* out);
void TrapTargetGuardTestFunctions(void* fakeUpdate, void* fakeRemove);  // self-test only
bool TrapTargetGuardTestIsActor(const void* object);                   // self-test only: the guard's liveness check
bool HorseFadeGuardDiscover(const GameModule& game, HorseFadeGuardInfo* out);  // patterns and checks only, nothing written
bool HorseFadeGuardState(HorseFadeGuardInfo* out, uint64_t* cleared, uint64_t* offOt = nullptr);  // offOt: clears off the OblivionThread
void HorseFadeGuardTestRedirect(void** faded, void* fakeDtor);  // self-test only: a test pointer and a fake destructor
void HorseFadeGuardTestOnOt(int onOt);  // self-test only: the calling thread counts as the OblivionThread (1), not (0), as is (-1)
struct StarlightFixCounters {
    uint64_t arrivals, withLight, resent, unpaired, offOt, repeats;  // repeats: player arrivals within 2 s of a send (not sent)
    uint64_t pairs, pairsLit, pairOffOt;              // other characters' new pawns (with a lit Light effect; off the OT)
    uint64_t handedNow, held, createHeld, createPaired;  // starts handed over at once / held (of them from the creator) / creator sent itself
    uint64_t heldHanded, heldStale, heldExpired, heldDropped;  // held starts: handed over when loaded / light made again / 60 s / other
    uint64_t guardRan, guardSkipped;                  // game thread: starts handed to the game's handler / dropped (no pawn it accepts)
    uint64_t npcArrivals;                             // carried non-player pawns with a Light effect (logged only)
};
// patterns and checks only, nothing written; the other characters' part is optional (out->pair null, *othersWhy says why)
bool StarlightFixDiscover(const GameModule& game, StarlightFixInfo* out, const char** othersWhy = nullptr);
bool StarlightWorldChangeFixState(StarlightFixInfo* out, StarlightFixCounters* counters);
// self-test only: a fake game handler, fake senders and a test player pointer (null = keep)
void StarlightFixTestRedirect(void* fakeTramp, void* fakeStart, void* fakeStop, void* const* fakePlayer);
void StarlightFixTestOnOt(int onOt);  // self-test only: the calling thread counts as the OblivionThread (1), not (0), as is (-1)
void StarlightFixTestForgetLastSend();  // self-test only: as if the last send was long ago
// self-test only: a fake pawn-creation trampoline, a fake start handler behind the guard and a fake pawn class (null = keep)
void StarlightFixTestRedirectOthers(void* fakePairTramp, void* fakeStartHandler, void* fakePawnClass, void* fakeCreatorTramp = nullptr,
                                    void* fakeUpdateOrig = nullptr);
void StarlightFixTestOthersClock(uint64_t addMs);  // self-test only: added to the other-characters part's clock
void StarlightFixTestClearHeld();                  // self-test only: forget every held start
struct StarlightLoadFixCounters {
    uint64_t starts, adds, shaderAdds, queued, dropped, kept;  // adds: after counted starts; shaderAdds: hit-shader visuals (type -1,
                                                                // they release a trigger of their form); queued: stops that queued a
                                                                // record; dropped: taken off again; kept: a start was on its way
    uint64_t shaderTriggers, shaderQueued, shaderDropped, shaderKept;  // the same for magic hit shaders (by form id)
};
bool StarlightLoadFixDiscover(const GameModule& game, StarlightLoadFixInfo* out, const char** why = nullptr);  // patterns and checks only
bool StarlightLoadFixState(StarlightLoadFixInfo* out, StarlightLoadFixCounters* counters);
void StarlightLoadFixTestRedirect(void* fakeStart, void* fakeAdd, void* fakeStop, void* fakeShaderTrigger = nullptr);  // self-test only: fake game functions (null = keep)
void StarlightLoadFixTestNow(uint64_t ms);  // self-test only: the clock (0 = GetTickCount64)
void StarlightLoadFixTestResetKinds();      // self-test only: forget the visual kinds seen per old-engine type
void SubtitleOptionTestSetup(const uint8_t* fakeSlot);  // self-test only: a fake value slot; null = the real one back
bool PersuasionSubtitleFixState(PersuasionSubtitleInfo* out, uint64_t* hudHidden);
// self-test only: fake menu look-up, FName constructor, GUObjectArray and the range ProcessInternal must be in;
// all null = the real ones back (both reset the widget state)
void PersuasionSubtitleTestSetup(void* fakeMenuTile, void* fakeFName, uint8_t* fakeArray, const void* textBegin,
                                 const void* textEnd);
void PersuasionSubtitleTestSlice(int32_t items, bool widgetPart);  // self-test only: items per walk slice (0 = default)
bool PersuasionSubtitleWalkState(uint32_t* walks, uint32_t* frames, bool* walking);  // self-test: walks so far; true = set
bool PairedRefState(int which, PairedRefInfo* out, uint64_t* skips);  // installed state, skipped replies
size_t PairedRefTestBuildStub(uint8_t* out, volatile uint64_t* counter, uint8_t* scratch);  // self-test: the getter stub's bytes
size_t PairedRefTestBuildDoorStub(uint8_t* out, volatile uint64_t* counter, const uint8_t* back, const uint8_t* exit);  // self-test
uint8_t* PairedRefScratch();  // self-test: the scratch block the loaded site's stub returns
uint8_t* PairedRefStandIn();  // self-test: the zeroed block the other getter stubs return
size_t PairedRefStandInSize();
const char* PairedRefSiteName(int which);
bool PairedRefSiteIsDetour(int which);
size_t PairedRefTestUnwind(const uint8_t* base, const uint8_t* fnAt, uint8_t* out, size_t cap);  // self-test: a detour's unwind info
bool GoneCmdState(int which, GoneCmdInfo* out, uint64_t* skips);  // installed state, skipped calls
// self-test: a detour site's stub bytes at `out` (tests, `moved`, mov r11,resume; jmp r11, the count, `epi`)
// (origin: where `moved` sits in the game, for a re-aimed rel32 / widened jcc; nullptr = moved itself)
size_t GoneCmdTestBuildDetourStub(uint8_t* out, int which, const uint8_t* moved, const uint8_t* resume, volatile uint64_t* counter,
                                  const uint8_t* epi, size_t epiLen, const uint8_t* origin = nullptr);
const char* GoneCmdSiteName(int which);
bool TaskMapGuardState(TaskMapGuardInfo* out, int64_t* skips);             // installed state, skipped reads / writes
int64_t TaskMapGuardReplaceCalls();                                        // Insert-with-replace calls seen
void TaskMapGuardTestSetAssign(void* assign);  // self-test: the assignment the guard calls (before an install)
bool PadBluetoothState(PadBtSites* out);
struct PadBtTestReal {  // fakes for the real functions (self-test)
    void *getAttributes, *getPreparsed, *freePreparsed, *getCaps, *getValueCaps, *getFeature, *setFeature, *getSerial,
        *readWrapper, *writeFile;
    bool (*handleValid)(HANDLE);  // null = the real check (GetHandleInformation)
};
struct PadBtTestHooks {
    void *getAttributes, *getPreparsed, *freePreparsed, *getCaps, *getValueCaps, *getFeature, *setFeature, *read, *write;
};
void PadBtTestSetReal(const PadBtTestReal& r);
PadBtTestHooks PadBtTestGetHooks();
void PadBtTestReset();
int PadBtTestSlotOf(HANDLE h);  // self-test: the pad table slot of a handle (-1 = not tracked)
struct RiddenHorseStats {
    uint64_t calls, player, requested, swapped, kept, travelChecks, travelRequests, worldless, avSkipped;
};
struct RiddenHorseTestFakes {  // self-test: fakes instead of the game's functions
    void *destroy, *request, *weakGet, *dockClass, *horseClass, *fname, *routeEndPlay;
    uint32_t ctrlOff, compOff, weakOff, stateOff;
    bool on;
};
bool RiddenHorseRemovalState(RiddenHorseInfo* out, RiddenHorseStats* stats);
void RiddenHorseTestTravel(void* actor, uint32_t reason);                       // self-test: the travel site's hook
void RiddenHorseTestFailInstall(bool travelWrite, bool restore);                // self-test: force the install's failure paths
bool EffectShaderAfterLoadState(EffectShaderAfterLoadInfo* out, uint64_t* kept, uint64_t* started);
void EffectShaderAfterLoadTestSetup(void* fakeTrigger);  // self-test: a fake Trigger (nullptr restores), counts reset
void EffectShaderAfterLoadTestCall(uint8_t* effect);     // self-test: the hook
void* RiddenHorseTestCombatWorld(void* actor, bool add);                        // self-test: the combat-set handler's world hook
size_t RiddenHorseTestBuildCombatStub(uint8_t* out, const void* target);        // self-test: its stub's bytes (17)
void RiddenHorseTestWorldFakes(void* getWorld, void* playWorld, void** engine); // self-test: fakes for that hook
void RiddenHorseTestUninstall();                                                // self-test: both calls back, not installed
const void* RiddenHorseTestTravelAddress();                                     // self-test: where the travel stub jumps
uint8_t RiddenHorseTestAvSet(void* comp, uint32_t av, const float* values);     // self-test: the actor-value calls' hook
void RiddenHorseTestAvFake(void* avSet);                                        // self-test: a fake value set (or the found one)
const void* RiddenHorseTestAvSetAddress();                                      // self-test: where the actor-value jump goes
void RiddenHorseTestAvChanged(void* comp);                                      // self-test: the post-loop call's hook
uint8_t RiddenHorseTestAvEnc(void* comp, float value);                          // self-test: the encumbrance jump's hook
void RiddenHorseTestAvFakes2(void* avChanged, void* avEnc);                     // self-test: fakes for those two (or the found ones)
const void* RiddenHorseTestAvChangedAddress();                                  // self-test: where the post-loop jump goes
const void* RiddenHorseTestAvEncAddress();                                      // self-test: where the encumbrance jump goes
void RiddenHorseTestSetup(const RiddenHorseTestFakes* f);                       // self-test only
bool RiddenHorseTestWrap(void* ctrl, void* pawn);                               // self-test: the stub's target
size_t RiddenHorseTestBuildStub(uint8_t* out, const void* target);              // self-test: the stub's bytes (17)
const void* RiddenHorseTestWrapAddress();                                       // self-test: where the stub jumps
// bow_sneak.cpp (BowSneakAttackFix: a player's arrow hits the old engine's hit function once, the old engine's own
// impact with the Unreal side's sneak multiplier instead of a fixed 1.0)
struct BowSneakInfo {
    uint8_t* queueCall;   // the Arrow_hit_Reverse_Pairing handler's call (now to the stub)
    uint8_t* impactCall;  // the old engine's projectile impact's call [r10+868h] (now call stub; nop)
    uint8_t* stub;
    void* thunk;          // the hit thunk the handler calls
    void* const* player;  // the old engine's player pointer
    void* queueHook;
    void* impactHook;
    uint64_t skipped, corrected, oneOnly;
};
bool BowSneakAttackFixInfo(BowSneakInfo* out);
void BowSneakAttackFixTestSetup(void* fakeThunk, void* const* fakePlayer, uint64_t (*clock)());  // self-test only
// ---- menus/map_open_page.cpp (MapOpenPageFirst) ----
struct MapOpenPageInfo {
    uint8_t* mem;
    MapOpenPageSites s;
    uint64_t posts, early, right, unread, dropped;
    uint64_t notMap;  // the map asked for, but the open block would not go on to Set_Map_Page: left to the game
    uint64_t waited;  // map position requests made to wait behind an earlier one (the page set early)
    uint64_t lost;    // Set_Map_Page did not follow an early set
};
bool MapOpenPageFirstInfo(MapOpenPageInfo* out);
void* MapOpenPageTestSwapRequest(void* fn);         // self-test: the position request hook's onward call (returns the one before)
// ---- guards/map_title.cpp (MapTitleFix) ----
struct MapTitleInfo {
    uint8_t* fn;
    uint8_t* mem;
    void* hook;
    uint64_t changes, sent, unread, inMenu;
};
void MapTitleTestCallers(const uint8_t** inOut);  // self-test: swaps the two return addresses
bool MapTitleFixInfo(MapTitleInfo* out);
struct PersuasionWheelResetInfo {
    uint8_t* call;   // Send_Wheel_Initialize_Data_Handler's call (now to the stub)
    uint8_t* stub;
    void* setter;    // VPersuasionMenuViewModel::SetWheelInitializingData
    void* hook;
    float tolerance; // the setter's MaxAward tolerance
    uint64_t sends, resent, unread;
};
bool PersuasionWheelResetFixInfo(PersuasionWheelResetInfo* out);
void PersuasionWheelResetTestSetup(void* fakeSetter);  // self-test only (nullptr = the real setter back)
bool GateParentStateState(GateParentStateInfo* out, uint64_t* corrected, uint64_t* heldBack);
uint64_t GateParentStateGivenUp();  // references left to the game after repeated re-enabling (S2-1 budget)
void GateParentStateTestSetup(void* getExtra, void* disable, void* hudOriginal, uint64_t (*clock)(), int onOt);  // self-test
void GateParentStateTestSetDisabled(void* ref, uint8_t disabled);  // self-test: the SetDisabled hook
bool GateParentStateTestMarker(void* ref, const void* data);       // self-test: the loop test
void GateParentStateTestHud(void* hud);                            // self-test: the HUD wrapper
size_t GateParentStateTestLoopStub(uint8_t* out, const void* hook);  // self-test: the loop stub's bytes
int StuckEffectLookTestLogic();                      // self-test: the record / sweep rules on fake objects (0 = pass, else the failed check)
uint64_t SwitchLookRestorePreGcCalls();                  // self-test: how often the pre-collection sweep was entered
                                                         // world-restart trigger, S-124; not called yet); returns the writes
int SwitchLookRestoreTestLogic();                       // self-test: the rules on fake objects through the hook (0 = pass, else the failed check)
int WeaponCameraStateTestLogic();                    // self-test: discovery by name and the decision on fake objects (0 = pass)
struct InventoryScriptWalkInfoOut {
    uint8_t* site;
    uint8_t* stub;
    void* scriptRun;
    void* hook;
    uint64_t runs, restarts;
};
bool InventoryScriptWalkInfo(InventoryScriptWalkInfoOut* out);
void InventoryScriptWalkTestSetup(void* fakeScriptRun);  // self-test: a fake item-script run
using LoadFn_t = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
void WorldSoundPositionTestCall(int which, void* data, uint32_t size, LoadFn_t fake, bool worldOn = true);  // self-test: one hook, fake original
// guards/arrow_hit_sound.cpp (ArrowHitSoundFix, GitHub #52, a game bug fix; default off until tested in play): an NPC's
// arrow hit posts its impact sound on the shooter's weapon (once per engine that registers the hit) besides the arrow's own
// post at the hit; with the fix each NPC arrow hit's thud is posted once, on the arrow. Player shots unchanged.
struct ArrowHitSoundInfo {
    uint8_t* bowCall;    // the hit handler's weapon post (now to the stub)
    uint8_t* arrowCall;  // the arrow's own impact post (now to the stub + 32)
    uint8_t* stub;
    void* post;          // the post helper both calls reach
    void* setSwitches;   // the impact type / material switch setter both reach
    void* constant;      // their r9 argument
    void* weakGet;       // FWeakObjectPtr::Get
    void* arrowClass;    // the arrow's StaticClass
    uint32_t playerFlag; // the pawn's "is the player" byte (the Player sound switch)
    uint32_t compOffset; // the pawn's hit component (impact type and material)
    uint32_t ownerOffset; // a component's owner (as the switch setter reads it)
    void* bowHook;
    void* arrowHook;
    uint64_t skipped, moved, kept, player, arrowSkipped;
};
bool ArrowHitSoundFixInfo(ArrowHitSoundInfo* out);
void ArrowHitSoundFixTestSetup(void* fakePost, void* fakeSwitches, void* fakeWeakGet, void* fakeClass, uint64_t (*clock)());  // self-test only
// autosave_menu.cpp (AutosaveFollowsMenu: the level-up's and the scripts' autosaves are not made while all four of the
// menu's autosave options are off)
struct AutosaveMenuInfo {
    uint8_t* levelUpCall;          // the level-up's call of the autosave (now to the stub)
    uint8_t* scriptedCall;         // the scripts' Autosave command's call (now to the stub + 16)
    uint8_t* stub;
    void* autosave;                // the old engine's autosave function
    const uint8_t* switches[4];    // bSaveOnInteriorExteriorSwitch, bSaveOnTravel, bSaveOnRest, bSaveOnWait
    void* levelUpHook;
    void* scriptedHook;
    uint64_t skippedLevelUp, skippedScripted, made;
};
// guards/water_volume_dry_ground.cpp (WaterVolumeDryGroundFix, S-122, GitHub #64, PR #75 by luisAzcuaga; a game bug fix): no
// swimming / splash on dry ground inside a water volume: the physics volumes' inside test answers "no" for a component of an
// inland Tamriel water volume that overlaps the volume but no water body
struct WaterVolumeDryGroundInfo {
    uint8_t* fn;       // APhysicsVolume::IsOverlapInVolume (pattern start)
    uint8_t* loop;     // GetOverlappingComponents' loop (pins the overlap list's layout)
    uint8_t* weakGet;  // FWeakObjectPtr::Get (the loop's call)
    uint8_t* bounds;   // USceneComponent::UpdateBounds' store (pins Bounds at +0x108)
    void* gravity;     // the GetGravityZ every hooked vtable holds 0x18 bytes before the slot (structure check)
    int numSlots;      // .rdata slots that hold fn (or the hook, once installed)
    void** firstSlot;
    void* hook;
    uint8_t* walkable = nullptr;   // CurrentFloor.IsWalkableFloor() in the movement code (pins +0x428 and its bits)
    // footsteps part (s122step): the movement component's +0xC80 / +0xC70, the surface picker's return address, the slots
    uint8_t* nearFn = nullptr;
    uint8_t* deepFn = nullptr;
    uint8_t* surfaceRet = nullptr;
    int numFootSlots = 0;
    void** firstFootSlot = nullptr;
    void* footHook = nullptr;
    uint64_t dryFoot = 0;          // footstep answers changed (State only)
};
bool WaterVolumeDryGroundDiscover(const GameModule& game, WaterVolumeDryGroundInfo* out);  // self-test (no writes, no log)
bool WaterVolumeDryGroundState(WaterVolumeDryGroundInfo* out, uint64_t* dry, uint64_t* dryLow = nullptr);
bool WaterVolumeDryGroundTestCall(void* fakeOrig, void* fakeWeakGet, const uint8_t* fakePool, const void* volume,
                                  const void* component);  // self-test only
bool WaterVolumeDryGroundFootTestCall(const void* mover, bool in, const void* ret);  // self-test: the footsteps rule (ret nullptr = the picker)
bool WaterVolumeDryGroundFootHookCall(void* fakeOrig, const void* mover);           // self-test: the hook, called from elsewhere
void SaveThumbLeftoverTestSetup(void* addRaw, void* remove, const uint8_t* rawExec, bool on);  // self-test only (fakes)
uint64_t* SaveThumbLeftoverTestAddRaw(void* delegate, uint64_t* out, void* object, void* fn);  // self-test: the AddRaw hook
bool SaveThumbLeftoverTestRemove(void* delegate, uint64_t handle);                            // self-test: the Remove hook
uint64_t SaveThumbLeftoverTestNoted();                                                       // self-test: the noted handle
void MenuShotRebindTestSetup(void* add, void* remove, void* engineDelegate, bool on);  // self-test only (fakes)
void MenuShotRebindTestSwitch(bool on);                                               // self-test: the switch alone
uint64_t* MenuShotRebindTestAdd(void* delegate, uint64_t* out, void* object, void* method);  // self-test: the hook
int MenuShotRebindTestNoted();                                                        // self-test: handles noted while off
bool AutosaveFollowsMenuInfo(AutosaveMenuInfo* out);
void AutosaveFollowsMenuTestSetup(void* fakeAutosave, const uint8_t* const* fakeSwitches);  // self-test only (nullptr: restore)
struct FrameGenGuardInfo {
    uint8_t* module = nullptr;   // amd_fidelityfx_dx12.dll
    uint8_t* acquire = nullptr;  // its command list pool function
    int calls = 0;               // calls redirected
    uint64_t waits = 0, gaveUp = 0;
};
bool FrameGenCrashGuardInfo(FrameGenGuardInfo* out);
void* FrameGenCrashGuardTestAcquire(void* pool, void* queue, const void* name);  // self-test: the wrapper
int32_t* FrameGenAsyncComputeValueForTest();           // self-test: the registered value (nullptr before registration)
struct FrameGenCameraInfoOut {
    uint8_t* site = nullptr;  // the game's pNext store (now the call to the stub)
    uint8_t* stub = nullptr;
    int32_t descDisp = 0;     // the prepare desc at [rbp+descDisp]
    uint32_t scale = 0, location = 0, matrices = 0;  // FSceneView offsets
    uint64_t attached = 0, rejected = 0, prepares = 0, withCamera = 0, withOurs = 0;
};
bool FrameGenCameraInfoTestInfo(FrameGenCameraInfoOut* out);
void FrameGenCameraInfoTestAttach(const void* view, void* desc);  // self-test: what the stub calls
// self-test: redirects the module's ffxDispatch export to the counter (once) and swaps in `original` as the function
// it passes calls to; returns the previous one (nullptr if the export could not be redirected)
void* FrameGenCameraInfoTestDispatch(void* module, uint32_t sizeOfImage, void* original);
// ---- framegen_pacing.cpp (FrameGenPacingTuning) ----
struct FrameGenRaceCounters { uint64_t offSeen = 0, overlap = 0, dropped = 0, changes = 0, late = 0, lateDropped = 0, fences = 0; int offPending = 0, waiters = 0; };
FrameGenRaceCounters FrameGenRaceTestCounters();  // self-test
void FrameGenRaceTestReset();                     // self-test: counters 0
void FrameGenConfigureTestInside(uint32_t tid, uint64_t sinceQpc, uintptr_t caller, int on);  // self-test: tid 0 = none
void FrameGenQuietTestReset(bool watched);   // self-test: the state as if the configure were (not) watched, none seen
int FrameGenQuietTestInConfigure();          // self-test: configures under way
bool FrameGenPacingTestRun(void* fakeCreate, void* fakeDestroy, void* fakeConfigure, bool supported, int mode, void** outContext);
void FrameGenPacingTestSwitch(int mode);
void FrameGenPacingTestQuery(void* fakeQuery);  // self-test: ffxQuery for the next contexts (nullptr = none)
void FrameGenPacingTestDestroy(void* context);
int FrameGenPacingTestApplied();
const char* FrameGenPacingTestProvider(void* fakeCreate, void* fakeQuery, uint64_t type);
// self-test: one call through the redirected ffxConfigure / ffxDispatch (passed on to the fakes); stats since reset
void FrameGenOrderTestReset(void* fakeConfigure, void* fakeDispatch);
uint32_t FrameGenOrderTestCall(bool configure, void* desc);
FrameGenOrderStats FrameGenOrderTestStats();
void* FrameGenPacingTestContext();
bool MonitorNativeCacheStats(MonitorNativeCacheStatsOut* out);
void MonitorNativeCacheTestSetup(void* sizes, void* query, void* info, void* registry);  // self-test: fakes (nullptr = real)
bool MonitorNativeCacheTestPreferred(int32_t x, int32_t y, uint32_t* w, uint32_t* h, const uint8_t* modeList = nullptr,
                                     size_t modeBytes = 0);  // self-test: one look-up
void MonitorNativeCacheTestHook(void* getMonitorsInfo, void* monitors);  // self-test: the redirected call with a fake GetMonitorsInfo
size_t MonitorNativeCacheTestEntries();  // self-test: kept answers
void MonitorRegistryTestSetup(void* classDevs, void* enumInfo, void* openKey, void* destroy, void* deviceId, void* enumValue,
                              void* closeKey, void* openSubKey);  // self-test: fake setupapi/cfgmgr32/advapi32 calls (all nullptr = real)
void SeparableSkinTestSetup(int32_t* data, const float* percent, const int* windowWidth);  // self-test only: fakes
// display_modes.cpp (DisplayModeCache: the graphics settings page re-reads every monitor's display mode list 8 times)
struct DisplayModeCacheInfoOut {
    void** slot;            // the exe's import slot for USER32!EnumDisplaySettingsW (now the hook)
    uint8_t* edidRef;       // GetMonitorsInfo's reference to L"EDID"
    size_t numSites;        // its EnumDisplaySettingsW calls
    uint8_t* returns[8];    // their return addresses
    void* hook;
    uint64_t reads, fromCopy, fromWindows, modesAnswered;
};
bool DisplayModeCacheInfo(DisplayModeCacheInfoOut* out);
void* DisplayModeCacheTestSetup(void* fakeReal, bool anyCaller);  // self-test only: fake EnumDisplaySettingsW, any caller; returns the hook
struct VramCounterInfo {
    uint8_t* query;    // the game's query (budget MB, used MB)
    uint8_t* calls[2]; // the overlay's call and GetUsedVRAMMB's exec thunk's call
    uint8_t* stub;
    void* hook;
    uint64_t filled, gameValues, unknown;
};
bool VramCounterFixInfo(VramCounterInfo* out);
void VramCounterFixTestSetup(void* original, bool (*latest)(uint64_t*, uint64_t*));  // self-test
bool ShaderScreenInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook);
void ShaderScreenTestSetup(void* original, bool (*gpu)(char*, size_t), const wchar_t* recordPath);  // self-test
int ShaderScreenShownUnrecorded();      // self-test: the "shown N" count this start-up wrote (-1: the record not writable)
bool HdrMenuBackgroundInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook, void*** manager);
void HdrMenuBackgroundTestSetup(void* original, const int32_t* hdr, const int32_t* device, const float* uiNits);  // self-test
bool HdrSaveThumbnailInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook);
void HdrSaveThumbnailTestSetup(void* original);    // self-test: the copy the wrapper calls
bool ReadbackConvertFixInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook);
struct OsPageCacheStatsOut {
    uint64_t hits, misses, kept, passed, evictCap, evictSize, trimmed, flushed, allocFails, held;
    uint32_t blocks;
};
// self-test: the cache core with fake OS functions
void OsPageCacheTestInit(void* (*osAlloc)(SIZE_T), BOOL (*osFree)(void*), uint64_t (*nowMs)());
void* OsPageCacheTestAlloc(size_t size, bool cachePath);
BOOL OsPageCacheTestFree(void* ptr, size_t size);
void OsPageCacheTestStats(OsPageCacheStatsOut* out);
struct OsPageCacheAsyncStatsOut {
    uint64_t queued, released, drained, fullBlocks, fullBytes, busy, paused, drainBusy, maxBlocks, maxBytes, offWait, low, threadUs;
    uint32_t queuedNow;
};
BOOL OsPageCacheTestRelease(void* ptr, size_t bytes);  // self-test: a game thread's release through the queue
void OsPageCacheTestHold(bool hold);                   // self-test: the release thread takes nothing while held
void OsPageCacheTestResume();
bool OsPageCacheTestWaitIdle(uint32_t ms);
void OsPageCacheTestLockQueue(bool lock);
bool OsPageCacheTestAsyncOn();
uint64_t OsPageCacheTestSalvaged();
void OsPageCacheTestAsyncStats(OsPageCacheAsyncStatsOut* out);
struct OsPageCacheInfoOut {
    uint8_t* allocFn;
    uint8_t* freeFn;
    const uint8_t* cacheRet[2];
};
bool OsPageCacheInfo(OsPageCacheInfoOut* out);
bool LumenArenaVerifyInfo(LumenArenaVerifyOut* out);
void OsPageCacheTestSetArena(void* (*osReserve)(SIZE_T), void* (*osCommit)(void*, SIZE_T), const void* directRet0,
                             const void* directRet1, int enableOverride, size_t minBytes = 0, size_t reserveBytes = 0);
void* OsPageCacheTestAllocRet(size_t size, const void* retAddr);
// OsPageCache: 1/4-octave size-class bucketing, exact provenance tracking, and protected <= 64 KiB floor.
struct OsPageCacheBucketStatsOut {
    uint64_t bucketRoundedAllocs = 0;
    uint64_t bucketHits = 0;
    uint64_t bucketHitBytes = 0;
    uint64_t provFull = 0;
    uint64_t heldSmall = 0;
    uint64_t heldLarge = 0;
    uint32_t provLive = 0;
    uint32_t provPeak = 0;
};
void OsPageCacheTestBucketStats(OsPageCacheBucketStatsOut* out);
uint32_t OsPageCacheTestProvLookup(void* ptr);
void OsPageCacheTestSetProvCap(uint32_t maxPerShard);
bool Binned2UnlockInfo(Binned2UnlockInfoOut* out);
bool Binned2UnlockTestFailClosed();
bool Binned2UnlockTestSite2FailClosed();
bool PsoPrecompileScreenHold();
void PsoPrecompileTestOriginal(void* fakeSetBatchMode);  // self-test: a fake instead of the game's SetBatchMode, state reset
void PsoPrecompileTestPlayMs(uint32_t ms);  // self-test: how long play must be seen before "play has started" (default 3000)
void PsoPrecompileTestTiming(uint32_t fastMaxMs, uint32_t driverRetryMs);  // self-test: the 60 s limit, the 10 s search interval
void PsoPrecompileTestStatics(uint32_t* batchSize, float* batchTime, int64_t* active);  // self-test: fakes for the statics
void PsoPrecompileTestDriverBusy(double cores);  // self-test: one second's reading of the driver's compile threads
void PsoPrecompileTestGpuVendor(int32_t vendorId, int driverThreads = -1);  // self-test: override GPU VendorId (-1 = live) and driver thread count (-1 = live)
int PsoPrecompileTestOwnThreads(uint32_t* mainThread);  // self-test: this process's threads (NtQuerySystemInformation) and the first one
struct AnimTeardownTest {  // self-test: fakes instead of the game's functions and classes
    void* iterator; void* free; void* blockDtor; void* animData; uintptr_t vt[8]; uint8_t* keyTable; uint8_t* empty;
};
bool AnimTeardownParallelTestSetup(const AnimTeardownTest& t, int helpers);
void AnimTeardownParallelTestIter(void* arr, uint64_t size, uint64_t count, void* dtor);  // the patched calls, as stubs
void AnimTeardownParallelTestFree(void* p, uint64_t size);
uint64_t AnimTeardownParallelTestAnimData(uint64_t ad);
struct AnimTeardownCounts { uint64_t actors, arrays, blocks, byHelper, byOwner, fallback, inlined; };
AnimTeardownCounts AnimTeardownParallelTestCounts();
bool AnimTeardownParallelTestKeyTables(uint8_t* table);  // KeyTablesOk on a given 18-slot table (after Find)
uint64_t CellBufferEvictDelayFrames();                   // OT frames a drain waited for that delay
// self-test (fix102, rev102b M1): fake lock / unlock / player / arrow count / ProcessLists / MagicHitEffect RTTI so that
// CellEvictSplitStep's decision runs on fake objects; nullptr restores the found (or not found) state
struct CellEvictSplitFakes {
    void (*lock)(void* lockObj, void* cell);
    void (*unlock)(void* lockObj, void* cell);
    void* lockObj;
    void** player;
    const volatile int32_t* arrows;
    uint8_t* const* processLists;
    const uint8_t* hitRtti;
};
void CellEvictSplitTestFakes(const CellEvictSplitFakes* f);
void CellEvictSplitTestCounts(uint64_t out[8]);  // self-test: steps, cleared, arrow skips, hit excluded, limit, empty, fallbacks, faults (zeroed)
int MenuLoadPreloadTestSteps();  // self-test (review S3-10): the step machine with fakes; 0 = all checks passed  // self-test / install: the input-context function
bool HudAspectIntRegistrationFound();              // HudAspectRow: the console manager's int registration as expected (self-test)
bool RrLockInfo(uint8_t** call, uint8_t** original, uint8_t** stub, void** hook);  // self-test: the upscaler lock's lookup call (installs it)
void RrLockTestSetup(void* original);    // self-test: the lookup the wrapper calls
bool HdrGammaSelfFit(const float* block, double factor, double* worst, float* out);  // self-test: the fit on a recorded block
double HdrGammaEval(const float* block, double x);  // self-test: the curve's output (nits) at input x
struct CellBufferTest {
    void* grid;      // uint64_t(tes, pos, flag, r9): returns the shift flag
    void* teardown;  // uint64_t(dataHandler, cell)
    uint64_t* dataHandler;
    uint32_t* bound;
    volatile uint32_t* base;
    volatile uint32_t* cap;
    volatile uint8_t* done;
    uint64_t* flagsSlot;
    void* site1Ret;
    void* site2Ret;
};
void CellBufferTestSetup(const CellBufferTest& t);
uint64_t CellBufferTestGridHook(const void* caller, uint64_t tes, uint64_t pos, uint64_t flag);
struct CellBufferCounts { uint64_t trimmed, paced, immediate, blocked, crossings, maxOverflow, crossTail, insertTorn; };
CellBufferCounts CellBufferTestCounts();
int StringTableMemoTestLogic();                        // self-test: table + hook with a fake GetAssetReference; 0 = pass
int ItemSortMemoTestLogic();         // self-test: memory + hooks with a fake condition function; 0 = pass
int ContainerListWindowTestLogic();  // self-test: the nesting policy with fakes; 0 = pass
int ItemTileFastTestLogic();          // self-test: a fake tile tree, every look-up against the game's search re-written; 0 = pass
int ItemTileFastTestThunks();         // self-test: the two machine-code thunks run on real memory; 0 = pass
int MapTileCarryTestLogic();          // self-test: MapTileCarry's carried re-use and refusals with the same fakes; 0 = pass
int MapIconBuildOnceTestLogic();      // self-test: a fake menu and build through the hooks; 0 = pass
int MapIconBuildOnceTestThunk();      // self-test: the teardown thunk on real memory; 0 = pass
                                                   // replay; movedUs: the menu character's refresh that ran right before it)
const void* NpcPacingRunHookCode();   // npc_pacing.cpp: RunSessionHook (MapOpenSplit self-test: its call lines)
const void* NpcPacingFrameRunCode();  // npc_pacing.cpp: FrameRun
struct MapOpenSplitTestFakes {
    void* handler;                 // the value [cmd+18h] must hold
    void *exec, *push, *pop, *set[3], *tick;  // the "originals"
    uint32_t setOff[3], tickComp, tickFlags, tickStatus;
    int identity, input;           // -1 real; identity 0/1 = refuse / pass; input = keys held
    int (*frameClock)(uint64_t* elapsed);
};
struct MapOpenSplitTestState {
    bool held, disarmed;
    uint64_t fadeFrame;
    int fadeHeld, lastPoint;
    uint64_t opens;
    uint64_t iconsF1, iconsReplay;  // MapOpenSplitIcons: markers built in frame 1 / in the replay (the last held open)
    int iconsEarly;
};
void MapOpenSplitTestSetup(const MapOpenSplitTestFakes& f);  // self-test: fakes instead of the game (installed state)
void MapOpenSplitTestSetIdentity(int identity, int input);
void* MapOpenSplitTestHook(int which);  // 0 Execute, 1 push, 2 pop, 3-5 setters, 6 tick
MapOpenSplitTestState MapOpenSplitTestRead();
MapOpenSplitPrediction MapOpenSplitTestPredict(uint64_t t1, bool afterLoad);
bool MapOpenSplitTestWorth(const MapOpenSplitPrediction& p, uint64_t marginUs, int fg);  // the arm rule on a prediction
uint64_t MapOpenSplitTestIconUsLoad(int need, int have, bool local);  // frame 2's icon estimate of a first open after a load (markers ready)
bool MapOpenSplitTestCounts(const MapOpenSplitPrediction& p, uint64_t marginUs, int fg);  // self-test: the refusal counts toward forgetting (review S2-3)
bool MapOpenSplitTestPrint(uint64_t shell, uint64_t page, uint64_t map);                 // the allow-list
uint64_t MapOpenSplitTestStockMapPrint();
void MapOpenSplitTestMoved(uint64_t* replayUs, uint64_t* movedUs);  // the last open's replay time and the character refresh in it
void MapOpenSplitTestMovedSample(uint64_t us);
void MapOpenSplitTestFg(int fg);  // what FrameGenState() is taken to say (-2 = ask it)
int MapOpenSplitTestWhy();        // the last open's refusal (0 = split)
void MapOpenSplitTestSample(bool split, uint64_t rest, uint64_t push, uint64_t icons);  // one measured kept open, us
void MapOpenSplitTestRefused(bool byPrediction);
void MapOpenSplitTestRefusedLoad(bool byPrediction);                    // the same for the first opens after a loading screen
void MapOpenSplitTestAfterLoad(int ready, int need, int have);          // the next open is the first after a load; ready -1 = ask MapIconsReady
void MapOpenSplitTestShown(int shown, bool local);                      // the map page the next first open shows (-2 = read it); local: its need is the local list's
const char* MapOpenSplitTestNotReady();                                 // the last open: why its markers were not ready (nullptr = ready)
void MapOpenSplitTestSampleLoad(uint64_t rest, uint64_t push, uint64_t icons, uint64_t b2);
// self-test: an entry detour built by the key's own builder on test memory (fn: the function, steal: whole instructions);
// returns the trampoline or nullptr
void* MapOpenSplitTestDetour(uint8_t* fn, size_t steal, void* hook, uint8_t* mem);
void MapOpenSplitTestOff();
int CaptureShadowPoolTestLogic();  // self-test: the wrapper on a fake texture pool; 0 = all passed
int CaptureFsrSkipTestLogic();              // self-test: fake views; 0 = all passed
int TransientHeapKeepTestLogic();  // self-test: a fake cache and the engine's clean-up and Acquire; 0 = all passed
void PreviewRefreshOnceTestSetup(void (*(*pick)(void*))(void*, uint8_t), void (*activated)(void*), void* fname);
void PreviewRefreshOnceTestRefresh(void* self, uint8_t flags, const void* stack);
void PreviewRefreshOnceTestActivate(void* shell);
bool PreviewRefreshOnceTestDisarmed();
bool PreviewRefreshOnceTestWaiting();
void PreviewRefreshOnceTestController(void* pc);
void PreviewRefreshOnceTestService(uint8_t* (*owner)(), uint8_t* (*service)(uint8_t*));
void PreviewRefreshOnceTestOff();
int MapLocalCaptureTestLogic();       // self-test: the decisions with fake objects; 0 = pass
int MapLocalCaptureTestInside();      // ... MapLocalCaptureInsideLater, run by it; 0 = pass
int MapLocalShadersAheadTest();       // ... MapLocalShadersAhead, run by it; 0 = pass
const char* MapLocalShadersAheadNaniteProbe(const GameModule& game, const uint8_t* const* collect, int n, int* calls, uint64_t out[4]);  // review4 S3-1
const char* MapLocalShadersAheadAuditProbe(const GameModule& game, const uint8_t* const* collect, int n, uint64_t* pick, uint64_t out[20]);  // nanite ask
const char* MapLocalShadersAheadImplProbe(const GameModule& game, const uint8_t* const* collect, int n, uint64_t* impl, uint64_t out[5]);  // nancover
int MapLocalShadersAheadDirectTest(); // ... its direct ask after the fade-in (firstbuild2): code reading and asks on fakes; 0 = pass
const char* MapLocalShadersAheadDirectProbe(const GameModule& game, const uint8_t* swapFn, const uint8_t* setFn, const uint8_t* preFn, uint64_t out[8]);  // self-test
int MapLocalCaptureTestStubs();       // self-test: the call-site stubs on executable memory; 0 = pass
int MapCaptureAnimTestStub();                     // self-test: the entry stub on executable memory; 0 = pass
int MapCaptureAnimTestLogic();                    // self-test: CaptureScene's note and the render wrapper with fakes; 0 = pass
int WaterRebuildSkipTestLogic();                    // self-test: the decision logic on fake objects; 0 = pass
struct ScreenshotParallelSites {
    int copySites, helpers;
    uint8_t *rowSite, *rowStub, *memsetSite, *memsetStub;
    const uint64_t* zeroSkips;
};
bool ScreenshotParallelInfo(ScreenshotParallelSites* out);
bool SlotClickPayloadCopyInfo(SlotClickCopySites* out);
void SlotClickTestSetCtor(void* ctor);           // self-test: a fake copy constructor in place of the game's
bool SlotClickTestFind();                       // self-test: every byte-shape check of the chain holds on the mapped exe
void FocusRestoreTestOriginals(void* fakeHandler, void* fakeSetter);  // self-test only: fakes for the game's two functions
void PhysAnimTestCall(uint8_t* self, uint8_t teleport, void* fakeGame);  // self-test only
const uint8_t* PhysAnimTestTrampoline();   // self-test only: the trampoline (prologue + absolute jump back)
uint32_t PhysAnimTestOffset(int which);     // self-test only: 0 DriveData.Num, 1 mesh, 2 pending task
uint32_t RigTraceUnitDiscover(const GameModule& game);     // self-test: the unit's RVA (0 = not found); no writes
uint32_t RigTraceExecuteDiscover(const GameModule& game);  // self-test: UControlRig::Execute's RVA (0 = not found)
void WaterLineGateTestSetup(void* fakeOrig, uint8_t* fakeObjArray, uint32_t pendingOffset);  // self-test: fakes (nullptr = reset)
void WaterLineGateTestSetMode(int mode);
void WaterLineGateTestCall(uint8_t* mc);
bool WaterLineGateTestSelfOff();
uint64_t WaterLineGateTestVerifyDiff();
void WaterLineGateTestSetFrame(uint64_t frame);
void WaterLineGateTestSetOffThread(bool off);
void WaterLineGateTestSetRanOnce(bool ran);
void RigTraceTestCall(uint8_t* ctx, const double* start, const double* end, const uint8_t* channel, float radius, uint8_t* hit,
                      double* loc, double* nrm, void* fakeUnit);  // self-test only
uint64_t RigTraceTestExecute(void* fakeExec, void* self);         // self-test only
void RigTraceTestSetReuse(bool on);                               // self-test only
uint64_t RigTraceTestReused();                                    // self-test only
void RigTraceTestSetMode(int mode);                               // self-test only: 0 off, 1 reuse, 2 verify
uint64_t RigTraceTestVerified(uint64_t* diff);                    // self-test only: verified repeats (and how many differed)
void PerceptionLosTestSetCross(bool on, uint64_t (*frameFn)());                   // self-test only
int PerceptionLosTestSchedCount();                                                // self-test only
void PerceptionLosTestFlipCross(bool on);                                         // self-test only
void PerceptionLosTestCrossCounts(uint64_t* npcs, uint64_t* rounds, uint64_t* served);  // self-test only
void PerceptionLosTestGatherSites(const GameModule& game, uint32_t* att, uint32_t* child);  // self-test: the NPC gathers' RVAs
void PerceptionLosTestSetCache(void* fakeAttached, void* fakeChild, void* fakeMalloc, bool on);  // self-test only
void PerceptionLosTestGather(uint8_t* actor, void* out, bool child);                           // self-test only
void PerceptionLosTestCacheCounts(uint64_t* served, uint64_t* verified, uint64_t* diff);        // self-test only
void PerceptionLosTestSetOverlap(bool on);  // self-test only: the overlap with a stand-in round-end hook
bool PerceptionLosTestJoin();               // self-test only: the round-end join (true = a batch was open)
uint32_t PerceptionLosTestJoinSite(const GameModule& game);  // self-test: the round-end join's call site RVA (0 = not found)
void PerceptionLosTestGuardSites(const GameModule& game, uint32_t* eye, uint32_t* lwiStatic);  // self-test: RVAs (0 = not found)
void PerceptionLosTestSetLwi(void* fakeStatic);  // self-test only: a stand-in subsystem static (nullptr = none)
uint64_t PerceptionLosTestLwiRounds();           // self-test only: rounds left to the game by the guard
void PerceptionLosTestSetEye(const void* fakeEye);  // self-test only: a stand-in eye point (nullptr = not checked)
uint64_t PerceptionLosTestOtherEyeRounds();      // self-test only: rounds left to the game by the eye check
const char* PerceptionLosTestDiscover(const GameModule& game, uint32_t* round, uint32_t* callSite, uint32_t* helper,
                                      uint32_t* fov);  // self-test: nullptr = found (fov 0 = the field-of-view filter not found)
void PerceptionLosTestSetup(void* fakeHelper, void* fakeClass, void* fakeFov, float rangeConst, int mode, int minJobs, int threads);  // self-test only
void PerceptionLosTestPrefetch(uint8_t* self, const uint8_t* list, const uint8_t* settings);                          // self-test only
uint8_t PerceptionLosTestCall(uint8_t* self, uint8_t* other, uint8_t* out, int tries, uint8_t flag);                 // self-test only
void PerceptionLosTestCounts(uint64_t* served, uint64_t* verified, uint64_t* diff, uint64_t* fallback, uint64_t* jobs);  // self-test only
bool RigImportTemplateDiscover(const GameModule& game, const char** missing, const char** detail);  // self-test: patterns, checks, offsets
struct RigTmplTestCounts {
    long long removesOnCopied = 0, blocksKept = 0, elemsKept = 0, stockOwnerRemoves = 0, copies = 0, marksFull = 0;
    int mode = 0;
    size_t marks = 0;
};
void RigTmplTestBegin(void* fakeDestroy, void* fakeCopy, size_t maxMarks);  // self-test only: fresh state, fakes for the game
void RigTmplTestEnd();                                                      // self-test only
void RigTmplTestDestroy(uint8_t* hier, uint8_t** pElem);  // self-test only: the guard (RemoveElement's DestroyElement call)
bool RigTmplTestCopy(uint8_t* hier, uint8_t* tmpl);       // self-test only: mark + copy (false: table full, no copy)
void RigTmplTestNewImport(const uint8_t* hier);           // self-test only: Altar's first import on an empty hierarchy (forget its mark)
RigTmplTestCounts RigTmplTestGet();                       // self-test only
struct FarPawnMoveTestFakes {
    uint32_t rootOffset, locationOffset;
    void* getProc;       // uint8_t (const void* pawn)
    void* isRootMotion;  // bool (const void* character)
    bool (*playerPos)(double*, double*, double*);
    void* origTick;      // void (void* comp, float dt, int tickType, void* tf)
};
void FarPawnMoveTestSetup(const FarPawnMoveTestFakes& f);       // self-test only
void FarPawnMoveTestTick(void* comp, float dt, bool horse);      // self-test only: the hook's path
struct CellObjectPreloadTestCounts {
    int queued, looks, formReqs, classReqs, gaveUp, resident, pending, todo, otQueue, walkFaults, statSkip;
    int relookCells, relookQueued, relookDropped, relookSkipped, relookLooks, relookReqs, relookUsMax, ahead, cells;
};
void CellObjectPreloadTestSetup(int (*step)(uint32_t, uint32_t, uint32_t*), uint64_t (*now)());  // self-test (null = clear)
CellObjectPreloadTestCounts CellObjectPreloadTestRead();
void CreateAheadTestSetup(const CreateAheadFakes* f);  // self-test only (nullptr = clear)
uint8_t* CreateAheadTestSpawnCall(uint8_t* world, uint8_t* cls, const uint8_t* xf, const uint8_t* params);  // the redirected call
int CreateAheadTestParams(const uint8_t* tmpl, const uint8_t* p);   // -1 template not usable, 0 equal, else offset + 1
bool CreateAheadTestScale(const double* s, double built);           // the scale rule
struct CreateAheadTestCounts { int held, built, adopted, spareAdopted, rejected, rejScale, rejPlace, dropped, gone, queued, heldBack, destroyQuiet, mode, idleEvicted, runtimeNoted, runtimeTook, runtimeLate, rejBase, runtimeNever, runtimeNeverBuilt, dropOff, rejClass, purgeWait, classRenewed, classLost, offsetSkipped, dueBuilt, dueAdopted, dueNever, dueSkipFit, dueSkipGap, dueSkipCreate, dueSkipShift, dueSkipEdge, dueSkipPos, dueSkipRoom, dueSkipOld, dueFrames, dueFramesOver, dueWasted, dueSkipCap, dueSkipStream, dueExpired, dueHeld; };
void CreateAheadTestBroadcast(void* delegate, uint8_t* actor);      // self-test: a redirected broadcast call
void CreateAheadTestFault();                                        // self-test: as a build's fault
CreateAheadTestCounts CreateAheadTestRead();                        // self-test only
int CreatePreloadTestFake(int waits);            // self-test (fakes): next n deferrable creates wait; returns OnDefer calls seen
bool CreatePreloadDiscover(const GameModule& game, const uint8_t* createExec, const char** missing);  // self-test (no writes)
const void* CreatePreloadTestCached(const void* holder, uint32_t form);                 // self-test: map 1 reader
int CreatePreloadTestPath(const void* holder, uint32_t form, wchar_t* buf, int cap);    // self-test: map 2 reader (a copy)
int CreatePreloadTestGetter(const uint8_t* fn);                                         // self-test: a class path getter's offset
int CreatePreloadTestHeads(const void* cmd, uint64_t frame, bool deferAgain);           // self-test: frames waited (null = clear)
struct ImpactPreloadFakes {  // self-test: the game's functions and objects replaced
    const void* (*resolve)(const void* softPath);
    void (*request)(const void* softPath);
    void (*initRows)(void* arg);
    uint8_t** classGlobal;
    uint8_t* rowList;
    int32_t* objNum;
    uint8_t*** objChunks;
};
void ImpactPreloadTestSetup(const ImpactPreloadFakes* f);  // self-test only (nullptr = clear)
struct ImpactPreloadTestState { int state, requested, rooted, resident, rows, failed; };
ImpactPreloadTestState ImpactPreloadTestRead();           // self-test only
                                                                                              // FindCellBufferPacedEvict first)
struct RowPreloadFakes {  // self-test: the game's functions and objects replaced
    void* stub;         // void(manager, world, x, y)
    void* lookup;       // uint8_t*(world, x, y)
    void* isInterior;   // uint8_t(cell)
    void* inExtBuffer;  // uint8_t(tes, cell)
    void* load;         // uint8_t*(world, x, y)
    void* insert;       // void(tes, cell)
    void* loadingTest;  // uint8_t(flags)
    const uint8_t* background;
    uint64_t* tesSlot;
    uint64_t* flagsSlot;
    const uint32_t* grids;
};
void RowPreloadTestSetup(const RowPreloadFakes* f);  // self-test only (nullptr = clear)
void RowPreloadTestGt(int state);                    // self-test only: 1 calm, 2 frozen, 0 unknown
void RowPreloadTestRequest(uint64_t manager, uint64_t world, int32_t x, int32_t y);  // self-test only: the redirected call
struct RowPreloadTestCounts {
    uint64_t requests, dupes, loaded, already, stale, noCell, attached, hits, unused, skipBusy, skipSettle, skipFrozen, skipTail,
        skipUnsafe, cleared;
    uint32_t pending;
};
RowPreloadTestCounts RowPreloadTestRead();  // self-test only
bool OtFrameTrimDiscover(const GameModule& game, OtFrameTrimDiscovery* out);  // self-test (no writes)
bool OtFrameTrimTestInstall();                                                // self-test: install on Game()
void OtFrameTrimTestStats(uint64_t* sleeps, uint64_t* early, uint64_t* idle, uint64_t* full);
bool LooseMissDiscover(const GameModule& game, LooseMissDiscovery* out);  // self-test (no writes)
bool LooseMissTestInstall();
bool LooseMissTestVoicePath(const char* path);  // the cached family (voice paths)
void LooseMissTestStats(uint64_t* cached, uint64_t* stored);
bool MenuFileDiscover(const GameModule& game, MenuFileDiscovery* out);  // self-test (no writes)
bool MenuFileTestInstall();
bool MenuFileTestPath(const char* path);      // the cached family (Data\Menus\..., Menus\...)
void* MenuFileTestHook();                     // the stub's target
void MenuFileTestSetFns(void* loader, void* opNew);  // self-test: fakes for the stock loader and operator new
void MenuFileTestStats(MenuFileStats* s);
bool PowerAttackAnimKeepDiscover(const GameModule& game, PowerAttackAnimKeepDiscovery* out);  // self-test (no writes)
bool PowerAttackAnimKeepTestInstall();
uint32_t PowerAttackAnimKeepTestCount(const uint8_t* entry);  // the hook, called directly
uint64_t PowerAttackAnimKeepKept();
bool PrePlacedRecordGuardDiscover(const GameModule& game, PrePlacedRecordGuardInfo* out);  // self-test (no writes)
bool PrePlacedRecordGuardState(PrePlacedRecordGuardInfo* out);                              // installed state
bool HeadCancelNoWaitDiscover(const GameModule& game, HeadCancelNoWaitInfo* out);  // self-test (no writes)
bool HeadCancelNoWaitState(HeadCancelNoWaitInfo* out);                              // installed state
struct HeadCancelTest;                                        // self-test: the decision and the drain with fakes
HeadCancelTest* HeadCancelTestNew(HeadCancelCtx* api);
void HeadCancelTestFree(HeadCancelTest* t);
uint64_t HeadCancelTestStep(HeadCancelTest* t, uint64_t mgr, uint8_t* child, uint8_t* parent);  // the hook's body
int HeadCancelTestDrain(HeadCancelTest* t);
int HeadCancelTestHeld(HeadCancelTest* t);
uint64_t HeadCancelTestDeferred(HeadCancelTest* t);
uint64_t HeadCancelTestFull(HeadCancelTest* t);
void HeadCancelTestOnOt(HeadCancelTest* t, int onOt);      // the calling thread counts as the OblivionThread (1) or not (0)
uint64_t HeadCancelTestFaceCacheSet(HeadCancelTest* t);     // refused: the NPC's face cache was set
uint64_t HeadCancelTestOffOt(HeadCancelTest* t);            // refused: not on the OblivionThread
struct PrePlacedRecordGuardFakes {  // self-test: game functions and mode for PrePlacedRecordGuardTestRecreate
    void* sendState;
    void* strCopy;
    void* hash;
    void* findId;
    int mode;
};
void** PrePlacedRecordGuardTestRecreate(const PrePlacedRecordGuardFakes* f, const uint8_t* entry, const void* name,
                                        const uint8_t* guid, void* map, bool nullValue);
bool RiderBindGuardDiscover(const GameModule& game, RiderBindGuardInfo* out);  // self-test (no writes)
bool RiderBindGuardState(RiderBindGuardInfo* out);                              // installed state
void RiderBindGuardTestSetup(void* mttVt, void* seqVt, void* fakeStore, void* fakeMttDtor, void* fakeSeqDtor, void* fakeReset);  // self-test
uint64_t RiderBindGuardTestStore(void* seq, void* root);
void* RiderBindGuardTestMttDtor(void* mtt, uint32_t flags);
void* RiderBindGuardTestSeqDtor(void* seq, uint32_t flags);
uint32_t RiderBindGuardTestNoted();
void RiderBindGuardTestReset(void* mtt);
void RiderBindGuardTestOnOt(bool onOt);   // the calling thread counts as the OblivionThread or not
uint64_t RiderBindGuardTestOffOt();       // items left off the OblivionThread
const void* RiderBindGuardTestSentinel();
bool ArmsAfterSwimInstalledInfo(uint8_t** site, uint8_t** stub, uint8_t** downJbe);
bool SceneClockCarryInstalledInfo(uint8_t** sites, uint8_t** stub, float** t, void** data);
uint64_t CloudLayerTestFingerprint();                 // self-test: of a set made in the test
int CloudLayerTestLogic();                            // self-test: the rule on that set; 0 = all passed
bool CompassHeadingInstalledInfo(uint8_t** stub);
bool HorseTurnInstalledInfo(void*** slot, void** hook);
// self-test only: the real hook on fake objects (HorseTurnTestBegin saves the state and sets the fakes; End restores it)
struct HorseTurnTestRig {
    HorseTurnInfo d;              // offsets the fakes use (ownerOff, controllerOff, gdrDisp, accelOff, rawInputOff, inputTypeOff)
    void* orig = nullptr;         // stands in for the game's ComputeOrientToMovementRotation
    const uint8_t* pool = nullptr;   // a fake name pool (nullptr: not found yet)
    const uint8_t* input = nullptr;  // a fake CommonInputSubsystem (nullptr: not found yet)
    int band = 0;
};
void* HorseTurnTestBegin(const HorseTurnTestRig& rig);  // returns the hook
void HorseTurnTestSet(const uint8_t* input, int band);  // between calls
void HorseTurnTestEnd();
double HorseTurnTestWrap(double x);                     // the file's Wrap180
bool FurnitureStandUpDiscover(const GameModule& game, FurnitureStandUpInfo* out);  // self-test (no writes)
void FurnitureStandUpTestSetup(void* fakeGetter, void* fakeFname, uint8_t* fakeArray, uint32_t dockOff, uint32_t weakOff,
                               uint32_t stateOff);  // self-test: fakes instead of the game's
uint8_t FurnitureStandUpTestAsk(void* pawn, void* frame);
uint64_t FurnitureStandUpTestApplied();
bool FurnitureStandUpTestResolved();
using FlowOverlapsAdoptFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                         uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
bool FlowOverlapsDiscover(const GameModule& game, FlowOverlapsDiscovery* out);  // self-test (no writes)
bool FlowOverlapsTestInstall();
void FlowOverlapsTestSetFakes(FlowOverlapsAdoptFn adopt, FlowOverlapsUpdateFn update);  // self-test: fake adoption / update
uint64_t FlowOverlapsTestAdopt(uint64_t a1);    // the adoption hook, called directly
uint64_t FlowOverlapsTestRequest(void* comp);   // the patched call, called directly (UpdateOverlaps(comp, nullptr, true, nullptr))
void FlowOverlapsTestCounts(uint64_t* deferred, uint64_t* inPlace, uint64_t* flushed, uint64_t* skipped);
uint32_t FlowOverlapsListOffset();
const uint8_t* FlowOverlapsTestTrampoline();  // self-test: the adoption's first 6 bytes + jmp [rip] back to +6
struct TickSplitInfoOut {
    bool installed;
    uint8_t *exec, *tickable, *setup, *coll, *latent, *timer, *tickObj, *stream, *region, *tNative, *tDynamic, *tCallback;
    void *execHook, *tickableHook;
};
bool TickSplitInfo(TickSplitInfoOut* out);
void TickSplitTestSetup(uint64_t (*clock)(), const wchar_t* path);  // self-test only
void TickSplitTestClose();                                       // self-test only
// menu_open_flash.cpp (MenuOpenFlashFix, issue #5, game bug: the bright wrong frame when the player menu opens; occlusion
// culling off for the menu-open frame; start-up install after ApplyFocusRestoreFix, then live)
struct MenuOpenFlashInfoOut {
    uint8_t* jmpSite;     // RequestCapture's exec thunk jmp (now to requestHook)
    void* request;        // VBackgroundWidgetBase::RequestCapture
    void* processShots;   // UGameViewportClient::ProcessScreenShots (the restore point, every frame)
    void** shotSlots[4];  // its vtable slots (now shotsHook)
    int numShotSlots;
    void** cvarSlot;      // IConsoleVariable* r.AllowOcclusionQueries
    const bool* cvarRef;  // the bool it binds (GOcclusionCullEnabled)
    void* requestHook;
    void* shotsHook;
    bool armed, broken;
};
bool MenuOpenFlashInfo(MenuOpenFlashInfoOut* out);
// self-test only: fakes for the variable (slot, bound bool), RequestCapture and ProcessScreenShots; the caller is the game thread
void MenuOpenFlashTestSetup(void** fakeCvarSlot, const bool* fakeRef, void* fakeRequest, void* fakeShots, uint32_t setOffset,
                            uint32_t getBoolOffset);
void MenuOpenFlashTestAgeRestorePoint(int64_t ms);  // self-test only: the last ProcessScreenShots seen this much earlier
const char* MenuOpenFlashLastBrokenLog();           // self-test only: the last "fix off for this session" line ("" = none)
// stream_churn.cpp (LumenKeepArrayCapacity and UploadMemoryKeep: memory churn while the world streams)
struct StreamChurnFixInfo {
    uint8_t* lumenCall[5];        // ResetAndConsolidate's shrinking calls
    uint8_t* lumenOriginal[5];    // RemoveAt / ResizeShrink
    bool lumenIsRemoveAt[5];
    uint8_t* uploadCall[3];       // EndFrame: small block, big block, fast constant clean-up
    uint8_t* buddyClean;          // FD3D12MultiBuddyAllocator::CleanUpAllocations
    uint8_t* poolClean;           // FD3D12PoolAllocator::CleanUpAllocations
    volatile LONG* minPages;      // d3d12.FastAllocator.MinPagesToRetain
    LONG minPagesOriginal;
    volatile LONG* chaosForce;    // p.Chaos.AccelerationStructureTimeSlicingMaxQueueSizeBeforeForce (PhysicsTreeTimeSlicing)
    LONG chaosForceOriginal;
    volatile LONG* chaosIterations;  // p.IterationsPerTimeSlice (PhysicsTreeTimeSlicing; nullptr if not found)
    LONG chaosIterationsOriginal;
    volatile LONG* chaosCopyBytes;   // p.Chaos.AccelerationStructureTimeSlicingMaxBytesCopy (PhysicsTreeTimeSlicing)
    LONG chaosCopyBytesOriginal;
    void *removeAtHook0, *shrinkHook1, *buddyHook, *poolHook;
    uint8_t* lumenGrowCall;       // PrimitiveGroups grow (nullptr if not found)
    uint8_t* lumenGrowOriginal;   // TArray<80-byte>::ResizeGrow
    uint8_t* lumenQuantizeFn;     // FMemory::QuantizeSize (for parallel large-array realloc)
    uint8_t* lumenResizeAllocFn;  // FHeapAllocator::ForAnyElementType::ResizeAllocation
    uint8_t* lumenReallocFn;      // FMemory::Realloc (for parallel large-array realloc)
    void* growHook;
};
// GpuSceneKeepCapacity (GPU scene buffers keep their capacity)
struct GpuSceneFixInfo {
    uint8_t* strideCall[2];       // the instance reserve's first GetDataStrideInFloat4s call in each UpdateBufferState
    uint8_t* strideFn;            // FInstanceSceneShaderData::GetDataStrideInFloat4s
    uint8_t* resizeCall[4];       // ResizeStructuredBufferIfNeeded calls: PrimitiveData x2, InstancePayloadData x2
    uint8_t* resizeFn;            // ResizeStructuredBufferIfNeeded
    uint8_t* thunk;               // the reserve thunk (edi = policy(edi, rsi), then GetDataStrideInFloat4s)
    void* resizeHook;             // void* (void* graphBuilder, void** external, uint32_t numBytes, const wchar_t* name)
    const wchar_t* name[3];       // L"GPUScene.InstanceSceneData", L"GPUScene.PrimitiveData", L"GPUScene.InstancePayloadData"
};
bool GpuSceneInfo(GpuSceneFixInfo* out);
void GpuSceneTestOriginals(void* stride, void* resize);  // self-test only: fakes for the game's two functions
void GpuSceneTestVram(int64_t freeBytes, uint64_t nowUs);  // self-test only: override DXGI free VRAM (-1 = live) & clock
// Self-test only: pretend commit room and available commit (MB; free -1 = same as room); room -1 = the monitor's sample,
// -2 = not known. And set the grow policy's session peak (entries).
void LumenPriorTestCommitRoom(int64_t roomMB, int64_t freeMB);
void LumenGrowTestSetPeak(int32_t entries);
// Self-test only: install mock QuantizeSize / FMemory::Realloc and parallel threshold/chunk bytes (pass nullptrs to restore discovered UE functions).
void StreamChurnTestParallelAlloc(size_t (*quantize)(size_t, uint32_t), void* (*reallocFn)(void*, size_t, uint32_t),
                                  size_t minBytes, size_t chunkBytes = 0);
uint64_t LumenGrowParallelCount();
uint64_t LumenGrowInPlaceCount();
void StreamChurnTestAsyncFree(bool enable, size_t minBytes);
void StreamChurnWaitAsyncFrees();
uint64_t LumenGrowAsyncFreeCount();
uint64_t LumenGrowAsyncFallbackCount();
uint64_t UploadLagTest(uint64_t gameLag);   // self-test: this frame's clean-up lag (UploadLag, the RHI thread's rule)
// ---- allocator_trim.cpp (CommandAllocatorTrim) ----
struct AllocatorTrimInfoOut {
    uint8_t *obtain, *release, *ctor, *pop, *freeLink, *linkBlocks;
    uint32_t queuesData, queuesInline, pool;
    uint8_t* finalize;
    uint32_t allocOff, queueTypeOff, defaultFlagOff;
};
// ---- gpu_pool_keep.cpp (GpuPoolKeepMB): empty D3D12 texture and buffer pools kept up to a budget ----
bool GpuPoolKeepTestDefrag(const GameModule& game, uint32_t* entry, uint32_t* step);  // self-test only: Defrag's +24h / +60h checks
bool GpuPoolKeepTestLockImport(const GameModule& game, uint32_t fnRva);  // self-test only: the lock's import is EnterCriticalSection
uint64_t GpuPoolKeepTestCursorMoves();         // self-test only
bool GpuPoolKeepTestFailed();                  // self-test only: the frame-fence read failed (key off)
int GpuPoolKeepTestDiscover(const GameModule& game, uint32_t* fn, uint32_t* sites, int max);  // self-test only
uint64_t GpuPoolKeepTestDecide(const uint64_t* ages, const uint64_t* sizes, int n, uint64_t avail, uint64_t* keptBytes,
                               int* keptCount);  // self-test only: the frame lag passed to the game's clean-up
void GpuPoolKeepTestCall(void* allocator, uint64_t lag, bool force, void* fakeOrig);  // self-test only
void GpuPoolKeepTestReset();                    // self-test only
uint64_t GpuPoolKeepTestKept();                 // self-test only
uint64_t GpuPoolKeepTestReused();               // self-test only
bool GpuPoolKeepTestInstalled();                // self-test only
// ---- residency_fresh.cpp (ResidencyFreshNew, s089fix): new video memory counts as just used in the residency manager ----
bool ResidencyFreshTestFind(const GameModule& game, uint32_t rva[2]);  // self-test: BeginTrackingObject, BeginTrackingResidency
void ResidencyFreshTestTrack(void* mgr, void* obj, bool fresh);        // self-test: the replacement's work on fakes
bool ResidencyFreshTestTouch(void* mgr, void* obj, bool tryOnly);      // self-test
void ResidencyFreshTestSetOn(bool on);                                 // self-test: as if installed and on / not installed
void ResidencyFreshTestSetRoom(int room);                              // self-test: -1 real DXGI sample, 0 no room, 1 room
bool ResidencyFreshTestRoomFor(uint64_t lu, uint64_t lb, uint64_t nu, uint64_t nb, uint64_t size);  // self-test: the room rule
void ResidencyFreshTestHook(void* mgr, void* obj);                     // self-test: the hook's choice (on + room -> fresh)
int ResidencyFreshTestBurst(uint64_t lu, uint64_t lb, uint64_t nu, uint64_t nb, uint64_t size, int maxN);  // self-test: admitted
// ---- gpu_pool_spare.cpp (GpuPoolSpareAhead): spare D3D12 pools made ahead off the allocator's lock (Epic ue5-main 982b0cbcab) ----
bool GpuPoolSpareTestDiscover(const GameModule& game, uint32_t* create, uint32_t* slot, uint32_t* poolVtbl, uint32_t* poolInit,
                              uint32_t* tryAlloc, uint32_t* dtor);  // self-test only
void GpuPoolSpareTestSetup(void* orig, const void* vtbl, void* origDtor);  // self-test only: fake CreateNewPool, pool vtable and
                                                                         // allocator destructor, no thread
void* GpuPoolSpareTestCall(void* allocator, uint16_t index, uint32_t minSize, uint32_t type);  // self-test only: the hook
bool GpuPoolSpareTestWork(uint32_t* retryMs = nullptr);  // self-test only: one round of the thread's work
void* GpuPoolSpareTestDtor(void* allocator, uint32_t flags);  // self-test only: the allocator destructor's hook
void GpuPoolSpareTestBusy(bool busy);            // self-test only: as if our thread were in a game call
bool GpuPoolSpareTestEnding();                   // self-test only
bool GpuPoolSpareTestEndTimedOut();              // self-test only: the end's wait ran out (latched)
void GpuPoolSpareTestEndWait(uint32_t ms);       // self-test only: the end's longest wait
bool GpuPoolSpareTestUntouched(void* pool, uint32_t size, uint32_t type);  // self-test only
void GpuPoolSpareTestCounts(uint64_t* taken, uint64_t* made, uint64_t* under, uint64_t* back, uint64_t* noRoom, bool* broken);
void GpuPoolSpareTestUpCounts(uint64_t* taken, uint64_t* under, uint64_t* made, uint64_t* back);  // self-test only
void GpuPoolSpareTestUpAge(uint64_t ms);                  // self-test only
void GpuPoolSpareTestUpKeep(int hooked, uint32_t freeing);  // self-test only: UploadMemoryKeep's clean-up as if hooked; -1 real
void GpuPoolSpareTestUpMaking(bool making);              // self-test only: a pending upload spare as if being made
void GpuPoolSpareTestUpScreen(int64_t sinceMs, int keepSession);  // self-test only: loading screen up since (ms; 0 none; -1 real); keep 0/1/-1
uint64_t GpuPoolSpareTestUpScreenMade();                  // self-test only: pools made behind a loading screen
uint32_t GpuPoolSparePoolSizeFor(uint32_t defSize, uint32_t maxAlloc, uint32_t minSize);
uint64_t GpuPoolSpareUploadBytes();
uint64_t GpuPoolSpareUploadCap();
bool GpuPoolSpareTestDiscoverNonDeletingDtor(const GameModule& game, uint32_t* nonDelDtor, uint32_t* callSite);  // self-test only
void GpuPoolSpareTestNonDeletingDtor(void* allocator);                                                            // self-test only
void GpuPoolSpareTestSetNonDeletingDtor(void* origNonDelDtor, bool hooked);                                       // self-test only
void GpuPoolSpareTestUploadStreamAge(uint64_t ms);                                                                // self-test only
int GpuPoolSpareTestUploadReady(const void* allocator, uint32_t size);                                            // self-test only
void GpuPoolSpareTestUploadCounts(uint64_t* taken, uint64_t* made, uint64_t* under, uint64_t* back, uint64_t* hints);
int GpuPoolSpareTestReady(const void* allocator);  // self-test only: ready spares (nullptr = all)
int GpuPoolSpareTestReadySize(const void* allocator, uint32_t size);  // self-test only: ready spares of size
void GpuPoolSpareTestEnd();                      // self-test only
bool AllocatorTrimInfo(AllocatorTrimInfoOut* out);
const char* CmdPregrowSelfTest();                     // self-test of the pool handling and the gates (nullptr = ok)
const char* AllocatorTrimSelfTest();                  // self-test of the give-back (obtain between passes) and the latch
bool StreamChurnInfo(StreamChurnFixInfo* out);
void StreamChurnTestOriginals(void* removeAt0, void* shrink1, void* buddy, void* pool, void* grow);  // self-test only
void PhysicsFlushTestSetup(void* fakeOriginal, void* fakeQuery, void* fakeSim, const int32_t* fakeFlag);  // self-test only
void PhysicsFlushTestCall(uint8_t* evolution);                                                         // self-test only
void PhysicsStepTestSetup(void* fakeStep);                                                             // self-test only
void PhysicsStepTestCall(uint8_t* evolution, uint8_t block);                                           // self-test only
// instance_clear.cpp (InstanceClearReserve: clearing a big instanced mesh reserves its hide commands at once)
struct InstanceClearInfoOut {
    uint8_t *site, *reset, *resize;
    uint32_t cmdOff, renderOff, bufferOff, numOff;
    uint8_t countOff;
    uint32_t elemSize, alignment;
};
bool InstanceClearInfo(InstanceClearInfoOut* out);
void InstanceClearTestSetup(void* fakeReset, void* fakeResize);  // self-test only
void InstanceClearTestCall(uint8_t* cmdBuffer);                  // self-test only
uint8_t* NavmeshBuildNoBusyWaitSite();            // the flags byte (self-test)
uint8_t* CreatureAnimPreloadSite();                // the flag byte (self-test)
struct NpcPacingTestFakes {
    uint64_t (*clock)();
    bool (*player)(double*, double*, double*);
    int guards;  // -1 real, 0 fail, 1 pass
    void *run, *end, *findSession, *create, *generic, *weakGet, *chooseWriter;
    void* execIfSafe[3];
    void* dtor[3];
    size_t sizeOverride[3];
    uint32_t rootOffset, locationOffset;
    uint32_t hairActorWeak;  // PacingHairActor: the fake hair instance's component weak pointer (0 = keep the found one)
};
struct NpcPacingTestState {
    uint64_t S, E, frame;
    size_t fifo;
    int units;
    bool inFrame;
    int heldFrames;
};
void FadeInUnseenTestSlack(double seconds);  // self-test: the last two frames' time (< 0: the frame clock)
int FadeInUnseenTestTick(uint8_t* comp, int mode, double (*now)(), const uint8_t* (*staticMesh)());  // self-test: the after-tick step
bool NpcPacingFadeInfo(uint32_t offsets[5], void** staticClass);  // self-test: state, value, owner, actor's component, floor
void NpcPacingTestFade(const uint8_t* (*staticClass)());           // self-test: a fake owner class
void NpcPacingTestRendered(bool (*rendered)(const void* actor));   // self-test: fake "recently rendered" (nullptr = fakes never are)
void NpcPacingTestFadeValue(float (*fade)(const void* actor));   // self-test: fake spawn fade-in dither (nullptr = the real one)
void NpcPacingTestGameValue(float (*value)(const void* actor));  // self-test: fake own fade value of the due rule (nullptr = real)
float NpcPacingTestFadeHold(const void* actor, float* value, float floor, float rate, float dt);  // self-test (gate2 fade hold)
bool ShownHoldFind(uint32_t out[8]);      // self-test: applier RVA, state, value, rate, max, floor, owner, actor's component
void ShownHoldTestSetup(bool (*held)(uintptr_t), uint64_t (*now)(), int gt, int ms, int endTenths);  // self-test
float ShownHoldTestCall(uint8_t* comp, uint8_t* owner, float scale);  // self-test: what the applier would be handed
void ShownHoldTestCounts(uint64_t out[6]);  // self-test: opened, late, released by units / bound / clock, shown below
void ShownHoldTestQueued(bool (*queued)(uintptr_t));  // self-test: the actor still has queued units (AI-early count)
uint64_t ShownHoldTestAiEarly();          // self-test: fades that ended with the actor's units still queued
void ShownHoldTestDueCounts(uint64_t out[2]);  // self-test: due units run soft / now (zeroed)
int ShownHoldTestHold(uintptr_t comp, uintptr_t owner, bool touch);  // self-test (fix102): open / keep live a hold; slots held
float NpcPacingTestGatePeriodS();          // self-test (fix102 S2): the due spread's frame period now
void NpcPacingTestFrameEdge();            // self-test only: the frame-rate cap's sleep point (frame end / start) with no sleep
void NpcPacingTestSetup(const NpcPacingTestFakes& fakes);  // self-test only
NpcPacingTestState NpcPacingTestRead();                    // self-test only
uint32_t NpcPacingTestGameThread(uint32_t id);               // self-test: sets that thread id, returns the one it replaces
int NpcPacingActorLocationSelfTest(char* why, size_t cap);    // self-test: ActorLocation's class check against the old reads
// NpcDeferAnimInit (deferanim): the running unit runs distant and BEFORE this frame's post-actor tick (frame-start replay
// or pairing run), on the game thread; *actorKey = its actor (0 = unknown)
bool NpcPacingEarlyDistantUnit(uintptr_t* actorKey);
// ---- NpcDeferAnimInit (defer_anim_init.cpp; experimental, lab builds only, as NpcPacingEarlyDistantUnit) ----
bool InstallNpcDeferAnimInit(bool beforeGameCode, int mode);  // start-up only; then live
void SetNpcDeferAnimInit(int mode);                           // live: 0 pass-through, 1 reference pose at init, 2 + deferred layer links
void NpcDeferAnimInitPostActorTick();                         // NpcCreationPacing's post-actor-tick handler (game thread)
void NpcDeferAnimInitFrameStart();                            // NpcCreationPacing's frame start (safety net, counted)
void LogNpcDeferAnimInitStats();                              // one line when a counter changed
bool NpcDeferAnimInitDiscover(const GameModule& game, const char** missing, uint32_t out[11]);  // self-test
void DeferAnimTestBegin(const uint32_t offsets[11], bool (*eligible)(uintptr_t*), void (*evaluate)(uint8_t*), bool (*handle)(uint8_t*),
                        void (*origInitAnim)(uint8_t*, uint64_t), void (*origOverlay)(uint8_t*, void*, void*, uint64_t));
void DeferAnimTestEnd();
void DeferAnimTestMode(int mode);
void DeferAnimTestInitAnim(uint8_t* comp, uint64_t force);
void DeferAnimTestOverlay(uint8_t* inst, uint64_t defer);
size_t DeferAnimTestPending();
void DeferAnimTestCounts(uint64_t out[6]);
void SetRigImportTemplateGameThreadOnly(bool on);  // rig_import_template.cpp: imports off the game thread go to the game (NpcDeferAnimInit 2)
// ---- npcs/cloth_defer.cpp (ClothBuildDefer) ----
void* ClothDeferTestRecreate();                                           // self-test only: the detoured entry
void ClothDeferTestSetFakes(void* recreate, void* unregister, void* suspended);  // self-test only; this thread plays the game thread
void ClothDeferTestSetDistant(int mode, uint64_t frame);                  // self-test only: -1 = NpcCreationPacing decides, 0/1 forced
bool ClothDeferTestSites(void*** unregisterSlot, void** suspendedCall, void** enabledThunk);  // self-test only
void* ClothDeferTestUnregisterNext();                                     // self-test only: what OnUnregister's hook calls
void ClothDeferTestCallRecreate(uint8_t* component);                      // self-test only
void ClothDeferTestCallUnregister(uint8_t* component);                    // self-test only
bool ClothDeferTestCallSuspended(uint8_t* component);                     // self-test only
size_t ClothDeferTestPending();                                           // self-test only
bool ClothDeferTestBoundsSites(void** calcBounds, void** markTransform, void** clothVtable);  // self-test only
void ClothDeferTestSetBoundsFakes(void* calcBounds, void* markTransform);  // self-test only
struct HitchLedgerInfoOut {
    bool installed;
    uint8_t *tg, *syncCall, *sync, *grid;
    int64_t *psoTasks, *psoTime;
    uint8_t** psoSingleton;
    uint32_t psoFlag;
    uint32_t* gpu;
    void *tgHook, *syncHook, *gridHook;
    size_t recordSize;
};
bool HitchLedgerInfo(HitchLedgerInfoOut* out);
void HitchLedgerTestSetup(uint64_t (*clock)(), void* fakeTg, void* fakeSync, const wchar_t* path);  // self-test only
void HitchLedgerTestGridAdd(uint64_t us);          // self-test only: an OT grid change of this length
void HitchLedgerTestClose();                       // self-test only: closes the csv
bool FindFadeVtFlush(FadeVtFlushInfo* out);        // locate only (no patching); false = unavailable (logged)
void FadeVtFlushTestSetup(void** execSlot, void** execIfSafeSlot, void* origExec, void* origExecIfSafe, bool installed);  // self-test
void FadeVtFlushTestCall(void* delegateInstance, bool ifSafe);                                                         // self-test
uint32_t FadeVtFlushSkippedForTest();                                                                                  // self-test
bool EarlierDoorCheckSelfTest();
bool DrawBehindLoadingSelfTest(char* err, size_t n);         // self-test on a fake viewport field and transition (stream_behind_loading.cpp)
struct FrameFenceInfoOut {
    uint8_t *beginFrame, *threadFence, *recycle, *commandVtable, *rhiThreadFlag;
    uint32_t refCount;
    uint8_t completeShift;
};
bool FrameFenceInfo(FrameFenceInfoOut* out);
void FrameFenceTestFakes(void* fakeThreadFence, void* fakeRecycle);  // self-test only
uint8_t* ImmediateCommandListForTest();        // self-test: the list found (nullptr = none)
size_t ImmediateCommandListSitesForTest();     // self-test: engine calls that agree on it (4 in build 19115871)
void ImmediateCommandListOffsetsForTest(uint32_t* top, uint32_t* end);  // self-test: memory stack top / end (BeginFrame's, +0x98 / +0xA0)
void ImmediateCommandListTestSet(uint8_t* list);  // self-test: use this list (not checked yet)
bool GpuCrashReportTestRecord(void* device, uint64_t injectVa);  // self-test: the 0x8000 handler's report on a known (removed) device
bool CrashReportTestGpuRecord(const wchar_t* dir);  // self-test: a GPU crash record (0x8000) written to dir\OblivionPerfFix-crash.txt
bool GpuMemoryRecordTestInstall();         // self-test: the table only (no exe import patched)
void* GpuMemoryRecordTestWrap(void* realCreate);  // self-test: the GetProcAddress route's wrapper around realCreate
bool GpuMemoryRecordTestRoutes(uint8_t* exeBase, bool* delay, bool* gpa);  // self-test: both import slots found in the exe
int GpuMemoryRecordTestFind(const void* obj, uint64_t* va, uint64_t* size, char* name, size_t nameSize);  // 0 none, 1 alive, 2 freed
bool GpuMemoryRecordTestAttached();
void GpuMemoryRecordTestAdd(const void* obj, uint64_t va, uint64_t size, bool buffer, bool freeNow);  // a fake committed object
void GpuMemoryRecordTestBench(int n, double* createNs, double* releaseMissNs, double* releaseHitNs);  // bookkeeping ns per call
void GpuMemoryRecordTestReset();           // self-test: every patched slot back, the table empty
// ---- diagnostics/crash_report.cpp: CrashReport (crash record), HangReport (hang record), the event ring (pubdiag; S-076,
int CrashReportSelfTest(const wchar_t* dir);  // self-test only: returns the failures (lines in the log)
void MemoryReliefTestSharedGpu(GpuMemoryKind kind, int mode, bool wine, uint64_t ramMB, MemoryRelief* relief);  // self-test: the relief a detected kind gives
void* GpuCrashReportTestFind(const void* words, size_t count);  // self-test: the device found among words (AddRef'd)
VramReliefEvent MemoryReliefTestVramStep(bool reset, uint64_t vramMB, uint64_t budgetMB, bool enabled, MemoryRelief* relief);
void MemoryReliefTestAllowTranslate(bool allow);  // self-test: VramReliefPauseTranslate for the test state machine
bool MemoryReliefTestCommitStep(uint64_t commitRoomMB);  // self-test: one second of RAM/commit relief (the live state); commit relief on?
bool GpuCrashReportTestDred(void* device);                      // self-test: the DRED part of the report
UINT GpuPassMarkersTestEncode(uint64_t* out, size_t words, const char* name, bool marker);  // self-test: the PIX3 blob
bool GpuPassMarkersTestDiscover(const GameModule& game, uint32_t* emitRva, uint32_t* pushRva, uint32_t* popRva);  // self-test
int GpuPassMarkersTestHooks(int mode, void* fakePush, void* fakePop, void* list, const char* name);  // self-test: the hooks
// memory_monitor.cpp: the GPU crash report's parts that the self-test feeds with fakes
void GpuCrashReportTestBreadcrumbs(const void* headNode1);  // D3D12_AUTO_BREADCRUMB_NODE1 chain -> the per-queue lines
void GpuCrashReportTestContext();                           // the context lines (uptime, position, keys, process VRAM, ring)
int SaveThumbTestReadbackKeep();                         // self-test only: the keep with a fake read-back class; 0 = all passed
bool SaveThumbHdrInfo(uint8_t** readCall, void** toFColorSrgb);           // self-test: the HDR route's redirected read call and the quantiser (false: not installed)
int SaveThumbTestDeliverOrder(const bool* save, int n, int* order);  // self-test only: the helper's delivery order
void SaveDataBulkTestSetup(void* writerVtable, void* nameOrig, void* resizeTo);  // self-test only
void SaveDataBulkTestCall(void* obj, void* proxy, int mode);                       // self-test only
void* SaveDataBulkTestNameHook();                                                  // self-test only
bool SaveDataBulkTestBroken();                                                     // self-test only
uint8_t* SaveDataBulkTestSite();                                                   // self-test only
void SaveDataBulkTestPeek(uint64_t& objects, uint64_t& hits, size_t& sizes);     // self-test only
void SaveDataBulkTestNewSave();                                                    // self-test only
void SaveDataBulkTestTimers(bool on);                                              // self-test only: counting on / off
void SaveRefIdTestSetup(void* append, int mode);                       // self-test only
uint64_t SaveRefIdTestCall(void* saveLoad, uint32_t id, bool inSave);  // self-test only
void SaveRefIdTestNewSave();                                            // self-test only
void SaveBytesTestSetup(void* arrayOrig, void* getArchive, void* byteSerialize, bool bulk, int bulkRead = 0);  // self-test only
void SaveBytesTestCall(void* self, void* slot, void* value, bool inSave);                    // self-test only
bool SaveBytesSeekableTest(const void* archive);  // self-test only: Tell / Seek recognised as a plain position member
// ---- cloth_register.cpp (ClothRegisterLite; lab: ClothRegisterSkip, ClothRegisterVerify) ----
struct ClothRegisterStats {
    uint64_t registers, skipped, learning, kept, rebuiltAfterSkip, lateBuilds, fallbacks, readsSync, readsSuspended, readsEnabled;
    uint64_t liteBuilds, liteLearning, liteReplaced, liteFallbacks, rulesLeftOut;  // ClothRegisterLite
    uint64_t completed, completeFail, twins, verified, mismatches;              // identical completion / verify (clothfinish)
};
int ClothKeepTestLogic();                            // self-test: EquipRefreshKeepCloth decisions with fake components
// ---- menus/unfreeze_cloth_walk.cpp (UnfreezeClothSkip, dlgedge 2026-11-26; S-050) ----
struct UnfreezeClothTestFns {  // self-test fakes
    void *recreate, *getMesh, *makeWeak, *getWeak, *getLevels;
    uint32_t simOff, numOff, bitOff, actorsOff, ownedOff;
    uint8_t mask;
    void* weakExists = nullptr;  // bool(const uint64_t* weak): the object behind a weak pointer still exists (garbage or not)
    uint32_t worldOff = 0, sceneOff = 0, allowOff = 0, regFlagOff = 0;  // UnfreezeClothCarry's reads (0: no carry)
    const uint32_t* fades = nullptr;  // the fade-to-game count (a loading screen's end)
    uint32_t xfOff = 0, ownerOff = 0;  // ComponentToWorld; OwnerPrivate (0: the kept-owner leave-out is not tested)
    void* hasKept = nullptr;           // bool(): fake CreateAheadHasKept (null = the real one)
    void* isKept = nullptr;            // bool(const void* actor): fake CreateAheadIsKept
};
void UnfreezeClothTestCarry(int carry);
uint64_t UnfreezeClothTestMoved();     // pieces rebuilt because they moved or turned since their last set-up
uint64_t UnfreezeClothTestKeptLeft();  // pieces of CreateAhead's kept actors left out
void UnfreezeClothTestWalkCall(uint8_t* comp);
uint64_t UnfreezeClothTestCarried();
void UnfreezeClothTestSetup(const UnfreezeClothTestFns& f);
void UnfreezeClothTestReset();
void UnfreezeClothTestMode(int mode);
bool UnfreezeClothTestGate(uint8_t* world);
void UnfreezeClothTestRecreate(uint8_t* comp);
bool UnfreezeClothTestSeen();
int UnfreezeClothTestRegistry();
uint64_t UnfreezeClothTestFallbacks();
bool EquipRefreshKeepMeshOk(const uint8_t* cac);                  // fix102: the component's child still has its body-part mesh
uint64_t EquipRefreshKeepTestNoMesh();                            // self-test: pieces not kept for a lost mesh (since start)
uint32_t EquipRefreshKeepTestMeshOff();                           // self-test: the body-part mesh offset read from the refresh
bool EquipRefreshKeepTestInstall(const EquipOneSpawnSites& s, const char** why);  // self-test: the keep install's refusals
void* EquipRefreshKeepTestSwitchHook();                           // self-test
void* EquipRefreshKeepTestSwitchOrig(void* fake);                 // self-test
uint32_t EquipRefreshKeepTestViewOff();                           // self-test
uint32_t EquipRefreshKeepTestSkipOff();                           // self-test
bool EquipRefreshKeepInViewSwitch();                              // inside SwitchPOV on this thread (keep installed)
bool EquipRefreshPovHooked();                                     // SwitchPOV's entry hook installed
void EquipRefreshKeepTestScope(bool in);                          // self-test
void EquipRefreshKeepTestKept(const void* actor);                 // self-test: EquipRefreshKeepCloth's kept actor
void* EquipRefreshKeepTestVcallHook();                            // self-test
uint8_t* EquipRefreshKeepTestSwitchTrampoline();                  // self-test
void* EquipRefreshOneSpawnTestSetup(void* fakeSetClass, uint32_t classOff, uint32_t childOff, uint32_t tplOff);  // self-test
void* EquipRefreshOneSpawnTestHook();                             // self-test: the call-site hook
void ClothRegisterRefreshTestSetup(void* refresh);
void ClothKeepRecordTestSetup(void* getAsset, void* getPhys, uint32_t collOff);  // self-test only (EquipRefreshKeepCloth 2's record)   // self-test only
void ClothRegisterLiteTestSetup(void* addRules, void* ccEnable, void* ccUpdate);  // self-test only (after ClothRegisterTestSetup)
ClothRegisterStats GetClothRegisterStats();
void ClothRegisterTestSetup(void* recreate, void* execRecreate, void* execSuspended, void* execEnabled, void* requiresSync,
                            void* calcBounds, void* equip, void* clothVtable, uint32_t proxyOff, uint32_t registeredOff);  // self-test only
// ---- static_bodies.cpp (ParallelStaticBodies) ----
struct StaticBodiesInfoOut { uint8_t* call; uint8_t* create; uint32_t handleOff, staticOff; void* hook; int threads; };
bool ParallelStaticBodiesInfo(StaticBodiesInfoOut* out);
void ParallelStaticBodiesTestJitter(bool on);  // self-test only: helper threads yield at random points
void ParallelStaticBodiesTestHold(int ms);     // self-test only: helper threads sleep this long after each wake
void ParallelStaticBodiesTestSetup(void* fakeCreate, uint32_t handleOff, uint32_t staticOff, int threads, int minBodies);  // self-test only
// The game allocator's per-thread caches on our helper threads (ParallelStaticBodies and PhysicsFlushParallel).
struct HelperCachesInfoOut { uint8_t* setup; uint32_t* slot; int refs; };
bool HelperThreadCachesInfo(HelperCachesInfoOut* out);
void HelperThreadCachesTestSetup(void* fakeSetup, uint32_t* fakeSlot);  // self-test only
void* PipelinedSceneAddTestSetup(void* add, void* toSolver, const volatile uint8_t* flag, uint32_t solverOff, uint32_t lockOff,
                                 uint32_t collOff, int minBodies);  // self-test only: returns the stub for the inner call
void* PipelinedSceneAddTestHook();                                   // self-test only: the hook of the outer call
bool PipelinedSceneAddInfo(uint8_t** sites, uint32_t* offsets);  // sites: call A, AddActorsToScene, call B, AddActorToSolver, flag
bool PipelinedBodyCreationInfo(uint8_t** sites, uint32_t* offsets);  // sites: ExecuteWrite, lambda; offsets: flag off, bit
void PipelinedBodyCreationTestSetup(void* lambda, void* execWrite, uint32_t postOff, uint8_t postBit);  // self-test only
uint32_t StaticBodiesTestOpenClaimWord(std::atomic<uint64_t>& claimWord, int slices);                 // self-test
int StaticBodiesTestClaimSlice(std::atomic<uint64_t>& claimWord);                                     // self-test
int StaticBodiesTestClaimThrough(std::atomic<uint64_t>& claimWord, uint32_t expectedGen, uint32_t lastRequiredSlice);  // self-test
int StaticBodiesTestChunkEndSlice(int start, int n, int slices);                                      // self-test
void GpuSceneParallelUploadTestSetup(int32_t* volatile* slot);  // self-test only: a fake value pointer slot
int32_t* volatile* GpuSceneParallelUploadSlotForTest();         // self-test only
void FoliageDetailTrimTestSetup(void* minCvar);  // self-test only: fake console variables
long FoliageDetailTrimSets();                      // self-test only
bool FoliageDetailTrimNamesInGame();               // self-test: both names in the exe's .rdata
void VtStreamingUploadsTestSetup(int32_t* volatile* slot);  // self-test only: a fake value pointer slot
int32_t* volatile* VtStreamingUploadsSlotForTest();         // self-test only
void DirtyTreeTestSetup(void* insertLeaf, void* fbs, const int32_t* leafCap);                // self-test only
int32_t* DirtyTreeTestInsert(uint8_t* tree, int32_t* out, void* payload, const double* bounds);  // self-test only
int32_t DirtyTreeTestFbs(uint8_t* tree, const double* bounds, bool* addToLeaf);                  // self-test only
// ---- bulk_insert.cpp (BulkIndexInsert): batched dirty-tree inserts, FlushInternal beside FlushAsync ----
struct BulkTestStats { uint64_t passes, inserts, rebuilt, broken, fallback; };
BulkTestStats BulkIndexInsertTestStats();       // self-test
void BulkIndexInsertTestSetup(bool bulk, int minOps);  // self-test: DirtyTreeQuickInsert's sites are models (DirtyTreeTestSetup)
void BulkParallelTestSetup(void* fakeFlushInternal, uint32_t numOffset, const int32_t* cvar, bool on);  // self-test
void BulkTestFlushInternal(uint8_t* evolution);        // self-test: FlushInternal's detour
struct ShrinkTestInfo { bool installed; uint8_t* site; void* hook; void* real; };
ShrinkTestInfo BulkShrinkTestInfo();                    // self-test: PhysicsQueueShrinkOnce's call site and functions
void BulkShrinkTestSetup(void* fakeExtOriginal, void* fakeShrink, bool on);  // self-test: fakes for the catch-up and shrink
void BulkTestCatchUp(uint8_t* evolution, void** structure, uint8_t* queue);  // self-test: the catch-up's detour
// ---- destroy_batch.cpp (PhysicsDestroyBatch): the step's destruction of removed bodies, same physics state ----
void StreamGranTestSetup(void* gran, void* limit);  // self-test: fake console variables
void StreamBudgetTestSetup(void* slice, void* async);  // self-test: fake console variables
struct StreamHeavySkipTestStats {
    unsigned skipFrames, declinedInRow, declinedCap, declinedRepeat, noClockLogs, fromMedian, maxPerLevel, pendingSkips;
};
void StreamHeavySkipTestReset(int ms, int maxPerLevel);  // self-test: fresh state, key set
bool StreamHeavySkipTestCall(const void* level, const void* pending, bool timeLimit, bool loading, bool clockOk,
                             uint64_t frameStartUs, double elapsedMs);
void StreamHeavySkipTestFields(const StreamHeavySkipFields* f);  // self-test: the fields as if found (nullptr: none)
bool StreamHeavySkipTestReadWorld(const void* world, const void** pending, bool* timeLimit);  // self-test: the entry's world read
StreamHeavySkipTestStats StreamHeavySkipTestRead();
bool NavQueryPriorityNameInGame();               // self-test: the name found once in .rdata and referenced from code
void NavQueryPriorityTestSetup(void* fakeCvar);  // self-test: a fake console variable
unsigned NavQueryPrioritySets();                 // self-test
void PhysicsSubstepCapTestSetup(uint8_t* fakeArray, void* fakeFname, const wchar_t* fakeIni);  // self-test: fakes
unsigned PhysicsSubstepCapSets();                // self-test
bool PhysicsSubstepCapIniLines(const char* text);  // self-test: the Engine.ini check on a text
int NavQueryPriorityNameState();                 // self-test: 0 the name not checked yet, 1 found, 2 not (monitor thread checks it)
bool StreamOutEndPlaySliceTestDiscover(const GameModule& game, uint32_t rva[4], uint32_t* dataOff, uint32_t* numOff);
void StreamOutEndPlaySliceTestSetup(void* next, void* route, uint32_t dataOff, uint32_t numOff, int gran);
void StreamOutEndPlaySliceTestAge(double ms);           // self-test: the pending level's last call that much earlier
struct GcPassAfterBusyFakes {
    uint32_t slot, tslOff, flagOff;
    bool (*purgePending)();
    const double* deltaTime;
    const uint64_t* frameCounter;
    const int32_t* asyncVar;
    bool (**asyncFn)();
    uint64_t (*now)();
    bool (*frame)(uint64_t* elapsedUs, uint64_t* unitUs);
    bool (*menu)(int32_t* namedFreezes, int32_t* mode);
};
bool GcPassAfterBusyTestDiscover(const GameModule& game, uint32_t rva[7], uint32_t off[3]);  // self-test: on the mapped exe
bool GcPassAfterBusyTestFindOn(const GameModule& game);       // self-test: discovery on altered bytes
bool GcPassAfterBusyTestEntry(const uint8_t* entry);          // self-test: the entry check (game's prologue or a hook's jump)
const char* GcPassAfterBusyTestLayout(uint32_t full, uint32_t tsl, uint32_t slot, uint32_t flagCmp, uint32_t flagClear);  // nullptr = ok
bool GcPassAfterBusyTestCall(const uint8_t* site, const uint8_t* slot, uint8_t out[6]);  // self-test: the 6 bytes written
void GcPassAfterBusyTestSetup(const GcPassAfterBusyFakes& k);  // self-test: fakes, state and counters reset
void GcPassAfterBusyTestTeardown();                     // self-test: nothing installed, fakes cleared (after GcHoldRun)
void GcPassAfterBusyTestCounts(uint64_t out[16]);
bool GcPassAfterBusyTestPurgeDiscover(const GameModule& game, uint32_t outRvas[5]);  // self-test
bool GcPassAfterBusyTestPurgeSliceUnit();                                            // self-test
bool NavLinkFastTestCoordsDiscover(const GameModule& game, uint32_t outRvas[7]);     // self-test
bool IoCellFlushTestDiscover(const GameModule& game, uint32_t outRvas[7]);           // self-test
bool LumenRemoveFastTestParallelUnit();                    // self-test: parallel FastFusedLoopA & ConsolidateSort parity
bool LumenCardsNarrowTestLargeListUnit();                  // self-test: >65536 removed groups in ChangedGroups stays narrowed
bool IoCellFlushTestAuditUnit();                           // self-test: queued-before-active order, priority buckets, stall recovery
bool NpcPacingTestFlowSliceDiscover(const GameModule& game, uint32_t outRvas[3]);  // self-test: FlowSession native 3 ms slice discovery
bool NpcPacingTestFlowSliceUnit();                         // self-test: FlowSession anti-stacking + native 3 ms slice protocol
struct GcPrepAheadFakes {
    int32_t* num;
    uint64_t** data;
    int32_t* prepared;
    void* (*get)(const void* weakPtr);
    void (*prep)(void* level);
    const int32_t* softCount;
    const uint8_t* lowMemory;
    void* const* engine;
    uint32_t worldList, worldNum, ctxWorld, inTickOff;
    uint8_t inTickMask;
    uint64_t (*now)();
    bool (*frame)(uint64_t* elapsedUs, uint64_t* unitUs);
    bool (*menu)(int32_t* namedFreezes, int32_t* mode);
    bool (*tryLock)();  // the engine's GC lock without blocking (true = held by us)
    void (*unlock)();
};
bool GcPrepAheadTestDiscover(const GameModule& game, uint32_t rva[16], uint32_t off[5], const char** why);  // self-test: mapped exe
bool GcPrepAheadTestTryLock(void* const* singleton, void (*release)(), bool unlockAfter);  // self-test: the real TryGCLock on a fake lock object
bool GcPrepAheadTestFindOn(const GameModule& game);        // self-test: discovery on altered bytes
void GcPrepAheadTestSetup(const GcPrepAheadFakes& k);      // self-test: fakes, state and counters reset (installed)
void GcPrepAheadTestTeardown();
void GcPrepAheadTestCounts(uint64_t out[32]);
bool GcPrepAheadTestRemove(uint64_t key);                  // self-test: remove-by-value on the fake list
bool GcMarkPriorityTestFind(const GameModule& game, uint32_t rva[5]);  // self-test: lea x2, thunk x2, ProcessAsync (RVAs)
const char* GcMarkPriorityTestPatch(const GameModule& game);  // self-test: find + patch a fake module (nullptr = done)
void* GcMarkPriorityTestWrapper(int i);                        // self-test: Wrap<i>
void GcMarkPriorityTestSetup(void* orig0, void* orig1, int key);  // self-test: fake thunks, the level, counters reset
void GcMarkPriorityTestCounts(uint64_t out[3]);                // self-test: parts run, raised, raise failed
bool StartupBarFinishTestDiscover(const GameModule& game, uint32_t rva[5]);
void StartupBarFinishTestSetup(void* step, void* dtor, int mode, bool firstClosed);
bool StartupBarFinishTestFirstClosed();
bool TopicSortTestDiscover(const GameModule& game, uint32_t rva[5], int32_t* listOffset);
bool TopicSortTestInstall(const GameModule& game, int mode);  // self-test: patches the mapped exe's entry
void TopicSortTestMode(int mode);
bool TopicSortTestSort(void* list, int (*cmp)(const char*, const char*));  // our sort alone on a fake list
bool FormCastCacheTestInstall(const GameModule& game, int mode, uint32_t* fnRva, uint32_t* slotRva);  // self-test: patches the mapped exe
void FormCastCacheTestMode(int mode);
void FormCastCacheTestCompare(uint64_t* compared, uint64_t* mismatch);
bool FormCastCacheTestCacheable(const void* vptr);
void FormCastCacheTestCounts(uint64_t* hits, uint64_t* firsts, uint64_t* uncacheable);
bool OwnerScanHintInstalled();
bool OwnerScanHintTestDiscover(const GameModule& game, uint32_t rva[3]);
bool OwnerScanHintTestInstall(const GameModule& game, int mode, void** site);
uint8_t* OwnerScanHintTestOrig(uint8_t* info);
void OwnerScanHintTestReset(int mode);
void OwnerScanHintTestCounts(uint64_t* hits, uint64_t* misses, uint64_t* compared, uint64_t* mismatch);
bool OwnerScanHintTestOpen();
void OwnerScanHintTestAge(int64_t ticks);
bool ResetLoadersNoFlushTestDiscover(const GameModule& game, uint32_t rva[5], uint32_t* linkerOff);
void ResetLoadersNoFlushTestSetup(void* game, void* getPackage, void* findLinker, void* isAsyncPtr, bool on);
void ResetLoadersNoFlushTestCounts(uint64_t* calls, uint64_t* skipped, uint64_t* linker);
int PairReleaseOnceTestInstall(); // self-test: the fix's writes and stubs on the mapped exe; 0 = passed
int WaterInfoSkipTestLogic();                        // self-test: 0 = all checks passed
const char* WaterInfoSkipTestPins(const GameModule& game, uint8_t* fn);  // self-test: nullptr = every layout read matches
int WaterSpreadTestLocalTess(const GameModule& game);  // self-test: bEnableLocalOnlyTessellation's offset as read from the code (0 = none)
int WaterSpreadTestCrossingBits();                  // self-test: failed checks of WaterSpreadTestLogic's cases 21-26 (0 = none)
int WaterSpreadTestDiscover(const GameModule& game, uint32_t* flag, uint32_t* tex, uint32_t* extents, uint32_t* groundZ);  // self-test
int WaterSpreadTestLogic();                                                           // self-test: 0 = all checks passed
int MenuInputContextCacheTestLogic();            // self-test: 0 = all checks passed
int MenuLoadKeepTestLogic();                     // self-test: class names, root / cluster / cap / unroot logic with a fake GUObjectArray
int MapMarkerCountTestSteps();                   // self-test on fake worlds (0 = passed)
int MapColdTestLogic();                          // self-test: the three levers on fakes (0 = passed)
const char* MapIconAheadTestFind(const GameModule& game, uint8_t** create, uint8_t** take);  // self-test
int MapIconKeepTestLogic();                       // self-test: keep / hand-out / drop on fakes (0 = passed)
int MapIconKeepPropCacheTest();                   // self-test (mapbuild13 L2): the property-offset cache on fake keys (0 = passed)
const char* MapIconKeepTestFind(const GameModule& game, uint8_t** rename, uint8_t** site, uint8_t** destructRet);  // self-test
const char* MapIconKeepTestSlateFind(const GameModule& game, int* gc, int* sync, int* rebuilt, int* destruct, int* wobj);  // self-test
uint8_t* MapIconKeepTestAddFind(const GameModule& game, uint8_t* createSite, int* canvasOff);  // self-test
struct MapSpreadFound {
    int tableCounts[3];
    uint8_t* loop, *clear, *size, *hover, *copy, *rehash, *free, *thunkReturn, *filterTable, *iconTable;
    uint32_t peSlot;
    uint8_t* mapTable;       // {name, exec thunk} pairs of the map widget class
    bool mapAudited;         // the map widget's table is the audited one (only its icon natives are wrapped; mapshrink)
    bool wrapped[3][256];    // per table (map widget, icon filter, icon), per entry: gets a notification stub
    int codeSites, inlinePatches;   // code sites written at install (inline E9 entries + call sites; mapfix: 11 / 9)
    uint8_t* inlineAt[16];          // where the inline E9 patches go (none at UpdateOrCreateMapIcons' exec thunk: mapfix)
    uint8_t* iconsThunk;            // UpdateOrCreateMapIcons' exec thunk (from the native table)
};
const char* MapSpreadTestDiscover(const GameModule& game, MapSpreadFound* out);  // self-test: nullptr = every site found (no writes)
int MapSpreadTestLogic();                                                        // self-test: 0 = all checks passed
int MapSpreadCarryTestLogic();                                                   // self-test: MapOpenSplitIcons, 0 = all checks passed
int MapSpreadTestFinderRule(const GameModule& game);
bool MapSpreadTestHitFns(const GameModule& game, uint32_t rva[3]);  // self-test: the hover finder's helper and its three calls
void MapSpreadTestBegin(void (*built)(int entries));  // self-test seam for the pacing simulator: a fake map widget and its lists
void MapSpreadTestList(int entries);
void MapSpreadTestClear();
void MapSpreadTestReader(int id);
int MapSpreadTestPending();
void MapSpreadTestEnd();
int GpuMenuShotSpareTestLogic();                             // self-test: rooting, liveness, hand-out and make rules on a fake GUObjectArray
int GpuMenuShotDeliveryTest();                  // self-test: the service's picture on a made-up service; a bit per failed case
int GpuMenuShotUpScreenTest();                  // self-test (spareup2 review S3-4): the behind-the-screen upload pool decision; a bit per case
int MenuOldHintTestSteps();                      // self-test: MenuOldHintDrop on a fake menu; 0 = all passed
int MenuUnusedPageTestSteps();                   // self-test: MenuUnusedPageDrop on a fake menu; 0 = all passed
int MenuPrebuildTestSteps();                     // self-test: the loading-screen state machine with fakes; 0 = all passed
void MenuPrebuildTestShellSeen(void* shell);     // self-test: the answer (nullptr: the real one)
int MenuHintAheadTestSteps();                    // self-test: MenuHintAhead's schedule and hand-out with fakes; 0 = all passed
const char* MapPageSlateDiscover(const GameModule& game, uint8_t** tail, int* sync, int* rebuilt, int* release, int* wobj);  // self-test
int MapPageSlateMyOff(const GameModule& game, int gc);  // self-test: UWidget::MyWidget from GetCachedWidget (-1: not confirmed)
int MapPageSlateTestSteps();                     // self-test: MapPageSlateAhead's selection, held calls, replay order, release; 0 = all passed
int MapPageAheadTestSteps();                     // self-test: bind hold, fresh image, idle rule, map hand-out with fakes; 0 = all passed
int MenuPageAheadTestSteps();                    // self-test: the schedule and the hand-out rules with fakes; 0 = all passed
size_t MenuGpuWarmTestBuildStub(uint8_t* out, volatile uint64_t* counter, const uint8_t* moved, size_t movedLen, const void* resume);
bool MenuGpuWarmTestPatch(uint8_t* fn, size_t patchLen, const uint8_t* moved, size_t movedLen, const void* resume,
                          volatile uint64_t* counter, uint8_t* stubMem);
void MenuGpuWarmTestSetup(void* fakeCvar);      // self-test: a fake IConsoleVariable, the state machine reset
void MenuGpuWarmTestStep(int64_t nowUs, int state, int named, const uint64_t* sig, uint64_t input, uint32_t boxOpens, float gpuMs,
                         int key, uint32_t mask);
// self-test: fn != null patches fn's 7-byte entry with the input stub (close name closeName) and returns the stub's size;
// fn == null reads the stub's press and input counters
size_t MenuGpuWarmTestPressPatch(uint8_t* fn, uint8_t* stubMem, uint64_t closeName, uint64_t* press, uint64_t* input);
uint8_t* MenuGpuWarmTestFindActionEvent(const GameModule& game);
void MenuGpuWarmTestFindHandlers(const GameModule& game, uint8_t** exitH, uint8_t** bookH);
uint64_t MenuGpuWarmTestRests();
bool MenuGpuWarmTestWarm();
void MenuGpuWarmTestCounts(uint64_t* closes, uint64_t* warmed, uint64_t* gated, uint64_t* aborted, uint64_t* leftAlone);
void MenuGpuWarmTestReset();
void GpuMenuShotTestReference(const uint32_t* r10, int32_t w, int32_t h, const uint32_t* lut, uint32_t* out);  // self-test (lut: 3072 + 256 entries)
size_t GpuMenuShotShaderSize();
const unsigned char* GpuMenuShotShaderBlob(size_t* size);  // self-test: the compiled compute shader (DXBC with its root signature)
int RepathDeferTestDiscover(const GameModule& game, uint32_t* rva, const char** why);  // self-test: 1 = found (ResizeGrow's RVA)
int RepathDeferTestKey(int which);     // self-test: the tolerant key (1 = as expected)
int RepathDeferTestQueue(int which);   // self-test: a request taken out of / put back into a fake RepathRequests (1 = as expected)
int RepathDeferTestResume(int which);  // self-test: the deferred batch at later TickActors on fakes (1 = as expected)
int RepathDeferTestHandBack(int which);  // self-test: S-067 hand-back to RepathParallel and the offered-path cover (1 = as expected)
int RepathDeferTestBurst(int which);     // self-test: S-067 five-search burst through DeferStart's grace / hand-back / take-out (1 = as expected)
int RepathDeferTestBeside();         // self-test: S-067 TickHook path: RepathParallel's batch beside an offer-only deferred batch (1 = as expected)
int RepathParallelTestDiscover(const GameModule& game, uint32_t* rvas, const char** why);  // self-test: 1 = found (21 RVAs)
bool RepathParallelTestKey();    // self-test: the input key on fake queries
bool RepathParallelTestHooks();  // self-test: the nav-edit counter and the link recorder with fake originals
int RepathParallelTestLinkServe(int which);  // self-test: serve / decline of a search that asked custom links (1 = as expected)
int RepathEarlyTestDiscover(const GameModule& game, uint32_t* rvas, const char** why);  // self-test: 1 = found (5 RVAs)
bool RepathEarlyTestCopies();         // self-test: the early filter / link filter copies (abort, drop, keys)
int RepathEarlyTestServe(int which);  // self-test: serve / decline of an early search (1 = as expected)
int RepathEarlyTestFence(int which);  // self-test: a navmesh writer's fence on an early batch (1 = as expected)
int RepathEarlyTestTick(int which);     // self-test: TickActor stops what it cannot serve before it waits (1 = as expected)
int RepathEarlyTestCovers(int which);   // self-test: EarlyCovers (1 = as expected)
int RepathEarlyTestWriters(int which);  // self-test: ReplaceAreaInTileBounds counter, a writer at the publish (1 = as expected)
int LumenNarrowTestDiscover(const GameModule& game, uint32_t* rvas, uint32_t* offs);  // self-test: 1 = found (no writes)
int LumenNarrowTestMismatch(const GameModule& game);  // self-test: on a private copy; 0 = passed
int LumenNarrowTestStub();                            // self-test: the stub executed; 0 = passed
int LumenNarrowTestLogic();                           // self-test: the decision with fakes; 0 = passed
int LumenNarrowTestUnwind(const GameModule& game);    // self-test: the stubs' unwind data, walked; 0 = passed
int LumenNarrowTestResetSite(const GameModule& game, uint32_t* foundRva);  // self-test: the lists' reset, refusal and patch on a copy; 0 = passed
int LumenScanCullTestDiscover(const GameModule& game, uint32_t rva[4], uint32_t* pgOff, uint32_t* viewSpecOff);  // self-test: 1 = found (no writes)
bool LumenScanCullTestInit(void* body, uint32_t pgOff, uint32_t listOff, uint32_t viewSpecOff);  // self-test: state with the given body, no patch
void LumenScanCullTestLegacyGap(bool on);  // self-test: the first version's mode handling (review finding 1)
void LumenScanCullTestMode(int mode);
void LumenScanCullTestCounts(uint64_t* scanned, uint64_t* skipped, uint64_t* verified, uint64_t* mismatches);
void LumenScanCullTestDone();
uint8_t* LumenScanCullTestStub(const void* prep, const void* original, const void* post);
void LumenScanCullTestFreeStub(uint8_t* mem);
bool LumenRemoveFastTestDiscover(const GameModule& game, uint32_t rvas[13], const char** why);
void LumenRemoveFastTestSort(void* data, int32_t num, uint8_t predVal, void* predPtr, void* stockFn);
void LumenRemoveFastTestConsolidate(void* alloc, void* resizeToFn, void* stockFn);
uint8_t LumenRemoveFastTestUpload(const void* lsd, void* ub, const int32_t* begin, const int32_t* end);
int32_t* LumenRemoveFastTestLoopB(void* scene, int32_t* cur, int32_t* end);
uint8_t LumenRemoveFastTestFusedLoopA(void* scene, void* groupsToRemoveArr, void* reserveFn, void* hfRemoveFn,
                                      void* pendingGrowFn, void* changedGrowFn, void* changedBitsAddFn);
void LumenRemoveFastTestPendingResize(void* arr, int32_t req, bool keepOn, void* stockFn);
void LumenRemoveFastTestChangedResize(void* arr, int32_t req, bool keepOn, void* stockFn);
void LumenRemoveFastTestLoopAInsert(void* hash, uint8_t dist, void* hash2, uint32_t slot, int32_t key1, int32_t key2, uint8_t flag,
                                    void* origInsert, void* rehashFn, void* reserveFn);
int LumenRemoveFastTestAdapters();
bool LumenAddFastTestDiscover(const GameModule& game, uint32_t rvas[10], const char** why);
uint8_t LumenAddFastTestIsm(void* scene, void* primInfo, const void* proxy, int32_t numInstances,
                            const void* instDataPlus8, void* primIdxGrowFn, void* elemGrowFn,
                            void* bitAddUninitFn, void* bitSetRangeFn, void* freeFn,
                            void* changedGrowFn, void* consolidateFn, bool forceSse2);
int32_t LumenAddFastTestSpanAlloc(void* spanAlloc, int32_t num, void* consolidateFn, void* fallbackFn);
int LumenAddFastTestAdapter();
bool AsyncWorkNoBusyWaitTestDiscover(const GameModule& game, uint32_t rvas[5], const char** why);
int AsyncWorkNoBusyWaitTestUnit();
bool PsoTaskNoBusyWaitTestDiscover(const GameModule& game, uint32_t rvas[4], const char** why);
int PsoTaskNoBusyWaitTestUnit();
struct DxrAltarPutBackInfo {
    uint32_t dxrColVtableRva = 0;
    uint32_t altarBusyWaitCallRva = 0;
    uint32_t busyWaitInternalRva = 0;
    uint32_t busyWaitTlsIncRva = 0;
    uint32_t exeTlsIndexRva = 0;
    uint32_t busyWaitDepthTlsOff = 0;
    uint32_t enqueueRva = 0;
    uint32_t dequeueSiteRvas[4] = {};
};
bool DxrAltarPutBackTestDiscover(const GameModule& game, DxrAltarPutBackInfo* out, const char** why);
uint8_t* DxrAltarPutBackTestCreateStub(uint64_t* encodedTagOut);
void DxrAltarPutBackTestDestroyStub(uint8_t* mem);
void DxrAltarPutBackTestSetState(const uint32_t* mockDepthPtr, uint32_t altarWaitDepth);
uint64_t DxrAltarPutBackTestPutBackCount();
uint64_t DxrAltarPutBackTestTagAndScopeUnit();
const uint8_t* DxrAltarPutBackTestInstalledStub(uint8_t** scopeTrampOut);
void BufferFloorTestKeys(int instanceKey, int sceneKey, double budgetMB, double usedMB);             // self-test: keys and a fake budget
void BufferFloorTestVram(double budgetMB, double usedMB);                                           // self-test: a later fake sample
int BodySpreadTestDiscover(const GameModule& game, uint32_t* arr, uint32_t* handle, uint32_t* weak);  // self-test: 1 = found
int BodySpreadTestLogic();                                                                           // self-test: 0 = passed
struct BodySpreadPartitionBatchIn { uint32_t id; uint64_t frame; size_t totalBodies; size_t next; bool dead; };
struct BodySpreadPartitionOut {
    std::vector<uint32_t> order;
    std::vector<size_t> nexts;
    std::vector<size_t> sizes;
    std::vector<uint32_t> weakCalls;
    uint64_t oldest = 0;
    size_t deadBodies = 0;
    bool fellBack = false;
    bool intact = false;
};
void BodySpreadTestPartition(const std::vector<BodySpreadPartitionBatchIn>& in, uint64_t curFrame, int failAlloc,
                             BodySpreadPartitionOut* out);  // self-test
int BodySpreadTestDrainQuotaOrder();                        // self-test: 0 = passed
bool PhysicsDestroyBatchTestSites(const GameModule& game);  // self-test
const char* PhysicsDestroyBatchTestRun(int mode, int n, int gcNum, int cuNum);  // self-test: the wrapper with fakes
const char* PhysicsDestroyBatchTestConcurrent(int callers, int rounds, int n);    // self-test: concurrent solvers
const char* PhysicsDestroyBatchTestPaths();  // self-test: inline paths, no helper, sleeping helper, stall guard
// ---- npc_bodies.cpp (NpcBodiesOneLock): a character's physics bodies and constraints under one hold of the scene lock ----
void NpcBodiesTestSetup(void* fakeIpa, uint32_t solverOff, uint32_t lockOff);  // self-test
void* NpcBodiesTestHook();
bool NpcBodiesTestFind(void** site, void** fn, uint32_t* solverOff, uint32_t* lockOff);
// ---- rig_setup.cpp (RigVmHashMemo, RigLogicMapCache): identical shortcuts in an NPC's Control Rig set-up ----
uint8_t* RigSetupTestSites(int which);  // self-test: 0 = ComputeVMHash
struct RigSetupTestFns {
    void *vmOrig, *staticClass, *memoryHash, *fnameCtor, *nameHash, *resizeTo, *grow32, *grow16, *empty16, *free;
    void* mapOrig[4];  // joints, controls, morph targets, mask multipliers
};
void RigSetupTestSetup(const RigSetupTestFns& f);  // also clears both caches
void* RigSetupTestNameHook();                      // the FName capture hook the fake map functions call
uint32_t RigSetupTestVm(const void* vm);
void RigSetupTestMap(int kind, void* data, void* hierarchy);
void RigSetupTestCounts(uint64_t* out);  // 23 counters, see rig_setup.cpp
int RigSetupTestReaderClasses(int state);  // reader classes in a state (1 usable, 0 unchecked, -1 refused)
bool RigSetupTestUnwrapShape(const uint8_t* fn);  // the IDNAReader::Unwrap code-shape check
// ---- render/df_atlas_keep.cpp (DfAtlasKeep, dfatlas 2026-11-26; S-001): the distance-field brick atlas is not re-created smaller ----
struct DfSceneKeepTestFakes {
    void* dfob; void* ppu; void* emplace; void* resize; void* resizeAlloc; void* loading;
    void* camPos;          // bool (*)(void* scene, double*, double*, double*); null = the render-thread camera read
    void* rendererSlot;    // the slot the call's stub writes (the scene renderer), for the camera read
    uint32_t setOff, idxOff, proxyOff, radiusOff, mapOff, elemSize, sceneOff, viewsOff, locOff, originOff;
    int bufKey, mapKey, spreadKey, budget, nearM;
    double settleMs;
};
bool DfSceneKeepTestDiscover(const GameModule& game, uint32_t rva[9], uint32_t off[12]);
void DfSceneKeepTestSetup(const DfSceneKeepTestFakes& t);
void DfSceneKeepTestKeys(int bufKey, int mapKey, int spreadKey);
void* DfSceneKeepTestResize(int site, void* graph, void* ext, uint32_t bytes, const wchar_t* name);
bool DfSceneKeepTestCamera(void* scene, double* x, double* y, double* z);
void DfSceneKeepTestCounts(uint64_t c[8]);  // spread updates, held, through after 3, over 1024, most holds, near kept, older over budget, reserves
int DfAtlasKeepTestLogic();  // self-test: the hook with fakes; 0 = pass
// ---- rt_scene_keep.cpp (RtSceneBufferKeep): the ray tracing scene's TLAS buffer is not re-created smaller ----
// self-test only: one SceneBuffer creation through the hook with a fake RHI (loading forced to `loading`); returns the size the
// fake create was given and copies the desc it saw into seen[3] (size, stride, usage); -1 not installed
int64_t RtSceneTestGrowCreate(uint32_t size, uint32_t stride, uint32_t usage, int loading, uint32_t* seen);
void RtSceneTestGrowReset();  // self-test only: forget the session's peak / last sizes
// ---- memory/load_peak_drain.cpp (LoadPeakDrain: the engine's emptied upload pages / pools go back sooner behind the screen) ----
bool LoadPeakDrainTestPatched();  // self-test
// ---- memory/upload_page_ahead.cpp (UploadPagePreGrow; S-083) ----
void LoadStagingRamTestOrig(void* orig);  // self-test
void* LoadStagingRamTestHook();           // self-test
bool StagingTestPartition();  // self-test: the set + partition on a fake list
bool StagingTestProbe();      // self-test: the probe on a fake pool (hide above the floor with a free video-memory page, fences restored)
uint32_t UploadPageAheadTestFenceOff();  // self-test
bool UploadPageAheadTestPatched();
void UploadPageAheadTestSetup(void* request, void* ret, uint32_t csOff);
uint32_t UploadPageAheadTestWork();
void UploadPageAheadTestFloor(int kept, int minPages);  // self-test: UploadMemoryKeep's floor as if set
void UploadPageAheadTestCounts(uint64_t* served, uint64_t* created, uint64_t* made, int* bursts, bool* broken);
void UploadPageAheadTestAge(uint64_t ms);
int RtSceneKeepTestDecide(uint64_t need, uint64_t size);  // self-test only: 1 keep, 0 re-create, -1 not installed
bool RtSceneKeepTestPatched();                    // self-test only
// ---- physics_push.cpp (PhysicsPushParallel, PhysicsPushParallel): batch creation and parallel shape set-up of new statics ----
struct PhysicsPushInfoOut {
    uint8_t *pushCall, *createCall, *viewsCall, *snfdCall, *uwsCall;
    void *forEach, *create, *views, *snfd, *spt, *grow, *free, *uws;
    uint32_t offsets[8];  // buckets, numBuckets, frame, ignore, type, particles, rewind, evolution
};
bool PhysicsPushInfo(PhysicsPushInfoOut* out);
struct PhysicsPushTestFns { void *forEach, *create, *views, *snfd, *spt, *grow, *free, *uws, *jobUws; };
struct PhysicsPushTestHooks { void *forEach, *create, *views, *snfd, *uws; };
PhysicsPushTestHooks PhysicsPushTestSetup(const PhysicsPushTestFns& fns, int threads, int minParallel);  // self-test only
void PhysicsPushTestHold(int ms);  // self-test only: helper threads sleep this long after each wake
void PhysicsPushTestMode(int mode, bool jitter
);      // self-test only
uint64_t PhysicsPushTestAnomalies();                                    // self-test only
// ---- UE 5.3 / Altar engine fixes (Nanite RT, VT file cache, legacy FaceGen) ----
bool NaniteRtFixesTestDiscover(const GameModule& game, uint32_t rva[4], const char** why);
bool VtFileCacheTestDiscover(const GameModule& game, uint32_t rva[2], const char** why);
bool LegacyFaceGenTestDiscover(const GameModule& game, uint32_t rva[3], int reads[2], const char** why);
int LegacyFaceGenTestUnit();
// ---- physics/physics_predrain.cpp (PhysicsPreSwapDrain) ----
struct PhysicsPreDrainInfoOut {
    uint8_t* waitFn = nullptr;
    uint8_t* pendingCacheRemove = nullptr;
    uint8_t* pendingCacheIndexGrow = nullptr;
    uint32_t pendingIndicesOff = 0;
    uint32_t cacheIndexOff = 0;
    uint32_t cacheMapOff = 0;
    uint32_t asyncTaskOff = 0;
    uint32_t asyncLockedOff = 0;
    uint32_t builderReadyOff = 0;
};
bool PhysicsPreDrainTestDiscover(const GameModule& game, PhysicsPreDrainInfoOut* out, const char** why);
const uint8_t* PhysicsPreDrainTestTrampolineCookie();
int PhysicsPreDrainTestUnit();
// ---- streaming/vt_locked_io_priority.cpp (VtLockedIoPriority) ----
struct VtLockedIoInfoOut {
    uint32_t vtHighPagePriRva = 0, ioBufferMemoryRva = 0, ioDecompWorkersRva = 0;
    uint32_t leaveCsCallRva = 0, setupCall1Rva = 0, setupCall2Rva = 0, setupFnRva = 0;
    uint32_t getTaskGraphRva = 0, useHiPriThreadsRva = 0;
    uint32_t csOff = 0, headOff = 0, tailOff = 0;
    uint32_t scatterInlineOff = 0, scatterHeapOff = 0, scatterNumOff = 0, scatterSizeOff = 0;
    uint32_t blockCancelledOff = 0, blockFailedOff = 0, reqPriOff = 0;
    uint32_t taskThreadOff = 0, taskPrereqCountOff = 0, taskBlockOff = 0, taskLockedOff = 0;
};
bool VtLockedIoTestDiscover(const GameModule& game, VtLockedIoInfoOut* out, const char** why);
int VtLockedIoTestUnit();
// ---- guards/flow_session_guard.cpp (FlowSessionGuard) ----
void* FlowSessionGuardTestFind(uint8_t* sessionMap, int32_t key);
uint8_t FlowSessionGuardTestIsOpen(void* manager, int32_t key);
uint8_t FlowSessionGuardTestCancel(void* manager, int32_t key);
void FlowSessionGuardTestDrain(void* manager, int32_t key, void (*fakeOrigDrain)(void*, int32_t));
void FlowSessionGuardTestDestroyAndRemove(uint8_t* sessionMap, int32_t key, void (*fakeTmapRemove)(uint8_t*, int32_t));
uint8_t FlowSessionGuardTestRunPinned(void* manager, int32_t key, uint8_t (*fakeRun)(void*, int32_t));
void* FlowSessionGuardTestStdMapFind(void* map, void* outIter, const void* keyStr,
                                     void* (*fakeOrigFind)(void*, void*, const void*));
void* FlowSessionGuardTestStdMapEraseIter(void* map, void* node,
                                          void* (*fakeOrigFind)(void*, void*, const void*),
                                          void* (*fakeOrigErase)(void*, void*));
void* FlowSessionGuardTestStdMapEqRange(void* map, void* outPair, const void* keyStr);
uint64_t FlowSessionGuardTestStdMapEraseRange(void* map, void* pair,
                                              void* (*fakeOrigEqRange)(void*, void*, const void*),
                                              uint64_t (*fakeOrigEraseRange)(void*, void*));
// ---- npcs/preload_complete_fast.cpp (PreloadCompleteFast) ----
uint8_t PreloadCompleteFastTestProbe(const uint8_t* set, const void* obj);
void PreloadCompleteFastTestResolve(uint8_t* request, void* loadedObjectsArray,
                                    void* (*fakeSoftGet)(void*), int32_t (*fakeArrayAdd)(void*, void* const*));
// ---- render/vt_gather_parallel.cpp (VtGatherParallel) ----
struct VtGatherParallelInfoOut {
    uint32_t numFeedbackPatchRva = 0, numFeedbackSlotRva = 0;
    uint32_t numGatherPatchRva = 0, numGatherSlotRva = 0;
    uint32_t parallelFeedbackPatchRva = 0, parallelFeedbackSlotRva = 0;
    uint32_t fbTaskPriRva = 0, fbWaitThreadRva = 0, gaTaskPriRva = 0;
};
bool VtGatherParallelTestDiscover(const GameModule& game, VtGatherParallelInfoOut* out, const char** why);
int VtGatherParallelTestUnit();
// ---- streaming/nav_layers_fast.cpp (NavLayersFast) ----
uint16_t NavLayersFastRunDirect(void* regs, intptr_t nregs, int32_t walkableHeight);
bool NavLayersFastInfo(uint8_t** siteOut, uint8_t** stubOut);
// ---- npcs/pairing_sync_fast.cpp (PairingSyncFast) ----
void* PairingSyncFastTestCreate(const wchar_t* name, uint32_t maxLocks);
bool PairingSyncFastTestInfo(uint8_t** sitesOut);
// ---- physics/tick_prefetch.cpp (TickQueuePrefetch) ----
void TickQueuePrefetchRunDirect(const void* level);
bool TickQueuePrefetchInfo(uint8_t** callSiteOut, uint8_t** origOut);
// ---- physics/chaos_push_keep.cpp (ChaosPushKeep) ----
struct ChaosPushKeepStats {
    uint64_t kept = 0;
    uint64_t shrunkCap = 0;
    uint64_t shrunkIdle = 0;
    uint64_t shrunkRelief = 0;
    uint64_t estSavedBytes = 0;
};
struct ChaosPushKeepTestFakes {
    uint64_t (*nowMs)() = nullptr;
    void (*pureShrink[10])(void* arr) = {};
    void (*removeAt40)(void* arr, int32_t idx, int32_t cnt, uint8_t allowShrink) = nullptr;
    void (*setNum60)(void* arr, int32_t newNum, uint8_t allowShrink) = nullptr;
    void (*removeAt140)(void* arr, int32_t idx, int32_t cnt, uint8_t allowShrink) = nullptr;
    void (*setNumShapes)(uint8_t* pushData, int32_t numShapes) = nullptr;
};
bool ChaosPushKeepInstalledInfo(uint8_t** stubOut, size_t* stubSizeOut);
ChaosPushKeepStats ChaosPushKeepGetStats();
void ChaosPushKeepTestReset(const ChaosPushKeepTestFakes* fakes);
void ChaosPushKeepTestCallPureShrink(size_t slot, void* arr);
void ChaosPushKeepTestCallRemoveAt(size_t slot, void* arr, int32_t idx, int32_t cnt, uint8_t allowShrink);
void ChaosPushKeepTestCallSetNum60(void* arr, int32_t newNum, uint8_t allowShrink);
void ChaosPushKeepTestCallSetNumShapes(uint8_t* pushData, int32_t numShapes);
// ---- render/pso_first_bind_warm.cpp (PsoFirstBindWarm) ----
struct PsoFirstBindWarmStats {
    uint64_t enqueued = 0;
    uint64_t warmed = 0;
    uint64_t droppedFull = 0;
    uint64_t errors = 0;
    uint64_t dxgiAborts = 0;
    uint64_t totalUs = 0;
    uint64_t maxUs = 0;
    uint64_t ge1ms = 0;
    uint64_t drained = 0;
    uint64_t deviceChanges = 0;
    uint64_t idleReleases = 0;
    bool installed = false;
    bool disabled = false;
};
bool PsoFirstBindWarmTestDiscover(const GameModule& game, uint32_t outSiteRvas[6], const char** why);
void PsoFirstBindWarmTestReset(bool enableForTest, uint32_t idleReleaseMs = 5000);
void PsoFirstBindWarmTestSetHold(bool hold);
void PsoFirstBindWarmTestSetVerifier(int (*verifyDev)(void* dev, char* modOut, size_t modCap),
                                     int (*verifyList)(void* list, char* modOut, size_t modCap));
void PsoFirstBindWarmTestEnqueue(void* pso);
bool PsoFirstBindWarmTestWaitIdle(uint32_t timeoutMs);
void PsoFirstBindWarmTestGetStats(PsoFirstBindWarmStats* out);
int PsoFirstBindWarmTestClassifyModule(const wchar_t* moduleBaseName);
int PsoFirstBindWarmTestCheckRealVtable(void* comObj, bool isList, char* modOut, size_t modCap);
void* PsoFirstBindWarmTestRelay();
// ---- Parallel Anim-Eval Deferral + Deferred-Pass GC Drain + RigImportTemplate Pre-State ----
uint64_t GcPrepAheadTestDeferredDrainLevels();
bool NpcPacingTestAnimBusyDiscover(const GameModule& game, uint32_t outRvas[7], uint32_t outOffs[5]);
bool NpcPacingTestAnimBusyCheckObj(int type, const uint8_t* inst, const uint8_t* (*skelCls)(), const uint8_t* (*charCls)(),
                                   const uint8_t* (*appearCls)(), void* (*weakGet)(const void*), uint32_t animTaskOff,
                                   uint32_t bodyOff, uint32_t headOff, uint32_t appearOff, uint32_t appearHeadWeakOff,
                                   uint32_t fadeOwnerOff);
void NpcPacingTestSetAnimBusy(bool (*cb)(int type, const uint8_t* inst, uintptr_t key));
void NpcPacingTestAnimBusyCounts(uint64_t* deferred, uint64_t* fallbackBound, bool reset);
uint64_t* RigTmplTestCallImport(uint8_t* rig, uint8_t* ctrl, uint64_t* ret, const uint8_t* skel, const uint64_t* ns, int replace,
                                int removeObsolete, int select, int undo, void* fakeOrigImport);
void RigTmplTestGetPreCounts(long long outCounts[3], int outRange[4]);
// ---- Rollback, Unwind, Stage-B Weak-Identity & LoadFast Self-Test Helpers ----
const char* WaterInfoTestRollback();
const char* RigTmplTestRollbackAndUnwind();
const char* LumenNarrowTestRollback(const GameModule& game);
const char* LumenScanCullTestRollback();
const char* StreamGranularityTestRollback();
const char* StreamChurnTestRollback();
bool StreamBehindLoadingTestFastTravelLate();
void NpcPacingTestStageBCounts(uint64_t out[9], bool reset);
bool NpcPacingTestStageBWeakReResolveUnit();
bool LoadFastTestQueryCsFault();
bool LoadFastTestHardeningUnit();
const char* LoadFastTestInstallTransaction();
bool PsoPrecompileTestLoadingBurstUnit();
const char* CloudEmptyLayerTestRollback();
const char* MapCaptureAnimTestRollback();
const char* MapOpenSplitTestRollback();
const char* MapIconBuildOnceTestRollback();
const char* HavokPickWarningTestRollback();
const char* HorseFadeGuardTestRollback();
const char* FarPawnMoveTestRollback();
const char* BodySpreadTestRollback();
const char* FlowOverlapsOnceTestRollback();
const char* FrameGenPacingTestExportPair();
const char* RdgParallelTranslateTestSwitchHardening();
// ---- render/d3d_scache_fast.cpp (D3dShaderCacheFast) ----
struct D3dShaderCacheStats {
    uint64_t trackedOpens = 0;
    uint64_t trackedCloses = 0;
    int activeSlots = 0;
    uint64_t compressSwallowed = 0;
    uint64_t flushesDeferred = 0;
    uint64_t flushesCompleted = 0;
    uint64_t flushesOnClose = 0;
    uint64_t flushesPassthrough = 0;
    uint64_t tableFull = 0;
    uint64_t dupFailed = 0;
};
bool D3dShaderCacheTestIsDbPath(const wchar_t* path);
bool D3dShaderCacheTestScanPe(uint8_t* modBase, uint32_t* outSlotMask);
void D3dShaderCacheTestReset(void* origCreateW, void* origCreate2, void* origFlush, void* origDevIo, void* origClose,
                             void* dupOverride, DWORD debounceMs = 20, DWORD maxAgeMs = 100);
HANDLE D3dShaderCacheTestCreateFileW(LPCWSTR path, DWORD access, DWORD share, DWORD disp, DWORD flags);
HANDLE D3dShaderCacheTestCreateFile2(LPCWSTR path, DWORD access, DWORD share, DWORD disp, DWORD flags);
BOOL D3dShaderCacheTestFlush(HANDLE h);
BOOL D3dShaderCacheTestDeviceIoControl(HANDLE h, DWORD code, LPVOID inBuf, DWORD inSz, LPDWORD bytesRet, LPOVERLAPPED ov);
BOOL D3dShaderCacheTestClose(HANDLE h);
void D3dShaderCacheTestSetCompressedAndLoading(DWORD (*attrFn)(HANDLE), int loadingOverride);
void D3dShaderCacheTestGetStats(D3dShaderCacheStats* out);
// ---- loading/pso_wait_fix.cpp (PsoWaitNoSpin) ----
struct PsoWaitNoSpinStats {
    uint64_t calls = 0;
    uint64_t workerDelegates = 0;
    uint64_t offLockWaits = 0;
    uint64_t reserveHandoffs = 0;
    uint64_t wordBlocks = 0;
};
bool PsoWaitNoSpinTestDiscover(const GameModule& game, uint32_t* outRva, const char** why = nullptr);
void PsoWaitNoSpinTestSetOrig(void* origFn, bool enabled);
void* PsoWaitNoSpinTestCall(void* psoEntry);
void PsoWaitNoSpinTestGetStats(PsoWaitNoSpinStats* out);

// ---- menus/web_browser_idle_skip.cpp (WebBrowserIdleSkip) ----
struct WebBrowserIdleSkipStats {
    uint64_t ticks = 0;
    uint64_t skippedZeroWin = 0;
    uint64_t skippedCefWork = 0;
    uint64_t passMenu = 0;
    uint64_t passLiveWin = 0;
    uint64_t maxWinInPlay = 0;
};
bool WebBrowserIdleSkipTestDiscover(const GameModule& game, uint32_t outRvas[3], const char** why = nullptr);
void WebBrowserIdleSkipTestSetup(void* fakeOrigTick, void* fakeOrigCefWork,
                                 bool (*fakeFreeze)(int32_t*, int32_t*), bool enabled);
bool WebBrowserIdleSkipTestCallTick(uint8_t* self, float dt);
void WebBrowserIdleSkipTestCallCefWork();
void WebBrowserIdleSkipTestGetStats(WebBrowserIdleSkipStats* out);

// ---- streaming/cell_lock_wait_fast.cpp (CellLockWaitFast) ----
struct CellLockWaitFastStats {
    uint64_t waits = 0;
    uint64_t spinHits = 0;
    uint64_t kernelWaits = 0;
    uint64_t wakes = 0;
    uint64_t timeouts = 0;
    uint64_t totalWaitUs = 0;
    uint64_t maxWaitUs = 0;
};
bool CellLockWaitFastTestDiscover(const GameModule& game, uint32_t outRvas[5], const char** why = nullptr);
void CellLockWaitFastTestSetup(void* fakeLock, void* fakeUnlock, void* fakeSleep, bool enabled);
void CellLockWaitFastTestLockMutex(void* mutex, const char* tag);
void CellLockWaitFastTestSleepWait(uint32_t sleepMs, uint8_t immediate);
uintptr_t CellLockWaitFastTestUnlockMutex(void* mutex);
void CellLockWaitFastTestGetStats(CellLockWaitFastStats* out);

// ---- framegen/frame_cap_present_pace.cpp (FrameCapPresentPace) ----
struct FrameCapPresentPaceStats {
    uint64_t pacedFrames = 0;
    uint64_t lateFrames = 0;
    uint64_t resets = 0;
    uint64_t fgYields = 0;
    uint64_t vsyncPassthroughs = 0;
    uint64_t gtSkips = 0;
    uint64_t lastWaitUs = 0;
};
bool FrameCapPresentPaceTestDiscover(const GameModule& game, uint32_t outRvas[2], const char** why = nullptr);
void FrameCapPresentPaceTestSetup(void* fakeOrigPresent, bool (*fakeFg)(), bool enabled);
bool FrameCapPresentPaceTestPresent(void* viewport, int32_t syncInterval);
void FrameCapPresentPaceTestGetStats(FrameCapPresentPaceStats* out);

}  // namespace opf
