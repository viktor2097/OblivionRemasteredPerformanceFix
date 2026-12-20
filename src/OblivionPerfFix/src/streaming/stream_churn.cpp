// LumenKeepArrayCapacity, UploadMemoryKeep and PhysicsTreeTimeSlicing: memory that is given back and taken again every time the world streams in or out, which
// shows up as stutter while travelling (2026-10-08, the Stendarr route north and south of the Blackwood forest).
//
// LumenKeepArrayCapacity. FLumenSceneData::ResetAndConsolidate (UE 5.3 LumenScene.cpp, run once per frame
// inside the Lumen scene update task that the render thread waits for) consolidates its five TSparseSpanArrays
// (PrimitiveGroups, Heightfields, MeshCards, Cards, PageTable). TSparseSpanArray::Consolidate calls
// Elements.SetNum(MaxSize) with shrinking allowed, so whenever streaming frees a tail of entries the array is
// reallocated to exactly fit (TArray::ResizeShrink: realloc + copy of the whole array), and the next AddSpan past the
// end reallocates it again (ResizeGrow, +37.5%). PrimitiveGroups has one 80-byte entry per Lumen primitive group
// (every foliage/tree instance of an unmerged ISM): 1.5-2.1 million entries, up to 166 MB, on the forest route. Each of
// these copies the whole array into freshly committed memory: 25-48 ms on a worker while the render thread waits
// (measured with the fast sampler: exe+0x1F8B990 -> ResizeShrink exe+0xE79B20 / ResizeGrow exe+0xE79870 ->
// FMallocBinned2::Realloc -> memcpy). The fix keeps the capacity: the two RemoveAt calls get bAllowShrinking = false
// and the three ResizeShrink calls are skipped. And PrimitiveGroups' one grow (an inlined AddSpan) gets a larger
// block: at least twice the capacity, or, when a new Lumen scene (each exterior arrival starts an empty one) reaches an
// eighth of the session's peak entry count, the peak plus a quarter (ResizeGrow sizes from Num, so the hook raises Num
// for the call and puts it back). The arrays hold exactly the same elements (only spare capacity differs), so nothing
// the renderer reads changes. Switched live from the ini.
//
// UploadMemoryKeep. The D3D12 RHI hands back upload memory (CPU-written buffers the GPU copies from:
// texture and buffer initial data, distance-field brick uploads, dynamic buffers) soon after a burst: FD3D12Adapter::
// EndFrame cleans the upload heap allocator's three pool allocators with FrameLag = 20 (hard-coded), and the fast
// allocator keeps only d3d12.FastAllocator.MinPagesToRetain = 5 of its 4 MB pages, releasing one more each frame
// once unused for 10 frames. Every streaming burst while travelling (a few seconds apart) then creates them again:
// CreateCommittedResource + Map in the kernel (amdxc64 -> win32u), several to 30 ms each, often while holding the
// allocator's lock that texture streaming, RDG setup tasks and the render thread wait on (measured: the render
// thread 25-41 ms in UpdateDistanceFieldAtlas -> AllocUploadResource -> new pool, or in RDG CreatePassBarriers
// waiting for that lock). The fix keeps empty upload pools for the rest of the session instead of 20 frames
// (UploadMemoryKeepFrames, default 0 = session; a frame count expires them again) and keeps up to UploadPagesToKeep
// (default 24: travel never needed more than 24, and the rest only cost video memory, 2026-10-09)
// fast-allocator pages. Memory is only kept, never taken beyond what the game itself allocated at its
// peak; the pools are reused by the next bursts (measured +0.04-0.46 GB committed over a route and four transitions,
// working set unchanged, no growth across transitions). A time limit was tried first (3600 frames) and dropped: the
// pools of one big burst (a save load) then expire together and the clean-up destroys them all in one frame on the
// RHI thread while holding the big-block lock (~140 ms of driver calls; the render thread waited ~60 ms for it).
// What the GPU receives is identical. Switched live from the ini.
// Switching it off (the ini, or MemoryRelief's RAM level) used to hand every kept pool back at the next clean-up, the
// same ~140 ms bulk release (an earlier relief switch's hitch). Now the frame lag ramps down instead,
// from more than the session's age to the game's 20 over UploadReleaseRampFrames (900) frames: the clean-up releases
// the pools oldest first, those of one streaming burst at a time. Each clean-up call is timed; the ramp's end is logged
// with its longest call.
//
// PhysicsTreeTimeSlicing. Chaos keeps its spatial acceleration structure (AABB trees of all bodies) up to
// date with a background rebuild that is normally time-sliced over several frames, while queries and collision
// detection use the current tree plus a tree of the changed ("dirty") bodies. When more than
// p.Chaos.AccelerationStructureTimeSlicingMaxQueueSizeBeforeForce = 1000 changes are queued (one streamed-in area's
// bodies), the rebuild is done in one go instead, and the game thread waits for it at the end of the physics step:
// 30-34 ms at one spot of the route (FPBDRigidsEvolutionBase::ComputeIntermediateSpatialAcceleration, PBDRigidsEvolution.cpp,
// the only user of the variable). The fix raises the limit to 100000 (the variable itself, found by its registration),
// so big updates are time-sliced like small ones: the same tree is built, only spread over frames, and every query
// still finds every body (unbuilt changes are in the dirty tree). Measured: that spot 48 -> 21 ms of hitch time.
// Bigger slices. Each slice of the rebuild handles p.IterationsPerTimeSlice = 4000 elements, and the finished
// tree is copied to the game thread's structure p.Chaos.AccelerationStructureTimeSlicingMaxBytesCopy = 100,000 bytes per
// frame (BroadPhaseConfig and PBDRigidsEvolution.cpp; both read every time they are used). With the trees of a streamed
// forest that takes 38-131 frames, and every change made meanwhile is queued and applied to both new trees in the one
// frame the rebuild finishes (FlushAsyncAccelerationQueue): 9,000-13,000 changes, 25-41 ms while the game thread waits
// (Echo Mine -> Brotch Camp, 2026-10-13). The fix makes the slices PhysicsSliceIterations / PhysicsSliceCopyKB big, so a
// rebuild finishes within a few frames and its queue stays small (the largest catch-up 25-41 -> 8-12 ms); the same trees
// are built, in fewer frames, on the background task. Both variables are found by their registration like the first.
// The copy slice is set per step by the physics step hook (physics_flush.cpp, PhysicsSliceAdaptive): the game's
// value while quiet, the bigger one while a rebuild has a backlog. A fixed big copy slice made every step a swap while
// the world streamed, and the game thread re-applies its pending changes to each new structure it gets: the walk's mean
// frame 14.6-14.8 -> 16.2-16.3 ms. Without the step hook the slice is fixed.
//
// GpuSceneKeepCapacity. The renderer's GPU scene keeps every primitive's and every instance's data in
// GPU buffers (FGPUScene::UpdateBufferState, UE 5.3 GPUScene.cpp). Each is sized to the next power of two of what is
// in use (ResizeStructuredBufferIfNeeded / ...SOAIfNeeded, UnifiedBuffer.cpp) and resized whenever that size changes,
// in both directions: a new buffer is created and the old contents copied over. Travelling through a forest moves the
// instance count (every tree, bush and grass instance) back and forth across a power of two as areas stream in and out,
// so the 2-4 million instance buffer (48-64 bytes each: 100-250 MB) is created again and again; a new buffer of that
// size is a fresh committed resource from the D3D12 pool allocator, made by the kernel while the render thread waits
// (measured on the Roxey Inn road at night, 2026-10-09: a 118 ms frame, the render thread in GPUScene.Update ->
// UpdateBufferState -> ResizeStructuredBufferSOAIfNeeded -> CreateCommittedResource, the game thread waiting for it; at
// the same spot in every run). The fix keeps a buffer's capacity when the need drops by one power of two and only
// shrinks it when the need falls to a quarter or less (e.g. into an interior): the same hysteresis idea as LumenKeepArrayCapacity. The
// primitive and instance-payload buffers get the same rule. The instance buffer's size is also its SOA stride (the
// arrays of each instance lie that far apart, and every shader reads the stride from the GPU scene parameters): the
// fix therefore changes the reserve where the game computes it (edi, before both the buffer size and the stored stride
// are taken from it), so the buffer and its stride always agree; the data in it is the same, the extra capacity is
// unused. Every size change (the game's and the kept ones) is logged. Switched live from the ini.
//
// Sites are found by code shape and every target is checked before anything is written (otherwise the fix stays
// off with a log line); see the patterns below. Calls are redirected through stubs placed so that only the two high
// bytes of each rel32 change (one atomic write where possible, as ClothConfigCache does).
#include "common.h"
#include "rollback_safe.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace opf {
bool LumenArenaCompleteSameAddr(void* base, size_t committedBytes);
namespace {

// ---- code patterns (addresses of build 19115871 in the comments) ----

// FLumenSceneData::ResetAndConsolidate (exe+0x1F8B990): each of the five inlined TSparseSpanArray::Consolidate ends
// with its shrinking call, followed by the span allocator's flag test for the bit array:
//   call RemoveAt/ResizeShrink ; cmp byte [rbx+0D0h],r14b ; lea rax,[rbx+4]
// (exe+0x1F8BBA6 PrimitiveGroups, 0x1F8BC1A Heightfields, 0x1F8BC8E MeshCards, 0x1F8BCF4 Cards, 0x1F8BD61 PageTable)
constexpr char kLumenShrinkPattern[] = "E8 ?? ?? ?? ?? 44 38 B3 D0 00 00 00 48 8D 43 04";
constexpr size_t kLumenSpan = 0x200;  // all five lie within this many bytes
// TArray::RemoveAtImpl(Index, Count, bAllowShrinking), called after mov r9b,1: test r8d,r8d; je
constexpr char kRemoveAtEntry[] = "45 85 C0 0F 84";
constexpr char kAllowShrinking[] = "41 B1 01";  // mov r9b,1 right before the call
// TArray::ResizeShrink: push rbx; sub rsp,30h; mov ?,[rcx+0Ch] (ArrayMax); mov rbx,rcx; movsxd ?,[rcx+8] (ArrayNum);
// ... cmp ?,4000h (the 16 KB slack rule)
constexpr char kResizeShrinkEntry[] = "40 53 48 83 EC 30";
constexpr char kMovRbxRcx[] = "48 8B D9";
constexpr size_t kMovRbxSearch = 0x14;       // mov rbx,rcx lies within this
constexpr size_t kShrinkSlackSearch = 0x30;  // the 16 KB slack constant (00 40 00 00) lies within this

// UpdateLumenScenePrimitives: PrimitiveGroups.AddSpan inlined, the only place that array grows (exe+0x1F978CE, call at
// +52 = exe+0x1F97902): movsxd r15,[r12+8] (Num) ... mov [r12+8],eax (Num = new max) ... cmp ebx,eax; jbe;
// mov edx,r15d; mov rcx,r12; call ResizeGrow(OldNum); lea rax,[r15+r15*4]; mov ecx,ebx; shl rax,4 (80-byte elements)
constexpr char kLumenGrowPattern[] =
    "4D 63 7C 24 08 44 39 38 0F 8E ?? ?? ?? ?? 84 C9 74 04 48 83 C3 04 8B 03 8B D8 41 89 44 24 08 41 2B DF "
    "41 8B 44 24 0C 41 2B C7 3B D8 76 0B 41 8B D7 49 8B CC E8 ?? ?? ?? ?? 4B 8D 04 BF 8B CB 48 C1 E0 04";
constexpr size_t kLumenGrowCall = 52;
// Out-of-line TSparseSpanArray<FLumenPrimitiveGroup>::AddSpan (exe+0x1F727D0, call at exe+0x1F72853 = +25):
// previously unhooked grow path called by UpdateLumenScenePrimitives (exe+0x1F97060/0x1F97659/0x1F97E9E).
constexpr char kLumenGrowPattern2[] =
    "8B 08 8B D9 41 89 4E 08 2B DF 41 8B 46 0C 2B C7 3B D8 76 0A 8B D7 49 8B CE E8 ?? ?? ?? ?? 48 8D 04 BF 8B CB 48 C1 E0 04 48 83 C0 38";
constexpr size_t kLumenGrowCall2 = 25;
// TArray<80-byte T>::ResizeGrow(OldNum) (exe+0xE79870): prologue, then movsxd rbx,[rcx+8]; mov esi,edx; mov rdi,rcx;
// cmp ebx,edx ... and the element size in mov r9d,50h before ResizeAllocation.
constexpr char kResizeGrowEntry[] = "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 30 48 63 59 08 8B F2 48 8B F9 3B DA";
constexpr char kElementSize80[] = "41 B9 50 00 00 00";
constexpr char kAlign8Store[] = "C7 44 24 20 08 00 00 00";
// Inside ResizeGrow (exe+0xE79870): mov edx,8; shl rcx,4; call FMemory::QuantizeSize (exe+0xE34780)
constexpr char kGrowQuantizeCall[] = "BA 08 00 00 00 48 C1 E1 04 E8 ?? ?? ?? ??";
constexpr char kQuantizeEntry[] =
    "44 8B C2 48 8B D1 48 8B 0D ?? ?? ?? ?? 48 85 C9 75 04 48 8B C2 C3 48 8B 01 48 FF 60 50";
// Inside ResizeGrow (exe+0xE798F4): mov [rdi+0Ch],edx; mov r8d,edx; mov edx,esi; call ResizeAllocation (exe+0xDE6200)
constexpr char kGrowResizeAllocCall[] = "89 57 0C 44 8B C2 8B D6 E8 ?? ?? ?? ??";
// Inside ResizeAllocation (exe+0xDE622F): imul rdx,r9; call FMemory::Realloc (exe+0xE34DB0); mov [rbx],rax
constexpr char kResizeAllocReallocCall[] = "49 0F AF D1 E8 ?? ?? ?? ?? 48 89 03";
// FMemory::Realloc (exe+0xE34DB0): prologue + load GMalloc + tail jmp [rax+38h] (FMalloc::Realloc)
constexpr char kFMemoryReallocEntry[] = "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 48 8B F1 41 8B D8 48 8B 0D";
constexpr char kFMemoryReallocTail[] = "48 FF 60 38";
constexpr size_t kResizeGrowSearch = 0xA0;
constexpr size_t kLumenGroupElemSize = 80;
constexpr uint32_t kLumenGroupAlign = 8;
constexpr size_t kLumenParallelMinBytes = 8ull * 1024ull * 1024ull;    // 8 MiB (~104,858 live elements)
constexpr size_t kLumenParallelChunkBytes = 2ull * 1024ull * 1024ull;  // 2 MiB (512 x 4 KiB pages, zero false sharing)
constexpr size_t kLumenParallelLargeBytes = 64ull * 1024ull * 1024ull; // 64 MiB+: 4 MiB chunks reduce atomic pulls
constexpr size_t kLumenParallelLargeChunk = 4ull * 1024ull * 1024ull;
constexpr uint32_t kLumenParallelMaxWorkers = 6;                       // leaves 2+ physical cores for GT/RT/audio -> lower straggler variance
constexpr size_t kLumenAsyncFreeMinBytes = 32ull * 1024ull * 1024ull;  // 32 MiB+: offload huge OS VirtualFree off RT-blocking worker
constexpr int kLumenAsyncFreeSlots = 2;                                // bounded peak transient commit while freeing oldData
constexpr int64_t kMaxGroupsCapacity = 16 * 1024 * 1024;  // sanity cap for the grow policy (16M entries, 1.28 GB)

// FD3D12Adapter::EndFrame (exe+0x24FFDA0), FD3D12UploadHeapAllocator::CleanUpAllocations(FrameLag = 20) inlined:
//   mov edx,14h ; lea rcx,[rdi+SmallBlock] ; call FD3D12MultiBuddyAllocator::CleanUpAllocations
//   lea rcx,[rdi+BigBlockCS] ; call [EnterCriticalSection]
//   xor r8d,r8d ; lea rcx,[rdi+BigBlock] ; lea edx,[r8+14h] ; call FD3D12PoolAllocator::CleanUpAllocations
//   lea rcx,[rdi+BigBlockCS] ; call [LeaveCriticalSection]
//   lea rcx,[rdi+FastConstant] ; mov edx,14h ; call FD3D12MultiBuddyAllocator::CleanUpAllocations
constexpr char kEndFramePattern[] =
    "BA 14 00 00 00 48 8D 4F ?? E8 ?? ?? ?? ?? 48 8D 8F ?? ?? ?? ?? FF 15 ?? ?? ?? ?? "
    "45 33 C0 48 8D 8F ?? ?? ?? ?? 41 8D 50 14 E8 ?? ?? ?? ?? 48 8D 8F ?? ?? ?? ?? FF 15 ?? ?? ?? ?? "
    "48 8D 8F ?? ?? ?? ?? BA 14 00 00 00 E8 ?? ?? ?? ??";
constexpr size_t kSmallBlockCall = 9, kEnterCall = 21, kBigBlockCall = 41, kLeaveCall = 53, kFastConstantCall = 71;

// d3d12.FastAllocator.MinPagesToRetain and PhysicsTreeTimeSlicing's Chaos variable: their registration (lea r8,[global] ... lea rdx,[name])
// gives the int.
constexpr char kLeaRdxPattern[] = "48 8D 15 ?? ?? ?? ??";
constexpr char kLeaR8Pattern[] = "4C 8D 05 ?? ?? ?? ??";
constexpr size_t kRegisterLookBack = 32;

// PhysicsTreeTimeSlicing: queued acceleration-structure changes above which Chaos rebuilds in one go instead of time-sliced (game: 1000).
constexpr LONG kChaosQueueBeforeForce = 100000;
// UploadMemoryKeep: frame lag meaning "keep for the session" (the pools' fences never get this far behind).
constexpr uint32_t kKeepForSession = 0xFFFFFFFFu;

// GpuSceneKeepCapacity: FGPUScene::UpdateBufferState, two template instances (exe+0x1DD87BF, exe+0x1DD8D40), rsi = this. The instance
// buffer's reserve RoundUpToPowerOfTwo(Max(MaxSize, 256)) clamped to MAX_INSTANCE_ID in edi, GetDataStrideInFloat4s
// twice (NumBytes = stride * reserve * 16, NumArrays = stride), ResizeStructuredBufferSOAIfNeeded(GraphBuilder,
// InstanceSceneDataBuffer = [rsi+30h], Params, L"GPUScene.InstanceSceneData"), then the reserve stored as the stride:
//   lea rax,[rax*2+1]; bsr rcx,rax; mov eax,1000000h; shl edi,cl; cmp edi,eax; cmova edi,eax; call GetDataStride (+0x18);
//   imul eax,edi; shl eax,4; mov [rbp+?],eax; call GetDataStride (+0x26); lea rdx,[rsi+30h]; mov [rbp+?],eax;
//   lea r9,[name] (+0x32); mov rcx,r13; lea r8,[rbp+?]; call ResizeSOA (+0x40); mov [rsi+338h],rax; mov [rsi+48h],edi;
//   mov [rsi+340h],edi
// The first GetDataStride call goes through a thunk that replaces edi (the caller keeps nothing in volatile registers
// across that call: rdx, r8, r9 are set again before use, and the next real call clobbers the rest).
constexpr char kGpuSceneReservePattern[] =
    "48 8D 04 45 01 00 00 00 48 0F BD C8 B8 00 00 00 01 D3 E7 3B F8 0F 47 F8 E8 ?? ?? ?? ?? 0F AF C7 C1 E0 04 "
    "89 45 ?? E8 ?? ?? ?? ?? 48 8D 56 30 89 45 ?? 4C 8D 0D ?? ?? ?? ?? 49 8B CD 4C 8D 45 ?? E8 ?? ?? ?? ?? "
    "48 89 86 38 03 00 00 89 7E 48 89 BE 40 03 00 00";
constexpr size_t kGpuSceneStrideCall = 0x18, kGpuSceneStrideCall2 = 0x26, kGpuSceneNameLea = 0x32, kGpuSceneSoaCall = 0x40;
constexpr size_t kInstanceBufferOffset = 0x30;  // FGPUScene::InstanceSceneDataBuffer (TRefCountPtr), lea rdx,[rsi+30h]
// FInstanceSceneShaderData::GetDataStrideInFloat4s (exe+0x329BD00): 3 or 4 by the shader platform; uses rax and rcx only.
constexpr char kStrideFn[] = "0F B7 05 ?? ?? ?? ?? 48 6B C8 34 48 8D 05 ?? ?? ?? ?? 8B 04 01 C1 E8 02 24 01 F6 D8 1B C0 83 C0 04 C3";
// ResizeStructuredBufferIfNeeded (exe+0x270CB10): mov rax,rsp; sub rsp,58h; shr r8d,4 (NumBytes / 16-byte elements)
constexpr char kResizeStructuredEntry[] = "48 8B C4 48 83 EC 58 41 C1 E8 04";
// The primitive and payload buffers: lea r9,[name] then, within kNameCallSearch bytes, call ResizeStructuredBufferIfNeeded;
// both lie within kNameLeaSearch bytes of an instance-reserve site (copy 1: exe+0x1DD888D / 0x1DD896E; copy 2:
// exe+0x1DD8E1E / 0x1DD8EF9).
constexpr char kLeaR9Pattern[] = "4C 8D 0D ?? ?? ?? ??";
constexpr size_t kNameCallSearch = 0x40, kNameLeaSearch = 0x100;
constexpr uint32_t kGpuSceneShrinkDivisor = 4;  // shrink only once the need is a quarter of the kept capacity or less
constexpr uint32_t kGpuScenePeakFraction = 8;   // a grow past an eighth of the session's largest size goes straight to it
constexpr double kGpuSceneSmallMB = 4.0;        // buffers this small are never shrunk (and their changes not logged)

using RemoveAtFn = void (*)(void* array, int32_t index, int32_t count, bool allowShrinking);
using ShrinkFn = void (*)(void* array);
using BuddyCleanFn = void (*)(void* allocator, uint64_t frameLag);
using PoolCleanFn = void (*)(void* allocator, uint64_t frameLag, bool forceFree);

constexpr int kLumenSites = 5;

struct State {
    bool lumenFound = false, lumenInstalled = false;
    uint8_t* lumenCall[kLumenSites] = {};
    void* lumenOriginal[kLumenSites] = {};
    bool lumenIsRemoveAt[kLumenSites] = {};
    uint8_t* lumenGrowCall = nullptr;   // the PrimitiveGroups grow (inlined AddSpan)
    uint8_t* lumenGrowCall2 = nullptr;  // the PrimitiveGroups grow (out-of-line AddSpan exe+0x1F72853)
    void* lumenGrowOriginal = nullptr;
    void* lumenGrowDiscovered = nullptr;
    void* lumenQuantizeFn = nullptr;     // FMemory::QuantizeSize
    void* lumenResizeAllocFn = nullptr;  // FHeapAllocator::ForAnyElementType::ResizeAllocation
    void* lumenReallocFn = nullptr;      // FMemory::Realloc
    bool uploadFound = false, uploadInstalled = false;
    uint8_t* uploadCall[3] = {};  // small block, big block, fast constant
    void* buddyClean = nullptr;
    void* poolClean = nullptr;
    volatile LONG* minPages = nullptr;
    LONG minPagesOriginal = 0;
    volatile LONG* chaosForce = nullptr;   // PhysicsTreeTimeSlicing
    LONG chaosForceOriginal = 0;
    volatile LONG* chaosIterations = nullptr;   // PhysicsTreeTimeSlicing: p.IterationsPerTimeSlice
    LONG chaosIterationsOriginal = 0;
    volatile LONG* chaosCopyBytes = nullptr;    // PhysicsTreeTimeSlicing: p.Chaos.AccelerationStructureTimeSlicingMaxBytesCopy
    LONG chaosCopyBytesOriginal = 0;
    bool gpuSceneFound = false, gpuSceneInstalled = false;  // GpuSceneKeepCapacity
    uint8_t* gsStrideCall[2] = {};     // the instance reserve's first GetDataStrideInFloat4s call, per instance
    void* gsStrideFn = nullptr;        // GetDataStrideInFloat4s
    uint8_t* gsResizeCall[4] = {};     // PrimitiveData x2, InstancePayloadData x2
    void* gsResizeFn = nullptr;        // ResizeStructuredBufferIfNeeded
    const wchar_t* gsName[3] = {};     // L"GPUScene.InstanceSceneData", L"GPUScene.PrimitiveData", L"GPUScene.InstancePayloadData"
    uint8_t* gsThunk = nullptr;        // the reserve thunk (in gpuSceneRegion)
    uint8_t* lumenRegion = nullptr;    // dedicated RX stub region for LumenKeepArrayCapacity (+ PrimitiveGroups grow)
    uint8_t* gpuSceneRegion = nullptr; // dedicated RX stub region for GpuSceneKeepCapacity (+ reserve thunk)
    uint8_t* uploadRegion = nullptr;   // dedicated RX stub region for UploadMemoryKeep
} g;

std::atomic<bool> g_lumenOn{false};
std::atomic<uint64_t> g_lumenCalls{0}, g_lumenKept{0};
std::atomic<int32_t> g_lumenCapacity[kLumenSites];  // largest ArrayMax seen per array (for the log)
// LumenGroupsPrior (entries; 0 = off) and its commit gate; set once a second from the ini (SetLumenGroupsPrior).
std::atomic<int64_t> g_lumenGroupsPrior{0};
std::atomic<int64_t> g_lumenPriorRoomMB{2048};  // commit room that must be left beyond the prior's block
std::atomic<int64_t> g_priorTestRoomMB{-1};     // self-test only: pretend commit room (MB); -1 = the monitor's sample, -2 = unknown
std::atomic<int64_t> g_priorTestFreeMB{-1};     // self-test only: pretend available commit (MB, without page file growth)
// The last prior decision, logged by the monitor thread (the grow runs on a worker inside the Lumen task the render thread
// waits for: no file write there). seq counts decisions; the fields are those of the latest.
std::atomic<uint64_t> g_priorSeq{0}, g_priorTaken{0}, g_priorRefused{0};
std::atomic<int64_t> g_priorEvtNum{0}, g_priorEvtFrom{0}, g_priorEvtPrior{0}, g_priorEvtRoomMB{-1}, g_priorEvtFreeMB{-1};
std::atomic<bool> g_priorEvtTaken{false};
std::atomic<int32_t> g_lumenPeakGroups{0};           // largest PrimitiveGroups.Num seen (the grow policy's memory)
std::atomic<uint64_t> g_lumenGrows{0}, g_lumenGrowsEnlarged{0}, g_lumenGrowsParallel{0}, g_lumenGrowsInPlace{0};
struct LumenGrowEvt {
    uint64_t endQpc, durQpc;
    int32_t num, oldMax, newMax;
    uint8_t enlarged;
    uint8_t parWorkers;
    uint8_t asyncFree;
    uint8_t inPlace;
};
constexpr size_t kGrowRing = 32;
LumenGrowEvt g_growRing[kGrowRing]{};
uint64_t g_growHead = 0, g_growTail = 0;
SRWLOCK g_growLock = SRWLOCK_INIT;
LARGE_INTEGER g_growFreq{};
const char* const kLumenArrayNames[kLumenSites] = {"PrimitiveGroups", "Heightfields", "MeshCards", "Cards", "PageTable"};

// TArray<T> header after the data pointer: int32 ArrayNum at +8, int32 ArrayMax at +12.
void NoteCapacity(int site, const void* array)
{
    if (!array) return;
    const int32_t max = *reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(array) + 12);
    if (site == 0) {
        const int32_t num = *reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(array) + 8);
        int32_t peak = g_lumenPeakGroups.load(std::memory_order_relaxed);
        while (num > peak && !g_lumenPeakGroups.compare_exchange_weak(peak, num, std::memory_order_relaxed)) {}
    }
    int32_t seen = g_lumenCapacity[site].load(std::memory_order_relaxed);
    while (max > seen && !g_lumenCapacity[site].compare_exchange_weak(seen, max, std::memory_order_relaxed)) {}
}
std::atomic<uint32_t> g_uploadLag{0};      // 0 = the game's 20 frames
std::atomic<uint32_t> g_uploadGateLag{0};  // LoadPeakKeepsBack: the lag kept in frames that are not a loading screen (0 = none)
std::atomic<LONG> g_uploadPages{0};        // 0 = the game's MinPagesToRetain
std::atomic<uint64_t> g_uploadCleanups{0};
std::atomic<uint32_t> g_uploadFrames{0};      // big-block clean-ups so far (one per frame, from FD3D12Adapter::EndFrame)
std::atomic<uint32_t> g_uploadFreeing{0};     // spareup (S-051): big-block clean-ups run with a lag other than the session's keep
                                              // (an empty kept pool may have been freed: the game's lag, a ramp, a hand-back, a forced free)
std::atomic<uint32_t> g_uploadRampFrames{900}; // UploadReleaseRampFrames; 0 = everything at once, as the game
std::atomic<uint32_t> g_uploadRampStart{0};   // frame the release ramp started (0 = none)
std::atomic<uint64_t> g_uploadRampFrom{0};    // frame lag at the start of the ramp
std::atomic<uint64_t> g_uploadCleanMaxUs{0};  // longest clean-up call since the last report
std::atomic<uint64_t> g_uploadRampMaxUs{0};   // longest clean-up call during the current ramp

template <int I>
void LumenRemoveAt(void* array, int32_t index, int32_t count, bool allowShrinking)
{
    g_lumenCalls.fetch_add(1, std::memory_order_relaxed);
    if (allowShrinking && g_lumenOn.load(std::memory_order_relaxed)) {
        allowShrinking = false;
        g_lumenKept.fetch_add(1, std::memory_order_relaxed);
    }
    reinterpret_cast<RemoveAtFn>(g.lumenOriginal[I])(array, index, count, allowShrinking);
    NoteCapacity(I, array);
}

template <int I>
void LumenShrink(void* array)
{
    g_lumenCalls.fetch_add(1, std::memory_order_relaxed);
    if (g_lumenOn.load(std::memory_order_relaxed)) {
        g_lumenKept.fetch_add(1, std::memory_order_relaxed);
        NoteCapacity(I, array);
        return;
    }
    reinterpret_cast<ShrinkFn>(g.lumenOriginal[I])(array);
    NoteCapacity(I, array);
}

using GrowFn = void (*)(void* array, int32_t oldNum);
using QuantizeSizeFn = size_t (*)(size_t count, uint32_t alignment);
using ReallocFn = void* (*)(void* original, size_t count, uint32_t alignment);

QuantizeSizeFn g_testQuantizeFn = nullptr;
ReallocFn g_testReallocFn = nullptr;
size_t g_parallelMinBytes = kLumenParallelMinBytes;
size_t g_parallelChunkBytes = kLumenParallelChunkBytes;
bool g_lumenGrowOverridden = false;

// Bounded lock-free async free pool for huge (>= 32 MiB) superseded PrimitiveGroups buffers:
// FMallocBinned2::Realloc(ptr, 0, 8) for 64 KiB+ OS blocks bypasses TLS, marks the hash entry under
// FMallocBinned2::Mutex, releases the lock, and runs BinnedFreeToOS -> VirtualFree unlocked — 100% safe
// on a Win32 threadpool worker. Offloading avoids a 11-35 ms MmWorkingSetLock + TLB shootdown stall on
// the Lumen worker while RenderThread blocks in FTask::Wait (exe+0x1FE2CD8).
struct LumenAsyncFreeSlot {
    std::atomic<bool> inUse{false};
    ReallocFn reallocFn = nullptr;
    void* ptr = nullptr;
};
LumenAsyncFreeSlot g_asyncFreeSlots[kLumenAsyncFreeSlots];
std::atomic<uint64_t> g_lumenAsyncFrees{0}, g_lumenAsyncFreeFallback{0};
std::atomic<int> g_lumenAsyncFreeInFlight{0};
std::atomic<bool> g_testAllowAsyncFree{false};
std::atomic<size_t> g_testAsyncFreeMinBytes{0};

void CALLBACK LumenAsyncFreeCb(PTP_CALLBACK_INSTANCE, PVOID context)
{
    auto* const slot = static_cast<LumenAsyncFreeSlot*>(context);
    ReallocFn const fn = slot->reallocFn;
    void* const ptr = slot->ptr;
    if (fn && ptr) fn(ptr, 0, kLumenGroupAlign);
    slot->reallocFn = nullptr;
    slot->ptr = nullptr;
    g_lumenAsyncFreeInFlight.fetch_sub(1, std::memory_order_release);
    slot->inUse.store(false, std::memory_order_release);
}

bool TryScheduleLumenAsyncFree(ReallocFn reallocFn, void* oldData)
{
    for (int i = 0; i < kLumenAsyncFreeSlots; ++i) {
        bool expected = false;
        if (!g_asyncFreeSlots[i].inUse.compare_exchange_strong(expected, true, std::memory_order_acquire)) continue;
        g_asyncFreeSlots[i].reallocFn = reallocFn;
        g_asyncFreeSlots[i].ptr = oldData;
        g_lumenAsyncFreeInFlight.fetch_add(1, std::memory_order_acq_rel);
        if (TrySubmitThreadpoolCallback(&LumenAsyncFreeCb, &g_asyncFreeSlots[i], nullptr)) {
            g_lumenAsyncFrees.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        g_lumenAsyncFreeInFlight.fetch_sub(1, std::memory_order_release);
        g_asyncFreeSlots[i].reallocFn = nullptr;
        g_asyncFreeSlots[i].ptr = nullptr;
        g_asyncFreeSlots[i].inUse.store(false, std::memory_order_release);
        break;
    }
    g_lumenAsyncFreeFallback.fetch_add(1, std::memory_order_relaxed);
    return false;
}

struct ParallelCopyCtx {
    uint8_t* dst;
    const uint8_t* src;
    size_t totalBytes;
    size_t chunkBytes;
    uint32_t totalChunks;
    std::atomic<uint32_t> nextChunk;
};

void DrainParallelCopyChunks(ParallelCopyCtx* ctx)
{
    for (;;) {
        const uint32_t idx = ctx->nextChunk.fetch_add(1, std::memory_order_relaxed);
        if (idx >= ctx->totalChunks) break;
        const size_t off = static_cast<size_t>(idx) * ctx->chunkBytes;
        const size_t rem = ctx->totalBytes - off;
        const size_t len = rem < ctx->chunkBytes ? rem : ctx->chunkBytes;
        memcpy(ctx->dst + off, ctx->src + off, len);
    }
}

void CALLBACK ParallelCopyWorkCb(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK)
{
    DrainParallelCopyChunks(static_cast<ParallelCopyCtx*>(context));
}

uint32_t ParallelCopyWorkerCount(size_t bytes, size_t chunkBytes)
{
    static const uint32_t hw = []() -> uint32_t {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const uint32_t n = si.dwNumberOfProcessors;
        if (n <= 2) return 1;
        const uint32_t half = n / 2;
        return (std::clamp)(half, 2u, kLumenParallelMaxWorkers);
    }();
    const uint64_t chunks64 = (static_cast<uint64_t>(bytes) + chunkBytes - 1) / chunkBytes;
    const uint32_t chunks = chunks64 > kLumenParallelMaxWorkers ? kLumenParallelMaxWorkers : static_cast<uint32_t>(chunks64);
    return chunks < hw ? chunks : hw;
}

// Parallel work-stealing memcpy over page-aligned chunks: calling thread participates inline (never deadlocks even if the
// Win32 threadpool is busy), and WaitForThreadpoolWorkCallbacks(..., TRUE) cancels any unstarted excess helpers while
// waiting for all running helpers to finish. Writing disjoint 4 KiB-aligned destination chunks also parallelizes Windows
// demand-zero soft page faults across cores.
uint32_t ParallelCopy(void* dst, const void* src, size_t bytes, size_t chunkBytes)
{
    if (bytes == 0) return 1;
    if (chunkBytes < 4096) chunkBytes = 4096;
    const uint32_t workers = ParallelCopyWorkerCount(bytes, chunkBytes);
    if (workers <= 1) {
        memcpy(dst, src, bytes);
        return 1;
    }
    const uint64_t chunks64 = (static_cast<uint64_t>(bytes) + chunkBytes - 1) / chunkBytes;
    if (chunks64 > 0xFFFFFFFFull) {
        memcpy(dst, src, bytes);
        return 1;
    }
    ParallelCopyCtx ctx{};
    ctx.dst = static_cast<uint8_t*>(dst);
    ctx.src = static_cast<const uint8_t*>(src);
    ctx.totalBytes = bytes;
    ctx.chunkBytes = chunkBytes;
    ctx.totalChunks = static_cast<uint32_t>(chunks64);
    ctx.nextChunk.store(0, std::memory_order_relaxed);

    PTP_WORK work = CreateThreadpoolWork(&ParallelCopyWorkCb, &ctx, nullptr);
    if (!work) {
        memcpy(dst, src, bytes);
        return 1;
    }
    for (uint32_t i = 1; i < workers; ++i) SubmitThreadpoolWork(work);
    DrainParallelCopyChunks(&ctx);
    WaitForThreadpoolWorkCallbacks(work, TRUE);
    CloseThreadpoolWork(work);
    return workers;
}

enum class LumenGrowStatus : uint8_t {
    FallbackToStock = 0,  // Pre-free failure: oldData is proven live & untouched in Binned2 -> safe for stock ResizeGrow
    Handled = 1,          // Growth completed (in-place or copy) -> array updated with live allocation
    PostFreeFailed = 2,   // Post-free failure: reallocFn(oldData, 0) ran -> NEVER run stock ResizeGrow on retired oldData!
};

// Zero-copy in-place virtual-reserve growth (>= 32 MiB arenas) & parallel realloc path (>= 8 MiB live bytes) for
// TArray<FLumenPrimitiveGroup>. Strictly separates pre-free failures (FallbackToStock) from post-free failures after
// Binned2's logical free of oldData.
LumenGrowStatus TryParallelLumenGrow(void* array, int32_t oldNum, int32_t effNum, int32_t oldMax, uint32_t* outWorkers,
                                     bool* outAsyncFree, bool* outInPlace)
{
    if (outInPlace) *outInPlace = false;
    QuantizeSizeFn quantizeFn = nullptr;
    ReallocFn reallocFn = nullptr;
    if (g_testQuantizeFn && g_testReallocFn) {
        quantizeFn = g_testQuantizeFn;
        reallocFn = g_testReallocFn;
    } else if (!g_lumenGrowOverridden && g.lumenQuantizeFn && g.lumenReallocFn) {
        quantizeFn = reinterpret_cast<QuantizeSizeFn>(g.lumenQuantizeFn);
        reallocFn = reinterpret_cast<ReallocFn>(g.lumenReallocFn);
    } else {
        return LumenGrowStatus::FallbackToStock;
    }

    auto* const dataSlot = static_cast<void**>(array);
    void* const oldData = dataSlot[0];
    if (!oldData || oldNum <= 0 || oldMax <= 0 || oldNum > oldMax || effNum < oldNum)
        return LumenGrowStatus::FallbackToStock;

    const uint64_t copyBytes = static_cast<uint64_t>(oldNum) * kLumenGroupElemSize;

    const uint64_t eff = static_cast<uint64_t>(effNum);
    const uint64_t calc = eff + (3ull * eff) / 8ull + 16ull;
    if (calc > 0x7FFFFFFFull) return LumenGrowStatus::FallbackToStock;

    const size_t qBytes = quantizeFn(static_cast<size_t>(calc * kLumenGroupElemSize), kLumenGroupAlign);
    const uint64_t qMax = static_cast<uint64_t>(qBytes) / kLumenGroupElemSize;
    if (qMax > 0x7FFFFFFFull || static_cast<int64_t>(effNum) > static_cast<int64_t>(qMax))
        return LumenGrowStatus::FallbackToStock;
    const int32_t newMax = static_cast<int32_t>(qMax);
    if (newMax <= oldMax) return LumenGrowStatus::FallbackToStock;

    const uint64_t newBytes64 = static_cast<uint64_t>(newMax) * kLumenGroupElemSize;
    if (newBytes64 < copyBytes) return LumenGrowStatus::FallbackToStock;

    // Exact OS page alignment matching FMallocBinned2::MallocExternalLarge (exe+0xE0BEEC -> [0x900B930] = pageSize).
    const size_t pageSize = LumenArenaPageSize();
    const uint64_t pageMask = static_cast<uint64_t>(pageSize) - 1ull;
    if (newBytes64 > UINT64_MAX - pageMask) return LumenGrowStatus::FallbackToStock;
    const uint64_t newOsBytes64 = (newBytes64 + pageMask) & ~pageMask;
    if (newOsBytes64 > SIZE_MAX) return LumenGrowStatus::FallbackToStock;
    const size_t newOsBytes = static_cast<size_t>(newOsBytes64);

    const bool arenaReady = LumenArenaAvailable();
    const size_t arenaMin = arenaReady ? LumenArenaMinBytes() : 0;
    const size_t arenaReserve = arenaReady ? LumenArenaReserveBytes() : 0;

    size_t oldCommitted = 0, oldReserved = 0;
    const bool isArena = arenaReady && LumenArenaLookup(oldData, &oldCommitted, &oldReserved);
    const bool wantArenaCreate = arenaReady && !isArena && newOsBytes >= arenaMin && newOsBytes <= arenaReserve;

    if (!isArena && !wantArenaCreate && copyBytes < g_parallelMinBytes) return LumenGrowStatus::FallbackToStock;

    const auto copyPayload = [&](void* dst, const void* src) -> uint32_t {
        if (copyBytes >= g_parallelMinBytes) {
            size_t chunkBytes = g_parallelChunkBytes;
            if (chunkBytes == kLumenParallelChunkBytes && copyBytes >= kLumenParallelLargeBytes) {
                chunkBytes = kLumenParallelLargeChunk;
            }
            return ParallelCopy(dst, src, static_cast<size_t>(copyBytes), chunkBytes);
        }
        memcpy(dst, src, static_cast<size_t>(copyBytes));
        return 1;
    };

    // Path A: In-place zero-copy grow within existing virtual-reserve arena (Rules 2, 4, 5).
    if (isArena && newOsBytes >= oldCommitted && newOsBytes <= oldReserved) {
        // Pre-free stage: failures here leave oldData 100% live and owned in Binned2.
        const bool tailOk = (newOsBytes == oldCommitted) || LumenArenaCommitTail(oldData, oldCommitted, newOsBytes);
        if (!tailOk) {
            LumenArenaNoteFallback();
        } else if (LumenArenaBeginKeepFree(oldData)) {
            // Ownership transfer boundary (Rule 2: Keep-Free handshake).
            // Once reallocFn(oldData, 0) executes, NEVER return FallbackToStock on oldData.
            reallocFn(oldData, 0, kLumenGroupAlign);
            if (!LumenArenaCheckFreeAcked(oldData)) {
                LumenArenaAbortKeepFree(oldData);
                LumenArenaNoteFallback();
                // FreeHook did not acknowledge, but Binned2 may already have retired oldData logically.
                // Recover with a fresh non-reissue allocation while oldData's mapping is still intact; never hand
                // oldData back to stock ResizeGrow.
                void* const recPtr = reallocFn(nullptr, static_cast<size_t>(newBytes64), kLumenGroupAlign);
                if (recPtr == oldData) {
                    LumenArenaCompleteSameAddr(oldData, newOsBytes);
                    *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = newMax;
                    if (outWorkers) *outWorkers = 0;
                    if (outAsyncFree) *outAsyncFree = false;
                    return LumenGrowStatus::Handled;
                }
                if (recPtr) {
                    const uint32_t workers = copyPayload(recPtr, oldData);
                    dataSlot[0] = recPtr;
                    *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = newMax;
                    if (outWorkers) *outWorkers = workers;
                    if (outAsyncFree) *outAsyncFree = false;
                    return LumenGrowStatus::Handled;
                }
                Log("[lumen_arena] unacknowledged keep-free followed by null recovery alloc (%zu B): skipping stock ResizeGrow",
                    static_cast<size_t>(newBytes64));
                return LumenGrowStatus::PostFreeFailed;
            }
            // Post-free stage: FreeHook confirmed Binned2 has logically retired oldData.
            // Rule 4: Reissue handshake.
            LumenArenaArmReissue(oldData, newOsBytes);
            void* const newPtr = reallocFn(nullptr, static_cast<size_t>(newBytes64), kLumenGroupAlign);
            const bool reissued = LumenArenaDisarmReissue();
            if (newPtr == oldData && reissued) {
                *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = newMax;
                LumenArenaNoteInPlaceGrow(copyBytes);
                if (outWorkers) *outWorkers = 0;
                if (outAsyncFree) *outAsyncFree = false;
                if (outInPlace) *outInPlace = true;
                return LumenGrowStatus::Handled;
            }
            LumenArenaNoteFallback();
            // Unconsumed reissue returned oldData itself as the new live pointer -> NEVER copy over self or retire it!
            if (newPtr == oldData) {
                LumenArenaCompleteSameAddr(oldData, newOsBytes);
                *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = newMax;
                if (outWorkers) *outWorkers = 0;
                if (outAsyncFree) *outAsyncFree = false;
                return LumenGrowStatus::Handled;
            }
            // Distinct live allocation returned: copy from still-mapped oldData, publish newPtr, retire oldData if unconsumed.
            if (newPtr) {
                const uint32_t workers = copyPayload(newPtr, oldData);
                dataSlot[0] = newPtr;
                *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = newMax;
                if (!reissued) LumenArenaRetireAndFree(oldData);
                if (outWorkers) *outWorkers = workers;
                if (outAsyncFree) *outAsyncFree = false;
                return LumenGrowStatus::Handled;
            }
            // Post-free null allocation after completed logical free -> NEVER return FallbackToStock on retired oldData!
            if (!reissued) LumenArenaRetireAndFree(oldData);
            dataSlot[0] = nullptr;
            *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = 0;
            Log("[lumen_arena] post-free reissue returned null (%zu B): retired old mapping and skipped stock ResizeGrow",
                static_cast<size_t>(newBytes64));
            return LumenGrowStatus::PostFreeFailed;
        } else {
            LumenArenaNoteFallback();
        }
        // Tail commit (or BeginKeepFree) failed pre-free: oldData is completely intact; fall through to Path B or stock.
        if (copyBytes < g_parallelMinBytes) return LumenGrowStatus::FallbackToStock;
    }

    // Path B: Pre-free arena creation (>= 32 MiB) or existing parallel-copy realloc.
    if (wantArenaCreate) {
        LumenArenaArmCreate(newOsBytes, arenaReserve);
    }
    void* const newData = reallocFn(nullptr, static_cast<size_t>(newBytes64), kLumenGroupAlign);
    if (wantArenaCreate) {
        void* const created = LumenArenaDisarmCreate();
        if (created && newData != created) {
            LumenArenaRetireAndFree(created);
        }
    }
    if (!newData) return LumenGrowStatus::FallbackToStock;

    if (newData == oldData) {
        *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = newMax;
        if (outWorkers) *outWorkers = 0;
        if (outAsyncFree) *outAsyncFree = false;
        return LumenGrowStatus::Handled;
    }

    const uint32_t workers = copyPayload(newData, oldData);
    dataSlot[0] = newData;
    *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 12) = newMax;

    // Keep production GMalloc frees synchronous so no Win32 threadpool callback can call
    // FMemory::Realloc during engine allocator teardown (OsPageCache already offloads the underlying VirtualFree
    // safely on its OS release thread without touching GMalloc). Keep test-only opt-in for unit tests.
    const size_t testMin = g_testAsyncFreeMinBytes.load(std::memory_order_relaxed);
    const size_t asyncThresh = testMin ? testMin : kLumenAsyncFreeMinBytes;
    const bool allowAsync = g_lumenOn.load(std::memory_order_relaxed) &&
                            copyBytes >= asyncThresh &&
                            (g_testReallocFn != nullptr && g_testAllowAsyncFree.load(std::memory_order_relaxed));
    bool asyncFreed = false;
    if (allowAsync) {
        asyncFreed = TryScheduleLumenAsyncFree(reallocFn, oldData);
    }
    if (!asyncFreed) {
        reallocFn(oldData, 0, kLumenGroupAlign);
    }
    if (outWorkers) *outWorkers = workers;
    if (outAsyncFree) *outAsyncFree = asyncFreed;
    return LumenGrowStatus::Handled;
}

// PrimitiveGroups grows: the game's ResizeGrow sizes the new block from Num (Num + 3/8 Num + 16). We let it size it from
// a larger Num, then put Num back: the array gets more spare capacity, the elements and Num are what the game set.
// Policy: at least double the capacity; and when a new Lumen scene (after a door, a fast travel or a load) already holds
// an eighth of the most this session has needed, go straight to that peak plus a quarter.
// LumenGroupsPrior (2026-11-03, workers lumenwait / lumenprior): in a session's first dense exterior there is no peak yet,
// so the array doubled its way up (15-17 grows to ~2.5M entries) and the last doublings copied 50-100 MB each (the 1.26M
// -> 2.5M copy: 20-63 ms while the render thread waited; a late 1.57M -> 3.15M copy 22 min into a play session). Once a
// scene holds 1/32 of the prior (81,250 entries, a ~6 MiB copy for the default 2.6M), the grow goes straight to the prior.
// It only ever gives a larger block than the rule above (never a smaller one); a grow past the prior uses the rule above.
// The block is committed at once (198 MiB for 2.6M; its pages take RAM only as entries are written), so it is taken only
// while Windows' commit room (available commit + page file growth room, the memory monitor's last sample) stays at least
// g_lumenPriorRoomMB (2x MemoryReliefCommitMB: the level at which MemoryRelief gives memory back again) beyond the block,
// and the available commit alone holds the block (so Windows never has to grow the page file while the Lumen task, and
// the render thread behind it, wait); otherwise this grow doubles as before. Under MemoryRelief's commit level (and on a shared-memory GPU) the whole fix
// runs the game's way (g_lumenOn false), the prior with it.
void LumenGrow(void* array, int32_t oldNum)
{
    auto* const hdr = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(array) + 8);  // [0] ArrayNum, [1] ArrayMax
    const int32_t num = hdr[0];
    g_lumenGrows.fetch_add(1, std::memory_order_relaxed);
    int64_t want = 0;
    if (g_lumenOn.load(std::memory_order_relaxed)) {
        want = int64_t{hdr[1]} * 2;
        const int64_t peak = g_lumenPeakGroups.load(std::memory_order_relaxed);
        if (peak > 0 && num >= peak / 8 && peak + peak / 4 > want) want = peak + peak / 4;
        const int64_t prior = g_lumenGroupsPrior.load(std::memory_order_relaxed);
        if (prior > want && num >= prior / 32) {
            uint64_t room = 0, avail = 0;
            const int64_t test = g_priorTestRoomMB.load(std::memory_order_relaxed);
            bool known = false;
            if (test >= 0) {
                room = static_cast<uint64_t>(test) << 20;
                const int64_t testFree = g_priorTestFreeMB.load(std::memory_order_relaxed);
                avail = testFree >= 0 ? static_cast<uint64_t>(testFree) << 20 : room;
                known = true;
            } else if (test == -1) {
                known = LatestCommitRoom(&room, &avail);
            }
            const uint64_t block = static_cast<uint64_t>(prior) * 80;
            const uint64_t need = block + (static_cast<uint64_t>(g_lumenPriorRoomMB.load(std::memory_order_relaxed)) << 20);
            const bool take = known && room >= need && avail >= block;
            if (take) want = prior;
            (take ? g_priorTaken : g_priorRefused).fetch_add(1, std::memory_order_relaxed);
            g_priorEvtNum.store(num, std::memory_order_relaxed);
            g_priorEvtFrom.store(hdr[1], std::memory_order_relaxed);
            g_priorEvtPrior.store(prior, std::memory_order_relaxed);
            g_priorEvtRoomMB.store(known ? static_cast<int64_t>(room >> 20) : -1, std::memory_order_relaxed);
            g_priorEvtFreeMB.store(known ? static_cast<int64_t>(avail >> 20) : -1, std::memory_order_relaxed);
            g_priorEvtTaken.store(take, std::memory_order_relaxed);
            g_priorSeq.fetch_add(1, std::memory_order_release);
        }
        if (want > kMaxGroupsCapacity) want = kMaxGroupsCapacity;
    }
    const int32_t oldMax = hdr[1];
    LARGE_INTEGER t0{}, t1{};
    QueryPerformanceCounter(&t0);
    const int64_t basis = want * 8 / 11;  // the game's slack turns this into ~want
    const bool enlarged = basis > num;
    const int32_t effNum = enlarged ? static_cast<int32_t>(basis) : num;
    uint32_t parWorkers = 0;
    bool asyncFree = false;
    bool inPlace = false;
    const LumenGrowStatus growStatus = TryParallelLumenGrow(array, oldNum, effNum, oldMax, &parWorkers, &asyncFree, &inPlace);
    if (growStatus == LumenGrowStatus::Handled) {
        if (enlarged) g_lumenGrowsEnlarged.fetch_add(1, std::memory_order_relaxed);
        if (inPlace) g_lumenGrowsInPlace.fetch_add(1, std::memory_order_relaxed);
        else g_lumenGrowsParallel.fetch_add(1, std::memory_order_relaxed);
    } else if (growStatus == LumenGrowStatus::FallbackToStock) {
        if (enlarged) {
            hdr[0] = static_cast<int32_t>(basis);
            reinterpret_cast<GrowFn>(g.lumenGrowOriginal)(array, oldNum);
            hdr[0] = num;
            g_lumenGrowsEnlarged.fetch_add(1, std::memory_order_relaxed);
        } else {
            reinterpret_cast<GrowFn>(g.lumenGrowOriginal)(array, oldNum);
        }
    }
    QueryPerformanceCounter(&t1);
    const int32_t newMax = hdr[1];
    const uint64_t durQpc = t1.QuadPart > t0.QuadPart ? static_cast<uint64_t>(t1.QuadPart - t0.QuadPart) : 0ull;
    if (g_growFreq.QuadPart == 0) QueryPerformanceFrequency(&g_growFreq);
    const uint64_t durUs = g_growFreq.QuadPart ? QpcToMicroseconds(durQpc, static_cast<uint64_t>(g_growFreq.QuadPart)) : 0ull;
    if (durUs >= 1000 || newMax >= 500000) {
        AcquireSRWLockExclusive(&g_growLock);
        g_growRing[g_growHead % kGrowRing] =
            LumenGrowEvt{static_cast<uint64_t>(t1.QuadPart), durQpc, num, oldMax, newMax, static_cast<uint8_t>(enlarged ? 1 : 0),
                         static_cast<uint8_t>(parWorkers > 255 ? 255 : parWorkers), static_cast<uint8_t>(asyncFree ? 1 : 0),
                         static_cast<uint8_t>(inPlace ? 1 : 0)};
        ++g_growHead;
        ReleaseSRWLockExclusive(&g_growLock);
    }
    int32_t peak = g_lumenPeakGroups.load(std::memory_order_relaxed);
    while (num > peak && !g_lumenPeakGroups.compare_exchange_weak(peak, num, std::memory_order_relaxed)) {}
    NoteCapacity(0, array);
}

void* const kRemoveAtHooks[kLumenSites] = {reinterpret_cast<void*>(&LumenRemoveAt<0>), reinterpret_cast<void*>(&LumenRemoveAt<1>),
                                           reinterpret_cast<void*>(&LumenRemoveAt<2>), reinterpret_cast<void*>(&LumenRemoveAt<3>),
                                           reinterpret_cast<void*>(&LumenRemoveAt<4>)};
void* const kShrinkHooks[kLumenSites] = {reinterpret_cast<void*>(&LumenShrink<0>), reinterpret_cast<void*>(&LumenShrink<1>),
                                         reinterpret_cast<void*>(&LumenShrink<2>), reinterpret_cast<void*>(&LumenShrink<3>),
                                         reinterpret_cast<void*>(&LumenShrink<4>)};

// ---- GpuSceneKeepCapacity: the GPU scene buffers' capacity ----

constexpr int kGpuSceneKinds = 3;  // 0 instances (sizes in entries), 1 primitives and 2 payload (sizes in bytes)
const char* const kGpuSceneNames[kGpuSceneKinds] = {"InstanceSceneData", "PrimitiveData", "InstancePayloadData"};
struct KeptBuffer {
    const void* key;     // the buffer member (TRefCountPtr<FRDGPooledBuffer>) inside its FGPUScene
    uint32_t capacity;   // the size the buffer has (what we last let the game use)
    uint32_t need;       // the size the game asked for last time
    uint64_t used;       // g_keptTick at the last call: a scene that is gone stops calling and its slots get reused
    uint64_t lowSinceUs; // QPC us when InstanceSceneData first dropped below 1/4 cap with VRAM headroom (0 = not low)
};
constexpr int kKeptSlots = 16;  // 3 per FGPUScene; slots of scenes that no longer update are reused (oldest first)
constexpr uint64_t kInstanceVramMarginBytes = 1024ull << 20;   // 1 GiB free VRAM required for quarter-hold / dwell
constexpr uint64_t kInstanceShrinkDwellUs = 20ull * 1000000;   // 20 s sustained low demand before shrinking InstanceSceneData
KeptBuffer g_kept[kKeptSlots];
uint64_t g_keptTick = 0;
SRWLOCK g_keptLock = SRWLOCK_INIT;
std::atomic<bool> g_gpuSceneOn{false};
std::atomic<int64_t> g_gsTestVramFree{-1};   // self-test seam: >= 0 overrides LatestGameVram free bytes
std::atomic<uint64_t> g_gsTestNowUs{0};      // self-test seam: clock when g_gsTestVramFree >= 0

uint64_t GpuSceneNowUs()
{
    if (g_gsTestVramFree.load(std::memory_order_relaxed) >= 0) return g_gsTestNowUs.load(std::memory_order_relaxed);
    static const uint64_t freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return static_cast<uint64_t>(f.QuadPart); }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return QpcToMicroseconds(static_cast<uint64_t>(c.QuadPart), freq);
}

bool InstanceVramHeadroomOk()
{
    const int64_t testFree = g_gsTestVramFree.load(std::memory_order_relaxed);
    if (testFree >= 0) return static_cast<uint64_t>(testFree) >= kInstanceVramMarginBytes;
    uint64_t used = 0, budget = 0;
    return LatestGameVram(&used, &budget) && budget > used && (budget - used) >= kInstanceVramMarginBytes;
}

// Gate session-peak regrowth on VRAM headroom whenever VRAM is known (live DXGI or test hook),
// preventing tight-VRAM GPUs from shrinking and immediately jumping straight back to peak; when no DXGI sample exists
// yet (cold startup / headless selftest), fall back to stock GpuSceneKeepCapacity behavior.
bool InstanceVramPeakOk()
{
    const int64_t testFree = g_gsTestVramFree.load(std::memory_order_relaxed);
    if (testFree >= 0) return static_cast<uint64_t>(testFree) >= kInstanceVramMarginBytes;
    uint64_t used = 0, budget = 0;
    if (!LatestGameVram(&used, &budget) || budget == 0) return true;
    return budget > used && (budget - used) >= kInstanceVramMarginBytes;
}
std::atomic<uint64_t> g_gsGrows[kGpuSceneKinds], g_gsShrinks[kGpuSceneKinds], g_gsKept[kGpuSceneKinds];
std::atomic<uint32_t> g_gsLargest[kGpuSceneKinds];
std::atomic<uint64_t> g_gsSlotsReused{0};

using StrideFn = uint32_t (*)();
using ResizeStructuredFn = void* (*)(void* graphBuilder, void** external, uint32_t numBytes, const wchar_t* name);

double GpuSceneMB(int kind, uint32_t size)
{
    const double bytes = kind == 0 ? double(size) * 16.0 * reinterpret_cast<StrideFn>(g.gsStrideFn)() : double(size);
    return bytes / (1024.0 * 1024.0);
}

// The size the game gets for this buffer (sizes are the game's powers of two):
//  - grows: what it asks for, or, once the need is past 1/kGpuScenePeakFraction of the largest this buffer kind had
//    in the session, that largest size at once (after a fast travel or a door the scene fills up again in several
//    doublings, each a new buffer; LumenKeepArrayCapacity's grow policy does the same for Lumen's array);
//  - drops: the kept capacity while the need is above 1/kGpuSceneShrinkDivisor of it, and always for buffers under
//    kGpuSceneSmallMB (the payload buffer flips between two small sizes every frame: the per-view dynamic primitives);
//    below that, what the game asks for.
// `fresh`: the buffer does not exist yet; the game creates it at the size returned. Off: always what the game asks for.
uint32_t GpuSceneKeep(int kind, const void* key, uint32_t need, bool fresh)
{
    AcquireSRWLockExclusive(&g_keptLock);
    KeptBuffer* slot = nullptr;
    for (KeptBuffer& k : g_kept)
        if (k.key == key) { slot = &k; break; }
    if (!slot) {
        KeptBuffer* oldest = &g_kept[0];
        for (KeptBuffer& k : g_kept)
            if (k.used < oldest->used) oldest = &k;
        if (oldest->key) g_gsSlotsReused.fetch_add(1, std::memory_order_relaxed);
        *oldest = {key, 0, 0, 0, 0};
        slot = oldest;
    }
    slot->used = ++g_keptTick;
    uint32_t use = need;
    {
        const bool on = g_gpuSceneOn.load(std::memory_order_relaxed);
        const uint32_t cap = slot->capacity;
        const bool changed = need != slot->need;
        slot->need = need;
        const uint32_t peak = g_gsLargest[kind].load(std::memory_order_relaxed);
        const bool toPeak = on && peak > need && need > peak / kGpuScenePeakFraction &&
                            (kind != 0 || InstanceVramPeakOk());
        const char* const unit = kind == 0 ? " instances" : " bytes";
        if (fresh || cap == 0 || need > cap) {
            const uint32_t policy = toPeak ? peak : need;
            use = on ? BufferFloorGrow(kind, policy, need) : policy;  // InstanceBufferFloor (render/buffer_floor.cpp): off = no change
            if (cap && !fresh) {
                g_gsGrows[kind].fetch_add(1, std::memory_order_relaxed);
                if (GpuSceneMB(kind, use) >= kGpuSceneSmallMB)
                    Log("[gpuscene] %s %u -> %u%s (%.0f -> %.0f MB): %s", kGpuSceneNames[kind], cap, use, unit, GpuSceneMB(kind, cap),
                        GpuSceneMB(kind, use), use == need     ? "the game grows it"
                                               : use != policy ? "grown to InstanceBufferFloor's size"
                                                               : "grown straight to the session's largest");
            }
            slot->capacity = use;
            slot->lowSinceUs = 0;
        } else if (need < cap) {
            const bool primitive = kind == 1;
            const bool instance = kind == 0;
            const bool vramFree = (on && instance) ? InstanceVramHeadroomOk() : false;
            // PrimitiveData holds at >= 1/4 cap; InstanceSceneData also holds at >= 1/4 cap (e.g. 96 MB
            // inside 384 MB) when >= 1 GiB VRAM is free, and applies a 20 s sustained-low dwell below 1/4 so
            // brief fast-travel / teleport / interior dips never ping-pong 384 -> 96 -> 384 MB (22-24 ms RT stall).
            const bool aboveShrinkThreshold = (primitive || vramFree)
                ? (static_cast<uint64_t>(need) * kGpuSceneShrinkDivisor >= static_cast<uint64_t>(cap))
                : (need > cap / kGpuSceneShrinkDivisor);
            const bool holdDirect = on && (aboveShrinkThreshold || GpuSceneMB(kind, cap) < kGpuSceneSmallMB
                                           || BufferFloorHold(kind, need, cap));
            bool holdDwell = false;
            if (!holdDirect && on && instance && vramFree) {
                const uint64_t nowUs = GpuSceneNowUs();
                if (!slot->lowSinceUs) slot->lowSinceUs = nowUs;
                if (nowUs >= slot->lowSinceUs && (nowUs - slot->lowSinceUs) < kInstanceShrinkDwellUs)
                    holdDwell = true;
            }
            if (holdDirect || holdDwell) {
                if (holdDirect) slot->lowSinceUs = 0;
                use = cap;
                if (changed) {
                    g_gsKept[kind].fetch_add(1, std::memory_order_relaxed);
                    if (GpuSceneMB(kind, cap) >= kGpuSceneSmallMB)
                        Log("[gpuscene] %s needs %u%s (%.0f MB): kept at %u (%.0f MB) instead of shrinking%s", kGpuSceneNames[kind],
                            need, unit, GpuSceneMB(kind, need), cap, GpuSceneMB(kind, cap), holdDwell ? " (dwell)" : "");
                }
            } else {
                use = (on && primitive) ? (need * 2u) : need;
                slot->capacity = use;
                slot->lowSinceUs = 0;
                g_gsShrinks[kind].fetch_add(1, std::memory_order_relaxed);
                if (GpuSceneMB(kind, cap) >= kGpuSceneSmallMB)
                    Log("[gpuscene] %s %u -> %u%s (%.0f -> %.0f MB): shrunk", kGpuSceneNames[kind], cap, use, unit,
                        GpuSceneMB(kind, cap), GpuSceneMB(kind, use));
            }
        } else {
            slot->lowSinceUs = 0;
        }
        uint32_t largest = g_gsLargest[kind].load(std::memory_order_relaxed);
        while (slot->capacity > largest &&
               !g_gsLargest[kind].compare_exchange_weak(largest, slot->capacity, std::memory_order_relaxed)) {}
    }
    ReleaseSRWLockExclusive(&g_keptLock);
    return use;
}

// Called by the thunk with the game's reserve (edi) and the FGPUScene (rsi); the thunk puts the result in edi.
uint32_t InstanceReserveHook(uint32_t need, const uint8_t* gpuScene)
{
    const void* const buffer = gpuScene + kInstanceBufferOffset;
    return GpuSceneKeep(0, buffer, need, *static_cast<void* const*>(buffer) == nullptr);
}

void* GpuSceneResizeHook(void* graphBuilder, void** external, uint32_t numBytes, const wchar_t* name)
{
    const int kind = name == g.gsName[1] ? 1 : name == g.gsName[2] ? 2 : 0;
    if (kind) numBytes = GpuSceneKeep(kind, external, numBytes, *external == nullptr);
    return reinterpret_cast<ResizeStructuredFn>(g.gsResizeFn)(graphBuilder, external, numBytes, name);
}

// The thunk the first GetDataStrideInFloat4s call goes to (through a stub): edi = InstanceReserveHook(edi, rsi), then on
// to GetDataStrideInFloat4s with the caller's return address. Entered with rsp = 8 mod 16; 28h keeps the call aligned.
constexpr uint8_t kThunkCode[] = {
    0x48, 0x83, 0xEC, 0x28,              // sub rsp,28h
    0x89, 0xF9,                          // mov ecx,edi
    0x48, 0x89, 0xF2,                    // mov rdx,rsi
    0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,  // mov rax,InstanceReserveHook
    0xFF, 0xD0,                          // call rax
    0x89, 0xC7,                          // mov edi,eax
    0x48, 0x83, 0xC4, 0x28,              // add rsp,28h
    0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,  // mov rax,GetDataStrideInFloat4s
    0xFF, 0xE0,                          // jmp rax
};
constexpr size_t kThunkHookImm = 11, kThunkStrideImm = 29, kThunkSize = 64;

// The frame lag for this frame's clean-up (RHI thread): kept, ramping down after the fix was switched off, or the game's.
uint64_t UploadLag(uint64_t gameLag)
{
    const uint32_t keep = g_uploadLag.load(std::memory_order_relaxed);
    if (keep) return keep;
    // LoadPeakKeepsBack: handed back only while the game-thread state is a loading screen (else kept as configured)
    const uint32_t gate = g_uploadGateLag.load(std::memory_order_relaxed);
    if (gate && !LoadPeakHandBackNow()) return gate;
    const uint32_t start = g_uploadRampStart.load(std::memory_order_relaxed);
    const uint32_t frames = g_uploadRampFrames.load(std::memory_order_relaxed);
    if (!start) return gameLag;
    const uint32_t now = g_uploadFrames.load(std::memory_order_relaxed);
    const uint32_t elapsed = now - start;  // wraps when switched off before the first clean-up (start 1, now 0): ends at once
    if (elapsed >= frames) {
        uint32_t expected = start;
        if (g_uploadRampStart.compare_exchange_strong(expected, 0)) {
            if (now < start)  // nothing was kept yet: the game's clean-up from the first frame on
                Log("[upload] kept upload memory: none yet (off before the first clean-up), the game's clean-up from now");
            else
                Log("[upload] kept upload memory handed back over %u frames, oldest first (longest clean-up %.1f ms)", elapsed,
                    g_uploadRampMaxUs.exchange(0) / 1000.0);
        }
        return gameLag;
    }
    const uint64_t from = g_uploadRampFrom.load(std::memory_order_relaxed);
    const uint64_t lag = from - from * elapsed / frames;
    return lag > gameLag ? lag : gameLag;
}

uint64_t UploadMicroseconds()
{
    static const uint64_t freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return static_cast<uint64_t>(f.QuadPart); }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return QpcToMicroseconds(static_cast<uint64_t>(c.QuadPart), freq);
}

void UploadTimed(uint64_t us)
{
    for (std::atomic<uint64_t>* m : {&g_uploadCleanMaxUs, &g_uploadRampMaxUs}) {
        if (m == &g_uploadRampMaxUs && !g_uploadRampStart.load(std::memory_order_relaxed)) continue;
        uint64_t old = m->load(std::memory_order_relaxed);
        while (us > old && !m->compare_exchange_weak(old, us)) {}
    }
}

void UploadBuddyClean(void* allocator, uint64_t frameLag)
{
    g_uploadCleanups.fetch_add(1, std::memory_order_relaxed);
    const uint64_t t0 = UploadMicroseconds();
    reinterpret_cast<BuddyCleanFn>(g.buddyClean)(allocator, UploadLag(frameLag));
    UploadTimed(UploadMicroseconds() - t0);
}

void UploadPoolClean(void* allocator, uint64_t frameLag, bool forceFree)
{
    if (forceFree) {
        g_uploadFreeing.fetch_add(1, std::memory_order_relaxed);
        reinterpret_cast<PoolCleanFn>(g.poolClean)(allocator, frameLag, forceFree);
        return;
    }
    g_uploadFrames.fetch_add(1, std::memory_order_relaxed);
    const uint64_t lag = UploadLag(frameLag);
    if (lag != kKeepForSession) g_uploadFreeing.fetch_add(1, std::memory_order_relaxed);  // spareup: kept pools may go
    const uint64_t t0 = UploadMicroseconds();
    reinterpret_cast<PoolCleanFn>(g.poolClean)(allocator, lag, false);
    UploadTimed(UploadMicroseconds() - t0);
}

uint32_t Rva(const void* p) { return static_cast<uint32_t>(static_cast<const uint8_t*>(p) - Game().base); }

bool InText(const uint8_t* p) { return Game().text.Contains(p) && Game().text.Contains(p + 16); }

const uint8_t* FindWideString(const Section& s, const wchar_t* text)
{
    const size_t bytes = (wcslen(text) + 1) * sizeof(wchar_t);
    const uint8_t* hit = nullptr;
    for (const uint8_t* p = s.begin; p + bytes <= s.end; p += 2) {
        if (memcmp(p, text, bytes) != 0) continue;
        if (hit) return nullptr;
        hit = p;
    }
    return hit;
}

// The int an FAutoConsoleVariableRef registers under this name, or nullptr: lea rdx,[name] with the nearest
// lea r8,[global] at most kRegisterLookBack bytes before it (D3D12: adjacent; Chaos: a mov [rsp+20h],0 in between).
volatile LONG* RegisteredIntCvar(const wchar_t* text)
{
    const GameModule& game = Game();
    const uint8_t* name = FindWideString(game.rdata, text);
    if (!name) return nullptr;
    const Pattern leaR8 = ParsePattern(kLeaR8Pattern);
    uint8_t* global = nullptr;
    int n = 0;
    for (uint8_t* r : FindAll(game.text, ParsePattern(kLeaRdxPattern))) {
        if (RipTarget(r, 3, 7) != name) continue;
        uint8_t* found = nullptr;
        for (uint8_t* at = r - leaR8.size(); at >= r - kRegisterLookBack && !found; --at)
            if (MatchesAt(at, leaR8)) found = RipTarget(at, 3, 7);
        if (!found) continue;
        global = found;
        ++n;
    }
    if (n != 1 || global < game.base || global + 4 > game.base + game.sizeOfImage || game.text.Contains(global) ||
        game.rdata.Contains(global) || (reinterpret_cast<uintptr_t>(global) & 3) != 0)
        return nullptr;
    return reinterpret_cast<volatile LONG*>(global);
}

bool IsResizeShrink(const uint8_t* f)
{
    if (!InText(f) || !MatchesAt(f, ParsePattern(kResizeShrinkEntry))) return false;
    bool movRbx = false;
    for (size_t i = 6; i + 3 <= kMovRbxSearch && !movRbx; ++i) movRbx = MatchesAt(f + i, ParsePattern(kMovRbxRcx));
    if (!movRbx) return false;
    for (size_t i = 0; i + 4 <= kShrinkSlackSearch; ++i)
        if (f[i] == 0x00 && f[i + 1] == 0x40 && f[i + 2] == 0x00 && f[i + 3] == 0x00) return true;
    return false;
}

bool FindLumen()
{
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kLumenShrinkPattern));
    if (hits.size() != kLumenSites || hits.back() - hits.front() > static_cast<ptrdiff_t>(kLumenSpan)) {
        Log("[lumen] ResetAndConsolidate shrink calls found %zu times (expected %d close together): LumenKeepArrayCapacity unavailable",
            hits.size(), kLumenSites);
        return false;
    }
    int removeAts = 0, shrinks = 0;
    for (int i = 0; i < kLumenSites; ++i) {
        uint8_t* const call = hits[i];
        uint8_t* const target = RipTarget(call, 1, 5);
        const bool removeAt = MatchesAt(call - 3, ParsePattern(kAllowShrinking)) && InText(target) &&
                              MatchesAt(target, ParsePattern(kRemoveAtEntry));
        const bool shrink = !removeAt && IsResizeShrink(target);
        if (!removeAt && !shrink) {
            Log("[lumen] call at exe+0x%X (-> exe+0x%X) is neither RemoveAt(.., true) nor ResizeShrink: LumenKeepArrayCapacity unavailable",
                Rva(call), Rva(target));
            return false;
        }
        g.lumenCall[i] = call;
        g.lumenOriginal[i] = target;
        g.lumenIsRemoveAt[i] = removeAt;
        (removeAt ? removeAts : shrinks)++;
    }
    if (removeAts != 2 || shrinks != 3) {
        Log("[lumen] %d RemoveAt and %d ResizeShrink calls (expected 2 and 3): LumenKeepArrayCapacity unavailable", removeAts, shrinks);
        return false;
    }
    g.lumenFound = true;
    Log("[lumen] ResetAndConsolidate shrink calls at exe+0x%X, 0x%X, 0x%X, 0x%X, 0x%X (RemoveAt exe+0x%X/0x%X, ResizeShrink x3)",
        Rva(hits[0]), Rva(hits[1]), Rva(hits[2]), Rva(hits[3]), Rva(hits[4]),
        Rva(g.lumenOriginal[g.lumenIsRemoveAt[0] ? 0 : 3]), Rva(g.lumenOriginal[g.lumenIsRemoveAt[3] ? 3 : 0]));

    // Optional: the PrimitiveGroups grow (without it only shrinking is avoided).
    const auto grows = FindAll(game.text, ParsePattern(kLumenGrowPattern));
    if (grows.size() == 1) {
        uint8_t* const call = grows[0] + kLumenGrowCall;
        uint8_t* const target = RipTarget(call, 1, 5);
        bool size80 = false;
        if (InText(target) && MatchesAt(target, ParsePattern(kResizeGrowEntry)))
            for (size_t i = 0; i + 6 <= kResizeGrowSearch && !size80; ++i) size80 = MatchesAt(target + i, ParsePattern(kElementSize80));
        if (size80) {
            g.lumenGrowCall = call;
            g.lumenGrowOriginal = target;
            g.lumenGrowDiscovered = target;
            const auto grows2 = FindAll(game.text, ParsePattern(kLumenGrowPattern2));
            if (grows2.size() == 1) {
                uint8_t* const call2 = grows2[0] + kLumenGrowCall2;
                if (RipTarget(call2, 1, 5) == target) g.lumenGrowCall2 = call2;
            }
            // Discover FMemory::QuantizeSize, ResizeAllocation, and FMemory::Realloc directly from ResizeGrow for parallel large copies.
            Section growBody{target, (std::min)(target + kResizeGrowSearch, game.text.end)};
            const auto alignHits = FindAll(growBody, ParsePattern(kAlign8Store));
            const auto qHits = FindAll(growBody, ParsePattern(kGrowQuantizeCall));
            const auto raHits = FindAll(growBody, ParsePattern(kGrowResizeAllocCall));
            if (alignHits.size() == 1 && qHits.size() == 1 && raHits.size() == 1) {
                uint8_t* const qFn = RipTarget(qHits[0] + 9, 1, 5);
                uint8_t* const raFn = RipTarget(raHits[0] + 8, 1, 5);
                if (InText(qFn) && MatchesAt(qFn, ParsePattern(kQuantizeEntry)) && InText(raFn)) {
                    Section raBody{raFn, (std::min)(raFn + 0x50, game.text.end)};
                    const auto rHits = FindAll(raBody, ParsePattern(kResizeAllocReallocCall));
                    if (rHits.size() == 1) {
                        uint8_t* const rFn = RipTarget(rHits[0] + 4, 1, 5);
                        Section rBody{rFn, (std::min)(rFn + 0x55, game.text.end)};
                        if (InText(rFn) && MatchesAt(rFn, ParsePattern(kFMemoryReallocEntry)) &&
                            !FindAll(rBody, ParsePattern(kFMemoryReallocTail)).empty()) {
                            g.lumenQuantizeFn = qFn;
                            g.lumenResizeAllocFn = raFn;
                            g.lumenReallocFn = rFn;
                        }
                    }
                }
            }
            Log("[lumen] PrimitiveGroups grow at exe+0x%X%s (AddSpan exe+0x%X; ResizeGrow exe+0x%X, 80-byte elements; parallel realloc %s: Quantize exe+0x%X, ResizeAlloc exe+0x%X, Realloc exe+0x%X)",
                Rva(call), g.lumenGrowCall2 ? " + AddSpan" : "", g.lumenGrowCall2 ? Rva(g.lumenGrowCall2) : 0u, Rva(target),
                (g.lumenQuantizeFn && g.lumenReallocFn) ? "ready" : "off",
                g.lumenQuantizeFn ? Rva(g.lumenQuantizeFn) : 0u,
                g.lumenResizeAllocFn ? Rva(g.lumenResizeAllocFn) : 0u,
                g.lumenReallocFn ? Rva(g.lumenReallocFn) : 0u);
        } else {
            Log("[lumen] PrimitiveGroups grow call at exe+0x%X does not go to the expected ResizeGrow: grows stay as they are", Rva(call));
        }
    } else {
        Log("[lumen] PrimitiveGroups grow found %zu times (expected 1): grows stay as they are", grows.size());
    }
    return true;
}

bool FindUpload()
{
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kEndFramePattern));
    if (hits.size() != 1) {
        Log("[upload] upload heap clean-up in FD3D12Adapter::EndFrame found %zu times (expected 1): UploadMemoryKeep unavailable",
            hits.size());
        return false;
    }
    uint8_t* const at = hits[0];
    void** const enter = FindImportSlot(game.base, "KERNEL32.dll", "EnterCriticalSection");
    void** const leave = FindImportSlot(game.base, "KERNEL32.dll", "LeaveCriticalSection");
    if (!enter || !leave || reinterpret_cast<void**>(RipTarget(at + kEnterCall, 2, 6)) != enter ||
        reinterpret_cast<void**>(RipTarget(at + kLeaveCall, 2, 6)) != leave) {
        Log("[upload] the clean-up at exe+0x%X is not locked by Enter/LeaveCriticalSection: UploadMemoryKeep unavailable", Rva(at));
        return false;
    }
    uint8_t* const buddy = RipTarget(at + kSmallBlockCall, 1, 5);
    uint8_t* const pool = RipTarget(at + kBigBlockCall, 1, 5);
    if (RipTarget(at + kFastConstantCall, 1, 5) != buddy || pool == buddy || !InText(buddy) || !InText(pool)) {
        Log("[upload] clean-up calls at exe+0x%X do not have the expected targets: UploadMemoryKeep unavailable", Rva(at));
        return false;
    }
    g.uploadCall[0] = at + kSmallBlockCall;
    g.uploadCall[1] = at + kBigBlockCall;
    g.uploadCall[2] = at + kFastConstantCall;
    g.buddyClean = buddy;
    g.poolClean = pool;

    // d3d12.FastAllocator.MinPagesToRetain (optional: without it only the pool lag is kept)
    if ((g.minPages = RegisteredIntCvar(L"d3d12.FastAllocator.MinPagesToRetain")) != nullptr) g.minPagesOriginal = *g.minPages;
    if (!g.minPages) Log("[upload] d3d12.FastAllocator.MinPagesToRetain not found: fast-allocator pages are released as before");
    g.uploadFound = true;
    Log("[upload] EndFrame clean-up at exe+0x%X (pool allocator exe+0x%X, buddy allocators exe+0x%X); "
        "d3d12.FastAllocator.MinPagesToRetain %s exe+0x%X (%ld)",
        Rva(at), Rva(pool), Rva(buddy), g.minPages ? "at" : "missing", g.minPages ? Rva(const_cast<LONG*>(g.minPages)) : 0,
        g.minPages ? g.minPagesOriginal : 0L);
    return true;
}

constexpr size_t kRegion = 0x20000, kStubSize = 14;

// Unpublished per-feature RW stub region; populated completely before a SINGLE SealExecMemoryOrFree call.
// Published RX pages are NEVER downgraded back to PAGE_READWRITE.
struct StubRegion {
    uint8_t* base = nullptr;
    size_t used = 0;
    uintptr_t slots[16] = {};
    uint8_t* thunk = nullptr;
};

// Writes a stub "jmp [rip+0]; dq hook" into an UNPUBLISHED RW StubRegion at the original target's address modulo 64 KB
// (in either half of the region), so the redirected rel32 keeps its low 16 bits. Returns nullptr if both places are taken.
uint8_t* PlaceStubUnsealed(StubRegion& r, const uint8_t* original, void* hook)
{
    if (!r.base || !original || !hook) return nullptr;
    const uintptr_t low = reinterpret_cast<uintptr_t>(original) & 0xFFFF;
    const uintptr_t regionBase = reinterpret_cast<uintptr_t>(r.base);
    for (uintptr_t half = 0; half < kRegion; half += 0x10000) {
        const uintptr_t at = regionBase + half + low;
        if (at + kStubSize > regionBase + kRegion) continue;
        bool taken = false;
        for (size_t i = 0; i < r.used; ++i)
            if (at < r.slots[i] + kStubSize && r.slots[i] < at + kStubSize) taken = true;
        const uintptr_t thunk = reinterpret_cast<uintptr_t>(r.thunk);
        if (thunk && at < thunk + kThunkSize && thunk < at + kStubSize) taken = true;
        if (taken) continue;
        auto* const stub = reinterpret_cast<uint8_t*>(at);
        const uint8_t jmp[6] = {0xFF, 0x25, 0, 0, 0, 0};
        memcpy(stub, jmp, sizeof jmp);
        memcpy(stub + sizeof jmp, &hook, sizeof hook);
        if (r.used < sizeof r.slots / sizeof r.slots[0]) r.slots[r.used++] = at;
        return stub;
    }
    return nullptr;
}

bool MakeRelCall5(const uint8_t* callSite, const uint8_t* target, uint8_t outInsn[5]) noexcept
{
    if (!callSite || !target) return false;
    const int64_t rel = target - (callSite + 5);
    if (rel != static_cast<int32_t>(rel)) return false;
    outInsn[0] = 0xE8;
    const int32_t rel32 = static_cast<int32_t>(rel);
    memcpy(outInsn + 1, &rel32, sizeof rel32);
    return true;
}

// Commits a batch of 5-byte E8 call redirects against an already-sealed RX region.
// - At start-up (beforeGameCode): uses ApplyPatchTransaction with full snapshot verification, reverse rollback, and
//   torn-instruction fail-fast enforcement.
// - While live (!beforeGameCode): requires EVERY full 5-byte call instruction to fit inside one aligned 8-byte qword
//   before touching any site, publishes via full-instruction CommitSingleSiteAtomic, and rolls back earlier sites ONLY
//   via TryRestoreOwnedAtomicFull (comparing all 5 bytes so no competing writer is ever mixed or overwritten).
bool CommitCallBatch(uint8_t* const* calls, const uint8_t* const* originals, uint8_t* const* stubs, size_t count,
                     bool beforeGameCode, uint8_t* regionBase, const char* tag, const rollback::RollbackOps& ops,
                     rollback::RollbackOutcome* outRo = nullptr)
{
    constexpr size_t kMaxBatch = 8;
    const auto freeFn = ops.freeCode ? ops.freeCode : &FreeOwnCode;
    if (count == 0 || count > kMaxBatch) {
        if (regionBase) (void)freeFn(regionBase);
        return false;
    }

    uint8_t origInsn[kMaxBatch][5]{};
    uint8_t patchInsn[kMaxBatch][5]{};
    for (size_t i = 0; i < count; ++i) {
        if (!MakeRelCall5(calls[i], originals[i], origInsn[i]) ||
            !MakeRelCall5(calls[i], stubs[i], patchInsn[i]) ||
            !rollback::SafeBytesEqual(calls[i], origInsn[i], 5)) {
            if (regionBase) (void)freeFn(regionBase);
            return false;
        }
        if (!beforeGameCode && !WriteCodeAtomicFits(calls[i], 5)) {
            if (regionBase) (void)freeFn(regionBase);
            return false;
        }
    }

    if (beforeGameCode) {
        rollback::PatchSite sites[kMaxBatch]{};
        for (size_t i = 0; i < count; ++i) {
            sites[i] = rollback::PatchSite::MakeCodeWithOrig(calls[i], origInsn[i], patchInsn[i], 5);
        }
        const rollback::RollbackOutcome ro = rollback::ApplyPatchTransaction(
            std::span<const rollback::PatchSite>(sites, count), regionBase, {}, /*liveExposed=*/false, tag, ops);
        if (outRo) *outRo = ro;
        return ro.applied;
    }

    // Live (!beforeGameCode): full-instruction atomic CAS per site with owned rollback on partial failure.
    rollback::RollbackOutcome agg{};
    for (size_t i = 0; i < count; ++i) {
        const rollback::RollbackOutcome step = rollback::CommitSingleSiteAtomic(
            calls[i], origInsn[i], patchInsn[i], 5, /*beforeGameCode=*/false, /*codeBase=*/nullptr, {}, tag, ops);
        if (!step.applied) {
            agg.failedSite = i;
            agg.attemptedSites = i + step.attemptedSites;
            agg.lostCas = step.lostCas;
            agg.foreignChanged = step.foreignChanged;
            size_t unrestored = step.unrestoredSites;
            for (size_t rev = i; rev > 0; --rev) {
                const size_t j = rev - 1;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(calls[j]);
                auto* const q = reinterpret_cast<volatile LONG64*>(addr & ~uintptr_t{7});
                bool foreign = false;
                const bool ok = rollback::TryRestoreOwnedAtomicFull(q, addr, 5, patchInsn[j], origInsn[j], ops, &foreign);
                if (foreign) agg.foreignChanged = true;
                if (!ok || !rollback::SafeBytesEqual(calls[j], origInsn[j], 5)) ++unrestored;
            }
            agg.unrestoredSites = unrestored;
            agg.allRestored = (unrestored == 0);
            const bool neverPublished = (i == 0 && step.attemptedSites == 0);
            if (regionBase) {
                if (neverPublished) {
                    rollback::SafeDeregisterAndFree(regionBase, /*allRestored=*/true, /*liveExposed=*/false, {}, &agg, ops, tag);
                } else {
                    agg.liveRetained = true;
                    agg.canClearOriginals = false;
                    agg.codeFreed = false;
                }
            }
            if (outRo) *outRo = agg;
            return false;
        }
    }
    agg.applied = true;
    agg.attemptedSites = count;
    if (outRo) *outRo = agg;
    return true;
}

uint8_t* AllocStubRegion(const char* tag)
{
    uint8_t* const mem = AllocNearGame(kRegion);
    if (!mem) Log("[%s] no free memory near the game's code for the call stubs: fix unavailable", tag);
    return mem;
}

// The first call target within `search` bytes after `from` that is `fn` (an E8 byte inside another instruction gives
// some other target and is skipped).
uint8_t* CallTo(uint8_t* from, size_t search, const void* fn)
{
    for (uint8_t* p = from; p < from + search; ++p)
        if (*p == 0xE8 && RipTarget(p, 1, 5) == fn) return p;
    return nullptr;
}

bool FindGpuScene()
{
    const GameModule& game = Game();
    const auto hits = FindAll(game.text, ParsePattern(kGpuSceneReservePattern));
    if (hits.size() != 2) {
        Log("[gpuscene] UpdateBufferState's instance reserve found %zu times (expected 2): GpuSceneKeepCapacity unavailable", hits.size());
        return false;
    }
    const wchar_t* const names[kGpuSceneKinds] = {L"GPUScene.InstanceSceneData", L"GPUScene.PrimitiveData",
                                                   L"GPUScene.InstancePayloadData"};
    for (int k = 0; k < kGpuSceneKinds; ++k) g.gsName[k] = reinterpret_cast<const wchar_t*>(FindWideString(game.rdata, names[k]));
    uint8_t* stride = RipTarget(hits[0] + kGpuSceneStrideCall, 1, 5);
    uint8_t* const soa = RipTarget(hits[0] + kGpuSceneSoaCall, 1, 5);
    bool ok = g.gsName[0] && g.gsName[1] && g.gsName[2] && InText(stride) && MatchesAt(stride, ParsePattern(kStrideFn)) && InText(soa);
    for (int i = 0; i < 2 && ok; ++i) {
        ok = RipTarget(hits[i] + kGpuSceneStrideCall, 1, 5) == stride && RipTarget(hits[i] + kGpuSceneStrideCall2, 1, 5) == stride &&
             RipTarget(hits[i] + kGpuSceneNameLea, 3, 7) == reinterpret_cast<const uint8_t*>(g.gsName[0]) &&
             RipTarget(hits[i] + kGpuSceneSoaCall, 1, 5) == soa;
        g.gsStrideCall[i] = hits[i] + kGpuSceneStrideCall;
    }
    if (!ok) {
        Log("[gpuscene] instance reserve at exe+0x%X / exe+0x%X: calls or name not as expected: GpuSceneKeepCapacity unavailable",
            Rva(hits[0]), Rva(hits[1]));
        return false;
    }
    // the primitive and payload buffers: lea r9,[name] near each reserve site, then the call to the resize function
    const Pattern lea = ParsePattern(kLeaR9Pattern);
    uint8_t* resize = nullptr;
    int found = 0;
    for (int k = 1; k < kGpuSceneKinds && ok; ++k) {
        int n = 0;
        for (int i = 0; i < 2 && ok; ++i) {
            for (uint8_t* p = hits[i] - kNameLeaSearch; p < hits[i] + kNameLeaSearch; ++p) {
                if (!MatchesAt(p, lea) || RipTarget(p, 3, 7) != reinterpret_cast<const uint8_t*>(g.gsName[k])) continue;
                if (!resize)
                    for (uint8_t* q = p + lea.size(); q < p + lea.size() + kNameCallSearch && !resize; ++q)
                        if (*q == 0xE8 && InText(RipTarget(q, 1, 5)) && MatchesAt(RipTarget(q, 1, 5), ParsePattern(kResizeStructuredEntry)))
                            resize = RipTarget(q, 1, 5);
                uint8_t* const call = resize ? CallTo(p + lea.size(), kNameCallSearch, resize) : nullptr;
                if (!call || n >= 2 || found >= 4) { ok = false; break; }
                g.gsResizeCall[found++] = call;
                ++n;
            }
        }
        ok = ok && n == 2;
    }
    if (!ok || found != 4) {
        Log("[gpuscene] the primitive and payload buffer resizes were not found where expected: GpuSceneKeepCapacity unavailable");
        return false;
    }
    g.gsStrideFn = stride;
    g.gsResizeFn = resize;
    g.gpuSceneFound = true;
    Log("[gpuscene] UpdateBufferState: instance reserve calls exe+0x%X / exe+0x%X (GetDataStrideInFloat4s exe+0x%X, SOA resize "
        "exe+0x%X, buffer +0x%zX), primitive/payload resizes exe+0x%X / 0x%X / 0x%X / 0x%X (exe+0x%X)",
        Rva(g.gsStrideCall[0]), Rva(g.gsStrideCall[1]), Rva(stride), Rva(soa), kInstanceBufferOffset, Rva(g.gsResizeCall[0]),
        Rva(g.gsResizeCall[1]), Rva(g.gsResizeCall[2]), Rva(g.gsResizeCall[3]), Rva(resize));
    return true;
}

// Writes the reserve thunk at the end of an UNPUBLISHED RW StubRegion (PlaceStubUnsealed keeps clear of it).
uint8_t* PlaceGpuThunkUnsealed(StubRegion& r)
{
    if (!r.base) return nullptr;
    auto* const at = r.base + kRegion - kThunkSize;
    for (size_t i = 0; i < r.used; ++i)
        if (reinterpret_cast<uintptr_t>(at) < r.slots[i] + kStubSize && r.slots[i] < reinterpret_cast<uintptr_t>(at) + kThunkSize)
            return nullptr;
    uint8_t code[sizeof kThunkCode];
    memcpy(code, kThunkCode, sizeof code);
    const void* const hook = reinterpret_cast<const void*>(&InstanceReserveHook);
    memcpy(code + kThunkHookImm, &hook, sizeof hook);
    memcpy(code + kThunkStrideImm, &g.gsStrideFn, sizeof g.gsStrideFn);
    memcpy(at, code, sizeof code);
    r.thunk = at;
    return at;
}

}  // namespace

bool ApplyGpuSceneKeepCapacityFix(bool beforeGameCode)
{
    if (g.gpuSceneInstalled) return true;
    if (!g.gpuSceneFound && !FindGpuScene()) return false;
    StubRegion r{};
    r.base = AllocStubRegion("gpuscene");
    if (!r.base) return false;
    uint8_t* const thunk = PlaceGpuThunkUnsealed(r);
    uint8_t* const strideStub = thunk ? PlaceStubUnsealed(r, static_cast<const uint8_t*>(g.gsStrideFn), thunk) : nullptr;
    uint8_t* const resizeStub = PlaceStubUnsealed(r, static_cast<const uint8_t*>(g.gsResizeFn), reinterpret_cast<void*>(&GpuSceneResizeHook));
    if (!thunk || !strideStub || !resizeStub) {
        FreeOwnCode(r.base);
        Log("[gpuscene] no room for the thunk or the call stubs: GpuSceneKeepCapacity unavailable");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(r.base, kRegion, "gpuscene")) return false;
    // All six or none: the two template instances must agree on the sizes, or each would resize what the other kept.
    uint8_t* const calls[6] = {g.gsStrideCall[0], g.gsStrideCall[1], g.gsResizeCall[0], g.gsResizeCall[1], g.gsResizeCall[2], g.gsResizeCall[3]};
    const uint8_t* const originals[6] = {
        static_cast<const uint8_t*>(g.gsStrideFn), static_cast<const uint8_t*>(g.gsStrideFn),
        static_cast<const uint8_t*>(g.gsResizeFn), static_cast<const uint8_t*>(g.gsResizeFn),
        static_cast<const uint8_t*>(g.gsResizeFn), static_cast<const uint8_t*>(g.gsResizeFn),
    };
    uint8_t* const stubs[6] = {strideStub, strideStub, resizeStub, resizeStub, resizeStub, resizeStub};
    rollback::RollbackOutcome ro{};
    if (!CommitCallBatch(calls, originals, stubs, 6, beforeGameCode, r.base, "gpuscene", rollback::RollbackOps{}, &ro)) {
        Log("[gpuscene] could not switch call %zu (restored=%d): GpuSceneKeepCapacity unavailable",
            ro.failedSite, ro.allRestored ? 1 : 0);
        return false;
    }
    g.gpuSceneRegion = r.base;
    g.gsThunk = thunk;
    g.gpuSceneInstalled = true;
    Log("[gpuscene] GpuSceneKeepCapacity installed (2 reserve calls through the thunk at %p, 4 resize calls redirected)", static_cast<void*>(g.gsThunk));
    return true;
}

void SetGpuSceneKeepCapacityEnabled(bool enabled)
{
    if (g_gpuSceneOn.exchange(enabled) != enabled && g.gpuSceneInstalled)
        Log("[gpuscene] keep buffer capacity %s", enabled ? "enabled (shrink only at a quarter of the need)" : "disabled (buffers resize as before)");
}


bool GpuSceneInfo(GpuSceneFixInfo* out)
{
    if (!g.gpuSceneFound) return false;
    *out = {};
    for (int i = 0; i < 2; ++i) out->strideCall[i] = g.gsStrideCall[i];
    for (int i = 0; i < 4; ++i) out->resizeCall[i] = g.gsResizeCall[i];
    out->strideFn = static_cast<uint8_t*>(g.gsStrideFn);
    out->resizeFn = static_cast<uint8_t*>(g.gsResizeFn);
    out->thunk = g.gsThunk;
    out->resizeHook = reinterpret_cast<void*>(&GpuSceneResizeHook);
    for (int k = 0; k < 3; ++k) out->name[k] = g.gsName[k];
    return true;
}

void GpuSceneTestOriginals(void* stride, void* resize)
{
    if (stride) {
        g.gsStrideFn = stride;
        if (g.gsThunk) {  // the thunk's jump target as well
            DWORD old;
            if (VirtualProtect(g.gsThunk, kThunkSize, PAGE_EXECUTE_READWRITE, &old)) {
                memcpy(g.gsThunk + kThunkStrideImm, &stride, sizeof stride);
                (void)rollback::SealExecMemory(g.gsThunk, kThunkSize);
            }
        }
    }
    if (resize) g.gsResizeFn = resize;
}

bool ApplyLumenKeepCapacityFix(bool beforeGameCode)
{
    if (g.lumenInstalled) return true;
    if (!g.lumenFound && !FindLumen()) return false;
    StubRegion r{};
    r.base = AllocStubRegion("lumen");
    if (!r.base) return false;
    uint8_t* stubs[kLumenSites]{};
    const uint8_t* originals[kLumenSites]{};
    for (int i = 0; i < kLumenSites; ++i) {
        originals[i] = static_cast<const uint8_t*>(g.lumenOriginal[i]);
        stubs[i] = PlaceStubUnsealed(r, originals[i], g.lumenIsRemoveAt[i] ? kRemoveAtHooks[i] : kShrinkHooks[i]);
        if (!stubs[i]) {
            FreeOwnCode(r.base);
            Log("[lumen] no room for call stub %d: LumenKeepArrayCapacity unavailable", i);
            return false;
        }
    }
    // Prepare the optional PrimitiveGroups grow stub in the SAME unpublished region BEFORE sealing once so no published
    // RX page is ever downgraded back to RW.
    uint8_t* growStub = nullptr;
    if (g.lumenGrowCall && g.lumenGrowOriginal) {
        growStub = PlaceStubUnsealed(r, static_cast<const uint8_t*>(g.lumenGrowOriginal), reinterpret_cast<void*>(&LumenGrow));
    }
    if (!rollback::SealExecMemoryOrFree(r.base, kRegion, "lumen")) return false;

    rollback::RollbackOutcome ro{};
    if (!CommitCallBatch(g.lumenCall, originals, stubs, kLumenSites, beforeGameCode, r.base, "lumen", rollback::RollbackOps{}, &ro)) {
        Log("[lumen] could not switch call %zu (%s): LumenKeepArrayCapacity unavailable",
            ro.failedSite, ro.allRestored ? "verified rolled back" : "rollback INCOMPLETE; retaining stubs");
        return false;
    }
    g.lumenRegion = r.base;
    g.lumenInstalled = true;
    Log("[lumen] LumenKeepArrayCapacity installed (5 calls redirected)");
    if (g.lumenGrowCall) {
        const uint8_t* const growOrig = static_cast<const uint8_t*>(g.lumenGrowOriginal);
        if (growStub && CommitCallBatch(&g.lumenGrowCall, &growOrig, &growStub, 1, beforeGameCode, nullptr, "lumen-grow", rollback::RollbackOps{})) {
            bool ok2 = false;
            if (g.lumenGrowCall2) {
                ok2 = CommitCallBatch(&g.lumenGrowCall2, &growOrig, &growStub, 1, beforeGameCode, nullptr, "lumen-grow2", rollback::RollbackOps{});
            }
            Log("[lumen] PrimitiveGroups grow policy installed (inlined + out-of-line AddSpan=%s)", ok2 ? "yes" : "no");
        } else {
            g.lumenGrowCall = nullptr;
            Log("[lumen] could not switch the PrimitiveGroups grow call: grows stay as they are");
        }
    }
    return true;
}

void SetLumenKeepCapacityEnabled(bool enabled)
{
    if (g_lumenOn.exchange(enabled) != enabled && g.lumenInstalled)
        Log("[lumen] keep array capacity %s", enabled ? "enabled" : "disabled (arrays shrink as before)");
}

bool ApplyUploadMemoryKeepFix(bool beforeGameCode)
{
    if (g.uploadInstalled) return true;
    if (!g.uploadFound && !FindUpload()) return false;
    StubRegion r{};
    r.base = AllocStubRegion("upload");
    if (!r.base) return false;
    uint8_t* const buddyStub = PlaceStubUnsealed(r, static_cast<const uint8_t*>(g.buddyClean), reinterpret_cast<void*>(&UploadBuddyClean));
    uint8_t* const poolStub = PlaceStubUnsealed(r, static_cast<const uint8_t*>(g.poolClean), reinterpret_cast<void*>(&UploadPoolClean));
    if (!buddyStub || !poolStub) {
        FreeOwnCode(r.base);
        Log("[upload] no room for the call stubs: UploadMemoryKeep unavailable");
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(r.base, kRegion, "upload")) return false;
    uint8_t* const stubs[3] = {buddyStub, poolStub, buddyStub};
    const uint8_t* const originals[3] = {
        static_cast<const uint8_t*>(g.buddyClean), static_cast<const uint8_t*>(g.poolClean),
        static_cast<const uint8_t*>(g.buddyClean),
    };
    rollback::RollbackOutcome ro{};
    if (!CommitCallBatch(g.uploadCall, originals, stubs, 3, beforeGameCode, r.base, "upload", rollback::RollbackOps{}, &ro)) {
        Log("[upload] could not switch call %zu (restored=%d): UploadMemoryKeep unavailable",
            ro.failedSite, ro.allRestored ? 1 : 0);
        return false;
    }
    g.uploadRegion = r.base;
    g.uploadInstalled = true;
    Log("[upload] UploadMemoryKeep installed (3 clean-up calls redirected)");
    return true;
}

uint32_t UploadKeepLagFor(int keepFrames)
{
    // keepFrames <= 0: for the rest of the session (a frame lag no fence count reaches); 1..20: the game's 20.
    return keepFrames <= 0 ? kKeepForSession : keepFrames > 20 ? static_cast<uint32_t>(keepFrames) : 0;
}

uint64_t UploadLagTest(uint64_t gameLag) { return UploadLag(gameLag); }

uint32_t UploadCleanupFrames() { return g_uploadFrames.load(std::memory_order_relaxed); }
bool UploadPoolFreeingCleanups(uint32_t* n)
{
    *n = g_uploadFreeing.load(std::memory_order_relaxed);
    return g.uploadInstalled;
}
// spareup2 (S-051): UploadMemoryKeep keeps empty upload pools for the session in play now (its own lag, or LoadPeakKeepsBack's gate lag
// outside loading frames), so a pool held for the menu spare is no more than what the keep holds
bool UploadKeepIsSession()
{
    return g.uploadInstalled && (g_uploadLag.load(std::memory_order_relaxed) == kKeepForSession ||
                                 g_uploadGateLag.load(std::memory_order_relaxed) == kKeepForSession);
}

// UploadPagePreGrow (s083build): the fast allocator's page floor now (d3d12.FastAllocator.MinPagesToRetain; -1 = not found), and
// whether UploadMemoryKeep's page floor is ours now (0 = the game's: key off, MemoryRelief)
int UploadMinPagesNow() { return g.minPages ? static_cast<int>(*g.minPages) : -1; }
int UploadPagesKeptNow() { return static_cast<int>(g_uploadPages.load(std::memory_order_relaxed)); }
const volatile LONG* UploadMinPagesCell() { return g.minPages; }

void SetUploadMemoryKeep(bool enabled, int keepFrames, int keepPages, int releaseRampFrames, uint32_t gateLag)
{
    const uint32_t lag = !enabled ? 0 : UploadKeepLagFor(keepFrames);
    g_uploadGateLag.store(enabled ? 0 : gateLag, std::memory_order_relaxed);
    // LoadPeakKeepsBack (gateLag != 0): the page floor stays (S-083: the first burst after the screen finds the pages it found before)
    const LONG pages = (enabled || gateLag) && g.minPages && keepPages > g.minPagesOriginal ? keepPages : 0;
    g_uploadRampFrames = releaseRampFrames > 0 ? static_cast<uint32_t>(releaseRampFrames) : 0;
    const uint32_t oldLag = g_uploadLag.load();
    if (lag) g_uploadRampStart = 0;
    else if (oldLag && g.uploadInstalled && g_uploadRampFrames.load()) {
        // Pools kept so far are at most as old as the clean-ups counted (plus what came before the fix was installed,
        // when it was installed late): start above that, so the first frames release nothing and the oldest go first.
        const uint32_t frames = g_uploadFrames.load();
        const uint64_t from = oldLag == kKeepForSession ? 2ull * frames + 3600 : oldLag;
        g_uploadRampFrom = from;
        g_uploadRampMaxUs = 0;
        g_uploadRampStart = frames ? frames : 1;
        Log("[upload] UploadMemoryKeep off: kept upload memory is handed back over %u frames, oldest first (game: at the next frame)",
            g_uploadRampFrames.load());
    }
    const bool changed = (g_uploadLag.exchange(lag) != lag) | (g_uploadPages.exchange(pages) != pages);
    // The page count is the engine's own console variable: set it while the fix is on (again if Engine.ini or the
    // console changed it back), and when switched off put the game's value back only if it is still ours.
    static LONG written = 0;
    if (g.minPages) {
        if (pages) {
            if (*g.minPages != pages) InterlockedExchange(g.minPages, pages);
            written = pages;
        } else if (written) {
            if (*g.minPages == written) InterlockedExchange(g.minPages, g.minPagesOriginal);
            written = 0;
        }
    }
    if (changed && g.uploadInstalled) {
        if (lag == kKeepForSession)
            Log("[upload] keeping empty upload pools for the rest of the session (game: 20 frames) and up to %ld fast-allocator pages (game: %ld)",
                pages ? pages : g.minPagesOriginal, g.minPagesOriginal);
        else if (lag) Log("[upload] keeping empty upload pools for %u frames (game: 20) and up to %ld fast-allocator pages (game: %ld)",
                     lag, pages ? pages : g.minPagesOriginal, g.minPagesOriginal);
        else if (g_uploadRampStart.load())
            Log("[upload] fast-allocator pages back to the game's %ld; pools follow the game's 20 frames once handed back",
                g.minPagesOriginal);
        else Log("[upload] upload memory released as before (20 frames, %ld pages)", g.minPagesOriginal);
    }
}

// PhysicsTreeTimeSlicing: p.Chaos.AccelerationStructureTimeSlicingMaxQueueSizeBeforeForce (the int behind it, found by its registration).
bool FindChaosTimeSlicing()
{
    if (g.chaosForce) return true;
    g.chaosForce = RegisteredIntCvar(L"p.Chaos.AccelerationStructureTimeSlicingMaxQueueSizeBeforeForce");
    if (!g.chaosForce) {
        Log("[chaos] p.Chaos.AccelerationStructureTimeSlicingMaxQueueSizeBeforeForce not found: PhysicsTreeTimeSlicing unavailable");
        return false;
    }
    g.chaosForceOriginal = *g.chaosForce;
    Log("[chaos] p.Chaos.AccelerationStructureTimeSlicingMaxQueueSizeBeforeForce at exe+0x%X (%ld)",
        Rva(const_cast<LONG*>(g.chaosForce)), g.chaosForceOriginal);
    // The slice sizes (optional: without them PhysicsTreeTimeSlicing is the limit alone). p.IterationsPerTimeSlice is set by a
    // constructor (FBroadPhaseConfig), which may not have run yet when the DLL starts: the game's values are read when
    // the fix first sets them.
    g.chaosIterations = RegisteredIntCvar(L"p.IterationsPerTimeSlice");
    g.chaosCopyBytes = RegisteredIntCvar(L"p.Chaos.AccelerationStructureTimeSlicingMaxBytesCopy");
    if (g.chaosIterations && g.chaosCopyBytes)
        Log("[chaos] p.IterationsPerTimeSlice at exe+0x%X, p.Chaos.AccelerationStructureTimeSlicingMaxBytesCopy at exe+0x%X",
            Rva(const_cast<LONG*>(g.chaosIterations)), Rva(const_cast<LONG*>(g.chaosCopyBytes)));
    else {
        g.chaosIterations = g.chaosCopyBytes = nullptr;
        Log("[chaos] time-slice size variables not found: PhysicsTreeTimeSlicing keeps the game's slice sizes");
    }
    return true;
}

namespace {
// Same rule as the page count: set while on (again if someone changed it), put back when off only if still ours.
// Returns true when it wrote a new value.
bool OwnInt(volatile LONG* var, LONG original, LONG want, LONG& written)
{
    if (!var) return false;
    if (want) {
        const bool change = *var != want;
        if (change) InterlockedExchange(var, want);
        const bool fresh = written != want;
        written = want;
        return change && fresh;
    }
    if (written) {
        if (*var == written) InterlockedExchange(var, original);
        written = 0;
        return true;
    }
    return false;
}

// A slice size: never below the game's own value, which is taken when the fix first sets it (0 = not set up yet: wait).
bool OwnSlice(volatile LONG* var, LONG& original, int64_t configured, bool enabled, LONG& written)
{
    if (!var) return false;
    if (enabled && !written) {
        const LONG current = *var;
        if (current <= 0) return false;
        original = current;
    }
    const LONG want = enabled ? static_cast<LONG>(std::clamp<int64_t>(configured, original, 1000000000)) : 0;
    return OwnInt(var, original, want, written);
}
}  // namespace

void SetChaosTimeSlicing(bool enabled, int sliceIterations, int sliceCopyKB, bool adaptiveCopy)
{
    static LONG writtenForce = 0, writtenIterations = 0, writtenCopy = 0;
    static bool adaptive = false;     // the copy slice is handed to the physics step hook (physics_flush.cpp)
    if (!g.chaosForce) return;
    const LONG force = enabled && kChaosQueueBeforeForce > g.chaosForceOriginal ? kChaosQueueBeforeForce : 0;
    if (OwnInt(g.chaosForce, g.chaosForceOriginal, force, writtenForce)) {
        if (force) Log("[chaos] physics tree rebuilds time-sliced up to %ld queued changes (game: %ld)", force, g.chaosForceOriginal);
        else Log("[chaos] physics tree rebuilds as before (full rebuild above %ld queued changes)", g.chaosForceOriginal);
    }
    const bool a = OwnSlice(g.chaosIterations, g.chaosIterationsOriginal, sliceIterations, enabled, writtenIterations);
    const int64_t copyWanted = static_cast<int64_t>(sliceCopyKB) * 1000;
    bool b = false;
    if (adaptiveCopy && PhysicsStepHooked() && g.chaosCopyBytes) {
        // The step hook sets the variable each step: the game's value while quiet, ours while a rebuild has a backlog.
        if (writtenCopy) b = OwnSlice(g.chaosCopyBytes, g.chaosCopyBytesOriginal, 0, false, writtenCopy);  // fixed -> adaptive
        if (!adaptive && g.chaosCopyBytesOriginal <= 0 && *g.chaosCopyBytes > 0) g.chaosCopyBytesOriginal = *g.chaosCopyBytes;
        if (g.chaosCopyBytesOriginal > 0) {
            const LONG boost = static_cast<LONG>(std::clamp<int64_t>(copyWanted, g.chaosCopyBytesOriginal, 1000000000));
            SetPhysicsCopyAdaptive(g.chaosCopyBytes, g.chaosCopyBytesOriginal, boost, enabled);
            adaptive = enabled;
        }
    } else {
        if (adaptive) {  // adaptive -> fixed
            SetPhysicsCopyAdaptive(g.chaosCopyBytes, g.chaosCopyBytesOriginal, 0, false);
            adaptive = false;
        }
        b = OwnSlice(g.chaosCopyBytes, g.chaosCopyBytesOriginal, copyWanted, enabled, writtenCopy);
    }
    if ((a || b) && g.chaosIterations && g.chaosCopyBytes)
        Log("[chaos] physics tree rebuild slices: %ld elements and %ld bytes of copy per frame (game: %ld and %ld)",
            *g.chaosIterations, *g.chaosCopyBytes, g.chaosIterationsOriginal, g.chaosCopyBytesOriginal);
}

void LogStreamChurnStats()
{
    static uint64_t lastCalls = 0, lastKept = 0;
    const uint64_t calls = g_lumenCalls.load(), kept = g_lumenKept.load();
    if (g.lumenInstalled && calls != lastCalls)
        Log("[lumen] consolidate since last report: %llu shrinking calls, %llu kept the capacity; largest capacity so far: "
            "%s %d, %s %d, %s %d, %s %d, %s %d entries", calls - lastCalls, kept - lastKept,
            kLumenArrayNames[0], g_lumenCapacity[0].load(), kLumenArrayNames[1], g_lumenCapacity[1].load(),
            kLumenArrayNames[2], g_lumenCapacity[2].load(), kLumenArrayNames[3], g_lumenCapacity[3].load(),
            kLumenArrayNames[4], g_lumenCapacity[4].load());
    static uint64_t lastGrows = 0, lastEnlarged = 0, lastParallel = 0, lastInPlace = 0;
    const uint64_t grows = g_lumenGrows.load(), enlarged = g_lumenGrowsEnlarged.load(), par = g_lumenGrowsParallel.load(),
                   inPlace = g_lumenGrowsInPlace.load();
    if (g.lumenGrowCall && grows != lastGrows) {
        LumenArenaStatsOut a{};
        LumenArenaStats(&a);
        Log("[lumen] PrimitiveGroups grows since last report: %llu (%llu given extra room, %llu in-place zero-copy, %llu parallel copy; "
            "LumenGroupsPrior taken %llu, skipped %llu; arena creates %llu, %.1f MB avoided, fallbacks %llu); most entries so far %d",
            grows - lastGrows, enlarged - lastEnlarged, inPlace - lastInPlace, par - lastParallel, g_priorTaken.load(),
            g_priorRefused.load(), static_cast<unsigned long long>(a.creates), a.bytesAvoided / 1048576.0,
            static_cast<unsigned long long>(a.fallbacks), g_lumenPeakGroups.load());
    }
    lastGrows = grows;
    lastEnlarged = enlarged;
    lastParallel = par;
    lastInPlace = inPlace;
    const uint64_t cleanMaxUs = g_uploadCleanMaxUs.exchange(0);
    if (g.uploadInstalled && cleanMaxUs >= 2000)
        Log("[upload] longest upload clean-up since last report: %.1f ms", cleanMaxUs / 1000.0);
    lastCalls = calls;
    lastKept = kept;
    static uint64_t lastGs[kGpuSceneKinds][3] = {};
    bool any = false;
    uint64_t now[kGpuSceneKinds][3];
    for (int k = 0; k < kGpuSceneKinds; ++k) {
        now[k][0] = g_gsGrows[k].load(), now[k][1] = g_gsShrinks[k].load(), now[k][2] = g_gsKept[k].load();
        for (int j = 0; j < 3; ++j) any |= now[k][j] != lastGs[k][j];
    }
    if (g.gpuSceneInstalled && any)
        Log("[gpuscene] since last report (grown / shrunk / kept instead of shrinking): instances %llu/%llu/%llu, primitives "
            "%llu/%llu/%llu, payload %llu/%llu/%llu; largest so far %u instances (%.0f MB), %.0f MB primitives, %.0f MB payload; "
            "slots reused %llu",
            now[0][0] - lastGs[0][0], now[0][1] - lastGs[0][1], now[0][2] - lastGs[0][2], now[1][0] - lastGs[1][0],
            now[1][1] - lastGs[1][1], now[1][2] - lastGs[1][2], now[2][0] - lastGs[2][0], now[2][1] - lastGs[2][1],
            now[2][2] - lastGs[2][2], g_gsLargest[0].load(), GpuSceneMB(0, g_gsLargest[0].load()), GpuSceneMB(1, g_gsLargest[1].load()),
            GpuSceneMB(2, g_gsLargest[2].load()), g_gsSlotsReused.load());
    memcpy(lastGs, now, sizeof now);
}

bool StreamChurnInfo(StreamChurnFixInfo* out)
{
    if (!g.lumenFound && !g.uploadFound) return false;
    *out = {};
    for (int i = 0; i < kLumenSites; ++i) {
        out->lumenCall[i] = g.lumenCall[i];
        out->lumenOriginal[i] = static_cast<uint8_t*>(g.lumenOriginal[i]);
        out->lumenIsRemoveAt[i] = g.lumenIsRemoveAt[i];
    }
    for (int i = 0; i < 3; ++i) out->uploadCall[i] = g.uploadCall[i];
    out->buddyClean = static_cast<uint8_t*>(g.buddyClean);
    out->poolClean = static_cast<uint8_t*>(g.poolClean);
    out->minPages = g.minPages;
    out->minPagesOriginal = g.minPagesOriginal;
    out->chaosForce = g.chaosForce;
    out->chaosForceOriginal = g.chaosForceOriginal;
    out->chaosIterations = g.chaosIterations;
    out->chaosIterationsOriginal = g.chaosIterationsOriginal;
    out->chaosCopyBytes = g.chaosCopyBytes;
    out->chaosCopyBytesOriginal = g.chaosCopyBytesOriginal;
    out->removeAtHook0 = kRemoveAtHooks[0];
    out->lumenGrowCall = g.lumenGrowCall;
    out->lumenGrowOriginal = static_cast<uint8_t*>(g.lumenGrowOriginal);
    out->lumenQuantizeFn = static_cast<uint8_t*>(g.lumenQuantizeFn);
    out->lumenResizeAllocFn = static_cast<uint8_t*>(g.lumenResizeAllocFn);
    out->lumenReallocFn = static_cast<uint8_t*>(g.lumenReallocFn);
    out->growHook = reinterpret_cast<void*>(&LumenGrow);
    out->shrinkHook1 = kShrinkHooks[1];
    out->buddyHook = reinterpret_cast<void*>(&UploadBuddyClean);
    out->poolHook = reinterpret_cast<void*>(&UploadPoolClean);
    return true;
}

void StreamChurnTestOriginals(void* removeAt0, void* shrink1, void* buddy, void* pool, void* grow)
{
    if (grow) {
        g.lumenGrowOriginal = grow;
        g_lumenGrowOverridden = (grow != g.lumenGrowDiscovered);
    }
    if (removeAt0) g.lumenOriginal[0] = removeAt0;
    if (shrink1) g.lumenOriginal[1] = shrink1;
    if (buddy) g.buddyClean = buddy;
    if (pool) g.poolClean = pool;
}

void StreamChurnTestParallelAlloc(size_t (*quantize)(size_t, uint32_t), void* (*reallocFn)(void*, size_t, uint32_t),
                                  size_t minBytes, size_t chunkBytes)
{
    g_testQuantizeFn = quantize;
    g_testReallocFn = reallocFn;
    g_parallelMinBytes = minBytes ? minBytes : kLumenParallelMinBytes;
    g_parallelChunkBytes = chunkBytes ? chunkBytes : kLumenParallelChunkBytes;
}

uint64_t LumenGrowParallelCount() { return g_lumenGrowsParallel.load(std::memory_order_relaxed); }
uint64_t LumenGrowInPlaceCount() { return g_lumenGrowsInPlace.load(std::memory_order_relaxed); }

void StreamChurnTestAsyncFree(bool enable, size_t minBytes)
{
    g_testAllowAsyncFree.store(enable, std::memory_order_relaxed);
    g_testAsyncFreeMinBytes.store(minBytes, std::memory_order_relaxed);
}

void StreamChurnWaitAsyncFrees()
{
    for (int iter = 0; iter < 5000 && g_lumenAsyncFreeInFlight.load(std::memory_order_acquire) > 0; ++iter) {
        Sleep(1);
    }
}

uint64_t LumenGrowAsyncFreeCount() { return g_lumenAsyncFrees.load(std::memory_order_relaxed); }
uint64_t LumenGrowAsyncFallbackCount() { return g_lumenAsyncFreeFallback.load(std::memory_order_relaxed); }

void SetLumenGroupsPrior(int64_t entries, int minCommitRoomMB)
{
    if (entries < 0) entries = 0;
    if (entries > kMaxGroupsCapacity) entries = kMaxGroupsCapacity;
    g_lumenPriorRoomMB = minCommitRoomMB > 0 ? minCommitRoomMB : 0;
    const long long spare = static_cast<long long>(g_lumenPriorRoomMB.load());
    if (g_lumenGroupsPrior.exchange(entries) != entries && g.lumenGrowCall) {
        if (entries)
            Log("[lumen] LumenGroupsPrior %lld entries (%.0f MiB): PrimitiveGroups grows go straight there once a scene holds "
                "1/32 of it, while Windows has the block available and the block + %lld MiB of commit room to spare",
                static_cast<long long>(entries), entries * 80.0 / 1048576.0, spare);
        else
            Log("[lumen] LumenGroupsPrior 0: off (PrimitiveGroups doubles as it grows)");
    }
    // Drain per-grow QPC timestamps (correlates with HitchLedger end_ms).
    {
        if (g_growFreq.QuadPart == 0) QueryPerformanceFrequency(&g_growFreq);
        LumenGrowEvt batch[kGrowRing]{};
        size_t n = 0;
        AcquireSRWLockExclusive(&g_growLock);
        if (g_growHead > g_growTail + kGrowRing) g_growTail = g_growHead - kGrowRing;
        while (g_growTail < g_growHead && n < kGrowRing) {
            batch[n++] = g_growRing[g_growTail % kGrowRing];
            ++g_growTail;
        }
        ReleaseSRWLockExclusive(&g_growLock);
        for (size_t i = 0; i < n; ++i) {
            const LumenGrowEvt& e = batch[i];
            const double endMs = g_growFreq.QuadPart ? (static_cast<double>(e.endQpc) * 1000.0 / static_cast<double>(g_growFreq.QuadPart)) : 0.0;
            const double durMs = g_growFreq.QuadPart ? (static_cast<double>(e.durQpc) * 1000.0 / static_cast<double>(g_growFreq.QuadPart)) : 0.0;
            Log("[lumen-grow] end_ms=%.3f dur=%.3f ms num=%d max=%d->%d (%s, par=%u, inPlace=%u, asyncFree=%u)",
                endMs, durMs, e.num, e.oldMax, e.newMax, e.enlarged ? "policy" : "stock",
                static_cast<unsigned>(e.parWorkers), static_cast<unsigned>(e.inPlace), static_cast<unsigned>(e.asyncFree));
        }
    }
    // The grow hook's last decision (it runs inside the Lumen scene task, so it is logged here, once a second at most).
    static uint64_t logged = 0;
    const uint64_t seq = g_priorSeq.load(std::memory_order_acquire);
    if (seq == logged) return;
    const uint64_t missed = seq - logged - 1;
    logged = seq;
    // (Two Lumen scenes deciding within the same second could mix fields of one line: it is a log line only.)
    const long long num = g_priorEvtNum.load(), from = g_priorEvtFrom.load(), prior = g_priorEvtPrior.load(),
                    roomMB = g_priorEvtRoomMB.load(), freeMB = g_priorEvtFreeMB.load();
    const double blockMB = prior * 80.0 / 1048576.0;
    char more[64] = "";
    if (missed) snprintf(more, sizeof more, " (and %llu earlier decisions)", static_cast<unsigned long long>(missed));
    if (g_priorEvtTaken.load())
        Log("[lumen] PrimitiveGroups at %lld entries (capacity %lld): grown straight to LumenGroupsPrior %lld (%.0f MiB), "
            "commit available %.1f GB, room %.1f GB%s", num, from, prior, blockMB, freeMB / 1024.0, roomMB / 1024.0, more);
    else if (roomMB < 0)
        Log("[lumen] PrimitiveGroups at %lld entries (capacity %lld): LumenGroupsPrior skipped, Windows' commit not known yet: "
            "doubled as before%s", num, from, more);
    else
        Log("[lumen] PrimitiveGroups at %lld entries (capacity %lld): LumenGroupsPrior skipped (commit available %.1f GB, room "
            "%.1f GB; needs the %.0f MiB block available and the block + %lld MiB of room): doubled as before%s", num, from,
            freeMB / 1024.0, roomMB / 1024.0, blockMB, spare, more);
}

void LumenPriorTestCommitRoom(int64_t roomMB, int64_t freeMB)
{
    g_priorTestRoomMB = roomMB;
    g_priorTestFreeMB = freeMB;
}

void LumenGrowTestSetPeak(int32_t entries) { g_lumenPeakGroups = entries; }

void GpuSceneTestVram(int64_t freeBytes, uint64_t nowUs)
{
    g_gsTestVramFree.store(freeBytes, std::memory_order_relaxed);
    g_gsTestNowUs.store(nowUs, std::memory_order_relaxed);
}

// Self-test: verifies per-feature unpublished stub regions never downgrade an already-published RX page (even when two
// features have targets sharing low-16-bit page offsets like +9590/+9870 or +C3A0/+CB10), and verifies full-instruction
// atomic rollback + torn-instruction detection in CommitCallBatch. Returns nullptr on pass.
const char* StreamChurnTestRollback()
{
    struct ScMock {
        bool failProtect = false;
        bool failCasOnCall2 = false;
        int casCalls = 0;
        int freeCalls = 0;
        int writeCalls = 0;
        int tornCalls = 0;
        LONG64 winnerWord = 0;
        bool mutateCall0BeforeRestore = false;
        volatile LONG64* call0Qword = nullptr;
        LONG64 call0ForeignWord = 0;
    };
    static ScMock* s_m = nullptr;
    auto protFn = +[](void* a, size_t sz, DWORD p, DWORD* old) -> BOOL {
        if (s_m && s_m->failProtect && p == PAGE_EXECUTE_READ) return FALSE;
        return VirtualProtect(a, sz, p, old);
    };
    auto freeFn = +[](void* b) -> BOOL {
        if (s_m) ++s_m->freeCalls;
        return FreeOwnCode(b);
    };
    auto siteProtFn = +[](void* a, size_t sz, DWORD* old) -> BOOL {
        return VirtualProtect(a, sz, PAGE_EXECUTE_READWRITE, old);
    };
    auto casFn = +[](volatile LONG64* q, LONG64 exch, LONG64 cmp) -> LONG64 {
        const int n = s_m ? ++s_m->casCalls : 0;
        if (s_m && s_m->failCasOnCall2 && n == 2) {
            *q = s_m->winnerWord;
            if (s_m->mutateCall0BeforeRestore && s_m->call0Qword) {
                *s_m->call0Qword = s_m->call0ForeignWord;
            }
            return s_m->winnerWord;
        }
        return InterlockedCompareExchange64(q, exch, cmp);
    };
    auto tornFn = +[](const char*, const void*, size_t, void*) {
        if (s_m) ++s_m->tornCalls;
    };
    auto writeTearFail = +[](void* at, std::span<const uint8_t> bytes) -> bool {
        const int n = s_m ? ++s_m->writeCalls : 0;
        if (n == 1) {
            // Copy 4 of 5 bytes so byte 3 (differing high displacement byte) lands while byte 4 remains stock -> torn branch!
            if (bytes.size() >= 4) memcpy(at, bytes.data(), 4);
            return false;
        }
        return false;  // restore fails too
    };

    const char* fail = nullptr;
    uint8_t* const fakeExe = AllocNearGame(0x10000);
    if (!fakeExe) return "streamchurn rollback: alloc fakeExe failed";

    // Synthetic original targets whose low 16 bits land on the SAME 4 KiB pages (+9590/+9870 -> +9000, +C3A0/+CB10 -> +C000).
    uint8_t* const origA = fakeExe + 0x9590;
    uint8_t* const origGrow = fakeExe + 0x9870;
    uint8_t* const origB = fakeExe + 0xC3A0;
    uint8_t* const origGpu = fakeExe + 0xCB10;
    auto dummyHook1 = +[]() {};
    auto dummyHook2 = +[]() {};

    // 1. Feature 1 (Lumen + LumenGrow in one unpublished region) seals ONCE -> RX; then Feature 2 (GpuScene colliding on +C000)
    //    fails SealExecMemory -> Feature 1's relay page MUST remain PAGE_EXECUTE_READ and Feature 2 frees its own region!
    StubRegion r1{};
    r1.base = AllocNearGame(kRegion);
    if (!r1.base) {
        FreeOwnCode(fakeExe);
        return "streamchurn rollback: alloc r1 failed";
    }
    uint8_t* const stubA = PlaceStubUnsealed(r1, origA, reinterpret_cast<void*>(dummyHook1));
    uint8_t* const stubGrow = PlaceStubUnsealed(r1, origGrow, reinterpret_cast<void*>(dummyHook2));
    uint8_t* const stubB = PlaceStubUnsealed(r1, origB, reinterpret_cast<void*>(dummyHook1));
    if (!stubA || !stubGrow || !stubB) {
        FreeOwnCode(r1.base);
        FreeOwnCode(fakeExe);
        return "streamchurn rollback: PlaceStubUnsealed r1 failed";
    }
    if (!rollback::SealExecMemoryOrFree(r1.base, kRegion, "sc-test-r1")) {
        FreeOwnCode(fakeExe);
        return "streamchurn rollback: SealExecMemoryOrFree r1 failed";
    }
    MEMORY_BASIC_INFORMATION mbiBefore{};
    VirtualQuery(stubB, &mbiBefore, sizeof mbiBefore);
    if (mbiBefore.Protect != PAGE_EXECUTE_READ) {
        fail = "streamchurn rollback: r1 stubB page was not PAGE_EXECUTE_READ after seal";
    }

    if (!fail) {
        ScMock m{};
        m.failProtect = true;
        s_m = &m;
        rollback::RollbackOps ops{};
        ops.protectMem = protFn;
        ops.freeCode = freeFn;

        StubRegion r2{};
        r2.base = AllocNearGame(kRegion);
        uint8_t* const stubGpu = r2.base ? PlaceStubUnsealed(r2, origGpu, reinterpret_cast<void*>(dummyHook2)) : nullptr;
        const bool sealed2 = stubGpu && rollback::SealExecMemoryOrFree(r2.base, kRegion, "sc-test-r2", ops);
        s_m = nullptr;

        MEMORY_BASIC_INFORMATION mbiAfter{};
        VirtualQuery(stubB, &mbiAfter, sizeof mbiAfter);
        MEMORY_BASIC_INFORMATION mbiAfterA{};
        VirtualQuery(stubA, &mbiAfterA, sizeof mbiAfterA);
        if (sealed2 || m.freeCalls != 1)
            fail = "streamchurn rollback: failed second region RX seal must abort and free unpublished r2";
        else if (mbiAfter.Protect != PAGE_EXECUTE_READ || mbiAfterA.Protect != PAGE_EXECUTE_READ)
            fail = "streamchurn rollback: failed second region altered protection of already-published r1 RX page";
    }

    // 2. Live CommitCallBatch: site 0 succeeds, site 1 loses CAS AND foreign writer changes site 0's low byte (E8 38 -> E8 48).
    //    Winning writer on site 1 AND foreign writer on site 0 must BOTH be left untouched (never mixed)!
    if (!fail) {
        uint8_t* const call0 = fakeExe + 0x0010;  // aligned inside qword +0x0010..+0x0017
        uint8_t* const call1 = fakeExe + 0x0020;  // aligned inside qword +0x0020..+0x0027
        memset(fakeExe + 0x0010, 0x90, 0x20);
        uint8_t orig0[5]{}, orig1[5]{}, want0[5]{};
        MakeRelCall5(call0, origA, orig0);
        MakeRelCall5(call1, origB, orig1);
        MakeRelCall5(call0, stubA, want0);
        memcpy(call0, orig0, 5);
        memcpy(call1, orig1, 5);

        uint8_t foreign0Bytes[8]{};
        memcpy(foreign0Bytes, call0, 8);
        memcpy(foreign0Bytes, want0, 5);
        foreign0Bytes[1] ^= 0x10;  // another writer changed ONLY the low displacement byte after site 0 published!

        uint8_t winner1Bytes[8]{};
        memcpy(winner1Bytes, call1, 8);
        winner1Bytes[1] = 0xAA; winner1Bytes[2] = 0xBB; winner1Bytes[3] = 0xCC; winner1Bytes[4] = 0xDD;

        ScMock m{};
        m.failCasOnCall2 = true;
        memcpy(&m.winnerWord, winner1Bytes, 8);
        m.mutateCall0BeforeRestore = true;
        m.call0Qword = reinterpret_cast<volatile LONG64*>(call0);
        memcpy(&m.call0ForeignWord, foreign0Bytes, 8);
        s_m = &m;

        rollback::RollbackOps ops{};
        ops.codeSiteProtect = siteProtFn;
        ops.cas64 = casFn;
        ops.freeCode = freeFn;

        uint8_t* calls[2] = {call0, call1};
        const uint8_t* origs[2] = {origA, origB};
        uint8_t* stubs[2] = {stubA, stubB};
        rollback::RollbackOutcome ro{};
        const bool ok = CommitCallBatch(calls, origs, stubs, 2, /*beforeGameCode=*/false, r1.base, "sc-live", ops, &ro);
        s_m = nullptr;
        if (ok || !ro.lostCas || !ro.foreignChanged || ro.allRestored || !ro.liveRetained || m.freeCalls != 0 ||
            memcmp(call1, winner1Bytes, 8) != 0 || memcmp(call0, foreign0Bytes, 8) != 0) {
            fail = "streamchurn rollback: live lost CAS / foreign writer on earlier site must never be mixed or overwritten";
        }
    }

    // 3. Startup torn write + failed repair invokes onTornInstruction!
    // Place callTorn so origRel and stubRel have opposite signs (differing in bytes 3 AND 4); copying 4 of 5 bytes
    // guarantees a genuinely torn displacement matching NEITHER orig NOR patch.
    if (!fail) {
        uint8_t* const callTorn = (stubA > origA) ? (fakeExe + 0xA040) : (fakeExe + 0x0040);
        uint8_t origT[5]{};
        MakeRelCall5(callTorn, origA, origT);
        memcpy(callTorn, origT, 5);
        ScMock m{};
        s_m = &m;
        rollback::RollbackOps ops{};
        ops.writeCode = writeTearFail;
        ops.onTornInstruction = tornFn;
        ops.freeCode = freeFn;
        uint8_t* calls[1] = {callTorn};
        const uint8_t* origs[1] = {origA};
        uint8_t* stubs[1] = {stubA};
        rollback::RollbackOutcome ro{};
        const bool ok = CommitCallBatch(calls, origs, stubs, 1, /*beforeGameCode=*/true, nullptr, "sc-torn", ops, &ro);
        s_m = nullptr;
        if (ok || !ro.tornInstruction || m.tornCalls != 1) {
            fail = "streamchurn rollback: unrepairable torn code must trigger onTornInstruction";
        }
    }

    FreeOwnCode(r1.base);
    FreeOwnCode(fakeExe);
    return fail;
}

}  // namespace opf
