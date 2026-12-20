// self-test: Own-DLL Scheduling Fixes (Anim-Eval Deferral + Pending-Pass GC Prep Drain)
// + pre-state Read-Only Diagnostic Counters.
// Included by tests/selftest.cpp after selftest_gchold.h and selftest_gcprep.h.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace opf {
// Forward declarations for new exports & test helpers (1-line hookups reported for common.h)
bool GcPassIsDeferredNow();
uint64_t GcPassDeferRemainingMs();
uint64_t GcPrepAheadTestDeferredDrainLevels();
bool NpcPacingTestAnimBusyDiscover(const GameModule& game, uint32_t outRvas[7], uint32_t outOffs[5]);
bool NpcPacingTestStageBDiscover(const GameModule& game, uint32_t outRvas[7], uint32_t outOffs[3]);
bool NpcPacingTestAnimBusyCheckObj(int type, const uint8_t* inst, const uint8_t* (*skelCls)(), const uint8_t* (*charCls)(),
                                   const uint8_t* (*appearCls)(), void* (*weakGet)(const void*), uint32_t animTaskOff,
                                   uint32_t bodyOff, uint32_t headOff, uint32_t appearOff, uint32_t appearHeadWeakOff,
                                   uint32_t fadeOwnerOff);
bool NpcPacingTestAnimBusyCheckObjEx(int type, const uint8_t* inst, const uint8_t* (*skelCls)(), const uint8_t* (*charCls)(),
                                     const uint8_t* (*appearCls)(), void* (*weakGet)(const void*),
                                     uint8_t* const* const* uobjObjects, const int32_t* uobjNumElements, uint32_t uobjUnusableMask,
                                     uint32_t animTaskOff, uint32_t bodyOff, uint32_t headOff, uint32_t appearOff,
                                     uint32_t appearHeadWeakOff, uint32_t fadeOwnerOff);
bool NpcPacingTestStageBUnit();
void NpcPacingTestSetAnimBusy(bool (*cb)(int type, const uint8_t* inst, uintptr_t key));
void NpcPacingTestAnimBusyCounts(uint64_t* deferred, uint64_t* fallbackBound, bool reset);
uint64_t* RigTmplTestCallImport(uint8_t* rig, uint8_t* ctrl, uint64_t* ret, const uint8_t* skel, const uint64_t* ns, int replace,
                                int removeObsolete, int select, int undo, void* fakeOrigImport);
void RigTmplTestGetPreCounts(long long outCounts[3], int outRange[4]);
}  // namespace opf

namespace anim_defer_gc_rig_test {

// ---- synthetic UObject / FStructBaseChain layout for SEH-free safety tests ----
struct alignas(16) FakeUClass {
    uint8_t pad0[0x30]{};
    const void* const* chain = nullptr;  // +0x30 FStructBaseChain::StructBaseChainArray
    int32_t depth = 0;                   // +0x38 FStructBaseChain::NumStructBasesInChainMinusOne
    uint8_t pad1[0x24]{};
};
static_assert(offsetof(FakeUClass, chain) == 0x30 && offsetof(FakeUClass, depth) == 0x38, "FStructBaseChain layout");

struct alignas(16) FakeActorBuf {
    uint8_t b[0x1000]{};
};

static FakeUClass g_clsObject, g_clsActor, g_clsChar, g_clsComp, g_clsSkelMesh, g_clsAppearComp, g_clsOther;
static const void* g_chainObject[1] = {&g_clsObject.chain};
static const void* g_chainActor[2] = {&g_clsObject.chain, &g_clsActor.chain};
static const void* g_chainChar[3] = {&g_clsObject.chain, &g_clsActor.chain, &g_clsChar.chain};
static const void* g_chainComp[2] = {&g_clsObject.chain, &g_clsComp.chain};
static const void* g_chainSkelMesh[3] = {&g_clsObject.chain, &g_clsComp.chain, &g_clsSkelMesh.chain};
static const void* g_chainAppearComp[3] = {&g_clsObject.chain, &g_clsComp.chain, &g_clsAppearComp.chain};
static const void* g_chainOther[2] = {&g_clsObject.chain, &g_clsOther.chain};

static const uint8_t* GetSkelCls() { return reinterpret_cast<const uint8_t*>(&g_clsSkelMesh); }
static const uint8_t* GetCharCls() { return reinterpret_cast<const uint8_t*>(&g_clsChar); }
static const uint8_t* GetAppearCls() { return reinterpret_cast<const uint8_t*>(&g_clsAppearComp); }

static void InitFakeClasses()
{
    g_clsObject.chain = g_chainObject;
    g_clsObject.depth = 0;
    g_clsActor.chain = g_chainActor;
    g_clsActor.depth = 1;
    g_clsChar.chain = g_chainChar;
    g_clsChar.depth = 2;
    g_clsComp.chain = g_chainComp;
    g_clsComp.depth = 1;
    g_clsSkelMesh.chain = g_chainSkelMesh;
    g_clsSkelMesh.depth = 2;
    g_clsAppearComp.chain = g_chainAppearComp;
    g_clsAppearComp.depth = 2;
    g_clsOther.chain = g_chainOther;
    g_clsOther.depth = 1;
}

static void* g_weakTable[16] = {};
static void* SchedFakeWeakGet(const void* w)
{
    uint32_t idx = 0, serial = 0;
    memcpy(&idx, w, 4);
    memcpy(&serial, static_cast<const uint8_t*>(w) + 4, 4);
    if (serial == 0 || idx >= 16) return nullptr;
    return g_weakTable[idx];
}

static void PutPtr(uint8_t* buf, uint32_t off, const void* ptr) { memcpy(buf + off, &ptr, 8); }
static void PutU32(uint8_t* buf, uint32_t off, uint32_t v) { memcpy(buf + off, &v, 4); }
static void PutWeak(uint8_t* buf, uint32_t off, uint32_t idx, uint32_t serial)
{
    memcpy(buf + off, &idx, 4);
    memcpy(buf + off + 4, &serial, 4);
}

// ---- scheduling test fixtures ----
static uint64_t g_clockUs = 1000000;
static uint64_t SchedClock() { return g_clockUs; }
static bool SchedPlayer(double* x, double* y, double* z)
{
    *x = 0.0;
    *y = 0.0;
    *z = 0.0;
    return true;
}

struct alignas(16) SchedActor {
    uint8_t b[0x300]{};
    uint8_t root[0x300]{};
};
static SchedActor g_schedActors[4];
static std::vector<uint32_t> g_runOrder;
static uint32_t g_busyMask = 0;  // bit (actorIdx) = anim busy; bit 4 = key-0 busy

static void* SchedWeakGet(const void* w)
{
    uint32_t id = 0;
    memcpy(&id, w, 4);
    if (id >= 1 && id <= 4) return g_schedActors[id - 1].b;
    return nullptr;
}

static bool SchedAnimBusy(int /*type*/, const uint8_t* inst, uintptr_t key)
{
    if (key == 0) return (g_busyMask & (1u << 4)) != 0;
    for (uint32_t i = 0; i < 4; ++i) {
        if (key == reinterpret_cast<uintptr_t>(g_schedActors[i].b)) return (g_busyMask & (1u << i)) != 0;
    }
    (void)inst;
    return false;
}

static bool SchedExec(void* inst)
{
    uint32_t tag = 0;
    memcpy(&tag, static_cast<const uint8_t*>(inst) + 0x28, 4);
    g_runOrder.push_back(tag);
    g_clockUs += 200;  // 0.2 ms unit cost
    return true;
}
static void* SchedDtor(void* inst, uint32_t) { return inst; }
static uint8_t SchedRunSession(void*, int32_t) { return 4; }
static void SchedHandlerEnd(void*, void*, uint64_t, uint64_t) {}
static uint8_t g_fakeSess[0x100]{};
static void* SchedFindSession(void*, int32_t) { return g_fakeSess; }
static uint8_t* SchedChooseWriter(void*) { return g_fakeSess; }
static uint64_t SchedCmd(void*) { return 0x28; }

static void InitSchedActors()
{
    for (int i = 0; i < 4; ++i) {
        memset(&g_schedActors[i], 0, sizeof(SchedActor));
        void* rootPtr = g_schedActors[i].root;
        void* actorPtr = g_schedActors[i].b;
        memcpy(g_schedActors[i].b + 0x1A0, &rootPtr, 8);
        memcpy(g_schedActors[i].root + 0x20, &actorPtr, 8);
        const double loc[3] = {20000.0, 0.0, 0.0};  // 200 m away (> gateNearCm 10000 and minDistance)
        memcpy(g_schedActors[i].root + 0x280, loc, sizeof loc);
    }
}

static void MakeDelegate(uint8_t inst[0x40], uint32_t actorId, uint32_t tag)
{
    memset(inst, 0, 0x40);
    memcpy(inst + 0x18, &actorId, 4);  // owner weak ptr
    memcpy(inst + 0x28, &tag, 4);      // test tag
}

// ---- pre-state RigImportTemplate test fixtures ----
static int g_preOrigCalls = 0;
static uint64_t* FakeOrigImport(uint8_t*, uint64_t* ret, const uint8_t*, const uint64_t*, int, int, int, int)
{
    ++g_preOrigCalls;
    return ret;
}

}  // namespace anim_defer_gc_rig_test

static void AnimDeferGcRigRun(const GameModule& game)
{
    using namespace anim_defer_gc_rig_test;
    printf("\nAnim-Eval Deferral + Pending-Pass GC Prep Drain + pre-state Counters\n");

    // -------------------------------------------------------------------------
    // 1. PE discovery & cross-checks on shipping PE (including Stage-B hook + GUObjectArray)
    // -------------------------------------------------------------------------
    if (game.timeDateStamp == 0xF19077A4u) {
        uint32_t rvas[7] = {};
        uint32_t offs[5] = {};
        const bool ok = NpcPacingTestAnimBusyDiscover(game, rvas, offs);
        Check(ok && rvas[0] == 0x307BC40 && rvas[1] == 0x307C001 && rvas[2] == 0x2E325DA && rvas[3] == 0x3078300 &&
                  rvas[4] == 0x4847DA0 && rvas[5] == 0x4626C10 && rvas[6] == 0x48B98C0 && offs[0] == 0xDC0 && offs[1] == 0x748 &&
                  offs[2] == 0xEF8 && offs[3] == 0xF58 && offs[4] == 0xE4,
              "PE discovery: HandleExistingParallelEvaluationTask/InitAnim/Overlay/SkeletalMeshComponent/AVPairedCharacter/"
              "AppearanceComp/StageB RVAs & offsets (+0xDC0, +0x748, +0xEF8, +0xF58, +0xE4) cross-checked");
        if (!ok || offs[0] != 0xDC0) {
            printf(" found=%d rvas=%X/%X/%X/%X/%X/%X/%X offs=%X/%X/%X/%X/%X\n", ok, rvas[0], rvas[1], rvas[2], rvas[3], rvas[4],
                   rvas[5], rvas[6], offs[0], offs[1], offs[2], offs[3], offs[4]);
        }

        uint32_t sbRvas[7] = {};
        uint32_t sbOffs[3] = {};
        const bool sbOk = NpcPacingTestStageBDiscover(game, sbRvas, sbOffs);
        Check(sbOk && sbRvas[0] == 0x48B996E && sbRvas[1] == 0x2E17930 && sbRvas[2] == 0x3078020 && sbRvas[3] == 0x2E2FEA1 &&
                  sbRvas[4] == 0x1125C20 && sbRvas[5] == 0x9112A70 && sbRvas[6] == 0x9112A84 && sbOffs[0] == 0x940 &&
                  sbOffs[1] == 0x30200000u && sbOffs[2] == 0x60018000u,
              "Stage-B + GUObjectArray PE discovery: call exe+0x48B996E -> exe+0x2E17930, GetPostProcessInstance exe+0x3078020 "
              "(+0x940), InitAnim tail exe+0x2E2FEA1, weakSet exe+0x1125C20, GUObjectArray objs/num/mask & ObjFlags mask 0x60018000");
        if (!sbOk || sbRvas[0] != 0x48B996E) {
            printf(" StageB found=%d rvas=%X/%X/%X/%X/%X/%X/%X offs=%X/%X/%X\n", sbOk, sbRvas[0], sbRvas[1], sbRvas[2],
                   sbRvas[3], sbRvas[4], sbRvas[5], sbRvas[6], sbOffs[0], sbOffs[1], sbOffs[2]);
        }
    }

    // 1b. Stage-B deferral hook unit test (pass-through, defer/dedup, flush-on-clear, stale/destroyed/replaced drop, hard bound)
    Check(NpcPacingTestStageBUnit(),
          "Stage-B hook unit: immediate pass-through when idle, defers+dedups when [HeadMesh+0xDC0]!=0, flushes on clear, "
          "drops RF_BeginDestroyed/RF_FinishDestroyed/Garbage/serial-reuse/replaced postProc, enforces 2-frame hard bound & force drain");

    // -------------------------------------------------------------------------
    // 2. SEH-free safety & pointer chain validation on live/destroyed/corrupt objects
    // -------------------------------------------------------------------------
    {
        InitFakeClasses();
        static FakeActorBuf actor, bodyMesh, headMesh, weakHeadMesh, appearComp, childComp, hairMesh, otherActor, otherMesh;
        auto resetObjs = [&]() {
            memset(&actor, 0, sizeof actor);
            memset(&bodyMesh, 0, sizeof bodyMesh);
            memset(&headMesh, 0, sizeof headMesh);
            memset(&weakHeadMesh, 0, sizeof weakHeadMesh);
            memset(&appearComp, 0, sizeof appearComp);
            memset(&childComp, 0, sizeof childComp);
            memset(&hairMesh, 0, sizeof hairMesh);
            memset(&otherActor, 0, sizeof otherActor);
            memset(&otherMesh, 0, sizeof otherMesh);
            memset(g_weakTable, 0, sizeof g_weakTable);

            PutPtr(actor.b, 0x10, &g_clsChar);
            PutPtr(bodyMesh.b, 0x10, &g_clsSkelMesh);
            PutPtr(bodyMesh.b, 0x20, actor.b);
            PutPtr(bodyMesh.b, 0xA8, actor.b);
            PutPtr(headMesh.b, 0x10, &g_clsSkelMesh);
            PutPtr(headMesh.b, 0x20, actor.b);
            PutPtr(headMesh.b, 0xA8, actor.b);
            PutPtr(weakHeadMesh.b, 0x10, &g_clsSkelMesh);
            PutPtr(weakHeadMesh.b, 0x20, actor.b);
            PutPtr(weakHeadMesh.b, 0xA8, actor.b);
            PutPtr(appearComp.b, 0x10, &g_clsAppearComp);
            PutPtr(appearComp.b, 0x20, actor.b);
            PutPtr(appearComp.b, 0xA8, actor.b);
            PutWeak(appearComp.b, 0xE4, 3, 1);

            PutPtr(childComp.b, 0x10, &g_clsComp);
            PutPtr(childComp.b, 0x20, actor.b);
            PutPtr(hairMesh.b, 0x10, &g_clsSkelMesh);
            PutPtr(hairMesh.b, 0x20, actor.b);

            PutPtr(actor.b, 0x748, bodyMesh.b);
            PutPtr(actor.b, 0xEF8, headMesh.b);
            PutPtr(actor.b, 0xF58, appearComp.b);

            PutPtr(otherActor.b, 0x10, &g_clsOther);  // NOT AVPairedCharacter
            // Poison unmapped pointer at +0x748 on non-AVPairedCharacter: must NEVER be dereferenced!
            PutPtr(otherActor.b, 0x748, reinterpret_cast<const void*>(static_cast<uintptr_t>(0x0000123400000020ull)));

            PutPtr(otherMesh.b, 0x10, &g_clsOther);  // NOT USkeletalMeshComponent
            PutPtr(otherMesh.b, 0x20, actor.b);
            PutPtr(otherMesh.b, 0xDC0, reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1111)));

            g_weakTable[1] = actor.b;
            g_weakTable[2] = childComp.b;
            g_weakTable[3] = weakHeadMesh.b;
            g_weakTable[4] = hairMesh.b;
            g_weakTable[5] = otherActor.b;
        };

        auto checkObj = [&](int type, const uint8_t inst[0xA0]) {
            return NpcPacingTestAnimBusyCheckObj(type, inst, &GetSkelCls, &GetCharCls, &GetAppearCls, &SchedFakeWeakGet, 0xDC0, 0x748, 0xEF8,
                                                 0xF58, 0xE4, 0xA8);
        };

        uint8_t inst[0xA0]{};
        const void* fakeTask = reinterpret_cast<const void*>(static_cast<uintptr_t>(0xDEADBEE0ull));

        // Clean meshes -> false
        resetObjs();
        PutWeak(inst, 0x18, 1, 1);
        const bool cleanFalse = !checkObj(2, inst);

        // Body mesh busy -> true
        PutPtr(bodyMesh.b, 0xDC0, fakeTask);
        const bool bodyBusy = checkObj(2, inst);

        // Head mesh busy -> true
        PutPtr(bodyMesh.b, 0xDC0, nullptr);
        PutPtr(headMesh.b, 0xDC0, fakeTask);
        const bool headBusy = checkObj(2, inst);

        // Appearance comp weak head mesh busy -> true
        PutPtr(headMesh.b, 0xDC0, nullptr);
        PutPtr(weakHeadMesh.b, 0xDC0, fakeTask);
        const bool weakHeadBusy = checkObj(2, inst);

        // Equipment via child component (outer hop to AVPairedCharacter) -> true
        PutPtr(weakHeadMesh.b, 0xDC0, nullptr);
        PutPtr(bodyMesh.b, 0xDC0, fakeTask);
        memset(inst, 0, sizeof inst);
        PutWeak(inst, 0x18, 2, 1);
        const bool equipHopBusy = checkObj(3, inst);

        // Appearance fallback via capture weak ptr (+0x20) when +0x18 is null -> true
        memset(inst, 0, sizeof inst);
        PutWeak(inst, 0x20, 1, 1);
        const bool capFallbackBusy = checkObj(2, inst);

        // Hair direct mesh component (+0x18 = hairMesh) -> true
        PutPtr(bodyMesh.b, 0xDC0, nullptr);
        PutPtr(hairMesh.b, 0xDC0, fakeTask);
        memset(inst, 0, sizeof inst);
        PutWeak(inst, 0x18, 4, 1);
        const bool hairDirectBusy = checkObj(4, inst);

        // Safety checks: stale weak ptr, EACH native destruction/usability ObjectFlags bit separately
        // (0x00008000 RF_BeginDestroyed, 0x00010000 RF_FinishDestroyed, 0x20000000, 0x40000000) on actor AND mesh,
        // non-AVPairedCharacter with poison ptr at +0x748, non-USkeletalMeshComponent, wrong-owner / missing-owner mesh, unaligned ptr.
        resetObjs();
        PutPtr(bodyMesh.b, 0xDC0, fakeTask);
        memset(inst, 0, sizeof inst);
        PutWeak(inst, 0x18, 1, 0);  // serial 0 -> stale
        const bool staleSafe = !checkObj(2, inst);

        PutWeak(inst, 0x18, 1, 1);
        const uint32_t kFlagBits[4] = {0x00008000u, 0x00010000u, 0x20000000u, 0x40000000u};
        bool actorFlagsSafe = true;
        bool meshFlagsSafe = true;
        for (uint32_t bit : kFlagBits) {
            PutU32(actor.b, 0x08, bit);
            if (checkObj(2, inst)) actorFlagsSafe = false;
            PutU32(actor.b, 0x08, 0);
            PutU32(bodyMesh.b, 0x08, bit);
            if (checkObj(2, inst)) meshFlagsSafe = false;
            PutU32(bodyMesh.b, 0x08, 0);
        }

        PutPtr(bodyMesh.b, 0x20, otherActor.b);  // mismatched outer & owner
        PutPtr(bodyMesh.b, 0xA8, otherActor.b);
        const bool mismatchOwnerSafe = !checkObj(2, inst);

        PutPtr(bodyMesh.b, 0x20, nullptr);  // missing outer & owner
        PutPtr(bodyMesh.b, 0xA8, nullptr);
        const bool missingOwnerSafe = !checkObj(2, inst);

        PutPtr(bodyMesh.b, 0x20, actor.b);
        PutPtr(bodyMesh.b, 0xA8, actor.b);
        PutPtr(actor.b, 0x748, otherMesh.b);  // component replaced with non-USkeletalMeshComponent
        const bool wrongMeshClsSafe = !checkObj(2, inst);

        PutPtr(actor.b, 0x748, reinterpret_cast<const void*>(static_cast<uintptr_t>(0x123ull)));  // unaligned/unmapped ptr
        const bool unalignedSafe = !checkObj(2, inst);

        memset(inst, 0, sizeof inst);
        PutWeak(inst, 0x18, 5, 1);  // non-AVPairedCharacter with unmapped poison at +0x748
        const bool wrongActorClsSafe = !checkObj(2, inst);

        // Native GUObjectArray lifetime & serial-reuse validation via NpcPacingTestAnimBusyCheckObjEx
        struct FakeUObjItem {
            const uint8_t* obj = nullptr;
            uint32_t flags = 0;
            int32_t cluster = 0;
            int32_t serial = 0;
            int32_t pad = 0;
        };
        static_assert(sizeof(FakeUObjItem) == 24, "FUObjectItem layout");
        static FakeUObjItem uitems[32];
        static uint8_t* uchunkPtr = reinterpret_cast<uint8_t*>(uitems);
        static uint8_t* const* uchunks = &uchunkPtr;
        static int32_t unum = 32;
        auto regItem = [&](uint8_t* p, int32_t idx, int32_t ser) {
            memcpy(p + 0x0C, &idx, 4);
            uitems[idx] = FakeUObjItem{p, 0, 0, ser, 0};
        };
        resetObjs();
        memset(uitems, 0, sizeof uitems);
        regItem(reinterpret_cast<uint8_t*>(&g_clsObject), 1, 11);
        regItem(reinterpret_cast<uint8_t*>(&g_clsActor), 2, 12);
        regItem(reinterpret_cast<uint8_t*>(&g_clsChar), 3, 13);
        regItem(reinterpret_cast<uint8_t*>(&g_clsComp), 4, 14);
        regItem(reinterpret_cast<uint8_t*>(&g_clsSkelMesh), 5, 15);
        regItem(reinterpret_cast<uint8_t*>(&g_clsAppearComp), 6, 16);
        regItem(reinterpret_cast<uint8_t*>(&g_clsOther), 7, 17);
        regItem(actor.b, 8, 108);
        regItem(bodyMesh.b, 9, 109);
        regItem(headMesh.b, 10, 110);
        regItem(weakHeadMesh.b, 11, 111);
        regItem(appearComp.b, 12, 112);
        PutPtr(bodyMesh.b, 0xDC0, fakeTask);
        static auto serialWeakGet = +[](const void* w) -> void* {
            int32_t idx = -1, ser = 0;
            memcpy(&idx, w, 4);
            memcpy(&ser, static_cast<const uint8_t*>(w) + 4, 4);
            if (ser == 0 || idx < 0 || idx >= unum) return nullptr;
            if (uitems[idx].serial != ser || (uitems[idx].flags & 0x30200000u) != 0) return nullptr;
            return const_cast<uint8_t*>(uitems[idx].obj);
        };
        auto checkObjArr = [&](int type, const uint8_t in[0xA0]) {
            return NpcPacingTestAnimBusyCheckObjEx(type, in, &GetSkelCls, &GetCharCls, &GetAppearCls, serialWeakGet, &uchunks, &unum,
                                                   0x30200000u, 0xDC0, 0x748, 0xEF8, 0xF58, 0xE4, 0xA8);
        };
        memset(inst, 0, sizeof inst);
        PutWeak(inst, 0x18, 8, 108);
        const bool arrLiveOk = checkObjArr(2, inst);
        // Reject each EInternalObjectFlags unusable bit (0x00200000 Garbage, 0x10000000 Unreachable, 0x20000000) on mesh & actor
        bool arrFlagsSafe = true;
        for (uint32_t ubit : {0x00200000u, 0x10000000u, 0x20000000u}) {
            uitems[9].flags = ubit;
            if (checkObjArr(2, inst)) arrFlagsSafe = false;
            uitems[9].flags = 0;
            uitems[8].flags = ubit;
            if (checkObjArr(2, inst)) arrFlagsSafe = false;
            uitems[8].flags = 0;
        }
        // Slot reuse (FUObjectItem::Object replaced with another object) -> rejected!
        uitems[9].obj = otherMesh.b;
        const bool slotReuseSafe = !checkObjArr(2, inst);
        uitems[9].obj = bodyMesh.b;
        // Weak serial reuse (actor slot serial incremented) -> WeakGet returns null -> rejected!
        uitems[8].serial = 999;
        const bool serialReuseSafe = !checkObjArr(2, inst);
        uitems[8].serial = 108;
        // Out-of-range InternalIndex on bodyMesh -> rejected!
        PutU32(bodyMesh.b, 0x0C, 9999u);
        const bool oobIndexSafe = !checkObjArr(2, inst);

        Check(cleanFalse && bodyBusy && headBusy && weakHeadBusy && equipHopBusy && capFallbackBusy && hairDirectBusy && staleSafe &&
                  actorFlagsSafe && meshFlagsSafe && mismatchOwnerSafe && missingOwnerSafe && wrongMeshClsSafe && unalignedSafe &&
                  wrongActorClsSafe && arrLiveOk && arrFlagsSafe && slotReuseSafe && serialReuseSafe && oobIndexSafe,
              "SEH-free & GUObjectArray validation: detects busy body/head/weakHead/child/capture/hair meshes; rejects each "
              "ObjectFlags bit (0x8000/0x10000/0x20000000/0x40000000), GUObjectArray Garbage/Unreachable/slot-reuse/OOB, weak serial reuse, "
              "component replacement, missing/mismatched owner, and implausible pointers");
    }

    // -------------------------------------------------------------------------
    // 3. Scheduling tests (Non-gate + Gate mode + per-actor FIFO + key-0 barrier + bound fallback)
    // -------------------------------------------------------------------------
    {
        NpcPacingInfoOut info{};
        const bool haveInfo = NpcPacingInfo(&info);
        Check(haveInfo, "scheduling: NpcPacingInfo available");
        if (haveInfo) {
            InitSchedActors();
            NpcPacingTestFakes f{};
            f.clock = &SchedClock;
            f.player = &SchedPlayer;
            f.guards = 1;
            f.run = reinterpret_cast<void*>(&SchedRunSession);
            f.end = reinterpret_cast<void*>(&SchedHandlerEnd);
            f.findSession = reinterpret_cast<void*>(&SchedFindSession);
            f.create = reinterpret_cast<void*>(&SchedCmd);
            f.generic = reinterpret_cast<void*>(&SchedCmd);
            for (int i = 0; i < 3; ++i) {
                f.execIfSafe[i] = reinterpret_cast<void*>(&SchedExec);
                f.dtor[i] = reinterpret_cast<void*>(&SchedDtor);
                f.sizeOverride[i] = 0x40;
            }
            f.weakGet = reinterpret_cast<void*>(&SchedWeakGet);
            f.chooseWriter = reinterpret_cast<void*>(&SchedChooseWriter);
            f.rootOffset = 0x1A0;
            f.locationOffset = 0x280;
            NpcPacingTestSetup(f);
            NpcPacingTestSetAnimBusy(&SchedAnimBusy);
            NpcPacingTestFade(nullptr);
            NpcPacingTestRendered(nullptr);
            NpcPacingTestFadeValue(nullptr);
            NpcPacingTestGameValue(nullptr);
            SetNpcPacingFadeAware(0);
            SetNpcPacingHairActor(false);

            using RunHookFn = uint8_t (*)(void*, int32_t);
            using EndHookFn = void (*)(void*, void*, uint64_t, uint64_t);
            using ExecHookFn = bool (*)(void*);
            auto runFrame = reinterpret_cast<RunHookFn>(info.runHook);
            auto endFrame = reinterpret_cast<EndHookFn>(info.endHook);
            auto appHook = reinterpret_cast<ExecHookFn>(info.execIfSafeHook[0]);
            auto eqHook = reinterpret_cast<ExecHookFn>(info.execIfSafeHook[1]);

            // --- 3a. Non-gate mode: busy A deferred, A2 stays behind A1, ready B runs first; A clears -> A1 then A2 ---
            SetNpcPacingBaseGate(0);
            NpcPacingTestAnimBusyCounts(nullptr, nullptr, true);
            g_runOrder.clear();
            g_busyMask = 0;
            g_clockUs = 1000000;

            // Frame 1 with budget=0 ms: dDummy runs as first unit of frame, then A1, A2 (same actor A), B1 queue into FIFO
            SetNpcPacing(true, 0, 100, 3, false, false, 3);
            runFrame(nullptr, -1);
            uint8_t dDummy[0x40], dA1[0x40], dA2[0x40], dB1[0x40];
            MakeDelegate(dDummy, 4, 99);
            MakeDelegate(dA1, 1, 101);
            MakeDelegate(dA2, 1, 102);
            MakeDelegate(dB1, 2, 201);
            appHook(dDummy);  // runs immediately (units 0 -> 1)
            appHook(dA1);     // queued (A1)
            eqHook(dA2);      // queued (A2, same actor A)
            appHook(dB1);     // queued (B1, actor B)
            endFrame(nullptr, nullptr, 0, 0);

            // Frame 2 with budget=50 ms: A is anim-busy -> B1 runs, A1+A2 stay queued in FIFO!
            SetNpcPacing(true, 50, 100, 3, false, false, 3);
            g_busyMask = (1u << 0);  // Actor 1 (index 0) busy
            g_clockUs += 16000;
            runFrame(nullptr, -1);
            endFrame(nullptr, nullptr, 0, 0);
            uint64_t def1 = 0, fb1 = 0;
            NpcPacingTestAnimBusyCounts(&def1, &fb1, false);
            const bool ngSkipOk = (g_runOrder.size() == 2 && g_runOrder[0] == 99 && g_runOrder[1] == 201 &&
                                   NpcPacingTestRead().fifo == 2 && def1 >= 1 && fb1 == 0);

            // Frame 3 pre-tick: A's anim task completed -> A1 then A2 run in exact FIFO order!
            g_busyMask = 0;
            g_clockUs += 16000;
            runFrame(nullptr, -1);
            endFrame(nullptr, nullptr, 0, 0);
            const bool ngOrderOk = (g_runOrder.size() == 4 && g_runOrder[2] == 101 && g_runOrder[3] == 102 &&
                                    NpcPacingTestRead().fifo == 0);
            Check(ngSkipOk && ngOrderOk,
                  "non-gate scheduling: skips anim-busy actor A, preserves A1->A2 FIFO, runs ready B1, replays A1->A2 on clear");

            // --- 3b. Key-0 barrier + strict bound fallback (non-gate) ---
            NpcPacingTestAnimBusyCounts(nullptr, nullptr, true);
            g_runOrder.clear();
            g_busyMask = 0;
            g_clockUs += 16000;
            SetNpcPacing(true, 0, 100, 1, false, false, 3);  // maxLag=1 -> forced at age > 2 (age == 3)
            runFrame(nullptr, -1);
            uint8_t dPre[0x40], dK0[0x40], dC1[0x40];
            MakeDelegate(dDummy, 4, 98);
            MakeDelegate(dPre, 2, 299);  // distant actor B queued first so g.count > 0 when K0 arrives
            MakeDelegate(dK0, 0, 300);   // actorId=0 -> weakGet returns null -> key == 0 (queues behind dPre because g.count > 0)
            MakeDelegate(dC1, 3, 301);   // ready actor C queued behind K0
            appHook(dDummy);
            appHook(dPre);
            appHook(dK0);
            appHook(dC1);
            endFrame(nullptr, nullptr, 0, 0);

            // Frame +1 with budget=50 ms: dPre (ready) runs, leaving K0 at head; K0 is anim-busy, C1 is ready -> C1 MUST NOT overtake K0!
            SetNpcPacing(true, 50, 100, 1, false, false, 3);
            g_busyMask = (1u << 4);  // key-0 busy
            g_clockUs += 16000;
            runFrame(nullptr, -1);
            endFrame(nullptr, nullptr, 0, 0);
            const bool key0BarrierOk = (g_runOrder.size() == 2 && g_runOrder[0] == 98 && g_runOrder[1] == 299 &&
                                        NpcPacingTestRead().fifo == 2);

            // Advance 2 more frames (total age == 3 > 2*maxLag) with key-0 still busy -> bound forces K0 and counts fallback!
            for (int fr = 0; fr < 2; ++fr) {
                g_clockUs += 16000;
                runFrame(nullptr, -1);
                endFrame(nullptr, nullptr, 0, 0);
            }
            uint64_t def2 = 0, fb2 = 0;
            NpcPacingTestAnimBusyCounts(&def2, &fb2, true);
            const bool ngBoundOk = (g_runOrder.size() == 4 && g_runOrder[2] == 300 && g_runOrder[3] == 301 &&
                                    NpcPacingTestRead().fifo == 0 && def2 >= 1 && fb2 == 1);
            Check(key0BarrierOk && ngBoundOk,
                  "key-0 barrier & bound fallback: ready unit never overtakes busy key-0; bound forces run and counts fallback");

            // --- 3c. Gate mode (PacingBaseGate): post-tick busy deferral -> ready B takes room -> next pre-tick replays A! ---
            g_runOrder.clear();
            g_busyMask = 0;
            SetNpcPacing(true, 50, 100, 15, false, false, 3);
            SetNpcPacingBaseGate(25);
            SetNpcPacingGateBounds(10, 17, 100, 0);
            // Prime frame edge so GateActive is true (lastPaceEnd != 0)
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            // Enqueue two distant gated units before post-actor tick (GateKnown==false -> both held by gate!)
            MakeDelegate(dA1, 1, 401);
            MakeDelegate(dB1, 2, 402);
            appHook(dA1);
            appHook(dB1);
            // Post-actor tick (5 ms into frame, plenty of room in 25 ms gate target): A is anim-busy, B is ready!
            g_clockUs += 5000;
            g_busyMask = (1u << 0);  // Actor 1 busy
            endFrame(nullptr, nullptr, 0, 0);
            uint64_t def3 = 0, fb3 = 0;
            NpcPacingTestAnimBusyCounts(&def3, &fb3, false);
            const bool gatePostSkipOk = (g_runOrder.size() == 1 && g_runOrder[0] == 402 && NpcPacingTestRead().fifo == 1 &&
                                         def3 >= 1 && fb3 == 0);

            // End of frame edge -> SendAllEndOfFrameUpdates finishes A's parallel anim eval -> Frame 2 pre-tick!
            g_clockUs += 3000;
            NpcPacingTestFrameEdge();
            g_busyMask = 0;  // A's parallel anim eval joined!
            runFrame(nullptr, -1);  // Pre-tick (post=false) BEFORE RunTickGroup -> A1 replays immediately!
            const bool gatePreTickReplayOk = (g_runOrder.size() == 2 && g_runOrder[1] == 401 && NpcPacingTestRead().fifo == 0);
            endFrame(nullptr, nullptr, 0, 0);

            // --- 3d. Gate mode hard bound fallback: held busy unit hits bound (10 frames) -> runs at bound, never later! ---
            NpcPacingTestAnimBusyCounts(nullptr, nullptr, true);
            g_runOrder.clear();
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            uint8_t dA3[0x40];
            MakeDelegate(dA3, 1, 501);
            appHook(dA3);
            g_busyMask = (1u << 0);  // stays busy across all 10 frames!
            g_clockUs += 5000;
            endFrame(nullptr, nullptr, 0, 0);
            int framesWaited = 0;
            while (NpcPacingTestRead().fifo > 0 && framesWaited < 15) {
                g_clockUs += 16000;
                NpcPacingTestFrameEdge();
                runFrame(nullptr, -1);
                g_clockUs += 5000;
                endFrame(nullptr, nullptr, 0, 0);
                ++framesWaited;
            }
            uint64_t def4 = 0, fb4 = 0;
            NpcPacingTestAnimBusyCounts(&def4, &fb4, true);
            const bool gateBoundOk = (g_runOrder.size() == 1 && g_runOrder[0] == 501 && framesWaited <= 10 && def4 >= 1 && fb4 == 1);

            Check(gatePostSkipOk && gatePreTickReplayOk && gateBoundOk,
                  "gate mode: defers busy A1 in post-tick while running ready B1, replays A1 immediately at next pre-tick, "
                  "and strictly enforces PacingGateBoundFrames with animBusyFallbackBound");

            // --- 3e. ShownHoldOn kGateDueNow behind an older busy key==0 MUST run key==0 FIRST! ---
            NpcPacingTestAnimBusyCounts(nullptr, nullptr, true);
            g_runOrder.clear();
            g_busyMask = 0;
            SetNpcPacing(true, 50, 100, 20, false, false, 3);
            SetNpcPacingBaseGate(25);
            SetNpcPacingGateBounds(10, 17, 100, 0);
            ShownHoldTestSetup(nullptr, &SchedClock, 1, 1000, 10);  // ShownHoldOn == true, endV = 1.0f
            static auto dueNowGameVal = +[](const void* actor) -> float {
                // Actor 2 (index 1) has own fade value 0.5 <= 1.0 -> kGateDueNow! Actor 3 (index 2) is held at 4.5.
                return actor == g_schedActors[1].b ? 0.5f : 4.5f;
            };
            NpcPacingTestGameValue(dueNowGameVal);
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            uint8_t dPre2[0x40], dK02[0x40], dDueNow[0x40];
            MakeDelegate(dPre2, 3, 599);    // held actor 3 queued first so g.count > 0 when key-0 arrives
            MakeDelegate(dK02, 0, 600);     // key == 0 behind dPre2
            MakeDelegate(dDueNow, 2, 601);  // actor 2 -> kGateDueNow behind key == 0!
            appHook(dPre2);
            appHook(dK02);
            appHook(dDueNow);
            g_busyMask = (1u << 4);  // key-0 is anim-busy!
            g_clockUs += 5000;
            endFrame(nullptr, nullptr, 0, 0);
            uint64_t def5 = 0, fb5 = 0;
            NpcPacingTestAnimBusyCounts(&def5, &fb5, true);
            // Order MUST be 599 (before key-0) -> 600 (busy key-0 forced first!) -> 601 (kGateDueNow); NEVER 601 before 600!
            const bool shownHoldKey0OrderOk = (g_runOrder.size() == 3 && g_runOrder[0] == 599 && g_runOrder[1] == 600 &&
                                               g_runOrder[2] == 601 && NpcPacingTestRead().fifo == 0 && fb5 >= 1);
            NpcPacingTestGameValue(nullptr);
            ShownHoldTestSetup(nullptr, nullptr, 0, 0, 10);

            // --- 3f. Gate hAge >= bound behind an older busy key==0 MUST run key==0 FIRST! ---
            NpcPacingTestAnimBusyCounts(nullptr, nullptr, true);
            g_runOrder.clear();
            g_busyMask = 0;
            SetNpcPacing(true, 50, 100, 20, false, false, 3);  // maxLag=20 (2*maxLag=40 > bound=10)
            SetNpcPacingBaseGate(25);
            SetNpcPacingGateBounds(10, 17, 100, 0);
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            uint8_t dPre3[0x40], dK03[0x40], dHeld3[0x40];
            MakeDelegate(dPre3, 3, 699);
            MakeDelegate(dK03, 0, 700);
            MakeDelegate(dHeld3, 1, 701);
            appHook(dPre3);
            appHook(dK03);
            appHook(dHeld3);
            g_busyMask = (1u << 4);  // key-0 stays busy!
            g_clockUs += 5000;
            endFrame(nullptr, nullptr, 0, 0);  // runs dPre3 (699), leaves [700 (key-0 busy), 701 (held)]
            int fWait3f = 0;
            while (NpcPacingTestRead().fifo > 0 && fWait3f < 15) {
                g_clockUs += 16000;
                NpcPacingTestFrameEdge();
                runFrame(nullptr, -1);
                g_clockUs += 5000;
                endFrame(nullptr, nullptr, 0, 0);
                ++fWait3f;
            }
            const bool boundKey0OrderOk = (g_runOrder.size() == 3 && g_runOrder[0] == 699 && g_runOrder[1] == 700 &&
                                           g_runOrder[2] == 701 && fWait3f <= 11 && NpcPacingTestRead().fifo == 0);

            // --- 3g. Pre-tick fallback: need >= 1 on !post with hAge < bound behind busy key==0 runs key==0 FIRST! ---
            NpcPacingTestAnimBusyCounts(nullptr, nullptr, true);
            g_runOrder.clear();
            g_busyMask = 0;
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            uint8_t dPre4[0x40], dK04[0x40], dBulk[0x40];
            MakeDelegate(dPre4, 3, 799);
            MakeDelegate(dK04, 0, 800);
            appHook(dPre4);
            appHook(dK04);
            // Enqueue 12 held entries (> bound=10) behind key-0 so GateReplay computes need >= 2 already at age == 1 (< bound)!
            for (uint32_t k = 0; k < 12; ++k) {
                MakeDelegate(dBulk, (k & 1) ? 2u : 1u, 801 + k);
                appHook(dBulk);
            }
            g_busyMask = (1u << 4);  // key-0 busy!
            g_clockUs += 5000;
            endFrame(nullptr, nullptr, 0, 0);  // post-tick: runs 799, then key-0 (800) blocks 801..812 and defers to pre-tick!
            const bool preTickDeferredPostOk = (g_runOrder.size() == 1 && g_runOrder[0] == 799 && NpcPacingTestRead().fifo == 13);
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);  // pre-tick (!post) with need >= 2 and hAge == 1 < bound -> MUST force 800 (key-0) FIRST!
            const bool preTickFallbackOrderOk = (g_runOrder.size() >= 2 && g_runOrder[1] == 800);
            g_busyMask = 0;
            endFrame(nullptr, nullptr, 0, 0);
            // Drain remaining entries cleanly
            SetNpcPacing(false, 50, 100, 20, false, false, 3);
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            endFrame(nullptr, nullptr, 0, 0);

            // --- 3h. Queue > 256 entries (past kGateScan) strictly preserves key-0 & per-actor FIFO order! ---
            NpcPacingTestAnimBusyCounts(nullptr, nullptr, true);
            g_runOrder.clear();
            g_busyMask = 0;
            SetNpcPacing(true, 50, 100, 20, false, false, 3);
            SetNpcPacingBaseGate(25);
            SetNpcPacingGateBounds(10, 17, 100, 0);
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            // Part A: key-0 at index 0 (busy) followed by 262 held entries (total 263 > 256!) -> pre-tick fallback runs key-0 FIRST!
            MakeDelegate(dPre4, 3, 3999);
            MakeDelegate(dK04, 0, 4000);
            appHook(dPre4);
            appHook(dK04);
            for (uint32_t k = 0; k < 262; ++k) {
                MakeDelegate(dBulk, (k & 1) ? 2u : 1u, 4001 + k);
                appHook(dBulk);
            }
            g_busyMask = (1u << 4);  // key-0 busy!
            g_clockUs += 5000;
            endFrame(nullptr, nullptr, 0, 0);  // runs 3999, leaves 263 entries with 4000 (key-0) at head
            const bool over256QueuedOk = (g_runOrder.size() == 1 && g_runOrder[0] == 3999 && NpcPacingTestRead().fifo == 263);
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);  // pre-tick bound fallback over 263-entry queue -> MUST run 4000 (key-0) before ANY 4001..4262!
            const bool over256HeadKey0Ok = (g_runOrder.size() >= 2 && g_runOrder[1] == 4000);
            // Clear busy and drain remaining 4001..4262, then test Part B: key-0 placed PAST index 256 (at index 260)!
            g_busyMask = 0;
            SetNpcPacing(false, 50, 100, 20, false, false, 3);
            endFrame(nullptr, nullptr, 0, 0);

            g_runOrder.clear();
            SetNpcPacing(true, 50, 100, 20, false, false, 3);
            SetNpcPacingBaseGate(25);
            SetNpcPacingGateBounds(10, 17, 100, 0);
            g_clockUs += 16000;
            NpcPacingTestFrameEdge();
            runFrame(nullptr, -1);
            // 260 held entries (actor 1, tags 5000..5259), then key-0 at index 260 (tag 6000), then 3 ready actor-2 entries (7000..7002)
            for (uint32_t k = 0; k < 260; ++k) {
                MakeDelegate(dBulk, 1u, 5000 + k);
                appHook(dBulk);
            }
            MakeDelegate(dK04, 0, 6000);
            appHook(dK04);
            for (uint32_t k = 0; k < 3; ++k) {
                MakeDelegate(dBulk, 2u, 7000 + k);
                appHook(dBulk);
            }
            g_busyMask = (1u << 4);  // key-0 at index 260 busy
            for (int fr = 0; fr < 25 && NpcPacingTestRead().fifo > 0; ++fr) {
                g_clockUs += 5000;
                endFrame(nullptr, nullptr, 0, 0);
                if (NpcPacingTestRead().fifo == 0) break;
                g_clockUs += 16000;
                NpcPacingTestFrameEdge();
                runFrame(nullptr, -1);
            }
            // Verify: all 260 actor-1 entries ran in exact FIFO order 5000..5259 BEFORE 6000 (key-0), and 7000..7002 ran AFTER 6000!
            bool over256TailKey0Ok = (g_runOrder.size() == 264 && NpcPacingTestRead().fifo == 0);
            for (uint32_t k = 0; k < 260 && over256TailKey0Ok; ++k)
                if (g_runOrder[k] != 5000 + k) over256TailKey0Ok = false;
            if (over256TailKey0Ok && (g_runOrder[260] != 6000 || g_runOrder[261] != 7000 || g_runOrder[262] != 7001 || g_runOrder[263] != 7002))
                over256TailKey0Ok = false;

            Check(shownHoldKey0OrderOk && boundKey0OrderOk && preTickDeferredPostOk && preTickFallbackOrderOk && over256QueuedOk &&
                      over256HeadKey0Ok && over256TailKey0Ok,
                  "strict FIFO & key-0 ordering: older busy key-0 always runs before ShownHold kGateDueNow, Gate hAge>=bound, "
                  "pre-tick fallback, and queues > 256 entries (both head and tail key-0 past kGateScan)");

            // Clean up pacing test state
            NpcPacingTestSetAnimBusy(nullptr);
            SetNpcPacingBaseGate(0);
            SetNpcPacing(false, 4, 4096, 15, true, true, 8);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Pending-Pass GC Prep Drain (GcPassIsDeferredNow + busy hold drain + strict budget ceiling)
    // -------------------------------------------------------------------------
    {
        using namespace gcprep_test;
        using gchold_test::g_nowUs;

        // 4a. GcPassIsDeferredNow / GcPassDeferRemainingMs transitions + busy-frame drain
        Setup(1, 2, 500);
        gchold_test::GhReset(500);
        const bool initNotDef = (!GcPassIsDeferredNow() && GcPassDeferRemainingMs() == 0);

        g_nowUs = 20000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        gchold_test::g_elapsedUs = 3000;
        gchold_test::g_unitUs = 0;
        Frame();  // primes g_lastTsl = 59.986f (< 60.0f)

        // Unload 24 fresh levels (age 0 ms!) right as timer pass becomes due on a heavily busy frame!
        for (int i = 0; i < 24; ++i) Push(i);
        gchold_test::g_elapsedUs = 14500;  // >= 13 ms at call (kTime)
        gchold_test::g_unitUs = 3500;      // >= 1 ms character steps (kUnits)
        GcPassAfterBusyNoteStream(0);      // cell added (kAdd)
        GcPassAfterBusyNoteStream(1);      // cell removed (kRemove)

        // Frame 1 (busy, due): held by GcPassAfterBusy -> GcPassIsDeferredNow==true -> drains 8 levels!
        g_nowUs += 100000ull;  // +100 ms
        const char f1 = Frame();
        const uint64_t rem1 = GcPassDeferRemainingMs();
        const bool def1Ok = (f1 != 'P' && GcPassIsDeferredNow() && rem1 == 500 && g_prepared == 8 && g_num == 16);

        // Frame 2 (still busy, 150 ms + GhEngineFrame's 16.667 ms step elapsed in hold -> 334 ms left): drains 8 more
        g_nowUs += 150000ull;
        GcPassAfterBusyNoteStream(0);
        const char f2 = Frame();
        const uint64_t rem2 = GcPassDeferRemainingMs();
        const bool def2Ok = (f2 != 'P' && GcPassIsDeferredNow() && rem2 > 0 && rem2 < rem1 && g_prepared == 16 && g_num == 8);

        // Frame 3 (still busy, ~333 ms elapsed in hold -> 167 ms left): drains final 8 (24 total, 0 left!)
        g_nowUs += 150000ull;
        GcPassAfterBusyNoteStream(0);
        const char f3 = Frame();
        const uint64_t rem3 = GcPassDeferRemainingMs();
        const bool def3Ok = (f3 != 'P' && GcPassIsDeferredNow() && rem3 > 0 && rem3 < rem2 && g_prepared == 24 && g_num == 0);

        // Frame 4 (still busy, > 500 ms bound): bound releases pass -> GcPassIsDeferredNow==false, 0 levels left!
        g_nowUs += 220000ull;
        const int32_t leftBeforePass = g_num;
        const char f4 = Frame();
        uint64_t c[32]{};
        GcPrepAheadTestCounts(c);
        const bool boundDoneOk = (f4 == 'P' && !GcPassIsDeferredNow() && GcPassDeferRemainingMs() == 0 && leftBeforePass == 0 &&
                                  g_order.size() == 24 && GcPrepAheadTestDeferredDrainLevels() == 24 && c[29] == 24);
        Check(initNotDef && def1Ok && def2Ok && def3Ok && boundDoneOk,
              "deferred drain: GcPassIsDeferredNow tracks hold/remaining ms and drains 24 fresh levels across busy 14.5ms+NPC+cell "
              "frames leaving 0 unprepared levels for bound GC pass (deferredDrainLevels=24)");

        // 4b. Strict budget ceiling (hardening: configured budgetUs=250 us is a strict ceiling, NOT a 1 ms floor!)
        Setup(1, 8, 250);
        gchold_test::GhReset(500);
        g_nowUs = 30000000ull;
        gchold_test::g_interval = 60.0f;
        gchold_test::GhTsl() = 59.97f;
        Frame();
        for (int i = 0; i < 12; ++i) Push(i);
        gchold_test::g_elapsedUs = 14000;
        gchold_test::g_unitUs = 2500;
        g_spinUs = 160;  // 1-2 levels hit >= 250 us -> must stop at <= 2 levels (NOT run 6+ levels up to a 1 ms floor!)
        g_nowUs += 16000ull;
        const char fb = Frame();
        g_spinUs = 0;
        GcPrepAheadTestCounts(c);
        const int32_t prepAfterBudget = g_prepared;
        const bool strictCeilingOk = (fb != 'P' && GcPassIsDeferredNow() && prepAfterBudget >= 1 && prepAfterBudget <= 2 &&
                                      g_num == 12 - prepAfterBudget && c[7] == 1 &&
                                      GcPrepAheadTestDeferredDrainLevels() == static_cast<uint64_t>(prepAfterBudget));

        // 4c. Safety gates (menu, lowMemory, worldInTick, GC lock) STILL refuse during deferredDrain!
        // Note: GcPassIsDeferredNow is currently true; test GcPrepAheadFrame directly for menu/lowMem (since GcPassAfterBusy
        // itself releases holds on menu/lowMem) and through full Frame for worldInTick & GC lock!
        GcTimerFrame df{};
        df.tsl = 60.5f;
        df.interval = 60.0f;
        df.purgePending = false;
        df.delayed = true;

        gchold_test::g_menuMode = 1;
        GcPrepAheadFrame(df);
        GcPrepAheadTestCounts(c);
        const bool menuBlocks = (g_prepared == prepAfterBudget && c[14 + 2] == 1);
        gchold_test::g_menuMode = 0;

        g_lowMem = 1;
        GcPrepAheadFrame(df);
        GcPrepAheadTestCounts(c);
        const bool lowMemBlocks = (g_prepared == prepAfterBudget && c[14 + 3] == 1);
        g_lowMem = 0;

        g_uworld[0x13B] = 4;  // bInTick = true
        g_nowUs += 16000ull;
        Frame();
        GcPrepAheadTestCounts(c);
        const bool inTickBlocks = (g_prepared == prepAfterBudget && c[14 + 5] == 1);
        g_uworld[0x13B] = 0;

        g_lockBusy = true;
        g_nowUs += 16000ull;
        Frame();
        GcPrepAheadTestCounts(c);
        const bool lockBlocks = (g_prepared == prepAfterBudget && c[14 + 10] == 1);
        g_lockBusy = false;

        // 4d. Game's own DelayGarbageCollection with GcPassAfterBusy OFF must NOT trigger deferredDrain!
        Setup(1, 2, 500);
        gchold_test::GhReset(0);  // GcPassAfterBusy OFF
        for (int i = 0; i < 4; ++i) Push(i);
        gchold_test::GhTsl() = static_cast<float>(gchold_test::g_interval + 0.5);
        gchold_test::GhFlag() = 1;  // game's own delay flag
        Frame();
        GcPrepAheadTestCounts(c);
        const bool gameDelaySafe = (!GcPassIsDeferredNow() && g_order.empty() && c[14 + 0] == 1 &&
                                    GcPrepAheadTestDeferredDrainLevels() == 0);

        GcPrepAheadTestTeardown();
        gchold_test::GhReset(0);
        GcPassAfterBusyTestTeardown();
        Check(strictCeilingOk && menuBlocks && lowMemBlocks && inTickBlocks && lockBlocks && gameDelaySafe,
              "hardening: enforces configured 250us budget ceiling (no 1ms floor), keeps menu/lowMem/inTick/GCLock safety gates, "
              "and never overrides game's own DelayGarbageCollection");
    }

    // -------------------------------------------------------------------------
    // 5. pre-state Read-Only Diagnostic Counters (rig_import_template.cpp)
    // -------------------------------------------------------------------------
    {
        RigTmplTestBegin(nullptr, nullptr, 65536);
        g_preOrigCalls = 0;

        alignas(16) uint8_t rig[0x400]{};
        alignas(16) uint8_t hier[0x240]{};
        alignas(16) uint8_t ctrl[0x80]{};
        alignas(16) uint8_t skel[0x80]{};
        alignas(16) uint8_t elemBone[0x100]{}, elemNull[0x100]{}, elemCtrl[0x100]{};
        elemBone[0x08] = 1;  // ERigElementType::Bone
        elemNull[0x08] = 2;  // Null
        elemCtrl[0x08] = 4;  // Control
        uint8_t* elemArr5[5] = {elemBone, elemNull, elemBone, elemCtrl, elemBone};  // 5 elems, 3 bones
        uint8_t* elemArr2[2] = {elemBone, elemCtrl};                                // 2 elems, 1 bone

        uint8_t* hierPtr = hier;
        uint8_t* ctrlPtr = ctrl;
        memcpy(rig + 0x398, &hierPtr, 8);   // kRigHier
        memcpy(hier + 0x180, &ctrlPtr, 8);  // kHierCtrl

        uint64_t retBuf[2]{};
        uint64_t nsZero = 0;

        // Pass 1: non-empty only range test (5 elems/3 bones + 2 elems/1 bone)
        // Call 1: !rig[kRigNeedsInit] with 5 elems (3 bones) -> skipNoInit=1, preElem=5..5, preBone=3..3
        rig[0x2F8] = 0;
        uint8_t** p5 = elemArr5;
        int32_t n5 = 5;
        memcpy(hier + 0x70, &p5, 8);
        memcpy(hier + 0x78, &n5, 4);
        RigTmplTestCallImport(rig, ctrl, retBuf, skel, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&FakeOrigImport));

        // Call 2: rig[kRigNeedsInit]=1 with 2 elems (1 bone) -> skipNotEmpty=1, preElem=2..5, preBone=1..3
        rig[0x2F8] = 1;
        uint8_t** p2 = elemArr2;
        int32_t n2 = 2;
        memcpy(hier + 0x70, &p2, 8);
        memcpy(hier + 0x78, &n2, 4);
        RigTmplTestCallImport(rig, ctrl, retBuf, skel, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&FakeOrigImport));

        long long cnt1[3]{};
        int rng1[4]{};
        RigTmplTestGetPreCounts(cnt1, rng1);
        const bool nonEmptyRangeOk = (g_preOrigCalls == 2 && cnt1[0] == 1 && cnt1[1] == 0 && cnt1[2] == 1 &&
                                      rng1[0] == 2 && rng1[1] == 5 && rng1[2] == 1 && rng1[3] == 3);

        // Call 3: !rig[kRigNeedsInit] with empty hierarchy (0 elems) -> skipNoInit=2, skipNoInitEmpty=1, preElemMin=0, preBoneMin=0
        rig[0x2F8] = 0;
        int32_t n0 = 0;
        memcpy(hier + 0x78, &n0, 4);
        RigTmplTestCallImport(rig, ctrl, retBuf, skel, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&FakeOrigImport));

        // Call 4: wrong controller (not Altar's) -> must NOT increment skipNoInit or skipNotEmpty, still calls orig
        uint8_t otherCtrl[0x80]{};
        rig[0x2F8] = 0;
        RigTmplTestCallImport(rig, otherCtrl, retBuf, skel, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&FakeOrigImport));
        rig[0x2F8] = 1;
        memcpy(hier + 0x78, &n2, 4);
        RigTmplTestCallImport(rig, otherCtrl, retBuf, skel, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&FakeOrigImport));

        long long cnt2[3]{};
        int rng2[4]{};
        RigTmplTestGetPreCounts(cnt2, rng2);
        const bool fullPreOk = (g_preOrigCalls == 5 && cnt2[0] == 2 && cnt2[1] == 1 && cnt2[2] == 1 &&
                                rng2[0] == 0 && rng2[1] == 5 && rng2[2] == 0 && rng2[3] == 3);

        RigTmplTestEnd();
        Check(nonEmptyRangeOk && fullPreOk,
              "pre-state counters: counts skipNoInit (with empty sub-count), skipNotEmpty, and min/max preElem & preBone with 100% stock pass-through");
    }
}
