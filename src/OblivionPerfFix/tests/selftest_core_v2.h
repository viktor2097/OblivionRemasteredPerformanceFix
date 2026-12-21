// Self-test suite for Stage 1 core C++20 foundation (util.h, pattern.h, detour.h, ue_reflect.h).
#pragma once

#include "detour.h"
#include "pattern.h"
#include "ue_reflect.h"
#include "util.h"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace selftest_core_v2 {

static int g_callHookHits = 0;
static int g_detourHookHits = 0;
static int (*g_origCallFn)(int) = nullptr;
static int (*g_origDetourFn)(int) = nullptr;

static int __declspec(noinline) FakeTargetAdd(int x) { return x + 7; }
static int __declspec(noinline) HookCallAdd(int x)
{
    ++g_callHookHits;
    return g_origCallFn ? g_origCallFn(x) + 100 : -1;
}
static int __declspec(noinline) HookDetourAdd(int x)
{
    ++g_detourHookHits;
    return g_origDetourFn ? g_origDetourFn(x) + 1000 : -1;
}

static bool FailWriteCode(void*, std::span<const uint8_t>) { return false; }
static BOOL FailProtectMem(void*, size_t, DWORD, DWORD*) { return FALSE; }

static void Run(const opf::GameModule& game)
{
    using namespace opf;
    using namespace opf::util;
    using namespace opf::pat;
    using namespace opf::hook;

    // 1. util.h: timing, atomics, unaligned, rel32, SafeRead
    {
        Check(QpcFreq() > 0, "core_v2: QpcFreq > 0");
        const uint64_t t0 = NowTicks();
        Check(t0 > 0, "core_v2: NowTicks > 0");
        Check(TicksToMs(QpcFreq()) > 999.0 && TicksToMs(QpcFreq()) < 1001.0, "core_v2: TicksToMs(freq) == 1000");

        std::atomic<uint64_t> hi{5}, lo{50};
        AtomicMax(hi, uint64_t{3});
        AtomicMax(hi, uint64_t{42});
        AtomicMin(lo, uint64_t{80});
        AtomicMin(lo, uint64_t{12});
        Check(hi.load() == 42 && lo.load() == 12, "core_v2: AtomicMax/AtomicMin");

        uint8_t buf[16]{};
        WriteUnaligned<uint32_t>(buf + 3, 0x12345678u);
        Check(ReadUnaligned<uint32_t>(buf + 3) == 0x12345678u, "core_v2: unaligned u32 roundtrip");

        uint32_t v = 0;
        Check(SafeRead(buf + 3, v) && v == 0x12345678u, "core_v2: SafeRead valid");
        Check(!SafeRead(reinterpret_cast<const void*>(0x1234), v), "core_v2: SafeRead null/low rejected");
        Check(SafeReadOr<uint32_t>(nullptr, 0xCAFEu) == 0xCAFEu, "core_v2: SafeReadOr fallback");
        Check(SafeReadPtr(nullptr, 0x10) == nullptr, "core_v2: SafeReadPtr null");
    }

    // 2. pattern.h: FunctionRange & StringXrefs on real mapped EXE
    {
        if (game.text.begin && game.rdata.begin) {
            const uint8_t* fnB = nullptr;
            const uint8_t* fnE = nullptr;
            const uint8_t* probe = game.text.begin + 0x2527405;  // inside FD3D12PipelineState::InternalGetPipelineState
            Check(FunctionRange(game, probe, &fnB, &fnE) && fnB <= probe && probe < fnE,
                  "core_v2: FunctionRange finds .pdata bounds on real EXE");

            // Known ASCII string in UE5 Shipping EXE ("None" or "Engine")
            const uint8_t* strHit = FindAsciiString(game.rdata, "r.D3D12.PSO.DriverOptimizedDiskCache");
            if (!strHit) strHit = FindAsciiString(game.rdata, "FShaderPipelineCache");
            Check(strHit != nullptr || FindWideString(game.rdata, L"Engine") != nullptr,
                  "core_v2: FindAsciiString/FindWideString locates .rdata literals");
        }
        // Synthetic FindRipLeaXrefs + FindCallsInRange
        uint8_t fakeImg[128]{};
        uint8_t* strLoc = fakeImg + 96;
        std::memcpy(strLoc, "HelloUE", 8);
        // 48 8D 0D <disp32> at fakeImg+10 pointing to fakeImg+96
        fakeImg[10] = 0x48;
        fakeImg[11] = 0x8D;
        fakeImg[12] = 0x0D;
        WriteRel32(fakeImg + 13, strLoc);
        // E8 <disp32> at fakeImg+30 calling fakeImg+64
        fakeImg[30] = 0xE8;
        WriteRel32(fakeImg + 31, fakeImg + 64);
        const Section sec{fakeImg, fakeImg + 90};
        const auto xrefs = FindRipLeaXrefs(sec, strLoc);
        Check(xrefs.size() == 1 && xrefs[0] == fakeImg + 10, "core_v2: FindRipLeaXrefs exact match");
        const auto calls = FindCallsInRange(fakeImg, fakeImg + 60, fakeImg + 64);
        Check(calls.size() == 1 && calls[0] == fakeImg + 30 && FollowCall(calls[0]) == fakeImg + 64,
              "core_v2: FindCallsInRange + FollowCall");
    }

    // 3. detour.h: x64::Emitter, InstallCallRedirect, InstallEntryDetour, InstallPointerHook + fault injection
    {
        uint8_t tmp[32]{};
        x64::Emitter em(tmp, sizeof tmp);
        em.jmpAbs(reinterpret_cast<void*>(0x1122334455667788ull)).nopPad(2);
        Check(em.ok() && em.size() == 16 && tmp[0] == 0xFF && tmp[1] == 0x25 && tmp[14] == 0x90 && tmp[15] == 0x90,
              "core_v2: x64::Emitter jmpAbs + nopPad");

        // Overflow detection
        x64::Emitter tiny(tmp, 8);
        tiny.jmpAbs(reinterpret_cast<void*>(0x1234ull));
        Check(!tiny.ok(), "core_v2: x64::Emitter bounds check catches overflow");

        // Live functional test of InstallCallRedirect on an allocated executable stub
        auto* callerPage = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
        Check(callerPage != nullptr, "core_v2: alloc test callerPage");
        if (callerPage) {
            // sub rsp, 28h; call rel32 (to local relay -> FakeTargetAdd); add rsp, 28h; ret
            // Place local relay at callerPage + 64 so initial call is rel32 reachable
            x64::Emitter relEm(callerPage + 64, 32);
            relEm.jmpAbs(reinterpret_cast<void*>(&FakeTargetAdd));
            x64::Emitter fnEm(callerPage, 64);
            fnEm.bytes({0x48, 0x83, 0xEC, 0x28});  // sub rsp, 0x28
            uint8_t* callSite = fnEm.cursor();
            fnEm.callRel32(callerPage + 64);
            fnEm.bytes({0x48, 0x83, 0xC4, 0x28, 0xC3});  // add rsp, 0x28; ret
            FlushInstructionCache(GetCurrentProcess(), callerPage, 128);

            using CallFn = int (*)(int);
            const auto invoke = reinterpret_cast<CallFn>(callerPage);
            Check(invoke(5) == 12, "core_v2: baseline call stub returns 12");

            // Fault injection: SealExecMemory fails -> original untouched, outOrig unchanged
            rollback::RollbackOps failSeal{};
            failSeal.protectMem = &FailProtectMem;
            g_origCallFn = nullptr;
            // Make sure hook needs relay OR test write failure
            rollback::RollbackOps failWrite{};
            failWrite.writeCode = &FailWriteCode;
            const auto rFail = InstallCallRedirect("core_v2_fail", callSite, &HookCallAdd, &g_origCallFn, false, failWrite);
            Check(!rFail.ok && g_origCallFn == nullptr && invoke(5) == 12,
                  "core_v2: InstallCallRedirect failed write restores & clears orig");

            // Success path
            g_callHookHits = 0;
            g_origCallFn = nullptr;
            const auto rOk = InstallCallRedirect("core_v2_call", callSite, &HookCallAdd, &g_origCallFn, false);
            Check(rOk.ok && g_origCallFn != nullptr && invoke(5) == 112 && g_callHookHits == 1,
                  "core_v2: InstallCallRedirect intercepts and chains to orig");

            // Entry detour test at callerPage + 128: mov eax, ecx; add eax, 3; ret (6 bytes: 89 C8 83 C0 03 C3)
            uint8_t* targetFn = callerPage + 128;
            static constexpr uint8_t kLeaf[6] = {0x89, 0xC8, 0x83, 0xC0, 0x03, 0xC3};
            std::memcpy(targetFn, kLeaf, sizeof kLeaf);
            FlushInstructionCache(GetCurrentProcess(), targetFn, 16);
            const auto leaf = reinterpret_cast<CallFn>(targetFn);
            Check(leaf(10) == 13, "core_v2: baseline entry detour leaf returns 13");

            g_detourHookHits = 0;
            g_origDetourFn = nullptr;
            const auto rDet = InstallEntryDetour("core_v2_detour", targetFn, 5, &HookDetourAdd, &g_origDetourFn, false);
            Check(rDet.ok && g_origDetourFn != nullptr && leaf(10) == 1013 && g_detourHookHits == 1,
                  "core_v2: InstallEntryDetour intercepts and runs stolen-byte trampoline");

            // Pointer/vtable hook test
            void* slotVal = reinterpret_cast<void*>(&FakeTargetAdd);
            CallFn origPtr = nullptr;
            const auto rPtr = InstallPointerHook("core_v2_ptr", &slotVal, &HookCallAdd, &origPtr, false, false);
            Check(rPtr.ok && origPtr == &FakeTargetAdd && slotVal == reinterpret_cast<void*>(&HookCallAdd),
                  "core_v2: InstallPointerHook updates slot and captures orig");

            if (rOk.codePage) FreeOwnCode(rOk.codePage);
            if (rDet.codePage) FreeOwnCode(rDet.codePage);
            VirtualFree(callerPage, 0, MEM_RELEASE);
        }
    }

    // 4. ue_reflect.h: synthetic FNamePool + UStruct / SuperStruct / FProperty / UFunction chain
    {
        // Build minimal FNamePool with 1 block containing: "None" (idx 0), "BaseClass" (idx 4), "SubClass" (idx 10),
        // "MyProp" (idx 16), "SuperProp" (idx 21), "MyFunc" (idx 28)
        alignas(8) uint8_t block0[256]{};
        auto putName = [&](uint32_t compIdx, const char* s) {
            const uint32_t off = compIdx * 2u;
            const uint16_t len = static_cast<uint16_t>(std::strlen(s));
            const uint16_t hdr = static_cast<uint16_t>(len << 6);  // ANSI (bit 0 = 0)
            WriteUnaligned<uint16_t>(block0 + off, hdr);
            std::memcpy(block0 + off + 2, s, len);
        };
        putName(0, "None");
        putName(4, "BaseClass");
        putName(10, "SubClass");
        putName(16, "MyProp");
        putName(21, "SuperProp");
        putName(28, "MyFunc");

        alignas(8) uint8_t fakePool[64]{};
        WriteUnaligned<uint32_t>(fakePool + 8, 1u);     // CurrentBlock = 1
        WriteUnaligned<uint32_t>(fakePool + 12, 128u);  // CurrentByteCursor
        WriteUnaligned<const uint8_t*>(fakePool + 16, block0);

        ue::SetFNamePoolOverrideForTest(fakePool);

        char nbuf[64]{};
        Check(ue::ReadFName(4, nbuf, sizeof nbuf) == 9 && std::strcmp(nbuf, "BaseClass") == 0,
              "core_v2: ue::ReadFName decodes ANSI FNamePool entry");
        Check(ue::FNameEquals(10, "SubClass") && ue::FNameEquals(10, "subclass", true),
              "core_v2: ue::FNameEquals exact and case-insensitive");

        // Build BaseClass, SubClass, FProperty nodes, UFunction node, and an instance object
        alignas(8) uint8_t baseCls[0x80]{};
        alignas(8) uint8_t subCls[0x80]{};
        alignas(8) uint8_t superProp[0x80]{};
        alignas(8) uint8_t subProp[0x80]{};
        alignas(8) uint8_t fnObj[0x40]{};
        alignas(8) uint8_t instObj[0x40]{};

        WriteUnaligned<ue::NameId>(baseCls + ue::kObjName, {4, 0});
        WriteUnaligned<ue::NameId>(subCls + ue::kObjName, {10, 0});
        WriteUnaligned<const uint8_t*>(subCls + ue::kStructSuper, baseCls);

        WriteUnaligned<ue::NameId>(superProp + ue::kFFieldName, {21, 0});
        WriteUnaligned<int32_t>(superProp + ue::kPropElementSize, 8);
        WriteUnaligned<int32_t>(superProp + ue::kPropOffset, 0x120);
        WriteUnaligned<const uint8_t*>(baseCls + ue::kStructChildProperties, superProp);

        WriteUnaligned<ue::NameId>(subProp + ue::kFFieldName, {16, 0});
        WriteUnaligned<int32_t>(subProp + ue::kPropElementSize, 4);
        WriteUnaligned<int32_t>(subProp + ue::kPropOffset, 0x240);
        WriteUnaligned<const uint8_t*>(subCls + ue::kStructChildProperties, subProp);

        WriteUnaligned<ue::NameId>(fnObj + ue::kObjName, {28, 0});
        WriteUnaligned<const uint8_t*>(baseCls + ue::kStructChildren, fnObj);

        WriteUnaligned<const uint8_t*>(instObj + ue::kObjClass, subCls);
        WriteUnaligned<ue::NameId>(instObj + ue::kObjName, {10, 0});

        Check(ue::IsA(instObj, "SubClass") && ue::IsA(instObj, "BaseClass") && !ue::IsA(instObj, "OtherClass"),
              "core_v2: ue::IsA walks SuperStruct chain by name");
        Check(ue::PropOffsetByName(subCls, "MyProp", 4) == 0x240,
              "core_v2: ue::PropOffsetByName finds own property");
        Check(ue::PropOffsetByName(subCls, "SuperProp", 8) == 0x120,
              "core_v2: ue::PropOffsetByName walks SuperStruct for inherited property");
        Check(ue::PropOffsetByName(subCls, "SuperProp", 4) == -1,
              "core_v2: ue::PropOffsetByName rejects wrong element size");
        Check(ue::FindFunctionByName(subCls, "MyFunc") == fnObj,
              "core_v2: ue::FindFunctionByName walks Children + SuperStruct");

        ue::SetFNamePoolOverrideForTest(nullptr);
    }
}

}  // namespace selftest_core_v2
