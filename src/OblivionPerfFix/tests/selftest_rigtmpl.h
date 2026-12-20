// RigImportTemplate self-test (public since 1.3.0, worker rig130i; design rig130h; pre-state extension 2026-12-20),
// included by selftest.cpp: on the mapped exe every pattern (35) is found once, the 11 call-graph cross-checks pass, and all 55
// member offsets read from the game's code match; nothing is installed. Then the guard, copied-hierarchy table, RT-N1, table-full,
// and late-install checks with fakes, followed by full differential equivalence tests covering empty-start and non-empty
// pre-state (Bone/Null/Control, needsInit=1 and needsInit=0, mutated animated Current poses, bReset=true vs in-place bReset=false,
// tail-owner safety fallback, flag/namespace differentiation, 11 pre-state mismatch rejections, 11 unsupported pre-state rejections,
// listener rejections, mark/template table-full fail-closed, and verify mode ok + diff detection).
#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

namespace opf {
void RigTmplTestSetFactory(uint8_t* (*fakeNewHier)(const void*), size_t maxTemplates);
void RigTmplTestGetPreStateStats(long long out[13]);
bool RigTmplTestSerializeFull(const uint8_t* hier, std::vector<uint8_t>* outBytes);
}  // namespace opf

namespace rtm {
struct DestroyCall {
    uint8_t* hier;
    uint8_t* elem;
    int owned;
};
DestroyCall g_calls[64];
int g_nCalls = 0;
int g_copies = 0;
void FakeDestroy(uint8_t* hier, uint8_t** pElem)
{
    uint8_t* const e = pElem ? *pElem : nullptr;
    int owned = -1;
    if (e) memcpy(&owned, e + 0xBC, 4);
    g_calls[g_nCalls++ & 63] = {hier, e, owned};
}
uint8_t* g_copyElems[16];  // what the fake copy leaves in the hierarchy's Elements (+0x70, num +0x78)
int g_copyElemNum = 0;
void FakeCopy(uint8_t* hier, uint8_t*)
{
    ++g_copies;
    uint8_t* const arr = reinterpret_cast<uint8_t*>(g_copyElems);
    memcpy(hier + 0x70, &arr, 8);
    memcpy(hier + 0x78, &g_copyElemNum, 4);
}
int Owned(const uint8_t* e)
{
    int v;
    memcpy(&v, e + 0xBC, 4);
    return v;
}
void SetOwned(uint8_t* e, int v) { memcpy(e + 0xBC, &v, 4); }

// ---- differential simulation harness (faithful UE 5.3 URigHierarchy + FRig*Element layouts) ----
namespace prestate {

struct SimKey {
    uint8_t type;
    uint8_t pad[3];
    uint32_t nameLo;
    uint32_t nameHi;
};
static_assert(sizeof(SimKey) == 12);

struct SimSkel {
    alignas(16) uint8_t raw[0x80]{};
    std::vector<uint8_t> info;  // N * 12B: { FName(8B), int32 parent(4B) }
    std::vector<uint8_t> pose;  // N * 0x60B FTransform
    int count = 0;

    void AddBone(uint64_t name, int32_t parentIdx, double tx, double ty, double tz, uint64_t padNoise = 0xCAFEBABE12345678ull)
    {
        const size_t iOff = info.size();
        info.resize(iOff + 12, 0);
        memcpy(info.data() + iOff, &name, 8);
        memcpy(info.data() + iOff + 8, &parentIdx, 4);

        const size_t pOff = pose.size();
        pose.resize(pOff + 0x60, 0);
        uint8_t* t = pose.data() + pOff;
        double q[4] = {0.0, 0.0, 0.0, 1.0};
        double tr[3] = {tx, ty, tz};
        double sc[3] = {1.0, 1.0, 1.0};
        memcpy(t + 0, q, 32);
        memcpy(t + 32, tr, 24);
        memcpy(t + 56, &padNoise, 8);  // SIMD pad lane 1 (must be ignored)
        memcpy(t + 64, sc, 24);
        memcpy(t + 88, &padNoise, 8);  // SIMD pad lane 2 (must be ignored)
        ++count;
        Sync();
    }
    void Sync()
    {
        uint8_t* pi = info.empty() ? nullptr : info.data();
        uint8_t* pp = pose.empty() ? nullptr : pose.data();
        memcpy(raw + 0x20, &pi, 8);
        memcpy(raw + 0x28, &count, 4);
        memcpy(raw + 0x30, &pp, 8);
        memcpy(raw + 0x38, &count, 4);
    }
};

struct TypeSlot {
    uint8_t** data;
    int32_t num;
    int32_t max;
};
static_assert(sizeof(TypeSlot) == 16);

inline size_t ElemSizeForType(uint8_t type)
{
    switch (type) {
        case 1: return 0x2C0;  // Bone
        case 2: return 0x3B0;  // Null
        case 4: return 0x8F0;  // Control
        default: return 0x3B0;
    }
}
inline int TypeBucket(uint8_t type)
{
    switch (type) {
        case 1: return 0;
        case 2: return 1;
        case 4: return 2;
        case 8: return 3;
        case 16: return 4;
        case 32: return 5;
        default: return 6;
    }
}

inline void WriteFTransform(uint8_t* dst, double tx, double ty, double tz, double sx = 1.0, uint64_t pad = 0)
{
    double q[4] = {0.0, 0.0, 0.0, 1.0};
    double tr[3] = {tx, ty, tz};
    double sc[3] = {sx, sx, sx};
    memcpy(dst + 0, q, 32);
    memcpy(dst + 32, tr, 24);
    memcpy(dst + 56, &pad, 8);
    memcpy(dst + 64, sc, 24);
    memcpy(dst + 88, &pad, 8);
}

inline void WriteLocalGlobal(uint8_t* lg, double tx, double ty, double tz, uint8_t ld = 0, uint8_t gd = 0, uint64_t pad = 0)
{
    WriteFTransform(lg + 0x00, tx, ty, tz, 1.0, pad);
    WriteFTransform(lg + 0x60, tx + 10.0, ty + 20.0, tz + 30.0, 1.0, pad ^ 0x5555ull);
    lg[0xC0] = ld;
    lg[0xC1] = gd;
}

struct SimHier {
    alignas(16) uint8_t raw[0x380]{};
    alignas(16) uint8_t ctrl[0x80]{};
    alignas(16) uint8_t rig[0x400]{};
    void* notifyTailNode = nullptr;

    std::vector<uint8_t*> elems;
    std::vector<uint8_t*> byTypeVec[7];
    TypeSlot byType[7]{};
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    std::vector<std::unique_ptr<uint8_t[]>> auxBufs;

    const void* rigCls = reinterpret_cast<const void*>(0x1001);
    const void* hierCls = reinterpret_cast<const void*>(0x2001);

    SimHier()
    {
        uint8_t* hPtr = raw;
        uint8_t* cPtr = ctrl;
        void* tailPtr = &notifyTailNode;
        memcpy(rig + 0x10, &rigCls, 8);
        memcpy(rig + 0x398, &hPtr, 8);
        rig[0x2F8] = 1;
        memcpy(raw + 0x10, &hierCls, 8);
        memcpy(raw + 0x180, &cPtr, 8);
        memcpy(raw + 0x348, &tailPtr, 8);
        Sync();
    }

    uint8_t* AllocAux(size_t n)
    {
        auto b = std::make_unique<uint8_t[]>(n);
        memset(b.get(), 0, n);
        uint8_t* p = b.get();
        auxBufs.push_back(std::move(b));
        return p;
    }

    uint8_t* AddSingleElement(uint8_t type, uint64_t name, int32_t createdAt = -1)
    {
        const size_t sz = ElemSizeForType(type);
        auto blk = std::make_unique<uint8_t[]>(sz);
        memset(blk.get(), 0, sz);
        uint8_t* e = blk.get();
        blocks.push_back(std::move(blk));
        e[0x08] = type;
        memcpy(e + 0x0C, &name, 8);
        memcpy(e + 0xB8, &createdAt, 4);
        const int32_t owned = 1;
        memcpy(e + 0xBC, &owned, 4);
        WriteLocalGlobal(e + 0xD0, 0.0, 0.0, 0.0);
        WriteLocalGlobal(e + 0x1A0, 0.0, 0.0, 0.0);
        if (type == 4) {
            WriteLocalGlobal(e + 0x570, 0.0, 0.0, 0.0);
            WriteLocalGlobal(e + 0x640, 0.0, 0.0, 0.0);
            WriteLocalGlobal(e + 0x710, 0.0, 0.0, 0.0);
            WriteLocalGlobal(e + 0x7E0, 0.0, 0.0, 0.0);
        }
        elems.push_back(e);
        Sync();
        return e;
    }

    void SetCachedName(uint8_t* e, const wchar_t* text)
    {
        const int32_t len = text ? static_cast<int32_t>(wcslen(text) + 1) : 0;
        if (len == 0) {
            uint8_t* nullp = nullptr;
            memcpy(e + 0x18, &nullp, 8);
            memcpy(e + 0x20, &len, 4);
            return;
        }
        uint8_t* buf = AllocAux(static_cast<size_t>(len) * 2);
        memcpy(buf, text, static_cast<size_t>(len) * 2);
        memcpy(e + 0x18, &buf, 8);
        memcpy(e + 0x20, &len, 4);
        memcpy(e + 0x24, &len, 4);
    }

    void Sync()
    {
        for (int t = 0; t < 7; ++t) byTypeVec[t].clear();
        for (size_t i = 0; i < elems.size(); ++i) {
            uint8_t* e = elems[i];
            const int32_t idx = static_cast<int32_t>(i);
            memcpy(e + 0x28, &idx, 4);
            const int b = TypeBucket(e[0x08]);
            const int32_t sub = static_cast<int32_t>(byTypeVec[b].size());
            memcpy(e + 0x2C, &sub, 4);
            byTypeVec[b].push_back(e);
        }
        for (int t = 0; t < 7; ++t) {
            byType[t].data = byTypeVec[t].empty() ? nullptr : byTypeVec[t].data();
            byType[t].num = static_cast<int32_t>(byTypeVec[t].size());
            byType[t].max = byType[t].num;
        }
        uint8_t** ePtr = elems.empty() ? nullptr : elems.data();
        const int32_t eNum = static_cast<int32_t>(elems.size());
        TypeSlot* btPtr = byType;
        const int32_t btNum = 7;
        memcpy(raw + 0x70, &ePtr, 8);
        memcpy(raw + 0x78, &eNum, 4);
        memcpy(raw + 0x7C, &eNum, 4);
        memcpy(raw + 0xA8, &btPtr, 8);
        memcpy(raw + 0xB0, &btNum, 4);
        memcpy(raw + 0xB4, &btNum, 4);
    }

    uint16_t Topo() const
    {
        uint16_t v;
        memcpy(&v, raw + 0x68, 2);
        return v;
    }
    void SetTopo(uint16_t v) { memcpy(raw + 0x68, &v, 2); }
    uint16_t Meta() const
    {
        uint16_t v;
        memcpy(&v, raw + 0x6A, 2);
        return v;
    }
    void SetMeta(uint16_t v) { memcpy(raw + 0x6A, &v, 2); }
};

std::unordered_map<const uint8_t*, SimHier*> g_hierMap;
std::unordered_map<const uint8_t*, SimHier*> g_ctrlMap;
std::unordered_map<const uint8_t*, SimSkel*> g_skelMap;
std::vector<std::unique_ptr<SimHier>> g_factoryPool;
int g_simCopyResets = 0;
int g_simCopyInPlace = 0;
int g_simStockCalls = 0;
bool g_simInjectDiff = false;

void RegisterHier(SimHier* h)
{
    g_hierMap[h->raw] = h;
    g_ctrlMap[h->ctrl] = h;
}

uint8_t* FakeNewHier(const void* cls)
{
    auto h = std::make_unique<SimHier>();
    h->hierCls = cls;
    memcpy(h->raw + 0x10, &cls, 8);
    SimHier* ptr = h.get();
    g_factoryPool.push_back(std::move(h));
    RegisterHier(ptr);
    return ptr->raw;
}

void CopyTArray(SimHier* dstH, uint8_t* dstArr, const uint8_t* srcArr, size_t stride)
{
    int32_t n = 0;
    memcpy(&n, srcArr + 8, 4);
    const uint8_t* srcData = nullptr;
    memcpy(&srcData, srcArr, 8);
    uint8_t* dstData = nullptr;
    if (n > 0 && srcData) {
        dstData = dstH->AllocAux(static_cast<size_t>(n) * stride);
        memcpy(dstData, srcData, static_cast<size_t>(n) * stride);
    }
    memcpy(dstArr, &dstData, 8);
    memcpy(dstArr + 8, &n, 4);
    memcpy(dstArr + 12, &n, 4);
}

void SimCopyHierarchy(uint8_t* dstRaw, uint8_t* srcRaw)
{
    SimHier* dst = g_hierMap[dstRaw];
    SimHier* src = g_hierMap[srcRaw];
    if (!dst || !src) return;
    const int dn = static_cast<int>(dst->elems.size());
    const int sn = static_cast<int>(src->elems.size());
    if (dn == 0 && sn == 0) return;

    bool bReset = dn < sn;
    if (!bReset) {
        for (int t = 0; t < 7; ++t)
            if (dst->byType[t].num < src->byType[t].num) bReset = true;
    }
    if (!bReset) {
        for (int i = 0; i < sn; ++i) {
            if (dst->elems[i][0x08] != src->elems[i][0x08]) bReset = true;
            int32_t ds = 0, ss = 0;
            memcpy(&ds, dst->elems[i] + 0x2C, 4);
            memcpy(&ss, src->elems[i] + 0x2C, 4);
            if (ds != ss) bReset = true;
        }
    }

    // Clear selection & metadata map (Reset_Impl)
    int32_t zero = 0;
    memcpy(dst->raw + 0x178, &zero, 4);
    memcpy(dst->raw + 0x2C0, &zero, 4);
    memcpy(dst->raw + 0x2EC, &zero, 4);

    if (bReset) {
        ++g_simCopyResets;
        dst->elems.clear();
        dst->blocks.clear();
        dst->auxBufs.clear();
        // Batch-allocate one contiguous block per element type (exact match to CopyHierarchy NewElement)
        uint8_t* typeBase[7]{};
        int typeCursor[7]{};
        for (int t = 0; t < 7; ++t) {
            const int cnt = src->byType[t].num;
            if (cnt <= 0) continue;
            const uint8_t elemType = src->byTypeVec[t][0][0x08];
            const size_t sz = ElemSizeForType(elemType);
            auto blk = std::make_unique<uint8_t[]>(sz * static_cast<size_t>(cnt));
            memset(blk.get(), 0, sz * static_cast<size_t>(cnt));
            typeBase[t] = blk.get();
            dst->blocks.push_back(std::move(blk));
            for (int k = 0; k < cnt; ++k) {
                uint8_t* e = typeBase[t] + static_cast<size_t>(k) * sz;
                e[0x08] = elemType;
                const int32_t owned = (k == 0) ? cnt : 0;  // block owner at k==0, members 0
                memcpy(e + 0xBC, &owned, 4);
            }
        }
        dst->elems.resize(static_cast<size_t>(sn));
        for (int i = 0; i < sn; ++i) {
            const uint8_t elemType = src->elems[i][0x08];
            const int b = TypeBucket(elemType);
            const size_t sz = ElemSizeForType(elemType);
            dst->elems[i] = typeBase[b] + static_cast<size_t>(typeCursor[b]++) * sz;
        }
    } else {
        ++g_simCopyInPlace;
        if (dn > sn) dst->elems.resize(static_cast<size_t>(sn));
    }

    // Pass 1: copy headers & indices
    for (int i = 0; i < sn; ++i) {
        uint8_t* de = dst->elems[i];
        const uint8_t* se = src->elems[i];
        memcpy(de + 0x08, se + 0x08, 12);  // Key
        CopyTArray(dst, de + 0x18, se + 0x18, 2);  // CachedNameString
        memcpy(de + 0x28, se + 0x28, 8);   // Index, SubIndex
        memcpy(de + 0xB8, se + 0xB8, 4);   // CreatedAtInstructionIndex
        de[0xC4] = 0;                      // bSelected = 0
    }
    dst->Sync();

    // Pass 2: virtual CopyFrom (remapping element pointers by Index)
    auto remapPtr = [&](const uint8_t* p) -> uint8_t* {
        if (!p) return nullptr;
        int32_t idx = -1;
        memcpy(&idx, p + 0x28, 4);
        return (idx >= 0 && idx < sn) ? dst->elems[idx] : nullptr;
    };
    for (int i = 0; i < sn; ++i) {
        uint8_t* de = dst->elems[i];
        const uint8_t* se = src->elems[i];
        const uint8_t type = se[0x08];
        if (type != 1 && type != 2 && type != 4) continue;
        memcpy(de + 0xD0, se + 0xD0, 0x1A0);  // Pose.Current + Pose.Initial
        // ElementsToDirty
        int32_t dNum = 0;
        memcpy(&dNum, se + 0x2A8, 4);
        memcpy(de + 0x2A8, &dNum, 4);
        if (dNum > 0) {
            const uint8_t* sPtr = nullptr;
            memcpy(&sPtr, se + 0x2A0, 8);
            if (!sPtr) sPtr = se + 0x270;
            uint8_t* dPtr = de + 0x270;
            if (dNum > 3) {
                dPtr = dst->AllocAux(static_cast<size_t>(dNum) * 16);
                memcpy(de + 0x2A0, &dPtr, 8);
            } else {
                uint8_t* nullp = nullptr;
                memcpy(de + 0x2A0, &nullp, 8);
            }
            for (int j = 0; j < dNum; ++j) {
                const uint8_t* sp = nullptr;
                memcpy(&sp, sPtr + static_cast<size_t>(j) * 16, 8);
                uint8_t* dp = remapPtr(sp);
                memcpy(dPtr + static_cast<size_t>(j) * 16, &dp, 8);
                memcpy(dPtr + static_cast<size_t>(j) * 16 + 8, sPtr + static_cast<size_t>(j) * 16 + 8, 8);
            }
        } else {
            uint8_t* nullp = nullptr;
            memcpy(de + 0x2A0, &nullp, 8);
        }
        if (type == 1) {
            const uint8_t* sp = nullptr;
            memcpy(&sp, se + 0x2B0, 8);
            uint8_t* dp = remapPtr(sp);
            memcpy(de + 0x2B0, &dp, 8);
            de[0x2B8] = se[0x2B8];
        } else {
            // MultiParent (Null=2, Control=4)
            int32_t pcNum = 0;
            memcpy(&pcNum, se + 0x350, 4);
            memcpy(de + 0x350, &pcNum, 4);
            if (pcNum > 0) {
                const uint8_t* sPtr = nullptr;
                memcpy(&sPtr, se + 0x340, 8);
                if (!sPtr) sPtr = se + 0x2B0;
                uint8_t* dPtr = de + 0x2B0;
                if (pcNum > 1) {
                    dPtr = dst->AllocAux(static_cast<size_t>(pcNum) * 0x90);
                    memcpy(de + 0x340, &dPtr, 8);
                } else {
                    uint8_t* nullp = nullptr;
                    memcpy(de + 0x340, &nullp, 8);
                }
                for (int j = 0; j < pcNum; ++j) {
                    const uint8_t* sc = sPtr + static_cast<size_t>(j) * 0x90;
                    uint8_t* dc = dPtr + static_cast<size_t>(j) * 0x90;
                    memcpy(dc, sc, 0x90);
                    const uint8_t* sp = nullptr;
                    memcpy(&sp, sc, 8);
                    uint8_t* dp = remapPtr(sp);
                    memcpy(dc, &dp, 8);
                }
            } else {
                uint8_t* nullp = nullptr;
                memcpy(de + 0x340, &nullp, 8);
            }
            if (type == 4) {
                memcpy(de + 0x3B0, se + 0x3B0, 0x1C0);
                CopyTArray(dst, de + 0x3B0 + 0x10, se + 0x3B0 + 0x10, 2);
                CopyTArray(dst, de + 0x3B0 + 0x158, se + 0x3B0 + 0x158, 12);
                CopyTArray(dst, de + 0x3B0 + 0x168, se + 0x3B0 + 0x168, 12);
                CopyTArray(dst, de + 0x3B0 + 0x178, se + 0x3B0 + 0x178, 12);
                CopyTArray(dst, de + 0x3B0 + 0x188, se + 0x3B0 + 0x188, 12);
                CopyTArray(dst, de + 0x3B0 + 0x1A0, se + 0x3B0 + 0x1A0, 1);
                memcpy(de + 0x570, se + 0x570, 0x378);  // Offset, Shape, PreferredEulerAngles
            }
        }
    }
    dst->SetTopo(src->Topo());
    dst->SetMeta(src->Meta());
}

void SimResetPoseToInitial(SimHier* h)
{
    for (uint8_t* e : h->elems) {
        const uint8_t type = e[0x08];
        if (type == 2 || type == 4) {
            int32_t pcNum = 0;
            memcpy(&pcNum, e + 0x350, 4);
            uint8_t* pcPtr = nullptr;
            memcpy(&pcPtr, e + 0x340, 8);
            if (!pcPtr) pcPtr = e + 0x2B0;
            for (int j = 0; j < pcNum; ++j)
                memcpy(pcPtr + static_cast<size_t>(j) * 0x90 + 0x08, pcPtr + static_cast<size_t>(j) * 0x90 + 0x14, 12);
        }
        if (type == 4) {
            memcpy(e + 0x570, e + 0x640, 0xD0);  // Offset.Current = Offset.Initial
            memcpy(e + 0x710, e + 0x7E0, 0xD0);  // Shape.Current = Shape.Initial
            memcpy(e + 0x8B8, e + 0x8D0, 24);    // PreferredEulerAngles.Current = Initial
        }
        if (type == 1 || type == 2 || type == 4) memcpy(e + 0xD0, e + 0x1A0, 0xD0);  // Pose.Current = Pose.Initial
    }
}

uint64_t* SimStockImportBones(uint8_t* ctrl, uint64_t* ret, const uint8_t* skelRaw, const uint64_t* ns, int replace, int removeObsolete,
                              int, int)
{
    ++g_simStockCalls;
    SimHier* h = g_ctrlMap[ctrl];
    SimSkel* sk = g_skelMap[skelRaw];
    if (h && sk) {
        SimResetPoseToInitial(h);
        const uint64_t nsVal = ns ? *ns : 0ull;
        std::vector<uint64_t> importedNames;
        std::vector<uint8_t*> bonePtrs(static_cast<size_t>(sk->count), nullptr);
        for (int i = 0; i < sk->count; ++i) {
            uint64_t bName = 0;
            int32_t pIdx = -1;
            memcpy(&bName, sk->info.data() + static_cast<size_t>(i) * 12, 8);
            memcpy(&pIdx, sk->info.data() + static_cast<size_t>(i) * 12 + 8, 4);
            if (nsVal) bName ^= nsVal * 0x9E3779B97F4A7C15ull;
            importedNames.push_back(bName);
            uint8_t* existing = nullptr;
            for (uint8_t* e : h->elems) {
                if (e[0x08] == 1) {
                    uint64_t en = 0;
                    memcpy(&en, e + 0x0C, 8);
                    if (en == bName) {
                        existing = e;
                        break;
                    }
                }
            }
            uint8_t* par = (pIdx >= 0 && pIdx < i) ? bonePtrs[static_cast<size_t>(pIdx)] : nullptr;
            const uint8_t* poseSrc = sk->pose.data() + static_cast<size_t>(i) * 0x60;
            if (existing) {
                bonePtrs[static_cast<size_t>(i)] = existing;
                if (replace & 0xFF) {
                    memcpy(existing + 0x2B0, &par, 8);
                    memcpy(existing + 0x1A0, poseSrc, 0x60);
                    memcpy(existing + 0x1A0 + 0x60, poseSrc, 0x60);
                    existing[0x1A0 + 0xC0] = 0;
                    existing[0x1A0 + 0xC1] = 0;
                    memcpy(existing + 0xD0, existing + 0x1A0, 0xD0);
                    h->SetTopo(static_cast<uint16_t>(h->Topo() + 1));
                }
            } else {
                uint8_t* b = h->AddSingleElement(1, bName);
                bonePtrs[static_cast<size_t>(i)] = b;
                memcpy(b + 0x2B0, &par, 8);
                memcpy(b + 0x1A0, poseSrc, 0x60);
                memcpy(b + 0x1A0 + 0x60, poseSrc, 0x60);
                b[0x1A0 + 0xC0] = 0;
                b[0x1A0 + 0xC1] = 0;
                memcpy(b + 0xD0, b + 0x1A0, 0xD0);
                h->SetTopo(static_cast<uint16_t>(h->Topo() + 1));
            }
        }
        if (removeObsolete & 0xFF) {
            std::vector<uint8_t*> kept;
            std::vector<uint8_t*> removed;
            for (uint8_t* e : h->elems) {
                bool drop = false;
                if (e[0x08] == 1) {
                    uint64_t en = 0;
                    memcpy(&en, e + 0x0C, 8);
                    drop = true;
                    for (uint64_t n : importedNames)
                        if (n == en) {
                            drop = false;
                            break;
                        }
                }
                if (drop)
                    removed.push_back(e);
                else
                    kept.push_back(e);
            }
            if (!removed.empty()) {
                h->elems = std::move(kept);
                for (uint8_t* e : h->elems) {
                    if (e[0x08] == 1) {
                        uint8_t* p = nullptr;
                        memcpy(&p, e + 0x2B0, 8);
                        for (uint8_t* r : removed)
                            if (p == r) {
                                uint8_t* np = nullptr;
                                memcpy(e + 0x2B0, &np, 8);
                            }
                    }
                }
                h->Sync();
                h->SetTopo(static_cast<uint16_t>(h->Topo() + 1));
            }
        }
        if (g_simInjectDiff) h->SetTopo(static_cast<uint16_t>(h->Topo() + 1));
    }
    ret[0] = 0xDEADBEEFull;
    ret[1] = 1;
    return ret;
}

// Populates a rich CDO pre-state with 1 Null + 2 Controls (Settings POD + 6 TArrays, ParentConstraints, ElementsToDirty, CachedName)
void PopulateRichCdoControls(SimHier& h, bool withPreBones)
{
    uint8_t* n0 = h.AddSingleElement(2, 0xA001ull, 3);  // Null
    h.SetCachedName(n0, L"RootNull");
    WriteLocalGlobal(n0 + 0x1A0, 1.5, 2.5, 3.5);
    memcpy(n0 + 0xD0, n0 + 0x1A0, 0xD0);

    uint8_t* c0 = h.AddSingleElement(4, 0xB001ull, 5);  // Control 0
    h.SetCachedName(c0, L"PelvisCtrl");
    WriteLocalGlobal(c0 + 0x1A0, 4.0, 5.0, 6.0);
    memcpy(c0 + 0xD0, c0 + 0x1A0, 0xD0);
    // ParentConstraint on c0 -> n0
    int32_t pcNum = 1;
    memcpy(c0 + 0x350, &pcNum, 4);
    uint8_t* pc0 = c0 + 0x2B0;
    memcpy(pc0 + 0x00, &n0, 8);
    float wInit[3] = {1.0f, 0.75f, 0.5f};
    memcpy(pc0 + 0x08, wInit, 12);
    memcpy(pc0 + 0x14, wInit, 12);
    WriteFTransform(pc0 + 0x20, 7.0, 8.0, 9.0);
    pc0[0x80] = 0;  // Cache valid
    // ElementsToDirty on n0 -> c0
    int32_t dNum = 1;
    memcpy(n0 + 0x2A8, &dNum, 4);
    memcpy(n0 + 0x270, &c0, 8);
    int32_t wIdx = 0;
    memcpy(n0 + 0x270 + 8, &wIdx, 4);
    // ControlSettings on c0
    uint8_t* s = c0 + 0x3B0;
    s[0x00] = 1;
    s[0x01] = 8;  // EulerTransform
    uint64_t dispName = 0x55AA112233445566ull;
    memcpy(s + 0x04, &dispName, 8);
    uint8_t* limBuf = h.AllocAux(4);
    limBuf[0] = 1;
    limBuf[1] = 1;
    limBuf[2] = 0;
    limBuf[3] = 1;
    int32_t limNum = 2;
    memcpy(s + 0x10, &limBuf, 8);
    memcpy(s + 0x18, &limNum, 4);
    float color[4] = {0.2f, 0.4f, 0.6f, 1.0f};
    memcpy(s + 0x138, color, 16);
    uint8_t* keyBuf = h.AllocAux(12);
    SimKey sk{2, {0, 0, 0}, 0xA001u, 0u};
    memcpy(keyBuf, &sk, 12);
    int32_t keyNum = 1;
    memcpy(s + 0x158, &keyBuf, 8);
    memcpy(s + 0x160, &keyNum, 4);
    uint8_t* fcBuf = h.AllocAux(2);
    fcBuf[0] = 3;
    fcBuf[1] = 5;
    int32_t fcNum = 2;
    memcpy(s + 0x1A0, &fcBuf, 8);
    memcpy(s + 0x1A8, &fcNum, 4);
    s[0x1B0] = 2;
    s[0x1B1] = 1;
    // Offset, Shape, PreferredEulerAngles
    WriteLocalGlobal(c0 + 0x640, 11.0, 12.0, 13.0);
    memcpy(c0 + 0x570, c0 + 0x640, 0xD0);
    WriteLocalGlobal(c0 + 0x7E0, 14.0, 15.0, 16.0);
    memcpy(c0 + 0x710, c0 + 0x7E0, 0xD0);
    c0[0x8B0] = 3;
    double eul[3] = {15.0, 30.0, 45.0};
    memcpy(c0 + 0x8D0, eul, 24);
    memcpy(c0 + 0x8B8, eul, 24);

    if (withPreBones) {
        uint8_t* b0 = h.AddSingleElement(1, 0x1001ull);
        WriteLocalGlobal(b0 + 0x1A0, 100.0, 0.0, 0.0);
        memcpy(b0 + 0xD0, b0 + 0x1A0, 0xD0);
        uint8_t* b1 = h.AddSingleElement(1, 0x1002ull);
        memcpy(b1 + 0x2B0, &b0, 8);
        WriteLocalGlobal(b1 + 0x1A0, 200.0, 0.0, 0.0);
        memcpy(b1 + 0xD0, b1 + 0x1A0, 0xD0);
        uint8_t* bObs = h.AddSingleElement(1, 0x9999ull);  // obsolete bone removed by removeObsolete=1
        memcpy(bObs + 0x2B0, &b0, 8);
        WriteLocalGlobal(bObs + 0x1A0, 999.0, 0.0, 0.0);
        memcpy(bObs + 0xD0, bObs + 0x1A0, 0xD0);
    }
    h.SetTopo(7);
    h.SetMeta(2);
    h.Sync();
}

void ResetSim()
{
    g_hierMap.clear();
    g_ctrlMap.clear();
    g_skelMap.clear();
    g_factoryPool.clear();
    g_simCopyResets = 0;
    g_simCopyInPlace = 0;
    g_simStockCalls = 0;
    g_simInjectDiff = false;
}

void RunPreStateTests()
{
    using namespace opf;
    ResetSim();
    RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&SimCopyHierarchy), 65536);
    RigTmplTestSetFactory(&FakeNewHier, 128);

    SimSkel skelA;
    skelA.AddBone(0x1001ull, -1, 1.0, 2.0, 3.0, 0x1111111111111111ull);
    skelA.AddBone(0x1002ull, 0, 4.0, 5.0, 6.0, 0x2222222222222222ull);
    skelA.AddBone(0x1003ull, 1, 7.0, 8.0, 9.0, 0x3333333333333333ull);
    g_skelMap[skelA.raw] = &skelA;
    uint64_t nsZero = 0;
    uint64_t retBuf[2]{};
    long long psc[13]{};

    // T1: Empty-start capture + hit + exact post-state equivalence
    {
        SimHier h1, h2, hStockRef;
        RegisterHier(&h1);
        RegisterHier(&h2);
        RegisterHier(&hStockRef);
        RigTmplTestCallImport(h1.rig, h1.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        retBuf[0] = 0x1234;
        retBuf[1] = 0x5678;
        RigTmplTestCallImport(h2.rig, h2.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hStockRef.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        // Re-check empty hit retBuf cleared: test on h3
        SimHier h3;
        RegisterHier(&h3);
        uint64_t retHit[2] = {0xAA, 0xBB};
        RigTmplTestCallImport(h3.rig, h3.ctrl, retHit, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        std::vector<uint8_t> sRef, sHit;
        const bool serOk = RigTmplTestSerializeFull(hStockRef.raw, &sRef) && RigTmplTestSerializeFull(h3.raw, &sHit);
        RigTmplTestGetPreStateStats(psc);
        Check(serOk && sRef == sHit && retHit[0] == 0 && retHit[1] == 0 && psc[0] == 2 && psc[2] == 1 && psc[4] == 1,
              "rigtmpl T1: empty-start capture & hit produce byte-identical post-import state and empty ret");
    }

    // T2: Non-empty needsInit=1 with CDO controls+nulls (preBone==0 -> old skipNotEmpty case)
    {
        SimHier h1, h2, hStockRef;
        PopulateRichCdoControls(h1, false);
        PopulateRichCdoControls(h2, false);
        PopulateRichCdoControls(hStockRef, false);
        RegisterHier(&h1);
        RegisterHier(&h2);
        RegisterHier(&hStockRef);
        const int resetsBefore = g_simCopyResets;
        RigTmplTestCallImport(h1.rig, h1.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        uint64_t retHit[2] = {0x99, 0x88};
        RigTmplTestCallImport(h2.rig, h2.ctrl, retHit, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hStockRef.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        std::vector<uint8_t> sRef, sHit;
        const bool serOk = RigTmplTestSerializeFull(hStockRef.raw, &sRef) && RigTmplTestSerializeFull(h2.raw, &sHit);
        RigTmplTestGetPreStateStats(psc);
        Check(serOk && sRef == sHit && retHit[0] == 0 && retHit[1] == 0 && psc[1] == 1 && psc[3] == 1 && psc[8] == 0 &&
                  g_simCopyResets == resetsBefore + 2,  // 1 for template capture + 1 for h2 hit
              "rigtmpl T2: needsInit=1 non-empty CDO (controls+nulls, preBone=0) captures & hits byte-identically to stock");
    }

    // T3: Non-empty needsInit=1 with pre-baked CDO bones + controls + obsolete bone removal (preBone > 0)
    {
        SimHier h1, h2, hStockRef;
        PopulateRichCdoControls(h1, true);
        PopulateRichCdoControls(h2, true);
        PopulateRichCdoControls(hStockRef, true);
        RegisterHier(&h1);
        RegisterHier(&h2);
        RegisterHier(&hStockRef);
        RigTmplTestCallImport(h1.rig, h1.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        uint64_t retHit[2] = {0x77, 0x66};
        RigTmplTestCallImport(h2.rig, h2.ctrl, retHit, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hStockRef.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        std::vector<uint8_t> sRef, sHit;
        const bool serOk = RigTmplTestSerializeFull(hStockRef.raw, &sRef) && RigTmplTestSerializeFull(h2.raw, &sHit);
        RigTmplTestGetPreStateStats(psc);
        Check(serOk && sRef == sHit && retHit[0] == 0 && retHit[1] == 0 && psc[1] == 2 && psc[3] == 2,
              "rigtmpl T3: needsInit=1 pre-baked bones+controls+obsolete removal captures & hits byte-identically to stock");
    }

    // T4: needsInit=0 (skipNoInit) with preBone==0 AND preBone>0 + wildly mutated animated Current state + in-place reuse mark safety
    {
        // T4a: needsInit=0, preBone==0 (ConstructionEvent wiped bones back to CDO controls+nulls) -> hits T2's template immediately!
        SimHier hNoInit0, hRef0;
        PopulateRichCdoControls(hNoInit0, false);
        PopulateRichCdoControls(hRef0, false);
        hNoInit0.rig[0x2F8] = 0;  // !bRequiresInitExecution
        // Mutate every Current pose on hNoInit0 (must STILL hit T2's template!)
        WriteLocalGlobal(hNoInit0.elems[0] + 0xD0, -999.0, 888.0, -777.0);
        WriteLocalGlobal(hNoInit0.elems[1] + 0xD0, 123.0, 456.0, 789.0);
        WriteLocalGlobal(hNoInit0.elems[1] + 0x570, 55.0, 66.0, 77.0);
        WriteLocalGlobal(hNoInit0.elems[1] + 0x710, 88.0, 99.0, 111.0);
        double badEul[3] = {-179.0, 91.0, 42.0};
        memcpy(hNoInit0.elems[1] + 0x8B8, badEul, 24);
        float badW[3] = {0.0f, 0.0f, 0.0f};
        memcpy(hNoInit0.elems[1] + 0x2B0 + 0x08, badW, 12);
        RegisterHier(&hNoInit0);
        RegisterHier(&hRef0);
        const int stockBefore = g_simStockCalls;
        RigTmplTestCallImport(hNoInit0.rig, hNoInit0.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hRef0.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        std::vector<uint8_t> sRef0, sHit0;
        const bool ok4a = RigTmplTestSerializeFull(hRef0.raw, &sRef0) && RigTmplTestSerializeFull(hNoInit0.raw, &sHit0) && sRef0 == sHit0 &&
                          g_simStockCalls == stockBefore + 1;  // only hRef0 called stock

        // T4b: needsInit=0, preBone>0 (subsequent LOD re-import on already-imported stock hierarchy -> bReset=false in-place reuse!)
        SimHier hPost1, hPost2, hPostRef;
        PopulateRichCdoControls(hPost1, false);
        PopulateRichCdoControls(hPost2, false);
        PopulateRichCdoControls(hPostRef, false);
        RegisterHier(&hPost1);
        RegisterHier(&hPost2);
        RegisterHier(&hPostRef);
        // Run stock once on all 3 to reach post-first-import state (2 CDO elems + 3 bones)
        SimStockImportBones(hPost1.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        SimStockImportBones(hPost2.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        SimStockImportBones(hPostRef.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        // Simulate a stock batch owner on hPost2's first bone (must NOT be attributed to g_marks on in-place reuse!)
        SetOwned(hPost2.elems[2], 3);
        hPost1.rig[0x2F8] = 0;
        hPost2.rig[0x2F8] = 0;
        // Mutate animated Current poses on hPost2
        WriteLocalGlobal(hPost2.elems[1] + 0xD0, 321.0, 654.0, 987.0);
        WriteLocalGlobal(hPost2.elems[2] + 0xD0, -11.0, -22.0, -33.0);
        const size_t marksBefore = RigTmplTestGet().marks;
        const int inPlaceBefore = g_simCopyInPlace;
        // First call captures the post-import->re-import pre-state template
        RigTmplTestCallImport(hPost1.rig, hPost1.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        // Second call hits in-place (bReset=false) with mutated Current poses!
        RigTmplTestCallImport(hPost2.rig, hPost2.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hPostRef.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0);
        std::vector<uint8_t> sRef2, sHit2;
        const bool ok4b = RigTmplTestSerializeFull(hPostRef.raw, &sRef2) && RigTmplTestSerializeFull(hPost2.raw, &sHit2) && sRef2 == sHit2 &&
                          g_simCopyInPlace == inPlaceBefore + 1 && RigTmplTestGet().marks == marksBefore;
        // Verify hPost2's stock batch owner is still treated as stock by the guard (not kept)
        uint8_t* stockBone = hPost2.elems[2];
        const long long stockBeforeRem = RigTmplTestGet().stockOwnerRemoves;
        const long long keptBeforeRem = RigTmplTestGet().blocksKept;
        RigTmplTestDestroy(hPost2.raw, &stockBone);
        const bool ok4c = RigTmplTestGet().stockOwnerRemoves == stockBeforeRem + 1 && RigTmplTestGet().blocksKept == keptBeforeRem &&
                          Owned(hPost2.elems[2]) == 3;
        RigTmplTestGetPreStateStats(psc);
        Check(ok4a && ok4b && ok4c && psc[12] == 2,
              "rigtmpl T4: needsInit=0 (preBone=0 & preBone>0) with mutated Current poses hits byte-identically, reuses in-place, and "
              "never misattributes stock batch owners");
    }

    // T5: In-place tail-owner safety fallback (marked hierarchy with dn > sn where our recorded owner lies in tail [sn..dn))
    {
        SimHier hSrc, hDst;
        // hSrc: 1 Null (subIdx 0); hDst: 1 Null (subIdx 0) + 2 Bones (batch block owned by elems[1], subIdx 0..1)
        hSrc.AddSingleElement(2, 0xA001ull);
        hDst.AddSingleElement(2, 0xA001ull);
        uint8_t* b0 = hDst.AddSingleElement(1, 0x1001ull);
        uint8_t* b1 = hDst.AddSingleElement(1, 0x1002ull);
        SetOwned(b0, 2);
        SetOwned(b1, 0);
        RegisterHier(&hSrc);
        RegisterHier(&hDst);
        // First mark hDst with b0 recorded as our copied owner (simulate earlier resetting copy into hDst)
        SimHier hInitSrc;
        hInitSrc.AddSingleElement(2, 0xA001ull);
        hInitSrc.AddSingleElement(1, 0x1001ull);
        hInitSrc.AddSingleElement(1, 0x1002ull);
        RegisterHier(&hInitSrc);
        SimHier hMarked;
        RegisterHier(&hMarked);
        const bool initCopied = RigTmplTestCopy(hMarked.raw, hInitSrc.raw);  // resets & batch-allocates -> marks hMarked, owns elems[1]
        // Now copy hSrc (1 Null, sn=1 < dn=3; bReset=false because hMarked.byType >= hSrc.byType and elems[0] matches!)
        // elems[1] is a recorded copied owner in tail [1..3) -> TryCopy MUST fail closed (return false)!
        const int inPlaceBefore = g_simCopyInPlace;
        const bool tailBlocked = !RigTmplTestCopy(hMarked.raw, hSrc.raw);
        Check(initCopied && tailBlocked && g_simCopyInPlace == inPlaceBefore,
              "rigtmpl T5: in-place shrinking copy with a recorded batch owner in truncated tail fails closed");
    }

    // T6: Flag & namespace differentiation (replace=0/1, removeObsolete=0/1, ns!=0) + fail-closed on select!=0 / undo!=0
    {
        SimHier hR0a, hR0b, hR0Ref, hRem0a, hRem0b, hRem0Ref, hNsa, hNsb, hNsRef, hSel, hUndo;
        for (SimHier* h : {&hR0a, &hR0b, &hR0Ref, &hRem0a, &hRem0b, &hRem0Ref, &hNsa, &hNsb, &hNsRef, &hSel, &hUndo}) {
            PopulateRichCdoControls(*h, true);
            RegisterHier(h);
        }
        uint64_t nsCustom = 0x77778888ull;
        // replace=0, removeObsolete=1
        RigTmplTestCallImport(hR0a.rig, hR0a.ctrl, retBuf, skelA.raw, &nsZero, 0, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestCallImport(hR0b.rig, hR0b.ctrl, retBuf, skelA.raw, &nsZero, 0, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hR0Ref.ctrl, retBuf, skelA.raw, &nsZero, 0, 1, 0, 0);
        // replace=1, removeObsolete=0
        RigTmplTestCallImport(hRem0a.rig, hRem0a.ctrl, retBuf, skelA.raw, &nsZero, 1, 0, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestCallImport(hRem0b.rig, hRem0b.ctrl, retBuf, skelA.raw, &nsZero, 1, 0, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hRem0Ref.ctrl, retBuf, skelA.raw, &nsZero, 1, 0, 0, 0);
        // custom namespace
        RigTmplTestCallImport(hNsa.rig, hNsa.ctrl, retBuf, skelA.raw, &nsCustom, 1, 1, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestCallImport(hNsb.rig, hNsb.ctrl, retBuf, skelA.raw, &nsCustom, 1, 1, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        SimStockImportBones(hNsRef.ctrl, retBuf, skelA.raw, &nsCustom, 1, 1, 0, 0);
        // select=1 and undo=1 MUST pass directly to stock (zero copy, zero template capture)
        const long long copiesBeforeSU = (RigTmplTestGetPreStateStats(psc), psc[1]);
        const int stockBeforeSU = g_simStockCalls;
        RigTmplTestCallImport(hSel.rig, hSel.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 1, 0, reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestCallImport(hUndo.rig, hUndo.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 1,
                              reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestGetPreStateStats(psc);
        std::vector<uint8_t> a1, a2, b1, b2, c1, c2;
        const bool eq = RigTmplTestSerializeFull(hR0b.raw, &a1) && RigTmplTestSerializeFull(hR0Ref.raw, &a2) && a1 == a2 &&
                        RigTmplTestSerializeFull(hRem0b.raw, &b1) && RigTmplTestSerializeFull(hRem0Ref.raw, &b2) && b1 == b2 &&
                        RigTmplTestSerializeFull(hNsb.raw, &c1) && RigTmplTestSerializeFull(hNsRef.raw, &c2) && c1 == c2 &&
                        a1 != b1 && a1 != c1;
        Check(eq && psc[1] == copiesBeforeSU && g_simStockCalls == stockBeforeSU + 2,
              "rigtmpl T6: replace/removeObsolete/namespace create distinct exact templates; select!=0 and undo!=0 fail closed");
    }

    // T7: Exact pre-state mismatch rejection across all 11 mutable pre-state fields (zero false hits!)
    {
        ResetSim();
        RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&SimCopyHierarchy), 65536);
        RigTmplTestSetFactory(&FakeNewHier, 1);  // cap at 1 template so mutations CANNOT capture; every mismatch must run stock!
        g_skelMap[skelA.raw] = &skelA;
        SimHier hBase;
        PopulateRichCdoControls(hBase, true);
        RegisterHier(&hBase);
        RigTmplTestCallImport(hBase.rig, hBase.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0,
                              reinterpret_cast<void*>(&SimStockImportBones));
        int falseHits = 0;
        for (int mut = 0; mut < 11; ++mut) {
            SimHier hm;
            PopulateRichCdoControls(hm, true);
            RegisterHier(&hm);
            switch (mut) {
                case 0: WriteLocalGlobal(hm.elems[0] + 0x1A0, 1.5001, 2.5, 3.5); break;  // Pose.Initial
                case 1: WriteLocalGlobal(hm.elems[1] + 0x640, 11.1, 12.0, 13.0); break;  // Offset.Initial
                case 2: WriteLocalGlobal(hm.elems[1] + 0x7E0, 14.0, 15.1, 16.0); break;  // Shape.Initial
                case 3: {
                    double eul[3] = {15.0, 30.0, 45.5};
                    memcpy(hm.elems[1] + 0x8D0, eul, 24);  // PreferredEulerAngles.Initial
                    break;
                }
                case 4: {
                    float w[3] = {1.0f, 0.75f, 0.49f};
                    memcpy(hm.elems[1] + 0x2B0 + 0x14, w, 12);  // ParentConstraint.InitialWeight
                    break;
                }
                case 5: {
                    uint8_t* lim = nullptr;
                    memcpy(&lim, hm.elems[1] + 0x3B0 + 0x10, 8);
                    lim[2] = 1;  // Settings.LimitEnabled
                    break;
                }
                case 6: {
                    uint8_t* keys = nullptr;
                    memcpy(&keys, hm.elems[1] + 0x3B0 + 0x158, 8);
                    keys[4] ^= 1;  // Settings.AvailableSpaces FRigElementKey
                    break;
                }
                case 7: hm.SetTopo(8); break;                 // TopologyVersion
                case 8: hm.elems[2][0x2B8] = 1; break;        // BoneType
                case 9: hm.SetCachedName(hm.elems[0], L"OtherNull"); break;  // CachedNameString
                case 10: {
                    uint8_t* p = hm.elems[3];  // change bObs parent from b0 to b1
                    memcpy(hm.elems[4] + 0x2B0, &p, 8);
                    break;
                }
            }
            const int scBefore = g_simStockCalls;
            RigTmplTestCallImport(hm.rig, hm.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
            if (g_simStockCalls != scBefore + 1) ++falseHits;
        }
        RigTmplTestGetPreStateStats(psc);
        Check(falseHits == 0 && psc[1] == 0 && psc[6] == 11,
              "rigtmpl T7: all 11 pre-state field mutations reject cached template (0 false hits, skipPreMismatch=11)");
    }

    // T8: Unsupported pre-state gates (11 conditions -> all reject with skipUnsupportedPre and run stock)
    {
        ResetSim();
        RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&SimCopyHierarchy), 65536);
        RigTmplTestSetFactory(&FakeNewHier, 128);
        g_skelMap[skelA.raw] = &skelA;
        int unsupportedPassed = 0;
        for (int u = 0; u < 11; ++u) {
            SimHier hu;
            PopulateRichCdoControls(hu, false);
            RegisterHier(&hu);
            void* fakeSelHier = reinterpret_cast<void*>(0xBEEF);
            int32_t one = 1;
            uint64_t one64 = 1;
            switch (u) {
                case 0: memcpy(hu.elems[0] + 0x38, &one, 4); break;                 // element MetadataStorage num != 0
                case 1: hu.AddSingleElement(8, 0xC001ull); break;                   // Curve (Type=8)
                case 2: hu.AddSingleElement(16, 0xC002ull); break;                  // RigidBody (Type=16)
                case 3: hu.elems[0][0xC4] = 1; break;                               // bSelected != 0
                case 4:
                    for (int k = 0; k < 511; ++k) hu.AddSingleElement(1, 0x50000ull + static_cast<uint64_t>(k));  // 513 > 512
                    break;
                case 5: memcpy(hu.raw + 0x178, &one, 4); break;                     // OrderedSelection != 0
                case 6: memcpy(hu.raw + 0x1E8, &one, 4); break;                     // PreviousNameMap != 0
                case 7: memcpy(hu.raw + 0x2B0, &fakeSelHier, 8); break;             // HierarchyForSelection != nullptr
                case 8: memcpy(hu.raw + 0x2C0, &one, 4); break;                     // MetadataMap non-empty
                case 9: memcpy(hu.raw + 0x338, &one64, 8); break;                   // NotificationBracketCount != 0
                case 10: hu.notifyTailNode = reinterpret_cast<void*>(0x1234); break; // NotificationQueue non-empty
            }
            const int scBefore = g_simStockCalls;
            RigTmplTestCallImport(hu.rig, hu.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
            if (g_simStockCalls == scBefore + 1) ++unsupportedPassed;
        }
        // Also test invalid double-dirty (bLocalDirty=1 && bGlobalDirty=1)
        {
            SimHier hd;
            PopulateRichCdoControls(hd, false);
            RegisterHier(&hd);
            hd.elems[0][0x1A0 + 0xC0] = 1;
            hd.elems[0][0x1A0 + 0xC1] = 1;
            const int scBefore = g_simStockCalls;
            RigTmplTestCallImport(hd.rig, hd.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
            if (g_simStockCalls == scBefore + 1) ++unsupportedPassed;
        }
        RigTmplTestGetPreStateStats(psc);
        Check(unsupportedPassed == 12 && psc[3] == 0 && psc[7] == 12,
              "rigtmpl T8: all 12 unsupported pre-state conditions fail closed (skipUnsupportedPre=12, 0 templates captured)");
    }

    // T9: Bound listeners (native, dynamic, controller) reject non-empty pre-state copy/capture
    {
        ResetSim();
        RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&SimCopyHierarchy), 65536);
        RigTmplTestSetFactory(&FakeNewHier, 128);
        g_skelMap[skelA.raw] = &skelA;
        int32_t one = 1;
        SimHier hNat, hDyn, hCtl;
        PopulateRichCdoControls(hNat, false);
        PopulateRichCdoControls(hDyn, false);
        PopulateRichCdoControls(hCtl, false);
        memcpy(hNat.raw + 0x30, &one, 4);   // ModifiedEvent num = 1
        memcpy(hDyn.raw + 0x48, &one, 4);   // ModifiedEventDynamic num = 1
        memcpy(hCtl.ctrl + 0x40, &one, 4);  // Controller ModifiedEvent num = 1
        RegisterHier(&hNat);
        RegisterHier(&hDyn);
        RegisterHier(&hCtl);
        RigTmplTestCallImport(hNat.rig, hNat.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestCallImport(hDyn.rig, hDyn.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestCallImport(hCtl.rig, hCtl.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        RigTmplTestGetPreStateStats(psc);
        Check(psc[9] == 3 && psc[3] == 0 && g_simStockCalls == 3,
              "rigtmpl T9: bound native/dynamic/controller listeners reject pre-state path (listenerMismatch=3)");
    }

    // T10: Mark-table-full fail-closed on resetting pre-state hit + Verify mode (mode=2) ok & diff detection
    {
        ResetSim();
        RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&SimCopyHierarchy), 0);  // maxMarks = 0!
        RigTmplTestSetFactory(&FakeNewHier, 128);
        g_skelMap[skelA.raw] = &skelA;
        SimHier h1, h2, h3, h4;
        for (SimHier* h : {&h1, &h2, &h3, &h4}) {
            PopulateRichCdoControls(*h, false);
            RegisterHier(h);
        }
        // Capture template on h1
        RigTmplTestCallImport(h1.rig, h1.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        // Hit attempt on h2 with maxMarks=0 -> resetting copy cannot mark -> fails closed to stock!
        const int scBefore = g_simStockCalls;
        RigTmplTestCallImport(h2.rig, h2.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        const bool markFullOk = (RigTmplTestGet().marksFull == 1 && g_simStockCalls == scBefore + 1);
        // Switch to verify mode (mode=2): h3 matches (verifyOk=1), h4 with injected diff triggers verifyDiff=1!
        SetRigImportTemplate(2);
        RigTmplTestCallImport(h3.rig, h3.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        g_simInjectDiff = true;
        RigTmplTestCallImport(h4.rig, h4.ctrl, retBuf, skelA.raw, &nsZero, 1, 1, 0, 0, reinterpret_cast<void*>(&SimStockImportBones));
        g_simInjectDiff = false;
        RigTmplTestGetPreStateStats(psc);
        Check(markFullOk && psc[10] == 1 && psc[11] == 1,
              "rigtmpl T10: mark-table-full fails closed on resetting pre-state hit, and verify mode detects both exact match and 1-bit "
              "divergence");
    }

    RigTmplTestEnd();
    ResetSim();
}

}  // namespace prestate

inline void RigTmplSelfTest(const opf::GameModule& game)
{
    using namespace opf;
    const char* missing = nullptr;
    const char* detail = nullptr;
    Check(RigImportTemplateDiscover(game, &missing, &detail),
          "rigtmpl: 35 patterns found once (Altar's CacheBones, ImportBones, CopyHierarchy, Reset_Impl, ResetPoseToInitial, NewObject, "
          "RemoveElement, FRig*Element::CopyFrom, ...), 11 call-graph cross-checks pass, 55 member offsets verified");
    if (missing) Log("[selftest] rigtmpl: %s %s", missing, detail ? detail : "");

    alignas(16) static uint8_t block[4][0x2C0];   // a copied bone block: owner + 3 members
    alignas(16) static uint8_t single[0x2C0];     // an element allocated alone
    alignas(16) static uint8_t extra[10][0x2C0];  // more block owners (the cap)
    alignas(16) static uint8_t hierA[0x380], hierB[0x380], tmpl[0x380];
    memset(block, 0, sizeof block);
    memset(single, 0, sizeof single);
    memset(extra, 0, sizeof extra);
    memset(hierA, 0, sizeof hierA);
    memset(hierB, 0, sizeof hierB);
    memset(tmpl, 0, sizeof tmpl);
    SetOwned(block[0], 4);
    SetOwned(single, 1);
    for (auto& x : extra) SetOwned(x, 2);
    g_nCalls = 0;
    g_copies = 0;
    g_copyElemNum = 0;  // the fake copy's Elements: the block (owner + members), the single element, the extra owners
    for (auto& b : block) g_copyElems[g_copyElemNum++] = b;
    g_copyElems[g_copyElemNum++] = single;
    for (int i = 0; i < 10; ++i) g_copyElems[g_copyElemNum++] = extra[i];

    RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&FakeCopy), 65536);
    Check(RigTmplTestCopy(hierA, tmpl) && g_copies == 1 && RigTmplTestGet().marks == 1 && RigTmplTestGet().copies == 1,
          "rigtmpl: a template copy stores its mark first, then copies");
    // the guard on the marked hierarchy
    uint8_t* e = block[1];
    RigTmplTestDestroy(hierA, &e);
    RigTmplTestCounts c = RigTmplTestGet();
    Check(g_nCalls == 1 && g_calls[0].hier == hierA && g_calls[0].elem == block[1] && g_calls[0].owned == 0 && c.removesOnCopied == 1 &&
              c.blocksKept == 0,
          "rigtmpl: a member of a copied block is removed as stock (counted as a remove on a copied hierarchy, nothing kept)");
    e = single;
    RigTmplTestDestroy(hierA, &e);
    c = RigTmplTestGet();
    Check(g_nCalls == 2 && g_calls[1].owned == 1 && Owned(single) == 1 && c.removesOnCopied == 2 && c.blocksKept == 0,
          "rigtmpl: a single element (OwnedInstances 1) is destroyed as stock");
    e = block[0];
    RigTmplTestDestroy(hierA, &e);
    c = RigTmplTestGet();
    Check(g_nCalls == 3 && g_calls[2].elem == block[0] && g_calls[2].owned == 0 && c.removesOnCopied == 3 && c.blocksKept == 1 &&
              c.elemsKept == 4 && c.mode == 1,
          "rigtmpl: the block owner on a copied hierarchy gives up its block before DestroyElement (OwnedInstances 0 at the call, 1 block "
          "of 4 kept)");
    // an unmarked hierarchy: stock, counted only
    SetOwned(block[0], 4);
    e = block[0];
    RigTmplTestDestroy(hierB, &e);
    c = RigTmplTestGet();
    Check(g_nCalls == 4 && g_calls[3].hier == hierB && g_calls[3].owned == 4 && Owned(block[0]) == 4 && c.stockOwnerRemoves == 1 &&
              c.blocksKept == 1 && c.removesOnCopied == 3,
          "rigtmpl: a block owner on a hierarchy the game copied itself is left alone (counted as a stock batch-owner remove)");
    e = nullptr;
    RigTmplTestDestroy(hierA, &e);
    c = RigTmplTestGet();
    Check(g_nCalls == 5 && g_calls[4].elem == nullptr && c.removesOnCopied == 3 && c.stockOwnerRemoves == 1,
          "rigtmpl: a null element passes through untouched");
    // the cap: the 8th kept block switches template copies off; the guard keeps acting; a live 1 stays off
    for (int i = 0; i < 7; ++i) {
        e = extra[i];
        RigTmplTestDestroy(hierA, &e);
    }
    c = RigTmplTestGet();
    Check(c.blocksKept == 8 && c.mode == 0, "rigtmpl: 8 kept blocks switch template copies off for the session");
    e = extra[7];
    RigTmplTestDestroy(hierA, &e);
    SetRigImportTemplate(1);
    c = RigTmplTestGet();
    Check(c.blocksKept == 9 && Owned(extra[7]) == 0 && g_calls[(g_nCalls - 1) & 63].owned == 0 && c.mode == 0,
          "rigtmpl: after the cap the guard still keeps blocks, and RigImportTemplate=1 stays off");
    // Altar's first import on an empty hierarchy at a marked address: the mark goes
    RigTmplTestNewImport(hierA);
    e = extra[8];
    RigTmplTestDestroy(hierA, &e);
    c = RigTmplTestGet();
    Check(c.marks == 0 && Owned(extra[8]) == 2 && c.blocksKept == 9 && c.stockOwnerRemoves == 2,
          "rigtmpl: a new hierarchy at a marked address loses the mark (its owners are stock again)");
    RigTmplTestEnd();
    // RT-N1: a marked hierarchy keeps only the blocks its copy made
    alignas(16) static uint8_t foreign[0x2C0];  // a block owner the copy did not make
    memset(foreign, 0, sizeof foreign);
    SetOwned(foreign, 3);
    SetOwned(block[0], 4);
    RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&FakeCopy), 65536);
    g_nCalls = 0;
    RigTmplTestCopy(hierA, tmpl);
    e = foreign;
    RigTmplTestDestroy(hierA, &e);
    c = RigTmplTestGet();
    Check(g_nCalls == 1 && g_calls[0].owned == 3 && Owned(foreign) == 3 && c.blocksKept == 0 && c.stockOwnerRemoves == 1 &&
              c.removesOnCopied == 1,
          "rigtmpl: a block owner the copy did not make (a stale mark at a reused address) is left alone and not counted toward "
          "the cap (RT-N1)");
    e = block[0];
    RigTmplTestDestroy(hierA, &e);
    c = RigTmplTestGet();
    Check(g_nCalls == 2 && g_calls[1].owned == 0 && c.blocksKept == 1 && c.elemsKept == 4,
          "rigtmpl: the copy's own block owner on the same hierarchy is still kept");
    RigTmplTestEnd();
    // a full table: no copy without a mark
    RigTmplTestBegin(reinterpret_cast<void*>(&FakeDestroy), reinterpret_cast<void*>(&FakeCopy), 1);
    g_copies = 0;
    const bool first = RigTmplTestCopy(hierA, tmpl);
    const bool second = RigTmplTestCopy(hierB, tmpl);
    c = RigTmplTestGet();
    Check(first && !second && g_copies == 1 && c.copies == 1 && c.marksFull == 1 && c.marks == 1,
          "rigtmpl: with the copied-hierarchy table full no copy is made (the game's import runs)");
    RigTmplTestEnd();
    Check(!InstallRigImportTemplate(false), "rigtmpl: refuses to install after the game's code started");

    // differential non-empty pre-state & equivalence test suite
    prestate::RunPreStateTests();
}

}  // namespace rtm
