#define OPF_VT_VALIDATION 0
// Virtual texture page bookkeeping. Steam 19115871 only. The game still generates, requests,
// allocates and evicts the same pages in the same order. No change to upload limits or textures.
//
// At a reproducible bridge hitch we sampled up to 1,606 different 64-bit tile keys in one set
// bucket (all had the same low word), and over 7,000 pages in one producer list. Inserting N
// new tiles for one producer or invalidating N of its pages can take quadratic work.
//
// Keep the game's real containers, full-key equality, slot allocations, hash links, free list and
// iteration order. Use a short-lived second index for negative membership queries and a checked
// predecessor hint for unlink. No object addresses survive a batch in either index.
#include "common.h"
#include "../core/rollback_safe.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>

#ifndef OPF_VT_VALIDATION
#define OPF_VT_VALIDATION 0
#endif

namespace opf {
namespace vtlookup {
using U = uint32_t;
using Key = uint64_t;
constexpr U End = ~U(0);
constexpr U MaxBatch = 16384, Capacity = 32768, MinBatch = 64;
constexpr U AddEntry = 0x2458980, Lookup = 0x2458aa9, Miss = 0x2458ae6;
constexpr U BatchA = 0x24a06e0, BatchB = 0x24af770, Unmap = 0x2486c70, Chain = 0x2486d85;
using AddFn = U* (*)(void*, U*, const Key*, bool*);
static AddFn nativeAdd = nullptr;
static bool installed = false;
static std::atomic<int> selected{0};
static std::atomic_flag scratchBusy = ATOMIC_FLAG_INIT;
static bool noDuplicate = false;  // Private address used ONLY by Batch, not a stored flag.

template<typename T> static T Load(const void* p, size_t offset)
{
    T v;
    memcpy(&v, static_cast<const uint8_t*>(p) + offset, sizeof(v));
    return v;
}

#if OPF_VT_VALIDATION
struct Counts {
    std::atomic<Key> batches{}, indexed{}, additions{}, hits{}, normal{}, wouldMiss{}, probes{}, lookupSteps{},
                     chains{}, reused{}, ownerWalks{}, linearSteps{}, bad{}, setTime{}, chainTime{};
};
static Counts stats;
static std::atomic<bool> failed{false};
static Key Now()
{
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return static_cast<Key>(t.QuadPart);
}
struct Timer {
    std::atomic<Key>& total;
    Key start = Now();
    ~Timer() { total.fetch_add(Now()-start, std::memory_order_relaxed); }
};
static void Mismatch()
{
    stats.bad.fetch_add(1, std::memory_order_relaxed);
    failed.store(true, std::memory_order_release);
}
static bool Compare(int mode) { return mode == 2 || mode == 5; }
static void Report(int mode)
{
    LARGE_INTEGER hz;
    QueryPerformanceFrequency(&hz);
    const double ms = 1000.0 / hz.QuadPart;
    Log("[tiles] mode=%d batches=%llu indexed=%llu ops=%llu dup=%llu native=%llu absent=%llu checks=%llu comparisons=%llu "
        "links=%llu hints=%llu walked=%llu scans=%llu errors=%llu ms=%.3f/%.3f",
        mode, stats.batches.load(), stats.indexed.load(), stats.additions.load(), stats.hits.load(), stats.normal.load(),
        stats.wouldMiss.load(), stats.probes.load(), stats.lookupSteps.load(), stats.chains.load(), stats.reused.load(),
        stats.ownerWalks.load(), stats.linearSteps.load(), stats.bad.load(), ms * stats.setTime.load(), ms * stats.chainTime.load());
}
#define VT_COUNT(x,n) stats.x.fetch_add((n),std::memory_order_relaxed)
#define VT_TIME(x) Timer vtClock{stats.x}
#else
#define VT_COUNT(x,n) ((void)0)
#define VT_TIME(x) ((void)0)
#endif
static int Mode()
{
#if OPF_VT_VALIDATION
    if (failed.load(std::memory_order_acquire)) return 0;
#endif
    return selected.load(std::memory_order_relaxed);
}

// TSet element layout at AddEntry: key, next, hash bucket. Invalid sparse-array slots are never read.
struct Entry { Key key; U next, bucket; };
static_assert(sizeof(Entry)==16 && offsetof(Entry, next)==8 && offsetof(Entry, bucket)==12);
struct Index {
    // Stamp-based clearing only invalidates a batch. All 64-bit keys including 0 are valid.
    std::array<Key, Capacity> keys{};
    std::array<U, Capacity> epochs{};
    U epoch = 0;
    void Clear()
    {
        if (++epoch == 0) { epochs.fill(0); epoch = 1; }
    }
    bool Insert(Key x)
    {
        Key z=x;
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
        z=(z^(z>>27))*0x94d049bb133111ebull;
        U i=static_cast<U>(z^(z>>31))&(Capacity-1);
        // Current live count plus all inputs is <= Capacity/2.
        while (epochs[i] == epoch) {
            if (keys[i]==x) return false;
            i=(i+1)&(Capacity-1);
        }
        epochs[i]=epoch;
        keys[i]=x;
        return true;
    }
    bool Seed(const void* set, size_t count)
    {
        const U slots=Load<U>(set,8);
        const U free=Load<U>(set,0x34);
        const U buckets=Load<U>(set,0x48);
        if (free>slots || slots>65536 || buckets>65536 || (buckets&(buckets-1))!=0 ||
            count>MaxBatch || slots-free>MaxBatch-count) return false;
        Clear();
        if (slots==free) return true;
        const Entry* storage=Load<const Entry*>(set,0);
        const U* heads=Load<const U*>(set,0x40);
        if (!storage || !buckets || (!heads && buckets>1)) return false;
        if (!heads) heads=reinterpret_cast<const U*>(static_cast<const uint8_t*>(set)+0x38);
        U found=0;
        for (U i=0;i<buckets;++i) {
            for (U j=heads[i];j!=End;j=storage[j].next) {
                if (j>=slots || ++found>slots-free || storage[j].bucket!=i ||
                    (static_cast<U>(storage[j].key)&(buckets-1))!=i || !Insert(storage[j].key)) return false;
            }
        }
        return found==slots-free;
    }
};
static Index scratch;
static_assert(Capacity>=2*MaxBatch && (Capacity&(Capacity-1))==0);
#if OPF_VT_VALIDATION
static U SlowFind(const void* set,Key x)
{
    const U n=Load<U>(set,8);
    if (n==Load<U>(set,0x34)) return End;
    const auto* entries=Load<const Entry*>(set,0);
    const U* heads=Load<const U*>(set,0x40);
    if (!heads) heads=reinterpret_cast<const U*>(static_cast<const uint8_t*>(set)+0x38);
    const U bucket=static_cast<U>(x)&(Load<U>(set,0x48)-1);
    U steps=0;
    for (U j=heads[bucket];j!=End;j=entries[j].next) {
        if (j>=n || ++steps>n) { Mismatch(); return End; }
        if (entries[j].key==x) { VT_COUNT(lookupSteps,steps); return j; }
    }
    VT_COUNT(lookupSteps,steps);
    return End;
}
#endif

// The two loops append contiguous arrays. The native operation copies each key into a new
// sparse-array slot, then checks for duplicates, rehashes as necessary and returns a slot ID.
// Restore its original null fourth argument and jump to its own miss path only for a proven
// new key. Every duplicate still uses the entire normal function.
static U* Batch(void* set, U* out, const Key* first, const Key* end)
{
    const int mode=Mode();
    const auto n=static_cast<size_t>(end-first);
    VT_TIME(setTime);
    VT_COUNT(batches,1);
    VT_COUNT(additions,n);
    const bool own=mode!=0 && mode!=4 && n>=MinBatch && n<=MaxBatch &&
                   !scratchBusy.test_and_set(std::memory_order_acquire);
    bool active=own && scratch.Seed(set,n);
    if (active) VT_COUNT(indexed,1);
    for (const Key* p=first;p!=end;++p) {
        bool fresh=active && scratch.Insert(*p);
#if OPF_VT_VALIDATION
        U match=End;
        const bool compare=active && Compare(mode);
        if (compare) {
            match=SlowFind(set,*p);
            VT_COUNT(probes,1);
            if ((match==End)!=fresh) { Mismatch(); active=false; fresh=false; }
        }
        if (!active) VT_COUNT(normal,1);
        else if (fresh) VT_COUNT(wouldMiss,1);
        else VT_COUNT(hits,1);
        bool originalHit=false;
        const bool skip=fresh && mode!=2;
        nativeAdd(set,out,p,skip?&noDuplicate:(compare?&originalHit:nullptr));
        if (compare) {
            const U id=*out;
            if ((!skip && originalHit!=!fresh) || id>=Load<U>(set,8) ||
                Load<const Entry*>(set,0)[id].key!=*p || (match!=End && match!=id)) {
                Mismatch();
                active=false;
            }
        }
#else
        nativeAdd(set,out,p,fresh?&noDuplicate:nullptr);
#endif
    }
    if (own) scratchBusy.clear(std::memory_order_release);
    return out;
}

// Producer hash unlink. head is nonempty and not the target. An occupied slot belongs to
// exactly one bucket in this list. After unmapping, the game clears its key at +0x2486da8.
// A hint cannot be used unless the candidate is in bounds, is live under the SAME producer
// and currently points straight to this slot. A stale numeric hint from another pool then
// either points to the exact required predecessor, or costs one miss. No stored pointers.
static std::atomic<uint16_t> previous[65536]{};
static_assert(std::atomic<uint16_t>::is_always_lock_free);
static const Key* Unlink(void* pool, U id, U head)
{
    VT_TIME(chainTime);
    VT_COUNT(chains,1);
    const int mode=Mode();
    U* next=Load<U*>(pool,0x88);
    const Key* slots=Load<const Key*>(pool,0x90);
    const U n=Load<U>(pool,0x98);
    const U owner=static_cast<U>(slots[id]);
    const bool active=mode!=0 && mode!=3 && n<=65536 && id<n && n<=Load<U>(pool,0x78) && owner;
    U pred=End;
    if (active) {
        const U p=previous[id].load(std::memory_order_relaxed);
        if (p<n && p!=id && static_cast<U>(slots[p])==owner && next[p]==id) pred=p;
    }
    if (pred!=End) VT_COUNT(reused,1);
    bool search=pred==End;
#if OPF_VT_VALIDATION
    if (Compare(mode)) search=true;
#endif
    if (search) {
        U found=End,steps=0;
        VT_COUNT(ownerWalks,1);
        for (U j=head;j!=End;) {
            U k=next[j];
            ++steps;
            if (active && k<n) previous[k].store(static_cast<uint16_t>(j),std::memory_order_relaxed);
            if (k==id) { found=j; break; }
            j=k;
        }
        VT_COUNT(linearSteps,steps);
#if OPF_VT_VALIDATION
        if (pred!=End && pred!=found) Mismatch();
#endif
        pred=found;
    }
    if (pred!=End) {
        const U successor=next[id];
        next[pred]=successor;
        if (active && successor<n && pred<n)
            previous[successor].store(static_cast<uint16_t>(pred), std::memory_order_relaxed);
    }
    return slots+id;
}
#undef VT_COUNT
#undef VT_TIME



// Targeted to the audited Steam build. Verify both whole functions and the two surrounding
// loops, not just the opcodes we change. No game code has started while installing.
static bool Layout(const GameModule& game)
{
    if (!game.base || game.timeDateStamp!=0xf19077a4u || game.sizeOfImage!=0x09e1e000u) return false;
    auto match=[&](size_t at, size_t n, Key expected) {
        const auto* p=game.base+at;
        if (!game.text.Contains(p) || !game.text.Contains(p+n-1)) return false;
        Key hash=14695981039346656037ull;
        for (size_t j=0;j<n;++j) hash=(hash^p[j])*1099511628211ull;
        return hash==expected;
    };
    return match(AddEntry,0x28e,0xd35ab1057770e04bull) && match(BatchA-0x10,0x40,0xe27edfdf22d6f556ull) &&
           match(BatchB-0x20,0x4c,0xdbba22220bf87e8bull) && match(Unmap,0x1a9,0xf341e93d285138feull);
}
static bool Rel(uint8_t* out,const uint8_t* pc,const uint8_t* target)
{
    const intptr_t d=reinterpret_cast<intptr_t>(target)-reinterpret_cast<intptr_t>(pc)-5;
    if (d<INT32_MIN || d>INT32_MAX) return false;
    const int32_t n=static_cast<int32_t>(d);
    memcpy(out+1,&n,4);
    return true;
}
struct Site {
    uint8_t* at{};
    size_t size{};
    std::array<uint8_t,40> old{}, code{};
    void Read(uint8_t* p, size_t n)
    {
        at=p;size=n;
        memcpy(old.data(),p,n);
        code=old;
    }
};
static std::array<Site,4> sites;
static bool Prepare(uint8_t* base,uint8_t* relay)
{
    const auto jump=[](uint8_t* p,const void* target) {
        memcpy(p,"\xff\x25\0\0\0\0",6);
        memcpy(p+6,&target,8);
    };
    jump(relay,reinterpret_cast<const void*>(&Batch));
    jump(relay+16,reinterpret_cast<const void*>(&Unlink));
    // The marker is the optional 'already present' out parameter in R13. The private
    // path clears R13, then takes the normal miss. No marker is stored in the container.
    // 32 cmp r13,[rip+25] (address at 64)
    // 39 jne 49
    // 41 xor r13d,r13d
    // 44 jmp miss
    // 49 original 7 bytes
    // 56 jmp resume
    const auto* token=&noDuplicate;
    memcpy(relay+64,&token,8);
    memcpy(relay+32,"\x4c\x3b\x2d\x19\0\0\0\x75\x08\x45\x33\xed\xe9",13);
    memcpy(relay+49,base+Lookup,7);
    relay[56]=0xe9;
    if (!Rel(relay+44,relay+44,base+Miss) || !Rel(relay+56,relay+56,base+Lookup+7)) return false;
    auto& test=sites[0];
    test.Read(base+Lookup,7);
    test.code[0]=0xe9;
    test.code[5]=test.code[6]=0x90;
    if (!Rel(test.code.data(),test.at,relay+32)) return false;

    // Pass the actual end iterator as argument four instead of null. The batch consumes
    // the whole span, so set RBX to end at the original call's return address. The
    // native caller's stack alignment, result slot, compare and exit remain intact.
    auto loop=[&](Site& patch,U pos,size_t call,uint8_t endReg) {
        patch.Read(base+pos,call+9);
        auto* p=patch.code.data();
        p[0]=0x4c; p[1]=0x8b; p[2]=static_cast<uint8_t>(0xc8+endReg); // mov r9,end
        p[call+5]=0x48; p[call+6]=0x8b; p[call+7]=static_cast<uint8_t>(0xd8+endReg); // mov rbx,end
        p[call+8]=0x90;
        return Rel(p+call,patch.at+call,relay);
    };
    if (!loop(sites[1],BatchA,21,7) || !loop(sites[2],BatchB,14,5)) return false;

    // The original non-head walk lives in a function with 32 bytes of outgoing shadow
    // space. Keep the empty check and use that same frame. RCX=pool, EDX=slot, R8D=head.
    // Restore both live volatile registers R10 (key slot address) and R11 (slot index).
    auto& chain=sites[3];
    // The head case jumps to the final store at Chain+33. Leave that instruction intact.
    chain.Read(base+Chain,33);
    auto* p=chain.code.data();
    memcpy(p+5,"\x41\x89\xc0\x89\xfa\x48\x89\xf1\xe8",9);
    memcpy(p+18,"\x49\x89\xc2\x49\x89\xfb\xeb\x09",8);  // R10=returned key slot, R11=id, skip head store
    memset(p+26,0x90,7);
    return Rel(p+13,chain.at+13,relay+16);
}
static bool Install(uint8_t* base)
{
    uint8_t* relay=AllocNearGame(96);
    if (!relay) return false;
    if (!Prepare(base,relay)) {
        FreeOwnCode(relay);
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(relay,96,"tiles")) return false;
    const AddFn prevAdd=nativeAdd;
    nativeAdd=reinterpret_cast<AddFn>(base+AddEntry);
    rollback::PatchSite txSites[4]{};
    for (size_t i=0;i<sites.size();++i) {
        if (!rollback::SafeBytesEqual(sites[i].at,sites[i].old.data(),sites[i].size)) break;
        txSites[i]=rollback::PatchSite::MakeCodeWithOrig(sites[i].at,sites[i].old.data(),sites[i].code.data(),sites[i].size);
    }
    const rollback::RollbackOutcome ro=rollback::ApplyPatchTransaction(
        txSites,relay,{},/*liveExposed=*/false,"tiles");
    if (!ro.applied) {
        if (ro.canClearOriginals) nativeAdd=prevAdd;
        if (!ro.allRestored) Log("[tiles] could not restore site %zu, fast paths remain disabled",ro.failedSite);
        return false;
    }
    return true;
}
}  // namespace vtlookup

void SetVtPageLookup(int mode)
{
    using namespace vtlookup;
    if (!installed) return;
#if OPF_VT_VALIDATION
    if (mode<0 || mode>5) mode=0;
#else
    mode=mode==1?1:0;
#endif
    const int old=selected.exchange(mode,std::memory_order_relaxed);
#if OPF_VT_VALIDATION
    Report(old);
#endif
    if (old!=mode) Log("[tiles] VtPageLookup=%d",mode);
}
bool InstallVtPageLookup(bool beforeGameCode, int mode)
{
    using namespace vtlookup;
    if (!beforeGameCode || !mode || installed || !Layout(Game()) || !Install(Game().base)) {
        Log("[tiles] VtPageLookup skipped (startup, layout, or installation check)");
        return false;
    }
    installed=true;
    SetVtPageLookup(mode);
    return true;
}

}  // namespace opf



// Self-test only. The PerfFix harness maps a private copy of the exact EXE. Exercise its
// real insert and unmap functions with preallocated fake sets (no engine allocation, no
// mapped page references) before and after the change. Compare every native slot and link.
namespace opf {
namespace vtlookup {
template<class T> static void Put(uint8_t* p, size_t i,T value)
{
    memcpy(p+i,&value,sizeof(value));
}
struct FakeSet {
    static constexpr U N=4096;
    alignas(8) uint8_t bytes[80]{};
    std::vector<Entry> rows=std::vector<Entry>(N);
    std::vector<U> heads=std::vector<U>(8192,End);
    std::vector<U> bits=std::vector<U>(N/32,0);
    U last=End;
    FakeSet()
    {
        Put(bytes,0,rows.data());Put(bytes,8,N);Put(bytes,12,N);
        Put(bytes,0x20,bits.data());Put(bytes,0x28,N);Put(bytes,0x2c,N);
        Put(bytes,0x30,U(0));Put(bytes,0x34,N);Put(bytes,0x40,heads.data());
        Put(bytes,0x48,static_cast<U>(heads.size()));
        for (U j=0;j<N;++j) rows[j].key=Key(j-1)|(Key(j+1<N?j+1:End)<<32);
    }
    bool Same(const FakeSet& s) const
    {
        return s.last==last && !memcmp(s.bytes+8,bytes+8,8) && !memcmp(s.bytes+0x28,bytes+0x28,16) &&
            !memcmp(s.rows.data(),rows.data(),rows.size()*sizeof(Entry)) && s.heads==heads && s.bits==bits;
    }
};
static std::vector<Key> MakeKeys()
{
    std::vector<Key> k;
    for (U i=0;i<2700;++i) {
        const U slot=i%7==0?i/7:i;
        k.push_back((Key(slot*7919u)<<32)|(slot%5==1?0x40000042u:0x42u));
    }
    k.push_back(0); k.push_back(~Key(0)); k.push_back(0);
    return k;
}
static void FillSet(FakeSet& f, const std::vector<Key>& keys,bool batch)
{
    const auto run=[&](size_t a,size_t b) {
        if (batch) Batch(f.bytes,&f.last,keys.data()+a,keys.data()+b);
        else for (size_t j=a;j<b;++j) nativeAdd(f.bytes,&f.last,keys.data()+j,nullptr);
    };
    run(0,14);run(14,1673);run(650,keys.size());run(1400,1660);
}
struct FakePool {
    static constexpr U N=2048;
    alignas(8) uint8_t bytes[208]{};
    std::vector<U> links=std::vector<U>(N,End), full=links, mapping=std::vector<U>(3*N,End);
    std::vector<Key> slots=std::vector<Key>(N,0);
    U head=0, head0=0;
    FakePool()
    {
        Put(bytes,0x50,U(1));Put(bytes,0x54,U(0));Put(bytes,0x58,N);
        Put(bytes,0x60,&head0);Put(bytes,0x68,full.data());
        Put(bytes,0x70,U(1));Put(bytes,0x74,U(0));Put(bytes,0x78,N);
        Put(bytes,0x80,&head);Put(bytes,0x88,links.data());
        Put(bytes,0x90,slots.data());Put(bytes,0x98,N);Put(bytes,0x9c,N);
        Put(bytes,0xa0,mapping.data());Put(bytes,0xa8,N);Put(bytes,0xac,N);
        Put(bytes,0xb8,N);
        for (U j=0;j<N;++j) {
            links[j]=full[j]=j+1<N?j+1:End;
            slots[j]=(Key(j)<<32)|(j%19==0?0x21u:0x64u);
            mapping[j*3+1]=j;
        }
    }
    bool Same(const FakePool& p) const
    {
        return head==p.head && head0==p.head0 && links==p.links && full==p.full && slots==p.slots &&
            mapping==p.mapping && Load<U>(bytes,0xb8)==Load<U>(p.bytes,0xb8);
    }
};
static void Evict(FakePool& p, U start, U count)
{
    using F=void(*)(void*,void*,U,U);
    const auto remove=reinterpret_cast<F>(Game().base+Unmap);
    for (U i=start;i<start+count;++i) {
        const U id=(i*173+125)&(FakePool::N-1);
        remove(p.bytes,nullptr,id,1);
    }
}
} // namespace vtlookup

bool TestVtPageLookup()
{
    using namespace vtlookup;
    if (installed || !Layout(Game())) return false;
    nativeAdd=reinterpret_cast<AddFn>(Game().base+AddEntry);
    FakeSet a;FakePool b;
    const auto keys=MakeKeys();
    FillSet(a,keys,false);
    Evict(b,0,1800);
    if (Load<U>(b.bytes,0xb8)!=248 || a.last==End || Load<U>(a.bytes,0x34)==FakeSet::N) return false;
    if (!InstallVtPageLookup(true,1) || InstallVtPageLookup(true,1)) return false;
    scratch.epoch=End;  // generation wrap
    for (int mode:{1,0,1,2,5,3,4,0,1}) {
        SetVtPageLookup(mode);
        FakeSet c; FakePool d;
        FillSet(c,keys,true);
        for (U j=0;j<FakePool::N;++j) previous[j].store(static_cast<uint16_t>(j^0x7fff),std::memory_order_relaxed);
        Evict(d,0,617);
        SetVtPageLookup(0);
        Evict(d,617,83);
        SetVtPageLookup(mode);
        Evict(d,700,1100);
        if (!c.Same(a) || !d.Same(b)) {
            Log("mode %d set %d pool %d last %u versus %u free %u versus %u slots %d bits %d heads %d",
                mode,int(c.Same(a)),int(d.Same(b)),c.last,a.last,Load<U>(c.bytes,0x34),Load<U>(a.bytes,0x34),
                memcmp(c.rows.data(),a.rows.data(),sizeof(Entry)*FakeSet::N),int(c.bits==a.bits),int(c.heads==a.heads));
            Log("page links %d full %d keys %d mapping %d heads %u/%u %u/%u",
                int(b.links==d.links),int(b.full==d.full),int(b.slots==d.slots),int(b.mapping==d.mapping),
                b.head,d.head,b.head0,d.head0);
            for (U j=0;j<FakePool::N;++j) if (b.links[j]!=d.links[j]) { Log("first link %u %u/%u",j,b.links[j],d.links[j]); break; }
            for (U j=0;j<FakeSet::N;++j) if (memcmp(&a.rows[j],&c.rows[j],sizeof(Entry))!=0) {
                Log("first set slot %u %llx/%llx %u/%u %u/%u", j,a.rows[j].key,c.rows[j].key,
                     a.rows[j].next,c.rows[j].next,a.rows[j].bucket,c.rows[j].bucket);break;
            }
            return false;
        }
    }
    SetVtPageLookup(0);
#if OPF_VT_VALIDATION
    if (stats.bad.load()!=0 || stats.wouldMiss.load()<1000 || stats.reused.load()<1000) return false;
#endif
    return true;
}
} // namespace opf


// The virtual texture mesh pass checks one flag byte per scene primitive for each
// view, then checks bounds and builds the draw lists for the matching primitives.
// Find the next matching flag in batches of 16. No cached scene state. Each match
// still runs the original code and the loop rereads the array after each callback.
#include <emmintrin.h>
#include <intrin.h>
namespace opf {
namespace vtscan {
using vtlookup::U;
using vtlookup::Key;
using vtlookup::End;
using vtlookup::Load;
using vtlookup::Site;
using vtlookup::Rel;

constexpr U Function=0x2471000, Loop=Function+0x160, Exit=Function+0x65d;
static std::atomic<int> selected{0};
static bool installed=false;
static U Scalar(const uint8_t* flags,U i,U n,U mask)
{
    while (i<n) {
        const U b=flags[i];
        if ((b&1) && ((b>>1)&mask)) return i;
        ++i;
    }
    return End;
}
static U Match(const uint8_t* flags,U i,U n,U mask)
{
    const auto test=_mm_set1_epi8(static_cast<char>((mask<<1)&255));
    const auto zero=_mm_setzero_si128();
    // Only read full blocks within the scene. The low bit in each byte is the
    // eligibility flag. The other seven bits select which views can draw it.
    while (n-i>=16) {
        const auto f=_mm_loadu_si128(reinterpret_cast<const __m128i*>(flags+i));
        const int valid=_mm_movemask_epi8(_mm_slli_epi16(f,7));
        const int miss=_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(f,test),zero));
        unsigned long first;
        if (_BitScanForward(&first,static_cast<unsigned long>(valid & ~miss))) return i+first;
        i+=16;
    }
    return Scalar(flags,i,n,mask);
}
#if OPF_VT_VALIDATION
struct Counts {
    std::atomic<Key> calls{}, matches{}, visited{}, failed{}, verified{}, elapsed{};
};
static Counts stats[3];
static std::atomic<bool> failed{false};
static Key Clock()
{
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return static_cast<Key>(t.QuadPart);
}
#endif
static U Next(const uint8_t* scene,U first,U mask)
{
    const U count=Load<U>(scene,0x20e8);
    if (first>=count || count>INT32_MAX) return End;
    const auto* flags=Load<const uint8_t*>(scene,0x2198);
    const int mode=selected.load(std::memory_order_relaxed);
#if OPF_VT_VALIDATION
    auto& s=stats[mode];
    const Key start=Clock();
    U match=mode && !failed.load()?Match(flags,first,count,mask):Scalar(flags,first,count,mask);
    s.elapsed.fetch_add(Clock()-start,std::memory_order_relaxed);
    s.calls.fetch_add(1,std::memory_order_relaxed);
    s.visited.fetch_add((match==End?count:match+1)-first,std::memory_order_relaxed);
    if (match!=End) s.matches.fetch_add(1,std::memory_order_relaxed);
    if (mode==2) {
        const U reference=Scalar(flags,first,count,mask);
        s.verified.fetch_add(1,std::memory_order_relaxed);
        if (reference!=match) {
            failed.store(true);
            s.failed.fetch_add(1,std::memory_order_relaxed);
            return reference;
        }
    }
    return match;
#else
    return mode?Match(flags,first,count,mask):Scalar(flags,first,count,mask);
#endif
}
static bool Layout(const GameModule& game)
{
    if (!game.base || game.timeDateStamp!=0xf19077a4u || game.sizeOfImage!=0x09e1e000u) return false;
    const auto* p=game.base+Function;
    if (!game.text.Contains(p)||!game.text.Contains(p+0x6c7)) return false;
    Key h=14695981039346656037ull;
    for (U j=0;j<0x6c8;++j) h=(h^p[j])*1099511628211ull;
    return h==0x4d669d907efc6296ull;
}
static Site site;
static bool Prepare(uint8_t* base,uint8_t* thunk)
{
    const auto fn=&Next;
    memcpy(thunk,"\xff\x25\0\0\0\0",6);
    memcpy(thunk+6,&fn,sizeof(fn));
    // The frame already has outgoing argument space. R12 and R14 are equal
    // indices. RCX=scene, EDX=current index, R8D=view mask. EAX returns either
    // the first eligible index or -1. Keep the saved index at [rsp+50h] in sync.
    site.Read(base+Loop,38);
    auto* p=site.code.data();
    memcpy(p,"\x49\x8b\xcd\x41\x8b\xd4\x44\x8b\x85\x20\x01\0\0\xe8",14);
    memcpy(p+18,"\x44\x8b\xe0\x44\x8b\xf0\x4c\x89\x74\x24\x50\x85\xc0\x0f\x88",15);
    p[37]=0x90;
    return Rel(p+13,site.at+13,thunk) && Rel(p+32,site.at+32,base+Exit);
}
static bool Install(uint8_t* base)
{
    auto* thunk=AllocNearGame(16);
    if (!thunk) return false;
    if (!Prepare(base,thunk)) {
        FreeOwnCode(thunk);
        return false;
    }
    if (!rollback::SealExecMemoryOrFree(thunk,16,"vtmesh")) return false;
    rollback::PatchSite txSite{};
    if (rollback::SafeBytesEqual(site.at,site.old.data(),site.size)) {
        txSite=rollback::PatchSite::MakeCodeWithOrig(site.at,site.old.data(),site.code.data(),site.size);
    }
    const rollback::RollbackOutcome ro=rollback::ApplyPatchTransaction(
        std::span<const rollback::PatchSite>(&txSite,1),thunk,{},/*liveExposed=*/false,"vtmesh");
    if (!ro.applied) {
        if (!ro.allRestored) Log("[vtmesh] could not restore primitive scan, vector path remains off");
        return false;
    }
    return true;
}
}  // namespace vtscan

void SetVtPrimitiveScan(int mode)
{
    using namespace vtscan;
    if (!installed) return;
#if OPF_VT_VALIDATION
    if (mode<0 || mode>2) mode=0;
#else
    mode=mode==1?1:0;
#endif
    const int old=selected.exchange(mode,std::memory_order_relaxed);
#if OPF_VT_VALIDATION
    auto& s=stats[old];LARGE_INTEGER hz;
    QueryPerformanceFrequency(&hz);
    Log("[vtmesh] mode=%d calls=%llu matched=%llu visited=%llu verified=%llu errors=%llu ms=%.3f",
        old,s.calls.load(),s.matches.load(),s.visited.load(),s.verified.load(),s.failed.load(),1000.0*s.elapsed.load()/hz.QuadPart);
#endif
    if (old!=mode) Log("[vtmesh] VtPrimitiveScan=%d",mode);
}
bool InstallVtPrimitiveScan(bool beforeGameCode,int mode)
{
    using namespace vtscan;
    if (!beforeGameCode || !mode || installed || !Layout(Game()) || !Install(Game().base)) {
        Log("[vtmesh] VtPrimitiveScan skipped (startup, layout, or installation check)");
        return false;
    }
    installed=true;
    SetVtPrimitiveScan(mode);
    return true;
}

bool TestVtPrimitiveScan()
{
    using namespace vtscan;
    if (installed || !Layout(Game())) return false;
    std::array<uint8_t,279> flags{};
    for (U mask=0;mask<=255;++mask) {
        for (U j=0;j<256;++j) flags[j]=static_cast<uint8_t>(j*61u);
        for (U i=0;i<256;++i) {
            const U end=static_cast<U>(flags.size())-(i%17);
            if (Match(flags.data(),i,end,mask)!=Scalar(flags.data(),i,end,mask)) return false;
        }
    }
    flags.fill(0);
    for (U j=0;j<flags.size();++j) {
        flags[j]=129;
        if (Match(flags.data(),0,j+1,64)!=j || Match(flags.data(),0,j,64)!=End) return false;
        flags[j]=0;
    }
    if (!InstallVtPrimitiveScan(true,1) || InstallVtPrimitiveScan(true,1)) return false;
    SetVtPrimitiveScan(0);
    return true;
}
} // namespace opf
