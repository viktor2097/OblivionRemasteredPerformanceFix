// Narrow case: axis-aligned Oblivion landscape, original LOD0 fixed grid.
// Inputs originate from the bound VS constant buffers. Return false on any
// unexpected layout, projection, transform, or number. Never change the view.
// Every range uses the ORIGINAL index buffer, base vertex and primitive order.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace rvt_land {
using U=uint32_t;
struct Clip {U first=0,count=387096,mask=0;};
struct Params {
    float m[16]{}, tile[4]{}, pre[4]{}, dim[8]{}, vt[4]{}, lod[4]{}, land[52]{};
};
static_assert(sizeof(Params)==368);
inline bool plan(const Params&p,Clip&out) noexcept{
    int32_t h[6];std::memcpy(h,p.land,24);
    if(h[2]!=128||h[3]!=2||h[4]!=6||h[5]!=0||h[0]<-2||h[0]>32||h[1]<-2||h[1]>32)return false;
    if(p.lod[0]!=0||p.lod[1]!=0||p.lod[2]!=127||p.lod[3]!=1.f/127.f||
       p.land[24]!=128||p.land[25]!=1.f/127.f||p.land[31]!=127)return false;
    if(p.dim[4]!=68||p.dim[5]!=68||p.tile[0]!=0||p.tile[1]!=0||p.tile[2]!=1||
       p.pre[2]!=2012152.f||!std::isfinite(p.land[50]))return false;
    for(int k=0;k<2;++k)if(p.land[26+k]!=h[k]*254.f||
        p.land[48+k]!=(h[k]-15)*25400.f+50.f||!std::isfinite(p.pre[k])||std::abs(p.pre[k])>500000.f)return false;
    for(int j=0;j<12;++j)if(p.land[36+j]!=(j%5==0?1.f:0.f))return false;
    if(p.land[51]!=1.f||!(p.m[0]>=.00008f&&p.m[0]<=.18f)||p.m[5]!=-p.m[0]||
       std::abs(p.m[10]-.00001f)>1.e-10f||!std::isfinite(p.m[10])||p.m[14]!=1||p.m[15]!=1)return false;
    for(int k:{1,2,3,4,6,7,8,9,11,12,13})if(p.m[k]!=0.f)return false;
    if((p.vt[1]!=8.f&&p.vt[1]!=10.f&&p.vt[1]!=15.f)||!(p.vt[0]>=0&&p.vt[0]<=p.vt[1])||
       p.vt[0]!=std::floor(p.vt[0])||!(p.vt[2]>0&&p.vt[2]==p.vt[3])||
       std::abs(p.vt[2]*68.f*p.m[0]-1.f)>.00001f)return false;
    // In this projection clip XY does not depend on terrain height. The view
    // includes the 2-texel tile border. Keep two additional whole grid cells on
    // each side for numerical tolerance. Rasterization of retained faces is native.
    const double r=.01/double(p.m[0]);
    int lo[2],hi[2];
    for(int i=0;i<2;++i){
        double middle=-(double(p.land[48+i])+double(p.pre[i]))*.01;
        lo[i]=int(std::floor(middle-r))-2;
        hi[i]=int(std::ceil(middle+r))+2;
    }
    U a=64516,b=0,bits=0;
    for(int j=0;j<4;++j){
        const int ox=(j&1)*127,oy=(j>>1)*127;
        int x0=std::max(0,lo[0]-ox),x1=std::min(127,hi[0]-ox);
        int y0=std::max(0,lo[1]-oy),y1=std::min(127,hi[1]-oy);
        if(x0>=x1||y0>=y1)continue;
        bits|=1u<<j;
        a=std::min(a,U(j*16129+y0*127+x0));
        b=std::max(b,U(j*16129+(y1-1)*127+x1));
    }
    // Even for a completely disjoint grid submit one original offscreen cell.
    // Avoid splitting the draw, changing pipeline state, or reordering primitives.
    if(!bits){out={0,6,0};return true;}
    if(a>=b||b>64516)return false;
    out={a*6,(b-a)*6,bits};return true;
}
}
