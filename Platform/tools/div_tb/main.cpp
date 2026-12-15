#include "VDivider.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
static VDivider* t; static uint64_t cyc;
static void Tick(){ t->clk=1; t->eval(); t->clk=0; t->eval(); ++cyc; }
static uint32_t Ref(uint32_t a, uint32_t b, int ctrl){
  bool uns = ctrl&1, rem = ctrl&2;
  if (uns) { if (b==0) return rem ? a : 0xFFFFFFFFu; return rem ? a%b : a/b; }
  int32_t sa=(int32_t)a, sb=(int32_t)b;
  if (sb==0) return rem ? a : 0xFFFFFFFFu;
  if (sa==INT32_MIN && sb==-1) return rem ? 0 : (uint32_t)INT32_MIN;
  return rem ? (uint32_t)(sa%sb) : (uint32_t)(sa/sb);
}
static uint32_t rng=12345;
static uint32_t R(){ rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng; }
static uint32_t Pick(){
  static const uint32_t sp[]={0,1,2,3,0xFFFFFFFFu,0x80000000u,0x7FFFFFFFu,0x80000001u,125,512,2048,0xFFFFFFFEu,0x10000,0xFFFF};
  switch (R()%8){ case 0: return sp[R()%14]; case 1: return R()&0xFF; case 2: return R()&0xFFFF; case 3: return (uint32_t)(-(int32_t)(R()&0xFFF)); case 4: return R()>>(R()%32); default: return R(); }
}
int main(int argc,char**argv){
  long n = argc>1 ? atol(argv[1]) : 200000; if (argc>2) rng=atoi(argv[2]);
  t=new VDivider; t->clk=0; t->rst_n=0; t->start=0; t->eval(); Tick(); Tick(); t->rst_n=1; Tick();
  long bad=0; int lat_min=999, lat_max=0;
  for (long i=0;i<n;i++){
    uint32_t a=Pick(), b=Pick(); int ctrl=4|(R()&3);
    t->dividend=a; t->divisor=b; t->MUL_DIV_ctrl=ctrl; t->start=1; Tick(); t->start=0;
    // operands change after the start cycle on purpose
    if (R()&1) { t->dividend=R(); t->divisor=R(); t->MUL_DIV_ctrl=4|(R()&3); }
    int lat=1; int dones=0;
    while(true){ t->eval(); if (t->DIV_done) break; Tick(); if(++lat>100){ printf("no done a=%08x b=%08x\n",a,b); return 1; } }
    uint32_t got=t->DIV_out, want=Ref(a,b,ctrl);
    if (got!=want){ if(bad<10) printf("BAD a=%08x b=%08x ctrl=%d got=%08x want=%08x\n",a,b,ctrl,got,want); ++bad; }
    if (lat<lat_min) lat_min=lat; if (lat>lat_max) lat_max=lat;
    Tick(); t->eval(); if (t->DIV_done) { printf("done longer than a cycle\n"); return 1; }
    if (t->DIV_out!=want) { printf("result not held\n"); return 1; }
    int idle=R()%3; for(int k=0;k<idle;k++){ Tick(); t->eval(); if (t->DIV_done){ printf("spurious done\n"); return 1; } }
  }
  printf("%ld divides, %ld bad, latency %d..%d cycles\n", n, bad, lat_min, lat_max);
  return bad!=0;
}
