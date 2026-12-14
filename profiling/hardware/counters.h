static int sample=-1,node=-1;
static unsigned beg,fin,inv,lastpc;
static bool active,cmd,cacheop,burst;
static int pending;
static unsigned long long startcy,enter;
static unsigned c[24],bin[3];
static FILE *raw,*timeline;
static void observe(){
 if(sample<0)return;
 if(!raw){
 raw=fopen("raw.csv","w");timeline=fopen("timeline.csv","w");
 fprintf(raw,"sample,node,start,invoke,total,wait,unknown,starts,read,write,first,blocked,cache,issue,n,commands,done,idle,bias,xload,stream,finish,ywrite,end,ew,vload,ytox,mean\n");
 fprintf(timeline,"sample,node,offset,length,wait,busy,axi\n");
 }
 unsigned pc=t->prof_pc;
 if(pc!=lastpc){
 if(pc==inv){enter=cyc;node=-1;}
 if(pc==fin && active){
 fprintf(raw,"%d,%d,%llu,%llu",sample,node,startcy,enter);
 for(auto v:c)fprintf(raw,",%u",v);
 fprintf(raw,"\n");fflush(raw);active=false;
 }
 if(pc==beg){active=true;node++;startcy=cyc;memset(c,0,sizeof c);memset(bin,0,sizeof bin);}
 lastpc=pc;
 }
 if(t->hstart)cmd=true;
 if(t->hcache)cacheop=true;
 if(t->n_rvalid&&!burst){burst=true;pending--;}
 bool r=t->n_rvalid&&t->n_rready,w=t->n_wvalid&&t->n_wready;
 if(active){
 c[0]++;bool wait=cmd&&t->hstall;c[1]+=wait;c[2]+=cmd!=bool(t->hstall)&&!t->hdone;
 c[3]+=t->hgo;c[4]+=4*r;c[5]+=w*__builtin_popcount(t->hstrb);
 c[6]+=pending>0;c[7]+=t->n_wvalid&&!t->n_wready;c[8]+=cacheop&&!t->hcd;
 if(t->hs==3&&t->hv){c[9]++;c[10]+=t->hn;}
 c[11]+=t->hstart;c[12]+=t->hdone;c[13+t->hs]++;
 if(sample==1&&node==73){
 bin[0]+=wait;bin[1]+=t->hs!=0;bin[2]+=r||w;
 if(c[0]%512==0){fprintf(timeline,"1,73,%u,512,%u,%u,%u\n",c[0]-512,bin[0],bin[1],bin[2]);memset(bin,0,sizeof bin);}
 }
 }
 if(t->hdone)cmd=false;
 if(t->hcd)cacheop=false;
 if(r&&t->n_rlast)burst=false;
 if(t->n_arvalid&&t->n_arready)pending++;
}
