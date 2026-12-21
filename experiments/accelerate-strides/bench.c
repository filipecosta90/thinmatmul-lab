/* Reuse the lab's generator, compensated reference, validation and shuffle. */
#define main lab_cpu_bench_main
#include "../../bench/cpu_bench.c"
#undef main
#include "stride.h"
#include <libproc.h>
#include <unistd.h>

enum { STRIDED, X_ONLY, Y_ONLY, BOTH, SGEMM, NEON_ROW, PATHS, INPUTS=4 };
static const char *const labels[PATHS]={
    "strided","pack_x","pack_y","pack_both","sgemm","neon"
};

typedef struct {
    size_t m,k,calls,pool,bytes;
    float *w,*x,*y,*scratch,*last[PATHS];
} problem;

static void apply(problem *p,int path,size_t i,float *y) {
    size_t m=p->m,k=p->k;
    const float *w=p->w+(i%p->pool)*m*k,*x=p->x+(i%INPUTS)*2*k;
    switch(path) {
    case NEON_ROW: tm_neon_two(m,k,w,x,y); break;
    case SGEMM: tm_accelerate(m,k,2,w,x,y); break;
    case STRIDED: tm_accelerate_two_gemv(m,k,w,x,y); break;
    default: {
        unsigned flags=path==X_ONLY?PACK_X:path==Y_ONLY?PACK_Y:PACK_BOTH;
        if(stride_two(m,k,w,x,y,p->scratch,p->bytes,flags)) exit(3);
    }
    }
}

static void check_inputs(problem *p) {
    if(!p->m || p->m>768 || !p->k || p->k>768 || !p->pool) exit(2);
    size_t m=p->m,k=p->k,used=p->pool==1?INPUTS:p->pool;
    double ref[2*768],mag[2*768],scores[2*768];
    for(size_t i=0;i<used;i++) {
        oracle(m,k,p->w+(i%p->pool)*m*k,p->x+(i%INPUTS)*2*k,ref,mag);
        for(int b=0;b<PATHS;b++) {
            float *out=p->last[b];
            memset(out,0xff,2*m*sizeof(float));
            apply(p,b,i,out);
            if(!validate(stderr,b,i,m,k,out,ref,mag,scores)) exit(3);
        }
    }
}

static struct rusage_info_v6 counters(void) {
    struct rusage_info_v6 info={0};
    if(proc_pid_rusage(getpid(),RUSAGE_INFO_V6,(rusage_info_t *)&info)) exit(4);
    return info;
}

static void sweep(problem *p,int phase,int trial,int position,int b) {
    struct rusage_info_v6 before={0},after={0};
    if(phase==2) before=counters();
    uint64_t start=mach_absolute_time();
    for(size_t i=0;i<p->calls;i++) apply(p,b,i,p->y);
    uint64_t ticks=mach_absolute_time()-start;
    if(phase==2) after=counters();
    if(memcmp(p->last[b],p->y,2*p->m*sizeof(float))) exit(3);
    if(ticks<100 || (phase==2 && (after.ri_cycles<=before.ri_cycles ||
                                after.ri_instructions<=before.ri_instructions))) exit(4);
    if(phase>=0) printf("%d,%d,%d,%s,%zu,%.17g,%" PRIu64 ",%" PRIu64 "\n",
                        phase,trial,position,labels[b],p->calls,ticks*tick_scale*1e6/p->calls,
                        after.ri_cycles-before.ri_cycles,after.ri_instructions-before.ri_instructions);
}

int main(int argc,char **argv) {
    if(argc!=6 || !tm_neon_available()) return 2;
    problem p={0};
    size_t m=p.m=number(argv[1],768),k=p.k=number(argv[2],768);
    if(m*k<16384) return 2;
    uint32_t seed=(uint32_t)number(argv[3],UINT32_MAX);
    int launch=(int)number(argv[5],6);
    uint32_t state=(seed+(uint32_t)launch)^0xa511e9b3u;
    if(!state) state=1;
    p.calls=4*((4194304+m*k-1)/(m*k));
    if(!strcmp(argv[4],"single")) p.pool=1;
    else if(!strcmp(argv[4],"rotate")) p.pool=p.calls;
    else return 2;
    mach_timebase_info_data_t tb;
    if(mach_timebase_info(&tb)!=KERN_SUCCESS || !tb.denom) return 2;
    tick_scale=(double)tb.numer/tb.denom*1e-9;
    p.bytes=stride_bytes(m,k,PACK_BOTH);
    p.scratch=allocate(p.bytes/sizeof(float),sizeof(float));
    p.w=allocate(p.pool*m*k,sizeof(float));
    p.x=allocate(INPUTS*2*k,sizeof(float));
    p.y=allocate(2*m,sizeof(float));
    for(int b=0;b<PATHS;b++) {
        p.last[b]=allocate(2*m,sizeof(float));
        names[b]=labels[b];
    }
    for(size_t i=0;i<INPUTS*2*k;i++) p.x[i]=value(&seed);
    for(size_t i=0;i<p.pool*m*k;i++) p.w[i]=value(&seed);
    check_inputs(&p);
    puts("phase,trial,position,path,calls,us,cycles,instructions");
    for(int phase=-1;phase<=2;phase++) {
        int rounds=phase<0?2:phase==0?12:phase==1?24:6;
        int order[PATHS]={0,1,2,3,4,5};
        for(int t=0;t<rounds;t++) {
            if(phase==1 && t%PATHS==0) shuffle(order,PATHS,&state);
            for(int pos=0;pos<PATHS;pos++)
                sweep(&p,phase,t,pos,order[(pos+t+launch)%PATHS]);
        }
    }
    for(int b=0;b<PATHS;b++) free(p.last[b]);
    free(p.y);
    free(p.x);
    free(p.w);
    free(p.scratch);
    return fflush(stderr) || fflush(stdout) ? 2 : 0;
}
