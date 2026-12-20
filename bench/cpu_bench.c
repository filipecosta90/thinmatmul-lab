#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include "thinmatmul.h"
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

/* CPU only. W[N,K] X[K,2] -> Y[N,2], FP32; same data for every trial pair.
 * No oracle, logging or checks inside the measured region. Timing is single
 * host-call duration except tiny shapes, which use equal-call batches to
 * resolve timer ticks; no affinity, cache flush or latency-chain claim. */
enum { LOOP, FUSED, NEON, GEMM, GEMV, PAPER_ALLOC, PAPER_SCRATCH, PAPER_PLAN, PAPER_PLAN_NEON, COUNT };
static const char *names[] = {"loop","fused2","neon2","accelerate_sgemm",
    "accelerate_gemv2","paper2_alloc","paper2_scratch","paper2_plan","paper2_plan_neon"};
static volatile double sink;
static double tick_scale;
static double now(void) {
#ifdef __APPLE__
    return (double)mach_absolute_time()*tick_scale;
#else
    struct timespec t; if(clock_gettime(CLOCK_MONOTONIC,&t)) exit(2);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
#endif
}
static uint32_t next(uint32_t *s) { *s=*s*1664525u+1013904223u; return *s; }
static float value(uint32_t *s) { return (float)((int)(next(s)>>8)-8388608)/8388608.0f; }
static size_t number(const char *s,size_t cap) {
    char *end; errno=0; unsigned long long v=strtoull(s,&end,10);
    if(errno || !*s || *s<'0' || *s>'9' || *end || !v || v>cap) { fprintf(stderr,"invalid argument\n"); exit(2); }
    return (size_t)v;
}
static void *allocate(size_t count,size_t size) {
    if(count && size>SIZE_MAX/count) exit(2);
    void *p=calloc(count,size);
    if(!p) { perror("allocate"); exit(2); }
    return p;
}
static FILE *output(const char *prefix,const char *suffix) {
    size_t n=strlen(prefix)+strlen(suffix)+1;
    char *path=allocate(n,1); snprintf(path,n,"%s%s",prefix,suffix);
    FILE *f=fopen(path,"wx"); if(!f) { perror(path); exit(2); } free(path); return f;
}
static int invoke(int b,size_t n,size_t k,const float *a,const float *x,float *out,
                   float *scratch,size_t scratch_bytes,const tm_paper_plan *plan) {
    switch(b) {
    case LOOP: tm_blocked(n,k,2,a,x,out); break;
    case FUSED: tm_fused_two(n,k,a,x,out); break;
    case NEON: tm_neon_two(n,k,a,x,out); break;
#ifdef __APPLE__
    case GEMM: tm_accelerate(n,k,2,a,x,out); break;
    case GEMV: tm_accelerate_two_gemv(n,k,a,x,out); break;
#endif
    case PAPER_ALLOC: return tm_paper_two(n,a,x,out);
    case PAPER_SCRATCH: return tm_paper_two_scratch(n,a,x,out,scratch,scratch_bytes);
    case PAPER_PLAN: return tm_paper_plan_execute(plan,x,out,scratch,scratch_bytes);
    case PAPER_PLAN_NEON: return tm_paper_plan_execute_neon(plan,x,out,scratch,scratch_bytes);
    default: return -1;
    }
    return 0;
}
static void oracle(size_t n,size_t k,const float *a,const float *x,double *ref,double *mag) {
    for(size_t j=0;j<2;j++) for(size_t i=0;i<n;i++) {
        double sum=0,correction=0,magnitude=0;
        for(size_t h=0;h<k;h++) {
            double p=(double)a[i*k+h]*(double)x[2*h+j],t=sum+p;
            correction+=fabs(sum)>=fabs(p) ? (sum-t)+p : (p-t)+sum;
            sum=t; magnitude+=fabs(p);
        }
        ref[2*i+j]=sum+correction; mag[2*i+j]=magnitude;
    }
}
static void top5(const double *v,size_t n,size_t j,size_t *indices) {
    size_t count=n<5?n:5;
    for(size_t t=0;t<count;t++) {
        size_t best=n;
        for(size_t i=0;i<n;i++) {
            int used=0; for(size_t u=0;u<t;u++) if(indices[u]==i) used=1;
            if(!used && (best==n || v[2*i+j]>v[2*best+j])) best=i;
        }
        indices[t]=best;
    }
}
static int validate(FILE *f,int b,size_t pool,size_t n,size_t k,const float *out,
                    const double *ref,const double *mag,double *scores) {
    int ok=1;
    for(size_t z=0;z<2*n;z++) scores[z]=out[z];
    for(size_t j=0;j<2;j++) {
        double max_abs=0,err=0,norm=0,normalized=0; size_t nonfinite=0;
        for(size_t i=0;i<n;i++) {
            size_t z=2*i+j; double d=(double)out[z]-ref[z];
            if(!isfinite(out[z])) { nonfinite++; continue; }
            max_abs=fmax(max_abs,fabs(d)); err+=d*d; norm+=ref[z]*ref[z];
            normalized=fmax(normalized,fabs(d)/fmax(mag[z],1e-30));
        }
        double rel=norm>0?sqrt(err/norm):(err==0?0:INFINITY);
        size_t ri[5],gi[5],hits=0,top=n<5?n:5;
        top5(ref,n,j,ri); top5(scores,n,j,gi);
        for(size_t u=0;u<top;u++) for(size_t v=0;v<top;v++) if(ri[u]==gi[v]) hits++;
        int pass=nonfinite==0 && normalized<=1e-5; ok&=pass;
        fprintf(f,"%s,%zu,%zu,%zu,2,%zu,%.17g,%.17g,%.17g,%zu,%.17g,%s\n",
            names[b],pool,n,k,j,max_abs,rel,normalized,nonfinite,(double)hits/top,pass?"PASS":"FAIL");
    }
    return ok;
}
static void shuffle(int *order,size_t count,uint32_t *state) {
    /* A separate xorshift stream avoids the data LCG's short low-bit cycles. */
    for(size_t i=count;i>1;i--) {
        uint32_t v=*state; v^=v<<13; v^=v>>17; v^=v<<5; *state=v;
        size_t j=v%i; int t=order[i-1];order[i-1]=order[j];order[j]=t;
    }
}
int main(int argc,char **argv) {
    int validate_only=argc==8 && !strcmp(argv[7],"--validate-only");
    if(argc!=7 && !validate_only) { fprintf(stderr,"usage: %s N K trials seed pool_count output_prefix [--validate-only]\n",argv[0]); return 2; }
    size_t n=number(argv[1],32768),k=number(argv[2],32768),reps=number(argv[3],10000);
    uint32_t seed=(uint32_t)number(argv[4],UINT32_MAX),data_rng=seed,order_rng=seed^0xa511e9b3u;
    if(!order_rng) order_rng=1;
    size_t pool=number(argv[5],128),warmups=5;
    /* A single tiny dot can finish inside one hardware timer tick. Apply
     * the same count to every backend; preserve whole-region duration too.
     * These rows describe repeated-call averages, not individual latency. */
    size_t calls_per_sample=n*k<256?128:1;
    if(validate_only) { reps=0; warmups=0; }
    /* At most 1 GiB of input weights; plans are another 1.5x for even squares. */
    if(n>SIZE_MAX/k/sizeof(float)/pool || n*k*sizeof(float)*pool>((size_t)1<<30)) {
        fputs("weight pool exceeds 1 GiB safety cap\n",stderr); return 2;
    }
#ifdef __APPLE__
    mach_timebase_info_data_t tb; if(mach_timebase_info(&tb)!=KERN_SUCCESS || !tb.denom) return 2;
    tick_scale=(double)tb.numer/tb.denom*1e-9;
#else
    tick_scale=1;
#endif
    double overhead=1; for(size_t i=0;i<1000;i++) { double start=now(),dt=now()-start; if(dt>0 && dt<overhead) overhead=dt; }
    int active[COUNT],order[COUNT]; size_t count=0;
    int paper_ok=n==k && n>=2 && n%2==0;
    for(int b=0;b<COUNT;b++) {
        if((b==NEON || b==PAPER_PLAN_NEON) && !tm_neon_available()) continue;
#ifndef __APPLE__
        if(b==GEMM || b==GEMV) continue;
#endif
        if(b>=PAPER_ALLOC && !paper_ok) continue;
        active[count++]=b;
    }
    float *weights=allocate(pool*n*k,sizeof(float)),*x=allocate(2*k,sizeof(float)),*out=allocate(2*n,sizeof(float));
    double *ref=allocate(2*n,sizeof(double)),*mag=allocate(2*n,sizeof(double)),*scores=allocate(2*n,sizeof(double));
    for(size_t z=0;z<pool*n*k;z++) weights[z]=value(&data_rng);
    for(size_t z=0;z<2*k;z++) x[z]=value(&data_rng);
    size_t scratch_bytes=paper_ok?tm_paper_two_scratch_bytes(n):0;
    float *scratch=allocate(scratch_bytes/sizeof(float)+1,sizeof(float));
    tm_paper_plan **plans=allocate(pool,sizeof(*plans));
    FILE *setup=output(argv[6],".setup.csv"),*checks=output(argv[6],".validation.csv");
    FILE *samples=output(argv[6],".samples.csv"),*meta=output(argv[6],".metadata.json");
    fputs("pool_index,N,K,M,plan_create_seconds,weight_bytes,activation_packing_bytes,packed_matrix_bytes,marginal_bytes,plan_total_bytes,scratch_bytes\n",setup);
    size_t plan_total=0,packed_bytes=0,marginal_bytes=0;
    for(size_t p=0;p<pool;p++) {
        double dt=0;
        if(paper_ok) {
            double start=now(); plans[p]=tm_paper_plan_create(n,weights+p*n*k); dt=now()-start;
            if(!plans[p]) { fputs("plan creation failed\n",stderr); return 2; }
            plan_total=tm_paper_plan_bytes(plans[p]);packed_bytes=tm_paper_plan_packed_bytes(plans[p]);marginal_bytes=tm_paper_plan_marginal_bytes(plans[p]);
        }
        fprintf(setup,"%zu,%zu,%zu,2,%.17g,%zu,0,%zu,%zu,%zu,%zu\n",p,n,k,dt,n*k*sizeof(float),packed_bytes,marginal_bytes,plan_total,scratch_bytes);
        if(fflush(setup)) return 2;
    }
    /* Retain first-create observations above, then measure allocator-reuse
     * packing costs separately. Free before timing and replace the same pool
     * slot: no second plan is live, and final resident plans are validated.
     * These are setup diagnostics, never mixed with execution samples. */
    FILE *setup_repeat=output(argv[6],".setup-repeat.csv");
    fputs("trial,pool_index,N,K,M,plan_create_seconds,plan_total_bytes\n",setup_repeat);
    if(paper_ok && !validate_only) for(size_t trial=0;trial<31;trial++) {
        size_t p=trial%pool;
        tm_paper_plan_destroy(plans[p]);
        double start=now();
        plans[p]=tm_paper_plan_create(n,weights+p*n*k);
        double dt=now()-start;
        if(!plans[p]) { fputs("repeated plan creation failed\n",stderr); return 2; }
        fprintf(setup_repeat,"%zu,%zu,%zu,%zu,2,%.17g,%zu\n",trial,p,n,k,dt,plan_total);
        if(fflush(setup_repeat)) return 2;
    }
    fputs("backend,pool_index,N,K,M,column,max_abs_error,relative_l2,max_abs_product_normalized_error,nonfinite,top5_recall,status\n",checks);
    /* All pool members validated before any timed execution. */
    for(size_t p=0;p<pool;p++) {
        oracle(n,k,weights+p*n*k,x,ref,mag);
        for(size_t b=0;b<count;b++) {
            if(invoke(active[b],n,k,weights+p*n*k,x,out,scratch,scratch_bytes,plans[p]) ||
               !validate(checks,active[b],p,n,k,out,ref,mag,scores)) {
                fflush(checks); fputs("ordinary-input numerical validation failed; timing aborted\n",stderr); return 3;
            }
        }
        if(fflush(checks)) return 2;
    }
    /* Five calls per backend per pool member, then balanced paired trials. */
    for(size_t w=0;w<warmups;w++) for(size_t p=0;p<pool;p++) {
        memcpy(order,active,count*sizeof(int)); shuffle(order,count,&order_rng);
        for(size_t b=0;b<count;b++) if(invoke(order[b],n,k,weights+p*n*k,x,out,scratch,scratch_bytes,plans[p])) return 2;
    }
    fputs("trial,order,backend,pool_index,N,K,M,dtype,accumulation,cache_mode,wall_seconds,timed_region_seconds,calls_per_sample,weight_bytes,plan_total_bytes,scratch_bytes,status\n",samples);
    for(size_t trial=0;trial<reps;trial++) {
        size_t p=trial%pool;
        /* A shuffled base order rotated through every position in each block
         * of COUNT trials. Each backend's position counts differ by at most 1. */
        if(trial%count==0) { memcpy(order,active,count*sizeof(int)); shuffle(order,count,&order_rng); }
        for(size_t pos=0;pos<count;pos++) {
            int b=order[(pos+trial%count)%count]; double start=now();
            int status=0;
            for(size_t call=0;call<calls_per_sample;call++)
                status|=invoke(b,n,k,weights+p*n*k,x,out,scratch,scratch_bytes,plans[p]);
            double elapsed=now()-start,dt=elapsed/calls_per_sample;
            if(status || dt<=0 || !isfinite(dt)) {
                fprintf(stderr,"timed execution failure: trial=%zu backend=%s status=%d elapsed=%.17g calls=%zu\n",trial,names[b],status,elapsed,calls_per_sample);
                return 3;
            }
            for(size_t z=0;z<2*n;z++) if(!isfinite(out[z])) { fputs("nonfinite timed output\n",stderr); return 3; }
            sink+=out[trial%(2*n)];
            fprintf(samples,"%zu,%zu,%s,%zu,%zu,%zu,2,fp32,fp32,%s,%.17g,%.17g,%zu,%zu,%zu,%zu,PASS\n",
                trial,pos,names[b],p,n,k,pool==1?"reused_weights":"rotating_pool",dt,elapsed,calls_per_sample,n*k*sizeof(float),
                b>=PAPER_PLAN?plan_total:0,b>=PAPER_ALLOC?scratch_bytes:0);
        }
        if(fflush(samples)) return 2;
    }
    struct rusage usage; memset(&usage,0,sizeof(usage)); int rss_status=getrusage(RUSAGE_SELF,&usage);
    size_t peak_rss=(size_t)usage.ru_maxrss;
#ifndef __APPLE__
    peak_rss*=1024;
#endif
    fprintf(meta,"{\n  \"N\": %zu, \"K\": %zu, \"M\": 2, \"trials\": %zu, \"seed\": %" PRIu32 ",\n",n,k,reps,seed);
    fprintf(meta,"  \"pool_count\": %zu, \"warmups_per_backend_per_pool_member\": %zu, \"backend_count\": %zu,\n",pool,warmups,count);
    fprintf(meta,"  \"order\": \"balanced cyclic positions in blocks, seeded xorshift Fisher-Yates base; same pool member per trial\",\n");
    fprintf(meta,"  \"calls_per_sample\": %zu, \"sample_scope\": \"wall_seconds is timed_region_seconds/calls_per_sample; 128 repeated calls for N*K<256, one call otherwise\",\n",calls_per_sample);
    fprintf(meta,"  \"timer\": \"%s\", \"minimum_observed_timer_delta_seconds\": %.17g,\n",
#ifdef __APPLE__
        "mach_absolute_time",
#else
        "CLOCK_MONOTONIC",
#endif
        overhead);
    fprintf(meta,"  \"weight_pool_bytes\": %zu, \"plan_pool_bytes\": %zu, \"packed_matrix_bytes_per_plan\": %zu,\n",pool*n*k*sizeof(float),pool*plan_total,packed_bytes);
    fprintf(meta,"  \"marginal_bytes_per_plan\": %zu, \"scratch_bytes\": %zu, \"activation_packing_bytes\": 0,\n",marginal_bytes,scratch_bytes);
    fprintf(meta,"  \"tracked_heap_payload_bytes\": %zu, \"process_peak_rss_bytes\": %zu, \"getrusage_status\": %d,\n",
        pool*n*k*sizeof(float)+2*k*sizeof(float)+2*n*sizeof(float)+6*n*sizeof(double)+scratch_bytes+sizeof(float)+pool*(plan_total+sizeof(*plans)),peak_rss,rss_status);
    fprintf(meta,"  \"neon_compiled\": %s, \"accelerate_interface\": \"%s\",\n",tm_neon_available()?"true":"false",
#ifdef __APPLE__
#ifdef ACCELERATE_NEW_LAPACK
        "new LP64"
#else
        "legacy LP64"
#endif
#else
        "unavailable"
#endif
    );
    fprintf(meta,"  \"paper_supported\": %s, \"scope\": \"CPU only, ordinary signed-random inputs; known paper2 stress failures remain\",\n",paper_ok?"true":"false");
    fprintf(meta,"  \"packing\": \"plan creation includes allocation, three packed blocks per block row, and marginals; no activation conversion\",\n");
    fprintf(meta,"  \"setup_repeats\": %d, \"setup_repeat_scope\": \"31 allocator-reuse creates, rotating pool slots; destruction excluded; first-create observations retained separately\",\n",paper_ok && !validate_only?31:0);
    fprintf(meta,"  \"memory_scope\": \"tracked payload excludes allocator overhead, stacks and Accelerate internals; RSS is whole-process peak including validation and all backends\",\n");
    fprintf(meta,"  \"cache_scope\": \"no cache flush; pool members rotate between trials, shared within a trial; randomized order balances preceding-backend cache effects\",\n");
    fprintf(meta,"  \"checksum\": %.17g\n}\n",sink);
    int close_error=ferror(setup) || ferror(setup_repeat) || ferror(checks) ||
                    ferror(samples) || ferror(meta);
    if(fclose(setup)) close_error=1;
    if(fclose(setup_repeat)) close_error=1;
    if(fclose(checks)) close_error=1;
    if(fclose(samples)) close_error=1;
    if(fclose(meta)) close_error=1;
    for(size_t p=0;p<pool;p++) tm_paper_plan_destroy(plans[p]);
    free(plans);free(scratch);free(scores);free(mag);free(ref);free(out);free(x);free(weights);
    return close_error?2:0;
}
