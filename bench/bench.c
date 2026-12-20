#define _POSIX_C_SOURCE 200809L
#include "thinmatmul.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
static double now(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t)) exit(2);return t.tv_sec+t.tv_nsec/1e9;}
static uint32_t rng=123;
static float val(void){rng=rng*1664525u+1013904223u;return (float)((int)(rng>>16)-32768)/32768;}
static size_t arg(const char *s){char *end;errno=0;unsigned long v=strtoul(s,&end,10);if(errno||*end||!v||v>INT_MAX||*s<'0'||*s>'9'){fprintf(stderr,"invalid dimension\n");exit(2);}return v;}
static int cmp(const void *a,const void *b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static void measure(const char *name,size_t n,size_t b,size_t reps,const float *a,const float *x,float *out,const float *ref){
    double *t=malloc(reps*sizeof(*t));if(!t)exit(2);
    for(size_t i=0;i<=reps;i++){
        double start=now();
        if(!strcmp(name,"paper2")){if(tm_paper_two(n,a,x,out))exit(2);}
#ifdef __APPLE__
        else if(!strcmp(name,"accelerate"))tm_accelerate(n,n,b,a,x,out);
#endif
        else tm_blocked(n,n,b,a,x,out);
        double dt=now()-start;if(i)t[i-1]=dt;
    }
    double max=0,err=0,norm=0;
    for(size_t i=0;i<n*b;i++){double d=(double)out[i]-ref[i];if(!isfinite(d))exit(3);if(fabs(d)>max)max=fabs(d);err+=d*d;norm+=(double)ref[i]*ref[i];}
    qsort(t,reps,sizeof(*t),cmp);
    printf("%s,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g\n",name,n,b,reps,t[reps/2],t[(size_t)ceil(.99*reps)-1],max,sqrt(err/(norm+1e-300)));
    free(t);
}
int main(int argc,char **argv){
    if(argc!=4){fprintf(stderr,"usage: %s N batch repetitions\n",argv[0]);return 2;}
    size_t n=arg(argv[1]),b=arg(argv[2]),reps=arg(argv[3]);
    if(n>32768||n>((size_t)1<<30)/n/sizeof(float)||b>256||reps>10000){fprintf(stderr,"size exceeds lab safety cap\n");return 2;}
    float *a=malloc(n*n*sizeof(float)),*x=malloc(n*b*sizeof(float)),*ref=malloc(n*b*sizeof(float)),*out=malloc(n*b*sizeof(float));
    if(!a||!x||!ref||!out){free(a);free(x);free(ref);free(out);fprintf(stderr,"allocation failed\n");return 2;}
    for(size_t i=0;i<n*n;i++)a[i]=val();
    for(size_t i=0;i<n*b;i++)x[i]=val();
    tm_reference(n,n,b,a,x,ref);
    puts("backend,N,batch,reps,median_seconds,p99_seconds,max_abs_error,relative_l2_error");
    measure("loop",n,b,reps,a,x,out,ref);
#ifdef __APPLE__
    measure("accelerate",n,b,reps,a,x,out,ref);
#endif
    if(b==2&&n%2==0)measure("paper2",n,b,reps,a,x,out,ref);
    free(a);free(x);free(ref);free(out);
}
