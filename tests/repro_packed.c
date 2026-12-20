#include "thinmatmul.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Analytical identity oracle. N=2 exposes scalar cancellation, N=8 exercises
 * the NEON panel, N=10 exercises panel plus row/column tails. No timing here. */
int main(int argc,char **argv) {
    int strict=argc==2 && !strcmp(argv[1],"--strict");
    if(argc>2 || (argc==2 && !strict)) return 2;
    const size_t sizes[]={2,8,10};
    const char *names[]={"fused2","paper2_plan","paper2_plan_neon"};
    size_t errors=0;
    puts("N,exponent,backend,row,column,expected,actual,abs_error");
    for(size_t z=0;z<3;z++) {
        size_t n=sizes[z],bytes=tm_paper_two_scratch_bytes(n);
        float a[100]={0},x[20],out[20],w[35];
        for(size_t i=0;i<n;i++) a[i*n+i]=1;
        tm_paper_plan *plan=tm_paper_plan_create(n,a);
        if(!plan) return 2;
        for(int exponent=0;exponent<=30;exponent++) {
            for(size_t i=0;i<n;i++) { x[2*i]=1; x[2*i+1]=i<n/2?1:ldexpf(1,exponent); }
            for(size_t backend=0;backend<3;backend++) {
                int rc=0;
                if(backend==0) tm_fused_two(n,n,a,x,out);
                else if(backend==1) rc=tm_paper_plan_execute(plan,x,out,w,bytes);
                else rc=tm_paper_plan_execute_neon(plan,x,out,w,bytes);
                if(rc) return 2;
                for(size_t i=0;i<2*n;i++) {
                    printf("%zu,%d,%s,%zu,%zu,%.9g,%.9g,%.9g\n",n,exponent,names[backend],i/2,i%2,
                           (double)x[i],(double)out[i],fabs((double)out[i]-x[i]));
                    if(out[i]!=x[i]) {
                        if(backend==0) return 3;
                        errors++;
                    }
                }
            }
        }
        tm_paper_plan_destroy(plan);
    }
    fprintf(stderr,"Packed identity sweep: %zu mismatched outputs; known FP32 cancellation, not a timing result\n",errors);
    return strict && errors ? 1 : 0;
}
