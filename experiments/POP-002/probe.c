/* Private pipe from oracle.py. Native binary32 arrays, at most 2048 cases. */
#include "thinmatmul.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int one_case(size_t n) {
    if(n<2 || n>768 || n%2) return 1;
    size_t bytes=tm_paper_two_scratch_bytes(n);
    float *a=malloc(n*n*sizeof(float)), *w=malloc(bytes);
    float x[1536],out[1536],again[1536];
    int failed=1;
    if(!a || !w || !bytes) goto done;
    if(fread(a,sizeof(float),n*n,stdin)!=n*n ||
       fread(x,sizeof(float),2*n,stdin)!=2*n) goto done;
    memset(out,0xa5,sizeof(out));
    memset(again,0x5a,sizeof(again));
    if(tm_paper_two(n,a,x,out) ||
       tm_paper_two_scratch(n,a,x,again,w,bytes) ||
       memcmp(out,again,2*n*sizeof(float))) goto done;
    if(fwrite(out,sizeof(float),2*n,stdout)!=2*n) goto done;
    failed=0;
done:
    free(w);
    free(a);
    return failed;
}

int main(void) {
    float a[]={1,0,0,1}, x[]={1,1,1,INFINITY}, y[]={1,2,3,4};
    const float sentinel[]={1,2,3,4};
    if(tm_paper_two(2,a,x,y)!=-1) return 1;
    x[3]=0; a[0]=NAN;
    if(tm_paper_two(2,a,x,y)!=-1 || memcmp(y,sentinel,sizeof(y))) return 1;
    uint32_t count;
    if(fread(&count,sizeof(count),1,stdin)!=1 || !count || count>2048) return 2;
    for(uint32_t i=0;i<count;i++){
        uint32_t n;
        if(fread(&n,sizeof(n),1,stdin)!=1 || one_case(n)) return 2;
    }
    return fgetc(stdin)!=EOF || ferror(stdin) || fflush(stdout)!=0;
}
