#include "stride.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

static void reject(void) {
    float store[144],copy[144];
    for(size_t i=0;i<144;i++) store[i]=(float)i;
    memcpy(copy,store,sizeof(copy));
    for(unsigned flags=1;flags<=3;flags++) {
        size_t bytes=stride_bytes(4,5,flags);
        float *p[4]={store,store+32,store+64,store+96};
        assert(bytes==sizeof(float)*((flags&1?10:0)+(flags&2?8:0)));
        assert(stride_two(4,5,p[0],p[1],p[2],p[3],bytes-1,flags)==-1);
        for(int i=0;i<4;i++) {
            float *saved=p[i];
            p[i]=NULL;
            assert(stride_two(4,5,p[0],p[1],p[2],p[3],bytes,flags)==-1);
            for(int j=0;j<4;j++) if(i!=j) {
                p[i]=p[j]+1;
                assert(stride_two(4,5,p[0],p[1],p[2],p[3],bytes,flags)==-1);
            }
            p[i]=saved;
        }
        size_t bad[]={0,769,SIZE_MAX};
        for(size_t j=0;j<3;j++) {
            assert(!stride_bytes(1,bad[j],flags) && !stride_bytes(bad[j],1,flags));
            assert(stride_two(bad[j],5,p[0],p[1],p[2],p[3],SIZE_MAX,flags)==-1);
            assert(stride_two(4,bad[j],p[0],p[1],p[2],p[3],SIZE_MAX,flags)==-1);
        }
        for(unsigned j=0;j<=4;j+=4)
            assert(stride_two(4,5,p[0],p[1],p[2],p[3],bytes,j)==-1);
        assert(!memcmp(copy,store,sizeof(copy)));
    }
}

static void trial(size_t m,size_t k,int scaled) {
    float *w=malloc(m*k*sizeof(float)),*x=malloc(2*k*sizeof(float));
    float *y=malloc((2*m+2)*sizeof(float));
    assert(w && x && y);
    for(size_t i=0;i<m*k;i++) w[i]=(float)((int)((i*13+i/k)%9)-4);
    for(size_t i=0;i<2*k;i++) {
        x[i]=(float)((int)((i*17)%11)-5);
        if(scaled) x[i]=ldexpf(x[i],(int)(i%101)-50);
    }
    for(unsigned f=1;f<=3;f++) {
        size_t n=stride_bytes(m,k,f);
        float *tmp=malloc(n+2*sizeof(float));
        assert(tmp && n);
        tmp[0]=tmp[n/sizeof(float)+1]=y[0]=y[2*m+1]=12345;
        for(size_t i=1;i<=2*m;i++) y[i]=NAN;
        assert(!stride_two(m,k,w,x,y+1,tmp+1,n,f));
        assert(tmp[0]==12345 && tmp[n/sizeof(float)+1]==12345 && y[0]==12345 && y[2*m+1]==12345);
        for(size_t i=0;i<m;i++) for(size_t j=0;j<2;j++) {
            double dot=0,mag=0;
            for(size_t h=0;h<k;h++) {
                double v=(double)w[i*k+h]*x[2*h+j];
                dot+=v;
                mag+=fabs(v);
            }
            assert(isfinite(y[1+2*i+j]));
            assert(fabs(y[1+2*i+j]-dot)<=(scaled ? 1e-5*mag : 0));
        }
        free(tmp);
    }
    free(w);free(x);free(y);
}

int main(void) {
    reject();
    for(int scaled=0;scaled<2;scaled++) {
        for(size_t m=1;m<=17;m++) for(size_t k=1;k<=17;k++) trial(m,k,scaled);
        trial(223,271,scaled);
        trial(768,768,scaled);
    }
    puts("1746 conversion checks plus invalid-input tests passed");
    return 0;
}
