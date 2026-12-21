#include "stride.h"
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <stdint.h>

size_t stride_bytes(size_t m,size_t k,unsigned flags) {
    if(!m || !k || m>768 || k>768 || !flags || flags>PACK_BOTH) return 0;
    return 2*sizeof(float)*((flags&PACK_X?k:0)+(flags&PACK_Y?m:0));
}

static int spans_ok(const float *const p[4],const size_t bytes[4]) {
    for(int i=0;i<4;i++) {
        uintptr_t a=(uintptr_t)p[i];
        if(!p[i] || a%_Alignof(float) || bytes[i]-1>UINTPTR_MAX-a) return 0;
        for(int j=0;j<i;j++) {
            uintptr_t b=(uintptr_t)p[j];
            if(a<b ? b-a<bytes[i] : a-b<bytes[j]) return 0;
        }
    }
    return 1;
}

int stride_two(size_t m,size_t k,const float *w,const float *x,float *y,
               float *scratch,size_t bytes,unsigned flags) {
    size_t need=stride_bytes(m,k,flags);
    if(!need || bytes<need) return -1;
    const float *const ptr[4]={w,x,y,scratch};
    const size_t size[4]={m*k*sizeof(float),2*k*sizeof(float),2*m*sizeof(float),need};
    if(!spans_ok(ptr,size)) return -1;
    const float *a=x,*b=x+1;
    int incx=2,incy=2;
    if(flags&PACK_X) {
        size_t i=0;
        for(;k-i>=4;i+=4) {
            float32x4x2_t t=vld2q_f32(x+2*i);
            vst1q_f32(scratch+i,t.val[0]);
            vst1q_f32(scratch+k+i,t.val[1]);
        }
        for(;i<k;i++) {scratch[i]=x[2*i];scratch[k+i]=x[2*i+1];}
        a=scratch;
        b=scratch+k;
        scratch+=2*k;
        incx=1;
    }
    float *u=y,*v=y+1;
    if(flags&PACK_Y) {u=scratch;v=scratch+m;incy=1;}
    cblas_sgemv(CblasRowMajor,CblasNoTrans,(int)m,(int)k,1,w,(int)k,a,incx,0,u,incy);
    cblas_sgemv(CblasRowMajor,CblasNoTrans,(int)m,(int)k,1,w,(int)k,b,incx,0,v,incy);
    if(flags&PACK_Y) {
        size_t i=0;
        for(;m-i>=4;i+=4) {
            float32x4x2_t t={{vld1q_f32(u+i),vld1q_f32(v+i)}};
            vst2q_f32(y+2*i,t);
        }
        for(;i<m;i++) {y[2*i]=u[i];y[2*i+1]=v[i];}
    }
    return 0;
}
