#include "thinmatmul.h"
#include <stdlib.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(TM_DISABLE_NEON)
#include <arm_neon.h>
#define TM_HAS_NEON 1
#else
#define TM_HAS_NEON 0
#endif
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
/* Target platforms have flat byte addresses. Compare differences, never
 * unchecked end pointers. The caller still owns buffer extent and lifetime. */
static int span(const void *p,size_t bytes) {
    return p && (uintptr_t)p % _Alignof(float)==0 && bytes &&
           bytes<=PTRDIFF_MAX && bytes-1<=UINTPTR_MAX-(uintptr_t)p;
}
static int separate(const void *p,size_t pn,const void *q,size_t qn) {
    uintptr_t a=(uintptr_t)p,b=(uintptr_t)q;
    return a<b ? b-a>=pn : a-b>=qn;
}
static int valid(size_t m,size_t k,size_t b,const float *a,const float *x,const float *c) {
    if(!m || !k || !b || m>SIZE_MAX/k/sizeof(float) ||
       k>SIZE_MAX/b/sizeof(float) || m>SIZE_MAX/b/sizeof(float)) return 0;
    size_t an=m*k*sizeof(float),xn=k*b*sizeof(float),cn=m*b*sizeof(float);
    return span(a,an) && span(x,xn) && span(c,cn) &&
           separate(a,an,x,xn) && separate(a,an,c,cn) && separate(x,xn,c,cn);
}
void tm_reference(size_t m,size_t k,size_t b,const float *a,const float *x,float *c) {
    if(!valid(m,k,b,a,x,c)) return;
    for(size_t i=0;i<m;i++) for(size_t j=0;j<b;j++){
        double sum=0;
        for(size_t h=0;h<k;h++) sum+=(double)a[i*k+h]*x[h*b+j];
        c[i*b+j]=sum>FLT_MAX ? INFINITY : sum < -FLT_MAX ? -INFINITY : (float)sum;
    }
}
void tm_blocked(size_t m,size_t k,size_t b,const float *a,const float *x,float *c) {
    if(!valid(m,k,b,a,x,c)) return;
    memset(c,0,m*b*sizeof(*c));
    for(size_t i=0;i<m;i++) for(size_t h=0;h<k;h++)
        for(size_t j=0;j<b;j++) c[i*b+j]+=a[i*k+h]*x[h*b+j];
}
void tm_fused_two(size_t m,size_t k,const float *a,const float *x,float *c) {
    if(!valid(m,k,2,a,x,c)) return;
    for(size_t i=0;i<m;i++) {
        float s0=0,s1=0;
        for(size_t h=0;h<k;h++) {
            float w=a[i*k+h];
            s0+=w*x[2*h]; s1+=w*x[2*h+1];
        }
        c[2*i]=s0; c[2*i+1]=s1;
    }
}
int tm_neon_available(void) { return TM_HAS_NEON; }
void tm_neon_two(size_t m,size_t k,const float *a,const float *x,float *c) {
    if(!valid(m,k,2,a,x,c)) return;
#if TM_HAS_NEON
    /* AArch64 baseline AdvSIMD: two independent 4-lane chains per column.
     * Explicit reassociation only in this separately named conventional kernel. */
    for(size_t i=0;i<m;i++) {
        float32x4_t a0=vdupq_n_f32(0),a1=a0,b0=a0,b1=a0;
        size_t h=0;
        for(;k-h>=8;h+=8) {
            float32x4x2_t x0=vld2q_f32(x+2*h),x1=vld2q_f32(x+2*h+8);
            float32x4_t w0=vld1q_f32(a+i*k+h),w1=vld1q_f32(a+i*k+h+4);
            a0=vfmaq_f32(a0,w0,x0.val[0]); a1=vfmaq_f32(a1,w1,x1.val[0]);
            b0=vfmaq_f32(b0,w0,x0.val[1]); b1=vfmaq_f32(b1,w1,x1.val[1]);
        }
        float s0=vaddvq_f32(vaddq_f32(a0,a1)),s1=vaddvq_f32(vaddq_f32(b0,b1));
        for(;h<k;h++) { s0+=a[i*k+h]*x[2*h]; s1+=a[i*k+h]*x[2*h+1]; }
        c[2*i]=s0; c[2*i+1]=s1;
    }
#else
    tm_fused_two(m,k,a,x,c);
#endif
}
#ifdef __APPLE__
void tm_accelerate(size_t m,size_t k,size_t b,const float *a,const float *x,float *c) {
    if(m>INT_MAX || k>INT_MAX || b>INT_MAX || !valid(m,k,b,a,x,c)) return;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,(int)m,(int)b,(int)k,1,a,(int)k,x,(int)b,0,c,(int)b);
}
void tm_accelerate_two_gemv(size_t m,size_t k,const float *a,const float *x,float *c) {
    if(m>INT_MAX/2 || k>INT_MAX/2 || !valid(m,k,2,a,x,c)) return;
    for(size_t j=0;j<2;j++)
        cblas_sgemv(CblasRowMajor,CblasNoTrans,(int)m,(int)k,1,a,(int)k,x+j,2,0,c+j,2);
}
#endif
/* Simultaneous M*a and M^T*b by shared products and marginal corrections.
 * M represented by two strided blocks: A, B^T, or A+B^T.
 * Forward and transpose outputs are separate contiguous arrays. */
static void pair(size_t s,size_t stride,const float *A,const float *B,
                 const float *x,const float *y,float *f,float *t,float *cols) {
    memset(t,0,s*sizeof(*t)); memset(cols,0,s*sizeof(*cols));
    for(size_t i=0;i<s;i++){
        float row=0, sum=0;
        for(size_t j=0;j<s;j++){
            float v=(A?A[i*stride+j]:0)+(B?B[j*stride+i]:0);
            float p=v*(x[2*j]+y[2*i]);
            row+=v; cols[j]+=v; sum+=p; t[j]+=p;
        }
        f[i]=sum-row*y[2*i];
    }
    for(size_t j=0;j<s;j++) t[j]-=cols[j]*x[2*j];
}
/* Upstream e922bf6c181bb0025560e58036aafc817cf1a327, Section 2 Example 2.1
 * (prop:two); Joint.forward_eval/backward_eval, Block.decode_eval,
 * TwoColumns.correct. Scratch/packing change storage, not the identity. */
size_t tm_paper_two_scratch_bytes(size_t n) {
    if(n<2 || n>16384 || n%2 || n>SIZE_MAX/n/sizeof(float)) return 0;
    size_t s=n/2;
    if(s>SIZE_MAX/7/sizeof(float)) return 0;
    return 7*s*sizeof(float);
}
int tm_paper_two_scratch(size_t n,const float *a,const float *x,float *c,
                         float *w,size_t bytes) {
    size_t need=tm_paper_two_scratch_bytes(n),s=n/2;
    if(!need || bytes<need || !span(w,need) || !valid(n,n,2,a,x,c) ||
       !separate(w,need,a,n*n*sizeof(float)) ||
       !separate(w,need,x,2*n*sizeof(float)) ||
       !separate(w,need,c,2*n*sizeof(float))) return -1;
    float *p=w,*q=p+s,*r=q+s,*t=r+s,*u=t+s,*v=u+s,*cols=v+s;
    for(size_t row=0;row<2;row++){
        const float *A=a+row*s*n,*B=A+s;
        pair(s,n,A,NULL,x,x+2*s+1,p,q,cols);
        pair(s,n,NULL,B,x+1,x+2*s,r,t,cols);
        pair(s,n,A,B,x+1,x+2*s+1,u,v,cols);
        for(size_t i=0;i<s;i++){
            c[2*(row*s+i)]=p[i]+t[i];
            c[2*(row*s+i)+1]=(u[i]-r[i])+(v[i]-q[i]);
        }
    }
    return 0;
}
int tm_paper_two(size_t n,const float *a,const float *x,float *c) {
    size_t bytes=tm_paper_two_scratch_bytes(n);
    if(!bytes || !valid(n,n,2,a,x,c)) return -1;
    float *w=malloc(bytes);
    if(!w) return -1;
    int status=tm_paper_two_scratch(n,a,x,c,w,bytes);
    free(w); return status;
}

struct tm_paper_plan { size_t n; float data[]; };
static size_t plan_bytes(size_t n) {
    if(!tm_paper_two_scratch_bytes(n)) return 0;
    size_t s=n/2;
    /* Six blocks, each s*s entries plus 2*s marginals. */
    if(s>SIZE_MAX/(s+2)/6/sizeof(float)) return 0;
    size_t bytes=6*s*(s+2)*sizeof(float);
    if(bytes>SIZE_MAX-sizeof(tm_paper_plan)) return 0;
    return sizeof(tm_paper_plan)+bytes;
}
tm_paper_plan *tm_paper_plan_create(size_t n,const float *a) {
    size_t bytes=plan_bytes(n);
    if(!bytes || !span(a,n*n*sizeof(float))) return NULL;
    tm_paper_plan *plan=malloc(bytes);
    if(!plan) return NULL;
    plan->n=n;
    size_t s=n/2,block=s*(s+2);
    for(size_t row=0;row<2;row++) for(size_t kind=0;kind<3;kind++) {
        float *d=plan->data+(3*row+kind)*block,*rows=d+s*s,*cols=rows+s;
        memset(cols,0,s*sizeof(float));
        for(size_t i=0;i<s;i++) {
            float sum=0;
            for(size_t j=0;j<s;j++) {
                float av=kind!=1 ? a[(row*s+i)*n+j] : 0;
                float bv=kind!=0 ? a[(row*s+j)*n+s+i] : 0;
                float v=av+bv;
                d[i*s+j]=v; sum+=v; cols[j]+=v;
            }
            rows[i]=sum;
        }
    }
    return plan;
}
void tm_paper_plan_destroy(tm_paper_plan *plan) { free(plan); }
size_t tm_paper_plan_bytes(const tm_paper_plan *plan) { return plan ? plan_bytes(plan->n) : 0; }
size_t tm_paper_plan_packed_bytes(const tm_paper_plan *plan) {
    return plan ? 6*(plan->n/2)*(plan->n/2)*sizeof(float) : 0;
}
size_t tm_paper_plan_marginal_bytes(const tm_paper_plan *plan) {
    return plan ? 6*plan->n*sizeof(float) : 0;
}
static void pair_packed(size_t s,const float *d,const float *x,const float *y,
                        float *f,float *t) {
    const float *rows=d+s*s,*cols=rows+s;
    memset(t,0,s*sizeof(float));
    for(size_t i=0;i<s;i++) {
        float sum=0;
        for(size_t j=0;j<s;j++) {
            float p=d[i*s+j]*(x[2*j]+y[2*i]);
            sum+=p; t[j]+=p;
        }
        f[i]=sum-rows[i]*y[2*i];
    }
    for(size_t j=0;j<s;j++) t[j]-=cols[j]*x[2*j];
}
static int valid_execution(const tm_paper_plan *plan,const float *x,const float *c,
                           const float *w,size_t bytes) {
    if(!plan) return 0;
    size_t pn=plan_bytes(plan->n),need=tm_paper_two_scratch_bytes(plan->n);
    size_t io=2*plan->n*sizeof(float);
    return pn && bytes>=need && span(x,io) && span(c,io) && span(w,need) &&
           separate(x,io,c,io) && separate(w,need,x,io) && separate(w,need,c,io) &&
           separate(plan,pn,x,io) && separate(plan,pn,c,io) && separate(plan,pn,w,need);
}
int tm_paper_plan_execute(const tm_paper_plan *plan,const float *x,float *c,
                          float *w,size_t bytes) {
    if(!valid_execution(plan,x,c,w,bytes)) return -1;
    size_t n=plan->n,s=n/2,block=s*(s+2);
    float *p=w,*q=p+s,*r=q+s,*t=r+s,*u=t+s,*v=u+s;
    for(size_t row=0;row<2;row++) {
        const float *d=plan->data+3*row*block;
        pair_packed(s,d,x,x+2*s+1,p,q);
        pair_packed(s,d+block,x+1,x+2*s,r,t);
        pair_packed(s,d+2*block,x+1,x+2*s+1,u,v);
        for(size_t i=0;i<s;i++) {
            c[2*(row*s+i)]=p[i]+t[i];
            c[2*(row*s+i)+1]=(u[i]-r[i])+(v[i]-q[i]);
        }
    }
    return 0;
}

#if TM_HAS_NEON
/* Upstream e922bf6c181bb0025560e58036aafc817cf1a327, Example 2.1 prop:two;
 * Joint.forward_eval/backward_eval. This changes only the evaluation order.
 * Four rows reuse one activation vector and one scratch load/store. Each
 * product is formed once, then added to both contractions (no duplicated
 * multiply/FMA). Forward sums reduce four lanes; transpose adds stay in row
 * order. Marginals retain the original plan's scalar accumulation order. */
static void pair_packed_neon(size_t s,const float *d,const float *x,const float *y,
                             float *f,float *t) {
    const float *rows=d+s*s,*cols=rows+s;
    memset(t,0,s*sizeof(*t));
    size_t i=0;
    for(;s-i>=4;i+=4) {
        float32x4_t sum0=vdupq_n_f32(0),sum1=sum0,sum2=sum0,sum3=sum0;
        float32x4_t y0=vdupq_n_f32(y[2*i]),y1=vdupq_n_f32(y[2*i+2]);
        float32x4_t y2=vdupq_n_f32(y[2*i+4]),y3=vdupq_n_f32(y[2*i+6]);
        size_t j=0;
        for(;s-j>=4;j+=4) {
            /* x is always in the first half of the full X[2*s,2].
             * The extra lane read for column 1 lies in its second half. */
            float32x4_t xv=vld2q_f32(x+2*j).val[0];
            float32x4_t p0=vmulq_f32(vld1q_f32(d+i*s+j),vaddq_f32(xv,y0));
            float32x4_t p1=vmulq_f32(vld1q_f32(d+(i+1)*s+j),vaddq_f32(xv,y1));
            float32x4_t p2=vmulq_f32(vld1q_f32(d+(i+2)*s+j),vaddq_f32(xv,y2));
            float32x4_t p3=vmulq_f32(vld1q_f32(d+(i+3)*s+j),vaddq_f32(xv,y3));
            sum0=vaddq_f32(sum0,p0); sum1=vaddq_f32(sum1,p1);
            sum2=vaddq_f32(sum2,p2); sum3=vaddq_f32(sum3,p3);
            float32x4_t tv=vaddq_f32(vld1q_f32(t+j),p0);
            tv=vaddq_f32(tv,p1); tv=vaddq_f32(tv,p2); tv=vaddq_f32(tv,p3);
            vst1q_f32(t+j,tv);
        }
        float sums[4]={vaddvq_f32(sum0),vaddvq_f32(sum1),vaddvq_f32(sum2),vaddvq_f32(sum3)};
        for(;j<s;j++) for(size_t r=0;r<4;r++) {
            float p=d[(i+r)*s+j]*(x[2*j]+y[2*(i+r)]);
            sums[r]+=p; t[j]+=p;
        }
        for(size_t r=0;r<4;r++) f[i+r]=sums[r]-rows[i+r]*y[2*(i+r)];
    }
    /* Up to three remaining rows; covers tiny sizes and all even-N tails. */
    for(;i<s;i++) {
        float sum=0;
        for(size_t j=0;j<s;j++) {
            float p=d[i*s+j]*(x[2*j]+y[2*i]);
            sum+=p; t[j]+=p;
        }
        f[i]=sum-rows[i]*y[2*i];
    }
    for(size_t j=0;j<s;j++) t[j]-=cols[j]*x[2*j];
}
#endif

int tm_paper_plan_execute_neon(const tm_paper_plan *plan,const float *x,float *c,
                               float *w,size_t bytes) {
#if TM_HAS_NEON
    if(!valid_execution(plan,x,c,w,bytes)) return -1;
    size_t n=plan->n,s=n/2,block=s*(s+2);
    float *p=w,*q=p+s,*r=q+s,*t=r+s,*u=t+s,*v=u+s;
    for(size_t row=0;row<2;row++) {
        const float *d=plan->data+3*row*block;
        pair_packed_neon(s,d,x,x+2*s+1,p,q);
        pair_packed_neon(s,d+block,x+1,x+2*s,r,t);
        pair_packed_neon(s,d+2*block,x+1,x+2*s+1,u,v);
        for(size_t i=0;i<s;i++) {
            c[2*(row*s+i)]=p[i]+t[i];
            c[2*(row*s+i)+1]=(u[i]-r[i])+(v[i]-q[i]);
        }
    }
    return 0;
#else
    return tm_paper_plan_execute(plan,x,c,w,bytes);
#endif
}
