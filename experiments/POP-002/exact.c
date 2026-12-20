/* POP-002, included only in a temporary copy of src/thinmatmul.c.
 * Section 2 Example 2.1, upstream e922bf6c181bb0025560e58036aafc817cf1a327.
 * A digit at index i has weight 2^(23*i), in units of 2^-149 for inputs
 * and 2^-298 for products. The host must use IEEE binary32 interchange bits.
 */
_Static_assert(sizeof(float)==sizeof(uint32_t) && FLT_RADIX==2 &&
               FLT_MANT_DIG==24 && FLT_MAX_EXP==128 && FLT_MIN_EXP==-125,
               "requires binary32");
enum { HALF=384, DIGITS=13, BINS=25, RADIX=1<<23 };
typedef struct { int bin; int64_t value; } term;
typedef struct { int count; term terms[4]; } sparse;
typedef struct { int64_t d[DIGITS]; } marginal;
typedef struct { int64_t d[BINS]; } product;

/* Append a finite number. Two appended numbers encode their exact sum,
 * even when their occupied digit indices coincide. */
static void append(sparse *v, float x) {
    uint32_t bits;
    memcpy(&bits,&x,sizeof(bits));
    unsigned exp=(bits>>23)&255u;
    uint64_t sig=(bits & (RADIX-1)) | (exp ? RADIX : 0);
    int sign=(bits>>31) ? -1 : 1;
    unsigned shift=exp ? exp-1 : 0;
    sig <<= shift%23;
    for(int k=(int)(shift/23);sig;k++,sig>>=23) {
        int64_t digit=(int64_t)(sig & (RADIX-1));
        if(digit) v->terms[v->count++]=(term){k, sign*digit};
    }
}

static void correct(product *out,const marginal *m,const sparse *x) {
    for(int k=0;k<x->count;k++){
        term a=x->terms[k];
        for(int j=0;j<DIGITS;j++) out->d[j+a.bin]-=m->d[j]*a.value;
    }
}

static void contract(size_t s,size_t stride,const float *a,const float *b,
                     const float *x,const float *y,product *f,product *t,marginal *cols) {
    memset(f,0,s*sizeof(*f));
    memset(t,0,s*sizeof(*t));
    memset(cols,0,s*sizeof(*cols));
    for(size_t i=0;i<s;i++){
        marginal row={{0}};
        sparse yi={0};
        append(&yi,y[2*i]);
        for(size_t j=0;j<s;j++){
            sparse w={0},z=yi;
            if(a) append(&w,a[i*stride+j]);
            if(b) append(&w,b[j*stride+i]);
            append(&z,x[2*j]);
            for(int u=0;u<w.count;u++){
                term v=w.terms[u];
                row.d[v.bin]+=v.value;
                cols[j].d[v.bin]+=v.value;
                for(int h=0;h<z.count;h++){
                    term q=z.terms[h];
                    int bin=v.bin+q.bin;
                    int64_t shared=v.value*q.value;
                    f[i].d[bin]+=shared;
                    t[j].d[bin]+=shared;
                }
            }
        }
        correct(f+i,&row,&yi);
    }
    for(size_t j=0;j<s;j++){
        sparse xj={0};
        append(&xj,x[2*j]);
        correct(t+j,cols+j,&xj);
    }
}

/* Floor carries, including negative values. After normalization the sign
 * is in the top bin. Negate and normalize again for negative magnitudes. */
static void carry(product *v) {
    for(int i=0;i<BINS-1;i++){
        int64_t q=v->d[i]/RADIX, rem=v->d[i]%RADIX;
        if(rem<0) { rem+=RADIX; q--; }
        v->d[i]=rem;
        v->d[i+1]+=q;
    }
}
static uint32_t bit_at(const product *v,int bit) {
    return (uint32_t)((v->d[bit/23]>>(bit%23))&1);
}
static uint32_t rounded(product *v) {
    carry(v);
    uint32_t sign=0;
    if(v->d[BINS-1]<0){
        sign=UINT32_C(1)<<31;
        for(int i=0;i<BINS;i++) v->d[i]=-v->d[i];
        carry(v);
    }
    int top=BINS*23-1;
    while(top>=0 && !bit_at(v,top)) top--;
    if(top<0) return 0;
    if(top>425) return sign|0x7f800000u;
    /* Normal exponent = top - 298. Minimum retained bit is -149. */
    int cut=top>172 ? top-23 : 149;
    uint32_t mantissa=0;
    for(int i=top;i>=cut;i--) mantissa=2*mantissa+bit_at(v,i);
    int sticky=0;
    for(int i=0;i<cut-1;i++) if(bit_at(v,i)) { sticky=1; break; }
    mantissa+=bit_at(v,cut-1) && (sticky || (mantissa&1));
    /* Adding the implicit bit also carries across subnormal and overflow ties. */
    return sign | (((uint32_t)(cut-149)<<23)+mantissa);
}

static int exact_two(size_t n,const float *a,const float *x,float *c) {
    if(n>2*HALF) return -1;
    for(size_t i=0;i<n*n;i++) if(!isfinite(a[i])) return -1;
    for(size_t i=0;i<2*n;i++) if(!isfinite(x[i])) return -1;
    /* Fixed per-thread experiment workspace avoids large thread stack frames.
     * This routine is synchronous and must not be reentered on the same thread. */
    static _Thread_local product f[HALF],t[HALF],left[HALF],right[HALF];
    static _Thread_local marginal cols[HALF];
    size_t s=n/2;
    for(size_t block=0;block<2;block++){
        const float *a0=a+block*s*n,*b=a0+s;
        contract(s,n,a0,NULL,x,x+2*s+1,f,t,cols);
        memcpy(left,f,s*sizeof(*left));
        memcpy(right,t,s*sizeof(*right));
        contract(s,n,NULL,b,x+1,x+2*s,f,t,cols);
        for(size_t i=0;i<s;i++) for(int k=0;k<BINS;k++){
            left[i].d[k]+=t[i].d[k];
            right[i].d[k]+=f[i].d[k];
        }
        contract(s,n,a0,b,x+1,x+2*s+1,f,t,cols);
        for(size_t i=0;i<s;i++){
            for(int k=0;k<BINS;k++)
                right[i].d[k]=f[i].d[k]+t[i].d[k]-right[i].d[k];
            uint32_t pair_bits[]={rounded(left+i),rounded(right+i)};
            float values[2];
            memcpy(values,pair_bits,sizeof(values));
            c[2*(block*s+i)]=values[0];
            c[2*(block*s+i)+1]=values[1];
        }
    }
    return 0;
}
