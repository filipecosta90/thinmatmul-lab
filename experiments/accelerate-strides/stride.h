#ifndef TM_BENCH_STRIDE_H
#define TM_BENCH_STRIDE_H
#include <stddef.h>

enum { PACK_X=1, PACK_Y=2, PACK_BOTH=3 };
/* Apple Silicon benchmark only. Inputs W[M,K], X[K,2], Y[M,2] are
 * interleaved FP32, contiguous, naturally aligned and pairwise disjoint.
 * Scratch capacity in bytes. The required prefix must be disjoint from
 * all arrays. The wrapper performs no heap allocation.
 * 1..768 rows/columns. A zero query means unsupported. The caller owns
 * valid storage for all declared extents. Returns -1 on invalid arguments. */
size_t stride_bytes(size_t m,size_t k,unsigned flags);
int stride_two(size_t m,size_t k,const float *w,const float *x,float *y,
               float *scratch,size_t bytes,unsigned flags);
#endif
