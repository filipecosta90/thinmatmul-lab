/* EXP-007 experimental thin GEMM. Not part of the active library.
 *
 * Y[B,N] = X[B,K] @ W[N,K]^T, all row-major FP32, unit leading dimensions
 * given explicitly. Buffers must not overlap. Any B >= 1 is accepted; B is
 * decomposed into groups of 8, 4, 2 and 1 rows of X, so only B in {1,2,4,8}
 * streams W once. */
#ifndef EXP007_THIN_NEON_H
#define EXP007_THIN_NEON_H
#include <stddef.h>

/* Software prefetch policies, compared by the tuning pilot: none, next row
 * block, and next row block capped at 1 KB or 4 KB ahead. */
enum { E7_VARIANTS = 4 };
const char *e7_variant_name(int variant);

/* Single thread. */
void e7_thin_gemm(int variant, size_t b, size_t n, size_t k, const float *x,
                  size_t ldx, const float *w, size_t ldw, float *y, size_t ldy);

/* Persistent pool. Workers are created once and normally sleep on a
 * condition variable. e7_pool_mode(1) makes them spin for work until
 * e7_pool_mode(0); both calls return only after every worker has changed
 * state. A spinning pool occupies threads - 1 cores. */
int e7_pool_start(int threads); /* 0 selects the performance-core count */
int e7_pool_threads(void);
void e7_pool_mode(int spin);
void e7_pool_stop(void);
void e7_thin_gemm_mt(int variant, size_t b, size_t n, size_t k, const float *x,
                     size_t ldx, const float *w, size_t ldw, float *y, size_t ldy);
#endif
