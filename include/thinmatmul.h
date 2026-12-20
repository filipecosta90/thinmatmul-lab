#ifndef THINMATMUL_H
#define THINMATMUL_H
#include <stddef.h>
/* Row-major A[m,k], B[k,b], C[m,b]. Use positive dimensions,
 * live, disjoint, float-aligned buffers of at least the indicated lengths.
 * Void kernels leave output untouched on null pointers, invalid dimensions,
 * byte overflow or overlap. Accelerate dimensions must fit int (INT_MAX/2
 * for stride-2 GEMV). Only use live plans from this API. Paper routines
 * cap n at 16384 (1 GiB FP32 input weights). */
void tm_reference(size_t m,size_t k,size_t b,const float *a,const float *x,float *c);
void tm_blocked(size_t m,size_t k,size_t b,const float *a,const float *x,float *c);
/* Ordinary two-column dots: A[m,k], X[k,2], C[m,2]. No allocation.
 * NEON uses explicit FP32 lane reductions (different summation order), with
 * scalar tails and portable fallback. Availability reflects compiled ISA. */
void tm_fused_two(size_t m,size_t k,const float *a,const float *x,float *c);
int tm_neon_available(void);
void tm_neon_two(size_t m,size_t k,const float *a,const float *x,float *c);
#ifdef __APPLE__
void tm_accelerate(size_t m,size_t k,size_t b,const float *a,const float *x,float *c);
/* Two SGEMVs with input/output increment 2: no packing or allocation here. */
void tm_accelerate_two_gemv(size_t m,size_t k,const float *a,const float *x,float *c);
#endif
/* Section 2 two-column example. Even 2 <= n <= 16384. Scratch allocated internally.
 * Returns -1 on invalid shape or allocation failure. Not the general theorem.
 * Experimental FP32 circuit: cancellation and unequal scales can cause large
 * errors even for identity matrices. See tests/README.md and repro_paper2.c. */
int tm_paper_two(size_t n,const float *a,const float *x,float *c);
/* Zero bytes means invalid/overflowing shape. Scratch must be float-aligned,
 * disjoint from inputs/output, and scratch_bytes must cover the query. */
size_t tm_paper_two_scratch_bytes(size_t n);
int tm_paper_two_scratch(size_t n,const float *a,const float *x,float *c,
                         float *scratch,size_t scratch_bytes);
/* Experimental static-weight version of the SAME Section 2 example and FP32
 * limitations. Owns packed A, B^T, A+B^T and their marginals; input A may be
 * released after creation. Read-only plan can be shared with separate scratch.
 * No allocation during execution. Not a general-purpose library plan. */
typedef struct tm_paper_plan tm_paper_plan;
tm_paper_plan *tm_paper_plan_create(size_t n,const float *a);
void tm_paper_plan_destroy(tm_paper_plan *plan);
size_t tm_paper_plan_bytes(const tm_paper_plan *plan);
size_t tm_paper_plan_packed_bytes(const tm_paper_plan *plan);
size_t tm_paper_plan_marginal_bytes(const tm_paper_plan *plan);
int tm_paper_plan_execute(const tm_paper_plan *plan,const float *x,float *c,
                          float *scratch,size_t scratch_bytes);
/* Same packed plan, Example 2.1 and numerical limitations. AArch64 NEON
 * four-row panel shares activation loads and transpose scratch traffic.
 * Explicit FP32 lane reductions change summation order; no fast-math.
 * Handles all even sizes with scalar tails. Falls back to scalar execution
 * when tm_neon_available() is false. Same scratch query and ownership. */
int tm_paper_plan_execute_neon(const tm_paper_plan *plan,const float *x,float *c,
                               float *scratch,size_t scratch_bytes);
#endif
