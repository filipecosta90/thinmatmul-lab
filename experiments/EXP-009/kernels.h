/* EXP-009 kernels for Y = X @ W.T, X is B x K, W is N x K, Y is B x N.
 * All arrays are row-major FP32. Portable across macOS and Linux arm64.
 *
 * Families
 *   neon      EXP-006 NEON pair kernel generalized to B in {1,2,4,8}.
 *   mopa_t2   EXP-006 SME2 kernel generalized to B rows: FMOPA with W
 *             transposed inside ZA tiles 0-1, accumulators in tiles 2-3.
 *   mopa_pk   FMOPA from W packed once at setup, accumulators in all
 *             four tiles, no transposition in the timed call.
 *   fmla_za   SME2 multi-vector FMLA into the ZA array: 16-lane dot
 *             products along K, no transposition and no packing.
 *
 * neon, mopa_t2 and mopa_pk keep one ordered fused accumulator per output.
 * fmla_za keeps 16 lane accumulators per output and reduces them in a
 * fixed tree. Scalar models of both orders are at the end of this file.
 *
 * Every SME function may only be called after the caller has confirmed
 * FEAT_SME2. Each returns 0 without storing if the streaming vector
 * length is not 512 bits.
 */
#ifndef EXP009_KERNELS_H
#define EXP009_KERNELS_H

#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define E9_SME __attribute__((noinline, target("sme,sme2")))

/* ------------------------------------------------------------------ */
/* NEON                                                               */
/* ------------------------------------------------------------------ */

/* Same lookahead policy as EXP-006: each future 128-byte line of each W
 * row in the tile is hinted once per distance, spread over eight steps. */
static inline __attribute__((always_inline)) void
e9_neon_prefetch(const float *w, int n, int k, int d, int depth, int width,
                 int tile)
{
    int row = (k >> 2) & 7;
    int ahead = k + d >= depth;
    if (!ahead || n + 2 * tile <= width) {
        row += ahead ? tile - 1 : 0;
        for (int i = 0; i < tile; i += 8) {
            const float *p = w + (ptrdiff_t)(row + i) * depth + d;
            if (d == 96) {
                __builtin_prefetch(p, 0, 3);
            }
            else {
                __builtin_prefetch(p, 0, 1);
            }
        }
    }
}

static inline float32x4_t
e9_neon_canonical(float32x4_t y)
{
    uint32x4_t bits = vreinterpretq_u32_f32(y);
    uint32x4_t mag = vandq_u32(bits, vdupq_n_u32(0x7fffffffu));
    uint32x4_t nan_mask = vcgtq_u32(mag, vdupq_n_u32(0x7f800000u));
    return vreinterpretq_f32_u32(
        vbslq_u32(nan_mask, vdupq_n_u32(0x7fc00000u), bits));
}

/* B and T are compile-time constants at every call site. T % 4 == 0,
 * width % T == 0, depth % 4 == 0 and B * T / 4 <= 16. */
static inline __attribute__((always_inline)) void
e9_neon_core(const float *x, const float *w, float *restrict y, int depth,
             int width, int stride, const int B, const int T)
{
    for (int n = 0; n < width; n += T) {
        float32x4_t acc[8][6];
        for (int r = 0; r < B; r++) {
            for (int i = 0; i < T / 4; i++) {
                acc[r][i] = vdupq_n_f32(0);
            }
        }
#pragma clang loop unroll(disable)
        for (int k = 0; k < depth; k += 4) {
            float32x4_t xv[8];
#pragma clang loop unroll(full)
            for (int r = 0; r < B; r++) {
                xv[r] = vld1q_f32(x + (ptrdiff_t)r * depth + k);
            }
            const float *base = w + (ptrdiff_t)n * depth + k;
            e9_neon_prefetch(base, n, k, 96, depth, width, T);
            e9_neon_prefetch(base, n, k, 256, depth, width, T);
#pragma clang loop unroll(full)
            for (int i = 0; i < T / 4; i++) {
                const float *p = base + (ptrdiff_t)i * 4 * depth;
                float32x4_t t0 = vld1q_f32(p);
                float32x4_t t1 = vld1q_f32(p + depth);
                float32x4_t t2 = vld1q_f32(p + 2 * depth);
                float32x4_t t3 = vld1q_f32(p + 3 * depth);
                float32x4_t u0 = vzip1q_f32(t0, t2);
                float32x4_t u1 = vzip2q_f32(t0, t2);
                float32x4_t u2 = vzip1q_f32(t1, t3);
                float32x4_t u3 = vzip2q_f32(t1, t3);
                float32x4_t v0 = vzip1q_f32(u0, u2);
                float32x4_t v1 = vzip2q_f32(u0, u2);
                float32x4_t v2 = vzip1q_f32(u1, u3);
                float32x4_t v3 = vzip2q_f32(u1, u3);
#pragma clang loop unroll(full)
                for (int r = 0; r < B; r++) {
                    float32x4_t a = acc[r][i];
                    a = vfmaq_laneq_f32(a, v0, xv[r], 0);
                    a = vfmaq_laneq_f32(a, v1, xv[r], 1);
                    a = vfmaq_laneq_f32(a, v2, xv[r], 2);
                    a = vfmaq_laneq_f32(a, v3, xv[r], 3);
                    acc[r][i] = a;
                }
            }
        }
        for (int r = 0; r < B; r++) {
            for (int i = 0; i < T / 4; i++) {
                vst1q_f32(y + (ptrdiff_t)r * stride + n + 4 * i,
                          e9_neon_canonical(acc[r][i]));
            }
        }
    }
}

#define E9_NEON_DEF(B, T) \
    __attribute__((noinline)) static void \
    e9_neon_##B##_##T(const float *x, const float *w, float *restrict y, \
                      int depth, int width, int stride) \
    { \
        e9_neon_core(x, w, y, depth, width, stride, B, T); \
    }
E9_NEON_DEF(1, 24) E9_NEON_DEF(1, 16) E9_NEON_DEF(1, 8)
E9_NEON_DEF(2, 24) E9_NEON_DEF(2, 16) E9_NEON_DEF(2, 8)
E9_NEON_DEF(4, 16) E9_NEON_DEF(4, 8)
E9_NEON_DEF(8, 8)

/* Tiles: B <= 2 follows EXP-006 (24 rows, 16 at depth >= 2048). B = 4
 * and 8 shrink the tile so the accumulators still fit in registers.
 * These tile choices were not tuned on any machine. width % 8 == 0. */
static void
e9_neon(const float *x, const float *w, float *restrict y, int B, int depth,
        int width, int stride)
{
    int tile = B <= 2 ? (depth >= 2048 ? 16 : 24) : (B == 4 ? 16 : 8);
    int head = width / tile * tile;
    if (head) {
        switch (B * 100 + tile) {
        case 124: e9_neon_1_24(x, w, y, depth, head, stride); break;
        case 116: e9_neon_1_16(x, w, y, depth, head, stride); break;
        case 224: e9_neon_2_24(x, w, y, depth, head, stride); break;
        case 216: e9_neon_2_16(x, w, y, depth, head, stride); break;
        case 416: e9_neon_4_16(x, w, y, depth, head, stride); break;
        default: e9_neon_8_8(x, w, y, depth, head, stride); break;
        }
    }
    if (head < width) {
        const float *wr = w + (ptrdiff_t)head * depth;
        switch (B) {
        case 1: e9_neon_1_8(x, wr, y + head, depth, width - head, stride); break;
        case 2: e9_neon_2_8(x, wr, y + head, depth, width - head, stride); break;
        case 4: e9_neon_4_8(x, wr, y + head, depth, width - head, stride); break;
        default: e9_neon_8_8(x, wr, y + head, depth, width - head, stride); break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Setup helpers, ordinary C                                          */
/* ------------------------------------------------------------------ */

/* xt[k * B + r] = x[r * K + k]. One predicated load then yields the B
 * activations that share a k. Runs inside the timed call. */
static void
e9_pack_x(const float *x, int B, int k, float *restrict xt)
{
    for (int r = 0; r < B; r++) {
        for (int i = 0; i < k; i++) {
            xt[(ptrdiff_t)i * B + r] = x[(ptrdiff_t)r * k + i];
        }
    }
}

/* Panel p holds output columns 16p..16p+15 as K contiguous 16-vectors.
 * pk[(p * K + k) * 16 + i] = w[(16p + i) * K + k]. Setup, not timed. */
static void
e9_pack_w(const float *w, int n, int k, float *restrict pk)
{
    for (int p = 0; p < n / 16; p++) {
        for (int i = 0; i < 16; i++) {
            const float *row = w + (ptrdiff_t)(16 * p + i) * k;
            float *dst = pk + (ptrdiff_t)p * k * 16 + i;
            for (int t = 0; t < k; t++) {
                dst[(ptrdiff_t)t * 16] = row[t];
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* SME2                                                               */
/* ------------------------------------------------------------------ */

/* Streaming vector length in 32-bit lanes. First streaming entry. */
__arm_locally_streaming E9_SME static int
e9_sme_lanes(void)
{
    return (int)svcntw();
}

/* Transpose 16 W rows x 16 k into one tile, four rows per write. */
#define E9_LOAD_TILE(tile, base) \
    for (int row = 0; row < 16; row += 4) { \
        const float *a_ = (base) + (ptrdiff_t)row * k; \
        svwrite_hor_za32_f32_vg4(tile, row, svcreate4_f32( \
                svld1_f32(all, a_), svld1_f32(all, a_ + k), \
                svld1_f32(all, a_ + 2 * k), svld1_f32(all, a_ + 3 * k))); \
    }

/* EXP-006 formulation for B rows. ncols % 16 == 0, k % 16 == 0.
 * xt is X transposed by e9_pack_x, or X itself when B == 1. */
__arm_locally_streaming __arm_new("za") E9_SME static int
e9_sme_mopa_t2(const float *xt, const float *w, float *out, int B, int ncols,
               int k, int stride)
{
    if (svcntw() != 16) {
        return 0;
    }
    svbool_t all = svptrue_b32();
    svbool_t rows = svwhilelt_b32((uint32_t)0, (uint32_t)B);
    int col = 0;

    for (; col + 32 <= ncols; col += 32) {
        svzero_za();
        for (int t = 0; t < k; t += 16) {
            const float *base = w + (ptrdiff_t)col * k + t;
#pragma clang loop unroll(full)
            E9_LOAD_TILE(0, base)
#pragma clang loop unroll(full)
            E9_LOAD_TILE(1, base + (ptrdiff_t)16 * k)
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; j += 4) {
                svfloat32x4_t a = svread_ver_za32_f32_vg4(0, j);
                svfloat32x4_t b = svread_ver_za32_f32_vg4(1, j);
                const float *p = xt + (ptrdiff_t)(t + j) * B;
                svfloat32_t v0 = svld1_f32(rows, p);
                svmopa_za32_f32_m(2, rows, all, v0, svget4_f32(a, 0));
                svmopa_za32_f32_m(3, rows, all, v0, svget4_f32(b, 0));
                svfloat32_t v1 = svld1_f32(rows, p + B);
                svmopa_za32_f32_m(2, rows, all, v1, svget4_f32(a, 1));
                svmopa_za32_f32_m(3, rows, all, v1, svget4_f32(b, 1));
                svfloat32_t v2 = svld1_f32(rows, p + 2 * B);
                svmopa_za32_f32_m(2, rows, all, v2, svget4_f32(a, 2));
                svmopa_za32_f32_m(3, rows, all, v2, svget4_f32(b, 2));
                svfloat32_t v3 = svld1_f32(rows, p + 3 * B);
                svmopa_za32_f32_m(2, rows, all, v3, svget4_f32(a, 3));
                svmopa_za32_f32_m(3, rows, all, v3, svget4_f32(b, 3));
            }
        }
        for (int r = 0; r < B; r++) {
            float *o = out + (ptrdiff_t)r * stride + col;
            svst1_hor_za32(2, r, all, o);
            svst1_hor_za32(3, r, all, o + 16);
        }
    }
    if (col < ncols) {
        /* One trailing 16-column panel. */
        svzero_za();
        for (int t = 0; t < k; t += 16) {
            const float *base = w + (ptrdiff_t)col * k + t;
#pragma clang loop unroll(full)
            E9_LOAD_TILE(0, base)
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; j += 4) {
                svfloat32x4_t a = svread_ver_za32_f32_vg4(0, j);
                const float *p = xt + (ptrdiff_t)(t + j) * B;
                svmopa_za32_f32_m(2, rows, all, svld1_f32(rows, p),
                                  svget4_f32(a, 0));
                svmopa_za32_f32_m(2, rows, all, svld1_f32(rows, p + B),
                                  svget4_f32(a, 1));
                svmopa_za32_f32_m(2, rows, all, svld1_f32(rows, p + 2 * B),
                                  svget4_f32(a, 2));
                svmopa_za32_f32_m(2, rows, all, svld1_f32(rows, p + 3 * B),
                                  svget4_f32(a, 3));
            }
        }
        for (int r = 0; r < B; r++) {
            svst1_hor_za32(2, r, all, out + (ptrdiff_t)r * stride + col);
        }
    }
    return 1;
}

/* FMOPA from prepacked panels. pk points at the panel of column 0. */
__arm_locally_streaming __arm_new("za") E9_SME static int
e9_sme_mopa_pk(const float *xt, const float *pk, float *out, int B, int ncols,
               int k, int stride)
{
    if (svcntw() != 16) {
        return 0;
    }
    svbool_t all = svptrue_b32();
    svbool_t rows = svwhilelt_b32((uint32_t)0, (uint32_t)B);
    ptrdiff_t panel = (ptrdiff_t)k * 16;
    int col = 0;

    for (; col + 64 <= ncols; col += 64) {
        const float *p0 = pk + (ptrdiff_t)(col / 16) * panel;
        const float *p1 = p0 + panel, *p2 = p1 + panel, *p3 = p2 + panel;
        svzero_za();
#pragma clang loop unroll_count(4)
        for (int t = 0; t < k; t++) {
            svfloat32_t v = svld1_f32(rows, xt + (ptrdiff_t)t * B);
            ptrdiff_t o = (ptrdiff_t)t * 16;
            svmopa_za32_f32_m(0, rows, all, v, svld1_f32(all, p0 + o));
            svmopa_za32_f32_m(1, rows, all, v, svld1_f32(all, p1 + o));
            svmopa_za32_f32_m(2, rows, all, v, svld1_f32(all, p2 + o));
            svmopa_za32_f32_m(3, rows, all, v, svld1_f32(all, p3 + o));
        }
        for (int r = 0; r < B; r++) {
            float *o = out + (ptrdiff_t)r * stride + col;
            svst1_hor_za32(0, r, all, o);
            svst1_hor_za32(1, r, all, o + 16);
            svst1_hor_za32(2, r, all, o + 32);
            svst1_hor_za32(3, r, all, o + 48);
        }
    }
    for (; col < ncols; col += 16) {
        const float *p0 = pk + (ptrdiff_t)(col / 16) * panel;
        svzero_za();
#pragma clang loop unroll_count(4)
        for (int t = 0; t < k; t++) {
            svfloat32_t v = svld1_f32(rows, xt + (ptrdiff_t)t * B);
            svmopa_za32_f32_m(0, rows, all, v,
                              svld1_f32(all, p0 + (ptrdiff_t)t * 16));
        }
        for (int r = 0; r < B; r++) {
            svst1_hor_za32(0, r, all, out + (ptrdiff_t)r * stride + col);
        }
    }
    return 1;
}

/* Lane sums of the 16 horizontal slices of one tile: add its 16 vertical
 * slices. Lane i of the result is the sum of horizontal slice i. */
#define E9_REDUCE_TILE(tile, dst) \
    do { \
        svfloat32x4_t c0_ = svread_ver_za32_f32_vg4(tile, 0); \
        svfloat32x4_t c1_ = svread_ver_za32_f32_vg4(tile, 4); \
        svfloat32x4_t c2_ = svread_ver_za32_f32_vg4(tile, 8); \
        svfloat32x4_t c3_ = svread_ver_za32_f32_vg4(tile, 12); \
        svfloat32_t g0_ = svadd_f32_x(all, \
            svadd_f32_x(all, svget4_f32(c0_, 0), svget4_f32(c0_, 1)), \
            svadd_f32_x(all, svget4_f32(c0_, 2), svget4_f32(c0_, 3))); \
        svfloat32_t g1_ = svadd_f32_x(all, \
            svadd_f32_x(all, svget4_f32(c1_, 0), svget4_f32(c1_, 1)), \
            svadd_f32_x(all, svget4_f32(c1_, 2), svget4_f32(c1_, 3))); \
        svfloat32_t g2_ = svadd_f32_x(all, \
            svadd_f32_x(all, svget4_f32(c2_, 0), svget4_f32(c2_, 1)), \
            svadd_f32_x(all, svget4_f32(c2_, 2), svget4_f32(c2_, 3))); \
        svfloat32_t g3_ = svadd_f32_x(all, \
            svadd_f32_x(all, svget4_f32(c3_, 0), svget4_f32(c3_, 1)), \
            svadd_f32_x(all, svget4_f32(c3_, 2), svget4_f32(c3_, 3))); \
        svst1_f32(all, (dst), svadd_f32_x(all, \
            svadd_f32_x(all, g0_, g1_), svadd_f32_x(all, g2_, g3_))); \
    } while (0)

static inline int
e9_fmla_groups(int B)
{
    return B == 1 ? 8 : 16 / B;
}

/* SME2 multi-vector FMLA. Slice s = r * G + g of the ZA array holds, in
 * its four vgx4 vectors, the 16-lane partial dot products of X row r
 * with W rows col + 4g .. col + 4g + 3. ZA array vector v = s + 16 i is
 * horizontal slice v / 4 of tile v % 4. x is the unmodified X. */
__arm_locally_streaming __arm_new("za") E9_SME static int
e9_sme_fmla_za(const float *x, const float *w, float *out, int B, int ncols,
               int k, int stride)
{
    if (svcntw() != 16) {
        return 0;
    }
    svbool_t all = svptrue_b32();
    int G = e9_fmla_groups(B);

    for (int col = 0; col < ncols; col += 4 * G) {
        int gc = (ncols - col) / 4 < G ? (ncols - col) / 4 : G;
        float red[4][16];

        svzero_za();
        for (int t = 0; t < k; t += 16) {
            for (int g = 0; g < gc; g++) {
                const float *p = w + (ptrdiff_t)(col + 4 * g) * k + t;
                svfloat32x4_t wv = svcreate4_f32(
                    svld1_f32(all, p), svld1_f32(all, p + k),
                    svld1_f32(all, p + 2 * k), svld1_f32(all, p + 3 * k));
                for (int r = 0; r < B; r++) {
                    svmla_single_za32_f32_vg1x4(
                        (uint32_t)(r * G + g), wv,
                        svld1_f32(all, x + (ptrdiff_t)r * k + t));
                }
            }
        }
        E9_REDUCE_TILE(0, red[0]);
        E9_REDUCE_TILE(1, red[1]);
        E9_REDUCE_TILE(2, red[2]);
        E9_REDUCE_TILE(3, red[3]);
        for (int r = 0; r < B; r++) {
            for (int g = 0; g < gc; g++) {
                int s = r * G + g;
                float *o = out + (ptrdiff_t)r * stride + col + 4 * g;
                for (int i = 0; i < 4; i++) {
                    o[i] = red[s & 3][(s >> 2) + 4 * i];
                }
            }
        }
    }
    return 1;
}

/* Streaming entry and exit in isolation. The empty asm statement keeps
 * each body from being folded away. */
__attribute__((noinline)) static uint64_t
e9_call_plain(uint64_t v)
{
    __asm__ volatile("");
    return v + 1;
}

__arm_locally_streaming E9_SME static uint64_t
e9_call_sm(uint64_t v)
{
    __asm__ volatile("");
    return v + 1;
}

__arm_new("za") E9_SME static uint64_t
e9_call_za(uint64_t v)
{
    svzero_za();
    return v + 1;
}

__arm_locally_streaming __arm_new("za") E9_SME static uint64_t
e9_call_sm_za(uint64_t v)
{
    svzero_za();
    return v + 1;
}

/* Small NEON workload used to expose a penalty after streaming exit. */
__attribute__((noinline)) static float
e9_dot256(const float *a, const float *b)
{
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    /* Keep the call from being hoisted out of the timing loop. */
    __asm__ volatile("" : : "r"(a), "r"(b) : "memory");
    for (int i = 0; i < 256; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

/* ------------------------------------------------------------------ */
/* Scalar models of the two accumulation orders                       */
/* ------------------------------------------------------------------ */

/* neon, mopa_t2, mopa_pk: one fused accumulator in increasing k. */
static float
e9_model_ordered(const float *x, const float *w, int k)
{
    float acc = 0.0f;
    for (int i = 0; i < k; i++) {
        acc = fmaf(x[i], w[i], acc);
    }
    return acc;
}

/* fmla_za: lane l accumulates k = l mod 16, then the E9_REDUCE_TILE tree. */
static float
e9_model_lanes16(const float *x, const float *w, int k)
{
    float l[16] = {0};
    for (int i = 0; i < k; i += 16) {
        for (int j = 0; j < 16; j++) {
            l[j] = fmaf(w[i + j], x[i + j], l[j]);
        }
    }
    float g0 = (l[0] + l[1]) + (l[2] + l[3]);
    float g1 = (l[4] + l[5]) + (l[6] + l[7]);
    float g2 = (l[8] + l[9]) + (l[10] + l[11]);
    float g3 = (l[12] + l[13]) + (l[14] + l[15]);
    return (g0 + g1) + (g2 + g3);
}

#endif
