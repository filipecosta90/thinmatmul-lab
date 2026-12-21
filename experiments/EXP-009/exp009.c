/* EXP-009 harness. Thin FP32 matmul Y = X @ W.T on Apple Silicon.
 *
 * For every shape and row count: an exact-integer check and an FP64
 * oracle check of every variant, then interleaved timing against
 * Accelerate with an A/A slot. Any correctness failure exits nonzero
 * before the report is written. See README.md for the protocol.
 *
 * macOS: baselines are cblas_sgemm and cblas_sgemv from Accelerate.
 * Linux arm64 (emulation only): a plain C loop stands in for Accelerate
 * and timing is disabled.
 */
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <sys/sysctl.h>
#else
#define _GNU_SOURCE
#include <sys/auxv.h>
#endif
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "kernels.h"

#if defined(__APPLE__) && defined(EXP009_WITH_EXP006)
/* The published EXP-006 kernel, extracted unchanged from dual.patch. */
typedef int npy_bool;
typedef float npy_float;
#define NPY_FALSE 0
#define NPY_TRUE 1
static int npy_blas_supports_fpe(void) { return 0; }
#include "matmul_sme2.h"
#define HAVE_EXP006 1
#else
#define HAVE_EXP006 0
#endif

enum { MAX_B = 8, MAX_SETS = 8, MAX_VARIANTS = 24, MAX_ROUNDS = 64,
       CANARY = 16 };

enum family { F_SGEMM, F_SGEMM_AA, F_SGEMV, F_NEON, F_NEON_AFTER_SM,
              F_MOPA_T2, F_MOPA_PK, F_FMLA, F_EXP006 };

typedef struct {
    char name[24];
    enum family family;
    int frac8;                    /* SME2 share of the columns, in eighths */
} variant;

typedef struct {
    int B, K, N, nsets;
    float *x[MAX_SETS], *w[MAX_SETS], *pk[MAX_SETS];
    float *xt;                    /* K * MAX_B scratch for e9_pack_x */
} ctx;

static variant variants[MAX_VARIANTS];
static int nvariants;
static int sme2_ok;               /* SME2 kernels may be entered */
static int sme2_sysctl, sme_sysctl, svl_lanes;
static const char *decline_reason = "none";
static double first_entry_ns = -1;
static volatile float sink;

/* ------------------------------------------------------------------ */

static uint64_t
now_ns(void)
{
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}

static uint64_t
cpu_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static void
die(const char *message)
{
    fprintf(stderr, "EXP-009 FAILED: %s\n", message);
    exit(10);
}

static void *
alloc_floats(size_t count)
{
    void *p = NULL;
    if (posix_memalign(&p, 128, (count * sizeof(float) + 127) / 128 * 128)) {
        die("allocation");
    }
    return p;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15u;

static uint64_t
rng_next(void)
{
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

static void
fill(float *p, size_t count, int integers)
{
    for (size_t i = 0; i < count; i++) {
        uint64_t r = rng_next();
        if (integers) {
            p[i] = (float)((int)(r % 17) - 8);
        }
        else {
            p[i] = (float)((double)(r >> 11) * (2.0 / 9007199254740992.0) - 1.0);
        }
    }
}

static int
cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double
median(const double *v, int n)
{
    double tmp[MAX_ROUNDS];
    memcpy(tmp, v, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    return n % 2 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static double
rank(const double *v, int n, double q)
{
    double tmp[MAX_ROUNDS];
    memcpy(tmp, v, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    int i = (int)(q * n + 0.999999) - 1;       /* nearest rank */
    return tmp[i < 0 ? 0 : (i >= n ? n - 1 : i)];
}

/* ------------------------------------------------------------------ */
/* Detection                                                          */
/* ------------------------------------------------------------------ */

#ifdef __APPLE__
static int
sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0 ||
            size != sizeof(value)) {
        return 0;
    }
    return value;
}
#endif

static void
detect(int force_fallback)
{
#ifdef __APPLE__
    sme_sysctl = sysctl_int("hw.optional.arm.FEAT_SME") == 1;
    sme2_sysctl = sysctl_int("hw.optional.arm.FEAT_SME2") == 1;
#else
    unsigned long caps = getauxval(AT_HWCAP2);
    sme_sysctl = (caps >> 23) & 1;
    sme2_sysctl = (caps >> 37) & 1;
#endif
    if (!sme2_sysctl) {
        decline_reason = "FEAT_SME2 not reported";
        return;
    }
    if (force_fallback) {
        decline_reason = "fallback forced by request";
        return;
    }
    /* Only now is it legal to execute an SME instruction. */
    uint64_t t0 = now_ns();
    svl_lanes = e9_sme_lanes();
    first_entry_ns = (double)(now_ns() - t0);
    if (svl_lanes != 16) {
        decline_reason = "streaming vector length is not 512 bits";
        return;
    }
    sme2_ok = 1;
}

/* ------------------------------------------------------------------ */
/* Variants                                                           */
/* ------------------------------------------------------------------ */

static void
add_variant(const char *name, enum family family, int frac8)
{
    variant *v = &variants[nvariants++];
    snprintf(v->name, sizeof(v->name), "%s", name);
    v->family = family;
    v->frac8 = frac8;
}

static void
build_variants(void)
{
    static const int fracs[] = {1, 2, 3, 4, 8};
    static const char *const names[] = {"1/8", "1/4", "3/8", "1/2", "1"};
    char name[24];

    add_variant("acc_sgemm", F_SGEMM, 0);
    add_variant("acc_sgemm_aa", F_SGEMM_AA, 0);
    add_variant("acc_sgemv", F_SGEMV, 0);
    add_variant("neon", F_NEON, 0);
    add_variant("neon_after_sm", F_NEON_AFTER_SM, 0);
    for (int f = 0; f < 3; f++) {
        static const enum family fam[] = {F_MOPA_T2, F_MOPA_PK, F_FMLA};
        static const char *const base[] = {"mopa_t2", "mopa_pk", "fmla_za"};
        for (int i = 0; i < 5; i++) {
            snprintf(name, sizeof(name), "%s@%s", base[f], names[i]);
            add_variant(name, fam[f], fracs[i]);
        }
    }
    add_variant("exp006_ref", F_EXP006, 2);
}

static const char *
family_name(enum family f)
{
    switch (f) {
    case F_SGEMM: case F_SGEMM_AA: case F_SGEMV: return "accelerate";
    case F_NEON: case F_NEON_AFTER_SM: return "neon";
    case F_MOPA_T2: return "mopa_t2";
    case F_MOPA_PK: return "mopa_pk";
    case F_FMLA: return "fmla_za";
    default: return "exp006";
    }
}

#ifndef __APPLE__
static void
plain_rows(const float *x, const float *w, float *y, int B, int N, int K)
{
    for (int r = 0; r < B; r++) {
        for (int j = 0; j < N; j++) {
            float acc = 0;
            for (int i = 0; i < K; i++) {
                acc += x[(ptrdiff_t)r * K + i] * w[(ptrdiff_t)j * K + i];
            }
            y[(ptrdiff_t)r * N + j] = acc;
        }
    }
}
#endif

/* Returns 1 if the variant computed all of y, 0 if it declined. A
 * declining variant must not store anything. */
static int
run_variant(const variant *v, const ctx *c, int set, float *y)
{
    const float *x = c->x[set], *w = c->w[set];
    int B = c->B, K = c->K, N = c->N;

    switch (v->family) {
    case F_SGEMM:
    case F_SGEMM_AA:
#ifdef __APPLE__
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, N, K, 1, x, K,
                    w, K, 0, y, N);
#else
        plain_rows(x, w, y, B, N, K);
#endif
        return 1;
    case F_SGEMV:
#ifdef __APPLE__
        for (int r = 0; r < B; r++) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, N, K, 1, w, K,
                        x + (ptrdiff_t)r * K, 1, 0, y + (ptrdiff_t)r * N, 1);
        }
#else
        plain_rows(x, w, y, B, N, K);
#endif
        return 1;
    case F_NEON:
        e9_neon(x, w, y, B, K, N, N);
        return 1;
    case F_NEON_AFTER_SM:
        if (!sme2_ok) {
            return 0;
        }
        sink = (float)e9_call_sm(1);
        e9_neon(x, w, y, B, K, N, N);
        return 1;
    case F_MOPA_T2:
    case F_MOPA_PK:
    case F_FMLA: {
        if (!sme2_ok) {
            return 0;
        }
        int split = N * v->frac8 / 8, ran;
        if (v->family == F_FMLA) {
            ran = e9_sme_fmla_za(x, w, y, B, split, K, N);
        }
        else {
            const float *xt = x;
            if (B > 1) {
                e9_pack_x(x, B, K, c->xt);
                xt = c->xt;
            }
            ran = v->family == F_MOPA_T2
                ? e9_sme_mopa_t2(xt, w, y, B, split, K, N)
                : e9_sme_mopa_pk(xt, c->pk[set], y, B, split, K, N);
        }
        if (!ran) {
            return 0;
        }
        if (split < N) {
            e9_neon(x, w + (ptrdiff_t)split * K, y + split, B, K, N - split, N);
        }
        return 1;
    }
    case F_EXP006:
#if HAVE_EXP006
        if (sme2_ok && B == 2 && K >= 256 && K <= 2048 && K % 256 == 0 &&
                N >= 256 && N <= 2048 && N % 128 == 0) {
            return try_small_sgemm(x, w, y, N, K);
        }
#endif
        return 0;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Correctness gate                                                   */
/* ------------------------------------------------------------------ */

typedef struct {
    long checks, declined, model_checked, model_mismatch;
    double max_scaled, max_rel;
} gate_stats;

typedef struct {
    int ran, model;               /* model: 1 match, 0 mismatch, -1 none */
    double max_scaled, max_rel;
} gate_result;

static gate_stats gstats;
static float *ybuf;               /* MAX_B * maxN + 2 * CANARY */
static float *exp_int, *exp_ord, *exp_l16;
static double *exp_ref, *exp_scale;

static void
fail_at(const variant *v, const ctx *c, const char *what, int set, int r,
        int j, double got, double want)
{
    fprintf(stderr,
            "EXP-009 FAILED: %s, variant %s, K=%d N=%d B=%d set=%d, "
            "row %d column %d: got %.9g, expected %.9g\n",
            what, v->name, c->K, c->N, c->B, set, r, j, got, want);
    exit(10);
}

static void
expect_exact(const ctx *c, int set)
{
    for (int r = 0; r < c->B; r++) {
        const float *x = c->x[set] + (ptrdiff_t)r * c->K;
        for (int j = 0; j < c->N; j++) {
            const float *w = c->w[set] + (ptrdiff_t)j * c->K;
            int64_t acc = 0;
            for (int i = 0; i < c->K; i++) {
                acc += (int64_t)x[i] * (int64_t)w[i];
            }
            exp_int[(ptrdiff_t)r * c->N + j] = (float)acc;
        }
    }
}

static void
expect_float(const ctx *c, int set)
{
    for (int r = 0; r < c->B; r++) {
        const float *x = c->x[set] + (ptrdiff_t)r * c->K;
        for (int j = 0; j < c->N; j++) {
            const float *w = c->w[set] + (ptrdiff_t)j * c->K;
            double acc = 0, scale = 0;
            for (int i = 0; i < c->K; i++) {
                double p = (double)x[i] * (double)w[i];
                acc += p;
                scale += fabs(p);
            }
            ptrdiff_t o = (ptrdiff_t)r * c->N + j;
            exp_ref[o] = acc;
            exp_scale[o] = scale;
            exp_ord[o] = e9_model_ordered(x, w, c->K);
            exp_l16[o] = e9_model_lanes16(x, w, c->K);
        }
    }
}

/* Runs one variant once and checks canaries, the untouched sentinel on
 * decline, and the result. integers: exact equality with the int64 dot
 * products. Otherwise the FP64 bound K * eps * sum|x w| and, where one
 * exists, the bitwise scalar model. */
static gate_result
gate_variant(const variant *v, const ctx *c, int set, int integers)
{
    gate_result g = {0, -1, 0, 0};
    int B = c->B, N = c->N;
    size_t total = (size_t)B * N + 2 * CANARY;
    float *y = ybuf + CANARY;

    for (size_t i = 0; i < total; i++) {
        ybuf[i] = 77.0f;
    }
    g.ran = run_variant(v, c, set, y);
    for (int i = 0; i < CANARY; i++) {
        if (ybuf[i] != 77.0f || y[(size_t)B * N + i] != 77.0f) {
            fail_at(v, c, "canary overwritten", set, -1, i, 0, 77);
        }
    }
    if (!g.ran) {
        for (size_t i = 0; i < (size_t)B * N; i++) {
            if (y[i] != 77.0f) {
                fail_at(v, c, "store on declined call", set,
                        (int)(i / (size_t)N), (int)(i % (size_t)N), y[i], 77);
            }
        }
        gstats.declined++;
        return g;
    }
    gstats.checks++;
    int split = N * v->frac8 / 8;
    int has_model = v->family >= F_NEON && !integers;
    int mismatch = 0;
    for (int r = 0; r < B; r++) {
        for (int j = 0; j < N; j++) {
            ptrdiff_t o = (ptrdiff_t)r * N + j;
            if (integers) {
                if (!(y[o] == exp_int[o])) {
                    fail_at(v, c, "exact integer product", set, r, j, y[o],
                            exp_int[o]);
                }
                continue;
            }
            double err = fabs((double)y[o] - exp_ref[o]);
            double bound = c->K * (double)FLT_EPSILON * exp_scale[o];
            if (!(err <= bound)) {
                fail_at(v, c, "FP64 oracle bound", set, r, j, y[o],
                        exp_ref[o]);
            }
            double scaled = exp_scale[o] > 0 ? err / exp_scale[o] : 0;
            double rel = exp_ref[o] != 0 ? err / fabs(exp_ref[o]) : 0;
            g.max_scaled = scaled > g.max_scaled ? scaled : g.max_scaled;
            g.max_rel = rel > g.max_rel ? rel : g.max_rel;
            if (has_model) {
                float m = v->family == F_FMLA && j < split ? exp_l16[o]
                                                           : exp_ord[o];
                mismatch += memcmp(&m, &y[o], sizeof(m)) != 0;
            }
        }
    }
    if (!integers) {
        gstats.max_scaled = g.max_scaled > gstats.max_scaled ? g.max_scaled
                                                             : gstats.max_scaled;
        gstats.max_rel = g.max_rel > gstats.max_rel ? g.max_rel : gstats.max_rel;
        if (has_model) {
            g.model = mismatch == 0;
            gstats.model_checked++;
            gstats.model_mismatch += mismatch != 0;
        }
    }
    return g;
}

/* One infinity and one 0 * inf per probed column, K = N = 256. Our own
 * kernels must agree with IEEE on the class of every output. Accelerate
 * is recorded but does not gate. Returns Accelerate disagreements. */
static long
gate_special(ctx *c)
{
    static const int cols[] = {0, 31, 32, 255};
    long accelerate_differs = 0;
    int K = 256, N = 256;

    c->K = K;
    c->N = N;
    c->nsets = 1;
    for (int B = 1; B <= MAX_B; B *= 2) {
        c->B = B;
        for (int q = 0; q < 4; q++) {
            int col = cols[q];
            for (int i = 0; i < MAX_B * K; i++) {
                c->x[0][i] = 1.0f;
            }
            memset(c->w[0], 0, (size_t)N * K * sizeof(float));
            for (int j = 0; j < N; j++) {
                c->w[0][j * K + j] = 1.0f;
            }
            c->w[0][col * K + col] = INFINITY;
            c->x[0][(B - 1) * K + col] = 0.0f;
            e9_pack_w(c->w[0], N, K, c->pk[0]);
            for (int i = 0; i < nvariants; i++) {
                const variant *v = &variants[i];
                float *y = ybuf + CANARY;
                if (!run_variant(v, c, 0, y)) {
                    continue;
                }
                for (int r = 0; r < B; r++) {
                    for (int j = 0; j < N; j++) {
                        float got = y[r * N + j];
                        int ok = j != col ? got == 1.0f
                               : (r == B - 1 ? isnan(got)
                                             : (isinf(got) && got > 0));
                        if (ok) {
                            continue;
                        }
                        if (v->family <= F_SGEMV) {
                            accelerate_differs++;
                        }
                        else {
                            fail_at(v, c, "exceptional value class", 0, r, j,
                                    got, j != col ? 1.0 : INFINITY);
                        }
                    }
                }
                gstats.checks++;
            }
        }
    }
    return accelerate_differs;
}

/* ------------------------------------------------------------------ */
/* Timing                                                             */
/* ------------------------------------------------------------------ */

typedef struct {
    int rounds;
    double target_ns;
    int timing;
} config;

static FILE *out;

static double
time_batch(const variant *v, const ctx *c, int inner, int *cursor,
           double *cpu_ratio)
{
    float *y = ybuf + CANARY;
    uint64_t c0 = cpu_ns(), t0 = now_ns();
    for (int i = 0; i < inner; i++) {
        run_variant(v, c, (*cursor)++ % c->nsets, y);
    }
    uint64_t t1 = now_ns(), c1 = cpu_ns();
    sink = y[0] + y[(size_t)c->B * c->N - 1];
    *cpu_ratio = t1 > t0 ? (double)(c1 - c0) / (double)(t1 - t0) : 0;
    return (double)(t1 - t0) / inner;
}

static void
time_row(const ctx *c, const config *cfg, const gate_result *gates,
         const char *inputs, double pack_ns, int *first_row)
{
    static double samples[MAX_VARIANTS][MAX_ROUNDS];
    static double cpu[MAX_VARIANTS][MAX_ROUNDS];
    int live[MAX_VARIANTS], inner[MAX_VARIANTS], nlive = 0, cursor = 0;
    double ratio;

    for (int i = 0; i < nvariants; i++) {
        if (gates[i].ran) {
            live[nlive++] = i;
        }
    }
    if (cfg->timing) {
        for (int a = 0; a < nlive; a++) {
            const variant *v = &variants[live[a]];
            time_batch(v, c, 1, &cursor, &ratio);
            double one = time_batch(v, c, 1, &cursor, &ratio);
            double two = time_batch(v, c, 1, &cursor, &ratio);
            double est = one < two ? one : two;
            double reps = cfg->target_ns / (est > 1 ? est : 1);
            inner[a] = reps < 1 ? 1 : (reps > 65536 ? 65536 : (int)reps);
        }
        for (int round = 0; round < cfg->rounds; round++) {
            for (int step = 0; step < nlive; step++) {
                /* Rotate the starting variant and alternate direction. */
                int a = (step + round) % nlive;
                if (round & 1) {
                    a = nlive - 1 - a;
                }
                samples[a][round] = time_batch(&variants[live[a]], c, inner[a],
                                               &cursor, &cpu[a][round]);
            }
        }
    }

    fprintf(out, "%s\n    {\"k\": %d, \"n\": %d, \"b\": %d, \"inputs\": \"%s\", "
            "\"sets\": %d, \"pack_w_ns\": %.0f, \"variants\": [",
            *first_row ? "" : ",", c->K, c->N, c->B, inputs, c->nsets, pack_ns);
    *first_row = 0;
    for (int i = 0, a = 0; i < nvariants; i++) {
        const variant *v = &variants[i];
        const gate_result *g = &gates[i];
        fprintf(out, "%s\n      {\"name\": \"%s\", \"family\": \"%s\", "
                "\"frac8\": %d, \"ran\": %s", i ? "," : "", v->name,
                family_name(v->family), v->frac8, g->ran ? "true" : "false");
        if (g->ran) {
            fprintf(out, ", \"max_scaled_err\": %.3e, \"max_rel_err\": %.3e, "
                    "\"model_bitwise\": %s", g->max_scaled, g->max_rel,
                    g->model < 0 ? "null" : (g->model ? "true" : "false"));
            if (cfg->timing) {
                int n = cfg->rounds;
                double pct[2][MAX_ROUNDS];
                int wins[2] = {0, 0};
                fprintf(out, ", \"inner\": %d, \"median_ns\": %.1f, "
                        "\"min_ns\": %.1f, \"p95_ns\": %.1f, "
                        "\"cpu_per_wall\": %.3f", inner[a],
                        median(samples[a], n), rank(samples[a], n, 0.0),
                        rank(samples[a], n, 0.95), median(cpu[a], n));
                /* live[0] is acc_sgemm and live[2] is acc_sgemv. */
                for (int b = 0; b < 2; b++) {
                    int base = b ? 2 : 0;
                    for (int r = 0; r < n; r++) {
                        pct[b][r] = 100.0 * (samples[a][r] / samples[base][r] - 1);
                        wins[b] += pct[b][r] < 0;
                    }
                }
                fprintf(out, ", \"vs_sgemm_pct\": %.3f, \"vs_sgemm_wins\": %d, "
                        "\"vs_sgemv_pct\": %.3f, \"vs_sgemv_wins\": %d, "
                        "\"samples_ns\": [", median(pct[0], n), wins[0],
                        median(pct[1], n), wins[1]);
                for (int r = 0; r < n; r++) {
                    fprintf(out, "%s%.1f", r ? ", " : "", samples[a][r]);
                }
                fprintf(out, "]");
            }
            a++;
        }
        fprintf(out, "}");
    }
    fprintf(out, "]}");
}

/* Gate both data kinds for every B, then time. */
static void
do_shape(ctx *c, const config *cfg, int K, int N, int nsets,
         const char *inputs, int *first_row)
{
    gate_result gates[MAX_B + 1][MAX_VARIANTS];
    double pack_ns = 0;

    c->K = K;
    c->N = N;
    c->nsets = nsets;
    for (int integers = 1; integers >= 0; integers--) {
        for (int s = 0; s < nsets; s++) {
            fill(c->x[s], (size_t)MAX_B * K, integers);
            fill(c->w[s], (size_t)N * K, integers);
            uint64_t t0 = now_ns();
            e9_pack_w(c->w[s], N, K, c->pk[s]);
            pack_ns = (double)(now_ns() - t0);
        }
        for (int B = 1; B <= MAX_B; B *= 2) {
            c->B = B;
            for (int s = 0; s < nsets; s++) {
                if (integers) {
                    expect_exact(c, s);
                }
                else {
                    expect_float(c, s);
                }
                for (int i = 0; i < nvariants; i++) {
                    gate_result g = gate_variant(&variants[i], c, s, integers);
                    gate_result *keep = &gates[B][i];
                    if (integers || s == 0) {
                        *keep = g;
                    }
                    else if (g.ran) {
                        keep->max_scaled = fmax(keep->max_scaled, g.max_scaled);
                        keep->max_rel = fmax(keep->max_rel, g.max_rel);
                        keep->model = keep->model == 1 && g.model == 1 ? 1
                                    : (g.model < 0 ? -1 : 0);
                    }
                }
            }
        }
    }
    for (int B = 1; B <= MAX_B; B *= 2) {
        c->B = B;
        time_row(c, cfg, gates[B], inputs, pack_ns, first_row);
    }
    fprintf(stderr, "  K=%-4d N=%-4d %s ok\n", K, N, inputs);
}

/* ------------------------------------------------------------------ */
/* Streaming entry and exit in isolation                              */
/* ------------------------------------------------------------------ */

enum { ISO_CASES = 7, ISO_ROUNDS = 31, ISO_CALLS = 20000 };

static void
time_isolated(const config *cfg)
{
    static const char *const names[ISO_CASES] = {
        "plain_call", "dot256", "sm_entry_exit", "za_entry_exit",
        "sm_za_entry_exit", "sm_entry_exit_then_dot256",
        "sm_za_entry_exit_then_dot256"};
    static double s[ISO_CASES][MAX_ROUNDS];
    float a[256], b[256];
    int ncases = sme2_ok ? ISO_CASES : 2;

    fprintf(out, "  \"entry_exit\": {\"calls_per_sample\": %d, \"rounds\": %d, "
            "\"first_streaming_entry_ns\": %.0f, \"cases\": [", ISO_CALLS,
            ISO_ROUNDS, first_entry_ns);
    if (!cfg->timing) {
        fprintf(out, "]},\n");
        return;
    }
    fill(a, 256, 0);
    fill(b, 256, 0);
    for (int round = -1; round < ISO_ROUNDS; round++) {      /* -1 warms up */
        for (int step = 0; step < ncases; step++) {
            int k = (step + (round < 0 ? 0 : round)) % ncases;
            uint64_t acc = 0;
            float f = 0;
            uint64_t t0 = now_ns();
            for (int i = 0; i < ISO_CALLS; i++) {
                switch (k) {
                case 0: acc = e9_call_plain(acc); break;
                case 1: f += e9_dot256(a, b); break;
                case 2: acc = e9_call_sm(acc); break;
                case 3: acc = e9_call_za(acc); break;
                case 4: acc = e9_call_sm_za(acc); break;
                case 5: acc = e9_call_sm(acc); f += e9_dot256(a, b); break;
                default: acc = e9_call_sm_za(acc); f += e9_dot256(a, b); break;
                }
            }
            uint64_t t1 = now_ns();
            sink = f + (float)acc;
            if (round >= 0) {
                s[k][round] = (double)(t1 - t0) / ISO_CALLS;
            }
        }
    }
    for (int k = 0; k < ncases; k++) {
        fprintf(out, "%s\n    {\"name\": \"%s\", \"median_ns\": %.2f, "
                "\"min_ns\": %.2f, \"p95_ns\": %.2f}", k ? "," : "", names[k],
                median(s[k], ISO_ROUNDS), rank(s[k], ISO_ROUNDS, 0.0),
                rank(s[k], ISO_ROUNDS, 0.95));
    }
    fprintf(out, "]},\n");
}

/* ------------------------------------------------------------------ */

static void
json_string_sysctl(const char *key, const char *name)
{
    char buf[128] = "unknown";
#ifdef __APPLE__
    size_t size = sizeof(buf) - 1;
    if (sysctlbyname(name, buf, &size, NULL, 0) != 0) {
        snprintf(buf, sizeof(buf), "unknown");
    }
#else
    (void)name;
    snprintf(buf, sizeof(buf), "linux-arm64");
#endif
    for (char *p = buf; *p; p++) {
        if (*p == '"' || *p == '\\' || (unsigned char)*p < 32) {
            *p = ' ';
        }
    }
    fprintf(out, "\"%s\": \"%s\", ", key, buf);
}

static long
json_int_sysctl(const char *name)
{
#ifdef __APPLE__
    int64_t value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0) {
        return -1;
    }
    return size == 4 ? (long)*(int32_t *)&value : (long)value;
#else
    (void)name;
    return -1;
#endif
}

int
main(int argc, char **argv)
{
    static const int full[] = {256, 512, 768, 1024, 2048, 4096};
    static const int quick[] = {256, 768, 2048};
    static const int extra[][2] = {{64, 128}, {320, 384}, {256, 128},
                                   {1024, 640}, {272, 896}};
    static const int rotating[] = {768, 2048};
    config cfg = {15, 2e6, 1};
    const char *path = NULL, *threads = "default";
    int use_quick = 0, check_only = 0, force_fallback = 0, first_row = 1;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) {
            path = argv[++i];
        }
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) {
            cfg.rounds = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--target-us") && i + 1 < argc) {
            cfg.target_ns = 1e3 * atof(argv[++i]);
        }
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            threads = argv[++i];
        }
        else if (!strcmp(argv[i], "--quick")) {
            use_quick = 1;
        }
        else if (!strcmp(argv[i], "--check-only")) {
            check_only = 1;
        }
        else if (!strcmp(argv[i], "--force-fallback")) {
            force_fallback = 1;
        }
        else {
            fprintf(stderr, "usage: exp009 --out FILE [--quick] [--check-only]"
                    " [--force-fallback] [--rounds N] [--target-us U]"
                    " [--threads default|single]\n");
            return 2;
        }
    }
    if (!path || cfg.rounds < 5 || cfg.rounds > MAX_ROUNDS ||
            (strcmp(threads, "default") && strcmp(threads, "single"))) {
        fprintf(stderr, "need --out, 5 <= rounds <= %d, threads default|single\n",
                MAX_ROUNDS);
        return 2;
    }
#ifdef __APPLE__
    if (!strcmp(threads, "single")) {
        if (__builtin_available(macOS 15.0, *)) {
            if (BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) != 0) {
                die("BLASSetThreading");
            }
        }
        else {
            die("single-thread Accelerate needs macOS 15");
        }
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
    check_only = 1;
#endif
    cfg.timing = !check_only;
    if (getenv("EXP009_FORCE_FALLBACK")) {
        force_fallback = 1;
    }
    detect(force_fallback);
    build_variants();

    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.partial", path);
    out = fopen(tmp_path, "w");
    if (!out) {
        die("cannot open output");
    }

    const int *sizes = use_quick ? quick : full;
    int nsizes = use_quick ? 3 : 6, maxdim = sizes[nsizes - 1];
    ctx c = {0};
    int maxsets = MAX_SETS;
    for (int s = 0; s < maxsets; s++) {
        /* Only set 0 needs the largest shape. */
        size_t dim = s == 0 ? (size_t)maxdim : 2048;
        c.x[s] = alloc_floats((size_t)MAX_B * dim);
        c.w[s] = alloc_floats(dim * dim);
        c.pk[s] = alloc_floats(dim * dim);
    }
    c.xt = alloc_floats((size_t)MAX_B * maxdim);
    size_t outs = (size_t)MAX_B * maxdim;
    ybuf = alloc_floats(outs + 2 * CANARY);
    exp_int = alloc_floats(outs);
    exp_ord = alloc_floats(outs);
    exp_l16 = alloc_floats(outs);
    exp_ref = malloc(outs * sizeof(double));
    exp_scale = malloc(outs * sizeof(double));
    if (!exp_ref || !exp_scale) {
        die("allocation");
    }

    fprintf(out, "{\n  \"experiment\": \"EXP-009\", \"schema_version\": 1,\n");
    fprintf(out, "  \"host\": {");
    json_string_sysctl("cpu", "machdep.cpu.brand_string");
    json_string_sysctl("macos", "kern.osproductversion");
    fprintf(out, "\"logical_cpus\": %ld, \"performance_cores\": %ld, "
            "\"performance_l2_bytes\": %ld, \"feat_sme\": %s, "
            "\"feat_sme2\": %s, \"streaming_lanes_fp32\": %d},\n",
            json_int_sysctl("hw.ncpu"),
            json_int_sysctl("hw.perflevel0.physicalcpu"),
            json_int_sysctl("hw.perflevel0.l2cachesize"),
            sme_sysctl ? "true" : "false", sme2_sysctl ? "true" : "false",
            svl_lanes);
    fprintf(out, "  \"build\": {\"compiler\": \"%s\", \"exp006_kernel\": %s},\n",
            __VERSION__, HAVE_EXP006 ? "true" : "false");
    fprintf(out, "  \"config\": {\"rounds\": %d, \"target_batch_ns\": %.0f, "
            "\"accelerate_threads\": \"%s\", \"grid\": \"%s\", "
            "\"timing\": %s},\n", cfg.rounds, cfg.target_ns, threads,
            use_quick ? "quick" : "full", cfg.timing ? "true" : "false");
    fprintf(out, "  \"sme2_kernels_selected\": %s, \"decline_reason\": \"%s\",\n",
            sme2_ok ? "true" : "false", decline_reason);

    fprintf(stderr, "EXP-009: SME2 %s (%s)\n",
            sme2_ok ? "selected" : "declined", decline_reason);
    long special = gate_special(&c);
    /* Shapes outside the timing grid exercise the remainder paths. */
    {
        config untimed = cfg;
        FILE *keep = out;
        untimed.timing = 0;
        out = fopen("/dev/null", "w");
        if (!out) {
            die("cannot open /dev/null");
        }
        for (size_t i = 0; i < sizeof(extra) / sizeof(extra[0]); i++) {
            int dummy = 1;
            do_shape(&c, &untimed, extra[i][0], extra[i][1], 1, "extra", &dummy);
        }
        fclose(out);
        out = keep;
    }
    time_isolated(&cfg);
    fprintf(out, "  \"rows\": [");
    for (int a = 0; a < nsizes; a++) {
        for (int b = 0; b < nsizes; b++) {
            do_shape(&c, &cfg, sizes[a], sizes[b], 1, "reused", &first_row);
        }
    }
    for (int a = 0; a < 2; a++) {
        do_shape(&c, &cfg, rotating[a], rotating[a], MAX_SETS, "rotating",
                 &first_row);
    }
    fprintf(out, "\n  ],\n");
    fprintf(out, "  \"gate\": {\"passed\": true, \"variant_checks\": %ld, "
            "\"declined_without_store\": %ld, \"max_scaled_err\": %.3e, "
            "\"max_rel_err\": %.3e, \"model_checks\": %ld, "
            "\"model_mismatches\": %ld, "
            "\"accelerate_exceptional_value_differences\": %ld}\n}\n",
            gstats.checks, gstats.declined, gstats.max_scaled, gstats.max_rel,
            gstats.model_checked, gstats.model_mismatch, special);
    if (fclose(out) != 0 || rename(tmp_path, path) != 0) {
        die("cannot write report");
    }
    fprintf(stderr, "EXP-009: gate passed, %ld variant checks, %ld declined "
            "without a store, max scaled error %.3e, scalar model "
            "mismatches %ld of %ld\n", gstats.checks, gstats.declined,
            gstats.max_scaled, gstats.model_mismatch, gstats.model_checked);
    return 0;
}
