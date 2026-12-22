/* EXP-007 harness. Y[B,N] = X[B,K] @ W[N,K]^T in FP32 on one host.
 *
 *   bench check                      correctness of every variant and path
 *   bench bw                         single-thread read bandwidth probe
 *   bench sweep|tune MODE VARIANT BUDGET_MS B-LIST K-LIST N-LIST
 *   bench loop BACKEND VARIANT B K N SECONDS   one backend, for a profiler
 *
 * MODE is warm (one W, reused) or cold (W rotates through a pool larger
 * than the L2 cache). sweep times three public Accelerate calls and three
 * NEON paths. tune times the four single-thread kernel variants. Nothing
 * but the call is inside a timed region. */
#define ACCELERATE_NEW_LAPACK
#include "thin_neon.h"
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { GEMV, GEMM, GEMM_NB, NEON_ST, NEON_MT_HOT, NEON_MT_COLD, BACKENDS };
static const char *const sweep_names[BACKENDS] = {
    "accel_sgemv_rows", "accel_sgemm", "accel_sgemm_nb",
    "neon_st", "neon_mt_hot", "neon_mt_cold"};
enum { MAX_TRIALS = 400, MAX_POOL = 64 };

static double tick_ns;
static uint32_t rng_state = 12345;
static volatile float sink;

static double now_ns(void)
{
    return (double)mach_absolute_time() * tick_ns;
}

static float next_value(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return (float)((int)(rng_state >> 8) - 8388608) / 8388608.0f;
}

static void *allocate(size_t bytes)
{
    void *p = NULL;
    if (posix_memalign(&p, 16384, bytes ? bytes : 1)) {
        fputs("allocation failed\n", stderr);
        exit(2);
    }
    return p;
}

/* y, yt: native [B,N] output and the [N,B] output of the transposed call.
 * The sgemm_nb baseline gets a pre-transposed X for free. */
typedef struct {
    size_t b, n, k;
    const float *x, *xt, *w;
    float *y, *yt;
    int variant;
} problem;

static void call(int backend, const problem *p)
{
    int b = (int)p->b, n = (int)p->n, k = (int)p->k;
    switch (backend) {
    case GEMV:
        for (int r = 0; r < b; r++) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, n, k, 1, p->w, k,
                        p->x + (size_t)r * p->k, 1, 0, p->y + (size_t)r * p->n, 1);
        }
        break;
    case GEMM:
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, b, n, k, 1, p->x,
                    k, p->w, k, 0, p->y, n);
        break;
    case GEMM_NB:
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, b, k, 1,
                    p->w, k, p->xt, b, 0, p->yt, b);
        break;
    case NEON_ST:
        e7_thin_gemm(p->variant, p->b, p->n, p->k, p->x, p->k, p->w, p->k,
                     p->y, p->n);
        break;
    default:
        e7_thin_gemm_mt(p->variant, p->b, p->n, p->k, p->x, p->k, p->w, p->k,
                        p->y, p->n);
    }
}

static float result(int backend, const problem *p, size_t r, size_t j)
{
    return backend == GEMM_NB ? p->yt[j * p->b + r] : p->y[r * p->n + j];
}

static void oracle(const problem *p, double *ref, double *mag)
{
    for (size_t r = 0; r < p->b; r++) {
        for (size_t j = 0; j < p->n; j++) {
            double sum = 0, magnitude = 0;
            const float *xr = p->x + r * p->k, *wr = p->w + j * p->k;
            for (size_t h = 0; h < p->k; h++) {
                double product = (double)xr[h] * (double)wr[h];
                sum += product;
                magnitude += fabs(product);
            }
            ref[r * p->n + j] = sum;
            mag[r * p->n + j] = magnitude;
        }
    }
}

/* normalized: |y - ref| / sum |products|. relative: |y - ref| / |ref|. */
static int compare(int backend, const problem *p, const double *ref,
                   const double *mag, double *normalized, double *relative)
{
    int ok = 1;
    *normalized = *relative = 0;
    for (size_t r = 0; r < p->b; r++) {
        for (size_t j = 0; j < p->n; j++) {
            size_t z = r * p->n + j;
            float got = result(backend, p, r, j);
            double d = fabs((double)got - ref[z]);
            if (!isfinite(got)) {
                ok = 0;
                continue;
            }
            double scaled = mag[z] > 0 ? d / mag[z] : d;
            if (scaled > *normalized) {
                *normalized = scaled;
            }
            if (ref[z] != 0 && d / fabs(ref[z]) > *relative) {
                *relative = d / fabs(ref[z]);
            }
        }
    }
    return ok && *normalized <= 1e-5;
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double quantile(const double *v, size_t count, double q)
{
    static double sorted[MAX_TRIALS];
    memcpy(sorted, v, count * sizeof(double));
    qsort(sorted, count, sizeof(double), by_value);
    double at = q * (double)(count - 1);
    size_t low = (size_t)at;
    size_t high = low + 1 < count ? low + 1 : low;
    return sorted[low] + (sorted[high] - sorted[low]) * (at - (double)low);
}

static int check(void)
{
    static const size_t bs[] = {1, 2, 3, 4, 5, 7, 8, 11, 16};
    static const size_t ns[] = {1, 2, 3, 5, 8, 9, 31, 64, 257};
    static const size_t ks[] = {1, 3, 4, 7, 15, 16, 17, 33, 64, 255, 256, 1000};
    enum { GUARD = 64 };
    double worst_normalized = 0, worst_relative = 0;
    size_t cases = 0;
    e7_pool_start(0);
    for (size_t bi = 0; bi < sizeof bs / sizeof *bs; bi++)
    for (size_t ni = 0; ni < sizeof ns / sizeof *ns; ni++)
    for (size_t ki = 0; ki < sizeof ks / sizeof *ks; ki++) {
        size_t b = bs[bi], n = ns[ni], k = ks[ki];
        /* Padded leading dimensions and offset pointers test strides and
         * unaligned loads. Guards catch writes outside the result. */
        size_t ldx = k + 3, ldw = k + 5, ldy = n + 2;
        float *x = allocate((b * ldx + 1) * sizeof(float));
        float *w = allocate((n * ldw + 1) * sizeof(float));
        float *y = allocate((b * ldy + 2 * GUARD) * sizeof(float));
        for (size_t z = 0; z < b * ldx + 1; z++) x[z] = next_value();
        for (size_t z = 0; z < n * ldw + 1; z++) w[z] = next_value();
        for (int path = 0; path < 3 * E7_VARIANTS; path++) {
            int variant = path / 3, mode = path % 3;
            for (size_t z = 0; z < b * ldy + 2 * GUARD; z++) y[z] = 77;
            e7_pool_mode(mode == 2);
            if (mode == 0) {
                e7_thin_gemm(variant, b, n, k, x + 1, ldx, w + 1, ldw,
                             y + GUARD, ldy);
            } else {
                e7_thin_gemm_mt(variant, b, n, k, x + 1, ldx, w + 1, ldw,
                                y + GUARD, ldy);
            }
            e7_pool_mode(0);
            for (size_t z = 0; z < b * ldy + 2 * GUARD; z++) {
                size_t inside = z - GUARD;
                int written = z >= GUARD && inside < b * ldy && inside % ldy < n;
                if (!written && y[z] != 77) {
                    printf("FAIL stray write b=%zu n=%zu k=%zu path=%d\n", b, n, k, path);
                    return 1;
                }
            }
            for (size_t r = 0; r < b; r++) for (size_t j = 0; j < n; j++) {
                double sum = 0, magnitude = 0;
                for (size_t h = 0; h < k; h++) {
                    double product = (double)x[1 + r * ldx + h] * (double)w[1 + j * ldw + h];
                    sum += product;
                    magnitude += fabs(product);
                }
                float got = y[GUARD + r * ldy + j];
                double d = fabs((double)got - sum);
                double normalized = magnitude > 0 ? d / magnitude : d;
                if (!isfinite(got) || normalized > 1e-5) {
                    printf("FAIL b=%zu n=%zu k=%zu path=%d row=%zu col=%zu got=%.9g ref=%.17g\n",
                           b, n, k, path, r, j, (double)got, sum);
                    return 1;
                }
                if (normalized > worst_normalized) worst_normalized = normalized;
                if (sum != 0 && d / fabs(sum) > worst_relative) worst_relative = d / fabs(sum);
            }
            cases++;
        }
        free(x); free(w); free(y);
    }
    /* Exact fixture: small integers keep every partial sum exact in FP32,
     * so any accumulation order must give the same bits. */
    size_t b = 8, n = 259, k = 1027;
    float *x = allocate(b * k * sizeof(float)), *w = allocate(n * k * sizeof(float));
    float *y = allocate(b * n * sizeof(float));
    for (size_t z = 0; z < b * k; z++) x[z] = (float)((int)(z * 7 % 9) - 4);
    for (size_t z = 0; z < n * k; z++) w[z] = (float)((int)(z * 5 % 11) - 5);
    for (int path = 0; path < 2 * E7_VARIANTS; path++) {
        memset(y, 0, b * n * sizeof(float));
        if (path % 2) e7_thin_gemm_mt(path / 2, b, n, k, x, k, w, k, y, n);
        else e7_thin_gemm(path / 2, b, n, k, x, k, w, k, y, n);
        for (size_t r = 0; r < b; r++) for (size_t j = 0; j < n; j++) {
            long sum = 0;
            for (size_t h = 0; h < k; h++) sum += (long)x[r * k + h] * (long)w[j * k + h];
            if (y[r * n + j] != (float)sum) {
                printf("FAIL exact path=%d row=%zu col=%zu\n", path, r, j);
                return 1;
            }
        }
        cases++;
    }
    e7_pool_stop();
    printf("PASS cases=%zu pool_threads_tested=yes max_normalized_error=%.3g max_relative_error=%.3g\n",
           cases, worst_normalized, worst_relative);
    return 0;
}

static int bandwidth(void)
{
    static const size_t sizes[] = {64u << 10, 1u << 20, 4u << 20, 8u << 20,
                                   64u << 20, 256u << 20};
    puts("bytes,best_gb_per_s,median_gb_per_s");
    for (size_t s = 0; s < sizeof sizes / sizeof *sizes; s++) {
        size_t count = sizes[s] / sizeof(float);
        float *data = allocate(sizes[s]);
        for (size_t z = 0; z < count; z++) data[z] = 1.0f;
        size_t passes = (256u << 20) / sizes[s];
        if (passes < 2) passes = 2;
        double rates[15];
        for (int trial = 0; trial < 15; trial++) {
            float32x4_t acc[8];
            for (int a = 0; a < 8; a++) acc[a] = vdupq_n_f32(0);
            double start = now_ns();
            for (size_t pass = 0; pass < passes; pass++) {
                for (size_t z = 0; z < count; z += 32) {
                    for (int a = 0; a < 8; a++) {
                        acc[a] = vaddq_f32(acc[a], vld1q_f32(data + z + 4 * a));
                    }
                }
            }
            double elapsed = now_ns() - start;
            for (int a = 0; a < 8; a++) sink += vaddvq_f32(acc[a]);
            rates[trial] = (double)sizes[s] * (double)passes / elapsed;
        }
        printf("%zu,%.2f,%.2f\n", sizes[s], quantile(rates, 15, 1), quantile(rates, 15, 0.5));
        free(data);
    }
    return 0;
}

static size_t parse_list(const char *text, size_t *out, size_t cap)
{
    size_t count = 0;
    char *end;
    while (*text && count < cap) {
        unsigned long v = strtoul(text, &end, 10);
        if (end == text || !v || v > 8192) {
            fputs("bad list\n", stderr);
            exit(2);
        }
        out[count++] = v;
        text = *end == ',' ? end + 1 : end;
    }
    return count;
}

static void time_cell(int tune, int cold, int variant, double budget_ms,
                      size_t b, size_t k, size_t n)
{
    int count = tune ? E7_VARIANTS : BACKENDS;
    size_t weight_bytes = n * k * sizeof(float), copies = 1;
    if (cold) {
        copies = (48u << 20) / weight_bytes + 1;
        if (copies > MAX_POOL) copies = MAX_POOL;
        if (copies < 2) copies = 2;
    }
    float *w = allocate(copies * weight_bytes), *x = allocate(b * k * sizeof(float));
    float *xt = allocate(b * k * sizeof(float));
    float *y = allocate(b * n * sizeof(float)), *yt = allocate(b * n * sizeof(float));
    double *ref = allocate(b * n * sizeof(double)), *mag = allocate(b * n * sizeof(double));
    rng_state = (uint32_t)(b * 1000003u + k * 10007u + n);
    for (size_t z = 0; z < n * k; z++) w[z] = next_value();
    for (size_t c = 1; c < copies; c++) {
        /* Same values at a different address, so one oracle covers all. */
        memcpy(w + c * n * k, w, weight_bytes);
    }
    for (size_t z = 0; z < b * k; z++) x[z] = next_value();
    for (size_t r = 0; r < b; r++) for (size_t h = 0; h < k; h++) xt[h * b + r] = x[r * k + h];
    problem p = {b, n, k, x, xt, w, y, yt, variant};
    oracle(&p, ref, mag);
    double normalized[BACKENDS], relative[BACKENDS], estimate[BACKENDS], fastest = 1e30, total = 0;
    for (int i = 0; i < count; i++) {
        int backend = tune ? NEON_ST : i;
        p.variant = tune ? i : variant;
        memset(y, 0, b * n * sizeof(float));
        memset(yt, 0, b * n * sizeof(float));
        call(backend, &p);
        if (!compare(backend, &p, ref, mag, &normalized[i], &relative[i])) {
            fprintf(stderr, "numerical validation failed: b=%zu k=%zu n=%zu backend=%d\n", b, k, n, i);
            exit(3);
        }
        estimate[i] = 1e30;
        for (int warm = 0; warm < 4; warm++) {
            double start = now_ns();
            call(backend, &p);
            double elapsed = now_ns() - start;
            if (elapsed < estimate[i]) estimate[i] = elapsed;
        }
        if (estimate[i] < fastest) fastest = estimate[i];
        total += estimate[i];
    }
    /* Each sample is the mean of `calls` individually timed calls; the
     * same count for every backend. Short calls are batched to 50 us. */
    size_t calls = (size_t)ceil(50e3 / fastest);
    if (calls < 1) calls = 1;
    if (calls > 64) calls = 64;
    size_t trials = (size_t)(budget_ms * 1e6 / (total * (double)calls));
    if (trials < 15) trials = 15;
    if (trials > MAX_TRIALS) trials = MAX_TRIALS;
    static double samples[BACKENDS][MAX_TRIALS], ratio[MAX_TRIALS];
    int order[BACKENDS];
    for (int i = 0; i < count; i++) order[i] = i;
    uint32_t shuffle = (uint32_t)(n * 2654435761u + k * 40503u + b) | 1u;
    size_t copy = 0;
    for (size_t trial = 0; trial < trials; trial++) {
        if (trial % (size_t)count == 0) {
            for (int i = count; i > 1; i--) {
                shuffle ^= shuffle << 13; shuffle ^= shuffle >> 17; shuffle ^= shuffle << 5;
                int j = (int)(shuffle % (uint32_t)i), t = order[i - 1];
                order[i - 1] = order[j];
                order[j] = t;
            }
        }
        for (int pos = 0; pos < count; pos++) {
            int i = order[(pos + (int)(trial % (size_t)count)) % count];
            int backend = tune ? NEON_ST : i;
            p.variant = tune ? i : variant;
            double elapsed = 0;
            for (size_t c = 0; c < calls; c++) {
                p.w = w + copy * n * k;
                copy = (copy + 1) % copies;
                /* Workers sleep unless this backend is the spinning pool. */
                e7_pool_mode(backend == NEON_MT_HOT);
                double start = now_ns();
                call(backend, &p);
                elapsed += now_ns() - start;
            }
            e7_pool_mode(0);
            sink += result(backend, &p, 0, trial % n);
            samples[i][trial] = elapsed / (double)calls / 1e3;
        }
    }
    for (int i = 0; i < count; i++) {
        printf("%s,%zu,%zu,%zu,%s,%zu,%zu,%.4f,%.4f,%.4f,%.3g,%.3g",
               cold ? "cold" : "warm", b, k, n,
               tune ? e7_variant_name(i) : sweep_names[i], calls, trials,
               quantile(samples[i], trials, 0.5), quantile(samples[i], trials, 0),
               quantile(samples[i], trials, 0.9), normalized[i], relative[i]);
        /* Median over trials of the same-trial time ratio to each reference. */
        for (int base = 0; base < (tune ? 1 : 3); base++) {
            for (size_t t = 0; t < trials; t++) ratio[t] = samples[i][t] / samples[base][t];
            printf(",%.5f", quantile(ratio, trials, 0.5));
        }
        putchar('\n');
    }
    fflush(stdout);
    free(w); free(x); free(xt); free(y); free(yt); free(ref); free(mag);
}

/* Repeat one backend with warm weights so a sampling profiler sees only it. */
static int loop(int backend, int variant, size_t b, size_t k, size_t n, double seconds)
{
    float *w = allocate(n * k * sizeof(float)), *x = allocate(b * k * sizeof(float));
    float *y = allocate(b * n * sizeof(float)), *yt = allocate(b * n * sizeof(float));
    for (size_t z = 0; z < n * k; z++) w[z] = next_value();
    for (size_t z = 0; z < b * k; z++) x[z] = next_value();
    problem p = {b, n, k, x, x, w, y, yt, variant};
    e7_pool_start(0);
    e7_pool_mode(backend == NEON_MT_HOT);
    double start = now_ns(), calls = 0;
    while (now_ns() - start < seconds * 1e9) {
        for (int i = 0; i < 64; i++) call(backend, &p);
        calls += 64;
    }
    double per_call = (now_ns() - start) / calls / 1e3;
    e7_pool_mode(0);
    e7_pool_stop();
    printf("%s,%zu,%zu,%zu,%.0f calls,%.4f us per call\n", sweep_names[backend], b, k, n, calls, per_call);
    return 0;
}

int main(int argc, char **argv)
{
    mach_timebase_info_data_t tb;
    if (mach_timebase_info(&tb) != KERN_SUCCESS || !tb.denom) return 2;
    tick_ns = (double)tb.numer / tb.denom;
    if (argc == 2 && !strcmp(argv[1], "check")) return check();
    if (argc == 2 && !strcmp(argv[1], "bw")) return bandwidth();
    if (argc == 8 && !strcmp(argv[1], "loop")) {
        int backend = atoi(argv[2]), variant = atoi(argv[3]);
        if (backend < 0 || backend >= BACKENDS || variant < 0 || variant >= E7_VARIANTS) return 2;
        return loop(backend, variant, strtoul(argv[4], NULL, 10), strtoul(argv[5], NULL, 10),
                    strtoul(argv[6], NULL, 10), atof(argv[7]));
    }
    int tune = argc == 8 && !strcmp(argv[1], "tune");
    if (argc != 8 || (!tune && strcmp(argv[1], "sweep")) ||
        (strcmp(argv[2], "warm") && strcmp(argv[2], "cold"))) {
        fprintf(stderr, "usage: %s check | bw | sweep|tune warm|cold VARIANT BUDGET_MS B-LIST K-LIST N-LIST\n", argv[0]);
        return 2;
    }
    int cold = !strcmp(argv[2], "cold"), variant = atoi(argv[3]);
    double budget_ms = atof(argv[4]);
    size_t bs[16], ks[16], ns[16];
    size_t nb = parse_list(argv[5], bs, 16), nk = parse_list(argv[6], ks, 16);
    size_t nn = parse_list(argv[7], ns, 16);
    if (variant < 0 || variant >= E7_VARIANTS || budget_ms <= 0) return 2;
    e7_pool_start(0);
    printf("mode,B,K,N,backend,calls_per_sample,trials,median_us,min_us,p90_us,max_normalized_error,max_relative_error,%s\n",
           tune ? "paired_vs_plain" : "paired_vs_sgemv_rows,paired_vs_sgemm,paired_vs_sgemm_nb");
    for (size_t bi = 0; bi < nb; bi++)
        for (size_t ki = 0; ki < nk; ki++)
            for (size_t ni = 0; ni < nn; ni++)
                time_cell(tune, cold, variant, budget_ms, bs[bi], ks[ki], ns[ni]);
    e7_pool_stop();
    return 0;
}
