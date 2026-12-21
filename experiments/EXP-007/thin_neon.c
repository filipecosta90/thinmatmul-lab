/* EXP-007 experimental thin GEMM for AArch64 NEON. See thin_neon.h.
 *
 * Dot-product form. A block of R rows of W meets all B rows of X. Each k step
 * loads B vectors of X once and reuses them for R vectors of W, giving R*B
 * fused multiply-adds into U*R*B independent accumulators. The shapes below
 * keep 16 accumulator chains live, which matches four FMA pipes at a latency
 * of four cycles, and leave registers for the B activations and one weight.
 * Only public NEON intrinsics and pthreads are used. */
#include "thin_neon.h"
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#define INLINE static inline __attribute__((always_inline))

/* pf: prefetch the same column of the next row block, once per 128-byte
 * line (32 floats). Every k step used here divides 32. */
#define E7_KERNEL(NAME, B, R, U)                                              \
    INLINE void NAME(size_t n, size_t k, const float *restrict x, size_t ldx, \
                     const float *restrict w, size_t ldw, float *restrict y,  \
                     size_t ldy, const int pf)                                \
    {                                                                         \
        for (size_t i = 0; i < n; i += R) {                                   \
            const float *wr = w + i * ldw;                                    \
            float32x4_t acc[U][R][B];                                         \
            for (int u = 0; u < U; u++)                                       \
                for (int r = 0; r < R; r++)                                   \
                    for (int b = 0; b < B; b++)                               \
                        acc[u][r][b] = vdupq_n_f32(0);                        \
            size_t h = 0;                                                     \
            for (; h + 4 * U <= k; h += 4 * U) {                              \
                if (pf && (h & 31) == 0)                                      \
                    for (int r = 0; r < R; r++)                               \
                        __builtin_prefetch(wr + (R + r) * ldw + h, 0, 3);     \
                for (int u = 0; u < U; u++) {                                 \
                    float32x4_t xv[B];                                        \
                    for (int b = 0; b < B; b++)                               \
                        xv[b] = vld1q_f32(x + b * ldx + h + 4 * u);           \
                    for (int r = 0; r < R; r++) {                             \
                        float32x4_t wv = vld1q_f32(wr + r * ldw + h + 4 * u); \
                        for (int b = 0; b < B; b++)                           \
                            acc[u][r][b] = vfmaq_f32(acc[u][r][b], wv, xv[b]);\
                    }                                                         \
                }                                                             \
            }                                                                 \
            for (int u = 1; u < U; u++)                                       \
                for (int r = 0; r < R; r++)                                   \
                    for (int b = 0; b < B; b++)                               \
                        acc[0][r][b] = vaddq_f32(acc[0][r][b], acc[u][r][b]); \
            for (; h + 4 <= k; h += 4) {                                      \
                float32x4_t xv[B];                                            \
                for (int b = 0; b < B; b++)                                   \
                    xv[b] = vld1q_f32(x + b * ldx + h);                       \
                for (int r = 0; r < R; r++) {                                 \
                    float32x4_t wv = vld1q_f32(wr + r * ldw + h);             \
                    for (int b = 0; b < B; b++)                               \
                        acc[0][r][b] = vfmaq_f32(acc[0][r][b], wv, xv[b]);    \
                }                                                             \
            }                                                                 \
            float tail[R][B];                                                 \
            for (int r = 0; r < R; r++)                                       \
                for (int b = 0; b < B; b++)                                   \
                    tail[r][b] = 0;                                           \
            for (; h < k; h++)                                                \
                for (int r = 0; r < R; r++)                                   \
                    for (int b = 0; b < B; b++)                               \
                        tail[r][b] += wr[r * ldw + h] * x[b * ldx + h];       \
            for (int r = 0; r < R; r++)                                       \
                for (int b = 0; b < B; b++)                                   \
                    y[b * ldy + i + r] = vaddvq_f32(acc[0][r][b]) + tail[r][b];\
        }                                                                     \
    }

/* E7_SHAPE makes one entry for B rows of X: whole blocks of R rows of W
 * with unroll U, then the last n % R rows one at a time with unroll U1. */
#define E7_SHAPE(NAME, B, R, U, U1)                                           \
    E7_KERNEL(NAME##_block, B, R, U)                                          \
    E7_KERNEL(NAME##_row, B, 1, U1)                                           \
    INLINE void NAME(size_t n, size_t k, const float *restrict x, size_t ldx, \
                     const float *restrict w, size_t ldw, float *restrict y,  \
                     size_t ldy, const int pf)                                \
    {                                                                         \
        size_t whole = n - n % R;                                             \
        NAME##_block(whole, k, x, ldx, w, ldw, y, ldy, pf);                   \
        NAME##_row(n - whole, k, x, ldx, w + whole * ldw, ldw, y + whole,     \
                   ldy, 0);                                                   \
    }                                                                         \
    static void NAME##_plain(size_t n, size_t k, const float *x, size_t ldx,  \
                             const float *w, size_t ldw, float *y, size_t ldy)\
    {                                                                         \
        NAME(n, k, x, ldx, w, ldw, y, ldy, 0);                                \
    }                                                                         \
    static void NAME##_pf(size_t n, size_t k, const float *x, size_t ldx,     \
                          const float *w, size_t ldw, float *y, size_t ldy)   \
    {                                                                         \
        NAME(n, k, x, ldx, w, ldw, y, ldy, 1);                                \
    }

/* Shape A: four rows of W where registers allow. */
E7_SHAPE(a1, 1, 4, 4, 4)
E7_SHAPE(a2, 2, 4, 2, 4)
E7_SHAPE(a4, 4, 4, 1, 4)
E7_SHAPE(a8, 8, 2, 1, 2)
/* Shape B: the other split of the same 16 chains. */
E7_SHAPE(b1, 1, 8, 2, 4)
E7_SHAPE(b2, 2, 8, 1, 4)
E7_SHAPE(b4, 4, 2, 2, 4)
E7_SHAPE(b8, 8, 1, 2, 2)

typedef void kernel_fn(size_t, size_t, const float *, size_t, const float *,
                       size_t, float *, size_t);
/* Index by variant, then log2 of the group of X rows. */
static kernel_fn *const kernels[E7_VARIANTS][4] = {
    {a1_plain, a2_plain, a4_plain, a8_plain},
    {a1_pf, a2_pf, a4_pf, a8_pf},
    {b1_plain, b2_plain, b4_plain, b8_plain},
    {b1_pf, b2_pf, b4_pf, b8_pf},
};
static const char *const variant_names[E7_VARIANTS] = {
    "r4", "r4_prefetch", "alt", "alt_prefetch"};

const char *e7_variant_name(int variant)
{
    return variant >= 0 && variant < E7_VARIANTS ? variant_names[variant] : "?";
}

static int valid_variant(int variant)
{
    return variant >= 0 && variant < E7_VARIANTS;
}

void e7_thin_gemm(int variant, size_t b, size_t n, size_t k, const float *x,
                  size_t ldx, const float *w, size_t ldw, float *y, size_t ldy)
{
    if (!valid_variant(variant)) {
        return;
    }
    size_t done = 0;
    for (int group = 3; group >= 0; group--) {
        size_t rows = (size_t)1 << group;
        for (; done + rows <= b; done += rows) {
            kernels[variant][group](n, k, x + done * ldx, ldx, w, ldw,
                                    y + done * ldy, ldy);
        }
    }
}

/* Persistent pool. One job at a time. Workers claim row chunks from an
 * atomic counter, so a worker that lands on an efficiency core takes less. */
enum { MAX_THREADS = 16 };
static struct {
    pthread_t thread[MAX_THREADS];
    pthread_mutex_t lock;
    pthread_cond_t wake;
    int threads;
    _Atomic unsigned generation;
    _Atomic int spin, parked, pending, quit;
    _Atomic size_t next;
    size_t chunk, b, n, k, ldx, ldw, ldy;
    int variant;
    const float *x, *w;
    float *y;
} pool = {.lock = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER};

static inline void relax(void)
{
    __asm__ __volatile__("yield");
}

static void run_chunks(void)
{
    for (;;) {
        size_t start = atomic_fetch_add(&pool.next, pool.chunk);
        if (start >= pool.n) {
            return;
        }
        size_t rows = pool.n - start < pool.chunk ? pool.n - start : pool.chunk;
        e7_thin_gemm(pool.variant, pool.b, rows, pool.k, pool.x, pool.ldx,
                     pool.w + start * pool.ldw, pool.ldw, pool.y + start,
                     pool.ldy);
    }
}

static void *worker(void *unused)
{
    (void)unused;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    unsigned seen = 0;
    for (;;) {
        while (atomic_load(&pool.generation) == seen) {
            if (atomic_load(&pool.spin)) {
                relax();
                continue;
            }
            pthread_mutex_lock(&pool.lock);
            atomic_fetch_add(&pool.parked, 1);
            while (atomic_load(&pool.generation) == seen &&
                   !atomic_load(&pool.spin)) {
                pthread_cond_wait(&pool.wake, &pool.lock);
            }
            atomic_fetch_sub(&pool.parked, 1);
            pthread_mutex_unlock(&pool.lock);
        }
        seen = atomic_load(&pool.generation);
        if (atomic_load(&pool.quit)) {
            return NULL;
        }
        run_chunks();
        atomic_fetch_sub(&pool.pending, 1);
    }
}

static void wake_all(void)
{
    pthread_mutex_lock(&pool.lock);
    pthread_cond_broadcast(&pool.wake);
    pthread_mutex_unlock(&pool.lock);
}

int e7_pool_threads(void)
{
    return pool.threads;
}

int e7_pool_start(int threads)
{
    if (pool.threads) {
        return pool.threads;
    }
    if (threads <= 0) {
        threads = 4;
#ifdef __APPLE__
        int cores = 0;
        size_t size = sizeof(cores);
        if (!sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, NULL, 0) &&
            cores > 0) {
            threads = cores;
        }
#endif
    }
    if (threads > MAX_THREADS) {
        threads = MAX_THREADS;
    }
    atomic_store(&pool.quit, 0);
    atomic_store(&pool.spin, 0);
    int made = 1;
    for (; made < threads; made++) {
        if (pthread_create(&pool.thread[made], NULL, worker, NULL)) {
            break;
        }
    }
    pool.threads = made;
    e7_pool_mode(0);
    return made;
}

void e7_pool_mode(int spin)
{
    if (pool.threads < 2) {
        return;
    }
    atomic_store(&pool.spin, spin != 0);
    if (spin) {
        wake_all();
        while (atomic_load(&pool.parked) != 0) {
            relax();
        }
    } else {
        while (atomic_load(&pool.parked) != pool.threads - 1) {
            relax();
        }
    }
}

void e7_pool_stop(void)
{
    if (!pool.threads) {
        return;
    }
    atomic_store(&pool.quit, 1);
    atomic_fetch_add(&pool.generation, 1);
    wake_all();
    for (int i = 1; i < pool.threads; i++) {
        pthread_join(pool.thread[i], NULL);
    }
    pool.threads = 0;
}

void e7_thin_gemm_mt(int variant, size_t b, size_t n, size_t k, const float *x,
                     size_t ldx, const float *w, size_t ldw, float *y, size_t ldy)
{
    if (!valid_variant(variant)) {
        return;
    }
    int threads = pool.threads;
    /* Chunks are whole row blocks so that only the last one has a remainder. */
    size_t unit = 8, chunk = n / ((size_t)(threads > 0 ? threads : 1) * 4);
    chunk -= chunk % unit;
    if (threads < 2 || chunk < unit) {
        e7_thin_gemm(variant, b, n, k, x, ldx, w, ldw, y, ldy);
        return;
    }
    pool.variant = variant;
    pool.b = b, pool.n = n, pool.k = k;
    pool.x = x, pool.ldx = ldx, pool.w = w, pool.ldw = ldw;
    pool.y = y, pool.ldy = ldy;
    pool.chunk = chunk;
    atomic_store(&pool.next, 0);
    atomic_store(&pool.pending, threads - 1);
    atomic_fetch_add(&pool.generation, 1);
    if (!atomic_load(&pool.spin)) {
        wake_all();
    }
    run_chunks();
    while (atomic_load(&pool.pending) != 0) {
        relax();
    }
}
