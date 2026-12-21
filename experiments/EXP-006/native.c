/* Compile the actual experimental header, including the load-time probe.
 * On the fallback path no store is allowed before stock BLAS runs. */
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <string.h>

typedef int npy_bool;
typedef float npy_float;
#define NPY_FALSE 0
#define NPY_TRUE 1
static int npy_blas_supports_fpe(void) { return 0; }

#include "matmul_sme2.h"

static float x[2 * 2048], w[2048 * 2048], y[2 * 2048];

int main(void)
{
    if (getenv("NPY_ENABLE_CPU_FEATURES") || getenv("NPY_DISABLE_CPU_FEATURES")) {
        return 2;
    }
    int feature = 0;
    size_t size = sizeof(feature);
    int available = sysctlbyname("hw.optional.arm.FEAT_SME2", &feature,
                                 &size, NULL, 0) == 0 &&
                    size == sizeof(feature) && feature == 1;
    if (available != matmul_has_sme2) {
        return 3;
    }
    int selected = 0, calls = 0;
    for (int k = 256; k <= 2048; k += 256) {
        for (int i = 0; i < 2 * k; i++) {
            x[i] = i < k ? 1.0f : -2.0f;
        }
        for (int j = 0; j < 2048; j++) {
            w[j * k + (7 * j) % k] = (float)(j % 17 - 8);
        }
        for (int n = 256; n <= 2048; n += 128) {
            for (int i = 0; i < 2 * n; i++) {
                y[i] = 77.0f;
            }
            int used = try_small_sgemm(x, w, y, n, k);
            if (!used) {
                for (int i = 0; i < 2 * n; i++) {
                    if (y[i] != 77.0f) {
                        return 4;
                    }
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 2, n, k,
                            1, x, k, w, k, 0, y, n);
            }
            for (int j = 0; j < n; j++) {
                float expected = (float)(j % 17 - 8);
                if (y[j] != expected || y[n + j] != -2 * expected) {
                    return 5;
                }
            }
            calls++;
            selected += used;
        }
        memset(w, 0, sizeof(w));
    }
    if (calls != 120 || (!available && selected) || (selected && selected != 120)) {
        return 6;
    }
    printf("%d %d\n", available, selected);
    return 0;
}
