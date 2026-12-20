/* Independent CPU validation helper for mlx_baseline.py; ordinary dot products,
 * no paper identity. C11, compensated FP64 output, never included in timing.
 * INT4 decoding follows MLX's documented low-to-high nibble affine layout.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static void add(double v, double *sum, double *correction) {
    double t = *sum + v;
    *correction += fabs(*sum) >= fabs(v) ? (*sum - t) + v : (v - t) + *sum;
    *sum = t;
}

int mlx_oracle_dense(const float *w, const float *x, size_t m, size_t n,
                     size_t k, double *out, double *absolute_products) {
    if (!w || !x || !out || !absolute_products || !m || !n || !k ||
        n > SIZE_MAX / sizeof(float) / k || m > SIZE_MAX / sizeof(float) / k || m > SIZE_MAX / sizeof(double) / n) return -1;
    for (size_t r = 0; r < m; ++r) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0, correction = 0, norm = 0;
            for (size_t i = 0; i < k; ++i) {
                double product = (double)x[r*k+i] * (double)w[j*k+i];
                add(product, &sum, &correction);
                norm += fabs(product);
            }
            out[r*n+j] = sum + correction;
            absolute_products[r*n+j] = norm;
        }
    }
    return 0;
}

int mlx_oracle_int4(const uint32_t *w, const float *scales, const float *biases,
                    const float *x, size_t m, size_t n, size_t k,
                    double *out, double *absolute_products) {
    if (!w || !scales || !biases || !x || !out || !absolute_products ||
        !m || !n || !k || k % 64 || n > SIZE_MAX / sizeof(float) / k ||
        m > SIZE_MAX / sizeof(float) / k || m > SIZE_MAX / sizeof(double) / n) return -1;
    for (size_t r = 0; r < m; ++r) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0, correction = 0, norm = 0;
            for (size_t i = 0; i < k; ++i) {
                unsigned code = (w[j*(k/8)+i/8] >> (4*(i%8))) & 15u;
                size_t group = j*(k/64)+i/64;
                double decoded = (double)scales[group]*code + (double)biases[group];
                double product = (double)x[r*k+i] * decoded;
                add(product, &sum, &correction);
                norm += fabs(product);
            }
            out[r*n+j] = sum + correction;
            absolute_products[r*n+j] = norm;
        }
    }
    return 0;
}

#ifdef MLX_ORACLE_SELFTEST
#include <stdio.h>
int main(void) {
    float w[3*128], x[8*128], scales[6], biases[6];
    uint32_t q[3*16];
    double y[8*3], a[8*3], z[8*3], b[8*3];
    for (size_t i=0; i<6; ++i) { scales[i]=(float)(i+1)/8; biases[i]=-(float)i; }
    for (size_t j=0; j<3; ++j) {
        for (size_t t=0; t<16; ++t) {
            uint32_t word=0;
            for (size_t h=0; h<8; ++h) word |= (uint32_t)((j+t*8+h)%16) << (h*4);
            q[j*16+t]=word;
        }
        for (size_t i=0; i<128; ++i)
            w[j*128+i]=scales[j*2+i/64]*(float)((j+i)%16)+biases[j*2+i/64];
    }
    for (size_t i=0; i<8*128; ++i) x[i]=(float)((int)(i%7)-3)/4;
    if (mlx_oracle_dense(w,x,8,3,128,y,a) ||
        mlx_oracle_int4(q,scales,biases,x,8,3,128,z,b)) return 1;
    for (size_t i=0; i<8*3; ++i) if(y[i]!=z[i] || a[i]!=b[i]) return 2;
    if (mlx_oracle_dense(w,x,1,SIZE_MAX/4,1,y,a)!=-1 ||
        mlx_oracle_int4(q,scales,biases,x,SIZE_MAX/64,1,64,z,b)!=-1 ||
        mlx_oracle_dense(w,x,0,3,128,y,a)!=-1 ||
        mlx_oracle_int4(q,scales,biases,x,8,3,65,z,b)!=-1) return 3;
    { /* Float products are exact in double, compensated summation retains 1. */
        float cw[3]={0x1p60f,1,-0x1p60f}, cx[3]={1,1,1};
        if (mlx_oracle_dense(cw,cx,1,1,3,y,a) || y[0]!=1) return 4;
    }
    puts("PASS: dense/affine decode, 8x3x128, invalid dimensions, FP64 cancellation");
    return 0;
}
#endif
