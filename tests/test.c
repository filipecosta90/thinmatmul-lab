#include "thinmatmul.h"
#include <inttypes.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Independent W[N,K] X[K,M] -> Y[N,M] validation. Checks survive NDEBUG. */
static size_t failures, cases, numerical_flags, exact_checks, basis_cases;
static FILE *csv;
static uint32_t state;
static char context[160] = "setup";
static const uint32_t seeds[] = {42, 123, 0x9e3779b9u};

static void check(int ok, const char *what) {
    if (!ok) {
        if (failures < 20) fprintf(stderr, "FAIL [%s]: %s\n", context, what);
        failures++;
    }
}
static void *alloc(size_t count, size_t width) {
    void *p = calloc(count, width);
    if (!p) { fputs("allocation failed\n", stderr); exit(2); }
    return p;
}
static uint32_t next(void) { state = state * 1664525u + 1013904223u; return state; }
static float integer(void) { return (float)((int)(next() >> 16) % 17 - 8); }
static float random_value(void) {
    return (float)((int)(next() >> 8) - 8388608) / 8388608.0f;
}

/* Compensated FP64, different traversal from all production kernels.
 * FP32 products in these fixtures are exactly representable in FP64.
 * Keep double outputs: tm_reference rounds its output to float. */
static void oracle(size_t n, size_t k, size_t m, const float *a, const float *x,
                   double *ref, double *abs_products) {
    for (size_t j = 0; j < m; j++) for (size_t i = 0; i < n; i++) {
        double sum = 0, correction = 0, magnitude = 0;
        for (size_t h = 0; h < k; h++) {
            double p = (double)a[i*k+h] * (double)x[h*m+j];
            double t = sum + p;
            correction += fabs(sum) >= fabs(p) ? (sum-t)+p : (p-t)+sum;
            sum = t;
            magnitude += fabs(p);
        }
        ref[i*m+j] = sum + correction;
        abs_products[i*m+j] = magnitude;
    }
}

/* int64 oracle, including fixed-point numerators in [-8,8], K <= 768. */
static void exact_oracle(size_t n, size_t k, size_t m, const float *a,
                         const float *x, int denominator, int64_t *ref) {
    check(k <= 768, "integer oracle contraction bound");
    for (size_t i = 0; i < n; i++) for (size_t j = 0; j < m; j++) {
        int64_t sum = 0;
        for (size_t h = 0; h < k; h++) {
            double av = (double)a[i*k+h]*denominator;
            double xv = (double)x[h*m+j]*denominator;
            if (fabs(av) > 8 || fabs(xv) > 8 || trunc(av) != av || trunc(xv) != xv) {
                check(0, "invalid integer oracle fixture"); exit(2);
            }
            sum += (int64_t)av * (int64_t)xv;
        }
        ref[i*m+j] = sum;
    }
}

/* Descending score, then ascending row index. Synthetic rankings only. */
static void top_indices(const double *v, size_t n, size_t stride, size_t top,
                        size_t *indices) {
    for (size_t t = 0; t < top; t++) {
        size_t best = n;
        for (size_t i = 0; i < n; i++) {
            int used = 0;
            for (size_t u = 0; u < t; u++) if (indices[u] == i) used = 1;
            if (!used && (best == n || v[i*stride] > v[best*stride])) best = i;
        }
        indices[t] = best;
    }
}

static void evaluate(const char *fixture, uint32_t seed, size_t n, size_t k,
                     size_t m, const float *a, const float *x, int denominator,
                     int stress, int emit) {
    const char *names[] = {"reference_f32", "loop", "paper2", "accelerate",
        "fused2", "neon2", "accelerate_gemv2", "paper2_scratch", "paper2_plan", "paper2_plan_neon"};
    int paper_ok = n == k && m == 2 && n >= 2 && n%2 == 0;
    size_t scratch_bytes = paper_ok ? tm_paper_two_scratch_bytes(n) : 0;
    float *scratch = alloc(scratch_bytes/sizeof(float)+2,sizeof(float));
    scratch[0] = 12345; scratch[scratch_bytes/sizeof(float)+1] = -12345;
    tm_paper_plan *plan = paper_ok ? tm_paper_plan_create(n,a) : NULL;
    if (paper_ok) check(plan != NULL,"plan allocation");
    double *ref = alloc(n*m, sizeof(*ref)), *mag = alloc(n*m, sizeof(*mag));
    double *scores = alloc(n*m, sizeof(*scores));
    float *out = alloc(n*m+2, sizeof(*out));
    int64_t *exact = alloc(n*m, sizeof(*exact));
    snprintf(context,sizeof(context),"%s seed=%" PRIu32 " N=%zu K=%zu M=%zu oracle",
             fixture,seed,n,k,m);
    oracle(n,k,m,a,x,ref,mag);
    if (denominator) exact_oracle(n,k,m,a,x,denominator,exact);
    for (size_t z = 0; z < n*m; z++) {
        check(isfinite(ref[z]) && isfinite(mag[z]), "finite FP64 oracle");
        if (denominator) check(ref[z]*denominator*denominator == (double)exact[z],
                               "FP64 oracle agrees with independent int64");
    }
    for (size_t backend = 0; backend < sizeof(names)/sizeof(*names); backend++) {
        if ((backend == 2 || backend >= 7) && !paper_ok) continue;
        if (backend >= 4 && m != 2) continue;
#ifndef __APPLE__
        if (backend == 3 || backend == 6) continue;
#endif
        snprintf(context,sizeof(context),"%s seed=%" PRIu32 " N=%zu K=%zu M=%zu %s",
                 fixture,seed,n,k,m,names[backend]);
        out[0] = 12345; out[n*m+1] = -12345;
        for (size_t z = 1; z <= n*m; z++) out[z] = NAN;
        float *got = out+1;
        if (backend == 0) tm_reference(n,k,m,a,x,got);
        else if (backend == 1) tm_blocked(n,k,m,a,x,got);
        else if (backend == 2) check(tm_paper_two(n,a,x,got) == 0, "paper2 valid shape");
#ifdef __APPLE__
        else if (backend == 3) tm_accelerate(n,k,m,a,x,got);
        else if (backend == 6) tm_accelerate_two_gemv(n,k,a,x,got);
#endif
        else if (backend == 4) tm_fused_two(n,k,a,x,got);
        else if (backend == 5) tm_neon_two(n,k,a,x,got);
        else if (backend == 7) check(tm_paper_two_scratch(n,a,x,got,scratch+1,scratch_bytes) == 0,"scratch execute");
        else if (backend == 8) check(tm_paper_plan_execute(plan,x,got,scratch+1,scratch_bytes) == 0,"plan execute");
        else if (backend == 9) check(tm_paper_plan_execute_neon(plan,x,got,scratch+1,scratch_bytes) == 0,"NEON plan execute");
        check(scratch[0] == 12345 && scratch[scratch_bytes/sizeof(float)+1] == -12345,"scratch guards intact");
        check(out[0] == 12345 && out[n*m+1] == -12345, "output guards intact");
        for (size_t z = 0; z < n*m; z++) {
            scores[z] = got[z];
            check(isfinite(got[z]), "finite bounded input produces finite output");
            if (denominator) {
                exact_checks++;
                check((double)got[z]*denominator*denominator == (double)exact[z],
                      "exact int64/fixed-point equality");
            }
        }
        for (size_t j = 0; j < m; j++) {
            double max_abs = 0, err2 = 0, ref2 = 0, normalized = 0, zero_abs = 0;
            size_t nonfinite = 0, zero_count = 0;
            for (size_t i = 0; i < n; i++) {
                size_t z = i*m+j;
                if (!isfinite(got[z])) { nonfinite++; continue; }
                double d = fabs((double)got[z]-ref[z]);
                max_abs = fmax(max_abs,d);
                err2 += d*d; ref2 += ref[z]*ref[z];
                normalized = fmax(normalized,d/fmax(mag[z],1e-30));
                if (ref[z] == 0) { zero_count++; zero_abs = fmax(zero_abs,d); }
            }
            double rel = ref2 > 0 ? sqrt(err2/ref2) : (err2 == 0 ? 0 : INFINITY);
            size_t top = n < 5 ? n : 5, ri[6], gi[6], hits = 0;
            double recall = NAN, margin = NAN;
            if (!nonfinite) {
                top_indices(ref+j,n,m,top+(n>top),ri);
                top_indices(scores+j,n,m,top,gi);
                for (size_t u = 0; u < top; u++) for (size_t v = 0; v < top; v++)
                    if (ri[u] == gi[v]) hits++;
                recall = (double)hits/top;
                if (n > top) margin = ref[ri[top-1]*m+j] - ref[ri[top]*m+j];
            }
            /* Shared gate chosen before examining results. Stress failures
             * fail --strict-numerics; exactness/finite/guards always fail. */
            /* The unit-scale exact-cancellation fixture has a zero reference,
             * so also apply an explicit absolute-error gate (not relative L2). */
            int zero_ok = strcmp(fixture,"cancellation") || zero_abs <= 1e-5;
            int numerical_ok = !nonfinite && normalized <= 1e-5 && zero_ok;
            if (!numerical_ok) numerical_flags++;
            if (!stress) check(numerical_ok, "ordinary normalized error <= 1e-5");
            if (!strcmp(fixture,"legacy_dyadic"))
                check(max_abs <= 1e-3, "original suite absolute-error limit");
            if (csv && emit) fprintf(csv,
                "%s,%" PRIu32 ",%zu,%zu,%zu,%s,%zu,%d,%d,%zu,%.17g,%.17g,%.17g,%zu,%.17g,%zu,%.17g,%.17g,%s\n",
                fixture,seed,n,k,m,names[backend],j,denominator,stress,nonfinite,
                max_abs,rel,normalized,zero_count,zero_abs,top,recall,margin,
                numerical_ok ? "PASS" : "NUMERICAL_FAIL");
        }
    }
    cases++;
    tm_paper_plan_destroy(plan); free(scratch);
    free(exact); free(out); free(scores); free(mag); free(ref);
}

static void oracle_self_test(void) {
    /* Non-square, non-symmetric, hand-computed layout check. */
    const float a[] = {1,2,3,4,5,6};
    const float x[] = {7,8,9,10,11,12};
    const double expected[] = {27,30,33,61,68,75,95,106,117};
    double ref[9], mag[9];
    strcpy(context,"oracle/layout self-test");
    oracle(3,2,3,a,x,ref,mag);
    for (size_t z = 0; z < 9; z++) check(ref[z] == expected[z], "hand product");
    const float cancel_a[] = {0x1p30f,1,-0x1p30f};
    const float cancel_x[] = {0x1p30f,1,0x1p30f};
    oracle(1,3,1,cancel_a,cancel_x,ref,mag);
    check(ref[0] == 1, "FP64 compensation preserves small cancellation residual");
    const double scores[] = {2,4,4,-1,3,0};
    size_t top[3];
    top_indices(scores,6,1,3,top);
    check(top[0] == 1 && top[1] == 2 && top[2] == 4, "top-k ordering and tie break");
}

static void basis(void) {
    float a[16], x[8];
    for (size_t w = 0; w < 16; w++) for (size_t v = 0; v < 8; v++) {
        memset(a,0,sizeof(a)); memset(x,0,sizeof(x)); a[w] = 1; x[v] = 1;
        double ref[8], mag[8];
        oracle(4,4,2,a,x,ref,mag);
        for (size_t z = 0; z < 8; z++) {
            double expected = (w%4 == v/2 && z/2 == w/4 && z%2 == v%2) ? 1 : 0;
            check(ref[z] == expected, "basis analytical layout check");
        }
        evaluate("basis",0,4,4,2,a,x,1,0,0);
        basis_cases++;
    }
}

static void invalid_shapes(void) {
    size_t invalid[] = {0,1,3,5,7,125,767,769,SIZE_MAX,SIZE_MAX-1,SIZE_MAX/2+1};
    for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); i++) {
        float sentinel = 123;
        check(tm_paper_two(invalid[i],NULL,NULL,&sentinel) == -1, "invalid shape rejected");
        check(sentinel == 123, "invalid shape leaves output untouched");
        check(tm_paper_two_scratch_bytes(invalid[i]) == 0,"invalid scratch query");
        check(tm_paper_two_scratch(invalid[i],NULL,NULL,&sentinel,NULL,0) == -1,"invalid scratch shape");
        check(tm_paper_plan_create(invalid[i],NULL) == NULL,"invalid plan shape");
    }
    float scratch[7], output[4] = {123,123,123,123};
    const float a[] = {1,0,0,1}, x[] = {1,2,3,4};
    check(tm_paper_two_scratch(2,a,x,output,scratch,sizeof(scratch)-1) == -1,"short scratch rejected before input read");
    check(tm_paper_two_scratch(2,a,x,output,NULL,sizeof(scratch)) == -1,"null scratch rejected");
    tm_paper_plan *p = tm_paper_plan_create(2,a);
    check(p != NULL,"small plan creation");
    check(tm_paper_two_scratch_bytes(16386)==0,"oversize input rejected");
    check(tm_paper_two(2,NULL,x,output)==-1 && tm_paper_two(2,a,x,NULL)==-1,"null data");
    check(tm_paper_two_scratch(2,a,NULL,output,scratch,sizeof(scratch))==-1,"null activation");
    check(tm_paper_two_scratch(2,a,x,scratch+1,scratch,sizeof(scratch))==-1,"partial scratch alias");
    check(tm_paper_plan_execute(p,NULL,output,scratch,sizeof(scratch))==-1,"null plan input");
    check(tm_paper_plan_execute_neon(p,x,NULL,scratch,sizeof(scratch))==-1,"null plan output");
    check(tm_paper_plan_execute_neon(p,x,scratch,scratch,sizeof(scratch))==-1,"plan alias");
    tm_reference(SIZE_MAX,2,2,a,x,output);
    tm_blocked(1,SIZE_MAX,2,a,x,output);
    tm_blocked(2,2,0,a,x,output);
    tm_blocked(1,1,2,a,output,output+1);
    tm_fused_two(2,2,NULL,x,output);
    tm_neon_two(2,2,a,NULL,output);
#ifdef __APPLE__
    tm_accelerate((size_t)INT_MAX+1,1,1,a,x,output);
    tm_accelerate_two_gemv(1,(size_t)INT_MAX,a,x,output);
#endif
    check(tm_paper_plan_execute(p,x,output,scratch,sizeof(scratch)-1) == -1,"short plan scratch rejected");
    check(tm_paper_plan_execute(NULL,NULL,output,scratch,sizeof(scratch)) == -1,"null plan rejected");
    check(tm_paper_plan_execute_neon(p,x,output,scratch,sizeof(scratch)-1) == -1,"short NEON plan scratch rejected");
    check(tm_paper_plan_execute_neon(NULL,NULL,output,scratch,sizeof(scratch)) == -1,"null NEON plan rejected");
    check(tm_paper_plan_execute_neon(p,x,output,NULL,sizeof(scratch)) == -1,"null NEON scratch rejected");
    for(size_t z=0;z<4;z++) check(output[z] == 123,"invalid scratch preserves output");
    check(tm_paper_plan_execute(p,x,output,scratch,sizeof(scratch)) == 0,"valid plan after rejected calls");
    for(size_t z=0;z<4;z++) check(output[z] == x[z],"plan recovery");
    check(tm_paper_plan_packed_bytes(p) == 24 && tm_paper_plan_marginal_bytes(p) == 48,"plan byte accounting");
    check(tm_paper_plan_bytes(p) >= 72,"total plan bytes include payload");
    tm_paper_plan_destroy(p); tm_paper_plan_destroy(NULL);
    check(tm_paper_plan_bytes(NULL) == 0,"null plan bytes");
    /* A plan owns a weight snapshot and accepts new activations on reuse. */
    float owned_a[] = {1,0,0,1};
    p = tm_paper_plan_create(2,owned_a);
    memset(owned_a,0,sizeof(owned_a));
    const float other_x[] = {-4,8,2,-1};
    check(tm_paper_plan_execute(p,other_x,output,scratch,sizeof(scratch)) == 0,"reused plan");
    for(size_t z=0;z<4;z++) check(output[z] == other_x[z],"plan owns weights and accepts new X");
    check(tm_paper_plan_execute_neon(p,other_x,output,scratch,sizeof(scratch)) == 0,"reused NEON plan");
    for(size_t z=0;z<4;z++) check(output[z] == other_x[z],"NEON plan owns weights and accepts new X");
    tm_paper_plan_destroy(p);
}

static void rectangular(void) {
    const size_t shapes[][3] = {{1,1,1},{3,5,2},{5,3,1},{7,11,4},{13,6,3},{6,13,8},{17,9,2},
        {1,1,2},{3,2,2},{5,3,2},{4,4,2},{6,6,2},{7,7,2},{3,8,2},{13,15,2},{17,16,2},{19,17,2},{31,33,2},{8,8,2},{10,10,2},{12,12,2},{16,16,2},{18,18,2},{30,30,2}};
    for (size_t t = 0; t < sizeof(shapes)/sizeof(*shapes); t++) {
        size_t n = shapes[t][0], k = shapes[t][1], m = shapes[t][2];
        float *a = alloc(n*k,sizeof(*a)), *x = alloc(k*m,sizeof(*x));
        state = 42;
        for (size_t z = 0; z < n*k; z++) a[z] = integer();
        for (size_t z = 0; z < k*m; z++) x[z] = integer();
        evaluate("rectangular_integer",42,n,k,m,a,x,1,0,1);
        for (size_t z = 0; z < n*k; z++) a[z] = random_value();
        for (size_t z = 0; z < k*m; z++) x[z] = random_value();
        evaluate("rectangular_random",42,n,k,m,a,x,0,0,1);
        free(x); free(a);
    }
}

static void fixtures(size_t n, uint32_t seed) {
    float *a = alloc(n*n,sizeof(*a)), *x = alloc(n*2,sizeof(*x));
    const char *names[] = {"integer", "integer_extrema", "dyadic", "zero_weights",
        "zero_activations", "identity", "identical_columns", "signed_random",
        "cancellation", "near_cancellation", "column_scale", "mixed_scales",
        "small_scale", "large_scale", "block_scale"};
    for (size_t f = 0; f < sizeof(names)/sizeof(*names); f++) {
        state = seed;
        for (size_t z = 0; z < n*n; z++) a[z] = integer();
        for (size_t z = 0; z < n*2; z++) x[z] = integer();
        int denominator = 1, stress = 0;
        switch (f) {
        case 0: break;
        case 1:
            for (size_t z = 0; z < n*n; z++) a[z] = 8;
            for (size_t z = 0; z < n*2; z++) x[z] = z%2 ? -8 : 8;
            break;
        case 2:
            for (size_t z = 0; z < n*n; z++) a[z] /= 8;
            for (size_t z = 0; z < n*2; z++) x[z] /= 8;
            denominator = 8; break;
        case 3: memset(a,0,n*n*sizeof(*a)); break;
        case 4: memset(x,0,n*2*sizeof(*x)); break;
        case 5:
            memset(a,0,n*n*sizeof(*a));
            for (size_t i = 0; i < n; i++) a[i*n+i] = 1;
            break;
        case 6:
            for (size_t i = 0; i < n; i++) x[2*i+1] = x[2*i];
            break;
        case 7:
            denominator = 0;
            for (size_t z = 0; z < n*n; z++) a[z] = random_value();
            for (size_t z = 0; z < n*2; z++) x[z] = random_value();
            break;
        case 8: case 9:
            denominator = 0; stress = 1;
            for (size_t i = 0; i < n; i++) for (size_t h = 0; h < n; h += 2) {
                float v = random_value();
                a[i*n+h] = v;
                a[i*n+h+1] = f == 8 ? -v : nextafterf(-v,INFINITY);
            }
            for (size_t h = 0; h < n; h += 2) for (size_t j = 0; j < 2; j++) {
                x[2*h+j] = random_value(); x[2*(h+1)+j] = x[2*h+j];
            }
            break;
        case 10:
            denominator = 0; stress = 1;
            for (size_t z = 0; z < n*n; z++) a[z] = random_value();
            for (size_t i = 0; i < n; i++) {
                x[2*i] = random_value(); x[2*i+1] = ldexpf(random_value(),24);
            }
            break;
        case 11:
            denominator = 0; stress = 1;
            for (size_t z = 0; z < n*n; z++) a[z] = ldexpf(random_value(),(int)(z%5)*10-20);
            for (size_t z = 0; z < n*2; z++) x[z] = ldexpf(random_value(),(int)(z%5)*10-20);
            break;
        case 12: case 13:
            denominator = 0;
            for (size_t z = 0; z < n*n; z++) a[z] = ldexpf(random_value(),f == 12 ? -20 : 20);
            for (size_t z = 0; z < n*2; z++) x[z] = ldexpf(random_value(),f == 12 ? -20 : 20);
            break;
        case 14:
            denominator = 0; stress = 1;
            for (size_t i = 0; i < n; i++) for (size_t h = 0; h < n; h++)
                a[i*n+h] = ldexpf(random_value(),h < n/2 ? 0 : 24);
            for (size_t h = 0; h < n; h++) for (size_t j = 0; j < 2; j++)
                x[2*h+j] = ldexpf(random_value(),h < n/2 ? 0 : -24);
            break;
        }
        evaluate(names[f],seed,n,n,2,a,x,denominator,stress,1);
    }
    free(x); free(a);
}

static void reproducer(void) {
    const float a[] = {1,0,0,1}, x[] = {1,1,1,16777216};
    evaluate("identity_column_scale_repro",0,2,2,2,a,x,0,1,1);
}

static void legacy_dyadic(void) {
    /* Preserve the original 70 input pairs and their absolute tolerance.
     * The old oracle rounded to FP32; these checks now use independent FP64. */
    state = 42;
    for (size_t n = 2; n <= 128; n *= 2) {
        float *a = alloc(n*n,sizeof(*a)), *x = alloc(n*2,sizeof(*x));
        for (size_t iteration = 0; iteration < 10; iteration++) {
            uint32_t entering_state = state;
            for (size_t z = 0; z < n*n; z++) a[z] = (float)((int)(next() >> 24)-128)/32;
            for (size_t z = 0; z < n*2; z++) x[z] = (float)((int)(next() >> 24)-128)/32;
            evaluate("legacy_dyadic",entering_state,n,n,2,a,x,0,0,1);
        }
        free(x); free(a);
    }
}

int main(int argc, char **argv) {
    int strict = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i],"--strict-numerics")) strict = 1;
        else if (!strcmp(argv[i],"--csv") && !csv && i+1 < argc) {
            csv = fopen(argv[++i],"wx");
            if (!csv) { perror("CSV"); return 2; }
        } else { fprintf(stderr,"usage: %s [--csv PATH] [--strict-numerics]\n",argv[0]); return 2; }
    }
    if (csv) fputs("fixture,seed,N,K,M,backend,column,exact_denominator,stress,nonfinite,max_abs_error,relative_l2,max_abs_product_normalized_error,zero_reference_count,zero_reference_max_abs_error,top_k,top_k_recall,top_k_boundary_gap,numerical_gate\n",csv);
    /* IEEE special-value classification, separate from accuracy metrics. */
    const float left[]={1}, values[]={NAN,INFINITY,-INFINITY,FLT_TRUE_MIN};
    float special[4];
    tm_reference(1,1,4,left,values,special);
    check(isnan(special[0]) && special[1]==INFINITY && special[2]==-INFINITY &&
          special[3]==FLT_TRUE_MIN,"IEEE reference values");
    const float large[]={FLT_MAX}, scales[]={2,-2};
    tm_reference(1,1,2,large,scales,special);
    check(special[0]==INFINITY && special[1]==-INFINITY,"FP32 reference overflow");
    oracle_self_test(); invalid_shapes(); basis(); rectangular(); reproducer(); legacy_dyadic();
    const size_t sizes[] = {2,6,14,64,126,768};
    for (size_t n = 0; n < sizeof(sizes)/sizeof(*sizes); n++)
        for (size_t s = 0; s < sizeof(seeds)/sizeof(*seeds); s++) fixtures(sizes[n],seeds[s]);
    if (csv) {
        int failed = ferror(csv);
        if (fclose(csv) || failed) { fputs("CSV write failed\n",stderr); return 2; }
    }
    printf("%s: %zu cases; %zu analytical basis pairs; %zu exact output checks; %zu hard failures\n",
           failures ? "FAIL" : "PASS",cases,basis_cases,exact_checks,failures);
    printf("Numerical gate: %zu backend/column failures (normalized 1e-5; zero cancellation absolute 1e-5); %s\n",
           numerical_flags, numerical_flags ? "NOT APPROVED for general FP32 use" : "PASS");
    return failures ? 2 : (strict && numerical_flags) ? 1 : 0;
}
