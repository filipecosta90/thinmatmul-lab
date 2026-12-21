# EXP-007 · Hand-written NEON thin GEMM against Accelerate on M1 (2026-12-21)

**Status: registered, not yet measured.** Everything above "Results" was
committed before any timing of Accelerate. This is a follow-up engineering
experiment by one worker. There was no population ballot, so there are no
proposal or vote files to link.

## Claim, target and mechanism

Workload: `Y[B,N] = X[B,K] @ W[N,K].T` in FP32, row-major, with B in
{1, 2, 4, 8} and K, N independently in {256, 512, 768, 1024, 2048, 4096}.
That is 36 shapes per B and 144 cells.

**Claim.** On an Apple M1 a NEON kernel written with public intrinsics beats
the fastest public Accelerate call below some crossover in problem size, and
Accelerate wins above it.

**Predicted mechanism.** Accelerate pays a fixed cost per call (argument
checks, kernel selection and, for its matrix kernels, setting up the Apple
matrix coprocessor). Below the crossover that fixed cost is a visible share
of the call. Above it, Accelerate's higher arithmetic throughput per byte of
W decides, or both sides wait for memory.

**Candidate.** [thin_neon.c](thin_neon.c) is a dot-product kernel. A block of
R rows of W meets all B rows of X held in registers. Each step issues R×B
fused multiply-adds into 16 independent accumulator chains (four FMA pipes at
four cycles of latency). Remainders in K, N and B are handled, so any shape
is accepted. Three paths are timed:

- `neon_st`: one thread.
- `neon_mt_hot`: a persistent pool of one thread per performance core whose
  workers are already spinning when the call starts. This is the best case
  for threading and occupies three cores between calls.
- `neon_mt_cold`: the same pool with workers asleep on a condition variable,
  so the call pays the wake-up.

**Baseline.** Three public calls, each timed in every cell. The reference for
a cell is whichever has the lowest median.

- `accel_sgemv_rows`: one `cblas_sgemv` per row of X.
- `accel_sgemm`: `cblas_sgemm(NoTrans, Trans)` on the same buffers.
- `accel_sgemm_nb`: `cblas_sgemm` computing `W @ X.T` into an `[N,B]` result.
  X is transposed outside the timed region, which favors the baseline.

Accelerate's own threading is left at its default. No private interface and
no direct coprocessor instruction is used.

## Predictions and falsifiers, fixed before measuring

Gate, from [the protocol](../EXPERIMENTS.md): a cell is a WIN when the
paired median time change against the reference is a reduction of at least
2% and at least the cell's A/A noise floor. It is a LOSS for the same margin
in the other direction and a TIE otherwise. The noise floor is (largest run
median − smallest) / smallest over five same-binary runs, the larger of the
two backends compared. Warm, reused weights are the primary mode.

| | Prediction | Falsified when |
|---|---|---|
| P1 | `neon_st` wins at B = 1, K = N = 256 | That cell is a tie or loss |
| P2 | Every NEON path loses at B = 8, K = N = 4096 | Any path ties or wins there |
| P3 | The number of `neon_st` winning shapes does not grow with B | It grows from any B to the next |
| P4 | At K = N = 4096, `neon_st` streams W at ≥ 70% of the measured single-thread read rate for B in {1, 2} and below 50% for B = 8 | Either bound fails |
| P5 | Mechanism: in a fit `t = a + c·N·K` over the warm shapes with N·K ≤ 1024², the reference's intercept `a` exceeds `neon_st`'s by ≥ 1 µs at B = 1 | The difference is below 0.5 µs |
| P6 | Mechanism: a sampling profile of the reference alone at B = 1, K = N = 256 shows ≥ 10% of samples outside its hottest leaf symbol | Below 5% |

Verdict rule. REJECT if no `neon_st` cell wins. PARK if cells win but P5 or
P6 fails or cannot be measured, because the protocol does not promote an
unexplained gain. PROMOTE (as a separate opt-in entry point only) if a
winning region exists and both mechanism checks pass. P5 is a second timing
analysis and cannot establish the mechanism alone.

## Kernel variant

Four variants exist: two splits of the 16 chains between rows of W and
unrolling in K, each with and without software prefetch of the next row
block. A pilot (`bench tune`) times only these four against each other and
never calls Accelerate. The variant it selects is then fixed for all
registered runs and recorded under Results.

## Method

- Host: Apple M1 (4 performance + 4 efficiency cores, 16 GB), macOS 27.2.1,
  Apple clang 21.0.0, `-O3 -std=c11 -mcpu=apple-m1`. Base commit `85e3d7a`.
- **Shared development machine.** Other benchmark jobs ran on it during the
  session. Timing sections were serialized with a lock directory but
  background load was not controlled. Treat the noise floors as part of the
  result.
- Correctness first: `bench check` compares every variant, single-thread and
  pooled, with a double-accumulated oracle over odd shapes, padded leading
  dimensions, unaligned pointers and guard regions, plus an exact integer
  fixture. Every timed cell revalidates all six backends before timing and
  aborts on a normalized error above 1e-5.
- Timing: within a cell the six backends are interleaved in a shuffled,
  rotated order on identical data. Calls shorter than 50 µs are batched and
  each call is timed individually. Workers are confirmed asleep before every
  call except `neon_mt_hot`. Five fresh-process runs per mode.
- Modes: `warm` reuses one W. `cold` rotates through copies of W totalling
  more than 48 MB, so each call finds W outside the 12 MB L2 cache.
- Bandwidth: `bench bw` reads buffers of 64 KB to 256 MB with NEON loads on
  one thread. Reported kernel rates are N·K·4 bytes of W per call.

```bash
bash experiments/EXP-007/build.sh           # build/exp007
build/exp007 check
build/exp007 tune warm 0 150 1,2,4,8 256,512,768,1024,2048,4096 256,512,768,1024,2048,4096
BENCH_LOCK=/path/to/lockdir bash experiments/EXP-007/run.sh /fresh/output/dir VARIANT
```

## Results

Not yet measured.
