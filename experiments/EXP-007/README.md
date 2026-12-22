# EXP-007 · Hand-written NEON thin GEMM against Accelerate on M1 (2026-12-21)

**REJECT the registered claim. PARK two unpredicted gains.** A single-thread
NEON kernel does not beat Accelerate at small sizes on an M1. With warm
weights that fit the L2 cache it ranges from a tie (B = 4) to 2.9 times
slower (B = 1 and 8). It was faster
only where nobody predicted: once W no longer comes from L2, and with a
four-thread pool. See [Results](#results).

Everything from "Claim" to "Method" was committed in `4a70aa7` before any
timing of Accelerate and is unchanged except for the marked note under
"Kernel variant". This is a follow-up engineering experiment by one worker.
There was no population ballot, so there are no proposal or vote files.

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

*Note added after the pilot, before the registered runs.* The first pilot
showed the alternative split was slower for B = 8 and for cold weights, so
it was removed. The four variants in the code are now prefetch policies for
the one remaining split: none, next row block, and next row block capped at
1 KB or 4 KB ahead.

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

Data: [results.csv](results/m1/results.csv) (all 144 cells, both modes,
three candidates), the [full report](results/m1/report.md) with every K×N
grid, the 40 per-run sweeps beside it, [host.json](results/m1/host.json)
and [bandwidth.csv](results/m1/bandwidth.csv). Kernel source at the
registered runs is this commit's [thin_neon.c](thin_neon.c). To recompute
the tables, run `python3 experiments/EXP-007/analyze.py experiments/EXP-007/results/m1`
(it rewrites `results.csv` and `summary.json` in place).

### Correctness

`bench check` passed 11,672 cases with a largest normalized error of
1.45e-7. Across the timed cells the largest NEON normalized error was
9.1e-8. The largest plain relative error `|y − ref| / |ref|` was 0.065 for
NEON and 0.12 for Accelerate. Both come from outputs that nearly cancel, so
the normalized figure is the meaningful one.

### Pilot

Software prefetch did not help overall. Against no prefetch, the geometric
mean time ratio over 36 shapes was 0.99 to 1.05 warm for every policy and B.
The one large effect was K = 1024 with cold weights, where the 1 KB policy
was 20% faster. Variant 0, no prefetch, was fixed for the registered runs.
The pilot numbers are exploratory and were not kept.

### Noise

Five same-binary runs per mode. The machine was shared with other benchmark
jobs. The median A/A noise floor per cell for `neon_st` was **18.6% warm**
and **6.6% cold**, with single cells as high as 183%. Warm-mode differences
smaller than about 20% are not resolved by this data.

### Single thread, warm weights, K = N (the registered primary comparison)

| B | K = N | Best Accelerate | Baseline µs | `neon_st` µs | Paired median change | Noise floor | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | 256 | sgemm | 1.8 | 4.1 | +125.7% | 12.4% | LOSS |
| 1 | 512 | sgemm | 6.8 | 16.4 | +140.9% | 18.6% | LOSS |
| 1 | 768 | sgemv rows | 14.8 | 36.4 | +147.8% | 13.1% | LOSS |
| 1 | 1024 | sgemv rows | 29.3 | 70.7 | +164.7% | 24.3% | LOSS |
| 1 | 2048 | sgemv rows | 361.8 | 434.9 | +15.9% | 24.8% | TIE |
| 1 | 4096 | sgemv rows | 2297.5 | 2222.5 | −8.6% | 41.0% | TIE |
| 2 | 256 | sgemv rows | 3.7 | 4.8 | +29.3% | 14.9% | LOSS |
| 2 | 512 | sgemv rows | 13.7 | 18.7 | +38.1% | 12.1% | LOSS |
| 2 | 768 | sgemv rows | 30.6 | 42.1 | +41.4% | 13.8% | LOSS |
| 2 | 1024 | sgemv rows | 51.1 | 75.2 | +47.5% | 19.0% | LOSS |
| 2 | 2048 | sgemv rows | 781.3 | 479.9 | −39.7% | 22.0% | WIN |
| 2 | 4096 | sgemv rows | 4098.5 | 1938.3 | −51.9% | 8.2% | WIN |
| 4 | 256 | sgemm | 6.4 | 6.8 | +8.1% | 9.3% | TIE |
| 4 | 512 | sgemm | 23.6 | 26.5 | +12.2% | 19.9% | TIE |
| 4 | 768 | sgemm | 49.7 | 57.4 | +15.8% | 13.1% | LOSS |
| 4 | 1024 | sgemv rows | 106.5 | 103.6 | +2.8% | 17.6% | TIE |
| 4 | 2048 | sgemm | 904.6 | 581.7 | −34.0% | 28.4% | WIN |
| 4 | 4096 | sgemm (N×B) | 4499.9 | 2433.1 | −47.3% | 20.8% | WIN |
| 8 | 256 | sgemm | 6.5 | 14.4 | +121.9% | 13.4% | LOSS |
| 8 | 512 | sgemm | 25.8 | 57.1 | +133.7% | 19.4% | LOSS |
| 8 | 768 | sgemm | 55.6 | 137.0 | +161.3% | 17.5% | LOSS |
| 8 | 1024 | sgemm (N×B) | 119.6 | 231.5 | +91.0% | 22.5% | LOSS |
| 8 | 2048 | sgemm | 844.4 | 992.4 | +15.9% | 18.4% | TIE |
| 8 | 4096 | sgemm (N×B) | 4555.3 | 5532.1 | +21.1% | 8.6% | LOSS |

### Crossover map

Win / tie / loss counts over the 36 shapes per B.

| Mode | Candidate | B = 1 | B = 2 | B = 4 | B = 8 |
|---|---|---|---|---|---|
| warm | `neon_st` | 0 / 12 / 24 | 6 / 9 / 21 | 5 / 26 / 5 | 0 / 3 / 33 |
| warm | `neon_mt_hot` | 14 / 22 / 0 | 32 / 4 / 0 | 34 / 2 / 0 | 33 / 3 / 0 |
| warm | `neon_mt_cold` | 5 / 11 / 20 | 17 / 16 / 3 | 28 / 6 / 2 | 15 / 13 / 8 |
| cold | `neon_st` | 17 / 5 / 14 | 30 / 1 / 5 | 32 / 0 / 4 | 10 / 11 / 15 |
| cold | `neon_mt_hot` | 31 / 5 / 0 | 36 / 0 / 0 | 36 / 0 / 0 | 36 / 0 / 0 |
| cold | `neon_mt_cold` | 24 / 6 / 6 | 31 / 1 / 4 | 34 / 1 / 1 | 35 / 0 / 1 |

Where the boundaries fall:

- **Warm, one thread.** The crossover is the opposite of the hypothesis and
  sits at the L2 capacity. While W (N·K·4 bytes) fits the 12 MB L2,
  Accelerate wins for B = 1, 2 and 8 and roughly ties for B = 4. Once W is
  about 16 MB or more, `neon_st` wins for B = 2 and 4 by 34% to 54%, ties
  for B = 1 and still loses or ties for B = 8.
- **Cold, one thread.** `neon_st` wins most shapes for B = 2 and 4 (mostly
  15% to 61% faster) and about half for B = 1. It loses most of K = 1024
  for B ≤ 4, where its rate drops to 17 to 21 GB/s, and K = 4096 for B = 8.
- **Pool already spinning.** Never slower than Accelerate beyond noise. On
  the diagonal it is 23% to 72% faster, except cold B = 1 at 256², a tie.
  It occupies three more cores, also between calls.
- **Pool asleep.** Waking costs roughly 10 µs. It loses below about
  K = N = 512 and wins above about 768 (warm B = 1 needs 2048).

### Bandwidth

Single-thread NEON read rate from the probe: 129 GB/s at 64 KB (L1),
84 GB/s at 1 to 4 MB (L2), 73 GB/s at 8 MB, and for 64 to 256 MB a best of
58 to 62 GB/s with medians of 43 to 50 GB/s (memory).

| Regime | Accelerate, GB/s of W | `neon_st` | `neon_mt_hot` |
|---|---|---|---|
| W in L2, B = 1 (256² to 1024²) | 140 to 160 | 59 to 65 | 197 to 232 |
| W in L2, B = 8 | 35 to 42 | 17 to 18 | 58 to 64 |
| W = 64 MB, B = 1 | 29 (warm), 34 (cold) | 30, 38 | 47, 56 |
| W = 64 MB, B = 2 | 16 | 35 | 57 |
| W = 64 MB, B = 8 | 15 | 11 to 12 | 42 |

Reading:

1. In L2 with B = 1 or 2, `neon_st` runs at 65% to 77% of the NEON L2 read
   rate. It is bound by how fast one core's NEON loads can pull lines out of
   L2, not by arithmetic. Accelerate reads the same data at about 150 GB/s,
   which is 1.8 times the best rate any single-thread NEON load loop reached
   here. No NEON loop on one core can close that gap.
2. With B = 8 the kernel is arithmetic bound at about 18 GB/s of W in every
   regime (roughly 36 billion multiply-adds per second), and Accelerate's
   matrix kernel is twice as fast in L2.
3. From memory, `neon_st` reaches 30 to 38 GB/s for B ≤ 2, about half to two
   thirds of the probe's best rate. It is not fully bandwidth bound. Four
   threads reach 47 to 57 GB/s, which is the probe's single-thread ceiling,
   so the pool is memory bound at 4096².
4. Accelerate from memory is slow for thin shapes. `sgemv` per row reads W
   once per row of X (16 GB/s effective at B = 2), and `sgemm` reaches only
   14 to 15 GB/s for B = 4 and 8. That, and not anything clever in the NEON
   kernel, is where the out-of-cache wins come from.

### Predictions

| | Outcome |
|---|---|
| P1 | **Falsified.** B = 1, K = N = 256: +125.7%, a loss |
| P2 | **Falsified.** `neon_st` lost (+21.1%, floor 8.6%) but both pool paths won at B = 8, K = N = 4096 (−65.2% and −64.1%) |
| P3 | **Falsified.** Warm `neon_st` wins went 0, 6, 5, 0 for B = 1, 2, 4, 8 |
| P4 | **Falsified** for the first bound: 30 to 38 GB/s at B = 1 and 35 GB/s at B = 2 against a probe best of 58 to 62 GB/s (49% to 65%). The B = 8 bound held (11 to 12 GB/s) |
| P5 | **Not supported.** Intercept differences were +0.69, +1.12, −1.78 and +2.67 µs for B = 1, 2, 4, 8, with negative fitted intercepts on both sides. The slopes decide: 25 ps per element for Accelerate against 65 ps for NEON at B = 1 |
| P6 | **Could not be measured as defined.** `sample` does not resolve the leaf symbols inside libBLAS. By address, 86% of 1,929 samples of `sgemm` at B = 1, 256² fell in two adjacent 4 KB pages, 11% in a second pair and 3.4% in `BLASStateRetain`/`BLASStateRelease`. A fixed cost of at most 14% of a 1.9 µs call cannot produce a NEON win |

The profiles also showed no Accelerate worker threads, and setting
`VECLIB_MAXIMUM_THREADS=1` left its times unchanged (1.66 µs at B = 1, 256²
and 4.6 to 4.7 ms at B = 8, 4096² either way). The pool comparisons are
therefore four cores against one.

### Verdict

- **REJECT** the registered claim. Accelerate's per-call cost is small, and
  in L2 its kernel reads and multiplies about twice as fast as NEON can on
  one core. Do not replace Accelerate with a single-thread NEON kernel for
  warm weights that fit L2.
- **PARK** the single-thread out-of-cache win (B = 2 and 4, W ≥ 16 MB warm,
  most cold shapes). It is large and passed the gate, but it was not
  predicted, the mechanism in point 4 above rests on timing alone, and the
  K = 1024 cold loss shows the kernel is not yet robust.
- **PARK** the pooled paths. The gains are 23% to 72% but buy speed with
  three more cores, the hot pool burns them between calls, and no
  energy or system-load cost was measured.
- Nothing in `src/` changed. No result here covers an M6.

### Missing evidence and limits

- Warm-mode noise floors of 10% to 40% on a shared machine. Rerun on an idle
  machine before quoting any warm figure below about 20%.
- No hardware counters. The L2 and memory explanations come from rates and
  the read probe.
- Only B in {1, 2, 4, 8}. Other B work but stream W more than once.
- X and Y stay warm in both modes. Only W is rotated.
- The plain relative error is reported but the gate used normalized error.

### Rejected alternatives

- Software prefetch (three policies) and a second row/unroll split, both
  dropped in the pilot.
- Using undocumented coprocessor instructions directly: not permitted.

## Next experiments

**M1**

1. Registered confirmation of the out-of-cache win. Claim: for B in {2, 4}
   and W ≥ 16 MB, `neon_st` is at least 25% faster than the best Accelerate
   call on an idle machine. Falsifier: any such cell under 10%.
2. Fix K = 1024 from memory. Four row streams exactly 4 KB apart drop to
   17 to 21 GB/s. Try one row stream with 16 chains for B = 1, staggered
   row starts, or the 1 KB prefetch only when K is a multiple of 1024.
   Target: at least 35 GB/s cold at K = 1024 with no loss elsewhere.
3. Hybrid dispatch: Accelerate while W fits L2 and B is 1, 2 or 8, NEON
   otherwise. It should never lose by more than noise across the 144 cells.
4. Price the pool: a bounded spin (for example 50 µs) before sleeping,
   measured against call spacing, with energy from `powermetrics` if
   permitted.

**M6** (not run; this worker has no access)

`bash experiments/EXP-007/run.sh /fresh/dir 0` runs unchanged on any Apple
Silicon Mac. It uses no SME and no M1-only instruction, checks correctness
first and writes the same tables. Prediction: on an M6 the warm in-L2 loss
of `neon_st` at B = 1 and 8 is at least as large as on the M1 (at least +100%
on the diagonal up to 1024), because Accelerate there uses SME2 with 512-bit
vectors. Falsifier: `neon_st` within 20% of Accelerate at B = 1,
K = N = 768 warm. Second prediction: the out-of-cache win for B = 2 and 4 at
4096² persists at 25% or more, because it comes from how often Accelerate
passes over W and not from the instruction set. Falsifier: under 10%.
[EXP-006](../EXP-006/README.md) remains the relevant SME2 path for that
machine.
