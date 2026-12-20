# Two-column FP32 multiplication on Apple M6

The experimental packed NEON circuit lost to two Accelerate SGEMV calls in
**all 28 supported replication processes**. Even with packing excluded, the
circuit took 3.92–4.26 times as long at size 768 and 2.61 times as long at
4096 with one weight matrix. Packing therefore has no break-even against that
control in these runs. No crossover was observed within the tested range.

## CPU measurements

These are historical results from 18 December 2026 on a Mac mini, Apple M6,
arm64, 16 GB unified memory, macOS 27.0.1, SDK 27.0 and Apple Clang 21.0.0.
The experiment used C11, `-O3`, modern Accelerate LP64 and FP32 arrays
`W[N,K] × X[K,2] → Y[N,2]`. The public code adds safety checks after these
measurements. The times below describe the measured versions.

| N = K | Weight matrices | Paired SGEMV, µs | Packed NEON, µs | Paired time ratio |
|---:|---:|---:|---:|---:|
| 768 | 1 | 15.083–15.292 | 60.125–60.833 | 3.921–4.259 |
| 4096 | 1 | 975.625–980.500 | 2547.417–2569.333 | 2.609–2.610 |
| 768 | 64 | 16.625–17.083 | 61.167–62.250 | 3.642–3.707 |
| 4096 | 4 | 985.167–1003.250 | 2539.625–2544.000 | 2.527–2.578 |

Each range spans three process medians. Ratios divide candidate time by
control time **within each trial** before taking the median. SGEMV was the
fastest conventional control in all 34 processes. Six processes used shapes
unsupported by the candidate. The NEON executor improved on the original
scalar executor using the same packed plan. Its paired time ratios against
that executor were 0.1991–0.2020 at 768 and 0.2296–0.2314 at 4096, pool 1.

The replication used 24,300 timing samples and 4,128 per-column FP64 checks.
Each process validated signed random inputs, warmed up each backend five times
per weight matrix, then ran 81 trials (135 for the 64-member pool). A seeded
shuffle and cyclic rotations balanced order. Each trial shared the same pool
member across backends. No outliers were removed. The main seed was 123.
Seeds 42 and 2654435769 also change order and are separate challenges.
Intervals resample whole order cycles 2,000 times within one process.
Envelopes across three intervals describe variation within this session.
Frequency, thermals and core placement were uncontrolled. Rotating matrices
does not guarantee cold caches. RSS includes controls and validation.

## Numerical counterexample

For identity weights, exact multiplication must return the input unchanged.
The measured FP32 Section 2 example gave the following result.

| Matrix | First row | Second row |
|---|---|---|
| Input and exact output | 1, 1 | 1, 16777216 |
| paper2 output | 0, 0 | 1, 16777214 |

Adding one to 2²⁴ in FP32 loses the unit before the marginal correction.
This illustrates a floating-point failure of the evaluation order. The
identity in exact arithmetic and the general theorem are separate questions.
Phase 1 had 91 failing backend/column checks at O3, O2 and Os and 90 with
contraction off. In the expanded native O3 suite all 425,711 exact comparisons
passed, yet four paper variants each had 91 numerical failures. At N=768,
seed 42 and unequal column scales, the packed NEON candidate had relative
L2 error 8.20593 and zero synthetic top-five recall on the small column.

## Earlier experiments and missing evidence

Phase 2 tested allocation, scratch reuse and packing. Phase 4 tested packed
NEON. Four initial tiny-case timings failed at timer resolution. The final
sweep timed 128 calls per sample when N×K was below 256, one call otherwise.
The batched values are per-call averages. The [research log](../../docs/RESEARCH.md)
records the earlier controls, setup costs and negative results.

MLX and mlx-metal 0.32.5 could not access Metal. **All 432 configurations
were skipped. There were zero GPU samples.** A separate memory plan admitted
420 cases and flagged 12 over budget. MPS, actual inference, model quality
and GPU performance were unmeasured in that run.
The [20 December GPU follow-up](gpu/README.md) reports new Metal measurements. There is no paper-kernel integration
with MLX, GGML, llama.cpp or Ollama.

## Data and reproduction

- [Phase 1 O3 failures](phase1-failures.csv), [identity sweep](identity.csv)
  and [expanded O3 failures](phase6-failures.csv) preserve individual errors.
  A `nan` ranking gap can indicate an unavailable top-k boundary.
- [Phase 2 sweep](phase2-sweep.csv), [repeats](phase2-repeats.csv) and
  [Phase 4 sweep](phase4-sweep.csv) give backend medians. Their descriptive
  intervals use paired trial resampling against the fastest observed control.
- [Phase 5 process summaries](phase5-processes.csv) use the same trial
  estimator. [Candidate ratios](phase5-ratios.csv) give the cycle analysis
  against paired SGEMV and the scalar plan. [Primary comparisons](comparisons.csv)
  include adjacent sizes, setup, errors and memory. Blank break-even values
  mean no positive saving.
- [Historical source hashes](historical-sources.json) identify measured files.
  Raw logs, archived binaries and machine manifests are retained privately.
  Run the [reproduction commands](../../docs/REPRODUCIBILITY.md) on a fresh
  checkout to generate new observations and compare them separately.
