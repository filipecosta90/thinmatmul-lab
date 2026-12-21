# EXP-006 · Independent Apple Silicon replication

**Open question for M4 and M5 owners.** Does this experimental NumPy CPU
path run correctly and reduce latency on another Mac? The [M1](m1.json)
checked fallback. Only one M6 has supplied positive-path evidence here.
The [default-off patch](dual.patch) is unchanged from the M1 experiment.

## Run locally

Use a native arm64 terminal, macOS 15 or newer, recent Apple developer
tools with SME2 intrinsics, and native CPython 3.13 on PATH. The full
run needs GitHub and PyPI for the [pinned builds](README.md#run-on-a-mac).
Start from a quiet system on stable power. Keep other benchmarks idle.
Use a fresh destination and record the printed checkout revision.

```bash
git clone --depth 1 -b experiments/apple-silicon-m1 \
  https://github.com/filipecosta90/thinmatmul-lab.git thinmatmul-replication &&
cd thinmatmul-replication &&
git rev-parse HEAD &&
(set -C && bash experiments/EXP-006/run.sh --replicate > ../exp006-report.json)
```

Use the JSON only on successful exit. The script uploads nothing. To
share a result voluntarily, review the JSON first and include the lab
revision and any changes. Keep raw logs, paths and device identifiers
private. Preserve failures and slow runs. On failure, record the stage
and exit status. A failed build leaves the hypothesis open.

If the native check declines the mixed path, the extended run stops
before downloading dependencies. From the checkout run
`bash experiments/EXP-006/run.sh --numpy` to validate fallback instead.
Use `--native` for the offline C check alone. Neither a fallback run nor
a native-only check establishes a NumPy speedup.

## What could disprove the result?

1. **Dispatch and correctness.** Require 120 mixed products and 120
   instrumented shape checks for positive replication. The native test
   verifies sentinel preservation on decline. Diagnostic markers record
   attempted streaming entries and subsequent NEON calls. A wrong branch,
   overwritten canary, failed oracle or crash blocks promotion. Review
   floating-point byte differences separately from memory failures.
2. **Performance.** Compare uninstrumented builds. Check the FP32 paired
   medians against stock variation in both workloads. Inspect p95 losses,
   process CPU time and the FP64 control, which bypasses the kernel.
   A gain within noise, repeated tail losses or a similar shift on the
   control weakens the case. Report all four workloads even if only one
   improves.

## Reference run on M6, macOS 27

[Recorded data](m6.json) from the runner introduced with this report,
using [NumPy 180e319](https://github.com/numpy/numpy/tree/180e319f9a7303df7e6217a99ce11673465ca7a5)
and Accelerate. The diagnostic build confirmed all 120 eligible shapes.
Both builds passed 647 regression cases each and the selected NumPy
tests. Untimed output digests matched in 12 of 12 pairs for every case.

| Inputs | Stock µs | Trial µs | Median saved | p95 saved | Median wins | Stock spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 reused | 42.229 | 31.167 | 26.002% | 18.382% | 12/12 | 0.100% |
| FP32 rotating | 48.583 | 38.062 | 21.645% | 24.049% | 12/12 | 0.689% |
| FP64 reused | 71.645 | 71.667 | −0.058% | −0.085% | 4/12 | 0.176% |
| FP64 rotating | 89.521 | 89.438 | −0.186% | −0.004% | 5/12 | 1.961% |

One rotating FP64 pair lost over 2% at p95. No FP32 pair did so in this
run. The control medians fall inside stock variation. Earlier exploratory
work on this host also saw tail losses and FP64 slowdowns in other
workloads. This single size cannot resolve those observations.

## Measurement protocol

- [Sampler](replicate.py) times `X @ W.T` with X of shape (2, 768) and
  W of shape (768, 768). The inputs are 128-byte aligned and nonnegative.
  Reuse one pair or cycle through 32 prebuilt pairs. Rotation changes
  the working set without guaranteeing a cache miss. Output allocation
  is included. Check each input pair against double-precision einsum
  before warming up, with relative tolerance 2 × 768 × dtype epsilon.
- Five fresh stock processes use seed 419715. Then 12 fresh stock/trial
  pairs use matched seeds 419716–419727. Build order alternates and
  case order rotates every two pairs. Each case warms up for 96 calls,
  then measures 1,024 individual calls. Process CPU time covers the
  timing loop, including harness overhead. It does not measure energy.
- Microseconds are medians of process medians. In `replication.summary`,
  savings are medians of paired percentages, 100 × (1 − trial / stock),
  computed separately for median, nearest-rank p95 and CPU time per call.
  Positive means faster. The separate eight-pair top-level field
  `reused_768_latency_change_pct` uses the opposite sign, positive for
  slower. The two summaries use different samples.
- The exploratory median threshold requires at least 2% savings and more
  than the stock spread, 100 × (maximum / minimum − 1) of calibration
  medians. Calibration precedes the comparison and may miss later drift.
  The threshold supplies no confidence interval. The report retains
  calibration and pair aggregates for recomputation.

The same host informed kernel selection. Frequency, scheduling and thermal
state are uncontrolled. Independent machines and profiling are still
needed before generalizing the result or attributing a mechanism. This
study measures CPU matmul only and leaves the original Phase 1 numerical
failures unchanged.
