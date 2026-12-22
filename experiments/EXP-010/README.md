# EXP-010 · NumPy FP32 transpose copies on Apple Silicon

**22 December 2026 · Single-host timing result · Mechanism still open**

On one Apple M6, a 768 × 768 FP32 `W.T.copy()` took about 92 µs with the
experimental patch and 332 µs with stock NumPy. One copy followed by eight
matrix products also beat the fastest stock strategy in this workload.
A plain `X @ W.T` uses a transpose view and does not request this copy.

[NumPy commit](https://github.com/filipecosta90/numpy/commit/aa1a581310fb532e9e3420ca0e6fd8c90b82a243) ·
[Measured diff](patches/candidate.patch) · [Interactive A/B report](AB.html) ·
[Reproduce the measurements](paired/PLAN.md) · [All tables](data/)

Download `AB.html` and open it locally to explore all 11 comparisons and both runs.
The file contains the data, code diff and license. It works offline.
GitHub's file viewer shows the source.

## Why measure copies?

[Przemysław Uznański’s paper](https://github.com/izulin/thinmatmul) prompted
the lab to study thin matrix products. The [first FP32 experiment](../EXP-001/README.md)
failed numerical stress tests, including a 2 × 2 identity case. That failure
stands. In conventional NumPy workloads we then asked when it pays to
prepare a different memory layout for repeated use of the same matrix.

We adapted the [HDR workspace](https://github.com/redis-performance/hdr-agent-workspace)
approach of comparing alternatives and seeking independent checks. This is
a record of completed experiments. There was no formal population vote for
this patch. It changes copying in NumPy, leaves matrix multiplication intact
and makes no use of the paper’s algebraic construction.

## What changed

On macOS arm64 with Accelerate, a Meson link probe enables a call to
`vDSP_mtrans`. After NumPy normalizes iteration axes, the branch requires
exactly two axes of 64–4096 elements each, aligned dense storage in opposite
orders and identical native FP32 descriptors. It excludes same-value
casting. The caller handles overlap. Other assignments retain the existing
path. The 91 added lines cover C dispatch (26), build detection (20),
regression tests (29) and benchmarks (16).

## Results

Apple M6, 16 GB unified memory, native arm64 macOS 27.0.1, Python 3.13,
Apple Clang 21.0.0, Accelerate CPU. The newer NumPy base was
[6ee2b4eabb5a](https://github.com/numpy/numpy/commit/6ee2b4eabb5a56ffb1e702ddb5e48d3db7a9a988).
Each column lists run 1 / run 2. B is the row count of each input X.

| Operation with FP32 W of shape 768 × 768 | Stock µs | Patched µs | Paired time saved |
|---|---:|---:|---:|
| Same W.T.copy() API | 331.9 / 331.7 | 91.5 / 91.8 | 72.3% / 72.3% |
| Copy + eight B2 products vs best stock | 341.1 / 337.1 | 211.0 / 209.8 | 38.4% / 39.0% |
| Copy + eight B8 products vs best stock | 335.4 / 337.9 | 212.8 / 211.5 | 37.4% / 37.8% |

[Run 1](data/tipperf-1.csv) and [run 2](data/tipperf-2.csv) use five
disjoint seeds each. With two independent processes per build, each of 24
balanced rounds pairs the slower candidate duplicate with the faster
reference duplicate. For the last two rows the reference also takes the
best of direct transpose, retained view, explicit copy and contiguous
conversion. Count setup, all eight products with distinct inputs and
release. Copy-only timings average a loop. The bars show separate time
medians. Paired savings use medians of within-round ratios.

The copy savings across the five seeds ranged from 72.23–72.49% and
71.87–72.43% respectively. Duplicate disagreement was 1.66% and 2.01%.
These are descriptive ranges. See [the calculation](paired/summary.py).
The same diff on [180e319f9a73](https://github.com/numpy/numpy/commit/180e319f9a7303df7e6217a99ce11673465ca7a5)
saved 72.0% and 72.4% for the copy in the [original](data/repeat-1.csv)
and [repeat](data/repeat-2.csv) groups. A fresh five-seed
[runner check](data/roundtrip.csv) saved 72.5%.

## What would weaken the case?

- **Fallback overhead.** Each [discovery](data/survey-1.csv) and
  [holdout](data/survey-2.csv) grid had 769 cases. All 646 eligible cases
  cleared the [paired wall-time screen](survey/PLAN.md) in both groups.
  Among the 123 controls, 74 had small negative midpoint estimates twice.
  Repeating just the controls on the newer base found 68 such cases
  ([first](data/controls-1.csv), [second](data/controls-2.csv)). None met
  the strong loss threshold. Small overhead remains possible.
- **Reuse pattern.** Each extra 768² copy consumes 2.25 MiB. Interleaving
  16 weights produced no clear elapsed-time win against the best stock
  option. The strict comparison was 1.7–1.9% slower, within duplicate
  variation, and sequence p95 worsened by 5.5–6.6% across B2 and B8
  ([first](data/bank-1.csv), [second](data/bank-2.csv)).
- **Another process.** With four copies every 4 ms and both workers rotating
  32 weights, the neighboring process’s central p95 completion gap grew
  6.4% / 6.7%. With eight B2 products per copy the gap fell 2.8% / 2.3%.
  The peer ran stock FP64 products in 400 ms windows. These are intervals
  between completions, including scheduler delay. See [first](data/pressure-1.csv)
  and [second](data/pressure-2.csv).
- **Rejected alternatives.** Simple 32 × 32 C tiles had 58 flagged copy losses
  per initial group ([first](data/copyperf-1.csv), [second](data/copyperf-2.csv)).
  Portable 4 × 4 and explicit NEON kernels both lost at 257 × 1025
  ([first](data/unroll-1.csv), [second](data/unroll-2.csv)).
  The [NEON comparison](patches/neon.patch) belongs on a separate stock tree.

## Independent checks and limits

A separate instrumented build recorded every predicted fast-path call and
none of the 123 fallback controls in each grid. Timings used uninstrumented
builds. This checks routing. We have no matched sampling profiles or hardware
counters establishing the cause of the timing change. The stricter
[lab mechanism requirement](../EXPERIMENTS.md) remains open. A repeatable
loss on eligible shapes, a changed payload bit or a meaningful regression
in common fallback cases would challenge adoption.

On the newer base the installed core suite passed 39,428 tests with the
patch and 39,420 on stock. Both had 259 skips and 53 expected failures.
The selected no-BLAS suite passed 25,083 tests. These suites overlap.
All 20 benchmark parameter and method combinations ran directly. Full
NumPy CI and ASV were not run.

A raw-word oracle streamed all 2³² FP32 bit patterns in 2048² blocks through
both copy directions. Other tests cover swapped and reversed storage,
coalesced dimensions, masks, overlap, alignment and bounds. Copying was
bit-preserving in those checks. Switching layout may still change
multiplication rounding. No claim extends to other Mac models, GPUs or
application inference. There was no control of temperature, clock frequency
or CPU affinity. Independent hardware replication is still needed.

## Reproduction

From this directory, verify the published files without NumPy or network access.

```bash
python3 -I -B verify.py
```

This checks file hashes, the diff, 110 plotted values against the CSVs,
survey counts and the copy-only peer effect. It cannot recompute statistics
from private raw traces. For fresh measurements use a clean writable copy
and trusted offline dependencies.

1. Follow the [paired build and run commands](paired/PLAN.md). Apply the
   diff to the specified **uncommitted** NumPy working tree so the wheel
   reports its base revision. The linked fork commit is a source reference.
   Run the two pinned revisions in separate directories. Seeds start at
   860101 / 860106 and 970101 / 970106 respectively. The runner check used
   990201 on the first revision.
2. With the original revision also run the [shape sweep](survey/PLAN.md)
   and [weight lifetime study](bank/PLAN.md). Keep independent groups separate.
   Both use new local output directories. Earlier incomplete sweep attempts
   hit memory limits and were excluded. The protocol records the restart rules.
3. To exercise a specific build, use an isolated interpreter containing
   that wheel. Check the imported revision and backend before interpreting
   the result. The exhaustive pass is optional and streams over 32 GiB.

```bash
python3 -I -B checks/test_normalized.py
python3 -I -B checks/test_copyguard.py
python3 -I -B checks/test_copyguard.py --all-payloads
```

[Data guide](data/README.md) lists the separate exploratory studies published
as summary tables. No local environments, wheels, machine manifests, agent
transcripts or raw process logs are included.

## Attribution

OpenAI Codex generated the experimental code and assisted with benchmarking,
validation and documentation. The changes are experimental. The lab ships
no NumPy wheels or Apple framework binaries. The patches and HTML contain
NumPy source context under the [NumPy BSD license](patches/NUMPY-LICENSE.txt).
See [project attribution](../../docs/ATTRIBUTION.md) for the paper and
the license covering original lab material.
