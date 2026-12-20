# MLX on Apple M6 · 20 December 2026

This is a new run of the ordinary projection baseline on Metal. The
[overnight record](../README.md) retains its 432 device skips. The CPU
Accelerate experiments, FP32 paper circuit and packed-plan failures are
independent of this GPU follow-up.

## Results

**All 144 FP32 configurations passed with TF32 disabled.** The largest
normalized error among gated FP32 checks was 2.73×10⁻⁷. The 288 FP16
and BF16 configurations passed with the default settings. Together these
cover all 432 cases across separate runs. No single run passed all 432.

The [case table](cases.csv) separates three runs. A case is one shape,
activation dtype, backend, weight reuse policy, row count and execution
mode. Timings are synchronized host microseconds per projection. Blank
timings mean the case never reached steady-state measurement.

| Run | MLX TF32 | Budget | Measured | Blocked by validation | Memory skips | Samples |
|---|---|---:|---:|---:|---:|---:|
| default, all activation types | on | 2 GiB | 312 | 108 | 12 | 9,672 |
| extra, rotating dense FP32 rectangle | on | 3 GiB | 0 | 12 | 0 | 0 |
| off, all FP32 cases | off | 3 GiB | 144 | 0 | 0 | 4,464 |

All 288 FP16/BF16 cases reached timing. With TF32 enabled, the only
FP32 cases reaching timing were the 24 affine INT4 cases at 768×768.
The original 2 GiB admission limit skipped the rotating dense FP32
rectangle. With 3 GiB, it reached validation and failed at a worst pool
error of 6.81×10⁻⁵. This completes the coverage of all 432 configurations
without reclassifying the original skips. The extra rows and any FP32
reruns overlap the original design and must not be added as distinct cases.

The same 1,216 FP32 pool row identifiers were checked with both settings.
With TF32 enabled, 536 of 536 dense rows and 136 of 680 INT4 rows exceeded
the gate. With TF32 disabled, all passed. Peak normalized pool errors fell
from 1.48×10⁻⁴ to 2.39×10⁻⁷ for dense and from 7.55×10⁻⁵ to 2.69×10⁻⁸
for INT4. Pool inputs use M=8.

## Why entire groups failed

Each weight pool is compared with compensated FP64 at M=8, including both
directions of rectangular dependent chains. A single failure blocks all
12 M/mode combinations sharing that pool. The repeated group maximum is
the largest per-output absolute error divided by its sum of absolute
products, with a denominator floor of 10⁻³⁰. It does not estimate the
error of each individual case. For example, the separate small square
tests passed at M=1 and failed at M=2 with TF32 enabled. A memory skip
has no observed error. Failed groups have no steady-state timings.

For dense FP32 and FP32 activations with affine INT4 weights, the normalized
and zero-reference absolute tolerances were 10⁻⁵. FP16 and BF16 used 0.01
and 0.06 respectively. The INT4 reference decodes the actual codes,
scales and biases. Quantization loss relative to dense weights was tracked
separately. See [POP-003](../../../experiments/POP-003/README.md) for the
precision controls and analytical counterexamples.

## Conditions and limits

Apple M6 Mac mini, 16 GB unified memory, macOS 27.0.1 arm64, CPython 3.13,
MLX and mlx-metal 0.32.5, Apple Clang 21.0.0. The [source digests](../../../experiments/POP-003/sources.json)
identify the runner and oracle. The [method](../../../docs/MLX_BASELINE.md)
uses seed 123, five warmups per physical member per case, and 31 samples.
Single measurements time one projection. Dependent and independent blocks
time eight and divide by eight. Rectangular dependent chains alternate
directions. The host clock includes graph creation, dispatch, evaluation
and synchronization. First-use, validation, weight generation and
quantization are excluded. Inputs at each M are checked on the first
member. Full chains and all input/member combinations have no exhaustive
oracle comparison. Rotating weights do not guarantee cold caches.

Short diagnostics also ran during pool or input validation of the default
sweep. No competing measurement campaign was intentionally scheduled.
Thermal and scheduling effects remain possible. These separate sweeps are
descriptive. They do not establish comparative speed, model quality, GPU-only
duration or a benefit for the paper algorithm.

## Reproduce from the lab root

Use the [pinned environment](../../../docs/MLX_BASELINE.md) and a fresh
private directory. Run each command separately and retain nonzero outcomes.
The first two sweeps are expected to exit 1 on this setup because validation
fails. Inspect statuses before summarizing. The 3 GiB budget is a separate
admission estimate for the 16 GB test host, never a hard RSS limit.

```sh
umask 077
d=results/local/gpu-replay
mkdir -p results/local
mkdir "$d"
py=.venv-mlx/bin/python
MLX_ENABLE_TF32=1 "$py" -IB bench/mlx_baseline.py --output "$d/default"
MLX_ENABLE_TF32=1 "$py" -IB bench/mlx_baseline.py --output "$d/extra" \
  --max-bytes 3221225472 --dtypes float32 --shapes 5120x17408 \
  --cache-modes rotating --backends dense
MLX_ENABLE_TF32=0 "$py" -IB bench/mlx_baseline.py --output "$d/off" \
  --max-bytes 3221225472 --dtypes float32
python3 -IB experiments/POP-003/summarize.py "$d" "$d/cases.csv"
```

The original default invocation used the installed default of 1. The
replay sets it explicitly. Record that flag when collecting new data.
The baseline manifests omit shell environment variables. The summarizer
checks the shapes, source hashes, case records and raw trial values.
Run labels rely on the commands used and cannot prove the TF32 setting.
