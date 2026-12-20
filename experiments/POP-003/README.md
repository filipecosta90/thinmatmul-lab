# POP-003 · Dense FP32 on Metal, 20 December 2026

**Accuracy passed in the tested domain.** For the 64×64, M=2 reproduction,
the worst normalized error was 0.00032215 with stock MLX and TF32 enabled,
8.41×10⁻⁸ with TF32 disabled, and 3.64×10⁻⁸ with the selected Metal kernel.
The limit stayed at 10⁻⁵. For ordinary FP32 projections on this machine,
start with stock MLX and `MLX_ENABLE_TF32=0`. The paper's CPU circuit and
its identity counterexample are separate experiments.

## Decision and controls

The [brief](population/brief.md) called for full-width FP32 operands.
[SIMD sum](population/proposal-1.md), [64 threads](population/proposal-2.md)
and [32 threads](population/proposal-3.md) received rank sums of 4, 3 and 2
respectively. The [ballot](population/votes.md) selected the third proposal.
Each output gets 32 threads, each thread accumulates strided products using
FP32 FMA, and five fixed additions along each path combine the partials.
Shared-memory barriers are unconditional. Safe math and contiguous inputs
are requested. The launcher rejects mismatched shapes, M outside 1–8,
K or N outside 1–768, and non-FP32 inputs. The experiment implements
ordinary dot products. No default backend changed.

[MLX 0.32.5 enables TF32 by default](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/utils.h#L196-L198).
Its [dense](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/matmul.cpp#L964-L966)
and [quantized](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/quantized.cpp#L1215-L1220)
dispatch decisions can depend on that setting. We added an unmodified stock
control with TF32 disabled. The custom kernel also ran with TF32 disabled.
The setting affects eligibility. Source code
alone cannot identify the instructions that ran.

## Two accuracy checks

1. [FP64 comparison](accuracy.csv) uses the original dense fixtures and the
   compensated C oracle. The eight square cases use N=K=64 or 768 and
   M=1,2,4,8. Each input shape is generated separately. All three paths
   share the same materialized buffers, with uniform weights bounded by
   ±√(3/K), key 123, and activations in [−1,1], key 7124. Stock with TF32
   enabled passed both M=1 cases and failed the other six. Disabling TF32
   and using the custom kernel each passed all eight. Their worst normalized
   errors were 1.30×10⁻⁷ and 4.28×10⁻⁸ respectively.
2. [Analytical projections](selectors.csv) use one nonzero product per
   output. Put 1+2⁻¹¹ at weight position zero and 1 at activation position
   zero. Every other entry is zero. At N=K=64 and M=2 the exact answer
   1.00048828125 became 1 with TF32 enabled. Both alternatives returned
   1.00048828125. A single product rules out summation order alone.
   For each operand the probes test 14 values at the first and last
   reduction positions. We extended coverage after preflight to K=65,
   N=7 and the full 768 square. Across the three shapes and four row
   counts, each alternative passed all 672 probes. With TF32 enabled,
   504 failed. At each affected size, 26 of 28 trials per operand matched
   rounding to ten fraction bits with ties to even. This does not establish
   a particular rounding rule or conversion stage.

The additional [INT4 diagnostic](int4-probe.csv) puts a single one in the
low nibble, with unit scales, zero biases and the same low-bit activation.
This bypasses weight quantization. With TF32 enabled, M=8 lost that bit for
4096×4096 and K=17408, N=5120. With TF32 disabled, all 16 cases passed.
These are exactly representable inputs. They say nothing about quality loss
from compressing real weights.

## Latency and mechanism

**Reject the speed claim.** None of eight rows cleared its noise floor.
Across the seven calibration processes, floors ranged from 14.06% to
50.12%. The largest observed paired reduction was 2.87% at 64×64, M=8
against a 20.67% floor. At 768×768, M=8 the paired median indicated a
12.91% slowdown. The high variability limits what can be resolved.
No row triggered the separate regression veto.

[Timing data](timing.csv) compare only the two paths that passed both
accuracy checks. Seven fresh processes each measured 31 stock calls per
shape after ten warmups per path. The noise floor is the range of those
seven medians divided by the smallest. A separate process measured 62
pairs per row, evenly balancing order with seed 123. A host clock includes
graph construction, evaluation and stream synchronization. Every timed
result is compared with its validated output after the clock stops.
The paired reduction is 100 × (1 − median(candidate/control)). Quartiles
describe pair dispersion. They are not confidence limits. Require a reduction of at least
2% that also exceeds the noise floor. No row may regress by more than
its floor plus one percentage point. Require independent profile confirmation.

Separate process-local Metal captures at N=K=768 and M=8 showed split-K
GEMM and accumulation labels for stock with TF32 disabled, and the custom
kernel label in its own capture. At 64×64 the M=1 stock capture included
a GEMV label. M=2 captures did not resolve a specific kernel name.
One capture per path provides no sampling distribution, hardware counters
or causal speed attribution. The round specified a numerical hypothesis.
No performance mechanism was preregistered. Keep the kernel experimental.

## Reproduce

On Apple M6, 16 GB, macOS 27.0.1 arm64, CPython 3.13, MLX and mlx-metal
0.32.5, Apple Clang 21.0.0, use the [installation instructions](../../docs/MLX_BASELINE.md).
Use a new private destination. No network or model is needed once installed.

```sh
python3 -I scripts/install-mlx.py --check
.venv-mlx/bin/python -IB experiments/POP-003/run.py --output results/local/pop3
.venv-mlx/bin/python -IB experiments/POP-003/int4_probe.py
```

Add `--validate-only` to skip timings and child processes. The C oracle uses
C11, O2, no fast math and FP contraction disabled. The [source digests](sources.json)
identify the code. Private manifests and traces stay outside the release.
See the [full baseline sweep](../../results/public/gpu/README.md) for larger
dimensions. The custom kernel has no evidence at those dimensions.
Further tests should challenge cancellation and extreme exponents with
independent seeds. One reproducible miss rejects the proposed accuracy
domain. No inference, subnormal handling or general reliability claim follows.
