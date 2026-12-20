# MLX baseline: running and interpreting phase 3

`bench/mlx_baseline.py` implements the phase-3 experiment driver. It needs an
MLX environment with accessible Metal and a C11 compiler.
The benchmark itself does not install packages. The [historical run](../results/public/README.md)
had no accessible Metal device and skipped all 432 configurations.

## Install on Apple Silicon

Use a trusted checkout, macOS 14 or newer and a native, standard CPython
3.11–3.14 with venv and pip. Run from the repository root without sudo.

```sh
python3 -I scripts/install-mlx.py
python3 -I scripts/install-mlx.py --check
```

The installer creates a private `.venv-mlx/` under the checkout and installs
MLX and mlx-metal 0.32.5. It permits only pinned, SHA-256-checked wheels from
PyPI. Installation needs internet access. Reuse the same Python executable
when rerunning it. The offline check verifies package consistency and a
synchronized 8×8 FP32 multiplication on an explicit GPU stream. An existing
unmanaged directory or a symlink is refused. The installer never deletes an
environment. Use a fresh trusted checkout if an older environment conflicts.

Optional language-model support uses a separate environment with the same
GPU packages and mlx-lm 0.32.2. The check imports it offline. No credentials,
model weights or language-model integration are required for the benchmark.

```sh
python3 -I scripts/install-mlx.py --with-lm
python3 -I scripts/install-mlx.py --with-lm --check
```

On 20 December 2026 both installers passed on Apple M6 with Python 3.13.
A follow-up validation-only check on 64×64, M=2, seed 123, warm, single
mode passed INT4. Dense FP32 exceeded the 1e-5 gate with normalized errors
of 0.00026024 and 0.00032215. The installation probe checks GPU availability
and a known small result. It cannot certify accuracy for other workloads.

### FP32 follow-up

For the same dense case with `MLX_ENABLE_TF32=0`, the two normalized errors
were 8.40934×10⁻⁸ and 6.62463×10⁻⁸. The INT4 values were unchanged on that
small input. See [POP-003](../experiments/POP-003/README.md) for independent
analytical checks and the [later sweep](../results/public/gpu/README.md)
for larger shapes. Keep the environment setting explicit when comparing runs.

```sh
bash scripts/check-mlx-fp32.sh
# Optional longer run with the 16 GB host's 3 GiB admission budget
bash scripts/check-mlx-fp32.sh --full
```

## Run the driver

Use `.venv-mlx/bin/python` or the explicit interpreter of an existing
trusted MLX environment. Each output directory must be new.

```sh
python3 scripts/run-mlx-checks.py results/local/mlx-cpu-checks
python3 bench/mlx_baseline.py --output results/local/mlx-plan --plan-only

# Small real-device correctness check first, in a Metal-enabled session.
.venv-mlx/bin/python bench/mlx_baseline.py \
  --output results/local/mlx-small --shapes 64x64,64x128 \
  --cache-modes warm --validate-only

# Full phase-3 workload only after investigating any failed validation.
.venv-mlx/bin/python bench/mlx_baseline.py --output results/local/mlx-full
```

Exit 0 means the requested execution (or explicitly requested plan/validation)
finished without failures or skips. Exit 2 means missing MLX/Metal or an
incomplete sweep with unsupported/memory-skipped cases. Exit 1 means a
validation/runtime failure. Inspect `manifest.json` and `cases.jsonl`, not only
the exit status. Missing Metal writes a row for every requested configuration
and produces no timing samples. A failed runtime probe is a failure, not a
successful device check.

The full defaults are K×N = 768×768, 4096×4096, 5120×17408; M = 1,2,4,8;
FP32, FP16, BF16; dense and affine INT4 group 64; warm and rotating weights;
single, dependent and independent execution. These form 432 configurations.
Weights use W[N,K], activations X[M,K], output Y[M,N] = X Wᵀ. This differs
from the C library's X[K,M] / Y[N,M] layout. No layout-conversion cost is
inferred for an external caller. Quantized scales/biases match the selected
activation dtype; packed codes are uint32. Dense versus INT4 is an unequal
precision/workload comparison and is not reported as a candidate speedup.

## Timing semantics

All weights and independent inputs are materialized before the timed region.
Every sample constructs fresh graph nodes, calls `mx.eval`, and synchronizes
the selected GPU stream before and after the region. The host timer includes
Python graph construction, evaluation, dispatch and completion synchronization.
GPU-only time remains null; kernel name and accumulation precision remain
unknown without a capture/source audit. No kernel is inferred from M or shape.

- **Single:** one projection followed by evaluation/synchronization.
- **Dependent:** eight projections in a true data-dependency chain, evaluated
  together. Squares reuse their square matrix. Rectangles alternate independent
  K→N and N→K weight matrices, rotating whole pairs when requested. The reported
  per-projection time is the mixed two-direction average, not a standalone
  K→N latency. The directions and pool ids are saved for every operation.
- **Independent:** eight projections with distinct, materialized activations,
  evaluated together. This measures queue-batched throughput. It is not a
  dependent-chain or model-decoding latency estimate.

Weights are deterministic signed uniform values scaled by sqrt(3/K), without
extra normalization operators inside the chain. Activations are signed uniform
in [-1,1]. Each projection's output has the selected dtype. Every timed output
(or final dependent output) is checked for finiteness outside the timer; a
completely zero chain is rejected. This does not establish long-chain accuracy.

Five warmups per physical pool member and case precede 31 samples. Within each
backend/dtype/cache group, a seeded shuffled ordering of M/mode configurations
is cyclically rotated to balance positions. Different backends/dtypes are
sequential groups, **not paired A/B trials**. No outliers are discarded. Only
median, minimum and maximum are summarized; no p99 or speedup confidence
interval is inferred. Raw data allow later analysis with an appropriate design.

**Cold versus warm:** warm reuses one physical matrix (or rectangular pair).
Rotating uses independently generated weights and targets at least 128 MiB of
combined payload, with a default cap of 64 members and memory admission limits.
A reduced pool is labeled; if fewer than two members fit, rotating is skipped.
Small INT4 pools can fall below 128 MiB because of the member cap. There is no
hardware cache flush: rotating is only a reduced-reuse proxy, not proven cold
DRAM traffic. A separate first-weight-use observation is provisional until its
following validation passes. Fixtures and setup may already warm kernels and
caches, so it is not a cold process/JIT measurement. Validation-only mode omits
these observations and steady-state timing; setup durations remain recorded.

## Numerical checks and memory

The independent C11 helper `bench/mlx_oracle.c` uses compensated FP64 sums and
returns double outputs, unlike the library's FP32-returning public reference.
It streams output-weight rows in chunks; no full double matrix is allocated.
INT4 decoding follows the documented low-to-high nibble packing and uses each
original group of 64's stored scale and bias. Decoding and multiplication use
double precision in the oracle; GPU dequantization/accumulation/output rounding
are included in the observed computation error. The helper is an ordinary
reference, not a paper circuit or production ABI addition.

Real-device fixtures cover exact bounded integers/dyadics, zeros, cancellation,
unequal activation-row scales, non-square layouts and dense tails. A hand-packed
affine fixture checks nibble order, negative bias and group boundaries. INT4
K tails are explicitly unsupported, not padded. All physical pool members and
both rectangular directions are checked at the largest requested M. The first
member is additionally checked for every timed independent input and each M.
The remaining input/member combinations and full chains are not exhaustively
compared with FP64. GPU fixtures remain unexecuted in the recorded phase-3 run.

Per output row, validation records nonfinites, maximum absolute error, relative
L2, error normalized by sum(abs(products)), zero-reference absolute error and
synthetic top-5 overlap with stable index tie-breaking. Relative L2 is null for
nonzero error against a zero reference. Gates require finite values; normalized
and zero-reference absolute error ≤1e-5 (FP32), 0.01 (FP16), or 0.06 (BF16).
Exact fixtures additionally require exact equality. These are exploratory
computation gates, not guarantees of numerical stability or model quality.
Quantization-only error compares ideal packed-weight outputs with original
dense-weight FP64 outputs and is separately recorded as informational, without
being hidden in an accumulation-error metric. Real logits, top-k recall,
draft acceptance and model quality remain unmeasured.

Setup records weight generation, quantization and logical payload/metadata
bytes separately. Group elapsed setup-plus-validation time includes the oracle
and must not be interpreted as packing time. Weight packing is excluded from
steady-state execution. Quantized payload is NK/2 bytes plus two scale/bias
arrays of N×K/64 elements. For N=17408,K=5120:

| Storage | One forward weight | Forward + reverse pair |
|---|---:|---:|
| Dense FP32 | 356,515,840 bytes | 713,031,680 bytes |
| Dense FP16/BF16 | 178,257,920 bytes | 356,515,840 bytes |
| INT4 + FP32 metadata | 55,705,600 bytes | 111,411,200 bytes |
| INT4 + FP16/BF16 metadata | 50,135,040 bytes | 100,270,080 bytes |

These are calculated logical bytes, not measured allocations. The default 2 GiB
admission estimate reserves generation, Python/chunk copies, inputs/outputs and
64 MiB overhead. It is not a hard RSS cap and cannot account for every internal
MLX allocation. MLX's own memory limit is a guideline. Under these defaults the
FP32 rotating rectangle is skipped: two full forward/reverse pairs plus reserve
do not fit. Run its single/independent-only workload separately if desired:

```sh
.venv-mlx/bin/python bench/mlx_baseline.py \
  --output results/local/mlx-rect-forward \
  --shapes 5120x17408 --dtypes float32 --backends dense \
  --modes single,independent --cache-modes warm,rotating
```

Observed MLX active/peak/cache bytes and whole-process peak RSS are recorded
separately. RSS includes Python, validation and provenance; it is cumulative
across groups. No per-kernel transient allocation claim follows. VM and thermal
command logs are saved even when inaccessible. No OS wired-memory, power or
frequency settings are modified.

## Evidence and provenance

`manifest.json` records commands, package versions, installed binary/metadata
hashes, source snapshots/hashes, revision, device (when accessible)
and failure status. An installed package version is not an upstream source
commit. MLX build flags and runtime kernel identities are unknown. CPU helper
flags are recorded; no fast-math is used and FP contraction is disabled there.

`plan.json` contains each requested case and memory estimate. `cases.jsonl`
contains its terminal status. Successful execution additionally writes
`setup.jsonl`, `groups.jsonl`, `validation.jsonl`, `first-use.jsonl`, raw
`samples.jsonl` and `samples.csv`; errors are incremental in `errors.jsonl`.
Files for unexecuted stages are absent, not filled with zero measurements.
The Python standard-library tests exercise oracles, metrics, memory admission
and graph scheduling using explicit small arithmetic, never fake GPU timing.

The API/packing contract was checked against the installed 0.32.5 stubs and
[MLX quantized_matmul documentation](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul).
The dependent/independent distinction also follows the experiment's existing
DESIGN §4; reports from other hardware do not establish this machine's results.
