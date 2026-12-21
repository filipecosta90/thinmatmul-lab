# EXP-006 · Two-row FP32 matrix multiplication on Apple Silicon

**Experimental, off by default.** This is a hardware replication study.
The [M1 report](m1.json) tests fallback. On one [M6](m6.json) the mixed
kernel ran for all 120 eligible shapes. At K = N = 768 the median paired
FP32 latency savings were 26.0% with reused inputs and 21.6% with rotating
inputs. **M4 and M5 remain untested.** See the [independent replication
guide](REPLICATION.md) for the controls, negative results and instructions.

## M1 fallback passed

The [full M1 report](m1.json) covers commit `60b701a` on macOS 27.
All 120 eligible shapes fell back without entering SME2. The exact and
canary checks passed, both builds passed the selected NumPy tests, and
the floating-point outputs matched byte for byte. The timing differences
measure fallback only and cannot establish a mixed-kernel speedup.

The first stock build could not find `<atomic>`. For this run, we added
`CPLUS_INCLUDE_PATH=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/c++/v1`
to the runner's `env -i` invocation for all three builds. The NumPy patch
and validation checks were unchanged. The current runner probes C++17
header support in the isolated environment, retries with the active SDK
and adds its C++ include directory only if needed. No manual edit is
required. The [hosted fallback check](../../.github/workflows/exp-006.yml)
requires a full arm64 run, no reported SME2 support, zero streaming
entries and mixed products, all dispatch and regression checks, and
matching outputs. Timings do not gate CI. Hosted machines may expose
different CPU identities. Only `m1_identified: true` confirms that the
runner reported an M1. Keep the hardware-specific check strict when
testing a local M1 with native CPython 3.13 installed.

```bash
set -o pipefail
bash experiments/EXP-006/run.sh --numpy |
  python3.13 -I -B experiments/EXP-006/ci_fallback.py
```

## Run on a Mac

From the checkout root, with a native arm64 terminal, macOS 15 or newer and
recent Apple Command Line Tools with SME2 intrinsics, run

```bash
bash experiments/EXP-006/run.sh
```

With native CPython 3.13 available as `python3.13` on PATH, this runs the
full comparison. Otherwise it runs only the offline C test. To explicitly
select a mode, add `--native` or `--numpy`. The latter requires CPython
3.13 and fails if it is missing. Update the developer tools if the SDK
lacks the SME headers. Use `--replicate` for the extended study on
a machine that selects the mixed kernel. No GPU, account, model, sudo or system Python
changes are needed.

Full validation downloads hash-locked build and test wheels from PyPI and
the pinned NumPy source and six recorded submodule revisions from GitHub.
It builds stock and experimental NumPy plus a diagnostic wheel in a new
temporary directory. The build uses up to four parallel compiler jobs.
Use a trusted checkout, Python and compiler. The runner keeps details
local, discards its own temporary build on exit and writes the small JSON
summary to stdout. It does not upload the summary. To save it locally,
redirect stdout to a fresh file outside the checkout.

## Two independent checks

1. **Dispatch and memory behavior.** The offline C test extracts the
   hash-checked header from [dual.patch](dual.patch) and executes all
   120 dimension pairs. A declined call must leave the entire sentinel
   output untouched before the test calls Accelerate. The full run also
   adds three [temporary branch markers](observe.py) to a separate
   diagnostic build after saving the uninstrumented trial. These count
   guard attempts, attempted SME2 entries and NEON calls separately.
2. **Results.** The C test has an analytical sparse reference. The Python
   test compares each product with independent int64 dot products, checks
   canaries and compares output digests across three builds. Small integral
   operands keep every partial sum exact in FP32. Both normal builds run
   the installed matmul, matvec and vecmat subset of the multiarray and
   ufunc tests. Four rejected shapes exercise fallback. Random FP32 and
   FP64 outputs are compared across stock and trial.

The current full run checks the marker sequence for **each** shape and
tests FP32 and FP64 `@` separately at the timing size. It also runs
[647 regression cases](regression.py) on each of stock and trial. These
cover cancellation, fused operations, underflow, nonfinite and extreme
values, overlapping outputs, strides and excluded shapes. Sparse probes
check the mixed kernel's expected accumulation order and allow alternate
BLAS rounding on fallback. The original M1 report predates these checks.

On an M1 the full report should show `sme2_reported: false`,
`streaming_entries: 0`, `mixed_products: 0`, 120 eligible shapes and
passing correctness checks. Native-only output explicitly records
`numpy_tested: false`. An unsupported compiler or import failure is
inconclusive. A crash, unexpected entry, write on fallback or numerical
mismatch blocks promotion. The C check directly tests the fallback before
calling BLAS. The Python diagnostic checks branch selection in the actual
extension. Neither instruments Apple's internal kernels.

## Scope of the optimization

[NumPy 180e319](https://github.com/numpy/numpy/tree/180e319f9a7303df7e6217a99ce11673465ca7a5)
uses Accelerate in both builds. The trial sets
`-Dexperimental-accelerate-matmul=true`. The new path computes ordinary
`X @ W.T` for two FP32 rows with contiguous, naturally aligned inner-loop
buffers. K and N range from 256 to 2048, respectively divisible by 256
and 128. It requires SME2 with a 512-bit streaming vector length. The
first quarter of columns uses SME2, followed by NEON for the rest. No
additional worker or heap packing buffer is introduced. CPU feature
overrides, nondefault floating-point controls and BLAS exception reporting
can bypass the path. The runner clears inherited environment overrides.

The short timing test is exploratory. Each of eight fresh, alternating order pairs
compares 512 individual products per dtype with warmed 768-square weights.
The reported value is the median paired change in latency, with positive
numbers meaning slower. The FP64 control cannot take this path. This short
test provides no A/A calibration or independent hardware profile. Treat
the performance mechanism as unconfirmed. This is a follow-up engineering
experiment without a new population ballot. It makes no claim about GPU
or model inference speed, and it does not change Phase 1's FP32 failures.

## Attribution

The patch contains NumPy context under the [NumPy copyright notice and
BSD conditions](NUMPY-LICENSE.txt). Original lab additions follow the
[lab license](../../LICENSE). The patch is an independent local experiment
developed with OpenAI Codex. There is no NumPy endorsement or upstream
submission. Apple Accelerate comes from macOS. No Apple library or NumPy
wheel is distributed here.
