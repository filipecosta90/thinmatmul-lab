# Does packing two columns pay for itself?

The lab's paired Accelerate SGEMV path reads and writes interleaved FP32
columns with increment two. This opt-in CPU experiment compares packing
X, packing Y, packing both and leaving both strided. Input and output
remain row-major at the interface. W[M,K] is unchanged.

## Reproduce

Use Python 3.10+ and native Apple Silicon with the Apple command line
tools, modern Accelerate and macOS process counters. There are no Python
package requirements. From a trusted checkout at the lab root, run

```sh
python3 -I -B experiments/accelerate-strides/run.py
```

The runner writes to a new private directory under results/local. It
prints the directory name first. The directory includes the source
hashes, build flags, per-input validation records, raw sweep timings,
launch medians and summary. Passing `--check` runs only builds, static
analysis, contract tests and sanitizer smoke runs. The ordinary library
and default benchmark are unchanged.

## Initial run · Apple M6, 16 GB, macOS 27.0.1, SDK 27.0, Apple Clang 21

The [complete table](summary.csv) records a single execution of this
runner. Each time below is the median of two seed summaries in µs per
projection. Reductions are from paired sweeps within each seed. They
are not computed by dividing the two displayed medians.

| M×K | Weights | Strided | Pack X | Pack Y | Pack both | Paired time reduction vs strided |
|---|---|---:|---:|---:|---:|---:|
| 223×271 | Reused | 3.105 | 2.315 | 2.304 | 1.267 | 56.76–61.47% |
| 223×271 | Rotating | 4.265 | 3.547 | 3.525 | 2.561 | 40.09–40.27% |
| 768×768 | Reused | 9.616 | 9.470 | 9.574 | 8.355 | 13.04–13.07% |
| 768×768 | Rotating | 24.717 | 24.407 | 24.477 | 23.278 | 5.84–6.00% |

All per-control gates passed in this run. Separate exploratory sweeps at
223×271 saw enough variation in reused-weight calibration to veto some
comparisons. These are selected shapes on one machine. Retain the
strided control and repeat on the actual workload before choosing a layout.
The study covers ordinary multiplication. It does not evaluate the
paper circuit, GPU execution, model accuracy or application latency.

## Measurement

- X[K,2] and Y[M,2] are interleaved. The wrapper uses NEON transfers and
  scalar tails. Scratch needs 8K bytes for X and 8M for Y. Packing both
  at 223×271 uses 3,952 bytes. Scratch allocation is outside the clock.
  Every invocation pays for argument checks, packing, two SGEMVs and
  unpacking as applicable. Accelerate's internal resources are unmeasured.
- The lab generator supplies four X pairs then W, using seeds 4051 and
  19013. A sweep makes 4 ceil(2²² / (MK)) projections, cycling X. Reuse
  one W or rotate through distinct matrices covering at least 64 MiB.
  There is no cache flush. All paths see the same inputs in the same
  order. SGEMM and the lab's original one-row NEON kernel are included.
- Every unique pair must pass the lab's compensated FP64 normalized error
  threshold of 10⁻⁵. The runner records absolute and relative errors and
  synthetic top-five recall. It checks the final output after each sweep.
  The bounded tests cover integer exactness, scale variation, odd sizes,
  alias rejection and guard values. ASan and UBSan cover host code.
- Six fresh O3 processes per shape, seed and reuse mode. Each path gets
  two warmups, 12 calibration sweeps, 24 matched timing sweeps and six
  separate counter sweeps. One shuffled permutation per six matched
  rounds rotates through all positions. Calibration and counters use
  cyclic order. Predecessor effects and system scheduling may remain.
- The table reports median within-process savings of packing both versus
  each control, then the median across launches. Savings are fractions.
  A comparison passes if time falls by ≥2%, exceeds the control's
  calibration spread (range divided by minimum of six process medians)
  and process cycles per sweep fall. Any veto blocks a win over all
  controls for that condition. Counters include the whole process.
  They cannot establish which internal BLAS routine ran.
