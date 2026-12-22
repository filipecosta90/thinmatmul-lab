# ThinMatMul Lab

**Experimental matrix multiplication research.** The FP32 circuit failed numerical stress tests and lost to paired Accelerate SGEMV in all 28 supported replication runs. A [separate GPU run](results/public/gpu/README.md) measured ordinary MLX projections.

[Results and data](results/public/README.md) · [Reproduction](docs/REPRODUCIBILITY.md) · [Attribution and rights](docs/ATTRIBUTION.md) · [Security](SECURITY.md)

Independent performance-research workspace for Przemysław Uznański's
[Thin Matrix Multiplication in O(N²) Time](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/main.pdf)
(16 Dec 2026). Primary target: Apple Mac mini M6, native arm64 macOS.
No Redis dependencies or changes. The objective is to find a practical crossover,
not to assume an asymptotic result is fast.

[Experiment log](experiments/EXPERIMENTS.md) · [Population round 1](experiments/POP-001/README.md)

A separate mixed-precision experiment eliminated the observed unpacked
failures on the registered fixtures. A wider identity sweep still failed
at exponent 53. The active FP32 kernels remain unchanged by that experiment.

[Population round 2](experiments/POP-002/README.md) used exact integer
intermediates and one FP32 rounding. It passed the registered accuracy checks
and all 10,976 independent output comparisons per build. It remains a
separate experiment with additional workspace and no speed claim.

## NumPy copy study

[EXP-010](experiments/EXP-010/README.md) measured a separate NumPy
transpose-copy optimization on one Apple M6. A 768 × 768 FP32 copy took
about 92 µs with the experimental patch and 332 µs with stock NumPy.
The study covers explicit copies, including cases where keeping a view
works better. Matrix multiplication and the earlier FP32 findings are
unchanged. [Compare the two runs offline](experiments/EXP-010/AB.html).

## Start on the Mac
Install Xcode command line tools if necessary (`xcode-select --install`).
No Homebrew, Python, or third-party BLAS needed for the initial experiment.

```sh
make -B all test
./build/bench 768 2 31
SIZES='128 384 768 1536 3072' BATCHES='1 2 4 8 16 32 64' REPS=31 scripts/run-matrix.sh
```

On macOS this builds the Apple Accelerate CBLAS backend automatically.
On Linux it builds the portable reference, loop, and paper example.
The harness reports elapsed wall-clock time and error versus a double-accumulated
reference. `paper2` includes temporary allocation and corrections; timings are
exploratory (fixed order, no interleaving, no CPU-affinity or thermal control).
p99 of 11 samples is effectively the maximum, so use >=1000 samples where p99
matters. Artifact results are written under results/local and ignored by Git.

## What's implemented
- C11 row-major, dense FP32 kernels and double-accumulation oracle.
- Paper Section 2's **two-column example** for even square matrices using
  the simultaneous forward/transpose contraction; not the general O(N²)
  theorem for growing batch widths.
- Conventional loop baseline and Apple Accelerate SGEMM backend.
- Deterministic tests, CSV benchmark, local matrix sweep, CI definition.

Correctness validation now includes independent FP64 and int64 oracles. The
bounded integer/dyadic checks pass, but the FP32 paper2 circuit fails mixed-scale
and cancellation stress cases, including a 2×2 identity example. `make test`
checks algebra, shape handling, finite outputs and ordinary-input error; it
also reports numerical stress failures. Run `./build/test --strict-numerics`
to make those numerical failures return a nonzero exit status. See
[validation contract](tests/README.md) and
[phase 1 evidence](results/public/README.md). No general FP32 reliability
or performance advantage is established.

For N=2s, the example uses six simultaneous contractions and
6(s²+2s) scalar bilinear products, versus 2N² for two ordinary matvecs.
It trades multiplications for additions, layout changes and corrections.
The operation count alone does not predict speed. The 2-column implementation
does not yet pad odd dimensions or support arbitrary rectangular problems.

See the [research record](docs/RESEARCH.md).

## Competitive CPU experiment

`make all` also builds `build/cpu_bench`. It compares the loop, fused two-column
dots, AArch64 NEON, SGEMM, paired SGEMV, three paper2 storage variants and
a packed-plan NEON executor.
The Darwin Makefile uses the modern Accelerate LP64 interface (macOS 13.3+
SDK/runtime); the experiment runner also preserves a legacy-interface build.
NEON is selected by the compiled AArch64/AdvSIMD feature macros and falls back
to the portable fused loop elsewhere. No private AMX interfaces are used.

```sh
mkdir -p results/local/cpu-example
./build/cpu_bench 768 768 31 123 1 results/local/cpu-example/run
python3 scripts/run-cpu.py results/local/cpu-validation validate
python3 scripts/run-cpu.py results/local/cpu-sweep sweep
python3 scripts/analyze-cpu.py results/local/cpu-sweep
```

The C harness writes raw `.samples.csv`, per-column FP64 `.validation.csv`,
`.setup.csv`, `.setup-repeat.csv` and `.metadata.json` files. Its CLI is N K trials seed pool_count
output_prefix; the native layout is W[N,K], X[K,2], Y[N,2]. It validates every
pool member before timing, uses five warmups, balances backend positions, and
keeps all samples. Existing prefix files cause an error; the Python runner
requires a new destination. A `--validate-only` suffix skips timing entirely.
The runner exits 1 for the known strict numerical failures while saving the
independent performance evidence; inspect `hard_failures` in its manifest.

Scratch reuse and static plans preserve the paper2 numerical limitations.
Static plans own 1.5N² packed FP32 weights plus 6N FP32 marginals and a small
header. Creation includes packing and precomputation; execution uses 14N
scratch bytes and no allocation. Setup is excluded from execution timings and
reported separately. No activation-layout conversion is required by this API.
See [phase 2 findings](results/public/README.md) for measurements and limits.

## MLX phase-3 baseline

On Apple Silicon, run these from the repository root with native CPython 3.11–3.14.

```sh
python3 -I scripts/install-mlx.py
python3 -I scripts/install-mlx.py --check
```

This creates `.venv-mlx/` from pinned PyPI wheels and checks a Metal matrix
multiply. For the optional language-model package, run
`python3 -I scripts/install-mlx.py --with-lm`. That creates a separate
`.venv-mlx-lm/` environment. No model weights are downloaded.

The MLX driver is `bench/mlx_baseline.py`. It covers dense and affine INT4 group 64 with synchronized
single calls, dependent chains and independent batches. CPU-only verification
requires no MLX or NumPy:

```sh
python3 scripts/run-mlx-checks.py results/local/mlx-checks
python3 bench/mlx_baseline.py --output results/local/mlx-plan --plan-only
```

For the separate real-device run, see [MLX methodology](docs/MLX_BASELINE.md) and
[phase-3 findings](results/public/README.md). The original run skipped
all 432 configurations because Metal was unavailable. The [follow-up](results/public/gpu/README.md)
reached Metal. [Population round 3](experiments/POP-003/README.md) isolated
a precision problem for small dense FP32 products. With TF32 disabled, all 144 FP32
configurations passed the original gates and produced 4,464 samples.

After installation, run the offline regression checks from the lab root.

```sh
bash scripts/check-mlx-fp32.sh
```

Add `--full` for the calibrated small-kernel experiment and the 144-case
FP32 sweep with a 3 GiB admission budget. No model is downloaded.

## Phase 4 packed candidate

The original native Metal probe also found no device. The phase-4 fallback adds an
opt-in NEON four-row executor over the existing packed plan, with scalar tails
and portable fallback. It preserves the full circuit and its FP32 numerical
limitations. Packing costs, execution samples and calculated break-even reuse
are recorded separately. Tiny shapes batch 128 calls equally for each backend
to resolve timer ticks; larger shapes retain single-call timing.

See [candidate contract and reproduction](docs/PACKED_CANDIDATE.md) and
[phase-4 findings](results/public/README.md). The candidate is not
approved for general FP32 use; no GPU or inference performance is established.

## License and citation

Copyright 2026 ThinMatMul Lab contributors.

The lab’s original code, documentation and benchmark data are licensed
under the [Apache License, Version 2.0](LICENSE) to the extent the
contributors hold rights in them. Third-party materials retain their own
terms. See [attribution and patent disclosures](docs/ATTRIBUTION.md).

If you use the software or results, please cite [ThinMatMul Lab](CITATION.cff)
and identify the revision and experiment. Cite the original paper separately
when discussing its mathematical construction.
