# Correctness contract

Run `make test` for deterministic algebra, API and ordinary-input checks.
Create `results/local` first. Run `./build/test --csv results/local/checks.csv --strict-numerics` for the same workload
with the numerical stress gate enforced. Exit 0 means the selected checks
passed, exit 1 indicates strict numerical failure, and exit 2 indicates a hard check, invocation or I/O
failure. The current paper2 implementation **fails the strict numerical gate**;
the default test prints this prominently while keeping algebra/API regressions
independently usable. Do not interpret its PASS line as general FP32 approval.

`python3 scripts/run-correctness.py RESULTS_DIRECTORY` saves fresh source
snapshots, hashes, compiler output, every exit status, per-column CSV, the
standalone counterexample, allocation-failure tests and assembly. It builds
O3/O2/Os separately, adds a contraction-off diagnostic, and runs ASan and UBSan
in separate binaries. It exits 1 if any numerical gate fails, while continuing
to save independent checks. Use a new destination on every run. Only existing
Python and the C toolchain are required. No package installation or network.

## Independent oracles and exactness bounds

The test-only FP64 oracle computes each FP32 product in double, uses Neumaier
compensated accumulation, and keeps double outputs and sums of absolute
products. Its traversal differs from the production kernels. Hand-computed
non-square/non-symmetric products and a cancellation residual of 1 after
2^60 + 1 - 2^60 check its layout and compensation. The public `tm_reference`
still has its original C ABI and float output; it is measured as another backend.

An independent int64 dot-product oracle operates on integer numerators in
[-8,8], with K <= 768. Input bounds and integrality are checked before casting.
The oracle's maximum absolute partial sum is 64K <= 49,152, far below INT64_MAX.
Both the FP64 oracle and each backend must equal it exactly. Dyadic fixtures
divide both inputs by 8, then compare output times 64 with the integer oracle.

For paper2 with s=N/2 <= 384, a combined matrix entry has magnitude <=16,
an activation sum <=16, and a shared product <=256. A product partial sum is
at most 256s; a marginal correction at most 128s. Bounding every joint output
by 384s gives a conservative bound of 1536s <= 589,824 on all reconstruction
intermediates. All are integer multiples of 1 (or 1/64 for dyadic fixtures)
whose numerators are below 2^24. These bounds justify exact FP32 comparisons;
they do not extend to arbitrary real or large integer inputs. Modular arithmetic
checks and wider integer domains remain future work.

## Fixtures

- Every one of 16 weight basis entries paired with every one of 8 activation
  basis entries at N=4 (128 pairs), checked against analytical output positions.
- N=2,6,14,64,126,768 with seeds 42,123,2654435769: bounded random integers,
  signed extrema, dyadic values, zero weights, zero activations, identity,
  identical columns, signed FP32 random values, exact and near cancellation,
  unequal column scales, mixed entry scales, uniform small/large scales and
  reciprocal block scaling. Each seed resets per fixture. Generated input
  magnitudes are at most 2^24, excluding the separate scale-sweep reproducer.
- The original 70 random dyadic fixtures (N=2,4,8,16,32,64,128; ten iterations)
  retain their input sequence and absolute tolerance 1e-3. Their CSV seed is
  the RNG state on entry, so each row is independently reproducible.
- Conventional backends cover (N,K,M) = (1,1,1), (3,5,2), (5,3,1), (7,11,4),
  (13,6,3), (6,13,8), (17,9,2). paper2 has no rectangular/tail interface;
  these cases are explicitly skipped for it, not passed by padding.
- Odd N, zero, one and several overflowing size_t shapes return -1 without
  writing output. Allocation failure is injected by renaming malloc only in
  the library object; a subsequent valid call is also checked.
- Output guards and NaN-prefilled output detect overwrites/unwritten values.
  Every generated bounded-input output must be finite even in default mode.
  No claim covers arbitrary finite FP32 inputs, subnormals, invalid pointers
  for valid shapes, overlapping buffers or giant allocations.

## Metrics and gates

CSV has one row per fixture/backend/output column (basis cases are summarized
by their checked count). It records nonfinite count, max absolute error,
relative L2, maximum |error_i|/max(sum_h |a_ih*x_hj|,1e-30), exact-zero count
and maximum error at those zeros, plus top-k recall for k=min(5,N). If the
reference norm is zero, relative L2 is 0 for an exact match and infinity for
nonzero error. No tiny denominator is substituted to conceal this condition.

The exploratory normalized-error gate is 1e-5. The unit-scale exact-cancellation
fixture also requires absolute error <=1e-5 because its reference is zero.
The latter gate was added after the initial CSV identified missing explicit
zero-reference enforcement; both versions of the evidence are retained.
These are research thresholds, not application-quality guarantees. Relative
L2 and recall can expose material degradation even when this gate passes.

Top-k uses descending scores, breaking ties by lower row index, and reports
the FP64 kth-to-(k+1)th boundary gap. A zero gap means the reference selection
is ambiguous: low recall there is tie sensitivity, not evidence of meaningful
ranking damage. Near-cancellation cases can have small nonzero gaps too.
These are synthetic score rankings. Model logits, draft acceptance, output
quality and end-to-end inference have not been tested.

## Minimal counterexample

Compile `tests/repro_paper2.c` with `src/thinmatmul.c` and the normal include/link
flags (the runner does this). It sweeps X=[[1,1],[1,2^e]], e=0..30, against the
identity matrix, using X itself as an analytical oracle. `--strict` returns 1
if any output differs. At e=24, paper2 produces [[0,0],[1,16777214]] instead
of [[1,1],[1,16777216]] on this machine; the conventional controls are exact.
The addition 1+2^24 rounds before marginal subtraction, so FMA contraction
cannot recover the lost 1. This is floating-point instability in the circuit,
not evidence that the paper's exact-ring identity is false.

## Phase 2 CPU additions

The shared suite now also checks fused two-column dots, the explicitly
reassociated NEON implementation (and its scalar fallback), paired strided
SGEMV, caller-provided paper2 scratch, and the static-weight paper2 plan.
Additional rectangular integer/random fixtures cover K=1..9,15,16,17,33 and
unequal output dimensions, including every tail length modulo eight. Scratch
and output guards, short/null scratch rejection, plan weight ownership, reuse
with changed activations, and failure injection cover the new allocation paths.
Phase 2 recorded 505 cases and 381,627 exact output comparisons on the native Apple build.

`python3 scripts/run-cpu.py RESULTS_DIRECTORY validate` builds O3/O2/Os,
legacy Accelerate, contraction-off, forced NEON fallback, ASan and UBSan
separately. Modern Accelerate builds treat all warnings as errors; the legacy
comparison alone allows its retained deprecation warnings. Sanitizer harness
runs use `--validate-only`, so their sample files have no timings. All numerical
stress failures remain failures; the runner exits 1 and distinguishes them
from hard failures in its manifest. This runner supersedes the phase-1 runner
for phase-2 API/build provenance; original raw evidence is private.

## Phase 4 packed NEON candidate

The shared suite also exercises `tm_paper_plan_execute_neon` for every supported
fixture. Added N=8,10,12,16,18,30 integer/random cases cover full panels and
every row/column tail modulo four. Short/null scratch, null plan, immutable
weight ownership and new activations on reuse remain checked. Allocation
injection now exercises N=10 vector panels and tails with all allocations
forced to fail after plan construction. Native totals are 517 cases, 128 basis
pairs and 425,711 exact output comparisons across all backends.

`tests/repro_packed.c` adds analytical identity scale sweeps at N=2,8,10 for
ordinary fused dots and both packed executors. The vector candidate retains
91 numerical flags in default builds; contraction disabled yields 90. Its
exact/integer passes do not approve general FP32 use.

`python3 scripts/run-candidate.py RESULTS_DIRECTORY validate` records clean
O3/O2/Os, contraction-off, forced fallback and separate ASan/UBSan builds. It
retains expected strict/reproducer failures and reports hard failures separately.
The phase-4 `instrumented-flow/` checks additionally exercise repeated setup
and batched tiny-shape calls with sanitizers. Those durations are instrumentation
artifacts, never performance results. See the [phase-4 numerical diagnosis](../results/public/README.md) and [candidate contract](../docs/PACKED_CANDIDATE.md).
