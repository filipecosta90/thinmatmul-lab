# Research roadmap

The roadmap records research plans. Completed experiments are summarized
below and in the [public results](../results/public/README.md). See
[attribution and rights](ATTRIBUTION.md) for the upstream pin.

## P0: baseline and paper fidelity
- [x] Implement the Section 2 two-column example (6 simultaneous contractions).
- [x] Test portable implementation against double accumulation on dyadic inputs.
- [x] Run macOS arm64 tests; capture Accelerate baseline, SDK and actual M6 SKU.
- [x] Build exact integer oracle with overflow bounds (N<=768, inputs [-8,8]).
- [ ] Add independent modular checks and wider integer domains.
- [ ] Add odd-size zero padding, rectangular tiling and generic narrow-panel
  generator; cross-check against the proof map and direct multiplication.
- [ ] Count additions, scalar products, loads, temporary storage and packing.
- [ ] Audit constants in Section 3 and Appendix F before expanding circuits.

## P1: practical crossover
- Compare single GEMV, repeated GEMV, SGEMM, two-column circuit, NEON microkernel,
  then MPSMatrixMultiplication via Metal. Use public Apple APIs only.
- FP32, FP16/BF16 where supported, int8 -> int32 with exact/overflow tests.
- N = 64 through 4096; widths 1,2,4,8,16,32,64,128; realistic rectangular
  data matrices; cache-resident and streaming sizes; cap actual allocations.
- Separate cold start, warm, static packed A amortized over many calls, and
  variable A. Separate packing/preprocessing and execution. Report total.
- Warmup, alternate/randomize backend order, enough repetitions for tail
  metrics, multiple independent runs. Collect median, p95/p99, confidence
  intervals, RSS, bandwidth, cycles when available. Preserve raw CSV.
- M6: test system-selected scheduling and QoS variants; do not claim pinned
  P/E cores without evidence. Capture sysctl features, OS, compiler/assembly;
  compare -O3/-Os/-O2 under same conditions. Monitor temperature/power with
  supported tools if permitted, no fake frequency metrics.

## P2: reusable library development
- Keep experimental circuit backend explicitly opt-in. Expose opaque plan with
  precomputed matrices, scratch allocator, shape/stride/data type metadata,
  portable fallback and backend dispatch, no global mutable state.
- Establish crossover model using measured time, not operation exponent.
- Numerical gate: stress cancellation, dynamic range, adversarial and real
  embeddings; report max and relative error, top-k ranking differences and
  recall. For integers test overflow, rounding, saturation and exactness.
- Publish portable and macOS results only with manifest; if slower, preserve
  negative findings and identify bottlenecks.

## P3: potential Redis use (not implementation yet)
- Actual vector workloads: many stored rows × 384/768/1536 dimensions × 1–64
  queries, flat scans with top-k streaming (avoid full score materialization),
  VADD REDUCE bulk projection and quantized distance calculations.
- Compare end-to-end including batching wait, packing and top-k, same recall.
- Only if there is repeatable material improvement over tuned BLAS/NEON,
  investigate standalone C integration feasibility.

## Acceptance
P0 requires passing checks on Linux and an actual M6; all paper kernels trace to source
identities; no undefined behavior; correctness bounds documented. Performance
claims require independent repeated real-M6 runs and retained raw artifacts.
The historical Linux checks were smoke tests.

## Phase 1 correctness experiment — 2026-12-18

Historical validation on a native Mac mini
Apple M6 / 16 GB, macOS 27.0.1, SDK 27.0, clang 21.0.0: the expanded suite
passes 476 cases, including all 128 N=4 basis pairs and 169,219 exact output
checks. O3/O2/Os, separate ASan/UBSan and allocation-failure tests pass the
algebra/API/finite checks. The production kernel is unchanged.

The **FP32 numerical gate fails**: 91 paper2 backend/column failures at each
normal optimization level; 90 with contraction disabled. An identity example
W=I2, X=[[1,1],[1,2^24]] returns [[0,0],[1,2^24-2]]. At N=768, seed 42,
unequal column scales produce relative L2 8.89349 and top-5 recall 0 in the
small output column, versus Accelerate 4.89360e-7 and recall 1. This is a
negative numerical result, not a general-theorem refutation or performance
finding. The compensated FP64 oracle retains double outputs, unlike the
public float-output reference. The original 70 dyadic fixtures remain tested.

Audited against upstream e922bf6c181bb0025560e58036aafc817cf1a327, Section 2
Example 2.1 (prop:two), proof-map Joint.forward_eval/backward_eval and
Block.decode_eval. The experiment used a C implementation of the published identity.
The original checkout did not record an immutable upstream pin; this is the
new audit pin. Conventional kernels implement ordinary dot products/SGEMM.

## Phase 2 competitive CPU experiment — 2026-12-18

Implemented fused two-column dots, a separately named AArch64 NEON control
with scalar tails, paired stride-2 Accelerate SGEMV, reusable paper2 scratch,
and a static-weight packed plan with precomputed marginals. Modern Accelerate
LP64 is the Darwin default; the legacy interface is retained in comparisons.
All paper paths still implement only pinned Example 2.1, with the same FP32
limitations. Packing costs, marginal bytes, total plan bytes, scratch and
whole-process RSS are recorded separately from execution.

The balanced O3/O2/Os/legacy sweep has 52 processes and 14,852 raw samples;
three fresh processes for eight selected/adjacent cases add 13,632 samples.
At O3, N=K=768/M=2, paired SGEMV takes 17.042 us versus plan 302.458 us:
paired slowdown 17.56 [17.40,19.44]. At 4096, 966.167 us versus 11,084.500 us:
11.46 [11.36,11.52]. These are within-process paired bootstrap intervals;
768 SGEMV medians vary across fresh processes, but every repeat preserves
the large loss. The plan has no reuse break-even against the fastest control.
Scratch allocation removal alone makes no material difference at these sizes.
NEON is the fastest tested control at small squares 64/126/128; paired SGEMV
wins the larger/rectangular cases. No GPU or end-to-end conclusion follows.

505 cases and 381,627 exact checks pass at each tested normal build; separate
ASan/UBSan, modern -Werror builds, allocation failures and the forced portable
fallback pass. All 2,791 inherited O3 metrics are unchanged. Strict gates
still fail 91 times per paper2 storage variant (90 with contraction off),
including the small identity/scale counterexample. No new conventional gate
fails. Synthetic top-k metrics do not establish model quality.

## Phase 3 MLX baseline experiment — 2026-12-18

Implemented the dense/affine INT4 group-64 driver in `bench/mlx_baseline.py` for
M=1,2,4,8; K×N=768×768,4096×4096,5120×17408; FP32/FP16/BF16; warm/rotating
weights; synchronized single calls, dependent chains and independent batches.
Rectangular dependency chains include independently generated reverse weights;
their per-projection time would be a mixed-direction average. No kernel name
or accumulation precision is inferred from shape. Cold cache is not proven.

**GPU results are inconclusive:** existing MLX and mlx-metal 0.32.5 fail on
import with `[metal::load_device] No Metal device available`. The active virtual
environment was tried explicitly; the first Python on PATH lacks MLX. No
packages were installed and no elevation attempted. The final full invocation
exits 2 with 432 skipped configurations and zero GPU samples. Versioned binary
hashes, exact error, all case statuses and source snapshots are preserved.

The chunked C11 compensated-FP64 oracle and independent affine decoder require
no NumPy. CPU infrastructure passes 28 Python tests, warning-clean O3/O2/Os,
separate ASan/UBSan and required C tests/build/smoke; 30 final commands pass.
The six inherited C/Makefile/benchmark inputs are unchanged. Existing paper2
still has 273 numerical failures. No general theorem, GPU correctness, GPU
speedup, MPS comparison or downstream model-quality claim follows.

Default memory admission calculates 420 ready and 12 memory-skip cases; the
FP32 rotating rectangle requires two full forward/reverse pairs plus reserve,
exceeding 2 GiB. This is a conservative estimate, not a measured memory failure.

## Phase 4 candidate / packed CPU fallback — 2026-12-18

Native Metal independently reports no default device and zero enumerated
devices; active MLX still fails to import its Metal backend. Following the
explicit fallback, implemented `tm_paper_plan_execute_neon`: four rows share
activation loads and transpose scratch updates over the existing packed plan.
All products, reductions, marginals and decoding remain present. Even-size tails
and portable fallback are tested; the candidate adds no plan/scratch allocation.
This remains upstream e922bf6c181bb0025560e58036aafc817cf1a327 Section 2 Example
2.1 (`prop:two`), with the paper/proof map re-read; not the general theorem.

**Do not promote.** Final O3/FP32/M=2 paired candidate/SGEMV slowdown is 3.905
[3.629,5.219] at N=768 (60.167 vs 15.333 us) and 2.680 [2.604,2.700] at
N=4096 (2556.125 vs 957.958 us). The new executor is ~5.02x/~4.34x faster
than the original executor using the same plan, but no candidate beats the
fastest conventional control among 30 supported configurations. There is no
packing break-even against that control. Allocator-reuse plan creation costs
~416 us / 41.024 ms; break-even versus the slower unpacked scratch circuit is
calculated at 1 / 2 reuses (initial-create estimates 2 / 2). These are measured
cost-model thresholds, not end-to-end reuse timings or a competitive win.

Final sweep: 36 sequential processes, 20,628 raw samples, O3/O2/Os, fixed seed,
paired balanced order, warm and rotating weights. Four first-sweep tiny-shape
single-call timing failures are retained; equal 128-call batches for N*K<256
resolve timer ticks. Larger shapes retain single-call timing. No samples dropped.

Final validation: 127 commands, 517 cases, 128 basis pairs, 425,711 exact
comparisons, no hard failures or sanitizer diagnostics. Separate ASan/UBSan
also exercise repeated setup and batched control flow. All 6,576 prior O3 rows
remain unchanged. Candidate metrics match across O3/O2/Os, but conventional
fused/NEON metric rows can differ under optimization; all pass their gates.
The candidate retains 91 numerical failures. At N=768/seed42/unequal scales,
column 0 relative L2 is 8.20593, absolute error 352.1945, top-5 recall 0.
Identity reproducers covering scalar/vector/tails first fail at exponent 24;
FP32 loses the unit contribution before marginal subtraction. No repair claim.

## Phase 5 independent replication — 2026-12-18

**Do not promote.** Thirty primary fresh processes (three per ten shapes/pools)
and four separate seed/order challenges retain SGEMV as the fastest conventional
control in every process. All 28 supported candidate runs lose. At O3/FP32/M=2,
seed 123, the three paired candidate/SGEMV slowdown medians range 3.9205–4.2593
at N=768 and 2.6093–2.6101 at N=4096. Adjacent 766/770 and 4094/4098, plus
rotating pools, also lose. There is no packing break-even against SGEMV.

The internal optimization reproduces: candidate/original packed-executor ratios
range 0.1991–0.2020 at 768 and 0.2296–0.2314 at 4096, using the identical plan.
This is no competitive multiplication or inference win. All 24,300 raw timing
rows and 4,128 FP64 per-column validation rows are retained. The independent
audit agrees with all 282 original-analyzer backend medians and candidate
paired ratios. Whole-order-cycle bootstrap intervals still exclude a win;
their envelopes and process ranges are descriptive, not cross-process confidence
intervals. No outliers were removed. Seed changes also change benchmark order.

No production C, header, Makefile or inherited CPU harness changes. Added a
sequential replication runner, independent completeness/provenance/equal-work
auditor and 16 audit tests using real tiny-harness evidence. Warning-clean
O3/O2/Os, contraction-off, fallback, separate ASan/UBSan and allocation/setup/tail
checks pass: 120 validation commands, zero hard failures, 21 expected numerical
exits. All 517 cases / 425,711 exact checks pass, but 364 numerical flags remain.
Complete O3/O2/Os metric CSVs and assembly match phase 4 byte for byte. The
candidate's N=768 unequal-scale error remains 352.1945 absolute, 8.20593 relative
L2 and synthetic top-5 recall 0. General FP32 reliability remains failed.

Fresh native Metal still reports zero devices; active MLX 0.32.5 import fails.
No validated speculative verification integration exists in this checkout and
the active environment lacks mlx-lm. GPU/MPS, downstream quality and actual
end-to-end testing remain pending; no tokens/s extrapolation. Thermal/frequency
data remain unavailable.

## Phase 6 evidence review — 2026-12-18

The final review consolidates the completed CPU experiments and
incomplete GPU/inference evidence. Decision: do not promote. Phase-5 paired
candidate/SGEMV slowdown ranges remain 3.921–4.259 at 768 and 2.609–2.610 at
4096, with zero wins in 28 supported processes and no packing break-even.
General FP32 reliability fails; GPU, MPS and model benefits are inconclusive.

Phase 6 changes no kernel or inherited test/harness. Its read-only evidence
audit verifies all 5,051 indexed phase-1–5 files and exactly recomputes phase-5
analysis from 24,300 timing rows. Fresh validation repeats 120 commands with
zero hard failures and 21 expected numerical exits. All seven numerical CSVs
and O3/O2/Os assembly match phase 5; 44 Python tests pass. Reproducer messages
on sanitizer stderr are numerical failure summaries, not sanitizer diagnostics.
Default test PASS still accompanies 364 numerical flags and is not approval.

Historical raw evidence is retained locally. See the [reproduction guide](REPRODUCIBILITY.md)
for fresh runs. Numerical feasibility remains the next research question.

## Post-review numerical feasibility round

[POP-001](../experiments/POP-001/README.md) tested FP64 intermediates with
FP32 input and output on the unpacked circuit only. The registered checks
passed, then a wider analytical identity sweep found a new counterexample.
The [experiment log](../experiments/EXPERIMENTS.md) separates historical
results from the new proposal, vote and independent checks.

## POP-002 · Exact intermediate arithmetic

The [second round](../experiments/POP-002/README.md) passed both numerical
gates using signed radix-2²³ digits for shared products and corrections.
The first round’s exponent-53 counterexample is included in the wider sweep.
The isolated variant costs 347,136 extra bytes per thread. Its passed tests
do not validate the original packed paths or establish a speed advantage.

## 20 December 2026 · Metal precision controls

The [new MLX campaign](../results/public/gpu/README.md) revisited the
432 device skips on an accessible Metal GPU. It preserves the historical
outcomes and the original thresholds. [POP-003](../experiments/POP-003/README.md)
compares stock dense projections with TF32 enabled and disabled, plus an
experimental 32-thread FP32 reduction chosen by peer ballot. A one-product
counterexample isolates loss of low bits even without cancellation. Disabling
TF32 passed the small tests. A separate hand-packed INT4 test reproduced
precision loss on two larger shapes. These are ordinary GPU projections.
They do not test the paper formula, fix the CPU circuit or measure inference.
