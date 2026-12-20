# Phase 4 packed CPU fallback

Native Metal reports no device in this session. Phase 4 therefore evaluates
`tm_paper_plan_execute_neon` using the existing C11 ABI and packed plan. GPU
candidate/control kernels and MPS remain unmeasured. See the saved
[phase 4 report](../results/public/README.md) for the final evidence.

This is the pinned paper's Section 2 Example 2.1, `prop:two`, at upstream
`e922bf6c181bb0025560e58036aafc817cf1a327`. `Joint.forward_eval/backward_eval`,
`Block.decode_eval` and `TwoColumns.correct` explain the three contractions
per block row. It is not the general narrow-panel theorem. The implementation
is described in [Attribution](ATTRIBUTION.md).

The new executor processes four packed rows and four columns together with
AArch64 AdvSIMD intrinsics. One strided activation load and one transpose
scratch load/store serve four rows. Each product feeds both forward and
transpose contractions. Forward sums use explicit four-lane FP32 reductions;
transpose additions retain row order. All marginals, decoding and tails are
included. It adds no plan or scratch allocation. `tm_neon_available()` detects
the compiled ISA; `TM_DISABLE_NEON` selects the original scalar executor.

It accepts the same immutable plan, X[N,2], Y[N,2] and disjoint float-aligned
scratch as `tm_paper_plan_execute`. Only even square N>=2 and M=2 are supported.
All even sizes have scalar tails; odd and rectangular shapes are unsupported
by the plan constructor. Conventional controls continue to handle rectangles.
The existing scalar packed executor remains available for direct comparison.

One plan owns `6*(N/2)^2` FP32 weights (A, B-transpose, A+B-transpose for both
block rows), `6*N` FP32 marginals, and a size_t header. Execution uses `14*N`
scratch bytes, with no activation conversion. The candidate can release the
original W after plan creation; the comparison harness retains W and all plans
so each control gets the same inputs. Whole-process peak RSS includes that
coexistence, validation buffers and Accelerate internals. Tracked heap bytes
exclude allocator overhead and stacks. No claim is made about device memory.

The FP32 numerical gate remains failed. The identity scale reproducer includes
N=2, vector-panel N=8 and panel+tail N=10. All first fail at exponent 24 because
FP32 `1+2^24` loses the unit contribution before marginal subtraction. See
[the diagnosis](../results/public/README.md). Timing on separately
validated ordinary random inputs does not repair this failure. Synthetic
ranking overlap is not downstream model-quality validation.

Reproduce locally, using new output directories:

```sh
make test
make all
./build/bench 768 2 31
python3 scripts/run-candidate.py results/local/candidate-checks validate
python3 scripts/run-candidate.py results/local/candidate-sweep sweep
python3 scripts/analyze-cpu.py results/local/candidate-sweep
```

The runner exits 1 when strict numerical gates fail; inspect `hard_failures`
separately. It compiles each variant into its own binary, snapshots all inputs,
records commands/status incrementally and requires a fresh destination. ASan
and UBSan are separate from optimized timing. No installs, GPU emulation,
private AMX interfaces, fixed-frequency claim or outlier removal is involved.

The CPU harness measures matching FP32 W[N,K] X[K,2] products with seed 123,
five warmups per backend/pool member, balanced cyclic order and raw paired
trials. Reused weights and rotating pools are separate; rotating pools do not
prove cold-cache traffic. The first-create `.setup.csv` is separate from 31
allocator-reuse `.setup-repeat.csv` observations. The latter free a plan before
timing its replacement in the same slot; destruction is excluded from P.
Only the final resident plans are validated before execution timing. The original
scalar and NEON executors share the identical plan, so switching between them
has zero incremental packing cost or persistent bytes.

For a conventional control or unpacked circuit, let S be the median paired
control-minus-candidate duration. If S<=0 there is no packing break-even. If
S>0, the reported first profitable reuse is `floor(P/S)+1`. Initial-create and
allocator-reuse P give separate estimates. These are calculations from measured
medians, not observed end-to-end reuse sequences. Bootstrap intervals describe
within-process paired ratios, conditional on the fastest observed control;
they do not establish cross-process stability or an inference speedup.

For N*K<256, each execution sample contains 128 calls, and CSV rows retain
`calls_per_sample`, `timed_region_seconds` and normalized `wall_seconds`. This
resolves sub-tick individual calls while applying identical work to every
backend. Such rows measure repeated-call averages; larger shapes measure one
call per sample. The analyzer verifies the count, normalization, shape, dtype,
trial pairing and order balance. The earlier failed single-call tiny-shape
sweep is retained locally with its explicit command failures.
