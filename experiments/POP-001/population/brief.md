# POP-001 · Can we repair the FP32 two-column circuit?

Choose one minimal change to the unpacked `tm_paper_two_scratch` evaluation
in `src/thinmatmul.c`. Preserve the Section 2 shared products, FP32 inputs
and outputs and the existing public ABI. Do not substitute ordinary dots,
special-case test fixtures or change the packed kernels. Isolate the change
in a temporary source copy. A precision change must be named explicitly.

The historical O3 baseline has 91 failing paper2 column checks. At exponent
24 on the 2×2 identity it loses two ones and returns 16777214 for 16777216.
The expanded suite uses seeds 42, 123 and 2654435769. Packed NEON was slower
than SGEMV. This round targets numerical feasibility before further timing.

Submit one falsifiable hypothesis, specific change, predicted results, risk
and decisive falsifier. Prefer a simple repair with broad numerical coverage.
The coordinator will tally two peer rankings per proposal, lowest total first.
A tie or blocking objection to the leader requires revision, at most twice.

Two independent numerical gates must both pass under O3 and with contraction
disabled. First, require zero failing paper2 and paper2_scratch rows in the
compensated FP64 suite and unchanged structural and bounded exact checks.
Second, compare every identity output directly against X over exponents 0–30
without a numerical reference implementation. A single disagreement rejects
the repair. Unchanged packed paths remain separate negative controls.

There is no timing claim here. A/A noise is inapplicable to deterministic
output comparisons. Any later speed claim requires a new calibrated timing
round plus independent profile evidence from the timed binaries.
