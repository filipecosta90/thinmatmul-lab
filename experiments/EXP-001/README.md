# EXP-001 · FP32 accuracy

**REJECT general FP32 reliability.** The exact arithmetic of Example 2.1
motivated a direct check on identity weights.

1. The Phase 1 compensated FP64 comparison flagged [91 O3 column checks](../../results/public/phase1-failures.csv).
   Exact bounded inputs passed. Disabling contraction left 90 flags.
2. In the [analytical sweep](../../results/public/identity.csv), the expected
   result is the input itself. At exponent 24 the first row became two zeros
   instead of two ones. No reference dot product enters this comparison.

See [diagnostic commands](../../docs/REPRODUCIBILITY.md). The failure concerns
floating-point evaluation. It does not refute the theorem.
