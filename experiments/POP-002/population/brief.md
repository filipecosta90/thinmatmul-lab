# POP-002 · Can the unpacked circuit survive the full binary32 exponent range?

POP-001 passed the original suite but lost both unit outputs at exponent 53.
Choose a numerical repair for the unpacked Section 2 example. Keep the
shared contractions and corrections, finite FP32 inputs, FP32 outputs,
N even through 768 and unchanged packed controls. Use an isolated experiment.
No fixture detection, ordinary-dot substitution, fast-math or external packages.
Prioritize exactness over speed. Name resource costs and assumptions.

Three independent proposers each give one hypothesis, implementation,
prediction, risk and falsifier. Rank the other two by correctness coverage,
then auditability and bounded costs. Lowest rank sum wins without a blocker.
For a tie or correctness objection revise at most twice.

Gate A requires zero unpacked flags on the existing compensated FP64 suite,
unchanged exact and structural checks and unchanged control rows at O3
and O3 with contraction disabled. Gate B compares all four identity outputs
directly to X for each power of two from −149 through 127, including both
signs and swaps of the large and small columns. Include extremes at once
and independently check nonidentity, mixed-scale products with exact integer
arithmetic and one final round to nearest, ties to even. Any mismatch rejects
the proposed domain. No timings, A/A calibration or speed claim.
