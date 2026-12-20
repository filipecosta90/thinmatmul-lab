# POP-001 · Widening the unpacked arithmetic

**Passed the two registered numerical checks. Rejected as a general repair.**
The first identity failure moved from exponent 24 to **53**. This experiment
measured accuracy only. It made no change to the active kernels.

## Selection

On 18 December 2026 a Codex coordinator collected three isolated proposals
on the [same brief](population/brief.md). The participants independently
favored FP64 arithmetic. [Proposal 1](population/proposal-1.md) used seven
vectors. [Proposal 2](population/proposal-2.md) and
[proposal 3](population/proposal-3.md) reused the caller’s scratch.
[Peer rankings](population/votes.md) selected proposal 3 by rank sum.

The [diagnostic patch](candidate.patch) widens the operands before each
addition, retains shared products, reductions, corrections and decoding in
FP64 and narrows at final output. It stores three intermediate vectors by
byte copy in the existing float scratch. For this test the coordinator
restricted unpacked execution to even N from 2 through 768 and used three
fixed arrays of 384 doubles (9,216 bytes total). This avoids the full-size
stack demand of the proposal. This patch is a test fixture with a narrower
domain than the library. It must stay out of normal builds.

## Results

Same Apple M6 host, Apple Clang 21.0.0, C11, modern Accelerate LP64.
The [eight observations](results.csv) include source hashes for both versions.
Counts are backend/column failures for the allocating and scratch variants,
and individual output mismatches for the analytical sweep.

| Mode | FP32 flags per variant | Widened flags per variant | Identity mismatches, exponents 0–30, FP32 → widened |
|---|---:|---:|---:|
| O3 | 91 | 0 | 15 → 0 |
| O3 with contraction off | 90 | 0 | 15 → 0 |
| ASan, O1 | 91 | 0 | 15 → 0 |
| UBSan, O1 | 91 | 0 | 15 → 0 |

1. **Compensated FP64 and exact oracles.** All eight runs passed 517 cases,
   128 analytical basis pairs and 425,711 exact output comparisons. The
   changed variants passed the stress gate. All other metric rows matched
   the corresponding baseline, including the still-failing packed controls.
2. **Direct identity check.** For W = I₂ and X = [[1,1],[1,2ᵉ]], each output
   must equal its input. The widened implementation passed all 124 outputs
   through e = 30. This check uses no dot-product oracle.

**Additional falsification.** Extending the same sweep through 60 revealed
the first widened mismatch at 53 in every mode. At O3, the expected
`[[1,1],[1,2^53]]` became `[[0,0],[1,2^53]]`. A power of two at that
exponent is representable as an FP32 input, but adding one to it in FP64
rounds away the unit. This is consistent with the precision-loss hypothesis.
The wider test lies outside the registered pass criterion. It rules out
general reliability even for representable identity inputs.

## Reproduce

From the repository root with Git, Clang and Python 3.11 or later, run
`python3 experiments/POP-001/run.py`. It applies the patch to a temporary
source copy and prints CSV on standard output. The diagnostics count the
**extended** sweep. A successful process means the measurements completed
and controls matched. Inspect the CSV for numerical failure counts. The
program leaves the recorded table unchanged. Only the Apple arm64 run is
reported here. No same-day timing floor, profile or performance verdict was
sought for a change in arithmetic precision.
