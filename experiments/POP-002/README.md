# POP-002 · Exact intermediates for two-column multiplication

**Both numerical gates passed.** The exponent-53 identity failure from
[POP-001](../POP-001/README.md) disappears when all shared products and
corrections stay exact until the final FP32 rounding. This result applies
to a separate, bounded numerical experiment. The ordinary builds and
historical FP32 measurements remain unchanged.

## Selection and scope

The [brief](population/brief.md) specified two independent checks before
implementation. Three Codex sessions proposed [fixed-width limbs](population/proposal-1.md),
[sparse signed digits](population/proposal-2.md) and [dense signed digits](population/proposal-3.md).
[Peer voting](population/votes.md) selected sparse digits. The coordinator
implemented this design in [exact.c](exact.c) using fixed thread-local
workspace to avoid a large stack frame.

This is the [pinned Section 2 example](../../docs/ATTRIBUTION.md) with the
same three contractions per block row. It accepts finite IEEE binary32 inputs,
even N from 2 through 768 and two columns. It requires the standard binary32
bit layout and matching integer and float byte order. It rejects nonfinite
inputs before writing output. Exact zero becomes positive zero. Tiny nonzero
results can round to signed zero. Overflow rounds to signed infinity.

## Why the range fits

- Every finite binary32 value is an integer times 2⁻¹⁴⁹. Split that integer
  into signed base-2²³ digits. A shifted 24-bit significand occupies at most
  two digit positions, from 0 to 12. A pre-add retains at most four terms.
- The convolution forms at most 16 digit products per shared scalar product.
  The same terms feed both reductions. Product bins 0 through 24 have units
  of 2⁻²⁹⁸ times a power of the radix. Marginals sum at most 384 pre-adds.
- A conservative absolute bound per decoded coefficient, before carrying,
  is `4 × 384 × (16 + 8) × 2^46 < 2^62`. This includes the marginal
  corrections. Carrying divides the previous bin by 2²³, leaving room
  in signed 64-bit arithmetic. Input magnitudes in scaled units are below
  2²⁷⁷. The corresponding bounds for one pre-add, shared product and sum
  are 2²⁷⁸, 2⁵⁵⁶ and 2⁵⁶⁵. Correction and four-term decoding give a bound
  below 2⁵⁶⁸, within 575 available bits.
- Floor carries preserve negative contributions. After sign extraction,
  the final guard bit, sticky bits and retained parity select the nearest
  binary32 result with ties to even. This range argument supports the
  implementation review. It is not a formal proof of the C source.

## Observations

Run on Apple M6 arm64, macOS 27.0.1, Apple Clang 21.0.0, C11 with modern
Accelerate LP64. [Recorded rows and generated source hash](results.csv)
give one result per build. Counts below are for each unpacked entry point.

| Build | Original FP32 flags | Exact intermediate flags | Independent bit mismatches |
|---|---:|---:|---:|
| O3 | 91 | 0 | 0 |
| O3 with contraction off | 90 | 0 | 0 |
| ASan at O1 | 91 | 0 | 0 |
| UBSan at O1 | 91 | 0 | 0 |

1. **Existing test suite.** Each version passed 517 cases, 128 basis pairs
   and 425,711 exact comparisons. Each target had 714 per-column metric
   rows. The runner compared every other backend row with the matching
   original build. Packed controls still contribute 182 O3 flags.
2. **Direct identity and independent exact dots.** The [probe](probe.c)
   requires bitwise agreement between both unpacked entry points. The
   [Python oracle](oracle.py) checks 4,448 identity outputs against X,
   sweeping exponents −149 through 127 with signs, column swaps and
   simultaneous extremes. For 6,528 other outputs it uses direct arbitrary
   precision integer dots, then binary search over adjacent FP32 encodings.
   These include midpoint ties, overflow, tiny residuals after cancellation,
   randomized raw finite values and a 768×768 boundary case. Counts refer
   to distinct output positions per build, without counting both APIs twice.

## Reproduce

From the checkout root run `python3 -B experiments/POP-002/run.py` with
Python 3.11 or later and Clang with ASan and UBSan. The [runner](run.py)
substitutes the experiment in a temporary translation unit, tests both
versions and emits CSV. A failed gate returns a nonzero status.

The experiment reserves 347,136 bytes of additional workspace per thread
for four product vectors and one marginal vector. The scratch API still
validates its original buffer. The implementation is synchronous and cannot
be reentered on the same thread. This is a feasibility result with different
arithmetic costs. No timing, GPU or model-quality benefit was evaluated.
