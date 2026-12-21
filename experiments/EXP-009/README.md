# EXP-009 · SME2 kernel design space for thin FP32 matmul (2026-12-21)

**PARK. Prepared on an M1, not yet measured on an M6.** The M1 has no
SME or SME2, so no SME2 instruction was executed on Apple hardware for
this record and **this record contains no M6 timing**. Everything
M6-specific is a prediction with a falsifier, a self-checking runner and
an emulator check. The M1 evidence covers compilation, runtime decline,
fallback correctness and a NEON-only timing sweep.

## Question

[EXP-006](../EXP-006/README.md) covers two FP32 rows, K and N from 256 to
2048, and one fixed split: the first quarter of the output columns on
SME2 and the rest on NEON. Which parts of that design are load-bearing?
This experiment sweeps, in standalone C with no NumPy, for `Y = X @ W.T`
with X of shape B × K and W of shape N × K:

| Axis | Values |
|---|---|
| (a) SME2 share of the output columns | 0, 1/8, 1/4, 3/8, 1/2, 1 |
| (b) Rows B | 1, 2, 4, 8 |
| (c) K and N | 256, 512, 768, 1024, 2048, 4096, all 36 pairs |
| (d) SME2 formulation | `mopa_t2`, `mopa_pk`, `fmla_za`, plus the unchanged EXP-006 kernel |
| (e) Streaming entry and exit | isolated calls, and a NEON call preceded by an empty streaming call |

Baselines are Accelerate `cblas_sgemm` (one call) and `cblas_sgemv`
(B calls), with a second `cblas_sgemm` slot as the in-process A/A.

### A correction to the brief

The task described (d) as "an outer-product (FMOPA, ZA tiles) formulation
versus the current one". The current EXP-006 SME2 kernel **already is**
an FMOPA kernel. It transposes 16 × 16 blocks of W through ZA tiles 0
and 1 and accumulates outer products in tiles 2 and 3. Axis (d) is
therefore defined as three ways to spend the ZA resources:

- **`mopa_t2`**: the EXP-006 formulation generalized to B rows. Two tiles
  transpose, two accumulate, 32 columns per pass. X is transposed into a
  K × B scratch inside the timed call, so that one predicated load
  fetches the B activations of one k.
- **`mopa_pk`**: FMOPA from W packed once at setup into 16-column panels.
  All four tiles accumulate, 64 columns per pass, no transposition in the
  call. **It changes the setup policy** (one extra copy of W, pack time
  reported per row), so it is reported in its own class and never
  competes with the drop-in variants in the headline.
- **`fmla_za`**: SME2 multi-vector `FMLA` into the ZA array. W rows are
  read as they are stored. Each instruction updates four 16-lane dot
  products, so every lane does useful work at any B. The accumulation
  order differs: 16 lane sums per output, reduced in a fixed tree.
- **`exp006_ref`**: the published kernel, extracted byte for byte from
  [dual.patch](../EXP-006/dual.patch) (hash-checked) at its fixed 1/4
  split, B = 2, within its validated range. It anchors this harness to
  the EXP-006 result.

FMOPA uses B of the 16 tile rows, so its useful work per instruction is
B/16. That is the mechanism behind predictions P3 and P4.

## Predictions and falsifiers, fixed before any timing

Written before the first timing run on any machine. Δ is the paired
median change in latency against the faster of the two Accelerate calls
for that row, negative is faster. "Floor" is the row's noise floor from
five fresh processes, as defined in [the protocol](../EXPERIMENTS.md).
A row "passes" when Δ ≤ −2% and |Δ| exceeds the floor. The predictions
for M6 are guesses about a machine I could not measure. They are
recorded so that the M6 run can refute them.

| ID | Host | Prediction | Falsifier |
|---|---|---|---|
| P0 | M1 | Every SME2 variant declines without storing. All fallback outputs pass both oracles. | Any store on decline, any oracle failure, any SME2 entry. |
| P0b | M1 | Generalized NEON does not pass against Accelerate on at least 90% of the 144 reused rows. Accelerate on M1 uses a matrix coprocessor that plain NEON cannot match. | NEON passes on more than 10% of rows. |
| P1 | M6 | `exp006_ref` at B = 2, K = N = 768, reused inputs passes with Δ ≤ −15%. EXP-006 measured −26% through NumPy, whose fixed overhead dilutes both sides. | Δ > −10%, or within the floor. The EXP-006 gain then does not reproduce natively. |
| P2 | M6 | At B = 2, K = N = 768 the best interior split (1/8 to 1/2) of `mopa_t2` beats both endpoints, share 0 and share 1, by more than the floor. EXP-006 chose 1/4 on this hardware. | An endpoint is as fast or faster within the floor. A sequential split of two kernels in one thread should then be dropped for the single faster kernel. |
| P3 | M6 | The best SME2 share is nondecreasing in B. At B = 8 on squares ≥ 768, FMOPA at share 1 beats NEON (share 0) by at least 25%. At B = 1 no drop-in variant passes against `cblas_sgemv` on at least 5 of 6 squares. | Best share falls as B grows; B = 8 FMOPA gain under 10%; or B = 1 passes on 3 or more squares. |
| P4 | M6 | `mopa_pk` at share 1 is at least 15% faster than `mopa_t2` at share 1 on squares ≥ 768 at every B. `fmla_za` at share 1 beats `mopa_t2` at share 1 for B ≤ 2 and loses to it at B = 8. | `mopa_pk` gain under 5% (transposition is not the bottleneck), or the `fmla_za` ordering is reversed at both ends. |
| P5 | M6 | At K = N = 4096 the best drop-in Δ is smaller in magnitude than at K = N = 768 for every B, and under 10%. At B = 8 Accelerate spends more than 1.5 CPU seconds per wall second there. | Gain at 4096 at least as large as at 768. |
| P6 | M6 | One streaming entry and exit with ZA costs under 1 µs median. `neon_after_sm` is within the floor plus 1 point of `neon` on every square. | Over 2 µs, or a NEON slowdown after streaming exit beyond the floor plus 2 points. Small shapes then cannot amortize entry. |
| P7 | M6 | With rotating inputs the best drop-in Δ at K = N = 768, B = 2 is smaller in magnitude than with reused inputs, as in EXP-006 (−21.6% against −26.0%). | Rotating gain larger than reused by more than the floor. |

The time gate cannot establish a mechanism. P2 to P4 name mechanisms,
but only a profile or counter breakdown on the M6 could confirm them.

## Method

- **Source.** [kernels.h](kernels.h) holds the kernels and the scalar
  models. [exp009.c](exp009.c) is the harness. Flags are
  `-std=c17 -O3 -ffp-contract=off`. SME2 functions carry
  `target("sme,sme2")` attributes, so the binary runs on any arm64 Mac.
- **Runtime detection.** `sysctl hw.optional.arm.FEAT_SME2` must be 1
  before the first streaming entry. Then the streaming vector length must
  be 512 bits. Otherwise every SME2 variant declines and the report says
  why. `--force-fallback` exercises the decline path on an SME2 machine.
- **Correctness gate, before timing, every variant, every shape and B.**
  1. Exact integers: operands in −8..8, every partial sum exact in
     binary32, output must equal independent int64 dot products.
  2. FP64 oracle: uniform operands in (−1, 1), every output within
     K × ε₃₂ × Σ|x·w| of a double-accumulated reference. The report gives
     the maximum error relative to Σ|x·w| and relative to |reference|.
  3. Canaries on both sides of the output. A declining variant must
     leave the whole sentinel output untouched.
  4. Exceptional values at K = N = 256: +∞ and 0 × ∞ in four columns.
  5. Reported, not gating: bitwise agreement with a scalar `fmaf` model
     of each kernel's accumulation order.
  Five extra shapes outside the timing grid exercise remainder paths.
  The first failure prints the input position and both values, exits
  nonzero and leaves no report.
- **Timing.** Per row, each variant is calibrated to batches of about
  2 ms, then 15 rounds visit all variants, rotating the starting variant
  and alternating direction. A sample is batch wall time over calls.
  Paired changes are per-round ratios to the Accelerate sample of the
  same round. The report keeps every sample.
- **Inputs.** `reused`: one X and W per row. `rotating`: 8 X and W sets
  cycled call by call at K = N = 768 and 2048. All buffers are 128-byte
  aligned. Setup is excluded from timed calls, except the X transposition
  inside the FMOPA variants. Output buffers are reused.
- **Noise floor.** [run-m6.sh](run-m6.sh) runs five fresh processes with
  default Accelerate threading and one with single-threaded Accelerate.
  Per row the floor is (largest median − smallest median) / smallest
  median of the baseline across the five processes. The single-threaded
  process is a secondary control, since every candidate is one thread.
- **CPU time.** Each sample also records process CPU time over wall
  time, to show where Accelerate uses more than one thread.

## Run on the M6

From the checkout root, in a native arm64 terminal with the Apple Command
Line Tools, on stable power with other work idle:

```bash
bash experiments/EXP-009/run-m6.sh --out exp009-m6.json &&
python3 experiments/EXP-009/analyze.py exp009-m6.json
```

It needs no network, Python packages, sudo or NumPy. `--quick` runs a
nine-shape grid first if you want a short trial. The runner builds in a
private temporary directory, checks forced fallback, runs the untimed
gate over the full grid, then the six timed processes, and writes one
JSON report. It refuses to overwrite a report and writes nothing on
failure. [analyze.py](analyze.py) prints the headline table and
evaluates P1 to P7.

## Results

Pending. Filled in after the M1 sweep. M6 results require the run above.
