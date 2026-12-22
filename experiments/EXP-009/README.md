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

## Results on the M1 (2026-12-22)

Host: Apple M1, 4 performance and 4 efficiency cores, 16 GB, macOS 27.2.1,
Apple clang 21.0.0. Sources at the hashes recorded in [m1.json](m1.json).
**This was a shared development machine running on battery (under 25%
charge) while other benchmarks took turns under a lock.** Treat every M1
timing below as coarse. [analysis-m1.md](analysis-m1.md) is the unedited
output of `analyze.py m1.json`.

### Structural and numerical checks (P0 held)

- **Compiles and declines.** The same binary that the M6 will run built
  with no SME target flag and reported `feat_sme2: false`. All 17 SME2
  variants declined on every row. In each of the 8 processes of the run
  (forced fallback, untimed gate, 6 timed), 7,752 declined calls left
  the sentinel output untouched and 1,888 variant checks passed.
- **Fallback outputs.** Accelerate and NEON equaled the int64 products
  exactly. Against the FP64 oracle the largest error was 2.5 × 10⁻⁷ of
  Σ|x·w|, far inside the K × ε bound. Relative to |reference| the largest
  error was 0.12, on an output that cancels to nearly zero. That figure
  measures the conditioning of that output and includes Accelerate.
  NEON matched its scalar `fmaf` model bit for bit in 228 of 228 checks.
  Accelerate agreed on all exceptional-value classes.

### The SME2 kernels under emulation

No M1 can execute them. [emu-check.sh](emu-check.sh) builds the same
sources for Linux arm64 and runs the gate under QEMU 11.1.4 user-mode
emulation in a container ([log](emu-check.txt), clang 23.1.8, nine-shape
grid plus the five remainder shapes, plain C in place of Accelerate):

| Emulated CPU | SME2 selected | Variant checks | Scalar model mismatches |
|---|---|---:|---:|
| SME2, 512-bit streaming vectors | yes | 5,120 passed | 0 of 2,040 |
| SME2, 256-bit streaming vectors | no, vector length | 1,024 passed, 4,080 declines without a store | 0 of 120 |
| SME off | no, feature absent | 1,024 passed, 4,080 declines without a store | 0 of 120 |

So `mopa_t2`, `mopa_pk` and `fmla_za` compute the right values at every
split and B, bit-identical to their scalar order models, on an emulator.
**This is not Apple hardware and says nothing about speed.** The log was
taken at commit `c299657`. The only later change to `kernels.h` is a
barrier in the `dot256` timing probe, which the gate does not call.
`exp006_ref` needs Apple headers and was not emulated. EXP-006 ran it on
an M6.

### NEON alone against Accelerate on the M1 (P0b held)

Five default-threading processes, 15 interleaved rounds each. Positive
change is slower. Squares with reused inputs:

| X @ W.T | Accelerate µs | NEON µs | Paired median change | Floor | Verdict |
|---|---:|---:|---:|---:|---|
| 1×768 @ 768×768 | 13.74 (sgemv) | 54.83 | +298.3% | 15.8% | slower |
| 2×768 @ 768×768 | 27.54 (sgemv) | 56.28 | +104.3% | 19.4% | slower |
| 4×768 @ 768×768 | 50.53 (sgemm) | 81.37 | +60.8% | 30.7% | slower |
| 8×768 @ 768×768 | 50.49 (sgemm) | 142.31 | +181.9% | 35.1% | slower |
| 1×2048 @ 2048×2048 | 346.03 (sgemm) | 403.50 | +16.8% | 15.7% | slower |
| 2×2048 @ 2048×2048 | 715.38 (sgemv) | 457.75 | −35.1% | 15.4% | faster |
| 4×2048 @ 2048×2048 | 774.48 (sgemm) | 647.74 | −16.5% | 43.8% | within noise |
| 8×2048 @ 2048×2048 | 786.94 (sgemm) | 1035.42 | +31.4% | 95.1% | within noise |
| 1×4096 @ 4096×4096 | 1900.75 (sgemm) | 2147.38 | +12.1% | 27.4% | within noise |
| 2×4096 @ 4096×4096 | 3848.88 (sgemv) | 2488.54 | −35.6% | 16.5% | faster |
| 4×4096 @ 4096×4096 | 4254.71 (sgemm) | 3495.58 | −17.8% | 14.4% | faster |
| 8×4096 @ 4096×4096 | 4283.83 (sgemm) | 5312.54 | +25.2% | 18.1% | slower |

- Over all 144 reused rows NEON was faster on 5, within noise on 24 and
  slower on 115. **P0b held: 3% of rows pass, under the 10% falsifier.**
  Up to K = N = 1024 Accelerate is 1.4 to 4.4 times faster than NEON.
- **The noise floor is poor.** Across rows the floor has quartiles 8.8%,
  14.8% and 30.1%, maximum 241%. The in-process A/A slot stayed under
  2.5% on every square, so the spread is between processes: battery
  state and neighbors, not the interleaving.
- The five passing rows all have W of 16 MB or more (the M1 performance
  L2 is 12 MB) and B of 2 or 4. There Accelerate takes about twice its
  B = 1 time while NEON reads W once for all rows. That reading is a
  hypothesis. No profile or counter data supports it yet.
- An earlier complete run of the same kernels, before the `dot256` probe
  fix, gave 10 faster, 11 within noise and 123 slower with a median floor
  of 7.8%. It is not the reported run because the binary changed.
- The single-threaded Accelerate control changed no conclusion: on the
  M1, Accelerate used one CPU per wall second at these sizes either way.

## Verdict

**PARK.** Nothing here supports promoting or rejecting any SME2 design
choice, because no SME2 timing exists. What is established:

1. The harness, runner and analysis are ready and self-checking. Decline
   is safe on a machine without SME2.
2. The three SME2 formulations are arithmetically correct under
   emulation at 512 bits, and decline at other vector lengths.
3. On the M1, generalized NEON is **rejected** as a general replacement
   for Accelerate. A narrow large-W, B = 2 or 4 region is worth a
   controlled follow-up.

### Missing evidence and limits

- Every M6 number: P1 to P7 are untested.
- `mopa_t2` is not instruction-identical to EXP-006 at B = 2. It loads X
  from a transposed scratch. `exp006_ref` is the unchanged kernel, so
  the pair measures that difference.
- NEON tile sizes for B = 4 and 8, the `fmla_za` group count and the
  absence of prefetch in the SME2 loops were chosen without any M6
  feedback. A loss on the M6 may reflect tuning, not the formulation.
- Rotating inputs cover only two squares, with eight sets of X and W.
- QEMU validates semantics only. Apple's SME2 implementation could
  still differ in NaN payloads or flags, which the gate does not compare.
- Expected M6 wall time is roughly 20 minutes, extrapolated from 35 s
  per process on the M1 with 4 of 21 variants live. It was not measured.

### Next experiments

- **M6, first:** run [run-m6.sh](run-m6.sh), then `analyze.py`. Keep the
  JSON, including failures. If P2 is falsified, replace the mixed kernel
  by the single faster one and repeat EXP-006's NumPy replication.
- **M6, second:** for whichever formulation wins, sample the benchmark
  process with a permitted profiler to test the B/16 lane-utilization
  mechanism, and tune tile, group count and prefetch on a held-out seed.
- **M1:** rerun the large-W rows (W ≥ 16 MB, B = 2 and 4, plus rotating
  768) on mains power with the machine idle, at least five processes,
  and add a counter or profile comparison of passes over W. Until then
  the M1 gain stays a hypothesis.
