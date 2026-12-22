# Snapshot lifetime, allocation and first writes on Apple Silicon

This study asks whether a faster opposite-order FP32 copy improves
an entire eight-use sequence when copies stay live and inputs change. It
also separates destination preparation from first-write costs. Measurements
are for a single active caller. They do not control cache contents, purge
pages, model system memory pressure, or measure contention with a peer.

Use the builds from the [paired instructions](../paired/PLAN.md).

## Run locally

Use this trusted private workspace on the M6, after building both
paired/wheels/stock and paired/wheels/refined. Keep other timing jobs idle.
Use a fresh simple output name for every run. From the EXP-010 directory run

```bash
PY=paired/env/bin/python
"$PY" -I -B bank/test_reader.py
"$PY" -I -B bank/run.py preflight --check
"$PY" -I -B bank/run.py trial1 --first 872101
"$PY" -I -B bank/run.py trial2 --first 872106
"$PY" -I -B bank/summary.py bank/trial1/seed*.jsonl
```

The first command checks synthetic records and tiny untimed operands
with the local stock wheel. The second runs the new wheel
identity checks and tiny functional checks with no timing samples.
The next two commands use disjoint groups of five seeds. The final
command reconstructs CSV from existing records. Add --json for JSON.
Compare the two groups independently, retaining all failures. The
planning estimate is 8–14 minutes per group. A guard checks for elapsed
time over 22 minutes at case boundaries. Keep interrupted files and
specify only complete seed paths explicitly for partial analysis.

The runner uses isolated Python, a minimal environment, local wheel
installations and no external action. Each seed starts fresh stock,
stock duplicate, refined and refined duplicate workers. Verify the
expected revision, Accelerate, import paths, identical NumPy versions,
and exact binary and package initializer digests against the corresponding
wheel contents. The native binaries and wheels must differ between
builds, match within a pair, and remain stable across a group. This
assumes a trusted local build tree. Record source hashes, worker logs,
raw seed JSONL, summary.json and summary.csv.

## Primary comparisons

Two primary cases use B=2 and B=8. Keep sixteen distinct 768-square
weights live. Compare the same W.T.copy() API in the refined wheel
against stock, including creation, all products and final release. Each
case applies the entire bank eight times in round-robin order for 128
products. Compare against a separately measured stock W.T view as well.
A gain over stock copy alone does not establish a reason to switch a
caller currently using views. Use stock_best for the latter decision
along with the view comparison and numerical evidence.

The remaining cases are diagnostics. Use one, four or sixteen weights
and eight distinct signed X arrays per weight in each round. Randomize
the weight permutation and offset in a bank of 32 X arrays per weight.
A round never reuses an X. Other rounds revisit the same input bank.
Pair weights, all X values, order and offset across builds and controls.
The input pool is identical across the three lifetimes for a given
seed, weight count and B. These are independent products, without
cross-weight activation dependencies.

| Lifetime | Creation | Product order | Release |
|---|---|---|---|
| stream | Prepare one RHS per W | All eight for that W | Release immediately after use eight |
| held | Prepare every RHS up front | All eight for each W in turn | Release the whole bank at end |
| rotate | Prepare every RHS up front | One for each W in turn, eight passes | Release the whole bank at end |

The ordinary right operand in the control is W.T, prepared once per
weight. The candidate and stock snapshot use W.T.copy() once per weight.
Both arms allocate and release a fresh output after every product.
Original weights remain live. Charge plan creation, multiplication and
teardown. Input selection and random generation are outside timing.
Phase timestamps add some Python overhead, especially with per-weight
release. Compare variants within identical lifetimes. Release is the
drop of the final Python reference. The allocator may retain memory.

## Copy diagnostics

Use (N,K,bank) for W[N,K]. Measure (768,768,1), (768,768,4),
(768,768,16), (768,3072,4), (3072,768,4), (1537,2077,3), (2048,2048,2)
and (3072,3072,1). Measure five destination lifetimes.

* **drop** allocates W.T.copy() for each W, releasing it before the next W.
* **hold** allocates the same copies, retaining all until the bank ends.
* **first** reserves a fresh anonymous private mapping, creates dense C
  array views and does no explicit destination writes until np.copyto.
* **resident** uses an identical mapping and zero-fills it once before
  measuring np.copyto. This touches destination pages without reading W.
* **repeat** uses an identical mapping and performs a prior np.copyto of
  every W.T into its destination before the measured overwrite.

For drop and hold report complete wall time. For the mapping controls
the comparison metric is the np.copyto loop alone. Reservation and any
preconditioning are outside the timed interval, reported separately.
Time releasing array views and closing the mapping separately after the
copy. CPU and fault counts cover copy and release, excluding reservation
and preconditioning. A repeat can also warm source data. The operating
system controls residency and may recycle pages. Interpret these as
different explicit object lifetimes, never as guaranteed cache states.
Observe Darwin process minor and major fault counter deltas around each
bank. These counters include interpreter activity. Zero or quantized
counts do not establish that no underlying page activity occurred.

## Safety and verification

The largest single weight or destination bank is under 37 MiB. At the
primary B8 case one worker has 36 MiB of W, 36 MiB of snapshots, 12 MiB
of activations and one 24 KiB result. Each worker creates one case at a
time. Only one worker executes a timed command at once. The parent
sums the Darwin process high-water resident byte counts of itself and
the four concurrent workers, checking at initialization, after samples
and at case release. Stop when that conservative sum reaches 1500 MB.
The report gives peak_bytes for the measured group. This can count
shared pages multiple times and sums maxima reached at different times.
It is an empirical guard with headroom, not a hard OS memory limit.

Preflight checks complete bitwise equality of the copied weights,
storage independence, all three mapped destinations, integer products
against int64 and signed products against a conservative FP64 bound on
two inputs per weight. Every signed product in the activation pool is
checked for finiteness. Compare full per-API output hashes across all
workers. Count layout-related bit changes, sign changes and argmax
differences in summary.json. Verify original W and X hashes again at
case exit. Preflight uses the same operands as the timed loops. Outputs
inside timing are discarded immediately. Absence of observed changes
does not guarantee general FP32 accuracy.

## Analysis

Randomize case order and use balanced Williams orders for worker slots
within each method, and separately for method order. The five-copy-method
order uses a reversed second set of rotations. Record 80 matched rounds
per copy case and 112 per application case. All IPC and input selection
are outside timing. The reader validates slot positions, ordered neighbors,
sample counts, time identities, payload checks, cross-lifetime hashes,
memory guard records and distinct seeds.

Each CSV row reports whole-bank microseconds. Application rows include
eight products per weight. Positive percentages equal 100 times one
minus trial / reference. Pair the slower trial duplicate against the
faster reference duplicate per round. stock_best uses the fastest of
both stock APIs and duplicates in that round. Independently compare
CPU. Use the same selected metric pair for phase times and fault
counts. setup_us, core_us, release_us and excluded_us describe the trial.
For raw copies setup is inside core. Separate medians need not sum to
the median total. JSON retains both sides and all per-seed summaries.
The central estimate uses duplicate midpoints. Read central_loss
alongside the stricter gain screen to detect marginal regressions.

Take within-seed medians followed by the median and range across seeds.
The floor is the maximum of 2%, paired A/A noise and the two cross-seed
spreads. A/A uses the largest median duplicate discrepancy relative
to the faster duplicate, followed by the median across seeds. Spread
is 100 times the maximum / minimum seed cost minus 100. Require at
least five seeds, every seed median positive and median gain above the
floor for clears_wall on the specified metric. passes also requires a
complete wall measurement, no median CPU or bank p95 loss above 2%
and compatible outputs. The p95 compares nearest-rank quantiles of
the paired round totals per seed. It describes bank tails only.
A strong regression uses the reverse test with the faster candidate
against the slower reference. Treat all screens as descriptive and
confirm primary results in the second independent group.

## Replication plan update

The original 960 MB guard summed each distinct process's historical
high-water mark. The first run stopped at 969 MB. Keep those data and
the original plan separately. Rerun both groups from new seeds using
a 1500 MB aggregate guard on the 16 GB test host. No change to shapes,
work or scoring. This is a conservative safety cutoff rather than a
measurement of simultaneous live allocations.
