# Opposite-order NumPy copy regression sweep

Use the builds from the [paired instructions](../paired/PLAN.md).

## Offline invocation

From the EXP-010 directory after the stock and refined builds finish, with no other timing jobs active

```bash
PY=paired/env/bin/python
"$PY" -I -B survey/test_reader.py &&
"$PY" -I -B survey/run.py preflight --check &&
"$PY" -I -B survey/run.py first &&
"$PY" -I -B survey/run.py second --holdout-from first
```

The first two commands use synthetic reader checks and small, untimed
identity and bitwise checks. The remaining commands run the two groups
serially. Each measured command uses five fresh seeds with a shared
25-minute worker budget. Plan for roughly 12–19 minutes per group on M6,
subject to allocator behavior, clocks, and the number of targeted repeats.
Each command needs a fresh simple label. Preserve incomplete runs.
A partial group cannot contribute to results. Retry the full group
under a fresh label if interrupted. Identical seed retries are dependent.

Each output directory contains a source snapshot, manifest, per-worker
logs, raw JSONL, summary.json and summary.csv. For read-only reanalysis

```bash
"$PY" -I -B survey/first/sources/summary.py survey/first
"$PY" -I -B survey/second/sources/summary.py survey/second --csv
```

Use a trusted local workspace. No installations, external data or uploads.
The coordinator launches independent Python interpreters through the
paired environment. Workers import exactly the extracted local package
under paired/wheels/stock or paired/wheels/refined. They verify the loaded native
extension and package initializer against the respective wheel, imported
paths, revision, common version, per-wheel binary digest and Accelerate BLAS.
Require distinct stock and refined wheel and extension digests, the same
identities across groups, and agreement between duplicate workers.
This checks artifact identity, without attesting to all build inputs.

## Frozen discovery and independent follow-up

The target is the already selected polished NumPy assignment change on
one M6. Compare like-for-like APIs only. This study tests shape coverage,
regressions and exact copies. It cannot infer speed of later matmul calls,
behavior under contention, other CPUs or actual C dispatch from timing.
The design was written with knowledge of prior small prototype studies.
The broad sweep includes every listed cell, with no filtering by gain.

Discovery uses process groups 912101–912105. Holdout uses 912106–912110.
The fixed families cover tiny and degenerate cases, prime and skinny
rectangles, both sides of 64 and 4096, near powers of two, large odd
matrices, both orientations and shifted storage. Each group adds 32
deterministic random geometries, one set per group, with no overlap.
The dimension generator, distributions, order, exact shapes and API
selection are in design.py. Each unselected group comprises 769 cells
over 159 distinct geometries, 646 predicted candidates and 123 controls.
Report the two random sets separately. Do not select or drop shapes after
observing data.

Holdout reads the complete discovery records and recomputes its screens.
Before any second-group timing, its manifest freezes a watch list of
**every** cell with a negative midpoint wall change, midpoint CPU loss
above 2%, or measured midpoint p95 loss above 5%. All those exact
API/shape/alignment combinations receive additional repetitions on fresh
seeds. A watched discovery-only random shape is appended with kind
retest. Watched common cells retain their original kind. Use the retest
field to identify targeted repetitions. Report discovery and holdout
separately. Do not pool selectively retested cells as extra unselected
observations. If no cells trigger, the independent grid still runs.
Requiring identical source hashes prevents changing the protocol between
groups. The reader does not authenticate untrusted evidence.

## Work and storage

All labels use the original C-order float32 W[N,K]. Input data are
deterministic random words for each seed and geometry, with signed zero,
subnormal, infinity, finite extreme and signaling/quiet NaN payloads
inserted where the size permits. Both variants see identical inputs.
Source addresses are offset from a 128-byte boundary. Offsets 4 and 28
remain float-aligned while breaking 16-byte alignment. Preallocated
destinations use offsets 12 or 60 in these shifted cases. Offsets 1 and
3 are deliberately unaligned controls. Fresh NumPy allocations retain
the allocator's natural alignment.

| API | Measured expression | Source and destination |
|---|---|---|
| copy | W.T.copy() | F view to fresh C |
| copyF | W.copy(order="F") | C to fresh F |
| toC | np.copyto(dst, src) | W.T view to existing C |
| toF | np.copyto(dst, src) | W to existing F |
| contig | np.ascontiguousarray(W.T) | F view to fresh C |
| sameC | np.copyto(dst, src) | W to existing C |
| sameF | np.copyto(dst, src) | W.T view to existing F |

The C and F API labels are correlated. The underlying physical transpose
may be the same. Predictions assume dense opposite orders with N,K each
in [64,4096], matching native descriptors and natural alignment. The
guard acts on normalized iterator axes, which may also arise from
higher-rank inputs. This test confines the performance question to 2D.
Degenerate inputs can be contiguous in both orders.

Initialize W and preallocated destinations before samples. Verify integer
payloads in bounded slices before and after each case under raised NumPy
floating-point errors, verify guard bytes, shape, dtype, storage independence
and order, require all source digests to match across workers and check
the digest again after the last operation. Poison preallocated destinations
after preflight and verify the last timed result before overwriting it.
Fresh allocations are released inside the measured loop. Their equivalent
operations are checked outside timing. No assertion claims validation of
every timed allocation or detection of all out-of-bounds reads.

Only one worker receives a timing request at a time. Two stock and two
refined workers are fresh per seed. Others wait on pipes. At 4096² the
largest case owns 64 MiB of source and 64 MiB of destination per worker.
Initialization and checks chunk temporaries at 1 MiB or smaller. Bound
the sum of coordinator and worker process peak RSS below 1500 MB using
macOS ru_maxrss at each case boundary. Retain the high-water value.
This is a post-case guard, not an OS allocation limiter.

## Pairing and screens

Shuffle case order by seed. Each randomized four-round Williams block
balances every process position and every within-round predecessor.
Use 20 rounds up to 2²² elements and eight rounds above. For watched
holdout cells use 32 and 20 rounds respectively. A sample repeats the
same operation floor(16 MiB / payload), clamped to 1–2048 iterations.
Time includes public API overhead and allocation and release when
applicable. CPU spans that same loop. Exclude pipes, RNG, setup,
guards and correctness checks. No forced eviction, affinity pinning,
frequency or thermal control. This is a warmed repeated-copy experiment.

Positive percentages mean 100 × (1 − refined / stock). Compute each
round's midpoint from the two worker times per variant, then median
paired changes within each seed and the median across seeds. Strict
uses the slower refined worker and faster stock worker. Optimistic
uses the faster refined worker and slower stock worker. CPU uses its own
pair selection. Separate time medians need not reproduce paired ratios.
The CSV reports per-copy microseconds, midpoint seed range, worst
midpoint round, paired CPU savings and p95 savings of duplicate-midpoint
loop averages. p95 uses nearest ranks within each seed with at least
20 rounds. A blank p95 means insufficient rounds. Even 20 rounds only
resolve the second-largest observation. These are not single-copy tails.

For each seed take the larger of the two within-variant median absolute
A/A discrepancies relative to the faster duplicate. The uncertainty
floor is the maximum of 2%, median A/A, and the two cross-seed spreads
of midpoint cost medians, 100 × (maximum / minimum − 1). A win requires
five positive strict seed medians and a median strict gain above this
floor. A loss requires five negative optimistic seed medians and a median
optimistic loss larger than the same floor. repeated_loss requires this
loss in both groups. repeated_negative flags smaller negative midpoint
results on both occasions regardless of noise. Review these plus CPU,
p95, all controls and new holdout-only losses even if no strong regression
is confirmed. The thresholds are descriptive, with no multiplicity
correction or guarantee of equivalent performance elsewhere.

## Replication change

The original discovery run stopped at the first 4093 by 4091
preallocated F-order destination, following 30 completed cases.
No child failure diagnostics were present. The original memory gate
had stopped a separate allocation study at a similar aggregate limit.
Keep those partial files. Use the same ordered grid and a 1500 MB
sum-of-high-water-marks limit here. Log the actual sum on any stop.
Do not use the incomplete first run in either full group.

## Bounded-memory rerun

The previous runner stopped at 1938014208 bytes summed peak RSS for
its four children and parent. That was the 57th discovery cell. Preserve
both previous runs. This new copy uses anonymous private page-backed
mappings with sentinels for pre-existing source and destination storage
and explicitly collects garbage between cells. Ordinary allocating
copies still use NumPy's allocator. Mappings are filled before timing.
Keep the same 1500 MB summed peak cutoff and the identical paired order.
The data cannot isolate either change as the cause of the earlier peaks.

## Worker lifetime

The mapped variant stopped at 1725579264 summed historical peak bytes
on the 72nd discovery cell. Preserve the partial grids. Bound worker
lifetime independently of each method's speed. Start a fresh set of
all four interpreters between cells if the next allocating copy would
bring the sum of per-cell output sizes above 100 MiB, or if the last
sum of peak bytes plus four pairs of the new payload exceeds 1320 MB.
Keep the 1500 MB sum stop. Recheck all build identities, use identical
seeds and case orders and log the worker generation on every row.
Never restart within a paired comparison. No inference about the cause
of allocator retention. The time guard is now 25 minutes for five seeds.
