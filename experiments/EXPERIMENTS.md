# Experiment log

The first five entries reconstruct the overnight work from recorded evidence.
They predate population selection. There were no retrospective ballots, no
same-day A/A calibration for those timings and no confirming runtime profiles.
Phase 6 audited the records and repeated correctness checks.

| Record | Question | Outcome | Independent check or missing evidence |
|---|---|---|---|
| [EXP-001](EXP-001/README.md) | Does the two-column identity remain reliable in FP32? | REJECT general use | Direct identity sweep and compensated FP64 |
| [EXP-002](EXP-002/README.md) | Can scratch reuse or static packing beat the fastest CPU control? | REJECT for tested sizes | Fresh processes and independent setup measurements |
| [EXP-003](EXP-003/README.md) | Can MLX supply a GPU baseline? | PARK | Native Metal probe also found zero accessible devices |
| [EXP-004](EXP-004/README.md) | Does four-row NEON packing make the circuit competitive? | REJECT competitive claim | Matched paired control and replication. Mechanism unconfirmed |
| [EXP-005](EXP-005/README.md) | Does the CPU loss persist across processes and seeds? | Loss reproduced | Independent raw-data analysis and cycle resampling |
| [EXP-006](EXP-006/README.md) | Does the two-row NumPy prototype fall back safely and reduce FP32 latency? | [M1 fallback passed on all 120 shapes](EXP-006/m1.json). [M6 at 768 and open M4/M5 replication](EXP-006/REPLICATION.md) | C sentinel and analytical oracle, instrumented NumPy and exact integer dots |
| [EXP-007](EXP-007/README.md) | Does a hand-written NEON thin GEMM beat Accelerate on an M1 below some size? | REJECT. One thread lost or tied wherever W fits L2. PARK unpredicted wins once W leaves L2 and with a four-thread pool | [144 cells, five A/A runs per mode](EXP-007/results/m1/results.csv). Shared machine, warm noise floor near 19%. No hardware counters, no M6 run |
| [POP-001](POP-001/README.md) | Can a change to the unpacked circuit pass both numerical gates? | Passed registered fixtures, failed at exponent 53 | Oracle suite and analytical identity |
| [POP-002](POP-002/README.md) | Can exact shared products survive the full binary32 exponent range? | Passed tested cases | FP64 suite, analytical identity and independent integer dots |
| [POP-003](POP-003/README.md) | Can small dense FP32 GPU projections retain low bits? | Passed with TF32 disabled and with the selected kernel | Compensated FP64 and exact single-product probes |

## How new rounds work

Adapted from the [HDR workspace process](https://github.com/redis-performance/hdr-agent-workspace/blob/efcc886637a4f7e6e037a250e14cdaebe84e682b/AGENTS.md#the-optimization-loop)
and its [first population record](https://github.com/redis-performance/hdr-agent-workspace/blob/efcc886637a4f7e6e037a250e14cdaebe84e682b/experiments/POP-001/README.md).
The coordinator fixes the workload, baseline, mechanism and falsifiers before
collecting three independent proposals. Each proposer ranks the other two
and may object on correctness or measurement grounds. The coordinator does
not vote. A unique lowest sum with no blocker advances. Revise at most twice
before recording no agreement. Save the brief, proposals, ballots and verdict.
Keep unsuccessful experiments separate from active kernels.

Two different questions govern a **speed** claim.

1. **Did time improve?** After passing correctness, repeat the same binary at
   least five times on the day of the test. For each row let the noise floor
   be (largest median − smallest median) / smallest median. Interleave matched
   A/B measurements with identical data, flags, precision, pool and setup
   policy. Require a time reduction of at least 2% exceeding the floor, with
   no other row slowing by more than its floor plus one percentage point.
   A failed time gate rejects the speed claim.
2. **Did the predicted mechanism change?** On the same binaries, compare
   sampling profiles or a hardware-counter breakdown against a prediction
   fixed in the brief. On macOS, use a permitted profiler on the benchmark
   process only. Record the symbol, event, units, sample counts and uncertainty.
   Assembly and a second timing analysis alone cannot establish the mechanism.
   Park unexplained gains or unavailable profile evidence. Never promote a
   numerically failing kernel on timing alone.

A **numerical** round instead compares against two independent references.
Require the bounded exact and compensated FP64 checks plus an analytical
oracle with known answers. One counterexample can disprove a universal claim.
Passing finite fixtures supports only the stated domain. See the [template](TEMPLATE.md).
