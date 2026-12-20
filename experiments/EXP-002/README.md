# EXP-002 · Removing allocation and packing static weights

**REJECT a competitive crossover on the measured cases.** Reuse scratch or
precompute packed weights and marginals to reduce per-call work.

1. The [52-process sweep](../../results/public/phase2-sweep.csv) put packed
   execution at 17.56 times paired SGEMV time at 768 and 11.46 at 4096
   (O3, two columns, one matrix). Packing was already excluded.
2. [Fresh processes](../../results/public/phase2-repeats.csv) retained the loss.
   Positive setup time cannot pay back when execution already costs more.
   This arithmetic excludes a packing break-even for these observations.
   There is no runtime profile identifying the bottleneck.

Recreate the workloads with `scripts/run-cpu.py` in `sweep` and `confirm`
modes, then use `scripts/analyze-cpu.py` on each new destination.
