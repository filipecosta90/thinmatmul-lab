# EXP-004 · Packed four-row NEON

**REJECT the competitive claim.** The four-row executor reuses activation
loads and updates transpose scratch across rows.

1. In the [final sweep](../../results/public/phase4-sweep.csv), the executor
   beat the scalar packed path but lost to the fastest conventional backend
   on all 30 supported configurations. Four earlier tiny-shape timings failed.
   For N×K below 256, the revised harness averaged 128 calls per sample.
2. [Replication](../EXP-005/README.md) preserved both observations. No
   sampling or counter evidence isolates the proposed reuse mechanism.
   The internal optimization therefore remains unconfirmed under the speed
   acceptance rule. The new path also retained 91 numerical failures.

See [packing, setup and commands](../../docs/PACKED_CANDIDATE.md).
