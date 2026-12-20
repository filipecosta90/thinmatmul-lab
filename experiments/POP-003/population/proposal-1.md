# A · SIMD reduction

Use one 32-thread SIMD group per output. Each lane accumulates FP32 FMAs
over strided K indices, then simd_sum combines the lanes. Require a verified
32-lane SIMD width. This minimizes synchronization but leaves reduction
order to the platform. Reject on either gate. Compare stock projections
with independent reduced-precision predictions.
