# POP-003 · Restore accuracy for small dense FP32 GPU projections

The original MLX 0.32.5 path now runs on Metal on Apple M6. At K=N=64,
M=2, seed 123, dense FP32, warm single, the maximum absolute-product
normalized errors for two rows were 0.0002602402956478934 and
0.0003221535158541088. The original FP32 tolerance is 1e-5. The INT4
control passed a different workload. No GPU circuit integration exists.

Propose one opt-in GPU alternative for ordinary dense W[N,K] × X[M,K]ᵀ.
Retain all FP32 bits in the inputs, the reference, the thresholds and stock
measurements. Use only public APIs in the installed MLX package. No CPU
fallback, model downloads, changed fixtures, privilege or private interfaces.
Prioritize reliability, then small M performance and simplicity. Include a
mechanism, falsifier and boundaries. Rank the other two proposals by those
criteria. Lowest rank sum without a blocker advances. Revise ties or blockers
at most twice. The coordinator abstains.

Gate one requires the original real-device dense fixtures and independent
FP64 comparison for seed 123, M=1,2,4,8 on 64 and 768 squares, normalized
and zero-reference errors <=1e-5. Gate two uses analytical projections
that expose low mantissa bits and an independent check on the failure
mechanism. One reproducible miss rejects the proposed accuracy domain.
For speed, first require correctness on both sides. Use same-day A/A noise,
matched interleaved calls and independent profile evidence before acceptance.
No speed claims on failed baselines. Preserve failed or unsupported cases.
