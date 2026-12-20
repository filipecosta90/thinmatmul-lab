# EXP-003 · MLX GPU baseline

**PARK.** Test synchronized MLX dense and affine INT4 projections on Metal.

1. The MLX 0.32.5 device path failed before timing. All 432 cases were skipped.
2. An independent native Metal probe also enumerated zero accessible devices.
   The CPU oracle and memory plan validate infrastructure only.

The next test is a [small real-device correctness run](../../docs/MLX_BASELINE.md)
before any full sweep. A CPU fallback cannot count as GPU evidence.

The [20 December follow-up](../../results/public/gpu/README.md) reached
Metal. [POP-003](../POP-003/README.md) investigates the FP32 failures.
The original decision above records the evidence available overnight.
