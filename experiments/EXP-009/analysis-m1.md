## EXP-009 on Apple M1, macOS 27.2.1

- SME2 kernels selected: **no** (FEAT_SME2 not reported).
- Correctness gate passed in all 6 processes. Per process: 1888 variant checks, 7752 declines without a store, maximum error 2.45e-07 relative to sum|x w| and 1.19e-01 relative to |reference|, scalar model mismatches 0 of 228.
- 5 default-threading processes, 15 interleaved rounds each.

### Headline, squares only (use --all for every row)

| X @ W.T shape | baseline | baseline µs | best drop-in | candidate µs | paired change | floor | in-process A/A | verdict | best prepacked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x256 @ 256x256 | sgemv | 1.62 | neon | 6.37 | +293.9% | 3.5% | 0.0% | slower | n/a |
| 2x256 @ 256x256 | sgemv | 3.23 | neon | 6.56 | +102.9% | 3.2% | 0.1% | slower | n/a |
| 4x256 @ 256x256 | sgemm | 6.00 | neon | 9.20 | +53.3% | 8.9% | 0.3% | slower | n/a |
| 8x256 @ 256x256 | sgemm | 6.04 | neon | 16.12 | +166.6% | 8.9% | 0.2% | slower | n/a |
| 1x512 @ 512x512 | sgemv | 6.28 | neon | 24.94 | +296.2% | 8.1% | 0.0% | slower | n/a |
| 2x512 @ 512x512 | sgemv | 12.52 | neon | 25.68 | +105.0% | 10.7% | 0.2% | slower | n/a |
| 4x512 @ 512x512 | sgemm | 23.45 | neon | 36.50 | +55.9% | 9.2% | 0.2% | slower | n/a |
| 8x512 @ 512x512 | sgemm | 23.49 | neon | 63.74 | +171.5% | 8.8% | 0.2% | slower | n/a |
| 1x768 @ 768x768 | sgemv | 13.74 | neon | 54.83 | +298.3% | 15.8% | 0.0% | slower | n/a |
| 2x768 @ 768x768 | sgemv | 27.54 | neon | 56.28 | +104.3% | 19.4% | 0.1% | slower | n/a |
| 4x768 @ 768x768 | sgemm | 50.53 | neon | 81.37 | +60.8% | 30.7% | 0.2% | slower | n/a |
| 8x768 @ 768x768 | sgemm | 50.49 | neon | 142.31 | +181.9% | 35.1% | 0.1% | slower | n/a |
| 1x1024 @ 1024x1024 | sgemv | 23.47 | neon | 99.71 | +326.4% | 0.9% | 0.2% | slower | n/a |
| 2x1024 @ 1024x1024 | sgemv | 47.10 | neon | 104.21 | +121.3% | 7.6% | 0.5% | slower | n/a |
| 4x1024 @ 1024x1024 | sgemv | 93.99 | neon | 145.71 | +55.0% | 13.3% | 0.2% | slower | n/a |
| 8x1024 @ 1024x1024 | sgemm | 132.37 | neon | 252.42 | +90.3% | 57.9% | 0.4% | slower | n/a |
| 1x2048 @ 2048x2048 | sgemm | 346.03 | neon | 403.50 | +16.8% | 15.7% | 0.8% | slower | n/a |
| 2x2048 @ 2048x2048 | sgemv | 715.38 | neon | 457.75 | -35.1% | 15.4% | 1.2% | faster | n/a |
| 4x2048 @ 2048x2048 | sgemm | 774.48 | neon | 647.74 | -16.5% | 43.8% | 1.7% | within noise | n/a |
| 8x2048 @ 2048x2048 | sgemm | 786.94 | neon | 1035.42 | +31.4% | 95.1% | 1.4% | within noise | n/a |
| 1x4096 @ 4096x4096 | sgemm | 1900.75 | neon | 2147.38 | +12.1% | 27.4% | 2.4% | within noise | n/a |
| 2x4096 @ 4096x4096 | sgemv | 3848.88 | neon | 2488.54 | -35.6% | 16.5% | 0.9% | faster | n/a |
| 4x4096 @ 4096x4096 | sgemm | 4254.71 | neon | 3495.58 | -17.8% | 14.4% | 0.4% | faster | n/a |
| 8x4096 @ 4096x4096 | sgemm | 4283.83 | neon | 5312.54 | +25.2% | 18.1% | 0.9% | slower | n/a |
| 1x768 @ 768x768 rot | sgemv | 51.25 | neon | 60.88 | +19.3% | 29.2% | 0.8% | within noise | n/a |
| 2x768 @ 768x768 rot | sgemv | 69.20 | neon | 63.31 | -9.4% | 32.8% | 0.7% | within noise | n/a |
| 4x768 @ 768x768 rot | sgemv | 100.16 | neon | 86.90 | -12.1% | 18.2% | 0.8% | within noise | n/a |
| 8x768 @ 768x768 rot | sgemm | 105.73 | neon | 149.73 | +42.4% | 21.3% | 0.6% | slower | n/a |
| 1x2048 @ 2048x2048 rot | sgemv | 509.90 | neon | 480.27 | -6.2% | 23.8% | 0.9% | within noise | n/a |
| 2x2048 @ 2048x2048 rot | sgemv | 908.33 | neon | 516.69 | -41.7% | 56.2% | 1.9% | within noise | n/a |
| 4x2048 @ 2048x2048 rot | sgemm | 1114.25 | neon | 673.50 | -39.0% | 15.4% | 2.0% | faster | n/a |
| 8x2048 @ 2048x2048 rot | sgemm | 1070.38 | neon | 1066.96 | +0.1% | 13.0% | 0.6% | within noise | n/a |

Best drop-in candidate over 144 reused rows: 5 faster, 24 within noise, 115 slower.

- `neon`: best share is faster on 5 of 144 rows.

### Streaming entry and exit in isolation

| case | median ns | min ns | worst p95 ns |
|---|---:|---:|---:|
| plain_call | 1.0 | 0.9 | 1.1 |
| dot256 | 14.5 | 14.5 | 15.3 |

### Predictions

| ID | state | evidence |
|---|---:|---:|
| P0b | held | NEON faster than Accelerate on 5 of 144 rows (3%). |
| P1 | not testable | SME2 declined on this host. |
| P2 | not testable | SME2 declined on this host. |
| P3 | not testable | SME2 declined on this host. |
| P4 | not testable | SME2 declined on this host. |
| P5 | not testable | SME2 declined on this host. |
| P6 | not testable | SME2 declined on this host. |
| P7 | not testable | SME2 declined on this host. |

### Control: single-threaded Accelerate, one process

No noise floor is available for this control.

| X @ W.T shape | default baseline µs | single baseline µs | best drop-in | paired change |
|---|---:|---:|---:|---:|
| 1x256 @ 256x256 | 1.62 | 1.76 | neon | +272.5% |
| 2x256 @ 256x256 | 3.23 | 3.51 | neon | +91.3% |
| 4x256 @ 256x256 | 6.00 | 6.40 | neon | +46.3% |
| 8x256 @ 256x256 | 6.04 | 6.44 | neon | +154.7% |
| 1x512 @ 512x512 | 6.28 | 6.77 | neon | +276.0% |
| 2x512 @ 512x512 | 12.52 | 13.56 | neon | +93.0% |
| 4x512 @ 512x512 | 23.45 | 25.57 | neon | +46.8% |
| 8x512 @ 512x512 | 23.49 | 25.51 | neon | +155.3% |
| 1x768 @ 768x768 | 13.74 | 13.74 | neon | +298.6% |
| 2x768 @ 768x768 | 27.54 | 27.62 | neon | +104.3% |
| 4x768 @ 768x768 | 50.53 | 49.35 | neon | +65.1% |
| 8x768 @ 768x768 | 50.49 | 49.32 | neon | +188.5% |
| 1x1024 @ 1024x1024 | 23.47 | 23.61 | neon | +321.6% |
| 2x1024 @ 1024x1024 | 47.10 | 47.13 | neon | +120.4% |
| 4x1024 @ 1024x1024 | 93.99 | 93.81 | neon | +54.9% |
| 8x1024 @ 1024x1024 | 132.37 | 131.82 | neon | +92.1% |
| 1x2048 @ 2048x2048 | 346.03 | 318.94 | neon | +28.1% |
| 2x2048 @ 2048x2048 | 715.38 | 625.74 | neon | -27.0% |
| 4x2048 @ 2048x2048 | 774.48 | 684.60 | neon | -5.6% |
| 8x2048 @ 2048x2048 | 786.94 | 675.85 | neon | +51.6% |
| 1x4096 @ 4096x4096 | 1900.75 | 1950.08 | neon | +10.7% |
| 2x4096 @ 4096x4096 | 3848.88 | 4210.38 | neon | -34.7% |
| 4x4096 @ 4096x4096 | 4254.71 | 4963.08 | neon | -21.0% |
| 8x4096 @ 4096x4096 | 4283.83 | 4347.67 | neon | +25.1% |

