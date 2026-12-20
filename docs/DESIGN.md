# ThinMatMul Lab · Apple Silicon experiment design

**Historical design proposal.** See the [measured outcomes](../results/public/README.md) for completed work.

**Research question**

Can a shared-product circuit reduce elapsed time for two simultaneous LLM projections on the Mac mini M6 at acceptable numerical error and memory cost? The first meaningful result is a reproducible crossover or a well-explained loss against the fastest equivalent implementation.

**Starting point**

The original baseline includes a C11 reference with double accumulation and float output, a portable loop, Darwin Accelerate SGEMM, an even-square two-column circuit, a smoke benchmark and tests. Earlier Linux smoke timing used a generic C loop. It establishes no M6 or MLX performance claim. The first target is one dense layer at two rows. Wider panels, quantization and model integration are separate milestones.

## 1. Mathematical contract

Use the [paper and formalization](https://github.com/izulin/thinmatmul), especially [Section 2 in main.tex](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/main.tex) and [proof map](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/formalization/lean/PROOF-MAP.md). Record the upstream revision before implementing another identity. Section 2 illustrates the construction. Repeating it on pairs of columns does not implement the general asymptotic result.

Use W[N,K] for weights, X[M,K] for activations and Y[M,N] = X Wᵀ. The C library computes W Xᵀ with activations stored as [K,M] and output [N,M]. Check the transpose explicitly with non-symmetric data. Time conversions when required by the caller.

For even square weights and two columns, see [Example 2.1](https://github.com/izulin/thinmatmul/blob/e922bf6c181bb0025560e58036aafc817cf1a327/main.tex#L220-L270). In our implementation, each block row invokes `pair` three times. The packed variant stores the row and column sums needed for correction. The circuit uses 1.5N² + 6N bilinear products versus 2N² for ordinary dots. At N=768 this gives 889,344 versus 1,179,648. The counts omit memory traffic and extra additions.

## 2. Correctness before timing

- Extend tests/test.c with basis vectors, identity, zero, signed random, non-power-of-two even sizes, identical columns, nearly cancelling values and mixed scales. Test N=2, 6, 14, 64, 126 and 768. Confirm invalid odd sizes are rejected until padding is implemented.
- Add an int64 oracle and inspect intermediate overflow bounds. For N≤768 and inputs in [-8,8], use exact integer comparisons on the FP32 circuit. Test every weight/activation basis pair at N=4. Keep independent FP64 outputs for floating-point error analysis because tm_reference rounds back to FP32.
- Report nonfinite counts, max absolute error, relative L2 and a per-output error normalized by sum of absolute products with a small floor. Report cancellation separately. Require exact agreement on bounded integer fixtures, finite results on finite bounded inputs and investigate any material degradation against the matched baseline. A zero reference needs an absolute-error check.
- For packed weights, compare with the same decoded weights, scales and biases. Separate quantization error from circuit error. Record accumulation precision. Check logits, top-k overlap, draft acceptance and output quality before promoting any model path.

## 3. CPU experiment

Add a specialized two-column loop with two independent accumulators per output, one traversal of each weight row and no allocation. Compare with two Accelerate SGEMVs, one SGEMM, the portable loop and paper2. Use compatible strides and exclude the oracle from timing. Check compiler vectorization and inspect assembly before hand-tuning NEON.

Keep an allocation-inclusive path. Add a reusable scratch path and an optional static-weight plan with precomputed row/column sums and packed Bᵀ. Track plan creation, bytes and reuse count. A packed copy of A+Bᵀ costs memory and can erase an arithmetic win. If setup time is P and per-call saving is S>0, the first profitable reuse count is floor(P/S)+1. If S≤0, report no break-even.

## 4. MLX and Metal

Use the same pinned [MLX](https://github.com/ml-explore/mlx) build for all A/B comparisons. Confirm the actual kernel with a Metal capture or profiler where available. Dispatch changes across releases and shapes.

| Sweep | Values |
|---|---|
| Rows M | 1, 2, 4, 6, 8, 9, 12, 16, 24, 32 |
| Square N=K | 768, 1536, 3072, 4096 |
| Rectangular K → N | 3840 → 15360, 5120 → 17408 and their reverse |
| Dense | FP32 controls, FP16, BF16 |
| Quantized | affine 4-bit group 64 first, then 8-bit and supported FP formats |

Start with M=1,2,4,8 and N=K=768,4096. Generate deterministic weights and activations, materialize them before timing and retain one shape at a time. Benchmark dense X @ W.T and mx.quantized_matmul with weights packed once outside the timed loop. Evaluate lazily built results with mx.eval and synchronize before and after each measured region. Use a repeated dependent chain for latency and independent batches for throughput. Alternate compatible projection shapes for dependency chains. Validate the chain remains finite. Avoid accidentally timing a cached graph output.

Compare the paper kernel at matching dtype and shape only. First prototype a dense Metal kernel using threadgroup tiles for coalesced access to Bᵀ, row and column reductions, and reusable marginals. Compare against a fused two-row Metal dot product and stock MLX. Track dispatch count, barriers and scratch traffic. Check device limits at runtime. GPU execution time and host-visible duration belong in separate columns.

For affine INT4, transposition crosses quantization groups. Decode using each original group's scale and bias before combining the blocks. Never sum packed codes as if they shared a scale. Account for extra metadata, dequantization, wider intermediates and any expanded weights. Keep the stock path for unsupported cases. For rectangular matrices start with square tiles and direct tail handling. Document all padding and reductions.

## 5. Measurement and memory

- Use native arm64, record macOS, SDK, compiler flags, backend versions, git revision, source hashes, chip, memory, seed and power conditions. Keep unrelated workloads idle. Log available thermal evidence. Do not assume fixed core placement.
- Run at least five warmups, then 31 paired trials per exploratory case, alternating or randomizing order. Repeat promising cases in three fresh processes. Preserve raw samples. Use paired median ratios and a bootstrap interval. Avoid p99 claims from short runs. The current bench emits only summary statistics and fixed order, so extend it before drawing conclusions.
- Separate reusable weights from a rotating pool large enough to expose DRAM traffic. For a 5120 × 17408 layer, one FP32 weight matrix is 340 MiB, BF16 is 170 MiB and raw INT4 is 42.5 MiB before metadata. Stream the FP64 oracle in chunks. On 16 GB start with one layer and no loaded LLM. Record peak memory, swap delta and memory pressure. Scale down the pool on pressure and label the result.
- Save raw CSV rows with run_id, trial, order, backend, kernel, dtype, accumulation, M,N,K, group size, cache mode, setup time, wall time, GPU time when available, peak bytes, max absolute error, relative L2 and status. Report skipped configurations explicitly. Retain raw data locally.

## 6. Promotion criteria and downstream tests

A proposed research gate is a repeatable ≥10% median improvement over the best equivalent baseline on a real model shape, with the paired 95% interval excluding slowdown and no unexplained correctness regression. This is a target, not a forecast. A CPU result alone cannot predict Metal performance. If arithmetic savings disappear, quantify the cost and keep the negative result.

For end-to-end testing, start with a locally available 4-bit 4B–8B model that fits comfortably. Pin model revision, context, prompt tokens, generation length and sampling settings. Use MLX-LM for single-stream, concurrent decode and speculative verification. Measure accepted tokens/s, time to first token, per-token latency and memory. Distinguish tokens per expert from total batch size. Test GGML's Metal implementation in llama.cpp separately using an equivalent format and pinned revision. Ollama and Redis follow only after backend evidence.

## 7. Existing work to reproduce

- [MLX #3764](https://github.com/ml-explore/mlx/pull/3764) introduced qmv_wide. [#4265](https://github.com/ml-explore/mlx/issues/4265) discusses dependent-chain benchmarks and small-row weight reuse.
- [MLX #4819](https://github.com/ml-explore/mlx/issues/4819) covers numerical differences across batch sizes.
- [llama.cpp #27441](https://github.com/ggml-org/llama.cpp/pull/27441) and [#25453](https://github.com/ggml-org/llama.cpp/pull/25453) provide small-batch alternatives. Verify applicability on M6 before using their results.
- [MLX-LM #2044](https://github.com/ml-explore/mlx-lm/pull/2044) covers grouped experts. Treat reported speedups as hypotheses until reproduced.
