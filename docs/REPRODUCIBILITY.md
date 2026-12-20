# Reproduction guide

Run from the root of a fresh Git checkout. Use a trusted C11 compiler, Make,
Python 3.11 or later and Git. The CPU tests and smoke benchmarks run locally
without network access, credentials or administrator privileges. On macOS
use the Xcode command line tools with a macOS 13.3 or later SDK and runtime.
The historical [hardware and results](../results/public/README.md) refer to
the pre-hardening implementation. Expect fresh timings to vary.

## Build and validate

```sh
make -B all test CC=clang CFLAGS='-O3 -std=c11 -Wall -Wextra -Wpedantic -Werror'
python3 -W error -m unittest discover -s tests
./build/bench 768 2 31
mkdir -p results/local
./build/test --csv results/local/checks.csv --strict-numerics
```

The last command is expected to return **1** for FP32 stress failures.
A hard failure returns 2. The default C test checks structure, integer and
dyadic fixtures, ordinary-input accuracy and guards. See the [test contract](../tests/README.md).
The smoke benchmark uses fixed order and includes allocation. It cannot
establish competitive performance.

To isolate the identity failure on macOS, compile the two diagnostic programs
and inspect exponent 24. Omit the Accelerate define and framework on Linux.

```sh
for name in repro_paper2 repro_packed; do
  clang -O3 -std=c11 -Iinclude -DACCELERATE_NEW_LAPACK src/thinmatmul.c \
    "tests/$name.c" -lm -framework Accelerate -o "build/$name" || exit 2
  "./build/$name"
done
```

For separate ASan, UBSan, optimization, fallback and contraction checks, run
the following command. An exit of 1 includes expected numerical failures.
Inspect `hard_failures` in the private manifest. It must be empty to accept
the structural checks. Sanitized binaries are excluded from timing evidence.

```sh
python3 scripts/run-replication.py results/local/validation validate
```

## Matched CPU timing on Apple Silicon

Use a fresh destination for each run. Keep free memory available and unrelated
loads idle. The full schedule targets macOS arm64 with Accelerate and NEON
enabled, using nine backends on supported squares. Other platforms have
different backend counts and may lack complete order cycles for this analysis.

```sh
mkdir -p results/local
./build/cpu_bench 768 768 81 123 1 results/local/single
python3 scripts/run-replication.py results/local/replication replicate
python3 scripts/analyze-cpu.py results/local/replication 2000
python3 scripts/analyze-replication.py results/local/replication 2000
```

The harness takes N, K, trials, seed, pool size and a fresh output prefix.
It caps input weights at 1 GiB. Packed plans and the rest of the process
require extra memory. Validation compares both columns with compensated FP64
dots before timing. Setup, validation, samples and metadata are separate.
All final resident plans undergo validation. Thirty-one additional setup
measurements time replacement after freeing a slot. The [packing notes](PACKED_CANDIDATE.md)
describe amortization. Retain the run directory including its binary and
snapshots for the second analyzer. Run each analyzer once on new results.
Treat a partial directory as incomplete. Record the revision, source hashes,
compiler, flags, platform and seed when comparing runs.

## Optional MLX driver

```sh
python3 scripts/run-mlx-checks.py results/local/mlx-checks
python3 bench/mlx_baseline.py --output results/local/mlx-plan --plan-only
```

These commands check CPU infrastructure and the plan only. For a real GPU
run, use `python3 -I scripts/install-mlx.py` or an existing trusted MLX
environment and follow the [MLX procedure](MLX_BASELINE.md) with accessible Metal. Keep dense and quantized
results separate. A missing device or skipped configuration is incomplete
evidence. Never infer GPU speed or model throughput from CPU results.

For the [Metal follow-up](../results/public/gpu/README.md), use
`bash scripts/check-mlx-fp32.sh` after installing the pinned packages.
It checks the 64×64 case with TF32 disabled, then compares both settings
in two independent diagnostics. Use `--full` for seven fresh calibration
processes, paired timings and all 144 FP32 configurations. The complete
replay of the original 432 cases and separate supplemental runs is in the
linked record. Every launch uses a new directory below `results/local/`.

## Independent accuracy experiments

Run `python3 -B experiments/POP-001/run.py` to reproduce the FP64-intermediate
failure at exponent 53 and `python3 -B experiments/POP-002/run.py` to check
the [exact-intermediate candidate](../experiments/POP-002/README.md).
Both use disposable builds. The second requires both unpacked variants to
pass its numerical tests and all control rows to match the original build.
