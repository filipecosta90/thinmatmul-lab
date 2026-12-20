#!/bin/bash
# Offline Metal regression checks. Invoke with bash from the checkout.
set -euo pipefail
umask 077
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --full ) ]]; then
    echo 'Usage: bash scripts/check-mlx-fp32.sh [--full]' >&2
    exit 2
fi
unset CDPATH
cd -P -- "$(dirname -- "$0")/.."
if [[ -L results || -L results/local ]]; then
    echo 'Refusing a redirected results directory.' >&2
    exit 2
fi
python3 -I scripts/install-mlx.py --check
mkdir -p results/local
out=$(mktemp -d results/local/mlx-fp32.XXXXXXXX)
echo "Saving private evidence under $out"
py=.venv-mlx/bin/python
export MLX_ENABLE_TF32=0
"$py" -IB -c 'import mlx.core as mx, sys
sys.exit(mx.config.get("MLX_ENABLE_TF32", 1) != 0)'
printf 'MLX_ENABLE_TF32=0\n' > "$out/baseline-settings.txt"
"$py" -IB bench/mlx_baseline.py --output "$out/small" --dtypes float32 \
    --shapes 64x64 --rows 2 --modes single --cache-modes warm --validate-only
"$py" -IB experiments/POP-003/int4_probe.py > "$out/int4-probe.csv"
if [[ ${1:-} == --full ]]; then
    "$py" -IB experiments/POP-003/run.py --output "$out/pop3"
    "$py" -IB bench/mlx_baseline.py --output "$out/off" --dtypes float32 --max-bytes 3221225472
else
    "$py" -IB experiments/POP-003/run.py --output "$out/pop3" --validate-only
fi
echo 'FP32 checks passed with TF32 disabled. See the separate TF32-on control results.'
