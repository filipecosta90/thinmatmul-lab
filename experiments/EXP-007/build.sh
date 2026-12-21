#!/bin/bash
# Build the EXP-007 harness into build/exp007 at the checkout root.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || {
    echo "EXP-007 needs a native arm64 macOS terminal" >&2
    exit 2
}
[[ ! -L $root/build ]] || exit 2
mkdir -p "$root/build"
cc -O3 -std=c11 -Wall -Wextra -Wpedantic -mcpu=apple-m1 \
    "$here/thin_neon.c" "$here/bench.c" -framework Accelerate -lpthread -lm \
    -o "$root/build/exp007"
echo "$root/build/exp007"
