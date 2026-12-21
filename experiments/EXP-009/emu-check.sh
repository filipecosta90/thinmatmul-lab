#!/bin/bash
# Optional. Runs the EXP-009 correctness gate with the SME2 kernels under
# QEMU user-mode emulation (512-bit streaming vectors) in a Linux arm64
# container. This checks arithmetic and memory behavior of the SME2 code
# on a host without SME2. It is an emulator, not Apple hardware, and it
# produces no timing. Needs Docker and network access for the image.
set -eu
here=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
grid=${1---quick}
docker build -q -t exp009-emu -f "$here/Dockerfile.emu" "$here" >/dev/null
docker run --rm -v "$here":/src:ro exp009-emu sh -c '
    set -eu
    qemu-aarch64 --version | head -1
    clang --version | head -1
    clang -std=c17 -O3 -ffp-contract=off -Wall -Wextra -static \
        /src/exp009.c -lm -o /tmp/exp009
    for cpu in max,sme512=on,sme256=off,sme128=off max,sme=off \
               max,sme512=off,sme256=on,sme128=off; do
        echo "== qemu-aarch64 -cpu $cpu"
        qemu-aarch64 -cpu "$cpu" /tmp/exp009 --out /tmp/emu.json '"$grid"' 2>&1 |
            grep -v " ok$"
        grep -E "sme2_kernels_selected|\"gate\"" /tmp/emu.json
    done'
