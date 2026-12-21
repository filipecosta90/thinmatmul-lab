#!/bin/bash
# EXP-007 protocol runner for any Apple Silicon Mac. No sudo, network or
# private interface. Usage:
#   bash experiments/EXP-007/run.sh OUTPUT_DIR [VARIANT]
# OUTPUT_DIR must not exist. It receives check.txt, bandwidth.csv, host.json,
# RUNS same-binary sweeps per cache mode and the analysis. Set BENCH_LOCK to
# a directory path to serialize timing with other jobs on a shared machine.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: run.sh OUTPUT_DIR [VARIANT]}
variant=${2:-0}
runs=${RUNS:-5}
budget=${BUDGET_MS:-150}
bs=${B_LIST:-1,2,4,8}
sizes=${SIZE_LIST:-256,512,768,1024,2048,4096}
[[ ! -e $out ]] || { echo "$out exists" >&2; exit 2; }
mkdir -p "$out"
bin=$(bash "$here/build.sh")
held=0
release() { if [[ $held == 1 ]]; then rmdir "$BENCH_LOCK" 2>/dev/null || true; held=0; fi; }
trap release EXIT INT TERM
locked() {
    if [[ -n ${BENCH_LOCK:-} ]]; then
        until mkdir "$BENCH_LOCK" 2>/dev/null; do sleep 15; done
        held=1
    fi
    "$@"
    release
}
"$bin" check | tee "$out/check.txt"
python3 - > "$out/host.json" <<PY
import json, subprocess
def sysctl(name):
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None
print(json.dumps({
    "cpu": sysctl("machdep.cpu.brand_string"),
    "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
    "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
    "l1d_bytes": sysctl("hw.perflevel0.l1dcachesize"),
    "l2_bytes": sysctl("hw.perflevel0.l2cachesize"),
    "memory_bytes": sysctl("hw.memsize"),
    "sme2": sysctl("hw.optional.arm.FEAT_SME2"),
    "macos": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
    "compiler": subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
    "variant": $variant, "runs": $runs, "budget_ms": $budget,
    "veclib_maximum_threads": "${VECLIB_MAXIMUM_THREADS:-unset}",
}, indent=1))
PY
locked "$bin" bw > "$out/bandwidth.csv"
for mode in warm cold; do
    for run in $(seq 1 "$runs"); do
        # One fresh process per B keeps each locked section short.
        for b in ${bs//,/ }; do
            locked "$bin" sweep "$mode" "$variant" "$budget" "$b" "$sizes" "$sizes" \
                > "$out/$mode-run$run-b$b.csv"
        done
        echo "$mode run $run done" >&2
    done
done
python3 "$here/analyze.py" "$out"
