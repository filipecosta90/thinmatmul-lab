#!/bin/bash
# EXP-009 runner. Builds the standalone harness, checks correctness, then
# times it. Writes one JSON report, or nothing if any step fails.
#
#   bash experiments/EXP-009/run-m6.sh --out exp009-m6.json [--quick]
#
# Optional environment: EXP009_LOCK_DIR=<path> takes that directory as a
# mutex around each timed process, for a machine shared with other
# benchmarks. EXP009_REPS=<n> changes the five default-threading
# processes (at least five are needed for the noise floor).
set -eu
umask 077
out=
grid=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out=${2-}; shift 2 ;;
        --quick) grid=--quick; shift ;;
        *) echo "Usage: bash run-m6.sh --out REPORT.json [--quick]" >&2; exit 2 ;;
    esac
done
if [[ -z $out ]]; then
    echo "Usage: bash run-m6.sh --out REPORT.json [--quick]" >&2
    exit 2
fi
if [[ -e $out ]]; then
    echo "Refusing to overwrite $out." >&2
    exit 2
fi
if [[ $(/usr/bin/uname -sm) != "Darwin arm64" ]]; then
    echo "Use a native Apple Silicon terminal on macOS." >&2
    exit 2
fi
if ! /usr/bin/xcode-select -p >/dev/null 2>&1; then
    echo "Install the Apple Command Line Tools first." >&2
    exit 2
fi
here=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
reps=${EXP009_REPS-5}
lock=${EXP009_LOCK_DIR-}
flags="-std=c17 -O3 -ffp-contract=off -Wall -Wextra"
work=$(/usr/bin/mktemp -d /tmp/exp009.XXXXXXXX)
held=0
cleanup() {
    if [[ $held == 1 ]]; then
        /bin/rmdir "$lock" 2>/dev/null || true
    fi
    case "$work" in
        /tmp/exp009.????????) /bin/rm -rf -- "$work" ;;
    esac
}
trap cleanup EXIT
trap 'exit 130' INT TERM

sha() { /usr/bin/shasum -a 256 "$1" | /usr/bin/cut -c1-64; }
fail() { echo "EXP-009 runner: $1 No report was written." >&2; exit 1; }

# The published EXP-006 kernel, extracted unchanged and hash-checked.
patch="$here/../EXP-006/dual.patch"
test "$(sha "$patch")" = ddc16328a8a8986f01c72afd0f9fce81e265fd08a1c7b11fbad6023d4f7790ba ||
    fail "EXP-006 dual.patch is missing or modified."
/usr/bin/awk '
    /^\+\+\+ b\/numpy\/_core\/src\/umath\/matmul_sme2.h$/ { header=1; next }
    header && /^\+/ { print substr($0, 2) }
' "$patch" > "$work/matmul_sme2.h"
test "$(sha "$work/matmul_sme2.h")" = 9f6ad35b95d2179cdd230882a00a6bf325ae9df0c47bd0424aa35c013b569d0c ||
    fail "The extracted EXP-006 header does not match its recorded hash."

echo "EXP-009: building" >&2
# shellcheck disable=SC2086
/usr/bin/clang $flags -Wno-nullability-extension -DEXP009_WITH_EXP006 \
    -I "$work" "$here/exp009.c" -framework Accelerate -o "$work/exp009" ||
    fail "The build failed. Update the Command Line Tools if arm_sme.h is missing."

if /usr/bin/pmset -g batt 2>/dev/null | /usr/bin/grep -q "Battery Power"; then
    echo "EXP-009: warning, running on battery. Timings may be throttled." >&2
fi

echo "EXP-009: forced fallback check" >&2
"$work/exp009" --out "$work/fallback.json" --check-only --force-fallback $grid ||
    fail "The forced fallback check failed."
/usr/bin/grep -q '"sme2_kernels_selected": false' "$work/fallback.json" ||
    fail "Forced fallback still selected SME2."

echo "EXP-009: correctness gate, no timing" >&2
"$work/exp009" --out "$work/gate.json" --check-only $grid ||
    fail "The correctness gate failed."
if /usr/bin/grep -q '"sme2_kernels_selected": true' "$work/gate.json"; then
    echo "EXP-009: SME2 kernels selected and correct. Timing." >&2
else
    echo "EXP-009: this host declined SME2. Timing the fallback variants only." >&2
    echo "EXP-009: the report cannot support any SME2 claim." >&2
fi

run_timed() {
    local index=$1 threads=$2
    if [[ -n $lock ]]; then
        until /bin/mkdir "$lock" 2>/dev/null; do /bin/sleep 15; done
        held=1
    fi
    echo "EXP-009: timed process $index ($threads Accelerate threading)" >&2
    local status=0
    "$work/exp009" --out "$work/run-$index.json" --threads "$threads" $grid ||
        status=$?
    if [[ -n $lock ]]; then
        /bin/rmdir "$lock"
        held=0
    fi
    test "$status" = 0 || fail "Timed process $index failed."
    /usr/bin/grep -q '"passed": true' "$work/run-$index.json" ||
        fail "Timed process $index has no passing gate."
}
total=$((reps + 1))
for ((i = 1; i <= reps; i++)); do
    run_timed "$i" default
done
run_timed "$total" single

{
    printf '{\n"experiment": "EXP-009", "report_version": 1,\n'
    printf '"sources": {"exp009.c": "%s", "kernels.h": "%s", "dual.patch": "%s"},\n' \
        "$(sha "$here/exp009.c")" "$(sha "$here/kernels.h")" "$(sha "$patch")"
    printf '"flags": "%s -DEXP009_WITH_EXP006 -framework Accelerate",\n' "$flags"
    printf '"default_threading_processes": %d, "single_threading_processes": 1,\n' "$reps"
    printf '"forced_fallback_check": "pass", "untimed_gate": "pass",\n'
    printf '"runs": [\n'
    for ((i = 1; i <= total; i++)); do
        /bin/cat "$work/run-$i.json"
        if [[ $i -lt $total ]]; then printf ',\n'; fi
    done
    printf ']\n}\n'
} > "$work/report.json"
(set -C; /bin/cat "$work/report.json" > "$out") || fail "Cannot write $out."
echo "EXP-009: wrote $out. Next: python3 $here/analyze.py $out" >&2
