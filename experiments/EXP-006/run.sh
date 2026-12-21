#!/bin/bash
# Run from the repository. Only the JSON summary goes to stdout.
set -eu
umask 077
case "${1-}" in
    ""|--native|--numpy|--replicate) ;;
    *) echo "Usage: bash run.sh [--native|--numpy|--replicate]" >&2; exit 2 ;;
esac
test "$#" -le 1 || exit 2
if [[ $(/usr/bin/uname -sm) != "Darwin arm64" ]]; then
    echo "Use a native Apple Silicon terminal on macOS." >&2
    exit 2
fi
if ! /usr/bin/xcode-select -p >/dev/null 2>&1; then
    echo "Install the Apple Command Line Tools first." >&2
    exit 2
fi
packet=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
mode=${1-}
replicate=0
if [[ $mode == --replicate ]]; then
    mode=--numpy
    replicate=1
fi
python313=$(type -P python3.13 || true)
if [[ $mode == --numpy && -z $python313 ]]; then
    echo "Full validation needs native CPython 3.13 on PATH." >&2
    exit 2
fi
if [[ -z $mode && -z $python313 ]]; then
    echo "Python 3.13 not found. Running the offline native check only." >&2
    mode=--native
fi
if [[ $mode != --native && $python313 != /* ]]; then
    echo "Use an absolute Python 3.13 directory on PATH." >&2
    exit 2
fi
work=$(/usr/bin/mktemp -d /tmp/thinmatmul-check.XXXXXXXX)
# Only remove this invocation's private scratch directory.
cleanup() {
    case "$work" in
        /tmp/thinmatmul-check.????????) /bin/rm -rf -- "$work" ;;
    esac
}
trap cleanup EXIT
mkdir "$work/home" "$work/tmp"
if ! /usr/bin/env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME="$work/home" \
    TMPDIR="$work/tmp" EXP006_REPLICATE="$replicate" GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
    GIT_TERMINAL_PROMPT=0 PIP_CONFIG_FILE=/dev/null PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    /bin/bash "$packet/validate.sh" "$work" "$python313" "$mode" \
    3>&2 4>&1 >"$work/detail.log" 2>&1; then
    echo "Validation failed. No successful report was produced." >&2
    exit 1
fi
