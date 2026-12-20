#!/bin/sh
set -efu
umask 077
cd "$(dirname "$0")/.."
sizes=${SIZES:-128 384 768 1536 3072}
batches=${BATCHES:-1 2 4 8 16 32 64}
reps=${REPS:-11}
check_number() {
  case "$1" in ''|*[!0-9]*|0*) echo "expected positive decimal" >&2; exit 2;; esac
  [ "${#1}" -le 5 ] && [ "$1" -le "$2" ] || exit 2
}
check_number "$reps" 10000
for n in $sizes; do check_number "$n" 16384; done
for b in $batches; do check_number "$b" 256; done
[ ! -L results ] && [ ! -L results/local ] || exit 2
mkdir -p results/local
dest=$(mktemp -d results/local/matrix.XXXXXXXX)
make -B all
make -B test
{
  date -u
  git rev-parse HEAD
  uname -sm
  "${CC:-cc}" --version
  if [ "$(uname -s)" = Darwin ]; then
    sw_vers
    sysctl -n machdep.cpu.brand_string hw.memsize
  fi
} > "$dest/host.txt"
set -C
for n in $sizes; do
  for b in $batches; do
    ./build/bench "$n" "$b" "$reps" > "$dest/${n}x${b}.csv"
  done
done
printf 'results: %s\n' "$dest"
