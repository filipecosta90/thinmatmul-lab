# Reproduce the final copy study

This folder contains the six-worker comparison with local input locations
adapted to this experiment. Scripts never acquire code or install dependencies.
Use a trusted writable copy of the folder. Run with native arm64 Python
3.13 on macOS, with a matching Apple toolchain and the three source builds.
The scripts reject other revisions, non-Accelerate builds, incomplete data
and mismatched extension identities. Run only trusted local wheels.

## Inputs

Use three separate, clean NumPy trees at
`180e319f9a7303df7e6217a99ce11673465ca7a5` with that revision’s submodules,
Git metadata and the matching build dependencies available offline.
Keep the stock tree unchanged. Apply only [candidate.patch](../patches/candidate.patch)
to the refined tree and only [neon.patch](../patches/neon.patch) to the
NEON tree. These independent patches touch the same source location.
Verify the appropriate diff with `git apply --check` before applying.
The release contains patches with NumPy source context and no wheel binaries.
From the paired directory with absolute source paths set, use fresh trees
and leave the patches uncommitted for the build.

```bash
set -eu
: "${REFINED_TREE:?}" "${NEON_TREE:?}"
for pair in refined neon
do
    case "$pair" in
      refined) tree="$REFINED_TREE"; diff=candidate ;;
      neon) tree="$NEON_TREE"; diff=neon ;;
    esac
    git -C "$tree" apply --check "$PWD/../patches/$diff.patch"
    git -C "$tree" apply "$PWD/../patches/$diff.patch"
done
```

From this directory create a fresh interpreter environment named env.
With a separate preprovisioned build interpreter, build each source tree
once. Supply the source and build interpreter locations explicitly. The
shell example assumes a compatible Apple SDK is already configured.

```bash
set -eu
umask 077
python3.13 -I -m venv --without-pip env
: "${BUILD_PYTHON:?}" "${STOCK_TREE:?}" "${REFINED_TREE:?}" "${NEON_TREE:?}"
mkdir wheels
for name in stock refined neon
do
    case "$name" in
      stock) src="$STOCK_TREE" ;;
      refined) src="$REFINED_TREE" ;;
      neon) src="$NEON_TREE" ;;
    esac
    mkdir "wheels/$name"
    "$BUILD_PYTHON" -I -m pip --isolated --disable-pip-version-check wheel \
        --no-index --no-deps --no-build-isolation --no-cache-dir \
        -Csetup-args=--wrap-mode=nodownload -Csetup-args=-Dblas=accelerate \
        -Csetup-args=-Dlapack=accelerate -Csetup-args=-Dallow-noblas=false \
        -Ccompile-args=-j4 --wheel-dir "wheels/$name" "$src"
    "$BUILD_PYTHON" -I -m pip --isolated --disable-pip-version-check install \
        --no-index --no-deps --no-compile --no-cache-dir \
        --target="wheels/$name/pkg" wheels/"$name"/numpy-*.whl
done
```

## Run

```bash
env/bin/python -I -B run.py smoke --check
env/bin/python -I -B run.py first --first 860101
env/bin/python -I -B run.py second --first 860106
env/bin/python -I -B summary.py first/seed*.jsonl
```

Use a new label for each execution. Keep interrupted runs separate.
Each measured invocation writes a summary and private raw timing files.
The 12-minute guard applies at case boundaries. The local script checks
that each installed multiarray extension matches its wheel. That check
cannot establish that a wheel came from the correct source patch.

## Interpretation

Five disjoint seeds per group, six workers per seed and two independently
loaded copies of each build. Only one worker measures at a time. The
coordinator balances positions and adjacent orders across six rounds for
each cell, 24 for the primary 768² case and the end-to-end comparisons.
For each paired round choose the slower trial and the faster reference.
For stock_best minimize over all four stock methods as well. Take the
median of paired savings per process set and then across seeds. The
displayed times are medians, so their ratio can differ from paired savings.

The copy benchmark repeats calls targeting 32 MiB of payload per sample,
bounded to 1–4096 copies. A p95 of loop averages is available only on
the longer runs. For reuse, each sample is one eight-product sequence
including preparation and release. A p95 here concerns entire sequences.
Both p95s use the second-largest of 24 samples per seed. They are noisy.
The wall screen requires five positive seed medians and a gain above
2%, within-method duplicate disagreement and between-seed spread.
The additional screen requires p95 data and CPU and p95 losses no
larger than 2%. Reversing the duplicate choices provides the separate
conservative regression flag. Check central estimates as well.


For the newer upstream comparison, make an independent copy of the
runner before any builds. Use three clean sources at
`6ee2b4eabb5a56ffb1e702ddb5e48d3db7a9a988` instead, set REVISION
in design.py to that same full hash and use seeds 970101 and 970106.
The patch files were identical. The survey and bank runners use the
original pinned revision.
