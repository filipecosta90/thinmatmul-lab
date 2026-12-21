#!/bin/bash
# Internal driver. run.sh supplies a private directory, clean environment
# and separate file descriptors for progress and the shareable summary.
set -eu
umask 077
packet=$(cd -P -- "$(dirname -- "$0")" && pwd -P)
cd "$1"
echo "Checking native CPU dispatch and 120 shapes with Accelerate..." >&3
. "$packet/native.sh"
read -r available selected <native.txt
if [[ ${EXP006_REPLICATE:-0} == 1 && "$available $selected" != "1 120" ]]; then
    echo "--replicate requires the mixed path on all 120 shapes. Use --numpy to check fallback." >&3
    exit 1
fi
if [[ $3 == --native ]]; then
    case "$available $selected" in
        "0 0"|"1 0"|"1 120") ;;
        *) exit 1 ;;
    esac
    printf '{"experiment":"EXP-006","scope":"native-only","sme2":%s,"eligible_checked":120,"mixed_products":%s,"numpy_tested":false}\n' \
        "$available" "$selected" >&4
    exit 0
fi
. "$packet/sdk.sh"
if ! configure_cpp; then
    echo "Cannot compile <atomic> with the active macOS SDK. Check the Apple developer tools." >&3
    exit 1
fi
echo "Preparing isolated CPython 3.13 and hash-locked build tools..." >&3
"$2" -I -B -c 'import platform,sys; assert sys.version_info[:2] == (3, 13) and platform.machine()=="arm64" and platform.python_implementation()=="CPython"'
"$2" -I -m venv env
export PATH="$PWD/env/bin:$PATH"
python -I -m pip --isolated --disable-pip-version-check install \
    --index-url https://pypi.org/simple --no-cache-dir --only-binary=:all: \
    --require-hashes -r "$packet/requirements.lock"
echo "Fetching the pinned NumPy checkout and its six build submodules..." >&3
revision=180e319f9a7303df7e6217a99ce11673465ca7a5
git init -q numpy
git -C numpy fetch -q --depth=1 --no-tags https://github.com/numpy/numpy.git "$revision"
git -C numpy checkout -q --detach FETCH_HEAD
test "$(git -C numpy rev-parse HEAD)" = "$revision"
git -C numpy -c protocol.allow=never -c protocol.https.allow=always \
    submodule update --init --depth=1 --jobs=3 -- \
    numpy/_core/src/common/pythoncapi-compat numpy/_core/src/highway \
    numpy/_core/src/npysort/x86-simd-sort numpy/_core/src/umath/svml \
    numpy/fft/pocketfft vendored-meson/meson
git -C numpy apply --check --whitespace=error "$packet/dual.patch"
. "$packet/build.sh"
echo "Building stock NumPy..." >&3
build_dir=obj-stock
build_wheel stock
echo "Building NumPy with the exact experimental patch..." >&3
git -C numpy apply --whitespace=error "$packet/dual.patch"
build_dir=obj-trial
build_wheel candidate -Csetup-args=-Dexperimental-accelerate-matmul=true
echo "Building a separate diagnostic wheel to verify dispatch..." >&3
python -I -B "$packet/observe.py"
build_wheel observer -Csetup-args=-Dexperimental-accelerate-matmul=true
echo "Comparing outputs, branch counts, NumPy tests and paired timings..." >&3
python -I -B "$packet/check.py" >&4
