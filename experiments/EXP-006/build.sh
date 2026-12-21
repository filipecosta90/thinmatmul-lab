# Sourced by run.sh in a new private workspace.
build_wheel() {
    local variant=$1
    shift
    mkdir "$variant"
    python -I -m pip --isolated --disable-pip-version-check wheel \
        --no-index --no-deps --no-build-isolation --no-cache-dir -v \
        -Cbuild-dir="$PWD/$build_dir" -Csetup-args=--wrap-mode=nodownload \
        -Csetup-args=-Dblas=accelerate -Csetup-args=-Dlapack=accelerate \
        -Csetup-args=-Dallow-noblas=false -Ccompile-args=-j4 "$@" \
        --wheel-dir "$variant" ./numpy
    python -I -m pip --isolated --disable-pip-version-check install \
        --no-index --no-deps --no-compile --no-cache-dir \
        --target="$variant/pkg" "$variant"/numpy-*.whl
}
