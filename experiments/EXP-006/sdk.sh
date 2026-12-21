# Sourced by validate.sh before installing tools or building any wheel.
probe_atomic() {
    "$1" -std=c++17 -x c++ -fsyntax-only - <<'CPP'
#include <atomic>
std::atomic<int> counter{0};
CPP
}

configure_cpp() {
    local compiler sdk
    compiler=$(xcrun --sdk macosx --find clang++) || return 1
    # The system driver can supply a sysroot that the underlying compiler
    # lacks when a build tool invokes it directly.
    if probe_atomic c++ && probe_atomic "$compiler"; then
        return 0
    fi
    sdk=$(xcrun --sdk macosx --show-sdk-path) || return 1
    [[ $sdk == /* && -d $sdk ]] || return 1
    export SDKROOT="$sdk"
    if probe_atomic c++ && probe_atomic "$compiler"; then
        return 0
    fi
    # CPLUS_INCLUDE_PATH is colon-separated. Never add a partial path.
    [[ $sdk != *:* && -f "$sdk/usr/include/c++/v1/atomic" ]] || return 1
    export CPLUS_INCLUDE_PATH="$sdk/usr/include/c++/v1"
    probe_atomic c++ && probe_atomic "$compiler"
}
