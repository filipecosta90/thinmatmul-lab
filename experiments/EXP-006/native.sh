# Execute from a private workspace with packet containing the reviewed sources.
check_hash() {
    test "$(/usr/bin/shasum -a 256 "$1" | /usr/bin/cut -c1-64)" = "$2"
}
check_hash "$packet/dual.patch" ddc16328a8a8986f01c72afd0f9fce81e265fd08a1c7b11fbad6023d4f7790ba
/usr/bin/awk '
    /^\+\+\+ b\/numpy\/_core\/src\/umath\/matmul_sme2.h$/ { header=1; next }
    header && /^\+/ { print substr($0, 2) }
' "$packet/dual.patch" > matmul_sme2.h
check_hash matmul_sme2.h 9f6ad35b95d2179cdd230882a00a6bf325ae9df0c47bd0424aa35c013b569d0c
/usr/bin/clang -std=c17 -O3 -Wall -Wextra -Wpedantic -Werror \
    -Wno-nullability-extension -I "$PWD" "$packet/native.c" \
    -framework Accelerate -o native
./native > native.txt
