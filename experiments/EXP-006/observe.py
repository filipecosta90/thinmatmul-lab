"""Instrument a disposable source copy after building the unmodified trial."""
from pathlib import Path

path = Path("numpy/numpy/_core/src/umath/matmul_sme2.h")
source = path.read_text()
for needle, marker in [
    ("    if (!matmul_has_sme2 ||", "guard"),
    ("    if (!matmul_sme2(x, w,", "enter"),
    ("    matmul_neon_pair(x, w + start", "neon"),
]:
    if source.count(needle) != 1:
        raise RuntimeError("Unexpected kernel version")
    source = source.replace(needle, f'    fputs("CHECK_{marker}\\n", stderr);\n' + needle)
path.write_text('#include <stdio.h>\n' + source)
