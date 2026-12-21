"""Validate the exact, stock, and instrumented NumPy wheels in fresh processes."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import median


def load(label):
    root = Path(label, "pkg").resolve(strict=True)
    sys.path.insert(0, str(root))
    import numpy as np

    assert Path(np.__file__).resolve().is_relative_to(root)
    assert np.__config__.CONFIG["Build Dependencies"]["blas"]["name"] == "accelerate"
    assert np.__version__.startswith("2.7.0.dev0")
    return np


def exercise(np):
    rng = np.random.default_rng(952701)
    digest = hashlib.sha256()
    for k in range(256, 2049, 256):
        x = rng.integers(-8, 9, (2, k), dtype="i2").astype("f")
        for n in range(256, 2049, 128):
            w = rng.integers(-8, 9, (n, k), dtype="i2").astype("f")
            # All products and partial sums fit in FP32. No BLAS in the oracle.
            ref = np.einsum("ij,kj->ik", x.astype("i8"), w.astype("i8"), optimize=False)
            buf = np.full(2 * n + 2, -133, dtype="f")
            out = buf[1:-1].reshape(2, n)
            assert np.matmul(x, w.T, out=out) is out
            assert np.array_equal(ref, out)
            assert buf[0] == buf[-1] == -133
            digest.update(out.tobytes())
    for m, n, k in [(1, 768, 768), (3, 768, 768), (2, 640, 640), (2, 704, 768)]:
        x = np.ones((m, k), "f")
        w = np.ones((n, k), "f")
        assert np.all(x @ w.T == k)
    return digest.hexdigest()


def measure(np):
    rng = np.random.default_rng(384762)
    digest = hashlib.sha256()
    result = {}
    for dtype in ("f", "d"):
        x = rng.random((2, 768), dtype=dtype)
        w_t = rng.random((768, 768), dtype=dtype).T
        for _ in range(100):
            y = x @ w_t
        samples = []
        for _ in range(512):
            start = time.perf_counter_ns()
            y = x @ w_t
            samples.append(time.perf_counter_ns() - start)
        result[dtype] = median(samples)
        digest.update(y.tobytes())
    result["digest"] = digest.hexdigest()
    return result


def child(label, task):
    np = load(label)
    if task == "tests":
        import pytest

        raise SystemExit(pytest.main([
            "--pyargs", "numpy._core.tests.test_multiarray",
            "numpy._core.tests.test_ufunc", "-k", "matmul or matvec or vecmat",
            "-q", "-p", "no:cacheprovider", "--maxfail=1",
        ]))
    print(json.dumps(exercise(np) if task == "check" else measure(np)))


def invoke(label, task):
    run = subprocess.run(
        [sys.executable, "-I", "-B", __file__, label, task],
        check=True, capture_output=True, timeout=300, stdin=subprocess.DEVNULL,
    )
    if task == "tests":
        return
    return json.loads(run.stdout), run.stderr.splitlines()


def validate():
    available, selected = map(int, Path("native.txt").read_text().split())
    brand = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    is_m1 = brand in {"Apple M1", "Apple M1 Pro", "Apple M1 Max", "Apple M1 Ultra"}
    if is_m1:
        assert (available, selected) == (0, 0)
    assert platform.machine() == "arm64"
    for name in ("NPY_ENABLE_CPU_FEATURES", "NPY_DISABLE_CPU_FEATURES"):
        assert name not in os.environ
    stock, _ = invoke("stock", "check")
    trial, _ = invoke("candidate", "check")
    observer, lines = invoke("observer", "check")
    assert stock == trial == observer
    assert lines.count(b"CHECK_guard") == 120
    assert lines.count(b"CHECK_enter") == 120 * available
    assert lines.count(b"CHECK_neon") == selected
    for label in ("stock", "candidate"):
        invoke(label, "tests")
    timings = {"f": [], "d": []}
    matching = True
    for i in range(8):
        order = ["stock", "candidate"]
        if i % 2:
            order.reverse()
        records = {label: invoke(label, "measure")[0] for label in order}
        a, b = records["stock"], records["candidate"]
        matching &= a["digest"] == b["digest"]
        for dtype in timings:
            timings[dtype].append(100 * (b[dtype] / a[dtype] - 1))
    # Float agreement on other hardware is evidence, not a universal contract.
    if not available:
        assert matching
    print(json.dumps({
        "experiment": "EXP-006",
        "cpu_family": "M1" if is_m1 else "other_arm64",
        "macos_major": int(platform.mac_ver()[0].split(".")[0]),
        "sme2_reported": bool(available),
        "eligible_checked": 120,
        "streaming_entries": lines.count(b"CHECK_enter"),
        "mixed_products": selected,
        "exact_and_canary_checks": "pass",
        "stock_and_candidate_pytest": "pass",
        "float_output_bytes_match": matching,
        "reused_768_latency_change_pct": {
            "fp32": round(median(timings["f"]), 2),
            "fp64_control": round(median(timings["d"]), 2),
        },
        "paired_repetitions": 8,
    }, indent=2))


if __name__ == "__main__":
    if not __debug__ or not sys.flags.isolated:
        raise SystemExit("Use isolated Python with assertions enabled")
    if len(sys.argv) == 1:
        validate()
    else:
        child(*sys.argv[1:])
