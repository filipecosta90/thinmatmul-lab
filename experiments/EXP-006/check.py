"""Validate the exact, stock, and instrumented NumPy wheels in fresh processes."""
import hashlib
import json
import os
import platform
import re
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


def exercise(np, *, trace=False):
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
            if trace:
                os.write(2, f"CASE_{k}_{n}\n".encode())
            assert np.matmul(x, w.T, out=out) is out
            assert np.array_equal(ref, out)
            assert buf[0] == buf[-1] == -133
            digest.update(out.tobytes())
    if trace:
        os.write(2, b"CASE_excluded\n")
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


def verify_trace(lines, available, selected):
    assert (available, selected) in ((0, 0), (1, 0), (1, 120))
    expected = []
    for k in range(256, 2049, 256):
        for n in range(256, 2049, 128):
            expected.extend([f"CASE_{k}_{n}".encode(), b"CHECK_guard"])
            if available:
                expected.append(b"CHECK_enter")
            if selected:
                expected.append(b"CHECK_neon")
    expected.append(b"CASE_excluded")
    assert [v for v in lines if v.startswith((b"CASE_", b"CHECK_"))] == expected
    return lines.count(b"CHECK_guard")


def family(brand):
    match = re.fullmatch(r"Apple (M[1-6])(?: Pro| Max| Ultra)?", brand)
    return match[1] if match else "other_arm64"


def child(label, task, *args):
    np = load(label)
    if task == "tests":
        import pytest

        raise SystemExit(pytest.main([
            "--pyargs", "numpy._core.tests.test_multiarray",
            "numpy._core.tests.test_ufunc", "-k", "matmul or matvec or vecmat",
            "-q", "-p", "no:cacheprovider", "--maxfail=1",
        ]))
    if task == "check":
        result = exercise(np, trace=(label == "observer"))
    elif task == "operator":
        for dtype in ("f", "d"):
            x = np.ones((2, 768), dtype)
            w = np.ones((768, 768), dtype)
            os.write(2, f"CASE_{dtype}\n".encode())
            assert np.all(x @ w.T == 768)
        result = True
    elif task == "regression":
        import regression

        selected = int(Path("native.txt").read_text().split()[1])
        result = regression.run(np, ordered=(label == "candidate" and selected == 120))
    elif task == "replicate":
        import replicate

        result = replicate.sample(np, int(args[0]))
    elif task == "measure":
        result = measure(np)
    else:
        raise ValueError("Unknown task")
    print(json.dumps(result))


def invoke(label, task, *args):
    run = subprocess.run(
        [sys.executable, "-I", "-B", __file__, label, task, *map(str, args)],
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
    cpu = family(brand)
    extended = os.environ.get("EXP006_REPLICATE") == "1"
    if extended:
        assert (available, selected) == (1, 120)
    if cpu == "M1":
        assert (available, selected) == (0, 0)
    assert platform.machine() == "arm64"
    for name in ("NPY_ENABLE_CPU_FEATURES", "NPY_DISABLE_CPU_FEATURES"):
        assert name not in os.environ
    stock, stock_lines = invoke("stock", "check")
    trial, trial_lines = invoke("candidate", "check")
    assert not any(line.startswith(b"CHECK_") for line in stock_lines + trial_lines)
    observer, lines = invoke("observer", "check")
    assert stock == trial == observer
    dispatch_checks = verify_trace(lines, available, selected)
    _, operator = invoke("observer", "operator")
    expected = [b"CASE_f", b"CHECK_guard"]
    if available:
        expected.append(b"CHECK_enter")
    if selected:
        expected.append(b"CHECK_neon")
    expected.append(b"CASE_d")
    assert [v for v in operator if v.startswith((b"CASE_", b"CHECK_"))] == expected
    cases, _ = invoke("stock", "regression")
    assert cases > 0 and cases == invoke("candidate", "regression")[0]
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
    if not selected:
        assert matching
    report = {
        "schema_version": 2,
        "numpy_tested": True,
        "dispatch_checks": dispatch_checks,
        "regression_cases": cases,
        "experiment": "EXP-006",
        "cpu_family": cpu,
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
    }
    if extended:
        import replicate

        report["replication"] = replicate.collect(invoke)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__ or not sys.flags.isolated:
        raise SystemExit("Use isolated Python with assertions enabled")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if len(sys.argv) == 1:
        validate()
    else:
        child(*sys.argv[1:])
