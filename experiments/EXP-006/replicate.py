"""Fresh-process medians and tails for the two-row CPU experiment."""
import hashlib
import math
import time
from statistics import median

CASES = ("fp32_reused", "fp32_rotating", "fp64_reused", "fp64_rotating")
CALIBRATIONS = 5
ROUNDS = 12


def case_order(seed):
    # The AB and BA runs in each block use the same case order.
    offset = max(0, seed - 419716) // 2 % len(CASES)
    return CASES[offset:] + CASES[:offset]


def sample(np, seed):
    rng = np.random.default_rng(seed)
    result = {}
    digests = {}
    for case in case_order(seed):
        count = 32 if case.endswith("rotating") else 1
        dtype = "f" if case.startswith("fp32") else "d"

        def aligned(rows):
            pool = np.empty(rows * 768 + 32, dtype=dtype)
            start = (-pool.ctypes.data % 128) // pool.itemsize
            data = pool[start:start + rows * 768].reshape(rows, 768)
            rng.random(data.shape, dtype=dtype, out=data)
            return data

        pairs = [(aligned(2), aligned(768).T) for _ in range(count)]
        digest = hashlib.sha256()
        for x, wt in pairs:
            y = x @ wt
            assert np.isfinite(y).all()
            # Random operands are nonnegative. Check each output against
            # independent double accumulation before any warm-up or timing.
            ref = np.einsum("ij,jk->ik", x, wt, dtype="d", optimize=False)
            assert np.all(np.abs(y - ref) <= 2 * 768 * np.finfo(dtype).eps * ref)
            digest.update(y.tobytes())
        digests[str(case)] = digest.hexdigest()
        for i in range(96):
            x, wt = pairs[i % count]
            x @ wt
        calls = 1024
        durations = []
        cpu = time.process_time_ns()
        for i in range(calls):
            x, wt = pairs[i % count]
            start = time.perf_counter_ns()
            y = x @ wt
            durations.append(time.perf_counter_ns() - start)
        cpu = time.process_time_ns() - cpu
        assert np.isfinite(y).all() and min(durations) > 0 and cpu > 0
        result[str(case)] = {
            "median_ns": median(durations),
            "p95_ns": sorted(durations)[math.ceil(0.95 * calls) - 1],
            "cpu_ns": cpu / calls,
        }
        del pairs, x, wt
    return result, digests


def summarize(calibration, pairs):
    assert len(calibration) == CALIBRATIONS and len(pairs) == ROUNDS
    summary = {}
    for case in CASES:
        ref = [row[case]["median_ns"] for row in calibration]
        floor = 100 * (max(ref) / min(ref) - 1)
        values = [(a[case], b[case]) for a, b in pairs]
        row = {"stock_noise_pct": round(floor, 3)}
        for key in ("median_ns", "p95_ns", "cpu_ns"):
            savings = [100 * (1 - b[key] / a[key]) for a, b in values]
            metric = key.removesuffix("_ns")
            row[metric + "_saved_pct"] = round(median(savings), 3)
            row[metric + "_wins"] = sum(x > 0 for x in savings)
            if key == "p95_ns":
                row["p95_losses_over_2pct"] = sum(b[key] > a[key] * 1.02 for a, b in values)
            if key == "median_ns":
                row["stock_us"] = round(median(a[key] for a, _ in values) / 1000, 3)
                row["trial_us"] = round(median(b[key] for _, b in values) / 1000, 3)
                row["median_clears_floor"] = median(savings) >= 2 and median(savings) > floor
        summary[case] = row
    return summary


def collect(invoke):
    # Same input and label for the five A/A observations. Timed builds never
    # run together. Each pair uses a new seed, matched across both builds.
    base = 419715
    calibration = [invoke("stock", "replicate", base)[0] for _ in range(CALIBRATIONS)]
    assert all(digest == calibration[0][1] for _, digest in calibration)
    pairs = []
    matches = {case: 0 for case in CASES}
    for i in range(ROUNDS):
        order = ["stock", "candidate"]
        if i % 2:
            order.reverse()
        records = {b: invoke(b, "replicate", base + 1 + i)[0] for b in order}
        a, ha = records["stock"]
        b, hb = records["candidate"]
        for case in CASES:
            if case.startswith("fp64"):
                assert ha[case] == hb[case]
            matches[case] += ha[case] == hb[case]
        pairs.append((a, b))
    return {
        "paired_repetitions": ROUNDS,
        "preflight_pairs_matching_bytes": matches,
        "case_order": [case_order(base + i + 1) for i in range(ROUNDS)],
        "summary": summarize([row for row, _ in calibration], pairs),
        "stock_calibration": [row for row, _ in calibration],
        "pairs_stock_trial": pairs,
    }
