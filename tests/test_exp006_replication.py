"""Portable checks of the EXP-006 dispatch and timing evidence."""
import importlib.util
import unittest
from pathlib import Path


def load(name):
    source = Path(__file__).resolve().parents[1] / "experiments/EXP-006" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load("check")
replicate = load("replicate")


def markers(*events):
    lines = []
    for k in range(256, 2049, 256):
        for n in range(256, 2049, 128):
            lines.append(f"CASE_{k}_{n}".encode())
            lines.extend(events)
    return lines + [b"CASE_excluded"]


class DispatchChecks(unittest.TestCase):
    def test_known_paths(self):
        for flags, events in (
            ((0, 0), (b"CHECK_guard",)),
            ((1, 0), (b"CHECK_guard", b"CHECK_enter")),
            ((1, 120), (b"CHECK_guard", b"CHECK_enter", b"CHECK_neon")),
        ):
            self.assertEqual(check.verify_trace(markers(*events), *flags), 120)

    def test_one_missing_and_one_extra_hit_do_not_cancel(self):
        lines = markers(b"CHECK_guard", b"CHECK_enter", b"CHECK_neon")
        lines.insert(6, lines.pop(3))
        self.assertEqual(lines.count(b"CHECK_neon"), 120)
        with self.assertRaises(AssertionError):
            check.verify_trace(lines, 1, 120)

    def test_unexpected_path_or_partial_run_fails(self):
        lines = markers(b"CHECK_guard")
        for trace, flags in [
            (lines, (1, 120)), (lines, (0, 120)), (lines, (1, 119)),
            (lines + [b"CHECK_guard"], (0, 0)), (lines[:-1], (0, 0)),
        ]:
            with self.assertRaises(AssertionError):
                check.verify_trace(trace, *flags)

    def test_family_only(self):
        self.assertEqual(check.family("Apple M1 Pro"), "M1")
        self.assertEqual(check.family("Apple M4 Max"), "M4")
        self.assertEqual(check.family("Apple M5"), "M5")
        self.assertEqual(check.family("Apple M6"), "M6")
        self.assertEqual(check.family("unexpected hardware label"), "other_arm64")


def measures(median_ns, p95_ns):
    return {case: {"median_ns": median_ns, "p95_ns": p95_ns, "cpu_ns": median_ns}
            for case in replicate.CASES}


class PerformanceChecks(unittest.TestCase):
    def test_calibration_and_order(self):
        calls = []

        def invoke(label, task, seed):
            self.assertEqual(task, "replicate")
            calls.append((label, seed))
            return (measures(100 if label == "stock" else 80, 110),
                    dict.fromkeys(replicate.CASES, str(seed))), []

        report = replicate.collect(invoke)
        self.assertEqual(len(set(calls[:5])), 1)
        self.assertEqual(len(calls), 5 + 2 * 12)
        orders = []
        for i in range(5, len(calls), 2):
            (first, s), (second, t) = calls[i:i + 2]
            self.assertEqual(s, t)
            orders.append((first, second))
        self.assertEqual(orders.count(("stock", "candidate")), 6)
        self.assertEqual(orders.count(("candidate", "stock")), 6)
        self.assertEqual(report["preflight_pairs_matching_bytes"],
                         dict.fromkeys(replicate.CASES, 12))
        for row in report["summary"].values():
            self.assertEqual(row["median_saved_pct"], 20.0)
            self.assertEqual(row["median_wins"], 12)
            self.assertTrue(row["median_clears_floor"])

        for i in range(0, 12, 2):
            self.assertEqual(report["case_order"][i], report["case_order"][i + 1])

    def test_fp32_difference_does_not_hide_double_control_error(self):
        def invoke(label, task, seed):
            digest = dict.fromkeys(replicate.CASES, label)
            return (measures(100, 110), digest), []

        with self.assertRaises(AssertionError):
            replicate.collect(invoke)

    def test_noise_and_tail_counterexamples(self):
        stock = measures(100, 150)
        calibration = [stock] * 4 + [measures(130, 170)]
        paired = [(stock, measures(80, 155))] * 6 + [(stock, measures(80, 153))] * 6
        for row in replicate.summarize(calibration, paired).values():
            self.assertFalse(row["median_clears_floor"])
            self.assertEqual(row["stock_noise_pct"], 30.0)
            self.assertEqual(row["p95_losses_over_2pct"], 6)
            self.assertLess(row["p95_saved_pct"], 0)


class PublishedEvidence(unittest.TestCase):
    def test_published_summary_matches_paired_samples(self):
        import json

        path = Path(__file__).resolve().parents[1] / "experiments/EXP-006/m6.json"
        report = json.loads(path.read_text())
        self.assertEqual(report["cpu_family"], "M6")
        self.assertEqual(report["mixed_products"], 120)
        data = report["replication"]
        self.assertEqual(data["summary"], replicate.summarize(
            data["stock_calibration"], data["pairs_stock_trial"]))
        self.assertEqual(data["case_order"], [
            list(replicate.case_order(seed)) for seed in range(419716, 419728)
        ])
