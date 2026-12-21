"""Check the EXP-006 fallback gate offline, without building NumPy."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


PACKET = Path(__file__).resolve().parents[1] / "experiments/EXP-006"
GATE = PACKET / "ci_fallback.py"
verify = runpy.run_path(str(GATE))["verify"]


class FallbackReportTests(unittest.TestCase):
    def setUp(self):
        # Supply synthetic v2 counters without changing the historical M1 record.
        self.report = json.loads((PACKET / "m1.json").read_text())
        self.report.update(schema_version=2, numpy_tested=True,
                           dispatch_checks=120, regression_cases=647)

    def test_accepts_m1_without_gating_on_latency(self):
        timing = "reused_768_latency_change_pct"
        self.report[timing] = {"fp32": 1000}
        result = verify(self.report)
        self.assertNotIn(timing, result)
        self.assertEqual(result["dispatch_checks"], 120)

    def test_rejects_missing_checks_and_nonfallback_dispatch(self):
        for key in ("dispatch_checks", "streaming_entries", "mixed_products",
                    "regression_cases", "stock_and_candidate_pytest"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                verify({k: v for k, v in self.report.items() if k != key})
        for key, values in {
            "cpu_family": ["M4", "other_arm64"],
            "sme2_reported": [True, 0],
            "eligible_checked": [0, 119],
            "dispatch_checks": [0, 119],
            "streaming_entries": [1, False],
            "mixed_products": [1, -1],
            "regression_cases": [None, 0, -1, True, 646],
            "numpy_tested": [False],
            "exact_and_canary_checks": ["fail"],
            "stock_and_candidate_pytest": ["skip"],
            "float_output_bytes_match": [False],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    verify({**self.report, key: value})

    def test_hosted_fallback_reports_only_the_observed_family(self):
        for family in ("M1", "M2", "other_arm64"):
            data = dict(self.report, cpu_family=family)
            result = verify(data, hosted=True)
            self.assertEqual(result["cpu_family"], family)
            self.assertEqual(result["m1_identified"], family == "M1")
            if family != "M1":
                with self.assertRaises(ValueError):
                    verify(data)
        for override in ({"cpu_family": "unexpected label"}, {"cpu_family": None},
                         {"sme2_reported": True}, {"mixed_products": 120},
                         {"streaming_entries": 1}, {"dispatch_checks": 119},
                         {"regression_cases": 646}, {"float_output_bytes_match": False}):
            with self.assertRaises(ValueError):
                verify({**self.report, **override}, hosted=True)

    def test_hosted_cli_rejects_mixed_kernel(self):
        run = subprocess.run([sys.executable, "-I", "-B", str(GATE), "--hosted"],
                             input=(PACKET / "m6.json").read_text(),
                             text=True, capture_output=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("sme2_reported", run.stderr)
        self.assertEqual(run.stdout, "")

    def test_cli_fails_closed_even_with_assertions_disabled(self):
        native = {"experiment": "EXP-006", "scope": "native-only", "numpy_tested": False}
        for data in ("", "{}", json.dumps(native), json.dumps(dict(self.report, dispatch_checks=0))):
            with self.subTest(data=data):
                run = subprocess.run([sys.executable, "-I", "-B", "-O", str(GATE)],
                                     input=data, text=True, capture_output=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertIn("EXP-006 failed", run.stderr)
