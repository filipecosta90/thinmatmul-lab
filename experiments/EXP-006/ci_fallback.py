"""Verify a full EXP-006 fallback report from stdin and log correctness fields only."""
import argparse
import json
import sys


EXPECTED = {
    "schema_version": 2,
    "experiment": "EXP-006",
    "numpy_tested": True,
    "sme2_reported": False,
    "eligible_checked": 120,
    "dispatch_checks": 120,
    "streaming_entries": 0,
    "mixed_products": 0,
    "exact_and_canary_checks": "pass",
    "stock_and_candidate_pytest": "pass",
    "float_output_bytes_match": True,
}


def verify(report, *, hosted=False):
    if not isinstance(report, dict):
        raise ValueError("Expected an EXP-006 JSON object")
    # A hosted arm64 VM can expose a different CPU family from the pool
    # description. Never infer an M1 result from the runner label.
    family = report.get("cpu_family")
    if family not in ("M1", "M2", "M3", "M4", "M5", "M6", "other_arm64"):
        raise ValueError("Missing or invalid CPU family")
    if not hosted and family != "M1":
        raise ValueError("M1 fallback requires an identified M1")
    for key, expected in EXPECTED.items():
        value = report.get(key)
        # JSON true and false must not stand in for integer counters.
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Fallback requires {key} = {expected!r}")
    cases = report.get("regression_cases")
    if type(cases) is not int or cases < 647:
        raise ValueError("Missing or incomplete regression suite")
    return {**EXPECTED, "regression_cases": cases, "cpu_family": family,
            "m1_identified": family == "M1"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosted", action="store_true",
                        help="Verify arm64 fallback and report M1 identification separately")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(json.load(sys.stdin), hosted=args.hosted)))
    except ValueError as exc:
        raise SystemExit(f"EXP-006 failed: {exc}") from exc
