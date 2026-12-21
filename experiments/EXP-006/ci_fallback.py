"""Verify a full EXP-006 M1 report from stdin and log correctness fields only."""
import json
import sys


EXPECTED = {
    "schema_version": 2,
    "experiment": "EXP-006",
    "cpu_family": "M1",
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


def verify(report):
    if not isinstance(report, dict):
        raise ValueError("Expected an EXP-006 JSON object")
    for key, expected in EXPECTED.items():
        value = report.get(key)
        # JSON true and false must not stand in for integer counters.
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"M1 fallback requires {key} = {expected!r}")
    cases = report.get("regression_cases")
    if type(cases) is not int or cases < 647:
        raise ValueError("Missing or incomplete regression suite")
    return {**EXPECTED, "regression_cases": cases}


if __name__ == "__main__":
    try:
        print(json.dumps(verify(json.load(sys.stdin))))
    except ValueError as exc:
        raise SystemExit(f"EXP-006 failed: {exc}") from exc
