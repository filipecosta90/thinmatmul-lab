"""Check the published summaries and offline charts with the standard library."""
import csv
import hashlib
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
FIELDS = ("control_us", "trial_us", "gain_pct", "cpu_pct", "p95_pct")


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent experiment evidence in {label}")


def read_table(label):
    with (ROOT / "data" / f"{label}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(rows and all(None not in row and None not in row.values() for row in rows), label)
    return rows


def check_run(run, cases):
    for group, count, negatives in (("survey", 769, 74), ("controls", 123, 68)):
        rows = read_table(f"{group}-{run}")
        eligible = [r for r in rows if r["predicted"] == "True"]
        require(len(rows) == count and len(eligible) == count - 123, group)
        require(all(r["win"] == "True" for r in eligible), group)
        require(all(r["loss"] == "False" for r in rows), group)
        if run == 2:
            require(sum(r["repeated_negative"] == "True" for r in rows) == negatives, group)

    tables = {name: read_table(f"{name}-{run}") for name in ("repeat", "bank", "tipperf")}
    for title, baseline, _, _, pairs in cases:
        group = ("bank" if title.startswith("16 weights") else
                 "tipperf" if title.startswith("Newer main") else "repeat")
        reference = "stock_best" if "best stock" in (baseline + title).lower() else "stock_api"
        matches = []
        for r in tables[group]:
            if (r["trial"], r["reference"], r["n"], r["k"]) != ("refined", reference, "768", "768"):
                continue
            if group == "bank":
                mode = "rotate" if "rotate" in title else "held" if "hold" in title else "stream"
                if (r["lifetime"], r["bank"], r["b"], r["operation"], r["metric"]) != (
                        mode, "16", "2", "copy", "wall"):
                    continue
            else:
                batch = "8" if "B8" in title else "2" if "B2" in title else ""
                if (r["api"], r["kind"], r["batch"], r["uses"]) != (
                        "copy", "reuse" if batch else "copy", batch, "8" if batch else ""):
                    continue
            matches.append([float(r[k]) for k in FIELDS])
        require(matches == [pairs[run - 1]], title)

    pressure = read_table(f"pressure-{run}")
    peer = [float(r["p95_central"]) for r in pressure
            if (r["b"], r["bank"], r["updates"], r["trial"], r["ref"]) ==
            ("0", "32", "4", "refined", "stock")]
    require(len(peer) == 1 and round(peer[0], 1) == (6.4, 6.7)[run - 1], "peer p95")


def main():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve(strict=True)
        require(path.is_relative_to(ROOT) and path.is_file(), "manifest")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
    page = (ROOT / "AB.html").read_text(encoding="utf-8")
    match = re.search(r"^const data=(.+);$", page, re.MULTILINE)
    require(match, "AB.html")
    cases = json.loads(match[1])
    require(len(cases) == len({row[0] for row in cases}) == 11, "chart count")
    patch = (ROOT / "patches/candidate.patch").read_text(encoding="utf-8")
    require(html.unescape(page.split("<pre>", 1)[1].split("</pre>", 1)[0]) == patch, "patch")
    for run in (1, 2):
        check_run(run, cases)
    print("Verified checksums, embedded patch, 22 chart comparisons, copy grids and peer p95.")


if __name__ == "__main__":
    main()
