#!/usr/bin/env python3
"""EXP-007 analysis. Reads the per-run sweeps in a run.sh output directory,
writes results.csv there and prints the summary tables as Markdown.

For each shape the reference is the public Accelerate call with the lowest
median of run medians. The paired change is the median over runs of the
in-run median same-trial time ratio to that reference. The noise floor is
(largest run median - smallest) / smallest, the larger of the two backends
compared. A candidate WINS when it is at least max(2%, floor) faster, LOSES
when it is that much slower and otherwise TIES."""
import csv
import glob
import json
import os
import statistics
import sys

BASELINES = ["accel_sgemv_rows", "accel_sgemm", "accel_sgemm_nb"]
CANDIDATES = ["neon_st", "neon_mt_hot", "neon_mt_cold"]
RATIO = {"accel_sgemv_rows": "paired_vs_sgemv_rows", "accel_sgemm": "paired_vs_sgemm",
         "accel_sgemm_nb": "paired_vs_sgemm_nb"}


def load(out, mode):
    cells = {}
    for path in sorted(glob.glob(os.path.join(out, f"{mode}-run*-b*.csv"))):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                key = (int(row["B"]), int(row["K"]), int(row["N"]))
                cells.setdefault(key, {}).setdefault(row["backend"], []).append(row)
    return cells


def spread(values):
    return (max(values) - min(values)) / min(values) * 100


def analyze(out, mode):
    rows = []
    for (b, k, n), backends in sorted(load(out, mode).items()):
        medians = {name: [float(r["median_us"]) for r in runs] for name, runs in backends.items()}
        center = {name: statistics.median(v) for name, v in medians.items()}
        best = min(BASELINES, key=lambda name: center[name])
        for cand in CANDIDATES:
            ratios = [float(r[RATIO[best]]) for r in backends[cand]]
            change = (statistics.median(ratios) - 1) * 100
            floor = max(spread(medians[best]), spread(medians[cand]))
            gate = max(2.0, floor)
            verdict = "WIN" if change <= -gate else "LOSS" if change >= gate else "TIE"
            rows.append({
                "mode": mode, "B": b, "K": k, "N": n, "runs": len(ratios),
                "baseline": best, "baseline_us": round(center[best], 3),
                "candidate": cand, "candidate_us": round(center[cand], 3),
                "paired_change_pct": round(change, 2),
                "paired_change_min_pct": round((min(ratios) - 1) * 100, 2),
                "paired_change_max_pct": round((max(ratios) - 1) * 100, 2),
                "noise_floor_pct": round(floor, 2), "verdict": verdict,
                "baseline_gb_s": round(n * k * 4 / center[best] / 1e3, 2),
                "candidate_gb_s": round(n * k * 4 / center[cand] / 1e3, 2),
                "max_normalized_error": max(float(r["max_normalized_error"]) for r in backends[cand]),
                "max_relative_error": max(float(r["max_relative_error"]) for r in backends[cand]),
                "baseline_max_relative_error": max(float(r["max_relative_error"]) for r in backends[best]),
            })
    return rows


def table(rows, mode, cand):
    """K = N diagonal in full, the form asked for in the round brief."""
    print(f"\n### {mode}, {cand}, K = N\n")
    print("| B | K = N | best Accelerate | baseline us | candidate us | paired change | noise floor | verdict | candidate GB/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["mode"] == mode and r["candidate"] == cand and r["K"] == r["N"]:
            print(f"| {r['B']} | {r['K']} | {r['baseline'].replace('accel_', '')} | {r['baseline_us']:.1f} | "
                  f"{r['candidate_us']:.1f} | {r['paired_change_pct']:+.1f}% | {r['noise_floor_pct']:.1f}% | "
                  f"{r['verdict']} | {r['candidate_gb_s']:.1f} |")


def grid(rows, mode, cand):
    sizes = sorted({r["K"] for r in rows})
    print(f"\n### {mode}, {cand}: paired change by shape (rows K, columns N)\n")
    for b in sorted({r["B"] for r in rows}):
        print(f"\nB = {b}\n")
        print("| K \\ N | " + " | ".join(str(s) for s in sizes) + " |")
        print("|---|" + "---|" * len(sizes))
        for k in sizes:
            cells = []
            for n in sizes:
                hit = [r for r in rows if (r["mode"], r["candidate"], r["B"], r["K"], r["N"]) == (mode, cand, b, k, n)]
                if not hit:
                    cells.append("")
                    continue
                mark = {"WIN": "**", "LOSS": "", "TIE": "*"}[hit[0]["verdict"]]
                cells.append(f"{mark}{hit[0]['paired_change_pct']:+.0f}%{mark}")
            print(f"| {k} | " + " | ".join(cells) + " |")


def fit(points):
    """Ordinary least squares t = a + c * N * K. Returns (a in us, c in ps per element)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope * 1e6


def intercepts(rows):
    print("\n### Fixed cost per call: t = a + c·N·K over warm shapes with N·K ≤ 1024²\n")
    print("| B | reference a (us) | neon_st a (us) | difference (us) | reference c (ps) | neon_st c (ps) |")
    print("|---|---|---|---|---|---|")
    for b in sorted({r["B"] for r in rows}):
        use = [r for r in rows if r["mode"] == "warm" and r["B"] == b and
               r["candidate"] == "neon_st" and r["N"] * r["K"] <= 1024 * 1024]
        if len(use) < 3:
            continue
        ra, rc = fit([(r["N"] * r["K"], r["baseline_us"]) for r in use])
        ca, cc = fit([(r["N"] * r["K"], r["candidate_us"]) for r in use])
        print(f"| {b} | {ra:.2f} | {ca:.2f} | {ra - ca:+.2f} | {rc:.2f} | {cc:.2f} |")


def main():
    out = sys.argv[1]
    rows = analyze(out, "warm") + analyze(out, "cold")
    if not rows:
        sys.exit("no sweeps found")
    with open(os.path.join(out, "results.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for r in rows:
        key = f"{r['mode']}/{r['candidate']}/B{r['B']}"
        summary.setdefault(key, {"WIN": 0, "TIE": 0, "LOSS": 0})[r["verdict"]] += 1
    print("## Verdict counts over the 36 shapes per B\n")
    print("| mode | candidate | B | win | tie | loss |")
    print("|---|---|---|---|---|---|")
    for key, c in summary.items():
        mode, cand, b = key.split("/")
        print(f"| {mode} | {cand} | {b[1:]} | {c['WIN']} | {c['TIE']} | {c['LOSS']} |")
    for mode in ("warm", "cold"):
        for cand in CANDIDATES:
            if any(r["mode"] == mode for r in rows):
                table(rows, mode, cand)
                grid(rows, mode, cand)
    intercepts(rows)
    print("\nWorst candidate max_normalized_error:",
          max(r["max_normalized_error"] for r in rows))
    with open(os.path.join(out, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)


if __name__ == "__main__":
    main()
