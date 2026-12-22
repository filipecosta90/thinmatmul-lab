"""Read complete private sweeps. Positive percentages indicate savings."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import SEEDS, REVISION, SLOTS, schedule, execution, require  # noqa: E402

FILES = ("PLAN.md", "design.py", "run.py", "summary.py", "worker.py", "test_reader.py")
MAX_RSS = 1_500_000_000


def hashes(root):
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in FILES}


def sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def identity(builds):
    require(set(builds) == set(SLOTS))
    for label, item in builds.items():
        require(item == builds[label.split("_")[0]])
        require(item["revision"] == REVISION and item["version"] == builds["stock"]["version"])
        require(sha(item["binary"]) and sha(item["wheel"]))
    require(all(builds["stock"][k] != builds["refined"][k] for k in ("binary","wheel")))


def gain(trial, reference):
    return 100 * (1 - trial / reference)


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def per_seed(rows, count):
    require(len(rows) >= 8 and len(rows) % 4 == 0)
    for row in rows:
        require(set(row) == set(SLOTS))
        for values in row.values():
            require(len(values) == 2 and all(type(v) is int and 0 < v < 10**12 for v in values))
    def pairs(field):
        return [(sorted([row["stock"][field],row["stock_aa"][field]]),
                 sorted([row["refined"][field],row["refined_aa"][field]])) for row in rows]
    wall = pairs(0)
    cpu = pairs(1)
    ref = [sum(a)/2 for a,b in wall]
    trial = [sum(b)/2 for a,b in wall]
    aa = max(median(100 * (p[axis][1] / p[axis][0] - 1) for p in wall) for axis in (0,1))
    return dict(stock_us=median(ref)/(1000*count), refined_us=median(trial)/(1000*count),
                strict=median(gain(b[1],a[0]) for a,b in wall),
                central=median(gain(sum(b),sum(a)) for a,b in wall),
                optimistic=median(gain(b[0],a[1]) for a,b in wall),
                cpu=median(gain(sum(b),sum(a)) for a,b in cpu),
                strict_cpu=median(gain(b[1],a[0]) for a,b in cpu),
                p95=gain(p95(trial),p95(ref)) if len(rows) >= 20 else None, aa=aa,
                worst=min(gain(sum(b),sum(a)) for a,b in wall))


def aggregate(item, group, prior=None):
    n,k,x,y,api = item["case"]
    require(len(group) == 5)
    def values(field):
        return [r[field] for r in group]
    def mid(field):
        vals = values(field)
        return median(vals) if None not in vals else None
    def spread(field):
        v = values(field)
        return 100 * (max(v)/min(v) - 1)
    floor = max(2.0, mid("aa"), spread("stock_us"), spread("refined_us"))
    win = min(values("strict")) > 0 and mid("strict") > floor
    loss = max(values("optimistic")) < 0 and mid("optimistic") < -floor
    tail = mid("p95")
    watch = mid("central") < 0 or mid("cpu") < -2 or (tail is not None and tail < -5)
    return dict(n=n, k=k, src_shift=x, dst_shift=y if api.startswith(("to","same")) else None,
                api=api, predicted=item["predicted"], kind=item["kind"], retest=item["retest"],
                rounds=item["rounds"], copies=item["count"], stock_us=mid("stock_us"),
                refined_us=mid("refined_us"), central_pct=mid("central"), strict_pct=mid("strict"),
                optimistic_pct=mid("optimistic"), low_pct=min(values("central")),
                high_pct=max(values("central")), aa_pct=mid("aa"), floor_pct=floor,
                cpu_pct=mid("cpu"), strict_cpu_pct=mid("strict_cpu"), p95_pct=tail,
                worst_pct=min(values("worst")), win=win, loss=loss, watch=watch,
                prior_pct=prior["central_pct"] if prior else None,
                repeated_negative=prior is not None and prior["central_pct"]<0 and mid("central")<0,
                repeated_loss=prior is not None and prior["loss"] and loss)


def analyze(root):
    files = root/"sources"
    manifest = json.loads((root/"manifest.json").read_text())
    require(manifest["hashes"] == hashes(files))
    phase = manifest["phase"]
    first = SEEDS[phase]
    prior = manifest["prior"]
    alerts = {tuple(r["case"]):r for r in prior}
    require(len(alerts) == len(prior))
    expected = schedule(phase, alerts)
    require(expected == manifest["grid"])
    groups = [[] for _ in expected]
    builds = None
    high = 0
    for seed in range(first, first+5):
        path = root/f"seed{seed}.jsonl"
        require(not path.is_symlink() and path.is_file() and path.stat().st_size < 24*1024**2)
        with path.open() as f:
            start = json.loads(f.readline())
            require(start["event"] == "begin" and type(start["seed"]) is int and start["seed"] == seed)
            if builds is None:
                builds = start["builds"]
                identity(builds)
                if phase == "holdout":
                    require(manifest["prior_builds"] == builds)
            require(start["builds"] == builds)
            for index, order in execution(seed, expected):
                row = json.loads(f.readline())
                require(row["index"] == index and sha(row["digest"]))
                require(type(row["rss"]) is int and 0 < row["rss"] < MAX_RSS)
                high = max(high, row["rss"])
                require([list(r) for r in row["rounds"]] == order)
                groups[index].append(per_seed(row["rounds"], expected[index]["count"]))
            require(json.loads(f.readline()) == {"event":"complete"} and f.readline() == "")
    rows = [aggregate(item,g,alerts.get(tuple(item["case"]))) for item,g in zip(expected,groups,strict=True)]
    return dict(phase=phase, builds=builds, max_sum_peak_bytes=high, rows=rows, groups=groups)


def watches(report):
    require(report["phase"] == "discovery")
    return [dict(case=[r["n"],r["k"],r["src_shift"],r["dst_shift"] or 0,r["api"]],
                 central_pct=r["central_pct"],loss=r["loss"]) for r in report["rows"] if r["watch"]]


def write(report, out):
    rows = report["rows"]
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    for r in rows:
        writer.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in r.items()})


def show(report):
    for flag in (True,False):
        rows = [r for r in report["rows"] if r["predicted"] == flag]
        print("predicted" if flag else "controls", len(rows), "cells",
              *(f"{key}={sum(r[key] for r in rows)}" for key in
                ("win","loss","watch","retest","repeated_negative","repeated_loss")))
    print("Maximum sum of process peaks", round(report["max_sum_peak_bytes"]/10**6,1), "MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    try:
        result = analyze(args.directory)
        write(result,sys.stdout) if args.csv else show(result)
    except (OSError,ValueError,TypeError,KeyError,IndexError):
        sys.exit("Incomplete, changed or invalid data")
