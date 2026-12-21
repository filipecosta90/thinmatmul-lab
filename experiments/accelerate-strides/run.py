"""Reproduce the two-column stride experiment on Apple Silicon."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path("experiments/accelerate-strides")
CC = ["/usr/bin/clang", "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
      "-Iinclude", "-DACCELERATE_NEW_LAPACK"]
LIBS = ["-framework", "Accelerate", "-lm"]
PATHS = ("strided", "pack_x", "pack_y", "pack_both", "sgemm", "neon")
SEEDS = (4051, 19013)
SHAPES = ((223, 271), (768, 768))
MODES = ("single", "rotate")


def require(ok):
    if not ok:
        raise RuntimeError("incomplete or inconsistent benchmark output")


def build(d):
    for unit in ("bench.c", "stride.c", "test.c"):
        result = subprocess.run(CC + ["--analyze", "-Xanalyzer", "-analyzer-output=text",
                                      HERE/unit], capture_output=True, check=True, timeout=60)
        if result.stdout or result.stderr:
            raise RuntimeError(result.stdout + result.stderr)
    builds = {"O0": ["-O0"], "O2": ["-O2"], "Os": ["-Os"], "O3": ["-O3"],
              "asan": ["-O1", "-fsanitize=address", "-fno-omit-frame-pointer"],
              "ubsan": ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all"]}
    for name, flags in builds.items():
        test = d/("test-" + name)
        cmd = CC + flags + [HERE/"stride.c"]
        subprocess.run(cmd + [HERE/"test.c", *LIBS, "-o", test], check=True, timeout=60)
        subprocess.run([test], check=True, timeout=60)
        binary = d/("bench-" + name)
        subprocess.run(cmd + [HERE/"bench.c", "src/thinmatmul.c", *LIBS, "-o", binary],
                       check=True, timeout=60)
        if name in ("asan", "ubsan"):
            with (d/(name + ".log")).open("xb") as log:
                subprocess.run([binary, "223", "271", "1", "rotate", "1"],
                               stdout=log, stderr=log, check=True, timeout=120)
        if name == "O3":
            for args in (("0", "271", "1", "single", "1"), ("769", "271", "1", "single", "1"),
                         ("128", "128", "1", "invalid", "1"), ("1", "1", "1", "single", "1")):
                bad = subprocess.run([binary, *args], capture_output=True, timeout=10)
                require(bad.returncode == 2 and not bad.stdout)
    return builds


def launch(d, m, k, seed, mode, index):
    args = list(map(str, (m, k, seed, mode, index)))
    stem = d/("-".join(args))
    samples = stem.with_suffix(".csv")
    checks = stem.with_suffix(".validation.csv")
    with samples.open("xb") as out, checks.open("xb") as err:
        subprocess.run([d/"bench-O3", *args], stdout=out, stderr=err, check=True, timeout=120)
    count = 4 * math.ceil(4194304 / (m*k))
    with checks.open() as f:
        rows = list(csv.reader(f))
    used = 4 if mode == "single" else count
    expected = [(path, i, j) for i in range(used) for path in PATHS for j in (0, 1)]
    require([(r[0], int(r[1]), int(r[5])) for r in rows] == expected)
    require(all(tuple(map(int, r[2:5])) == (m, k, 2) for r in rows))
    require(all(r[-1] == "PASS" and int(r[9]) == 0 and 0 <= float(r[8]) <= 1e-5 for r in rows))
    with samples.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 42 * len(PATHS))
    times = {(int(r["phase"]), int(r["trial"]), r["path"]): r for r in rows}
    require(len(times) == len(rows) and all(int(r["calls"]) == count for r in rows))

    for phase, trials in enumerate((12, 24, 6)):
        for t in range(trials):
            positions = {int(times[phase, t, path]["position"]) for path in PATHS}
            require(positions == set(range(len(PATHS))))

    def values(phase, path, key="us"):
        seq = [float(times[phase, t, path][key]) for t in range((12, 24, 6)[phase])]
        require(all(math.isfinite(x) and x > 0 for x in seq))
        return seq

    def saving(phase, path, key):
        return median(1 - x/y for x, y in zip(values(phase, "pack_both", key),
                                              values(phase, path, key), strict=True))

    return [dict(m=m, k=k, seed=seed, mode=mode, launch=index, path=path,
                 us=median(values(1, path)), calibration_us=median(values(0, path)),
                 saved=saving(1, path, "us"), cycles_saved=saving(2, path, "cycles"),
                 instructions_saved=saving(2, path, "instructions")) for path in PATHS]


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="build and test only")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Requires native Apple Silicon and the macOS SDK")
    os.chdir(ROOT)
    os.umask(0o077)
    for folder in (Path("results"), Path("results/local")):
        if folder.is_symlink():
            raise SystemExit("Refusing symlinked results directory")
        folder.mkdir(exist_ok=True)
    d = Path(tempfile.mkdtemp(dir="results/local", prefix="strides-"))
    print(d.relative_to(ROOT) if d.is_absolute() else d, flush=True)
    sources = [HERE/name for name in ("stride.c", "stride.h", "test.c", "bench.c", "run.py")]
    sources += [Path(name) for name in ("bench/cpu_bench.c", "src/thinmatmul.c", "include/thinmatmul.h")]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    meta = dict(os=platform.mac_ver()[0], arch=platform.machine(), sources=hashes, cc=CC,
                flags=build(d), libs=LIBS, seeds=SEEDS, shapes=SHAPES, modes=MODES, launches=6)
    (d/"manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.check:
        return
    launches, summary = [], []
    for m, k in SHAPES:
        for i in range(1, 7):
            for seed in SEEDS if i % 2 else reversed(SEEDS):
                for mode in MODES if (i + SEEDS.index(seed)) % 2 else reversed(MODES):
                    launches.extend(launch(d, m, k, seed, mode, i))
    write(d/"launches.csv", launches)
    for first in launches:
        if first["launch"] != 1:
            continue
        row = {key: first[key] for key in ("m", "k", "seed", "mode", "path")}
        group = [r for r in launches if all(r[key] == v for key, v in row.items())]
        require(len(group) == 6)
        cal = [r["calibration_us"] for r in group]
        row["spread"] = max(cal)/min(cal) - 1
        for key in ("us", "saved", "cycles_saved", "instructions_saved"):
            row[key] = median(r[key] for r in group)
        passed = row["saved"] >= .02 and row["saved"] > row["spread"] and row["cycles_saved"] > 0
        row["gate"] = "candidate" if row["path"] == "pack_both" else ("pass" if passed else "veto")
        summary.append(row)
    require(all(hashlib.sha256(p.read_bytes()).hexdigest() == hashes[str(p)] for p in sources))
    write(d/"summary.csv", summary)
    print("Completed 48 launches. See summary.csv for per-control gates.")


if __name__ == "__main__":
    main()
