#!/usr/bin/env python3
"""Phase 1 only: sequential builds, numerical evidence and separate sanitizers.

No packages or network needed. Exit 1 means a hard check or numerical gate failed;
inspect manifest.json to distinguish them. Existing evidence is never overwritten.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if len(sys.argv) != 2:
    sys.exit("usage: python3 scripts/run-correctness.py RESULTS_DIRECTORY")
dest = Path(sys.argv[1]).absolute()
dest.mkdir(mode=0o700, parents=True, exist_ok=False)
build = dest / 'bin'
build.mkdir()
compiler = shlex.split(os.environ.get("CC", "cc"))
common = ["-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
          "-Wno-error=deprecated-declarations", "-Iinclude"]
libs = ["-lm"] + (["-framework", "Accelerate"] if platform.system() == "Darwin" else [])
sources = ["src/thinmatmul.c", "include/thinmatmul.h", "tests/test.c",
           "tests/repro_paper2.c", "tests/test_allocation.c",
           "scripts/run-correctness.py", "Makefile", "bench/bench.c"]
manifest = {
    "phase": 1,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "seeds": [42, 123, 2654435769],
    "commands": [],
    "source_sha256": {},
    "notes": [
        "Current source snapshots determine provenance; paper2 remains FP32 Example 2.1 only.",
        "Legacy Accelerate deprecation warning is allowed and retained; other warnings are errors.",
        "Strict numerical failures are retained and make this runner exit 1.",
        "Sanitizer binaries are not timed. No leak-sanitizer claim.",
        "Smoke benchmark has fixed order and one warmup, no raw samples; not a speed claim.",
        "No fast-math; contraction-off is a separately named diagnostic.",
    ],
}
(dest / "sources").mkdir()
for source in sources:
    data = Path(source).read_bytes()
    manifest["source_sha256"][source] = hashlib.sha256(data).hexdigest()
    (dest / "sources" / source.replace("/", "__")).write_bytes(data)


def save():
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(name, cmd, environment=None, category="check"):
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    env = os.environ.copy()
    env.update(environment or {})
    # Stream to disk so a timeout leaves evidence already produced.
    with (dest / (name + ".stdout")).open("w") as out, (dest / (name + ".stderr")).open("w") as err:
        result = subprocess.run(cmd, stdout=out, stderr=err, env=env)
    manifest["commands"].append({
        "name": name, "command": cmd, "environment_overrides": environment or {},
        "started_utc": started, "exit_code": result.returncode, "category": category,
        "stdout": name + ".stdout", "stderr": name + ".stderr",
    })
    save()
    print(name, "exit", result.returncode, flush=True)
    return result.returncode


save()
variants = [
    ("O3", ["-O3"], {}),
    ("O2", ["-O2"], {}),
    ("Os", ["-Os"], {}),
    ("O3-contract-off", ["-O3", "-ffp-contract=off"], {}),
    ("asan", ["-O1", "-g", "-fsanitize=address", "-fno-omit-frame-pointer"],
     {"ASAN_OPTIONS": "halt_on_error=1:exitcode=86"}),
    ("ubsan", ["-O1", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all",
               "-fno-omit-frame-pointer"], {"UBSAN_OPTIONS": "halt_on_error=1:exitcode=86:print_stacktrace=1"}),
]
for variant, flags, env in variants:
    binary = str(build / ("test-" + variant))
    flags = common + flags
    if run(variant + "-build", compiler + flags + ["src/thinmatmul.c", "tests/test.c"] + libs + ["-o", binary]):
        continue
    run(variant + "-test", [binary, "--csv", str(dest / (variant + ".csv"))], env)
    run(variant + "-strict", [binary, "--strict-numerics"], env, "numerical_gate")
    repro = str(build / ("repro-" + variant))
    if not run(variant + "-repro-build", compiler + flags + ["src/thinmatmul.c", "tests/repro_paper2.c"] + libs + ["-o", repro]):
        run(variant + "-repro", [repro, "--strict"], env, "numerical_gate")
    obj = str(build / ("allocation-" + variant + ".o"))
    if not run(variant + "-allocation-object", compiler + flags + ["-Dmalloc=tm_test_malloc", "-c", "src/thinmatmul.c", "-o", obj]):
        allocation = str(build / ("allocation-" + variant))
        if not run(variant + "-allocation-build", compiler + flags + [obj, "tests/test_allocation.c"] + libs + ["-o", allocation]):
            run(variant + "-allocation", [allocation], env)
    if variant in ("O3", "O2", "Os"):
        run(variant + "-assembly", compiler + flags + ["-S", "src/thinmatmul.c", "-o", str(dest / (variant + ".s"))])
        bench = str(build / ("bench-" + variant))
        if not run(variant + "-bench-build", compiler + flags + ["src/thinmatmul.c", "bench/bench.c"] + libs + ["-o", bench]):
            run(variant + "-smoke", [bench, "768", "2", "31"], category="smoke_only")
run("final-make-test", ["make", "-B", "test"])
if not run("final-make-all", ["make", "-B", "all"]):
    run("final-smoke", ["./build/bench", "768", "2", "31"], category="smoke_only")
manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
manifest["hard_failures"] = [
    r["name"] for r in manifest["commands"] if r["exit_code"] and
    (r["category"] != "numerical_gate" or r["exit_code"] != 1)
]
manifest["failed_numerical_gates"] = [
    r["name"] for r in manifest["commands"] if r["exit_code"] == 1 and r["category"] == "numerical_gate"
]
save()
print("Hard failures:", manifest["hard_failures"])
print("Failed numerical gates:", manifest["failed_numerical_gates"])
sys.exit(bool(manifest["hard_failures"] or manifest["failed_numerical_gates"]))
