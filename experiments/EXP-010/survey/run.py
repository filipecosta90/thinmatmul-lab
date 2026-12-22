"""Two matched, isolated NumPy builds. One active worker at a time."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import random
import re
import resource
import select
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import BASE, WORK, SLOTS, SEEDS, schedule, execution, require  # noqa: E402
from summary import FILES, MAX_RSS, identity, analyze, show, write, watches, hashes  # noqa: E402


def ask(p, deadline, *command):
    remaining = deadline - time.monotonic()
    require(remaining > 0, "time budget")
    if command:
        print(json.dumps(command), file=p.stdin, flush=True)
    if not select.select([p.stdout], [], [], min(remaining, 45))[0]:
        raise TimeoutError("no response")
    line = p.stdout.readline(4096)
    require(line and line.endswith("\n"))
    return json.loads(line)


def stop(p):
    if p.poll() is None:
        p.kill()
    p.wait()


def measure(root, manifest, seed, deadline, check, expected):
    grid = manifest["grid"]
    name = "check" if check else f"seed{seed}"
    env = {"HOME":str(root),"TMPDIR":str(root/"tmp"),"PATH":"/usr/bin:/bin:/usr/sbin:/sbin"}
    with (root/f"{name}.jsonl").open("x") as f, contextlib.ExitStack() as stack:
        def save(data):
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
        workers = {}
        builds = {}
        def restart(generation):
            for p in workers.values():
                p.stdin.close()
                require(p.wait(timeout=10)==0)
                p.stdout.close()
            workers.clear()
            for slot in random.Random(seed+1).sample(SLOTS,4):
                err = stack.enter_context((root/f"{name}-{generation}-{slot}.log").open("xb"))
                child = subprocess.Popen([WORK/"env/bin/python","-I","-B",BASE/"worker.py",slot],
                                         cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                         stderr=err,text=True)
                stack.callback(stop,child)
                err.close()
                workers[slot] = child
            for slot,child in workers.items():
                reply = ask(child,deadline)
                if slot in builds:
                    require(reply == builds[slot], "worker identity changed")
                builds[slot] = reply
            identity(builds)
        charge = 0
        generation = 0
        rss = 0
        restart(generation)
        require(not expected or expected == builds, "different build identity")
        save(dict(event="begin",seed=seed,builds=builds))
        for index, order in execution(seed,grid):
            row = grid[index]
            if check and (row["case"][0],row["case"][1]) not in ((64,64),(65,67),(127,131)):
                continue
            n,k,_,_,api = row["case"]
            size=4*n*k
            cost=size if api in ("copy","copyF","contig") else 0
            if (charge+cost>104857600 or rss+8*size>1320000000):
                generation += 1
                restart(generation)
                charge=0
            charge+=cost
            digests = {ask(p,deadline,"init",seed,row["case"]) for p in workers.values()}
            require(len(digests)==1, "input mismatch")
            rounds = []
            if not check:
                for labels in order:
                    rounds.append({slot:ask(workers[slot],deadline,"sample",row["count"])
                                   for slot in labels})
            rss = sum(ask(p,deadline,"release",not check) for p in workers.values())
            rss += resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if rss >= MAX_RSS:
                save(dict(event="memory_stop", index=index, peak=rss))
                raise ValueError("process peak budget")
            save(dict(index=index,generation=generation,digest=digests.pop(),rss=rss,rounds=rounds))
        for p in workers.values():
            p.stdin.close()
            require(p.wait(timeout=10)==0)
            p.stdout.close()
        save(dict(event="complete"))
        return builds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--holdout-from", metavar="DISCOVERY")
    parser.add_argument("--check", action="store_true", help="no timing, verify identity and small cases")
    args = parser.parse_args()
    require(__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode)
    require(sys.platform == "darwin" and Path(sys.prefix).resolve() == (WORK/"env").resolve())
    for name in (args.label,args.holdout_from):
        if name is not None:
            require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}",name))
    os.umask(0o077)
    phase = "discovery"
    prior = []
    builds = None
    if args.holdout_from:
        require(not args.check)
        previous = BASE/args.holdout_from
        require(not previous.is_symlink() and hashes(previous/"sources") == hashes(BASE))
        report = analyze(previous)
        prior = watches(report)
        builds = report["builds"]
        del report
        phase = "holdout"
    grid = schedule(phase, [tuple(r["case"]) for r in prior])
    root = BASE/args.label
    root.mkdir()
    (root/"tmp").mkdir()
    (root/"sources").mkdir()
    for name in FILES:
        with (root/"sources"/name).open("xb") as f:
            f.write((BASE/name).read_bytes())
    manifest = dict(phase=phase, prior=prior, prior_builds=builds, grid=grid, hashes=hashes(BASE))
    require(manifest["hashes"] == hashes(root/"sources"))
    with (root/"manifest.json").open("x") as f:
        json.dump(manifest,f,allow_nan=False)
    deadline = time.monotonic() + 25*60
    first = SEEDS[phase]
    print(phase, len(grid), "cells,", len(prior), "targeted repeats", flush=True)
    for i in range(1 if args.check else 5):
        print("Starting",i+1,flush=True)
        builds = measure(root,manifest,first+i,deadline,args.check,builds)
    require(hashes(BASE)==manifest["hashes"])
    if args.check:
        print("Untimed checks passed.")
        return
    report = analyze(root)
    with (root/"summary.csv").open("x",newline="") as f:
        write(report,f)
    with (root/"summary.json").open("x") as f:
        json.dump(report,f,allow_nan=False,separators=(",",":"))
    show(report)


if __name__ == "__main__":
    try:
        main()
    except (OSError,ValueError,TypeError,KeyError,IndexError,subprocess.SubprocessError):
        sys.exit("Directory, budget, identity or worker failure. Preserve all data and inspect local logs.")
