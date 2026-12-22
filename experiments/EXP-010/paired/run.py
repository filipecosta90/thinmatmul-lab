"""Paired runner. No installs, no network and no replacement of prior reports."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import re
import select
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import BASE, WORK, CASES, ORDER, SLOTS, methods, rounds, iterations, require  # noqa: E402
from summary import analyze, summarize, validate_identity  # noqa: E402


def ask(p,*cmd):
    if cmd:
        print(json.dumps(cmd),file=p.stdin,flush=True)
    if not select.select([p.stdout],[],[],60)[0]:
        raise TimeoutError("worker unavailable")
    line = p.stdout.readline()
    require(line and len(line)<4096,"worker failed")
    return json.loads(line)


def send_all(workers,*cmd):
    replies=[ask(p,*cmd) for p in workers.values()]
    require(all(v==replies[0] for v in replies),"workers disagree")
    return replies[0]


def run_seed(root,seed,small,deadline):
    rng = random.Random(seed)
    env = {"HOME":str(root),"TMPDIR":str(root/"tmp"),"PATH":"/usr/bin:/bin:/usr/sbin:/sbin"}
    name = "check" if small else f"seed{seed}"
    with (root/f"{name}.jsonl").open("x") as f, contextlib.ExitStack() as stack:
        def save(data):
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
        workers = {}
        builds = {}

        def stop(child):
            if child.poll() is None:
                child.kill()
            child.wait()

        for slot in rng.sample(SLOTS,len(SLOTS)):
            err=stack.enter_context((root/f"{name}-{slot}.log").open("xb"))
            child=subprocess.Popen([WORK/"env/bin/python","-I","-B",BASE/"worker.py",slot],
                                   cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=err,text=True)
            stack.callback(stop,child)
            workers[slot]=child
            builds[slot]=ask(child)
        validate_identity(builds)
        save(dict(event="begin",seed=seed,builds=builds,check=small))
        cases = [("copy",65,67),("reuse",2,8)] if small else rng.sample(CASES,len(CASES))
        for case in cases:
            require(time.monotonic()<deadline,"run budget exhausted")
            facts=send_all(workers,"init",seed,case,small)
            records=[]
            if case[0]=="copy":
                for m in rng.sample(methods(case),len(methods(case))):
                    require(send_all(workers,"prepare",m))
                    samples=[]
                    for r in range(0 if small else rounds(case)):
                        if r%6==0:
                            labels=rng.sample(SLOTS,6)
                        slots=[labels[(i+r)%6] for i in ORDER]
                        samples.append({slot:ask(workers[slot],"sample",m,0) for slot in slots})
                    require(send_all(workers,"finish"))
                    records.append(dict(method=m,count=iterations(case,m),rounds=samples))
            else:
                # Match all four reuse strategies on the same eight inputs in each round.
                for r in range(0 if small else rounds(case)):
                    if r%6==0:
                        labels=rng.sample(SLOTS,6)
                    if r%4==0:
                        names=rng.sample(methods(case),4)
                    offset=rng.randrange(128)
                    slots=[labels[(i+r)%6] for i in ORDER]
                    strategies=[names[(j+r)%4] for j in (0,1,3,2)]
                    # All workers see the same strategy order within each round.
                    observations={m:{slot:ask(workers[slot],"sample",m,offset)
                                     for slot in slots} for m in strategies}
                    records.append(dict(offset=offset,observations=observations))
                require(send_all(workers,"finish"))
            require(send_all(workers,"release"))
            save(dict(event="case",case=case,facts=facts,records=records))
        for child in workers.values():
            child.stdin.close()
            require(child.wait(timeout=20)==0)
            child.stdout.close()
        save(dict(event="complete"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--first",type=int,default=860101)
    parser.add_argument("--check",action="store_true",help="untimed identity and small functional checks")
    args=parser.parse_args()
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}",args.label)
            and 1<=args.trials<=10 and 1<=args.first<=10**9-args.trials)
    os.umask(0o077)
    root=BASE/args.label
    root.mkdir()
    (root/"tmp").mkdir()
    files=("run.py","design.py","worker.py","summary.py","PLAN.md")
    hashes={name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in files}
    (root/"sha256.json").write_text(json.dumps(hashes,indent=2)+"\n")
    deadline=time.monotonic()+12*60
    paths=[]
    for seed in range(args.first,args.first+(1 if args.check else args.trials)):
        print("Checking" if args.check else "Starting",seed,flush=True)
        run_seed(root,seed,args.check,deadline)
        paths.append(root/f"seed{seed}.jsonl")
    if args.check:
        print("Small functional checks passed. No timing samples.")
        return
    report=analyze(paths)
    with (root/"summary.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    with (root/"summary.csv").open("x") as f:
        summarize(report,f)
    print("Completed. See summary.csv and summary.json.")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,subprocess.SubprocessError):
        sys.exit("Review label, environment and private worker logs. Preserve all partial reports.")
