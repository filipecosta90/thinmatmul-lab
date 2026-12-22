"""Private serial paired experiment. Preserve partial runs and never overwrite data."""
import argparse
import contextlib
import hashlib
import json
import mmap
import os
from pathlib import Path
import random
import re
import resource
import select
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import BASE, WORK, CASES, ORDER, POOL, SLOTS, RSS_LIMIT, methods, rounds, require  # noqa: E402
from summary import analyze, summarize, validate_identity  # noqa: E402


def ask(p,*cmd):
    if cmd:
        print(json.dumps(cmd),file=p.stdin,flush=True)
    if not select.select([p.stdout],[],[],60)[0]:
        raise TimeoutError("worker unavailable")
    line=p.stdout.readline()
    require(line and len(line)<4096,"worker failed")
    return json.loads(line)


def schedule(case,rng):
    # Five treatments need a doubled Williams sequence to balance carryover.
    raw=case[0]=="raw"
    period=10 if raw else 2
    for r in range(rounds(case)):
        if r%4==0:
            permutations={m:rng.sample(SLOTS,4) for m in methods(case)}
        if r%period==0:
            strategies=rng.sample(methods(case),len(methods(case)))
        offsets=(0,1,4,2,3) if raw else (0,1)
        if raw and r%10>=5:
            offsets=offsets[::-1]
        arms={}
        for j in offsets:
            m=strategies[(r+j)%len(strategies)]
            arms[m]=[permutations[m][(i+r)%4] for i in ORDER]
        yield rng.sample(range(case[3]),case[3]),rng.randrange(POOL),arms


def run_seed(root,seed,smoke,deadline):
    rng=random.Random(seed)
    env={"HOME":str(root),"TMPDIR":str(root/"tmp"),"PATH":"/usr/bin:/bin:/usr/sbin:/sbin"}
    name="check" if smoke else f"seed{seed}"
    with (root/f"{name}.jsonl").open("x") as f, contextlib.ExitStack() as stack:
        def save(data):
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
        workers={}
        builds={}
        peaks={}
        def stop(child):
            if child.poll() is None:
                child.kill()
            child.wait()

        def note(slot,value):
            peaks[slot]=value
            peaks["parent"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sum(peaks.values())>=RSS_LIMIT:
                save(dict(event="memory_stop",peak=peaks))
                raise ValueError("peak RSS stop")

        for slot in rng.sample(SLOTS,len(SLOTS)):
            err=stack.enter_context((root/f"{name}-{slot}.log").open("xb"))
            child=subprocess.Popen([WORK/"env/bin/python","-I","-B",BASE/"worker.py",slot],
                                   cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=err,text=True)
            stack.callback(stop,child)
            workers[slot]=child
            builds[slot]=ask(child)
        validate_identity(builds)
        save(dict(event="begin",seed=seed,builds=builds,check=smoke,page_size=mmap.PAGESIZE))
        cases=[CASES[0],CASES[-1]] if smoke else rng.sample(CASES,len(CASES))
        for case in cases:
            require(time.monotonic()<deadline,"run budget exhausted")
            verified=[]
            for slot,child in workers.items():
                facts,peak=ask(child,"init",seed,case,smoke)
                note(slot,peak)
                verified.append(facts)
            require(all(v==verified[0] for v in verified),"input or output mismatch")
            records=[]
            if not smoke:
                for order,offset,arms in schedule(case,rng):
                    observations={}
                    for m,slots in arms.items():
                        samples={}
                        for slot in slots:
                            row,peak=ask(workers[slot],"sample",m,order,offset)
                            note(slot,peak)
                            samples[slot]=row
                        observations[m]=samples
                    records.append(dict(order=order,offset=offset,arms=observations))
            for slot,child in workers.items():
                note(slot,ask(child,"release"))
            save(dict(event="case",case=case,facts=verified[0],records=records,peak=peaks))
        for child in workers.values():
            child.stdin.close()
            require(child.wait(timeout=20)==0)
            child.stdout.close()
        save(dict(event="complete",peak=peaks))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--first",type=int,default=871101)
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
    deadline=time.monotonic()+22*60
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
