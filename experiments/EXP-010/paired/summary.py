"""Offline cross-build paired analysis. Positive percentages indicate lower cost."""
import argparse
from collections import Counter
import csv
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import CASES, SLOTS, VARIANTS, REVISION, methods, rounds, iterations, require  # noqa: E402


def nat(x):
    require(type(x) is int and 0<=x<10**15)
    return x


def pair(v):
    return v,v+"_aa"


def is_digest(x):
    return re.fullmatch("[0-9a-f]{64}",x)


def validate_identity(builds):
    require(sorted(builds)==sorted(SLOTS))
    require(len({v["version"] for v in builds.values()})==1)
    for v in VARIANTS:
        item=builds[v]
        require(item==builds[v+"_aa"] and item["revision"]==REVISION)
        require(is_digest(item["binary"]) and is_digest(item["wheel"]))
    for field in ("binary","wheel"):
        require(len({builds[v][field] for v in VARIANTS})==3,"duplicate binary or wheel")


def balanced(rows,slots):
    n=len(slots)
    require(len(rows)%n==0 and rows)
    for i in range(0,len(rows),n):
        seqs=[list(row) for row in rows[i:i+n]]
        require(all(sorted(s)==sorted(slots) for s in seqs))
        require(all(len(set(p))==n for p in zip(*seqs)))
        require(Counter((a,z) for s in seqs for a,z in zip(s,s[1:]))
                ==Counter(itertools.permutations(slots,2)))


def verify(events):
    begin,*cells,end=events
    require(end=={"event":"complete"} and begin["event"]=="begin" and begin["check"] is False)
    seed=nat(begin["seed"])
    require(1<=seed<10**9)
    validate_identity(begin["builds"])
    results={}
    checks={}
    for c in cells:
        case=tuple(c["case"])
        require(c["event"]=="case" and case in CASES and case not in results)
        use=case[0]=="reuse"
        facts=c["facts"]
        require(len(facts)==(4 if use else 1))
        require(all(is_digest(x) for x in facts[:3]))
        if use:
            accuracy=facts[-1]
            require(nat(accuracy["elements"])==128*case[1]*768)
            require(nat(accuracy["changed"])<=accuracy["elements"])
            require(nat(accuracy["signs"])<=accuracy["elements"])
            require(nat(accuracy["ranks"])<=128*case[1])
            checks[case[1]]=accuracy
        raw=c["records"]
        if use:
            require(len(raw)==rounds(case) and all(nat(r["offset"])<128 for r in raw))
            balanced([r["observations"] for r in raw],methods(case))
            results[case]={m:[r["observations"][m] for r in raw] for m in methods(case)}
        else:
            require(sorted(r["method"] for r in raw)==sorted(methods(case)))
            require(all(nat(r["count"])==iterations(case,r["method"]) for r in raw))
            results[case]={r["method"]:r["rounds"] for r in raw}
        for m,rows in results[case].items():
            require(len(rows)==rounds(case))
            balanced(rows,SLOTS)
            for row in rows:
                for v in row.values():
                    require(len(v)==(5 if use else 2) and nat(v[0]) and nat(v[1]))
                    if use:
                        require(sum(nat(x) for x in v[2:])==v[0] and v[3]>0)
    require(set(results)==set(CASES))
    return seed,begin["builds"],results,checks


def comparisons(case,m):
    for v in VARIANTS:
        if v!="stock":
            yield v,"stock_api","stock",(m,)
        if case[0]=="reuse" and m in ("copy","contig"):
            yield v,"stock_direct","stock",("literal","view")
            if v!="stock":
                yield v,"stock_best","stock",methods(case)
                yield v,"own_direct",v,("literal","view")


def saved(a,t):
    return 100*(1-t/a)


def p95(vals):
    return sorted(vals)[math.ceil(.95*len(vals))-1]


def stats(data,m,trial,control,refs,count):
    aa={}
    for tag,names,variant in (("trial",(m,),trial),("control",refs,control)):
        aa[tag]=max(median(100*(max(r[k][0] for k in pair(variant))/
                              min(r[k][0] for k in pair(variant))-1) for r in data[method])
                    for method in names)
    a,t,cpu,central,opposite,setup,loop=[],[],[],[],[],[],[]
    for i,r in enumerate(data[m]):
        baseline=[data[method][i][k] for method in refs for k in pair(control)]
        candidate=[r[k] for k in pair(trial)]
        a.append(min(y[0] for y in baseline))
        t.append(max(y[0] for y in candidate))
        opposite.append(saved(max(y[0] for y in baseline),min(y[0] for y in candidate)))
        cpu.append(saved(min(y[1] for y in baseline),max(y[1] for y in candidate)))
        central.append(saved(min(median(data[method][i][k][0] for k in pair(control))
                                 for method in refs),median(y[0] for y in candidate)))
        if len(candidate[0])==5:
            setup.extend(v[2] for v in candidate)
            loop.extend(v[3] for v in candidate)
    changes=[saved(x,y) for x,y in zip(a,t)]
    return dict(control_us=median(a)/(1000*count),trial_us=median(t)/(1000*count),
                gain_pct=median(changes),central_pct=median(central),opposite_pct=median(opposite),cpu_pct=median(cpu),
                aa_pct=max(aa.values()),trial_aa_pct=aa["trial"],control_aa_pct=aa["control"],
                p95_pct=saved(p95(a),p95(t)) if len(a)>=20 else None,
                setup_us=median(setup)/1000 if setup else None,loop_us=median(loop)/1000 if loop else None,
                worst_pct=min(changes),wins=sum(x>0 for x in changes),rounds=len(a))


def aggregate(case,m,v,label,by_seed):
    rows=list(by_seed.values())
    def med(k):
        vals=[r[k] for r in rows]
        return median(vals) if None not in vals else None
    def spread(k):
        vals=[r[k] for r in rows]
        return 100*(max(vals)/min(vals)-1)
    floor=max(2.,med("aa_pct"),spread("control_us"),spread("trial_us"))
    changes=[r["gain_pct"] for r in rows]
    low,high=min(changes),max(changes)
    gain=median(changes)
    clear=len(rows)>=5 and low>0 and gain>floor
    slower=(len(rows)>=5 and max(v["opposite_pct"] for v in rows)<0
            and med("opposite_pct") < -floor)
    p=med("p95_pct")
    cpu=med("cpu_pct")
    kind,a,b=case
    return dict(kind=kind,n=a if kind=="copy" else 768,k=b if kind=="copy" else 768,
                batch=a if kind=="reuse" else None,uses=b if kind=="reuse" else None,
                api=m,trial=v,reference=label,control_us=med("control_us"),trial_us=med("trial_us"),
                gain_pct=gain,central_pct=med("central_pct"),low_pct=low,high_pct=high,
                aa_pct=med("aa_pct"),floor_pct=floor,cpu_pct=cpu,p95_pct=p,
                setup_us=med("setup_us"),loop_us=med("loop_us"),clears_wall=clear,
                clears_all=clear and p is not None and p>=-2 and cpu>=-2,
                opposite_pct=med("opposite_pct"),regression=slower,central_loss=med("central_pct") < -2,tail_loss=p is not None and p < -2,
                seeds=by_seed)


def analyze(paths):
    require(1<=len(paths)<=10)
    studies={}
    accuracy={}
    builds=None
    for path in paths:
        require(path.is_file() and path.stat().st_size<16*1024*1024)
        with path.open() as f:
            seed,identity,data,checks=verify([json.loads(line) for line in f])
        require(seed not in studies and (builds is None or identity==builds))
        builds=identity
        studies[seed]=data
        accuracy[seed]=checks
    cells=[]
    for case in CASES:
        for m in methods(case):
            for v,label,ctrl,refs in comparisons(case,m):
                by_seed={s:stats(d[case],m,v,ctrl,refs,iterations(case,m)) for s,d in studies.items()}
                cells.append(aggregate(case,m,v,label,by_seed))
    return dict(seeds=list(studies),builds=builds,cells=cells,accuracy=accuracy)


def summarize(report,f):
    fields=[k for k in report["cells"][0] if k!="seeds"]
    writer=csv.DictWriter(f,fieldnames=fields)
    writer.writeheader()
    for row in report["cells"]:
        writer.writerow({k:round(row[k],5) if isinstance(row[k],float) else row[k] for k in fields})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json",action="store_true")
    parser.add_argument("paths",type=Path,nargs="+")
    args=parser.parse_args()
    try:
        report=analyze(args.paths)
        if args.json:
            print(json.dumps(report,indent=2,allow_nan=False))
        else:
            summarize(report,sys.stdout)
    except (ValueError,TypeError,KeyError,OSError,ArithmeticError,IndexError,RecursionError):
        sys.exit("Unreadable, duplicate or incomplete seed data")
