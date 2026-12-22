"""Read-only aggregation. Positive changes mean lower costs."""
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
from design import CASES, SLOTS, REVISION, PRIMARY, POOL, USES, RSS_LIMIT, methods, rounds, payload, require  # noqa: E402

VARIANTS=("stock","refined")
FIELDS=("wall","cpu","setup","core","free","external","minor","major")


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
        require(len({builds[v][field] for v in VARIANTS})==2,"duplicate binary or wheel")


def balanced(rows,slots):
    n=len(slots)
    repetitions=1+n%2
    size=n*repetitions
    require(len(rows)%size==0 and rows)
    for i in range(0,len(rows),size):
        seqs=[list(row) for row in rows[i:i+size]]
        require(all(sorted(s)==sorted(slots) for s in seqs))
        require(all(Counter(p)==Counter({s:repetitions for s in slots}) for p in zip(*seqs)))
        require(Counter((a,z) for s in seqs for a,z in zip(s,s[1:]))
                ==Counter({p:repetitions for p in itertools.permutations(slots,2)}))


def check_peak(peak):
    require(sorted(peak)==sorted((*SLOTS,"parent")))
    require(all(nat(v) for v in peak.values()) and sum(peak.values())<RSS_LIMIT)


def verify(events):
    begin,*cells,end=events
    require(end["event"]=="complete" and begin["event"]=="begin" and begin["check"] is False)
    check_peak(end["peak"])
    seed=nat(begin["seed"])
    require(1<=seed<10**9 and nat(begin["page_size"])>0)
    validate_identity(begin["builds"])
    results={}
    facts={}
    for c in cells:
        case=tuple(c["case"])
        require(c["event"]=="case" and case in CASES and case not in results)
        check_peak(c["peak"])
        require(all(c["peak"][k]<=end["peak"][k] for k in c["peak"]))
        life,n,k,q,b=case
        info=c["facts"]
        require(is_digest(info["weights"]))
        if life!="raw":
            require(is_digest(info["activations"]) and is_digest(info["output"]))
            require(nat(info["elements"])==q*POOL*b*n)
            require(nat(info["changed"])<=info["elements"])
            require(nat(info["signs"])<=info["elements"] and nat(info["ranks"])<=q*POOL*b)
        facts[case]=info
        raw=c["records"]
        require(len(raw)==rounds(case))
        balanced([r["arms"] for r in raw],methods(case))
        for r in raw:
            require(sorted(r["order"])==list(range(q)) and nat(r["offset"])<POOL)
        results[case]={m:[r["arms"][m] for r in raw] for m in methods(case)}
        for m,rows in results[case].items():
            balanced(rows,SLOTS)
            for row in rows:
                for v in row.values():
                    require(len(v)==len(FIELDS))
                    wall,cpu,setup,core,free,external,minor,major=map(nat,v)
                    require(wall==setup+core+free and cpu and core)
                    require((setup==0)==(life=="raw"))
                    require((external>0)==(m in ("first","resident","repeat")))
    require(set(results)==set(CASES))
    # Matched across lifetimes, independent of the order in which cases ran.
    for q in (1,4,16):
        for b in (2,8):
            group=[facts[(s,768,768,q,b)] for s in ("stream","held","rotate")]
            require(group[0]==group[1]==group[2])
            require(group[0]["weights"]==facts[("raw",768,768,q,0)]["weights"])
    return seed,begin["builds"],results,facts,end["peak"],begin["page_size"]


def comparisons(case):
    if case[0]=="raw":
        for m in methods(case):
            yield m,"refined","stock_api",(m,)
    else:
        yield "copy","refined","stock_copy",("copy",)
        yield "copy","refined","stock_view",("view",)
        yield "copy","refined","stock_best",("copy","view")
        yield "copy","stock","stock_view",("view",)
        yield "view","refined","stock_view",("view",)


def saved(a,t):
    return 100*(1-t/a)


def p95(vals):
    return sorted(vals)[math.ceil(.95*len(vals))-1]


def stats(data,m,trial,refs):
    ix=3 if m in ("first","resident","repeat") else 0
    aa={}
    for tag,names,variant in (("trial",(m,),trial),("control",refs,"stock")):
        aa[tag]=max(median(100*(max(r[k][ix] for k in pair(variant))/
                              min(r[k][ix] for k in pair(variant))-1) for r in data[method])
                    for method in names)
    a,t,cpu,central,opposite=[],[],[],[],[]
    base_rows=[]
    test_rows=[]
    for i,r in enumerate(data[m]):
        baseline=[data[method][i][k] for method in refs for k in pair("stock")]
        candidate=[r[k] for k in pair(trial)]
        control=min(baseline,key=lambda v:v[ix])
        treatment=max(candidate,key=lambda v:v[ix])
        base_rows.append(control)
        test_rows.append(treatment)
        a.append(control[ix])
        t.append(treatment[ix])
        opposite.append(saved(max(y[ix] for y in baseline),min(y[ix] for y in candidate)))
        cpu.append(saved(min(y[1] for y in baseline),max(y[1] for y in candidate)))
        central.append(saved(min(median(data[method][i][k][ix] for k in pair("stock"))
                                 for method in refs),median(y[ix] for y in candidate)))
    changes=[saved(x,y) for x,y in zip(a,t)]
    def describe(rows):
        return {k:median(r[j] for r in rows) for j,k in enumerate(FIELDS)}
    return dict(control_us=median(a)/1000,trial_us=median(t)/1000,
                gain_pct=median(changes),central_pct=median(central),
                opposite_pct=median(opposite),cpu_pct=median(cpu),
                aa_pct=max(aa.values()),trial_aa_pct=aa["trial"],control_aa_pct=aa["control"],
                p95_pct=saved(p95(a),p95(t)),worst_pct=min(changes),
                wins=sum(x>0 for x in changes),rounds=len(a),
                base=describe(base_rows),candidate=describe(test_rows))


def aggregate(case,m,v,label,by_seed,compatible):
    rows=list(by_seed.values())
    def med(k):
        return median(r[k] for r in rows)
    def spread(k):
        vals=[r[k] for r in rows]
        return 100*(max(vals)/min(vals)-1)
    def stage(side,k):
        return median(v[side][k] for v in rows)
    floor=max(2.,med("aa_pct"),spread("control_us"),spread("trial_us"))
    changes=[r["gain_pct"] for r in rows]
    low,high=min(changes),max(changes)
    gain=median(changes)
    clear=len(rows)>=5 and low>0 and gain>floor
    slower=(len(rows)>=5 and max(v["opposite_pct"] for v in rows)<0
            and med("opposite_pct") < -floor)
    p=med("p95_pct")
    cpu=med("cpu_pct")
    life,n,k,q,b=case
    timed="core" if m in ("first","resident","repeat") else "wall"
    return dict(lifetime=life,n=n,k=k,bank=q,b=b,operation=m,trial=v,reference=label,
                primary=case in PRIMARY and label=="stock_copy",metric=timed,
                control_us=med("control_us"),trial_us=med("trial_us"),
                gain_pct=gain,central_pct=med("central_pct"),low_pct=low,high_pct=high,
                aa_pct=med("aa_pct"),floor_pct=floor,cpu_pct=cpu,p95_pct=p,
                setup_us=stage("candidate","setup")/1000,core_us=stage("candidate","core")/1000,
                release_us=stage("candidate","free")/1000,excluded_us=stage("candidate","external")/1000,
                base_minor=stage("base","minor"),trial_minor=stage("candidate","minor"),
                major=stage("candidate","major"),same_bits=compatible,clears_wall=clear,
                passes=clear and p>=-2 and cpu>=-2 and compatible and timed=="wall",
                regression=slower,central_loss=med("central_pct") < -2,
                matmuls=q*USES if b else 0,payload=payload(case,m),seeds=by_seed)


def analyze(paths):
    require(1<=len(paths)<=10)
    studies={}
    builds=None
    peaks={}
    signed=[]
    page=None
    for path in paths:
        require(path.is_file() and path.stat().st_size<16*1024*1024)
        with path.open() as f:
            seed,identity,data,checks,peak,page_size=verify([json.loads(line) for line in f])
        require(seed not in studies and (builds is None or identity==builds) and page in (None,page_size))
        page=page_size
        builds=identity
        peaks[seed]=peak
        for c,info in checks.items():
            if c[0]=="rotate":
                signed.append(dict(seed=seed,bank=c[3],b=c[4],**info))
        studies[seed]={(c,m,v,label):stats(data[c],m,v,refs)
                       for c in CASES for m,v,label,refs in comparisons(c)}
        del data
    cells=[]
    for case in CASES:
        for m,v,label,refs in comparisons(case):
            by_seed={s:t[case,m,v,label] for s,t in studies.items()}
            same_api=refs==(m,)
            compatible=same_api or all(not a["changed"] for a in signed
                                       if a["bank"]==case[3] and a["b"]==case[4])
            cells.append(aggregate(case,m,v,label,by_seed,compatible))
    return dict(seeds=list(studies),builds=builds,cells=cells,accuracy=signed,
                peak_bytes=max(sum(v.values()) for v in peaks.values()),peak_by_seed=peaks,page_size=page)


def summarize(report,f):
    fields=[k for k in report["cells"][0] if k not in ("seeds","payload")]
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
