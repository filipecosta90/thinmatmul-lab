"""Frozen cell selection. N,K describe C-order W before any transpose."""
from pathlib import Path
import random

BASE = Path(__file__).resolve().parent
WORK = BASE.parent / "paired"
ROOTS = {"stock": BASE.parent/"paired/wheels"/"stock",
         "refined": BASE.parent/"paired/wheels"/"refined"}
REVISION = "180e319f9a7303df7e6217a99ce11673465ca7a5"
SLOTS = ("stock", "stock_aa", "refined", "refined_aa")
ORDER = (0, 1, 3, 2)
APIS = ("copy", "copyF", "toC", "toF")
SEEDS = {"discovery": 912101, "holdout": 912106}
RANDOM_SEEDS = {"discovery": 314159, "holdout": 271828}
# (N,K,source byte shift from 128 alignment,destination shift if preallocated)
TINY = ((1,1),(1,257),(2,64),(7,31),(8,8),(16,16),(31,31),(32,32),(48,49),
        (63,63),(63,64),(64,63),(63,4096),(4096,63),(64,4097),(4097,64))
FIXED = list(TINY) + [
    (64,64),(64,65),(65,64),(65,65),(67,71),(79,83),(97,101),(113,127),
    (127,127),(127,129),(128,128),(129,127),(131,131),(191,193),(193,191),
    (251,257),(255,255),(255,257),(256,256),(257,255),(257,257),(263,269),
    (509,521),(511,513),(512,512),(513,511),(521,509),(757,769),(767,769),
    (768,768),(769,767),(769,769),(773,787),(997,1009),(1021,1031),
    (1023,1025),(1024,1024),(1025,1023),(1031,1021),(1279,1283),
    (1531,1543),(1535,1537),(1536,1536),(1537,1535),(2039,2053),
    (2047,2049),(2048,2048),(2049,2047),(2053,2039),(2309,2311),
    (2801,2803),(3071,3073),(3073,3071),(3581,3583),(3907,3911),
    (4093,4091),(4095,4093),(4093,4095),(4095,4096),(4096,4095),(4096,4096)]
for skinny in (64,65,67,79,127,129,257):
    for long in (4093,4096):
        FIXED.extend(((skinny,long),(long,skinny)))
for n,k in ((64,127),(66,257),(127,1021),(193,2053),(384,3072),(768,3072),
            (1024,4096),(1021,4093),(2048,4095)):
    FIXED.extend(((n,k),(k,n)))
SHIFTED = ((63,64),(64,64),(65,67),(67,4093),(4093,67),(127,131),(257,263),
           (511,521),(768,768),(768,3072),(3072,768),(1031,1021),(2039,2053),
           (3071,3073),(4093,4095))
CONTROL = ((63,64),(64,64),(65,67),(127,131),(768,768),(768,3072),(3072,768),
           (1024,1024),(2048,2048),(4096,64),(4093,4095))


def require(ok, message="invalid shape sweep evidence"):
    if not ok:
        raise ValueError(message)


def random_shapes(phase):
    rng = random.Random(RANDOM_SEEDS[phase])
    seen = set(FIXED) | set(SHIFTED) | set(CONTROL)
    randoms = []
    for i in range(32):
        while True:
            if i < 8:
                n, k = rng.randint(64, 135), rng.randint(257, 4096)
            elif i < 16:
                n, k = rng.randint(136, 1024), rng.randint(136, 1024)
            elif i < 24:
                n, k = rng.randint(769, 2304), rng.randint(256, 2304)
            else:
                n, k = rng.randint(2001, 4096) | 1, rng.randint(1025, 4094) | 1
                n = min(n, 4095)
            if i % 2:
                n, k = k, n
            if (n,k) not in seen:
                break
        seen.add((n,k))
        randoms.append((n,k))
    return randoms


def eligible(case):
    n,k,x,y,api = case
    return (64 <= n <= 4096 and 64 <= k <= 4096 and x % 4 == y % 4 == 0
            and api not in ("sameC","sameF"))


def base_cases(phase):
    out = {}
    def add(shape, kind, shifts=(0,0), ops=APIS):
        for api in ops:
            n,k = shape
            src,dst = shifts
            out.setdefault((n,k,src,0 if api in ("copy","copyF","contig") else dst,api),kind)
    for shape in FIXED:
        add(shape, "fixed")
    for shape in CONTROL:
        add(shape, "control", ops=("contig", "sameC", "sameF"))
    for shape in SHIFTED:
        add(shape, "shifted", (4,12))
        if max(shape) <= 1024:
            add(shape, "shifted", (28,60))
            add(shape, "unaligned", (1,3))
    for shape in random_shapes(phase):
        add(shape, "random")
    return out


def schedule(phase, watches=()):
    require(phase in SEEDS)
    cases = base_cases(phase)
    retests = set(watches)
    if phase == "discovery":
        require(not retests)
    else:
        require(retests.issubset(base_cases("discovery")))
        for case in retests:
            cases.setdefault(case, "retest")
    grid = []
    for case, kind in sorted(cases.items()):
        n,k,x,y,api = case
        count = max(1, min(2048, (16 * 1024**2)//(4*n*k)))
        rounds = 20 if n*k <= 2**22 else 8
        if case in retests:
            rounds = 32 if n*k <= 2**22 else 20
        grid.append(dict(case=list(case), kind=kind, predicted=eligible(case),
                         count=count, rounds=rounds, retest=case in retests))
    return grid


def execution(seed, grid):
    rng = random.Random(seed)
    for index in rng.sample(range(len(grid)), len(grid)):
        item = grid[index]
        order = []
        for _ in range(item["rounds"] // 4):
            names = rng.sample(SLOTS, 4)
            for rotation in rng.sample(range(4),4):
                order.append([names[(rotation + p) % 4] for p in ORDER])
        yield index, order
