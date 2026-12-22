"""Study constants. All weight shapes are (N, K), before transpose."""
from pathlib import Path

BASE = Path(__file__).resolve().parent
WORK = BASE
BUILD = BASE / "wheels"
REVISION = "180e319f9a7303df7e6217a99ce11673465ca7a5"
VARIANTS = ("stock", "refined", "neon")
SLOTS = VARIANTS + tuple(v+"_aa" for v in VARIANTS)
ORDER = (0,1,5,2,4,3)
APIS = ("copy", "contig", "to", "toF")
FALLBACKS = ("sameC","sameF","float64","unaligned","masked","padded","negative","swapped")
SHAPES = (
    (32,32),(63,127),(64,127),(127,64),(64,64),(65,67),(68,2039),(2039,68),
    (79,3979),(3979,79),(129,2051),(2051,129),(197,379),(255,769),
    (632,631),(768,768),(768,2304),(2304,768),(768,3200),(3200,768),
    (975,1153),(960,1280),(1280,960),(1025,1023),(1537,2077),(2047,2049),
    (2017,3011),(2617,2581),(3584,3584),(4096,4096),(4096,67),(67,4096),
    (4097,127),(127,4097))
USE = ("literal","view","copy","contig")
CASES = [("copy",n,k) for n,k in SHAPES] + [("reuse",b,8) for b in (2,8)]


def methods(case):
    kind,n,k = case
    if kind=="reuse":
        return USE
    controls = FALLBACKS if (n,k) in ((65,67),(768,768)) else ()
    extra = ("copyF",) if (n,k) in ((64,64),(65,67),(768,768),(768,3072),(3072,768)) else ()
    return APIS + extra + controls


def rounds(case):
    return 24 if case[0]=="reuse" or case[1:]==(768,768) else 6


def iterations(case, method):
    if case[0]=="reuse":
        return 1
    item = 8 if method=="float64" else 4
    return max(1,min(4096,32*1024*1024//(case[1]*case[2]*item)))


def require(ok, message="validation failed"):
    if not ok:
        raise ValueError(message)
