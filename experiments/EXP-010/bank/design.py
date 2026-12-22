"""Private study of explicit weight and destination lifetimes."""
from pathlib import Path

BASE = Path(__file__).resolve().parent
WORK = BASE.parent / "paired"
STOCK = BASE.parent / "paired/wheels/stock"
FINAL = BASE.parent / "paired/wheels/refined"
REVISION = "180e319f9a7303df7e6217a99ce11673465ca7a5"
SLOTS = ("stock","stock_aa","refined","refined_aa")
ORDER = (0,1,3,2)
COPIES = ("drop","hold","first","resident","repeat")
APPS = ("copy","view")
LIVES = ("stream","held","rotate")
WIDTH = 768
USES = 8
POOL = 32
COPY_SHAPES = ((768,768,1),(768,768,4),(768,768,16),
               (768,3072,4),(3072,768,4),(1537,2077,3),(2048,2048,2),(3072,3072,1))
CASES = [("raw",n,k,q,0) for n,k,q in COPY_SHAPES] + [
    (life,WIDTH,WIDTH,q,b) for life in LIVES for q in (1,4,16) for b in (2,8)]
PRIMARY = {("rotate",WIDTH,WIDTH,16,b) for b in (2,8)}
RSS_LIMIT = 1_500_000_000


def rounds(case):
    return 80 if case[0]=="raw" else 112


def methods(case):
    return COPIES if case[0]=="raw" else APPS


def payload(case,method=None):
    life,n,k,q,b=case
    return dict(weights=4*n*k*q,extra_snapshot=4*n*k*(1 if life=="stream" or method=="drop" else q),
                activations=4*k*q*b*POOL,output=4*b*n)


def require(ok,message="validation failed"):
    if not ok:
        raise ValueError(message)
