"""Small untimed and synthetic test cases. Never calls a timing function."""
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import design as d  # noqa: E402
from run import schedule  # noqa: E402
import summary as s  # noqa: E402
import worker  # noqa: E402


def builds():
    return {slot:dict(binary=str(i)*64,wheel=str(i+4)*64,revision=d.REVISION,version="fake")
            for i,v in enumerate(s.VARIANTS) for slot in s.pair(v)}


def sample(m,k,raw):
    t=(1000 if k.startswith("stock") else 600)+10*("_aa" in k)
    external=100 if m in d.COPIES[2:] else 0
    setup=0 if raw else 20
    return [t,t,setup,t-setup-10,10,external,3,0]


def events():
    yield dict(event="begin",seed=1,builds=builds(),check=False,page_size=16384)
    rng=random.Random(11)
    peak={k:10 for k in (*d.SLOTS,"parent")}
    for case in d.CASES:
        raw=case[0]=="raw"
        records=[]
        for order,offset,arms in schedule(case,rng):
            records.append(dict(order=order,offset=offset,
                                arms={m:{k:sample(m,k,raw) for k in slots} for m,slots in arms.items()}))
        facts=dict(weights="a"*64)
        if not raw:
            facts.update(activations="b"*64,output="e"*64,elements=d.POOL*case[3]*case[4]*768,
                         changed=0,signs=0,ranks=0)
        yield dict(event="case",case=case,facts=facts,records=records,peak=peak)
    yield dict(event="complete",peak=peak)


class Test(unittest.TestCase):
    def test_functional(self):
        worker.load("stock")
        for case in (d.CASES[0],d.CASES[-1]):
            w,xs,facts=worker.initialize(case,42,True)
            self.assertEqual(worker.digest(w),facts["weights"])
            if xs is not None:
                self.assertEqual(worker.digest(xs),facts["activations"])

    def test_stats(self):
        seed,identity,cases,facts,peak,page=s.verify(list(events()))
        case=("rotate",768,768,16,8)
        row=s.stats(cases[case],"copy","refined",("copy",))
        self.assertAlmostEqual(row["gain_pct"],39.)
        self.assertAlmostEqual(row["aa_pct"],100/60)
        self.assertAlmostEqual(row["p95_pct"],39.)
        def agg(n):
            return s.aggregate(case,"copy","refined","stock_copy",dict.fromkeys(range(n),row),True)
        self.assertTrue(agg(5)["passes"] and agg(5)["primary"])
        self.assertFalse(agg(4)["clears_wall"])
        row["aa_pct"]=40
        self.assertFalse(agg(5)["clears_wall"])
        copy=s.stats(cases[d.CASES[0]],"first","refined",("first",))
        self.assertAlmostEqual(copy["gain_pct"],100*(1-600/990))

    def test_reject(self):
        data=list(events())
        with self.assertRaises(ValueError):
            s.verify(data[:-1])
        seq=data[1]["records"]
        seq[0]=seq[1]
        with self.assertRaises(ValueError):
            s.verify(data)
        with self.assertRaises(ValueError):
            s.check_peak(dict.fromkeys((*d.SLOTS,"parent"),d.RSS_LIMIT//5))
        bad=builds()
        for v in s.pair("refined"):
            bad[v]=bad["stock"]
        with self.assertRaises(ValueError):
            s.validate_identity(bad)

    def test_payloads(self):
        for case in d.CASES:
            p=d.payload(case)
            self.assertLessEqual(p["weights"],37*1024**2)
            self.assertLess(sum(p.values()),90*1024**2)


if __name__=="__main__":
    unittest.main()
