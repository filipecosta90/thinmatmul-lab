"""Small synthetic design and reader tests. No NumPy import or benchmarks."""
import csv
import io
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import design as d  # noqa: E402
import summary as s  # noqa: E402


class Checks(unittest.TestCase):
    def test_schedule(self):
        for phase in d.SEEDS:
            cases = d.schedule(phase)
            self.assertEqual(len(cases), 769)
            self.assertEqual(sum(r["predicted"] for r in cases),646)
            self.assertEqual(len({tuple(r["case"]) for r in cases}), len(cases))
            for r in cases:
                self.assertIn(r["rounds"], (8,20))
                self.assertTrue(1 <= r["count"] <= 2048)
        self.assertFalse(set(d.random_shapes("discovery")) & set(d.random_shapes("holdout")))

    def test_order(self):
        cases = d.schedule("discovery")
        seq = list(d.execution(481, cases))
        self.assertEqual(sorted(i for i,_ in seq),list(range(len(cases))))
        for i, order in seq:
            self.assertEqual(len(order), cases[i]["rounds"])
            for j in range(0,len(order),4):
                block = order[j:j+4]
                self.assertTrue(all(len(set(p)) == 4 for p in zip(*block)))
                self.assertEqual({(x,y) for row in block for x,y in zip(row,row[1:])},
                                 set(itertools.permutations(d.SLOTS,2)))

    def test_exact_holdouts(self):
        grid = d.schedule("discovery")
        watches = {tuple(next(x for x in grid if x["kind"] == k)["case"])
                   for k in ("fixed","random","shifted","control")}
        retests = [r for r in d.schedule("holdout",watches) if r["retest"]]
        self.assertEqual({tuple(x["case"]) for x in retests},watches)
        self.assertTrue(all(r["rounds"] >= 20 for r in retests))
        self.assertRaises(ValueError,d.schedule,"holdout",[(1,2,3,4,"bad")])

    def test_metrics_and_negative_retest(self):
        case = d.schedule("discovery")[0]
        row = dict(stock=[1000,1000], stock_aa=[1100,1100],
                   refined=[1400,1400], refined_aa=[1500,1500])
        seed = s.per_seed([row]*20, 1)
        self.assertAlmostEqual(seed["optimistic"],100*(1-1400/1100))
        self.assertAlmostEqual(seed["strict"],-50)
        self.assertAlmostEqual(seed["central"],100*(1-2900/2100))
        self.assertAlmostEqual(seed["aa"],10)
        self.assertEqual(seed["p95"],seed["central"])
        group = [seed]*5
        rec = s.aggregate(case,group)
        self.assertTrue(rec["loss"] and rec["watch"])
        report = {"phase":"discovery","rows":[rec]}
        self.assertEqual(s.watches(report)[0]["case"],case["case"])
        self.assertTrue(s.aggregate(case,group,rec)["repeated_loss"])
        report["rows"].append(rec)
        buf = io.StringIO()
        s.write(report,buf)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(buf.getvalue())))),2)

    def test_uncertainty(self):
        row = dict(stock=[1000,1000], stock_aa=[1000,1000],
                   refined=[995,995], refined_aa=[995,995])
        seed = s.per_seed([row]*8,1)
        case = d.schedule("discovery")[0]
        self.assertIsNone(seed["p95"])
        self.assertFalse(s.aggregate(case,[seed]*5)["win"])
        self.assertRaises(ValueError,s.aggregate,case,[seed]*4)
        self.assertRaises(ValueError,s.per_seed,[row]*7,1)
        row["stock"] = [0,1]
        self.assertRaises(ValueError,s.per_seed,[row]*8,1)


if __name__ == "__main__":
    unittest.main()
