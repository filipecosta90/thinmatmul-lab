#!/usr/bin/env python3
"""CPU-only validation of MLX benchmark infrastructure; no simulated GPU timing.

python3 -m unittest discover -s tests -p test_mlx_baseline.py -v
"""
from array import array
import importlib.util
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('mlx_baseline',ROOT/'bench/mlx_baseline.py')
b=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=b
spec.loader.exec_module(b)


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.library=Path(cls.temp.name)/('oracle.dylib' if sys.platform=='darwin' else 'oracle.so')
        subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Wpedantic','-Werror',
                        '-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',
                        str(ROOT/'bench/mlx_oracle.c'),'-lm','-o',str(cls.library)],check=True)
        cls.oracle=b.Oracle(cls.library)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_dense_exact_non_square_and_tails(self):
        rng=random.Random(42)
        for m,n,k in [(1,1,1),(2,7,3),(4,17,65),(8,7,128)]:
            with self.subTest(m=m,n=n,k=k):
                w=[rng.randrange(-8,9) for _ in range(n*k)]
                x=[rng.randrange(-8,9) for _ in range(m*k)]
                y,norm=self.oracle.compute(w,x,m,n,k)
                ref=[[sum(x[r*k+i]*w[j*k+i] for i in range(k)) for j in range(n)] for r in range(m)]
                absolute=[[sum(abs(x[r*k+i]*w[j*k+i]) for i in range(k)) for j in range(n)] for r in range(m)]
                self.assertEqual(y,ref)
                self.assertEqual(norm,absolute)

    def test_random_scales_against_python_fsum(self):
        rng=random.Random(123)
        for k in [3,65,768]:
            m,n=2,7
            w=list(array('f',[rng.uniform(-1,1)*2**rng.randrange(-20,21) for _ in range(n*k)]))
            x=list(array('f',[rng.uniform(-1,1)*2**rng.randrange(-20,21) for _ in range(m*k)]))
            y,_=self.oracle.compute(w,x,m,n,k)
            for r in range(m):
                for j in range(n):
                    ref=math.fsum(x[r*k+i]*w[j*k+i] for i in range(k))
                    self.assertAlmostEqual(y[r][j],ref,delta=max(math.ulp(ref)*2,1e-30))

    def test_cancellation_retains_low_term(self):
        y,norm=self.oracle.compute([2.0**60,1,-2.0**60],[1,1,1],1,1,3)
        self.assertEqual(y,[[1]])
        self.assertEqual(norm,[[2.0**61]])

    def test_zeros(self):
        self.assertEqual(self.oracle.compute([0]*12,[1]*8,2,3,4),([[0]*3]*2,[[0]*3]*2))

    def test_affine_nibbles_rows_groups_and_signed_scales(self):
        rng=random.Random(321)
        m,n,k=8,7,128
        codes=[rng.randrange(16) for _ in range(n*k)]
        packed=[sum(codes[base+i] << (4*i) for i in range(8)) for base in range(0,n*k,8)]
        scales=list(array('f',[rng.uniform(-1,1) for _ in range(n*k//64)]))
        biases=list(array('f',[rng.uniform(-1,1) for _ in scales]))
        x=list(array('f',[rng.uniform(-1,1) for _ in range(m*k)]))
        y,norm=self.oracle.compute([packed,scales,biases],x,m,n,k,True)
        for r in range(m):
            for j in range(n):
                terms=[x[r*k+i]*(scales[j*(k//64)+i//64]*codes[j*k+i]+biases[j*(k//64)+i//64]) for i in range(k)]
                ref=math.fsum(terms)
                self.assertAlmostEqual(y[r][j],ref,delta=max(2*math.ulp(ref),1e-12))
                self.assertAlmostEqual(norm[r][j],sum(map(abs,terms)),delta=1e-10)

    def test_affine_zero_scale(self):
        y,_=self.oracle.compute([[0xffffffff]*8,[0],[-0.25]],[1]*64,1,1,64,True)
        self.assertEqual(y,[[-16]])

    def test_invalid_buffers_rejected_before_native_call(self):
        for args in [([],[],0,1,1),([1],[1],1,2,1),([1],[1,2],1,1,1),
                     ([[1],[1],[1]],[1]*65,1,1,65,True),
                     ([[1],[1],[1]],[1]*64,1,1,64,True)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    self.oracle.compute(*args)

    def test_streamed_chunks_preserve_M_N_layout(self):
        m,n,k=4,17,65
        w=list(range(n*k)); x=[(i%7)-3 for i in range(m*k)]
        full,_=self.oracle.compute(w,x,m,n,k)
        out=[[] for _ in range(m)]
        for start in range(0,n,3):
            count=min(3,n-start)
            chunk,_=self.oracle.compute(w[start*k:(start+count)*k],x,m,count,k)
            for r in range(m):
                out[r].extend(chunk[r])
        self.assertEqual(out,full)


class ScheduleTests(unittest.TestCase):
    class Tensor:
        def __init__(self, values):
            self.values=values

    @staticmethod
    def op(w,x):
        return ScheduleTests.Tensor([sum(a*v for a,v in zip(row,x.values)) for row in w])

    def test_true_rectangle_dependency(self):
        forward=[[1,2],[3,4],[5,6]]
        reverse=[[1,0,2],[0,1,1]]
        x=self.Tensor([1,2])
        out,dirs,ids=b.block_graph(self.op,[(forward,reverse)],[x],'dependent',4)
        # [1,2] -> [5,11,17] -> [39,28] -> [95,229,363] -> [821,592]
        self.assertEqual(out[0].values,[821,592])
        self.assertEqual(dirs,['forward','reverse','forward','reverse'])
        self.assertEqual(ids,[0,0,0,0])

    def test_square_dependency_and_fresh_outputs(self):
        w=[[1,2],[0,1]]; x=self.Tensor([1,2])
        first,_,_=b.block_graph(self.op,[(w,None)],[x],'dependent',4)
        second,_,_=b.block_graph(self.op,[(w,None)],[x],'dependent',4)
        self.assertEqual(first[0].values,[17,2])
        self.assertIsNot(first[0],second[0])

    def test_independent_inputs_not_reused(self):
        w=[[1,2],[3,4]]
        inputs=[self.Tensor([i,1]) for i in range(4)]
        out,dirs,_=b.block_graph(self.op,[(w,None)],inputs,'independent',4)
        self.assertEqual([x.values for x in out],[[2,4],[3,7],[4,10],[5,13]])
        self.assertEqual(dirs,['forward']*4)
        self.assertEqual(len({id(x) for x in out}),4)

    def test_rotating_pool_covers_members(self):
        pairs=[([[i+1]],None) for i in range(3)]
        out,_,ids=b.block_graph(self.op,pairs,[self.Tensor([1])]*8,'independent',8,start=2)
        self.assertEqual(ids,[2,0,1,2,0,1,2,0])
        self.assertEqual([x.values[0] for x in out],[3,1,2,3,1,2,3,1])

    def test_rectangle_rotates_whole_pairs(self):
        # Both directions of both pairs must run, including for even pool sizes.
        pairs=[([[1],[2]],[[1,1]]), ([[3],[4]],[[2,1]])]
        out,dirs,ids=b.block_graph(self.op,pairs,[self.Tensor([1])],'dependent',4)
        self.assertEqual(ids,[0,0,1,1])
        self.assertEqual(dirs,['forward','reverse','forward','reverse'])
        self.assertEqual(out[0].values,[30])

    def test_single_is_one_projection(self):
        out,dirs,_=b.block_graph(self.op,[([[2]],None)],[self.Tensor([3])],'single',8)
        self.assertEqual(out[0].values,[6]); self.assertEqual(len(dirs),1)


class MetricsAndPlanTests(unittest.TestCase):
    def test_432_default_cases(self):
        args=b.parse_args(['--output','unused'])
        cases=b.build_cases(args)
        self.assertEqual(len(cases),432)
        self.assertEqual(len({c.key for c in cases}),432)
        self.assertEqual({(c.k,c.n) for c in cases},{(768,768),(4096,4096),(5120,17408)})

    def test_memory_bytes_include_quantization_metadata(self):
        self.assertEqual(b.weight_bytes(5120,17408,'float32','dense'),356515840)
        self.assertEqual(b.weight_bytes(5120,17408,'float16','int4'),50135040)
        self.assertEqual(b.weight_bytes(5120,17408,'float32','int4'),55705600)

    def test_rectangular_reverse_weights_admitted(self):
        args=b.parse_args(['--output','unused'])
        case=b.Case(5120,17408,'float32','dense','rotating',8,'dependent')
        plan=b.memory_plan(case,args)
        self.assertTrue(plan['reverse_weights'])
        self.assertEqual(plan['weight_pair_bytes'],2*356515840)
        # Safely skip the default full FP32 rotating rectangle if two pairs cannot fit.
        self.assertEqual(plan['status'],'memory_skip')
        self.assertFalse(plan['cold_cache_proven'])

    def test_rotating_cannot_silently_become_warm(self):
        args=b.parse_args(['--output','unused','--max-pool','1'])
        case=b.Case(768,768,'float32','dense','rotating',2,'single')
        self.assertEqual(b.memory_plan(case,args)['status'],'memory_skip')

    def test_quantized_reverse_rejects_bad_group(self):
        args=b.parse_args(['--output','unused','--shapes','64x17'])
        case=b.Case(64,17,'float32','int4','warm',2,'dependent')
        self.assertEqual(b.memory_plan(case,args)['status'],'unsupported')
        args.modes=['single','independent']
        self.assertEqual(b.memory_plan(case,args)['status'],'ready')

    def test_exact_metrics_and_tie_break(self):
        m=b.metrics([1,1,1,1,1,1],[1,1,1,1,1,1],[1]*6)
        self.assertEqual(m['top5_recall'],1)
        self.assertEqual(m['relative_l2_error'],0)

    def test_zero_reference_absolute_error_is_not_hidden(self):
        m=b.metrics([1e-4],[0],[1])
        self.assertEqual(m['max_abs_error'],1e-4)
        self.assertEqual(m['normalized_error'],1e-4)
        self.assertIsNone(m['relative_l2_error'])

    def test_cancellation_absolute_gate_independent_of_normalization(self):
        class Capture:
            records=[]
            def event(self, filename, record):
                self.records.append(record)
        evidence=Capture()
        passed=b.record_validation(evidence,'cancellation',[[0.01]],[[0]],[[1e12]],'float32')
        self.assertFalse(passed)
        self.assertLess(evidence.records[0]['normalized_error'],1e-5)
        self.assertEqual(evidence.records[0]['zero_reference_max_abs_error'],0.01)

    def test_quantization_error_is_informational(self):
        class Capture:
            def event(self, filename, record):
                self.record=record
        evidence=Capture()
        self.assertTrue(b.record_validation(evidence,'quantization',[[0.5]],[[1]],[[1]],'float32',gate=False))
        self.assertEqual(evidence.record['status'],'informational')
        self.assertEqual(evidence.record['relative_l2_error'],0.5)

    def test_validation_rejects_missing_rows(self):
        with self.assertRaises(ValueError):
            b.record_validation(None,'missing',[[1]],[[1],[2]],[[1]],'float32')

    def test_nonfinite_metrics_fail_closed(self):
        for v in [float('nan'),float('inf'),-float('inf')]:
            m=b.metrics([v],[1],[1])
            self.assertEqual(m['nonfinite'],1)
            self.assertIsNone(m['normalized_error'])

    def test_metric_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            b.metrics([1],[1,2],[1])

    def test_nonfinite_reference_or_denominator_fails_closed(self):
        for ref,norm in [([float('inf')],[1]),([1],[float('nan')])]:
            result=b.metrics([1],ref,norm)
            self.assertTrue(result['reference_nonfinite'])
            self.assertIsNone(result['normalized_error'])

    def test_no_outlier_removal_or_p99(self):
        report=b.summarize([1,2,3,1000000])
        self.assertEqual(report['samples'],4)
        self.assertEqual(report['max_seconds_per_projection'],1000000)
        self.assertNotIn('p99',report)


if __name__=='__main__':
    unittest.main()
