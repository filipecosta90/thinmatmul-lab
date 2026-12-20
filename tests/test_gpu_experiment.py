"""Portable checks of POP-003 dispatch guards. No GPU timing is simulated."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

HERE = Path(__file__).resolve().parents[1] / 'experiments' / 'POP-003'
spec = spec_from_file_location('metal_fp32', HERE / 'metal_fp32.py')
kernel = module_from_spec(spec)
spec.loader.exec_module(kernel)


def matrix(*shape, dtype='float32'):
    return SimpleNamespace(ndim=len(shape), shape=shape, dtype=dtype)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.launch = Mock(return_value=['out'])
        self.compile = Mock(return_value=self.launch)
        mx = SimpleNamespace(float32='float32', fast=SimpleNamespace(metal_kernel=self.compile))
        self.project = kernel.make_op(mx, 'stream')

    def test_refuse_shapes_before_dispatch(self):
        for m, n, k, features in [(0,1,1,1), (9,1,1,1), (1,0,1,1), (1,769,1,1),
                                  (1,1,0,0), (1,1,769,769), (2,3,65,64)]:
            with self.subTest(m=m, n=n, k=k, features=features), self.assertRaises(ValueError):
                self.project(matrix(n, k), matrix(m, features))
        self.launch.assert_not_called()

    def test_refuse_rank_and_dtype_before_dispatch(self):
        for bad in [matrix(64), matrix(2, 64, 1), matrix(2, 64, dtype='float16')]:
            with self.assertRaises(ValueError):
                self.project(bad, matrix(2, 64))
            with self.assertRaises(ValueError):
                self.project(matrix(2, 64), bad)
        self.launch.assert_not_called()

    def test_grid_covers_tail_and_limits(self):
        self.assertTrue(self.compile.call_args.kwargs['ensure_row_contiguous'])
        self.assertEqual(self.compile.call_args.kwargs['compile_options'], {'math_mode': 'safe'})
        for m,n,k in [(1,1,1), (2,7,65), (8,768,768)]:
            w, x = matrix(n, k), matrix(m, k)
            self.assertEqual(self.project(w,x), 'out')
            self.launch.assert_called_once_with(
                inputs=[w,x], template=[('K', k), ('N', n)], grid=(32,n,m),
                threadgroup=(32,1,1), stream='stream', output_shapes=[(m,n)],
                output_dtypes=['float32'])
            self.launch.reset_mock()


runner_spec = spec_from_file_location('pop3', HERE / 'run.py')
runner = module_from_spec(runner_spec)
runner_spec.loader.exec_module(runner)


class GateTests(unittest.TestCase):
    def test_nonfinite_metrics_preserve_missing_value(self):
        rows = [{'error': 0.1}, {'error': None}]
        self.assertIsNone(runner.aggregate(rows, 'error'))
        self.assertEqual(runner.aggregate(rows[:1], 'error'), 0.1)

    def test_failed_or_incomplete_validation_blocks_time(self):
        names = ('stock_off', 'tree32')
        rows = [dict(backend=name, passed=True, fixtures=True) for name in names
                for _ in range(8)]
        probes = [dict(backend=name, weight_errors=0, activation_errors=0)
                  for name in names for _ in range(12)]
        runner.require_accuracy(rows, probes)
        with self.assertRaises(ValueError):
            runner.require_accuracy(rows[:-1], probes)
        probes[-1]['activation_errors'] = 1
        with self.assertRaises(ValueError):
            runner.require_accuracy(rows, probes)
        probes[-1]['activation_errors'] = 0
        rows[0]['passed'] = False
        with self.assertRaises(ValueError):
            runner.require_accuracy(rows, probes)


summary_spec = spec_from_file_location('summary', HERE / 'summarize.py')
summary = module_from_spec(summary_spec)
summary_spec.loader.exec_module(summary)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.case = summary.lab.Case(768,768,'float32','dense','warm',2,'single')
        self.rows = [dict(**self.case.record(), trial=i, seconds_per_projection=1e-5,
                          projections=1, wall_seconds=1e-5, status='ok', finite=True,
                          nonzero=True) for i in range(31)]
        self.measured = dict(status='measured', **summary.lab.summarize([1e-5]*31))

    def test_incomplete_or_inconsistent_samples(self):
        self.assertAlmostEqual(summary.verify_samples(self.case, self.measured, self.rows), 10)
        for replacement in [dict(trial=0), dict(finite=False), dict(wall_seconds=0),
                            dict(backend='int4'), dict(seconds_per_projection=float('nan'))]:
            with self.assertRaises(ValueError):
                summary.verify_samples(self.case, self.measured,
                                       self.rows[:-1]+[dict(self.rows[-1], **replacement)])
        with self.assertRaises(ValueError):
            summary.verify_samples(self.case, self.measured, self.rows[:-1])

    def test_no_timings_for_failed_or_skipped_cases(self):
        for status in ('skipped','validation_failed'):
            row = dict(status=status)
            self.assertIsNone(summary.verify_samples(self.case,row,[]))
            with self.assertRaises(ValueError):
                summary.verify_samples(self.case,row,self.rows)


class ValidationTests(unittest.TestCase):
    def test_require_complete_unique_rows_and_recompute_status(self):
        args = summary.lab.parse_args(['--output','unused','--dtypes','float32','--backends',
                                       'dense','--cache-modes','warm','--shapes','64x64',
                                       '--rows','2','--modes','single'])
        cases = summary.lab.build_cases(args)
        group = cases[0].group
        labels = {f'fixture/float32/dense/{key}':count for key,count in
                  dict(zeros=2, integers=8, random=4, cancellation=2, scales=2, dense_tail=2).items()}
        labels[f'pool/{group}/0/0'] = 2
        for i in range(8):
            labels[f'inputs/{group}/M2/input{i}'] = 2
        records = [dict(label=label, row=j, status='pass', gate=True, dtype='float32',
                        normalized_tolerance=1e-5, normalized_error=0, zero_reference_max_abs_error=0,
                        nonfinite=0, reference_nonfinite=False, exact_required=False)
                   for label,n in labels.items() for j in range(n)]
        from unittest.mock import patch
        with patch.object(summary, 'records', return_value=records):
            summary.verify_validation(HERE, args, cases)
        for bad in [records[1:], records[:-1]+records[-2:-1],
                    records[:-1]+[dict(records[-1], normalized_error=1.0)]]:
            with patch.object(summary, 'records', return_value=bad), self.assertRaises(ValueError):
                summary.verify_validation(HERE, args, cases)
