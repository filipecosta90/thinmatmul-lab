"""Reject corrupted replication evidence using a real, small harness output.

Run after make all. Temporary timing rows exercise the parser only and are
never evidence for a performance claim. No synthetic measurements are used.
"""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('replication', ROOT / 'scripts/analyze-replication.py')
AUDIT = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(ROOT / 'scripts'))
try:
    SPEC.loader.exec_module(AUDIT)
finally:
    sys.path.pop(0)


class EvidenceAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='thinmatmul-audit-')
        cls.source = Path(cls.temp.name) / 'source'
        cls.source.mkdir()
        binary = ROOT / 'build/cpu_bench'
        command = [str(binary), '14', '14', '63', '123', '2', str(cls.source / 'run')]
        start = time.monotonic()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()
        elapsed = time.monotonic() - start
        if process.returncode:
            raise RuntimeError(f'harness failed: {process.returncode}\n{stdout}\n{stderr}')
        cls.record = dict(name='run', case=dict(N=14, K=14, trials=63, seed=123, pool=2, repeat=1, cohort='test'),
                          command=command, status='finished', exit_code=0, elapsed_seconds=elapsed,
                          pid=process.pid, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.path = Path(self.temp.name) / self.id().split('.')[-1]
        shutil.copytree(self.source, self.path)

    def mutate_csv(self, suffix, mutate):
        path = self.path / ('run.' + suffix + '.csv')
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        mutate(rows)
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def check_rejected(self, message):
        with self.assertRaisesRegex(ValueError, message):
            AUDIT.audit_run(self.path, self.record, 100)

    def test_complete_real_evidence(self):
        result = AUDIT.audit_run(self.path, self.record, 100)
        self.assertEqual(result['samples'], 63 * result['metadata']['backend_count'])
        self.assertEqual(result['validation_rows'], 4 * result['metadata']['backend_count'])

    def test_rectangular_partial_cycle(self):
        # Platform-specific controls and 17 trials: a final partial cycle is valid. There is
        # no candidate comparison or block bootstrap for unsupported rectangles.
        record = copy.deepcopy(self.record)
        record['case'].update(N=17, K=9, trials=17)
        record['command'][3]='17'
        record['name']='rectangle'
        record['command'][1:3] = ['17', '9']
        record['command'][6] = str(self.path / 'rectangle')
        start = time.monotonic()
        proc = subprocess.Popen(record['command'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = proc.communicate()
        self.assertEqual(proc.returncode, 0, stdout + stderr)
        record.update(pid=proc.pid, elapsed_seconds=time.monotonic() - start)
        result = AUDIT.audit_run(self.path, record, 100)
        self.assertEqual(result['samples'], 17 * result['metadata']['backend_count'])
        self.assertEqual(result['comparisons'], {})

    def test_path_escape(self):
        for name in ('../outside', '/absolute', 'foo.bar', '=expression'):
            with self.assertRaisesRegex(ValueError, 'label'):
                AUDIT.audit_run(self.path, dict(self.record, name=name), 100)

    def test_symlink_input(self):
        target = self.path / 'run.samples.csv'
        target.rename(self.path / 'moved')
        target.symlink_to('moved')
        self.check_rejected('regular file')

    def test_bootstrap_limit(self):
        with self.assertRaises(ValueError):
            AUDIT.audit_run(self.path, self.record, 10**12)

    def test_missing_validation(self):
        self.mutate_csv('validation', lambda rows: rows.pop())
        self.check_rejected('incomplete validation coverage')

    def test_duplicate_validation(self):
        self.mutate_csv('validation', lambda rows: rows.append(rows[0].copy()))
        self.check_rejected('invalid validation coverage')

    def test_wrong_validation_shape(self):
        self.mutate_csv('validation', lambda rows: rows[0].update(K='15'))
        self.check_rejected('validation shape')

    def test_failed_numeric_gate_with_pass_label(self):
        self.mutate_csv('validation', lambda rows: rows[0].update(max_abs_product_normalized_error='1'))
        self.check_rejected('validation gate')

    def test_missing_sample(self):
        self.mutate_csv('samples', lambda rows: rows.pop())
        self.check_rejected('incomplete samples')

    def test_duplicate_sample(self):
        self.mutate_csv('samples', lambda rows: rows.__setitem__(1, rows[0].copy()))
        self.check_rejected('duplicate/unknown sample')

    def test_unequal_precision(self):
        self.mutate_csv('samples', lambda rows: rows[0].update(dtype='fp16'))
        self.check_rejected('precision/status')

    def test_unequal_calls(self):
        self.mutate_csv('samples', lambda rows: rows[0].update(calls_per_sample='1'))
        self.check_rejected('unequal call count')

    def test_wrong_pool(self):
        self.mutate_csv('samples', lambda rows: rows[0].update(pool_index='1'))
        self.check_rejected('unpaired pool')

    def test_nan_time(self):
        self.mutate_csv('samples', lambda rows: rows[0].update(wall_seconds='nan'))
        self.check_rejected('invalid duration')

    def test_nan_setup(self):
        self.mutate_csv('setup-repeat', lambda rows: rows[0].update(plan_create_seconds='nan'))
        self.check_rejected('invalid setup duration')

    def test_missing_setup(self):
        self.mutate_csv('setup-repeat', lambda rows: rows.pop())
        self.check_rejected('setup repeats')

    def test_command_drift(self):
        record = copy.deepcopy(self.record)
        record['command'][1] = '16'
        with self.assertRaisesRegex(ValueError, 'command/case mismatch'):
            AUDIT.audit_run(self.path, record, 100)

    def test_metadata_drift(self):
        path = self.path / 'run.metadata.json'
        meta = json.loads(path.read_text())
        meta['seed'] = 42
        path.write_text(json.dumps(meta))
        self.check_rejected('command/metadata mismatch')


if __name__ == '__main__':
    unittest.main()
