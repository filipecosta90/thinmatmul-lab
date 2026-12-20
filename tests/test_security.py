"""Run after make all. Use fresh private outputs for rejection tests."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SafetyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def rejected(self, *args, **kwargs):
        result = subprocess.run(args, cwd=ROOT, capture_output=True, timeout=10, **kwargs)
        self.assertEqual(result.returncode, 2)

    def test_bounds(self):
        for n in ('32768', '-1', '0', '18446744073709551616', ' +2'):
            self.rejected('build/bench', n, '2', '1')
        self.rejected('build/cpu_bench', '32768', '32768', '1', '1', '128', self.work / 'run')

    def test_output_collision(self):
        target = self.work / 'saved'
        target.write_text('original')
        prefix = self.work / 'run'
        link = prefix.with_suffix('.setup.csv')
        link.symlink_to(target)
        self.rejected('build/cpu_bench', '2', '2', '1', '123', '1', prefix)
        self.rejected('build/test', '--csv', link)
        self.rejected('build/test', '--csv', target)
        self.assertEqual(target.read_text(), 'original')

    def test_matrix_rejects_paths(self):
        for key in ('SIZES', 'BATCHES', 'REPS'):
            self.rejected('sh', 'scripts/run-matrix.sh', env=dict(os.environ, **{key: '../invalid'}))

    def test_mlx_resource_limits(self):
        for flag, value in [('--samples','10001'), ('--rows','999999999'),
                            ('--steps','1000000'), ('--shapes','65536x1'),
                            ('--rows',','.join(str(i) for i in range(1, 50)))]:
            self.rejected(sys.executable, 'bench/mlx_baseline.py', '--plan-only',
                          '--output', self.work / 'unused', flag, value)
        self.assertFalse((self.work / 'unused').exists())
