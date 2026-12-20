"""Offline checks for the GPU installer. Never install packages in CI."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('install_mlx', ROOT / 'scripts/install-mlx.py')
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)


class InstallTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / 'env'

    def test_check_does_not_create(self):
        with self.assertRaises(SystemExit):
            INSTALLER.prepare(self.dest, True)
        self.assertFalse(self.dest.exists())

    def test_unmanaged_and_symlink_refused(self):
        self.dest.mkdir()
        with self.assertRaises(SystemExit):
            INSTALLER.prepare(self.dest, False)
        self.assertEqual(list(self.dest.iterdir()), [])
        self.dest.rmdir()
        self.dest.symlink_to(self.dest.parent)
        with self.assertRaises(SystemExit):
            INSTALLER.prepare(self.dest, False)

    def test_managed_directory_and_redirected_bin(self):
        INSTALLER.prepare(self.dest, False)
        INSTALLER.prepare(self.dest, True)
        (self.dest / 'bin').symlink_to(self.dest.parent)
        with self.assertRaises(SystemExit):
            INSTALLER.prepare(self.dest, False)

    def test_every_package_has_version_and_hash(self):
        names = set()
        for lock in ('mlx.txt', 'mlx-lm.txt'):
            content = (ROOT / 'requirements' / lock).read_text().replace('\\\n', ' ')
            for line in content.splitlines():
                if not line or line.startswith('#'):
                    continue
                spec, *hashes = line.split()
                self.assertRegex(spec, r'^[a-z0-9-]+==[0-9]+(?:\.[0-9]+)+$')
                name = spec.split('==')[0]
                self.assertNotIn(name, names)
                names.add(name)
                self.assertTrue(hashes)
                for digest in hashes:
                    self.assertRegex(digest, r'^--hash=sha256:[0-9a-f]{64}$')
        self.assertTrue({'mlx','mlx-metal','mlx-lm'} <= names)
