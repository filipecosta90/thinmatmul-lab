"""Exercise the EXP-006 macOS SDK probe without Apple tools or downloads."""
from pathlib import Path
import subprocess
import tempfile
import unittest


HELPER = Path(__file__).resolve().parents[1] / 'experiments/EXP-006/sdk.sh'


class SdkProbeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.sdk = self.root / 'Selected SDK'
        self.include = self.sdk / 'usr/include/c++/v1'
        self.include.mkdir(parents=True)
        (self.include / 'atomic').touch()
        self.tool('xcrun', '''
case "$*" in
    "--sdk macosx --find clang++") echo "$PWD/raw clang++" ;;
    "--sdk macosx --show-sdk-path") echo "$PWD/Selected SDK" ;;
    *) exit 1 ;;
esac
''')
        self.tool('c++', 'exit 0')
        self.tool('raw clang++', '''
grep -q '#include <atomic>' || exit 1
case "$SCENARIO" in
    working) exit 0 ;;
    sysroot) test "${SDKROOT-}" = "$PWD/Selected SDK" ;;
    missing) test "${CPLUS_INCLUDE_PATH-}" = "$PWD/Selected SDK/usr/include/c++/v1" ;;
    broken) exit 1 ;;
esac
''')

    def tool(self, name, body):
        path = self.root / name
        path.write_text('#!/bin/bash\nset -eu\n' + body + '\n')
        path.chmod(0o700)

    def probe(self, scenario):
        return subprocess.run(
            ['/bin/bash', '-euc', '''
. "$1"
configure_cpp
printf '%s|%s' "${SDKROOT-}" "${CPLUS_INCLUDE_PATH-}"
''', 'test', str(HELPER)],
            cwd=self.root, env={'PATH': f'{self.root}:/usr/bin:/bin', 'SCENARIO': scenario},
            text=True, capture_output=True)

    def test_working_compiler_keeps_defaults(self):
        self.assertEqual(self.probe('working').stdout, '|')

    def test_selected_sdk_suffices(self):
        self.assertEqual(self.probe('sysroot').stdout, f'{self.sdk}|')

    def test_missing_atomic_uses_selected_sdk_headers(self):
        self.assertEqual(self.probe('missing').stdout, f'{self.sdk}|{self.include}')

    def test_rejects_missing_header_and_failed_retry(self):
        self.assertNotEqual(self.probe('broken').returncode, 0)
        (self.include / 'atomic').unlink()
        self.assertNotEqual(self.probe('missing').returncode, 0)
