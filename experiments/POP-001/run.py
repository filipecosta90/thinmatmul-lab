"""Reproduce the two numerical checks in disposable build directories."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c11', '-I' + str(ROOT / 'include'), '-Wall', '-Wextra', '-Wpedantic', '-Werror']
LIBS = ['-lm']
if sys.platform == 'darwin':
    FLAGS.append('-DACCELERATE_NEW_LAPACK')
    LIBS.extend(['-framework', 'Accelerate'])
MODES = {'O3': ['-O3'], 'contract-off': ['-O3', '-ffp-contract=off'],
         'asan': ['-O1', '-fsanitize=address', '-fno-omit-frame-pointer'],
         'ubsan': ['-O1', '-fsanitize=undefined', '-fno-sanitize-recover=all']}
TARGETS = ('paper2', 'paper2_scratch')


def check(folder, mode, variant):
    work = folder / (mode + '-' + variant)
    work.mkdir()
    (work / 'src').mkdir()
    src = work / 'src/thinmatmul.c'
    src.write_bytes((ROOT / 'src/thinmatmul.c').read_bytes())
    if variant == 'wide':
        subprocess.run(['git', 'apply', '--no-index', str(HERE / 'candidate.patch')],
                       cwd=work, check=True, timeout=30)
    cmd = ['clang', *FLAGS, *MODES[mode], str(src)]
    suite = work / 'suite'
    subprocess.run([*cmd, str(ROOT / 'tests/test.c'), *LIBS, '-o', suite], check=True, timeout=90)
    result = subprocess.run([suite, '--csv', work / 'metrics.csv'], check=True,
                            stdout=subprocess.PIPE, text=True, timeout=180)
    print(mode, variant, result.stdout.splitlines()[0], file=sys.stderr)
    with (work / 'metrics.csv').open() as stream:
        metrics = list(csv.DictReader(stream))
    # Extend the diagnostic only. Keep the 0..30 decision separate.
    old = (ROOT / 'tests/repro_paper2.c').read_text()
    if old.count('exponent <= 30') != 1:
        raise ValueError('identity sweep changed')
    probe = work / 'probe.c'
    probe.write_text(old.replace('exponent <= 30', 'exponent <= 60'))
    subprocess.run([*cmd, probe, *LIBS, '-o', work / 'probe'], check=True, timeout=90)
    result = subprocess.run([work / 'probe'], stdout=subprocess.PIPE, text=True,
                            check=True, timeout=30)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    identity = [r for r in rows if r['backend'] == 'paper2']
    expected = {(e, i, j) for e in range(61) for i in range(2) for j in range(2)}
    observed = {(int(r['exponent']), int(r['row']), int(r['column'])) for r in identity}
    if (len(identity) != len(expected) or observed != expected
            or any(float(r['abs_error']) != 0 for r in rows if r['backend'] != 'paper2')):
        raise ValueError('identity coverage or control failure')
    errors = [int(r['exponent']) for r in identity if float(r['abs_error']) != 0]
    counts = []
    fields = ('fixture', 'seed', 'N', 'K', 'M', 'column')
    coverage = []
    for name in TARGETS:
        target = [r for r in metrics if r['backend'] == name]
        keys = [tuple(r[field] for field in fields) for r in target]
        if len(keys) != 714 or (coverage and keys != coverage):
            raise ValueError('unexpected fixture coverage')
        coverage = keys
        counts.append(sum(r['numerical_gate'] != 'PASS' for r in target))
    controls = [r for r in metrics if r['backend'] not in TARGETS]
    return [mode, variant, *counts, sum(e <= 30 for e in errors),
            min(errors, default=''), hashlib.sha256(src.read_bytes()).hexdigest()], controls, coverage


def main():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['mode','variant','paper2_flags','scratch_flags','identity_mismatches_0_30',
                     'first_mismatch_0_60','source_sha256'])
    with tempfile.TemporaryDirectory(prefix='two-column-') as name:
        for mode in MODES:
            base, original, fixtures = check(Path(name), mode, 'base')
            candidate, controls, repeated = check(Path(name), mode, 'wide')
            if base[-1] == candidate[-1]:
                raise ValueError('candidate patch had no effect')
            if fixtures != repeated or original != controls:
                raise ValueError('control rows changed')
            writer.writerows([base, candidate])


if __name__ == '__main__':
    main()
