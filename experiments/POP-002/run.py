"""Reproduce the exact circuit tests. All builds and evidence are temporary."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

from oracle import challenge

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


def prototype(source):
    source = source.replace('size_t need=tm_paper_two_scratch_bytes(n),s=n/2;',
                            'size_t need=tm_paper_two_scratch_bytes(n);')
    start = source.index('static void pair(')
    end = source.index('/* Upstream', start)
    body = source.index('    float *p=w,', end)
    finish = source.index('\n}', body)
    return (source[:start] + (HERE / 'exact.c').read_text() + source[end:body]
            + '    return exact_two(n,a,x,c);' + source[finish:])


def build_and_run(work, flags, name, source):
    src = work / (name + '.c')
    src.write_text(source)
    binary = work / name
    cmd = ['clang', *FLAGS, *flags, src]
    subprocess.run([*cmd, ROOT / 'tests/test.c', *LIBS, '-o', binary], check=True, timeout=90)
    table = work / (name + '.csv')
    result = subprocess.run([binary, '--csv', table], stdout=subprocess.PIPE,
                            text=True, check=True, timeout=480)
    print(name, result.stdout.splitlines()[0], file=sys.stderr, flush=True)
    with table.open() as stream:
        metrics = list(csv.DictReader(stream))
    controls = [r for r in metrics if r['backend'] not in TARGETS]
    fields = ('fixture', 'seed', 'N', 'K', 'M', 'column')
    coverage = []
    counts = []
    for target in TARGETS:
        rows = [r for r in metrics if r['backend'] == target]
        keys = [tuple(r[k] for k in fields) for r in rows]
        if len(keys) != 714 or (coverage and keys != coverage):
            raise ValueError('incomplete target coverage')
        coverage = keys
        counts.append(sum(r['numerical_gate'] != 'PASS' for r in rows))
    return counts, controls, coverage, cmd


def main():
    source = (ROOT / 'src/thinmatmul.c').read_text()
    candidate = prototype(source)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['mode','base_flags_each','exact_flags_each','identity_outputs',
                     'other_outputs','bit_mismatches','candidate_source_sha256'])
    for mode, flags in MODES.items():
        with tempfile.TemporaryDirectory(prefix='pop2-') as name:
            work = Path(name)
            print(mode, file=sys.stderr, flush=True)
            base, original, fixtures, _ = build_and_run(work, flags, 'base', source)
            exact, controls, repeated, cmd = build_and_run(work, flags, 'exact', candidate)
            if original != controls or fixtures != repeated or base[0] != base[1] or any(exact):
                raise ValueError('control, coverage or numerical regression')
            binary = work / 'probe'
            subprocess.run([*cmd, HERE / 'probe.c', *LIBS, '-o', binary], check=True, timeout=90)
            identity, other, errors = challenge(binary)
            if (identity, other) != (4448, 6528):
                raise ValueError('incomplete independent checks')
            writer.writerow([mode, base[0], exact[0], identity, other, errors,
                             hashlib.sha256(candidate.encode()).hexdigest()])
            sys.stdout.flush()
            if errors:
                raise ValueError('exact oracle mismatch')


if __name__ == '__main__':
    main()
