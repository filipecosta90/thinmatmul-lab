#!/usr/bin/env python3
"""Phase 5 only: sequential validation or fresh-process CPU replication.

Usage: python3 scripts/run-replication.py DEST validate|replicate|after
DEST must be new. No installations, network, GPU emulation or detached work.
Exit 1 denotes hard failures OR preserved numerical failures; inspect manifest.
"""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ('validate', 'replicate', 'after'):
        sys.exit(__doc__)
    os.chdir(ROOT)
    dest = Path(sys.argv[1]).absolute()
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    stage = sys.argv[2]
    build = dest / 'bin'
    build.mkdir()
    compiler = shlex.split(os.environ.get('CC', 'cc'))
    darwin = platform.system() == 'Darwin'
    common = ['-std=c11', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-Iinclude']
    modern = ['-DACCELERATE_NEW_LAPACK'] if darwin else []
    libs = ['-lm'] + (['-framework', 'Accelerate'] if darwin else [])
    sources = [Path(name) for name in (
        'Makefile', 'src/thinmatmul.c', 'include/thinmatmul.h', 'bench/bench.c',
        'bench/cpu_bench.c', 'bench/mlx_baseline.py', 'bench/mlx_oracle.c',
        'tests/test.c', 'tests/test_allocation.c', 'tests/repro_paper2.c',
        'tests/repro_packed.c', 'tests/test_mlx_baseline.py',
        'scripts/run-replication.py', 'scripts/analyze-replication.py',
        'scripts/analyze-cpu.py', 'scripts/evidence.py')]
    manifest = dict(phase=5, stage=stage, started_utc=utc(),
                    revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    source_sha256={}, binary_sha256={}, commands=[], hard_failures=[],
                    numerical_failures=[], planned_runs=[],
                    paper_pin='e922bf6c181bb0025560e58036aafc817cf1a327',
                    paper_identity='Section 2 Example 2.1, prop:two; no new identity',
                    notes=[
                        'Fresh subprocess for every case; all timed commands are sequential.',
                        'Primary replication fixes O3, seed123, same binary and workload per case in three processes.',
                        'Adjacent even sizes exercise scalar tails; odd/rectangular cases have controls only.',
                        'Secondary seed challenges are separate cases, never pooled with primary replication.',
                        'FP32 native W[N,K] X[K,2]; no layout conversion; same inputs within a process.',
                        'Candidate remains numerically blocked; timing is diagnostic on validated ordinary inputs.',
                        'No cache flush, fixed-frequency, GPU/MPS, downstream quality or tokens/s claim.',
                        'Thermal/frequency evidence unavailable if metadata commands print errors.',
                    ])
    (dest / 'sources').mkdir()
    for path in sources:
        data = path.read_bytes()
        manifest['source_sha256'][str(path)] = hashlib.sha256(data).hexdigest()
        (dest / 'sources' / str(path).replace('/', '__')).write_bytes(data)
    def save():
        temp = dest / 'manifest.tmp'
        temp.write_text(json.dumps(manifest, indent=2) + '\n')
        temp.replace(dest / 'manifest.json')

    def run(name, cmd, category='check', expected=(0,), env_extra=None, **details):
        env = os.environ.copy()
        env.update(env_extra or {})
        record = dict(name=name, command=cmd, category=category, expected_exits=list(expected),
                      environment_overrides=env_extra or {}, started_utc=utc(), status='running',
                      stdout=name + '.stdout', stderr=name + '.stderr', **details)
        if category == 'timing':
            record['binary_sha256'] = hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()
        manifest['commands'].append(record)
        save()
        start = time.monotonic()
        with (dest / record['stdout']).open('w') as out, (dest / record['stderr']).open('w') as err:
            proc = subprocess.Popen(cmd, stdout=out, stderr=err, env=env)
            record['pid'] = proc.pid
            save()
            rc = proc.wait()
        record.update(exit_code=rc, status='finished', finished_utc=utc(),
                      elapsed_seconds=time.monotonic() - start)
        if rc not in expected:
            manifest['hard_failures'].append(name)
        elif category == 'numerical_gate' and rc:
            manifest['numerical_failures'].append(name)
        save()
        print(name, 'exit', rc, flush=True)
        return rc

    def compile_c(name, source, flags):
        binary = str(build / name)
        if run(name + '-build', compiler + common + flags + modern +
               ['src/thinmatmul.c', source] + libs + ['-o', binary]):
            return None
        manifest['binary_sha256'][binary] = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
        save()
        return binary

    def metadata(suffix):
        if darwin:
            for name, cmd in [('thermal', ['pmset', '-g', 'therm']),
                              ('power', ['pmset', '-g', 'batt']), ('vm', ['vm_stat'])]:
                run(name + '-' + suffix, cmd, 'metadata', tuple(range(256)))

    save()
    run('compiler', compiler + ['--version'])
    run('arch', ['uname', '-sm'])
    if darwin:
        run('os', ['sw_vers'])
        run('sdk', ['xcrun', '--show-sdk-version'])
    metadata('before')
    if stage == 'validate':
        variants = [
            ('O3', ['-O3'], {}), ('O2', ['-O2'], {}), ('Os', ['-Os'], {}),
            ('contract-off', ['-O3', '-ffp-contract=off'], {}),
            ('fallback', ['-O3', '-DTM_DISABLE_NEON'], {}),
            ('asan', ['-O1', '-g', '-fsanitize=address', '-fno-omit-frame-pointer'],
             {'ASAN_OPTIONS': 'halt_on_error=1:exitcode=86'}),
            ('ubsan', ['-O1', '-g', '-fsanitize=undefined', '-fno-sanitize-recover=all',
                       '-fno-omit-frame-pointer'], {'UBSAN_OPTIONS': 'halt_on_error=1:exitcode=86:print_stacktrace=1'}),
        ]
        for variant, flags, env in variants:
            binary = compile_c('test-' + variant, 'tests/test.c', flags)
            if not binary:
                continue
            if run(variant + '-test', [binary, '--csv', str(dest / (variant + '.csv'))], env_extra=env):
                continue
            with (dest / (variant + '.csv')).open() as f:
                rows = list(csv.DictReader(f))
            paper = {'paper2', 'paper2_scratch', 'paper2_plan', 'paper2_plan_neon'}
            if any(r['numerical_gate'] != 'PASS' and r['backend'] not in paper for r in rows):
                manifest['hard_failures'].append(variant + '-conventional-numerics')
            run(variant + '-strict', [binary, '--strict-numerics'], 'numerical_gate', (0, 1), env)
            for repro in ('repro_paper2', 'repro_packed'):
                binary = compile_c(repro + '-' + variant, 'tests/' + repro + '.c', flags)
                if binary:
                    run(repro + '-' + variant, [binary, '--strict'], 'numerical_gate', (0, 1), env)
            obj = str(build / ('allocation-' + variant + '.o'))
            if not run(variant + '-allocation-object', compiler + common + flags + modern +
                       ['-Dmalloc=tm_test_malloc', '-c', 'src/thinmatmul.c', '-o', obj]):
                binary = str(build / ('allocation-' + variant))
                if not run(variant + '-allocation-build', compiler + common + flags + modern +
                           [obj, 'tests/test_allocation.c'] + libs + ['-o', binary]):
                    run(variant + '-allocation', [binary], env_extra=env)
            if variant in ('O3', 'O2', 'Os'):
                run(variant + '-assembly', compiler + common + flags + modern +
                    ['-S', 'src/thinmatmul.c', '-o', str(dest / (variant + '.s'))])
            binary = compile_c('cpu-' + variant, 'bench/cpu_bench.c', flags)
            if binary:
                for n, k in ((14, 14), (17, 9), (770, 770)):
                    label = f'{variant}-validate-{n}-{k}'
                    run(label, [binary, str(n), str(k), '31', '123', '1', str(dest / label), '--validate-only'], env_extra=env)
                if variant in ('asan', 'ubsan'):
                    for n in (8, 14):
                        label = f'{variant}-instrumented-{n}'
                        run(label, [binary, str(n), str(n), '31', '123', '2', str(dest / label)],
                            'instrumented_flow_not_performance', env_extra=env)
        run('mlx-cpu-tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_mlx_baseline.py', '-v'])
    elif stage == 'replicate':
        binary = compile_c('cpu-O3', 'bench/cpu_bench.c', ['-O3'])
        if binary:
            cases = [(n, n, 1) for n in (766, 768, 770, 4094, 4096, 4098)]
            cases += [(768, 768, 64), (4096, 4096, 4), (767, 769, 1), (768, 512, 1)]
            schedule = []
            rng = random.Random(20261218)
            for repeat in range(1, 4):
                shuffled = cases.copy()
                rng.shuffle(shuffled)
                for n, k, pool in shuffled:
                    schedule.append(dict(name=f'R{repeat}-N{n}-K{k}-P{pool}-S123', repeat=repeat,
                                         N=n, K=k, pool=pool, seed=123, trials=135 if pool == 64 else 81,
                                         cohort='primary'))
            for seed in (42, 2654435769):
                for n in (768, 4096):
                    schedule.append(dict(name=f'seed-N{n}-K{n}-P1-S{seed}', repeat=1,
                                         N=n, K=n, pool=1, seed=seed, trials=81, cohort='seed_challenge'))
            manifest['planned_runs'] = schedule
            save()
            last_round = 0
            for case in schedule:
                if case['cohort'] == 'primary' and case['repeat'] != last_round:
                    last_round = case['repeat']
                    metadata('round-' + str(last_round))
                cmd = [binary, str(case['N']), str(case['K']), str(case['trials']),
                       str(case['seed']), str(case['pool']), str(dest / case['name'])]
                run(case['name'], cmd, 'timing', case=case)
    for name, cmd in [('make-test', ['make', '-B', 'test']), ('make-all', ['make', '-B', 'all']),
                      ('smoke', ['./build/bench', '768', '2', '31']),
                      ('matched-cpu', ['./build/cpu_bench', '768', '768', '31', '123', '1', str(dest / 'matched-cpu')])]:
        if run(name, cmd, 'matched_smoke_not_replication'):
            break
    metadata('after')
    manifest['finished_utc'] = utc()
    manifest['sources_unchanged_during_run'] = all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in manifest['source_sha256'].items())
    if not manifest['sources_unchanged_during_run']:
        manifest['hard_failures'].append('sources-changed-during-run')
    save()
    print('Hard failures:', manifest['hard_failures'])
    print('Numerical failures:', manifest['numerical_failures'])
    return bool(manifest['hard_failures'] or manifest['numerical_failures'])


if __name__ == '__main__':
    sys.exit(main())
