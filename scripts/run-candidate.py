#!/usr/bin/env python3
"""Sequential phase-4 packed CPU fallback experiment; standard library only, no installs/network.

Usage: python3 scripts/run-candidate.py DEST [validate|sweep]
DEST must not exist. Source snapshots, command logs and manifest are incremental.
Exit 1 retains known paper2 numerical failures; hard failures are separate.
"""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if len(sys.argv) not in (2, 3):
    sys.exit(__doc__)
dest = Path(sys.argv[1]).absolute()
stage = sys.argv[2] if len(sys.argv) == 3 else 'validate'
if stage not in ('validate', 'sweep'):
    sys.exit(__doc__)
dest.mkdir(mode=0o700, parents=True, exist_ok=False)
build = dest / 'bin'
build.mkdir()
compiler = shlex.split(os.environ.get('CC', 'cc'))
darwin = platform.system() == 'Darwin'
common = ['-std=c11', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-Iinclude']
modern = ['-DACCELERATE_NEW_LAPACK'] if darwin else []
libs = ['-lm'] + (['-framework', 'Accelerate'] if darwin else [])
sources = ['src/thinmatmul.c', 'include/thinmatmul.h', 'tests/test.c',
           'tests/test_allocation.c', 'tests/repro_paper2.c', 'tests/repro_packed.c', 'Makefile',
           'bench/bench.c', 'bench/cpu_bench.c', 'scripts/run-candidate.py', 'scripts/analyze-cpu.py']
manifest = {
    'phase': 4, 'stage': stage,
    'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'commands': [], 'source_sha256': {}, 'hard_failures': [], 'numerical_failures': [],
    'paper_pin': 'e922bf6c181bb0025560e58036aafc817cf1a327',
    'paper_identity': 'Section 2 Example 2.1 (prop:two); Joint.forward_eval/backward_eval, Block.decode_eval, TwoColumns.correct',
    'seed': 123, 'test_seeds': [42, 123, 2654435769],
    'notes': [
        'CPU fallback: native Metal probe returns no device; no GPU/MPS result or inference claim.',
        'Candidate is tm_paper_plan_execute_neon: same Example 2.1, four-row NEON panel, FP32 lane reductions, scalar tails.',
        'Known numerical failures investigated before timing in phase-4/initial-numerical-analysis.json and repro-packed.csv.',
        'Timings describe ordinary random inputs that pass FP64 validation; general FP32 numerical gate remains failed.',
        'Independent clean compilations into variant-specific binaries; no object reuse across flags.',
        'No fast-math. NEON explicitly uses FP32 FMA and lane reductions; portable fused2 preserves source order.',
        'Five warmups per backend per pool member, balanced cyclic positions with shuffled base order; no samples dropped.',
        'Validation before timing; paper2 known stress failures block promotion even when random benchmark data pass.',
        'No pinning, frequency or thermal control; phase-1 sysctl/pmset failures retained; no elevation requested.',
        'Native C layout W[N,K], X[K,2], Y[N,2]; no activation conversion; caller-layout conversion not measured.',
        'Plan creation includes malloc, packing and marginal calculation; separate byte counts, combined setup time.',
        'Process RSS includes all controls, plans and validation; Accelerate internal allocation sizes unknown.',
        'Paired ratios are descriptive, with within-process bootstrap; compiler variants are separate processes.',
    ],
}
(dest / 'sources').mkdir()
for source in sources:
    data = Path(source).read_bytes()
    manifest['source_sha256'][source] = hashlib.sha256(data).hexdigest()
    (dest / 'sources' / source.replace('/', '__')).write_bytes(data)


def save():
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def run(name, cmd, environment=None, category='check', expected=(0,)):
    env = os.environ.copy()
    env.update(environment or {})
    record = dict(name=name, command=cmd, environment_overrides=environment or {},
                  category=category, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  stdout=name + '.stdout', stderr=name + '.stderr', status='running')
    manifest['commands'].append(record)
    save()
    with (dest / record['stdout']).open('w') as out, (dest / record['stderr']).open('w') as err:
        result = subprocess.run(cmd, stdout=out, stderr=err, env=env)
    record.update(exit_code=result.returncode, status='finished')
    if result.returncode not in expected:
        manifest['hard_failures'].append(name)
    elif category == 'numerical_gate' and result.returncode:
        manifest['numerical_failures'].append(name)
    save()
    print(name, 'exit', result.returncode, flush=True)
    return result.returncode


save()
run('compiler', compiler + ['--version'])
run('arch', ['uname', '-sm'])
if darwin:
    run('os', ['sw_vers'])
    run('sdk', ['xcrun', '--show-sdk-version'])
    run('thermal-before', ['pmset', '-g', 'therm'], category='metadata', expected=tuple(range(256)))
    run('power-before', ['pmset', '-g', 'batt'], category='metadata', expected=tuple(range(256)))
    run('vm-before', ['vm_stat'], category='metadata', expected=tuple(range(256)))
variants = [
    ('O3', ['-O3'] + modern, {}),
    ('O2', ['-O2'] + modern, {}),
    ('Os', ['-Os'] + modern, {}),
]
if stage == 'validate':
    variants += [
        ('O3-contract-off', ['-O3', '-ffp-contract=off'] + modern, {}),
        ('O3-neon-fallback', ['-O3', '-DTM_DISABLE_NEON'] + modern, {}),
        ('asan', ['-O1', '-g', '-fsanitize=address', '-fno-omit-frame-pointer'] + modern,
         {'ASAN_OPTIONS': 'halt_on_error=1:exitcode=86'}),
        ('ubsan', ['-O1', '-g', '-fsanitize=undefined', '-fno-sanitize-recover=all',
                   '-fno-omit-frame-pointer'] + modern, {'UBSAN_OPTIONS': 'halt_on_error=1:exitcode=86:print_stacktrace=1'}),
    ]
for variant, flags, env in variants:
    flags = common + flags
    binary = str(build / ('test-' + variant))
    if run(variant + '-test-build', compiler + flags + ['src/thinmatmul.c', 'tests/test.c'] + libs + ['-o', binary]):
        continue
    rc = run(variant + '-test', [binary, '--csv', str(dest / (variant + '.csv'))], env)
    if rc:
        continue
    rows = list(csv.DictReader((dest / (variant + '.csv')).open()))
    unexpected = [r for r in rows if r['numerical_gate'] != 'PASS' and r['backend'] not in ('paper2', 'paper2_scratch', 'paper2_plan', 'paper2_plan_neon')]
    if unexpected:
        manifest['hard_failures'].append(variant + '-conventional-numerics')
        save()
        continue
    run(variant + '-strict', [binary, '--strict-numerics'], env, 'numerical_gate', (0, 1))
    if stage == 'validate':
        repro = str(build / ('repro-' + variant))
        if not run(variant + '-repro-build', compiler + flags + ['src/thinmatmul.c', 'tests/repro_paper2.c'] + libs + ['-o', repro]):
            run(variant + '-repro', [repro, '--strict'], env, 'numerical_gate', (0, 1))
        packed_repro = str(build / ('repro-packed-' + variant))
        if not run(variant + '-packed-repro-build', compiler + flags + ['src/thinmatmul.c', 'tests/repro_packed.c'] + libs + ['-o', packed_repro]):
            run(variant + '-packed-repro', [packed_repro, '--strict'], env, 'numerical_gate', (0, 1))
        obj = str(build / ('allocation-' + variant + '.o'))
        if not run(variant + '-allocation-object', compiler + flags + ['-Dmalloc=tm_test_malloc', '-c', 'src/thinmatmul.c', '-o', obj]):
            allocation = str(build / ('allocation-' + variant))
            if not run(variant + '-allocation-build', compiler + flags + [obj, 'tests/test_allocation.c'] + libs + ['-o', allocation]):
                run(variant + '-allocation', [allocation], env)
    if variant in ('O3', 'O2', 'Os'):
        run(variant + '-assembly', compiler + flags + ['-S', 'src/thinmatmul.c', '-o', str(dest / (variant + '.s'))])
    bench = str(build / ('cpu-' + variant))
    if run(variant + '-bench-build', compiler + flags + ['src/thinmatmul.c', 'bench/cpu_bench.c'] + libs + ['-o', bench]):
        continue
    if stage == 'validate':
        for n, k, pool in [(14, 14, 2), (17, 9, 1), (768, 768, 1)]:
            label = f'{variant}-validate-{n}-{k}'
            run(label, [bench, str(n), str(k), '31', '123', str(pool), str(dest / label), '--validate-only'], env)
        run(variant + '-reject-shape', [bench, '0', '8', '31', '123', '1', str(dest / 'invalid')], env, expected=(2,))
        run(variant + '-reject-memory', [bench, '32768', '32768', '31', '123', '128', str(dest / 'invalid')], env, expected=(2,))
    else:
        # Phase 4 exploration only. Independent fresh-process confirmation is
        # left to the separately requested phase 5.
        shapes = [(s, s, 1, 63) for s in (8, 14, 64, 126, 384, 768, 1536, 4096)]
        shapes += [(767, 769, 1, 63), (768, 512, 1, 63),
                   (768, 768, 64, 127), (4096, 4096, 4, 63)]
        for n, k, pool, reps in shapes:
            label = f'{variant}-N{n}-K{k}-P{pool}'
            run(label, [bench, str(n), str(k), str(reps), '123', str(pool), str(dest / label)], env, 'timing')
if darwin:
    run('thermal-after', ['pmset', '-g', 'therm'], category='metadata', expected=tuple(range(256)))
    run('vm-after', ['vm_stat'], category='metadata', expected=tuple(range(256)))
run('final-make-test', ['make', '-B', 'test'])
if not run('final-make-all', ['make', '-B', 'all']):
    run('final-smoke', ['./build/bench', '768', '2', '31'], category='smoke_only')
manifest['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
manifest['sources_unchanged_during_run'] = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in manifest['source_sha256'].items())
if not manifest['sources_unchanged_during_run']:
    manifest['hard_failures'].append('sources-changed-during-run')
save()
print('Hard failures:', manifest['hard_failures'])
print('Numerical failures:', manifest['numerical_failures'])
sys.exit(bool(manifest['hard_failures'] or manifest['numerical_failures']))
