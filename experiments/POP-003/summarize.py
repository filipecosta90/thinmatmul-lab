"""Verify the three GPU sweeps and export a fixed set of public columns."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'bench'), str(ROOT / 'scripts')]
try:
    import mlx_baseline as lab
    from evidence import bounded, read_json
finally:
    del sys.path[:2]

OPTIONS = {
    'default': [],
    'extra': ['--max-bytes', '3221225472', '--dtypes', 'float32', '--shapes',
              '5120x17408', '--cache-modes', 'rotating', '--backends', 'dense'],
    'off': ['--max-bytes', '3221225472', '--dtypes', 'float32'],
}


def check(condition):
    if not condition:
        raise ValueError('incomplete or inconsistent GPU evidence')


def records(path):
    with bounded(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def verify_samples(case, row, samples):
    if row['status'] != 'measured':
        check(not samples and row['status'] in ('validation_failed', 'skipped'))
        return None
    check(sorted(s['trial'] for s in samples) == list(range(31)))
    count = 1 if case.mode == 'single' else 8
    times = []
    for sample in samples:
        check(all(sample[key] == value for key, value in case.record().items()))
        check(sample['status'] == 'ok' and sample['finite'] is True and sample['nonzero'] is True)
        t = sample['seconds_per_projection']
        check(sample['projections'] == count and math.isfinite(t) and t > 0
              and t == sample['wall_seconds']/count)
        times.append(t)
    stats = lab.summarize(times)
    check(all(row[k] == v for k,v in stats.items()))
    return stats['median_seconds_per_projection'] * 1e6


def verify_validation(work, args, cases):
    expected = {}
    for dtype in args.dtypes:
        for backend in args.backends:
            sizes = dict(zeros=2, integers=8, random=4, cancellation=2, scales=2)
            sizes['dense_tail' if backend == 'dense' else 'hand_packed_dyadic'] = 2
            for name, count in sizes.items():
                expected[f'fixture/{dtype}/{backend}/{name}'] = (dtype, count)
    groups = {c.group:c for c in cases}
    for group, case in groups.items():
        plan = lab.memory_plan(case,args)
        if plan['status'] == 'ready':
            for m in args.rows:
                for i in range(args.steps):
                    expected[f'inputs/{group}/M{m}/input{i}'] = (case.dtype, m)
            for member in range(plan['pool_count']):
                for direction in range(1 + plan['reverse_weights']):
                    expected[f'pool/{group}/{member}/{direction}'] = (case.dtype, max(args.rows))
    pool = defaultdict(list)
    seen = set()
    for r in records(work/'validation.jsonl'):
        label = r['label']
        if label == 'dense_tail' and r['status'] == 'skipped' and r['backend'] == 'int4':
            continue
        if label.startswith('quantization_only/'):
            check(r['status'] == 'informational' and r['gate'] is False)
            continue
        check(label in expected and (label,r['row']) not in seen)
        seen.add((label,r['row']))
        dtype, count = expected[label]
        tol = lab.TOLERANCES[dtype]
        check(r['dtype'] == dtype and r['gate'] is True and r['normalized_tolerance'] == tol)
        check(not r['nonfinite'] and not r['reference_nonfinite'] and 0 <= r['row'] < count)
        norm, zero = r['normalized_error'], r['zero_reference_max_abs_error']
        check(math.isfinite(norm) and math.isfinite(zero) and norm >= 0 and zero >= 0)
        passed = norm <= tol and zero <= tol and (not r['exact_required'] or r['max_abs_error'] == 0)
        check(r['status'] == ('pass' if passed else 'fail'))
        if label.startswith('pool/'):
            group = label.split('/')[1]
            pool[group].append(r)
        else:
            check(passed)
    for group, checks in pool.items():
        if any(r['status'] == 'fail' for r in checks):
            for m in args.rows:
                for i in range(args.steps):
                    expected.pop(f'inputs/{group}/M{m}/input{i}', None)
    check(seen == {(label,j) for label,(_,count) in expected.items() for j in range(count)})
    return pool


def sweep(root, name):
    work = root/name
    args = lab.parse_args(['--output', str(work), *OPTIONS[name]])
    cases = lab.build_cases(args)
    manifest = read_json(work/'manifest.json')
    check(manifest['sources_unchanged'] is True and manifest['metal_probe_passed'] is True)
    check(manifest['status'] in ('complete','failed','partial') and manifest['finished_utc'])
    check(all(manifest['packages'][key] == '0.32.5' for key in ('mlx', 'mlx-metal')))
    for src in ('bench/mlx_baseline.py', 'bench/mlx_oracle.c'):
        check(manifest['source_sha256'][src] == lab.sha(ROOT/src))
    for k,v in vars(args).items():
        if k != 'output':
            check(manifest['options'][k] == json.loads(json.dumps(v)))
    rows = list(records(work/'cases.jsonl'))
    check(rows == manifest['cases'] and len(rows) == len(cases))
    by_key = {r['case_id']:r for r in rows}
    check(set(by_key) == {c.key for c in cases})
    samples = defaultdict(list)
    if (work/'samples.jsonl').exists():
        for sample in records(work/'samples.jsonl'):
            check(sample['case_id'] in by_key)
            samples[sample['case_id']].append(sample)
    pool = verify_validation(work, args, cases)
    for case in cases:
        row = by_key[case.key]
        check(all(row[key] == value for key, value in case.record().items()))
        median = verify_samples(case, row, samples[case.key])
        plan = lab.memory_plan(case,args)
        checks = pool[str(case.group)]
        if plan['status'] == 'ready':
            check(len(checks) == 8*plan['pool_count']*(1 + plan['reverse_weights']))
            errors = [r['normalized_error'] for r in checks]
            check(all(math.isfinite(e) and e >= 0 for e in errors))
            failed = any(r['status'] == 'fail' for r in checks)
            check(row['status'] == ('validation_failed' if failed else 'measured'))
        else:
            check(not checks and row['status'] == 'skipped')
        yield dict(run=name, K=case.k, N=case.n, dtype=case.dtype, backend=case.backend,
                   cache=case.cache, M=case.m, mode=case.mode, status=row['status'],
                   group_pool_max_normalized=max(errors) if checks else None,
                   samples=len(samples[case.key]), median_us_per_projection=median)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = [r for name in OPTIONS for r in sweep(args.root, name)]
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
