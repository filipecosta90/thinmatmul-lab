#!/usr/bin/env python3
"""Analyze complete phase-2 paired runs; no outlier filtering or dependencies.

Usage: python3 scripts/analyze-cpu.py RUN_DIRECTORY [BOOTSTRAPS=2000]
Writes summary.csv and analysis.json in the run directory. Ratios >1 mean slower.
Intervals resample trial pairs, conditional on one process and selected control;
not tail estimates, cross-process confidence intervals, or promotion decisions.
"""
import collections
import csv
import hashlib
from evidence import label as safe_label, limits, read_csv, read_json, write_json
import math
from pathlib import Path
import random
import statistics
import sys

if len(sys.argv) not in (2, 3):
    sys.exit(__doc__)
root = Path(sys.argv[1])
resamples = int(sys.argv[2]) if len(sys.argv) == 3 else 2000
if not 100 <= resamples <= 10000:
    sys.exit('use 100 to 10000 bootstrap resamples')
manifest = read_json(root / 'manifest.json')
if 'finished_utc' not in manifest or manifest['hard_failures']:
    sys.exit('require a finished run without hard failures')
conventional = {'loop', 'fused2', 'neon2', 'accelerate_sgemm', 'accelerate_gemv2'}
summary = []
runs = []
plans = {'paper2_plan', 'paper2_plan_neon'}


def interval(values, rng):
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(resamples))
    return [medians[int(.025 * resamples)], medians[min(resamples-1, math.ceil(.975 * resamples)-1)]]


for command in manifest['commands']:
    if command['category'] != 'timing':
        continue
    if command['exit_code']:
        sys.exit('timing command failed: ' + command['name'])
    label = safe_label(command['name'])
    prefix = root / label
    meta = read_json(prefix.with_suffix('.metadata.json'))
    limits(meta['N'], meta['K'], meta['pool_count'], meta['trials'], resamples)
    if type(meta['backend_count']) is not int or not 1 <= meta['backend_count'] <= 9 or len(runs)>=128:
        sys.exit('unexpected count')
    data = read_csv(prefix.with_suffix('.samples.csv'))
    checks = read_csv(prefix.with_suffix('.validation.csv'))
    setup = read_csv(prefix.with_suffix('.setup.csv'))
    if len(data) != meta['trials'] * meta['backend_count'] or any(r['status'] != 'PASS' for r in data + checks):
        sys.exit('incomplete/failed data: ' + label)
    times = collections.defaultdict(dict)
    positions = collections.defaultdict(lambda: collections.defaultdict(list))
    trials = collections.defaultdict(list)
    for r in data:
        trial, backend = int(r['trial']), r['backend']
        if trial in times[backend]:
            sys.exit('duplicate trial: ' + label)
        seconds = float(r['wall_seconds'])
        if not math.isfinite(seconds) or seconds <= 0:
            sys.exit('invalid time: ' + label)
        if (int(r['N']), int(r['K']), int(r['M'])) != (meta['N'], meta['K'], meta['M']) or            (r['dtype'], r['accumulation']) != ('fp32', 'fp32'):
            sys.exit('unequal workload: ' + label)
        if 'calls_per_sample' in meta:
            calls = int(r['calls_per_sample'])
            elapsed = float(r['timed_region_seconds'])
            if calls != meta['calls_per_sample'] or not math.isfinite(elapsed) or elapsed <= 0 or                not math.isclose(seconds, elapsed/calls, rel_tol=1e-12):
                sys.exit('invalid repeated-call sample: ' + label)
        trials[trial].append(r)
        times[backend][trial] = seconds
        positions[backend][r['order']].append(seconds)
    if len(times) != meta['backend_count'] or not times.keys() <= conventional | plans | {'paper2_alloc', 'paper2_scratch'}:
        sys.exit('unknown or missing backend')
    expected = {(b,p,j) for b in times for p in range(meta['pool_count']) for j in range(2)}
    if (len(checks) != len(expected) or
            {(r['backend'],int(r['pool_index']),int(r['column'])) for r in checks} != expected or
            any(int(r['nonfinite']) or not 0 <= float(r['max_abs_product_normalized_error']) <= 1e-5 for r in checks)):
        sys.exit('incomplete or failed validation')
    for backend in times:
        if set(times[backend]) != set(range(meta['trials'])):
            sys.exit('unpaired trials: ' + label)
        if 'balanced cyclic' in meta['order']:
            counts = [len(positions[backend][str(p)]) for p in range(meta['backend_count'])]
            if max(counts) - min(counts) > 1:
                sys.exit('unbalanced positions: ' + label)
    for trial in range(meta['trials']):
        group = trials[trial]
        if {int(r['order']) for r in group} != set(range(meta['backend_count'])) or \
           {int(r['pool_index']) for r in group} != {trial % meta['pool_count']}:
            sys.exit('invalid order/pool pairing: ' + label)
    medians = {b: statistics.median(v.values()) for b, v in times.items()}
    best = min(conventional.intersection(medians), key=medians.get)
    setup_initial = statistics.median(float(r['plan_create_seconds']) for r in setup)
    repeat_path = prefix.with_suffix('.setup-repeat.csv')
    repeats = read_csv(repeat_path) if repeat_path.exists() else []
    if (type(meta['process_peak_rss_bytes']) is not int or meta['process_peak_rss_bytes'] < 0 or
            len(setup) != meta['pool_count'] or
            {int(r['pool_index']) for r in setup} != set(range(meta['pool_count'])) or
            any((int(r['N']), int(r['K']), int(r['M'])) != (meta['N'],meta['K'],2)
                for r in checks + setup + repeats)):
        sys.exit('invalid metadata or shape: ' + label)
    if (len(repeats) != meta.get('setup_repeats', 0) or
                    {int(r['trial']) for r in repeats} != set(range(len(repeats)))):
        sys.exit('incomplete setup repeats: ' + label)
    setup_median = statistics.median(float(r['plan_create_seconds']) for r in repeats) if repeats else setup_initial
    run = dict(run=label, metadata=meta, fastest_conventional=best,
               median_seconds=medians, setup_median_seconds=setup_median,
               setup_initial_median_seconds=setup_initial,
               setup_repeats=len(repeats),
               setup_estimator='allocator-reuse create median' if repeats else 'initial create median',
               source_hash=manifest['source_sha256']['src/thinmatmul.c'],
               position_counts={b: {p: len(v) for p, v in pos.items()} for b, pos in positions.items()},
               position_median_seconds={b: {p: statistics.median(v) for p, v in pos.items()} for b, pos in positions.items()},
               numerical_metrics={})
    rng = random.Random(0x71a1 ^ int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], 'big'))
    for b in times:
        ratios = [times[b][t]/times[best][t] for t in range(meta['trials'])]
        lo, hi = interval(ratios, rng)
        checked = [r for r in checks if r['backend'] == b]
        metrics = dict(max_abs_error=max(float(r['max_abs_error']) for r in checked),
                       max_relative_l2=max(float(r['relative_l2']) for r in checked),
                       max_abs_product_normalized_error=max(float(r['max_abs_product_normalized_error']) for r in checked),
                       min_top5_recall=min(float(r['top5_recall']) for r in checked))
        run['numerical_metrics'][b] = metrics
        row = dict(run=label, N=meta['N'], K=meta['K'], M=2, pool=meta['pool_count'],
                   backend=b, samples=meta['trials'], calls_per_sample=meta.get('calls_per_sample', 1), median_us=medians[b]*1e6,
                   fastest_conventional=best, baseline_median_us=medians[best]*1e6,
                   paired_slowdown=statistics.median(ratios), ci95_low=lo, ci95_high=hi,
                   setup_us=setup_median*1e6 if b in plans else 0,
                   plan_bytes=meta['plan_pool_bytes']//meta['pool_count'] if b in plans else 0,
                   process_peak_rss_bytes=meta['process_peak_rss_bytes'], **metrics)
        summary.append(row)
    for candidate in sorted(plans.intersection(times)):
        break_even = {}
        for control in (best, 'paper2_alloc', 'paper2_scratch'):
            savings = [times[control][t]-times[candidate][t] for t in range(meta['trials'])]
            saving = statistics.median(savings)
            break_even[control] = dict(median_paired_saving_seconds=saving,
                                      saving_ci95=interval(savings, rng),
                                      first_profitable_reuse=math.floor(setup_median/saving)+1 if saving > 0 else None,
                                      initial_create_first_profitable_reuse=math.floor(setup_initial/saving)+1 if saving > 0 else None,
                                      interpretation='calculated from measured medians; not observed end-to-end reuse latency')
        run['plan_break_even' if candidate == 'paper2_plan' else 'plan_neon_break_even'] = break_even
    if 'paper2_plan' in times:
        alloc_ratios = [times['paper2_scratch'][t]/times['paper2_alloc'][t] for t in range(meta['trials'])]
        run['scratch_vs_alloc'] = dict(paired_ratio=statistics.median(alloc_ratios), ci95=interval(alloc_ratios, rng))
    if plans.issubset(times):
        ratios = [times['paper2_plan_neon'][t]/times['paper2_plan'][t] for t in range(meta['trials'])]
        run['plan_neon_vs_plan'] = dict(paired_ratio=statistics.median(ratios), ci95=interval(ratios, rng),
                                       incremental_setup_bytes=0, incremental_setup_seconds=0,
                                       scope='both executors use the identical already-created plan')
    if repeats:
        run['setup_repeat_ci95'] = interval([float(r['plan_create_seconds']) for r in repeats], rng)
    runs.append(run)
if not summary:
    sys.exit('no timing rows found')
with (root / 'summary.csv').open('x', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)
write_json(root / 'analysis.json', {
    'bootstrap_resamples': resamples, 'bootstrap': 'seeded percentile interval for median of paired ratios',
    'scope': 'within-process descriptive intervals; baseline selected by median in this run; no outliers removed',
    'runs': runs,
})
print('Analyzed', len(runs), 'processes;', sum(r['metadata']['trials']*r['metadata']['backend_count'] for r in runs), 'raw samples')
for r in runs:
    if r['metadata']['N'] in (768, 4096, 17408):
        plan = r['median_seconds'].get('paper2_plan')
        print(r['run'], r['fastest_conventional'], round(r['median_seconds'][r['fastest_conventional']]*1e6, 3), 'us;',
              'plan', round(plan*1e6, 3) if plan else 'unsupported', 'us')
