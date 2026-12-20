#!/usr/bin/env python3
"""Independent phase-5 data audit and process-level summary (standard library).

Usage: python3 scripts/analyze-replication.py RUN_DIRECTORY [RESAMPLES=2000]
Audits raw evidence without importing analyze-cpu.py. Writes replication.json
and replication.csv. Optional existing summary.csv is cross-checked, not trusted.
Intervals resample whole balanced-order cycles; three process medians are shown
as a range, not an asserted population confidence interval. No outlier removal.
"""
import collections
import csv
import hashlib
from evidence import bounded, label as safe_label, limits, read_csv, read_json, write_json
import math
from pathlib import Path
import random
import statistics
import sys

CONTROLS = {'loop', 'fused2', 'neon2', 'accelerate_sgemm', 'accelerate_gemv2'}
CANDIDATE = 'paper2_plan_neon'
PAPER = {'paper2_alloc', 'paper2_scratch', 'paper2_plan', CANDIDATE}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, name, positive=False):
    result = float(value)
    require(math.isfinite(result) and (result > 0 if positive else result >= 0), 'invalid ' + name)
    return result


def cycle_interval(values, cycle, seed, resamples):
    require(len(values) % cycle == 0, 'incomplete balanced cycle')
    blocks = [values[i:i + cycle] for i in range(0, len(values), cycle)]
    rng = random.Random(seed)
    medians = sorted(statistics.median(v for block in rng.choices(blocks, k=len(blocks)) for v in block)
                     for _ in range(resamples))
    return [medians[int(.025 * resamples)], medians[math.ceil(.975 * resamples) - 1]]


def audit_run(root, command, resamples=2000):
    label, case = safe_label(command['name']), command['case']
    require(command['status'] == 'finished' and command['exit_code'] == 0, label + ': failed command')
    require(command['elapsed_seconds'] > 0 and command['pid'] > 0, label + ': missing process evidence')
    meta = read_json(root / (label + '.metadata.json'))
    samples = read_csv(root / (label + '.samples.csv'))
    validation = read_csv(root / (label + '.validation.csv'))
    setup = read_csv(root / (label + '.setup.csv'))
    repeats = read_csv(root / (label + '.setup-repeat.csv'))
    n, k, pool, trials = case['N'], case['K'], case['pool'], case['trials']
    limits(n, k, pool, trials, resamples)
    require(command['command'][1:6] == list(map(str, (n, k, trials, case['seed'], pool))), label + ': command/case mismatch')
    require((meta['N'], meta['K'], meta['M'], meta['seed'], meta['pool_count'], meta['trials']) ==
            (n, k, 2, case['seed'], pool, trials), label + ': command/metadata mismatch')
    require(meta['warmups_per_backend_per_pool_member'] == 5, label + ': warmups mismatch')
    require(meta['paper_supported'] == (n == k and n >= 2 and n % 2 == 0), label + ': unsupported shape mislabeled')
    backends = {'loop', 'fused2'}
    if meta['neon_compiled']:
        backends.add('neon2')
    if meta['accelerate_interface'] != 'unavailable':
        backends |= {'accelerate_sgemm', 'accelerate_gemv2'}
    if meta['paper_supported']:
        backends |= PAPER - ({CANDIDATE} if not meta['neon_compiled'] else set())
    require(meta['backend_count'] == len(backends), label + ': backend count')
    require(len(samples) == trials * len(backends), label + ': incomplete samples')
    times, orders = {b: {} for b in backends}, {b: {} for b in backends}
    for row in samples:
        b, trial = row['backend'], int(row['trial'])
        require(b in backends and 0 <= trial < trials and trial not in times[b], label + ': duplicate/unknown sample')
        require((int(row['N']), int(row['K']), int(row['M'])) == (n, k, 2), label + ': unequal shape')
        require((row['dtype'], row['accumulation'], row['status']) == ('fp32', 'fp32', 'PASS'), label + ': precision/status')
        require(int(row['pool_index']) == trial % pool, label + ': unpaired pool')
        require(row['cache_mode'] == ('reused_weights' if pool == 1 else 'rotating_pool'), label + ': cache label')
        calls = 128 if n * k < 256 else 1
        require(int(row['calls_per_sample']) == meta['calls_per_sample'] == calls, label + ': unequal call count')
        seconds = finite(row['wall_seconds'], 'duration', True)
        region = finite(row['timed_region_seconds'], 'region duration', True)
        require(math.isclose(seconds * calls, region, rel_tol=1e-12), label + ': normalization')
        require(int(row['weight_bytes']) == n * k * 4, label + ': weight bytes')
        require(int(row['plan_total_bytes']) == (meta['plan_pool_bytes'] // pool if b in ('paper2_plan', CANDIDATE) else 0), label + ': plan bytes')
        require(int(row['scratch_bytes']) == (meta['scratch_bytes'] if b in PAPER else 0), label + ': scratch bytes')
        times[b][trial], orders[b][trial] = seconds, int(row['order'])
    for trial in range(trials):
        require({orders[b].get(trial) for b in backends} == set(range(len(backends))), label + ': order permutation')
    for b in backends:
        counts = collections.Counter(orders[b].values())
        require(set(times[b]) == set(range(trials)), label + ': missing pair')
        require(max(counts.values()) - min(counts.values()) <= 1, label + ': unbalanced order')
        for start in range(0, trials, len(backends)):
            end = min(start + len(backends), trials)
            require(len({orders[b].get(t) for t in range(start, end)}) == end - start,
                    label + ': repeated position within cycle')
    # Completeness matters: all pool members and both output columns must pass.
    expected_checks = {(b, p, j) for b in backends for p in range(pool) for j in range(2)}
    observed_checks = set()
    numerical = {b: [] for b in backends}
    for row in validation:
        key = row['backend'], int(row['pool_index']), int(row['column'])
        require(key in expected_checks and key not in observed_checks, label + ': invalid validation coverage')
        observed_checks.add(key)
        require((int(row['N']), int(row['K']), int(row['M'])) == (n, k, 2), label + ': validation shape')
        require(row['status'] == 'PASS' and int(row['nonfinite']) == 0, label + ': failed validation')
        normalized = finite(row['max_abs_product_normalized_error'], 'normalized error')
        require(normalized <= 1e-5, label + ': validation gate')
        recall = finite(row['top5_recall'], 'top5 recall')
        require(recall <= 1, label + ': invalid recall')
        numerical[key[0]].append(dict(max_abs_error=finite(row['max_abs_error'], 'absolute error'),
                                      relative_l2=finite(row['relative_l2'], 'relative error'),
                                      normalized=normalized, top5_recall=recall))
    require(observed_checks == expected_checks, label + ': incomplete validation coverage')
    require(len(setup) == pool and {int(r['pool_index']) for r in setup} == set(range(pool)), label + ': setup coverage')
    for row in setup + repeats:
        require((int(row['N']), int(row['K']), int(row['M'])) == (n, k, 2), label + ': setup shape')
        require(0 <= int(row['pool_index']) < pool, label + ': setup pool')
        finite(row['plan_create_seconds'], 'setup duration', meta['paper_supported'])
        require(int(row['plan_total_bytes']) == meta['plan_pool_bytes'] // pool, label + ': setup bytes')
    require(len(repeats) == meta['setup_repeats'] == (31 if meta['paper_supported'] else 0), label + ': setup repeats')
    require({int(r['trial']) for r in repeats} == set(range(len(repeats))), label + ': setup trial coverage')
    require(meta['getrusage_status'] == 0 and meta['process_peak_rss_bytes'] > 0, label + ': missing RSS')
    medians = {b: statistics.median(v.values()) for b, v in times.items()}
    best = min(CONTROLS & backends, key=medians.get)
    fixed = 'accelerate_gemv2' if 'accelerate_gemv2' in backends else best
    result = dict(run=label, case=case, pid=command['pid'], binary_sha256=command['binary_sha256'],
                  samples=len(samples), validation_rows=len(validation), metadata=meta,
                  median_seconds=medians, fastest_control=best, preselected_control=fixed,
                  numerical={b: dict(max_abs_error=max(r['max_abs_error'] for r in rows),
                                     max_relative_l2=max(r['relative_l2'] for r in rows),
                                     max_normalized_error=max(r['normalized'] for r in rows),
                                     min_top5_recall=min(r['top5_recall'] for r in rows))
                             for b, rows in numerical.items()}, comparisons={})
    if CANDIDATE in times:
        for control in sorted({fixed, best, 'paper2_plan'}):
            ratios = [times[CANDIDATE][t] / times[control][t] for t in range(trials)]
            savings = [times[control][t] - times[CANDIDATE][t] for t in range(trials)]
            seed = int.from_bytes(hashlib.sha256((label + control).encode()).digest()[:8], 'big')
            order_groups = {}
            for before in (True, False):
                subset = [ratios[t] for t in range(trials) if (orders[CANDIDATE][t] < orders[control][t]) == before]
                order_groups['candidate_before' if before else 'candidate_after'] = dict(
                    count=len(subset), median_ratio=statistics.median(subset) if subset else None)
            result['comparisons'][control] = dict(
                median_paired_ratio=statistics.median(ratios),
                cycle_bootstrap_ci95=cycle_interval(ratios, len(backends), seed, resamples),
                median_paired_saving_seconds=statistics.median(savings), order_groups=order_groups)
        initial = statistics.median(float(r['plan_create_seconds']) for r in setup)
        repeated = statistics.median(float(r['plan_create_seconds']) for r in repeats)
        saving = result['comparisons'][fixed]['median_paired_saving_seconds']
        result['setup'] = dict(initial_seconds=initial, allocator_reuse_seconds=repeated,
                               first_profitable_reuse_vs_preselected=math.floor(repeated / saving) + 1 if saving > 0 else None)
    return result


def analyze(root, resamples):
    manifest = read_json(root / 'manifest.json')
    require(manifest['phase'] == 5 and manifest['stage'] == 'replicate', 'not phase-5 replication evidence')
    require('finished_utc' in manifest and not manifest['hard_failures'] and manifest['sources_unchanged_during_run'], 'unfinished/failed run')
    for source, digest in manifest['source_sha256'].items():
        require(hashlib.sha256(bounded(root / 'sources' / source.replace('/', '__')).read_bytes()).hexdigest() == digest, 'source snapshot hash: ' + source)
    commands = [c for c in manifest['commands'] if c['category'] == 'timing']
    require(0 < len(commands) <= 128 and len({safe_label(c['name']) for c in commands}) == len(commands), 'invalid process list')
    require(len(commands) == len(manifest['planned_runs']), 'missing planned process')
    require([c['case'] for c in commands] == manifest['planned_runs'], 'schedule changed')
    require(len({c['pid'] for c in commands}) == len(commands), 'process identity reused')
    require(len({c['binary_sha256'] for c in commands}) == 1, 'binary differs between processes')
    for c in commands:
        require(Path(c['command'][0]).parts[-2:] == ('bin', 'cpu-O3'), 'unexpected binary')
        require(c['case']['cohort'] in ('primary', 'seed_challenge') and
                type(c['case']['seed']) is int and 0 < c['case']['seed'] < 2**32, 'invalid case')
        require(hashlib.sha256(bounded(root / 'bin' / 'cpu-O3').read_bytes()).hexdigest() ==
                c['binary_sha256'], 'binary changed')
    for prev, current in zip(commands, commands[1:]):
        require(prev['finished_utc'] <= current['started_utc'], 'timed processes overlap')
    runs = [audit_run(root, c, resamples) for c in commands]
    grouped = collections.defaultdict(list)
    for run in runs:
        case = run['case']
        if case['cohort'] == 'primary':
            grouped[case['N'], case['K'], case['pool'], case['seed']].append(run)
    groups = []
    for key, group in sorted(grouped.items()):
        require(len(group) == 3 and {r['case']['repeat'] for r in group} == {1, 2, 3}, 'need three fresh processes per case')
        require(all(r['numerical'] == group[0]['numerical'] for r in group), 'numerical outputs changed between identical workloads')
        summary = dict(N=key[0], K=key[1], M=2, pool=key[2], seed=key[3], runs=[r['run'] for r in group],
                       candidate_supported=CANDIDATE in group[0]['median_seconds'],
                       fastest_controls=[r['fastest_control'] for r in group])
        if summary['candidate_supported']:
            control = group[0]['preselected_control']
            ratios = [r['comparisons'][control]['median_paired_ratio'] for r in group]
            old_ratios = [r['comparisons']['paper2_plan']['median_paired_ratio'] for r in group]
            summary.update(preselected_control=control,
                           paired_ratio_process_median=statistics.median(ratios),
                           paired_ratio_process_range=[min(ratios), max(ratios)],
                           cycle_ci_envelope=[min(r['comparisons'][control]['cycle_bootstrap_ci95'][0] for r in group),
                                              max(r['comparisons'][control]['cycle_bootstrap_ci95'][1] for r in group)],
                           candidate_vs_original_process_range=[min(old_ratios), max(old_ratios)],
                           candidate_median_us_range=[min(r['median_seconds'][CANDIDATE] for r in group) * 1e6,
                                                      max(r['median_seconds'][CANDIDATE] for r in group) * 1e6],
                           baseline_median_us_range=[min(r['median_seconds'][control] for r in group) * 1e6,
                                                     max(r['median_seconds'][control] for r in group) * 1e6],
                           peak_rss_bytes_max=max(r['metadata']['process_peak_rss_bytes'] for r in group),
                           first_profitable_reuses=[r['setup']['first_profitable_reuse_vs_preselected'] for r in group])
        groups.append(summary)
    crosscheck = dict(performed=False)
    old_path = root / 'summary.csv'
    if old_path.exists():
        old = {(r['run'], r['backend']): r for r in read_csv(old_path)}
        require(len(old) == sum(len(r['median_seconds']) for r in runs), 'legacy summary coverage')
        for run in runs:
            for b, seconds in run['median_seconds'].items():
                row = old[run['run'], b]
                require(math.isclose(float(row['median_us']), seconds * 1e6, rel_tol=1e-12), 'legacy median disagreement')
                require(row['fastest_conventional'] == run['fastest_control'], 'legacy baseline disagreement')
                if b == CANDIDATE:
                    ratio = run['comparisons'][run['fastest_control']]['median_paired_ratio']
                    require(math.isclose(float(row['paired_slowdown']), ratio, rel_tol=1e-12), 'legacy ratio disagreement')
        crosscheck = dict(performed=True, rows=len(old), all_medians_and_candidate_ratios_agree=True,
                          interval_note='legacy resamples individual trials; independent audit resamples whole order cycles')
    result = dict(scope='CPU diagnostic replication; no numerical promotion or inference extrapolation',
                  bootstrap_resamples=resamples,
                  uncertainty='Whole balanced-order cycles resampled within each process. Process ranges and interval envelopes are descriptive, not cross-process confidence intervals.',
                  process_count=len(runs), raw_sample_count=sum(r['samples'] for r in runs),
                  primary_groups=groups, runs=runs, legacy_analysis_crosscheck=crosscheck)
    return result


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    resamples = int(sys.argv[2]) if len(sys.argv) == 3 else 2000
    require(100 <= resamples <= 10000, 'use 100 to 10000 resamples')
    result = analyze(root, resamples)
    write_json(root / 'replication.json', result)
    rows = []
    for run in result['runs']:
        for control, comparison in run['comparisons'].items():
            rows.append(dict(run=run['run'], cohort=run['case']['cohort'], N=run['case']['N'], K=run['case']['K'],
                             pool=run['case']['pool'], seed=run['case']['seed'], control=control,
                             candidate_us=run['median_seconds'][CANDIDATE] * 1e6,
                             baseline_us=run['median_seconds'][control] * 1e6,
                             paired_ratio=comparison['median_paired_ratio'],
                             cycle_ci_low=comparison['cycle_bootstrap_ci95'][0],
                             cycle_ci_high=comparison['cycle_bootstrap_ci95'][1],
                             **run['numerical'][CANDIDATE]))
    if rows:
        with (root / 'replication.csv').open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('Audited', result['process_count'], 'fresh processes;', result['raw_sample_count'], 'raw samples')
    for group in result['primary_groups']:
        print(group['N'], group['K'], 'pool', group['pool'],
              group.get('paired_ratio_process_range', 'candidate unsupported'))


if __name__ == '__main__':
    main()
