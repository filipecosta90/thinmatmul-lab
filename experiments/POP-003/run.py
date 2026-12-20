"""Accuracy first, then equal-input paired timing on verified FP32 paths."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'bench')]
try:
    from metal_fp32 import make_op
    import mlx_baseline as lab
finally:
    del sys.path[:2]
PATHS = ('stock_on', 'stock_off', 'tree32')
ROWS = (1, 2, 4, 8)
SIZES = (64, 768)
SEED = 123


class Log:
    def __init__(self, path):
        self.path = path
        self.records = []

    def event(self, filename, record):
        self.records.append(record)
        with self.path.open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')


def table(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def materialize(mx, y, stream):
    mx.eval(y)
    mx.synchronize(stream)
    return y.tolist()


@contextmanager
def precision(mx, name):
    with mx.config.scoped_update(MLX_ENABLE_TF32=int(name == 'stock_on')):
        if mx.config.get('MLX_ENABLE_TF32', 1) != int(name == 'stock_on'):
            raise RuntimeError('MLX did not accept the requested TF32 setting')
        yield


def fixtures(mx, oracle, stream, op, log):
    # Reuse the exact original dense fixture generator and thresholds.
    original = lab.make_op
    try:
        lab.make_op = lambda *_: op
        return lab.fixtures(mx, oracle, log, 'float32', 'dense', stream, 16)
    finally:
        lab.make_op = original


def probes(mx, op, stream, m, n, k):
    # Only one nonzero product contributes to each dot. Exact results require
    # every mantissa bit in both operands, including the last reduction lane.
    values = [1.0 + 2.0**(-j) for j in range(11, 24)] + [1.0+3*2.0**-12]
    errors = [0, 0]
    matches = [0, 0]
    first = {}
    for index in (0, k-1):
        for side in range(2):
            for value in values:
                w = [0.0]*k
                x = [0.0]*k
                w[index], x[index] = (value, 1.0) if side == 0 else (1.0, value)
                a = mx.repeat(mx.array([w], dtype=mx.float32), n, axis=0)
                b = mx.array([x]*m, dtype=mx.float32)
                mx.eval(a, b)
                out = materialize(mx, op(a,b), stream)
                if len(out) != m or any(len(row) != n for row in out):
                    raise ValueError('probe shape')
                reduced = round(value*1024)/1024
                bad = next(((r,j) for r,row in enumerate(out)
                            for j,y in enumerate(row) if y != value), None)
                if bad is not None:
                    errors[side] += 1
                    if not first:
                        r,j = bad
                        first = dict(first_operand=('weight','activation')[side], first_index=index,
                                     first_row=r, first_col=j, expected=value, observed=out[r][j])
                matches[side] += int(all(y == reduced for row in out for y in row))
    return dict(trials_per_operand=28, weight_errors=errors[0], activation_errors=errors[1],
                weight_matches_10bit=matches[0], activation_matches_10bit=matches[1],
                **{key: first.get(key) for key in ('first_operand', 'first_index', 'first_row',
                                                   'first_col', 'expected', 'observed')})


def aggregate(metrics, field, reduce=max):
    values = [r[field] for r in metrics]
    return None if None in values else reduce(values)


def require_accuracy(reports, selectors):
    for name in ('stock_off','tree32'):
        rows = [r for r in reports if r['backend'] == name]
        checks = [r for r in selectors if r['backend'] == name]
        if (len(rows) != len(SIZES)*len(ROWS) or len(checks) != 3*len(ROWS)
                or not all(r['passed'] and r['fixtures'] for r in rows)
                or any(r['weight_errors'] or r['activation_errors'] for r in checks)):
            raise ValueError('accuracy gate failed for '+name)


def validate(mx, work, stream, oracle, ops):
    reports, selectors, data, expected = [], [], {}, {}
    for n in SIZES:
        bound = math.sqrt(3.0/n)
        w = mx.random.uniform(-bound, bound, shape=(n,n), dtype=mx.float32,
                              key=mx.random.key(SEED), stream=stream)
        mx.eval(w)
        for m in ROWS:
            x = mx.random.uniform(-1, 1, shape=(m,n), dtype=mx.float32,
                                  key=mx.random.key(SEED+7001), stream=stream)
            mx.eval(x)
            ref, norms = lab.host_reference(mx, oracle, w, x, 'dense', 16)
            data[n,m] = w, x, ref, norms
    for name in PATHS:
        op = ops[name]
        log = Log(work / (name+'.jsonl'))
        with precision(mx, name):
            ok = fixtures(mx, oracle, stream, op, log)
            for n,k in [(64,64), (7,65), (768,768)]:
                for m in ROWS:
                    selectors.append(dict(backend=name, N=n, K=k, M=m,
                                          **probes(mx, op, stream, m, n, k)))
            for (n,m), (w,x,ref,norms) in data.items():
                actual = materialize(mx, op(w,x), stream)
                expected[name,n,m] = actual
                passed = lab.record_validation(log, f'{name}/{n}/{m}', actual, ref, norms, 'float32')
                metrics = log.records[-m:]
                reports.append(dict(backend=name, N=n, K=n, M=m, seed=SEED,
                                    fixtures=ok, passed=passed,
                                    max_abs=aggregate(metrics, 'max_abs_error'),
                                    max_relative_l2=aggregate(metrics, 'relative_l2_error'),
                                    max_normalized=aggregate(metrics, 'normalized_error'),
                                    min_top5_recall=aggregate(metrics, 'top5_recall', min)))
    table(work/'accuracy.csv', reports)
    table(work/'selectors.csv', selectors)
    require_accuracy(reports, selectors)
    return data, expected


def calibrate(work, sources):
    """Run seven separate A/A processes sequentially, with the same gates."""
    trials = {(n,m): [] for n in SIZES for m in ROWS}
    for i in range(7):
        child = work / f'aa-{i}'
        subprocess.run([sys.executable, '-IB', HERE/'run.py', '--calibration',
                        '--output', child], check=True, timeout=120)
        manifest = json.loads((child/'manifest.json').read_text())
        if manifest['status'] != 'complete' or manifest['sources'] != sources:
            raise ValueError('incompatible control process')
        rows = (child/'timing.jsonl').read_text().splitlines()
        for row in map(json.loads, rows):
            values = row['aa_ns']
            if len(values) != 31 or any(type(t) is not int or t <= 0 for t in values):
                raise ValueError('invalid calibration')
            trials[row['N'],row['M']].append(values)
        if any(len(blocks) != i+1 for blocks in trials.values()):
            raise ValueError('incomplete calibration')
    return trials


def measure(mx, work, stream, ops, data, expected, controls):
    # All rows use the same materialized buffers and explicit GPU stream.
    rng = random.Random(SEED)
    summary = []
    raw = Log(work/'timing.jsonl')
    with precision(mx, 'stock_off'):
        for (n,m), (w,x,_,_) in data.items():
            def call(name):
                mx.synchronize(stream)
                start = time.perf_counter_ns()
                y = ops[name](w,x)
                mx.eval(y)
                mx.synchronize(stream)
                elapsed = time.perf_counter_ns()-start
                if elapsed <= 0 or y.tolist() != expected[name,n,m]:
                    raise ValueError('invalid timing or output changed since validation')
                return elapsed
            for _ in range(10):
                for name in ('stock_off', 'tree32'):
                    call(name)
            if controls is None:
                raw.event('timing', dict(N=n, M=m, aa_ns=[call('stock_off') for _ in range(31)]))
                continue
            aa = controls[n,m]
            medians = list(map(statistics.median, aa))
            floor = max(medians)/min(medians)-1
            order = [0,1]*31
            rng.shuffle(order)
            pairs = []
            for reverse in order:
                names = ('tree32','stock_off') if reverse else ('stock_off','tree32')
                pairs.append({name: call(name) for name in names})
            raw.event('timing', dict(N=n, M=m, aa_ns=aa, pairs_ns=pairs, tree_first=order))
            ratios = [r['tree32']/r['stock_off'] for r in pairs]
            gain = 1-statistics.median(ratios)
            summary.append(dict(N=n,M=m,paired_trials=len(pairs),aa_floor_pct=100*floor,
                                stock_off_us=statistics.median(r['stock_off'] for r in pairs)/1000,
                                tree32_us=statistics.median(r['tree32'] for r in pairs)/1000,
                                paired_reduction_pct=100*gain,
                                paired_p25_pct=100*(1-statistics.quantiles(ratios,n=4)[2]),
                                paired_p75_pct=100*(1-statistics.quantiles(ratios,n=4)[0]),
                                clears_row_threshold=gain>=.02 and gain>floor,
                                regression=-gain>floor+.01))
    if summary:
        veto = any(row['regression'] for row in summary)
        for row in summary:
            row['cross_row_veto'] = veto
        table(work/'timing.csv',summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--validate-only', action='store_true')
    modes.add_argument('--calibration', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    work = args.output.absolute()
    if '..' in args.output.parts or any(p.is_symlink() for p in work.parents):
        parser.error('use a fresh directory under trusted, non-symlinked parents')
    work.mkdir(parents=True, mode=0o700, exist_ok=False)
    import mlx.core as mx
    if not mx.metal.is_available():
        sys.exit('Metal device required')
    mx.set_default_device(mx.gpu)
    stream = mx.new_stream(mx.gpu)
    files = [HERE/'run.py', HERE/'metal_fp32.py', ROOT/'bench/mlx_baseline.py',
             ROOT/'bench/mlx_oracle.c']
    def hashes():
        return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = dict(status='running', started=lab.utc(), sources=hashes(), mlx=importlib.metadata.version('mlx'),
                    seed=SEED, nax_available=mx.metal.is_nax_available(),
                    default_tf32=mx.config.get('MLX_ENABLE_TF32',1), validate_only=args.validate_only,
                    calibration=args.calibration)
    lab.write_json(work/'manifest.json',manifest)
    try:
        lib = work/'oracle.dylib'
        subprocess.run(['clang','-O2','-Wall','-Wextra','-Wpedantic','-Werror','-std=c11',
                        '-fno-fast-math','-ffp-contract=off','-dynamiclib', ROOT/'bench/mlx_oracle.c',
                        '-o',lib],check=True,timeout=60)
        with mx.stream(stream):
            stock = lab.make_op(mx, 'dense', stream)
            ops = dict(stock_on=stock, stock_off=stock, tree32=make_op(mx,stream))
            data, expected = validate(mx,work,stream,lab.Oracle(lib),ops)
            if not args.validate_only:
                controls = None if args.calibration else calibrate(work, manifest['sources'])
                measure(mx,work,stream,ops,data,expected,controls)
        if hashes() != manifest['sources']:
            raise ValueError('sources changed during run')
    except Exception as error:
        manifest.update(finished=lab.utc(), status='failed', failure_type=type(error).__name__)
        lab.write_json(work/'manifest.json',manifest)
        raise
    manifest.update(finished=lab.utc(),status='complete')
    lab.write_json(work/'manifest.json',manifest)


if __name__ == '__main__':
    main()
