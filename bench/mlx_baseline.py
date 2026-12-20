#!/usr/bin/env python3
"""Phase-3 MLX baseline. No NumPy, downloads, or package installation.

Use the existing MLX Python: "$VIRTUAL_ENV/bin/python" bench/mlx_baseline.py
    --output results/local/mlx-new
Outputs are incremental; destination must be new. --plan-only needs only Python.
A missing MLX/Metal device writes explicit skipped cases and exits 2.
"""
from __future__ import annotations

import argparse
from array import array
import csv
import ctypes
from dataclasses import dataclass
import datetime as dt
import gc
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import shlex
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DTYPE_BYTES = {'float32': 4, 'float16': 2, 'bfloat16': 2}
# Gates normalize each output error by sum(abs(products)), with floor 1e-30.
# These are exploratory computation gates, not model-quality acceptance gates.
TOLERANCES = {'float32': 1e-5, 'float16': 0.01, 'bfloat16': 0.06}


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    # Do not inflate whole-process peak RSS by reading the large Metal library
    # into a single Python bytes object solely for provenance.
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == 'darwin' else value * 1024


@dataclass(frozen=True)
class Case:
    k: int
    n: int
    dtype: str
    backend: str
    cache: str
    m: int
    mode: str

    @property
    def key(self):
        return f'K{self.k}-N{self.n}-{self.dtype}-{self.backend}-{self.cache}-M{self.m}-{self.mode}'

    @property
    def group(self):
        return (self.k, self.n, self.dtype, self.backend, self.cache)

    def record(self):
        return dict(case_id=self.key, M=self.m, N=self.n, K=self.k,
                    dtype=self.dtype, backend=self.backend, cache_mode=self.cache,
                    mode=self.mode, group_size=64 if self.backend == 'int4' else None,
                    bits=4 if self.backend == 'int4' else None)


def weight_bytes(k, n, dtype, backend):
    if backend == 'dense':
        return k * n * DTYPE_BYTES[dtype]
    if k % 64:
        raise ValueError('affine INT4 requires K divisible by 64')
    return k * n // 2 + 2 * n * (k // 64) * DTYPE_BYTES[dtype]


def memory_plan(case, args):
    """Conservative admission estimate, not a measured peak or hard RSS cap."""
    reverse = case.n != case.k and 'dependent' in args.modes
    if case.backend == 'int4' and (case.k % 64 or (reverse and case.n % 64)):
        return {'status': 'unsupported', 'reason': 'INT4 reduction dimension must be divisible by 64 in each direction'}
    one = weight_bytes(case.k, case.n, case.dtype, case.backend)
    pair = one + (weight_bytes(case.n, case.k, case.dtype, case.backend) if reverse else 0)
    # Generation may temporarily retain FP32 random + cast/quantized arrays.
    generation = case.k * case.n * (4 + DTYPE_BYTES[case.dtype])
    # Bound chunk conversions: Python scalars/lists + ctypes arrays + FP32 copies.
    host_chunk = args.chunk_rows * max(case.k, case.n) * 96
    inputs_outputs = args.steps * max(args.rows) * max(case.k, case.n) * 16
    reserve = generation + host_chunk + inputs_outputs + 64 * 1024**2
    desired = 1 if case.cache == 'warm' else max(2, math.ceil(args.pool_mib * 1024**2 / pair))
    capacity = max(0, (args.max_bytes - reserve) // pair)
    count = min(desired, args.max_pool, capacity)
    minimum = 1 if case.cache == 'warm' else 2
    return dict(status='ready' if count >= minimum else 'memory_skip',
                reason='' if count >= minimum else 'estimated peak exceeds configured memory budget',
                pool_count=count, desired_pool_count=desired,
                pool_reduced=count < desired, reverse_weights=reverse,
                forward_bytes_each=one, weight_pair_bytes=pair,
                persistent_weight_bytes=count*pair, reserve_bytes=reserve,
                estimated_peak_bytes=count*pair+reserve, max_bytes=args.max_bytes,
                cold_cache_proven=False)


def build_cases(args):
    return [Case(k, n, dtype, backend, cache, m, mode)
            for (k, n), dtype, backend, cache, m, mode in itertools.product(
                args.shapes, args.dtypes, args.backends, args.cache_modes, args.rows, args.modes)]


def block_graph(op, pairs, inputs, mode, steps, start=0):
    """Build fresh nodes every call. Return outputs, directions and weight ids.

    Independent work uses distinct, pre-materialized activation arrays, avoiding
    common-subexpression reuse. A rectangular dependent chain alternates actual
    K->N and N->K projections; no fake dependency, slice or scalar add.
    """
    count = 1 if mode == 'single' else steps
    outputs, directions, ids = [], [], []
    value = inputs[0]
    rectangular_chain = mode == 'dependent' and pairs[0][1] is not None
    for i in range(count):
        # Rotate a rectangular pair together; otherwise an even-size pool would
        # permanently use only half of its forward and reverse matrices.
        slot = (start + (i // 2 if rectangular_chain else i)) % len(pairs)
        reverse = mode == 'dependent' and i % 2 == 1 and pairs[slot][1] is not None
        weight = pairs[slot][int(reverse)]
        value = op(weight, value if mode == 'dependent' else inputs[i])
        if mode != 'dependent':
            outputs.append(value)
        directions.append('reverse' if reverse else 'forward')
        ids.append(slot)
    if mode == 'dependent':
        outputs.append(value)
    return outputs, directions, ids


def summarize(values):
    return {'samples': len(values), 'median_seconds_per_projection': statistics.median(values),
            'min_seconds_per_projection': min(values), 'max_seconds_per_projection': max(values)}


def metrics(actual, reference, absolute_products):
    if not (len(actual) == len(reference) == len(absolute_products)) or not actual:
        raise ValueError('metric dimensions differ or are empty')
    nonfinite = sum(not math.isfinite(x) for x in actual)
    if nonfinite or any(not math.isfinite(x) for x in reference + absolute_products):
        return dict(nonfinite=nonfinite, reference_nonfinite=any(not math.isfinite(x) for x in reference + absolute_products),
                    max_abs_error=None, relative_l2_error=None, normalized_error=None,
                    zero_reference_max_abs_error=None, top5_recall=None)
    errors = [a-b for a, b in zip(actual, reference)]
    norm = math.sqrt(math.fsum(x*x for x in reference))
    error_norm = math.sqrt(math.fsum(x*x for x in errors))
    top = min(5, len(actual))
    # Stable index tie-break; synthetic rankings only, not downstream model recall.
    rank = lambda v: set(sorted(range(len(v)), key=lambda i: (-v[i], i))[:top])
    return dict(nonfinite=0, reference_nonfinite=False,
                max_abs_error=max(map(abs, errors)),
                relative_l2_error=error_norm/norm if norm else (0.0 if not error_norm else None),
                normalized_error=max(abs(e)/max(a, 1e-30) for e, a in zip(errors, absolute_products)),
                zero_reference_max_abs_error=max((abs(a) for a,r in zip(actual,reference) if r == 0), default=0.0),
                top5_recall=len(rank(actual) & rank(reference))/top)


class Oracle:
    """FP64 CPU dot product on bounded chunks. No MLX/NumPy dependency."""
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(Path(path).resolve()))
        f = ctypes.POINTER(ctypes.c_float)
        d = ctypes.POINTER(ctypes.c_double)
        u = ctypes.POINTER(ctypes.c_uint32)
        sizes = [ctypes.c_size_t] * 3
        self.lib.mlx_oracle_dense.argtypes = [f, f] + sizes + [d, d]
        self.lib.mlx_oracle_int4.argtypes = [u, f, f, f] + sizes + [d, d]
        self.lib.mlx_oracle_dense.restype = self.lib.mlx_oracle_int4.restype = ctypes.c_int

    @staticmethod
    def buffer(values, code):
        values = array(code, values)
        ctype = {'f': ctypes.c_float, 'd': ctypes.c_double, 'I': ctypes.c_uint32}[code]
        if values.itemsize != ctypes.sizeof(ctype):
            raise RuntimeError('array/ctypes storage size mismatch')
        return values, (ctype * len(values)).from_buffer(values)

    def compute(self, weights, x, m, n, k, packed=False):
        if min(m, n, k) <= 0 or max(m*n, m*k, n*k)>2**24 or len(x) != m*k:
            raise ValueError('invalid activation dimensions')
        if packed:
            if k % 64 or len(weights) != 3:
                raise ValueError('invalid INT4 shape')
            lengths = [n*(k//8), n*(k//64), n*(k//64)]
            if list(map(len, weights)) != lengths:
                raise ValueError('invalid INT4 buffers')
            buffers = [self.buffer(w, c) for w, c in zip(weights, ['I', 'f', 'f'])]
        else:
            if len(weights) != n*k:
                raise ValueError('invalid dense dimensions')
            buffers = [self.buffer(weights, 'f')]
        buffers.append(self.buffer(x, 'f'))
        output = self.buffer([0.0] * (m*n), 'd')
        norm = self.buffer([0.0] * (m*n), 'd')
        fun = self.lib.mlx_oracle_int4 if packed else self.lib.mlx_oracle_dense
        code = fun(*[b[1] for b in buffers], m, n, k, output[1], norm[1])
        if code:
            raise RuntimeError(f'oracle rejected dimensions: {code}')
        return [list(output[0][i*n:(i+1)*n]) for i in range(m)], [list(norm[0][i*n:(i+1)*n]) for i in range(m)]


class Evidence:
    def __init__(self, dest, args, cases):
        self.dest = dest
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.manifest = dict(phase=3, started_utc=utc(), status='initializing',
            command=[sys.executable] + sys.argv, python=sys.version, platform=platform.platform(),
            architecture=platform.machine(), revision=None, source_sha256={},
            options=vars(args).copy(), packages={}, commands=[], failures=[], cases=[],
            device=None, kernel='unprofiled; no name inferred from shape',
            accumulation='MLX implementation-defined; not established by profiler/source audit',
            clock='perf_counter_ns; host graph construction + evaluation + synchronization',
            gpu_time_seconds=None, compiler_flags_apply_to='CPU oracle only; installed MLX build flags unknown',
            paper_identity='none; ordinary dense/affine quantized projection baseline',
            downstream_model_recall='not measured',
            notes=['No outlier removal; timings are never fabricated for skipped cases.',
                   'Dense and INT4 are different workloads/precision, not candidate speedup pairs.',
                   'Rotating weights approximate reduced reuse; cold cache is not proven.',
                   'First use is recorded separately, but not guaranteed cold process/JIT/cache.',
                   'Rectangular dependent timing includes both forward and reverse projections.',
                   'All pool members checked with deterministic activations; every timed output checked finite.',
                   'GPU runtime cannot be validated when Metal import fails.'])
        self.manifest['options']['output'] = str(args.output)
        (dest / 'sources').mkdir()
        for name in ['bench/mlx_baseline.py', 'bench/mlx_oracle.c']:
            self.manifest['source_sha256'][name] = sha(ROOT/name)
            (dest/'sources'/name.replace('/', '__')).write_bytes((ROOT/name).read_bytes())
        for package in ['mlx', 'mlx-metal', 'numpy']:
            try:
                self.manifest['packages'][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                self.manifest['packages'][package] = None
        self.manifest['installed_mlx_artifacts'] = {}
        for package in ['mlx', 'mlx-metal']:
            if self.manifest['packages'][package] is None:
                continue
            dist = importlib.metadata.distribution(package)
            artifacts = {}
            for entry in dist.files or []:
                name = str(entry)
                if name.endswith(('.so', '.dylib', '.metallib', '/METADATA', '/RECORD')):
                    path = dist.locate_file(entry)
                    if path.is_file():
                        artifacts[name] = dict(sha256=sha(path), bytes=path.stat().st_size)
            self.manifest['installed_mlx_artifacts'][package] = artifacts
        self.save()
        for name, cmd in [('revision', ['git', 'rev-parse', 'HEAD']),
                          ('compiler', ['cc', '--version'])]:
            result = self.command(name, cmd)
            if name == 'revision' and result.returncode == 0:
                self.manifest['revision'] = result.stdout.strip()
        if sys.platform == 'darwin':
            for name, cmd in [('os', ['sw_vers']), ('sdk', ['xcrun', '--show-sdk-version']),
                              ('vm-before', ['vm_stat']), ('thermal-before', ['pmset', '-g', 'therm']),
                              ('power', ['pmset', '-g', 'batt'])]:
                self.command(name, cmd)
        self.manifest['planned_case_count'] = len(cases)
        write_json(dest/'plan.json', [dict(**c.record(), memory=memory_plan(c, args)) for c in cases])
        self.save()

    def command(self, name, cmd):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            result = subprocess.CompletedProcess(cmd, 127, '', str(e))
        (self.dest/(name+'.stdout')).write_text(result.stdout)
        (self.dest/(name+'.stderr')).write_text(result.stderr)
        self.manifest['commands'].append(dict(name=name, command=cmd, exit_code=result.returncode))
        self.save()
        return result

    def save(self):
        write_json(self.dest/'manifest.json', self.manifest)

    def event(self, filename, record):
        with (self.dest/filename).open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
            f.flush()
        if filename == 'samples.jsonl':
            target = self.dest/'samples.csv'
            needs_header = not target.exists()
            with target.open('a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(record))
                if needs_header:
                    writer.writeheader()
                writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                                 for k,v in record.items()})
                f.flush()

    def case(self, c, status, reason='', **other):
        row = dict(**c.record(), status=status, reason=reason, **other)
        self.manifest['cases'].append(row)
        self.event('cases.jsonl', row)
        self.save()

    def finish(self, status):
        self.manifest.update(status=status, finished_utc=utc(), process_peak_rss_bytes=rss_bytes(),
            sources_unchanged=all(sha(ROOT/p) == h for p,h in self.manifest['source_sha256'].items()))
        if sys.platform == 'darwin':
            self.command('vm-after', ['vm_stat'])
            self.command('thermal-after', ['pmset', '-g', 'therm'])
        self.save()


def compile_oracle(evidence):
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    target = evidence.dest.resolve()/('oracle'+suffix)
    cmd = shlex.split(os.environ.get('CC', 'cc')) + ['-O2', '-std=c11', '-Wall', '-Wextra',
        '-Wpedantic', '-Werror', '-fno-fast-math', '-ffp-contract=off', '-fPIC',
        '-dynamiclib' if sys.platform == 'darwin' else '-shared', str(ROOT/'bench/mlx_oracle.c'),
        '-lm', '-o', str(target)]
    if evidence.command('oracle-build', cmd).returncode:
        raise RuntimeError('CPU oracle compilation failed; see oracle-build.stderr')
    evidence.manifest['oracle_binary_sha256'] = sha(target)
    evidence.save()
    return Oracle(target)


def flatten(mx, value, integer=False):
    if not integer:
        value = value.astype(mx.float32)
    mx.eval(value)
    return value.reshape(-1).tolist()


def host_reference(mx, oracle, weights, x, backend, chunk_rows):
    m, k = x.shape
    n = weights[0].shape[0] if backend == 'int4' else weights.shape[0]
    host_x = flatten(mx, x)
    result, norm = [[] for _ in range(m)], [[] for _ in range(m)]
    for j in range(0, n, chunk_rows):
        size = min(chunk_rows, n-j)
        if backend == 'int4':
            host_w = [flatten(mx, v[j:j+size], integer=i == 0) for i,v in enumerate(weights)]
        else:
            host_w = flatten(mx, weights[j:j+size])
        out, absolute = oracle.compute(host_w, host_x, m, size, k, backend == 'int4')
        for r in range(m):
            result[r].extend(out[r])
            norm[r].extend(absolute[r])
    return result, norm


def make_op(mx, backend, stream):
    if backend == 'dense':
        return lambda w, x: mx.matmul(x, w.T, stream=stream)
    return lambda w, x: mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True,
                                           group_size=64, bits=4, mode='affine', stream=stream)


def record_validation(evidence, label, actual, reference, norms, dtype, exact=False, gate=True):
    if not actual or not len(actual) == len(reference) == len(norms):
        raise ValueError('validation row count mismatch')
    passed = True
    for row, (got, ref, absolute) in enumerate(zip(actual, reference, norms)):
        metric = metrics(got, ref, absolute)
        ok = (not metric['nonfinite'] and not metric['reference_nonfinite'] and
              metric['normalized_error'] is not None and metric['normalized_error'] <= TOLERANCES[dtype]
              and metric['zero_reference_max_abs_error'] <= TOLERANCES[dtype])
        if exact:
            ok = ok and got == ref
        evidence.event('validation.jsonl', dict(label=label, row=row, dtype=dtype, **metric,
            exact_required=exact, normalized_tolerance=TOLERANCES[dtype],
            status=('pass' if ok else 'fail') if gate else 'informational', gate=gate))
        if gate and not ok:
            passed = False
    return passed


def validate_projection(mx, oracle, evidence, op, weights, x, backend, dtype, chunk, label, exact=False):
    y = op(weights, x)
    mx.eval(y)
    actual = y.astype(mx.float32).tolist()
    ref, norms = host_reference(mx, oracle, weights, x, backend, chunk)
    return record_validation(evidence, label, actual, ref, norms, dtype, exact), ref, norms


def fixtures(mx, oracle, evidence, dtype, backend, stream, chunk):
    """Small real-device fixture gate; no timing until this passes."""
    op = make_op(mx, backend, stream)
    rng = random.Random(42)
    all_ok = True
    if backend == 'int4':
        # Hand-packed exact fixture independently exercises the documented layout,
        # including nibble order, negative bias and the group boundary at 64.
        m,n,k = 2,7,128
        packed = [[sum(((j+base+h)%3) << (4*h) for h in range(8))
                   for base in range(0,k,8)] for j in range(n)]
        weights = (mx.array(packed, dtype=mx.uint32),
                   mx.array([[1.0,0.5]]*n, dtype=getattr(mx,dtype)),
                   mx.array([[-1.0,-0.5]]*n, dtype=getattr(mx,dtype)))
        x = mx.array([[float((i+r)%3-1) for i in range(k)] for r in range(m)],
                     dtype=getattr(mx,dtype))
        mx.eval(weights,x)
        ok,_,_ = validate_projection(mx,oracle,evidence,op,weights,x,backend,dtype,chunk,
                                     f'fixture/{dtype}/int4/hand_packed_dyadic',exact=True)
        all_ok &= ok
    for label, m, n, k in [('zeros', 2, 7, 64), ('integers', 8, 17, 128),
                            ('random', 4, 17, 64), ('cancellation', 2, 17, 64),
                            ('scales', 2, 17, 64), ('dense_tail', 2, 7, 65)]:
        if backend == 'int4' and k % 64:
            evidence.event('validation.jsonl', dict(label=label, dtype=dtype, backend=backend,
                           status='skipped', reason='INT4 group-64 contract requires divisible K'))
            continue
        # Every integer partial sum stays <=128, exactly representable even in BF16.
        w = [[float(rng.randrange(-1,2)) for _ in range(k)] for _ in range(n)]
        x = [[float(rng.randrange(-1,2)) for _ in range(k)] for _ in range(m)]
        if label == 'zeros':
            w = [[0.0]*k for _ in range(n)]
        elif label in ('random', 'scales'):
            w = [[v/4 for v in row] for row in w]
            x = [[v/4 for v in row] for row in x]
            if label == 'scales':
                x = [[v*(2**(-8 if r==0 else 8)) for v in row] for r,row in enumerate(x)]
        elif label == 'cancellation':
            w = [[float(j%3-1)]*k for j in range(n)]
            x = [[(-1.0 if i%2 else 1.0) for i in range(k)] for _ in range(m)]
        weights = mx.array(w, dtype=getattr(mx, dtype))
        activations = mx.array(x, dtype=getattr(mx, dtype))
        if backend == 'int4':
            weights = mx.quantize(weights, group_size=64, bits=4, mode='affine', stream=stream)
        mx.eval(weights, activations)
        ok, _, _ = validate_projection(mx, oracle, evidence, op, weights, activations,
            backend, dtype, chunk, f'fixture/{dtype}/{backend}/{label}',
            exact=backend == 'dense' and label in ('zeros', 'integers', 'cancellation', 'dense_tail'))
        all_ok &= ok
    return all_ok


def array_bytes(weights):
    return sum(v.nbytes for v in weights) if isinstance(weights, (tuple, list)) else weights.nbytes


def memory_snapshot(mx):
    return dict(mlx_active_bytes=mx.get_active_memory(), mlx_peak_bytes=mx.get_peak_memory(),
                mlx_cache_bytes=mx.get_cache_memory(), process_peak_rss_bytes=rss_bytes())


def generate_weight(mx, args, c, n, k, index, direction, stream):
    seed = (args.seed + index*104729 + (1000003 if direction else 0)) % (2**32)
    # Fan-in scaling keeps the true dependent chain bounded without extra kernels.
    bound = math.sqrt(3.0/k)
    w = mx.random.uniform(-bound, bound, shape=(n,k), dtype=mx.float32,
                          key=mx.random.key(seed), stream=stream).astype(getattr(mx,c.dtype))
    mx.eval(w)
    mx.synchronize(stream)
    return w, seed


def timed_block(mx, op, pairs, inputs, mode, steps, start, stream):
    mx.synchronize(stream)
    begin = time.perf_counter_ns()
    outputs, directions, slots = block_graph(op, pairs, inputs, mode, steps, start)
    mx.eval(*outputs)
    mx.synchronize(stream)
    elapsed = (time.perf_counter_ns()-begin)*1e-9
    # Outside the timed region: inspect every independent output, final dependent output.
    finite = all(bool(mx.all(mx.isfinite(y)).item()) for y in outputs)
    nonzero = any(bool(mx.any(y != 0).item()) for y in outputs)
    return elapsed, directions, slots, finite, nonzero


def run_group(mx, oracle, evidence, group, args, stream):
    c = group[0]
    plan = memory_plan(c, args)
    if plan['status'] != 'ready':
        for case in group:
            evidence.case(case, 'skipped', plan['reason'], memory=plan)
        return
    mx.synchronize(stream)
    mx.clear_cache()
    mx.reset_peak_memory()
    op = make_op(mx, c.backend, stream)
    dtype = getattr(mx, c.dtype)
    pairs = []
    reference_inputs = {}
    max_m = max(args.rows)
    for reverse, k in [(False, c.k), (True, c.n)]:
        if reverse and not plan['reverse_weights']:
            continue
        reference_inputs[reverse] = mx.random.uniform(-1, 1, shape=(max_m,k), dtype=mx.float32,
            key=mx.random.key(args.seed+7001+int(reverse)), stream=stream).astype(dtype)
    mx.eval(reference_inputs)
    setup_start = time.perf_counter_ns()
    validated = True
    for member in range(plan['pool_count']):
        pair = []
        for direction in range(2 if plan['reverse_weights'] else 1):
            n,k = (c.k,c.n) if direction else (c.n,c.k)
            generation_start = time.perf_counter_ns()
            dense, seed = generate_weight(mx,args,c,n,k,member,direction,stream)
            generation_seconds = (time.perf_counter_ns()-generation_start)*1e-9
            quantization_seconds = 0.0
            weight = dense
            if c.backend == 'int4':
                mx.synchronize(stream)
                t = time.perf_counter_ns()
                weight = mx.quantize(dense,group_size=64,bits=4,mode='affine',stream=stream)
                mx.eval(weight)
                mx.synchronize(stream)
                quantization_seconds = (time.perf_counter_ns()-t)*1e-9
            inp = reference_inputs[bool(direction)]
            finite,nonzero = True,True
            if not args.validate_only:
                # This provisional first-use observation is only interpretable if
                # its following validation passes; it is not a steady-state sample.
                elapsed, dirs, slots, finite, nonzero = timed_block(mx,op,[(weight,None)],
                    [inp], 'single',1,0,stream)
                evidence.event('first-use.jsonl',dict(group=str(c.group),member=member,direction=direction,
                    M=max_m,N=n,K=k,wall_seconds=elapsed,finite=finite,nonzero=nonzero,
                    cold_process=False,cold_cache_proven=False,
                    preliminary=True,validation_label=f'pool/{c.group}/{member}/{direction}'))
            ok, ref, norms = validate_projection(mx,oracle,evidence,op,weight,inp,c.backend,c.dtype,
                args.chunk_rows,f'pool/{c.group}/{member}/{direction}')
            validated &= ok and finite and nonzero
            if c.backend == 'int4':
                original_ref, original_norm = host_reference(mx,oracle,dense,inp,'dense',args.chunk_rows)
                record_validation(evidence,f'quantization_only/{c.group}/{member}/{direction}',
                    ref,original_ref,original_norm,c.dtype,gate=False)
            evidence.event('setup.jsonl',dict(group=str(c.group),member=member,direction=direction,
                N=n,K=k,seed=seed,generation_seconds=generation_seconds,
                quantization_seconds=quantization_seconds,logical_weight_bytes=array_bytes(weight),
                metadata_bytes=sum(v.nbytes for v in weight[1:]) if c.backend=='int4' else 0,
                **memory_snapshot(mx)))
            pair.append(weight)
            del dense, weight
        if len(pair)==1:
            pair.append(None)
        pairs.append(tuple(pair))
    evidence.event('groups.jsonl',dict(group=str(c.group),memory_plan=plan,
        setup_and_validation_seconds=(time.perf_counter_ns()-setup_start)*1e-9,
        validated=validated,**memory_snapshot(mx)))
    if not validated:
        evidence.manifest['failures'].append(f'pool-validation/{c.group}')
        for case in group:
            evidence.case(case,'validation_failed','pool projection did not pass; no steady-state timing')
        return
    if args.validate_only:
        for case in group:
            evidence.case(case,'validated_only','no steady-state timings requested',memory=plan)
        return
    # Distinct materialized inputs per independent op; same values reused across trials.
    full_inputs=[]
    for i in range(args.steps):
        value=mx.random.uniform(-1,1,shape=(max_m,c.k),dtype=mx.float32,
            key=mx.random.key(args.seed+8001+i),stream=stream).astype(dtype)
        mx.eval(value)
        full_inputs.append(value)
    inputs_by_m={m:[v[:m] for v in full_inputs] for m in args.rows}
    mx.eval(inputs_by_m)
    # Validate each independent input at every selected M with the first pool member.
    # Other members/directions were validated at max M above.
    for m in args.rows:
        for i,inp in enumerate(inputs_by_m[m]):
            ok,_,_=validate_projection(mx,oracle,evidence,op,pairs[0][0],inp,c.backend,c.dtype,
                args.chunk_rows,f'inputs/{c.group}/M{m}/input{i}')
            validated &= ok
    if not validated:
        evidence.manifest['failures'].append(f'input-validation/{c.group}')
        for case in group:
            evidence.case(case,'validation_failed','activation projection gate failed')
        return
    samples={case.key:[] for case in group}
    failed=set()
    # Warm each physical pool member for every case; warmup is not saved as timing evidence.
    for case in group:
        for member in range(plan['pool_count']):
            for _ in range(args.warmup):
                _,_,_,finite,nonzero=timed_block(mx,op,pairs,inputs_by_m[case.m],case.mode,args.steps,member,stream)
                if not finite or not nonzero:
                    failed.add(case.key)
    order=list(group)
    random.Random(args.seed).shuffle(order)
    # Cyclic positions balance M/mode ordering within this backend/dtype/cache group.
    for trial in range(args.samples):
        rotation=trial%len(order)
        for position,case in enumerate(order[rotation:]+order[:rotation]):
            if case.key in failed:
                continue
            advance = args.steps if case.mode != 'single' else 1
            if case.mode == 'dependent' and plan['reverse_weights']:
                advance //= 2
            start=(trial*advance)%len(pairs)
            elapsed,dirs,slots,finite,nonzero=timed_block(mx,op,pairs,inputs_by_m[case.m],case.mode,
                args.steps,start,stream)
            count=len(dirs)
            passed=finite and nonzero
            row=dict(**case.record(),trial=trial,order=position,run_id=evidence.dest.name,
                weight_slots=slots,directions=dirs,projections=count,wall_seconds=elapsed,
                seconds_per_projection=elapsed/count,gpu_seconds=None,
                forward_projection_count=dirs.count('forward'),reverse_projection_count=dirs.count('reverse'),
                kernel='unprofiled',accumulation='unknown',status='ok' if passed else 'nonfinite_or_zero_chain',
                finite=finite,nonzero=nonzero,**memory_snapshot(mx))
            evidence.event('samples.jsonl',row)
            if passed:
                samples[case.key].append(elapsed/count)
            else:
                failed.add(case.key)
    for case in group:
        values=samples[case.key]
        if case.key in failed or len(values)!=args.samples:
            evidence.manifest['failures'].append(case.key)
            evidence.case(case,'runtime_failed','nonfinite/zero output or incomplete trial count',memory=plan)
        else:
            evidence.case(case,'measured',memory=plan,**summarize(values))
    mx.synchronize(stream)


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--shapes',default='768x768,4096x4096,5120x17408',help='KxN pairs')
    parser.add_argument('--rows',default='1,2,4,8')
    parser.add_argument('--dtypes',default='float32,float16,bfloat16')
    parser.add_argument('--backends',default='dense,int4')
    parser.add_argument('--cache-modes',default='warm,rotating')
    parser.add_argument('--modes',default='single,dependent,independent')
    parser.add_argument('--samples',type=int,default=31)
    parser.add_argument('--warmup',type=int,default=5)
    parser.add_argument('--steps',type=int,default=8,help='even projection count per dependent/independent block')
    parser.add_argument('--pool-mib',type=int,default=128,help='target combined forward/reverse rotating weight bytes')
    parser.add_argument('--max-pool',type=int,default=64)
    parser.add_argument('--max-bytes',type=int,default=2*1024**3,help='conservative admission budget, not hard process RSS cap')
    parser.add_argument('--chunk-rows',type=int,default=16)
    parser.add_argument('--seed',type=int,default=123)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args(argv)
    args.output=args.output.absolute()
    try:
        args.shapes=[tuple(map(int,s.split('x'))) for s in args.shapes.split(',')]
        if any(len(s)!=2 or min(s)<=0 for s in args.shapes):
            raise ValueError('shapes must be positive KxN pairs')
        args.rows=list(map(int,args.rows.split(',')))
        if not args.rows or min(args.rows)<=0:
            raise ValueError('rows must be positive')
        for field,allowed in [('dtypes',DTYPE_BYTES),('backends',['dense','int4']),
                              ('cache_modes',['warm','rotating']),('modes',['single','dependent','independent'])]:
            values=getattr(args,field).split(',')
            if not values or any(v not in allowed for v in values) or len(values)!=len(set(values)):
                raise ValueError(f'invalid or duplicate {field}')
            setattr(args,field,values)
        if len(args.rows)!=len(set(args.rows)) or len(args.shapes)!=len(set(args.shapes)):
            raise ValueError('duplicate rows/shapes')
        if min(args.samples,args.warmup,args.pool_mib,args.max_pool,args.max_bytes,args.chunk_rows)<=0:
            raise ValueError('sample/warmup/pool/memory/chunk limits must be positive')
        if args.steps<2 or args.steps%2 or not 0<=args.seed<2**32-10000000:
            raise ValueError('steps must be positive even >=2; seed must be in [0,2^32-10000000)')
        count = math.prod(len(getattr(args, field)) for field in
                          ('shapes','rows','dtypes','backends','cache_modes','modes'))
        if (count > 2048 or max(map(max,args.shapes)) > 32768 or max(args.rows)>64 or
                max(args.samples,args.warmup)>10000 or args.steps>256 or args.max_pool>128 or
                args.chunk_rows>256 or args.pool_mib>4096 or args.max_bytes>4*1024**3):
            raise ValueError('workload exceeds lab limits')
    except ValueError as e:
        parser.error(str(e))
    return args


def main(argv=None):
    args=parse_args(argv)
    cases=build_cases(args)
    evidence=Evidence(args.output,args,cases)
    if args.plan_only:
        for case in cases:
            evidence.case(case,'planned','MLX not imported; not an execution result')
        evidence.finish('plan_only')
        return 0
    probe_stage = 'import_or_device'
    try:
        import mlx.core as mx
        evidence.manifest['default_device_before_selection']=str(mx.default_device())
        if not mx.metal.is_available():
            raise RuntimeError('MLX reports Metal unavailable; no CPU fallback labeled as GPU')
        mx.set_default_device(mx.gpu)
        stream=mx.new_stream(mx.gpu)
        evidence.manifest['device']=dict(selected=str(mx.default_device()),stream_device=str(stream.device),
                                        details=mx.device_info(mx.gpu))
        probe_stage = 'execution'
        with mx.stream(stream):
            probe=mx.ones((8,8),dtype=mx.float32) @ mx.ones((8,8),dtype=mx.float32)
            mx.eval(probe)
            mx.synchronize(stream)
            if probe.tolist()!=[[8.0]*8 for _ in range(8)]:
                raise RuntimeError('Metal probe returned incorrect output')
        evidence.manifest['metal_probe_passed']=True
        evidence.save()
    except Exception:
        error=traceback.format_exc()
        (evidence.dest/'device-error.txt').write_text(error)
        unavailable = probe_stage == 'import_or_device'
        evidence.manifest['failures'].append('mlx_or_metal_unavailable' if unavailable else 'metal_probe_failed')
        for case in cases:
            evidence.case(case,'skipped' if unavailable else 'validation_failed',
                          'MLX/Metal unavailable; see device-error.txt' if unavailable
                          else 'Metal probe failed; see device-error.txt')
        evidence.finish('blocked_device' if unavailable else 'failed_probe')
        print('MLX unavailable. See private device-error.txt in output.',file=sys.stderr)
        return 2 if unavailable else 1
    try:
        oracle=compile_oracle(evidence)
        # MLX memory limit is a guideline. Do not change global OS/wired limits.
        evidence.manifest['previous_mlx_memory_limit']=mx.set_memory_limit(args.max_bytes)
        evidence.manifest['previous_mlx_cache_limit']=mx.set_cache_limit(min(args.max_bytes//8,256*1024**2))
        evidence.save()
        fixture_ok={}
        with mx.stream(stream):
            for dtype,backend in itertools.product(args.dtypes,args.backends):
                try:
                    fixture_ok[dtype,backend]=fixtures(mx,oracle,evidence,dtype,backend,stream,args.chunk_rows)
                except Exception:
                    fixture_ok[dtype,backend]=False
                    evidence.event('errors.jsonl',dict(stage='fixtures',dtype=dtype,backend=backend,error=traceback.format_exc()))
                if not fixture_ok[dtype,backend]:
                    evidence.manifest['failures'].append(f'fixtures/{dtype}/{backend}')
                evidence.save()
            for _,members in itertools.groupby(cases,key=lambda c:c.group):
                group=list(members)
                if not fixture_ok[group[0].dtype,group[0].backend]:
                    for case in group:
                        evidence.case(case,'validation_failed','fixture gate failed')
                    continue
                try:
                    print('group',group[0].group,flush=True)
                    run_group(mx,oracle,evidence,group,args,stream)
                except Exception:
                    evidence.event('errors.jsonl',dict(stage='group',group=str(group[0].group),error=traceback.format_exc()))
                    evidence.manifest['failures'].append(str(group[0].group))
                    done={c['case_id'] for c in evidence.manifest['cases']}
                    for case in group:
                        if case.key not in done:
                            evidence.case(case,'runtime_failed','group error; see errors.jsonl')
                gc.collect()
                mx.synchronize(stream)
                mx.clear_cache()
        statuses={c['status'] for c in evidence.manifest['cases']}
        incomplete='skipped' in statuses
        failed=bool(evidence.manifest['failures'])
        evidence.finish('failed' if failed else ('partial' if incomplete else 'complete'))
        return 1 if failed else (2 if incomplete else 0)
    except Exception:
        evidence.manifest['failures'].append(traceback.format_exc())
        done={c['case_id'] for c in evidence.manifest['cases']}
        for case in cases:
            if case.key not in done:
                evidence.case(case,'runtime_failed','run aborted; see manifest failures')
        evidence.finish('failed')
        raise


if __name__=='__main__':
    sys.exit(main())
