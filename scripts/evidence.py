"""I/O limits for local benchmark evidence in a trusted, stationary directory."""
import csv
import json
import re
import stat
from pathlib import Path


def label(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,119}', value):
        raise ValueError('invalid run label')
    return value


def bounded(path, limit=16 * 1024**2):
    path = Path(path)
    if path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise ValueError('unexpected directory symlink')
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_size > limit:
        raise ValueError('expected bounded regular file')
    return path


def read_json(path):
    return json.loads(bounded(path, 4 * 1024**2).read_text())


def read_csv(path):
    with bounded(path).open(newline='') as stream:
        reader = csv.reader(stream)
        fields = next(reader, [])
        if not 1 <= len(fields) <= 64 or len(set(fields)) != len(fields):
            raise ValueError('invalid CSV header')
        rows = []
        for row in reader:
            if len(row) != len(fields) or len(rows) >= 90000:
                raise ValueError('invalid CSV row or row count')
            rows.append(dict(zip(fields, row)))
        return rows


def limits(n, k, pool, trials, resamples):
    for value, cap in zip((n, k, pool, trials, resamples), (32768, 32768, 128, 10000, 10000)):
        if type(value) is not int or not 1 <= value <= cap:
            raise ValueError('workload outside lab limits')
    if not 100 <= resamples or trials * resamples > 10_000_000:
        raise ValueError('invalid bootstrap size')


def write_json(path, value):
    data = json.dumps(value, indent=2, allow_nan=False)
    with path.open('x') as stream:
        stream.write(data + '\n')
