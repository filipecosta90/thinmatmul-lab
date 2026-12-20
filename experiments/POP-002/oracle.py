"""Independent binary32 oracle. Direct exact dots and nearest-value search."""
from random import Random
import struct
import subprocess

ONE = 0x3f800000
MAX = 0x7f7fffff
SIGN = 1 << 31


def units(bits):
    """Integer multiple of the smallest positive binary32 subnormal."""
    exponent, fraction = divmod(bits & (SIGN - 1), 1 << 23)
    if exponent == 255:
        raise ValueError('nonfinite reference input')
    value = ((fraction + (1 << 23)) << (exponent - 1)) if exponent else fraction
    return -value if bits & SIGN else value


def nearest(total):
    """Find adjacent encodings by binary search. Scale products by 2^298."""
    sign = SIGN if total < 0 else 0
    total = abs(total)
    lo, hi = 0, MAX + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if (units(mid) << 149) <= total:
            lo = mid
        else:
            hi = mid
    below = total - (units(lo) << 149)
    # The next ideal finite magnitude above FLT_MAX would be 2^128.
    above = ((units(hi) << 149) if hi <= MAX else (1 << 426)) - total
    if above < below or (above == below and lo & 1):
        return sign | hi
    return sign | lo


def exact(a, x, n):
    weights = list(map(units, a))
    inputs = list(map(units, x))
    return [nearest(sum(weights[row*n+i] * inputs[2*i+col] for i in range(n)))
            for row in range(n) for col in range(2)]


def identities():
    for exponent in range(-149, 128):
        power = (exponent+127) << 23 if exponent >= -126 else 1 << (exponent+149)
        for v in (power, power | SIGN):
            yield [ONE, ONE, ONE, v]
            yield [ONE, ONE, v, ONE]
    for v in (MAX, MAX | SIGN):
        yield [1, v, v, 1]
        yield [v, 1, 1, v]


def mixed():
    half = ONE - (1 << 23)
    # Subnormal, minimum-normal, ordinary and overflow midpoints, both signs.
    for sign in (0, SIGN):
        for v in (1, 3, 0x00ffffff, 0x01000001, MAX):
            yield 2, [half, 0, 0, ONE], [v | sign, 3 | sign, ONE, MAX]
        for v in (ONE, ONE+1, MAX):
            for delta in (-1, 0, 1):
                gap = ((103 if v != MAX else 230) << 23) + delta
                yield 2, [ONE, ONE, ONE, ONE | SIGN], [v | sign, v, gap | sign, gap]
    # Cancel two products larger than FLT_MAX, retaining a subnormal residual.
    for sign in (0, SIGN):
        yield (4, [MAX, ONE | sign, MAX | SIGN, 0]*4,
               [MAX, MAX, 1, ONE, MAX, MAX, 0, 0])
    rng = Random(20261218)
    hard = [0, 1, 2, 0x007fffff, 0x00800000, ONE-1, ONE, ONE+1, MAX-1, MAX]
    for n in (2, 4, 6, 8, 10, 14, 32):
        for trial in range(32):
            def word():
                mag = rng.choice(hard) if trial % 2 else rng.randrange(MAX+1)
                return mag | rng.choice((0, SIGN))
            yield n, [word() for _ in range(n*n)], [word() for _ in range(2*n)]
    # Largest permitted reduction, overflow in one column, exact cancellation in the other.
    yield 768, [MAX]*(768*768), [MAX, MAX, MAX, MAX | SIGN]*384


def challenge(binary):
    data = bytearray(4)
    expected = []
    count = 0

    def add(n, a, x, out):
        nonlocal count
        count += 1
        data.extend(struct.pack('=I', n))
        for words in (a, x):
            data.extend(struct.pack(f'={len(words)}I', *words))
        expected.extend(out)

    for x in identities():
        add(2, [ONE, 0, 0, ONE], x, x)
    identity = len(expected)
    for n, a, x in mixed():
        add(n, a, x, exact(a, x, n))
    struct.pack_into('=I', data, 0, count)
    raw = subprocess.run([binary], input=data, stdout=subprocess.PIPE,
                         check=True, timeout=90).stdout
    actual = struct.unpack(f'={len(expected)}I', raw)
    return identity, len(expected)-identity, sum(a != b for a, b in zip(actual, expected))
