"""Numerical and layout checks for the two-row FP32 experiment."""


def _sparse(np, ordered):
    # Put the significant terms last. A further +0 could erase a negative
    # zero. Reducing independent lanes can also round the product early or
    # add the unit after the large terms cancel, both legal for BLAS.
    big, eps, tiny = 2**24, 2**-23, 2**-149
    cases = (
        # name, X suffix, W suffix, ordered FMA result, other BLAS result
        ("subnormal", [tiny], [1], tiny, tiny),
        ("underflow", [tiny], [0.25], 0.0, 0.0),
        ("fused", [1, 1 + eps], [-1, 1 - eps], -(eps**2), 0.0),
        ("round-first", [big, 1, -big], [1, 1, 1], 0.0, 1.0),
        ("cancel-first", [big, -big, 1], [1, 1, 1], 1.0, 0.0),
    )
    count = 0
    for k in range(256, 2049, 256):
        x = np.zeros((2, k), "f")
        for n in range(256, 2049, 128):
            cols = [0, n // 4 - 1, n // 4, n - 1]
            w = np.zeros((n, k), "f")
            for name, a, b, expected, other in cases:
                x.fill(0)
                w[cols] = 0
                x[0, -len(a):] = a
                x[1] = -x[0]
                w[cols, -len(b):] = b
                with np.errstate(under="ignore"):
                    y = x @ w.T
                probe = y[:, cols].copy()
                y[:, cols] = 0
                assert not y.any(), (name, n, k)
                ref = np.array([[expected], [-expected]], "f")
                if ordered:
                    assert (probe == ref).all(), (name, n, k)
                    if name == "underflow":
                        signs = np.signbit(probe)
                        assert (signs == np.signbit(ref)).all(), (name, n, k)
                    elif name == "round-first":
                        # Exact cancellation rounds to positive zero in both rows.
                        assert not np.signbit(probe).any(), (name, n, k)
                else:
                    alt = np.array([[other], [-other]], "f")
                    assert ((probe == ref) | (probe == alt)).all(), (name, n, k)
                count += 1
    return count


def _exceptional(np, n, k):
    # Give every unaffected column a distinct finite result. Compare NaN
    # locations without assuming a payload or exception reporting policy.
    x = np.zeros((2, k), "f")
    x[:, 0] = [1, -1]
    x[:, -2:] = [[2, 2], [0, -2]]
    w = np.zeros((n, k), "f")
    w[:, 0] = np.arange(1, n + 1)
    cases = (
        (-1, np.nan, [np.nan, np.nan]),
        (-1, np.inf, [np.inf, -np.inf]),
        (-2, -np.inf, [-np.inf, np.nan]),
        (-1, np.finfo("f").max, [np.inf, -np.inf]),
    )
    count = 0
    for col in (0, n // 4 - 1, n // 4, n - 1):
        for index, value, expected in cases:
            w[col, index] = value
            ref = np.stack((w[:, 0], -w[:, 0]))
            ref[:, col] = expected
            with np.errstate(invalid="ignore", over="ignore"):
                y = x @ w.T
            assert np.array_equal(y, ref, equal_nan=True), (n, k, col, value)
            w[col, index] = 0
            count += 1
    return count


def _exact(np, x, w):
    # The small integers keep even the largest partial sums exact in FP32.
    return np.einsum("ij,kj->ik", x.astype("i8"), w.astype("i8"), optimize=False)


def _overlap(np, rng, n, k):
    # Rectangular products. Write across the split in W or one float into
    # X, checking all storage outside the result against the original.
    count = 0
    for target in ("x", "w"):
        x = rng.integers(-8, 9, (2, k)).astype("f")
        w = rng.integers(-8, 9, (n, k)).astype("f")
        ref = _exact(np, x, w)
        x_ref, w_ref = x.copy(), w.copy()
        if target == "x":
            buf, before, start = x, x_ref, 1
        else:
            buf, before, start = w, w_ref, (n // 4) * k - n
        region = slice(start, start + 2 * n)
        out = buf.reshape(-1)[region].reshape(2, n)
        before.flat[region] = ref.ravel()
        assert np.matmul(x, w.T, out=out) is out
        assert np.array_equal(x, x_ref) and np.array_equal(w, w_ref), (target, n, k)
        count += 1
    return count


def _rejections(np, rng):
    # Probe shape limits and divisibility. These check numerical results.
    # NumPy may buffer noncontiguous operands before dispatch.
    count = 0
    for n, k in ((128, 256), (2176, 256), (256, 128), (256, 2304),
                 (257, 256), (256, 257)):
        x = rng.integers(-8, 9, (2, k)).astype("f")
        w = rng.integers(-8, 9, (n, k)).astype("f")
        assert np.array_equal(x @ w.T, _exact(np, x, w)), (n, k)
        count += 1

    x = rng.integers(-8, 9, (2, 256)).astype("f")
    w = rng.integers(-8, 9, (384, 256)).astype("f")
    for a, b in ((x[:, ::-1], w), (x, w[::-1]), (x, w.copy(order="F")),
                 (np.broadcast_to(x[:1], x.shape), w)):
        assert np.array_equal(a @ b.T, _exact(np, a, b)), (a.strides, b.strides)
        count += 1
    buf = np.full((2, 768), -999, "f")
    out = buf[:, ::2]
    assert np.matmul(x, w.T, out=out) is out
    assert np.array_equal(out, _exact(np, x, w)) and (buf[:, 1::2] == -999).all()
    return count + 1


def run(np, *, ordered=False):
    """Return the number of products checked. Set ordered only for mixed runs."""
    if not __debug__:
        raise RuntimeError("Enable assertions for validation")
    rng = np.random.default_rng(952706)
    count = _sparse(np, ordered)
    for n, k in ((384, 512), (768, 2048)):  # NEON widths 24 and 16
        count += _exceptional(np, n, k)
        count += _overlap(np, rng, n, k)
    return count + _rejections(np, rng)
