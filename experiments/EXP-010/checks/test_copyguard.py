"""Public NumPy copy regression checks for local wheel comparisons.

Run with an isolated NumPy interpreter and -I -B. Use --all-payloads
to additionally stream every binary32 word through np.copyto both ways.
"""
import sys
import unittest

import numpy as np


DIRECTIONS = (("F", "C"), ("C", "F"))
F32 = np.dtype(np.float32)
OTHER = F32.newbyteorder("S")
# 4096 raw words, both signs and every exponent. The last exponent includes
# infinities, signaling and quiet NaNs. Never turn these into Python floats.
EDGES = np.array([
    (sign << 31) | (exponent << 23) | fraction
    for sign in (0, 1)
    for exponent in range(256)
    for fraction in (0, 1, 2, 0x3FFFFF, 0x400000, 0x400001, 0x555555, 0x7FFFFF)
], dtype=np.uint32)


def words(a):
    """Integer payload view preserving the array's declared byte order."""
    return a.view(np.dtype(np.uint32).newbyteorder(a.dtype.byteorder))


def seed(a):
    rng = np.random.default_rng(7119)
    values = rng.integers(0, 1 << 32, size=a.size, dtype=np.uint32)
    count = min(a.size, EDGES.size)
    values[:count] = EDGES[:count]
    words(a)[...] = values.reshape(a.shape)


def guarded(shape, order, dtype=F32, shift=0):
    size = shape[0] * shape[1] * 4
    raw = np.full(size + 768, 0xA5, dtype=np.uint8)
    offset = 256 + (-raw.ctypes.data % 128) + shift
    return raw, np.ndarray(shape, dtype=dtype, buffer=raw, offset=offset, order=order)


class CopyChecks(unittest.TestCase):
    def check_into(self, src, dst, source_bytes, dest_bytes, *, assign=False, **kwargs):
        # Build a byte-exact oracle using only integer paths. This also covers
        # destination padding, stride gaps and storage shared with the source.
        expected = dest_bytes.copy()
        region = np.ndarray(dst.shape, dtype=words(dst).dtype, buffer=expected,
                            offset=dst.ctypes.data - dest_bytes.ctypes.data, strides=dst.strides)
        if "where" in kwargs:
            region[...] = np.where(kwargs["where"], words(src), region)
        else:
            region[...] = words(src)
        before = source_bytes.copy() if source_bytes is not dest_bytes else None
        src.flags.writeable = False
        with np.errstate(all="raise"):
            if assign:
                dst[...] = src
            else:
                self.assertIsNone(np.copyto(dst, src, **kwargs))
        self.assertTrue(np.array_equal(dest_bytes, expected), "payload or destination guard changed")
        if before is not None:
            self.assertTrue(np.array_equal(source_bytes, before), "source storage changed")

    def copy_case(self, shape, so, do, *, sd=F32, dd=F32, shifts=(0, 0), **kwargs):
        a, x = guarded(shape, so, sd, shifts[0])
        b, y = guarded(shape, do, dd, shifts[1])
        seed(x)
        self.check_into(x, y, a, b, **kwargs)

    def test_bounds_and_tails(self):
        # Exercise 4096 independently on each axis to bound the working set.
        shapes = [(0, 65), (65, 0), (1, 91), (99, 1), (63, 64), (64, 63),
                  (64, 64), (65, 67), (127, 129), (768, 768),
                  (768, 3072), (3072, 768), (4095, 65), (65, 4095),
                  (4096, 64), (64, 4096), (4097, 67), (67, 4097)]
        # Every residue modulo 64 on both axes with a different permutation.
        shapes.extend((64 + i, 64 + (13*i + 23) % 64) for i in range(64))
        for so, do in DIRECTIONS:
            for shape in shapes:
                with self.subTest(shape=shape, source=so):
                    self.copy_case(shape, so, do)
                    self.copy_case(shape, so, do, shifts=(4, 12), assign=True)

    def test_public_allocating_paths(self):
        for so, do in DIRECTIONS:
            for shape in ((64, 64), (65, 99), (128, 257)):
                # Use a transposed view with a live base, as in W.T.copy().
                raw, base = guarded(shape[::-1], do, shift=4)
                src = base.T
                seed(src)
                src.flags.writeable = False
                before = raw.copy()
                expected = words(src).copy()
                convert = np.ascontiguousarray if do == "C" else np.asfortranarray
                methods = {
                    "ndarray.copy": lambda: src.copy(order=do),
                    "np.copy": lambda: np.copy(src, order=do),
                    "array": lambda: np.array(src, dtype=F32, order=do, copy=True),
                    "astype": lambda: src.astype(F32, order=do, copy=True),
                    "convert": lambda: convert(src),
                    "require": lambda: np.require(src, requirements=[do]),
                }
                for name, call in methods.items():
                    with self.subTest(shape=shape, source=so, method=name):
                        with np.errstate(all="raise"):
                            result = call()
                        self.assertEqual(result.dtype, F32)
                        self.assertEqual(result.shape, shape)
                        self.assertTrue(result.flags[do + "_CONTIGUOUS"])
                        self.assertFalse(np.shares_memory(src, result))
                        self.assertTrue(np.array_equal(words(result), expected))
                        self.assertTrue(np.array_equal(raw, before))

    def test_alignment_endian_and_same_layout(self):
        for so, do in DIRECTIONS:
            for shifts in ((4, 0), (0, 8), (12, 60), (1, 0), (0, 1), (2, 3), (3, 2)):
                with self.subTest(source=so, shifts=shifts):
                    self.copy_case((73, 91), so, do, shifts=shifts, casting="no")
            for sd, dd in ((OTHER, OTHER), (OTHER, F32), (F32, OTHER)):
                with self.subTest(source=so, sd=sd, dd=dd):
                    self.copy_case((67, 89), so, do, sd=sd, dd=dd, casting="equiv")
            self.copy_case((67, 89), so, so)

    def test_overlap_requires_original_source(self):
        shape = (65, 79)
        for so, do in DIRECTIONS:
            for delta in (-128, -4, 0, 4, 128):
                for assign in (False, True):
                    with self.subTest(source=so, delta=delta, assign=assign):
                        raw, x = guarded(shape, so)
                        seed(x)
                        offset = x.ctypes.data - raw.ctypes.data + delta
                        y = np.ndarray(shape, dtype=F32, buffer=raw, offset=offset, order=do)
                        self.assertTrue(np.shares_memory(x, y))
                        self.check_into(x, y, raw, raw, assign=assign)

    def test_strides_and_broadcast(self):
        for so, do in DIRECTIONS:
            for sx, sy in ((-1, 1), (1, -1), (-1, -1), (2, 1), (1, 2), (-2, 2)):
                with self.subTest(source=so, sx=sx, sy=sy):
                    a, x = guarded((65*abs(sx), 71), so)
                    b, y = guarded((65, 71*abs(sy)), do)
                    seed(x)
                    self.check_into(x[::sx, :], y[:, ::sy], a, b)
            for shape in ((1, 71), (65, 1), (1, 1)):
                for explicit in (False, True):
                    a, x = guarded(shape, so)
                    b, y = guarded((65, 71), do)
                    seed(x)
                    src = np.broadcast_to(x, y.shape) if explicit else x
                    self.check_into(src, y, a, b)

    def test_where_and_casting(self):
        shape = (77, 95)
        mask = (np.arange(77*95).reshape(shape) % 3) == 1
        for so, do in DIRECTIONS:
            for where in (False, True, mask, mask[::-1], mask[:1], mask[:, :1]):
                self.copy_case(shape, so, do, where=where)
            for src_type, dst_type, casting in (
                    (np.float64, np.float64, "no"), (np.int32, np.int32, "no"),
                    (np.float32, np.float64, "safe"), (np.float16, np.float32, "safe"),
                    (np.float64, np.float32, "same_kind"), (np.int32, np.float32, "unsafe"),
                    (np.float32, np.int16, "unsafe"), (np.complex64, np.complex64, "no")):
                with self.subTest(source=so, src=src_type, dst=dst_type, casting=casting):
                    integers = np.arange(77*95).reshape(shape) % 127 - 63
                    x = np.array(integers, dtype=src_type, order=so)
                    y = np.empty(shape, dtype=dst_type, order=do)
                    with np.errstate(all="raise"):
                        np.copyto(y, x, casting=casting)
                    self.assertTrue(np.array_equal(y, integers))

    def test_rejection_before_write(self):
        for so, do in DIRECTIONS:
            a, x = guarded((71, 79), so)
            b, y = guarded(x.shape, do)
            seed(x)
            before = b.copy()
            with self.assertRaises(ValueError):
                np.copyto(y, x[:-1])
            with self.assertRaises(ValueError):
                np.copyto(y, x, where=np.ones((70, 79), dtype=bool))
            with self.assertRaises(TypeError):
                np.copyto(y, np.ones(x.shape, dtype=np.float64, order=so), casting="no")
            y.flags.writeable = False
            with self.assertRaises(ValueError):
                np.copyto(y, x)
            self.assertTrue(np.array_equal(before, b))


if __name__ == "__main__" and "--all-payloads" in sys.argv:
    sys.argv.remove("--all-payloads")

    class ExhaustiveCopyChecks(unittest.TestCase):
        def test_every_binary32_payload(self):
            # Four 16 MiB arrays plus a bounded boolean comparison temporary.
            shape = (2048, 2048)
            count = shape[0] * shape[1]
            offsets = np.arange(count, dtype=np.uint32)
            expected = np.empty_like(offsets)
            storage = np.empty_like(offsets)
            for so, do in DIRECTIONS:
                src = storage.view(F32).reshape(shape, order=so)
                dst = np.empty(shape, dtype=F32, order=do)
                oracle = expected.reshape(shape, order=so)
                for start in range(0, 1 << 32, count):
                    np.add(offsets, np.uint32(start), out=expected)
                    storage[:] = expected
                    with np.errstate(all="raise"):
                        np.copyto(dst, src)
                    self.assertTrue(np.array_equal(words(dst), oracle), (so, start))
                    self.assertTrue(np.array_equal(storage, expected), (so, start))


if __name__ == "__main__":
    unittest.main()
