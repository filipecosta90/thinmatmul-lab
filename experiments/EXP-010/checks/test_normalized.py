"""Public API regressions for dimensions coalesced by raw array iteration."""
import unittest
import numpy as np


class Normalized(unittest.TestCase):
    def test_matched_negative(self):
        for so, do in (("C","F"), ("F","C")):
            for a,b in ((-1,1),(1,-1),(-1,-1)):
                x = np.empty((65,79), dtype="f", order=so)[::a,::b]
                y = np.empty(x.shape, dtype="f", order=do)[::a,::b]
                raw = np.random.default_rng(77).integers(0,2**32,x.shape,dtype="u4")
                x.view("u4")[...] = raw
                x.flags.writeable = False
                with np.errstate(all="raise"):
                    np.copyto(y,x,where=np.bool_(True))
                np.testing.assert_array_equal(y.view("u4"),raw)

    def test_collapsed(self):
        for reverse in (False, True):
            for shape in ((7,11,65),(1,7,11,65),(1,5,13,7,11)):
                rows = int(np.prod(shape[:-1]))
                count = rows*shape[-1]
                storage = np.random.default_rng(33).integers(0,2**32,count,dtype="u4")
                flat = storage.view("f")
                x = flat.reshape(shape)
                y = np.empty((shape[-1],rows), dtype="f").T.reshape(shape)
                self.assertTrue(np.shares_memory(y, y.base))
                if reverse:
                    y.view('u4')[...] = x.view('u4')
                    x,y = y,x
                    y.fill(0)
                oracle = x.view("u4").copy()
                with np.errstate(all="raise"):
                    y[...] = x
                np.testing.assert_array_equal(y.view("u4"),oracle)

    def test_overlapping_views(self):
        for step in (1, -1):
            for offset in (1, 128, 2079):
                rng = np.random.default_rng(19)
                n = 67*79
                raw = rng.integers(0, 2**32, n+offset, dtype="u4")
                x = raw[:n].view("f").reshape(67,79)[::step]
                y = raw[offset:].view("f").reshape(79,67).T[::step]
                oracle = x.view("u4").copy()
                left = raw[:offset].copy()
                with np.errstate(all="raise"):
                    np.copyto(y,x)
                np.testing.assert_array_equal(y.view("u4"),oracle)
                np.testing.assert_array_equal(raw[:offset],left)


if __name__ == "__main__":
    unittest.main()
