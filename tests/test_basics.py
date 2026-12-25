"""python -m unittest discover tests        Needs no graphics card, no scan and no weights."""

import unittest
import numpy as np, torch
from ink3d.follow import REACH, SIDE, STEP, Follower
from ink3d.trace import angles, layer, summary, surface

rng = np.random.default_rng(0)


def layers(shape, normal, bend=0.0, period=10.0):
    """A made-up scan: sheets every `period` voxels across `normal`, bent by `bend` along the sheet."""
    p = np.stack(np.indices(shape), -1) - (np.array(shape) - 1) / 2
    n = np.asarray(normal, float)
    along = np.cross(n, (1.0, 0, 0))
    along /= max(np.linalg.norm(along), 1e-9)
    h = p @ n + bend * (p @ along) ** 2
    return (130 + 70 * np.cos(2 * np.pi * h / period) + rng.normal(0, 5, shape)).clip(1, 255).astype(np.uint8), h


def unit(*v):
    return np.array(v, float) / np.linalg.norm(v)


class Trace(unittest.TestCase):
    def test_direction(self):
        for n in (unit(1, 0, 0), unit(0, 1, 2), unit(1, -2, 1)):
            v, clear = layer(layers((48,) * 3, n)[0])
            self.assertGreater(abs(v @ n), 0.999)
            self.assertGreater(clear, 0.9)

    def test_empty(self):
        self.assertIsNone(layer(np.zeros((48,) * 3)))

    def test_good_and_bad_sheet(self):
        n = unit(0, 1, 0)
        x = layers((160,) * 3, n)[0]
        read = lambda lo, hi: x[tuple(slice(*q) for q in zip(lo, hi))]
        a, b = np.meshgrid(np.arange(30.0, 130, 5), np.arange(30.0, 130, 5), indexing="ij")
        p, q = surface(a, np.full_like(a, 80), b)
        good = summary(angles(read, p[::9], q[::9]))
        p, q = surface(a, b, np.full_like(a, 80))
        bad = summary(angles(read, p[::9], q[::9]))
        self.assertEqual(good["verdict"], "follows the papyrus")
        self.assertLess(good["middle_angle"], 3)
        self.assertEqual(bad["verdict"], "cuts across the layers")
        self.assertGreater(bad["middle_angle"], 87)

    def test_holes_in_the_mesh(self):
        a, b = np.meshgrid(np.arange(10.0, 60, 5), np.arange(10.0, 60, 5), indexing="ij")
        y = np.full_like(a, 30)
        y[4, 4] = -1
        p, n = surface(a, y, b)
        self.assertTrue((np.abs(p[:, 1] - 30) < 1e-6).all())
        self.assertTrue(np.allclose(np.abs(n[:, 1]), 1))


class Follow(unittest.TestCase):
    """The reader is replaced by one that returns the grey value of the middle layer: a flat layer must give one grey value."""

    def run_on(self, bend, curve):
        n = unit(1, 1.5, 2)
        x, h = layers((SIDE,) * 3, n, bend, 24.0)
        f = Follower(device="cpu")
        seen = lambda t: t[:, t.shape[1] // 2] if t.ndim == 4 else t[:, 0, t.shape[2] // 2]
        l, R, height, flat = f(torch.from_numpy(x), seen, torch.tensor([1.0, 1.5, 2.0]), curve=curve)
        return n, h, f, l, R, height, flat

    def test_layers_become_flat(self):
        c = SIDE // 2
        far = {}
        for curve in (True, False):
            *_, flat = self.run_on(4e-4, curve)
            m = flat[flat.shape[0] // 2, c - 90 : c + 90 : 6, c - 90 : c + 90 : 6]
            far[curve] = float(m.std())
        self.assertLess(far[True], 20)
        self.assertGreater(far[False], 2 * far[True])

    def test_direction_and_way_back(self):
        n, h, f, l, R, height, _ = self.run_on(0.0, True)
        self.assertGreater(float(R[0] @ torch.tensor(n, dtype=torch.float32)), 0.999)  # towards the centre, not away from it
        mid = (SIDE - 1) / 2
        p = torch.tensor([[mid] * 3], dtype=torch.float32)
        d = torch.tensor(n * 8, dtype=torch.float32)
        w0, w1 = f.locate(p, R, height)[0], f.locate(p + d, R, height)[0]
        self.assertAlmostEqual(float(w0[0]), REACH / STEP, delta=0.3)
        self.assertAlmostEqual(float(w1[0] - w0[0]), 8 / STEP, delta=0.1)


if __name__ == "__main__":
    unittest.main()
