"""python -m unittest discover tests        Needs no graphics card, no scan and no weights."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ink3d.match import Transform, cubes, fit, turn
from ink3d.sheet import layers_along, load_mesh, save_mesh


class Scan:
    """A made-up scan in memory with the same reading function as Volume."""

    def __init__(self, x):
        self.x, self.shape, self.level = x.astype(np.uint8), x.shape, 0

    def read(self, lo, hi):
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        out = np.zeros(hi - lo, np.uint8)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (a < b).all():
            out[tuple(slice(p, q) for p, q in zip(a - lo, b - lo))] = self.x[tuple(slice(p, q) for p, q in zip(a, b))]
        return out


class Move(unittest.TestCase):
    def test_between_heights(self):
        a, b = np.eye(3, 4), np.eye(3, 4)
        b[:, 3] = 0, 10, -20
        t = Transform([100, 200], [a, b])
        p = np.array([[50.0, 1, 1], [150, 1, 1], [175, 1, 1], [900, 1, 1]])
        self.assertTrue(np.allclose(t.move(p) - p, [[0, 0, 0], [0, 5, -10], [0, 7.5, -15], [0, 10, -20]]))
        self.assertEqual(t.move(p.reshape(2, 2, 3)).shape, (2, 2, 3))

    def test_saved_and_loaded(self):
        t = Transform([0, 50], [np.c_[turn(0.3, True), [1, 2, 3]], np.c_[turn(0.4, True), [3, 2, 1]]])
        with tempfile.TemporaryDirectory() as d:
            t.save(Path(d) / "t.json", about="test")
            p = np.random.default_rng(0).uniform(0, 60, (50, 3))
            self.assertLess(abs(Transform.load(Path(d) / "t.json").move(p) - t.move(p)).max(), 1e-3)

    def test_finds_a_known_move(self):
        rng = np.random.default_rng(1)
        a = gaussian_filter(rng.normal(size=(120, 120, 120)), 2)
        a = ((a - a.min()) / np.ptp(a) * 200 + 20).astype(np.uint8)
        m = np.c_[turn(0.05, False) * 1.03, [4, -3, 6]]  # A to B
        back = np.linalg.inv(np.vstack([m, [0, 0, 0, 1]]))
        grid = np.stack(np.indices((130, 130, 130)), -1).reshape(-1, 3)
        b = map_coordinates(a, (grid @ back[:3, :3].T + back[:3, 3]).T, order=1).reshape(130, 130, 130)
        guess = Transform([0], [np.c_[turn(0.05, False) * 1.03, [2, -1, 4]]])  # two voxels off each way
        p, q, r = cubes(Scan(a), Scan(b), guess, rng.uniform(35, 85, (40, 3)), 8, 5)
        self.assertGreater(np.median(r), 0.95)
        t, used = fit(p, q, [0.0], 1.0)
        self.assertGreater(used.mean(), 0.8)
        corners = rng.uniform(30, 90, (100, 3))
        self.assertLess(np.linalg.norm(t.move(corners) - (corners @ m[:, :3].T + m[:, 3]), axis=1).max(), 0.5)


class Sheet(unittest.TestCase):
    def test_layers_along_a_tilted_sheet(self):
        n = np.array([0.0, 0.8, 0.6])
        z = np.stack(np.indices((60, 80, 80)), -1) - 40.0
        scan = Scan((100 + 5 * (z @ n)).clip(1, 255))  # grey rises by 5 for each voxel along n
        i, j = np.meshgrid(np.arange(10.0, 51, 10), np.arange(-20.0, 21, 10), indexing="ij")
        points = np.stack([i, 40 - 0.6 * j, 40 + 0.8 * j], -1)  # the sheet where the grey is 100, a grid point every 10 voxels
        layers, seen = layers_along(scan, points, np.ones(i.shape, bool), 10.0, workers=2)
        self.assertEqual(layers.shape, (17, 40, 40))
        self.assertTrue(seen.all())
        grey = layers.mean((1, 2))
        self.assertAlmostEqual(grey[8], 100, delta=1)
        self.assertTrue(np.allclose(abs(np.diff(grey)), 5, atol=0.3))
        moved = layers_along(scan, points, np.ones(i.shape, bool), 10.0, shift=3, workers=2)[0].mean((1, 2))
        self.assertTrue(np.allclose(moved[:-3], grey[3:], atol=0.6))

    def test_mesh_saved_and_loaded(self):
        p = np.random.default_rng(2).uniform(1, 500, (6, 7, 3))
        valid = np.ones((6, 7), bool)
        valid[2, 3] = False
        with tempfile.TemporaryDirectory() as d:
            save_mesh(Path(d) / "m", p, valid, 20.0, scan="made up")
            q, ok, step = load_mesh(Path(d) / "m")
        self.assertTrue((ok == valid).all())
        self.assertAlmostEqual(step, 20, places=3)
        self.assertLess(abs(q[ok] - p[ok]).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
