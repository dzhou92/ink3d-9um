"""python -m unittest discover tests        Needs no graphics card, no scan and no weights."""

import unittest

import numpy as np

from ink3d.match import Transform, turn
from ink3d.place import by_patches, by_profile
from tests.test_sheets import Scan


def surface(z, x):
    """A curved sheet of papyrus: its y at each z and x."""
    return 100 + 0.0015 * (z - 100) ** 2 - 0.002 * (x - 90) ** 2 + 0.05 * (z - 100)


def normal(z, x):
    n = np.stack([-0.003 * (z - 100) - 0.05, np.ones(len(z)), 0.004 * (x - 90)], -1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def scan():
    z, y, x = np.indices((200, 200, 200)).astype(float)
    d = y - surface(z, x)  # grey as across a real sheet: dark before it, bright in it
    noise = np.random.default_rng(0).normal(0, 10, d.shape)
    return Scan(np.clip(100 - 30 * np.exp(-((d + 4) ** 2) / 8) + 25 * np.exp(-((d - 2) ** 2) / 14) + noise, 1, 255))


class Place(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        z, x = rng.uniform(52, 148, (2, 900))
        self.here, self.across = np.stack([z, surface(z, x), x], -1), normal(z, x)
        self.true = np.c_[turn(2.0, True) * 0.92, [170, 30, 220]]  # from the sheets' own scan to this one
        back = np.linalg.inv(self.true[:, :3])
        self.points, self.normals = (self.here - self.true[:, 3]) @ back.T, self.across @ back.T
        self.sheet = np.where(z < 100, "low", "high")
        self.normals[self.sheet == "low"] *= -1  # a sheet's normals may point either way

    def miss(self, t):
        return np.abs(((t.move(self.points) - self.here) * self.across).sum(1))

    def start(self, w=0.01, shift=(0, 3, 0)):
        return Transform([0], [np.c_[turn(w, False) @ self.true[:, :3], turn(w, False) @ self.true[:, 3] + shift]])

    def test_patches_bring_sheets_back(self):
        t0 = self.start()
        self.assertGreater(np.median(self.miss(t0)), 1.5)
        heights = np.sort(np.quantile(self.points[:, 0], (0.05, 0.95)))
        t, side, report = by_patches(scan(), t0, self.points, self.normals, self.sheet, heights, per=400, say=lambda *_: None)
        self.assertLess(np.quantile(self.miss(t), 0.9), 0.7)
        self.assertEqual(side["low"], -side["high"])
        self.assertLessEqual(report["low"]["off_middle"], 1)

    def test_profile_gets_nearer(self):
        t0 = self.start(0.0, (0, 5, 0))
        t, value = by_profile(
            scan(), t0, self.points, self.normals, self.sheet, 60, 40, 60, (0.002, 4.0, 0.0005), say=lambda *_, **__: None
        )
        self.assertLess(np.median(self.miss(t)), 1.5)


if __name__ == "__main__":
    unittest.main()
