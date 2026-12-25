"""Labelled crops of coarse scans."""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from .scrolls import PAIRS, volume_path
from .volume import DATA, Volume

POOLED = {"PHerc1667": "20251217075048", "PHercParis4": "20260411134726"}  # fine scans read at level 2 (~9.6 um)
CELL = 32


class RamCache(Volume):
    """Volume that also keeps recent chunks in memory."""

    def __init__(self, path, level, limit_gb):
        super().__init__(path, level)
        self._ram, self._lock, self._n = OrderedDict(), threading.Lock(), int(limit_gb * 1e9 / 128**3)

    def _load(self, c):
        with self._lock:
            if c in self._ram:
                self._ram.move_to_end(c)
                return self._ram[c]
        a = super()._load(c)
        with self._lock:
            self._ram[c] = a
            while len(self._ram) > self._n:
                self._ram.popitem(last=False)
        return a


def coarse_volume(scroll, ram_gb=0.0):
    path, lvl = (volume_path(scroll, PAIRS[scroll].coarse), 0) if scroll in PAIRS else (volume_path(scroll, POOLED[scroll]), 2)
    return RamCache(path, lvl, ram_gb) if ram_gb else Volume(path, lvl)


class Labels:
    """Label voxels of one scroll on the coarse grid, with lookup by box."""

    def __init__(self, scroll, z_keep=None):
        files = sorted((DATA / "labels9").glob(f"{scroll}.*of*.npz"))
        parts = {f.name.split(".")[1].split("of")[1] for f in files}
        if len(parts) != 1 or len(files) != int(next(iter(parts))):
            raise FileNotFoundError(f"{scroll}: label parts missing or mixed: {[f.name for f in files]}")
        d = [np.load(f) for f in files]
        self.zyx, self.grown, self.row, self.ink = (np.concatenate([x[k] for x in d]) for k in ("zyx", "grown", "row", "ink"))
        if z_keep is not None:
            k = z_keep(self.zyx[:, 0])
            self.zyx, self.grown, self.row, self.ink = self.zyx[k], self.grown[k], self.row[k], self.ink[k]
        key = self._key(self.zyx // CELL)
        o = np.argsort(key, kind="stable")
        self.zyx, self.grown, self.row, self.ink, self.key = self.zyx[o], self.grown[o], self.row[o], self.ink[o], key[o]
        self.pools = []
        for cls in (self.ink >= 0.5, self.ink < 0.5):
            i = np.flatnonzero(cls)
            i = i[np.argsort(self.row[i], kind="stable")]
            r = self.row[i]
            s = np.flatnonzero(np.r_[True, r[1:] != r[:-1]]) if len(i) else np.zeros(0, int)
            self.pools.append((i, s, np.r_[s[1:], len(i)] if len(i) else s))

    @staticmethod
    def _key(c):
        c = c.astype(np.int64)
        return (c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]

    def box(self, lo, size):
        a, b = lo // CELL, (lo + size - 1) // CELL + 1
        g = np.stack(np.meshgrid(*[np.arange(p, q) for p, q in zip(a, b)], indexing="ij"), -1).reshape(-1, 3)
        g = g[(g >= 0).all(1)]
        k = self._key(g)
        s, e = np.searchsorted(self.key, k), np.searchsorted(self.key, k, "right")
        i = np.concatenate([np.arange(x, y) for x, y in zip(s, e) if y > x] or [np.zeros(0, int)])
        p = self.zyx[i] - lo
        return i[((p >= 0) & (p < size)).all(1)]

    def anchor(self, rng, ink):
        i, s, e = self.pools[0 if ink else 1]
        k = rng.integers(len(s))
        return self.zyx[i[rng.integers(s[k], e[k])]]


def crop(vol, lab, rng, side, ink):
    lo = lab.anchor(rng, ink) - side // 2 + rng.integers(-side // 4, side // 4 + 1, 3)
    x = vol.read(lo, lo + side)
    i = lab.box(lo, side)
    p = lab.zyx[i] - lo
    tot, cnt = np.zeros((side,) * 3, np.float32), np.zeros((side,) * 3, np.float32)
    np.add.at(tot, tuple(p.T), lab.ink[i])
    np.add.at(cnt, tuple(p.T), 1)
    return x, np.where(cnt > 0, tot / np.maximum(cnt, 1), -1).astype(np.float32)
