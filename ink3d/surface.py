"""A labelled sheet of PHerc. 0841 that the organisers traced on the coarse scan itself.

The map has one pixel per coarse voxel, the same canvas as their published 9.4 um readings. The hand labels were drawn on
the 2.4 um canvas of the same sheet, tied to this one by matching both copies of the mesh in space.
"""
from __future__ import annotations

import numpy as np
import tifffile
import zarr
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .scrolls import PAIRS, apply, published_transform
from .volume import DATA

GRID = 20  # canvas pixels per mesh point


class Sheet:
    """pos (z,y,x coarse voxels), normal, label (1 ink, 0 blank, -1 not marked), each per map pixel."""

    def __init__(self, folder, scan="20250821151531-9.366um", fine="20260319124803-2.403um"):
        self.dir = DATA / "segments" / folder
        m = next((self.dir / "mesh").glob(f"*-on-{scan}.tifxyz"))
        g = np.stack([tifffile.imread(m / f"{c}.tif") for c in "zyx"], -1).astype(np.float64)
        ok = (g > 0).all(-1)
        self.shape = (g.shape[0] * GRID, g.shape[1] * GRID)
        self.zoom, self.offset = self._fit(g, ok, fine)  # fine canvas pixel = zoom * map pixel + offset
        lab = next((self.dir / "ink-labels").glob(f"*{fine.split('-')[0]}/*"))
        ink, sup = (zarr.open_array(lab / f"{n}.zarr" / "2", mode="r")[:] > 0 for n in ("inklabels", "supervision"))
        r, c = (np.arange(n) for n in self.shape)
        a, b = (np.clip(np.round((x * z + o - 1.5) / 4).astype(int), 0, n - 1) for x, z, o, n in zip((r, c), self.zoom, self.offset, ink.shape))
        self.label = np.where(sup[np.ix_(a, b)], ink[np.ix_(a, b)], -1).astype(np.int8)
        rc = np.meshgrid(r / GRID, c / GRID, indexing="ij")
        self.ok = map_coordinates(ok.astype(np.float32), rc, order=1, mode="nearest") > 0.999
        self.pos = np.stack([map_coordinates(g[..., i], rc, order=1, mode="nearest") for i in range(3)], -1).astype(np.float32)
        n = np.cross(np.gradient(self.pos, 8, axis=0), np.gradient(self.pos, 8, axis=1))
        self.normal = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)).astype(np.float32)

    def _fit(self, g, ok, fine):
        """Match mesh points of the coarse and the fine copy of the sheet in space, and fit canvas to canvas."""
        m = next(p for p in (self.dir / "mesh").glob(f"*-on-{fine}.tifxyz"))
        f = np.stack([tifffile.imread(m / f"{c}.tif") for c in "zyx"], -1).astype(np.float64)
        to_coarse = published_transform("PHerc0841", PAIRS["PHerc0841"].fine, PAIRS["PHerc0841"].coarse)
        P, Q = np.argwhere(ok), np.argwhere((f[..., 1:] > 0).all(-1))
        dist, j = cKDTree(apply(to_coarse, f[tuple(Q.T)])).query(g[tuple(P.T)])
        k = dist < 4
        out = []
        for a in (0, 1):
            y, x = Q[j][k][:, a].astype(float), P[k][:, a].astype(float)
            for _ in range(6):
                c = np.polyfit(x, y, 1)
                e = np.abs(y - np.polyval(c, x))
                h = e < max(2 * np.median(e), 1)
                x, y = x[h], y[h]
            out.append(c)
        return np.array([c[0] for c in out]), np.array([c[1] * GRID for c in out])

    def reading(self, name):
        """An organisers' published reading, on this map."""
        f = next((self.dir / "ink-detection").glob(f"*{name}*.tif"))
        v = tifffile.imread(f)
        assert v.shape == self.shape, (name, v.shape, self.shape)
        return v
