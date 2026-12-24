"""A labelled sheet of PHerc. 0841 that the organisers traced on the coarse scan itself.

The map has one pixel per coarse voxel, the same canvas as their published 9.4 um readings. The hand labels were drawn on
the 2.4 um canvas of the same sheet, which is this one enlarged by the published factor.
"""
from __future__ import annotations

import json

import numpy as np
import tifffile
import zarr
from scipy.ndimage import map_coordinates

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
        t2 = json.loads((next((self.dir / "mesh").glob(f"*-on-{fine}-t2.tifxyz")) / "meta.json").read_text())
        self.zoom = 1 / t2["scale"][0] / GRID  # fine canvas pixels per map pixel
        lab = next((self.dir / "ink-labels").glob(f"*{fine.split('-')[0]}/*"))
        ink, sup = (zarr.open_array(lab / f"{n}.zarr" / "2", mode="r")[:] > 0 for n in ("inklabels", "supervision"))
        r, c = (np.arange(n) for n in self.shape)
        a, b = (np.minimum((x * self.zoom / 4).astype(int), n - 1) for x, n in zip((r, c), ink.shape))
        self.label = np.where(sup[np.ix_(a, b)], ink[np.ix_(a, b)], -1).astype(np.int8)
        rc = np.meshgrid(r / GRID, c / GRID, indexing="ij")
        self.ok = map_coordinates(ok.astype(np.float32), rc, order=1, mode="nearest") > 0.999
        self.pos = np.stack([map_coordinates(g[..., i], rc, order=1, mode="nearest") for i in range(3)], -1).astype(np.float32)
        n = np.cross(np.gradient(self.pos, 8, axis=0), np.gradient(self.pos, 8, axis=1))
        self.normal = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)).astype(np.float32)

    def reading(self, name):
        """An organisers' published reading, on this map."""
        f = next((self.dir / "ink-detection").glob(f"*{name}*.tif"))
        v = tifffile.imread(f)
        assert v.shape == self.shape, (name, v.shape, self.shape)
        return v
