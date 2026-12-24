"""A traced sheet of the fine scan, with its 2D ink labels, placed in the coarse scan."""
from __future__ import annotations

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from .data import coarse_volume
from .register import local_shift
from .scrolls import PAIRS, apply, published_transform, volume_path
from .volume import DATA, Volume

STEP = 4  # one map pixel per 4 fine pixels, about one coarse voxel


class Sheet:
    """Everything on a map with one pixel per coarse voxel: position, normal, label (1 ink, 0 blank, -1 unlabelled)."""

    def __init__(self, scroll, folder, version="_v2"):
        d = DATA / folder
        s = d.name
        ink = tifffile.imread(d / f"{s}_inklabels{version}.tif")[STEP // 2::STEP, STEP // 2::STEP] > 0
        sup = tifffile.imread(d / f"{s}_supervision_mask{version}.tif")[STEP // 2::STEP, STEP // 2::STEP] > 0
        self.scroll, self.label = scroll, np.where(sup, ink, -1).astype(np.int8)
        g = np.stack([tifffile.imread(d / f"{c}.tif") for c in "zyx"], -1).astype(np.float64)
        ok = (g[..., 2] > 0) & np.isfinite(g).all(-1)
        p = PAIRS[scroll]
        self.m = published_transform(scroll, p.fine, p.coarse)
        full = np.array(ink.shape) * STEP
        r, c = np.meshgrid(*[(np.arange(n) * STEP + STEP / 2) * k / f for n, k, f in zip(ink.shape, g.shape[:2], full)], indexing="ij")
        self.ok = map_coordinates(ok.astype(np.float32), [r, c], order=1, mode="nearest") > 0.999
        q = apply(self.m, np.where(ok[..., None], g, 0).reshape(-1, 3)).reshape(g.shape)
        self.pos = np.stack([map_coordinates(q[..., i], [r, c], order=1, mode="nearest") for i in range(3)], -1).astype(np.float32)
        du, dv = np.gradient(self.pos, 8, axis=0), np.gradient(self.pos, 8, axis=1)
        n = np.cross(du, dv)
        self.normal = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)).astype(np.float32)

    def align(self, use, tile=128):
        """Correct the published alignment tile by tile. Returns the measured shifts and correlations."""
        p = PAIRS[self.scroll]
        C, F = coarse_volume(self.scroll), Volume(volume_path(self.scroll, p.fine), 2)
        rec = []
        for a in range(0, use.shape[0], tile):
            for b in range(0, use.shape[1], tile):
                k = use[a:a + tile, b:b + tile]
                if not k.any():
                    continue
                w = self.pos[a:a + tile, b:b + tile]
                c = w[k][np.argmin(((w[k] - w[k].mean(0)) ** 2).sum(-1))]
                s, peak, rival, zero = local_shift(C, F, self.m, c)
                rec.append((a, b, *s, peak, rival, zero))
                if peak >= 0.8 and np.abs(s).max() <= 6:
                    w += s
                else:
                    use[a:a + tile, b:b + tile] = False
        return np.array(rec, np.float32)
