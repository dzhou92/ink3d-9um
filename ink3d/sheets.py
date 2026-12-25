"""Hand-labelled sheets as training data for a 3D model.

A 2D label says "ink somewhere through this sheet here", so each label pixel is tied to a short line of voxels along
the sheet's normal, not to one voxel. Labels and mesh live on the fine scan; positions are carried to the coarse one.
"""

from __future__ import annotations

import json

import numpy as np
import tifffile
import zarr
from scipy.ndimage import map_coordinates

from .data import POOLED, coarse_volume
from .scrolls import PAIRS, apply, published_transform
from .volume import DATA

# (scroll, how its sheets are labelled): share of the training crops
TRAIN = {
    ("PHerc0139", "taught"): 0.2,
    ("PHerc0009B", "taught"): 0.2,
    ("PHerc0500P2", "taught"): 0.2,
    ("PHerc0139", "hand"): 0.14,
    ("PHerc1667", "hand"): 0.09,
    ("PHercParis4", "hand"): 0.09,
    ("PHerc0009B", "hand"): 0.04,
    ("PHerc0500P2", "hand"): 0.04,
}
CHOOSE = {("PHerc0814", "hand"): 1, ("PHerc0343P", "taught"): 1}  # scrolls only used to choose between models
KEEP = {"PHerc1667": 0.6, "PHercParis4": 0.25}  # share of labelled tiles used, to keep the download small
TILE, GRID = 64, 20


def sheets(scroll, how):
    if how == "hand":
        return [LabelledSheet(s, g) for s, g, *_ in json.load(open(DATA / "labelled_segments.json")) if s == scroll]
    a = [
        TaughtSheet(s, g)
        for s, g, *_ in json.load(open(DATA / "all_segments.json"))
        if s == scroll and (DATA / "taught" / f"{g}.npy").exists()
    ]
    return [s for s in a if len(s.with_ink)]


class LabelledSheet:
    """A sheet with the organisers' hand labels."""

    def __init__(self, scroll, folder):
        d, fine = self._mesh(scroll, folder)
        lab = next((d / "ink-labels").glob(f"*{fine}/*"))
        ink, sup = (zarr.open_array(lab / f"{k}.zarr" / "2", mode="r")[:] > 0 for k in ("inklabels", "supervision"))
        self.label = np.where(sup, ink, -1).astype(np.int8)  # one pixel is about one coarse voxel
        self._tiles(ink & sup, sup, KEEP.get(scroll, 1))

    def _mesh(self, scroll, folder):
        self.scroll, d = scroll, DATA / "segments" / folder
        fine = PAIRS[scroll].fine if scroll in PAIRS else POOLED[scroll]
        m = next(p for p in (d / "mesh").glob(f"*-on-{fine}-*.tifxyz") if "-t2" not in p.name)
        g = np.stack([tifffile.imread(m / f"{c}.tif") for c in "zyx"], -1).astype(np.float64)
        self.ok = ((g > 0).all(-1)).astype(np.float32)
        g = (
            apply(published_transform(scroll, fine, PAIRS[scroll].coarse), g.reshape(-1, 3)).reshape(g.shape)
            if scroll in PAIRS
            else (g + 0.5) / 4 - 0.5
        )
        self.pos = g.astype(np.float32)
        n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
        self.nor = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)).astype(np.float32)
        return d, fine

    def _tiles(self, ink, sup, keep):
        h, w = (n // TILE for n in ink.shape)
        t = lambda a: a[: h * TILE, : w * TILE].reshape(h, TILE, w, TILE).sum((1, 3))
        s, i = t(sup), t(ink)
        k = (s > TILE * TILE // 8) & (np.random.default_rng([h, w]).random((h, w)) < keep)
        self.with_ink, self.blank = np.argwhere(k & (i > 200)), np.argwhere(k & (i <= 200))
        self.weight = int(k.sum())

    def patch(self, q):
        """Positions, normals and validity at label pixels q (..., 2)."""
        g = (4 * q + 1.5) / GRID
        lo = np.maximum(np.floor(g.reshape(-1, 2).min(0)).astype(int) - 1, 0)
        hi = np.ceil(g.reshape(-1, 2).max(0)).astype(int) + 2
        c = np.moveaxis(g - lo, -1, 0)
        cut = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        if min(self.ok[cut].shape) < 2:
            return None
        f = lambda a: map_coordinates(a, c, order=1, mode="nearest")
        return (
            np.stack([f(self.pos[cut][..., i]) for i in range(3)], -1),
            np.stack([f(self.nor[cut][..., i]) for i in range(3)], -1),
            f(self.ok[cut]) > 0.999,
        )

    def crop(self, vol, rng, side, n, step=2):
        """CT cube, plus an n x n grid of label pixels crossing it (position in the cube, normal, label; -1 = ignore)."""
        for _ in range(50):
            pool = self.with_ink if (rng.random() < 0.75 and len(self.with_ink)) or not len(self.blank) else self.blank
            mid = pool[rng.integers(len(pool))] * TILE + rng.integers(0, TILE, 2)
            q = mid + (np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1) - n // 2) * step
            got = self.patch(q)
            if got is None or not got[2][n // 2, n // 2]:
                continue
            p, nor, ok = got
            lo = np.round(p[n // 2, n // 2] + nor[n // 2, n // 2] * rng.uniform(-side / 5, side / 5)).astype(int) - side // 2
            p = p - lo
            inside = ((p > 4) & (p < side - 5)).all(-1) & (q >= 0).all(-1) & (q < self.label.shape).all(-1)
            y = np.full((n, n), -1, np.int8)
            k = inside & ok
            y[k] = self.label[q[k][:, 0], q[k][:, 1]]
            if (y >= 0).sum() < n * n // 16:
                continue
            return vol.read(lo, lo + side), p.astype(np.float32), nor.astype(np.float32), y
        raise RuntimeError(f"no usable crop on {self.scroll}")


class TaughtSheet(LabelledSheet):
    """A sheet labelled by the organisers' reading of the sharp 2.4 um scan: clear ink, clear blank, the rest ignored."""

    BLOCKS = 40  # areas of 128 x 128 pixels kept per sheet, to limit the download

    def __init__(self, scroll, folder):
        self._mesh(scroll, folder)
        r = np.load(DATA / "taught" / f"{folder}.npy")  # earlier/fetch_taught.py
        ink = r > 0.5 * 255
        self.label = np.where(ink, 1, np.where((r > 0) & (r < 0.25 * 255), 0, -1)).astype(np.int8)
        B = 128
        h, w = (n // B for n in r.shape)
        t = lambda a: a[: h * B, : w * B].reshape(h, B, w, B).mean((1, 3))
        full, share = t(r > 0) > 0.95, t(ink)
        rng = np.random.default_rng([h, w])
        some, none = np.argwhere(full & (share > 0.08) & (share < 0.6)), np.argwhere(full & (share < 0.02))
        n = min(len(some), self.BLOCKS * 3 // 4)
        keep = np.zeros((h, w), bool)
        for c, m in ((some, n), (none, min(len(none), max(n // 3, 1)))):
            keep[tuple(c[rng.permutation(len(c))[:m]].T)] = True
        k = np.zeros(r.shape, bool)
        k[: h * B, : w * B] = keep.repeat(B, 0).repeat(B, 1)
        self._tiles(ink & k, (self.label >= 0) & k, 1)
