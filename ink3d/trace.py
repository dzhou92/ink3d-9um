"""Does a traced sheet run along the papyrus? Measured in the scan itself, with no ink model and no graphics card.

At a point of the sheet, the direction of the papyrus layers is taken from a cube of 48 voxels round it (structure tensor),
and compared with the sheet's own normal. 0 degrees: the sheet lies along the layer. 90 degrees: it cuts straight across.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import requests
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates

from .volume import BUCKET, DATA

HALF = 24  # half side of the cube, voxels
WIDE = 10  # width of the weight round the middle, voxels


def layer(x):
    """Direction across the layers in the middle of a cube (z, y, x), and how clear it is from 0 to 1. None: too little papyrus."""
    x = np.asarray(x, np.float32)
    if (x > 0).mean() < 0.5:
        return None
    g = np.stack(np.gradient(gaussian_filter(x, 1)))
    g[:, x == 0] = 0
    r = np.stack(np.indices(x.shape), -1) - (np.array(x.shape) - 1) / 2
    w = np.exp(-(r**2).sum(-1) / (2 * WIDE**2))
    e, v = np.linalg.eigh(np.einsum("aijk,bijk,ijk->ab", g, g, w))
    return v[:, 2], 1 - e[1] / max(e[2], 1e-9)


def angles(read, points, normals):
    """Angle in degrees between the sheet and the papyrus at each point; NaN where the scan holds too little papyrus.

    read(lo, hi) returns the scan's voxels [lo, hi) in z, y, x."""
    out = np.full(len(points), np.nan)
    for i, (p, n) in enumerate(zip(points, normals)):
        k = np.rint(p).astype(int)
        found = layer(read(k - HALF, k + HALF))
        if found:
            out[i] = np.degrees(np.arccos(min(1.0, abs(float(found[0] @ n)))))
    return out


def surface(z, y, x, every=1.0):
    """Points and normals of a mesh given as three grids (tifxyz: 0 or below means no sheet), one point per `every` cells."""
    g = np.stack([z, y, x], -1).astype(np.float64)
    ok = (g > 0).all(-1)
    r, c = np.nonzero(ok)
    rc = np.meshgrid(np.arange(r.min(), r.max() + 1e-6, every), np.arange(c.min(), c.max() + 1e-6, every), indexing="ij")
    sure = map_coordinates(ok.astype(np.float32), rc, order=1) > 0.999
    pos = np.stack([map_coordinates(g[..., k], rc, order=1) for k in range(3)], -1)
    n = np.cross(np.gradient(pos, axis=0), np.gradient(pos, axis=1))
    size = np.linalg.norm(n, axis=-1)
    for axis in (0, 1):  # a normal needs its neighbours
        sure &= np.roll(sure, 1, axis) & np.roll(sure, -1, axis)
    sure[[0, -1]] = sure[:, [0, -1]] = False
    sure &= size > 0
    return pos[sure], n[sure] / size[sure][:, None]


def summary(a):
    a = a[~np.isnan(a)]
    if len(a) < 20:
        return {"points": len(a), "verdict": "too few points with papyrus"}
    m, near = float(np.median(a)), float((a < 20).mean())
    verdict = (
        "follows the papyrus" if near >= 0.8 else "leaves the papyrus in places" if near >= 0.4 else "cuts across the layers"
    )
    return {
        "points": len(a),
        "middle_angle": round(m, 1),
        "within_20_degrees": round(near, 2),
        "over_45_degrees": round(float((a > 45).mean()), 2),
        "verdict": verdict,
    }


def grid(folder, c):
    """x, y or z of a traced sheet (tifxyz), from a folder on this computer or in the bucket."""
    f = Path(folder)
    if f.is_dir():
        return tifffile.imread(next(q for q in sorted(f.rglob("*.tif")) if q.name.endswith(f"{c}.tif")))
    f = DATA / "meshes" / folder / f"{c}.tif"
    if not f.exists():
        keys = re.findall(
            r"<Key>([^<]*)</Key>",
            requests.get(BUCKET, params={"list-type": 2, "prefix": folder.strip("/") + "/"}, timeout=60).text,
        )
        r = requests.get(f"{BUCKET}/{next(k for k in keys if k.endswith(f'{c}.tif'))}", timeout=300)
        r.raise_for_status()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return tifffile.imread(f)
