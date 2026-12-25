"""Windows turned so that the papyrus lies flat in them.

A window is DEPTH x SIDE x SIDE voxels; its first axis is the local normal of the papyrus. In training the normal comes from
the labelled sheet, with some tilt added. On a new scan it is measured from the scan (structure tensor): no traced sheet.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

DEPTH, SIDE = 48, 128


def frame(normal, rng=None, tilt=0.0):
    """Rotation whose rows are the window's axes in the scan: normal first, then two in-plane axes (random if rng)."""
    n = np.asarray(normal, float)
    if rng is not None and tilt:
        n = n + rng.normal(0, np.tan(np.radians(tilt)), 3)
    n = n / np.linalg.norm(n)
    a = rng.normal(size=3) if rng is not None else np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = a - n * (a @ n)
    u = u / np.linalg.norm(u)
    return np.stack([n, u, np.cross(n, u)])


_G = (
    np.stack(np.meshgrid(*[np.arange(k) - (k - 1) / 2 for k in (DEPTH, SIDE, SIDE)], indexing="ij"), -1)
    .reshape(-1, 3)
    .astype(np.float32)
)


def window(vol, centre, R):
    """CT read on the turned grid, uint8. centre: scan voxel (z, y, x) at the middle of the window."""
    q = _G @ R.astype(np.float32) + np.asarray(centre, np.float32)
    lo = np.floor(q.min(0)).astype(int)
    hi = np.ceil(q.max(0)).astype(int) + 2
    x = map_coordinates(vol.read(lo, hi), (q - lo).T, order=1, mode="constant", output=np.float32)
    return np.round(x).astype(np.uint8).reshape(DEPTH, SIDE, SIDE)


def into(p, centre, R, direction=False):
    """Scan points (or directions) in window coordinates."""
    return p @ R.T if direction else (p - centre) @ R.T + (np.array([DEPTH, SIDE, SIDE]) - 1) / 2


def sheet_crop(sheet, vol, rng, n=60, step=2):
    """Turned window on a labelled sheet: CT, positions, normals and labels of n x n sheet pixels."""
    for _ in range(50):
        pool = sheet.with_ink if (rng.random() < 0.75 and len(sheet.with_ink)) or not len(sheet.blank) else sheet.blank
        mid = pool[rng.integers(len(pool))] * 64 + rng.integers(0, 64, 2)
        q = mid + (np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1) - n // 2) * step
        got = sheet.patch(q)
        if got is None or not got[2][n // 2, n // 2]:
            continue
        p, nor, ok = got
        m = nor[n // 2, n // 2]
        c = p[n // 2, n // 2] + m * rng.uniform(-6, 6)
        R = frame(m if rng.random() < 0.5 else -m, rng, 5.0)  # either side of the sheet may face up, as on a new scan
        w = into(p, c, R)
        inside = ((w > 4) & (w < np.array([DEPTH, SIDE, SIDE]) - 5)).all(-1) & (q >= 0).all(-1) & (q < sheet.label.shape).all(-1)
        k = inside & ok
        y = np.full((n, n), -1, np.int8)
        y[k] = sheet.label[q[k][:, 0], q[k][:, 1]]
        if (y >= 0).sum() < n * n // 10:
            continue
        return window(vol, c, R), w.astype(np.float32), into(nor, 0, R, True).astype(np.float32), y
    raise RuntimeError(f"no usable window on {sheet.scroll}")


def measured_normal(vol, centre, half=24, sigma=2.0):
    """Direction in which the scan changes most around a point: across the papyrus layers. Uses only the scan."""
    from scipy.ndimage import gaussian_filter

    c = np.round(centre).astype(int)
    x = gaussian_filter(vol.read(c - half, c + half).astype(np.float32), sigma)
    g = np.stack([d[4:-4, 4:-4, 4:-4].ravel() for d in np.gradient(x)])
    w, v = np.linalg.eigh(g @ g.T)
    return v[:, 2], float(1 - w[1] / max(w[2], 1e-9))  # direction, and how clear it is (0 to 1)
