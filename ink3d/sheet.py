"""A traced sheet (tifxyz) laid over a scan: the 17 layers along it, and what a 2D reader sees there."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy.ndimage import map_coordinates

from .reader import LAYERS, READERS, load_reader, normalise

BLOCK = 64  # the sheet is cut out of the scan in squares of this many pixels


def load_mesh(folder):
    """Grid of points (rows, columns, zyx) in voxels, which of them exist, and the distance between neighbours in voxels."""
    folder = Path(folder)
    points = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "zyx"], -1).astype(np.float64)
    scale = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["scale"][0]
    return points, (points > 0).all(-1), 1 / scale


def save_mesh(folder, points, valid, step, **meta):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    points = np.where(valid[..., None], points, -1).astype(np.float32)
    for i, c in enumerate("zyx"):
        tifffile.imwrite(folder / f"{c}.tif", points[..., i], compression="zlib")
    p = points[valid]
    box = [p.min(0)[::-1].round(2).tolist(), p.max(0)[::-1].round(2).tolist()]
    (folder / "meta.json").write_text(
        json.dumps(
            {"format": "tifxyz", "type": "seg", "uuid": folder.name, "scale": [round(1 / step, 6)] * 2, "bbox": box, **meta},
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )


def _points_and_normals(grid, step, rows, cols):
    """Sheet positions and unit normals at whole pixels. Straight lines between grid points; a missing corner gives NaN."""
    r0, c0 = int(rows[0] / step), int(cols[0] / step)
    part = grid[r0 : int(rows[-1] / step) + 2, c0 : int(cols[-1] / step) + 2]
    if np.isnan(part[..., 0]).all():
        return None
    r, c = rows / step - r0, cols / step - c0
    i, j = np.minimum(r.astype(int), part.shape[0] - 2), np.minimum(c.astype(int), part.shape[1] - 2)
    u, v = (r - i)[:, None, None], (c - j)[None, :, None]
    p = (part[i][:, j] * (1 - u) + part[i + 1][:, j] * u) * (1 - v) + (
        part[i][:, j + 1] * (1 - u) + part[i + 1][:, j + 1] * u
    ) * v
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    return p, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def layers_along(volume, points, valid, step, shift=0, workers=12):
    """LAYERS x height x width grey values, one voxel apart across the sheet, and the pixels that lie on it.
    One pixel is one voxel along the sheet. shift moves all layers by whole voxels along the normal."""
    height, width = (int((n - 1) * step) for n in valid.shape)
    out, seen = np.zeros((LAYERS, height, width), np.float32), np.zeros((height, width), bool)
    grid = np.where(valid[..., None], points, np.nan)
    depth = np.arange(LAYERS) - LAYERS // 2 + shift

    def fill(corner):
        top, left = corner
        rows = np.arange(max(top - 1, 0), min(top + BLOCK + 1, height))  # one pixel more all round, for the normals
        cols = np.arange(max(left - 1, 0), min(left + BLOCK + 1, width))
        got = _points_and_normals(grid, step, rows, cols)
        if got is None:
            return
        inner = (
            slice(top - rows[0], top - rows[0] + min(BLOCK, height - top)),
            slice(left - cols[0], left - cols[0] + min(BLOCK, width - left)),
        )
        p, n = got[0][inner], got[1][inner]
        good = np.isfinite(p[..., 0]) & np.isfinite(n[..., 0])
        if not good.any():
            return
        q = p[good][None] + n[good][None] * depth[:, None, None]
        lo, hi = np.floor(q.min((0, 1))).astype(int), np.ceil(q.max((0, 1))).astype(int) + 2
        if (lo < 0).any() or (hi > np.array(volume.shape)).any():
            return
        block = np.zeros((LAYERS, *good.shape), np.float32)
        block[:, good] = map_coordinates(volume.read(lo, hi).astype(np.float32), np.moveaxis(q - lo, -1, 0), order=1)
        here = (slice(top, top + good.shape[0]), slice(left, left + good.shape[1]))
        out[(slice(None), *here)] = block
        seen[here] = good

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fill, [(i, j) for i in range(0, height, BLOCK) for j in range(0, width, BLOCK)]))
    return out, seen


@torch.no_grad()
def read_ink(layers, seen, reader="reader-v3", net=None, batch=8):
    """Ink score 0 to 255 for each pixel, seen from both faces: (forward, reverse). Tiles overlap and are blended."""
    net, tile, step = net or load_reader(reader), READERS[reader].tile, READERS[reader].step
    window = torch.hann_window(tile, periodic=False).cuda() + 1e-3
    window = window[:, None] * window
    height, width = seen.shape
    padded = np.pad(layers, ((0, 0), (0, max(tile - height, 0)), (0, max(tile - width, 0))))
    h, w = padded.shape[1:]
    corners = [
        (i, j) for i in sorted({*range(0, h - tile, step), h - tile}) for j in sorted({*range(0, w - tile, step), w - tile})
    ]
    corners = [(i, j) for i, j in corners if (padded[LAYERS // 2, i : i + tile, j : j + tile] > 0).mean() > 0.1]
    faces = []
    for stack in (padded, padded[::-1].copy()):
        stack = torch.from_numpy(stack)
        total, weight = torch.zeros(h, w).cuda(), torch.zeros(h, w).cuda()
        for k in range(0, len(corners), batch):
            here = corners[k : k + batch]
            score = torch.sigmoid(net(normalise(torch.stack([stack[:, i : i + tile, j : j + tile] for i, j in here]).cuda())))
            for (i, j), s in zip(here, score):
                total[i : i + tile, j : j + tile] += s * window
                weight[i : i + tile, j : j + tile] += window
        faces.append(((total / weight.clamp(min=1e-3))[:height, :width].cpu().numpy() * 255 * seen).round().astype(np.uint8))
    return faces
