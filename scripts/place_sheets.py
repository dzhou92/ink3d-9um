"""Put traced sheets back in place when their coordinates are those of another scan of the scroll. The other scan is not needed.

    python scripts/place_sheets.py SCAN OUT.json MESH [MESH ...] [--size 1.0]

SCAN: path in the open data bucket of the scan the sheets should lie in.
MESH: folders with x.tif, y.tif and z.tif (tifxyz), on this computer or in the bucket. All must come from the same other scan.
--size: voxels of SCAN per voxel of the sheets, if known. It is fitted in any case.
OUT.json: one transform for all sheets, from their voxels to the voxels of SCAN, with a matrix for a few heights and a smooth change
between them. `match_two_scans.py --move OUT.json MESH NEW_MESH` applies it. It also holds the checks:
  clear               how well the scan across the sheet looks like the scan across a well-traced sheet (0 is nothing)
  off_middle, off_90  what is left between the sheet and its layer, in voxels, for the middle patch of the sheet and for 90% of them
  by_the_others       the same sheet placed by a fit in which it had no part: how far that is from the final place, across the sheet
  alone               the sheet fitted without any other from 13 starts: the best places that differ, as [clear, voxels away].
                      Two equally clear places mean that this sheet alone cannot tell its layer from the next one.
"""

import argparse
import json

import numpy as np
import torch

from ink3d.data import RamCache
from ink3d.match import Transform
from ink3d.place import Cubes, by_direction, by_patches, by_profile, offsets
from ink3d.trace import grid, surface

a = argparse.ArgumentParser()
a.add_argument("scan")
a.add_argument("out")
a.add_argument("mesh", nargs="+")
a.add_argument("--size", type=float, default=1.0)
a = a.parse_args()

parts = [surface(*(grid(m, c).astype(np.float64) for c in "zyx")) for m in a.mesh]
names = np.array([m.rstrip("/").split("/")[-1] for m in a.mesh])
if len(set(names)) < len(names):
    raise SystemExit("two of the folders have the same name")
points, normals = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
sheet = np.repeat(names, [len(p[0]) for p in parts])
fine, half = RamCache(a.scan, 0, 12.0), RamCache(a.scan, 1, 8.0)
fine.level, half.level = 0, 1
quiet = lambda *_, **__: None


def clear(t, name, seed=99):
    """On 1,500 points of one sheet that are drawn anew."""
    i = np.flatnonzero(sheet == name)
    i = i[np.random.default_rng(seed).choice(len(i), min(1500, len(i)), False)]
    c = Cubes(fine, t, points[i], normals[i], sheet[i], 30)
    one = np.zeros(len(c.points), int)
    return max(float(offsets(c, t, {name: d}, one, 2)[3][0, 2]) for d in (1, -1))


def across(t, start, name):
    """How far t puts a sheet from where `start` puts it, along the sheet's normal: middle, and spread over the sheet."""
    i = np.flatnonzero(sheet == name)[::7]
    n = np.einsum("nij,nj->ni", start.at(points[i][:, 0])[:, :, :3], normals[i])
    d = ((t.move(points[i]) - start.move(points[i])) * n).sum(1) / np.linalg.norm(n, axis=1)
    return float(np.median(d)), float(np.quantile(np.abs(d - np.median(d)), 0.9))


def alone(t, name, starts=range(-36, 37, 6)):
    k = sheet == name
    m = t.at(np.median(points[k][:, 0]))[0]
    n = (normals[k] @ m[:, :3].T).mean(0)
    n, found = n / np.linalg.norm(n), []
    for d in starts:
        t0 = Transform([0], [np.c_[m[:, :3], m[:, 3] + n * d]])
        new, _ = by_profile(fine, t0, points[k], normals[k], sheet[k], 500, 40, 500, (0.004, 3.0, 0.003), seed=d + 50, say=quiet)
        found.append((clear(new, name), *across(new, t, name), new))
        torch.cuda.empty_cache()
    found.sort(key=lambda f: -f[0])
    different = []
    for f in found:
        if all(abs(f[1] - g[1]) > 3 or abs(f[2] - g[2]) > 5 for g in different):
            different.append(f)
    return different


# all together: along the papyrus first, then with full detail; three times with other points, the clearest is kept
rng = np.random.default_rng(0)
some = np.concatenate([rng.choice(np.flatnonzero(sheet == s), 2000) for s in names])
first, tries = by_direction(a.scan, points[some], normals[some], a.size), []
for seed in range(3):
    t, _ = by_profile(half, first, points, normals, sheet, 150, 40, seed=seed)
    tries.append(by_profile(fine, t, points, normals, sheet, 120, 40, 400, (0.0008, 4.0, 0.0004), seed=seed + 10))
    torch.cuda.empty_cache()
start = max(tries, key=lambda t: t[1])[0]

# sheets that overlap in height hold each other in place; a gap of 2,000 voxels starts a new group
z = {s: np.quantile(points[sheet == s][:, 0], (0, 1)) for s in names}
groups = []
for s in sorted(names, key=lambda s: z[s][0]):
    if groups and z[s][0] < max(z[q][1] for q in groups[-1]) + 2000:
        groups[-1].append(s)
    else:
        groups.append([s])
biggest = max(range(len(groups)), key=lambda i: len(groups[i]))


def joint(leave_out=None, seed=0):
    """One transform for all sheets, starting group by group."""
    heights, matrices = [], []
    for i, g in enumerate(groups):
        g = [s for s in g if s != leave_out]
        if not g:
            continue
        lo, hi = min(z[s][0] for s in g), max(z[s][1] for s in g)
        h = np.linspace(lo, hi, 3 if hi - lo > 4000 else 2)
        k, t = np.isin(sheet, g), start
        if i != biggest:  # far from where the common start fits best
            t = lone[g[0]]
        heights += h.tolist()
        matrices += by_patches(fine, t, points[k], normals[k], sheet[k], h, seed=seed)[0].matrices.tolist()
    k = sheet != leave_out
    return by_patches(fine, Transform(heights, matrices), points[k], normals[k], sheet[k], np.array(heights), seed=seed + 1)


lone = {g[0]: alone(start, g[0])[0][3] for i, g in enumerate(groups) if i != biggest}
final, side, report = joint()
again = joint(seed=20)[0]
for s in names:
    torch.cuda.empty_cache()
    r = report[s]
    r.pop("curve")
    r["other_points"] = round(sum(np.abs(across(again, final, s))), 1)
    if len(next(g for g in groups if s in g)) > 1:
        t = joint(leave_out=s)[0]
        r["by_the_others"] = dict(
            voxels=round(across(t, final, s)[0], 1), spread=round(across(t, final, s)[1], 1), clear=round(clear(t, s), 1)
        )
    r["alone"] = [[round(f[0], 1), round(f[1], 1)] for f in alone(final, s)[:4]]
    print(s, json.dumps(r), flush=True)
final.save(a.out, **{"to": a.scan, "sheets": report})
