"""Put the hand marks of PHerc. 1447, sheet w058, on the organisers' copy of that sheet.  python scripts/prepare_marks_1447.py MARKS_FOLDER

MARKS_FOLDER holds `w058/` of huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces (Youssef Nader, CC BY-NC 4.0).
The two copies of the sheet have different pixel grids, so every pixel is looked up by its place in the scan. Writes sheets/w058m.npz.
"""

import sys
from pathlib import Path
import numpy as np, tifffile
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from ink3d.volume import DATA

Image.MAX_IMAGE_PIXELS = None
F, GRID = Path(sys.argv[1]) / "w058", 20
S = DATA / "segments" / "20260928183143-w058"
g = np.stack([tifffile.imread(next(S.glob(f"mesh/*20250521151220*/{c}.tif"))) for c in "zyx"], -1).astype(np.float64)
pub = {n: tifffile.imread(next(S.glob(f"ink-detection/*{n}*.tif"))) for n in ("ink9um", "reader-v3", "argus-v3", "reader-v4")}
shape = pub["reader-v3"].shape
q = np.stack([tifffile.imread(F / "tifxyz" / f"{c}.tif") for c in "zyx"], -1).astype(np.float64)
ink, mask = (np.asarray(Image.open(F / "labels" / f"{n}.png").convert("L")) for n in ("inklabels", "mask"))
near = {n: np.asarray(Image.open(F / "predictions" / f"{n}.png").convert("L")) for n in ("v8in", "loo_w058")}

rc = np.stack(np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij"), -1).reshape(-1, 2)
on = lambda x, **k: map_coordinates(x, (rc / GRID).T, order=1, **k)
rc = rc[on((g > 0).all(-1).astype(np.float32)) > 0.999]
pos = np.stack([on(g[..., i]) for i in range(3)], -1)

# nearest node of the marked copy, then two steps along its own grid lines
ok = (q > 0).all(-1)
ij = np.argwhere(ok)
at = ij[cKDTree(q[ok]).query(pos, workers=6)[1]].astype(np.float64)
Q = np.where(ok[..., None], q, np.nan)
T = [np.gradient(Q, axis=k) for k in (0, 1)]
look = lambda x: np.stack([map_coordinates(x[..., i], at.T, order=1, cval=np.nan) for i in range(3)], -1)
for _ in range(2):
    d, a, b = pos - look(Q), look(T[0]), look(T[1])
    aa, bb, ab, da, db = ((u * v).sum(-1) for u, v in ((a, a), (b, b), (a, b), (d, a), (d, b)))
    k = np.maximum(aa * bb - ab**2, 1e-9)
    at += np.stack([(da * bb - db * ab) / k, (db * aa - da * ab) / k], -1)
off = np.linalg.norm(pos - look(Q), axis=-1)
px = at * 4
good = np.isfinite(off) & (off < 2)
print("distance between the two copies, voxels: median %.3f, 99%% %.3f; lost %.4f" % (*np.nanpercentile(off, [50, 99]), 1 - good.mean()))
rc, pos, px, off = rc[good], pos[good], px[good], off[good]
pick = lambda x: map_coordinates(x.astype(np.float32), px.T, order=1)
inside = map_coordinates((mask > 0).astype(np.float32), px.T, order=1) > 0.999
rc, pos, px = rc[inside], pos[inside], px[inside]

G = np.stack([np.gradient(g, axis=k) for k in (0, 1)])
at2 = (rc / GRID).T
n = np.cross(*(np.stack([map_coordinates(t[..., i], at2, order=1) for i in range(3)], -1) for t in G))
n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
y = pick(ink)
out = {"pub_" + k: v[rc[:, 0], rc[:, 1]] for k, v in pub.items()} | {"pub_" + k: pick(v).round().astype(np.uint8) for k, v in near.items()}
np.savez(
    DATA / "sheets" / "w058m.npz",
    scroll="PHerc1447",
    shape=shape,
    rc=rc.astype(np.int32),
    pos=pos.astype(np.float32),
    normal=n.astype(np.float32),
    label=(y > 127).astype(np.int8),
    **out,
)
print("marked pixels %d, %.2f cm2, ink %.3f; the mask on its own grid %.2f cm2" % (len(rc), len(rc) * 8.64e-4**2, (y > 127).mean(), (mask > 0).sum() * 8.64e-4**2))
print("rows", rc[:, 0].min(), rc[:, 0].max(), "cols", rc[:, 1].min(), rc[:, 1].max())
