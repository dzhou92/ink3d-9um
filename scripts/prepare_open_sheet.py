"""Prepare part of a traced sheet that has published readings but no hand labels.

    python scripts/prepare_open_sheet.py NAME SCROLL FOLDER SCAN_DATE [--size 1024]

Takes the SIZE x SIZE window where the published reader-v3 map shows the most clear ink. Our own results play no part in that choice.
"""

import argparse, re
import numpy as np, requests, tifffile
from scipy.ndimage import map_coordinates, uniform_filter
from ink3d.volume import BUCKET, DATA

a = argparse.ArgumentParser()
a.add_argument("name")
a.add_argument("scroll")
a.add_argument("folder")
a.add_argument("scan")
a.add_argument("--size", type=int, default=1024)
a = a.parse_args()
GRID = 20


def ls(p):
    return re.findall(r"<Key>([^<]*)</Key>", requests.get(BUCKET, params={"list-type": 2, "prefix": p}, timeout=60).text)


root = f"{a.scroll}/segments/{a.folder}/"
keys = [k for k in ls(root + "mesh/2") if a.scan in k and k.endswith(("x.tif", "y.tif", "z.tif"))] + [
    k for k in ls(root + "ink-detection/PHerc") if k.endswith(".tif") and a.scan in k
]
got = {}
for k in keys:
    f = DATA / "segments" / k.split("/segments/")[1]
    if not f.exists():
        r = requests.get(f"{BUCKET}/{k}", timeout=300)
        r.raise_for_status()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    got[next(n for n in ("x.tif", "y.tif", "z.tif", "ink9um", "reader-v3", "argus-v3", "reader-v4") if n in f.name)] = f
g = np.stack([tifffile.imread(got[f"{c}.tif"]) for c in "zyx"], -1).astype(np.float64)
pub = {n: tifffile.imread(got[n]) for n in ("ink9um", "reader-v3", "argus-v3", "reader-v4")}
shape = (g.shape[0] * GRID, g.shape[1] * GRID)
assert all(v.shape == shape for v in pub.values()), (shape, [v.shape for v in pub.values()])
s = a.size
m = uniform_filter((pub["reader-v3"] > 150).astype(np.float32), s, mode="constant")
m[: s // 2] = m[-(s // 2) :] = 0
m[:, : s // 2] = m[:, -(s // 2) :] = 0
r0, c0 = (int(i) - s // 2 for i in np.unravel_index(m.argmax(), m.shape))
r, c = np.arange(r0, r0 + s), np.arange(c0, c0 + s)
rc = np.meshgrid(r / GRID, c / GRID, indexing="ij")
ok = map_coordinates((g > 0).all(-1).astype(np.float32), rc, order=1) > 0.999
pos = np.stack([map_coordinates(g[..., i], rc, order=1) for i in range(3)], -1)
n = np.cross(np.gradient(pos, 8, axis=0), np.gradient(pos, 8, axis=1))
n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
i, j = np.nonzero(ok)
np.savez(
    DATA / "sheets" / f"{a.name}.npz",
    scroll=a.scroll,
    shape=shape,
    rc=np.stack([i + r0, j + c0], 1).astype(np.int32),
    pos=pos[ok].astype(np.float32),
    normal=n[ok].astype(np.float32),
    label=np.full(len(i), -1, np.int8),
    **{"pub_" + k: v[r0 : r0 + s, c0 : c0 + s][ok] for k, v in pub.items()},
)
print(
    a.name,
    "map",
    shape,
    "window",
    r0,
    c0,
    "pixels",
    len(i),
    "voxels per pixel",
    np.median(np.linalg.norm(np.diff(pos, axis=1), axis=-1)).round(3),
    "z",
    pos[ok].min(0)[0].round(),
    pos[ok].max(0)[0].round(),
)
