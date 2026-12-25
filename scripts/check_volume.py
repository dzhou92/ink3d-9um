"""Look a finished 3D ink volume up along a labelled sheet.  python scripts/check_volume.py OUT.zarr SHEET [PICTURE.png]

Reports the AUC on the sheet, and how the ink score changes above and below it: good 3D ink stays on its own sheet.
"""

import json, sys
import numpy as np, zarr
from PIL import Image
from scipy.ndimage import map_coordinates
from ink3d.volume import DATA

out, sheet = sys.argv[1:3]
box = np.array(json.load(open(f"{out}/.zattrs"))["box_zyx"])
z = zarr.open_array(f"{out}/0", mode="r")
lo = box[0] // 128 * 128
hi = np.minimum(-(-box[1] // 128) * 128, z.shape)
v = z[tuple(slice(*p) for p in zip(lo, hi))].astype(np.float32)
s = np.load(DATA / "sheets" / f"{sheet}.npz")
R = 32
use = ((s["pos"] >= lo + R) & (s["pos"] < hi - R - 1)).all(1)
p, n, y = s["pos"][use], s["normal"][use], s["label"][use]
print("volume", v.shape, "sheet pixels inside", len(y), "ink share %.3f" % (y == 1).mean())


def at(d):
    return map_coordinates(v, (p + n * d - lo).T, order=1)


def auc(a, y):
    r = np.argsort(np.argsort(a + np.random.default_rng(0).random(len(a)) * 1e-3)) + 1.0
    m = y.sum()
    return (r[y].sum() - m * (m + 1) / 2) / (m * (len(y) - m))


near = np.max([at(d) for d in range(-4, 5, 2)], 0)
print("AUC of the volume, highest value within 4 voxels: %.3f" % auc(near, y == 1)) if (y == 1).any() else None
ink = y == 1 if (y == 1).any() else s["pub_reader-v3"][use] > 150
print("offset from the sheet (voxels): mean ink score at marked ink / at the rest")
[print("  %4d  %.3f  %.3f" % (d, at(d)[ink].mean() / 255, at(d)[~ink].mean() / 255)) for d in range(-R, R + 1, 4)]
f = DATA / "sheet_pred" / f"{sheet}.follow.npy"
if f.exists():
    a = np.load(f)[use].astype(np.float32)[:, 4]
    print("correlation with the direct sheet reading %.3f" % np.corrcoef(1 / (1 + np.exp(-a)), at(0))[0, 1])
if len(sys.argv) > 3:
    rc = s["rc"][use]
    rc = rc - rc.min(0)
    m = np.full(rc.max(0) + 1, 24, np.uint8)
    m[tuple(rc.T)] = 40 + near * 215 / 255
    Image.fromarray(m).save(sys.argv[3])
