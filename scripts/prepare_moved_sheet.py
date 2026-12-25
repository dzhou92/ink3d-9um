"""Prepare a traced sheet on this computer for predict_sheet_follow.py, on the same canvas as read_traced_sheet.py.  python scripts/prepare_moved_sheet.py MESH_FOLDER NAME SCROLL"""

import json, sys
from pathlib import Path
import numpy as np, tifffile
from scipy.ndimage import map_coordinates
from ink3d.volume import DATA

d = Path(sys.argv[1])
g = np.stack([tifffile.imread(d / f"{c}.tif") for c in "zyx"], -1).astype(np.float64)
ok = (g > 0).all(-1)
step = 1 / json.loads((d / "meta.json").read_text())["scale"][0]
H, W = (int((n - 1) * step) for n in ok.shape)
rc = np.meshgrid(np.arange(H) / step, np.arange(W) / step, indexing="ij")
k = map_coordinates(ok.astype(np.float32), rc, order=1) > 0.999
pos = np.stack([map_coordinates(g[..., i], rc, order=1) for i in range(3)], -1)
n = np.cross(np.gradient(pos, 4, axis=0), np.gradient(pos, 4, axis=1))
n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
i, j = np.nonzero(k)
np.savez(
    DATA / "sheets" / f"{sys.argv[2]}.npz",
    scroll=sys.argv[3],
    shape=(H, W),
    rc=np.stack([i, j], 1).astype(np.int32),
    pos=pos[k].astype(np.float32),
    normal=n[k].astype(np.float32),
    label=np.full(len(i), -1, np.int8),
)
print(d.name, (H, W), len(i), "pixels")
