"""Does a traced sheet follow the papyrus? No ink model, no graphics card, a few minutes.

    python scripts/check_trace.py SCAN MESH [MESH ...] [--points 200] [--z Z0 Z1] [--json OUT.json]

SCAN: path of the scan in the open data bucket, for example PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
MESH: a folder with x.tif, y.tif and z.tif in that scan's voxels (tifxyz), on this computer or in the bucket.
Prints for each sheet the middle angle between sheet and papyrus layers, and the share of points within 20 degrees.
Random directions would give a middle angle of 60 degrees.
"""

import argparse, json
from pathlib import Path
import numpy as np
from ink3d.data import RamCache
from ink3d.trace import angles, grid, summary, surface

a = argparse.ArgumentParser()
a.add_argument("scan")
a.add_argument("mesh", nargs="+")
a.add_argument("--points", type=int, default=200)
a.add_argument("--z", type=int, nargs=2)
a.add_argument("--json")
a = a.parse_args()


vol, res = RamCache(a.scan, 0, 2.0), {}
for m in a.mesh:
    p, n = surface(*(grid(m, c) for c in "zyx"))
    keep = ((p > 24) & (p < np.array(vol.shape) - 24)).all(1)
    if a.z:
        keep &= (p[:, 0] >= a.z[0]) & (p[:, 0] < a.z[1])
    p, n = p[keep], n[keep]
    i = np.random.default_rng(0).choice(len(p), min(a.points, len(p)), False)
    i = i[np.lexsort((p[i] // 128).T)]  # neighbours together: fewer downloads
    res[m] = summary(angles(vol.read, p[i], n[i]))
    print(m, res[m], flush=True)
if a.json:
    Path(a.json).write_text(json.dumps(res, indent=1))
