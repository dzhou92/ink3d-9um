"""Does a traced sheet follow the papyrus? No ink model, no graphics card, a few minutes.

    python scripts/check_trace.py SCAN MESH [MESH ...] [--points 200] [--z Z0 Z1] [--json OUT.json]

SCAN: path of the scan in the open data bucket, for example PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
MESH: a folder with x.tif, y.tif and z.tif in that scan's voxels (tifxyz), on this computer or in the bucket.
Prints for each sheet the middle angle between sheet and papyrus layers, and the share of points within 20 degrees.
Random directions would give a middle angle of 60 degrees.
"""

import argparse, json, re
from pathlib import Path
import numpy as np, requests, tifffile
from ink3d.data import RamCache
from ink3d.trace import angles, summary, surface
from ink3d.volume import BUCKET, DATA

a = argparse.ArgumentParser()
a.add_argument("scan")
a.add_argument("mesh", nargs="+")
a.add_argument("--points", type=int, default=200)
a.add_argument("--z", type=int, nargs=2)
a.add_argument("--json")
a = a.parse_args()


def grid(folder, c):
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
