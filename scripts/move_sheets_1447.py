"""Put the eleven PHerc. 1447 sheets of May 2, 2025 where they belong in the scan they are published for.

    python scripts/move_sheets_1447.py OUT_FOLDER

The published grids are in the voxels of another scan of the same scroll: 7.91 um instead of 8.64, and the other way up.
scores/1447_moves.json holds one transform per sheet (rows: new z, y, x; columns: old z, y, x and a shift).
Writes OUT_FOLDER/<sheet>/ with x.tif, y.tif, z.tif and meta.json (tifxyz) in voxels of scan 20250521151220. The results are also in sheets1447/may.
How the transforms were found: README, "Eleven sheets of PHerc. 1447, put back in place".
"""

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import requests
import tifffile

from ink3d.sheet import save_mesh
from ink3d.volume import BUCKET

SCAN = "20250521151220"
out = Path(sys.argv[1])
moves = json.loads((Path(__file__).parents[1] / "scores" / "1447_moves.json").read_text(encoding="utf-8"))["sheets"]


def get(key):
    r = requests.get(f"{BUCKET}/{key}", timeout=300)
    r.raise_for_status()
    return r


for name, move in moves.items():
    listing = requests.get(BUCKET, params={"list-type": 2, "prefix": f"PHerc1447/segments/{name}/mesh/"}, timeout=60).text
    folder = next(k for k in re.findall(r"<Key>([^<]*)</Key>", listing) if k.endswith("/x.tif") and f"-on-{SCAN}" in k)[:-5]
    old = np.stack([tifffile.imread(io.BytesIO(get(f"{folder}{c}.tif").content)) for c in "zyx"], -1).astype(np.float64)
    valid = (old > 0).all(-1)
    m = np.array(move["matrix"])
    new = old @ m[:, :3].T + m[:, 3]
    size = float(np.cbrt(np.linalg.det(m[:, :3])))
    step = 1 / get(f"{folder}meta.json").json()["scale"][0]
    save_mesh(out / name, new, valid, step * size, scan=SCAN)
    print(name, "size", round(size, 4), "z", int(new[valid][:, 0].min()), "to", int(new[valid][:, 0].max()), flush=True)
