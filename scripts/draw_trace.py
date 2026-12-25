"""Draw where traced sheets run in a slice of the scan, to see with your own eyes what check_trace.py measures.

    python scripts/draw_trace.py SCAN OUT.jpg MESH [MESH ...] [--size 480]

One picture for each mesh (a folder in the bucket or on this computer that holds x.tif, y.tif and z.tif for that scan), cut square to the scroll's axis through the
sheet's middle point. The scan is grey, the sheet is an orange line, drawn on the lower copy only.
"""

import argparse
import io
import re
from pathlib import Path

import numpy as np
import requests
import tifffile
from PIL import Image, ImageDraw
from ink3d.data import RamCache
from ink3d.volume import BUCKET

a = argparse.ArgumentParser()
a.add_argument("scan")
a.add_argument("out")
a.add_argument("mesh", nargs="+")
a.add_argument("--size", type=int, default=480)
a = a.parse_args()
vol, half, tiles = RamCache(a.scan, 0, 2.0), a.size // 2, []
for m in a.mesh:
    if (Path(m) / "x.tif").exists():
        g = np.stack([tifffile.imread(Path(m) / f"{c}.tif") for c in "zyx"], -1).astype(float)
    else:
        keys = re.findall(
            r"<Key>([^<]*)</Key>", requests.get(BUCKET, params={"list-type": 2, "prefix": m.strip("/") + "/"}, timeout=60).text
        )
        stamp = a.scan.split("/")[-1][:14]
        key = lambda c: next(k for k in keys if k.endswith(f"/{c}.tif") and f"-on-{stamp}" in k)
        g = np.stack(
            [tifffile.imread(io.BytesIO(requests.get(f"{BUCKET}/{key(c)}", timeout=300).content)) for c in "zyx"], -1
        ).astype(float)
    ok = (g > 0).all(-1)
    p = g[ok]
    mid = p[np.argmin(((p - np.median(p, 0)) ** 2).sum(1))].round().astype(int)
    z = mid[0]
    lo = mid - half
    x = vol.read(np.array([z, lo[1], lo[2]]), np.array([z + 1, lo[1] + a.size, lo[2] + a.size]))[0]
    pic = Image.fromarray(x).convert("RGB")
    line = pic.copy()
    d = ImageDraw.Draw(line)
    r, c = np.nonzero(ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:])
    q = np.stack([g[r, c], g[r + 1, c], g[r + 1, c + 1], g[r, c + 1]], 1)
    for four in q[((q[..., 0].min(1) <= z + 0.5) & (q[..., 0].max(1) >= z + 0.5))]:
        for t in (four[[0, 1, 2]], four[[0, 2, 3]]):
            hit = [
                u + (v - u) * (z + 0.5 - u[0]) / (v[0] - u[0])
                for u, v in zip(t, np.roll(t, -1, 0))
                if (u[0] - z - 0.5) * (v[0] - z - 0.5) < 0
            ]
            if len(hit) == 2:
                d.line([tuple(h[[2, 1]] - lo[[2, 1]]) for h in hit], fill=(255, 140, 0), width=2)
    tiles.append(np.vstack([np.array(pic), np.full((6, a.size, 3), 255, np.uint8), np.array(line)]))
    print(m, "z", z, flush=True)
Image.fromarray(np.hstack([w for t in tiles for w in (t, np.full((t.shape[0], 6, 3), 255, np.uint8))][:-1])).save(
    a.out, quality=90
)
