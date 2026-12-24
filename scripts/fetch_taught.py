"""Fetch the organisers' readings of the 2.4 um scans for sheets that also lie on a native 8-9 um scan, reduced 4x."""
import io, json, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, tifffile
from ink3d.volume import BUCKET, DATA
from ink3d.scrolls import PAIRS
(DATA / "taught").mkdir(exist_ok=True)
def one(r):
    s, seg, det, mesh = r; f = PAIRS[s].fine; o = DATA / "taught" / f"{seg}.npy"
    if o.exists(): return 0
    n = next((x for x in det if f"volume-{f}-" in x and "new_canon" in x), None); m = next((x for x in mesh if f"-on-{f}-" in x and "-t2" not in x), None)
    if not n or not m: return 0
    root = f"{BUCKET}/{s}/segments/{seg}"; tot = 0
    for c in "xyz":
        p = DATA / "segments" / seg / "mesh" / m / f"{c}.tif"
        if not p.exists():
            b = requests.get(f"{root}/mesh/{m}/{c}.tif", timeout=300); b.raise_for_status(); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b.content); tot += len(b.content)
    b = requests.get(f"{root}/ink-detection/{n}", timeout=600); b.raise_for_status(); a = tifffile.imread(io.BytesIO(b.content)); h, w = (k // 4 for k in a.shape)
    np.save(o, a[:h * 4, :w * 4].reshape(h, 4, w, 4).mean((1, 3), dtype=np.float32).round().astype(np.uint8)); return tot + len(b.content)
R = [r for r in json.load(open(DATA / "all_segments.json")) if r[0] in PAIRS and r[0] != "PHerc0841"]
with ThreadPoolExecutor(5) as ex: print(len(R), "sheets", round(sum(ex.map(one, R)) / 1e9, 1), "GB")
