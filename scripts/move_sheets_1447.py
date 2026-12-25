"""Put the eleven PHerc. 1447 sheets of May 2, 2025 where they belong in the scan they are published for.

    python scripts/move_sheets_1447.py OUT_FOLDER

The published grids are in the voxels of another scan of the same scroll: 7.91 um instead of 8.64, and the other way up. scores/1447_moves.json holds one
transform per sheet (rows: new z, y, x; columns: old z, y, x and a shift). Writes OUT_FOLDER/<sheet>/x.tif, y.tif, z.tif and meta.json (tifxyz) in voxels of
scan 20250521151220. Check them with check_trace.py. How the transforms were found: README, "Eleven sheets in the wrong place".
"""
import io, json, re, sys
from pathlib import Path
import numpy as np, requests, tifffile
from ink3d.volume import BUCKET
out = Path(sys.argv[1]); SCAN = "20250521151220"; moves = json.loads((Path(__file__).parents[1] / "scores" / "1447_moves.json").read_text(encoding="utf-8"))["sheets"]
for name, m in moves.items():
    keys = re.findall(r"<Key>([^<]*)</Key>", requests.get(BUCKET, params={"list-type": 2, "prefix": f"PHerc1447/segments/{name}/mesh/"}, timeout=60).text); x = next(k for k in keys if k.endswith("/x.tif") and f"-on-{SCAN}" in k)
    g = np.stack([tifffile.imread(io.BytesIO(requests.get(f"{BUCKET}/{x[:-5]}{c}.tif", timeout=300).content)) for c in "zyx"], -1).astype(np.float64); ok = (g > 0).all(-1); M = np.array(m["matrix"]); new = np.full(g.shape, -1.0); new[ok] = g[ok] @ M[:, :3].T + M[:, 3]
    d = out / name; d.mkdir(parents=True, exist_ok=True); [tifffile.imwrite(d / f"{c}.tif", new[..., i].astype(np.float32)) for i, c in enumerate("zyx")]
    size = float(np.cbrt(np.linalg.det(M[:, :3]))); p = new[ok]; old = requests.get(f"{BUCKET}/{x[:-5]}meta.json", timeout=60); meta = old.json() if old.ok else {}
    meta.update(uuid=name + "-moved", scale=[round(s / size, 6) for s in meta.get("scale", [.05, .05])], bbox=[p.min(0)[::-1].round(2).tolist(), p.max(0)[::-1].round(2).tolist()]); (d / "meta.json").write_text(json.dumps(meta, indent=1)); print(name, "size", round(size, 4), "z", p[:, 0].min().round(), "to", p[:, 0].max().round(), flush=True)
