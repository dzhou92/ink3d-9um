"""Ink probability for a box of a public 8-9 um scan, written as OME-Zarr that lines up with the scan.

    python scripts/predict_volume.py SCAN OUT.zarr --model MODEL.pt --box Z0 Z1 Y0 Y1 X0 X1 --um 9.366

SCAN: path of the scan inside the open data bucket. The box is in level-0 voxels and is widened to whole 128-voxel chunks.
Only voxels inside the box, and a margin of a third of a window or more round each chunk, are ever read: nothing else influences the result.
Run it again after an interruption: finished chunks are kept. Values: 0 = no papyrus, 1-255 = probability from 0 to 1.
"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
from numcodecs import Blosc
from ink3d.volume import Volume
from ink3d.transfer import load_any

a = argparse.ArgumentParser(); a.add_argument("scan"); a.add_argument("out", type=Path); a.add_argument("--model", required=True)
a.add_argument("--box", type=int, nargs=6, required=True); a.add_argument("--um", type=float, required=True); a.add_argument("--window", type=int, default=96); a = a.parse_args()
C, W = 128, a.window; STEP = W // 2; M = next(m for m in range(W // 3, W + 1) if (C + 2 * m - W) % STEP == 0)  # windows must fit the padded chunk exactly
B = max(1, 24 * 32**3 // W**3); vol = Volume(a.scan, 0); net = load_any(a.model)
lo, hi = np.array(a.box[::2]), np.array(a.box[1::2]); assert (lo >= 0).all() and (hi <= vol.shape).all() and (lo < hi).all(), vol.shape
L = a.out / "0"; L.mkdir(parents=True, exist_ok=True); comp = Blosc("zstd", 3, Blosc.SHUFFLE)
ax = [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
(a.out / ".zgroup").write_text('{"zarr_format": 2}')
(a.out / ".zattrs").write_text(json.dumps({"multiscales": [{"version": "0.4", "name": "ink", "axes": ax, "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [a.um] * 3}]}]}], "source": a.scan, "box_zyx": [lo.tolist(), hi.tolist()], "model": Path(a.model).name}, indent=1))
(L / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": list(vol.shape), "chunks": [C] * 3, "dtype": "|u1", "compressor": comp.get_config(), "fill_value": 0, "order": "C", "filters": None, "dimension_separator": "/"}))
g = torch.arange(W, device="cuda").float() - (W - 1) / 2; g = torch.exp(-g**2 / (2 * (W / 4) ** 2)); g = g[:, None, None] * g[:, None] * g
todo = [tuple(c) for c in np.stack(np.meshgrid(*[np.arange(l // C, (h - 1) // C + 1) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)]
todo = [c for c in todo if not (L / "/".join(map(str, c))).exists()]; print(len(todo), "chunks to do", flush=True)

@torch.no_grad()
def predict(x):  # overlapping windows with a smooth weight, every window seeing only itself
    x = torch.from_numpy(x).cuda().float(); n = x.shape[0]; tot, wt = torch.zeros_like(x), torch.zeros_like(x)
    st = [(z, y, u) for z in range(0, n - W + 1, STEP) for y in range(0, n - W + 1, STEP) for u in range(0, n - W + 1, STEP)]
    st = [(z, y, u) for z, y, u in st if (x[z:z+W, y:y+W, u:u+W] > 0).any()]
    for i in range(0, len(st), B):
        with torch.autocast("cuda", torch.bfloat16): q = net(torch.stack([x[z:z+W, y:y+W, u:u+W] for z, y, u in st[i:i+B]]))
        for (z, y, u), p in zip(st[i:i+B], q.float()): tot[z:z+W, y:y+W, u:u+W] += g * p; wt[z:z+W, y:y+W, u:u+W] += g
    p = (torch.sigmoid(tot / wt.clamp(min=1e-6)) * 254 + 1).round() * (x > 0)
    return p[M:-M, M:-M, M:-M].byte().cpu().numpy()

t0 = time.time(); read = lambda c: vol.read(np.array(c) * C - M, np.array(c) * C + C + M)
with ThreadPoolExecutor(2) as ex:
    for i, (c, x) in enumerate(zip(todo, ex.map(read, todo))):
        p = predict(x) if x.any() else np.zeros((C,) * 3, np.uint8); f = L / "/".join(map(str, c)); f.parent.mkdir(parents=True, exist_ok=True)
        t = f.with_name(f.name + ".part"); t.write_bytes(comp.encode(np.ascontiguousarray(p))); t.replace(f)
        print(c, "papyrus", round(float((p > 0).mean()), 2), "ink over 0.5", round(float((p > 128).mean()), 4), round(time.time() - t0), "s", flush=True)
