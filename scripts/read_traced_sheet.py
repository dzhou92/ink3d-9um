"""Read a traced sheet with the public 2D reader-v3, straight from the scan.

    python scripts/read_traced_sheet.py SCAN MESH_FOLDER OUT_FOLDER [--memory 0.5] [--shift 0]

MESH_FOLDER: a tifxyz folder on this computer (x.tif, y.tif, z.tif, meta.json), or a folder of such folders. One pixel is one voxel of the scan.
Writes for each sheet <name>.npz (scan in the middle layer, ink seen from both sides, 0 to 255) and <name>.jpg (scan, ink one way, ink the other way).
"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, tifffile, torch
from PIL import Image
from scipy.ndimage import map_coordinates
from ink3d.data import RamCache
from ink3d.reader import LAYERS, load_reader, normalise
a = argparse.ArgumentParser(); a.add_argument("scan"); a.add_argument("mesh", type=Path); a.add_argument("out", type=Path); a.add_argument("--memory", type=float, default=.5); a.add_argument("--shift", type=int, default=0, help="voxels above (+) or below (-) the sheet"); a = a.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(a.memory); T, B = 384, 64; vol, net = RamCache(a.scan, 0, 3.0), load_reader(); win = torch.hann_window(T, periodic=False).cuda() + 1e-3; win = win[:, None] * win
for d in [a.mesh] if (a.mesh / "x.tif").exists() else sorted(p for p in a.mesh.iterdir() if (p / "x.tif").exists()):
    t0 = time.time(); g = np.stack([tifffile.imread(d / f"{c}.tif") for c in "zyx"], -1).astype(np.float64); ok = (g > 0).all(-1); step = 1 / json.loads((d / "meta.json").read_text())["scale"][0]; H, W = (int((n - 1) * step) for n in ok.shape)
    X, seen = np.zeros((LAYERS, H, W), np.float32), np.zeros((H, W), bool); full = np.where(ok[..., None], g, np.nan)
    def fill(ij):
        r, c = np.arange(max(ij[0] - 1, 0), min(ij[0] + B + 1, H)), np.arange(max(ij[1] - 1, 0), min(ij[1] + B + 1, W)); r0, c0 = int(r[0] / step), int(c[0] / step); part = full[r0:int(r[-1] / step) + 2, c0:int(c[-1] / step) + 2]
        if np.isnan(part[..., 0]).all(): return
        i, j = r / step - r0, c / step - c0; i0, j0 = np.minimum(i.astype(int), part.shape[0] - 2), np.minimum(j.astype(int), part.shape[1] - 2); u, v = (i - i0)[:, None, None], (j - j0)[None, :, None]  # straight lines between grid points; a missing corner leaves the pixel out
        p = (part[i0][:, j0] * (1 - u) + part[i0 + 1][:, j0] * u) * (1 - v) + (part[i0][:, j0 + 1] * (1 - u) + part[i0 + 1][:, j0 + 1] * u) * v; n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        k = (slice(int(r[0] < ij[0]), int(r[0] < ij[0]) + min(B, H - ij[0])), slice(int(c[0] < ij[1]), int(c[0] < ij[1]) + min(B, W - ij[1]))); p, n = p[k], n[k]; good = np.isfinite(p[..., 0]) & np.isfinite(n[..., 0])
        if not good.any(): return
        q = p[good][None] + n[good][None] * (np.arange(LAYERS) - LAYERS // 2 + a.shift)[:, None, None]; lo, hi = np.floor(q.min((0, 1))).astype(int), np.ceil(q.max((0, 1))).astype(int) + 2
        if (lo < 0).any() or (hi > np.array(vol.shape)).any(): return
        out = np.zeros((LAYERS, *good.shape), np.float32); out[:, good] = map_coordinates(vol.read(lo, hi).astype(np.float32), np.moveaxis(q - lo, -1, 0), order=1); s = (slice(ij[0], ij[0] + good.shape[0]), slice(ij[1], ij[1] + good.shape[1])); X[(slice(None), *s)] = out; seen[s] = good
    with ThreadPoolExecutor(12) as ex: list(ex.map(fill, [(i, j) for i in range(0, H, B) for j in range(0, W, B)]))
    P = np.pad(X, ((0, 0), (0, max(T - H, 0)), (0, max(T - W, 0)))); h, w = P.shape[1:]; ink = []
    for x in (P, P[::-1].copy()):
        x = torch.from_numpy(x); tot, wt = torch.zeros(h, w).cuda(), torch.zeros(h, w).cuda()
        with torch.no_grad():
            for i in sorted({*range(0, h - T, T // 2), h - T}):
                for j in sorted({*range(0, w - T, T // 2), w - T}):
                    y = x[:, i:i + T, j:j + T]
                    if float((y[LAYERS // 2] > 0).float().mean()) > .1: tot[i:i + T, j:j + T] += torch.sigmoid(net(normalise(y[None].cuda()))[0]) * win; wt[i:i + T, j:j + T] += win
        ink.append(((tot / wt.clamp(min=1e-3))[:H, :W].cpu().numpy() * 255 * seen).round().astype(np.uint8))
    grey = X[LAYERS // 2].round().astype(np.uint8); np.savez_compressed(a.out / f"{d.name}.npz", scan=grey, forward=ink[0], reverse=ink[1], seen=seen); bar = np.full((H, 12), 255, np.uint8); Image.fromarray(np.hstack([grey, bar, ink[0], bar, ink[1]])).save(a.out / f"{d.name}.jpg", quality=88)
    print(d.name, (H, W), "area cm2 %.1f" % (seen.sum() * (8.64e-4) ** 2), "ink above half: %.3f and %.3f" % tuple((k[seen] > 127).mean() for k in ink), round(time.time() - t0), "s", flush=True)
