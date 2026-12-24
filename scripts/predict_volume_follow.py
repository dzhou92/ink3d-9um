"""3D ink for a box of an open 8-9 um scan, with no traced sheet, as OME-Zarr that lines up with the scan.

    python scripts/predict_volume_follow.py SCAN OUT.zarr --box Z0 Z1 Y0 Y1 X0 X1 --um 9.366 [--centre umbilicus.npy] [--every 48]

SCAN: path of the scan inside the open data bucket. The box is in level-0 voxels and is widened to whole 128-voxel chunks.
Every value comes from crops of 256^3 voxels read one at a time (ink3d/follow.py). Overlapping crops are blended.
--centre: rows of z, y, x along the scroll's centre line. Without it, the middle of the scan's papyrus mask is used.
Values: 0 = no papyrus, 1-255 = ink score from 0 to 1. Finished chunks are kept, so it can be interrupted.
"""
import argparse, json, time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
from numcodecs import Blosc
from torch.nn import functional as F
from ink3d.centre import centre_line
from ink3d.data import RamCache
from ink3d.follow import REACH, SIDE, STEP, Follower
from ink3d.reader import load_reader
from ink3d.volume import DATA

a = argparse.ArgumentParser(); a.add_argument("scan"); a.add_argument("out", type=Path); a.add_argument("--box", type=int, nargs=6, required=True); a.add_argument("--um", type=float, required=True)
a.add_argument("--every", type=int, default=48); a.add_argument("--centre"); a.add_argument("--reader", help="other weights of the same network; default: the published reader-v3"); a = a.parse_args()
C, G, HALF = 128, a.every, 48  # chunk, crop spacing, half size of the cube each crop writes
vol = RamCache(a.scan, 0, 3.0); lo, hi = np.array(a.box[::2]), np.array(a.box[1::2]); assert (lo >= 0).all() and (hi <= vol.shape).all() and (lo < hi).all(), vol.shape
if a.centre: c = np.load(a.centre); mid = lambda z: np.array([np.interp(z, c[:, 0], c[:, i]) for i in (1, 2)])
else: mid = centre_line(a.scan)
L = a.out / "0"; L.mkdir(parents=True, exist_ok=True); comp = Blosc("zstd", 3, Blosc.SHUFFLE); ax = [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
(a.out / ".zgroup").write_text('{"zarr_format": 2}')
(a.out / ".zattrs").write_text(json.dumps({"multiscales": [{"version": "0.4", "name": "ink", "axes": ax, "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [a.um] * 3}]}]}], "source": a.scan, "box_zyx": [lo.tolist(), hi.tolist()], "reader": Path(a.reader or "reader-v3").name, "crop_spacing": G}, indent=1))
(L / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": list(vol.shape), "chunks": [C] * 3, "dtype": "|u1", "compressor": comp.get_config(), "fill_value": 0, "order": "C", "filters": None, "dimension_separator": "/"}))
follow, net = Follower(), load_reader(a.reader); r = torch.arange(-HALF, HALF, device="cuda").float(); cube = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1); ball = torch.exp(-(cube ** 2).sum(-1) / (2 * (HALF / 2) ** 2))
done = OrderedDict()  # crop results, shared by neighbouring chunks

@torch.no_grad()
def crop(k, x):
    """Ink logits and weights in the cube of 2*HALF voxels round crop centre k."""
    m = mid(k[0]) - np.array(k[1:]); x = torch.from_numpy(x).cuda(); s = SIDE // 2
    if not (x[s - HALF:s + HALF, s - HALF:s + HALF, s - HALF:s + HALF] > 0).any(): return None
    l, R, h, _ = follow(x, net, torch.tensor([0.0, *m], device="cuda", dtype=torch.float32)); w = follow.locate(cube + s, R, h)
    v = F.grid_sample(l[None, None], (w / (torch.tensor(l.shape, device="cuda") - 1) * 2 - 1).flip(-1)[None], align_corners=True, padding_mode="border")[0, 0]
    d = w[..., 0] - REACH / STEP; g = ball * torch.exp(-(d * STEP / 10) ** 2 / 2) * (d.abs() <= REACH / STEP + 0.5); return (v * g).half().cpu(), g.half().cpu()

todo = [tuple(int(i) for i in c) for c in np.stack(np.meshgrid(*[np.arange(l // C, (h - 1) // C + 1) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)]
todo = [c for c in todo if not (L / "/".join(map(str, c))).exists()]; print(len(todo), "chunks to do", flush=True); t0 = time.time(); n = 0
with ThreadPoolExecutor(8) as ex:
    for i, c in enumerate(todo):
        o = np.array(c) * C; ks = [tuple(int(j) for j in k) for k in np.stack(np.meshgrid(*[np.arange((p - HALF) // G + 1, (p + C + HALF - 1) // G + 1) * G for p in o], indexing="ij"), -1).reshape(-1, 3)]
        new = [k for k in ks if k not in done]
        for k, x in zip(new, ex.map(lambda k: vol.read(np.array(k) - SIDE // 2, np.array(k) + SIDE // 2), new)): done[k] = crop(k, x); n += 1
        tot, wt = torch.zeros((C,) * 3).cuda(), torch.zeros((C,) * 3).cuda()
        for k in ks:
            done.move_to_end(k)
            if done[k] is None: continue
            b = np.array(k) - HALF - o; s, e = np.maximum(b, 0), np.minimum(b + 2 * HALF, C); dst = tuple(slice(*p) for p in zip(s, e)); src = tuple(slice(*p) for p in zip(s - b, e - b)); v, g = done[k]
            tot[dst] += v[src].cuda().float(); wt[dst] += g[src].cuda().float()
        while len(done) > 1500: done.popitem(last=False)
        ct = torch.from_numpy(vol.read(o, o + C)).cuda(); p = ((torch.sigmoid(tot / wt.clamp(min=1e-4)) * 254 + 1).round() * (ct > 0) * (wt > 1e-4)).byte().cpu().numpy()
        f = L / "/".join(map(str, c)); f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f.name + ".part"); t.write_bytes(comp.encode(np.ascontiguousarray(p))); t.replace(f)
        print(c, "papyrus %.2f" % (p > 0).mean(), "over 0.6 %.4f" % (p > 153).mean(), "covered %.3f" % float((wt > 1e-4).float().mean()), "crops", n, round(time.time() - t0), "s", flush=True)
