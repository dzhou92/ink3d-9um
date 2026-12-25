"""3D ink for a box of an open 8-9 um scan, with no traced sheet, as OME-Zarr that lines up with the scan.

    python scripts/predict_volume_follow.py SCAN OUT.zarr --z Z0 Z1 [--box Z0 Z1 Y0 Y1 X0 X1] [--centre umbilicus.npy]

SCAN: path of the scan inside the open data bucket. --z takes the full width of the scan, --box a part of it;
neither: the whole scan. In level-0 voxels, widened to whole 128-voxel chunks. Several cards can work on different z-ranges of the same OUT.
Every value comes from crops of 256^3 voxels read one at a time (ink3d/follow.py). Overlapping crops are blended.
--centre: rows of z, y, x along the scroll's centre line, .npy or .csv (centres/ holds the ones we used). Without it, the middle of the scan's papyrus mask is used.
Values: 0 = no papyrus, 1-255 = ink score from 0 to 1. Finished chunks are kept, so it can be interrupted.
"""

import argparse, json, re, time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
from numcodecs import Blosc
from torch.nn import functional as F
from ink3d.centre import centre_line
from ink3d.data import RamCache
from ink3d.follow import EVERY, REACH, SIDE, STEP, Follower
from ink3d.reader import load_reader
from ink3d.volume import DATA

a = argparse.ArgumentParser()
a.add_argument("scan")
a.add_argument("out", type=Path)
a.add_argument("--box", type=int, nargs=6)
a.add_argument("--z", type=int, nargs=2)
a.add_argument("--um", type=float, help="voxel size in micrometres; default: from the name of the scan")
a.add_argument("--every", type=int, default=EVERY)
a.add_argument("--centre")
a.add_argument("--reader", default="reader-v3")
a = a.parse_args()
C, G, HALF, WIDE = 128, a.every, 64, 10  # chunk, crop spacing, half size of the cube each crop writes, chunks per column
vol = RamCache(a.scan, 0, 3.0)
box = a.box or [*(a.z or (0, vol.shape[0])), 0, vol.shape[1], 0, vol.shape[2]]
lo, hi = np.array(box[::2]), np.array(box[1::2])
um = a.um or float(re.search(r"-([\d.]+)um", a.scan).group(1))
assert (lo >= 0).all() and (hi <= vol.shape).all() and (lo < hi).all(), vol.shape
if a.centre:
    c = np.loadtxt(a.centre, delimiter=",", skiprows=1) if a.centre.endswith(".csv") else np.load(a.centre)
    mid = lambda z: np.array([np.interp(z, c[:, 0], c[:, i]) for i in (1, 2)])
else:
    mid = centre_line(a.scan)
L = a.out / "0"
L.mkdir(parents=True, exist_ok=True)
comp = Blosc("zstd", 3, Blosc.SHUFFLE)
ax = [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
(a.out / ".zgroup").write_text('{"zarr_format": 2}')
(a.out / ".zattrs").write_text(
    json.dumps(
        {
            "multiscales": [
                {
                    "version": "0.4",
                    "name": "ink",
                    "axes": ax,
                    "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [um] * 3}]}],
                }
            ],
            "source": a.scan,
            "box_zyx": [lo.tolist(), hi.tolist()],
            "reader": Path(a.reader or "reader-v3").name,
            "crop_spacing": G,
        },
        indent=1,
    )
)
(L / ".zarray").write_text(
    json.dumps(
        {
            "zarr_format": 2,
            "shape": list(vol.shape),
            "chunks": [C] * 3,
            "dtype": "|u1",
            "compressor": comp.get_config(),
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": "/",
        }
    )
)
follow, net = Follower(), load_reader(a.reader)
S = SIDE // 2
CUT = 20  # rim of the window that is never used
done = OrderedDict()  # crop results, shared by neighbouring chunks
size = torch.tensor([2 * REACH // STEP + 1, SIDE - 2 * CUT, SIDE - 2 * CUT], device="cuda")
centre = (size - 1) / 2
spread = torch.tensor([10 / STEP, SIDE / 5, SIDE / 5], device="cuda")


@torch.no_grad()
def crop(k, x):
    """Read the crop round k. Kept: ink logits of the flattened window, its frame and height map."""
    x = torch.from_numpy(x).cuda()
    if not (x[S - HALF : S + HALF, S - HALF : S + HALF, S - HALF : S + HALF] > 0).any():
        return None
    l, R, h, _ = follow(x, net, torch.tensor([0.0, *(mid(k[0]) - np.array(k[1:]))], device="cuda", dtype=torch.float32))
    return (
        l[:, CUT:-CUT, CUT:-CUT].half().cpu(),
        R,
        F.interpolate(h[None, None], size=(65, 65), mode="bilinear", align_corners=True)[0, 0],
    )


@torch.no_grad()
def place(k, o, tot, wt):
    """Add the result of crop k to the chunk that starts at o."""
    b = np.array(k) - HALF - o
    s, e = np.maximum(b, 0), np.minimum(b + 2 * HALF, C)
    dst = tuple(slice(*p) for p in zip(s, e))
    l, R, h = done[k]
    q = torch.stack(
        torch.meshgrid(
            *[torch.arange(i, j, device="cuda", dtype=torch.float32) + float(c - v + S) for i, j, c, v in zip(s, e, o, k)],
            indexing="ij",
        ),
        -1,
    )
    w = follow.locate(q, R, h)
    w[..., 1:] -= CUT
    g = torch.exp(-(((w - centre) / spread) ** 2).sum(-1) / 2) * ((w > -0.5) & (w < size - 0.5)).all(-1)
    g = g * ((HALF - (q - S).abs()) / 24).clamp(0.01, 1).prod(-1)  # fade out towards the faces of the cube: no seams
    v = F.grid_sample(
        l.cuda().float()[None, None], (w / (size - 1) * 2 - 1).flip(-1)[None], align_corners=True, padding_mode="border"
    )[0, 0]
    tot[dst] += v * g
    wt[dst] += g


todo = [
    tuple(int(i) for i in c)
    for c in np.stack(np.meshgrid(*[np.arange(l // C, (h - 1) // C + 1) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(
        -1, 3
    )
]
todo = sorted((c for c in todo if not (L / "/".join(map(str, c))).exists()), key=lambda c: (c[1] // WIDE, c[2] // WIDE, *c))
print(len(todo), "chunks to do", flush=True)
t0 = time.time()
n = 0
with ThreadPoolExecutor(8) as ex:
    for c in todo:
        o = np.array(c) * C
        ct = torch.from_numpy(vol.read(o, o + C)).cuda()
        p = np.zeros((C,) * 3, np.uint8)
        cover = 1.0
        if (ct > 0).any():
            ks = [
                tuple(int(j) for j in k)
                for k in np.stack(
                    np.meshgrid(*[np.arange((q - HALF) // G + 1, (q + C + HALF - 1) // G + 1) * G for q in o], indexing="ij"), -1
                ).reshape(-1, 3)
            ]
            new = [k for k in ks if k not in done]
            for k, x in zip(new, ex.map(lambda k: vol.read(np.array(k) - S, np.array(k) + S), new)):
                done[k] = crop(k, x)
                n += 1
            tot, wt = torch.zeros((C,) * 3).cuda(), torch.zeros((C,) * 3).cuda()
            for k in ks:
                done.move_to_end(k)
                if done[k] is not None:
                    place(k, o, tot, wt)
            while len(done) > 5 * (WIDE * C // G + 4) ** 2:
                done.popitem(last=False)
            cover = float((wt > 1e-3)[ct > 0].float().mean())
            p = ((torch.sigmoid(tot / wt.clamp(min=1e-3)) * 254 + 1).round() * (ct > 0) * (wt > 1e-3)).byte().cpu().numpy()
        f = L / "/".join(map(str, c))
        f.parent.mkdir(parents=True, exist_ok=True)
        t = f.with_name(f.name + ".part")
        t.write_bytes(comp.encode(np.ascontiguousarray(p)))
        t.replace(f)
        print(
            c,
            "papyrus %.2f" % (p > 0).mean(),
            "over 0.6 %.4f" % (p > 153).mean(),
            "covered %.3f" % cover,
            "crops",
            n,
            round(time.time() - t0),
            "s",
            flush=True,
        )
