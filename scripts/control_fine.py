"""Positive control: the organisers' 2.4 um model on the real 2.4 um scan along part of a labelled sheet.

If the letters show here, the labels, the sheet and its position are right, and a poor reading of the coarse scan
is a fact about the coarse scan.  python scripts/control_fine.py FOLDER R0 R1 C0 C1 OUT.png   (map pixels, from the first labelled one)
"""

import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, tifffile, torch
from scipy.ndimage import map_coordinates
from PIL import Image
from ink3d.data import RamCache
from ink3d.volume import DATA
from ink3d.scrolls import PAIRS, volume_path
from ink3d.surface import Sheet
from ink3d.transfer import ink_logits, load_checkpoint

folder, R0, R1, C0, C1, dst = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6]
t0 = time.time()
MATCH, GREY = "--match" in sys.argv, []
s = Sheet(folder)
use = s.ok & (s.label >= 0)
r, c = np.nonzero(use)
r0, c0 = r.min(), c.min()
box = np.zeros_like(use)
box[r0 + R0 : r0 + R1, c0 + C0 : c0 + C1] = True
use &= box
r, c = np.nonzero(use)
y = s.label[use] == 1
# the organisers' own placement of this sheet in the fine scan: one mesh point per 20 fine canvas pixels
m = next((s.dir / "mesh").glob("*-on-20260319124803-2.403um.tifxyz"))
g = np.stack([tifffile.imread(m / f"{k}.tif") for k in "zyx"], -1).astype(np.float64)
gn = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
at = lambda a: np.stack(
    [
        map_coordinates(a[..., i], [(r * s.zoom[0] + s.offset[0]) / 20, (c * s.zoom[1] + s.offset[1]) / 20], order=1)
        for i in range(3)
    ],
    -1,
)
pos, nor = at(g), at(gn)
nor /= np.linalg.norm(nor, axis=1, keepdims=True)
vol = RamCache(volume_path("PHerc0841", PAIRS["PHerc0841"].fine), 0, 3.0)
C = 64
print("fine positions", pos.min(0).round(), pos.max(0).round(), "pixels", len(pos), flush=True)
D = np.arange(-32, 33, 8)  # fine voxels along the normal, +-77 um
K = np.concatenate([np.floor((pos + nor * d) / C).astype(np.int64) for d in D])
core = np.unique((K[:, 0] << 40) | (K[:, 1] << 20) | K[:, 2])
core = np.stack([core >> 40, (core >> 20) & 0xFFFFF, core & 0xFFFFF], 1)
base = core.min(0)
idx = np.zeros(core.max(0) - base + 1, np.int32)
idx[tuple((core - base).T)] = np.arange(len(core))
net = load_checkpoint(DATA / "stos-25.57m-linear-fs4.pt", device="cuda")[0].eval()
out = np.zeros((len(core), 16, 16, 16), np.float32)
B = 16
print("windows", len(core), flush=True)
read = lambda i: torch.from_numpy(np.stack([vol.read(k * C - 32, k * C + 96) for k in core[i : i + B]]))
with ThreadPoolExecutor(6) as ex, torch.no_grad():
    for i, x in zip(range(0, len(core), B), ex.map(read, range(0, len(core), B))):
        x = x.cuda().float()
        if MATCH:  # grey levels of each window moved to those of the training scan
            v = (x > 0).float()
            n = v.sum((1, 2, 3), keepdim=True).clamp(min=1)
            mu = (x * v).sum((1, 2, 3), keepdim=True) / n
            sd = (((x - mu) ** 2 * v).sum((1, 2, 3), keepdim=True) / n).sqrt().clamp(min=1)
            GREY.append((float(mu.mean()) / 255, float(sd.mean()) / 255))
            x = (((x - mu) / sd * 0.167 + 0.288).clamp(1e-3, 1) * v) * 255
        with torch.autocast("cuda", torch.bfloat16):
            f = net(x / 255, x > 0)
        f = f.float()[:, :, 8:24, 8:24, 8:24]
        out[i : i + B] = ink_logits(net.ink, f.permute(0, 2, 3, 4, 1).reshape(-1, f.shape[1])).view(-1, 16, 16, 16).cpu().numpy()
        if i % 480 == 0:
            print(i, round(time.time() - t0), flush=True)
if GREY:
    print("window grey mean, spread", np.mean(GREY, 0).round(3), "training scan 0.288 0.167")
L = []
for d in D:
    p = np.round(pos + nor * d).astype(np.int64)
    k, q = p // C, p % C
    j = idx[tuple((k - base).clip(0, np.array(idx.shape) - 1).T)]
    L.append(out[j, q[:, 0] // 4, q[:, 1] // 4, q[:, 2] // 4])
L = np.stack(L, 1)


def auc(v):
    o = np.argsort(v)
    k = np.empty(len(v))
    k[o] = np.arange(1, len(v) + 1)
    n = y.sum()
    return float((k[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


print(
    "AUC by depth in um",
    {int(round(d * 2.403)): round(auc(L[:, e]), 3) for e, d in enumerate(D)},
    "mean",
    round(auc(L.mean(1)), 3),
    "max",
    round(auc(L.max(1)), 3),
    "sec",
    round(time.time() - t0),
)


def img(v, a, b):
    m = np.full((R1 - R0, C1 - C0), 24, np.uint8)
    m[r - r0 - R0, c - c0 - C0] = np.clip((v - a) / (b - a), 0, 1) * 215 + 40
    return m


m = L.max(1)
Image.fromarray(np.hstack([img(m, *np.percentile(m, [50, 99])), img(y.astype(float), 0, 1)])).save(dst)
