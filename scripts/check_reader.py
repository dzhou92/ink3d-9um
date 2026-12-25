"""The rebuilt reader must reproduce the published reader-v3 map of sheet s1 from the raw scan."""

import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from scipy.ndimage import map_coordinates
from ink3d.data import RamCache
from ink3d.reader import LAYERS, load_reader, normalise
from ink3d.scrolls import PAIRS, volume_path
from ink3d.surface import Sheet

torch.cuda.set_per_process_memory_fraction(0.25)
t0 = time.time()
T = 384
s = Sheet("20260220213127-w00")
vol = RamCache(volume_path("PHerc0841", PAIRS["PHerc0841"].coarse), 0, 2.0)
r0, c0, H, W = 1536, 2496, 1152, 768
pub = s.reading("reader-v3").astype(np.float32)
P, N = s.pos[r0 : r0 + H, c0 : c0 + W], s.normal[r0 : r0 + H, c0 : c0 + W]
X = np.zeros((LAYERS, H, W), np.float32)


def fill(a):
    i, j = a
    p = P[i : i + 64, j : j + 64]
    n = N[i : i + 64, j : j + 64]
    q = p[None] + n[None] * (np.arange(LAYERS) - LAYERS // 2)[:, None, None, None]
    lo = np.floor(q.min((0, 1, 2))).astype(int)
    hi = np.ceil(q.max((0, 1, 2))).astype(int) + 2
    X[:, i : i + 64, j : j + 64] = map_coordinates(vol.read(lo, hi).astype(np.float32), np.moveaxis(q - lo, -1, 0), order=1)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(fill, [(i, j) for i in range(0, H, 64) for j in range(0, W, 64)]))
net = load_reader()
h = torch.hann_window(T, periodic=False).cuda() + 1e-3
g = h[:, None] * h
print("rendered", round(time.time() - t0), "s")
for way in ("forward", "reverse"):
    x = torch.from_numpy(X if way == "forward" else X[::-1].copy()).cuda()
    tot = torch.zeros(H, W).cuda()
    wt = torch.zeros(H, W).cuda()
    with torch.no_grad():
        for i in range(0, H - T + 1, T // 2):
            for j in range(0, W - T + 1, T // 2):
                p = torch.sigmoid(net(normalise(x[None, :, i : i + T, j : j + T]))[0])
                tot[i : i + T, j : j + T] += p * g
                wt[i : i + T, j : j + T] += g
    a = (tot / wt).cpu().numpy() * 255
    k = (slice(100, H - 100), slice(100, W - 100))
    b = pub[r0 : r0 + H, c0 : c0 + W]
    print(
        way,
        "correlation with the published map %.4f, median difference %.1f of 255"
        % (np.corrcoef(a[k].ravel(), b[k].ravel())[0, 1], np.median(np.abs(a[k] - b[k]))),
    )
