"""Read ink along a prepared sheet with a 3D model.  python scripts/predict_sheet.py SHEET MODEL NAME [WINDOW]

MODEL: a checkpoint, `stos` (organisers' 2.4 um model, coarse scan enlarged 4x, grey matched inside the crop as ours) or
`stos-cdf` (the same with a full histogram match to the fine training scan, the recipe in the announcement).
Windows are 32 voxels (0.3 mm) wide unless given; each voxel is read from the central half of one window.
Saves logits at 9 depths, -4..4 voxels from the sheet along its normal.
"""

import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from scipy.ndimage import map_coordinates
from ink3d.data import RamCache, Labels
from ink3d.volume import DATA, Volume
from ink3d.scrolls import PAIRS, volume_path
from ink3d.transfer import from_stos, load

sheet, model, name = sys.argv[1:4]
t0 = time.time()
torch.cuda.set_per_process_memory_fraction(0.4)
W = int(sys.argv[4]) if len(sys.argv) > 4 else 32
C = W // 2
s = np.load(DATA / "sheets" / f"{sheet}.npz")
scroll = str(s["scroll"])
vol = RamCache(volume_path(scroll, PAIRS[scroll].coarse), 0, 3.0)
pos, nor = s["pos"], s["normal"]
D = np.arange(-4, 5)
lut = None
if model.startswith("stos"):
    net = from_stos(DATA / "stos-25.57m-linear-fs4.pt").cuda().eval()
    if model == "stos-cdf":
        rng = np.random.default_rng(0)
        h = lambda v, P, r: sum(np.bincount(v.read(p - r, p + r).ravel(), minlength=256) for p in P).astype(float)
        hc = h(vol, np.round(pos[rng.integers(len(pos), size=24)]).astype(int), 32)
        l = Labels("PHerc1667")
        hf = h(Volume(volume_path("PHerc1667", "20251217075048"), 0), l.zyx[rng.integers(len(l.zyx), size=24)] * 4, 64)
        hc[0] = hf[0] = 0
        lut = np.interp(np.cumsum(hc) / hc.sum(), np.cumsum(hf) / hf.sum(), np.arange(256) / 255).astype(np.float32)
        lut[0] = 0
        lut = torch.from_numpy(lut).cuda()
else:
    ck = torch.load(model, map_location="cpu", weights_only=True)
    if "settings" in ck:
        net = load(model)[0]
    else:
        from ink3d.model import load as load_own, standardize

        own = load_own(model)[0]
        net = lambda x: own(standardize(x)[:, None])
    print("checkpoint step", ck["step"])
# windows whose central half holds some sheet voxel (all depths, plus one voxel for interpolation)
q = np.concatenate([np.floor((pos + nor * d) / C).astype(np.int64) for d in (-5, -2, 0, 2, 5)])
core = np.unique((q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2])
core = np.stack([core >> 40, (core >> 20) & 0xFFFFF, core & 0xFFFFF], 1)
base = core.min(0) - 1
idx = np.zeros(core.max(0) - base + 2, np.int32)
idx[tuple((core - base).T)] = np.arange(1, len(core) + 1)
out = np.zeros((len(core) + 1, C, C, C), np.float32)
B = max(1, 24 * 32**3 // W**3)


@torch.no_grad()
def run(x):
    x = x.cuda().float()
    with torch.autocast("cuda", torch.bfloat16):
        if lut is None:
            return net(x)
        return cdf_forward(lut[x.long()], (x > 0).float())  # same network, other grey matching


def cdf_forward(g, v):
    from torch.nn import functional as F
    from model import ink_logits

    n = g.shape[1]
    up = F.interpolate(g[:, None], scale_factor=4, mode="trilinear", align_corners=False)[:, 0]
    f = net.net(up, F.interpolate(v[:, None], scale_factor=4)[:, 0] > 0)
    l = ink_logits(net.net.ink, f.float().permute(0, 2, 3, 4, 1).reshape(-1, f.shape[1])).view(len(g), 1, n, n, n)
    t = (torch.arange(n, device=g.device) + 1.5 / 4) / (n - 1) * 2 - 1
    gr = torch.stack(torch.meshgrid(t, t, t, indexing="ij")[::-1], -1)[None].expand(len(g), -1, -1, -1, -1).float()
    return F.grid_sample(l, gr, align_corners=True, padding_mode="border")[:, 0]


print("windows", len(core), "setup sec", round(time.time() - t0), flush=True)
read = lambda i: torch.from_numpy(np.stack([vol.read(c * C - C // 2, c * C - C // 2 + W) for c in core[i : i + B]]))
with ThreadPoolExecutor(6) as ex:
    pend = []
    starts = iter(range(0, len(core), B))
    k = C // 2
    for i in starts:
        pend.append((i, ex.submit(read, i)))
        if len(pend) < 12:
            continue
        if i % (B * 40) == 0:
            print(i, round(time.time() - t0), flush=True)
        j, f = pend.pop(0)
        out[j + 1 : j + 1 + B] = run(f.result())[:, k : k + C, k : k + C, k : k + C].float().cpu().numpy()
    for j, f in pend:
        out[j + 1 : j + 1 + B] = run(f.result())[:, k : k + C, k : k + C, k : k + C].float().cpu().numpy()
res = np.empty((len(pos), len(D)), np.float16)
for e, d in enumerate(D):  # trilinear read across window cores
    p = pos + nor * d
    f0 = np.floor(p).astype(np.int64)
    w = p - f0
    acc = np.zeros(len(p), np.float32)
    for o in np.ndindex(2, 2, 2):
        v = f0 + o
        c, r = v // C, v % C
        acc += out[idx[tuple((c - base).T)], r[:, 0], r[:, 1], r[:, 2]] * np.prod(np.where(o, w, 1 - w), 1)
    res[:, e] = acc
(DATA / "sheet_pred").mkdir(exist_ok=True)
np.save(DATA / "sheet_pred" / f"{sheet}.{name}.npy", res)
print(sheet, name, "windows", len(core), "sec", round(time.time() - t0), flush=True)
