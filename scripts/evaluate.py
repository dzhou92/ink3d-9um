"""Score 3D ink models on human ink scribbles, on the native coarse scan of scrolls.

    python scripts/evaluate.py SCROLL MODEL [--z LO HI]
MODEL: path to our checkpoint, `stos-up` (organisers' 2.4 um model on the coarse scan, upsampled 4x and
matched to fine-scan grey levels, as their announcement suggests), or `stos-fine` (same model on the real fine scan).
Writes per-voxel logits to $INK3D_DATA/eval/ so models are compared on exactly the same voxels.
"""
import argparse, sys, time
import numpy as np, torch
from torch.nn import functional as F
from ink3d.data import Labels, coarse_volume
from ink3d.volume import DATA, Volume
from ink3d.scrolls import PAIRS, volume_path, published_transform

a = argparse.ArgumentParser(); a.add_argument("scroll"); a.add_argument("model"); a.add_argument("--z", type=int, nargs=2); a.add_argument("--name")
a = a.parse_args(); t0 = time.time()
lab = Labels(a.scroll, (lambda z: (z >= a.z[0]) & (z < a.z[1])) if a.z else None)
B, M = 64, 16  # score 64-voxel blocks, each seen with a 16-voxel margin
key = lab.zyx // B
blocks, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
vol = coarse_volume(a.scroll)
logit = np.full(len(lab.zyx), np.nan, np.float32)

if a.model.startswith("stos"):
    sys.path.insert(0, "third_party/stos")
    from model import load_checkpoint, ink_logits
    net, _ = load_checkpoint(DATA / "stos-25.57m-linear-fs4.pt", device="cuda"); net.eval()

    def field(ct, valid):
        with torch.autocast("cuda", torch.bfloat16): f = net(ct, valid)
        f = f.float(); V, C, *s = f.shape
        return ink_logits(net.ink, f.permute(0, 2, 3, 4, 1).reshape(-1, C)).view(V, *s)

if a.model == "stos-up":
    # grey-level match: coarse histogram of this scroll -> fine histogram of the model's main training scroll
    rng = np.random.default_rng(0); pick = blocks[rng.permutation(len(blocks))[:12]] * B
    hc = sum(np.bincount(vol.read(p, p + B).ravel(), minlength=256) for p in pick).astype(float); hc[0] = 0
    ref, rl = Volume(volume_path("PHerc1667", "20251217075048"), 0), Labels("PHerc1667")
    rp = rl.zyx[rng.permutation(len(rl.zyx))[:12]] * 4
    hf = sum(np.bincount(ref.read(p - 64, p + 64).ravel(), minlength=256) for p in rp).astype(float); hf[0] = 0
    cc, cf = np.cumsum(hc) / hc.sum(), np.cumsum(hf) / hf.sum()
    lut = torch.tensor(np.interp(cc, cf, np.arange(256)) / 255, dtype=torch.float32, device="cuda"); lut[0] = 0

if a.model == "stos-fine":
    p = PAIRS[a.scroll]; m = published_transform(a.scroll, p.fine, p.coarse); fine = Volume(volume_path(a.scroll, p.fine), 0)
    raise SystemExit("stos-fine is scored by scripts/evaluate_fine.py")

if not a.model.startswith("stos"):
    ck = torch.load(a.model, map_location="cpu", weights_only=True); print("checkpoint step", ck["step"])
    if "settings" in ck: from ink3d.transfer import load; run = lambda x: tiled(load_net, x)
    else: from ink3d.model import load, standardize; run = lambda x: load_net(standardize(x[None])[:, None])[0]
    load_net = load(a.model)[0]

def tiled(net, x, w=32, step=16):
    """Overlapping windows with a smooth weight, the same everywhere."""
    n = x.shape[0]; tot = torch.zeros_like(x); wt = torch.zeros_like(x); g = torch.arange(w, device=x.device).float() - (w - 1) / 2
    g = torch.exp(-g**2 / (2 * (w / 4) ** 2)); g = g[:, None, None] * g[:, None] * g; st = range(0, n - w + 1, step)
    st = [(z, y, u) for z in st for y in st for u in st]
    for i in range(0, len(st), 16):
        for (z, y, u), q in zip(st[i:i + 16], net(torch.stack([x[z:z+w, y:y+w, u:u+w] for z, y, u in st[i:i + 16]])).float()):
            tot[z:z+w, y:y+w, u:u+w] += g * q; wt[z:z+w, y:y+w, u:u+w] += g
    return tot / wt

@torch.no_grad()
def predict(x, p):  # x: uint8 96^3 -> logits 96^3, only needed at voxels p
    x = torch.from_numpy(x).cuda()
    if a.model != "stos-up":
        with torch.autocast("cuda", torch.bfloat16): return run(x.float()).float()
    v = lut[x.long()][None, None]; ok = (x > 0).float()[None, None]
    up = F.interpolate(v, scale_factor=4, mode="trilinear", align_corners=False)[0, 0]; uk = F.interpolate(ok, scale_factor=4)[0, 0] > 0
    n = x.shape[0]; tot = torch.zeros((n,) * 3, device="cuda"); wt = torch.zeros_like(tot)
    g = torch.arange(32, device="cuda").float() - 15.5; g = torch.exp(-g**2 / (2 * 8.0**2)); g = g[:, None, None] * g[:, None] * g
    st = [(z, y, w) for z in range(0, n - 31, 16) for y in range(0, n - 31, 16) for w in range(0, n - 31, 16)]
    st = [t for t in st if ((p >= np.array(t)) & (p < np.array(t) + 32)).all(1).any()]
    for i in range(0, len(st), 8):
        s = st[i:i + 8]; c = lambda t: torch.stack([t[4*z:4*z+128, 4*y:4*y+128, 4*w:4*w+128] for z, y, w in s])
        l = field(c(up), c(uk))  # one value per 4 fine voxels, at 4j; voxel centres are at 4j+1.5
        l = F.grid_sample(l[:, None], shift.expand(len(s), -1, -1, -1, -1), align_corners=True, padding_mode="border")[:, 0]
        for (z, y, w), q in zip(s, l): tot[z:z+32, y:y+32, w:w+32] += g * q; wt[z:z+32, y:y+32, w:w+32] += g
    return tot / wt.clamp(min=1e-6)

c = (torch.arange(32, device="cuda").float() + 1.5 / 4) / 31 * 2 - 1
shift = torch.stack(torch.meshgrid(c, c, c, indexing="ij")[::-1], -1)[None]
order = np.argsort(inv, kind="stable"); edge = np.searchsorted(inv[order], np.arange(len(blocks) + 1))
for b, k in enumerate(blocks):
    lo = k * B - M; i = order[edge[b]:edge[b + 1]]; p = lab.zyx[i] - lo
    logit[i] = predict(vol.read(lo, lo + B + 2 * M), p).cpu().numpy()[tuple(p.T)]
name = a.name or a.model
d = DATA / "eval"; d.mkdir(exist_ok=True)
np.savez_compressed(d / f"{a.scroll}.{name}.npz", logit=logit, ink=lab.ink, grown=lab.grown, row=lab.row, zyx=lab.zyx)
print(a.scroll, name, "blocks", len(blocks), "voxels", len(logit), "sec", round(time.time() - t0, 1))
