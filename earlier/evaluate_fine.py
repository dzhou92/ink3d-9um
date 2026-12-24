"""Reference: the organisers' 2.4 um model on the real 2.4 um scan, at the same human scribbles.

Shows that the baseline code here is right, and how much a fine scan still buys.  python earlier/evaluate_fine.py SCROLL [MAX_SCRIBBLES]
"""
import sys, time
import numpy as np, torch
from ink3d.volume import DATA, Volume
from ink3d.scrolls import PAIRS, volume_path
from ink3d.labels import load_rows
sys.path.insert(0, "third_party/stos"); sys.path.insert(0, "earlier")
from model import load_checkpoint, ink_logits, sample_field
s = sys.argv[1]; cap = int(sys.argv[2]) if len(sys.argv) > 2 else 60; t0 = time.time()
net, _ = load_checkpoint(DATA / "stos-25.57m-linear-fs4.pt", device="cuda"); net.eval()
r = load_rows(s); o = r["offsets"]; vol = Volume(volume_path(s, PAIRS[s].fine), 0); rng = np.random.default_rng(0)
S, Y, R = [], [], []
for ink in (True, False):
    for i in rng.permutation(np.flatnonzero((r["ink"] == ink) & ~r["grown"]))[:cap // 2]:
        p = np.asarray(r["points"][o[i]:o[i + 1]]); todo = np.ones(len(p), bool)
        for _ in range(4):  # up to four windows along a long scribble
            if not todo.any(): break
            lo = np.round(p[np.flatnonzero(todo)[0]]).astype(int) - 64
            k = todo & ((p >= lo + 8) & (p <= lo + 116)).all(1)
            x = torch.from_numpy(vol.read(lo, lo + 128)).cuda(); ok = x.view(128, 16, 8, 16, 8).amax((2, 4)).repeat_interleave(8, 1).repeat_interleave(8, 2) > 0
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): f = net((x.float() / 255)[None], ok[None])[0]
            S.append(ink_logits(net.ink, sample_field(f.float(), torch.from_numpy((p[k] - lo).astype(np.float32)).cuda(), 4)).detach().cpu().numpy()); Y += [ink] * k.sum(); R += [i] * k.sum(); todo &= ~k
S, Y = np.concatenate(S), np.array(Y); a = np.argsort(S); rk = np.empty(len(S)); rk[a] = np.arange(1, len(S) + 1); n = Y.sum()
print(f"{s} stos on fine scan: AUC {(rk[Y].sum() - n * (n + 1) / 2) / (n * (len(Y) - n)):.3f}, {len(set(R))} scribbles, {len(Y)} points, {time.time() - t0:.0f} s")
