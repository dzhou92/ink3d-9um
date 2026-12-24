"""Bug check: the model must be able to memorise eight crops."""
import numpy as np, torch
from torch.nn import functional as F
from ink3d.data import Labels, coarse_volume, crop
from ink3d.model import InkNet, standardize
torch.manual_seed(0); rng = np.random.default_rng(1); v, l = coarse_volume("PHerc0139"), Labels("PHerc0139")
it = [crop(v, l, rng, 64, i % 2 == 0) for i in range(8)]
x = standardize(torch.from_numpy(np.stack([i[0] for i in it])).cuda().float())[:, None]; y = torch.from_numpy(np.stack([i[1] for i in it])).cuda(); m = y >= 0
print("labelled", int(m.sum()), "ink share", round(float(y[m].mean()), 3))
n = InkNet().cuda(); o = torch.optim.AdamW(n.parameters(), 6e-4)
for s in range(301):
    with torch.autocast("cuda", torch.bfloat16): p = n(x)
    e = F.binary_cross_entropy_with_logits(p.float(), y.clamp(min=0), reduction="none"); a, b = m & (y > .5), m & (y <= .5)
    L = .5 * e[a].mean() + .5 * e[b].mean(); o.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0); o.step()
    if s % 50 == 0: print(s, round(float(L), 4), flush=True)
