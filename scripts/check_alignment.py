"""Is the published fine-to-coarse alignment good enough to carry ink labels? One scroll per run."""
import sys, time
import numpy as np
from ink3d.volume import Volume
from ink3d.scrolls import PAIRS, volume_path, published_transform, apply
from ink3d.labels import load_rows
from ink3d.register import local_shift
s, n = sys.argv[1], int(sys.argv[2])
p = PAIRS[s]; m = published_transform(s, p.fine, p.coarse)
rows = load_rows(s); o = rows["offsets"]
rng = np.random.default_rng(0)
ids = np.flatnonzero(rows["ink"] & ~rows["grown"]); ids = rng.permutation(ids)[:n]
C = Volume(volume_path(s, p.coarse), 0); F = Volume(volume_path(s, p.fine), 2)
t = time.time()
for i in ids:
    c = apply(m, rows["points"][o[i]:o[i+1]].mean(0, dtype=float))
    k, peak, rival, zero = local_shift(C, F, m, c)
    print(f"{s} at {np.round(c).astype(int).tolist()} shift {k.tolist()} ncc {peak:.3f} rival {rival:.3f} at_zero {zero:.3f}", flush=True)
print(s, "seconds", round(time.time() - t, 1))
