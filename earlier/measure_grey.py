"""Mean and spread of the organisers' training crops, the grey levels their network expects."""
import numpy as np
from ink3d.volume import Volume
from ink3d.scrolls import volume_path
from ink3d.data import Labels
v, l, rng = Volume(volume_path("PHerc1667", "20251217075048"), 0), Labels("PHerc1667"), np.random.default_rng(0)
M = []
for _ in range(16):
    p = l.anchor(rng, True) * 4; x = v.read(p - 64, p + 64).astype(float); x = x[x > 0] / 255; M.append((x.mean(), x.std()))
print("mean, spread:", np.round(np.mean(M, 0), 3), "range of means", np.round(np.ptp(np.array(M)[:, 0]), 3))
