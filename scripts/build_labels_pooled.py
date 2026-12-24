"""Ink labels of a scroll without a native coarse scan, on level 2 (4x pooled) of its fine scan. Scribble by scribble.

    python scripts/build_labels_pooled.py PHerc1667 PART PARTS
"""
import sys, time
import numpy as np
from ink3d.volume import DATA
from ink3d.labels import load_rows
s, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
r = load_rows(s); o = r["offsets"]; t0 = time.time(); Z, I = [], []
for i in range(part, len(r["ink"]), parts):
    v = np.round((np.asarray(r["points"][o[i]:o[i + 1]]) - 1.5) / 4).astype(np.int64)
    k = np.unique((v[:, 0] << 40) | (v[:, 1] << 20) | v[:, 2])
    Z.append(np.stack([k >> 40, (k >> 20) & 0xFFFFF, k & 0xFFFFF], 1).astype(np.int32)); I.append(np.full(len(k), i, np.int32))
row = np.concatenate(I); d = DATA / "labels9"; d.mkdir(exist_ok=True)
np.savez(d / f"{s}.{part}of{parts}.npz", zyx=np.concatenate(Z), row=row, grown=r["grown"][row], ink=r["ink"][row].astype(np.float32), reg=np.zeros((0, 9), np.float32))
print(s, part, len(row), "voxels, sec", round(time.time() - t0, 1), flush=True)
