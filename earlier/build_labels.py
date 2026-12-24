"""Carry the published fine-scan ink labels onto the coarse scan the model reads.

Native pairs (a real 8-9 um scan exists): published transform, then a measured local shift per 64-voxel block.
Other scrolls: the fine scan pooled 4x (level 2) stands in for a coarse scan.

    python earlier/build_labels.py PHerc0139 PART PARTS
"""
import sys, time
import numpy as np
from ink3d.volume import Volume, DATA
from ink3d.scrolls import PAIRS, volume_path, published_transform, apply
from ink3d.labels import load_rows
from ink3d.register import local_shift

BLOCK, MIN_NCC = 64, 0.80
s, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = load_rows(s)
n = np.diff(rows["offsets"])
row = np.repeat(np.arange(len(n)), n)
pts = rows["points"].astype(np.float64)
native = s in PAIRS
t0 = time.time()
if native:
    p = PAIRS[s]; m = published_transform(s, p.fine, p.coarse); q = apply(m, pts)
    C, F = Volume(volume_path(s, p.coarse), 0), Volume(volume_path(s, p.fine), 2)
else:
    q = (pts - 1.5) / 4.0
b = np.floor(q / BLOCK).astype(np.int64)
key = (b[:, 0] << 40) | (b[:, 1] << 20) | b[:, 2]
order = np.argsort(key, kind="stable"); key = key[order]; q = q[order]; row = row[order]; b = b[order]
start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]); end = np.r_[start[1:], len(key)]
mine = np.array_split(np.arange(len(start)), parts)[part]
out, regs = [], []
for i in mine:
    a, e = start[i], end[i]
    w, r = q[a:e], row[a:e]
    if native:
        k, peak, rival, zero = local_shift(C, F, m, w.mean(0))
        regs.append([*b[a], *k, peak, rival, zero])
        if peak < MIN_NCC or np.abs(k).max() > 6:
            continue
        w = w + k
    v = np.round(w).astype(np.int64)
    ink, grown = rows["ink"][r], rows["grown"][r]
    out.append(np.column_stack([v, ink, grown, r]))
v = np.concatenate(out) if out else np.zeros((0, 6), np.int64)
# one entry per coarse voxel, scribble and origin; ink in [0,1] is the share of fine points that say ink
u, inv, cnt = np.unique(v[:, [0, 1, 2, 4, 5]], axis=0, return_inverse=True, return_counts=True)
share = np.bincount(inv.ravel(), v[:, 3], len(u)) / cnt
d = DATA / "labels9"; d.mkdir(exist_ok=True)
np.savez_compressed(d / f"{s}.{part}of{parts}.npz", zyx=u[:, :3].astype(np.int32), grown=u[:, 3].astype(bool),
                    row=u[:, 4].astype(np.int32), ink=share.astype(np.float32), reg=np.array(regs, np.float32).reshape(-1, 9))
print(s, part, "blocks", len(mine), "voxels", len(u), "sec", round(time.time() - t0, 1), flush=True)
