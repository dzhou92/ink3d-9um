"""Download the scan chunks round the labelled tiles.  python scripts/prefetch_sheets.py [SCROLL ...]"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ink3d.sheets import LabelledSheet, listing, TRAIN, CHOOSE, TILE
from ink3d.data import coarse_volume
t0 = time.time()
for s in sys.argv[1:] or TRAIN + CHOOSE:
    vol = coarse_volume(s); C = set()
    for _, seg in listing((s,)):
        a = LabelledSheet(s, seg); t = np.concatenate([a.with_ink, a.blank]); q = t[:, None] * TILE + np.stack(np.meshgrid([0, 21, 42, 63], [0, 21, 42, 63]), -1).reshape(-1, 2)
        p, n, ok = a.patch(q.astype(float)); p, n = p[ok], n[ok]
        for d in (-24, 0, 24): C |= set(map(tuple, np.unique(np.floor((p + n * d) / 128).astype(int), axis=0)))
        print(s, seg[:22], "tiles", len(t), "with ink", len(a.with_ink), "chunks so far", len(C), flush=True)
    C = [c for c in C if all(0 <= i * 128 < n for i, n in zip(c, vol.shape))]
    def get(c): vol._load(c)
    with ThreadPoolExecutor(24) as ex: list(ex.map(get, C))
    print(s, "done", len(C), "chunks", round(time.time() - t0), "s", flush=True)
