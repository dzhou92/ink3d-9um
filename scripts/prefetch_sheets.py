"""Download the scan chunks round the labelled tiles.  python scripts/prefetch_sheets.py [SCROLL:hand|taught ...]"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ink3d.sheets import sheets, TRAIN, CHOOSE, TILE
from ink3d.data import coarse_volume
t0 = time.time()
for s, how in [x.split(":") for x in sys.argv[1:]] or list(TRAIN) + list(CHOOSE):
    vol = coarse_volume(s); C = set()
    S = sheets(s, how)
    for a in S:
        t = np.concatenate([a.with_ink, a.blank]); q = t[:, None] * TILE + np.stack(np.meshgrid([0, 21, 42, 63], [0, 21, 42, 63]), -1).reshape(-1, 2)
        p, n, ok = a.patch(q.astype(float)); p, n = p[ok], n[ok]
        for d in (-24, 0, 24): C |= set(map(tuple, np.unique(np.floor((p + n * d) / 128).astype(int), axis=0)))
    C = [c for c in C if all(0 <= i * 128 < n for i, n in zip(c, vol.shape))]
    def get(c): vol._load(c)
    with ThreadPoolExecutor(24) as ex: list(ex.map(get, C))
    print(s, how, "sheets", len(S), "tiles", sum(a.weight for a in S), "with ink", sum(len(a.with_ink) for a in S), "chunks", len(C), round(time.time() - t0), "s", flush=True)
