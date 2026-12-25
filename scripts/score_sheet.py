"""Score sheet readings against the organisers' hand labels.  python scripts/score_sheet.py SHEET NAME [NAME ...]

The reading of a pixel is the smooth maximum (log-sum-exp) of the logits within 4 voxels (about 37 um) of the sheet, for every
3D model; mean_auc uses the plain mean within 2 voxels instead. AUC: 0.5 guessing, 1 perfect.
Names starting with pub_ are the organisers' published 2D-sheet readings.
Interval: 95%, resampling 64-pixel (0.6 mm) squares, because neighbouring pixels are not independent.
"""

import json, sys
import numpy as np
from ink3d.volume import DATA

sheet, names = sys.argv[1], sys.argv[2:]
s = np.load(DATA / "sheets" / f"{sheet}.npz")
y = s["label"] == 1
rc = s["rc"] // 64
tile = np.unique(rc[:, 0] * 10000 + rc[:, 1], return_inverse=True)[1]
T = tile.max() + 1
rng = np.random.default_rng(0)
draws = [np.bincount(rng.integers(T, size=T), minlength=T) for _ in range(200)]


def binned(v):  # AUC from class histograms per tile: exact to 1/2000 of the value range, fast to resample
    e = np.quantile(v, np.linspace(0, 1, 2001)[1:-1])
    b = np.searchsorted(e, v)
    H = np.zeros((2, T, 2000))
    np.add.at(H, (y.astype(int), tile, b), 1)
    return H


def hauc(n, p):
    return float((p * (np.cumsum(n) - n / 2)).sum() / (p.sum() * n.sum()))


out = {}
B = {}
for n in names:
    if n.startswith("pub_"):
        L = None
        v = s[n] + rng.random(len(y)) * 1e-3  # published 8-bit readings; ties broken at random
    else:
        L = np.load(DATA / "sheet_pred" / f"{sheet}.{n}.npy").astype(np.float32)
        v = np.logaddexp.reduce(L, 1)
    H = binned(v)
    B[n] = np.array([hauc(w @ H[0], w @ H[1]) for w in draws])
    P, N = H[1].sum(0)[::-1].cumsum(), H[0].sum(0)[::-1].cumsum()
    k = np.searchsorted(P, 0.5 * P[-1])
    dice = (2 * P / (P + N + P[-1])).max()
    out[n] = {
        "auc": round(hauc(H[0].sum(0), H[1].sum(0)), 4),
        "auc95": np.percentile(B[n], [2.5, 97.5]).round(3).tolist(),
        "blank_marked_at_half_the_ink": round(float(N[k] / N[-1]), 4),
        "best_dice": round(float(dice), 4),
        "mean_auc": None if L is None else round(hauc(*(h.sum(0) for h in binned(L[:, 2:7].mean(1)))), 4),
        "auc_by_depth": None if L is None else [round(hauc(h[0].sum(0), h[1].sum(0)), 3) for h in map(binned, L[:, ::2].T)],
    }
print(sheet, "pixels", len(y), "ink", round(float(y.mean()), 3), "squares", T)
for n in names:
    print(" ", n, json.dumps(out[n]))
if len(names) > 1:
    for n in names[:-1]:
        print("  gain of", names[-1], "over", n, np.percentile(B[names[-1]] - B[n], [2.5, 50, 97.5]).round(3).tolist())
(DATA / "scores").mkdir(exist_ok=True)
json.dump(out, open(DATA / "scores" / f"{sheet}.json", "w"), indent=1)
