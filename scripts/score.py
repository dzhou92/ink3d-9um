"""Compare saved predictions on the same voxels. AUC with a 95% interval from resampling whole scribbles."""
import sys, numpy as np
from ink3d.volume import DATA
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    u, i, c = np.unique(s, return_inverse=True, return_counts=True); r = (np.bincount(i, r) / c)[i]
    n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
names = sys.argv[1].split(",")
for f in sys.argv[2:]:
    d = {n: np.load(DATA / "eval" / f"{f}.{n}.npz") for n in names}; a = d[names[0]]
    for n in names: assert (d[n]["zyx"] == a["zyx"]).all() and (d[n]["row"] == a["row"]).all()
    for what, k in (("human", ~a["grown"]), ("grown", a["grown"])):
        k = k & ((a["ink"] < 0.1) | (a["ink"] > 0.9)); y = a["ink"][k] > 0.5; row = a["row"][k]
        if y.all() or not y.any(): continue
        rows, ri = np.unique(row, return_inverse=True); ry = np.bincount(ri, y) > 0; idx = np.split(np.argsort(ri, kind="stable"), np.cumsum(np.bincount(ri))[:-1])
        S = {n: d[n]["logit"][k] for n in names}; rng = np.random.default_rng(0); boot = {n: [] for n in names}
        P, N = np.flatnonzero(ry), np.flatnonzero(~ry)
        for _ in range(200 if what == "human" else 0):
            j = np.concatenate([idx[i] for i in np.r_[rng.choice(P, len(P)), rng.choice(N, len(N))]])
            for n in names: boot[n].append(auc(S[n][j], y[j]))
        print(f"{f:12s} {what}: {len(P)} ink / {len(N)} blank scribbles, {len(y)} voxels")
        for n in names:
            ci = " [%.3f, %.3f]" % tuple(np.percentile(boot[n], [2.5, 97.5])) if boot[n] else ""
            print(f"    {n:14s} AUC {auc(S[n], y):.3f}{ci}")
