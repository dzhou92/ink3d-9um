"""Read a prepared sheet with a model trained on turned windows.  python scripts/predict_sheet_flat.py SHEET MODEL NAME

Windows are placed on a regular 3D grid and turned by the papyrus direction measured in the scan, as they would be with no
traced sheet. The sheet only says which windows to compute and where to read the 3D result for scoring.
"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from torch.nn import functional as F
from scipy.spatial import cKDTree
from ink3d.data import RamCache
from ink3d.flat import DEPTH, SIDE, frame, into, measured_normal, window
from ink3d.scrolls import PAIRS, volume_path
from ink3d.transfer import load_any
from ink3d.volume import DATA
sheet, model, name = sys.argv[1:4]; t0 = time.time(); GRID, B = 32, 6
s = np.load(DATA / "sheets" / f"{sheet}.npz"); scroll = str(s["scroll"]); vol = RamCache(volume_path(scroll, PAIRS[scroll].coarse), 0, 3.0)
pos, nor = s["pos"].astype(np.float32), s["normal"].astype(np.float32); D = np.arange(-4, 5, dtype=np.float32); net = load_any(model)
c = np.unique(np.concatenate([np.round((pos + nor * d) / GRID).astype(np.int64) for d in (-12, 0, 12)]), axis=0) * GRID; tree = cKDTree(pos); print("windows", len(c), flush=True)
def job(i):
    n, clear = measured_normal(vol, c[i]); R = frame(n); near = np.array(tree.query_ball_point(c[i], 62), int)
    w = into(pos[near], c[i], R); mid = (np.array([DEPTH, SIDE, SIDE]) - 1) / 2; k = (np.abs(w - mid) < [16, 44, 44]).all(1)
    return window(vol, c[i], R), near[k], w[k].astype(np.float32), into(nor[near[k]], 0, R, True).astype(np.float32)
tot, wt = np.zeros((len(pos), len(D)), np.float32), np.zeros(len(pos), np.float32); size = torch.tensor([DEPTH, SIDE, SIDE], device="cuda"); dd = torch.from_numpy(D).cuda()
with ThreadPoolExecutor(10) as ex, torch.no_grad():
    for i0 in range(0, len(c), 240):
        J = list(ex.map(job, range(i0, min(i0 + 240, len(c)))))
        J = [j for j in J if len(j[1])]
        for b in range(0, len(J), B):
            x = torch.from_numpy(np.stack([j[0] for j in J[b:b + B]])).cuda().float()
            with torch.autocast("cuda", torch.bfloat16): l = net(x)
            for q, (_, near, w, n) in zip(l.float(), J[b:b + B]):
                p, m = torch.from_numpy(w).cuda(), torch.from_numpy(n).cuda(); g = (p[:, None] + m[:, None] * dd[None, :, None]) / (size - 1) * 2 - 1
                v = F.grid_sample(q[None, None], g.flip(-1)[None, None], align_corners=True, padding_mode="border")[0, 0, 0]
                r = (p - (size - 1) / 2) / torch.tensor([10.0, 24.0, 24.0], device="cuda"); a = torch.exp(-(r ** 2).sum(1) / 2).cpu().numpy(); tot[near] += v.cpu().numpy() * a[:, None]; wt[near] += a
        print(i0, round(time.time() - t0), flush=True)
print("pixels without a window %.4f" % (wt < 1e-3).mean()); (DATA / "sheet_pred").mkdir(exist_ok=True)
np.save(DATA / "sheet_pred" / f"{sheet}.{name}.npy", (tot / np.maximum(wt, 1e-3)[:, None]).astype(np.float16)); print(sheet, name, "sec", round(time.time() - t0))
