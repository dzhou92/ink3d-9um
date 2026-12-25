"""Read a prepared sheet with a 2D reader and no traced sheet.  python scripts/predict_sheet_follow.py SHEET NAME [--every 64] [--no-curve]

Crops of 256^3 voxels sit on a regular 3D grid. Each is read on its own (ink3d/follow.py); overlapping results are averaged.
The prepared sheet only says which crops to compute and where to look up the 3D result for scoring.
"""

import argparse, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from torch.nn import functional as F
from scipy.spatial import cKDTree
from ink3d.centre import centre_line
from ink3d.data import RamCache
from ink3d.follow import EVERY, REACH, SIDE, STEP, Follower
from ink3d.reader import load_reader
from ink3d.scrolls import PAIRS, volume_path
from ink3d.volume import DATA

a = argparse.ArgumentParser()
a.add_argument("sheet")
a.add_argument("name")
a.add_argument("--every", type=int, default=EVERY)
a.add_argument("--reader", default="reader-v3")
a.add_argument("--reach", type=int, default=REACH)
a.add_argument("--step", type=int, default=STEP)
a.add_argument("--no-curve", action="store_true", help="flat plane instead of the followed layer")
a.add_argument("--memory", type=float, default=0.3)
a = a.parse_args()
torch.cuda.set_per_process_memory_fraction(a.memory)
t0 = time.time()
s = np.load(DATA / "sheets" / f"{a.sheet}.npz")
scroll = str(s["scroll"])
path = volume_path(scroll, PAIRS[scroll].coarse)
vol = RamCache(path, 0, 2.0)
mid = centre_line(path)
pos, nor = s["pos"].astype(np.float32), s["normal"].astype(np.float32)
D = np.arange(-4, 5, dtype=np.float32)
G = a.every
c = (
    np.unique(
        np.concatenate(
            [np.round((pos[::7] + nor[::7] * d) / G).astype(np.int64) for d in range(-REACH // 2, REACH // 2 + 1, 12)]
        ),
        axis=0,
    )
    * G
)
tree = cKDTree(pos)
follow = Follower(reach=a.reach, step=a.step)
REACH, STEP = a.reach, a.step
net = load_reader(a.reader)
print("crops", len(c), flush=True)
tot, wt = torch.zeros(len(pos), len(D), device="cuda"), torch.zeros(len(pos), len(D), device="cuda")
P, N, dd = torch.from_numpy(pos).cuda(), torch.from_numpy(nor).cuda(), torch.from_numpy(D).cuda()


def job(k):
    return k, vol.read(k - SIDE // 2, k + SIDE // 2), np.array(tree.query_ball_point(k, 2.3 * G), np.int64)


with ThreadPoolExecutor(8) as ex, torch.no_grad():
    for b in range(0, len(c), 32):
        for k, x, near in ex.map(job, c[b : b + 32]):
            if not len(near):
                continue
            m = mid(k[0]) - k[1:]
            near = torch.from_numpy(near).cuda()
            l, R, h, _ = follow(
                torch.from_numpy(x).cuda(), net, torch.tensor([0.0, *m], device="cuda", dtype=torch.float32), curve=not a.no_curve
            )
            q = P[near][:, None] + N[near][:, None] * dd[:, None] - torch.from_numpy(k - SIDE // 2).cuda().float()
            w = follow.locate(q, R, h)
            v = F.grid_sample(
                l[None, None],
                (w / (torch.tensor(l.shape, device="cuda") - 1) * 2 - 1).flip(-1)[None, None],
                align_corners=True,
                padding_mode="border",
            )[0, 0, 0]
            r = (w - torch.tensor([REACH / STEP, (SIDE - 1) / 2, (SIDE - 1) / 2], device="cuda")) / torch.tensor(
                [10 / STEP, SIDE / 5, SIDE / 5], device="cuda"
            )
            g = torch.exp(-(r**2).sum(-1) / 2)
            g = g * ((w[..., 0] > -0.5) & (w[..., 0] < 2 * REACH / STEP + 0.5))
            tot.index_add_(0, near, v * g)
            wt.index_add_(0, near, g)
        if b % 320 == 0:
            print(b, round(time.time() - t0), flush=True)
print("readings without a crop %.4f" % float((wt < 1e-3).float().mean()))
np.save(DATA / "sheet_pred" / f"{a.sheet}.{a.name}.npy", (tot / wt.clamp(min=1e-3)).cpu().numpy().astype(np.float16))
print(a.sheet, a.name, "sec", round(time.time() - t0))
