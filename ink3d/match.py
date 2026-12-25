"""Where does a point of one scan lie in another scan of the same scroll? Found from the scans alone, without marks or meshes.

A scroll can bend between two scans, so one affine transform may not do. `Transform` holds one for every few thousand layers and
goes smoothly from each to the next. Points are (z, y, x) in full-size voxels, from scan A to scan B.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .volume import Volume

GPU = "cuda" if torch.cuda.is_available() else "cpu"


class Transform:
    """heights: layers of scan A, rising. matrices: one 3 x 4 matrix for each. In between they are mixed by distance."""

    def __init__(self, heights, matrices):
        self.heights, self.matrices = np.atleast_1d(np.asarray(heights, float)), np.asarray(matrices, float).reshape(-1, 3, 4)

    def at(self, z):
        """The 3 x 4 matrix for each height z."""
        z, h = np.clip(np.atleast_1d(z), self.heights[0], self.heights[-1]), self.heights
        if len(h) == 1:
            return np.repeat(self.matrices, len(z), 0)
        i = np.clip(np.searchsorted(h, z, "right") - 1, 0, len(h) - 2)
        w = ((z - h[i]) / (h[i + 1] - h[i]))[:, None, None]
        return self.matrices[i] * (1 - w) + self.matrices[i + 1] * w

    def move(self, points):
        p = np.asarray(points, float).reshape(-1, 3)
        out = np.concatenate(
            [
                np.einsum("nij,nj->ni", self.at(q[:, 0]), np.c_[q, np.ones(len(q))])
                for q in np.array_split(p, len(p) // 500_000 + 1)
            ]
        )
        return out.reshape(np.shape(points))

    def size(self):
        """Voxels of B per voxel of A."""
        return float(np.mean([np.cbrt(abs(np.linalg.det(m[:, :3]))) for m in self.matrices]))

    def save(self, file, **about):
        Path(file).write_text(
            json.dumps(
                {
                    **about,
                    "axes": "z, y, x",
                    "heights": self.heights.round(1).tolist(),
                    "matrices": self.matrices.round(7).tolist(),
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, file):
        d = json.loads(Path(file).read_text(encoding="utf-8"))
        return cls(d["heights"], d["matrices"])


def turn(angle, upside_down):
    """Turn about the scroll's long axis (z), with the scroll standing the same way up or upside down."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[-1, 0, 0], [0, c, s], [0, s, -c]] if upside_down else [[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _middle(x):
    """Middle of the filled part: half the height, and the middle of its width and depth."""
    p = torch.nonzero(x > 0).float()
    return torch.stack([torch.tensor(x.shape[0] / 2, device=x.device), *((p[:, i].min() + p[:, i].max()) / 2 for i in (1, 2))])


def coarse(path_a, path_b, size, level=5, points=60_000, steps=1500, say=print):
    """First guess on small copies of both scans: every turn, both ways up, every height; the best one is then polished.
    size: voxels of B per voxel of A, from the voxel sizes in the scans' names."""
    a, b = (torch.from_numpy(v.read((0, 0, 0), v.shape)).to(GPU).float() for v in (Volume(path_a, level), Volume(path_b, level)))
    p = torch.nonzero(a > 0)
    p = p[torch.randint(len(p), (points,), generator=torch.Generator().manual_seed(0))]
    value, p, mid_a, mid_b = a[tuple(p.T)], p.float(), _middle(a), _middle(b)
    value = value - value.mean()
    grid = torch.tensor(b.shape, device=GPU) - 1

    def agreement(q):
        w = F.grid_sample(b[None, None], (q / grid * 2 - 1).flip(-1)[None, None, None], align_corners=True)[0, 0, 0]
        w = w - w.mean()
        return (value * w).sum() / (value.norm() * w.norm() + 1e-6)

    tries, height = [], b.shape[0] // 6
    for upside_down in (False, True):
        for degrees in range(0, 360, 3):
            q = (p - mid_a) @ torch.tensor(
                turn(np.radians(degrees), upside_down), device=GPU, dtype=torch.float32
            ).T * size + mid_b
            for dz in range(-height, height + 1, 6):
                tries.append((float(agreement(q + torch.tensor([dz, 0, 0], device=GPU))), degrees, upside_down, dz))
    tries.sort(reverse=True)
    other = next(t for t in tries if t[2] != tries[0][2] or 20 < abs(t[1] - tries[0][1]) < 340)
    say(
        f"best agreement {tries[0][0]:.3f}: turned {tries[0][1]} degrees, {'upside down' if tries[0][2] else 'same way up'}; best quite different one {other[0]:.3f}"
    )
    m = torch.tensor(turn(np.radians(tries[0][1]), tries[0][2]) * size, device=GPU, dtype=torch.float32, requires_grad=True)
    t = torch.tensor([float(tries[0][3]), 0, 0], device=GPU, requires_grad=True)
    opt = torch.optim.Adam([{"params": [m], "lr": 3e-4}, {"params": [t], "lr": 0.1}])
    for _ in range(steps):
        loss = -agreement((p - mid_a) @ m.T + mid_b + t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    say(f"after polishing {-loss.item():.3f}")
    m, t = m.detach().cpu().double().numpy(), t.detach().cpu().double().numpy()
    k, half = 2**level, (2**level - 1) / 2  # cell i of a small copy covers k voxels; its middle is k i + half
    shift = (mid_b.cpu().double().numpy() + t - m @ mid_a.cpu().double().numpy()) * k + half - m @ np.full(3, half)
    return Transform([0], [np.c_[m, shift]])


def cubes(vol_a, vol_b, guess, points, half, reach):
    """Cut a cube round each point of scan A, slide it over scan B near where the guess puts it, and keep the best place.
    Returns the matched points in A and in B and how well each matched (1 is perfect)."""
    k, off = 2**vol_a.level, (2**vol_a.level - 1) / 2
    line = lambda n: torch.arange(-n, n + 1, dtype=torch.float32, device=GPU)
    wide = torch.stack(torch.meshgrid(*[line(half + reach)] * 3, indexing="ij"), -1)
    box, found = int(np.ceil(1.75 * half + 1.75 * reach + 2)), []
    for p in points:
        a = np.round((p - off) / k).astype(int)
        x = torch.from_numpy(vol_a.read(a - half, a + half + 1)).to(GPU).float()
        if float((x > 0).float().mean()) < 0.7:
            continue
        m = guess.at(a[0] * k + off)[0]
        b = m[:, :3] @ (a * k + off) + m[:, 3]
        lo = np.round((b - off) / k).astype(int) - box
        y = torch.from_numpy(vol_b.read(lo, lo + 2 * box + 1)).to(GPU).float()
        at = wide @ torch.tensor(m[:, :3], dtype=torch.float32, device=GPU).T + torch.tensor(
            (b - off) / k - lo, dtype=torch.float32, device=GPU
        )
        y = F.grid_sample(y[None, None], (at / box - 1).flip(-1)[None], align_corners=True)
        x = (x - x.mean())[None, None]
        one = torch.ones_like(x)
        total, square = F.conv3d(y, one), F.conv3d(y * y, one)
        r = (F.conv3d(y, x) / (x.norm() * (square - total**2 / x.numel()).clamp(min=1e-3).sqrt()))[0, 0].cpu().numpy()
        i = np.array(np.unravel_index(int(r.argmax()), r.shape))
        if (i == 0).any() or (i == 2 * reach).any():  # a best place on the rim may have a better one outside
            continue
        d = i - reach + np.array([_peak(*(r[tuple(i + s * e)] for s in (-1, 0, 1))) for e in np.eye(3, dtype=int)])
        found.append((a * k + off, b + m[:, :3] @ d * k, float(r.max())))
    a, b, r = zip(*found)
    return np.array(a), np.array(b), np.array(r)


def _peak(left, middle, right):
    """Where a parabola through three neighbours is highest, between -0.5 and 0.5."""
    c = left - 2 * middle + right
    return 0.0 if c > -1e-9 else float(np.clip((left - right) / (2 * c), -0.5, 0.5))


def fit(a, b, heights, tolerance, rounds=8):
    """One affine per height through the matched points near it, near ones counting more. Points that stay far off are left out."""
    h, use, spacing = np.c_[a, np.ones(len(a))], np.ones(len(a), bool), np.min(np.diff(heights)) if len(heights) > 1 else np.inf
    for _ in range(rounds):
        matrices = []
        for z in heights:
            w = np.ones(len(a)) if len(heights) == 1 else np.clip(1 - np.abs(a[:, 0] - z) / (1.5 * spacing), 0, 1)
            w = np.sqrt(w * use)[:, None]
            matrices.append(np.linalg.lstsq(h * w, b * w, rcond=None)[0].T)
        t = Transform(heights, matrices)
        miss = np.linalg.norm(t.move(a) - b, axis=1)
        use = miss < max(3 * np.median(miss[use]), tolerance)
    return t, use


def evenly(points, n, rng, slabs=24):
    """n points, the same number from every slab of the height."""
    z = points[:, 0]
    edge = np.linspace(z.min(), z.max() + 1, slabs + 1)
    pick = [np.flatnonzero((z >= lo) & (z < hi)) for lo, hi in zip(edge[:-1], edge[1:])]
    return points[np.concatenate([rng.choice(i, min(len(i), n // slabs), False) for i in pick if len(i)])]


def refine(
    path_a,
    path_b,
    guess,
    points,
    bands=1,
    plan=((4, 240, 12, 8), (3, 240, 12, 10), (2, 480, 14, 14), (1, 600, 16, 6), (0, 600, 20, 5)),
    seed=0,
    say=print,
):
    """From coarse to fine. bands: number of heights with a transform of their own, used from the third step on.
    plan: small copy, number of cubes, half their side, how far they may move (in voxels of that copy).
    The result is measured on cubes left out of its fit."""
    rng, t = np.random.default_rng(seed), guess
    low, high = np.quantile(points[:, 0], (0.02, 0.98))
    for step, (level, n, half, reach) in enumerate(plan):
        va, vb = Volume(path_a, level), Volume(path_b, level)
        va.level = vb.level = level
        heights = np.linspace(low, high, bands) if bands > 1 and step >= 2 else [0.0]
        a, b, r = cubes(va, vb, t, evenly(points, n, rng), half, reach)
        good = r > max(0.3, np.quantile(r, 0.1))
        a, b = a[good], b[good]
        t, use = fit(a, b, heights, 2**level)
        say(
            f"small copy {level}: {use.sum()} of {len(r)} cubes used, middle miss {np.median(np.linalg.norm(t.move(a) - b, axis=1)[use]):.2f} voxels",
            flush=True,
        )
    part, miss = rng.integers(5, size=len(a)), np.empty(len(a))
    for i in range(5):  # each fifth is measured with a transform fitted to the other four
        miss[part == i] = np.linalg.norm(
            fit(a[part != i], b[part != i], heights, 1.0)[0].move(a[part == i]) - b[part == i], axis=1
        )
    slabs = np.linspace(a[:, 0].min(), a[:, 0].max() + 1, 9)
    by_height = [
        dict(z=[int(lo), int(hi)], cubes=int(k.sum()), middle=round(float(np.median(miss[k])), 2))
        for lo, hi in zip(slabs[:-1], slabs[1:])
        if (k := (a[:, 0] >= lo) & (a[:, 0] < hi)).any()
    ]
    report = dict(
        cubes=len(a),
        left_out_miss_middle=round(float(np.median(miss)), 2),
        left_out_miss_90=round(float(np.quantile(miss, 0.9)), 2),
        left_out_miss_by_height=by_height,
    )
    say(report)
    return t, report, np.c_[a, b]


def papyrus_points(path, n=60_000, level=5, seed=0):
    """Random full-size positions in the brighter half of the scan."""
    v = Volume(path, level)
    x = v.read((0, 0, 0), v.shape)
    p = np.argwhere(x > np.quantile(x[x > 0], 0.5))
    rng = np.random.default_rng(seed)
    p = p[rng.choice(len(p), min(n, len(p)), replace=False)]
    return p * 2**level + rng.uniform(0, 2**level, p.shape)
