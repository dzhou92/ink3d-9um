"""Where do sheets belong whose coordinates are those of another scan of the same scroll, when that scan is not at hand?

Only the sheets and the scan they should lie in are needed. Three steps, none of which looks at ink:
1. `by_direction`: turn and shift all sheets together until they run along the papyrus layers (small copy of the scan).
2. `by_profile`: the same with full detail. Across a sheet, the scan is darker on one side (air) and brighter on the other (papyrus).
3. `by_patches`: measure in patches of every sheet how far it is from the layer, and pass ONE smooth transform through all sheets.
   So a sheet cannot slip to the next layer unless all its neighbours do.
Points and normals are (z, y, x) in full-size voxels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from .data import RamCache
from .match import GPU, Transform, turn
from .volume import Volume

# Mean grey from 14 voxels before a well-traced sheet to 14 behind it, on three of the organisers' later PHerc. 1447 sheets
PROFILE = [101, 101, 101, 101, 100, 99, 95, 92, 88, 85, 84, 87, 93, 100, 107]
PROFILE += [113, 115, 114, 112, 109, 106, 104, 102, 101, 101, 100, 100, 99, 98]
PROFILE = torch.tensor(PROFILE, dtype=torch.float32, device=GPU)
PROFILE = (PROFILE - PROFILE.mean()) / PROFILE.std()
DEPTH = 14


def _blur(x, sigma):
    r = int(3 * sigma + 0.5)
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device).float() ** 2) / (2 * sigma**2))
    k /= k.sum()
    for d in range(3):
        shape, pad = [1] * 5, [0] * 3
        shape[2 + d], pad[d] = len(k), r
        x = F.conv3d(x, k.view(shape), padding=pad)
    return x


def directions(path, level=3, every=4, sigma=3.0, slab=64, rim=24):
    """The papyrus direction over the whole scan, as the six numbers of n x n (so it can be averaged), 0 where there is no papyrus.
    Returns the field and the size of its cells in full-size voxels."""
    v, out = Volume(path, level), []
    for z in range(0, v.shape[0] // every * every, slab):
        lo, hi = max(0, z - rim), min(v.shape[0], z + slab + rim)
        x = torch.from_numpy(v.read((lo, 0, 0), (hi, *v.shape[1:]))).to(GPU).float()[None, None]
        there = (x > 0).float()
        x = _blur(x, 0.7)
        g = torch.stack(torch.gradient(x[0, 0]))
        g *= (-F.max_pool3d(-there, 3, 1, 1))[0, 0]  # no edges of the mask
        cut = (slice(z - lo, z - lo + slab, every), slice(None, None, every), slice(None, None, every))
        pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
        t = torch.stack([_blur((g[i] * g[j])[None, None], sigma)[0, 0][cut] for i, j in pairs])
        full = _blur(there, sigma)[0, 0][cut]
        m = t[[0, 1, 2, 1, 3, 4, 2, 4, 5]].movedim(0, -1).reshape(-1, 3, 3)
        for _ in range(7):  # squaring a matrix again and again leaves its strongest direction
            m = torch.bmm(m, m)
            m = m / m.abs().amax((1, 2)).clamp(min=1e-12)[:, None, None]
        n = m[torch.arange(len(m), device=GPU), :, m.norm(dim=1).argmax(1)]
        n = (n / n.norm(dim=1, keepdim=True).clamp(min=1e-9)).reshape(*full.shape, 3)
        nn = torch.stack([n[..., i] * n[..., j] for i, j in pairs]) * (full > 0.4)
        out.append(nn.half().cpu())
    return torch.cat(out, 1).to(GPU).float(), 2**level * every


def _rotation(w):
    """Small turns about z, y and x, in radians (..., 3), as matrices."""
    k = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 0] = -w[..., 2], w[..., 1], w[..., 2]
    k[..., 1, 2], k[..., 2, 0], k[..., 2, 1] = -w[..., 0], -w[..., 1], w[..., 0]
    return torch.matrix_exp(k)


def _along(field, cell, p, n):
    """Mean squared cosine between normals and papyrus directions: 1 is perfect, 1/3 is chance."""
    size = torch.tensor(field.shape[1:], device=GPU).float()
    q = (p / cell) / (size - 1) * 2 - 1
    f = F.grid_sample(field[None], q.flip(-1)[None, None], align_corners=True)[0].movedim(0, -1)[0]
    z, y, x = n.unbind(-1)
    f = (
        f[..., 0] * z * z
        + f[..., 3] * y * y
        + f[..., 5] * x * x
        + 2 * (f[..., 1] * z * y + f[..., 2] * z * x + f[..., 4] * y * x)
    )
    return f.mean(-1)


def by_direction(path, points, normals, size=1.0, seed=0, say=print):
    """First guess. size: voxels of this scan per voxel of the sheets (1 if unknown: it is then found by itself, from 0.8 to 1.25)."""
    field, cell = directions(path)
    rng = np.random.default_rng(seed)
    i = rng.choice(len(points), min(8000, len(points)), False)
    p = torch.tensor(points[i], dtype=torch.float32, device=GPU)
    n = torch.tensor(normals[i], dtype=torch.float32, device=GPU)
    middle = torch.tensor(field.shape[1:], device=GPU).float() * cell / 2
    own = (p.amin(0) + p.amax(0)) / 2
    length, tries = field.shape[1] * cell, []
    reach = torch.arange(-900, 901, 150.0, device=GPU)
    for upside_down in (False, True):
        for degrees in range(0, 360, 5):
            a = torch.tensor(turn(np.radians(degrees), upside_down), dtype=torch.float32, device=GPU)
            q, m = (p[:600] - own) @ a.T * size, n[:600] @ a.T
            zs = torch.arange(float(-q[:, 0].min()) - 300, length - float(q[:, 0].max()) + 300, 400.0, device=GPU)
            # y and x: the scroll's axis stays in the middle, give or take
            axis = (torch.stack([own[0], middle[1], middle[2]]) - own) @ a.T * size
            to = torch.cartesian_prod(zs, middle[1] - axis[1] + reach, middle[2] - axis[2] + reach)
            s = torch.cat([_along(field, cell, q + t[:, None], m.expand(len(t), -1, -1)) for t in to.split(2000)])
            for k in s.topk(5).indices:
                tries.append((float(s[k]), upside_down, degrees, to[k]))
    tries.sort(key=lambda t: -t[0])
    best = []
    for _, upside_down, degrees, to in tries[:40]:
        a = torch.tensor(turn(np.radians(degrees), upside_down), dtype=torch.float32, device=GPU)
        w = torch.zeros(3, device=GPU, requires_grad=True)
        t = torch.zeros(3, device=GPU, requires_grad=True)  # in hundreds of voxels
        s = torch.zeros(1, device=GPU, requires_grad=True)
        opt = torch.optim.Adam([{"params": [w], "lr": 3e-3}, {"params": [t], "lr": 0.3}, {"params": [s], "lr": 1e-3}])
        for _ in range(500):
            r = _rotation(w) @ a
            loss = -_along(field, cell, ((p - own) @ r.T * size * torch.exp(s) + to + 100 * t)[None], (n @ r.T)[None])[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            for g in opt.param_groups:
                g["lr"] *= 0.992
        m = (r * size * torch.exp(s)).detach().double()
        best.append(
            (-loss.item(), upside_down, np.c_[m.cpu(), (to + 100 * t.detach() - (own.double() @ m.T).float()).double().cpu()])
        )
    best.sort(key=lambda b: -b[0])
    far = [b for b in best if np.abs((b[2] - best[0][2]) @ [*own.tolist(), 1]).max() > 500]
    say(
        f"along the papyrus: {best[0][0]:.3f} (chance 0.333), {'upside down' if best[0][1] else 'same way up'}, size {np.cbrt(np.linalg.det(best[0][2][:, :3])):.4f};",
        f"best place more than 500 voxels away {far[0][0]:.3f}" if far else "all tries end in the same place",
        flush=True,
    )
    return Transform([0], [best[0][2]])


class Cubes:
    """Cubes of the scan round some points of the sheets, so that many small moves can be tried quickly."""

    def __init__(self, scan, t, points, normals, sheet, half):
        k, size = 2**scan.level, np.array(scan.shape) * 2**scan.level
        at = t.move(points)
        ok = ((at > (half + 2) * k) & (at < size - (half + 2) * k)).all(1)
        self.points, self.normals, self.sheet, self.k, self.half = points[ok], normals[ok], sheet[ok], k, half
        self.at = at[ok]
        self.corner = np.rint(self.at / k).astype(int)
        self.grey = np.zeros((len(self.at), *[2 * half + 1] * 3), np.uint8)

        def one(i):
            self.grey[i] = scan.read(self.corner[i] - half, self.corner[i] + half + 1)

        with ThreadPoolExecutor(24) as pool:
            list(pool.map(one, np.lexsort((self.corner // 128).T)))
        self.grey = torch.from_numpy(self.grey)[:, None].to(GPU)

    def across(self, at, normals, depths, parts=500):
        """Grey values along the normals. at, normals: tries x points x 3, as tensors. Returns tries x points x depths."""
        out = []
        for i in range(0, at.shape[1], parts):
            j = slice(i, i + parts)
            q = at[:, j] / self.k - torch.from_numpy(self.corner[j]).to(at)
            g = (q[:, :, None] + normals[:, j, None] * depths[None, None, :, None] / self.k) / self.half
            n = g.shape[1]
            v = F.grid_sample(
                self.grey[j].float(), g.flip(-1).float().transpose(0, 1).reshape(n, -1, 1, 1, 3), align_corners=True
            )
            out.append(v.view(n, len(at), -1).transpose(0, 1))
        return torch.cat(out, 1)


def _pick(sheet, per, rng):
    return np.concatenate(
        [rng.choice(i, min(per, len(i)), False) for i in (np.flatnonzero(sheet == s) for s in np.unique(sheet))]
    )


def by_profile(scan, t, points, normals, sheet, per=150, half=40, rounds=900, reach=(0.006, 12.0, 0.002), seed=0, say=print):
    """One transform for all sheets: small random turns, shifts and stretches; one is kept when the profile across the sheets gets clearer.
    reach: how large they are at first (radians, voxels, share of the size)."""
    rng, dice = np.random.default_rng(seed), torch.Generator(GPU).manual_seed(seed)
    i = _pick(sheet, per, rng)
    c = Cubes(scan, t, points[i], normals[i], sheet[i], half)
    p, n = (torch.tensor(x, device=GPU, dtype=torch.float64) for x in (c.points, c.normals))
    where = [torch.from_numpy(np.flatnonzero(c.sheet == s)).to(GPU) for s in np.unique(c.sheet)]
    depths = torch.arange(-DEPTH, DEPTH + 1, 2 if c.k > 1 else 1, device=GPU).double()
    want = F.interpolate(PROFILE[None, None], size=len(depths), mode="linear", align_corners=True)[0, 0]

    def clear(ms):
        q = torch.einsum("kij,nj->kni", ms[:, :, :3], p) + ms[:, None, :, 3]
        m = torch.einsum("kij,nj->kni", ms[:, :, :3], n)
        v = c.across(q, m / m.norm(dim=-1, keepdim=True), depths)
        one, other = (v * want).mean(-1), (v * want.flip(0)).mean(-1)  # a sheet's normal may point either way
        return torch.stack([torch.maximum(one[:, i].mean(1), other[:, i].mean(1)) for i in where], 1).mean(1)

    now = torch.tensor(t.matrices[0], device=GPU, dtype=torch.float64)
    middle = torch.tensor(c.at.mean(0), device=GPU, dtype=torch.float64)
    best, size = clear(now[None])[0], torch.tensor([reach[0]] * 3 + [reach[1]] * 3 + [reach[2]], device=GPU, dtype=torch.float64)
    first = float(best)
    for i in range(rounds):
        x = torch.randn(24, 7, device=GPU, generator=dice, dtype=torch.float64) * size
        r = _rotation(x[:, :3]) * torch.exp(x[:, 6])[:, None, None]
        shift = (r @ (now[:, 3] - middle)[None, :, None])[..., 0] + middle + x[:, 3:6]
        ms = torch.cat([r @ now[:, :3], shift[:, :, None]], -1)
        v = clear(ms)
        if v.max() > best:
            best, now = v.max(), ms[v.argmax()]
        if i % 100 == 99:
            size = size * 0.6
    say(f"profile across the sheets: {first:.1f} before, {float(best):.1f} after", flush=True)
    return Transform([0], [now.cpu().numpy()]), float(best)


def patches(points, sheet, wide=350.0):
    """Number of the patch each point belongs to: squares of about `wide` voxels of the sheet."""
    out, n = np.zeros(len(points), int), 0
    for s in np.unique(sheet):
        i = np.flatnonzero(sheet == s)
        p, seeds = points[i], []
        free = np.ones(len(i), bool)
        while free.any():
            c = p[np.flatnonzero(free)[0]]
            free &= np.linalg.norm(p - c, axis=1) > wide
            seeds.append(c)
        out[i] = cKDTree(seeds).query(p)[1] + n
        n += len(seeds)
    return out


def _pick_patches(points, sheet, per, rng):
    """Like _pick. On a large sheet the points come from some of its patches only, so that every patch still has enough of them."""
    out = []
    for s in np.unique(sheet):
        i = np.flatnonzero(sheet == s)
        p = patches(points[i], sheet[i])
        if p.max() >= per // 8:
            i = i[np.isin(p, rng.choice(p.max() + 1, per // 40, False))]
        out.append(rng.choice(i, min(per, len(i)), False))
    return np.concatenate(out)


def offsets(c, t, side, patch, reach=24):
    """How far each patch is from its layer along its normal, and how clear that is. side: which way the normals point, one per sheet."""
    h, m = t.at(c.points[:, 0]), None
    m = np.einsum("nij,nj->ni", h[:, :, :3], c.normals)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    m *= np.array([side[s] for s in c.sheet])[:, None]
    depths = torch.arange(-DEPTH - reach, DEPTH + reach + 1, device=GPU).double()
    at = t.move(c.points)
    v = c.across(torch.tensor(at, device=GPU)[None], torch.tensor(m, device=GPU)[None], depths)[0]
    ids = np.unique(patch)
    mean = torch.stack([v[torch.from_numpy(patch == i).to(GPU)].mean(0) for i in ids])
    fit = F.conv1d((mean - mean.mean(1, keepdim=True))[:, None], PROFILE[None, None] / len(PROFILE))[:, 0].cpu().numpy()
    return ids, at, m, fit  # fit: patches x offsets from -reach to reach


def by_patches(scan, t, points, normals, sheet, heights, per=800, half=44, rounds=12, stiff=0.02, seed=0, say=print):
    """One transform for each of `heights` (in the sheets' own voxels), mixed in between, through all sheets at once."""
    rng = np.random.default_rng(seed)
    i = _pick_patches(points, sheet, per, rng)
    c = Cubes(scan, t, points[i], normals[i], sheet[i], half)
    patch = patches(c.points, c.sheet)
    start = Transform(heights, t.at(np.asarray(heights, float)))
    now, side = start, {s: 1 for s in np.unique(c.sheet)}
    ids = np.unique(patch)
    owner = np.array([c.sheet[patch == i][0] for i in ids])
    many = np.array([(patch == i).sum() for i in ids])

    def facing(width):
        """A sheet's normals may point either way: take the side that fits better within `width` voxels of the sheet."""
        f = [offsets(c, now, {s: d for s in side}, patch)[3] for d in (1, -1)]
        mid = slice(f[0].shape[1] // 2 - width, f[0].shape[1] // 2 + width + 1)
        return {s: 1 if np.subtract(*(g[owner == s].mean(0)[mid].max() for g in f)) >= 0 else -1 for s in side}

    spacing = np.min(np.diff(heights)) if len(heights) > 1 else 1.0
    middle, scale = c.points.mean(0), c.points.std(0).max()
    for i in range(rounds):
        if i in (0, rounds // 2):
            side = facing(1 if i else 3)
        ids, at, m, fit = offsets(c, now, side, patch)
        reach = fit.shape[1] // 2
        near = np.abs(np.arange(-reach, reach + 1)) <= max(12 - i, 5)  # look less and less far
        best = np.where(near, fit, -np.inf).argmax(1)
        off, clear = best - reach, fit[np.arange(len(ids)), best]
        good = (clear > 0.4 * np.median(clear)) & (many >= 15)
        weight = np.where(good, many * clear, 0) / (1 + (off / 4.0) ** 2)
        # smallest sum of (move along the normal - measured offset)^2, plus a little stiffness against the start
        rows, wants = [], []
        z = np.clip(c.points[:, 0], heights[0], heights[-1])
        j = np.clip(np.searchsorted(heights, z, "right") - 1, 0, max(len(heights) - 2, 0))
        w = (z - np.asarray(heights)[j]) / spacing if len(heights) > 1 else np.zeros(len(z))
        lookup = {k: a for a, k in enumerate(ids)}
        a = np.array([lookup[k] for k in patch])
        q = np.c_[(c.points - middle) / scale, np.ones(len(c.points))]
        row = np.zeros((len(q), len(heights), 12))
        base = (m[:, :, None] * q[:, None, :]).reshape(len(q), 12)
        row[np.arange(len(q)), j] = base * (1 - w)[:, None]
        if len(heights) > 1:
            row[np.arange(len(q)), j + 1] = base * w[:, None]
        weight = np.sqrt(weight[a] / many[a])
        rows, wants = row.reshape(len(q), -1) * weight[:, None], off[a] * weight
        hold = np.eye(rows.shape[1]) * np.sqrt(stiff * (weight**2).sum())
        x = np.linalg.lstsq(np.r_[rows, hold], np.r_[wants, np.zeros(len(hold))], rcond=None)[0].reshape(-1, 3, 4)
        new = now.matrices.copy()
        new[:, :, :3] += x[:, :, :3] / scale
        new[:, :, 3] += x[:, :, 3] - np.einsum("kij,j->ki", x[:, :, :3] / scale, middle)
        now = Transform(heights, new)
    ids, _, _, fit = offsets(c, now, side, patch)
    reach = fit.shape[1] // 2
    best = np.where(np.abs(np.arange(-reach, reach + 1)) <= 5, fit, -np.inf).argmax(1)
    report = {}
    for s in side:
        k = (owner == s) & (many >= 15)
        report[s] = dict(
            patches=int(k.sum()),
            clear=round(float(np.average(fit[k, reach], weights=many[k])), 1),
            off_middle=round(float(np.median(np.abs(best[k] - reach))), 1),
            off_90=round(float(np.quantile(np.abs(best[k] - reach), 0.9)), 1),
            curve=np.average(fit[k], axis=0, weights=many[k]).round(1).tolist(),
        )
    return now, side, report
