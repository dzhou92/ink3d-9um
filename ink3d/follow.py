"""Read a 3D crop with a 2D-sheet reader, without a traced sheet.

Everything comes from one crop of 256^3 voxels (2.4 mm):
1. the papyrus direction in the middle of the crop, from the structure tensor;
2. a curved surface through the middle that follows the layers: its slopes match the layer direction measured everywhere;
3. the crop resampled along that surface, so that every layer is flat;
4. the reader applied at a series of depths. Each depth is a parallel surface, so the result is ink in 3D.
The only outside information is the scroll's centre line, which tells the inner face of the papyrus from the outer one.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .reader import LAYERS, normalise

SIDE = 256       # crop and in-plane window, voxels
CELL = 16        # spacing of the surface's control points
REACH = 32       # depths read on either side of the middle
STEP = 8         # spacing of those depths
EVERY = 64       # spacing of the crops: with REACH 32 they leave no gap
DEEP = 48        # half depth of the turned window


def _gauss(x, s):
    r = int(3 * s + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
    k = k / k.sum()
    for d in range(3):
        sh, pad = [1] * 5, [0] * 3
        sh[2 + d], pad[d] = -1, r
        x = F.conv3d(x, k.view(sh), padding=pad)
    return x


def _tensor(x):
    """Products of gradients, six channels: 00 11 22 01 02 12."""
    g = [(torch.roll(x, -1, d) - torch.roll(x, 1, d))[:, 0] / 2 for d in (2, 3, 4)]
    return torch.stack([g[0] * g[0], g[1] * g[1], g[2] * g[2], g[0] * g[1], g[0] * g[2], g[1] * g[2]], 1)


def _top(j):
    """Main direction and its clearness from tensors (..., 6)."""
    m = torch.stack([j[..., 0], j[..., 3], j[..., 4], j[..., 3], j[..., 1], j[..., 5], j[..., 4], j[..., 5], j[..., 2]], -1).unflatten(-1, (3, 3))
    w, v = torch.linalg.eigh(m.double())
    return v[..., 2].float(), (1 - w[..., 1] / w[..., 2].clamp(min=1e-9)).float().clamp(0, 1)


def _grid(p, shape):
    return (p / (torch.tensor(shape, device=p.device) - 1) * 2 - 1).flip(-1)


class Follower:
    def __init__(self, device="cuda", reach=REACH, step=STEP):
        self.reach, self.step = reach, step
        n = SIDE // CELL
        self.n, self.device = n, device
        i = torch.arange(n * n, device=device).view(n, n)
        a = torch.cat([i[:-1].ravel(), i[:, :-1].ravel()])
        b = torch.cat([i[1:].ravel(), i[:, 1:].ravel()])
        self.edges, self.down = (a, b), (n - 1) * n  # first the edges along the first axis, then along the second
        c = (torch.arange(n, device=device) + 0.5) * CELL - 0.5
        self.ctrl = torch.stack(torch.meshgrid(c, c, indexing="ij"), -1)
        r = [torch.arange(k, device=device, dtype=torch.float32) for k in (2 * DEEP, SIDE, SIDE)]
        self.box = torch.stack(torch.meshgrid(*r, indexing="ij"), -1)
        self.mid = torch.tensor([DEEP - 0.5, (SIDE - 1) / 2, (SIDE - 1) / 2], device=device)

    def direction(self, x):
        """Papyrus direction in the middle of a crop (SIDE^3 tensor)."""
        m = SIDE // 2
        c = _gauss(x[None, None, m - 30:m + 30, m - 30:m + 30, m - 30:m + 30], 2.0)
        return _top(_tensor(c)[0, :, 8:-8, 8:-8, 8:-8].mean((1, 2, 3)))

    @staticmethod
    def frame(n):
        """Window axes: the papyrus direction, the scroll's axis laid into the papyrus, and the third one."""
        z = torch.tensor([1.0, 0, 0], device=n.device)
        u = z - n * (z @ n) if n[0].abs() < 0.9 else torch.tensor([0, 1.0, 0], device=n.device)
        u = u - n * (u @ n)
        u = u / u.norm()
        return torch.stack([n, u, torch.linalg.cross(n, u)])

    def heights(self, w):
        """Heights of the surface at the control points, for a turned window w (2*DEEP, SIDE, SIDE)."""
        t = _tensor(_gauss(w[None, None], 1.5))
        ok = F.avg_pool3d((w > 0).float()[None, None], (8, CELL, CELL))[0, 0]
        t = F.avg_pool3d(t, (8, CELL, CELL))
        t = F.avg_pool3d(F.pad(t, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, 1)[0]
        n, clear = _top(t.permute(1, 2, 3, 0))
        slope = (-n[..., 1:] / torch.where(n[..., :1].abs() < 0.3, 0.3 * torch.sign(n[..., :1] + 1e-9), n[..., :1])).clamp(-1, 1)
        weight = clear * ok + 1e-3
        field = torch.cat([slope.permute(3, 0, 1, 2) * weight, weight[None]])[None]
        h = torch.zeros(self.n * self.n, device=w.device)
        a, b = self.edges
        for _ in range(8):  # the slopes depend on where the surface runs, so repeat
            d = (h.view(self.n, self.n) + DEEP - 0.5 - 3.5) / 8
            p = torch.stack([d, *torch.meshgrid(*[torch.arange(self.n, device=w.device, dtype=torch.float32)] * 2, indexing="ij")], -1)
            s = F.grid_sample(field, _grid(p, field.shape[2:])[None, None], align_corners=True, padding_mode="border")[0, :, 0]
            s, k = (s[:2] / s[2]).flatten(1), s[2].ravel()
            e = torch.cat([(s[0, a] + s[0, b])[:self.down], (s[1, a] + s[1, b])[self.down:]]) / 2 * CELL
            q = (k[a] * k[b]).sqrt()
            m = torch.zeros(self.n ** 2, self.n ** 2, device=w.device)
            m.index_put_((a, a), q, accumulate=True); m.index_put_((b, b), q, accumulate=True)
            m.index_put_((a, b), -q, accumulate=True); m.index_put_((b, a), -q, accumulate=True)
            r = torch.zeros(self.n ** 2, device=w.device).index_add_(0, b, q * e).index_add_(0, a, -q * e)
            c = [self.n // 2 * self.n + self.n // 2 - i - j for i in (0, 1) for j in (0, self.n)]  # the four middle points average zero
            m[torch.tensor(c)[:, None], torch.tensor(c)] += 1.0
            h = torch.linalg.solve(m, r).clamp(-DEEP + 10, DEEP - 10)
        return h.view(self.n, self.n)

    @torch.no_grad()
    def __call__(self, x, reader, inward=None, batch=13, curve=True):
        """x: crop, SIDE^3 grey levels. inward: rough direction to the scroll's centre (z, y, x).

        Returns logits (depths, SIDE, SIDE), and what is needed to place them: the frame and the height map.
        """
        x = x.float()
        n, clear = self.direction(x)
        if inward is not None and n @ inward < 0:
            n = -n
        R = self.frame(n)
        turn = lambda p: p @ R + (SIDE - 1) / 2  # window coordinates from the middle -> crop voxels
        w = F.grid_sample(x[None, None], _grid(turn(self.box - self.mid), x.shape)[None], align_corners=True)[0, 0]
        h = F.interpolate((self.heights(w) * curve)[None, None], scale_factor=CELL, mode="bicubic", align_corners=False)[0, 0]
        k = torch.arange(-self.reach - LAYERS // 2, self.reach + LAYERS // 2 + 1, device=x.device)
        p = torch.stack([(h + k[:, None, None]), *(self.box[0, ..., i].expand(len(k), -1, -1) - self.mid[i] for i in (1, 2))], -1)
        flat = F.grid_sample(x[None, None], _grid(turn(p), x.shape)[None], align_corners=True)[0, 0]
        t = torch.stack([flat[i:i + LAYERS] for i in range(0, 2 * self.reach + 1, self.step)])
        out = []
        for i in range(0, len(t), batch):
            with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
                out.append(reader(normalise(t[i:i + batch])).float())
        return torch.cat(out), R, h, flat

    def locate(self, p, R, h):
        """Crop voxels -> (depth index, row, column) in the logits."""
        w = (p - (SIDE - 1) / 2) @ R.T
        uv = w[..., 1:] + (SIDE - 1) / 2
        g = (uv / (SIDE - 1) * 2 - 1).flip(-1)
        hh = F.grid_sample(h[None, None], g.reshape(1, 1, -1, 2), align_corners=True, padding_mode="border").view(w.shape[:-1])
        return torch.cat([((w[..., 0] - hh + self.reach) / self.step)[..., None], uv], -1)
