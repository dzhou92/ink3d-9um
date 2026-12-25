"""A compact residual 3D U-Net: CT crop in, one ink logit per voxel out."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.stride = stride
        self.c1 = nn.Conv3d(a, b, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(8, b)
        self.c2 = nn.Conv3d(b, b, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(8, b)
        self.skip = nn.Conv3d(a, b, 1, bias=False) if a != b else nn.Identity()
        nn.init.zeros_(self.n2.weight)

    def forward(self, x):
        s = x if self.stride == 1 else F.avg_pool3d(x, self.stride)
        y = F.silu(self.n1(self.c1(x)))
        return F.silu(self.n2(self.c2(y)) + self.skip(s))


class InkNet(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128, 192), depths=(1, 2, 2, 3, 3)):
        super().__init__()
        self.config = {"widths": list(widths), "depths": list(depths)}
        self.enc = nn.ModuleList()
        c = 1
        for i, (w, d) in enumerate(zip(widths, depths)):
            self.enc.append(nn.Sequential(Block(c, w, 1 if i == 0 else 2), *[Block(w, w) for _ in range(d - 1)]))
            c = w
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.up.append(nn.Conv3d(c, w, 1, bias=False))
            self.dec.append(Block(2 * w, w))
            c = w
        self.head = nn.Conv3d(c, 1, 1)
        nn.init.constant_(self.head.bias, -2.0)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
        skips.pop()
        for u, d in zip(self.up, self.dec):
            s = skips.pop()
            x = d(torch.cat([F.interpolate(u(x), size=s.shape[2:], mode="trilinear", align_corners=False), s], 1))
        return self.head(x)[:, 0]


def standardize(x):
    """Per-crop zero mean, unit spread over papyrus and air, ignoring the masked-out zeros."""
    v = (x > 0).float()
    n = v.sum((1, 2, 3), keepdim=True).clamp(min=1)
    m = (x * v).sum((1, 2, 3), keepdim=True) / n
    s = (((x - m) ** 2 * v).sum((1, 2, 3), keepdim=True) / n).sqrt().clamp(min=1e-3)
    return torch.where(v > 0, (x - m) / s, torch.zeros_like(x))


def load(path, device="cuda"):
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = InkNet(**{k: tuple(v) for k, v in c["config"].items()})
    m.load_state_dict(c["model"])
    return m.to(device).eval(), c
