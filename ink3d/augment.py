"""Random flips, axis swaps and grey-level changes, the same for voxel labels and sheet labels."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def orientation(any_way=False):
    """A random axis order and the axes to flip (as dimensions 1-3 of a batch). The scroll's axis stays along z unless any_way."""
    return ((torch.randperm(3) + 1).tolist() if any_way else [1, 2, 3] if torch.rand(()) < 0.5 else [1, 3, 2]), [d for d in (1, 2, 3) if torch.rand(()) < 0.5]


def turn(x, o):
    x = x.permute([0] + o[0])
    return x.flip(o[1]) if o[1] else x


def turn_points(p, o, side, direction=False):
    """The same for points or directions (..., 3)."""
    p = p[..., [d - 1 for d in o[0]]].clone()
    for d in o[1]:
        p[..., d - 1] = -p[..., d - 1] if direction else side - 1 - p[..., d - 1]
    return p


def grey(x):
    """Scan values 0-255 to 0-1 with random blur, gamma, contrast, brightness and noise. Masked-out zeros stay zero."""
    r = lambda lo, hi: torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(lo, hi)
    m = x > 0
    z = x / 255
    if torch.rand(()) < 0.5:  # the coarse scans are blurrier than a pooled fine scan
        s = float(torch.empty(()).uniform_(0.3, 1.0))
        t = torch.arange(-2, 3, device=x.device, dtype=torch.float32)
        k = torch.exp(-t**2 / (2 * s * s))
        k = k / k.sum()
        v = z[:, None]
        for sh in ((5, 1, 1), (1, 5, 1), (1, 1, 5)):
            v = F.conv3d(v, k.view(1, 1, *sh), padding=tuple(n // 2 for n in sh))
        z = v[:, 0]
    z = z.clamp(1e-3, 1) ** r(0.7, 1.4) * r(0.8, 1.25) + r(-0.08, 0.08)
    z = z + torch.randn_like(z) * r(0, 0.03)
    return torch.where(m, z.clamp(min=1e-3), 0)
