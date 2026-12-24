"""The organisers' open 2.4 um 3D ink network (stos, MIT), run on coarse voxels enlarged 4x.

Its output has one value per four fine voxels, so one per coarse voxel. Grey levels are matched with the
crop's own mean and spread only: nothing from outside the crop is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "stos"))
from model import config_from_settings, ink_logits, load_checkpoint, stos  # noqa: E402

REF_MEAN, REF_STD = 0.288, 0.167  # measured on the fine training scan by scripts/measure_grey.py


class CoarseInk(nn.Module):
    def __init__(self, net, ref=(REF_MEAN, REF_STD)):
        super().__init__()
        self.net = net
        self.register_buffer("ref", torch.tensor(ref, dtype=torch.float32))

    def forward(self, x):
        """x: B,n,n,n grey levels 0-255 (0 = masked out), n a multiple of 8. Returns ink logits, same shape."""
        n = x.shape[1]
        ok = x > 0
        v = ok.float()
        c = v.sum((1, 2, 3), keepdim=True).clamp(min=1)
        m = (x * v).sum((1, 2, 3), keepdim=True) / c
        s = (((x - m) ** 2 * v).sum((1, 2, 3), keepdim=True) / c).sqrt().clamp(min=1)
        z = (((x - m) / s * self.ref[1] + self.ref[0]).clamp(0, 1) * v)[:, None]
        up = F.interpolate(z, scale_factor=4, mode="trilinear", align_corners=False)[:, 0]
        f = self.net(up, F.interpolate(v[:, None], scale_factor=4)[:, 0] > 0)
        B, C = f.shape[:2]
        l = ink_logits(self.net.ink, f.float().permute(0, 2, 3, 4, 1).reshape(-1, C)).view(B, 1, n, n, n)
        # field cell j sits at fine voxel 4j; the coarse voxel centre is at 4j + 1.5
        t = (torch.arange(n, device=x.device) + 1.5 / 4) / (n - 1) * 2 - 1
        g = torch.stack(torch.meshgrid(t, t, t, indexing="ij")[::-1], -1)[None].expand(B, -1, -1, -1, -1).float()
        return F.grid_sample(l, g, align_corners=True, padding_mode="border")[:, 0]


def from_stos(path, ref=(REF_MEAN, REF_STD)):
    return CoarseInk(load_checkpoint(path)[0], ref)


def load(path, device="cuda"):
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = CoarseInk(stos(config_from_settings(c["settings"])))
    m.load_state_dict(c["model"])
    return m.to(device).eval(), c


def load_any(path, device="cuda"):
    """Any model here as one function: grey levels 0-255 (B,n,n,n) in, ink logits out."""
    if "stos" in Path(path).name:
        return from_stos(path).to(device).eval()
    if "settings" in torch.load(path, map_location="cpu", weights_only=True):
        return load(path, device)[0]
    from .model import load as load_own, standardize
    net = load_own(path, device)[0]
    return lambda x: net(standardize(x)[:, None])
