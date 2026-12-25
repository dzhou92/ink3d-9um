"""The public 2D-sheet readers `reader-v3`, `reader-v4` (MIT, Domenico Russo) and `ink_9um` (MIT, Vesuvius Challenge), rebuilt from
their weights without extra packages. All three have the same layers and differ in training. The 3D method uses reader-v3 only.

Input: 17 layers across the papyrus at one coarse voxel each. Output: one ink logit per pixel.
The layers of code follow ink-detection/koine_machines and vesuvius in ScrollPrize/villa (MIT).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import requests
import torch
from torch import nn

from .volume import DATA

LAYERS = 17
WIDTHS, BLOCKS = (32, 64, 128, 256, 320, 320), (1, 3, 4, 6, 6, 6)


@dataclass(frozen=True)
class Weights:
    url: str
    sha256: str
    tile: int  # side of the squares it was published to be run on
    step: int  # from one square to the next; small squares give an answer that depends on where they fall, so they overlap more


HUB = "https://huggingface.co"
READERS = {
    "reader-v3": Weights(
        f"{HUB}/domenicor046/reader-v3/resolve/main/reader-v3.pth",
        "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
        384,
        192,
    ),
    "reader-v4": Weights(
        f"{HUB}/domenicor046/reader-v4/resolve/main/reader-v4.pth",
        "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
        384,
        192,
    ),
    "ink_9um": Weights(
        f"{HUB}/scrollprize/ink_9um/resolve/main/hybrid_3d2d-seed43/step-020000.pth",
        "b89b2ebcf49d71712c6c38631eec2306966c1602e80aa6f32a1d6123b0bdf1c9",
        128,
        32,
    ),
}


class ConvNorm(nn.Module):
    def __init__(self, a, b, k=3, stride=1, act=True, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(a, b, k, stride, k // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(b, affine=True)
        self.act = nn.LeakyReLU(0.01) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class Res(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.conv1, self.conv2 = ConvNorm(a, b, stride=stride), ConvNorm(b, b, act=False)
        self.skip = (
            nn.Sequential(nn.AvgPool2d(stride) if stride > 1 else nn.Identity(), ConvNorm(a, b, 1, act=False, bias=False))
            if a != b
            else nn.AvgPool2d(stride) if stride > 1 else nn.Identity()
        )

    def forward(self, x):
        return nn.functional.leaky_relu(self.conv2(self.conv1(x)) + self.skip(x), 0.01)


class Reader(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        f = lambda a, b: [nn.Conv3d(a, b, 3, padding=1, bias=False), nn.InstanceNorm3d(b, affine=True), nn.LeakyReLU(0.01)]
        self.depth_fusion = nn.ModuleDict({"features": nn.Sequential(*f(1, c), *f(c, c)), "attention_logits": nn.Conv3d(c, 1, 1)})
        W = WIDTHS
        stages = [
            nn.ModuleDict({"blocks": nn.Sequential(Res(W[max(i - 1, 0)], w, 2 if i else 1), *[Res(w, w) for _ in range(n - 1)])})
            for i, (w, n) in enumerate(zip(W, BLOCKS))
        ]
        enc = nn.ModuleDict(
            {"stem": nn.ModuleDict({"convs": nn.Sequential(ConvNorm(2 * c, W[0]))}), "stages": nn.ModuleList(stages)}
        )
        up = list(zip(W[::-1][:-1], W[::-1][1:]))
        dec = nn.ModuleDict(
            {
                "transpconvs": nn.ModuleList(nn.ConvTranspose2d(a, b, 2, 2) for a, b in up),
                "stages": nn.ModuleList(nn.ModuleDict({"convs": nn.Sequential(ConvNorm(2 * b, b))}) for _, b in up),
            }
        )
        self.network = nn.ModuleDict(
            {"shared_encoder": enc, "shared_decoder": dec, "task_heads": nn.ModuleDict({"ink": nn.Conv2d(W[0], 1, 1)})}
        )

    def forward(self, x):
        """x: B, LAYERS, H, W, already normalised; H and W multiples of 32. Returns B, H, W logits."""
        f = self.depth_fusion["features"](x[:, None])
        w = torch.softmax(self.depth_fusion["attention_logits"](f).float(), 2)
        x = torch.cat([(f * w.to(f.dtype)).sum(2), f.amax(2)], 1)
        n = self.network
        x = n["shared_encoder"]["stem"]["convs"](x)
        skips = []
        for s in n["shared_encoder"]["stages"]:
            x = s["blocks"](x)
            skips.append(x)
        for i, (t, s) in enumerate(zip(n["shared_decoder"]["transpconvs"], n["shared_decoder"]["stages"])):
            x = s["convs"](torch.cat([t(x), skips[-(i + 2)]], 1))
        return n["task_heads"]["ink"](x)[:, 0]


def reader_file(name="reader-v3"):
    """The published weights (138 MB), downloaded once and checked."""
    f, w = DATA / "readers" / f"{name}.pth", READERS[name]
    if not f.exists():
        r = requests.get(w.url, timeout=600)
        r.raise_for_status()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    if hashlib.sha256(f.read_bytes()).hexdigest() != w.sha256:
        raise ValueError(f"{f} is not the published {name}")
    return f


def load_reader(name="reader-v3", device="cuda"):
    c = torch.load(reader_file(name), map_location="cpu", weights_only=True)["model"]
    m = Reader()
    m.load_state_dict({k: v for k, v in c.items() if "all_modules" not in k})
    return m.to(device).eval()


def normalise(x):
    """Clip to the 1st-99th percentile, centre on the median, scale by the median absolute deviation. x: B, layers, H, W, grey 0-255."""
    f = x.flatten(1).float()
    s = f[:, :: max(1, f.shape[1] // 400_000)]  # quantiles from an even sample: the values are 8-bit
    lo, hi = (torch.quantile(s, q, 1, keepdim=True) for q in (0.01, 0.99))
    f, s = f.clamp(lo, hi), s.clamp(lo, hi)
    m = s.median(1, keepdim=True).values
    d = 1.4826 * (s - m).abs().median(1, keepdim=True).values
    return ((f - m) / torch.where(d < 1e-6, ((hi - lo) / 2).clamp(min=1), d)).view_as(x)
