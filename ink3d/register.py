"""Check, and locally correct, the published alignment between a fine and a coarse scan of one scroll."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .scrolls import apply


def fine_on_coarse(fine2, m, lo, size):
    """Fine scan (level 2, 4x pooled) resampled on coarse voxels [lo, lo+size)."""
    inv = np.linalg.inv(np.vstack([m, [0, 0, 0, 1]]))[:3]
    g = np.stack(np.meshgrid(*[np.arange(s) for s in size], indexing="ij"), -1).reshape(-1, 3) + lo
    f = (apply(inv, g.astype(float)) - 1.5) / 4.0
    a, b = np.floor(f.min(0)).astype(int) - 1, np.ceil(f.max(0)).astype(int) + 2
    src = fine2.read(a, b).astype(np.float32)
    return map_coordinates(src, (f - a).T, order=1, mode="constant").reshape(size)


def _flat(v):
    v = v.astype(np.float32)
    v = v - gaussian_filter(v, 6)
    return gaussian_filter(v, 0.7)


def local_shift(coarse, fine2, m, center, inner=64, reach=16):
    """Residual shift (coarse voxels) of the published alignment near `center`, and its correlation.

    Positive shift: the papyrus sits at published position + shift in the coarse scan.
    """
    big = inner + 2 * reach
    lo_b = np.round(center).astype(int) - big // 2
    lo_s = lo_b + reach
    c = _flat(coarse.read(lo_b, lo_b + big))
    f = _flat(fine_on_coarse(fine2, m, lo_s, (inner,) * 3))
    f = f - f.mean()
    sh = (big,) * 3
    C = np.fft.rfftn(c)
    num = np.fft.irfftn(C * np.conj(np.fft.rfftn(f, sh)), sh)
    box = np.conj(np.fft.rfftn(np.ones((inner,) * 3, np.float32), sh))
    s1 = np.fft.irfftn(C * box, sh)
    s2 = np.fft.irfftn(np.fft.rfftn(c * c) * box, sh)
    var = np.maximum(s2 - s1 * s1 / inner**3, 1e-3)
    ncc = (num / np.sqrt(var * (f * f).sum() + 1e-6))[: 2 * reach + 1, : 2 * reach + 1, : 2 * reach + 1]
    k = np.array(np.unravel_index(np.argmax(ncc), ncc.shape))
    peak = ncc[tuple(k)]
    # margin over the best rival at least 4 voxels away: papyrus repeats sheet after sheet
    d = np.stack(np.meshgrid(*[np.arange(2 * reach + 1)] * 3, indexing="ij"), -1) - k
    rival = ncc[(d**2).sum(-1) >= 16].max()
    return k - reach, float(peak), float(rival), float(ncc[reach, reach, reach])
