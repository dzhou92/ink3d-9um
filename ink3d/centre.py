"""A rough centre line of a scroll: the middle of the scan's papyrus mask, slice by slice, from a small copy of the scan."""

from __future__ import annotations

import numpy as np

from .volume import DATA, Volume


def centre_line(path, level=5):
    """Function giving (y, x) of the middle at any z (level-0 voxels). Only used to tell the inner from the outer face."""
    f = DATA / "centres" / (path.replace("/", "_") + ".npy")
    if not f.exists():
        v = Volume(path, level)
        rows = []
        for z in range(0, v.shape[0], max(1, v.shape[0] // 60)):
            y, x = np.nonzero(v.read((z, 0, 0), (z + 1, *v.shape[1:]))[0])
            if len(y) > 50:
                rows.append((z, (y.min() + y.max()) / 2, (x.min() + x.max()) / 2))
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, np.array(rows) * 2**level)
    c = np.load(f)
    return lambda z: np.stack([np.interp(z, c[:, 0], c[:, i]) for i in (1, 2)], -1)
