"""Published 3D ink labels, one row per scribble, z,y,x in level-0 voxels of the fine scan."""

from __future__ import annotations

import numpy as np

from .volume import DATA

SPLIT = DATA / "labels_by_scroll"


def split_by_scroll(path=None):
    """Rewrite the parquet as one small folder per scroll. Reads batch by batch: the file is ~2.3 GB unpacked."""
    import pyarrow.parquet as pq

    acc = {}
    for b in pq.ParquetFile(path or DATA / "stos_ink_labels.parquet").iter_batches(256):
        pts = b.column("points_zyx")
        off = pts.offsets.to_numpy()
        xyz = pts.values.flatten().to_numpy(zero_copy_only=False).reshape(-1, 3)
        base = pts.values.offset
        for i, (s, l, g) in enumerate(zip(*(b.column(c).to_pylist() for c in ("scroll", "label", "grown")))):
            acc.setdefault(s, []).append((l, g, xyz[off[i] - base : off[i + 1] - base].astype(np.float32)))
    for s, rows in acc.items():
        d = SPLIT / s
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "points.npy", np.concatenate([r[2] for r in rows]))
        np.savez(
            d / "rows.npz",
            ink=np.array([r[0] == "ink" for r in rows]),
            grown=np.array([r[1] for r in rows]),
            kind=np.array([r[0] for r in rows]),
            offsets=np.r_[0, np.cumsum([len(r[2]) for r in rows])],
        )


def load_rows(scroll):
    d = SPLIT / scroll
    r = dict(np.load(d / "rows.npz"))
    r["points"] = np.load(d / "points.npy", mmap_mode="r")
    return r


def voxel_labels(rows):
    """(points, ink) of every labelled voxel, one entry per point."""
    return rows["points"], np.repeat(rows["ink"], np.diff(rows["offsets"]))
