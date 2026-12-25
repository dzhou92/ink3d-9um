"""The scan pairs: ink labels live on the fine scan, the model reads the coarse one."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import requests

from .volume import BUCKET, DATA


@dataclass(frozen=True)
class Pair:
    scroll: str
    fine: str  # ~2.4 um scan id, the frame of the published ink labels
    coarse: str  # native 8-9 um scan id


PAIRS = {
    p.scroll: p
    for p in [
        Pair("PHerc0139", "20260102150214", "20250728140407"),
        Pair("PHerc0814", "20260309142202", "20250804134230"),
        Pair("PHerc0009B", "20250820154339", "20250521125136"),
        Pair("PHerc0500P2", "20250526151718", "20250820143440"),
        Pair("PHerc0343P", "20260304131111", "20250521134555"),
        Pair("PHerc0841", "20260319124803", "20250821151531"),
        Pair("PHerc1447", "", "20250521151220"),  # 2027 Grand Prize scroll: only ever read, never trained on
    ]
}


def _samples():
    f = DATA / "metadata.json"  # the bucket's catalogue of scans
    if not f.exists():
        r = requests.get(f"{BUCKET}/metadata.json", timeout=120)
        r.raise_for_status()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return json.loads(f.read_text(encoding="utf-8"))["samples"]


def volume_path(scroll, vid):
    return f"{scroll}/volumes/{_samples()[scroll]['volumes'][vid]['long_id']}"


def published_transform(scroll, src, dst):
    """3x4 matrix taking z,y,x level-0 voxels of src to z,y,x level-0 voxels of dst.

    The catalogue stores x,y,z matrices.
    """
    vols = _samples()[scroll]["volumes"]

    def find(a, b):
        for t in vols[a]["properties"].get("transforms") or []:
            if t["to_volume_id"] == b:
                return np.vstack([np.array(t["transformation_matrix"], float)[:3], [0, 0, 0, 1]])
        return None

    m = find(src, dst)
    if m is None:
        m = find(dst, src)
        if m is None:
            raise KeyError(f"no published transform {scroll} {src} -> {dst}")
        m = np.linalg.inv(m)
    p = [2, 1, 0]
    return np.hstack([m[:3, :3][np.ix_(p, p)], m[:3, 3][p][:, None]])


def apply(m, zyx):
    return zyx @ m[:, :3].T + m[:, 3]
