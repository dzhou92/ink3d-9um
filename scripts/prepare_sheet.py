"""Save the hand-labelled pixels of one sheet, with the organisers' published readings there.  python scripts/prepare_sheet.py NAME FOLDER"""

import sys
import numpy as np
from ink3d.volume import DATA
from ink3d.surface import Sheet

name, folder = sys.argv[1:3]
s = Sheet(folder)
use = s.ok & (s.label >= 0)
r, c = np.nonzero(use)
(DATA / "sheets").mkdir(exist_ok=True)
step = [
    np.median(np.linalg.norm(np.diff(s.pos, axis=a), axis=-1)[(use[1:] & use[:-1]) if a == 0 else (use[:, 1:] & use[:, :-1])])
    for a in (0, 1)
]
print(
    name,
    "map",
    s.shape,
    "label zoom",
    s.zoom.round(4),
    "offset",
    s.offset.round(1),
    "labelled pixels",
    len(r),
    "ink share %.3f" % (s.label[use] == 1).mean(),
    "voxels per pixel",
    np.round(step, 3),
)
pub = {n: s.reading(n)[use] for n in ("ink9um", "reader-v3", "argus-v3", "reader-v4")}
np.savez(
    DATA / "sheets" / f"{name}.npz",
    scroll="PHerc0841",
    shape=s.shape,
    rc=np.stack([r, c], 1).astype(np.int32),
    pos=s.pos[use],
    normal=s.normal[use],
    label=s.label[use],
    **{"pub_" + k: v for k, v in pub.items()},
)


def auc(v, y):
    u, i, n = np.unique(v, return_inverse=True, return_counts=True)
    k = (np.cumsum(n) - (n - 1) / 2)[i]
    m = y.sum()
    return (k[y].sum() - m * (m + 1) / 2) / (m * (len(y) - m))


print("  published readings, AUC:", {k: round(float(auc(v, s.label[use] == 1)), 3) for k, v in pub.items()})
