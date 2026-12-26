"""Find where every point of one scan of a scroll lies in another scan of it, and carry traced sheets over.

    python scripts/match_two_scans.py SCAN_A SCAN_B OUT.json [--bands 12] [--along MESH] [--start OTHER.json]
    python scripts/match_two_scans.py --move OUT.json MESH NEW_MESH

SCAN_A, SCAN_B: paths in the open data bucket, plain or packed. The voxel sizes are read from their names.
--bands: how many heights get a transform of their own. 1 is a single affine; more follow a scroll that has bent between the scans.
--along MESH: use only places on this sheet (tifxyz, in voxels of scan A).
--start: begin from a transform found before instead of trying every turn.
--move: write the sheet MESH, in voxels of scan A, as NEW_MESH in voxels of scan B.
OUT.json holds the transform and how far off it is on places left out of the fit. OUT.csv holds the matched places.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from ink3d.match import Transform, coarse, papyrus_points, refine
from ink3d.sheet import load_mesh, save_mesh

a = argparse.ArgumentParser()
a.add_argument("paths", nargs=3)
a.add_argument("--move", action="store_true")
a.add_argument("--bands", type=int, default=1)
a.add_argument("--along", type=Path)
a.add_argument("--start", type=Path)
a.add_argument("--memory", type=float, default=0.5, help="share of the graphics card's memory to use at most")
a = a.parse_args()

if a.move:
    t = Transform.load(a.paths[0])
    points, valid, step = load_mesh(a.paths[1])
    to = json.loads(Path(a.paths[0]).read_text(encoding="utf-8"))["to"]
    save_mesh(a.paths[2], t.move(points), valid, step * t.size(), scan=to.split("/")[-1][:14])
else:
    torch.cuda.set_per_process_memory_fraction(a.memory)
    size_a, size_b = (float(re.search(r"([\d.]+)um", p).group(1)) for p in a.paths[:2])
    guess = Transform.load(a.start) if a.start else coarse(*a.paths[:2], size_a / size_b)
    if a.along:
        points, valid, _ = load_mesh(a.along)
        points = points[valid]
    else:
        points = papyrus_points(a.paths[0])
    t, report, pairs = refine(*a.paths[:2], guess, points, a.bands)
    t.save(a.paths[2], **{"from": a.paths[0], "to": a.paths[1], **report})
    np.savetxt(
        Path(a.paths[2]).with_suffix(".csv"), pairs, "%.2f", ",", header="z in A,y in A,x in A,z in B,y in B,x in B", comments=""
    )
