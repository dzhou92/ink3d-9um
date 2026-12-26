"""Test place_sheets.py where the answer is known: move well-traced sheets away on purpose, and see whether it finds the way back.

    python scripts/check_placing.py SCAN FOLDER MESH [MESH ...]

The sheets are turned by 137 degrees, put upside down, shrunk to 0.92 of their size, shifted, and bent by up to 10 voxels along the scroll.
place_sheets.py sees only the moved copies in FOLDER/moved. FOLDER/result.json says how far from the true place each sheet ends up.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ink3d.match import Transform, turn
from ink3d.sheet import save_mesh
from ink3d.trace import grid, surface
from ink3d.volume import Volume

scan, folder, meshes = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
middle = np.array(Volume(scan, 0).shape) / 2
away, names = turn(np.radians(137), True), [m.rstrip("/").split("/")[-1] for m in meshes]


def hide(p):
    """From the true place to the made-up one."""
    q = (p - middle) @ away.T * 0.92 + middle * 0.92 + [400, 250, -180]
    q[..., 2] += 10 * np.sin(q[..., 0] / 4000)
    return q


true = {}
for name, m in zip(names, meshes):
    true[name] = np.stack([grid(m, c) for c in "zyx"], -1).astype(np.float64)
    valid = (true[name] > 0).all(-1)
    moved = hide(true[name])
    if (moved[valid] <= 0).any():
        raise SystemExit(f"{name} would leave the made-up space")
    save_mesh(folder / "moved" / name, moved, valid, 20)
out = folder / "placed.json"
subprocess.run(
    [
        sys.executable,
        Path(__file__).with_name("place_sheets.py"),
        scan,
        out,
        *(str(folder / "moved" / n).replace("\\", "/") for n in names),
    ],
    check=True,
)
t, result = Transform.load(out), {}
for name in names:
    p, n = surface(*(true[name][..., i] for i in range(3)))
    d = t.move(hide(p)) - p
    across = np.abs((d * n).sum(1))
    result[name] = dict(
        across_middle=round(float(np.median(across)), 2),
        across_90=round(float(np.quantile(across, 0.9)), 2),
        along_middle=round(float(np.median(np.linalg.norm(d - (d * n).sum(1)[:, None] * n, axis=1))), 2),
    )
    print(name, json.dumps(result[name]), flush=True)
(folder / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
