"""How alike are two readings of the same traced sheets? For example the same sheet read in two scans, or by two readers.

    python scripts/compare_readings.py FOLDER_A FOLDER_B [--reader reader-v3] [--reader-b reader-v4] [--json OUT.json]

FOLDER_A, FOLDER_B: what read_traced_sheet.py wrote, for meshes with the same grid. The second picture is resized to the first.
For the inner face (reverse) it prints the correlation of the ink scores, and the share of the sheet scored above one half in A,
in B and in both. "by chance" is the share expected in both if the two had nothing to do with each other.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

a = argparse.ArgumentParser()
a.add_argument("folders", nargs=2, type=Path)
a.add_argument("--reader", default="reader-v3")
a.add_argument("--reader-b")
a.add_argument("--face", default="reverse", choices=("forward", "reverse", "scan"))
a.add_argument("--json", type=Path)
a = a.parse_args()

rows = {}
for file in sorted(a.folders[0].glob(f"*.{a.reader}.npz")):
    sheet = file.name.removesuffix(f".{a.reader}.npz")
    other = a.folders[1] / f"{sheet}.{a.reader_b or a.reader}.npz"
    if not other.exists():
        continue
    one, two = np.load(file), np.load(other)
    size = one["seen"].shape[::-1]
    fit = lambda x: np.asarray(Image.fromarray(x).resize(size, Image.BILINEAR))
    both = one["seen"] & (fit(two["seen"].astype(np.uint8) * 255) > 250)
    x, y = one[a.face][both].astype(np.float32), fit(two[a.face])[both].astype(np.float32)
    p, q = x > 127, y > 127
    rows[sheet] = dict(
        correlation=round(float(np.corrcoef(x, y)[0, 1]), 3),
        a=round(float(p.mean()), 3),
        b=round(float(q.mean()), 3),
        both=round(float((p & q).mean()), 3),
        by_chance=round(float(p.mean() * q.mean()), 3),
    )
    print(sheet, *(f"{k} {v:.3f}" for k, v in rows[sheet].items()), sep="  ")
print("middle correlation", round(float(np.median([r["correlation"] for r in rows.values()])), 3))
if a.json:
    a.json.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
