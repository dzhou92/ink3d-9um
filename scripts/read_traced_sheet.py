"""Read traced sheets with a public 2D ink reader, straight from the scan. No rendered surface volume needed.

    python scripts/read_traced_sheet.py SCAN MESH OUT [--reader reader-v3 reader-v4 ink_9um] [--shift 0] [--memory 0.5]

SCAN: a scan in the open data bucket, plain or packed (.vcd3d.zarr).
MESH: a tifxyz folder on this computer (x.tif, y.tif, z.tif, meta.json), or a folder of such folders.
One pixel is one voxel of the scan. Writes to OUT, for each sheet and reader:
  <sheet>.<reader>.npz   scan (middle layer), forward and reverse (ink score 0 to 255 seen from either face), seen (pixels on the sheet)
  <sheet>.<reader>.jpg   the same three pictures side by side
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ink3d.data import RamCache
from ink3d.reader import LAYERS, READERS, load_reader
from ink3d.sheet import layers_along, load_mesh, read_ink

a = argparse.ArgumentParser()
a.add_argument("scan")
a.add_argument("mesh", type=Path)
a.add_argument("out", type=Path)
a.add_argument("--reader", nargs="+", default=["reader-v3"], choices=list(READERS))
a.add_argument("--shift", type=int, default=0, help="voxels above (+) or below (-) the sheet")
a.add_argument("--memory", type=float, default=0.5, help="share of the graphics card's memory to use at most")
a = a.parse_args()

a.out.mkdir(parents=True, exist_ok=True)
torch.cuda.set_per_process_memory_fraction(a.memory)
volume, nets = RamCache(a.scan, 0, 3.0), {name: load_reader(name) for name in a.reader}
for folder in [a.mesh] if (a.mesh / "x.tif").exists() else sorted(p for p in a.mesh.iterdir() if (p / "x.tif").exists()):
    start = time.time()
    layers, seen = layers_along(volume, *load_mesh(folder), shift=a.shift)
    if not seen.any():
        print(folder.name, "lies outside this scan", flush=True)
        continue
    grey, bar = layers[LAYERS // 2].round().astype(np.uint8), np.full((len(seen), 12), 255, np.uint8)
    for name, net in nets.items():
        forward, reverse = read_ink(layers, seen, name, net)
        np.savez_compressed(a.out / f"{folder.name}.{name}.npz", scan=grey, forward=forward, reverse=reverse, seen=seen)
        Image.fromarray(np.hstack([grey, bar, forward, bar, reverse])).save(a.out / f"{folder.name}.{name}.jpg", quality=88)
        print(
            f"{folder.name}  {name}  {seen.shape}  share above half: forward {(forward[seen] > 127).mean():.3f}, reverse {(reverse[seen] > 127).mean():.3f}  {time.time() - start:.0f} s",
            flush=True,
        )
