"""Place a labelled sheet in the coarse scan and save the pixels to score.  python scripts/prepare_sheet.py PHerc0841 s841/w00"""
import sys, time
import numpy as np
from scipy.ndimage import binary_dilation
from ink3d.volume import DATA
from ink3d.surface import Sheet
t = time.time(); s = Sheet(sys.argv[1], sys.argv[2]); name = sys.argv[2].replace("/", "_")
use = s.ok & (s.label >= 0)
rec = s.align(use)
print(name, "map", use.shape, "labelled pixels", int(use.sum()), "ink share", round(float((s.label[use] == 1).mean()), 3), "tiles", len(rec))
print("correlation median %.3f min %.3f; shift range" % (np.median(rec[:, 5]), rec[:, 5].min()), rec[:, 2:5].min(0), rec[:, 2:5].max(0), "sec", round(time.time() - t))
r, c = np.nonzero(use); (DATA / "sheets").mkdir(exist_ok=True)
np.savez(DATA / "sheets" / f"{name}.npz", scroll=sys.argv[1], shape=use.shape, rc=np.stack([r, c], 1).astype(np.int32), pos=s.pos[use], normal=s.normal[use], label=s.label[use], rec=rec)
