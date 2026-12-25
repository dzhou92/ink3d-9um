"""Side-by-side reading of one sheet.  python scripts/picture_sheet.py SHEET OUT.png NAME=Title [NAME=Title ...]"""

import re, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ink3d.volume import DATA, Volume
from ink3d.scrolls import PAIRS, volume_path
from scipy.ndimage import map_coordinates

sheet, dst = sys.argv[1:3]
items = [a.split("=", 1) for a in sys.argv[3:]]
s = np.load(DATA / "sheets" / f"{sheet}.npz")
rc = s["rc"]
lo = rc.min(0)
shape = rc.max(0) - lo + 1
S = 3


def grid(v):
    m = np.full(shape, np.nan, np.float32)
    m[tuple((rc - lo).T)] = v
    h, w = shape // S
    q = m[: h * S, : w * S].reshape(h, S, w, S)
    import warnings

    warnings.simplefilter("ignore")
    return np.nanmean(q, (1, 3))


def paint(m, a, b):
    return np.where(np.isnan(m), 24, np.clip((m - a) / (b - a), 0, 1) * 215 + 40).astype(np.uint8)


vol = Volume(volume_path(str(s["scroll"]), PAIRS[str(s["scroll"])].coarse), 0)
p = np.round(s["pos"]).astype(np.int64)
ct = np.zeros(len(p), np.float32)
c = p // 128
key = np.unique((c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2], return_inverse=True)
o = np.argsort(key[1], kind="stable")
e = np.searchsorted(key[1][o], np.arange(len(key[0]) + 1))
for i, k in enumerate(key[0]):
    j = o[e[i] : e[i + 1]]
    b = np.array([k >> 40, (k >> 20) & 0xFFFFF, k & 0xFFFFF]) * 128
    ct[j] = vol.read(b, b + 128)[tuple((p[j] - b).T)]
um = float(re.search(r"-([\d.]+)um", vol.url).group(1))
g = grid(ct)
tiles = [(f"{um:.1f} µm scan on the sheet", paint(g, *np.nanpercentile(g, [2, 98])))]
for n, title in items:  # one display rule for every model: 50th to 99th percentile of its own map
    m = grid(
        s[n].astype(np.float32)
        if n.startswith("pub_")
        else np.logaddexp.reduce(np.load(DATA / "sheet_pred" / f"{sheet}.{n}.npy").astype(np.float32), 1)
    )
    tiles.append((title, paint(m, *np.nanpercentile(m, [50, 99]))))
if (s["label"] >= 0).any():
    tiles.append(("Hand-marked ink (organisers)", paint(grid((s["label"] == 1).astype(np.float32)), 0, 1)))
h, w = tiles[0][1].shape
H = 54
f = ImageFont.truetype("arial.ttf", 26)
im = Image.new("L", (len(tiles) * (w + 12) - 12, h + H), 255)
d = ImageDraw.Draw(im)
for i, (t, a) in enumerate(tiles):
    im.paste(Image.fromarray(a), (i * (w + 12), H))
    d.text((i * (w + 12) + 6, 12), t, 0, font=f)
px = 10000 / (um * S)
d.line((10, H + h - 16, 10 + px / 2, H + h - 16), 255, 5)
d.text((14, H + h - 50), "0.5 cm", 255, font=f)
im.save(dst)
print(dst, im.size)
