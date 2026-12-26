"""figures/marks_1447_w058.png: the hand marks on w058, this method and reader-v3, side by side.  python scripts/picture_marks_1447.py"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ink3d.volume import DATA

s = np.load(DATA / "sheets" / "w058m.npz")
i, j = (s["rc"] - s["rc"].min(0)).T
H, W = i.max() + 1, j.max() + 1
ours = 1 / (1 + np.exp(-np.logaddexp.reduce(np.load(DATA / "sheet_pred" / "w058m.follow.npy").astype(np.float32), 1)))
rank = lambda v: np.searchsorted(np.sort(v[::50]), v) / len(v[::50])  # both maps on the same scale: rank among all pixels
panels = [
    ("Hand marks by Youssef Nader (CC BY-NC 4.0)", s["label"].astype(float)),
    ("This method, 3D: AUC 0.864", np.clip(rank(ours) * 2 - 1, 0, 1) ** 2),
    ("reader-v3 on the traced sheet: AUC 0.855", np.clip(rank(s["pub_reader-v3"].astype(np.float32)) * 2 - 1, 0, 1) ** 2),
]
w = 1500
h = round(H * w / W)
try:
    font = ImageFont.truetype("arial.ttf", 30)
except OSError:
    font = ImageFont.load_default(30)
out = Image.new("RGB", (w, 3 * (h + 50) + 40), "white")
d = ImageDraw.Draw(out)
for k, (name, v) in enumerate(panels):
    a = np.full((H, W), 225, np.uint8)
    a[i, j] = (255 * (1 - v)).round()
    y = k * (h + 50)
    d.text((8, y + 8), name, "black", font)
    out.paste(Image.fromarray(a).resize((w, h), Image.LANCZOS), (0, y + 48))
cm = 10 / 8.64e-3 * w / W
d.line((w - cm - 10, out.height - 16, w - 10, out.height - 16), "black", 6)
d.text((w - cm - 100, out.height - 38), "1 cm", "black", font)
out.save("figures/marks_1447_w058.png", optimize=True)
print(out.size)
