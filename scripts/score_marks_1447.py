"""Score the readings of PHerc. 1447, sheet w058, against the hand marks.  python scripts/score_marks_1447.py

The method was fixed before the marks were opened: scores/1447_marks_method.md. Needs sheets/w058m.npz (prepare_marks_1447.py) and
sheet_pred/w058m.follow.npy (predict_sheet_follow.py w058m follow). Writes scores/1447_marks.json.
"""

import json
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates
from ink3d.data import RamCache
from ink3d.scrolls import PAIRS, volume_path
from ink3d.volume import DATA

MM = 1 / 8.64e-3  # pixels in a millimetre
s = np.load(DATA / "sheets" / "w058m.npz")
rc, y, N = s["rc"], s["label"] == 1, len(s["label"])
r0 = rc.min(0)
i, j = (rc - r0).T
shape = tuple(rc.max(0) - r0 + 1)


def plane(v, fill=0):
    a = np.full(shape, fill, np.float32 if np.asarray(v).dtype.kind == "f" else np.asarray(v).dtype)
    a[i, j] = v
    return a


# letters: strokes less than 0.25 mm apart; specks under 0.1 mm2 join the nearest letter; unmarked pixels go with their nearest letter
ink = plane(y, False)
near = distance_transform_edt(~ink) <= 0.125 * MM
g, _ = label(near, np.ones((3, 3)))
g = np.where(ink, g, 0)
size = np.bincount(g.ravel())
keep = [k for k in range(1, len(size)) if size[k] >= 0.1 * MM**2]
g = np.where(np.isin(g, keep), g, 0)
where = distance_transform_edt(g == 0, return_distances=False, return_indices=True)
letter = np.unique(g[tuple(where)][i, j], return_inverse=True)[1]
square = np.unique((rc // round(3 * MM)) @ [10000, 1], return_inverse=True)[1]

rng = np.random.default_rng(0)
readings = {"this method (3D, no sheet)": np.logaddexp.reduce(np.load(DATA / "sheet_pred" / "w058m.follow.npy").astype(np.float32), 1)}
for k, name in (("reader-v3", "reader-v3"), ("argus-v3", "argus-v3"), ("reader-v4", "reader-v4"), ("ink9um", "ink_9um"), ("v8in", "v8-in"), ("loo_w058", "v8-in tuned on w060 and w062")):
    readings[name] = s["pub_" + k] + rng.random(N) * 1e-3  # 8-bit maps: ties broken at random
B = {k: np.searchsorted(np.quantile(v, np.linspace(0, 1, 2001)[1:-1]), v) for k, v in readings.items()}


def hist(b, group, y=y, use=slice(None)):
    H = np.zeros((2, group.max() + 1, 2000))
    np.add.at(H, (y[use].astype(int), group[use], b[use]), 1)
    return H


def auc(H):
    n, p = H
    return float((p * (np.cumsum(n) - n / 2)).sum() / max(p.sum() * n.sum(), 1))


def false_ink(H):  # share of the unmarked papyrus called ink when 80% of the marked ink is found
    n, p = (np.cumsum(h[::-1]) for h in H)
    return float(n[np.searchsorted(p, 0.8 * p[-1])] / n[-1])


def table(use=slice(None)):
    out, boot = {}, {}
    for unit, grp in (("letters", letter), ("3 mm squares", square)):
        T = grp.max() + 1
        draw = np.random.default_rng(1).multinomial(T, np.full(T, 1 / T), 2000)
        for k, b in B.items():
            H = hist(b, grp, use=use)
            A = np.array([[auc(h), false_ink(h)] for h in (np.einsum("t,ctb->cb", w, H) for w in draw) if h[1].sum() and h[0].sum()])
            boot[unit, k] = A
            o = out.setdefault(k, {"auc": round(auc(H.sum(1)), 4), "false_ink_at_80": round(false_ink(H.sum(1)), 4)})
            o[f"auc95, {unit}"] = np.percentile(A[:, 0], [2.5, 97.5]).round(3).tolist()
            o[f"false_ink95, {unit}"] = np.percentile(A[:, 1], [2.5, 97.5]).round(3).tolist()
    me = next(iter(B))
    for k in list(B)[1:]:
        for unit in ("letters", "3 mm squares"):
            d = boot[unit, me][:, 0] - boot[unit, k][:, 0]
            out[k][f"ours minus this, {unit}"] = [round(out[me]["auc"] - out[k]["auc"], 4), *np.percentile(d, [2.5, 97.5]).round(3).tolist()]
    return out


# brightness of the scan within 3 voxels of the sheet, averaged over 0.3 mm
vol = RamCache(volume_path("PHerc1447", PAIRS["PHerc1447"].coarse), 0, 2.0)
pos, nor, L = s["pos"], s["normal"], 96
box = np.floor(pos / L).astype(int)
order = np.lexsort(box.T)
cuts = np.flatnonzero(np.any(np.diff(box[order], axis=0), axis=1)) + 1
bright = np.zeros(N, np.float32)
for part in np.split(order, cuts):
    a = box[part[0]] * L - 6
    x = np.asarray(vol.read(a, a + L + 12), np.float32)
    bright[part] = np.mean([map_coordinates(x, (pos[part] + d * nor[part] - a).T, order=1, mode="nearest") for d in range(-3, 4)], 0)
m = plane(np.ones(N, np.float32))
soft = (gaussian_filter(plane(bright), 0.15 * MM) / np.maximum(gaussian_filter(m, 0.15 * MM), 1e-3))[i, j]
# The written rule was "below half the median". That can hardly happen: in the known hole of issue 3076 (mesh row 164, column 275) the
# brightness is 55, the median of the whole sheet is 99. So two other limits were added afterwards: 60% of 99, and halfway between the two.
AIR, SHEET = 55, 99
off = {"as_written, below 50": soft < 0.5 * np.median(soft), "added later, below 59": soft < 0.6 * SHEET, "added later, below 77": soft < (AIR + SHEET) / 2}

node = rc / 20
issue = ((node[:, 0] >= 30) & (node[:, 0] <= 139) | (node[:, 0] >= 110) & (node[:, 0] <= 219)) & (node[:, 1] >= 250) & (node[:, 1] <= 360)

control = {}
for mm in (3, 5):
    for ang in range(0, 360, 45):
        d = np.round(mm * MM * np.array([np.sin(np.radians(ang)), np.cos(np.radians(ang))])).astype(int)
        a, b = i + d[0], j + d[1]
        ok = (a >= 0) & (b >= 0) & (a < shape[0]) & (b < shape[1])
        ok[ok] = m[a[ok], b[ok]] > 0
        ys = np.zeros(N, bool)
        ys[ok] = ink[a[ok], b[ok]]
        zero = np.zeros(N, int)
        control[f"{mm} mm, {ang} degrees"] = {k: round(auc(hist(B[k], zero, ys, ok)[:, 0]), 3) for k in list(B)[:2]}
mean = {mm: {k: round(float(np.mean([v[k] for n, v in control.items() if n.startswith(f"{mm} mm")])), 3) for k in list(B)[:2]} for mm in (3, 5)}

L3 = np.load(DATA / "sheet_pred" / "w058m.follow.npy").astype(np.float32)
zero = np.zeros(N, int)
depth = [round(auc(hist(np.searchsorted(np.quantile(v, np.linspace(0, 1, 2001)[1:-1]), v), zero)[:, 0]), 3) for v in L3.T]
per = {int(k): [round(float((letter == k).sum() / MM**2), 1)] + [round(auc(hist(B[n], zero, use=letter == k)[:, 0]), 3) for n in list(B)[:2]] for k in range(letter.max() + 1)}
out = {
    "area_cm2": round(N / MM**2 / 100, 2),
    "marked_as_ink": round(float(y.mean()), 3),
    "letters": int(letter.max() + 1),
    "squares_3mm": int(square.max() + 1),
    "all": table(),
    "off_the_papyrus": {k: {"share": round(float(v.mean()), 4), "share_of_the_marked_ink": round(float(v[y].mean()), 4)} for k, v in off.items()}
    | {"in_the_stretches_of_issue_3076": round(float(issue.mean()), 4)},
    "control_marks_moved": {"mean": mean, "each": control},
    "auc_by_depth_from_-4_to_4_voxels": depth,
    "per_letter_cm2x100_ours_reader-v3": per,
    "correlation_ours_reader-v3": round(float(np.corrcoef(1 / (1 + np.exp(-readings["this method (3D, no sheet)"])), s["pub_reader-v3"])[0, 1]), 3),
}
out["on_the_papyrus_only"] = {k: table(~v) for k, v in off.items()}

# added afterwards: the marks are thick strokes and our map is smooth, so give the 2D map the same help
out["added_later_blurred_maps"] = {}
for um in (0, 50, 100, 150, 200, 300):
    row = {}
    for name in list(B)[:2]:
        v = readings[name] if name == "reader-v3" else 1 / (1 + np.exp(-readings[name]))
        w = um / 8.64
        v = (gaussian_filter(plane(v.astype(np.float32)), w) / np.maximum(gaussian_filter(m, w), 1e-3))[i, j] if um else v
        row[name] = round(auc(hist(np.searchsorted(np.quantile(v, np.linspace(0, 1, 2001)[1:-1]), v), zero)[:, 0]), 4)
    out["added_later_blurred_maps"][f"{um} um"] = row
json.dump(out, open("scores/1447_marks.json", "w"), indent=1)
for k, v in out["all"].items():
    print(f"{k:32s}", v)
for k in ("off_the_papyrus", "added_later_blurred_maps", "auc_by_depth_from_-4_to_4_voxels"):
    print(k, out[k])
for k, t in out["on_the_papyrus_only"].items():
    print("without", k, {n: v["auc"] for n, v in t.items()})
print("control", mean, "single shifts from", min(min(v.values()) for v in control.values()), "to", max(max(v.values()) for v in control.values()))
