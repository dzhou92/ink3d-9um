"""List every sheet in the open data, its published readings and meshes, and which ones have hand labels."""
import json, re
from concurrent.futures import ThreadPoolExecutor
import requests
from ink3d.volume import BUCKET, DATA
S = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))["samples"]
def ls(p, **k): return requests.get(BUCKET, params={"list-type": 2, "prefix": p, "max-keys": 1000, **k}, timeout=60).text
def one(a):
    b = "{}/segments/{}/".format(*a); keys = lambda t: re.findall(r"<Key>([^<]*)</Key>", t); subs = re.findall(r"<CommonPrefixes><Prefix>([^<]*)", ls(b, delimiter="/"))
    det, mesh = keys(ls(b + "ink-detection/P")), keys(ls(b + "mesh/2")); lab = re.findall(r"<CommonPrefixes><Prefix>([^<]*)", ls(b + "ink-labels/", delimiter="/")) if b + "ink-labels/" in subs else []
    return *a, [k.split("/")[-1] for k in det], sorted({k.split("/")[-2] for k in mesh}), [k.split("/")[-2] for k in lab]
with ThreadPoolExecutor(24) as ex: R = list(ex.map(one, [(s, v["long_id"]) for s in S for v in S[s].get("segments", {}).values()]))
json.dump([r[:4] for r in R], open(DATA / "all_segments.json", "w")); L = [(r[0], r[1], r[4]) for r in R if r[4]]; json.dump(L, open(DATA / "labelled_segments.json", "w"))
print(len(R), "sheets,", len(L), "with hand labels")
