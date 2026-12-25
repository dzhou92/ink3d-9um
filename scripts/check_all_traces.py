"""Check every published sheet on the 8-10 um scans of the open data bucket.   python scripts/check_all_traces.py OUT.csv [--points 40] [--only PHerc1447]

Same measure as check_trace.py. Nothing is kept on disk except the table. Can be stopped and started again.
"""

import argparse, csv, io, re, threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests, tifffile
from ink3d.trace import HALF, angles, summary, surface
from ink3d.volume import BUCKET

a = argparse.ArgumentParser()
a.add_argument("out", type=Path)
a.add_argument("--points", type=int, default=40)
a.add_argument("--only")
a = a.parse_args()
web = requests.Session()
web.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64, max_retries=5))


def get(key, missing_ok=False):
    r = web.get(f"{BUCKET}/{key}", timeout=180)
    if missing_ok and r.status_code == 404:
        return None
    r.raise_for_status()
    return r.content


def ls(prefix, folders=False):
    out, more = [], None
    while True:
        r = web.get(
            BUCKET,
            params={
                k: v
                for k, v in {
                    "list-type": 2,
                    "prefix": prefix,
                    "delimiter": "/" if folders else None,
                    "continuation-token": more,
                }.items()
                if v
            },
            timeout=60,
        )
        r.raise_for_status()
        out += re.findall(r"<CommonPrefixes><Prefix>([^<]*)<" if folders else r"<Key>([^<]*)<", r.text)
        more = re.search(r"<NextContinuationToken>([^<]*)<", r.text)
        more = more and more.group(1).replace("&amp;", "&")
        if not more:
            return out


class Scan:
    """Reads small cubes. Keeps the last chunks in memory only."""

    def __init__(self, path):
        m = web.get(f"{BUCKET}/{path}/0/.zarray", timeout=60).json()
        assert m["compressor"] is None and m["dtype"] == "|u1" and m["dimension_separator"] == "/", m
        self.path, self.shape, self.c, self.kept, self.lock = (
            path,
            m["shape"],
            np.array(m["chunks"]),
            OrderedDict(),
            threading.Lock(),
        )

    def chunk(self, i):
        with self.lock:
            if i in self.kept:
                return self.kept[i]
        b = get(f"{self.path}/0/{i[0]}/{i[1]}/{i[2]}", missing_ok=True)
        b = np.zeros(self.c, np.uint8) if b is None else np.frombuffer(b, np.uint8).reshape(self.c)
        with self.lock:
            self.kept[i] = b
            while len(self.kept) > 400:
                self.kept.popitem(last=False)
        return b

    def read(self, lo, hi):
        x = np.zeros(hi - lo, np.uint8)
        for i in np.ndindex(*((hi - 1) // self.c - lo // self.c + 1)):
            i = i + lo // self.c
            o = i * self.c
            s, e = np.maximum(lo, o), np.minimum(hi, o + self.c)
            x[tuple(slice(*q) for q in zip(s - lo, e - lo))] = self.chunk(tuple(int(q) for q in i))[
                tuple(slice(*q) for q in zip(s - o, e - o))
            ]
        return x


done = {(r["scan"], r["sheet"]) for r in csv.DictReader(open(a.out, encoding="utf-8"))} if a.out.exists() else set()
f = open(a.out, "a", newline="", encoding="utf-8")
w = csv.DictWriter(f, ["scroll", "scan", "sheet", "points", "middle_angle", "within_20_degrees", "over_45_degrees", "verdict"])
if not done:
    w.writeheader()
for scroll in [s for s in ls("", True) if s.startswith("PHerc") and (not a.only or s == a.only + "/")]:
    scans = {
        v.split("/")[-2][:14]: v.strip("/")
        for v in ls(scroll + "volumes/", True)
        if v.endswith("-masked.zarr/") and "pag" not in v and 7 < float(re.search(r"-([\d.]+)um", v).group(1)) < 10
    }
    if not scans:
        continue
    for seg in ls(scroll + "segments/", True):
        name = seg.split("/")[-2]
        xs = [k for k in ls(seg + "mesh/") if k.endswith("/x.tif") and "intermediate" not in k and "-t2" not in k]
        for scan, path in scans.items():
            x = next((k for k in xs if f"-on-{scan}" in k), None)
            if x is None or (scan, name) in done:
                continue
            try:
                v = Scan(path)
                p, n = surface(*(tifffile.imread(io.BytesIO(get(x[:-5] + c + ".tif"))) for c in "zyx"))
                keep = ((p > HALF) & (p < np.array(v.shape) - HALF)).all(1)
                p, n = p[keep], n[keep]
                i = np.random.default_rng(0).choice(len(p), min(a.points, len(p)), False)
                with ThreadPoolExecutor(20) as ex:
                    ang = np.array(list(ex.map(lambda j: angles(v.read, p[[j]], n[[j]])[0], i)))
                r = summary(ang)
            except Exception as e:
                r = {"verdict": f"not checked: {type(e).__name__}"}
            w.writerow({"scroll": scroll.strip("/"), "scan": scan, "sheet": name, **r})
            f.flush()
            print(scroll, name, r, flush=True)
