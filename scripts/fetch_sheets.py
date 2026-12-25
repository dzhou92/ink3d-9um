"""Download the labelled PHerc. 0841 sheets and the organisers' published readings of them (CC BY-NC 4.0)."""

import re
from concurrent.futures import ThreadPoolExecutor
import requests
from ink3d.volume import BUCKET, DATA

WANT = re.compile(
    r"/mesh/[^/]*-on-[^/]*tifxyz/|/ink-labels/.*/(inklabels|supervision|validation)\.zarr/|/ink-detection/[^/]*\.tif$"
)


def keys(prefix):
    token = ""
    while True:
        t = requests.get(
            BUCKET,
            params={"list-type": 2, "prefix": prefix, "delimiter": "", **({"continuation-token": token} if token else {})},
            timeout=60,
        ).text
        yield from re.findall(r"<Key>([^<]*)</Key>", t)
        token = (re.findall(r"<NextContinuationToken>([^<]*)<", t) or [""])[0]
        if not token:
            return


def get(k):
    f = DATA / "segments" / k.split("/segments/")[1]
    if f.exists():
        return 0
    r = requests.get(f"{BUCKET}/{k}", timeout=300)
    r.raise_for_status()
    f.parent.mkdir(parents=True, exist_ok=True)
    t = f.with_name(f.name + ".part")
    t.write_bytes(r.content)
    t.replace(f)
    return len(r.content)


SHEETS = ("20260220213127-w00", "20260221022814-auto_grown_20260220174252405", "20260220214732-auto_grown_20260220144552896")
todo = [
    k
    for s in SHEETS
    for d in ("mesh/2", "ink-labels/", "ink-detection/PHerc")
    for k in keys(f"PHerc0841/segments/{s}/{d}")
    if WANT.search(k)
]
with ThreadPoolExecutor(12) as ex:
    print(len(todo), "files", round(sum(ex.map(get, todo)) / 1e6), "MB")
