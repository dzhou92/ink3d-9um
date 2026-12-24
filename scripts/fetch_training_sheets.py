"""Download every hand-labelled sheet that the organisers placed on a native 8-9 um scan, except PHerc. 0841 (the test)."""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from ink3d.volume import DATA
sys.path.insert(0, "scripts"); sys.argv = sys.argv[:1]
import fetch_sheets as f  # defines keys() and get()
R = [r for r in json.load(open(DATA / "labelled_segments.json")) if r[0] != "PHerc0841"]
WANT = re.compile(r"-on-[^/]*tifxyz/|/(inklabels|supervision)\.zarr/(zarr\.json|2/)")
ks = [k for r in R for d in ("mesh/2", "ink-labels/") for k in f.keys(f"{r[0]}/segments/{r[1]}/{d}") if WANT.search(k)]
with ThreadPoolExecutor(12) as ex: print(len(R), "sheets", len(ks), "files", round(sum(ex.map(f.get, ks)) / 1e6), "MB")
