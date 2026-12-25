"""Read crops of public scroll scans, keeping only the chunks that are needed on disk."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
DATA = Path(os.environ.get("INK3D_DATA", "data"))
_POOL = ThreadPoolExecutor(32)
_SESSION = requests.Session()
_SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=32, max_retries=4))


class Volume:
    """One level of a uint8 scan. Missing chunks are zero, as in the format.

    Reads the bucket's uncompressed zarr v2 scans, and its zarr v3 scans packed with the organisers' vc-delta3d (pip install vc-delta3d).
    """

    def __init__(self, path: str, level: int = 0):
        self.url = f"{BUCKET}/{path}/{level}"
        self.dir = DATA / "chunks" / path / str(level)
        self.index = None
        meta = _SESSION.get(self.url + "/.zarray", timeout=60)
        if meta.status_code == 404:
            return self._packed(_SESSION.get(self.url + "/zarr.json", timeout=60))
        meta.raise_for_status()
        meta = meta.json()
        if meta["compressor"] is not None or meta["dtype"] != "|u1" or meta["dimension_separator"] != "/":
            raise ValueError(f"unsupported zarr layout: {meta}")
        self.shape = tuple(meta["shape"])
        self.chunk = tuple(meta["chunks"])

    def _packed(self, meta):
        meta.raise_for_status()
        meta = meta.json()
        c = meta["codecs"][0]["configuration"] if meta["codecs"][0]["name"] == "sharding_indexed" else {}
        if (
            meta["data_type"] != "uint8"
            or [k["name"] for k in c.get("codecs", [])] != ["bytes", "vc-delta3d"]
            or c.get("index_location", "end") != "end"
        ):
            raise ValueError(f"unsupported zarr layout: {meta}")
        self.shape, self.chunk, self.index = tuple(meta["shape"]), tuple(c["chunk_shape"]), {}
        self.per = tuple(
            a // b for a, b in zip(meta["chunk_grid"]["configuration"]["chunk_shape"], self.chunk)
        )  # small chunks in one file
        self.tail = 16 * int(np.prod(self.per)) + 4  # the list of small chunks at the end of a file, and its checksum

    def _part(self, name, span):
        for wait in (2, 5, 15, 30, 60, 120, 240, None):
            try:
                r = _SESSION.get(f"{self.url}/c/{name}", headers={"Range": f"bytes={span}"}, timeout=120)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                return r.content
            except requests.exceptions.RequestException:
                if wait is None:
                    raise
                time.sleep(wait)

    def _unpack(self, c):
        """One small chunk of a packed scan."""
        from vc_delta3d import decompress

        file, inner = zip(*(divmod(a, n) for a, n in zip(c, self.per)))
        name = "/".join(map(str, file))
        if name not in self.index:
            t = self._part(name, f"-{self.tail}")
            if t is not None and len(t) != self.tail:
                raise ValueError(f"{name}: list of chunks is {len(t)} bytes, not {self.tail}")
            self.index[name] = None if t is None else np.frombuffer(t[:-4], "<u8").reshape(*self.per, 2)
        if self.index[name] is None:
            return np.zeros((0,), np.uint8)
        start, size = (int(v) for v in self.index[name][inner])
        if start == 2**64 - 1:
            return np.zeros((0,), np.uint8)
        return np.frombuffer(
            decompress(self._part(name, f"{start}-{start + size - 1}"), int(np.prod(self.chunk))), np.uint8
        ).reshape(self.chunk)

    def _load(self, c):
        f = self.dir / f"{c[0]}_{c[1]}_{c[2]}.npy"
        if f.exists():
            for wait in (0.05, 0.2, 1, 5, None):
                try:
                    return np.load(f)
                except PermissionError:  # on Windows: another program is just saving this chunk
                    if wait is None:
                        raise
                    time.sleep(wait)
        if self.index is not None:
            return self._keep(f, self._unpack(c))
        for wait in (2, 5, 15, 30, 60, 120, 240, None):  # ride out a dropped connection, then give up loudly
            try:
                r = _SESSION.get(f"{self.url}/{c[0]}/{c[1]}/{c[2]}", timeout=120)
                break
            except requests.exceptions.RequestException:
                if wait is None:
                    raise
                time.sleep(wait)
        if r.status_code == 404:
            a = np.zeros((0,), np.uint8)
        else:
            r.raise_for_status()  # a failed download must never pass for empty papyrus
            a = np.frombuffer(r.content, np.uint8).reshape(self.chunk)
        return self._keep(f, a)

    def _keep(self, f, a):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.{id(a)}.tmp.npy")
        np.save(tmp, a)
        try:
            os.replace(tmp, f)
        except PermissionError:  # on Windows: another thread has just saved the same chunk and is reading it
            tmp.unlink(missing_ok=True)
        return a

    def read(self, lo, hi):
        """Voxels [lo, hi) in z, y, x. Anything outside the scan is zero."""
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        out = np.zeros(hi - lo, np.uint8)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (a >= b).any():
            return out
        c = np.asarray(self.chunk)
        ids = [
            (z, y, x)
            for z in range(a[0] // c[0], (b[0] - 1) // c[0] + 1)
            for y in range(a[1] // c[1], (b[1] - 1) // c[1] + 1)
            for x in range(a[2] // c[2], (b[2] - 1) // c[2] + 1)
        ]
        for i, block in zip(ids, _POOL.map(self._load, ids)):
            if not block.size:
                continue
            o = np.asarray(i) * c
            s, e = np.maximum(a, o), np.minimum(b, o + c)
            out[tuple(slice(*p) for p in zip(s - lo, e - lo))] = block[tuple(slice(*p) for p in zip(s - o, e - o))]
        return out
