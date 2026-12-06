"""Keep a layout's weight bytes warm in the host page cache (so a reload reads RAM, not NVMe), or drop them.

    python -m merlin.serving.ergo.weights.pagecache status /scratch/models/ergo/shards-v1-c32
    python -m merlin.serving.ergo.weights.pagecache warm   /scratch/models/ergo/shards-v1-c32 [--workers 32]
    python -m merlin.serving.ergo.weights.pagecache drop   /scratch/models/ergo/shards-v1-c32

Works on exactly the byte ranges the layout's ranks read (from shards.json): the expert files of fp8-row-kn, the
expert-norm rows of its layer files, and the pool files. Unprivileged: posix_fadvise(DONTNEED) / plain reads;
`status` uses util-linux `fincore` (whole files).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor


def layout_ranges(shard_dir: str) -> dict[str, list[tuple[int, int]]]:
    """{absolute path: merged [(offset, end)]} over every rank's entries."""
    meta = json.load(open(os.path.join(shard_dir, "shards.json")))
    rs: dict[str, list] = {}
    for r in meta["ranks"].values():
        for e in r["entries"]:
            p = os.path.normpath(os.path.join(shard_dir, e[1]))
            rs.setdefault(p, []).append((e[2], e[2] + e[3]))
    out = {}
    for p, v in rs.items():
        v.sort()
        m = [list(v[0])]
        for a, b in v[1:]:
            if a <= m[-1][1]:
                m[-1][1] = max(m[-1][1], b)
            else:
                m.append([a, b])
        out[p] = [tuple(x) for x in m]
    return out


def total_bytes(ranges) -> int:
    return sum(b - a for v in ranges.values() for a, b in v)


def drop(ranges) -> None:
    for p, v in ranges.items():
        fd = os.open(p, os.O_RDONLY)
        try:
            for a, b in v:
                os.posix_fadvise(fd, a, b - a, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _read_range(args):
    p, a, b = args
    buf = bytearray(1 << 24)
    mv = memoryview(buf)
    fd = os.open(p, os.O_RDONLY)
    try:
        off = a
        while off < b:
            n = os.preadv(fd, [mv[:min(len(buf), b - off)]], off)
            if n <= 0:
                break
            off += n
    finally:
        os.close(fd)
    return b - a


def warm(ranges, workers: int = 32, chunk: int = 1 << 30) -> dict:
    jobs = []
    for p, v in ranges.items():
        for a, b in v:
            for s in range(a, b, chunk):
                jobs.append((p, s, min(b, s + chunk)))
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(_read_range, jobs))
    dt = time.time() - t0
    return {"bytes": n, "seconds": dt, "gbps": n / dt / 1e9}


def resident_bytes(paths) -> int:
    """Page-cache resident bytes of whole files (fincore)."""
    tot = 0
    paths = list(paths)
    for i in range(0, len(paths), 200):
        out = subprocess.run(["fincore", "--bytes", "--raw", "--noheadings", "-o", "RES", *paths[i:i + 200]],
                             capture_output=True, text=True).stdout.split()
        tot += sum(int(x) for x in out)
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "warm", "drop"])
    ap.add_argument("shard_dir")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    rg = layout_ranges(a.shard_dir)
    rec = {"files": len(rg), "layout_bytes": total_bytes(rg)}
    if a.cmd == "warm":
        rec["warm"] = warm(rg, a.workers)
    elif a.cmd == "drop":
        drop(rg)
    rec["resident_whole_files"] = resident_bytes(rg)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
