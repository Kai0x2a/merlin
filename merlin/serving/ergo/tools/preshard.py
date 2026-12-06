#!/usr/bin/env python3
"""Offline pre-shard of the FP8 checkpoint for a LayoutConfig (see ergo/weights/shard.py for the file format).

Deterministic (fixed tensor order, no timestamps). Experts are not copied (entries point into the fp8 dir); the
other shards live in a shared pool (`--pool`) named by content (common, attn-tpT-of-N, dense-rI-of-N, lm-rI-of-N),
so layouts reuse each other's files (and their page cache). A layout dir holds only shards.json.

  python tools/preshard.py --layout c32-v0 [--fp8 /scratch/models/ergo/fp8-row-kn] [--out DIR] [--workers 16]

`--layout` takes a preset name of ergo.neuron.engine.layout, a JSON path, or `c32-v0` (DESIGN "Layout decision (v0)":
attn TP8 (x CP8 global / DP8 local: same weights), EP64, dense/shared TP64, lm_head over 64).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))


def get_layout(name: str):
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig, get

    if name == "c32-v0":
        return LayoutConfig(name="c32-v0", replicas=1, attn_tp=8, attn_cp=8, attn_dp=1, moe_ep=64, moe_tp=1,
                            dense_tp=64, lm_tp=64, notes="DESIGN v0: TP8 x CP8 (global) / DP8 (local), EP64, TP64 "
                                                         "shared/dense, lm over 64")
    return get(name)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def _save(tensors, path):
    from safetensors.torch import save_file

    save_file(tensors, path + ".tmp", metadata={"format": "pt"})
    os.replace(path + ".tmp", path)
    return {"file": os.path.basename(path), "bytes": os.path.getsize(path), "sha256": _sha(path)}


def task(args):
    kind, fp8, pool, layout_d, items = args  # items: [(file name, arg)]
    import torch

    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.weights import shard as S
    from merlin.serving.ergo.weights.checkpoint import Checkpoint

    torch.set_num_threads(8)
    lay = LayoutConfig.from_dict(layout_d)
    src = Checkpoint(fp8)
    t0 = time.time()
    if kind == "common":
        res = [_save(S.build_common(src), os.path.join(pool, items[0][0]))]
    elif kind == "attn":
        res = [_save(S.build_attn(src, items[0][1], lay.attn_tp), os.path.join(pool, items[0][0]))]
    else:
        build = S.build_dense if kind == "dense" else S.build_lm
        per = build(src, [x[1] for x in items], lay.dense_tp if kind == "dense" else lay.lm_tp)
        res = [_save(per[arg], os.path.join(pool, fn)) for fn, arg in items]
    return {"kind": kind, "files": res, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="c32-v0")
    ap.add_argument("--fp8", default="/scratch/models/ergo/fp8-row-kn")
    ap.add_argument("--pool", default="/scratch/models/ergo/shard-pool",
                    help="shared, content-named shard files: layouts reuse what another layout already wrote")
    ap.add_argument("--out", default=None, help="layout dir (holds only shards.json)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from merlin.serving.ergo.weights import shard as S

    lay = get_layout(a.layout)
    out = a.out or f"/scratch/models/ergo/shards-{lay.name}"
    os.makedirs(out, exist_ok=True)
    os.makedirs(a.pool, exist_ok=True)
    variant = json.load(open(os.path.join(a.fp8, "fp8_manifest.json")))["variant"]
    pm = os.path.join(a.pool, "pool.json")
    pool = json.load(open(pm)) if os.path.exists(pm) else {"fp8_dir": os.path.abspath(a.fp8), "variant": variant,
                                                            "files": {}}
    if pool["variant"] != variant or pool["fp8_dir"] != os.path.abspath(a.fp8):
        raise SystemExit(f"pool {a.pool} was built from another checkpoint: {pool['fp8_dir']} {pool['variant']}")
    W = lay.world
    t0 = time.time()
    need = [x for x in S.pool_files(lay)
            if not (x[1] in pool["files"] and os.path.exists(os.path.join(a.pool, x[1]))
                    and os.path.getsize(os.path.join(a.pool, x[1])) == pool["files"][x[1]]["bytes"])]
    reused = len(S.pool_files(lay)) - len(need)
    tasks = []
    for kind in ("common", "attn"):
        tasks += [(kind, a.fp8, a.pool, lay.to_dict(), [(fn, arg)]) for k, fn, arg in need if k == kind]
    for kind in ("dense", "lm"):
        items = [(fn, arg) for k, fn, arg in need if k == kind]
        tasks += [(kind, a.fp8, a.pool, lay.to_dict(), items[s:s + 8]) for s in range(0, len(items), 8)]
    written = []
    if tasks:
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(task, tasks):
                written += r["files"]
                print(f"{time.time() - t0:7.1f}s {r['kind']} {[f['file'] for f in r['files']][:2]}...", flush=True)
    for f in written:
        pool["files"][f["file"]] = f
    with open(pm + ".tmp", "w") as f:
        json.dump(pool, f, indent=1)
    os.replace(pm + ".tmp", pm)
    ranks = {}
    for r in range(W):
        ents = S.rank_entries(lay, r, out, a.fp8, a.pool)
        ep, mtp = lay.moe_coords(r)
        el = 256 // lay.moe_ep
        ranks[str(r)] = {"entries": [e.to_json() for e in ents], "hbm_bytes": S.hbm_by_part(ents),
                         "attn_coords": lay.attn_coords(r), "moe_coords": [ep, mtp], "experts": [ep * el, (ep + 1) * el],
                         "expert_intermediate": [mtp * 4096 // lay.moe_tp, (mtp + 1) * 4096 // lay.moe_tp]}
    files = sorted({e[1] for v in ranks.values() for e in v["entries"]})
    meta = {"layout": lay.to_dict(), "fp8_dir": os.path.relpath(a.fp8, out), "pool_dir": os.path.relpath(a.pool, out),
            "fp8_variant": variant,
            "embedding": {"where": "host", "file": os.path.relpath(os.path.join(a.fp8, "globals.safetensors"), out),
                          "tensor": "tok_embeddings.weight", "dtype": "F32"},
            "files": files, "ranks": ranks, "seconds": time.time() - t0}
    with open(os.path.join(out, "shards.json.tmp"), "w") as f:
        json.dump(meta, f)
    os.replace(os.path.join(out, "shards.json.tmp"), os.path.join(out, "shards.json"))
    h = ranks["0"]["hbm_bytes"]
    print(json.dumps({"out": out, "seconds": round(time.time() - t0, 1), "pool_files_reused": reused,
                      "pool_files_written": len(written), "written_GB": round(sum(f["bytes"] for f in written) / 1e9, 2),
                      "rank0_hbm_GB": {k: round(v / 1e9, 3) for k, v in h.items()}}))


if __name__ == "__main__":
    main()
