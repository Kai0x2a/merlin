#!/usr/bin/env python3
"""Inspect an Ergo safetensors checkpoint (MXFP4 as published, or a converted fp8-* directory).

Reads only the index + each shard's JSON header (no tensor data unless --check-mxfp4), and prints:
  * every tensor-name pattern (layer index -> N) with dtype, shape, count, bytes, and which layers have it;
  * per-dtype byte totals; the layer pattern implied by config.json (global vs sliding layers, dense layer);
  * with --check-mxfp4: E8M0 scale histogram range / NaN count of one layer and the E2M1 code histogram of one expert.
With --list prints every tensor (name, dtype, shape, file).

  python tools/inspect_weights.py /scratch/models/ergo/mxfp4 [--list] [--check-mxfp4 LAYER] [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import struct

DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I32": 4, "I64": 8}


def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def load_all_headers(model: str) -> dict[str, dict]:
    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for fn in sorted(set(idx.values())):
        for k, v in read_header(os.path.join(model, fn)).items():
            if k != "__metadata__":
                out[k] = dict(v, file=fn)
    missing = set(idx) - set(out)
    assert not missing, f"index names missing from headers: {sorted(missing)[:5]}"
    return out


def layer_pattern(cfg: dict) -> dict:
    n = cfg["num_hidden_layers"]
    every = cfg["global_attention_every_n_layers"]
    # transformers ErgoConfig: sliding if (i + 1) % every else full (global, NoPE)
    glob = [i for i in range(n) if (i + 1) % every == 0]
    dense = list(range(cfg.get("num_dense_blocks", 0)))
    return {"global_layers": glob, "sliding_layers": [i for i in range(n) if i not in glob], "dense_layers": dense,
            "window": cfg["local_attention_window"]}


def summarize(hdrs: dict) -> list[dict]:
    pats = collections.OrderedDict()
    for k, v in sorted(hdrs.items(), key=lambda kv: (_layer_of(kv[0]), kv[0])):
        p = re.sub(r"^layers\.\d+\.", "layers.N.", k)
        nb = DTYPE_BYTES[v["dtype"]]
        for d in v["shape"]:
            nb *= d
        e = pats.setdefault((p, v["dtype"], tuple(v["shape"])), {"pattern": p, "dtype": v["dtype"],
                                                                  "shape": v["shape"], "count": 0, "bytes": 0,
                                                                  "layers": []})
        e["count"] += 1
        e["bytes"] += nb
        if _layer_of(k) >= 0:
            e["layers"].append(_layer_of(k))
    return list(pats.values())


def _layer_of(name: str) -> int:
    m = re.match(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def _ranges(xs: list[int]) -> str:
    if not xs:
        return "-"
    xs = sorted(xs)
    out, s, p = [], xs[0], xs[0]
    for x in xs[1:] + [None]:
        if x is not None and x == p + 1:
            p = x
            continue
        out.append(f"{s}" if s == p else f"{s}-{p}")
        if x is not None:
            s = p = x
    return ",".join(out)


def check_mxfp4(model: str, hdrs: dict, layer: int) -> None:
    import torch
    from safetensors import safe_open

    for proj in ("up_proj", "down_proj"):
        name = f"layers.{layer}.feed_forward.{proj}"
        with safe_open(os.path.join(model, hdrs[name + "_scale"]["file"]), "pt") as f:
            s = f.get_tensor(name + "_scale")
        h = torch.bincount(s.flatten().long(), minlength=256)
        nzh = h.nonzero().flatten()
        with safe_open(os.path.join(model, hdrs[name]["file"]), "pt") as f:
            b = f.get_slice(name)[0:1]
        codes = torch.stack((b & 0xF, b >> 4), -1).flatten().long()
        print(f"{name}: E8M0 range [{int(nzh.min())}, {int(nzh.max())}] (2^{int(nzh.min()) - 127}..2^{int(nzh.max()) - 127}),"
              f" NaN(255) {int(h[255])}; expert 0 E2M1 code histogram {torch.bincount(codes, minlength=16).tolist()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default=os.environ.get("ERGO_MODEL_DIR", "/scratch/models/ergo/mxfp4"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check-mxfp4", type=int, default=None, metavar="LAYER")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    hdrs = load_all_headers(a.model)
    pats = summarize(hdrs)
    if a.list:
        for k in sorted(hdrs, key=lambda k: (_layer_of(k), k)):
            print(f"{k}\t{hdrs[k]['dtype']}\t{hdrs[k]['shape']}\t{hdrs[k]['file']}")
    print("| tensor | dtype | shape | count | GB | layers |\n|---|---|---|---|---|---|")
    for p in pats:
        print(f"| `{p['pattern']}` | {p['dtype']} | {p['shape']} | {p['count']} | {p['bytes'] / 1e9:.2f} | "
              f"{_ranges(p['layers'])} |")
    tot = collections.Counter()
    for p in pats:
        tot[p["dtype"]] += p["bytes"]
    print("\nbytes by dtype: " + ", ".join(f"{k} {v / 1e9:.1f} GB" for k, v in tot.most_common()) +
          f"; total {sum(tot.values()) / 1e9:.1f} GB, {len(hdrs)} tensors")
    cfgp = os.path.join(a.model, "config.json")
    if os.path.exists(cfgp):
        lp = layer_pattern(json.load(open(cfgp)))
        print(f"global (full, NoPE) layers: {_ranges(lp['global_layers'])} ({len(lp['global_layers'])}); "
              f"sliding (window {lp['window']}, RoPE): {len(lp['sliding_layers'])}; dense FFN layers: {lp['dense_layers']}")
    if a.check_mxfp4 is not None:
        check_mxfp4(a.model, hdrs, a.check_mxfp4)
    if a.json:
        json.dump({"patterns": pats, "tensors": hdrs}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
