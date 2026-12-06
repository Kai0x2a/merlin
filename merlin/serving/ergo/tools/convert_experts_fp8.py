#!/usr/bin/env python3
"""Convert Ergo's MXFP4 routed experts to FP8 E4M3 + power-of-two scales; copy every other tensor unchanged.

Streaming and multi-process: one task per (layer, up_proj|down_proj) expert tensor, encoded 8 experts at a time,
plus one task per layer for the non-expert tensors and one for the global tensors. Deterministic: output bytes
depend only on the input and the variant (no timestamps; fixed tensor order). Every expert tensor is verified
against the exact MXFP4 dequant while it is written (error stats in the manifest).

Output directory (default /scratch/models/ergo/fp8-<gran>-<layout>):
  experts-LLL-up.safetensors / experts-LLL-down.safetensors
      layers.L.feed_forward.{up,down}_proj_fp8        F8_E4M3   nk: [256, N, K]   kn: [256, K, N]
      layers.L.feed_forward.{up,down}_proj_fp8_scale  F32 (or U8 e8m0)  see ergo/weights/mxfp4.py for shapes
  layer-LLL.safetensors   every non-expert tensor of layer L, original name, dtype and bytes (BF16 / F32)
  globals.safetensors     tok_embeddings.weight (F32), norm.weight (F32), output.weight (BF16)
  model.safetensors.index.json, config.json (quantization_config rewritten), tokenizer / template files,
  fp8_manifest.json (variant, source revision, per-tensor error stats, per-file sha256 + bytes, timing)

  python tools/convert_experts_fp8.py --gran row --layout nk [--layers 1-63] [--workers 24]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

EXPERT_SUFFIXES = ("feed_forward.up_proj", "feed_forward.up_proj_scale", "feed_forward.down_proj",
                   "feed_forward.down_proj_scale")
SMALL_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
               "chat_template.jinja", "LICENSE.md", "README.md")
CHUNK = 8


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _save(tensors: dict, path: str) -> dict:
    from safetensors.torch import save_file

    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata={"format": "pt"})
    os.replace(tmp, path)
    return {"file": os.path.basename(path), "bytes": os.path.getsize(path), "sha256": _sha256(path)}


def expert_task(args):
    model, out, L, proj, gran, layout, shift, scale_dtype, threads, verify, max_experts = args
    import torch
    from safetensors import safe_open

    from merlin.serving.ergo.weights import mxfp4 as M

    torch.set_num_threads(threads)
    t0 = time.time()
    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    name = f"layers.{L}.feed_forward.{proj}"
    with safe_open(os.path.join(model, idx[name + "_scale"]), "pt") as f:
        s_all = f.get_tensor(name + "_scale")
    E = min(s_all.shape[0], max_experts or s_all.shape[0])
    s_all = s_all[:E]
    w_parts, s_parts = [], []
    acc = {"sq_diff": 0.0, "sq_ref": 0.0, "max_abs": 0.0, "absmax": 0.0, "changed": 0, "flushed": 0, "nnz": 0,
           "numel": 0}
    with safe_open(os.path.join(model, idx[name]), "pt") as f:
        sl = f.get_slice(name)
        for e0 in range(0, E, CHUNK):
            b = sl[e0:e0 + CHUNK]
            s = s_all[e0:e0 + CHUNK]
            enc = M.encode_fp8(b, s, gran, shift=shift, layout=layout, scale_dtype=scale_dtype)
            w_parts.append(enc.w)
            s_parts.append(enc.scale)
            if verify:
                ref = M.dequant(b, s)
                dec = M.decode_fp8(enc)
                diff = dec - ref  # dec, ref exact fp32 values; `diff != 0` is an exact inequality test
                acc["sq_diff"] += float(diff.double().square().sum()) if bool(diff.any()) else 0.0
                acc["sq_ref"] += float(ref.square().sum(dtype=torch.float64))
                acc["max_abs"] = max(acc["max_abs"], float(diff.abs().max()))
                acc["absmax"] = max(acc["absmax"], float(ref.abs().max()))
                acc["changed"] += int((diff != 0).sum())
                acc["flushed"] += int(((dec == 0) & (ref != 0)).sum())
                acc["nnz"] += int((ref != 0).sum())
                acc["numel"] += ref.numel()
                del ref, dec, diff
    w = torch.cat(w_parts)
    sc = torch.cat(s_parts)
    del w_parts, s_parts
    t1 = time.time()
    short = proj.split("_")[0]
    fi = _save({f"{name}_fp8": w, f"{name}_fp8_scale": sc}, os.path.join(out, f"experts-{L:03d}-{short}.safetensors"))
    stats = None
    if verify:
        stats = {"rel_fro": (acc["sq_diff"] / acc["sq_ref"]) ** 0.5 if acc["sq_ref"] else 0.0,
                 "max_abs": acc["max_abs"], "max_abs_rel_to_absmax": acc["max_abs"] / max(acc["absmax"], 1e-300),
                 "frac_changed": acc["changed"] / max(acc["nnz"], 1), "frac_flushed": acc["flushed"] / max(acc["nnz"], 1),
                 "nnz": acc["nnz"], "numel": acc["numel"], "exact": acc["changed"] == 0}
    return {"kind": "experts", "layer": L, "proj": proj, "file": fi,
            "tensors": {f"{name}_fp8": {"dtype": "F8_E4M3", "shape": list(w.shape)},
                        f"{name}_fp8_scale": {"dtype": str(sc.dtype).replace("torch.", ""), "shape": list(sc.shape)}},
            "stats": stats, "seconds_encode": t1 - t0, "seconds_total": time.time() - t0}


def copy_task(args):
    model, out, names, fname = args
    import torch
    from safetensors import safe_open

    torch.set_num_threads(4)
    t0 = time.time()
    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    tensors = {}
    for n in sorted(names):
        with safe_open(os.path.join(model, idx[n]), "pt") as f:
            tensors[n] = f.get_tensor(n)
    fi = _save(tensors, os.path.join(out, fname))
    return {"kind": "copy", "file": fi, "tensors": {n: {"dtype": str(t.dtype).replace("torch.", ""),
                                                       "shape": list(t.shape)} for n, t in tensors.items()},
            "seconds_total": time.time() - t0}


def _parse_layers(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("ERGO_MODEL_DIR", "/scratch/models/ergo/mxfp4"))
    ap.add_argument("--out", default=None, help="default /scratch/models/ergo/fp8-<gran>-<layout>")
    ap.add_argument("--gran", default="row", choices=["b32", "b128", "b512", "row", "expert"])
    ap.add_argument("--layout", default="nk", choices=["nk", "kn"])
    ap.add_argument("--shift", type=int, default=5)
    ap.add_argument("--scale-dtype", default="f32", choices=["f32", "e8m0"])
    ap.add_argument("--layers", default=None, help="MoE layers to convert (default all); non-expert copy only with all")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--max-experts", type=int, default=None, help="smoke tests only: convert the first N experts")
    ap.add_argument("--experts-only", action="store_true", help="skip copying non-expert tensors / small files")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.model, "config.json")))
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    n_layers = cfg["num_hidden_layers"]
    moe_layers = [L for L in range(n_layers) if f"layers.{L}.feed_forward.up_proj" in idx]
    layers = _parse_layers(a.layers) if a.layers else moe_layers
    out = a.out or f"/scratch/models/ergo/fp8-{a.gran}-{a.layout}" + ("" if a.scale_dtype == "f32" else "-e8m0")
    os.makedirs(out, exist_ok=True)
    full = (a.layers is None) and not a.experts_only

    tasks = []
    for L in layers:
        for proj in ("up_proj", "down_proj"):
            tasks.append((expert_task, (a.model, out, L, proj, a.gran, a.layout, a.shift, a.scale_dtype, a.threads,
                                        not a.no_verify, a.max_experts)))
    if full:
        per_layer: dict[int, list[str]] = {}
        glob = []
        for n in idx:
            m = re.match(r"layers\.(\d+)\.(.*)", n)
            if m is None:
                glob.append(n)
            elif m.group(2) not in EXPERT_SUFFIXES:
                per_layer.setdefault(int(m.group(1)), []).append(n)
        tasks.append((copy_task, (a.model, out, glob, "globals.safetensors")))
        for L, names in sorted(per_layer.items()):
            tasks.append((copy_task, (a.model, out, names, f"layer-{L:03d}.safetensors")))

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fn, args) for fn, args in tasks]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result()
            results.append(r)
            st = r.get("stats") or {}
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:7.1f}s] {r['file']['file']} {r['file']['bytes'] / 1e9:.2f} GB"
                  + (f" rel_fro={st['rel_fro']:.3g} max_abs={st['max_abs']:.3g} changed={st['frac_changed']:.3g}"
                     if st else ""), flush=True)
    wall = time.time() - t0
    results.sort(key=lambda r: r["file"]["file"])

    try:
        commit = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    src_rev = ""
    ref_dir = os.path.join(a.model, ".cache", "huggingface", "download")
    if os.path.isdir(ref_dir):
        for fn in os.listdir(ref_dir):
            if fn == "config.json.metadata":
                src_rev = open(os.path.join(ref_dir, fn)).read().split()[0]
    variant = {"gran": a.gran, "layout": a.layout, "shift": a.shift, "scale_dtype": a.scale_dtype,
               "fp8_format": "e4m3 bytes (torch float8_e4m3fn) with |w| <= 6*2^shift: same bits in Trainium IEEE e4m3",
               "dequant": "w_fp8 * scale (scale broadcast per granularity), in the checkpoint's [N, K] orientation"}
    manifest_path = os.path.join(out, "fp8_manifest.json")
    old = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    if old and old.get("variant") != variant:
        raise SystemExit(f"{out} holds another variant: {old.get('variant')}")
    files = {r["file"]["file"]: r for r in old.get("files_detail", [])}
    files.update({r["file"]["file"]: r for r in results})
    manifest = {"source": {"repo": "Amazon-FMR/Ergo", "revision": src_rev or "746d7568105afa62f08e88f7632cef007897e1be",
                           "dir": a.model},
                "tool": {"script": "tools/convert_experts_fp8.py", "git_commit": commit},
                "variant": variant, "files_detail": [files[k] for k in sorted(files)],
                "last_run": {"seconds_wall": wall, "workers": a.workers, "threads": a.threads, "layers": layers,
                             "full": full}}
    stats = [r["stats"] for r in manifest["files_detail"] if r.get("stats")]
    if stats:
        manifest["summary"] = {"expert_tensors": len(stats), "all_exact": all(s["exact"] for s in stats),
                               "rel_fro_max": max(s["rel_fro"] for s in stats),
                               "max_abs_max": max(s["max_abs"] for s in stats),
                               "frac_changed_max": max(s["frac_changed"] for s in stats)}
    with open(manifest_path + ".tmp", "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(manifest_path + ".tmp", manifest_path)

    # index over everything present in the manifest
    weight_map, total = {}, 0
    for r in manifest["files_detail"]:
        for n, meta in r["tensors"].items():
            weight_map[n] = r["file"]["file"]
        total += r["file"]["bytes"]
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total, "format": f"ergo-fp8-experts-{a.gran}-{a.layout}"},
                   "weight_map": dict(sorted(weight_map.items()))}, f, indent=1)
    if full:
        for fn in SMALL_FILES:
            src = os.path.join(a.model, fn)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(out, fn))
        cfg_out = dict(cfg)
        cfg_out["quantization_config"] = {"quant_method": "ergo_fp8_experts", "source_quant_method": "mxfp4",
                                          **{k: variant[k] for k in ("gran", "layout", "shift", "scale_dtype")}}
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(cfg_out, f, indent=2)
    print(json.dumps({"out": out, "wall_s": round(wall, 1), "bytes": total, "summary": manifest.get("summary")}))


if __name__ == "__main__":
    main()
