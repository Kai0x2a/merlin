"""Device-free kernel timing: compile an NKI kernel to a NEFF with neuronx-cc's static performance simulation
(`--enable-perf-sim`) and optional BIRSim, and summarize the modeled per-engine busy time of the program and of its
loop body (GLM's `test_moe_fp8.py` harness, generalized). CPU only; the numbers are models, not measurements.

    python -m merlin.serving.ergo.neuron.bench.neff_sim moe_ffn --H 8192 --I 4096 --Tb 32 --W 2 --n 1 [--birsim]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import tempfile
from dataclasses import replace

import numpy as np


def _union_us(lst):
    iv, u, cur = sorted((e["start_ts"], e["start_ts"] + e["duration_ns"]) for e in lst), 0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            u += (cur[1] - cur[0]) if cur else 0
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    u += (cur[1] - cur[0]) if cur else 0
    return u / 1e3


def perf_summary(art: str) -> dict:
    """Per perf-sim JSON (one per block and core): span and per-engine instruction count / busy / union time."""
    out = {}
    for f in sorted(glob.glob(os.path.join(art, "perf_sim.*.json"))):
        ev = json.load(open(f))["engine_events"]
        allev = [e for v in ev.values() for e in v]
        if not allev:
            continue
        t0 = min(e["start_ts"] for e in allev)
        t1 = max(e["start_ts"] + e["duration_ns"] for e in allev)
        eng = {name: dict(n=len(lst), busy_us=round(sum(e["duration_ns"] for e in lst) / 1e3, 2),
                          union_us=round(_union_us(lst), 2),
                          opcodes=dict(collections.Counter(e["opcode"] for e in lst).most_common(8)))
               for name, lst in ev.items() if lst}
        out[os.path.basename(f)[len("perf_sim."):-len(".json")]] = dict(span_us=round((t1 - t0) / 1e3, 2), engines=eng)
    return out


def compile_sim(func, ins: dict, lnc: int = 2, birsim: bool = False, art: str | None = None) -> dict:
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    art = art or tempfile.mkdtemp(prefix="neff_sim_")
    k = CompileKernel(func=func, lnc=lnc, target="trn2", artifacts_dir=art, _enable_simulation=birsim)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
                   neuronx_cc_backend_opts=("--enable-perf-sim",))
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    compiled = _compile_bir_to_neff(nir, opts, ins)
    res = dict(art=art, neff_bytes=os.path.getsize(opts.output_path), perf=perf_summary(art))
    if birsim:
        res["outputs"] = [np.asarray(o) for o in compiled.birsim_outputs]
    return res


def moe_ffn_inputs(H, I, E_L, W, Tb, n, seed=0):
    import ml_dtypes
    import torch

    from merlin.serving.ergo.neuron.ops import moe_layout
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import synthetic

    x, up, up_s, down, dn_s, item_e, n_items = synthetic(E_L, H, I, W, Tb, n, seed=seed)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s)
    f8 = lambda t: t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)  # noqa: E731
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    ins = dict(x=bf(x.reshape(W, Tb * H)), up=f8(ka["up"]), up_s2t=ka["up_s2t"].numpy(), down=f8(ka["down"]),
               down_s=ka["down_s"].numpy(), item_e=item_e.numpy(), n_items=n_items.numpy())
    return ins, (x, up, up_s, down, dn_s, item_e, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", choices=["moe_ffn"])
    ap.add_argument("--H", type=int, default=8192)
    ap.add_argument("--I", type=int, default=4096)
    ap.add_argument("--E_L", type=int, default=2)
    ap.add_argument("--W", type=int, default=2)
    ap.add_argument("--Tb", type=int, default=32)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--birsim", action="store_true")
    ap.add_argument("--out", default=None, help="append the JSON row to this file")
    a = ap.parse_args()
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    from merlin.serving.ergo.neuron.ops.moe_ffn_nki import expert_ffn_tkg

    ins, raw = moe_ffn_inputs(a.H, a.I, a.E_L, a.W, a.Tb, a.n)
    res = compile_sim(expert_ffn_tkg, ins, birsim=a.birsim)
    row = dict(kernel=a.kernel, H=a.H, I=a.I, E_L=a.E_L, W=a.W, Tb=a.Tb, n=a.n, neff_bytes=res["neff_bytes"],
               art=res["art"], perf=res["perf"])
    if a.birsim:
        import torch

        from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import ref_items

        y = torch.from_numpy(res["outputs"][0].astype(np.float32)).view(2, a.W, a.Tb, a.H).sum(0)[:a.n]
        ref = ref_items(*raw[:-1], a.n)
        row["rel_err"] = ((y - ref).norm() / ref.norm()).item()
    print("RESULT", json.dumps(row))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
