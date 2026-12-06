"""Device times of the small MoE ops on one LNC2 core (NRT device time per call, each op its own region):

  router_nki    nkilib deepseek_v3_router configured as Ergo's router (moe.ROUTER_KERNEL_KW), T tokens
  router_torch  moe.router as a compiled torch region (fp32 matmul, sigmoid, topk)
  combine       route combine of R routes: down scale, RMSNorm, x expert norm, bf16, x route weight, index_add -> [T, H]

    python -m merlin.serving.ergo.neuron.bench.bench_moe_misc --out rows.jsonl     (NEURON_RT_VISIBLE_CORES = one core)
"""
from __future__ import annotations

import argparse
import json

import torch


def combine_dev(y, rows, wsel, dn_s_rows, norm_rows, T: int):
    """y [R, H] fp32 (programs / TP group summed), rows [R] long (T = pad), wsel [R] fp32 (0 for pads),
    dn_s_rows / norm_rows [R, H] fp32 (the route's expert rows) -> [T, H] fp32."""
    y = y * dn_s_rows
    o = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-12) * norm_rows).to(torch.bfloat16).float()
    out = torch.zeros(T + 1, y.shape[1], dtype=torch.float32, device=y.device)
    out = out.index_add(0, rows, o * wsel.unsqueeze(1))
    return out[:T]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.experimental.deepseek_v32.deepseek_v3_router import RouterOutputs, deepseek_v3_router

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe

    dev = rt.device(0)

    def emit(rec):
        print("ROW " + json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def timed(rec, fn, *args):
        try:
            rt.wait(fn(*args))
            tm = rt.bench(fn, *args, iters=max(a.iters, 50), warm=5, inflight=8)  # wall clock only (no profiles)
            rec["latency_ms"], rec["pipelined_ms"] = tm.latency_ms, tm.pipelined_ms
            rec["device_ms"] = tm.pipelined_ms
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[-600:]
        emit(rec)

    g = torch.Generator().manual_seed(0)
    gate = (torch.randn(moe.H, moe.E, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(moe.E, generator=g) * 0.05
    ra = {k: v.to(dev) for k, v in moe.router_kernel_args(gate, bias).items()}
    rk = wrap_nki(deepseek_v3_router)
    gd, bd = gate.to(dev), bias.to(dev)
    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router
    ek = wrap_nki(nki.jit(ergo_router))
    gb, br = moe.router_gate_blocked(gate).to(dev), moe.router_bias_rep(bias).to(dev)
    for T in (1, 8, 32, 64, 128):
        x = torch.randn(T, moe.H, generator=g).to(torch.bfloat16)
        xd, xf = x.to(dev), x.float().to(dev)
        fn = rt.compile(lambda xf, w, b: rk[2](xf, w, b, outputs=RouterOutputs.TOPK, **moe.ROUTER_KERNEL_KW))
        timed(dict(op="router_nki", T=T), fn, xf, ra["router_weight"], ra["e_score_correction_bias"])
        fn1 = rt.compile(lambda x, g_, b_: ek[2](x, g_, b_))
        timed(dict(op="router_ergo_nki", T=T), fn1, xd, gb, br)
        fn2 = rt.compile(lambda x, g_, b_: moe.router(x, g_, b_))
        timed(dict(op="router_torch", T=T), fn2, xd, gd, bd)
    for T, R in ((1, 8), (8, 64), (32, 256), (128, 1024)):
        y = torch.randn(R, moe.H, generator=g).to(dev)
        rows = torch.randint(0, T, (R,), generator=g).to(dev)
        wsel = torch.rand(R, generator=g).to(dev)
        dn = torch.rand(R, moe.H, generator=g).to(dev)
        nw = torch.rand(R, moe.H, generator=g).to(dev)
        fn3 = rt.compile(lambda y, r, w, d, n, T=T: combine_dev(y, r, w, d, n, T))
        timed(dict(op="combine", T=T, R=R), fn3, y, rows, wsel, dn, nw)


if __name__ == "__main__":
    main()
