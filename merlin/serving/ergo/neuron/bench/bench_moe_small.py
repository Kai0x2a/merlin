"""Wall-clock repetition timing (no NRT profiles) of the small MoE kernels on one LNC2 core: each kernel run with
its whole computation repeated `reps` times inside one launch; the slope over reps is the per-run cost without the
launch floor.

  router   moe_router_nki.ergo_router, T tokens
  finish   moe_ep_nki.route_finish (the EP epilogue's math), RC route rows, T tokens, `valid` of them occupied

    python -m merlin.serving.ergo.neuron.bench.bench_moe_small --out rows.jsonl      (NEURON_RT_VISIBLE_CORES = one core)
"""
from __future__ import annotations

import argparse
import json

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", default="1,8,32")
    ap.add_argument("--iters", type=int, default=40)
    a = ap.parse_args()
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import route_finish
    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router

    dev = rt.device(0)
    reps = [int(v) for v in a.reps.split(",")]

    def emit(rec):
        print("ROW " + json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def slope(rec, make_fn, args):
        try:
            ts = {}
            for R in reps:
                fn = make_fn(R)
                rt.wait(fn(*args))
                ts[R] = rt.bench(fn, *args, iters=a.iters, warm=5, inflight=8).pipelined_ms * 1e3
            rec["pipelined_us"] = {str(k): round(v, 1) for k, v in ts.items()}
            r0, r1 = reps[0], reps[-1]
            rec["per_run_us"] = round((ts[r1] - ts[r0]) / (r1 - r0), 2)
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[-600:]
        emit(rec)

    g = torch.Generator().manual_seed(0)
    gate = (torch.randn(moe.H, moe.E, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(moe.E, generator=g) * 0.05
    rk = wrap_nki(nki.jit(ergo_router))
    gb, br = moe.router_gate_blocked(gate).to(dev), moe.router_bias_rep(bias).to(dev)
    for T in (1, 8, 32, 64, 128):
        xd = torch.randn(T, moe.H, generator=g).to(torch.bfloat16).to(dev)
        slope(dict(op="router_ergo_nki", T=T), lambda R: rt.compile(lambda x, gg, bb, R=R: rk[2](x, gg, bb, reps=R)[0]),
              (xd, gb, br))
    fk = wrap_nki(nki.jit(route_finish))
    E_L, H = 4, moe.H
    ds = torch.rand(E_L, H, generator=g).to(dev)
    nw = torch.rand(E_L, H, generator=g).to(dev)
    for T, RC, valid in ((1, 4, 1), (32, 128, 48), (64, 128, 96)):
        y0 = torch.randn(RC + 1, H, generator=g).to(dev)
        tok = torch.full((RC, 1), T, dtype=torch.int32)
        tok[:valid, 0] = torch.randint(0, T, (valid,), generator=g).to(torch.int32)
        w = torch.zeros(RC, 1)
        w[:valid] = torch.rand(valid, 1, generator=g)
        sl = torch.randint(0, E_L, (RC, 1), generator=g).to(torch.int32)
        args = (y0, ds, nw, tok.to(dev), w.to(dev), sl.to(dev))
        slope(dict(op="route_finish", T=T, RC=RC, valid=valid),
              lambda R, T=T: rt.compile(lambda *x, R=R, T=T: fk[2](*x, T=T, reps=R)), args)


if __name__ == "__main__":
    main()
