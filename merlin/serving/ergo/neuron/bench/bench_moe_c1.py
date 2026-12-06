"""C1 MoE layer cost INSIDE one compiled region (the engine's view): router (ergo_router) -> decode tables
(ep_tables_dev) -> expert-TP FFN (moe_ep_decode, finish=False) -> [TP-group all-reduce: skipped on one core] ->
route_finish, repeated R times in one region with a data dependency between repeats; the slope over R is the
per-layer cost without per-region launch floors. EP8 x ETP8 core: 32 local expert slices of I_l 512. Wall clock.

    python -m merlin.serving.ergo.neuron.bench.bench_moe_c1 --out rows.jsonl     (one core)
"""
from __future__ import annotations

import argparse
import json

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--I", type=int, default=512)
    ap.add_argument("--E_L", type=int, default=32)
    ap.add_argument("--reps", default="1,4,8")
    ap.add_argument("--parts", default="full", choices=["full", "full_pad8", "full_out", "no_router", "no_router_dep", "ffn_only", "router_only",
                             "tables_only", "router_tables", "full_nkt", "no_router_dep_nkt", "full_fused"],
                    help="full_pad8: router on the row repeated to 8 rows; full_out: router ids also a region output; "
                         "*_dep / tables_only: the tables depend on the layer input (no CSE / hoisting across layers)")
    a = ap.parse_args()
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe, moe_layout
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode, route_finish
    from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    from merlin.serving.ergo.neuron.ops.moe_tables_nki import ep_tables_kernel, local_rep
    kr, ke, kf, kt = (wrap_nki(nki.jit(f)) for f in (ergo_router, moe_ep_decode, route_finish, ep_tables_kernel))
    dev = rt.device(0)
    g = torch.Generator().manual_seed(0)
    Hd, E, E_L, I = 8192, 256, a.E_L, a.I
    gate = (torch.randn(Hd, E, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.zeros(E)
    local = torch.arange(E_L, dtype=torch.int32) * (E // E_L)  # spread over the expert space
    bias[local[:2].long()] = 0.6  # the token picks 2 local experts (the C1 busiest-core case)
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, Hd, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s)
    W8 = dict(gb=moe.router_gate_blocked(gate), br=moe.router_bias_rep(bias), up=ka["up"], s2=ka["up_s2t"],
              dn=ka["down"], ds=dn_s, nw=nw, local=local, lrep=local_rep(local))
    W8 = {k: v.to(dev) for k, v in W8.items()}
    T = 1
    RC = min(128, min(E_L, 8) * T)

    ids_fix = torch.tensor([[0, 8, 100, 101, 102, 103, 104, 105]], dtype=torch.int32).to(dev)  # 2 local routes
    w_fix = torch.full((1, 8), 0.35).to(dev)

    def dep_ids(x):  # fixed ids with a data dependency on x (same values): tables can't be hoisted / CSE'd
        return ids_fix + (x[:, 0:1].float() * 0.0).to(torch.int32)

    def layer(x):
        if a.parts == "router_only":
            w8, ids = kr[2](x, W8["gb"], W8["br"])
            return w8, ids[:, 0:1]
        if a.parts in ("tables_only", "router_tables"):
            if a.parts == "router_tables":
                w8, ids = kr[2](x, W8["gb"], W8["br"])
            else:
                w8, ids = w_fix, dep_ids(x)
            tb = moe.ep_tables_dev(ids, w8, W8["local"], RC=RC)
            return tb["row_w"].view(1, RC).expand(T, RC), tb["n_iter"][:, 0:1]
        if a.parts == "full_fused":  # router kernel builds the tables itself (one call)
            names = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")
            tb = dict(zip(names, kr[2](x, W8["gb"], W8["br"], local_rep=W8["lrep"], RC=RC)))
            ids = None
        elif a.parts in ("full", "full_out", "full_nkt"):
            w8, ids = kr[2](x, W8["gb"], W8["br"])
        elif a.parts == "full_pad8":  # router outputs [8, 8] instead of [1, 8] (tiny-tensor hypothesis, j138)
            w8, ids = kr[2](x.expand(8, Hd).contiguous(), W8["gb"], W8["br"])
            w8, ids = w8[0:T], ids[0:T]
        elif a.parts in ("no_router_dep", "no_router_dep_nkt"):
            w8, ids = w_fix, dep_ids(x)
        else:
            w8, ids = w_fix, ids_fix
        if a.parts == "full_fused":
            pass
        elif a.parts.endswith("_nkt"):  # the tables as one NKI kernel (moe_tables_nki)
            tb = dict(zip(("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot"),
                          kt[2](ids, w8, W8["lrep"], RC=RC)))
        else:
            tb = moe.ep_tables_dev(ids, w8, W8["local"], RC=RC)
        xa = torch.cat([x, x.new_zeros(1, Hd)])
        yf = ke[2](xa, W8["up"], W8["s2"], W8["dn"], W8["ds"], W8["nw"], tb["item_e"], tb["item_src"],
                      tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"], allrows=True,
                      finish=False)
        if a.parts == "ffn_only":
            return yf[0:T], tb["n_iter"][:, 0:1]
        aux = tb["n_iter"][:, 0:1]
        if a.parts == "full_out":  # the router ids also leave the region
            aux = torch.cat([aux, ids.to(aux.dtype)], 1)
        return kf[2](yf, W8["ds"], W8["nw"], tb["row_tok"], tb["row_w"], tb["row_slot"], T=T), aux

    x0 = torch.randn(T, Hd, generator=g).to(torch.bfloat16).to(dev)
    rec = dict(op="c1_moe_layer_in_region", parts=a.parts, I=I, E_L=E_L)
    try:
        ts = {}
        for R in [int(v) for v in a.reps.split(",")]:
            def chain(x, R=R):
                for _ in range(R):
                    out, n = layer(x)
                    x = (x.float() + 0.0 * out[:, 0:1]).to(torch.bfloat16)  # dependency, same values
                return x, n
            fn = rt.compile(chain)
            xo, n = fn(x0)
            rt.wait(xo)
            rec["items"] = int(n.cpu().view(-1)[0])
            ts[R] = rt.bench(fn, x0, iters=30, warm=3, inflight=4).pipelined_ms * 1e3
        rec["pipelined_us"] = {str(k): round(v, 1) for k, v in ts.items()}
        ks = sorted(ts)
        rec["per_layer_us"] = round((ts[ks[-1]] - ts[ks[0]]) / (ks[-1] - ks[0]), 1)
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-1500:]
    print("ROW " + json.dumps(rec), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
