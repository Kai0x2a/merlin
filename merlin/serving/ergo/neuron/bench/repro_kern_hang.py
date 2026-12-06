"""Prefill kernel hang bisection on ONE core (j185: the kernel alone hangs with the B1-n128 skewed tables).
    python -m merlin.serving.ergo.neuron.bench.repro_kern_hang CASE     CASE: b1rank<r> (the B1-n128 tables of rank r) |
        full<n> (one expert, n distinct tokens 0..n-1) | fullrep (two experts with the same 12 tokens)
"""
from __future__ import annotations

import json
import sys
import time

import torch


def main():
    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    from merlin.serving.ergo.neuron.engine.moe_kl import prefill_capacity_static
    MD.build_kernels()
    case = sys.argv[1]
    dev = rt.device(0)
    WORLD, E, E_L, TP, H, I = 64, 256, 4, 16, 8192, 4096
    T, R = 512, 128
    g = torch.Generator().manual_seed(7)
    q = torch.arange(T)
    owner = (q // R) * TP + (q % R) % TP
    n_own = R // TP
    rank = int(case[6:]) if case.startswith("b1rank") else 0
    ids = torch.argsort(torch.rand(T, E, generator=g), dim=1)[:, :8]
    ids = torch.where(ids < E_L, ids + E_L, ids)  # no local routes by default (rank 0 holds experts 0-3)
    if case.startswith("b1rank"):
        ids = torch.tensor([3, 4, 9, 70, 71, 72, 140, 200]).repeat(T, 1)
        pads = torch.arange(R, T)
        ids[pads] = ((pads.view(-1, 1) * 8 + torch.arange(8).view(1, 8)) % E)
    elif case.startswith("full"):
        n = int(case[4:]) if case[4:].isdigit() else 12
        ids[:n, 0] = 1
        if case == "fullrep":
            ids[:12, 1] = 2
    w8 = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    W, C = prefill_capacity_static(T, E_L, WORLD, n_own)
    own = (rank // TP) * R + torch.arange(rank % TP, R, TP)
    t = MD.prefill_tables_host(ids, w8, owner, own, torch.arange(rank * E_L, (rank + 1) * E_L), rank, WORLD, W, C)
    t.pop("overflow")
    up, down = rand_fp8(g, E_L, H, I), rand_fp8(g, E_L, I, H)
    us, ds = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, H, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, H, generator=g)
    L = MD.ep_layer_weights(up, us, down, ds, nw, torch.zeros(H, E, dtype=torch.bfloat16), torch.zeros(E),
                            list(range(E_L)))
    L = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in L.items()}
    td = {k: v.to(dev) for k, v in t.items()}
    h = torch.randn(T, H, generator=g).to(torch.bfloat16).to(dev)
    rec = dict(case=case, n_items=t["n_items"].view(-1).tolist(), item_e=t["item_e"].view(-1)[:8].tolist(),
               full_items=int(((t["item_src"] < T).sum(1) == 128).sum()))
    fn = rt.compile(lambda h_: MD._kern("ep_prefill")[2](torch.cat([h_, h_.new_zeros(1, H)]), L["up"], L["up_s2t"],
                                                         L["down"], L["ds"], L["nw"], td["item_e"], td["item_src"],
                                                         td["n_items"], td["slot_dst"], send_rows=WORLD * C,
                                                         dn_qb=bool(L.get("lr"))))
    try:
        t0 = time.time()
        o = fn(h)
        rt.wait(o)
        rec["ok_s"] = round(time.time() - t0, 1)
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-200:]
    print("ROW " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
