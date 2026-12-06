"""Reproduce j93 (option-A prefill region compile time) on one core with the engine's bringup8 shapes: R 1024 rows,
EP8 (32 local experts), world 8, C 64, W = 32 + 16; host tables; the all-to-all replaced by the identity (one core).
Times the compile + first call of: a) prefill kernel (send-buffer mode) alone, b) + owner_sum_gather, each its own
region, and then reports per-call wall time.
    python -m merlin.serving.ergo.neuron.bench.repro_j93 [a|b]      (one core)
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

    MD.build_kernels()
    case = sys.argv[1] if len(sys.argv) > 1 else "a"
    dev = rt.device(0)
    g = torch.Generator().manual_seed(2)
    E_L, I, Hd, R, E, world = 32, 4096, 8192, 1024, 256, 8
    rank = 0
    C = int(max(64, -(-4 * (R * 8 / world ** 2) // 64) * 64))
    W = int(E_L + -(-2 * (R * 8 // world) // 128))
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, Hd, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    L = MD.ep_layer_weights(up, up_s, down, dn_s, nw, torch.zeros(Hd, E, dtype=torch.bfloat16), torch.zeros(E),
                            list(range(E_L)))
    L = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in L.items()}
    h = torch.randn(R, Hd, generator=g).to(torch.bfloat16)
    ids = torch.argsort(torch.rand(R, E, generator=g), dim=1)[:, :8]
    w8 = (torch.rand(R, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    owner = torch.arange(R) % world
    own = torch.arange(rank, R, world)
    t = MD.prefill_tables_host(ids, w8, owner, own, L["local"].cpu(), rank, world, W, C)
    t.pop("overflow")
    td = {k: v.to(dev) for k, v in t.items()}

    def kern_only(h_, ie, src, ni, sd):
        xa = torch.cat([h_, h_.new_zeros(1, Hd)])
        return MD._kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], ie, src, ni, sd,
                                         send_rows=world * C)

    def with_owner(h_, ie, src, ni, sd, gi, wo):
        send = kern_only(h_, ie, src, ni, sd)
        recv = send[:world * C]  # one core: the all-to-all is the identity
        return MD._kern("owner_sum")[2](recv, gi, wo)

    rec = dict(case=case, R=R, E_L=E_L, W=W, C=C)
    try:
        t0 = time.time()
        if case == "a":
            fn = rt.compile(kern_only)
            args = (h.to(dev), td["item_e"], td["item_src"], td["n_items"], td["slot_dst"])
        else:
            fn = rt.compile(with_owner)
            args = (h.to(dev), td["item_e"], td["item_src"], td["n_items"], td["slot_dst"], td["gidx"], td["w_own"])
        out = fn(*args)
        rt.wait(out)
        rec["compile_and_first_call_s"] = round(time.time() - t0, 1)
        rec["pipelined_ms"] = rt.bench(fn, *args, iters=5, warm=1, inflight=2).pipelined_ms
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[-500:]
    print("ROW " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
