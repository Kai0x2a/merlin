"""Device microbenchmark of the EP prefill MoE kernel (`moe_prefill_nki.moe_ep_prefill`): an EP64 core (4 whole local
experts) over T all-gathered prefill tokens with uniform random top-8 routing (each local expert gets ~T/32 rows).
Wall clock only (no NRT profiles): per call back-to-back (`pipelined_ms`), and the item list repeated R times inside
one call for the per-item slope. Correctness vs the fp32 emulation for T <= 4096.

    python -m merlin.serving.ergo.neuron.bench.bench_moe_prefill --T 2048,8192,16384 --reps 1,3 --out rows.jsonl
(NEURON_RT_VISIBLE_CORES = one core; set NEURON_RT_ROOT_COMM_ID.)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="2048,8192,16384")
    ap.add_argument("--reps", default="1,3")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe, moe_layout
    from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill
    from merlin.serving.ergo.neuron.tests.test_moe_ep_nki import routed_ref
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    kern = wrap_nki(nki.jit(moe_ep_prefill))
    dev = rt.device(0)
    g = torch.Generator().manual_seed(0)
    Hd, I, E, E_L = 8192, 4096, 256, 4
    local = torch.tensor([3, 70, 140, 200])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, Hd, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)
    wd = [t.to(dev) for t in (ka["up"], ka["up_s2t"], ka["down"], dn_s, nw)]
    fn = rt.compile(lambda *x: kern[2](*x))
    reps = [int(v) for v in a.reps.split(",")]
    for T in [int(v) for v in a.T.split(",")]:
        rec = dict(kernel="moe_ep_prefill", T=T, core=os.environ.get("NEURON_RT_VISIBLE_CORES"))
        try:
            x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
            ids = torch.argsort(torch.rand(T, E, generator=g), dim=1)[:, :8]
            w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
            cnt = (ids.unsqueeze(-1) == local.view(1, 1, -1)).any(1).sum(0)
            n_it = int(((cnt + 127) // 128).sum())
            rec.update(routes=int(cnt.sum()), items=n_it)
            xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)]).to(dev)
            for R in reps:
                tb = moe.ep_prefill_tables(ids, w, local, n_it)
                ie, src = tb["item_e"], tb["item_src"]
                ie, src = torch.cat([ie] * R), torch.cat([src] * R)
                n = n_it * R
                nit = torch.tensor([[(n + 1) // 2], [n // 2]], dtype=torch.int32)
                args = [xa] + wd + [ie.to(dev), src.to(dev), nit.to(dev)]
                t0 = time.time()
                o = fn(*args)
                rt.wait(o)
                rec[f"first_call_s_r{R}"] = round(time.time() - t0, 1)
                if R == 1 and T <= 4096:
                    oc = o.cpu().view(n_it * 128, Hd)
                    got = moe.ep_prefill_combine_ref(oc, tb["slot_tok"], tb["slot_w"], T)
                    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
                    rec["rel_err"] = rt.rel_err(got, ref)
                    rec["norms"] = [float(got.norm()), float(ref.norm())]
                    rec["n_diff_elems"] = int((got != ref).sum())
                tm = rt.bench(fn, *args, iters=a.iters, warm=2, inflight=4)
                rec[f"pipelined_ms_r{R}"], rec[f"latency_ms_r{R}"] = tm.pipelined_ms, tm.latency_ms
            r0, r1 = reps[0], reps[-1]
            if r1 > r0:
                rec["per_item_us"] = round((rec[f"pipelined_ms_r{r1}"] - rec[f"pipelined_ms_r{r0}"]) * 1e3
                                           / ((r1 - r0) * n_it), 1)
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[-800:]
        print("ROW " + json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

    # owner-side combine (option A): T_own tokens x 8 route rows -> fp32 sums
    from merlin.serving.ergo.neuron.ops.moe_combine_nki import route_owner_sum

    ck = wrap_nki(nki.jit(route_owner_sum))
    cfn = rt.compile(lambda o_, w_: ck[2](o_, w_))
    for T_own in (256, 2048):
        rec = dict(kernel="route_owner_sum", T=T_own)
        try:
            o_ = torch.randn(T_own, 8 * Hd, generator=g).to(torch.bfloat16)
            w_ = torch.rand(T_own, 8, generator=g).to(torch.bfloat16).float()
            od, wd_ = o_.to(dev), w_.to(dev)
            got = cfn(od, wd_)
            rec["rel_err"] = rt.rel_err(got.cpu(), (o_.float().view(T_own, 8, Hd) * w_.unsqueeze(-1)).sum(1))
            tm = rt.bench(cfn, od, wd_, iters=a.iters, warm=2, inflight=4)
            rec["pipelined_ms"], rec["latency_ms"] = tm.pipelined_ms, tm.latency_ms
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[-800:]
        print("ROW " + json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
