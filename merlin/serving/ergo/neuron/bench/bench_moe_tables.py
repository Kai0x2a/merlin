"""Do the MoE table builders (static-shape torch ops) compile and run inside a Neuron region, and how long do they
take? Compares every output with the CPU result. Wall clock only.

    python -m merlin.serving.ergo.neuron.bench.bench_moe_tables --out rows.jsonl     (one core)
"""
from __future__ import annotations

import argparse
import json

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe

    dev = rt.device(0)
    g = torch.Generator().manual_seed(0)

    def emit(rec):
        print("ROW " + json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def check(name, fn, args, **meta):
        rec = dict(op=name, **meta)
        try:
            cpu = fn(*args)
            dfn = rt.compile(fn)
            got = dfn(*[t.to(dev) for t in args])
            rt.wait(got)
            keys = sorted(cpu)
            rec["match"] = {k: bool(torch.equal(got[k].cpu().to(cpu[k].dtype), cpu[k])) for k in keys}
            tm = rt.bench(dfn, *[t.to(dev) for t in args], iters=20, warm=3, inflight=4)
            rec["pipelined_ms"], rec["latency_ms"] = tm.pipelined_ms, tm.latency_ms
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[-800:]
        emit(rec)

    for T in (1, 32, 64):
        ids = torch.argsort(torch.rand(T, 256, generator=g), dim=1)[:, :8]
        w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
        local = torch.tensor([3, 70, 140, 200])
        RC = min(128, 4 * T)
        check("ep_tables", lambda i, w_, l, RC=RC: moe.ep_tables(i, w_, l, RC=RC), (ids, w, local), T=T)

        def tdev(i, w_, l, RC=RC):
            o = moe.ep_tables_dev(i, w_, l, RC=RC)
            return {k: v for k, v in o.items() if k != "item_src"}

        check("ep_tables_dev", tdev, (ids.to(torch.int32), w, local.to(torch.int32)), T=T)
    for T in (2048, 16384):
        ids = torch.argsort(torch.rand(T, 256, generator=g), dim=1)[:, :8]
        w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
        local = torch.tensor([3, 70, 140, 200])
        W = T // 32 // 128 * 4 + 8
        owner = torch.arange(T) % 64
        own = torch.nonzero(owner == 3).view(-1)

        def both(i, w_, l, o, ow, W=W):
            tb = moe.ep_prefill_tables(i, w_, l, W)
            a2 = moe.prefill_a2a_tables(i, w_, o, 0, 4, 64, 128, tb["item_e"], tb["slot_tok"], l, ow)
            return dict(item_e=tb["item_e"], item_src=tb["item_src"], n_items=tb["n_items"], slot_dst=a2["slot_dst"],
                        gidx=a2["gidx"], w_own=a2["w_own"])

        check("prefill_tables", both, (ids, w, local, owner, own), T=T)


if __name__ == "__main__":
    main()
