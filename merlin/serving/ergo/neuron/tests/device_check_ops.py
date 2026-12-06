"""Device check of the v0 NeuronOps regions (inside an ergo-bringup job; one core, world 1): the same region inputs
on the device (compiled) and on CPU (eager), layer by layer, so each region's error is isolated.

    python -m merlin.serving.ergo.neuron.tests.device_check_ops [--layers 4] [--small]
Prints one JSON line per region call {region, step, rel_err} and a summary; exit 1 if any rel_err > --tol."""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
from dataclasses import replace


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--small", action="store_true", help="tiny dims (fast compile) instead of full dims")
    ap.add_argument("--tol", type=float, default=3e-2)
    a = ap.parse_args(argv)
    os.environ["NEURON_RT_VISIBLE_CORES"] = sorted(os.environ.get("NEURON_RT_VISIBLE_CORES", "0").split(","),
                                                   key=int)[0]
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{s.getsockname()[1]}"
    import torch
    import torch.distributed as dist

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    import libtorch_neuronx_lite  # noqa: F401

    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.model import Step
    from merlin.serving.ergo.neuron.engine.neuron_ops import Coll, NeuronOps, bucket, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.reference.config import ErgoConfig, tiny_config
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import Scheduler

    if a.small:
        cfg = tiny_config(local_attention_window=512, num_hidden_layers=a.layers, vocab_size=4096, hidden_size=512,
                          num_attention_heads=8, num_key_value_heads=8, head_dim=64, moe_intermediate_size=256,
                          shared_intermediate_size=256, first_dense_intermediate_size=512, num_experts=8,
                          num_experts_per_tok=2)
    else:
        cfg = ErgoConfig(num_hidden_layers=a.layers, num_experts=16)  # 16 experts: fits one core
    lay = LayoutConfig(name="w1", replicas=1, attn_tp=1, attn_dp=1, moe_ep=1, dense_tp=1, lm_tp=1, cores=1)
    synth = Synth(cfg, 5)
    dev = NeuronOps(cfg, lay, 0, synth, 32, 32, make_coll(lay, 0), torch.device("neuron:0"), log=print)
    cpu = NeuronOps(cfg, lay, 0, synth, 32, 32, Coll({k: None for k in ("attn_tp", "attn_dp", "global_cp", "dense_tp",
                                                                          "lm_tp", "moe_ep", "world")}),
                    torch.device("cpu"), log=print)
    prof = replace(S.PROFILES["STUB"], global_pages=31, local_pages=31, max_seqs=3, prefill_chunk=1024,
                   max_decode_rows=8, max_context=4096)
    sched = Scheduler(prof, 1)
    rng = random.Random(0)
    for rid, n in enumerate((700, 90)):
        sched.add(rid, [rng.randrange(3, cfg.vocab_size) for _ in range(n)], 3, ignore_eos=True)
    worst = 0.0

    def rel(d, c):
        d, c = d.detach().to("cpu").clone().float(), c.float()
        return float((d - c).norm() / max(c.norm(), 1e-30))

    while (b := sched.schedule()) is not None:
        spans, r = [], 0
        for s in b.seqs:
            spans.append((r, r + s.n))
            r += s.n
        R = bucket(r)
        st = Step(b, b.seqs, spans, None)
        dev.begin(st, R)
        cpu.begin(st, R)
        ids = torch.tensor([t for s in b.seqs for t in s.tokens])
        xc = cpu.embed(ids, R)
        e = rel(dev.embed(ids, R), xc)
        print(json.dumps(dict(region="embed", step=b.step, rel_err=e)), flush=True)
        worst = max(worst, e)
        for i in range(cfg.num_hidden_layers):
            xd = dev.layer(i, xc.to(dev.dev))  # the same input on both
            # the KV written by the device call must equal CPU's: compare after the CPU call
            xc2 = cpu.layer(i, xc)
            e = rel(xd, xc2)
            ad, ac = dev.a_out[:r], cpu.a_out[:r]
            ea = rel(ad, ac)
            kd, kc = dev.pools[i][0], cpu.pools[i][0]
            ek = rel(kd, kc)
            print(json.dumps(dict(region=f"layer{i}", step=b.step, kind=b.kind, rel_err=e, attn_rel_err=ea,
                                  kpool_rel_err=ek)), flush=True)
            worst = max(worst, e, ea)
            xc = xc2
        rows = [r1 - 1 for s, (_, r1) in zip(b.seqs, spans) if s.sample]
        td = dev.head(xc.to(dev.dev), rows) if rows else []
        tc = cpu.head(xc, rows) if rows else []
        print(json.dumps(dict(region="head", step=b.step, device=td, cpu=tc)), flush=True)
        sched.complete(b, {s.rid: t for s, t in zip([s for s in b.seqs if s.sample], tc)})
    print(json.dumps(dict(summary=True, worst_rel_err=worst, tol=a.tol)))
    return 0 if worst <= a.tol else 1


if __name__ == "__main__":
    sys.exit(main())
