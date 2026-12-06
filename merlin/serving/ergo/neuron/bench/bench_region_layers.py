"""Compile time and step time vs layers per compiled region (decode), and whether identical layer blocks share one NEFF.

One SPMD process per core (default 4 cores = one chip, world all-reduce = the in-region collectives). A decode layer at
the v1-c32 per-rank shapes (torch ops as in the v0 regions, synthetic weights): attention TP16 (4 Q heads + 1 KV head
per rank, 1024 slots of paged-style KV, KV write in place), o-proj + all-reduce, residual gate, router [H, 256],
E_L routed FP8 experts dequantized in-graph (dense with routing masks, as v0), shared-expert TP64 slice,
all-reduce, residual gate. Per L in --layers (1, 4, 16, 64): compile `block(L)` once (cold: a per-run dummy input dim
makes the graph new), then run a 64-layer decode step as 64/L calls of the same compiled block on different weight
slices (the probe shows whether the later blocks reuse the NEFF), wall-clock medians.
Optional `--scan`: the same L layers via torch's scan higher-order op over stacked weights (no unrolling), if it lowers.

    python -m merlin.serving.ergo.neuron.bench.bench_region_layers --world 4 --layers 1,4,16,64 --out $VIBESYS_ARTIFACTS_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

H, D, TQ, E_ALL, TOPK, I_E, I_SH, S = 8192, 128, 4, 256, 8, 4096, 128, 1024


def _rms(x, w, eps=1e-12):
    import torch
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _gate(branch, resid, w):
    import torch
    a = torch.sigmoid(w)
    return a * branch + torch.sqrt(1.0 + a) * torch.exp(-0.5 * torch.nn.functional.softplus(w)) * resid


def layer(x, W, Kp, Vp, slots_w, slots_r, cos, sin, mask, ar):
    """x [B, H] f32. W: dict of this layer's tensors. Kp / Vp [S + 1, 128] bf16 (mutated)."""
    import torch
    bf = torch.bfloat16
    B = x.shape[0]
    h = _rms(x, W["n1"]).to(bf)
    qkv = (h @ W["wqkv"]).float()
    q = _rms(qkv[:, :TQ * D].view(B, TQ, D), W["qn"])
    k = _rms(qkv[:, TQ * D:(TQ + 1) * D], W["kn"])
    v = qkv[:, (TQ + 1) * D:]
    half = D // 2
    rot = lambda t, c, s_: torch.cat([t[..., :half] * c - t[..., half:] * s_, t[..., half:] * c + t[..., :half] * s_], -1)  # noqa: E731
    q, k = rot(q, cos, sin), rot(k, cos[:, 0], sin[:, 0])  # cos / sin [B, 1, D/2]
    Kp.index_copy_(0, slots_w, k.to(bf))
    Vp.index_copy_(0, slots_w, v.to(bf))
    K = Kp.index_select(0, slots_r.reshape(-1)).view(B, S, D).float()
    V = Vp.index_select(0, slots_r.reshape(-1)).view(B, S, D).float()
    s = torch.einsum("bhd,bsd->bhs", q, K) * D ** -0.5
    s = s.masked_fill(~mask[:, None, :], float("-inf"))
    o = torch.einsum("bhs,bsd->bhd", torch.softmax(s, -1), V).reshape(B, TQ * D)
    a = ar((o.to(bf) @ W["wo"]).float())
    x = _gate(_rms(a, W["n2"]), x, W["g1"])
    h = _rms(x, W["n3"]).to(bf)
    sc = torch.sigmoid(h.float() @ W["router"].float())
    ids = torch.topk(sc + W["bias"], TOPK, dim=-1).indices
    w = sc.gather(1, ids)
    w = (w / (w.sum(-1, keepdim=True) + 1e-20) * TOPK ** 0.5).to(bf).float()
    routed = torch.zeros_like(x)
    for j in range(W["up"].shape[0]):
        wj = (w * (ids == j).float()).sum(-1, keepdim=True)
        up = W["up"][j].to(bf) * W["us"][j].to(bf)
        dn = W["dn"][j].to(bf) * W["ds"][j].to(bf)
        y = (torch.relu((h @ up).float()).square().to(bf) @ dn).float()
        routed = routed + _rms(y, W["en"][j]) * wj
    sh = (torch.relu((h @ W["shu"]).float()).square().to(bf) @ W["shd"]).float()
    f = ar(routed + sh)
    return _gate(_rms(f, W["n4"]), x, W["g2"])


def block(x, dummy, Ws, Kps, Vps, slots_w, slots_r, cos, sin, mask, *, ar):
    x = x + dummy.sum() * 0.0  # per-run input dim: a cold compile every run
    for W, Kp, Vp in zip(Ws, Kps, Vps):
        x = layer(x, W, Kp, Vp, slots_w, slots_r, cos, sin, mask, ar)
    return x


def make_layer_weights(e_local, dev, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    r = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc)  # noqa: E731
    W = dict(n1=1 + 0.1 * r(H), n2=1 + 0.1 * r(H), n3=1 + 0.1 * r(H), n4=1 + 0.1 * r(H), g1=r(H), g2=r(H),
             qn=1 + 0.1 * r(D), kn=1 + 0.1 * r(D), bias=0.1 * r(E_ALL),
             wqkv=r(H, (TQ + 2) * D, sc=H ** -0.5).to(bf), wo=r(TQ * D, H, sc=(TQ * D) ** -0.5).to(bf),
             router=r(H, E_ALL, sc=H ** -0.5).to(bf), shu=r(H, I_SH, sc=H ** -0.5).to(bf),
             shd=r(I_SH, H, sc=I_SH ** -0.5).to(bf), en=1 + 0.1 * r(e_local, H))
    W["up"] = (r(e_local, H, I_E) * 4).clamp(-200, 200).to(torch.float8_e4m3fn)
    W["dn"] = (r(e_local, I_E, H) * 4).clamp(-200, 200).to(torch.float8_e4m3fn)
    W["us"] = torch.full((e_local, I_E), 2.0 ** -9)
    W["ds"] = torch.full((e_local, H), 2.0 ** -10)
    return {k: v.to(dev) for k, v in W.items()}


def _rank(rank, cores, port, args):
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "1800")
    os.environ["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    torch.set_num_threads(4)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cores))
    from libtorch_neuronx_lite.compile.native_backend import register
    import torch._dynamo

    from merlin.serving.ergo.neuron.engine.warmup import Probe

    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.recompile_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    be = register()
    dev = torch.device("neuron:0")
    t00 = time.time()
    out_rows = []
    path = os.path.join(args.out, f"region_layers_rank{rank}.jsonl")

    def log(*a):
        if rank == 0:
            print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)

    ar = (lambda t: fc.all_reduce(t, "sum", dist.group.WORLD)) if len(cores) > 1 else (lambda t: t)
    NL = max(int(x) for x in args.layers.split(","))
    Ws = [make_layer_weights(args.experts, dev, 1000 + l) for l in range(NL)]
    Kps = [torch.zeros(S + 1, D, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    Vps = [torch.zeros(S + 1, D, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    B = args.batch
    pos = torch.arange(B) * 7 + 500
    slots_w = (torch.arange(B) * 128 % S).to(dev)
    slots_r = (torch.arange(B * S) % S).view(B, S).to(dev)
    ang = pos[:, None, None].double() * (1e6 ** (-torch.arange(0, D, 2).double() / D))[None, None]
    cos, sin = ang.cos().float().to(dev), ang.sin().float().to(dev)
    mask = (torch.arange(S)[None] <= pos[:, None]).to(dev)
    x0 = torch.randn(B, H).to(dev)
    salt = 1 + (int(time.time()) % 997)
    dummy = torch.zeros(salt).to(dev)
    log(f"weights for {NL} layers on device ({args.experts} experts/layer), salt {salt}")
    for L in [int(x) for x in args.layers.split(",")]:
        fn = torch.compile(lambda *a, **k: block(*a, **k), backend=be, fullgraph=True, dynamic=False)
        probe = Probe().install()
        t = time.perf_counter()
        y = fn(x0, dummy, Ws[:L], Kps[:L], Vps[:L], slots_w, slots_r, cos, sin, mask, ar=ar)
        y.reshape(-1)[:1].cpu()
        first = time.perf_counter() - t
        g1 = probe.report()
        # the remaining blocks of a 64-layer step: same shapes, other weight slices -> same graph?
        nb = max(1, NL // L)
        t = time.perf_counter()
        for b in range(1, nb):
            y = fn(y, dummy, Ws[b * L:(b + 1) * L], Kps[b * L:(b + 1) * L], Vps[b * L:(b + 1) * L], slots_w, slots_r,
                   cos, sin, mask, ar=ar)
        y.reshape(-1)[:1].cpu()
        rest = time.perf_counter() - t
        g_all = probe.report()
        probe.uninstall()
        steps = []
        for _ in range(args.iters):
            t = time.perf_counter()
            y = x0
            for b in range(nb):
                y = fn(y, dummy, Ws[b * L:(b + 1) * L], Kps[b * L:(b + 1) * L], Vps[b * L:(b + 1) * L], slots_w,
                       slots_r, cos, sin, mask, ar=ar)
            y.reshape(-1)[:1].cpu()
            steps.append((time.perf_counter() - t) * 1e3)
        steps.sort()
        row = dict(L=L, world=len(cores), experts=args.experts, batch=B, first_call_s=round(first, 2),
                   graph=[{k: g[k] for k in ("cache_hit", "lower_s", "load_s", "n_inputs")} for g in g1],
                   other_blocks=nb - 1, other_blocks_s=round(rest, 2), graphs_compiled_total=len(g_all),
                   step_layers=nb * L, step_ms_median=round(steps[len(steps) // 2], 2),
                   step_ms_min=round(steps[0], 2), per_layer_ms=round(steps[len(steps) // 2] / (nb * L), 3))
        log(json.dumps(row))
        out_rows.append(row)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    if args.scan:
        try:
            from torch._higher_order_ops.scan import scan
            L = args.scan
            keys = [k for k in Ws[0]]
            stacked = {k: torch.stack([Ws[l][k] for l in range(L)]) for k in keys}

            def scan_block(x, dummy, St, slots_r, cos, sin, mask):
                def body(xc, Wl):  # no KV write (scan bodies must be functional): attention reads a fixed window
                    Kp = torch.zeros(S + 1, D, dtype=torch.bfloat16, device=xc.device)
                    W = dict(zip(keys, Wl))
                    xn = layer(xc, W, Kp.clone(), Kp.clone(), slots_r[:, 0], slots_r, cos, sin, mask, ar)
                    return xn, xn.sum(-1)
                x = x + dummy.sum() * 0.0
                xf, _ = scan(body, x, [St[k] for k in keys])
                return xf

            fs = torch.compile(scan_block, backend=be, fullgraph=True, dynamic=False)
            probe = Probe().install()
            t = time.perf_counter()
            y = fs(x0, dummy, stacked, slots_r, cos, sin, mask)
            y.reshape(-1)[:1].cpu()
            row = dict(scan_L=L, first_call_s=round(time.perf_counter() - t, 2), graphs=probe.report())
            probe.uninstall()
        except Exception as e:  # noqa: BLE001
            row = dict(scan_L=args.scan, error=f"{type(e).__name__}: {str(e)[:600]}")
        log(json.dumps(row)[:2000])
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    dist.all_reduce(torch.zeros(1))


def main(argv=None):
    import multiprocessing as mp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--layers", default="1,4,16,64")
    ap.add_argument("--experts", type=int, default=2, help="routed experts per rank per layer (EP64 = 4)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--scan", type=int, default=0)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/region_layers"))
    args = ap.parse_args(argv)
    vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "0")
    cores = list(range(int(vis.split("-")[0]), int(vis.split("-")[1]) + 1)) if "-" in vis else [int(c) for c in vis.split(",")]
    cores = cores[:args.world]
    os.makedirs(args.out, exist_ok=True)
    if not os.environ.get("NEURON_RT_ROOT_COMM_ID"):
        os.environ["NEURON_RT_ROOT_COMM_ID"] = "127.0.0.1:%d" % (20000 + os.getpid() % 20000)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, cores, port, args)) for r in range(len(cores))]
    for p in ps:
        p.start()
    rc = 0
    for p in ps:
        p.join()
        rc |= p.exitcode or 0
    sys.exit(rc)


if __name__ == "__main__":
    main()
