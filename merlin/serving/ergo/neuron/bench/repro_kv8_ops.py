"""Host-KV tier moves on FP8 pools stored as float8_e4m3fn (attn's KV8_STORE "f8"), one NeuronCore vs CPU bytes (engine2:
on device an fp8 -> uint8 view is a value convert, j393, so every byte path is checked as it runs in the engine):

  eager_fill   per-page fill: pool[page rows] = host fp8 rows (H2D + slice assign; run_ops "fill")
  eager_spill  per-page spill: pool[page rows].to("cpu") (run_ops "spill"), and the whole pool read back
  pack         neuron_ops.kv_pack_body compiled (index_select + stack of fp8 K / V and fp32 scales of L layers)
  unpack       neuron_ops.kv_unpack_body compiled (index_copy_ of H2D-staged fp8 / fp32 rows into the pools)
  roundtrip    pack -> host -> unpack at other pages (a spill then a fill elsewhere), bytes equal to the source pages

Bytes are random E4M3 codes without the NaN codes (0x7f / 0xff); -0 (0x80) included.

    python -m merlin.serving.ergo.neuron.bench.repro_kv8_ops --out DIR          (writes DIR/repro_kv8_ops.json)
"""

from __future__ import annotations

import argparse
import json
import os


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/repro_kv8_ops"))
    ap.add_argument("--pages", type=int, default=200)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64, help="pages per batched move (a KV_BATCH_PAGES bucket)")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from merlin.serving.ergo.neuron.engine.neuron_ops import PAGE, kv_pack_body, kv_unpack_body
    F8, U8 = torch.float8_e4m3fn, torch.uint8
    if not a.cpu:
        os.environ.setdefault("NEURON_RT_NUM_CORES", "1")
        os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:%d" % (20000 + os.getpid() % 20000))
        import libtorch_neuronx_lite  # noqa: F401
        from libtorch_neuronx_lite.compile.native_backend import register
        be = register()
        dev = torch.device("neuron:0")
        comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
    else:
        dev = torch.device("cpu")
        comp = lambda f: f  # noqa: E731
    os.makedirs(a.out, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    S, D, L, nb = a.pages * PAGE, 128, a.layers, a.batch
    res = []

    def codes(*shape):
        b = torch.randint(0, 0x7f, shape, generator=g, dtype=U8)  # 0x00..0x7e: no NaN code
        return b | (torch.randint(0, 2, shape, generator=g, dtype=U8) << 7)

    def cmp(name, got, ref):
        gb, rb = got.detach().cpu().contiguous().view(U8), ref.contiguous().view(U8)
        bad = (gb != rb)
        row = dict(case=name, bytes=int(rb.numel()), mismatched=int(bad.sum()), dtype=str(got.dtype))
        if bad.any():
            ix = bad.reshape(-1).nonzero()[:6, 0]
            row["examples"] = [(int(rb.reshape(-1)[i]), int(gb.reshape(-1)[i])) for i in ix]
        print(json.dumps(row), flush=True)
        res.append(row)

    def run(name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            row = dict(case=name, error=repr(e)[:500])
            print(json.dumps(row), flush=True)
            res.append(row)

    # CPU truth: L layers of (K, V fp8 [S, 1, D], Ks, Vs fp32 [S])
    ref = [(codes(S, 1, D).view(F8), codes(S, 1, D).view(F8), torch.rand(S, generator=g), torch.rand(S, generator=g))
           for _ in range(L)]

    def fresh():  # device pools as the engine allocates them: uint8 zeros viewed as fp8 (an alias); scales ones
        return [(torch.zeros(S, 1, D, dtype=U8, device=dev).view(F8), torch.zeros(S, 1, D, dtype=U8, device=dev).view(F8),
                 torch.ones(S, device=dev), torch.ones(S, device=dev)) for _ in range(L)]

    pools = fresh()

    def eager_fill():  # every page of every layer part, as run_ops "fill" does (slice assign of an H2D copy)
        for li in range(L):
            for t, h in zip(pools[li], ref[li]):
                for p in range(a.pages):
                    t[p * PAGE:(p + 1) * PAGE] = h[p * PAGE:(p + 1) * PAGE].to(dev)
        for li in range(L):
            for j in range(4):
                cmp(f"eager_fill_L{li}_p{j}", pools[li][j], ref[li][j])

    def eager_spill():
        p = a.pages // 3
        for li in (0, L - 1):
            for j in range(4):
                cmp(f"eager_spill_L{li}_p{j}", pools[li][j][p * PAGE:(p + 1) * PAGE].to("cpu", copy=True),
                    ref[li][j][p * PAGE:(p + 1) * PAGE])

    run("eager_fill", eager_fill)
    run("eager_spill", eager_spill)
    ok_pools = all(r.get("mismatched", 1) == 0 for r in res if r["case"].startswith("eager_fill"))
    if not ok_pools:  # later cases need the pools to hold `ref`: build them on CPU and copy whole tensors
        pools = [tuple(t.to(dev) for t in lay) for lay in ref]
    parts = tuple(tuple(pools[li][j] for li in range(L)) for j in range(4))
    src = torch.randperm(a.pages - 1, generator=g)[:nb].sort().values  # (the last page: scratch)
    rows = (src[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
    staged = {}

    def pack():
        out = comp(kv_pack_body)(parts, rows.to(dev))
        staged["st"] = [t.to("cpu") for t in out]
        for j in range(4):
            cmp(f"pack_p{j}", staged["st"][j], torch.stack([ref[li][j].index_select(0, rows) for li in range(L)]))

    def unpack():
        dst = torch.randperm(a.pages - 1, generator=g)[:nb]
        drows = (dst[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
        new = (torch.stack([codes(nb * PAGE, 1, D).view(F8) for _ in range(L)]),
               torch.stack([codes(nb * PAGE, 1, D).view(F8) for _ in range(L)]),
               torch.rand(L, nb * PAGE, generator=g), torch.rand(L, nb * PAGE, generator=g))
        comp(kv_unpack_body)(parts, drows.to(dev), tuple(t.to(dev) for t in new))
        for j in range(4):
            exp = []
            for li in range(L):
                e = ref[li][j].clone()
                if e.dtype == F8:
                    e.view(U8).index_copy_(0, drows, new[j][li].view(U8))
                else:
                    e.index_copy_(0, drows, new[j][li])
                exp.append(e)
                ref[li] = tuple(e if jj == j else ref[li][jj] for jj in range(4))
            cmp(f"unpack_p{j}", torch.stack([parts[j][li] for li in range(L)]), torch.stack(exp))

    def roundtrip():  # spill `src` pages (pack -> host), fill them at other pages (H2D -> unpack), read back
        out = [t.to("cpu") for t in comp(kv_pack_body)(parts, rows.to(dev))]
        want = [torch.stack([ref[li][j].index_select(0, rows) for li in range(L)]) for j in range(4)]
        dst = torch.randperm(a.pages - 1, generator=g)[:nb]
        drows = (dst[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
        comp(kv_unpack_body)(parts, drows.to(dev), tuple(t.to(dev) for t in out))
        for j in range(4):
            got = torch.stack([parts[j][li].index_select(0, drows.to(dev)).cpu() if parts[j][li].dtype != F8 else
                               parts[j][li].cpu().index_select(0, drows) for li in range(L)])
            cmp(f"roundtrip_p{j}", got, want[j])

    run("pack", pack)
    run("unpack", unpack)
    run("roundtrip", roundtrip)
    bad = [r["case"] for r in res if r.get("mismatched") or r.get("error")]
    summary = dict(cases=len(res), bad=bad, ok=not bad)
    print(json.dumps(summary), flush=True)
    with open(os.path.join(a.out, "repro_kv8_ops.json"), "w") as fh:
        json.dump(dict(summary=summary, cases=res), fh, indent=1)


if __name__ == "__main__":
    main()
