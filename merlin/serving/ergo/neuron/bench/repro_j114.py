"""Reproduce j114 on one core: the engine's decode MoE config (EP8 core: 32 local whole experts, 8-row bucket with 3
live rows, padded rows = copies of row 0 routed with weight 0, RC 64, long-run layouts).
  a) ep_tables_dev in a region: compare every output with the CPU result
  b) moe_device.moe_decode_ep in a region (device tables)   c) the kernel with CPU tables uploaded
    python -m merlin.serving.ergo.neuron.bench.repro_j114        (one core)
"""
from __future__ import annotations

import json

import torch


def main():
    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe, moe_device as MD
    from merlin.serving.ergo.neuron.tests.test_moe_ep_nki import routed_ref
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    MD.build_kernels()
    dev = rt.device(0)
    g = torch.Generator().manual_seed(1)
    E_L, I, Hd, T, live, E = 32, 4096, 8192, 8, 3, 256
    x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
    x[live:] = x[0]
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)])
    if not bool((ids[0] < E_L).any()):
        ids[0, 0] = 5
    ids[live:] = ids[0]
    w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
    w[live:] = 0.0
    local = torch.arange(E_L)
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, Hd, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    # canonical arrays are per-expert already for this core: build L like ep_layer_weights does
    gate = torch.zeros(Hd, E, dtype=torch.bfloat16)
    L = MD.ep_layer_weights(up, up_s, down, dn_s, nw, gate, torch.zeros(E), list(range(E_L)))
    L = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in L.items()}
    RC = min(128, min(E_L, 8) * T)

    def emit(rec):
        print("ROW " + json.dumps(rec), flush=True)

    # a) tables on device vs CPU
    cpu = moe.ep_tables_dev(ids.to(torch.int32), w, local.to(torch.int32), RC=RC)
    try:
        f = rt.compile(lambda i, w_, l: moe.ep_tables_dev(i, w_, l, RC=RC))
        d = f(ids.to(torch.int32).to(dev), w.to(dev), local.to(torch.int32).to(dev))
        diff = {k: bool(torch.equal(d[k].cpu().to(cpu[k].dtype), cpu[k])) for k in cpu if k != "item_src"}
        bad = {k: (d[k].cpu().view(-1)[:40].tolist(), cpu[k].view(-1)[:40].tolist()) for k in diff if not diff[k]}
        emit(dict(step="a_tables", match=diff, bad=bad))
    except Exception as e:  # noqa: BLE001
        emit(dict(step="a_tables", error=repr(e)[-400:]))
    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    # c) kernel with CPU tables (no device table builder)
    try:
        lkw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4) if L.get("lr") else {}
        tbd = {k: v.to(dev) for k, v in cpu.items()}
        xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)]).to(dev)
        fk = rt.compile(lambda xa_, *t: MD._kern("ep_decode")[2](xa_, L["up"], L["up_s2t"], L["down"], L["ds"],
                                                                 L["nw"], *t, allrows=True, **lkw))
        out = fk(xa, tbd["item_e"], tbd["item_src"], tbd["item_dst_tok"], tbd["n_iter"], tbd["row_tok"],
                 tbd["row_w"], tbd["row_slot"])
        rt.wait(out)
        emit(dict(step="c_kernel_cpu_tables", rel_err=rt.rel_err(out.cpu(), ref)))
    except Exception as e:  # noqa: BLE001
        emit(dict(step="c_kernel_cpu_tables", error=repr(e)[-400:]))
    import sys
    variants = (sys.argv[1] if len(sys.argv) > 1 else "b").split(",")
    lkw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4) if L.get("lr") else {}
    ke = MD._kern("ep_decode")[2]
    idd, wd, locd = ids.to(torch.int32).to(dev), w.to(dev), local.to(torch.int32).to(dev)
    tbd = {k: v.to(dev) for k, v in cpu.items()}

    def kcall(xa_, tb, **kw):
        return ke(xa_, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"],
                  tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"], allrows=True,
                  **{**lkw, **kw})

    def pad(x_):
        return torch.cat([x_, x_.new_zeros(1, Hd)])

    cases = {
        # the engine's call: device tables (from int64 ids) + kernel in one region
        "b": (lambda h, w_, i: MD.moe_decode_ep(h, w_, i, L), lambda: (x.to(dev), wd, ids.to(dev))),
        # the engine's call with the NKI table kernel
        "b_nkt": (lambda h, w_, i: MD.moe_decode_ep(h, w_, i, L, tables="nki"), lambda: (x.to(dev), wd, ids.to(dev))),
        # same with int32 ids input (no cast in region)
        "b_i32": (lambda h, w_, i, l: kcall(pad(h), moe.ep_tables_dev(i, w_, l, RC=RC)), lambda: (x.to(dev), wd, idd,
                                                                                              locd)),
        # no long-run layouts kwargs (the weights stay lr-laid-out: wrong numbers expected, tests the hang only)
        "b_nolrkw": (lambda h, w_, i, l: ke(pad(h), L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"],
                                            *(lambda t: (t["item_e"], t["item_src"], t["item_dst_tok"], t["n_iter"],
                                                         t["row_tok"], t["row_w"], t["row_slot"]))(
                                                moe.ep_tables_dev(i, w_, l, RC=RC)), allrows=True),
                     lambda: (x.to(dev), wd, idd, locd)),
        # finish=False + route_finish kernel (the C1 / no_router path that works at T=1)
        "b_nofin": (lambda h, w_, i, l: (lambda t: MD._kern("route_finish")[2](
            kcall(pad(h), t, finish=False), L["ds"], L["nw"], t["row_tok"], t["row_w"], t["row_slot"], T=T))(
            moe.ep_tables_dev(i, w_, l, RC=RC)), lambda: (x.to(dev), wd, idd, locd)),
        # CPU tables uploaded, passed through an op in the region (tables become region intermediates)
        "b_cpu_mid": (lambda h, *t: kcall(pad(h), {k: (v + 0) for k, v in zip(
            ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot"), t)}),
            lambda: (x.to(dev), *(tbd[k] for k in ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok",
                                                     "row_w", "row_slot")))),
        # device tables, one live row only (T=8 bucket) -> like C1 but finish=True
        "b_tables_out": (lambda h, w_, i, l: (lambda t: (kcall(pad(h), t), t["n_iter"] + 0))(
            moe.ep_tables_dev(i, w_, l, RC=RC)), lambda: (x.to(dev), wd, idd, locd)),
        # n_iter variants (b_tables_out works: n_iter also returned; b_i32 hangs: n_iter consumed by the kernel only)
        "b_ni_in": (lambda h, w_, i, l, ni: kcall(pad(h), {**moe.ep_tables_dev(i, w_, l, RC=RC), "n_iter": ni}),
                    lambda: (x.to(dev), wd, idd, locd, tbd["n_iter"])),
        "b_ni_mid": (lambda h, w_, i, l: (lambda t: kcall(pad(h), {**t, "n_iter": t["n_iter"] + 0}))(
            moe.ep_tables_dev(i, w_, l, RC=RC)), lambda: (x.to(dev), wd, idd, locd)),
        "b_ni_wide": (lambda h, w_, i, l: (lambda t: kcall(pad(h), {**t, "n_iter": t["n_iter"].repeat(1, 128)}))(
            moe.ep_tables_dev(i, w_, l, RC=RC)), lambda: (x.to(dev), wd, idd, locd)),
        "b_ni_cat": (lambda h, w_, i, l: (lambda t: kcall(pad(h), {**t, "n_iter": torch.cat([t["n_iter"],
                                                                                            t["item_e"]], 0)}))(
            moe.ep_tables_dev(i, w_, l, RC=RC)), lambda: (x.to(dev), wd, idd, locd)),
        "b_out_roww": (lambda h, w_, i, l: (lambda t: (kcall(pad(h), t), t["row_w"] + 0))(
            moe.ep_tables_dev(i, w_, l, RC=RC)), lambda: (x.to(dev), wd, idd, locd)),
    }
    for v in variants:
        if v == "two_regions":
            try:
                ft = rt.compile(lambda i, w_, l: moe.ep_tables_dev(i, w_, l, RC=RC))
                fk2 = rt.compile(lambda xa_, *t: kcall(xa_, dict(zip(("item_e", "item_src", "item_dst_tok", "n_iter",
                                                                      "row_tok", "row_w", "row_slot"), t))))
                for _ in range(5):
                    d = ft(idd, wd, locd)
                    out = fk2(pad(x).to(dev), d["item_e"], d["item_src"], d["item_dst_tok"], d["n_iter"],
                              d["row_tok"], d["row_w"], d["row_slot"])
                rt.wait(out)
                emit(dict(step="two_regions", rel_err=rt.rel_err(out.cpu(), ref)))
            except Exception as e:  # noqa: BLE001
                emit(dict(step="two_regions", error=repr(e)[-400:]))
            continue
        f, args = cases[v]
        try:
            fb = rt.compile(f)
            out = fb(*args())
            out = out[0] if isinstance(out, (tuple, list)) else out
            rt.wait(out)
            emit(dict(step=v, rel_err=rt.rel_err(out.cpu()[:T], ref)))
        except Exception as e:  # noqa: BLE001
            emit(dict(step=v, error=repr(e)[-400:]))


if __name__ == "__main__":
    main()
