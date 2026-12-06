"""Device probe of the torch semantics the v0 NeuronOps regions rely on (one core, inside an ergo-bringup job):
each case compiled with the lite native backend vs eager CPU; prints one JSON line per case."""

from __future__ import annotations

import json
import os
import socket
import sys
import traceback


def main() -> int:
    os.environ["NEURON_RT_VISIBLE_CORES"] = sorted(os.environ.get("NEURON_RT_VISIBLE_CORES", "0").split(","), key=int)[0]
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
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.compile.native_backend import register

    be = register()
    dev = torch.device("neuron:0")
    g = torch.Generator().manual_seed(0)
    xb = torch.randn(8, 64, generator=g).bfloat16()
    wb = torch.randn(64, 64, generator=g).bfloat16()
    xf = torch.randn(8, 64, generator=g)

    def mm_f32(x, w):
        return (x @ w).float()

    def mm_f32_mixed(x, w):
        return (x @ w).float() + 1.0

    def rms(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    def mut(buf, idx, val):
        buf.index_copy_(0, idx, val)
        return buf

    def mut_ret_other(buf, idx, val):
        buf.index_copy_(0, idx, val)
        return buf.sum(0)

    def topk(x):
        return torch.topk(x, 3, dim=-1).indices

    def attn(q, k, pos, kpos):
        s = q @ k.T
        s = s.masked_fill(~(kpos[None, :] <= pos[:, None]), float("-inf"))
        return torch.softmax(s, -1)

    def ar(x):
        return fc.all_reduce(x, "sum", dist.group.WORLD) * 1.0

    def fp8(w8, s):
        return w8.to(torch.bfloat16) * s.to(torch.bfloat16)

    def mut_twice(buf, i1, v1, i2, v2):  # one input mutated twice in one graph (a_out across layers in a block)
        buf.index_copy_(0, i1, v1)
        y = buf.sum()
        buf.index_copy_(0, i2, v2 + y)
        return buf

    def mut_many(bufs, idx, val):  # a list of (K, V) inputs, each mutated (the KV pools of a block)
        for j, (k, v) in enumerate(bufs):
            k.index_copy_(0, idx, val + j)
            v.index_copy_(0, idx, val - j)
        return bufs[0][0].sum()

    def mut_many_read(bufs, idx, val):  # write then read back inside the graph, other layers' buffers too
        acc = 0
        for j, (k, v) in enumerate(bufs):
            k.index_copy_(0, idx, val + j)
            acc = acc + k.index_select(0, idx).sum() + v.sum()
        return acc

    def dictarg(d, x):
        return x * d["a"] + d["b"]

    w8 = (torch.randn(64, 64, generator=g) * 50).clamp(-224, 224).to(torch.float8_e4m3fn)
    sc = torch.full((64,), 0.5)
    cases = {
        "mm_bf16_to_f32": (mm_f32, (xb, wb)), "mm_f32_mixed": (mm_f32_mixed, (xb, wb)), "rms_f32": (rms, (xf,)),
        "index_copy_return_buf": (mut, (torch.zeros(10, 4), torch.tensor([2, 7]), torch.ones(2, 4))),
        "index_copy_return_other": (mut_ret_other, (torch.zeros(10, 4), torch.tensor([2, 7]), torch.ones(2, 4))),
        "topk": (topk, (xf,)),
        "masked_softmax_long_pos": (attn, (xf, xf, torch.arange(8), torch.tensor([0, 1, 2, 3, 1 << 30, 5, 6, 7]))),
        "all_reduce_world1": (ar, (xf,)), "fp8_dequant": (fp8, (w8, sc)),
        "dict_arg": (dictarg, ({"a": torch.full((64,), 2.0), "b": torch.ones(64)}, xf)),
    }
    # multi-mutation cases: compare every mutated buffer after the call
    def bufs(n):
        return [(torch.zeros(10, 4), torch.zeros(10, 4)) for _ in range(n)]

    multi = {
        "mut_twice": (mut_twice, lambda: [torch.zeros(10, 4), torch.tensor([1, 3]), torch.ones(2, 4),
                                          torch.tensor([3, 5]), torch.full((2, 4), 2.0)]),
        "mut_many_16": (mut_many, lambda: [bufs(16), torch.tensor([2, 7]), torch.ones(2, 4)]),
        "mut_many_read_16": (mut_many_read, lambda: [bufs(16), torch.tensor([2, 7]), torch.ones(2, 4)]),
    }
    for name, (f, mk) in multi.items():
        rec = dict(case=name)
        try:
            ca = mk()
            want = f(*ca)
            da = mk()

            def to_dev(a):
                if isinstance(a, list):
                    return [tuple(t.to(dev) for t in kv) if isinstance(kv, tuple) else to_dev(kv) for kv in a]
                return a.to(dev)
            dd = [to_dev(a) for a in da]
            out = torch.compile(f, backend=be, fullgraph=True, dynamic=False)(*dd)
            rec["out_rel_err"] = float((out.to("cpu").float() - want.float()).abs().max())
            errs = []
            if isinstance(ca[0], list):
                for (k0, v0), (k1, v1) in zip(ca[0], dd[0]):
                    errs.append(float((k1.to("cpu") - k0).abs().max()) + float((v1.to("cpu") - v0).abs().max()))
            else:
                errs.append(float((dd[0].to("cpu") - ca[0]).abs().max()))
            rec["buffer_max_abs_err"] = errs
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        print(json.dumps(rec), flush=True)
    for name, (f, args) in cases.items():
        rec = dict(case=name)
        try:
            want = f(*[(dict(a) if isinstance(a, dict) else a.clone()) for a in args])
            dargs = [({k: v.to(dev) for k, v in a.items()} if isinstance(a, dict) else a.to(dev)) for a in args]
            out = torch.compile(f, backend=be, fullgraph=True, dynamic=False)(*dargs)
            rec["out_dtype"], rec["want_dtype"] = str(out.dtype), str(want.dtype)
            got = out.to("cpu")
            if name.startswith("index_copy"):
                rec["buf_after"] = dargs[0].to("cpu").sum().item()
            rec["rel_err"] = float((got.float() - want.float()).norm() / max(want.float().norm(), 1e-30))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            rec["tb"] = traceback.format_exc()[-600:]
        print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
