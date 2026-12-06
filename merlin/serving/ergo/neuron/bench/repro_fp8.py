"""FP8 (float8_e4m3fn) global-KV conversions on Neuron lite vs eager CPU (engine2, j364: the FP8 truncated cp_check
failed 0/12 on device while BF16 passed j209). One NeuronCore, no collectives. Cases, each its own compiled region:

  enc      x -> clamp(x / s, +-M).to(float8_e4m3fn).view(uint8)         (the KV write: kvquant.quantize + uint8 pool)
  dec      uint8 bytes (CPU-encoded) -> .view(float8_e4m3fn).float()      (the KV read: cp_attn._f32)
  rt       enc then dec in one region
  for M in 448 (E4M3FN max, today's kvquant.E4M3_MAX) and 240 (IEEE-style E4M3 max: no top-exponent codes).
  pages_dq attn's NKI page_gather_dq_kernel on CPU-encoded pages vs the CPU dequant (when the kernel imports).

    python -m merlin.serving.ergo.neuron.bench.repro_fp8 --out DIR          (writes DIR/repro_fp8.json)
"""

from __future__ import annotations

import argparse
import json
import os


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/repro_fp8"))
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    import torch
    F8 = torch.float8_e4m3fn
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
    x = torch.randn(a.rows, a.dim, generator=g) * 3.0
    res = []

    def stats(name, got, ref):
        got, ref = got.float(), ref.float()
        bad = (~torch.isfinite(got)).sum().item()
        fin = torch.isfinite(got)
        d = ((got - ref).abs() * fin).amax().item()
        rel = ((got - ref) * fin).norm().item() / max(ref.norm().item(), 1e-30)
        row = dict(case=name, nonfinite=int(bad), max_abs=round(d, 6), rel=round(rel, 6))
        print(json.dumps(row), flush=True)
        res.append(row)

    for M in (448.0, 240.0):
        s = torch.clamp(x.abs().amax(-1) / M, min=2.0 ** -60)

        def enc(xx, ss):
            return torch.clamp(xx / ss[:, None], -M, M).to(F8).view(torch.uint8)

        def dec(bb):
            return bb.view(F8).float()

        def rt(xx, ss):
            return torch.clamp(xx / ss[:, None], -M, M).to(F8).view(torch.uint8).view(F8).float() * ss[:, None]

        ref_b = enc(x, s)
        ref_f = dec(ref_b)
        try:
            got_b = comp(enc)(x.to(dev), s.to(dev)).cpu()
            eq = (got_b == ref_b).float().mean().item()
            row = dict(case=f"enc_M{int(M)}", bytes_equal_frac=round(eq, 6),
                       examples=[(int(r), int(c_)) for r, c_ in zip(ref_b.view(-1)[:8].tolist(),
                                                                       got_b.view(-1)[:8].tolist())])
            print(json.dumps(row), flush=True)
            res.append(row)
        except Exception as e:  # noqa: BLE001
            res.append(dict(case=f"enc_M{int(M)}", error=repr(e)[:400]))
        try:
            stats(f"dec_M{int(M)}", comp(dec)(ref_b.to(dev)).cpu(), ref_f)
        except Exception as e:  # noqa: BLE001
            res.append(dict(case=f"dec_M{int(M)}", error=repr(e)[:400]))
        try:
            stats(f"rt_M{int(M)}", comp(rt)(x.to(dev), s.to(dev)).cpu(), rt(x, s))
        except Exception as e:  # noqa: BLE001
            res.append(dict(case=f"rt_M{int(M)}", error=repr(e)[:400]))
        # the NKI dequant gather (attn) on CPU-encoded pages
        if not a.cpu:
            try:
                from merlin.serving.ergo.neuron.ops.kv_pages import page_gather_dq_kernel  # noqa: F401
                from merlin.serving.ergo.neuron.engine import cp_attn as CPA
                k = CPA.kernels()
                PG = 128
                P = max(2, a.rows // PG)
                pool = ref_b[:P * PG].reshape(P, PG, a.dim)
                sc = s[:P * PG].reshape(P, PG)
                ids = torch.arange(P, dtype=torch.int32).reshape(P, 1)
                f = comp(lambda pl, sl, ii: k["pages_dq"][2](pool=pl, scales=sl, ids=ii))
                got = f(pool.to(dev), sc.to(dev), ids.to(dev)).cpu().float()
                stats(f"pages_dq_M{int(M)}", got, (dec(pool) * sc[..., None]).to(torch.bfloat16))
            except Exception as e:  # noqa: BLE001
                res.append(dict(case=f"pages_dq_M{int(M)}", error=repr(e)[:400]))
    with open(os.path.join(a.out, "repro_fp8.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
