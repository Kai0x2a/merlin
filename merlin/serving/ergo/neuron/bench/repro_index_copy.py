"""Standalone repro (engine2, for the Neuron toolchain team): row placement by `index_copy_` inside ONE compiled
region on Neuron lite, with R rows, compared with the same function run eagerly on CPU.

Observed in the Ergo engine (docs/perf/multirow-block-decode.md, jobs j281 / j285 / j287 / j291): inside multi-layer
decode regions, `a_out.index_copy_(0, rows, y)` chained per layer kept only row 0 right with R >= 2 rows (R = 1 fine);
into a fresh in-graph buffer even the first one broke; one `index_copy_` into a region input per region (per-layer
regions) is right. This file isolates the pattern with no model: one rank, no collectives.

Cases (each its own compiled function; `rows` is a graph input, e.g. [0, 1, ..., R-1] or permuted):
  input1      buf_in.index_copy_(0, rows, y1)                              (one scatter into a region input)
  input2      buf_in.index_copy_(0, rows, y1); then .index_copy_(0, rows, y2) (chained, mutated input)
  input2_use  as input2 but the first result is read between the scatters (a = buf[:R]; z = a * 2; ...)
  fresh1      t = zeros(R + 1, H); t.index_copy_(0, rows, y1)              (into an in-graph buffer)
  outofplace  zeros(R + 1, H).index_copy(0, rows, y1)                      (out-of-place)
  gather      where(keep, cat([y1, 0]).index_select(0, inv), buf)          (the engine's workaround, place_rows)

    python -m merlin.serving.ergo.neuron.bench.repro_index_copy --rows 1,2,8 --out DIR     (one NeuronCore; writes DIR/repro.json)
"""

from __future__ import annotations

import argparse
import json
import os


def cases():
    import torch

    def input1(buf, rows, y1, y2, inv, keep):
        buf.index_copy_(0, rows, y1)
        return buf[: rows.shape[0]] * 1.0

    def input2(buf, rows, y1, y2, inv, keep):
        buf.index_copy_(0, rows, y1)
        buf.index_copy_(0, rows, y2)
        return buf[: rows.shape[0]] * 1.0

    def input2_use(buf, rows, y1, y2, inv, keep):
        buf.index_copy_(0, rows, y1)
        a = buf[: rows.shape[0]]
        z = a * 2.0
        buf.index_copy_(0, rows, y2 + z)
        return buf[: rows.shape[0]] * 1.0

    def fresh1(buf, rows, y1, y2, inv, keep):
        t = torch.zeros_like(buf)
        t.index_copy_(0, rows, y1)
        return t[: rows.shape[0]] * 1.0

    def outofplace(buf, rows, y1, y2, inv, keep):
        return torch.zeros_like(buf).index_copy(0, rows, y1)[: rows.shape[0]] * 1.0

    def gather(buf, rows, y1, y2, inv, keep):
        yz = torch.cat([y1, y1.new_zeros(1, y1.shape[1])])
        return torch.where(keep, yz.index_select(0, inv), buf)[: rows.shape[0]] * 1.0

    return dict(input1=input1, input2=input2, input2_use=input2_use, fresh1=fresh1, outofplace=outofplace,
                gather=gather)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,8")
    ap.add_argument("--hidden", type=int, default=8192)
    ap.add_argument("--cpu", action="store_true", help="compare eager CPU with itself (smoke)")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/repro_index_copy"))
    a = ap.parse_args(argv)
    import torch
    if not a.cpu:
        os.environ.setdefault("NEURON_RT_NUM_CORES", "1")
        os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:%d" % (20000 + os.getpid() % 20000))  # (lite
        #   loads every NEFF through the collectives path)
        import libtorch_neuronx_lite  # noqa: F401
        from libtorch_neuronx_lite.compile.native_backend import register
        be = register()
        dev = torch.device("neuron:0")
        comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
    else:
        dev = torch.device("cpu")
        comp = lambda f: f  # noqa: E731
    os.makedirs(a.out, exist_ok=True)
    res = []
    g = torch.Generator().manual_seed(0)
    for R in [int(x) for x in a.rows.split(",")]:
        H = a.hidden
        for perm in (False, True):
            rows = torch.randperm(R, generator=g) if perm else torch.arange(R)
            y1 = torch.randn(R, H, generator=g)
            y2 = torch.randn(R, H, generator=g)
            buf = torch.randn(R + 1, H, generator=g)
            inv = torch.full((R + 1,), R, dtype=torch.long)
            inv[rows] = torch.arange(R)
            keep = torch.zeros(R + 1, 1, dtype=torch.bool)
            keep[rows] = True
            for name, fn in cases().items():
                ref = fn(buf.clone(), rows, y1, y2, inv, keep)
                f = comp(fn)
                try:
                    got = f(buf.clone().to(dev), rows.to(dev), y1.to(dev), y2.to(dev), inv.to(dev),
                            keep.to(dev)).cpu()
                    d = ((got - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)).tolist()
                    row = dict(case=name, R=R, permuted=perm, max_rel=round(max(d), 6),
                               per_row=[round(x, 6) for x in d][:8])
                except Exception as e:  # noqa: BLE001
                    row = dict(case=name, R=R, permuted=perm, error=repr(e)[:400])
                res.append(row)
                print(json.dumps(row), flush=True)
    with open(os.path.join(a.out, "repro.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
