"""Op accounting, step 1 (scaffold): trace the decode block regions of a small Ergo on CPU (lite backend, CPU mode,
native_precompile, 8 gloo ranks: tp 2 x dp 4, CP4 global layers over the DP groups) and dump rank 0's region graphs:
OUT/graphs.json (per graph: FX nodes with target, name and stack frames) and OUT/g{i}.mlir (the StableHLO the lite
backend lowers to, with source locations). No device, no NTFF. Count them with tools/hloacct.py.

    docker run --rm --network none -v $PWD:/work:ro -v OUT:/ck -v OUT/cache:/cache -w /work -e PYTHONPATH=/work \
        -e ERGO_MOE_ONE_COPY=1 -e ERGO_MOE_PLANES_BF16=1 -e ERGO_MOE_RED_BF16=1 -e ERGO_MOE_SCRATCH_OUT=0 \
        -e ERGO_MOE_WIDE_FIN=0 -e ERGO_DECODE_ROWS=8,64,256,1024 ergo-dev:local python tools/fxdump.py /ck \
        '{"pack_idx": 0, "ship_cache": 0, "reuse_aout": 0, "block": 16, "cp_fixed_pages": 128, "moe_decode": "nki"}'

(the C1 profile's env and engine options; cp_fixed_pages 128 fits the CPU pools; OUT and OUT/cache world-writable:
the image's NKI compile cache lives under /cache). The default case is one decode row
at context 512 in one DP group, padded to the first ERGO_DECODE_ROWS bucket (8 = C1's rows-8 config). 32 layers at
block 16 -> g0 (layers 0-15: embed, dense layer 0) and g1 (layers 16-31: 12 local + 4 global attention, 16 MoE, the
LM head) - g1 is the representative region. The model is Ergo's structure at small width (H 2048, 16 heads / 2 KV
heads of 128, 16 experts top-8 so the decode MoE takes the fused router + tables path), so op counts per layer match
the real model; tensor sizes do not. Rank 0 exits right after dumping --graphs regions (no NEFF compile).
Caveat: Coll.red takes the all-reduce + index_select path at 64 ranks (32 gathered rows % 64 != 0) but reduce-scatter
+ all-gather at 8 ranks: count the MoE world reduction as ONE collective for the real layout."""
import argparse
import json
import os
import socket
import sys
import time
import traceback

import torch.multiprocessing as mp


def rank(r, tp, dp, port, a):
    os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1",
                      TORCH_NEURONX_NEFF_CACHE_DIR=f"/tmp/neffc{r}", TORCH_NEURONX_ATEN_HIERARCHY="1")
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=r, world_size=tp * dp)
    import merlin.serving.ergo.neuron.ops.moe_tables_nki as MT
    _tb = MT.tables_body  # CPU-sim trace only: the fused router kernel's RC arrives as 0 under the simulator
    MT.tables_body = lambda idf, wsb, lrep, RC, rmask=None: _tb(idf, wsb, lrep,
                                                               RC or min(lrep.shape[1], 8) * idf.shape[0], rmask)
    import torch
    from merlin.serving.ergo.reference.config import tiny_config
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.neuron.engine import warmup as WU
    cfg = tiny_config(num_hidden_layers=a.layers, hidden_size=2048, num_attention_heads=16, head_dim=128,
                      num_key_value_heads=2, moe_intermediate_size=256, num_experts=16, num_experts_per_tok=8,
                      vocab_size=512, local_attention_window=512)
    w = tp * dp
    lay = LayoutConfig(name="cpu-cp", replicas=1, attn_tp=tp, attn_dp=dp, moe_ep=w, dense_tp=w, lm_tp=w, cores=w,
                       global_cp_over_dp=True)
    gp, lp = 80, 32
    ops = NeuronOps(cfg, lay, r, Synth(cfg, 3), gp, lp, make_coll(lay, r, cpu=False), torch.device("cpu"),
                    log=lambda *x: None, mm_dtype=torch.bfloat16)

    class FD:  # compile the regions as for a Neuron device (lite native backend), then run on CPU
        def __str__(self):
            return "neuron:0"
    ops.dev = FD()
    ops._compile()
    ops.dev = torch.device("cpu")
    ops.cp_impl = "nki"
    for k, v in json.loads(a.opts).items():
        ops.set_option(k, v)
    eng = ErgoEngine(cfg, lay, ops, {lay.attn_coords(r)[0]: ops}, groups=[lay.attn_coords(r)[0]])
    from libtorch_neuronx_lite.compile import native_backend as nb
    from libtorch_neuronx_lite._compiler.compiler import fx_to_stablehlo
    graphs, fw0 = [], nb._fw_compiler

    def fw(gm, ex, *x, **k):
        if r == 0:
            nodes = []
            for n in gm.graph.nodes:
                if n.op not in ("call_function", "call_method"):
                    continue
                st = [ln.strip() for ln in (n.meta.get("stack_trace") or "").splitlines()
                      if ln.strip().startswith("File") and ", in " in ln and "line " in ln]
                nodes.append(dict(t=str(n.target), name=n.name,
                                  st=[f.split(", in ")[-1] + "@" + f.split('"')[1].split("/")[-1] + ":"
                                      + f.split("line ")[1].split(",")[0] for f in st]))
            i = len(graphs)
            graphs.append(dict(n=len(nodes), inputs=len([t for t in ex if hasattr(t, "shape")]), nodes=nodes))
            json.dump(graphs, open(f"{a.out}/graphs.json", "w"))
            try:
                import copy
                art = fx_to_stablehlo(copy.deepcopy(gm), ex)
                open(f"{a.out}/g{i}.mlir", "w").write(art._mlir_module.operation.get_asm(enable_debug_info=True))
            except Exception:
                open(f"{a.out}/g{i}.err", "w").write(traceback.format_exc()[-3000:])
            print(f"graph {i}: {len(nodes)} FX nodes -> {a.out}/g{i}.mlir", flush=True)
            if a.graphs and len(graphs) >= a.graphs:
                os._exit(0)
        return fw0(gm, ex, *x, **k)
    nb._fw_compiler = fw
    kind, B, ng, ctx, n = a.case.split(",")
    try:
        with nb.native_precompile():
            eng.forward(WU.make_batch(WU.case(kind, int(B), int(ng), int(ctx), int(n)), 100, dp, gp, lp, ops.ns))
    except Exception:
        if r == 0:
            open(f"{a.out}/err.txt", "w").write(traceback.format_exc()[-3000:])
    if r == 0:
        os._exit(0)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out")
    p.add_argument("opts", nargs="?", default='{"block": 16, "cp_fixed_pages": 128, "moe_decode": "nki"}',
                   help="engine options (JSON), as NeuronOps.set_option takes them")
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--case", default="decode,1,1,512,1", help="warmup.case(kind, B, groups, ctx, n)")
    p.add_argument("--graphs", type=int, default=2, help="stop after this many region graphs (0: all)")
    p.add_argument("--timeout", type=int, default=1500)
    a = p.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=rank, args=(r, 2, 4, port, a)) for r in range(8)]
    for q in ps:
        q.start()
    t0 = time.time()
    while ps[0].is_alive() and time.time() - t0 < a.timeout:  # rank 0 is the only one that matters
        time.sleep(2)
    for q in ps:
        if q.is_alive():
            q.terminate()
    ok = os.path.exists(f"{a.out}/graphs.json")
    print("done" if ok else f"no graphs (see {a.out}/err.txt)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
