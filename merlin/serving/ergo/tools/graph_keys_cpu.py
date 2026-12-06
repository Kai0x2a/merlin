"""Warm-up graph identity check on CPU (engine2): traces NeuronOps' compiled region graphs with the lite backend in CPU
mode inside native_precompile (what warm-up phase A does) on 8 gloo ranks (tp 2 x dp 4, CP over the DP groups, 4
layers, NKI CP kernels traced) and records each graph's NEFF cache key per rank. Phase A precompiles each warm-up case
on ONE rank, so every case's graphs must have the same cache key on every rank (j221: Coll.red's narrow(g * n) made
each DP group's decode graphs different -> phase B compiled serially for hours).

    docker run --rm --network none -v $PWD:/work:ro -v OUT:/ck -v OUT/cache:/cache -w /work -e PYTHONPATH=/work \
        ergo-dev:local python tools/graph_keys_cpu.py /ck '{"block": 4, "cp_fixed_pages": 128}'

Writes OUT/keys_r{rank}_o{order}.json; prints per case IDENTICAL / DIFFER over the ranks. CK_FEED=1 adds a pipelined
pair (a decode step launched async, then one fed [FEED] from it: the plain step-pipelining graphs)."""
import json, os, sys, socket
import torch.multiprocessing as mp

def rank(r, tp, dp, port, order, opts, out):
    os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1",
                      TORCH_NEURONX_NEFF_CACHE_DIR=f"/tmp/neffc{r}")
    import torch, torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=r, world_size=tp * dp)
    from merlin.serving.ergo.reference.config import tiny_config
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.neuron.engine import warmup as WU
    cfg = tiny_config(num_hidden_layers=4, hidden_size=2048, num_attention_heads=16, head_dim=128,
                      num_key_value_heads=2, moe_intermediate_size=256, num_experts=16, num_experts_per_tok=4,
                      vocab_size=512, local_attention_window=512)
    w = tp * dp
    lay = LayoutConfig(name="cpu-cp", replicas=1, attn_tp=tp, attn_dp=dp, moe_ep=w, dense_tp=w, lm_tp=w, cores=w,
                       global_cp_over_dp=True)
    gp, lp = 80, 32
    ops = NeuronOps(cfg, lay, r, Synth(cfg, 3), gp, lp, make_coll(lay, r, cpu=False), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.bfloat16)
    class FD:
        def __str__(self): return "neuron:0"
    ops.dev = FD(); ops._compile(); ops.dev = torch.device("cpu")
    ops.cp_impl = "nki"
    for k, v in opts.items():
        ops.set_option(k, v)
    eng = ErgoEngine(cfg, lay, ops, {lay.attn_coords(r)[0]: ops}, groups=[lay.attn_coords(r)[0]])
    from libtorch_neuronx_lite.compile import native_backend as nb
    keys = []
    lab = {"v": ""}
    fw0 = nb._fw_compiler
    def fw(gm, ex, *a, **k):
        if os.environ.get("CK_DUMP") == lab["v"] and not order:  # FX of one case per rank (diff two ranks)
            open(f"{out}/gm_r{r}.py", "w").write(gm.code)
        o = fw0(gm, ex, *a, **k)
        import hashlib
        import re as _re
        code = _re.sub(r"constant_args_key = -?\d+", "constant_args_key = K", gm.code)  # (a per-process hash)
        keys.append((lab["v"], o.cache_key[:16], [list(x.shape) for x in ex if hasattr(x, "shape")][:6],
                     hashlib.sha1(code.encode()).hexdigest()[:16]))  # (the FX code: graph identity without
        #                                                             source-location metadata)
        return o
    nb._fw_compiler = fw
    cases = [WU.case("decode", 1, 1, 512, 1), WU.case("decode", 8, 1, 512), WU.case("decode", 1, 1, 512), WU.case("prefill", 1, 128, 512), WU.case("sp_prefill", 1, 128, 1024), WU.case("decode", 1, 1, 40000, 1)]
    if order:
        cases = cases[::-1]
    errs = []
    try:  # (keys are recorded at trace time: keep them when the scope exit's compile wait fails)
        with nb.native_precompile():
            for j, c in enumerate(cases):
                lab["v"] = c["label"]
                try:
                    eng.forward(WU.make_batch(c, 100 + j, dp, gp, lp, ops.ns))
                except Exception as e:
                    errs.append((c["label"], repr(e)[:1500]))
            if os.environ.get("CK_FEED"):  # step pipelining: a decode step launched async, then one fed [FEED] from it
                from merlin.serving.ergo.neuron.engine.neuron_ops import FEED
                c = WU.case("decode", 1, 1, 512, 1)
                lab["v"] = "feed:" + c["label"]
                try:
                    b0 = WU.make_batch(c, 200, dp, gp, lp, ops.ns)
                    h = eng.forward(b0, sync=False)
                    b1 = WU.make_batch(c, 201, dp, gp, lp, ops.ns)
                    for s_ in b1.seqs:
                        s_.tokens = [FEED]
                    b1.feed = 200
                    eng.forward(b1, feed=h, sync=False)
                except Exception as e:
                    errs.append((lab["v"], repr(e)[:1500]))
    except Exception as e:
        errs.append(("precompile_exit", repr(e)[:500]))
    if True:
        with open(f"{out}/keys_r{r}_o{order}.json", "w") as f:
            json.dump(dict(keys=keys, errs=errs), f, indent=0)

if __name__ == "__main__":
    out = sys.argv[1]
    opts = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {"block": 4, "cp_fixed_pages": 64}
    for order in (0,):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=rank, args=(r, 2, 4, port, order, opts, out)) for r in range(8)]
        [p.start() for p in ps]; [p.join(1200) for p in ps]
    import collections, glob
    per = collections.defaultdict(dict)
    for f in sorted(glob.glob(f"{out}/keys_r*_o0.json")):
        r = f.split("_r")[1].split("_")[0]
        for lab, k, _ in json.load(open(f))["keys"]:
            per[lab].setdefault(r, []).append(k)
    for lab, v in per.items():
        n = len({tuple(x) for x in v.values()})
        print(lab, "IDENTICAL" if n == 1 else f"DIFFER ({n} variants over {len(v)} ranks)")
