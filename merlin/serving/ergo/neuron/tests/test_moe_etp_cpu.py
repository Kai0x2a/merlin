"""Expert-TP MoE in the engine (moe_tp > 1, `engine/moe_etp.py`), multi-rank CPU emulation (gloo): the torch region
ops with each expert's intermediate split over the moe_tp ranks give RefOps' tokens on the same synthetic weights."""

from __future__ import annotations

import pickle
import socket

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.tests import test_neuron_ops_dp_cpu as D  # noqa: E402


def _layout(tp, dp, mtp):
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    w = tp * dp
    return LayoutConfig(name=f"cpu-tp{tp}dp{dp}-etp{mtp}", replicas=1, attn_tp=tp, attn_dp=dp, moe_ep=w // mtp,
                        moe_tp=mtp, dense_tp=w, lm_tp=w, cores=w)


def _rank(rank, tp, dp, mtp, port, out_path, block=1):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = D._cfg(), _layout(tp, dp, mtp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), 32, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.float32)
    ops.set_option("block", block)
    moe_layers = [i for i in range(cfg.num_hidden_layers) if cfg.is_moe(i)]
    assert moe_layers and all(ops.L[i]["ups"].shape[-1] == cfg.moe_intermediate_size // mtp for i in moe_layers)
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    sched = Scheduler(D._prof(), dp)
    D._requests(sched, cfg)
    rec = []
    while (b := sched.schedule()) is not None:
        t = eng.forward(b)
        sched.complete(b, t)
        rec.append((b, t))
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump(rec, f)
    dist.barrier()


@pytest.mark.parametrize("tp,dp,mtp,block", [(2, 2, 2, 1), (2, 2, 4, 1), (2, 2, 2, 4)])
def test_etp_matches_refops(tmp_path, tp, dp, mtp, block):
    import torch.multiprocessing as mp
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine, KVPools, RefOps
    from merlin.serving.ergo.neuron.engine.synth import Synth, reference_from_synth

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "rec.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, mtp, port, out, block)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=600)
        assert p.exitcode == 0
    rec = pickle.load(open(out, "rb"))
    cfg = D._cfg()
    ref = ErgoEngine(cfg, D._layout(1, 1), RefOps(reference_from_synth(Synth(cfg, 3))),
                     {g: KVPools(cfg, 32, 32, cfg.num_key_value_heads, torch.float32) for g in range(dp)},
                     groups=list(range(dp)))
    for b, t in rec:
        assert ref.forward(b) == t, (b.step, b.kind)
    assert len(rec) > 5
