"""Engine option cp_prefill_flat (attn): an SP prefill step's CP key chunks in ONE region per global layer, one
flat call per chunk over all groups' rows (cp_attn.cp_pre_chunks_body) == the per-chunk regions: engine2's SP prefill
test run with the option on / off (multi-chunk plans forced with ERGO_CP_FLAT_PAGES=4)."""

from __future__ import annotations

import os
import pickle
import socket

import pytest

torch = pytest.importorskip("torch")


def _rank(rank, tp, dp, port, out_path, block, flat):
    os.environ["ERGO_CP_FLAT_PAGES"] = "4"  # (before cp_attn imports: several key chunks per group)
    import functools

    from merlin.serving.ergo.neuron.engine import cp_attn as CPA
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.tests import test_neuron_ops_dp_cpu as T
    assert CPA.FLAT_PAGES == 4
    init0 = NO.NeuronOps.__init__

    @functools.wraps(init0)
    def init(self, *a, **k):
        init0(self, *a, **k)
        self.set_option("cp_prefill_flat", flat)
    NO.NeuronOps.__init__ = init
    calls = [0]
    body0 = CPA.cp_pre_chunks_body

    def counted(*a, **k):
        calls[0] += 1
        return body0(*a, **k)
    CPA.cp_pre_chunks_body = counted
    T._sp_rank(rank, tp, dp, port, out_path, block, True, True)
    if rank == 0:
        out, stats = pickle.load(open(out_path, "rb"))
        with open(out_path, "wb") as f:
            pickle.dump((out, stats, calls[0]), f)


@pytest.mark.parametrize("tp,dp,block", [(2, 4, 1), (2, 4, 4)])
def test_cp_prefill_flat_tokens(tmp_path, tp, dp, block):
    import torch.multiprocessing as mp
    res = {}
    for flat in (0, 1):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"flat{flat}.pkl")
        ctx = mp.get_context("spawn")
        ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, block, flat)) for r in range(tp * dp)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=900)
            assert p.exitcode == 0
        res[flat] = pickle.load(open(out, "rb"))
    assert res[0][2] == 0 and res[1][2] > 0, (res[0][2], res[1][2])  # the batched region really ran (SP steps)
    assert res[1][1].get("sp_prefills") == 1, res[1][1]
    print("CPFLAT calls", res[1][2], "tokens", res[1][0])
    assert res[1][0] == res[0][0]
