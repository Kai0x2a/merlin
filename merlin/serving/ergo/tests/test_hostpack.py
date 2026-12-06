"""hostpack: a step's index pytree in one buffer per dtype, unpacked exactly; the spec is hashable and depends only on
shapes (rank-uniform region graphs)."""
import torch

from merlin.serving.ergo.neuron.engine.hostpack import map_tensors, pack, unpack


def test_pack_roundtrip_and_spec():
    tree = {"idx": [{"local": [torch.arange(4), torch.ones(4, 2), torch.zeros(2, 3, dtype=torch.int32)],
                     "cp": {"wslot": torch.tensor([7, 8]), "rep": {"lensT": torch.rand(3, 2)}, "flag": True}}],
            "rmask": torch.ones(4, 1), "head": torch.tensor([3])}
    bufs, spec = pack(tree)
    assert set(bufs) == {"int64", "float32", "int32"} and all(b.dim() == 1 for b in bufs.values())
    hash(spec)
    out = unpack(bufs, spec)
    flat_a, flat_b = [], []
    map_tensors(tree, lambda p, t: flat_a.append((p, t)))
    map_tensors(out, lambda p, t: flat_b.append((p, t)))
    assert [p for p, _ in flat_a] == [p for p, _ in flat_b]
    assert all(torch.equal(a, b) and a.dtype == b.dtype for (_, a), (_, b) in zip(flat_a, flat_b))
    assert out["idx"][0]["cp"]["flag"] is True
    tree2 = map_tensors(tree, lambda p, t: t + 1 if t.dtype != torch.bool else t)  # other values, same shapes
    assert pack(tree2)[1] == spec


def test_pack_idx_off_by_default():
    """Interim (j239 C32 token check): block regions ship per-tensor unless pack_idx=1 is set explicitly."""
    import inspect

    from merlin.serving.ergo.neuron.engine import neuron_ops
    src = inspect.getsource(neuron_ops.NeuronOps.block)
    assert 'self.options.get("pack_idx", 0)' in src


def test_ship_cache_and_aout_reuse_off_by_default():
    import inspect

    from merlin.serving.ergo.neuron.engine import neuron_ops
    assert 'self.options.get("ship_cache", 0)' in inspect.getsource(neuron_ops.NeuronOps._ship)
    assert 'self.options.get("reuse_aout", 0)' in inspect.getsource(neuron_ops.NeuronOps.begin)


def test_step_threads_default_one():
    import inspect

    from merlin.serving.ergo.neuron.engine import neuron_ops
    assert 'os.environ.get("ERGO_STEP_THREADS", "1")' in inspect.getsource(neuron_ops.NeuronOps.begin)
