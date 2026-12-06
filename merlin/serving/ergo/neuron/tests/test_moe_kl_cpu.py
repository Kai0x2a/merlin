"""One expert copy (engine/moe_kl.py): engine option moe_prefill=nki on a multi-rank CPU emulation (gloo ranks, the
NKI kernels in the NKI simulator): the torch expert copies are dropped, prefill MoE runs the NKI option-A path
(prefill kernel -> all-to-all -> owner sum), decode MoE the torch body reading the kernel layout (per layer and in
block regions). Compared with the default torch run on the same synthetic weights: same tokens, hidden states
within bf16 rounding of the kernels' activations."""

from __future__ import annotations

import os
import pickle
import random
import socket
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nki")


def _cfg(top8=False, e16=False):
    from merlin.serving.ergo.reference.config import tiny_config
    # kernel-compatible sizes: H a multiple of 2048 (prefill down passes), expert I / 2 a multiple of 128
    return tiny_config(num_hidden_layers=2, hidden_size=2048, num_attention_heads=16, head_dim=128,
                       num_key_value_heads=2, moe_intermediate_size=256,
                       num_experts=16 if (e16 or not top8) else 32,
                       num_experts_per_tok=8 if top8 else 4, vocab_size=512, local_attention_window=512)


def _layout(tp, dp):
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    w = tp * dp
    return LayoutConfig(name=f"cpu-tp{tp}dp{dp}", replicas=1, attn_tp=tp, attn_dp=dp, moe_ep=w, dense_tp=w, lm_tp=w,
                        cores=w)


def _rank(rank, tp, dp, port, out_path, opts):
    os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1")
    if dict(opts).get("one_copy"):  # the kernel-layout copy built at load (no torch copy ever on the device)
        os.environ["ERGO_MOE_ONE_COPY"] = "1"
    if dict(opts).get("shared_group"):  # shared expert over the group's attn_tp ranks
        os.environ["ERGO_SHARED_GROUP"] = "1"
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=tp * dp)
    from merlin.serving.ergo.neuron.engine.model import ErgoEngine
    from merlin.serving.ergo.neuron.engine.neuron_ops import NeuronOps, make_coll
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.service import settings as S
    from merlin.serving.ergo.service.scheduler import Scheduler
    cfg, lay = _cfg(bool(dict(opts).get("top8")), bool(dict(opts).get("e16"))), _layout(tp, dp)
    ops = NeuronOps(cfg, lay, rank, Synth(cfg, 3), 32, 32, make_coll(lay, rank, cpu=True), torch.device("cpu"),
                    log=lambda *a: None, mm_dtype=torch.bfloat16)
    for k, v in opts:
        if k in ("one_copy", "top8", "shared_group", "e16", "rows8", "dec_RC", "chunk", "lens"):
            continue
        if k == "dump":  # ERGO_MOE_DUMP_IDS
            from merlin.serving.ergo.neuron.engine import moe_kl as _mk
            _mk.DUMP_DIR, _mk.DUMP_FLUSH = v, 1  # (spawned ranks skip atexit: flush every call)
            continue
        if k in ("red_bf16", "planes_bf16", "dec_gath1", "dec_red_bf16", "fused_ep", "prefill_det", "local_router",
                 "split_gather", "nozero", "fp8x"):
            from merlin.serving.ergo.neuron.engine import moe_kl as _mk
            setattr(_mk, {"red_bf16": "DENSE_RED_BF16", "planes_bf16": "DENSE_PLANES_BF16",
                          "dec_gath1": "DECODE_GATH1", "dec_red_bf16": "DECODE_RED_BF16",
                          "fused_ep": "DECODE_FUSED_EP", "prefill_det": "PREFILL_DET",
                          "local_router": "PREFILL_LOCAL_ROUTER", "split_gather": "PREFILL_SPLIT_GATHER",
                          "nozero": "PREFILL_NOZERO", "fp8x": "PREFILL_FP8_X"}[k],
                    int(v) if k == "fused_ep" else bool(v))
            continue
        ops.set_option(k, v)
    if dict(opts).get("moe_prefill") in ("nki", "nki1", "nki2") or dict(opts).get("moe_decode") == "nki":
        assert all("ups" not in ops.L[i] for i in range(cfg.num_hidden_layers) if cfg.is_moe(i))  # one copy
    n_nki = [0]
    from merlin.serving.ergo.neuron.engine import moe_kl
    mode_ = dict(opts).get("moe_prefill")
    real = ops._moe_nki if mode_ not in ("nki1", "nki2") else None
    real1 = moe_kl.kl_prefill_one_region if mode_ == "nki1" else moe_kl.kl_prefill_dense

    n_dec = [0]
    from merlin.serving.ergo.neuron.engine import moe_kl as _mkd
    real_dec = _mkd.moe_decode_kl_body

    def counted_dec(*a, **k):
        n_dec[0] += 1
        return real_dec(*a, **k)
    _mkd.moe_decode_kl_body = counted_dec
    if dict(opts).get("moe_decode") == "nki":  # per-layer regions are bound at init: rebind
        ops.r_moe_dec_kl = counted_dec

    def counted(*a, **k):
        n_nki[0] += 1
        return real(*a, **k)
    if real is not None:
        ops._moe_nki = counted
    else:
        def counted1(*a, **k):
            n_nki[0] += 1
            return real1(*a, **k)
        if mode_ == "nki1":
            moe_kl.kl_prefill_one_region = counted1
        else:
            moe_kl.kl_prefill_dense = counted1
        real_b = moe_kl.moe_prefill_region_body if mode_ == "nki1" else moe_kl.moe_prefill_dense_body

        def counted_b(*a, **k):
            n_nki[0] += 1
            return real_b(*a, **k)
        if mode_ == "nki1":
            moe_kl.moe_prefill_region_body = counted_b
        else:
            moe_kl.moe_prefill_dense_body = counted_b
    dec_RC = [0]
    if dict(opts).get("dec_RC"):  # the largest compact row count of an EP decode kernel pass (moe_decode_ep tables)
        from merlin.serving.ergo.neuron.ops import moe_device as _MD
        real_tb = _MD.decode_tables

        def counted_tb(ids, w, local, RC, *a, **k):
            dec_RC[0] = max(dec_RC[0], RC)
            return real_tb(ids, w, local, RC, *a, **k)
        _MD.decode_tables = counted_tb
    g = lay.attn_coords(rank)[0]
    eng = ErgoEngine(cfg, lay, ops, {g: ops}, groups=[g])
    eng.keep_hidden = True
    rows8 = bool(dict(opts).get("rows8"))
    prof = replace(S.PROFILES["STUB"], global_pages=31, local_pages=31, max_seqs=8 if rows8 else 3,
                   prefill_chunk=int(dict(opts).get("chunk", 512)),
                   max_decode_rows=8 if rows8 else 4, max_context=4096)
    sched = Scheduler(prof, dp)
    rng = random.Random(0)
    # rows8: 8 decode rows per group, long and short contexts mixed (one copy per group of each kind)
    lens = [300 if j % 2 == 0 else 24 for j in range(8 * dp)] if rows8 else (90, 40, 130)
    if dict(opts).get("lens"):  # "n1,n2,...": these prompts only (one request -> one DP group, the others empty)
        lens = [int(v) for v in str(dict(opts)["lens"]).split(",")]
    for rid, n in enumerate(lens):
        sched.add(rid, [rng.randrange(3, cfg.vocab_size) for _ in range(n)], 3, ignore_eos=True)
    rec = []
    while (b := sched.schedule()) is not None:
        t = eng.forward(b)
        sched.complete(b, t)
        rec.append((b.kind, t, None if eng.last_hidden is None else eng.last_hidden.clone()))
        eng.last_hidden = None
    assert (n_nki[0] > 0) == (dict(opts).get("moe_prefill") in ("nki", "nki1", "nki2")), n_nki
    assert dec_RC[0] == dict(opts).get("dec_RC", 0), dec_RC
    assert (n_dec[0] > 0) == (dict(opts).get("moe_decode") == "nki"), n_dec  # the NKI decode path really ran  # the NKI prefill path really ran
    if rank == 0:
        with open(out_path, "wb") as f:
            pickle.dump(rec, f)
    dist.all_reduce(torch.zeros(1))  # dist.barrier fails once the lite runtime is imported


def _run(tmp_path, tag, opts, tp=2, dp=2):
    import torch.multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / f"{tag}.pkl")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, tp, dp, port, out, opts)) for r in range(tp * dp)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=1200)
        assert p.exitcode == 0
    return pickle.load(open(out, "rb"))


@pytest.mark.parametrize("block,mode,bp,rb", [(1, "nki", 1, 0), (2, "nki", 1, 0), (1, "nki1", 1, 0),
                                              (2, "nki1", 2, 0), (1, "nki2", 1, 0), (2, "nki2", 2, 0),
                                              (1, "nki2", 1, 1), (2, "nki2", 2, 3)])
def test_nki_prefill_one_copy_matches_torch(tmp_path, block, mode, bp, rb):
    """bp: block_prefill (nki1 only: the one-region prefill MoE also runs inside multi-layer prefill regions)."""
    from merlin.serving.ergo.neuron.engine import model as M
    import inspect
    if bp > 1 and f'"{mode}"' not in inspect.getsource(M):
        pytest.skip("model.py does not let moe_prefill=nki1 prefill steps into blocks yet (scaffold patch)")
    ref = _run(tmp_path, "torch", (("block", block),))
    got = _run(tmp_path, "nki", (("block", block), ("block_prefill", bp), ("moe_prefill", mode),
                                 ("red_bf16", rb & 1), ("planes_bf16", rb >> 1)))
    assert [k for k, _, _ in got] == [k for k, _, _ in ref] and any(k != "decode" for k, _, _ in ref)
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("block,pre,oc", [(1, "torch", 0), (2, "torch", 0), (2, "nki2", 0), (2, "nki2", 1),
                                          (2, "torch", 2)])
def test_nki_decode_one_copy_matches_torch(tmp_path, block, pre, oc):
    """moe_decode=nki: the NKI EP decode kernel (simulator) on the kernel-layout copy, per layer (block 1) and in the
    whole-step decode block (block 2 = every layer of the 2-layer model), alone and with the nki2 prefill MoE."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    ref = _run(tmp_path, "torch", (("block", block),))
    # oc 1: ERGO_MOE_ONE_COPY (load-time kernel copy) + NKI decode / prefill; oc 2: load-time copy with the default
    # torch MoE everywhere (moe_kl's torch body on the kernel copy)
    opts = (("block", block), ("one_copy", oc > 0))
    if oc != 2:
        opts += (("moe_decode", "nki"), ("moe_prefill", pre))
    got = _run(tmp_path, "nkidec", opts)
    assert [k for k, _, _ in got] == [k for k, _, _ in ref] and any(k == "decode" for k, _, _ in ref)
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("det,lr,sg,nz", [(0, 0, 0, 0), (1, 1, 0, 0), (1, 1, 1, 0), (1, 1, 0, 1)])
def test_nki2_prefill_nki_router_matches_torch(tmp_path, det, lr, sg, nz):
    """Ergo's router shape (top-8, sqrt(8) scaling): nki2 prefill routes the gathered rows with the NKI router kernel
    (`ergo_router_rows`, simulator) instead of the torch router; same tokens as the torch MoE run."""
    from merlin.serving.ergo.neuron.engine import moe_kl
    assert moe_kl.PREFILL_NKI_ROUTER
    ref = _run(tmp_path, "torch8", (("top8", 1),))
    got = _run(tmp_path, "nki8", (("top8", 1), ("moe_prefill", "nki2"), ("prefill_det", det), ("planes_bf16", det),
                                  ("local_router", lr), ("split_gather", sg), ("nozero", nz)))
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("g1,rb,fe", [(1, 0, 0), (0, 0, 0), (1, 1, 0), (1, 0, 1), (1, 0, 2)])
def test_nki_decode_fused_router_matches_torch(tmp_path, g1, rb, fe):
    """Ergo's router shape (top-8): moe_decode=nki routes with the fused NKI router + work-table kernel (simulator),
    per layer and in the whole-step decode block, one kernel-layout copy at load; same tokens as torch MoE.
    g1: rows + row mask in one all-gather (DECODE_GATH1, default) or two; rb: bf16 [routed | shared] reduction."""
    from merlin.serving.ergo.neuron.engine import moe_kl
    assert moe_kl.DECODE_FUSED_ROUTER
    ref = _run(tmp_path, "torch8d", (("top8", 1), ("block", 2)))
    got = _run(tmp_path, "nki8d", (("top8", 1), ("block", 2), ("one_copy", 1), ("moe_decode", "nki"),
                                   ("dec_gath1", g1), ("dec_red_bf16", rb), ("fused_ep", fe)))
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("dec,pre,block", [("torch", "torch", 1), ("nki", "nki2", 2)])
def test_shared_group_matches_torch(tmp_path, dec, pre, block):
    """ERGO_SHARED_GROUP=1: the shared expert sliced over each DP group's attn_tp ranks (own rows, attn_tp all-reduce;
    the world reduction carries the routed partial only) - same tokens as the default torch MoE, with the torch MoE
    body (one copy) and with nki2 prefill + NKI decode (Ergo top-8 shape, kernels in the simulator)."""
    ref = _run(tmp_path, "ref", (("top8", 1), ("block", block)))
    got = _run(tmp_path, "sg", (("top8", 1), ("block", block), ("one_copy", 1), ("shared_group", 1),
                                ("moe_decode", dec), ("moe_prefill", pre)))
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("fused", [1, 0])
def test_nki_decode_block_rows8_rc128(tmp_path, fused, monkeypatch):
    """engine2's j261 shape: dp 4, 8 decode rows per group (T 32), E_L 4 -> RC = 128 exactly (the fused router +
    tables path at its boundary), the NKI decode MoE inside a 2-layer decode block (block_body moe_fn), long (300)
    and short (24) context rows mixed in every group; vs the per-layer NKI path and the torch MoE reference.
    fused 0: ERGO_MOE_FUSED_ROUTER=0 (torch router + torch tables, same EP kernel)."""
    monkeypatch.setenv("ERGO_MOE_FUSED_ROUTER", str(fused))
    base = (("top8", 1), ("e16", 1), ("rows8", 1))
    ref = _run(tmp_path, "ref8", base + (("block", 2),), tp=1, dp=4)
    lay1 = _run(tmp_path, "lay8", base + (("block", 1), ("one_copy", 1), ("moe_decode", "nki")), tp=1, dp=4)
    blk = _run(tmp_path, "blk8", base + (("block", 2), ("one_copy", 1), ("moe_decode", "nki")), tp=1, dp=4)
    assert sum(k == "decode" for k, _, _ in ref) >= 2
    for got in (lay1, blk):
        for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
            assert t1 == t0, kind
            if h0 is not None:
                err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
                assert err < 2e-2, (kind, err)


def _ax_rank(rank, port, out_path):
    os.environ.update(NEURON_PLATFORM_TARGET_OVERRIDE="trn2", NEURON_LIBTORCH_CPU_MODE="1", NKI_SIMULATOR="1")
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4)
    from merlin.serving.ergo.neuron.engine import moe_kl
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    dp, R, H, I, E, E_L = 4, 2, 2048, 256, 16, 4
    g = torch.Generator().manual_seed(5)
    up, down = rand_fp8(g, E_L * 4, H, I), rand_fp8(g, E_L * 4, I, H)
    us, ds = rand_pow2(g, E_L * 4, I, lo=-14, hi=-10), rand_pow2(g, E_L * 4, H, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L * 4, H, generator=g)
    gate = (torch.randn(H, E, generator=g) * 0.05).to(torch.bfloat16)
    loc = list(range(rank * E_L, (rank + 1) * E_L))
    L = MD.ep_layer_weights(up, us, down, ds, nw, gate, torch.zeros(E), loc)
    n = {k: 1 + 0.1 * torch.randn(H, generator=g) for k in ("post_attention_norm", "ffn_norm", "shared_norm",
                                                              "post_ffn_norm")}
    n.update(post_attention_residual=torch.zeros(H), post_ffn_residual=torch.zeros(H), router_bias=torch.zeros(E))
    sh_up_T = (0.02 * torch.randn(H // 4, H, generator=g)).to(torch.bfloat16)[rank * 128:(rank + 1) * 128]
    sh_down = (0.02 * torch.randn(H // 4, H, generator=g)).to(torch.bfloat16)[rank * 128:(rank + 1) * 128]
    xs = torch.randn(dp * R, H, generator=g)
    as_ = torch.randn(dp * R, H, generator=g)
    rm_all = torch.tensor([[1.0], [1.0], [1.0], [0.0], [1.0], [0.0], [1.0], [1.0]])
    x, a, rmask = xs[rank * R:(rank + 1) * R], as_[rank * R:(rank + 1) * R], rm_all[rank * R:(rank + 1) * R]

    def gath(t):
        out = [torch.empty_like(t) for _ in range(dp)]
        dist.all_gather(out, t.contiguous())
        return torch.cat(out)

    def red(t):
        t = t.clone()
        dist.all_reduce(t)
        return t[rank * R:(rank + 1) * R]

    own = lambda t: t[rank * R:(rank + 1) * R]  # noqa: E731
    kw = dict(top_k=8, scaling=8 ** 0.5, gath=gath, red=red)
    y0 = moe_kl.moe_decode_kl_body(x, a, n, gate, rmask, L, sh_up_T, sh_down, rm_all=rm_all, **kw)
    y1 = moe_kl.moe_decode_kl_body(None, None, n, gate, rmask, L, sh_up_T, sh_down, rm_all=rm_all,
                                   ax_all=torch.cat([as_, xs], dim=1), own=own, **kw)
    if rank == 0:
        torch.save(dict(y0=y0, y1=y1), out_path)
    dist.all_reduce(torch.zeros(1))  # (dist.barrier needs an accelerator hook in CPU mode)


def test_decode_ax_all_matches_gathered(tmp_path):
    """The decode collective restructure's MoE input: ax_all ([a | x] of every DP group's rows, as one world
    all-reduce on the attention side gives them) + Coll.own == the per-group (x, a) + all-gather path, 4 gloo ranks
    (dp 4), the fused router + EP decode kernel in the simulator, padding rows in the step mask."""
    import multiprocessing as mp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "ax.pt")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_ax_rank, args=(r, port, out)) for r in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(600)
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    d = torch.load(out)
    assert torch.equal(d["y0"], d["y1"]), (d["y0"] - d["y1"]).abs().max()


def test_decode_dump_ids(tmp_path):
    """ERGO_MOE_DUMP_IDS: the fused decode path records each rank's [n_items, item slots] per MoE layer call (in-region
    ring write, per layer and in blocks); the rank files' items match the routing of the steps (every routed real row
    gives items somewhere; n_items = the listed slots)."""
    d = str(tmp_path / "dump")
    got = _run(tmp_path, "dump", (("top8", 1), ("block", 2), ("one_copy", 1), ("moe_decode", "nki"), ("dump", d)))
    assert any(k == "decode" for k, _, _ in got)
    files = sorted(os.listdir(d))
    assert len(files) == 4, files
    tot = 0
    for f in files:
        r = torch.load(os.path.join(d, f))
        for i, v in r.items():
            if not isinstance(i, int):
                continue
            ring, cnt = v
            assert cnt > 0
            rows = ring[:cnt]
            n = rows[:, 0]
            assert bool((n >= 0).all())
            for row in rows:
                k = int(row[0])
                assert bool((row[1:1 + min(k, 7)] >= 0).all()), row
            tot += int(n.sum())
    assert tot > 0


def test_nki2_prefill_fp8_x_close_to_bf16(tmp_path):
    """ERGO_MOE_PREFILL_FP8_X: E4M3 rows gathered (uint8 bits) and fed to the kernel's double_row up projection, the
    shared expert on the dequantized rows - the prefill hidden stays within the E4M3 error of the bf16 nki2 run
    (relaxed numerics: tokens may differ, the fr gate decides)."""
    base = (("top8", 1), ("moe_prefill", "nki2"), ("prefill_det", 1))
    ref = _run(tmp_path, "bf", base)
    got = _run(tmp_path, "f8", base + (("fp8x", 1),))
    n = 0
    for (kind, _, h1), (_, _, h0) in zip(got, ref):
        if kind == "prefill" and h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert 1e-4 < err < 6e-2, err
            n += 1
    assert n >= 1


@pytest.mark.parametrize("one_pass", [1, 0])
def test_nki_decode_rows32_max_rows(tmp_path, one_pass, monkeypatch):
    """ERGO_MOE_DECODE_MAX_ROWS=32 (C32 batched verify): decode steps at 32 rows per group (ERGO_DECODE_ROWS=32, dp 4,
    E_L 4 -> T 128 gathered rows) and 16-row prefill steps run the NKI decode MoE per layer instead of the prefill
    MoE. one_pass 1: ERGO_MOE_DECODE_1PASS (one EP kernel pass of all 128 rows, RC 512: the multi-tile epilogue);
    0: chunks of 32 rows (RC 128 each). Same tokens as the torch MoE."""
    monkeypatch.setenv("ERGO_DECODE_ROWS", "32")
    monkeypatch.setenv("ERGO_MOE_DECODE_MAX_ROWS", "32")
    monkeypatch.setenv("ERGO_MOE_DECODE_1PASS", str(one_pass))
    base = (("top8", 1), ("e16", 1), ("rows8", 1))
    ref = _run(tmp_path, "ref32", base + (("block", 1),), tp=1, dp=4)
    got = _run(tmp_path, "dec32", base + (("block", 1), ("one_copy", 1), ("moe_decode", "nki"),
                                          ("dec_RC", 512 if one_pass else 128)), tp=1, dp=4)
    assert sum(k == "decode" for k, _, _ in ref) >= 2
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        assert t1 == t0, kind
        if h0 is not None:
            err = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
            assert err < 2e-2, (kind, err)


@pytest.mark.parametrize("lens,chunk", [("94", 64), ("158", 128), ("136", 128)])
def test_nki2_lone_group_tail_matches_torch(tmp_path, lens, chunk):
    """The C32 fr regression shape (lead, j424): ONE DP group prefills a tail of 17-64 rows (row bucket 64) at start
    > 0 (the chunk before it: start 0) with the other three groups empty, under the served C32 MoE settings
    (moe_prefill=nki2 with bf16 planes + bf16 reduction, det tables, NKI decode MoE); 136 = 128 + an 8-row tail (bucket
    16: the decode MoE path). Same tokens / hidden states as the torch MoE."""
    base = (("top8", 1), ("e16", 1), ("chunk", chunk), ("lens", lens))
    ref = _run(tmp_path, "ref_lone", base + (("block", 1),), tp=1, dp=4)
    got = _run(tmp_path, "nki_lone", base + (("block", 1), ("one_copy", 1), ("moe_decode", "nki"), ("moe_prefill", "nki2"),
                                             ("planes_bf16", 1), ("red_bf16", 1)), tp=1, dp=4)
    assert [k for k, _, _ in got] == [k for k, _, _ in ref]
    errs = []
    for (kind, t1, h1), (_, t0, h0) in zip(got, ref):
        if h0 is not None:
            errs.append((kind, ((h1.float() - h0.float()).norm() / h0.float().norm()).item()))
        assert t1 == t0, (kind, errs)
    print("lone-group", lens, chunk, "steps", [k for k, _, _ in ref], "errs", [(k, round(e, 5)) for k, e in errs])
    assert all(e < 2e-2 for _, e in errs), errs
