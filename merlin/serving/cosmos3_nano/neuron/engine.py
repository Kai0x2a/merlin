"""Tensor-parallel Cosmos3 MoT backbone on one trn2 chip (TP=4 over the 4 LNC=2 logical cores).

Every rank holds its shard of all 36 layers (8 of 32 Q heads, 2 of 8 KV heads, 3072 of 12288 FFN features,
for both the und and the gen pathway: ~7 GiB BF16) and the same compiled graphs:

  und_g   (x [Ub, H], cos, sin, PathW)                      -> x, k, v      causal und layer (prefill)
  gen_g   (x [Nb, H], cos, sin, und_k, und_v, kmask, PathW) -> x            gen layer over [und ; gen] keys
  dec_g   (x [1, H], cos, sin, pos, k_cache, v_cache, PathW)-> x            und layer, one token, KV cache in place
  head_g  (h [1, H], norm, lm_head shard)                   -> logits [V]   vocab-split head + all-gather

One graph per (kind, shape bucket) is compiled once and called for every layer with that layer's weights.
The only collectives are the FP32 all-reduces after the row-parallel o_proj / down_proj (2 per layer) and
the head's all-gather. Rank 0 drives: it broadcasts each command over the gloo world group and every rank runs
the same graph sequence, so the in-graph collectives line up.

Diffusion: the und K/V of a prompt are kept on the device under a key (``und`` returns a handle) and every
denoising step's gen pass reads them, so the und tower runs once per prompt instead of once per step.
"""

from __future__ import annotations

from collections import OrderedDict, deque

import torch
import torch._dynamo
import torch.distributed as dist

from ..model import core as C
from ..model.config import Cosmos3Config
from ..model.weights import GEN, UND, Source, load_path

BF16 = torch.bfloat16
UND_BUCKETS = (128, 256, 512, 1024, 2048)
GEN_BUCKETS = (128, 256, 512, 1024, 2048)
# Above the last bucket, gen lengths round up to a multiple of GEN_ALIGN (one compile per distinct size, cached on
# disk): 480p x 93 frames = 9360 tokens runs at 9472 (2.66 s/call) instead of a 10240 bucket (3.03 s/call).
GEN_ALIGN = 256
GEN_MAX = 16384
Q_CHUNK = 1024  # gen attention query chunk (1024 / 2048 / 4096 measured equal at 93 frames)
CTX_BUCKETS = (512, 1024, 2048, 4096)  # Reasoner KV cache lengths
KV_SLOTS = 4  # und K/V sets kept for diffusion (cond + uncond of 2 prompts)
# decode layers per compiled graph (C=1 decode p50: 1 -> 15.8 ms/token, 6 -> 12.5, 12 -> 11.5, 36 -> 11.7)
DEC_GROUP = 12
# NRT queues at most ~63 executions per core: wait on the output of the launch LAG back (never the newest), which
# bounds the queue without draining it (method from glm5_flash's engine). 12 overflowed in ar_prefill.
LAG = 4


def wait(t) -> None:
    while isinstance(t, (tuple, list)):
        t = t[0]
    t.reshape(-1)[:1].cpu()


def bucket(n: int, buckets, align: int = 0, max_len: int = 0) -> int:
    for b in buckets:
        if n <= b:
            return b
    if align and n <= max_len:
        return -(-n // align) * align
    raise ValueError(f"length {n} exceeds the largest bucket {max(buckets[-1], max_len)}")


def _ar(t):
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(t.to(torch.float32), "sum", dist.group.WORLD).to(t.dtype)


# ----------------------------------------------------------------------------------------- graph bodies
# Module-level pure functions: dynamo caches one graph per input-shape signature.


def und_body(x, cos, sin, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, *, hd: int, eps: float, tp: int):
    w = C.PathW(ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd)
    return C.und_layer(x, w, cos, sin, hd, eps, ar=_ar if tp > 1 else None)


def gen_body(x, cos, sin, und_k, und_v, kmask, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, *, hd: int, eps: float,
             tp: int, q_chunk: int):
    w = C.PathW(ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd)
    return C.gen_layer(x, w, cos, sin, hd, eps, und_k, und_v, kmask, ar=_ar if tp > 1 else None, q_chunk=q_chunk)


def dec_body(x, cos, sin, pos, k_cache, v_cache, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, *, hd: int,
             eps: float, tp: int):
    """One new und token at position ``pos`` ([1] int64): write its K/V into the caches ([ctx, nkv, hd], in
    place), attend over cache rows <= pos."""
    w = C.PathW(ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd)
    q, k, v = C.project_qkv(x, w, cos, sin, hd, eps)
    k_cache.index_copy_(0, pos, k)
    v_cache.index_copy_(0, pos, v)
    ctx = k_cache.shape[0]
    mask = (torch.arange(ctx, device=x.device) <= pos)[None, :]
    o = C.attend(q, k_cache, v_cache, mask)
    return C.finish_layer(x, o, w, eps, _ar if tp > 1 else None)


def dec_group_body(x, cos, sin, pos, *flat, hd: int, eps: float, tp: int):
    """DEC_GROUP consecutive decode layers in one graph (one launch instead of DEC_GROUP). ``flat``: per layer
    (k_cache, v_cache, 11 PathW tensors). Each layer consumes its all-reduce outputs before the next collective
    (TRN2_PITFALLS #1)."""
    for i in range(0, len(flat), 13):
        x = dec_body(x, cos, sin, pos, *flat[i:i + 13], hd=hd, eps=eps, tp=tp)
    return x


def kv_write_body(k_cache, v_cache, k, v):
    """Prefill K/V rows 0..Ub-1 into the decode caches (in place)."""
    idx = torch.arange(k.shape[0], device=k.device)
    k_cache.index_copy_(0, idx, k)
    v_cache.index_copy_(0, idx, v)
    return k_cache[:1, :1, :1] * 0  # a tiny output keeps the region alive


def head_body(h, row, norm_w, lm_w, *, eps: float, tp: int):
    """Row ``row`` ([1] int64) of h [R, H] -> full-vocab FP32 logits [1, V] (vocab shards, all-gathered)."""
    import torch.distributed._functional_collectives as fc

    h = h.index_select(0, row)
    logits = (C.rmsnorm(h, norm_w, eps) @ lm_w).to(torch.float32)  # [R, V/tp]
    if tp == 1:
        return logits
    g = fc.all_gather_tensor(logits.t().contiguous(), 0, dist.group.WORLD)  # [V, R] (rank-major vocab)
    return g.t()


class TPEngine:
    """One rank's sharded weights, caches and compiled graphs. All ranks call the same methods in order."""

    def __init__(self, model: str, rank: int, tp: int, dev=None, layers: int | None = None, log=print,
                 dec_group: int = DEC_GROUP):
        from functools import partial

        import libtorch_neuronx_lite  # noqa: F401  registers the PrivateUse1 "neuron" device

        self.cfg = cfg = Cosmos3Config.from_json(model)
        assert cfg.tp_ok(tp), tp
        self.rank, self.tp, self.log = rank, tp, log
        self.dec_group = dec_group
        self.dev = dev or torch.device("neuron:0")
        self.L = cfg.num_hidden_layers if layers is None else layers
        src = Source(model)
        import time

        t = time.time()
        self.und_w = [self._to_dev(load_path(src, cfg, i, UND, BF16, tp, rank)) for i in range(self.L)]
        self.gen_w = [self._to_dev(load_path(src, cfg, i, GEN, BF16, tp, rank)) for i in range(self.L)]
        vs = cfg.vocab_size // tp
        self.lm = src.get_slice("lm_head.weight", 0, rank * vs, (rank + 1) * vs).t().to(BF16).contiguous().to(self.dev)
        self.norm_und = src.get("norm.weight").to(BF16).to(self.dev)
        log(f"rank {rank}: loaded {self.L} layers (tp={tp}) in {time.time() - t:.0f}s")

        from libtorch_neuronx_lite.compile.native_backend import register

        torch._dynamo.config.cache_size_limit = 1024
        torch._dynamo.config.recompile_limit = 1024
        torch._dynamo.config.accumulated_recompile_limit = 1 << 20
        comp = partial(torch.compile, backend=register(), fullgraph=True, dynamic=False)
        kw = dict(hd=cfg.head_dim, eps=cfg.rms_norm_eps, tp=tp)
        self.und_g = comp(partial(und_body, **kw))
        self.gen_g = comp(partial(gen_body, **kw, q_chunk=Q_CHUNK))
        self.dec_g = comp(partial(dec_body, **kw))
        self.dec_grp_g = comp(partial(dec_group_body, **kw))
        self.kvw_g = comp(kv_write_body)
        self.head_g = comp(partial(head_body, eps=cfg.rms_norm_eps, tp=tp))
        self.und_kv: OrderedDict[str, tuple] = OrderedDict()  # handle -> (per-layer [(k, v)], U, Ub)
        self.ar = None  # AR decode state
        self.row0 = torch.zeros(1, dtype=torch.int64).to(self.dev)
        self._pend: deque = deque()

    def _throttle(self, out):
        self._pend.append(out)
        if len(self._pend) > LAG:
            wait(self._pend.popleft())
        return out

    def _to_dev(self, w: C.PathW) -> C.PathW:
        return C.PathW(*[t.to(self.dev) for t in w])

    # -------------------------------------------------------------------------------- diffusion backbone
    @staticmethod
    def _pad(t: torch.Tensor, n: int, value=0.0) -> torch.Tensor:
        if t.shape[0] == n:
            return t
        pad = torch.full((n - t.shape[0],) + tuple(t.shape[1:]), value, dtype=t.dtype)
        return torch.cat([t, pad], 0)

    def und(self, handle: str, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Run the und tower on the prompt (host tensors), keep its per-layer K/V under ``handle``. -> h [U, H]."""
        U = x.shape[0]
        Ub = bucket(U, UND_BUCKETS)
        xd = self._pad(x.to(BF16), Ub).to(self.dev)
        cd, sd = self._pad(cos, Ub, 1.0).to(self.dev), self._pad(sin, Ub).to(self.dev)
        kv = []
        for w in self.und_w:
            xd, k, v = self._throttle(self.und_g(xd, cd, sd, *w))
            kv.append((k, v))
        self.und_kv[handle] = (kv, U, Ub)
        self.und_kv.move_to_end(handle)
        while len(self.und_kv) > KV_SLOTS:
            self.und_kv.popitem(last=False)
        return xd

    def gen(self, handle: str, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Gen tower over the gen tokens (host tensors) against the und K/V of ``handle``. -> h [N, H] (host,
        before the final norm)."""
        kv, U, Ub = self.und_kv[handle]
        self.und_kv.move_to_end(handle)
        N = x.shape[0]
        Nb = bucket(N, GEN_BUCKETS, GEN_ALIGN, GEN_MAX)
        kmask = torch.zeros(Ub + Nb, dtype=torch.bool)
        kmask[:U] = True
        kmask[Ub:Ub + N] = True
        xd = self._pad(x.to(BF16), Nb).to(self.dev)
        cd, sd = self._pad(cos, Nb, 1.0).to(self.dev), self._pad(sin, Nb).to(self.dev)
        md = kmask.to(self.dev)
        for w, (k, v) in zip(self.gen_w, kv):
            xd = self._throttle(self.gen_g(xd, cd, sd, k, v, md, *w))
        return xd.cpu()[:N]

    # -------------------------------------------------------------------------------- AR (Reasoner) path
    def ar_prefill(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ctx: int) -> torch.Tensor:
        """Prompt embeddings [U, H] at positions 0..U-1 -> full-vocab logits of the last prompt token [V]."""
        U = x.shape[0]
        Ub = bucket(U, UND_BUCKETS)
        ctx = bucket(max(ctx, Ub), CTX_BUCKETS)
        if self.ar is None or self.ar["ctx"] != ctx:
            nkv = self.cfg.num_key_value_heads // self.tp
            shape = (ctx, nkv, self.cfg.head_dim)
            self.ar = {"ctx": ctx, "kv": [(torch.zeros(shape, dtype=BF16).to(self.dev),
                                            torch.zeros(shape, dtype=BF16).to(self.dev)) for _ in range(self.L)]}
        xd = self._pad(x.to(BF16), Ub).to(self.dev)
        cd, sd = self._pad(cos, Ub, 1.0).to(self.dev), self._pad(sin, Ub).to(self.dev)
        for w, (kc, vc) in zip(self.und_w, self.ar["kv"]):
            xd, k, v = self._throttle(self.und_g(xd, cd, sd, *w))
            self._throttle(self.kvw_g(kc, vc, k, v))
        row = torch.tensor([U - 1], dtype=torch.int64).to(self.dev)
        return self.head_g(xd, row, self.norm_und, self.lm).cpu()[0]

    def ar_decode(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: int) -> torch.Tensor:
        """One token embedding [1, H] at ``pos`` -> full-vocab logits [V]."""
        assert pos < self.ar["ctx"], (pos, self.ar["ctx"])
        xd = x.to(BF16).to(self.dev)
        cd, sd = cos.to(self.dev), sin.to(self.dev)
        pd = torch.tensor([pos], dtype=torch.int64).to(self.dev)
        G = self.dec_group
        if G > 1 and self.L % G == 0:
            for g in range(0, self.L, G):
                flat = [t for i in range(g, g + G) for t in (*self.ar["kv"][i], *self.und_w[i])]
                xd = self._throttle(self.dec_grp_g(xd, cd, sd, pd, *flat))
        else:
            for w, (kc, vc) in zip(self.und_w, self.ar["kv"]):
                xd = self._throttle(self.dec_g(xd, cd, sd, pd, kc, vc, *w))
        return self.head_g(xd, self.row0, self.norm_und, self.lm).cpu()[0]
