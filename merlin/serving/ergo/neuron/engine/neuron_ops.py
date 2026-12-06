"""Per-rank Neuron ops for `ErgoEngine` (one process per logical NeuronCore, TorchNeuron lite backend).

v0 (bring-up): plain torch ops in compiled regions (`torch.compile`, native lite backend, one NEFF per region) with
in-graph collectives (`torch.distributed._functional_collectives`) over the named groups of `LayoutConfig`; the NKI
kernels of ergo/neuron/ops (attention, FP8 expert FFN) replace region bodies as they are integrated.

Regions per layer (the engine calls `layer`):
  attention  one launch per prefill sequence (B=1, Tq = row bucket) and one for all decode rows (B = bucket, Tq = 1):
             attention_norm, QKV (rank's heads), q/k norm, RoPE (local layers), KV write into the paged pool, gather
             of the visible keys by slot, masked softmax (fp32), o-proj partial, all-reduce over attn_tp, written into
             the step's attention-output buffer at the sequence's rows.
  ffn        post-attention norm + residual gate, ffn_norm, dense (TP over the intermediate) or MoE (router
             replicated, the rank's local experts computed densely with routing-weight masks, expert RMSNorm per
             route, shared expert TP), one all-reduce of [routed | shared] partials, post-ffn norm + residual gate.
  embed/head vocab-sharded lookup + all-reduce; final norm + vocab-sharded logits, per-shard max / argmax,
             all-gather, greedy pick (lowest index among equal maxima, as torch.argmax).
Residual stream fp32; matmul operands bf16 (FP8 experts dequantized in-graph: fp8 -> bf16 x power-of-two scale is
exact); KV cache bf16; norms / softmax / router fp32.

Static shapes: rows padded to buckets (ROW_BUCKETS), keys to multiples of KEY_BLOCK; padded rows read row 0 and write
the scratch row R (buffers have R + 1 rows), padded KV writes go to the pool's last (scratch) page, padded keys are
masked by position. Restrictions: moe_tp == 1, attn_cp == 1, no KV split (attn_dp >= 1, KV heads replicated if attn_tp > 8).
"""

from __future__ import annotations

import os
import time
from dataclasses import replace

import torch

from .batch import PAGE_TOKENS as PAGE, WINDOW, StepBatch

ROW_BUCKETS = (8, 64, 256, 1024, 2048, 4096)
DECODE_ROWS = tuple(int(x) for x in os.environ.get("ERGO_DECODE_ROWS", "1,8,64,256,1024").split(","))  # (env: j309, C1
#   at bucket 8 was 60.1 vs 65.2 ms at bucket 1)
_ar = os.environ.get("ERGO_DECODE_ATTN_ROWS", "")
DECODE_ATTN_ROWS = tuple(int(x) for x in _ar.split(",")) if _ar else None  # decode ATTENTION launch row buckets per
#   group (None = DECODE_ROWS). j317: before 5f79fd2 C1 ran the MoE at 1 row (T = dp) but attention launches at 8 rows
#   (50.7 ms); 1-row attention launches carry a fixed cost (attn j316), 8-row MoE more routes: C1 best = MoE rows
#   (DECODE_ROWS) 1 + attention rows 8


def attn_rows():
    return DECODE_ATTN_ROWS or DECODE_ROWS


# decode-only steps' row buckets per DP group (plan_rows); 2-8 rows pad to 8 =
#   C32's max_decode_rows, so the runtime buckets are the warm-up's (lead: nothing compiles on demand mid-benchmark)
SP_TQ = 1024  # SP prefill launches pad each piece to at least this many rows (tails: one graph per C bucket, warmed)
MM = torch.bfloat16  # matmul operand / KV dtype (float32 only in CPU exactness tests)
KEY_BLOCK = 512


def kbucket(n: int) -> int:
    """Key-length bucket of an attention launch: powers of two from KEY_BLOCK to 16k, then multiples of 16k (few
    compiled shapes: engine2's warm-up guidance)."""
    b = KEY_BLOCK
    while b < n and b < 16384:
        b *= 2
    return b if n <= b else -(-n // 16384) * 16384


def bucket(n: int, buckets=ROW_BUCKETS) -> int:
    for b in buckets:
        if n <= b:
            return b
    return -(-n // buckets[-1]) * buckets[-1]


def _rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


# residual gates: the two coefficients precomputed once at load (gate_coefs, [2, H]) instead of sigmoid / softplus /
# exp / sqrt of the constant weight in every region (C1 op trace: ~25 of 35 HLO per MoE layer); env ERGO_GATE_PRE=1
GATE_PRE = os.environ.get("ERGO_GATE_PRE", "0") == "1"
GATE_KEYS = ("post_attention_residual", "post_ffn_residual")


def gate_coefs(w):
    """Residual-gate weight [H] -> [2, H] (a, b) of `_gate`, with the same expressions (host, at load)."""
    a = torch.sigmoid(w)
    b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
    return torch.stack([a, b])


def _gate(branch, resid, w):
    if w.dim() == 2:  # precomputed (a, b) (gate_coefs, ERGO_GATE_PRE=1)
        return w[0] * branch + w[1] * resid
    a = torch.sigmoid(w)
    b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
    return a * branch + b * resid


def _rope(x, cos, sin):  # x [..., T, h, D] interleaved pairs; cos/sin [..., T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * cos.unsqueeze(-2) + rot * sin.unsqueeze(-2)


# ------------------------------------------------------------------------------------------------ region bodies
def place_rows(a_out, y, place):
    """a_out with rows r <- y[inv[r]] where keep[r] (place = (inv [R+1] long, keep [R+1, 1] bool), host-built from
    the launch's out_rows): the same result as a_out.index_copy_(0, out_rows, y) for the launch's real rows, built
    from a gather + select instead of a scatter (engine2, j291: inside multi-layer regions on device, chained
    index_copy_ into a_out kept only the first row correct)."""
    inv, keep = place
    yz = torch.cat([y, y.new_zeros(1, y.shape[1])])
    return torch.where(keep, yz.index_select(0, inv), a_out)


def attn_body(x, rows, out_rows, cos, sin, qpos, slots_w, slots_r, kpos, w_norm, wqkv, q_norm, k_norm, wo_T, Kp, Vp,
              a_out, *, B: int, Tq: int, tq: int, kvh: int, D: int, eps: float, local: bool, scale: float, ar,
              ag=None, local_impl: str = "torch", place=None, dbg=None, cur_kv=False,
              kv_dep=False, fprep=None):
    """x [R, H] f32; rows / out_rows / slots_w [B*Tq]; cos/sin [B*Tq, D]; qpos [B, Tq]; slots_r / kpos [B, S];
    Kp/Vp [slots, kvh, D] bf16 (mutated); a_out [R+1, H] f32 (mutated).
    Sequence-parallel prefill (one request's chunk split over the DP groups): slots_w is [dp*B*Tq], the write slots in
    this group's pool of every group's rows: K / V are all-gathered over attn_dp first, so every group's ring holds
    the whole chunk."""
    if local and Tq == 1 and local_impl == "skip":  # attn, BENCH ONLY: no local decode layer (bounds its share)
        return a_out
    fused = local and str(local_impl).startswith("fused")  # attn: local layers' wqkv held as [H, (tq+2)*D]
    if fused and Tq == 1 and local_impl in ("fused", "fusedn"):  # attn: the whole local decode attention in one
        #   nkilib block (ops/attn_local.py; "fused_v": the dspark verify variant below; "fused_t": the torch path on
        #   the transposed weights); fprep:
        #                    its launch-level inputs (block_body builds them once); "fusedn": input RMSNorm in-kernel
        from merlin.serving.ergo.neuron.ops.attn_local import fused_local_decode
        xr = x.index_select(0, rows)
        kn = local_impl == "fusedn"
        part = fused_local_decode(xr if kn else _rms(xr, w_norm, eps), wqkv, q_norm, k_norm, cos, sin, qpos, slots_w,
                                  slots_r, wo_T, Kp, Vp, tq, eps, scale, prep=fprep, gamma=w_norm if kn else None)
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    if fused and Tq == 1 and local_impl == "fused_v":  # attn: dspark verify launch (gathered K / V write of all S
        #   tokens over attn_dp, then the nkilib block without its own cache write; ops/attn_local.fused_local_verify)
        from merlin.serving.ergo.neuron.ops.attn_local import fused_local_verify
        part = fused_local_verify(_rms(x.index_select(0, rows), w_norm, eps), wqkv, q_norm, k_norm, cos, sin, qpos,
                                  slots_w, slots_r, wo_T, Kp, Vp, tq, eps, scale, ag, prep=fprep)
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    h = _rms(x.index_select(0, rows), w_norm, eps).to(MM)
    qkv = (h @ (wqkv if fused else wqkv.T)).float()
    q = qkv[:, :tq * D].view(-1, tq, D)
    k = qkv[:, tq * D:(tq + kvh) * D].view(-1, kvh, D)
    v = qkv[:, (tq + kvh) * D:].view(-1, kvh, D)
    q = _rms(q, q_norm, eps)
    k = _rms(k, k_norm, eps)
    if local:
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
    if slots_w.shape[0] != k.shape[0]:  # SP prefill: every group writes every group's K / V
        Kp.index_copy_(0, slots_w, ag(k.to(Kp.dtype).contiguous(), "attn_dp"))
        Vp.index_copy_(0, slots_w, ag(v.to(Vp.dtype).contiguous(), "attn_dp"))
    else:
        Kp.index_copy_(0, slots_w, k.to(Kp.dtype))
        Vp.index_copy_(0, slots_w, v.to(Vp.dtype))
    if kv_dep:  # option attn_kv_dep: the pool reads data-depend on this step's pool writes (cp_attn.kv_dep)
        from .cp_attn import kv_dep as kv_dep_
        slots_r = kv_dep_(slots_r, Kp, Vp, slots_w)
    cur_kv = cur_kv and Tq == 1 and slots_w.shape[0] == k.shape[0]  # (decode only)
    if local and Tq == 1 and local_impl == "nki" and not cur_kv:  # attn: NKI window attention core (ops/attn_local.py)
        from merlin.serving.ergo.neuron.ops.attn_local import local_decode_attn
        o = local_decode_attn(q, Kp, Vp, slots_r, kpos, qpos, scale).reshape(B * Tq, tq * D)
        part = (o.to(MM) @ wo_T).float()
        if place is not None:
            return place_rows(a_out, ar(part, "attn_tp"), place)
        a_out.index_copy_(0, out_rows, ar(part, "attn_tp"))
        return a_out
    S = slots_r.shape[1]
    K = Kp.index_select(0, slots_r.reshape(-1)).view(B, S, kvh, D).float()
    V = Vp.index_select(0, slots_r.reshape(-1)).view(B, S, kvh, D).float()
    if dbg is not None:  # debug: the tensors of the attention core, per launch row (decode_bench xprobe)
        kw_ = Kp.index_select(0, slots_w).float().reshape(slots_w.shape[0], -1)  # this step's K rows read back
        dbgx = dict(h=h.float(), qkv=qkv, q=q.reshape(q.shape[0], -1), k=k.reshape(k.shape[0], -1), kw=kw_,
                    sw=slots_w.float()[:, None], sr=slots_r.float(), kp=kpos.float(), qp=qpos.float())  # (indices as
        #           the region sees them, per launch row: write slot, read slots, key / query positions)
    g = tq // kvh
    qb = q.view(B, Tq, kvh, g, D)
    s = torch.einsum("btkgd,bskd->bkgts", qb, K) * scale  # [B, kvh, g, Tq, S]
    m = kpos[:, None, :] <= qpos[:, :, None]  # [B, Tq, S]
    if local:
        m = m & (kpos[:, None, :] > qpos[:, :, None] - WINDOW)
    if cur_kv:  # debug option attn_cur_kv (multi-row block bug): this step's token attends its own k / v as computed,
        #         not as read back from the pool it was just written to (the pool supplies only earlier positions)
        m = m & (kpos[:, None, :] < qpos[:, :, None])
        s = s.masked_fill(~m[:, None, None], float("-inf"))
        kc, vc = k.view(B, kvh, D), v.view(B, kvh, D)
        sc_ = torch.einsum("btkgd,bkd->bkgt", qb, kc)[..., None] * scale  # [B, kvh, g, 1, 1]
        p = torch.softmax(torch.cat([s, sc_], dim=-1), dim=-1)
        o = (torch.einsum("bkgts,bskd->btkgd", p[..., :S], V)
             + torch.einsum("bkgt,bkd->btkgd", p[..., S], vc)).reshape(B * Tq, tq * D)
    else:
        s = s.masked_fill(~m[:, None, None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        o = torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B * Tq, tq * D)
    part = (o.to(MM) @ wo_T).float()
    y = ar(part, "attn_tp")
    if dbg is not None:  # debug (decode_bench xprobe): the o-proj partial before / after the attn_tp all-reduce
        dbgx.update(o=o, part=part, y=y)
        dbg.append(dbgx)
    if place is not None:
        return place_rows(a_out, y, place)
    a_out.index_copy_(0, out_rows, y)
    return a_out


def attn_body_dbg(*a, **k):
    """attn_body that also returns its o-proj partial and its all-reduce (per-layer debug region)."""
    d = []
    out = attn_body(*a, dbg=d, **k)
    return (out, d[0]) if d else (out, None)


def _ar_mode(ar, ag, mode: str):
    """The attention o-proj all-reduce for block regions (debug A/B): "ar" as is; "ag_sum" = all-gather over the
    group + local sum (another collective op); "dep" = all-reduce, then a full reduction of the result folded back
    (forces the whole result before any consumer)."""
    if mode == "ag_sum":
        def f(t, name):
            n = t.shape[0]
            return ag(t.contiguous(), name).view(-1, n, *t.shape[1:]).sum(0)
        return f
    if mode == "dep":
        def f(t, name):
            y = ar(t, name)
            return y + 0.0 * torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).sum()
        return f
    return ar


def _ar_first_rows(ar, k: int):
    """attn (option attn_ar_rows): the attention o-proj all-reduce of a launch of n > k rows reduces only rows [0, k)
    (the decode launch's real rows come first; block_body reads a_out[:R] only) and returns zeros for the rest."""
    def f(t, name):
        if t.shape[0] <= k:
            return ar(t, name)
        return torch.cat([ar(t[:k].contiguous(), name), torch.zeros_like(t[k:])])
    return f


def ffn_dense_body(x, a, n, up, down_T, *, eps, gath, red, cy=None):
    """Dense layer 0, TP over the intermediate on every rank of the world: rows gathered over the DP groups (`gath`,
    identity at attn_dp 1), partial sums reduced back to the own group's rows (`red`). cy: _Carry (debug)."""
    x = _gate(_rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    if cy is not None:
        cy.x = x
    h = gath(_rms(x, n["ffn_norm"], eps).to(MM))
    y = (torch.relu((h @ up.T).float()).square().to(MM) @ down_T).float()
    f = red(y)
    if cy is not None:
        x = cy.x
    return _gate(_rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


def ffn_moe_body(x, a, n, gate, ups, ups_s, downs, downs_s, enorm, sh_up_T, sh_down, e0, rmask, *, eps, top_k,
                 scaling, gath, red, cy=None):
    """MoE layer, EP over the world (all-gather dispatch): every rank routes the rows of all DP groups (`gath`),
    computes its local experts densely with routing-weight masks and its shared-expert TP slice, and one reduction
    (`red`) of [routed | shared] partials returns the own group's rows. cy: _Carry (debug)."""
    x = _gate(_rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    if cy is not None:  # (carry: the row mask rides in the same gather as the rows - no later read of hf after
        #                   another collective; j381: with carry, rows > 0 at block 16 drifted from layer 2 at R 8)
        cy.x = x
        hr = gath(torch.cat([_rms(x, n["ffn_norm"], eps), rmask.float().reshape(-1, 1)], dim=1))
        hf, rmask = hr[:, :-1], hr[:, -1:]
    else:
        hf = gath(_rms(x, n["ffn_norm"], eps))
        rmask = gath(rmask)
    h = hf.to(MM)
    logits = h.float() @ gate.float()
    sc = torch.sigmoid(logits)
    ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices
    w = sc.gather(1, ids)
    w = (w / (w.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float() * rmask  # padded rows route nowhere
    routed = torch.zeros_like(hf)
    for j in range(ups.shape[0]):  # the rank's local experts, dense over all rows (routing weight 0 if unrouted)
        wj = (w * (ids == e0 + j).float()).sum(-1, keepdim=True)
        up = ups[j].to(MM) * ups_s[j].to(MM)
        down = downs[j].to(MM) * downs_s[j].to(MM)
        y = (torch.relu((h @ up).float()).square().to(MM) @ down).float()
        routed = routed + _rms(y, enorm[j], eps) * wj
    sh = (torch.relu((h @ sh_up_T.T).float()).square().to(MM) @ sh_down).float()
    both = red(torch.cat([routed, sh], dim=-1))
    Hd = routed.shape[1]
    f = both[:, :Hd] + _rms(both[:, Hd:], n["shared_norm"], eps)
    if cy is not None:
        x = cy.x
    return _gate(_rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


LSYNC_PAGES = 6  # local ring pages one ring sync moves (window 512 + a partial page; padded: one lsync graph)


def lsync_body(src_rows, dst_rows, pools, *, ag):
    """Ring sync (KV op "lsync"; generic since 2026-12-05, from dspark's drafter): rows `src_rows` [n] of this rank's
    local pools (meaningful on the source group's ranks), all-gathered over attn_dp; the source group's block
    (`dst_rows[1]` picks it) is written at `dst_rows[0]` (a helper group's pages; scratch elsewhere). pools: [(K, V)]
    of every local layer. The gathered block is consumed at once (no read after another collective)."""
    buf = torch.stack([torch.stack([K.index_select(0, src_rows), V.index_select(0, src_rows)]) for K, V in pools])
    allb = ag(buf.permute(2, 0, 1, 3, 4).contiguous(), "attn_dp")     # [dp * n, L, 2, kvh, D]
    mine = allb.index_select(0, dst_rows[1])                          # the source group's block
    for li, (K, V) in enumerate(pools):
        K.index_copy_(0, dst_rows[0], mine[:, li, 0])
        V.index_copy_(0, dst_rows[0], mine[:, li, 1])
    return dst_rows


def ring_sync(ops, op, body=None):
    """KV op ("lsync", src_group, {dst_group: [(src_page, dst_page), ..]}), in every group's op list (a collective
    over attn_dp): the helper groups' local pages `dst_page` (every local layer) become copies of the source group's
    `src_page`. Page lists of all destinations have the same length and the same source pages. Used by SP prefill of
    prefix-hit follow-ups (scaffold) and dspark verify streaks."""
    _, src_g, moves = op
    lists = list(moves.values()) or [[]]
    n0 = len(lists[0])
    assert all(len(x) == n0 for x in lists) and n0 <= LSYNC_PAGES
    n = LSYNC_PAGES  # fixed shape (one graph): padded with scratch -> scratch moves
    sp_ = ops.lp - 1  # the local pool's scratch page
    src_pages = [s for s, _ in lists[0]] + [sp_] * (n - n0)
    tok = torch.arange(PAGE)
    src_rows = (torch.tensor(src_pages)[:, None] * PAGE + tok).reshape(-1)
    mine = moves.get(ops.g)
    dpages = [d for _, d in mine] + [sp_] * (n - n0) if mine is not None else [sp_] * n  # not a destination:
    dst = (torch.tensor(dpages)[:, None] * PAGE + tok).reshape(-1)                         # the scratch page
    pick = torch.arange(src_g * n * PAGE, (src_g + 1) * n * PAGE)
    local = [i for i in sorted(ops.pools) if ops.L[i]["kind"] == "local"]
    pools = [ops.pools[i][:2] for i in local]
    (body or lsync_body)(src_rows.to(ops.dev), torch.stack([dst, pick]).to(ops.dev), pools, ag=ops.coll.ag)


KV_BATCH_OPS = os.environ.get("ERGO_KV_BATCH_OPS", "0") == "1"  # host KV tier: batched spill / fill (run_ops)
KV_BATCH_PAGES = (4, 16, 64, 256)  # page-count buckets of one batched spill / fill (padded with the scratch page),
#   clamped to the pool's pages and to KV_BATCH_BYTES of staged copy (every layer and part of the pool kind) per batch;
#   a longer run is cut at the largest. j481 (FP8 C32, 3900 pages): 64 / 512-page buckets held +0.64 GiB of tensors
#   after the warm-up (the staging outputs) and a runtime pack at step 413 failed to allocate (nrt status=4)
KV_BATCH_BYTES = int(float(os.environ.get("ERGO_KV_BATCH_MB", "32")) * 2**20)


def kv_pack_body(parts, rows):
    """Batched spill: rows [n] of every layer's pool parts -> per part index, [L, n, ...] (one host copy each)."""
    return tuple(torch.stack([t.index_select(0, rows) for t in ts]) for ts in parts)


def kv_unpack_body(parts, rows, staged):
    """Batched fill: staged[j] [L, n, ...] written at rows [n] of every layer's part j (in place). FP8 pools
    (float8_e4m3fn, attn's KV8_STORE "f8"): index_copy_ as they are on device (j393: byte-exact); on CPU through uint8
    views (torch has no CPU fp8 index_copy_; on device an fp8 -> uint8 view is a value convert, so never there)."""
    for ts, st in zip(parts, staged):
        for li, t in enumerate(ts):
            if t.dtype == torch.float8_e4m3fn and t.device.type == "cpu":
                t.view(torch.uint8).index_copy_(0, rows, st[li].view(torch.uint8))
            else:
                t.index_copy_(0, rows, st[li])
    return rows


class _Carry:
    """Debug option carry (multi-row block bug, after dspark's j346: a collective's output read LATE in a region came
    back zeroed; feeding it into the next collective's payload fixed it): the layer's hidden rows x ride inside the
    payload of every collective issued in the region (ar / ag / a2a / gath / red), so x is never read after another
    collective; the bodies read x back from here. ag / a2a carry exactly (bit-cast to the payload dtype); attn_tp
    all-reduces carry x / G (x is the same on the group's ranks: exact up to fp32 summation order); the world
    reduction (red) carries the gathered x of all groups / W. `slot` [1] long = this rank's index in attn_dp /
    global_cp (an index INPUT: rank-uniform graphs)."""

    def __init__(self, coll, slot):
        self.c, self.slot, self.x = coll, slot, None

    def _size(self, name):
        import torch.distributed as dist
        g = self.c.groups[name]
        return 1 if g is None else dist.get_world_size(g)

    @staticmethod
    def _bits(x, dtype):
        return x.contiguous().view(dtype) if x.dtype != dtype else x

    def ar(self, t, name):
        X = self.x
        if X is None or self._size(name) == 1:
            return self.c.ar(t, name)
        assert name == "attn_tp" and t.dtype == torch.float32, (name, t.dtype)
        G = self._size(name)
        o = self.c.ar(torch.cat([t.reshape(1, -1), (X / G).reshape(1, -1)], dim=1), name)[0]  # (2-D payloads: the
        #   compiler rejects 1-D collective operands, j365 "free_dims should have >= 1 indices")
        self.x = o[t.numel():].reshape(X.shape)
        return o[:t.numel()].reshape(t.shape)

    def ag(self, t, name):
        X = self.x
        G = self._size(name)
        if X is None or G == 1:
            return self.c.ag(t, name)
        # (payload in x's dtype: t upcast and cast back - exact for bf16; j373: bit-casting x into a bf16 payload
        #  failed to compile, "free_dims should have >= 1 indices")
        o = self.c.ag(torch.cat([t.to(X.dtype).reshape(1, -1), X.reshape(1, -1)], dim=1), name).reshape(G, -1)
        n = t.numel()
        mine = o.index_select(0, self.slot)[0] if name != "attn_tp" else o[0]  # (attn_tp: x is the same on all)
        self.x = mine[n:].reshape(X.shape)
        return o[:, :n].to(t.dtype).reshape((G * t.shape[0],) + tuple(t.shape[1:]))

    def a2a(self, t, name):
        X = self.x
        G = self._size(name)
        if X is None or G == 1:
            return self.c.a2a(t, name)
        m = t.shape[0] // G
        xb = X.reshape(1, -1).expand(G, -1)
        blk = torch.cat([t.to(X.dtype).reshape(G, -1), xb], dim=1).contiguous()
        o = self.c.a2a(blk, name).reshape(G, -1)
        n = blk.shape[1] - xb.shape[1]
        mine = o.index_select(0, self.slot)[0]  # (block from this rank to itself)
        self.x = mine[n:].reshape(X.shape)
        return o[:, :n].to(t.dtype).reshape((G * m,) + tuple(t.shape[1:]))

    def gath(self, t):
        return t if self.c.dp == 1 else self.ag(t, "attn_dp")

    def red(self, t):
        X = self.x
        if X is None:
            return self.c.red(t)
        self.x = None
        Xa = self.c.gath(X)  # every group's x (exact; consumed by this gather), then carried by the reduction
        W = self.c.world
        tc = t.shape[1]
        p = torch.cat([t, Xa.to(t.dtype) / W], dim=1)
        o = self.c.red(p)  # (plain: no carry inside the reduction itself)
        self.x = o[:, tc:].to(X.dtype)
        return o[:, :tc]


def block_body(x, a_out, ws, pools, idx, rmask, e0, emb_args=None, head_args=None, *, specs, lns, tq, kvh, D, eps,
               scale, top_k, scaling, ar, gath, red, ag=None, cp=1, cp_impl="torch", a2a=None, moe_fn=None,
               moe_kw=(), pk=None, local_impl="torch", rmask_all=None, trace=False, fresh_a=False, ar_mode="ar",
               cur_kv=False, skip_attn0=False, kv_dep=False, one=None, cp_stub="", feed_world=0, caps=None,
               spec_local=False, verify_local="", carry=None, kprev=None, kstk=(), kahead=0, spec_feed=0,
               ar_rows=False):
    """Several layers in ONE region (launch floors are per region, extra collectives inside a region are cheap):
    for each layer, every attention launch of the step (static list `lns` of (B, Tq)) then its FFN / MoE. `specs`:
    per layer (attention kind, is_moe); identical blocks (the period-4 local/local/local/global pattern) reuse one
    compiled graph. `pk`: the step's inputs come packed (idx = the per-dtype buffers; hostpack.py).
    dspark (docs/perf/dspark.md): `caps` (in-block layer indices) also returns the stacked rows after those layers;
    `spec_local` runs the local layers' verify path (a verify block's gathered K/V write; "fused_v" with the fused
    option's transposed local wqkv). Pipelined dspark verify (an ahead verify step): `kprev` = the previous step's
    drafter output [drafts kahead | k | g] (another region's output, never this one's): the launches in `kstk` carry
    k-stacked indices and variant k is selected once here for every consumer; `spec_feed` (= kahead, first block)
    embeds the pieces' ids from it (spec_feed_ids). ar_rows (attn, option attn_ar_rows): an attention launch with
    more rows than the region's R (C1: 8-row attention launches, R = 1 row per group) all-reduces only its first R
    rows - the only ones that reach a_out[:R] - and passes zeros for the rest."""
    if spec_local:  # verify_local (bench A/B): "fused_t" / "fused_v" override the fused option's verify path
        local_impl = (verify_local or "fused_v") if str(local_impl).startswith("fused") else \
            ("torch" if local_impl == "skip" else local_impl)
    if COLL_PAD[0]:
        COLL_PAD[1] = 0
    if pk is not None:
        from .hostpack import unpack
        t = unpack(idx, pk)
        idx, rmask, rmask_all = t["idx"], t["rmask"], t["rmask_all"]  # (rmask_all: == gath(rmask), for the MoE)
        if emb_args is not None:
            emb_args = (t["emb"],) + tuple(emb_args[1:])
        if head_args is not None:
            head_args = (t["head"],) + tuple(head_args[1:])
    if kprev is not None and kstk:  # dspark ahead verify: variant k of the k-stacked launches (one select, here)
        kdev = kprev[kahead:kahead + 1]
        idx = [_ksel(ix, kdev) if j in kstk else ix for j, ix in enumerate(idx)]
    if emb_args is not None and len(emb_args) > 3 and spec_feed:  # dspark ahead verify: ids from the drafter output
        x = embed_body(spec_feed_ids(emb_args[3], emb_args[0], N=spec_feed), emb_args[1], emb_args[2], gath=gath,
                       red=red)
    elif emb_args is not None and len(emb_args) > 3:  # step pipelining: ids from the previous step's head on device
        x = embed_body(feed_ids(emb_args[3], emb_args[0], world=feed_world), emb_args[1], emb_args[2], gath=gath,
                       red=red)
    elif emb_args is not None:  # the first block also embeds (no region of its own: its world collectives ride here)
        x = embed_body(*emb_args, gath=gath, red=red)
    mat = (lambda t: t * one) if one is not None else (lambda t: t)  # option coll_copy (j304: the next layer's read
    #   of a collective's output goes wrong for rows > 0 while a clone right after it is exact): consumers read a
    #   copy made by a multiply with a runtime 1.0 input (not foldable)
    x = mat(x)
    R = x.shape[0]
    capl = []  # dspark: rows after the layers in `caps`
    tr_a, tr_x, tr_p = [], [], []  # (trace=True, debug: every layer's attention output rows / hidden rows / local
    #                                o-proj partial + all-reduce)
    ar_att = _ar_mode(ar, ag, ar_mode)
    cy = None
    if carry is not None:  # debug option carry (_Carry): every collective of the layers carries x
        cy = _Carry(ar.__self__, carry)
        ar_att, ag, a2a, gath_l, red_l = cy.ar, cy.ag, cy.a2a, cy.gath, cy.red
    else:
        gath_l, red_l = gath, red
    if ar_rows:
        ar_att = _ar_first_rows(ar_att, R)
    fprep = {}  # attn (local_attn=fused): the fused block's launch-level inputs, built once per region, not per layer
    if local_impl in ("fused", "fusedn", "fused_v"):
        from merlin.serving.ergo.neuron.ops.attn_local import fused_local_prep
        for k_, ((_, Tq_), ix_) in enumerate(zip(lns, idx)):
            if Tq_ == 1 and "local" in ix_:
                c_ = ix_["local"]
                fprep[k_] = fused_local_prep(c_[2], c_[3], c_[4], c_[5], c_[6], tq)
    for li, ((kind, moe), Ld, pl) in enumerate(zip(specs, ws, pools)):
        Kp, Vp = pl[0], pl[1]
        sc = tuple(pl[2:4]) if len(pl) > 2 else None  # FP8 global KV scales (Ks, Vs)
        if fresh_a:  # each layer's attention writes a fresh in-graph buffer, not the region's mutated input a_out
            #           (j287: with R > 1, rows > 0 go wrong from the 2nd layer of a block; chained scatters into
            #           one mutated region input are the suspect)
            a_out = torch.zeros_like(a_out)
        if cy is not None:
            cy.x = x
        for k_, ((B, Tq), ix) in enumerate(zip(lns, idx)):
            if li == 0 and skip_attn0:  # option attn0_split: the first layer's attention already ran in its own
                break  #                  region and left its rows in a_out (NeuronOps.block)
            if kind == "global" and cp > 1:  # context parallel over the DP groups (cp_attn, engine2)
                a_out = _cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, cp_impl, ar_att, ag, a2a, sc,
                                 place=ix.get("place"), kv_dep=kv_dep, cp_stub=cp_stub)
                continue
            rows, orows, cos, sin, qpos, sw, sr, kp = ix[kind]
            a_out = attn_body(x, rows, orows, cos, sin, qpos, sw, sr, kp, Ld["n"]["attention_norm"], Ld["wqkv"],
                              Ld["n"]["q_norm"], Ld["n"]["k_norm"], Ld["wo_T"], Kp, Vp, a_out, B=B, Tq=Tq, tq=tq,
                              kvh=kvh, D=D, eps=eps, local=kind == "local", scale=scale, ar=ar_att, ag=ag,
                              local_impl=local_impl, place=ix.get("place"), dbg=tr_p if trace else None,
                              cur_kv=cur_kv, kv_dep=kv_dep, fprep=fprep.get(k_) if kind == "local" else None)
        a = mat(a_out[:R])
        if cy is not None:  # x as carried through the attention's collectives; the FFN / MoE carry it on
            x = cy.x
            if moe:
                x = ffn_moe_body(x, a, Ld["n"], Ld["gate"], Ld["ups"], Ld["ups_s"], Ld["downs"], Ld["downs_s"],
                                 Ld["enorm"], Ld["sh_up_T"], Ld["sh_down"], e0, rmask, eps=eps, top_k=top_k,
                                 scaling=scaling, gath=gath_l, red=red_l, cy=cy)
            else:
                x = ffn_dense_body(x, a, Ld["n"], Ld["up"], Ld["down_T"], eps=eps, gath=gath_l, red=red_l, cy=cy)
        elif moe and moe_fn is not None:  # expert-TP MoE (moe agent: moe_etp.block_moe)
            x = moe_fn(x, a, Ld, rmask, e0, eps=eps, top_k=top_k, scaling=scaling, ar=ar, gath=gath, red=red,
                       rm_all=rmask_all, **dict(moe_kw))
        elif moe:
            x = ffn_moe_body(x, a, Ld["n"], Ld["gate"], Ld["ups"], Ld["ups_s"], Ld["downs"], Ld["downs_s"],
                             Ld["enorm"], Ld["sh_up_T"], Ld["sh_down"], e0, rmask, eps=eps, top_k=top_k,
                             scaling=scaling, gath=gath, red=red)
        else:
            x = ffn_dense_body(x, a, Ld["n"], Ld["up"], Ld["down_T"], eps=eps, gath=gath, red=red)
        x = mat(x)
        if caps is not None and li in caps:
            capl.append(x)
        if trace:
            tr_a.append(a.clone())
            tr_x.append(x.clone())
    if cy is not None:
        cy.x = None
    pair = head_body(x, *head_args, eps=eps, gath=gath, ag=ag) if head_args is not None else None
    if trace:
        return x, pair, torch.stack(tr_a), torch.stack(tr_x), \
            {k_: torch.stack([d_[k_] for d_ in tr_p]) for k_ in (tr_p[0] if tr_p else {})}
    if caps is not None:
        return ((x, pair) if head_args is not None else (x,)) + (torch.stack(capl),)
    if head_args is not None:  # the last block also runs the LM head
        return x, pair
    return x


def _cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a, sc=None, place=None,
             kv_dep=False, cp_stub=""):
    from . import cp_attn as CPA
    rows, orows = ix["local"][0], ix["local"][1]
    args = (x, rows, orows, Ld["n"]["attention_norm"], Ld["wqkv"], Ld["n"]["q_norm"], Ld["n"]["k_norm"], Ld["wo_T"],
            Kp, Vp, a_out, ix["cp"])
    sp = 2 if "hsel" in ix["cp"] else 1  # KV split across the TP pair (cp_attn._pair_heads)
    kw = dict(tq=tq, D=D, cp=cp, eps=eps, scale=scale, impl=impl, mm=MM, ar=ar, ag=ag, a2a=a2a, sp=sp, sc=sc)
    if Tq == 1:
        return CPA.cp_decode_body(*args, B=B, place=place, kv_dep_=kv_dep, cp_stub=cp_stub, **kw)
    return CPA.cp_prefill(*args, Tq=Tq, place=place, **kw)


def cp_attn_body(x, a_out, Ld, Kp, Vp, ix, sc=None, *, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a, cp_stub=""):
    """One global layer's CP attention launch as its own region (per-layer path); sc = FP8 KV scales or None."""
    return _cp_attn(x, ix, Ld, Kp, Vp, a_out, B, Tq, tq, D, cp, eps, scale, impl, ar, ag, a2a, sc, cp_stub=cp_stub)


def _spread_pads(ids, rmask, n_experts: int):
    """Padded rows (weight 0) still occupy route slots in the kernels' tables: send them to distinct experts in turn
    instead of all to the padding row's top-8 (j144: the EP decode table's 128-route capacity overflowed -> OOB)."""
    T, K = ids.shape
    spread = (torch.arange(T, device=ids.device).view(T, 1) * K + torch.arange(K, device=ids.device).view(1, K)) \
        % n_experts
    return torch.where(rmask > 0, ids, spread.to(ids.dtype))


def moe_pre_body(x, a, n, gate_b, bias_r, gate, rmask, *, kernel_router: bool, top_k: int, scaling: float,
                 gath=lambda t: t):
    """nki MoE path, part 1: residual update after attention, ffn_norm, router (the NKI router kernel for <= 128 rows,
    its torch twin above: the kernel takes T <= 128). Padded rows get routing weight 0."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    x = _gate(_rms(a, n["post_attention_norm"], eps_g()), x, n["post_attention_residual"])
    h = gath(_rms(x, n["ffn_norm"], eps_g()).to(MM))  # rows of every DP group (all-gather dispatch)
    rmask = gath(rmask)
    if kernel_router:
        w8, ids = MD.route(h, {"gate_b": gate_b, "bias_r": bias_r})
    else:
        sc = torch.sigmoid(h.float() @ gate.float())
        ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices.to(torch.int32)
        w8 = sc.gather(1, ids.long())
        w8 = (w8 / (w8.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float()
    return x, h, w8 * rmask, _spread_pads(ids, rmask, gate.shape[1])


def moe_decode_region_body(x, a, n, gate, rmask, L, sh_up_T, sh_down, *, top_k: int, scaling: float, gath, red):
    """nki MoE path, decode (R <= 16 rows): the whole MoE layer in ONE region (launch floors are per region): residual
    update, ffn_norm, torch router (the NKI router fails on repeated in-region calls, moe agent), device tables +
    EP decode kernel (`moe_device.moe_decode_ep`, layouts per its weights), shared expert, one all-reduce of
    [routed | shared] partials, post-ffn norm + residual gate."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    x = _gate(_rms(a, n["post_attention_norm"], eps_g()), x, n["post_attention_residual"])
    h = gath(_rms(x, n["ffn_norm"], eps_g()).to(MM))  # rows of every DP group (all-gather dispatch)
    rmask = gath(rmask)
    sc = torch.sigmoid(h.float() @ gate.float())
    ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices.to(torch.int32)
    w8 = sc.gather(1, ids.long())
    w8 = (w8 / (w8.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float() * rmask
    ids = _spread_pads(ids, rmask, gate.shape[1])
    routed = MD.moe_decode_ep(h, w8, ids, L)
    routed = (routed[0] if isinstance(routed, (tuple, list)) else routed)[:h.shape[0]].float()
    sh = (torch.relu((h @ sh_up_T.T).float()).square().to(MM) @ sh_down).float()
    both = red(torch.cat([routed, sh], dim=-1))
    Hd = routed.shape[1]
    f = both[:, :Hd] + _rms(both[:, Hd:], n["shared_norm"], eps_g())
    return _gate(_rms(f, n["post_ffn_norm"], eps_g()), x, n["post_ffn_residual"])


def moe_post_prefill_body(x, h, L, tb, a2, perm, sh_up_T, sh_down, n, *, world: int, C: int, a2a, ag, red,
                          own_group: str):
    """nki MoE path, prefill (option A): prefill kernel writes the all-to-all send buffer, equal-split all-to-all,
    owner-side sum for the rank's own tokens (tokens of its own DP group, every attn_tp-th one), all-gather of the
    owned blocks over `own_group` (the DP group's ranks; the world at attn_dp 1), token order restored by `perm`.
    h = the rows of every DP group (gathered); the shared expert's partial goes through `red`."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    H = h.shape[1]
    xa = torch.cat([h, h.new_zeros(1, H)])
    send = MD._kern("ep_prefill")[2](xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"],
                                     tb["item_src"], tb["n_items"], a2["slot_dst"], send_rows=world * C,
                                     dn_qb=bool(L.get("lr")))  # whole experts: q-blocked down (moe agent)
    recv = a2a(send[:world * C], "moe_ep")
    if not torch.compiler.is_compiling() and hasattr(recv, "wait"):  # eager (CPU tests): the NKI HOP takes no
        recv = recv.wait()                                           # AsyncCollectiveTensor
    own = MD._kern("owner_sum")[2](recv, a2["gidx"], a2["w_own"])
    routed = ag(own.float(), own_group).index_select(0, perm)
    sh = (torch.relu((h @ sh_up_T.T).float()).square().to(MM) @ sh_down).float()
    f = routed + _rms(red(sh), n["shared_norm"], eps_g())
    return _gate(_rms(f, n["post_ffn_norm"], eps_g()), x, n["post_ffn_residual"])


EPS = 1e-12


def eps_g():
    return EPS


FEED = -1  # step pipelining: SeqRows.tokens == [FEED] = "this row's id is the previous step's sampled token" (on device)


def feed_ids(prev_pair, tmh, *, world: int):
    """Step pipelining: the fed ids of a decode step from the PREVIOUS step's head output, on device. prev_pair =
    head_body's [world * dp * Ts, 2] (per vocab shard (max, argmax)); tmh [3, R] long = (host ids, index of the row's
    request in the previous step's sampled rows, 1 = take the device token). Token = the shard with the largest max,
    the lowest shard among equal maxima (head_all's host rule)."""
    v = prev_pair.view(world, -1, 2)
    best = v[:, :, 0].argmax(dim=0)
    tok = v[:, :, 1].gather(0, best[None]).reshape(-1).long()
    return torch.where(tmh[2] > 0, tok.index_select(0, tmh[1]), tmh[0])


def embed_body(ids, emb, lo, *, gath, red):
    """Vocab-sharded lookup over the world: ids of all DP groups gathered, each rank's vocab slice, reduced back."""
    ids = gath(ids)
    loc = ids - lo
    ok = (loc >= 0) & (loc < emb.shape[0])
    e = emb.index_select(0, torch.where(ok, loc, torch.zeros_like(loc))).float() * ok[:, None].float()
    return red(e)


def head_body(x, rows, norm_w, out_shard, lo, *, eps, gath, ag):
    """Final norm of the sampled rows, gathered over the DP groups, vocab-sharded logits, per-shard (max, argmax)
    all-gathered over the world: [world * dp * rows, 2]."""
    h = gath(_rms(x.index_select(0, rows), norm_w, eps).to(MM))
    logits = (h @ out_shard.T).float()
    mx, am = logits.max(dim=-1)
    pair = torch.stack([mx, (am + lo).float()], dim=-1)  # ids < 2^24: exact in fp32
    return ag(pair, "world")


# ------------------------------------------------------------------------------------------------ the ops object
def _ahead_spec(batch):
    """dspark pipelined verify: (rid, K variants = its pieces) when `batch` is an ahead verify step, else None."""
    if not batch.spec:
        return None
    rid, info = next(iter(batch.spec.items()))
    if not info.get("ahead"):
        return None
    return rid, sum(1 for s in batch.seqs if s.rid == rid)


def _kstack(trees: list):
    """Stack the k-variants of a launch's index tree (lists / dicts of tensors) on a new leading axis."""
    t0 = trees[0]
    if isinstance(t0, torch.Tensor):
        return torch.stack(trees)
    if isinstance(t0, dict):
        return {k: _kstack([t[k] for t in trees]) for k in t0}
    if isinstance(t0, (list, tuple)):
        return type(t0)(_kstack([t[i] for t in trees]) for i in range(len(t0)))
    assert all(t == t0 for t in trees), "a non-tensor index part differs between k-variants"
    return t0


def _ksel(tree, k):
    """Variant k (a [1] long tensor) of a `_kstack`ed index tree (in the region: one select for every consumer)."""
    if isinstance(tree, torch.Tensor):
        return tree.index_select(0, k).reshape(tree.shape[1:])
    if isinstance(tree, dict):
        return {key: _ksel(v, k) for key, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_ksel(v, k) for v in tree)
    return tree


def spec_feed_ids(prev, tmh, *, N: int):
    """Pipelined dspark verify: an ahead verify step's token ids from the previous step's drafter output on device,
    prev = [drafts N | k | g]: piece 0 <- g[k], piece t <- drafts[t - 1]. tmh [3, R] long = (host ids, piece index t,
    1 = take the device token)."""
    k = prev[N:N + 1]
    g0 = prev.index_select(0, N + 1 + k)
    t = tmh[1]
    d = prev.index_select(0, torch.clamp(t - 1, 0, N - 1))
    tok = torch.where(t == 0, g0.expand_as(t), d)
    return torch.where(tmh[2] > 0, tok, tmh[0])


class NeuronOps:
    """Weights, KV pools and compiled regions of one rank. `coll` maps group names to process groups (functional
    collectives); `device` is the rank's neuron device."""

    def __init__(self, cfg, layout, rank: int, synth, global_pages: int, local_pages: int, coll, device,
                 profile: bool = False, log=print, mm_dtype=torch.bfloat16):
        assert layout.attn_cp == 1 and (not layout.kv_split or layout.global_cp_over_dp), \
            f"v0/v1-lite ops: no attn_cp, KV split only with CP over the DP groups ({layout.summary()})"
        self.cfg, self.layout, self.rank, self.coll, self.dev, self.log = cfg, layout, rank, coll, device, log
        # global layers context-parallel over the DP groups (cp_attn.py): pages striped by group (kvcache.GlobalPool)
        self.cp = layout.attn_dp if layout.global_cp_over_dp else 1
        # + KV split across the TP pair (kv_split): the 2 ranks sharing a KV head hold alternate stripes of its pages:
        # ns = 2 x cp stripes, this rank's stripe = g + cp * (pair position) (cp_attn module docstring)
        self.sp = 2 if (self.cp > 1 and layout.kv_split) else 1
        self.ns = self.cp * self.sp
        _g, _, _t = layout.attn_coords(rank)
        self.stripe = _g + self.cp * (_t % self.sp)
        self.pair_u = _t % self.sp
        from .stripes import StripeMap
        # page placement (stripes.py): kv_split_from > 0 gates the split (a sequence's first pages stay replicated in
        # the pair: short contexts keep the H4 attention; j178), kv_split_rep_pages = replicated pages per rank
        self.smap = StripeMap(self.cp, global_pages - 1, self.sp,
                              (layout.kv_split_from // PAGE) if self.sp > 1 else None,
                              (layout.kv_split_rep_pages or None) if self.sp > 1 else None) if self.cp > 1 else None
        self.cp_impl = "torch" if str(device) == "cpu" else "nki"
        self.kv_fp8 = getattr(layout, "global_kv_dtype", "bf16") == "fp8"
        assert not self.kv_fp8 or self.cp > 1, "FP8 global KV needs the CP attention path (global_cp_over_dp)"
        self.profile = profile
        self.options = {"attn_impl": "torch", "moe_impl": "torch", "block": 1, "block_prefill": 1}
        if int(os.environ.get("ERGO_ATTN_AR_ROWS", "0") or 0):  # attn (option attn_ar_rows; env for tests / profiles)
            self.options["attn_ar_rows"] = 1
        if self.kv_fp8 and self.cp_impl != "torch":  # FP8 global KV on device: the prefill chunks dequantize in attn's
            #   kernel (cp_flat_dq). j370: torch's float8_e4m3fn -> float of a region input / kernel output is wrong
            #   on device (rel 2.5; bytes and attn's pages_dq / decode_gather are exact, j369 / j370) - the cause of
            #   j364's FP8 cp_check 0/12
            self.options["cp_flat_dq"] = 1
            from . import cp_attn as _CPA
            _CPA.FLAT_DQ = True
        self.times: dict[str, list] = {}
        c = cfg
        H, D, Hq, Hkv, E = c.hidden_size, c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.num_experts
        _, _, a = layout.attn_coords(rank)
        self.tq, self.kvh = Hq // layout.attn_tp, max(Hkv // layout.attn_tp, 1)
        tq, kvh = self.tq, self.kvh
        assert layout.dense_tp == layout.moe_ep * layout.moe_tp == layout.lm_tp == layout.world, \
            "dense / shared / experts / vocab over the whole world (one reduction of [routed | shared] partials)"
        self.dp, self.g = layout.attn_dp, layout.attn_coords(rank)[0]
        # Coll.red's small-row path selects this group's rows by an index tensor (a graph input, not a constant):
        # the region graphs stay identical on every rank, so one rank's precompile serves all (warm-up phase A)
        coll.gsel = {n: torch.arange(self.g * n, (self.g + 1) * n, dtype=torch.long).to(device) for n in (1, 2, 4, 8, 16, 32)}
        di = rank % layout.dense_tp
        li = rank % layout.lm_tp
        ep, _ = layout.moe_coords(rank)
        self.e_per = E // layout.moe_ep
        self.e0 = ep * self.e_per
        self.e0_t = torch.tensor(self.e0, dtype=torch.long, device=device)
        global MM, EPS
        MM = mm_dtype
        EPS = cfg.rms_norm_eps
        to = lambda t: t.to(device=device, dtype=mm_dtype) if t.dtype == torch.bfloat16 else t.to(device)  # noqa: E731
        t0 = time.time()
        V = c.vocab_size
        vs = V // layout.lm_tp
        self.vlo = torch.tensor(li * vs, dtype=torch.long, device=device)  # a tensor: one graph for every rank
        self.emb = to(synth.rows("tok_embeddings", li * vs, (li + 1) * vs))
        self.out = to(synth.rows("output", li * vs, (li + 1) * vs))
        self.final_norm = to(synth.final_norm())
        self.L = []
        for i in range(c.num_hidden_layers):
            p = f"layers.{i}."
            nh = dict(synth.norms(i))
            # the rank's expert-norm rows only, sliced on the HOST: [256, H] is 8 MiB per MoE layer (engine2, 0.49 GiB
            # per core); a device-side slice + clone hit 'nrt_tensor_copy ... Cannot copy 18446744073708503040 bytes'
            # at load on every rank (j189)
            en = nh.pop("expert_norm", None)
            n = {k: to(gate_coefs(v) if GATE_PRE and k in GATE_KEYS else v) for k, v in nh.items()}
            q = synth.rows(p + "wqkv", a * tq * D, (a + 1) * tq * D)
            k0 = (a * Hkv // layout.attn_tp) if layout.attn_tp > Hkv else a * kvh  # KV head (replicated if tp > 8)
            kk = synth.rows(p + "wqkv", Hq * D + k0 * D, Hq * D + (k0 + kvh) * D)
            vv = synth.rows(p + "wqkv", (Hq + Hkv) * D + k0 * D, (Hq + Hkv) * D + (k0 + kvh) * D)
            Ld = dict(n=n, wqkv=to(torch.cat([q, kk, vv])), wo_T=to(synth.rows(p + "wo_T", a * tq * D, (a + 1) * tq * D)),
                      kind="global" if c.is_global(i) else "local")
            if c.is_moe(i):
                Fs, dsh = c.shared_intermediate_size // layout.dense_tp, di
                from .moe_kl import shared_group
                if shared_group():  # shared expert sliced over the group's attn_tp ranks (moe_kl.shared_group)
                    Fs, dsh = c.shared_intermediate_size // layout.attn_tp, layout.attn_coords(rank)[2]
                Ld["gate"] = to(synth.full(p + "gate"))
                Ld["sh_up_T"] = to(synth.rows(p + "shared_up_T", dsh * Fs, (dsh + 1) * Fs))
                Ld["sh_down"] = to(synth.rows(p + "shared_down", dsh * Fs, (dsh + 1) * Fs))
                ex = [synth.expert(i, e) for e in range(self.e0, self.e0 + self.e_per)]
                if layout.moe_tp > 1:  # expert-TP (C1 layouts, moe agent: moe_etp.py): this rank's slices
                    from .moe_etp import etp_slices
                    ex = etp_slices(ex, layout, rank, c.moe_intermediate_size)
                one_copy = os.environ.get("ERGO_MOE_ONE_COPY", "0") == "1" and layout.moe_tp == 1
                if one_copy:  # kernel layout built on the host at load: the torch copy never reaches the device
                    from merlin.serving.ergo.neuron.ops import moe_device as MD  # (moe agent; moe_kl.py reads it for torch MoE)
                    Lk = MD.ep_layer_weights(torch.stack([x[0] for x in ex]), torch.stack([x[1] for x in ex]),
                                             torch.stack([x[2] for x in ex]), torch.stack([x[3] for x in ex]),
                                             en[self.e0:self.e0 + self.e_per].float(),
                                             synth.full(p + "gate").to(torch.bfloat16), nh["router_bias"].float(),
                                             list(range(self.e_per)))
                    Lk["local"] = torch.arange(self.e0, self.e0 + self.e_per, dtype=torch.int64)
                    Lk["local_rep"] = Lk["local"].float().view(1, -1).repeat(128, 1).contiguous()  # router tables
                    self.__dict__.setdefault("_nki_L_load", {})[i] = {
                        k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in Lk.items()}
                else:
                    Ld["ups"] = to(torch.stack([x[0] for x in ex]))
                    Ld["ups_s"] = to(torch.stack([x[1] for x in ex]))
                    Ld["downs"] = to(torch.stack([x[2] for x in ex]))
                    Ld["downs_s"] = to(torch.stack([x[3] for x in ex]))
                # the rank's rows only: the [256, H] table (8 MiB per MoE layer, 0.49 GiB per core) is not kept (engine2,
                # tools/hbm_budget.py); n no longer carries it into the FFN regions
                Ld["enorm"] = to(en[self.e0:self.e0 + self.e_per].contiguous())
            else:
                F = c.first_dense_intermediate_size // layout.dense_tp
                Ld["up"] = to(synth.rows(p + "up", di * F, (di + 1) * F))
                Ld["down_T"] = to(synth.rows(p + "down_T", di * F, (di + 1) * F))
            self.L.append(Ld)
        log(f"weights built + on device in {time.time() - t0:.1f} s")
        if getattr(self, "_nki_L_load", None):  # ERGO_MOE_ONE_COPY: torch MoE reads the kernel copy (moe_kl.py)
            self._free_torch_experts = True
            self._nki_moe_init()
        # KV pools: [pages * 128, kvh, D] per layer; the last page is scratch (never allocated by the scheduler)
        self.gp, self.lp = global_pages, local_pages
        self.pools = {}
        for i in range(c.num_hidden_layers):
            n_pages = global_pages if c.is_global(i) else local_pages
            if c.is_global(i) and self.kv_fp8:  # FP8 global KV (kvquant.py): E4M3 pages + per-token fp32 scales
                # E4M3 bytes as float8_e4m3fn (cp_attn.KV8_STORE "f8", attn j393: the KV write is an index_copy_ of
                #   the fp8 rows, 0.024 ms vs 2.46 ms through uint8; CPU writes go through uint8 views, cp_attn._put8)
                #   or uint8 ("u8"); zeros allocated as uint8 and viewed (an alias, no device op); the kernels read fp8
                from .cp_attn import KV8_STORE
                st = torch.float8_e4m3fn if KV8_STORE == "f8" else torch.uint8
                self.pools[i] = (torch.zeros(n_pages * PAGE, kvh, D, dtype=torch.uint8, device=device).view(st),
                                 torch.zeros(n_pages * PAGE, kvh, D, dtype=torch.uint8, device=device).view(st),
                                 torch.ones(n_pages * PAGE, dtype=torch.float32, device=device),
                                 torch.ones(n_pages * PAGE, dtype=torch.float32, device=device))
                continue
            self.pools[i] = (torch.zeros(n_pages * PAGE, kvh, D, dtype=mm_dtype, device=device),
                             torch.zeros(n_pages * PAGE, kvh, D, dtype=mm_dtype, device=device))
        self.host: dict = {}
        self._spec_on = self._spec_verify = False  # dspark: target-layer captures / a verify block (begin)
        self._compile()

    # ---------------------------------------------------------------------------------------------- regions
    def _compile(self):
        if str(self.dev) == "cpu":  # CPU tests of the region bodies: eager
            self.r_attn, self.r_dense, self.r_moe = attn_body, ffn_dense_body, ffn_moe_body
            self.r_attn_dbg = attn_body_dbg
            self.r_embed, self.r_head = embed_body, head_body
            self.r_moe_pre = self.r_moe_dec = self.r_moe_pre_fill = None
            from .moe_etp import ffn_moe_etp_body, moe_etp_decode_body
            self.r_moe_etp, self.r_moe_etp_dec = ffn_moe_etp_body, moe_etp_decode_body
            from .moe_kl import ffn_moe_kl_body, moe_decode_kl_body, moe_prefill_dense_body, moe_prefill_region_body
            self.r_moe_kl, self.r_moe_pre1, self.r_moe_pre2 = ffn_moe_kl_body, moe_prefill_region_body, \
                moe_prefill_dense_body
            self.r_moe_dec_kl = moe_decode_kl_body
            self.r_moe_fill, self.r_moe_pre, self.r_moe_dec = moe_post_prefill_body, moe_pre_body, moe_decode_region_body
            self.r_block = block_body
            self.r_cp = cp_attn_body
            self.r_lsync = lsync_body
            self.cp_bodies = None
            return
        from libtorch_neuronx_lite.compile.native_backend import register

        import torch._dynamo
        torch._dynamo.config.cache_size_limit = 4096
        torch._dynamo.config.recompile_limit = 4096
        torch._dynamo.config.accumulated_recompile_limit = 1 << 20
        be = register()
        comp = lambda f: torch.compile(f, backend=be, fullgraph=True, dynamic=False)  # noqa: E731
        self.r_attn = comp(attn_body)
        self.r_lsync = comp(lsync_body)
        self.r_attn_dbg = comp(attn_body_dbg)
        self.r_dense = comp(ffn_dense_body)
        self.r_moe = comp(ffn_moe_body)
        self.r_embed = comp(embed_body)
        self.r_head = comp(head_body)
        self.r_block = comp(block_body)
        from .moe_etp import ffn_moe_etp_body, moe_etp_decode_body
        self.r_moe_etp, self.r_moe_etp_dec = comp(ffn_moe_etp_body), comp(moe_etp_decode_body)
        from .moe_kl import ffn_moe_kl_body, moe_decode_kl_body, moe_prefill_dense_body, moe_prefill_region_body
        self.r_moe_kl, self.r_moe_pre1, self.r_moe_pre2 = (comp(ffn_moe_kl_body), comp(moe_prefill_region_body),
                                                           comp(moe_prefill_dense_body))
        self.r_moe_dec_kl = comp(moe_decode_kl_body)
        self.r_cp = comp(cp_attn_body)
        if self.cp > 1:
            from . import cp_attn as CPA
            CPA.kernels()
            self.cp_bodies = dict(qkv=comp(CPA.cp_pre_qkv_body), chunk=comp(CPA.cp_pre_chunk_body),
                                  out=comp(CPA.cp_pre_out_body), chunks=comp(CPA.cp_pre_chunks_body))
        self.r_moe_pre, self.r_moe_dec, self.r_moe_fill = (comp(moe_pre_body), comp(moe_decode_region_body),
                                                           comp(moe_post_prefill_body))

    def reset(self) -> None:
        """Request-independent state only: zero the KV pools, drop the host store and per-step buffers."""
        for pl in self.pools.values():  # zero_() on a device pool raises ("ReserveSpace on shared storage", j120)
            for t in pl:  # K, V (+ the FP8 scales)
                t.copy_(torch.zeros(t.shape, dtype=t.dtype, device=t.device))
        self.host.clear()
        self.times.clear()
        if getattr(self, "dspark", None) is not None:  # the draft ring too (warm-up / service reset)
            self.dspark.reset()

    OPTIONS = {"pack_idx": int, "ship_cache": int, "reuse_aout": int, "fold_embed": int, "fold_head": int, "block_trace": int, "fresh_a": int, "place_gather": int, "attn_cur_kv": int, "attn0_split": int, "attn_kv_dep": int, "coll_copy": int, "coll_pad": int, "carry": int, "rm_all": int, "attn_ar_mode": str, "attn_dbg": int, "profile": bool, "attn_impl": str, "moe_impl": str, "block": int, "moe_prefill": str, "moe_decode": str, "block_prefill": int,
               "cp_fixed_pages": int, "local_attn": str, "cp_stub": str, "verify_local": str,
               "cp_prefill_flat": int, "cp_flat_dq": int, "attn_ar_rows": int}  # impls: "torch" (v0); kernels register more

    def set_option(self, key, value) -> dict:
        if key not in self.OPTIONS:
            raise KeyError(f"unknown engine option {key!r}; known: {sorted(self.OPTIONS)}")
        if key == "profile":
            self.profile = bool(value)
        elif key in ("pack_idx", "ship_cache", "reuse_aout", "fold_embed", "fold_head", "block_trace", "fresh_a", "place_gather", "attn_dbg", "attn_cur_kv", "attn0_split", "attn_kv_dep", "coll_copy", "rm_all", "carry", "attn_ar_rows"):  # engine2 per-step host->device options (0 = off,
            #   the default until device-checked): packed block inputs / device-tensor reuse / a_out reuse
            self.options[key] = int(value)
        elif key == "coll_pad":  # debug: distinct collective output shapes inside regions (COLL_PAD)
            self.options[key] = int(value)
            COLL_PAD[0] = int(value)
        elif key == "attn_ar_mode":  # debug A/B of the block regions' attention all-reduce (neuron_ops._ar_mode)
            if value not in ("ar", "ag_sum", "dep"):
                raise ValueError(f"attn_ar_mode={value!r} (choices ar, ag_sum, dep)")
            self.options[key] = value
        elif key in ("block", "block_prefill"):
            self.options[key] = max(1, int(value))
            if key == "block_prefill":  # SP prefill block regions: one fixed CP chunk size (cp_attn.BLOCK_SP_C)
                from . import cp_attn as CPA
                CPA.BLOCK_SP_C = 1024 if self.options[key] > 1 else 0
        elif key == "cp_fixed_pages":  # engine2: CP decode indices at a fixed page count (one whole-step graph per batch
            #                            bucket; with it the device always uses decode_gather_dyn: per-row folds)
            self.options[key] = max(0, int(value))
        elif key == "cp_flat_dq":  # attn: FP8 global KV prefill chunks dequantized inside the page gather kernel
            from . import cp_attn as CPA
            self.options[key] = int(value)
            CPA.FLAT_DQ = bool(self.options[key])
        elif key == "cp_prefill_flat":  # attn: SP prefill steps' CP key chunks in ONE region per global layer, one
            #   flat-kernel call per chunk over all groups' rows (cp_attn.cp_pre_chunks_body); 0 = per-chunk regions
            self.options[key] = int(value)
        elif key == "verify_local":  # attn (dspark verify A/B): the fused option's verify-launch local path, "" =
            #   the default (fused_v: gathered write + nkilib block), "fused_t": the torch path on the transposed weights
            if value not in ("", "fused_t", "fused_v"):
                raise ValueError(f"verify_local={value!r} not available (choices ('', 'fused_t', 'fused_v'))")
            self.options[key] = value
        elif key == "cp_stub":  # attn, BENCH ONLY (wrong tokens): global CP decode layers with "proj" = zero q / k / v
            #   and o-proj partial (the _qkv / o-proj ends' share), "all" = no global decode attention at all
            if value not in ("", "proj", "all"):
                raise ValueError(f"cp_stub={value!r} not available (choices ('', 'proj', 'all'))")
            self.options[key] = value
        elif key == "local_attn":  # attn: local decode attention ("nki": the core kernel; "fused": the whole layer's
            #   attention in one nkilib block, local wqkv held transposed; ops/attn_local.py)
            if value not in ("torch", "nki", "fused", "fusedn", "skip"):  # skip: bench only (share bound)
                raise ValueError(f"local_attn={value!r} not available (choices ('torch', 'nki', 'fused', 'fusedn', "
                                 "'skip'))")
            if value.startswith("fused") and (self.kvh != 1 or self.cfg.head_dim != 128):
                raise ValueError(f"local_attn=fused needs 1 KV head per rank and head_dim 128 ({self.kvh}, "
                                 f"{self.cfg.head_dim})")
            was = self.options.get(key, "torch").startswith("fused")
            if was != value.startswith("fused"):  # local layers' wqkv [(tq+2)*D, H] <-> [H, (tq+2)*D] (one copy at a time)
                for Ld in self.L:  # on the host: eager .t().contiguous() of a device tensor raises on Neuron
                    if Ld.get("kind") == "local":  #   lite (j307); 12.6 MB per layer once, one layer at a time
                        w = Ld["wqkv"]
                        Ld["wqkv"] = w.cpu().t().contiguous().to(w.device)
            self.options[key] = value
        elif key == "moe_decode":  # NKI EP decode MoE on the one kernel-layout copy, decode blocks too (moe_kl.py)
            if value not in ("torch", "nki"):
                raise ValueError(f"moe_decode={value!r} not available (choices ('torch', 'nki'))")
            if value == "nki":
                self._free_torch_experts = True
                self._nki_moe_init()
            self.options["moe_decode"] = value
        elif key == "moe_prefill":  # NKI option-A prefill MoE, torch decode; one (kernel-layout) expert copy (moe_kl.py)
            # nki1: the whole layer in one region (device tables, all-to-all combine); nki2: same with the dense
            # combine (reduce-scatter with the shared expert; moe agent, moe_kl.py)
            if value not in ("torch", "nki", "nki1", "nki2"):
                raise ValueError(f"moe_prefill={value!r} not available (choices ('torch', 'nki', 'nki1', 'nki2'))")
            if value in ("nki", "nki1", "nki2"):
                self._free_torch_experts = True
                self._nki_moe_init()
            self.options["moe_prefill"] = value
        else:
            ok = {"attn_impl": ("torch",), "moe_impl": ("torch", "nki", "nki_decode")}[key]
            if value not in ok:
                raise ValueError(f"{key}={value!r} not available (choices {ok})")
            if key == "moe_impl" and value in ("nki", "nki_decode"):
                self._free_torch_experts = value == "nki"
                self._nki_moe_init()
            self.options[key] = value
        return dict(self.options, profile=self.profile)

    def _nki_moe_init(self):
        """Kernel-layout weights of the rank's experts (moe_device.ep_layer_weights) for every MoE layer, built once."""
        if getattr(self, "_nki_L", None) is not None:
            return
        from merlin.serving.ergo.neuron.ops import moe_device as MD
        MD.build_kernels()
        if getattr(self, "_nki_L_load", None):  # ERGO_MOE_ONE_COPY: built at load
            self._nki_L = self._nki_L_load
            return
        self._nki_L = {}
        loc = list(range(self.e0, self.e0 + self.e_per))
        import gc
        for i, Ld in enumerate(self.L):
            if "ups" not in Ld:
                continue
            up, us, dn, ds = (Ld[k].cpu() for k in ("ups", "ups_s", "downs", "downs_s"))
            if self._free_torch_experts:  # full model: both copies do not fit (j156 / j224 OOM): free this layer's
                for k in ("ups", "ups_s", "downs", "downs_s"):  # device copy BEFORE allocating its kernel copy
                    Ld.pop(k, None)
                gc.collect()
            enorm = Ld["enorm"].cpu()
            Lk = MD.ep_layer_weights(up, us, dn, ds, enorm, Ld["gate"].cpu().to(torch.bfloat16),
                                     Ld["n"]["router_bias"].cpu(), list(range(self.e_per)))
            Lk["local"] = torch.tensor(loc, dtype=torch.int64)
            Lk["local_rep"] = Lk["local"].float().view(1, -1).repeat(128, 1).contiguous()  # router tables input
            self._nki_L[i] = {k: (v.to(self.dev) if isinstance(v, torch.Tensor) else v) for k, v in Lk.items()}

    def _moe_nki(self, i, x, a):
        from merlin.serving.ergo.neuron.ops import moe_device as MD
        Ld, Lk, lay = self.L[i], self._nki_L[i], self.layout
        R = x.shape[0]
        cfg = self.cfg
        if R <= 16:  # decode: one region per MoE layer
            return self._timed("moe_nki_dec", self.r_moe_dec, x, a, Ld["n"], Ld["gate"], self.rmask, Lk,
                               Ld["sh_up_T"], Ld["sh_down"], top_k=cfg.num_experts_per_tok,
                               scaling=cfg.moe_routed_scaling_factor, gath=self.coll.gath, red=self.coll.red)
        # prefill (option A): router region -> host tables (sort / scatter do not compile on device, j90) -> kernels
        x1, h, w8, ids = self._timed("moe_router", self.r_moe_pre, x, a, Ld["n"], Lk["gate_b"], Lk["bias_r"],
                                     Ld["gate"], self.rmask, kernel_router=False, top_k=cfg.num_experts_per_tok,
                                     scaling=cfg.moe_routed_scaling_factor, gath=self.coll.gath)
        world, tp, dp = lay.moe_ep, lay.attn_tp, self.dp
        T = h.shape[0]  # dp * R gathered rows (group-major)
        # every rank owns the same number of rows (n_own; static shapes for the owner sum and the all-gather): when
        # the rows do not divide evenly, the short ranks pad with a repeat of a real row summed with weight 0
        # (moe agent; j147: R 188 over tp 16 gave 12 / 11-row owner sums -> mismatched all-gather, hang)
        if dp > 1:  # owners: the token's own DP group, every tp-th row on each of its ranks
            q = torch.arange(T)
            owner = (q // R) * tp + (q % R) % tp
            t_idx = lay.attn_coords(self.rank)[2]
            n_own = -(-R // tp)
            own = self.g * R + torch.arange(t_idx, R, tp)
            pad_row = self.g * R
            perm = torch.tensor([(j % tp) * n_own + j // tp for j in range(R)])
            grp = "attn_tp"
        else:
            owner = torch.arange(T) % world
            n_own = -(-T // world)
            own = torch.arange(self.rank, T, world)
            pad_row = 0
            perm = torch.tensor([(j % world) * n_own + j // world for j in range(T)])
            grp = "moe_ep"
        # static per chunk size (no data dependence: every rank and warm-up's dummy-id precompile pick the same
        # shape; j172): worst-case W and C (moe agent; data-dependent C from 5147984 removed)
        from .moe_kl import prefill_capacity_static
        W, C = prefill_capacity_static(T, self.e_per, world, n_own)
        n_real = own.numel()
        own = torch.cat([own, own.new_full((n_own - n_real,), pad_row)])
        t = MD.prefill_tables_host(ids, w8, owner, own, Lk["local"], self.rank, world, W, C)
        t["w_own"][n_real:] = 0.0
        t["gidx"][n_real:] = -1  # pad rows gather nothing (sum 0)
        if t.pop("overflow"):
            self.log(f"moe prefill overflow at C={C} (layer {i}); rerun with a larger C")
        td = {k: v.to(self.dev) for k, v in t.items()}
        tb = dict(item_e=td["item_e"], item_src=td["item_src"], n_items=td["n_items"])
        a2 = dict(slot_dst=td["slot_dst"], gidx=td["gidx"], w_own=td["w_own"])
        return self._timed("moe_nki_pre", self.r_moe_fill, x1, h, Lk, tb, a2, perm.to(self.dev), Ld["sh_up_T"],
                           Ld["sh_down"], Ld["n"], world=world, C=C, a2a=self.coll.a2a, ag=self.coll.ag,
                           red=self.coll.red, own_group=grp)

    LAG = 24  # NRT queues at most 63 executions per core ("Execution Queue Full", j139): wait on the output of the
    #           launch LAG back (never the newest: the device queue stays busy)

    def _timed(self, name, fn, *a, **k):
        if not self.profile:
            out = fn(*a, **k)
            q = self.__dict__.setdefault("_inflight", [])
            q.append(out[0] if isinstance(out, (tuple, list)) else out)
            if len(q) > self.LAG:
                q.pop(0).reshape(-1)[:1].cpu()
            return out
        t0 = time.perf_counter()
        out = fn(*a, **k)
        o = out[0] if isinstance(out, (tuple, list)) else out
        o.reshape(-1)[:1].cpu()
        self.times.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
        return out

    # ---------------------------------------------------------------------------------------------- engine API
    def run_ops(self, ops) -> None:
        if KV_BATCH_OPS:
            return self._run_ops_batched(ops)
        for op in ops:
            if op[0] in ("spill", "fill") and op[1] == "g" and self.cp > 1:  # striped: local page G // ns
                G = op[2] if op[0] == "spill" else op[3]
                loc = self.smap.local_on(G, self.g, self.pair_u)
                if loc is None:  # the pair partner's split stripe (same DP group's op list)
                    continue
                op = (op[0], "g", loc, op[3]) if op[0] == "spill" else (op[0], "g", op[2], loc)
            if op[0] == "spill":
                _, pool, page, hid = op
                ls = [i for i in self.pools if (self.L[i]["kind"] == "global") == (pool == "g")]
                self.host[hid] = [tuple(t[page * PAGE:(page + 1) * PAGE].to("cpu", copy=True) for t in self.pools[i])
                                  for i in ls]  # copy: .cpu() of a CPU pool is a view (CPU tests); FP8: + scales
            elif op[0] == "fill":
                _, pool, hid, page = op
                ls = [i for i in self.pools if (self.L[i]["kind"] == "global") == (pool == "g")]
                for i, parts in zip(ls, self.host[hid]):
                    for t, h in zip(self.pools[i], parts):
                        t[page * PAGE:(page + 1) * PAGE] = h.to(self.dev)
            elif op[0] == "hfree":
                self.host.pop(op[1], None)
            elif op[0] == "lsync":  # ring sync: owner -> helper local pages (a collective over attn_dp; generic:
                #                     SP prefill of prefix-hit follow-ups, dspark verify streaks)
                ring_sync(self, op, self.r_lsync)

    def _kv_parts(self, pool: str):
        """Per part index (K, V[, Ks, Vs]): the tuple of every layer's tensor of the pool kind ('g' / 'l')."""
        ls = [i for i in sorted(self.pools) if (self.L[i]["kind"] == "global") == (pool == "g")]
        return ls, tuple(tuple(self.pools[i][j] for i in ls) for j in range(len(self.pools[ls[0]])))

    def _kv_buckets(self, pool: str):
        """The pool kind's batch buckets: KV_BATCH_PAGES clamped to its pages (local pools are small) and to
        KV_BATCH_BYTES of staged copy per batch (global FP8 ~0.53 MiB per page over 16 layers, local BF16 ~3 MiB over
        48: 60 / 10 pages at 32 MiB)."""
        key = (pool, KV_BATCH_PAGES, KV_BATCH_BYTES)
        memo = self.__dict__.setdefault("_kvb_memo", {})
        if key not in memo:
            ls, parts = self._kv_parts(pool)
            per = sum(t[:PAGE].numel() * t.element_size() for ts in parts for t in ts) if ls else 1
            cap = max(1, KV_BATCH_BYTES // max(1, per))
            memo[key] = sorted({min(b, cap, self.gp if pool == "g" else self.lp) for b in KV_BATCH_PAGES})
        return memo[key]

    def _kv_rows(self, pages, pool: str):
        n = len(pages)
        nb = next((b for b in self._kv_buckets(pool) if b >= n), n)
        scratch = (self.gp if pool == "g" else self.lp) - 1
        pg = torch.tensor(list(pages) + [scratch] * (nb - n), dtype=torch.long)
        return (pg[:, None] * PAGE + torch.arange(PAGE)).reshape(-1), nb

    def _run_ops_batched(self, ops) -> None:
        """run_ops with the host tier's spill / fill ops batched (ERGO_KV_BATCH_OPS=1, scaffold's async-tier track):
        consecutive spills (fills) of one pool kind become one gather region + one D2H copy per part (one H2D copy per
        part + one scatter region), instead of one copy per page, layer and part. Same order semantics as run_ops: a
        batch is flushed before any other op, a change of kind, or a page / host id seen twice."""
        run, key, seen = [], None, set()

        def flush():
            nonlocal run, key, seen
            if not run:
                return
            kind, pool = key
            ls, parts = self._kv_parts(pool)
            if kind == "spill":
                rows, nb = self._kv_rows([pg for pg, _ in run], pool)
                fn = self.__dict__.setdefault("_r_kvpack", kv_pack_body if self.cp_impl == "torch" else
                                              self._comp_small(kv_pack_body))
                st = [t.to("cpu") for t in fn(parts, rows.to(self.dev))]
                for j, (_, hid) in enumerate(run):
                    sl = slice(j * PAGE, (j + 1) * PAGE)
                    self.host[hid] = [tuple(s_[li, sl].clone() for s_ in st) for li in range(len(ls))]
            else:
                rows, nb = self._kv_rows([pg for _, pg in run], pool)
                staged = []
                for jp in range(len(parts)):
                    ex = self.host[run[0][0]][0][jp]
                    buf = torch.zeros((len(ls), nb * PAGE) + tuple(ex.shape[1:]), dtype=ex.dtype)
                    for j, (hid, _) in enumerate(run):
                        for li in range(len(ls)):
                            buf[li, j * PAGE:(j + 1) * PAGE] = self.host[hid][li][jp]
                    staged.append(buf.to(self.dev))
                if nb > len(run):  # padding rows write the scratch page with what it already holds (zeros moved in)
                    pass
                fn = self.__dict__.setdefault("_r_kvunpack", kv_unpack_body if self.cp_impl == "torch" else
                                              self._comp_small(kv_unpack_body))
                fn(parts, rows.to(self.dev), tuple(staged))
            run, key, seen = [], None, set()

        for op in ops:
            if op[0] in ("spill", "fill") and op[1] == "g" and self.cp > 1:  # striped: local page G // ns
                G = op[2] if op[0] == "spill" else op[3]
                loc = self.smap.local_on(G, self.g, self.pair_u)
                if loc is None:
                    continue
                op = (op[0], "g", loc, op[3]) if op[0] == "spill" else (op[0], "g", op[2], loc)
            if op[0] in ("spill", "fill"):
                k = (op[0], op[1])
                ident = (op[2], op[3])
                if key != k or ident[0] in seen or ident[1] in seen or len(run) >= self._kv_buckets(op[1])[-1]:
                    flush()
                    key = k
                run.append((op[2], op[3]))
                seen.update(ident)
                continue
            flush()
            if op[0] == "hfree":
                self.host.pop(op[1], None)
            elif op[0] == "lsync":
                ring_sync(self, op, self.r_lsync)
        flush()

    def warm_kvops(self) -> None:
        """ERGO_KV_BATCH_OPS: compile + load the batched spill / fill regions for every page bucket and pool kind
        (scratch-page rows only: no data moves that matter). Rank-local (no collectives)."""
        if not KV_BATCH_OPS:
            return
        for pool in ("g", "l"):
            ls, parts = self._kv_parts(pool)
            if not ls:
                continue
            for nb in self._kv_buckets(pool):
                rows, _ = self._kv_rows([(self.gp if pool == "g" else self.lp) - 1] * nb, pool)
                pk = self.__dict__.setdefault("_r_kvpack", kv_pack_body if self.cp_impl == "torch" else
                                              self._comp_small(kv_pack_body))
                st = pk(parts, rows.to(self.dev))
                uk = self.__dict__.setdefault("_r_kvunpack", kv_unpack_body if self.cp_impl == "torch" else
                                              self._comp_small(kv_unpack_body))
                uk(parts, rows.to(self.dev), tuple(st))

    def _comp_small(self, fn):
        from libtorch_neuronx_lite.compile.native_backend import register
        return torch.compile(fn, backend=register(), fullgraph=True, dynamic=False)

    def warm_lsync(self) -> None:
        """Compile + load the ring-sync region (one graph, LSYNC_PAGES padded): a no-op sync of scratch pages. Every
        rank calls it at the same point (a collective over attn_dp)."""
        if self.dp > 1:
            ring_sync(self, ("lsync", 0, {}), self.r_lsync)

    # ---------------------------------------------------------------------------------------------- warm-up hooks
    def warmup_ctx(self, max_context: int) -> list[int]:
        """The distinct global key-length buckets up to max_context (engine2's warmup.plan)."""
        out, c = [], KEY_BLOCK
        while c <= max_context:
            out.append(kbucket(c))
            c = kbucket(c) + 1
        return sorted(set(out))

    def warmup_ctx_cp(self, max_context: int) -> list[int]:
        """CP: one context per prefill chunk bucket C (4 .. FLAT_PAGES pages per rank) and, without cp_fixed_pages,
        per decode page bucket (128, 256, .. pages per rank) up to max_context: then no context length a request
        reaches compiles a new graph."""
        if self.cp <= 1:
            return []
        from . import cp_attn as CPA
        ns = getattr(self, "ns", self.cp)
        out, C = [], 4
        while C <= CPA.FLAT_PAGES and C * PAGE * ns <= max_context:
            out.append(C * PAGE * ns)
            C *= 2
        if not int(self.options.get("cp_fixed_pages", 0) or 0):
            n = 128
            while n * PAGE * ns <= max_context:
                out.append(n * PAGE * ns)
                n *= 2
            if out and out[-1] < max_context:
                out.append(max_context)
        return out

    def shape_key(self, c: dict) -> tuple:
        """The graphs a warm-up case (B sequences of n rows at context ctx, every DP group alike) runs here:
        attention launch shapes, the row bucket of the FFN / embed / head, and the block structure for decode."""
        B, n, ctx = c["B"], c["n"], c["ctx"]
        start = ctx - n
        loc = kbucket(ctx - max(0, start - (WINDOW - 1)))
        if self.cp > 1:  # CP: the global layers' shapes depend on the context only via page buckets (cp_attn), not
            #             on kbucket(ctx): prefill chunk C (prefill_index) / decode page table n (or the fixed table)
            from . import cp_attn as CPA
            ns = getattr(self, "ns", self.cp)
            lp_ = -(-(-(-ctx // PAGE)) // ns)  # this rank's pages of the sequence (about)
            fixed = int(self.options.get("cp_fixed_pages", 0) or 0)
            cpre = min(CPA.pow2_at_least(max(1, lp_), 4), CPA.FLAT_PAGES)
            sm = getattr(self, "smap", None)
            if sm is not None and sm.sp > 1 and 0 < sm.j0 < (1 << 59):  # gated split (engine2, j458): prefill_index
                #   picks C per part from the longest per-rank list: rep (pages before the gate) and spl (after it)
                last = (ctx - 1) // PAGE
                rep_p = -(-min(last + 1, sm.j0) // sm.cp)
                spl_p = -(-max(0, last + 1 - sm.j0) // sm.ns)
                cpre = min(CPA.pow2_at_least(max(1, rep_p), 4), CPA.FLAT_PAGES)
                if spl_p:
                    cpre = (cpre, "spl", min(CPA.pow2_at_least(spl_p, 4), CPA.FLAT_PAGES))
            if int(self.options.get("cp_prefill_flat", 0) or 0) and c.get("kind") == "sp_prefill":  # attn: one chunks
                #   region per global layer: its graph per (C, pow2 chunk count) (cp_attn._sp_chunks)
                cpre = (cpre, CPA.pow2_at_least(-(-max(1, lp_) // cpre), 1))
            if int(self.options.get("cp_flat_dq", 0) or 0):  # attn: the FP8 prefill chunks' dequant path (other graphs)
                cpre = (cpre, "dq")
            cdec = fixed or CPA.pow2_at_least(max(1, lp_), 128)
        rows = B * n
        if c.get("kind") == "sp_prefill":
            rows = max(rows, SP_TQ)  # (plan_rows pads SP steps)
        R = bucket(rows, (16, 64, 256, 1024, 2048, 4096)) if self.dp > 1 else bucket(rows)
        md = (self.options.get("moe_decode", "torch"), self.options.get("moe_prefill", "torch"))
        if n == 1:
            md = md + (self.options.get("local_attn", "torch"), self.options.get("cp_stub", ""),
                       self.options.get("verify_local", ""),
                       int(self.options.get("attn_ar_rows", 0) or 0))  # attn: local decode
            #   attention impl; bench-only global decode stub
            R = bucket(rows, DECODE_ROWS)  # as plan_rows
            att = ("dec", bucket(B, attn_rows()), cdec if self.cp > 1 else kbucket(ctx), loc)
            nb = int(self.options.get("block", 1)) if self.options.get("moe_impl", "torch") == "torch" else 1
            if self.cp > 1:  # CP decode's attended rows (cp_attn, 869e948): Br 1 for a single-row step, else Bt
                Bt = self.cp * bucket(B, attn_rows())
                att = att + (1 if (c.get("ng") or self.cp) * B == 1 else Bt,)
            return att, R, bucket(B), ("block", nb, self.options.get("moe_impl")) + md
        mp = self.options.get("moe_prefill", "torch")
        blk = self.options.get("moe_impl", "torch") == "torch" and mp in ("torch", "nki1", "nki2")  # as ErgoEngine.forward
        nbp = int(self.options.get("block_prefill", 1)) if blk else 1
        if c.get("kind") != "sp_prefill":
            nbp = 1  # (ErgoEngine.forward: block prefill regions for SP steps only)
        elif nbp > 1 and self.cp > 1:
            cpre = ("n", -(-max(1, lp_) // CPA.BLOCK_SP_C)) if CPA.BLOCK_SP_C else cpre  # the chunk count
            if CPA.BLOCK_SP_C and int(self.options.get("cp_flat_dq", 0) or 0):  # attn: (the dequant path, as above)
                cpre = (cpre, "dq")
        tq = bucket(n, (128, 256, 512, 1024, 2048, 4096))
        if c.get("kind") == "sp_prefill":
            tq = max(tq, SP_TQ)  # (begin pads SP pieces)
        att = ("pre", B, tq, cpre if self.cp > 1 else kbucket(ctx), loc)
        if c.get("kind") == "sp_prefill":  # local layers gather every group's K / V: other graphs
            att = att + ("sp",)
        return att, R, bucket(B), ("block", nbp, self.options.get("moe_impl"), mp)

    def shape_parts(self, c: dict) -> set:
        """The compiled graphs (regions) a case runs, one element each: a warm-up covers a step when it covers every
        part (prefill per-layer regions are shared across cases: rows R -> MoE / dense / embed / head; (Tq, window
        keys) -> local attention; Tq -> CP qkv / out; (Tq, C) -> the CP chunk region). Decode and block regions: the
        whole key (one graph runs everything)."""
        k = self.shape_key(c)
        att, R, Bb, blk = k
        if att[0] == "dec" or blk[1] > 1 or self.cp <= 1:
            return {("all",) + k}
        _, B, tq, C, loc = att[:5]
        sp = att[5:]
        # (the local attention and CP qkv / out regions read / write the step's R rows too)
        if isinstance(C, tuple) and len(C) == 3 and C[1] == "spl":  # gated split past the gate (engine2): the split
            #   part's chunk region (2 tq heads) per its own C; qkv / out run the pair collectives (other graphs)
            return {("rows", R, Bb, blk), ("local", B, tq, loc, R) + sp, ("cpq", B, tq, R, "spl"), ("cpc", B, tq, C[0]),
                    ("cpcs", B, tq, C[2])}
        return {("rows", R, Bb, blk), ("local", B, tq, loc, R) + sp, ("cpq", B, tq, R), ("cpc", B, tq, C)}

    def _check_warm(self, allq) -> None:
        """Log LOUDLY (once per key) a step whose graphs the warm-up did not compile: it compiles on demand now
        (minutes on every rank, plus NEFF HBM)."""
        cases = []
        dec = [sq for sq in allq if sq.n == 1]
        if dec:
            per = {}
            for sq in dec:
                per[sq.group] = per.get(sq.group, 0) + 1
            from .warmup import case
            cases.append(case("decode", max(per.values()), 1, max(sq.end for sq in dec),
                              len(per) if len(per) < self.dp else 0))
        pre = [sq for sq in allq if sq.n > 1]
        if pre:
            from .warmup import case
            rids = {sq.rid for sq in pre}
            kind = "sp_prefill" if len(pre) > 1 and len(rids) == 1 else "prefill"
            n = max(sq.n for sq in pre)
            cases.append(case(kind, 1, n, max(sq.end for sq in pre)))
        for c in cases:
            new = {repr(x) for x in self.shape_parts(c)} - self.warm_keys
            if new:
                self.warm_keys |= new
                import logging
                logging.getLogger("ergo.service").warning("ON-DEMAND GRAPH (not warmed; compiles now): %s %s",
                                                          c["label"], sorted(new))

    def plan_rows(self, step) -> int:
        """The row bucket of the step: the same on every rank (collective shapes), from the largest DP group."""
        per = {}
        for sq in step.batch.seqs:
            per[sq.group] = per.get(sq.group, 0) + sq.n
        n = max(per.values()) if per else 1
        pre = [sq for sq in step.batch.seqs if sq.n > 1]
        if len(pre) > 1 and len({sq.rid for sq in pre}) == 1 and len({sq.group for sq in pre}) == len(pre):
            n = max(n, SP_TQ)  # SP prefill: rows padded as the pieces (one warmed graph set per C bucket)
        if all(sq.n == 1 for sq in step.batch.seqs):  # decode: small buckets (moe: the NKI decode kernel holds <= 128
            return bucket(n, DECODE_ROWS)             # local routes per call; C1 B1 -> 1 row per group, not 16)
        return bucket(n, (16, 64, 256, 1024, 2048, 4096)) if self.dp > 1 else bucket(n)

    def begin(self, step, R: int) -> None:
        """Per-step host-side index tensors (built once, shared by the layers); R = the row bucket. Attention launches
        follow one plan for all DP groups (k-th prefill sequence of each group, then all decode rows), with shapes
        maximized over the groups, so every rank runs the same graph sequence; a group without a k-th sequence runs
        that launch on padding only."""
        seqs, spans = step.seqs, step.spans
        dev = self.dev
        scratch_g, scratch_l = (self.gp - 1) * PAGE, (self.lp - 1) * PAGE
        from merlin.serving.ergo.reference.ops import rope_cos_sin

        if not self.__dict__.get("_step_threads_set"):
            # engine2: the rank's torch intra-op threads for the per-step host work, set at the first step (after the
            # weight load / conversions). 64 ranks x 4-8 threads oversubscribe the host's 192 vCPUs: small-op host
            # work then stalls up to ~80 ms on the slowest rank, and every step waits for it at its first collective
            # (CPU repro: 64 x 8 threads max 79 ms vs 64 x 1 thread 3.2 ms per begin-like loop; j239 begin 28-82 ms)
            n = int(os.environ.get("ERGO_STEP_THREADS", "1") or 0)
            if n > 0 and str(self.dev) != "cpu":
                torch.set_num_threads(n)
            self._step_threads_set = True
        allq = step.batch.seqs
        bp = self.__dict__.get("_bprof")  # host-time probe (decode_bench): section -> ms, accumulated
        t_b = time.perf_counter()

        def mark(name):
            nonlocal t_b
            if bp is not None:
                t = time.perf_counter()
                bp[name] = bp.get(name, 0.0) + (t - t_b) * 1e3
                t_b = t
        if getattr(self, "warm_keys", None) is not None:
            self._check_warm(allq)
        mark("check_warm")
        groups = sorted({sq.group for sq in allq} | {self.g})
        gpre = {g: [sq for sq in allq if sq.group == g and sq.n > 1] for g in groups}
        gdec = {g: [sq for sq in allq if sq.group == g and sq.n == 1] for g in groups}

        def sk(sqs, kind):
            if not sqs:
                return KEY_BLOCK
            lo = [0 if kind == "global" else max(0, sq.start - (WINDOW - 1)) for sq in sqs]
            return kbucket(max(sq.end - l for sq, l in zip(sqs, lo)))

        def build(group, B, Tq, Sks):
            idx = {}
            for kind in (("local",) if self.cp > 1 else ("global", "local")):  # cp: global via cp_attn indices
                Sk = Sks[kind]
                lo = [0 if kind == "global" else max(0, s.start - (WINDOW - 1)) for s, _ in group]
                scr = scratch_g if kind == "global" else scratch_l
                rows = torch.zeros(B * Tq, dtype=torch.long)
                orows = torch.full((B * Tq,), R, dtype=torch.long)
                qpos = torch.full((B, Tq), -1, dtype=torch.long)
                sw = torch.full((B * Tq,), scr, dtype=torch.long)
                sr = torch.full((B, Sk), scr, dtype=torch.long)
                kp = torch.full((B, Sk), 1 << 30, dtype=torch.long)  # < 2^31: the device may hold indices as int32
                pos_all = torch.zeros(B * Tq, dtype=torch.long)
                for b, ((s, (r0, r1)), l0) in enumerate(zip(group, lo)):
                    pages = s.gpages if kind == "global" else s.lpages
                    first = 0 if kind == "global" else s.lbase
                    pos = torch.arange(s.start, s.end)
                    sl = torch.tensor(pages)[pos // PAGE - first] * PAGE + pos % PAGE
                    o = b * Tq
                    rows[o:o + s.n] = torch.arange(r0, r1)
                    orows[o:o + s.n] = torch.arange(r0, r1)
                    qpos[b, :s.n] = pos
                    sw[o:o + s.n] = sl
                    pos_all[o:o + s.n] = pos
                    kpos = torch.arange(l0, s.end)
                    sr[b, :len(kpos)] = torch.tensor(pages)[kpos // PAGE - first] * PAGE + kpos % PAGE
                    kp[b, :len(kpos)] = kpos
                cos, sin = rope_cos_sin(pos_all, self.cfg.head_dim, self.cfg.rope_theta)
                idx[kind] = [rows, orows, cos, sin, qpos, sw, sr, kp]  # host: shipped by _dev_launches / packed
            if int(self.options.get("place_gather", 0) or 0):  # gather-based a_out placement (place_rows; j291)
                inv = torch.full((R + 1,), B * Tq, dtype=torch.long)
                keep = torch.zeros(R + 1, 1, dtype=torch.bool)
                for j, r in enumerate(orows.tolist()):
                    if r < R:
                        inv[r] = j
                        keep[r] = True
                idx["place"] = [inv, keep]
            return dict(B=B, Tq=Tq, idx=idx)

        span = {(sq.rid, sq.start): sp for sq, sp in zip(seqs, spans)}  # (batched dspark: a rid's verify pieces
        #                                                                    are several rows of one group)
        launches = []
        for k in range(max(len(v) for v in gpre.values())):
            kth = [gpre[g][k] for g in groups if k < len(gpre[g])]
            Tq = max(bucket(sq.n, (128, 256, 512, 1024, 2048, 4096)) for sq in kth)
            is_sp = len(kth) > 1 and len({sq.rid for sq in kth}) == 1  # SP prefill: pieces of one request
            if is_sp:
                Tq = max(Tq, SP_TQ)  # a tail's smaller pieces run the warmed full-chunk graphs
            Sks = {kind: max(sk([sq], kind) for sq in kth) for kind in ("global", "local")}
            mine = [(gpre[self.g][k], span[(gpre[self.g][k].rid, gpre[self.g][k].start)])] \
                if k < len(gpre[self.g]) else []
            launches.append(build(mine, 1, Tq, Sks))
            if is_sp:  # SP prefill (scheduler)
                self._sp_slots(launches[-1], kth, Tq, scratch_l)
            if self.cp > 1:
                launches[-1]["idx"]["cp"] = self._cp_index("pre", [gpre[g][k] if k < len(gpre.get(g, [])) else None
                                                                   for g in range(self.dp)], Tq)
        ndec = max(len(v) for v in gdec.values())
        ahead = _ahead_spec(step.batch)  # dspark pipelined verify: (rid, K) for an ahead verify step, else None
        self._kstk = ()
        if ndec and ahead is None:
            Sks = {kind: max(sk(gdec[g], kind) for g in groups) for kind in ("global", "local")}
            mine = [(sq, span[(sq.rid, sq.start)]) for sq in gdec[self.g]]
            mark("plan")
            # decode launches use the decode row buckets (1, 8, ..): C1's single row per group runs QKV / local
            # attention / the CP gathers / o-proj on 1 row, not 8 (as the MoE / rows bucket R; lead, 2026-12-04)
            launches.append(build(mine, bucket(ndec, attn_rows()), 1, Sks))
            mark("build")
            if self.cp > 1:
                launches[-1]["idx"]["cp"] = self._cp_index("dec", [gdec.get(g, []) for g in range(self.dp)],
                                                           bucket(ndec, attn_rows()), spec=bool(step.batch.spec))
        elif ndec:  # an ahead verify step (INTERFACES "Pipelined DSPARK verify"): its pieces sit at base + k, k = the
            #         previous step's accept count, known on device only -> every position-dependent index for
            #         k = 0 .. K - 1, stacked on a leading axis; block_body selects variant k (`_ksel`)
            rid_a, K = ahead
            gk = [{g: [replace(sq, start=sq.start + k) if sq.rid == rid_a else sq for sq in v] for g, v in gdec.items()}
                  for k in range(K)]
            Sks = {kind: max(sk(gk[K - 1][g], kind) for g in groups) for kind in ("global", "local")}  # (the largest)
            Bd = bucket(ndec, attn_rows())
            shape_from = [s_ for g in range(self.dp) for s_ in gk[K - 1].get(g, [])]
            force_spl = self.cp > 1 and self.smap.sp > 1 and any((s_.end - 1) // PAGE >= self.smap.j0
                                                                  for s_ in shape_from)
            mark("plan")
            var = []
            for k in range(K):
                ln = build([(sq, span[(sq.rid, sq.start - (k if sq.rid == rid_a else 0))]) for sq in gk[k][self.g]],
                           Bd, 1, Sks)
                if self.cp > 1:
                    ln["idx"]["cp"] = self._cp_index("dec", [gk[k].get(g, []) for g in range(self.dp)], Bd, spec=True,
                                                     shape_seqs=shape_from, force_spl=force_spl)
                self._spec_begin(step, [ln], gk[k], scratch_l)
                var.append(ln["idx"])
            launches.append(dict(B=Bd, Tq=1, idx=_kstack(var)))
            self._kstk = (len(launches) - 1,)
            mark("build")
        mark("cp_index")
        if ahead is None:
            self._spec_on = self._spec_verify = False
        if step.batch.spec and ahead is None:  # dspark (docs/perf/dspark.md): verify-block local slots, captures
            self._spec_begin(step, launches, gdec, scratch_l)
        self.launches = launches  # host index tensors (engine2: shipped once per step, see _dev_launches / block)
        rm = torch.zeros(R, 1)
        rm[:sum(s.n for s in seqs)] = 1.0
        self._rm_host, self._step_now = rm, step
        rma = torch.zeros(self.dp * R, 1)  # the step's row mask of EVERY DP group (group-major, R rows each): built
        for gg in range(self.dp):            # on the host, the same on all ranks (no per-layer rmask all-gather)
            ng_ = sum(sq.n for sq in allq if sq.group == gg)
            rma[gg * R:gg * R + min(ng_, R)] = 1.0
        self._rm_all_host = rma
        for k in ("_dl", "_rmask_dev", "_rmask_all_dev", "_pk"):
            self.__dict__.pop(k, None)
        if getattr(self, "_aout_R", None) != R or not int(self.options.get("reuse_aout", 0) or 0):
            # the attention-output buffer (option reuse_aout: reused while R stays; every row a
            #   layer reads is written by that layer's launches first; padding rows only feed masked rows)
            self.a_out = torch.zeros(R + 1, self.cfg.hidden_size, dtype=torch.float32, device=dev)
            self._aout_R = R
        mark("tail")
        # sampled rows of every DP group, in batch order (the head's gathered row blocks)
        self.samp = {g: [sq for sq in allq if sq.group == g and sq.sample] for g in groups}
        self.ngroups = groups

    def _spec_begin(self, step, launches, gdec, scratch: int) -> None:
        """dspark: a verify block (one 1-token piece of the tracked request per DP group) gets local write slots for
        every group's piece in this group's ring (gathered row g*B + b; the SP prefill rule at Tq = 1, `attn_body`'s
        gathered-K/V branch); the step captures the drafter's target-layer rows (`caps`)."""
        dsp = getattr(self, "dspark", None)
        if dsp is None:
            return
        self._spec_on, self._spec_verify, self.caps = True, False, {}
        rid = next(iter(step.batch.spec))
        info = step.batch.spec[rid]
        if len(step.batch.spec) > 1 or any(len([s for s in gdec.get(g, []) if s.rid == rid]) > 1 for g in gdec):
            return  # batched dspark (C32): a rid's verify pieces are consecutive rows of its own group, which the
            #         decode path writes before it reads (no gathered write); captures only
        if not any(len([s for s in gdec.get(g, []) if s.rid == rid]) for g in gdec) or \
                (info.get("drafts") is None and not info.get("ahead")):
            return  # no verify block (prefill / plain decode rows of the tracked request: owner-only writes)
        ln = next(x for x in launches if x["Tq"] == 1)
        B = ln["B"]
        mine = [s for s in gdec.get(self.g, []) if s.rid == rid]
        sw = torch.full((self.dp * B,), scratch, dtype=torch.long)
        if mine:  # groups without a piece write nothing (their ring is not used by this verify streak)
            pages, base = torch.tensor(mine[0].lpages), mine[0].lbase
            for g in range(self.dp):
                for b, sq in enumerate(gdec.get(g, [])):
                    if sq.rid == rid:
                        sw[g * B + b] = pages[sq.start // PAGE - base] * PAGE + sq.start % PAGE
        ln["idx"]["local"][5] = sw
        self._spec_verify = True

    def _sp_slots(self, ln, kth, Tq: int, scratch: int) -> None:
        """Local layers of an SP launch: write slots [dp*Tq] (gathered row g*Tq + i = piece of group g, row i) in this
        group's pool (its piece's lpages cover the whole step's window)."""
        mine = next(sq for sq in kth if sq.group == self.g)
        sw = torch.full((self.dp * Tq,), scratch, dtype=torch.long)
        pages = torch.tensor(mine.lpages)
        for sq in kth:
            pos = torch.arange(sq.start, sq.end)
            sw[sq.group * Tq:sq.group * Tq + sq.n] = pages[pos // PAGE - mine.lbase] * PAGE + pos % PAGE
        ix = ln["idx"]["local"]
        ix[5] = sw
        ln["sp"] = True

    def _cp_index(self, kind, per_group, n, spec: bool = False, **kv):
        from . import cp_attn as CPA
        dev = self.cp_impl != "torch"
        extra = {}
        if self.sp > 1:  # this rank's heads among the pair's 2 tq gathered heads
            u = self.pair_u
            extra["hsel"] = torch.arange(u * self.tq, (u + 1) * self.tq)
        todev = lambda d: {k: v for k, v in d.items() if isinstance(v, torch.Tensor)}  # noqa: E731  (host)
        if kind == "dec":
            ix = CPA.decode_index(per_group, n, self.smap, self.g, self.pair_u, self.gp, dev,
                                  fixed_pages=int(self.options.get("cp_fixed_pages", 0) or 0), spec=spec, **kv)
            out = dict(wslot=ix["wslot"], **extra)
            for part in ("rep", "spl"):
                if part in ix:
                    out[part] = todev(ix[part])
            if "spl" not in out:
                out.pop("hsel", None)  # no split keys this step: no pair collectives (the gate)
            return out
        ix = CPA.prefill_index(per_group, n, self.smap, self.g, self.pair_u, self.gp, dev,
                               batch_sp=bool(int(self.options.get("cp_prefill_flat", 0) or 0)))
        gi = {g: torch.tensor([g], dtype=torch.long) for g in range(len(per_group))}
        return dict(wslot=ix["wslot"], spl=ix["spl"], rep=ix["rep"],
                    hs_own=torch.arange(self.tq), hs_all=torch.arange(2 * self.tq),
                    chunks=[(name, g, pg, bm, gi[g]) for name, g, pg, bm in ix["chunks"]],
                    **({"spc": ix["spc"]} if ix.get("spc") else {}), **extra)  # host; shipped by _dev_launches

    # ------------------------------------------------------------------- per-step index tensors to the device (engine2)
    def _ship(self, path: str, t):
        """Host tensor -> device, reusing the device tensor shipped under the same path when the contents did not
        change (rows / masks / page tables repeat across decode steps; each `.to` costs ~1 ms on Neuron lite)."""
        if str(self.dev) == "cpu":
            return t
        if not int(self.options.get("ship_cache", 0) or 0):  # off by default until device-checked (j243)
            return t.to(self.dev)
        cache = self.__dict__.setdefault("_dcache", {})
        hit = cache.get(path)
        if hit is not None and hit[0].shape == t.shape and hit[0].dtype == t.dtype and torch.equal(hit[0], t):
            return hit[1]
        d = t.to(self.dev)
        cache[path] = (t.clone(), d)
        return d

    def _dev_launches(self):
        """self.launches with device index tensors (per-layer regions; block regions ship one packed buffer)."""
        dl = self.__dict__.get("_dl")
        if dl is None:
            from .hostpack import map_tensors
            dl = map_tensors(self.launches, self._ship, "ln")
            self.__dict__["_dl"] = dl
        return dl

    @property
    def rmask_all(self):
        """[dp * R, 1] fp32: the step's row mask of every DP group, group-major (== gath(rmask)), host-built."""
        d = self.__dict__.get("_rmask_all_dev")
        if d is None:
            d = self._ship("rmask_all", self._rm_all_host)
            self.__dict__["_rmask_all_dev"] = d
        return d

    @property
    def rmask(self):
        d = self.__dict__.get("_rmask_dev")
        if d is None:
            d = self._ship("rmask", self._rm_host)
            self.__dict__["_rmask_dev"] = d
        return d

    def _packed(self, embed_ids=None):
        """The step's block-region inputs in one transfer per dtype: (device buffers, spec) (hostpack.py)."""
        pk = self.__dict__.get("_pk")
        if pk is None:
            from .hostpack import pack
            tree = {"idx": [ln["idx"] for ln in self.launches], "rmask": self._rm_host, "rmask_all": self._rm_all_host,
                    "head": self._head_rows(self._step_now)}
            if embed_ids is not None:
                R = self._aout_R
                idp = torch.zeros(R, dtype=torch.long)
                idp[:len(embed_ids)] = embed_ids
                tree["emb"] = idp
            bufs, spec = pack(tree)
            pk = ({k: self._ship(f"pk/{k}", v) for k, v in bufs.items()}, spec)
            self.__dict__["_pk"] = pk
        return pk

    def embed(self, ids, R: int):
        idp = torch.zeros(R, dtype=torch.long)
        idp[:len(ids)] = ids
        return self._timed("embed", self.r_embed, idp.to(self.dev), self.emb, self.vlo, gath=self.coll.gath,
                           red=self.coll.red)

    def layer(self, i: int, x):
        out = self._layer(i, x)
        if self._spec_on and i in self.dspark.cap_layers:  # dspark: the drafter's target-layer rows
            self.caps[i] = out
        if getattr(self, "trace", None) is not None and self.trace_rows:  # debug probe: per-layer rows (rank-local)
            r = torch.tensor(self.trace_rows, device=x.device)
            self.trace.append(dict(layer=i, x=out.index_select(0, r).float().cpu(),
                                   a=self.a_out.index_select(0, r).float().cpu()))
        return out

    def _layer(self, i: int, x):
        self._attn(i, x)
        return self._ffn(i, x)

    def _attn(self, i: int, x):
        """Layer i's attention launches (their own regions); leaves the rows in self.a_out."""
        c, Ld = self.cfg, self.L[i]
        local = Ld["kind"] == "local"
        Kp, Vp = self.pools[i][0], self.pools[i][1]
        sc = tuple(self.pools[i][2:4]) if len(self.pools[i]) > 2 else None  # FP8 global KV scales
        for ln in self._dev_launches():
            if not local and self.cp > 1 and ln["Tq"] > 1:  # prefill: qkv / per-chunk / out regions
                from . import cp_attn as CPA
                cix = dict(ln["idx"]["cp"], bodies=self.cp_bodies)
                CPA.cp_prefill(x, ln["idx"]["local"][0], ln["idx"]["local"][1], Ld["n"]["attention_norm"],
                               Ld["wqkv"], Ld["n"]["q_norm"], Ld["n"]["k_norm"], Ld["wo_T"], Kp, Vp, self.a_out, cix,
                               Tq=ln["Tq"], tq=self.tq, D=c.head_dim, cp=self.cp, eps=c.rms_norm_eps,
                               scale=c.attn_scale, impl=self.cp_impl, mm=MM, ar=self.coll.ar, ag=self.coll.ag,
                               a2a=self.coll.a2a, run=self._timed, sp=self.sp, sc=sc)
                continue
            if not local and self.cp > 1:
                self._timed(f"attn_cp_{'dec' if ln['Tq'] == 1 else 'pre'}", self.r_cp, x, self.a_out,
                            {k: v for k, v in Ld.items() if k != "kind"}, Kp, Vp, ln["idx"], sc,
                            B=ln["B"], Tq=ln["Tq"], tq=self.tq, D=c.head_dim, cp=self.cp, eps=c.rms_norm_eps,
                            scale=c.attn_scale, impl=self.cp_impl, ar=self.coll.ar, ag=self.coll.ag,
                            a2a=self.coll.a2a, cp_stub=self.options.get("cp_stub", ""))
                continue
            rows, orows, cos, sin, qpos, sw, sr, kp = ln["idx"][Ld["kind"]]
            dbg_ = int(self.options.get("attn_dbg", 0) or 0)
            o_ = self._timed(f"attn_{Ld['kind']}_{'dec' if ln['Tq'] == 1 else 'pre'}",
                        self.r_attn_dbg if dbg_ else self.r_attn, x, rows, orows, cos,
                        sin, qpos, sw, sr, kp, Ld["n"]["attention_norm"], Ld["wqkv"], Ld["n"]["q_norm"],
                        Ld["n"]["k_norm"], Ld["wo_T"], Kp, Vp, self.a_out, B=ln["B"], Tq=ln["Tq"], tq=self.tq,
                        kvh=self.kvh, D=c.head_dim, eps=c.rms_norm_eps, local=local, scale=c.attn_scale,
                        ar=self.coll.ar, ag=self.coll.ag, local_impl=self._local_impl(ln),
                        **(dict(cur_kv=True) if int(self.options.get("attn_cur_kv", 0) or 0) else {}),
                        **(dict(kv_dep=True) if int(self.options.get("attn_kv_dep", 0) or 0) else {}))
            if dbg_ and isinstance(o_, tuple) and o_[1] is not None:
                self.__dict__.setdefault("_attn_dbg", {})[i] = o_[1]

    def _local_impl(self, ln) -> str:
        """The local attention impl of a launch: a dspark verify block's decode launch (gathered K/V write) runs the
        verify path: "fused_v" with the fused option (gathered write + nkilib block without its own write)."""
        li = self.options.get("local_attn", "torch")
        if self._spec_verify and ln["Tq"] == 1:
            return (self.options.get("verify_local") or "fused_v") if str(li).startswith("fused") else \
                ("torch" if li == "skip" else li)
        return li

    def _ffn(self, i: int, x):
        c, Ld = self.cfg, self.L[i]
        a = self.a_out[:x.shape[0]]
        impl = self.options.get("moe_impl")
        if c.is_moe(i) and self.layout.moe_tp > 1:  # expert-TP MoE (moe agent: moe_etp.py)
            from .moe_etp import etp_layer
            return etp_layer(self, i, x, a)
        if c.is_moe(i) and self.layout.moe_tp == 1:  # one kernel-layout expert copy (moe agent: moe_kl.py)
            from .moe_kl import kl_active, kl_layer
            if kl_active(self):
                return kl_layer(self, i, x, a)
        if c.is_moe(i) and (impl == "nki" or (impl == "nki_decode" and x.shape[0] <= 16)):
            return self._moe_nki(i, x, a)
        if c.is_moe(i):
            return self._timed("ffn_moe", self.r_moe, x, a, Ld["n"], Ld["gate"], Ld["ups"], Ld["ups_s"], Ld["downs"],
                               Ld["downs_s"], Ld["enorm"], Ld["sh_up_T"], Ld["sh_down"], self.e0_t, self.rmask, eps=c.rms_norm_eps,
                               top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor,
                               gath=self.coll.gath, red=self.coll.red)
        return self._timed("ffn_dense", self.r_dense, x, a, Ld["n"], Ld["up"], Ld["down_T"], eps=c.rms_norm_eps,
                           gath=self.coll.gath, red=self.coll.red)

    def can_feed(self) -> bool:
        """Step pipelining: the device-side token feed needs the first block to embed (block decode path, no packed
        inputs, embedding folded, no split first attention)."""
        o = self.options
        return (int(o.get("block", 1)) > 1 and o.get("moe_impl", "torch") == "torch"
                and not int(o.get("pack_idx", 0) or 0) and int(o.get("fold_embed", 1))
                and not int(o.get("attn0_split", 0) or 0))

    def block(self, i0: int, n: int, x, embed_ids=None, head_step=None, feed=None, kprev=None):
        """Layers i0 .. i0 + n - 1 in one compiled region (torch MoE path); the first block can also embed
        (`embed_ids`: the step's fed tokens) and the last one run the LM head (`head_step`: returns (x, pair)).
        Options fold_embed / fold_head = 0 run the embedding / head as their own regions instead (j281: multi-row
        decode diverges inside the first block; bisect switches)."""
        if embed_ids is not None and not int(self.options.get("fold_embed", 1)):
            x = self.embed(embed_ids, self.a_out.shape[0] - 1)
            embed_ids = None
        if head_step is not None and not int(self.options.get("fold_head", 1)):
            head_step = None  # (ErgoEngine then runs head_all's own head region)
        split0 = int(self.options.get("attn0_split", 0) or 0)
        if split0:  # option attn0_split (multi-row block bug fallback): the block's first attention in its own region(s)
            if embed_ids is not None:
                x = self.embed(embed_ids, self.a_out.shape[0] - 1)
                embed_ids = None
            self._attn(i0, x)
        c = self.cfg
        layers = list(range(i0, min(i0 + n, c.num_hidden_layers)))
        specs = tuple((self.L[i]["kind"], bool(c.is_moe(i))) for i in layers)
        ws = [{k: v for k, v in self.L[i].items() if k != "kind"} for i in layers]
        mkw = {}
        if self.layout.moe_tp > 1:  # expert-TP MoE in the block (moe agent: moe_etp.py)
            from .moe_etp import block_moe_args
            mkw = block_moe_args(self, layers, ws, x)
        else:
            from .moe_kl import kl_active, kl_block_args
            if kl_active(self):  # kernel-layout experts only (moe agent: moe_kl.py)
                mkw = kl_block_args(self, layers, ws)
        pools = [self.pools[i] for i in layers]
        lns = tuple((ln["B"], ln["Tq"]) for ln in self.launches)
        emb_args = head_args = None
        if int(self.options.get("pack_idx", 0) or 0) and (embed_ids is not None or "_pk" in self.__dict__):
            # engine2: the step's index tensors + rmask + embed ids + head rows in one transfer per dtype (j234: the
            # ~20-25 separate transfers cost 32 ms per C1 decode step); unpacked inside the region (hostpack.py)
            idx, pk = self._packed(embed_ids)
            rmask = rmask_all = None
            mkw["pk"] = pk
            if embed_ids is not None:
                emb_args = (None, self.emb, self.vlo)
                x = None
            if head_step is not None:
                head_args = (None, self.final_norm, self.out, self.vlo)
        else:
            idx = [ln["idx"] for ln in self._dev_launches()]
            rmask, rmask_all = self.rmask, (self.rmask_all if int(self.options.get("rm_all", 1)) else None)  # (rm_all 0:
            #   the block MoE gathers the row mask itself, as before 89373f4; A/B)
            if embed_ids is not None and feed is not None:  # step pipelining (feed = (prev pair, map, use) per row; a
                #   dspark ahead verify step: ("spec", prev drafter output, piece index, use) per row)
                spec_f = len(feed) == 4 and feed[0] == "spec"
                if spec_f:
                    feed = feed[1:]
                R = self.a_out.shape[0] - 1
                tmh = torch.zeros(3, R, dtype=torch.long)
                tmh[0, :len(embed_ids)] = embed_ids
                tmh[1, :len(feed[1])] = torch.as_tensor(feed[1], dtype=torch.long)
                tmh[2, :len(feed[2])] = torch.as_tensor(feed[2], dtype=torch.long)
                emb_args = (tmh.to(self.dev), self.emb, self.vlo, feed[0])
                if spec_f:
                    mkw["spec_feed"] = self.dspark.n
                else:
                    mkw["feed_world"] = self.layout.world
                x = None
            elif embed_ids is not None:
                R = self.a_out.shape[0] - 1
                idp = torch.zeros(R, dtype=torch.long)
                idp[:len(embed_ids)] = embed_ids
                emb_args = (idp.to(self.dev), self.emb, self.vlo)
                x = None
            if head_step is not None:
                head_args = (self._head_rows(head_step).to(self.dev), self.final_norm, self.out, self.vlo)
        ckw = {}
        if self._kstk:  # dspark ahead verify: the k-stacked launches + the previous step's drafter output
            assert kprev is not None, "an ahead verify step's blocks need the previous step's drafter output"
            ckw.update(kprev=kprev, kstk=self._kstk, kahead=self.dspark.n)
        if self._spec_on:  # dspark: the drafter's target layers in this block; the gathered local K/V write
            cl = tuple(i - i0 for i in layers if i in self.dspark.cap_layers)
            ckw.update(**(dict(spec_local=True, verify_local=self.options.get("verify_local", ""))
                          if self._spec_verify else {}), **(dict(caps=cl) if cl else {}))
        out_ = self._timed(f"block{len(layers)}" + ("e" if emb_args else "") + ("h" if head_args else ""),
                           self.r_block, x, self.a_out, ws, pools, idx, rmask, self.e0_t, emb_args, head_args,
                           specs=specs, lns=lns, tq=self.tq, kvh=self.kvh, D=c.head_dim, eps=c.rms_norm_eps,
                           scale=c.attn_scale, top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor,
                           ar=self.coll.ar, gath=self.coll.gath, red=self.coll.red, ag=self.coll.ag,
                           cp=self.cp, cp_impl=self.cp_impl, a2a=self.coll.a2a,
                           local_impl=self.options.get("local_attn", "torch"), rmask_all=rmask_all,
                           cp_stub=self.options.get("cp_stub", ""),
                           **(dict(trace=True) if int(self.options.get("block_trace", 0) or 0) else {}),
                           **(dict(fresh_a=True) if int(self.options.get("fresh_a", 0) or 0) else {}),
                           **(dict(ar_mode=self.options["attn_ar_mode"]) if self.options.get("attn_ar_mode") else {}),
                           **(dict(cur_kv=True) if int(self.options.get("attn_cur_kv", 0) or 0) else {}),
                           **(dict(skip_attn0=True) if split0 else {}),
                           **(dict(kv_dep=True) if int(self.options.get("attn_kv_dep", 0) or 0) else {}),
                           **(dict(ar_rows=True) if int(self.options.get("attn_ar_rows", 0) or 0) else {}),
                           **(dict(carry=self.__dict__.setdefault("_cslot", torch.tensor([self.g], device=self.dev)))
                              if int(self.options.get("carry", 0) or 0) else {}),
                           **(dict(one=self.__dict__.setdefault("_one", torch.ones((), device=self.dev)))
                              if int(self.options.get("coll_copy", 0) or 0) else {}),
                           **ckw, **mkw)
        if ckw.get("caps"):  # dspark: (x[, pair], rows after the cap layers)
            for k_, i in enumerate(i for i in layers if i in self.dspark.cap_layers):
                self.caps[i] = out_[-1][k_]
            out_ = out_[:-1] if head_args is not None else out_[0]
        if int(self.options.get("block_trace", 0) or 0):  # debug: (x, pair, a per layer, x per layer)
            x_, pair_, ta, tx, tdbg = out_
            loc = [i for i in layers if (self.L[i]["kind"] == "local" or self.cp <= 1) and not (split0 and i == i0)]
            self.__dict__["_btrace"] = (layers, ta, tx, loc, tdbg)
            return (x_, pair_) if head_args is not None else x_
        return out_

    def _head_rows(self, step):
        Ts = bucket(max(len(v) for v in self.samp.values()) or 1)
        span = {(sq.rid, sq.start): sp for sq, sp in zip(step.seqs, step.spans)}
        r = torch.zeros(Ts, dtype=torch.long)
        mine = [span[(sq.rid, sq.start)][1] - 1 for sq in self.samp[self.g]]
        r[:len(mine)] = torch.tensor(mine, dtype=torch.long)
        return r

    def head_all(self, x, step, pair=None, sync: bool = True):
        """Greedy tokens of the sampled sequences of EVERY DP group (identical on all ranks); `pair` = the head output
        when the last block already ran it. sync=False: a HeadPending (step pipelining) - the pair stays on device,
        .result() reads it back later; the next step can feed from it (ErgoEngine.forward(feed=))."""
        Ts = bucket(max(len(v) for v in self.samp.values()) or 1)
        if pair is None:
            pair = self.head_pair(x, step)
        if not sync:
            groups = list(range(self.dp)) if self.dp > 1 else [self.g]
            index = {sq.rid: gi * Ts + j for gi, g in enumerate(groups) for j, sq in enumerate(self.samp.get(g, []))}
            keep = (x, self.a_out, self.launches) + tuple(self.__dict__.get(k) for k in ("_dl", "_rmask_dev",
                                                                                       "_rmask_all_dev", "_pk"))
            return HeadPending(pair, index, self.layout.world, keep)
        return self._head_tokens(pair, Ts)

    def head_pair(self, x, step):
        """The head region's [world * dp * Ts, 2] (per vocab shard max, argmax) of the sampled rows, on device."""
        r = self._head_rows(step)
        return self._timed("head", self.r_head, x, r.to(self.dev), self.final_norm, self.out, self.vlo,
                           eps=self.cfg.rms_norm_eps, gath=self.coll.gath, ag=self.coll.ag)

    def _head_tokens(self, pair, Ts):
        pair = pair.cpu()
        pair = pair.view(self.layout.world, -1, 2)  # [shards, dp * Ts, 2]
        out = {}
        self.pieces = {}  # (rid, group) -> token: every sampled piece (a dspark verify block has one rid per group)
        self.pieces_at = {}  # (rid, start) -> token (batched dspark: a rid's verify pieces share its group)
        for gi, g in enumerate(range(self.dp) if self.dp > 1 else [self.g]):
            for j, sq in enumerate(self.samp.get(g, [])):
                row = gi * Ts + j
                best = int(pair[:, row, 0].argmax())  # first shard (lowest ids) among equal maxima
                out[sq.rid] = self.pieces[(sq.rid, g)] = self.pieces_at[(sq.rid, sq.start)] = int(pair[best, row, 1])
        return out


class HeadPending:
    """A decode step's head output still on device (step pipelining). .result() -> {rid: token} (reads it back);
    .index[rid] = the request's row in the pair's sampled rows (the next step's feed map). Keeps the step's device
    buffers referenced until the read-back."""

    def __init__(self, pair, index: dict, world: int, keep=()):
        self.pair, self.index, self.world, self._keep, self._res = pair, index, world, keep, None

    def result(self) -> dict:
        if self._res is None:
            p = self.pair.cpu().view(self.world, -1, 2)
            out = {}
            for rid, row in self.index.items():
                best = int(p[:, row, 0].argmax())  # first shard (lowest ids) among equal maxima
                out[rid] = int(p[best, row, 1])
            self._res, self._keep = out, ()
        return self._res


COLL_PAD = [0, 0]  # debug option coll_pad (lead, after dspark's j338 dump: early collective outputs read late come back
#   zero): [on, call counter]; each collective call traced into a region gets a distinct row padding (+1, +2, ...) so
#   no two collectives of a region share an output shape (defeats shape-keyed buffer reuse); block_body resets it


def _pad_next() -> int:
    COLL_PAD[1] += 1
    return COLL_PAD[1]


def _pad_rows(t, p: int):
    return torch.cat([t, t.new_zeros((p,) + tuple(t.shape[1:]))])


def _pad_blocks(t, G: int, p: int):  # [G * m, ...] -> [G * (m + p), ...] (each rank's block padded)
    m = t.shape[0] // G
    v = t.reshape((G, m) + tuple(t.shape[1:]))
    return torch.cat([v, v.new_zeros((G, p) + tuple(t.shape[1:]))], dim=1).reshape((G * (m + p),) + tuple(t.shape[1:]))


def _unpad_blocks(o, G: int, m: int, p: int):  # [G * (m + p), ...] -> [G * m, ...]
    return o.reshape((G, m + p) + tuple(o.shape[1:]))[:, :m].reshape((G * m,) + tuple(o.shape[1:]))


class Coll:
    """Group name -> process group, functional collectives usable inside compiled regions. `dp` > 1: `gath` /
    `red` move rows between a DP group and the whole world (all-gather over attn_dp; reduce-scatter over the world
    then all-gather over attn_tp, which returns each group its own rows when ranks are numbered dp-major)."""

    def __init__(self, groups: dict, dp: int = 1, cpu: bool = False, g: int = 0, world: int = 1):
        self.groups, self.dp, self.cpu, self.g, self.world = groups, dp, cpu, g, world
        # CPU emulation (gloo): classic synchronous c10d collectives instead of functional ones (engine2, lead's tcache
        # item: 'free(): invalid pointer' in ProcessGroupGloo::runLoop while a functional all_gather was waited on;
        # whole_step[16-2-kvsg8] under MALLOC_CHECK_=3: functional 1 abort / 8 runs, sync 0 / 10). Default on for CPU
        # runs (ERGO_CPU_SYNC_COLL=0: the functional path); device: functional collectives traced into regions
        self.sync = cpu and os.environ.get("ERGO_CPU_SYNC_COLL", "1") == "1"

    def _sync_ar(self, t, g):
        import torch.distributed as dist
        o = t.clone()
        dist.all_reduce(o, group=g)
        return o

    def _sync_ag(self, t, g):
        import torch.distributed as dist
        t = t.contiguous()
        parts = [torch.empty_like(t) for _ in range(dist.get_world_size(g))]
        dist.all_gather(parts, t, group=g)
        return torch.cat(parts, 0)

    def _sync_a2a(self, t, g):
        import torch.distributed as dist
        t = t.contiguous()
        o = torch.empty_like(t)
        dist.all_to_all_single(o, t, group=g)
        return o

    def rs(self, t, name):
        import torch.distributed._functional_collectives as fc
        g = self.groups[name]
        if g is None:
            return t
        if COLL_PAD[0] and t.dim() >= 1:  # (debug coll_pad: distinct output shape per call)
            import torch.distributed as dist
            G, p = dist.get_world_size(g), _pad_next()
            m = t.shape[0] // G
            COLL_PAD[0] = 0
            try:
                o = self.rs(_pad_blocks(t, G, p), name)
            finally:
                COLL_PAD[0] = 1
            return o[:m]
        if self.cpu:  # gloo has no reduce-scatter: all-reduce, keep this rank's block
            import torch.distributed as dist
            full = self._sync_ar(t, g) if self.sync else self._w(fc.all_reduce(t, "sum", g))
            n = dist.get_world_size(g)
            k = dist.get_rank(g)
            m = t.shape[0] // n
            return full[k * m:(k + 1) * m]
        return fc.reduce_scatter_tensor(t.contiguous(), "sum", 0, g)

    def gath(self, t):
        return t if self.dp == 1 else self.ag(t, "attn_dp")

    def own(self, t):
        """This rank's DP group's rows of a group-major [dp * n, ...] tensor (the decode MoE's ax_all residual;
        same index-input selection as `red`)."""
        if self.dp == 1:
            return t
        n = t.shape[0] // self.dp
        sel = (getattr(self, "gsel", None) or {}).get(n)
        return t.index_select(0, sel) if sel is not None else t.narrow(0, self.g * n, n)

    def red(self, t):
        if self.dp == 1:
            return self.ar(t, "world")
        if t.shape[0] % self.world:  # small decode row buckets (dp * R < world): all-reduce, keep this group's rows
            n = t.shape[0] // self.dp
            sel = (getattr(self, "gsel", None) or {}).get(n)
            if sel is not None:  # by an index INPUT: a constant narrow(g * n) made every DP group's graph different,
                #                  so warm-up phase A (rank-split precompile) missed 3 of 4 groups' NEFFs (j221)
                return self.ar(t, "world").index_select(0, sel)
            return self.ar(t, "world").narrow(0, self.g * n, n)
        return self.ag(self.rs(t, "world"), "attn_tp")

    def ar(self, t, name):
        import torch.distributed._functional_collectives as fc
        g = self.groups[name]
        if g is not None and COLL_PAD[0] and t.dim() >= 1:  # (debug coll_pad)
            n = t.shape[0]
            return self._w(fc.all_reduce(_pad_rows(t, _pad_next()), "sum", g))[:n]
        if g is not None and self.sync:
            return self._sync_ar(t, g)
        return t if g is None else self._w(fc.all_reduce(t, "sum", g))

    def a2a(self, t, name):
        """Equal-split all-to-all over the group: t [n_ranks * m, ...] -> [n_ranks * m, ...], block j of the output
        came from rank j (static shapes: route rows padded to a fixed capacity per destination). MoE prefill combine
        (lead decision, option A): per-route bf16 rows to each token's owning DP group."""
        import torch.distributed._functional_collectives as fc
        g = self.groups[name]
        if g is not None and COLL_PAD[0] and t.dim() >= 1:  # (debug coll_pad)
            import torch.distributed as dist
            G, p = dist.get_world_size(g), _pad_next()
            m = t.shape[0] // G
            o = self._w(fc.all_to_all_single(_pad_blocks(t, G, p).contiguous(), None, None, g))
            return _unpad_blocks(o, G, m, p)
        if g is not None and self.sync:
            return self._sync_a2a(t, g)
        return t if g is None else self._w(fc.all_to_all_single(t.contiguous(), None, None, g))

    def ag(self, t, name):
        import torch.distributed._functional_collectives as fc
        g = self.groups[name]
        if g is not None and COLL_PAD[0] and t.dim() >= 1:  # (debug coll_pad)
            import torch.distributed as dist
            G, p, n = dist.get_world_size(g), _pad_next(), t.shape[0]
            o = self._w(fc.all_gather_tensor(_pad_rows(t, p).contiguous(), 0, g))
            return _unpad_blocks(o, G, n, p)
        if g is not None and self.sync:
            return self._sync_ag(t, g)
        return t if g is None else self._w(fc.all_gather_tensor(t.contiguous(), 0, g))

    def _w(self, t):
        """CPU emulation (eager gloo): wait for the collective at once. Leaving async functional collectives in
        flight (gloo threads reading inputs whose temporaries may already be freed) corrupted the heap now and then
        ('malloc(): unaligned tcache chunk detected' in test_neuron_ops_dp_cpu, also on eec07d8). On device the
        collectives are traced into the regions, so this is a no-op there."""
        if not self.cpu:
            return t
        import torch.distributed._functional_collectives as fc
        return fc.wait_tensor(t)


def make_coll(layout, rank: int, cpu: bool = False) -> Coll:
    """Process groups for every name of LayoutConfig.groups() (registered with the lite runtime's mesh registry)."""
    import torch.distributed as dist

    out = {}
    for name in ("attn_tp", "attn_dp", "global_cp", "kv_split", "dense_tp", "lm_tp", "moe_ep", "moe_tp", "world"):
        mesh = layout.groups(name)
        if len(mesh) == 1 and len(mesh[0]) == layout.world:
            out[name] = dist.group.WORLD
            continue
        if all(len(c) == 1 for c in mesh):
            out[name] = None
            continue
        if cpu:
            def register_mesh(*a):  # CPU emulation (gloo): no lite runtime mesh registry needed
                return None
        else:
            from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

        same = next((k for k, v in out.items() if layout.groups(k if k != "world" else "world") == mesh), None)
        if same is not None:  # e.g. global_cp == attn_dp under layout v0: one process group per partition
            out[name] = out[same]
            continue
        for cell in mesh:
            pg = dist.new_group(cell, backend="gloo")
            if rank in cell:
                register_mesh(pg.group_name, mesh)
                out[name] = pg
    return Coll(out, dp=layout.attn_dp, cpu=cpu, g=layout.attn_coords(rank)[0], world=layout.world)


def env_threads() -> int:
    return int(os.environ.get("ERGO_RANK_THREADS", "4"))
