"""One-launch global-layer decode for Ergo (attention TP rank, one KV head, tq Q heads): QKV projection -> per-head
Q/K RMSNorm (NoPE) -> new token's K/V appended to its pages -> long-context paged attention (decode_gather's loop) ->
exact merge of the two LNC2 programs' partials (sendrecv) -> output projection (partial sum over the attention TP
group). Replaces attn_decode_long.global_decode_layer (torch + 3 kernels in one region) with a single NKI kernel.

Work split over the 2 programs: both compute the (small) QKV projection and append the new K/V (each program's own
writes precede its own page reads, so no cross-program ordering is needed); the attention items alternate between the
programs; after the merge each program computes half of the output columns of the o-proj.

Arguments (per rank; B <= 128 sequences, B * tq <= 512):
  x        [B, 8192] bf16       normed layer input
  W_qkv    [8192, (tq+2)*128] bf16 (rank's Q heads, K, V; RoPE-permuted rows as attn_ref.shard_weights)
  qn_b, kn_b [128, 128] bf16    q_norm / k_norm replicated on 128 rows (row i = the weight vector)
  W_out    [tq*128, 8192] bf16
  K, V     [P, 128, 128] bf16   page pools (written in place: the new tokens)
  pagesT   [128, B*nf] int32    as attn_decode_long.gather_args
  lens     [128, B] fp32        valid tokens incl. the new one, replicated over partitions
  slots    [B, 1] int32         the new token's slot (page * 128 + offset; -1 = skip)
Returns out [B, 8192] bf16 (o-proj partial), K, V.
"""

from __future__ import annotations

from . import attn_ref as R
from .attn_decode_long import PAGE, _gather_attention

H_MODEL = R.H


def global_decode_mega_kernel(x, W_qkv, qn_b, kn_b, W_out, K, V, pagesT, lens, slots, TOK: int = 64, NB: int = 4):
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    B, Hm = x.shape
    I = W_qkv.shape[1]
    D = PAGE
    tq = I // D - 2
    BH = B * tq
    P = K.shape[0]
    nf = pagesT.shape[1] // B
    KC = Hm // PAGE  # 64 contraction chunks
    f32, bf16 = nl.float32, nl.bfloat16
    _, n_prg, prg = get_verified_program_sharding_info("global_decode_mega", (0, 1), 2)
    out = nl.ndarray((B, Hm), dtype=bf16, buffer=nl.shared_hbm)

    # ---------------- QKV projection: y [B, I] = x [B, Hm] @ W_qkv (both programs)
    x_sb = nl.ndarray((B, Hm), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(x_sb, x)
    xT = nl.ndarray((PAGE, KC, B), dtype=bf16, buffer=nl.sbuf)  # x^T chunks [128, B]
    Bp = B + (B % 2)  # bf16 PSUM slices must start 4-byte aligned
    for k0 in range(0, KC, 8):
        tp = nl.ndarray((PAGE, 8, Bp), dtype=bf16, buffer=nl.psum)
        for i in range(8):
            nisa.nc_transpose(dst=tp[:, i, 0:B], data=x_sb[:, (k0 + i) * PAGE:(k0 + i + 1) * PAGE],
                              engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=xT[:, k0:k0 + 8, :], src=tp[:, :, 0:B], engine=nisa.engine.vector)
    col_tiles = [(c0, min(512, I - c0)) for c0 in range(0, I, 512)]
    y_ps = [nl.ndarray((B, w), dtype=f32, buffer=nl.psum) for _, w in col_tiles]
    WB = 4
    wbuf = [nl.ndarray((PAGE, I), dtype=bf16, buffer=nl.sbuf) for _ in range(WB)]
    for k in range(KC):
        wk = wbuf[k % WB]
        nisa.dma_copy(dst=wk, src=W_qkv[k * PAGE:(k + 1) * PAGE, :])
        for j, (c0, w) in enumerate(col_tiles):
            nisa.nc_matmul(dst=y_ps[j], stationary=xT[:, k, :], moving=wk[:, c0:c0 + w], accumulate=k > 0)
    y = nl.ndarray((B, I), dtype=f32, buffer=nl.sbuf)
    for j, (c0, w) in enumerate(col_tiles):
        nisa.tensor_copy(dst=y[:, c0:c0 + w], src=y_ps[j], engine=nisa.engine.vector)

    # ---------------- per-head RMSNorm of the tq Q heads and K (fp32 ALU rsqrt on GpSimd)
    y3 = y.reshape((B, tq + 2, D))
    sq = nl.ndarray((B, tq + 1, D), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=y3[:, 0:tq + 1, :], data2=y3[:, 0:tq + 1, :], op=nl.multiply,
                       engine=nisa.engine.vector)
    ss = nl.ndarray((B, tq + 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=2)
    nisa.tensor_scalar(dst=ss, data=ss, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=R.EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=ss, data=ss, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    qn = nl.ndarray((B, D), dtype=f32, buffer=nl.sbuf)
    kn = nl.ndarray((B, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(qn, qn_b[0:B, :])
    nisa.dma_copy(kn, kn_b[0:B, :])
    yn = nl.ndarray((B, tq + 1, D), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=yn, data1=y3[:, 0:tq + 1, :], data2=ss.expand_dim(2).broadcast(2, D), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=yn[:, 0:tq, :], data1=yn[:, 0:tq, :], data2=qn.expand_dim(1).broadcast(1, tq),
                       op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=yn[:, tq, :], data1=yn[:, tq, :], data2=kn, op=nl.multiply, engine=nisa.engine.vector)
    q_bf = nl.ndarray((B, tq, D), dtype=bf16, buffer=nl.sbuf)  # scaled by 1/sqrt(D)
    nisa.tensor_scalar(dst=q_bf, data=yn[:, 0:tq, :], op0=nl.multiply, operand0=R.SCALE, engine=nisa.engine.scalar)
    kv_bf = nl.ndarray((B, 2, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kv_bf[:, 0, :], src=yn[:, tq, :], engine=nisa.engine.vector)
    nisa.tensor_copy(dst=kv_bf[:, 1, :], src=y3[:, tq + 1, :], engine=nisa.engine.vector)

    # ---------------- append the new K / V (each program, before its own reads)
    sl = nl.ndarray((B, 1), dtype=slots.dtype, buffer=nl.sbuf)
    nisa.dma_copy(sl, slots)
    for t, pool in ((0, K), (1, V)):
        flat = pool.reshape((P * PAGE, D))
        nisa.dma_copy(dst=flat.ap(pattern=[[D, B], [1, D]], offset=0, vector_offset=sl, indirect_dim=0),
                      src=kv_bf[:, t, :], oob_mode=oob_mode.skip)

    # ---------------- q^T [D, B*tq] (column b*tq + h)
    q_sb = nl.ndarray((D, BH), dtype=bf16, buffer=nl.sbuf)
    q_sb3 = q_sb.reshape((D, B, tq))
    for h in range(tq):
        tp = nl.ndarray((D, B), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=q_bf[:, h, :], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=q_sb3[:, :, h], src=tp, engine=nisa.engine.vector)

    # ---------------- attention over the pages (this program's items)
    m_all, l_all, o_all = _gather_attention(nl, nisa, q_sb, K, V, pagesT, lens, B, tq, nf, prg, n_prg, TOK, NB)

    # ---------------- merge the two programs' partials
    if n_prg > 1:
        mp = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
        lp = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
        op_ = nl.ndarray((D, BH), dtype=f32, buffer=nl.sbuf)
        for src, dst in ((m_all, mp), (l_all, lp), (o_all, op_)):
            nisa.sendrecv(src=src, dst=dst, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=0)
        M = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=M, data1=m_all, data2=mp, op=nl.maximum, engine=nisa.engine.vector)
        w = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
        wp = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=w, data1=m_all, data2=M, op=nl.subtract, engine=nisa.engine.vector)
        nisa.activation(dst=w, op=nl.exp, data=w)
        nisa.tensor_tensor(dst=wp, data1=mp, data2=M, op=nl.subtract, engine=nisa.engine.vector)
        nisa.activation(dst=wp, op=nl.exp, data=wp)
        nisa.tensor_tensor(dst=l_all, data1=l_all, data2=w, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=lp, data1=lp, data2=wp, op=nl.multiply, engine=nisa.engine.gpsimd)
        nisa.tensor_tensor(dst=l_all, data1=l_all, data2=lp, op=nl.add, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=o_all, data1=o_all, data2=w, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=op_, data1=op_, data2=wp, op=nl.multiply, engine=nisa.engine.gpsimd)
        nisa.tensor_tensor(dst=o_all, data1=o_all, data2=op_, op=nl.add, engine=nisa.engine.vector)
    # column sums of l (per-partition partials) -> 1 / l broadcast on all partitions
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    linv = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
    for c0 in range(0, BH, PAGE):
        wdt = min(PAGE, BH - c0)
        lt = nl.ndarray((PAGE, PAGE), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=lt[:wdt, :], data=l_all[:, c0:c0 + wdt], engine=nisa.engine.tensor)
        lsum = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=lsum[:wdt, :], op=nl.add, data=lt[:wdt, :], axis=1)
        nisa.reciprocal(dst=lsum[:wdt, :], data=lsum[:wdt, :])
        lr = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=lr[:, :wdt], data=lsum[:wdt, :], engine=nisa.engine.tensor)
        lrow = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lrow[:, :wdt], src=lr[:, :wdt], engine=nisa.engine.vector)
        lb = nl.ndarray((PAGE, PAGE), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=lb[:, :wdt], stationary=ones_row, moving=lrow[:, :wdt])
        nisa.tensor_copy(dst=linv[:, c0:c0 + wdt], src=lb[:, :wdt], engine=nisa.engine.vector)
    att = nl.ndarray((D, BH), dtype=bf16, buffer=nl.sbuf)  # normalised O^T, column b*tq + h
    nisa.tensor_tensor(dst=att, data1=o_all, data2=linv, op=nl.multiply, engine=nisa.engine.vector)

    # ---------------- o-proj: out[:, cols] = sum_h O_h [B, D] @ W_out[h] [D, cols]; this program's column half
    att3 = att.reshape((D, B, tq))
    half = Hm // n_prg
    c_lo = prg * half
    n_ct = half // 512
    o_ps = [nl.ndarray((B, 512), dtype=f32, buffer=nl.psum) for _ in range(n_ct)]
    wob = [nl.ndarray((PAGE, half), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    attc = nl.ndarray((D, tq, B), dtype=bf16, buffer=nl.sbuf)  # contiguous [D, B] per head
    for h in range(tq):
        nisa.tensor_copy(dst=attc[:, h, :], src=att3[:, :, h], engine=nisa.engine.vector)
    for h in range(tq):
        wo = wob[h % 2]
        nisa.dma_copy(dst=wo, src=W_out[h * D:(h + 1) * D, c_lo:c_lo + half])
        for j in range(n_ct):
            nisa.nc_matmul(dst=o_ps[j], stationary=attc[:, h, :], moving=wo[:, j * 512:(j + 1) * 512],
                           accumulate=h > 0)
    o_sb = nl.ndarray((B, half), dtype=bf16, buffer=nl.sbuf)
    for j in range(n_ct):
        nisa.tensor_copy(dst=o_sb[:, j * 512:(j + 1) * 512], src=o_ps[j],
                         engine=nisa.engine.vector if j % 2 == 0 else nisa.engine.scalar)
    nisa.dma_copy(dst=out[:, c_lo:c_lo + half], src=o_sb)
    return out, K, V


def mega_args(x, W: R.RankWeights, K, V, table, pos, n_pages: int):
    """Ergo-level inputs (x [B, H] bf16, table [B, >= n_pages] positional pages, pos [B]) -> kernel kwargs."""
    import torch

    from .attn_decode_long import gather_args

    B = x.shape[0]
    ga = gather_args(torch.zeros(B, W.tq, R.D), K, V, table, pos + 1, n_pages)
    slots = torch.stack([R.slots_of(table[b], pos[b:b + 1].long(), False)[0] for b in range(B)]).int().reshape(B, 1)
    return dict(x=x.to(torch.bfloat16), W_qkv=W.W_qkv, qn_b=W.q_norm.reshape(1, R.D).expand(128, R.D).contiguous()
                .to(torch.bfloat16), kn_b=W.k_norm.reshape(1, R.D).expand(128, R.D).contiguous().to(torch.bfloat16),
                W_out=W.W_out, K=K, V=V, pagesT=ga["pagesT"], lens=ga["lens"], slots=slots)
