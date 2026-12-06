"""Local (sliding-window) decode attention core as one NKI kernel, for the engine's block regions (option
local_attn=nki; docs/INTERFACES.md "Local decode attention (NKI)").

The engine keeps its projections, QK norms, RoPE, KV write and o-proj in torch; this kernel replaces the window
gather + masked fp32 softmax + P.V of `neuron_ops.attn_body` for decode launches (Tq = 1), on the engine's own pools
and index tensors (slots_r / kpos / qpos), so the cache layout and the prefill path are unchanged.

Per (row b, KV head c) item, all static (no runtime loops: no LNC trip-count coupling): the S window slots (S a
multiple of 128; the engine uses KEY_BLOCK = 512) are gathered in tiles of 128 (one slot row per partition, indirect
DMA), K tiles transposed on TensorE, scores [128 keys, T x g] by T matmuls, the causal + window mask from kpos / qpos
(kpos <= qpos and kpos > qpos - window; the engine pads with kpos 2^30 and qpos -1), one online-softmax step over all
keys (attn_decode_long._State), P.V over the T tiles, o / l. Items alternate between the LNC2 programs.
"""
from __future__ import annotations

from .attn_decode_long import PAGE, _State

WINDOW = 512


def local_decode_attn_kernel(qT, K, V, slots, kpos, qpos, window: int = WINDOW):
    """qT [D, B*tq] fp32 (scaled; column b*tq + c*g + j = row b, query head c*g + j), K / V [n_slots, kvh*D] bf16
    (the engine pools [n_slots, kvh, D] flattened), slots [B, S] int32 (slot ids), kpos [B, S] fp32 (key positions),
    qpos [128, B] fp32 (query position of row b, replicated on the partitions). Returns o [B*tq, D] fp32 (normalised;
    0 for rows without keys)."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    D, BT = qT.shape
    B, S = slots.shape
    KD = K.shape[1]
    kvh = KD // D
    tq = BT // B
    g = tq // kvh
    T = S // PAGE
    assert S == T * PAGE and kvh * D == KD and g * kvh == tq, (S, KD, D, tq)
    f32, bf16, i32 = nl.float32, nl.bfloat16, slots.dtype
    _, n_prg, prg = get_verified_program_sharding_info("local_decode_attn", (0, 1), 2)
    out = nl.ndarray((B * tq, D), dtype=f32, buffer=nl.shared_hbm)
    q_sb = nl.ndarray((D, BT), dtype=f32, buffer=nl.sbuf)  # fp32 math on the bf16 K / V (as attn_body's torch)
    nisa.dma_copy(q_sb, qT)
    qp = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(qp, qpos)
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    ones_sq = nl.ndarray((PAGE, PAGE), dtype=f32, buffer=nl.sbuf)  # column sums broadcast on all partitions
    nisa.memset(ones_sq, value=1.0)
    items = [(b, c) for b in range(B) for c in range(kvh)]
    rows_done = {}
    for it, (b, c) in enumerate(items):
        if it % n_prg != prg:
            continue
        if b not in rows_done:  # per row: slot ids, gathered K / V tiles, the mask
            idx = nl.ndarray((PAGE, T), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=slots.ap(pattern=[[1, PAGE], [PAGE, T]], offset=b * S))
            kp = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=kp, src=kpos.ap(pattern=[[1, PAGE], [PAGE, T]], offset=b * S))
            kt, vt = [], []
            for t in range(T):
                kb = nl.ndarray((PAGE, KD), dtype=bf16, buffer=nl.sbuf)
                vb = nl.ndarray((PAGE, KD), dtype=bf16, buffer=nl.sbuf)
                for buf, src in ((kb, K), (vb, V)):
                    nisa.memset(buf, value=0.0)
                    nisa.dma_copy(dst=buf, src=src.ap(pattern=[[KD, PAGE], [1, KD]], offset=0,
                                                      vector_offset=idx[:, t:t + 1], indirect_dim=0),
                                  oob_mode=oob_mode.skip)
                kt.append(kb)
                vt.append(vb)
            # additive mask: NEG where kpos > qpos (future / padding 2^30) or kpos <= qpos - window
            qcol = qp[:, b:b + 1]
            qw = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qw, data=qcol, op0=nl.subtract, operand0=float(window))
            inv = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=inv, data=kp, op0=nl.greater, operand0=qcol)
            inv2 = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=inv2, data=kp, op0=nl.less_equal, operand0=qw)
            bias = nl.ndarray((PAGE, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bias, data1=inv, data2=inv2, op=nl.add, engine=nisa.engine.vector)
            from .attn_decode_long import NEG
            nisa.tensor_scalar(dst=bias, data=bias, op0=nl.multiply, operand0=NEG)
            rows_done[b] = (kt, vt, bias)
        kt, vt, bias = rows_done[b]
        # K^T of head c: T transposes into one PSUM tile, one eviction
        tp = nl.ndarray((D, T * PAGE), dtype=bf16, buffer=nl.psum)
        for t in range(T):
            nisa.nc_transpose(dst=tp[:, t * PAGE:(t + 1) * PAGE], data=kt[t][:, c * D:(c + 1) * D],
                              engine=nisa.engine.tensor)
        kT = nl.ndarray((D, T * PAGE), dtype=f32, buffer=nl.sbuf)  # exact bf16 -> fp32
        nisa.tensor_copy(dst=kT, src=tp, engine=nisa.engine.vector)
        col = b * tq + c * g
        s_ps = nl.ndarray((PAGE, T * g), dtype=f32, buffer=nl.psum)
        for t in range(T):
            nisa.nc_matmul(dst=s_ps[:, t * g:(t + 1) * g], stationary=kT[:, t * PAGE:(t + 1) * PAGE],
                           moving=q_sb[:, col:col + g])
        st = _State(nl, nisa, g, D)
        Pb = st.softmax_step(s_ps, None, None, T, ones_row, bias=bias, pdt=f32)
        po = nl.ndarray((D, g), dtype=f32, buffer=nl.psum)
        for t in range(T):
            vf = nl.ndarray((PAGE, D), dtype=f32, buffer=nl.sbuf)  # exact bf16 -> fp32 (fp32 matmuls take fp32 only)
            nisa.tensor_copy(dst=vf, src=vt[t][:, c * D:(c + 1) * D], engine=nisa.engine.scalar)
            nisa.nc_matmul(dst=po, stationary=vf, moving=Pb[:, t, :], accumulate=t > 0)
        st.add_output(po)
        # o / l: st.l holds per-partition (per key slot) partial sums -> total via ones^T @ l, broadcast on all
        # partitions (rows without keys: l = 0 -> o = 0)
        lt = nl.ndarray((PAGE, g), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=lt, stationary=ones_sq, moving=st.l)
        lsafe = nl.ndarray((D, g), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lsafe, data=lt[0:D, :], op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=lsafe, data=lsafe)  # (the DVE has no tensor-tensor divide)
        on = nl.ndarray((D, g), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=on, data1=st.o, data2=lsafe, op=nl.multiply, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out.ap(pattern=[[1, D], [D, g]], offset=col * D), src=on)
    return out


_K = {}
CPU_CALLS = [0]  # simulator calls (CPU engine tests assert the kernel really ran)
CHECK = []  # (rel err, qpos, B) per row with ERGO_LOCAL_CHECK


def _torch_ref(q, Kp, Vp, sr, kp, qpos, scale, window=WINDOW):
    """neuron_ops.attn_body's local decode attention (Tq = 1) in torch fp32 -> [B, tq, D]."""
    import torch

    B, S = sr.shape
    kvh, D = Kp.shape[1], Kp.shape[2]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, kvh, D).float()
    tq = q.numel() // (B * D)
    qb = q.reshape(B, 1, kvh, tq // kvh, D).float()
    s = torch.einsum("btkgd,bskd->bkgts", qb, K) * scale
    m = (kp[:, None, :] <= qpos[:, :, None]) & (kp[:, None, :] > qpos[:, :, None] - window)
    s = s.masked_fill(~m[:, None, None], float("-inf"))
    p = torch.nan_to_num(torch.softmax(s, dim=-1))
    return torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq, D)


def local_decode_attn(q, Kp, Vp, slots_r, kpos, qpos, scale: float):
    """The engine call (inside a region on device; NKI simulator on CPU): attn_body's local decode attention ->
    o [B, tq, D] fp32 (q's dtype on CPU)."""
    import torch

    args = local_decode_args(q, Kp, Vp, slots_r, kpos, qpos, scale)
    B, D = slots_r.shape[0], q.shape[-1]
    if q.device.type == "cpu" and not torch.compiler.is_compiling():  # CPU engine tests: the NKI simulator
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        o = nki.simulate(nki.jit(local_decode_attn_kernel))[2](**to_numpy(args))
        o = torch.from_numpy(np.asarray(o).astype(np.float32)).view(B, -1, D)
        import os
        if os.environ.get("ERGO_LOCAL_CHECK"):  # debug: vs attn_body's torch formula, per call
            ref = _torch_ref(q, Kp, Vp, slots_r, kpos, qpos, scale)
            for b in range(B):
                if int(qpos.reshape(-1)[b]) >= 0:
                    e = float((o[b] - ref[b]).norm() / ref[b].norm().clamp(min=1e-30))
                    CHECK.append((e, int(qpos.reshape(-1)[b]), B))
        return o
    if "k" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["k"] = wrap_nki(nki.jit(local_decode_attn_kernel))
    return _K["k"][2](**args).view(B, -1, D)


def local_decode_args(q, Kp, Vp, slots_r, kpos, qpos, scale: float):
    """Engine tensors -> kernel kwargs (torch; works on device tensors inside a region). q [B*tq... ] as attn_body's
    q [B*Tq, tq, D] (Tq = 1); Kp / Vp [n_slots, kvh, D]; slots_r / kpos [B, S]; qpos [B, 1]."""
    import torch

    B = slots_r.shape[0]
    D = q.shape[-1]
    qT = (q.reshape(-1, D).float() * scale).t().contiguous()
    Kf, Vf = Kp.reshape(Kp.shape[0], -1), Vp.reshape(Vp.shape[0], -1)
    if Kf.dtype != torch.bfloat16:  # CPU tests (fp32 pools); device pools are bf16
        Kf, Vf = Kf.to(torch.bfloat16), Vf.to(torch.bfloat16)
    return dict(qT=qT, K=Kf, V=Vf,
                slots=slots_r.to(torch.int32).contiguous(), kpos=kpos.to(torch.float32).contiguous(),
                qpos=qpos.reshape(1, B).to(torch.float32).expand(PAGE, B).contiguous())


# ----------------------------------------------------------------------------------------------- fused local block
# Engine option local_attn=fused: the whole local decode layer's attention (QKV, Q / K RMSNorm, interleaved RoPE, the
# new token's K / V written into its pool slot, the windowed attention over the paged pool, o-proj) as ONE nkilib
# attention_block_tkg call per layer (rope_contiguous_layout=False: the engine's interleaved RoPE and K layout as
# they are, so prefill and the cache are unchanged). The input RMSNorm, the attn_tp all-reduce and the a_out write stay
# torch. j280: the local decode layers are ~11 ms of a 50 ms C1 step (block16); the fused block was ~0.07 ms per
# layer in j178.

import os as _os

# j315: nkilib's block is ~3x slower per row-launch at B 1 (0.38 ms) than it is for all 8 rows at B 8 (0.13 ms): one
# row cannot be split across the two LNC programs by batch. MIN_B pads a launch to that many rows (extra rows: no K /
# V write, output dropped). Engine: ERGO_FUSED_MIN_B (default 1 until device-measured).
MIN_B = int(_os.environ.get("ERGO_FUSED_MIN_B", "1") or 1)
LOCAL_S_CTX = 1024  # 8 page entries: the 512-token window + the new token never spans more than 5 (attn_decode)


def fused_local_kernel(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids, swa_start,
                       slots, W_out, gamma=None, eps: float = 1e-12, scale: float = 1.0, update_cache: bool = True,
                       sq=None, so=None, skip_attention: bool = False):
    """nkilib attention_block_tkg (interleaved RoPE). X [B, 1, H] bf16 (normed); W_qkv [H, (tq+2)*D]; q_norm /
    k_norm [1, D]; cos / sin [D/2, B, 1]; K_cache / V_cache [n_pages, 128, D]; pages [B, 8] int32 (positional window
    pages, -1 = none); active_mask [1, B, tq, 1] uint8; pos_ids / swa_start [B, 1] fp32 (relative to pages[:, 0]);
    slots [B, 1] int32 (the new token's slot; -1 = uint32 max = no write: padded rows, whose shared scratch slot must
    not be written by several rows); W_out [tq*D, H]; gamma [1, H] (optional: X un-normed, the input RMSNorm in the
    kernel). sq [128, (tq+2)*D] / so [128, H] fp32 (attn, C1 bound: FP8 projection weights): W_qkv / W_out are fp8
    (e4m3, per output channel; nkilib ROW quantization), sq / so their dequant scales. Returns (out [B, H] bf16,
    K_cache, V_cache)."""
    from ._nkl import nkl

    QuantizationType = nkl("core.utils.common_types").QuantizationType
    qt = QuantizationType.ROW if sq is not None else QuantizationType.NONE
    attention_block_tkg = nkl("experimental.transformer.attention_block_tkg").attention_block_tkg
    return attention_block_tkg(
        X=X, X_hidden_dim_actual=None,
        rmsnorm_X_enabled=gamma is not None, rmsnorm_X_eps=eps if gamma is not None else None, rmsnorm_X_gamma=gamma,
        W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=qt,
        weight_dequant_scale_qkv=sq, input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=eps,
        rmsnorm_QK_pre_rope_W_Q=q_norm, rmsnorm_QK_pre_rope_W_K=k_norm,
        cos=cos, sin=sin, rope_contiguous_layout=False,
        rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False, active_blocks_table=pages, K_cache=K_cache, V_cache=V_cache,
        attention_mask=active_mask, sink=None,
        update_cache=update_cache, kv_cache_update_idx=slots,
        W_out=W_out, bias_out=None, quantization_type_out=QuantizationType.ROW if so is not None else QuantizationType.NONE,
        weight_dequant_scale_out=so, input_dequant_scale_out=None,
        transposed_out=False, transposed_in=False, out_in_sb=False, skip_attention=skip_attention,
        softmax_scale=scale, pos_ids=pos_ids, swa_start_pos_ids=swa_start, max_context_len=None,
    )


def fused_local_prep(cos, sin, qpos, sw, sr, tq: int, window: int = WINDOW):
    """The launch-level kernel inputs, the same for every local layer of a decode launch (block_body builds them once
    per region, not per layer): page table [B, 8], pos_ids / swa_start [B, 1], RoPE half tables [D/2, B, 1], the
    write slots (padded rows -> -1 = skip) and the active mask. cos / sin [B, D] interleaved tables; qpos [B, 1]
    (-1 = padded row); sw [B] write slots; sr [B, S] window slots from kpos max(0, qpos - window + 1) on."""
    import torch

    B, D = cos.shape
    PG = 128
    qq = qpos.reshape(B, 1).long()
    if B < MIN_B:  # pad rows: row 0's tables, qpos -1 (no K / V write; output dropped)
        n = MIN_B - B
        cos, sin = torch.cat([cos, cos[:1].expand(n, D)]), torch.cat([sin, sin[:1].expand(n, D)])
        qq = torch.cat([qq, torch.full((n, 1), -1, dtype=qq.dtype, device=qq.device)])
        sw = torch.cat([sw.reshape(-1), sw.reshape(-1)[:1].expand(n)])
        sr = torch.cat([sr, sr[:1].expand(n, sr.shape[1])])
        B = MIN_B
    q = torch.where(qq >= 0, qq, qq[:1].clamp(min=0))  # padded rows: row 0's position (output dropped, no write)
    l0 = (q - (window - 1)).clamp(min=0)
    k0 = l0 // PG
    pk = k0 + torch.arange(LOCAL_S_CTX // PG, device=cos.device)[None, :]  # [B, 8] positional pages
    j = (pk * PG - l0).clamp(min=0, max=sr.shape[1] - 1)
    pg = torch.gather(sr.long(), 1, j) // PG
    pages = torch.where(pk * PG <= q, pg, torch.full_like(pg, -1)).to(torch.int32)
    if sw.reshape(-1).shape[0] == B:
        slots = torch.where(qq >= 0, sw.reshape(B, 1).long(), torch.full_like(qq, -1)).to(torch.int32)
    else:  # dspark verify (gathered write slots [dp*B], written by the caller): no in-kernel K / V write
        slots = torch.full_like(qq, -1).to(torch.int32)
    return dict(cos=cos[:, ::2].t().reshape(D // 2, B, 1).float(), sin=sin[:, ::2].t().reshape(D // 2, B, 1).float(),
                pages=pages, active_mask=torch.ones(1, B, tq, 1, dtype=torch.uint8, device=cos.device),
                pos_ids=(q - PG * k0).float(), swa_start=(l0 - PG * k0).float(), slots=slots)


def fused_local_args(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq: int, window: int = WINDOW,
                     prep=None, gamma=None):
    """Engine tensors (attn_body's, Tq = 1) -> fused_local_kernel kwargs. h [B, H]: the normed rows (or the raw
    rows with gamma [H]: the input RMSNorm in the kernel); prep: fused_local_prep's dict (else built here)."""
    import torch

    B, Hd = h.shape
    D = Kp.shape[-1]
    if prep is None:
        prep = fused_local_prep(cos, sin, qpos, sw, sr, tq, window)
    Bp = prep["pages"].shape[0]
    if Bp > B:  # MIN_B padding: row 0 repeated
        h = torch.cat([h, h[:1].expand(Bp - B, Hd)])
        B = Bp
    bf = torch.bfloat16
    b16 = lambda t: t if t.dtype == bf else t.to(bf)  # noqa: E731  (no-op on device; fp32 CPU engine tests)
    out = dict(prep, X=h.reshape(B, 1, Hd).to(bf), W_qkv=b16(wqkv_T), q_norm=q_norm.reshape(1, D).float(),
               k_norm=k_norm.reshape(1, D).float(), K_cache=b16(Kp).reshape(-1, 128, D),
               V_cache=b16(Vp).reshape(-1, 128, D), W_out=b16(wo_T))
    if gamma is not None:
        out["gamma"] = gamma.reshape(1, Hd).float()
    return out


def fused_local_decode(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq: int, eps: float,
                       scale: float, prep=None, gamma=None):
    """The engine call (attn_body, local_attn=fused, Tq = 1): -> o-proj partial [B, H] fp32; the new token's K / V
    land in Kp / Vp (kernel write, aliased outputs: functionalized as in-place pool updates in the region; on CPU the
    NKI simulator's pools are copied back)."""
    import torch

    B0 = h.shape[0]
    args = fused_local_args(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq, prep=prep, gamma=gamma)
    if h.device.type == "cpu" and not torch.compiler.is_compiling():  # CPU engine tests: the NKI simulator
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        import os
        ref = None
        if os.environ.get("ERGO_LOCAL_CHECK"):  # debug: attn_body's math on copies of the pools, per call
            hn = h if gamma is None else h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * gamma
            ref = _fused_ref(hn, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp.clone(), Vp.clone(), tq, eps,
                             scale)
        out, Kn, Vn = nki.simulate(nki.jit(fused_local_kernel))[2](**to_numpy(args), eps=eps, scale=scale)
        f = lambda a: torch.from_numpy(np.asarray(a).astype(np.float32))  # noqa: E731
        if ref is not None:
            for b in range(h.shape[0]):
                if int(qpos.reshape(-1)[b]) >= 0:
                    e = float((f(out)[b] - ref[b]).norm() / ref[b].norm().clamp(min=1e-30))
                    CHECK.append((e, int(qpos.reshape(-1)[b]), h.shape[0]))
        Kp.copy_(f(Kn).reshape(Kp.shape).to(Kp.dtype))
        Vp.copy_(f(Vn).reshape(Vp.shape).to(Vp.dtype))
        return f(out)[:B0]
    if "fused" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["fused"] = wrap_nki(nki.jit(fused_local_kernel))
    out, _, _ = _K["fused"][2](**args, eps=eps, scale=scale)
    return out[:B0].float()


def _fused_ref(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq, eps, scale, window=WINDOW):
    """attn_body's local decode math (Tq = 1) from the normed rows h -> o-proj partial [B, H] fp32 (debug)."""
    import torch

    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def rope(x, c, s_):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return x * c.unsqueeze(-2) + torch.stack([-x2, x1], dim=-1).flatten(-2) * s_.unsqueeze(-2)

    B, D = h.shape[0], Kp.shape[-1]
    qkv = (h.to(wqkv_T.dtype) @ wqkv_T).float()
    q = rope(rms(qkv[:, :tq * D].view(-1, tq, D), q_norm), cos, sin)
    k = rope(rms(qkv[:, tq * D:(tq + 1) * D].view(-1, 1, D), k_norm), cos, sin)
    v = qkv[:, (tq + 1) * D:].view(-1, 1, D)
    Kp.index_copy_(0, sw, k.to(Kp.dtype))
    Vp.index_copy_(0, sw, v.to(Vp.dtype))
    S = sr.shape[1]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    kp = torch.full((B, S), 1 << 30)
    q0 = qpos.reshape(B).long()
    for b in range(B):
        lo = max(0, int(q0[b]) - window + 1)
        n = max(0, int(q0[b]) + 1 - lo)
        kp[b, :n] = torch.arange(lo, lo + n)
    s = torch.einsum("btkgd,bskd->bkgts", q.view(B, 1, 1, tq, D), K) * scale
    m = (kp[:, None, :] <= qpos.reshape(B, 1)[:, :, None]) & (kp[:, None, :] > qpos.reshape(B, 1)[:, :, None] - window)
    p = torch.nan_to_num(torch.softmax(s.masked_fill(~m[:, None, None], float("-inf")), dim=-1))
    o = torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq * D)
    return (o.to(wo_T.dtype) @ wo_T).float()


def fused_local_verify(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq: int, eps: float,
                       scale: float, ag, prep=None):
    """local_attn=fused_v: a dspark verify launch (docs/perf/dspark.md section 3: the S <= 4 verify tokens as row 0 of
    the DP groups; every group writes ALL S tokens' K / V into its ring before attention). h [B, H] normed rows;
    sw [dp*B] gathered write slots (scratch for rows without a token). Steps: the own rows' K / V in torch (the K / V
    columns of the transposed wqkv, k-norm, RoPE) -> all-gathered over attn_dp and written at sw (attn_body's gathered
    branch) -> the nkilib block WITHOUT its cache write: it attends the pool's positions < its own (the earlier
    verify tokens included) + its own token (active, in-kernel). -> o-proj partial [B, H] fp32."""
    import torch

    B, Hd = h.shape
    D = Kp.shape[-1]
    hb = h.to(wqkv_T.dtype)  # (bf16 on device, as attn_body's torch path; fp32 in the fp32 CPU engine tests)
    kv = (hb @ wqkv_T[:, tq * D:(tq + 2) * D]).float()
    k = kv[:, :D].view(B, 1, D)
    v = kv[:, D:].view(B, 1, D)
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + eps) * k_norm
    x1, x2 = k[..., ::2], k[..., 1::2]
    k = k * cos.unsqueeze(-2) + torch.stack([-x2, x1], dim=-1).flatten(-2) * sin.unsqueeze(-2)
    Kp.index_copy_(0, sw, ag(k.to(Kp.dtype).contiguous(), "attn_dp"))
    Vp.index_copy_(0, sw, ag(v.to(Vp.dtype).contiguous(), "attn_dp"))
    if prep is None:
        prep = fused_local_prep(cos, sin, qpos, sw, sr, tq)
    args = fused_local_args(h, wqkv_T, q_norm, k_norm, cos, sin, qpos, sw, sr, wo_T, Kp, Vp, tq, prep=prep)
    if h.device.type == "cpu" and not torch.compiler.is_compiling():
        import nki
        import numpy as np

        from .attn_decode import to_numpy
        CPU_CALLS[0] += 1
        out, _, _ = nki.simulate(nki.jit(fused_local_kernel))[2](**to_numpy(args), eps=eps, scale=scale,
                                                                 update_cache=False)
        o = torch.from_numpy(np.asarray(out).astype(np.float32))[:B]
        import os
        if os.environ.get("ERGO_LOCAL_CHECK"):  # debug: attn_body's gathered-branch math on the pool as written
            ref = _verify_ref(h, wqkv_T, q_norm, cos, sin, qpos, sr, wo_T, Kp, Vp, tq, eps, scale)
            for b in range(B):
                if int(qpos.reshape(-1)[b]) >= 0:
                    e = float((o[b] - ref[b]).norm() / ref[b].norm().clamp(min=1e-30))
                    CHECK.append((e, int(qpos.reshape(-1)[b]), B))
        return o
    if "fused_v" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        _K["fused_v"] = wrap_nki(nki.jit(fused_local_kernel))
    out, _, _ = _K["fused_v"][2](**args, eps=eps, scale=scale, update_cache=False)
    return out[:B].float()


def _verify_ref(h, wqkv_T, q_norm, cos, sin, qpos, sr, wo_T, Kp, Vp, tq, eps, scale, window=WINDOW):
    """attn_body's local decode attention after the gathered write (the pool already holds this step's S tokens):
    q from h, keys / values read from the pool at sr (kpos max(0, q - window + 1) .. q) -> o-proj partial (debug)."""
    import torch

    B, D = h.shape[0], Kp.shape[-1]
    q = (h.to(wqkv_T.dtype) @ wqkv_T[:, :tq * D]).float().view(B, tq, D)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + eps) * q_norm
    x1, x2 = q[..., ::2], q[..., 1::2]
    q = q * cos.unsqueeze(-2) + torch.stack([-x2, x1], dim=-1).flatten(-2) * sin.unsqueeze(-2)
    S = sr.shape[1]
    K = Kp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    V = Vp.index_select(0, sr.reshape(-1)).view(B, S, 1, D).float()
    kp = torch.full((B, S), 1 << 30)
    q0 = qpos.reshape(B).long()
    for b in range(B):
        lo = max(0, int(q0[b]) - window + 1)
        n = max(0, int(q0[b]) + 1 - lo)
        kp[b, :n] = torch.arange(lo, lo + n)
    s = torch.einsum("btkgd,bskd->bkgts", q.view(B, 1, 1, tq, D), K) * scale
    qp = qpos.reshape(B, 1)
    m = (kp[:, None, :] <= qp[:, :, None]) & (kp[:, None, :] > qp[:, :, None] - window)
    p = torch.nan_to_num(torch.softmax(s.masked_fill(~m[:, None, None], float("-inf")), dim=-1))
    o = torch.einsum("bkgts,bskd->btkgd", p, V).reshape(B, tq * D)
    return (o.to(wo_T.dtype) @ wo_T).float()


# ------------------------------------------------------------------------------------- local prefill core (design)
# attn (lead, 2026-12-05, item 3; CPU / sim only until the prefill chunk grows past 1024 rows): attn_body's local
# prefill core (Tq > 1) in torch builds scores over every key of the bucket, S = kbucket(T + 511), for every query
# row: O(T x S), 6.5 ms at T 4096 vs 0.41 at 1024 per layer (j360). The window is banded: a 128-row query tile needs
# at most 128 + 511 keys. nkilib's attention_segmented_cte with sliding_window 512 (ops/attn_prefill.py,
# prefill_attn_kernel; j360 0.211 / 0.617 ms at T 1024 / 4096) runs the chunk over the sequence's positional local
# page table. Everything it needs is derived in-region from attn_body's tensors, so no host index changes:
#   s = qpos[b, 0], a = 128 * (s // 128), lead = s - a, k0 = max(0, a // 128 - 4), prior = a - 128 * k0;
#   positional page j (from k0) = slots_r[b, clamp(128 * (k0 + j) - kpos[b, 0], 0, S - 1)] // 128 (local slots are
#   page * 128 + pos % 128; a page holding any window key holds all of its window positions);
#   q padded to Tk = 128 * ceil((T + 127) / 128) rows with the chunk at rows [lead, lead + T).
# Rows before lead (positions a .. s - 1, earlier keys) and after the chunk are padding; their outputs are dropped.


def local_prefill_args(q, Kp, Vp, slots_r, kpos, qpos, b: int):
    """Sequence b of attn_body's local prefill launch -> (prefill_attn_kernel kwargs, row index of the chunk in the
    padded query block). q [B*Tq, tq, D] (roped, normed, unscaled); Kp / Vp [slots, 1, D]; slots_r / kpos [B, S];
    qpos [B, Tq] (positions s .. s + Tq - 1). Torch ops only (works on device tensors inside a region)."""
    import torch

    from .attn_ref import PAGE

    B, Tq = qpos.shape
    S = slots_r.shape[1]
    D = q.shape[-1]
    tq = q.shape[1]
    Tk = -(-(Tq + PAGE - 1) // 128) * 128
    nP = Tk // PAGE + 4 + 1  # 4 prefix pages + the padded chunk's pages (+1: a chunk ending mid-page)
    s = qpos[b, 0].long()
    a = torch.div(s, PAGE, rounding_mode="floor") * PAGE
    lead = s - a
    k0 = torch.clamp(torch.div(a, PAGE, rounding_mode="floor") - 4, min=0)
    prior = (a - PAGE * k0).to(torch.int32).reshape(1, 1)
    j = torch.arange(nP, device=q.device)
    idx = torch.clamp(PAGE * (k0 + j) - kpos[b, 0].long(), min=0, max=S - 1)
    bt = torch.div(slots_r[b].long().index_select(0, idx), PAGE, rounding_mode="floor").to(torch.int32).reshape(1, nP)
    rows = lead + torch.arange(Tq, device=q.device)
    qb = q[b * Tq:(b + 1) * Tq].to(torch.bfloat16).permute(1, 0, 2)  # [tq, Tq, D]
    qp = torch.zeros(tq, Tk, D, dtype=torch.bfloat16, device=q.device).index_copy(1, rows, qb)
    Kc, Vc = Kp.reshape(-1, 1, PAGE, D), Vp.reshape(-1, 1, PAGE, D)
    if Kc.dtype != torch.bfloat16:  # CPU tests (fp32 pools); device pools are bf16
        Kc, Vc = Kc.to(torch.bfloat16), Vc.to(torch.bfloat16)
    return dict(q=qp, k_cache=Kc, v_cache=Vc, block_tables=bt, prior_tokens=prior), rows


def local_prefill_attn(q, Kp, Vp, slots_r, kpos, qpos, tq: int):
    """attn_body's local prefill attention core (window 512, scale 1 / sqrt(D)) through prefill_attn_kernel, per
    sequence of the launch -> o [B*Tq, tq * D] fp32. NKI simulator on CPU."""
    import torch

    from .attn_prefill import prefill_attn_kernel

    B, Tq = qpos.shape
    D = q.shape[-1]
    outs = []
    for b in range(B):
        args, rows = local_prefill_args(q, Kp, Vp, slots_r, kpos, qpos, b)
        if q.device.type == "cpu" and not torch.compiler.is_compiling():
            import nki
            import numpy as np

            from .attn_decode import to_numpy
            CPU_CALLS[0] += 1
            o = nki.simulate(nki.jit(prefill_attn_kernel))[2](**to_numpy(args), tq=tq, local=True)
            o = torch.from_numpy(np.asarray(o).astype(np.float32))
        else:
            if "pf" not in _K:
                import nki
                from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
                _K["pf"] = wrap_nki(nki.jit(prefill_attn_kernel))
            o = _K["pf"][2](**args, tq=tq, local=True).float()
        outs.append(o.index_select(1, rows).permute(1, 0, 2).reshape(Tq, tq * D))
    return torch.cat(outs, 0)


def fp8_rows(W):
    """W [K, N] -> (W8 [K, N] float8_e4m3fn, scale [128, N] fp32): per output column N, |w| <= 240 (Trainium E4M3)."""
    import torch

    s_ = (W.float().abs().amax(0) / 240.0).clamp(min=2.0 ** -60)
    return (W.float() / s_).clamp(-240, 240).to(torch.float8_e4m3fn), s_.reshape(1, -1).expand(128, -1).contiguous()


# ------------------------------------------------------------------------- fused block with moe's weight stream
# attn (C1 lever, j467): the same GEMV of a local layer's 21 MB costs 0.140 ms per layer with default DMAs and 0.066
# with moe's stream (HWDGE descriptors, Sync + Scalar queues alternating, long per-partition runs); nkilib's fused
# block (0.141 ms) loads its weights with default dma_copy. fused_local_kernel_hw traces the same nkilib block with
# the HBM -> SBUF copies of its QKV / output-projection subkernels issued as HWDGE on alternating Sync / Scalar
# queues (the modules' `nisa` swapped for a proxy during the trace only; the math is unchanged).


class _HwStream:
    """nki.isa proxy: dma_copy from an HBM source without an explicit DGE mode / engine -> HWDGE, Sync / Scalar
    alternating; everything else passes through."""

    def __init__(self, nisa, nl):
        self._nisa, self._nl, self._i = nisa, nl, 0

    def __getattr__(self, k):
        return getattr(self._nisa, k)

    def dma_copy(self, *a, **k):
        src = k.get("src", a[1] if len(a) > 1 else None)
        hbm = getattr(src, "buffer", None) in (self._nl.shared_hbm, getattr(self._nl, "hbm", None),
                                                getattr(self._nl, "private_hbm", None))
        if hbm and "dge_mode" not in k and "engine" not in k and getattr(src, "_vector_offset", None) is None:
            k["dge_mode"] = self._nisa.dge_mode.hwdge
            k["engine"] = (self._nisa.engine.sync, self._nisa.engine.scalar)[self._i % 2]
            self._i += 1
        return self._nisa.dma_copy(*a, **k)


def fused_local_kernel_hw(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids,
                          swa_start, slots, W_out, gamma=None, eps: float = 1e-12, scale: float = 1.0,
                          update_cache: bool = True):
    """fused_local_kernel (nkilib attention_block_tkg, bf16) with the weight stream of moe's EP kernel (see above)."""
    import nki.isa as nisa
    import nki.language as nl

    from ._nkl import nkl

    mods = [nkl("core.qkv.qkv_tkg"), nkl("core.output_projection.output_projection_tkg")]
    saved = [m.nisa for m in mods]
    proxy = _HwStream(nisa, nl)
    for m in mods:
        m.nisa = proxy
    try:
        return fused_local_kernel(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids,
                                  swa_start, slots, W_out, gamma=gamma, eps=eps, scale=scale,
                                  update_cache=update_cache)
    finally:
        HW_COPIES[0] = max(HW_COPIES[0], proxy._i)  # (tests: copies re-queued; the frontend may re-enter the trace)
        for m, s_ in zip(mods, saved):
            m.nisa = s_


HW_COPIES = [0]
