"""Routed-expert FFN over FP8 per-channel-scaled experts, v2 (see moe.md): G work items per loop iteration.

`expert_ffn(x, up, up_s2t, down, item_e, n_iter, G=1)`: one core's routed-expert work over WORK ITEMS, item j =
(local expert item_e[j], the Tb route rows x[j]):

    z = x @ up[e]                         (FP8 bytes x BF16 rows, fp32 PSUM)
    h = bf16(relu(z * up_scale[e])**2)    (= bf16(relu(z)**2) * up_scale**2: the scales are positive powers of two)
    y = h @ down[e]                       (fp32, WITHOUT the down scale: the caller multiplies by down_scale[e] after
                                           summing the programs / the TP group, in `moe.route_combine`)

Changes from v1 (`moe_ffn_nki.expert_ffn_tkg`, kept as the control): the loop body runs G items (static unroll, their
buffers alternate), so one item's weight stream overlaps the next item's prologue (x rows, transposes) and the
fori_loop's per-iteration barrier is paid once per G items; the down scale moved to the combine (no broadcast
matmuls, 32 KiB less SBUF per partition).

Layout ("W-moving"): tokens on partitions (Tb <= 128), weights are the MOVING matmul operand, 512 columns per matmul.
Program p of the LNC2 grid takes the intermediate half [p*Ih, (p+1)*Ih).

Inputs (HBM):
    x       [W, Tb*H] bf16    item j's Tb rows; W % G == 0; pad items: any valid expert id and zero rows
    up      [E_L, H*I]        FP8 (or BF16) up projection in the kb-blocked layout `moe_layout.up_blocked`
    up_s2t  [E_L, nprog*128*IBh] fp32   squared up scales per partition (`moe_layout.up_s2t`; ones for BF16 weights)
    down    [E_L, I*H]        down projection, input-major [I, H]
    item_e  [W, 1] int32      local expert of each item
    n_iter  [1, 1] int32      iterations to run = ceil(n_items / G)
Output: y [nprog*W, Tb*H] fp32, row p*W + j = program p's partial for item j (items >= n_iter*G untouched).
"""

import nki.isa as nisa
import nki.language as nl

P = 128
CW = 512  # moving columns per matmul (one fp32 PSUM bank)
HQ = 2048  # down output columns per pass (4 PSUM banks)
TB_MAX = 128
UP_RUN = 2048  # bytes per partition of one up weight DMA
NR_UP = 8
NR_DN = 8
QUEUES = (nisa.engine.sync, nisa.engine.scalar)


def expert_ffn(x, up, up_s2t, down, item_e, n_iter, G: int = 1, H: int = 8192, xt: bool = False,
               pipe: bool = False, hq: int = HQ, variant: str = "full"):
    """variant (benchmark only): full | thin | noload | static (see moe_ffn_nki). H: the hidden size.
    xt: x is given pre-transposed per item, row layout [128 (k % 128), H/128 (k // 128), Tb] (`moe_layout.x_items_t`):
    one DMA per item, no TensorE transposes.
    pipe: software-pipeline items in TensorE program order (needs G >= 2). hq: down output columns per pass
    (hq/512 PSUM banks; 1024 leaves room for the next item's up accumulators when pipe)."""
    W = item_e.shape[0]
    E_L = up.shape[0]
    I_H = up.shape[1]
    Tb_H = x.shape[1]
    Tb = Tb_H // H
    I = I_H // H
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Ih = I // nprog
    KB, IBh, NQ = H // P, (Ih + P - 1) // P, H // hq
    ipart = lambda ib: min(P, Ih - ib * P)  # noqa: E731
    NCU = (Ih + CW - 1) // CW
    wdt = nl.bfloat16 if up.dtype == nl.bfloat16 else nl.float8_e4m3
    esz = 2 if wdt == nl.bfloat16 else 1
    nk = max(1, min(KB, UP_RUN // (Ih * esz)))
    NB = 2 if G > 1 else 1
    assert KB % nk == 0 and W % G == 0, (KB, nk, W, G)
    assert x.shape[0] == W and 0 < Tb <= TB_MAX, (x.shape, W, H)
    assert H % hq == 0 and Ih % 32 == 0 and (Ih <= P or Ih % P == 0) and NCU <= 4, (H, I, nprog)
    assert tuple(down.shape) == (E_L, I * H) and tuple(up_s2t.shape) == (E_L, nprog * P * IBh), up_s2t.shape

    upw = up if up.dtype == wdt else up.view(wdt)
    dnw = down if down.dtype == wdt else down.view(wdt)
    bf16, f32 = nl.bfloat16, nl.float32
    hw = nisa.dge_mode.hwdge
    queues = QUEUES

    y = nl.ndarray((nprog * W, Tb * H), dtype=f32, buffer=nl.shared_hbm)

    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # first item of the iteration (SBUF counter)
    nisa.memset(dst=pos, value=0)
    eid = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(G)]
    x_sb = [nl.ndarray((Tb, H), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    xT = [nl.ndarray((P, KB, Tb), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    s2 = [nl.ndarray((P, IBh), dtype=f32, buffer=nl.sbuf) for _ in range(NB)]
    hr = [nl.ndarray((Tb, Ih), dtype=f32, buffer=nl.sbuf) for _ in range(NB)]
    hb = [nl.ndarray((Tb, Ih), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    hT = [nl.ndarray((P, IBh, Tb), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    y_sb = [nl.ndarray((Tb, hq), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    w_up = nl.ndarray((P, NR_UP, nk * Ih), dtype=wdt, buffer=nl.sbuf)
    w_dn = nl.ndarray((P, NR_DN, hq), dtype=wdt, buffer=nl.sbuf)
    if variant == "noload":
        nisa.memset(dst=w_up, value=0.0)
        nisa.memset(dst=w_dn, value=0.0)
    mw = (lambda cw: 2) if variant == "thin" else (lambda cw: cw)  # noqa: E731
    Ts = Tb + Tb % 2  # PSUM slot of one bf16 transpose (4-byte aligned)
    tpb = 1024 // Ts
    ring = dict(up=0, dn=0, q=0, y=0)

    def wdma(dst, src_flat, offset, pattern, e):
        eng = queues[ring["q"] % len(queues)]
        ring["q"] += 1
        if variant == "noload":
            return
        if variant == "static":
            nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset), dge_mode=hw, engine=eng)
        else:
            nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=e, indirect_dim=0),
                          dge_mode=hw, engine=eng)

    def load_up(g):
        b = g % NB
        e = eid[g]
        nisa.dma_copy(dst=e, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=g, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        if xt:
            nisa.dma_copy(dst=xT[b], src=x.ap(pattern=[[KB * Tb, P], [1, KB * Tb]], offset=g * Tb * H,
                                              scalar_offset=pos, indirect_dim=0), dge_mode=hw,
                          engine=nisa.engine.scalar)
        else:
            nisa.dma_copy(dst=x_sb[b], src=x.ap(pattern=[[H, Tb], [1, H]], offset=g * Tb * H, scalar_offset=pos,
                                                indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=s2[b], src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=p * P * IBh, scalar_offset=e,
                                               indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        # x^T [128, kb, Tb] (bf16-exact TensorE transposes)
        for k0 in range(0, 0 if xt else KB, tpb):
            n = min(tpb, KB - k0)
            ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=ps_t[:, k * Ts:k * Ts + Tb], data=x_sb[b][:, (k0 + k) * P:(k0 + k + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT[b][:, k0:k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tb],
                             engine=nisa.engine.vector)
        # up: z [Tb, Ih]
        ps_u = [nl.ndarray((Tb, min(CW, Ih - c * CW)), dtype=f32, buffer=nl.psum) for c in range(NCU)]
        for gg in range(KB // nk):
            r = ring["up"] % NR_UP
            ring["up"] += 1
            wdma(w_up[:, r, :], upw, p * H * Ih + gg * nk * Ih, [[KB * Ih, P], [1, nk * Ih]], e)
            for j in range(nk):
                kb = gg * nk + j
                for c in range(NCU):
                    cw = min(CW, Ih - c * CW)
                    nisa.nc_matmul(dst=ps_u[c][:, 0:mw(cw)], stationary=xT[b][:, kb, :],
                                   moving=w_up[:, r, j * Ih + c * CW:j * Ih + c * CW + mw(cw)], accumulate=kb > 0)
        return ps_u

    def hstage(g, ps_u):
        b = g % NB
        for c in range(NCU):
            cw = min(CW, Ih - c * CW)
            nisa.activation(dst=hr[b][:, c * CW:c * CW + cw], op=nl.relu, data=ps_u[c])
        nisa.tensor_tensor(dst=hb[b], data1=hr[b], data2=hr[b], op=nl.multiply, engine=nisa.engine.vector)
        for i0 in range(0, IBh, tpb):
            n = min(tpb, IBh - i0)
            ps_h = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for i in range(n):
                ip = ipart(i0 + i)
                nisa.nc_transpose(dst=ps_h[0:ip, i * Ts:i * Ts + Tb], data=hb[b][:, (i0 + i) * P:(i0 + i) * P + ip],
                                  engine=nisa.engine.tensor)
            for i in range(n):
                ip = ipart(i0 + i)
                nisa.activation(dst=hT[b][0:ip, i0 + i, :], op=nl.copy, data=ps_h[0:ip, i * Ts:i * Ts + Tb],
                                scale=s2[b][0:ip, i0 + i:i0 + i + 1])

    def down(g):
        b = g % NB
        e = eid[g]
        # down: y [Tb, H] in NQ passes of hq columns
        for q in range(NQ):
            ps_y = [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(hq // CW)]
            for ib in range(IBh):
                r = ring["dn"] % NR_DN
                ring["dn"] += 1
                ip = ipart(ib)
                wdma(w_dn[0:ip, r, :], dnw, (p * Ih + ib * P) * H + q * hq, [[H, ip], [1, hq]], e)
                for c in range(hq // CW):
                    nisa.nc_matmul(dst=ps_y[c][:, 0:mw(CW)], stationary=hT[b][0:ip, ib, :],
                                   moving=w_dn[0:ip, r, c * CW:c * CW + mw(CW)], accumulate=ib > 0)
            ys = y_sb[ring["y"] % 2]
            ring["y"] += 1
            for c in range(hq // CW):
                nisa.tensor_copy(dst=ys[:, c * CW:(c + 1) * CW], src=ps_y[c],
                                 engine=nisa.engine.vector if c % 2 == 0 else nisa.engine.scalar)
            nisa.dma_copy(dst=y.ap(pattern=[[H, Tb], [1, hq]], offset=p * W * Tb * H + g * Tb * H + q * hq,
                                   scalar_offset=pos, indirect_dim=0),
                          src=ys, dge_mode=hw, engine=nisa.engine.sync)

    def body(_):
        if pipe:  # TensorE program order up(g+1) before down(g): the next item's up overlaps this item's relu2
            ps = load_up(0)
            for g in range(G):
                nxt = load_up(g + 1) if g + 1 < G else None
                hstage(g, ps)
                down(g)
                ps = nxt
        else:
            for g in range(G):
                hstage(g, load_up(g))
                down(g)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=G)

    nl.fori_loop(0, n_reg, body)
    return y

