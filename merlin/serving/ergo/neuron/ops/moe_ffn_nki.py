"""Routed-expert FFN over FP8 per-channel-scaled experts, decode shapes (few rows per expert). See moe.md.

`expert_ffn_tkg(x, up, up_s2t, down, down_s, item_e, n_items)` is one core's routed-expert work: a list of WORK ITEMS,
item j = (local expert item_e[j], the Tb route rows x[j]). For every row it computes

    z = x @ up[e]                         (FP8 bytes x BF16 rows, fp32 PSUM)
    h = bf16(relu(z * up_scale[e])**2)    (= bf16(relu(z)**2) * up_scale**2: the scales are positive powers of two)
    y = (h @ down[e]) * down_scale[e]     (fp32)

and writes program p's partial y over its half of the intermediate dim; the caller sums the programs (and, for
expert-TP shards, the TP group) in fp32, then applies the expert RMSNorm and the routing weight (`moe.route_combine`).
Plain function: the caller applies `nki.jit` (+ `wrap_nki` on device) and runs it on the LNC2 grid ([2]).

Layout ("W-moving"): tokens sit on PSUM/SBUF partitions (Tb <= 128) and the FP8 weights stream through TensorE as the
MOVING operand, 512 output columns per matmul (one PSUM bank), so TensorE ingests 128 weight bytes per cycle whatever
Tb is (decode is weight-streaming bound). The BF16 rows are the stationary operand (x^T tiles [128, Tb]).

Inputs (HBM; per-expert / per-item tensors are 2-D [rows, row] views so a runtime-offset DMA selects a row with
`scalar_offset` on dim 0, GLM's device-proven DMA form):
    x       [W, Tb*H] bf16    item j's Tb route rows (row-major [Tb, H]); rows past an expert's routes are zero
    up      [E_L, H*I] fp8    local experts' up projection [H, I] (input-major, I = this core's shard) in the
                              kb-blocked kernel layout [nprog, 128 (k % 128), H/128 (k // 128), I/nprog] per row
                              (`moe_layout.kernel_args`): each program's row blocks are contiguous per partition
    up_s2t  [E_L, nprog*128*IBh] fp32  per row, element (p, q, ib) = up_scale[p*Ih + ib*128 + q] ** 2 (IBh =
                              ceil(Ih/128), Ih = I/nprog; 0 past Ih; `moe_layout.up_s2t`)
    down    [E_L, I*H] fp8    down projection, input-major [I, H]
    (BF16 weights are accepted too, for the shared expert / dense FFN shards: pass unit scales)
    down_s  [E_L, H] fp32     down per-output-channel scale
    item_e  [W+1, 1] int32    local expert of each item; entry W must be a valid id (never computed)
    n_items [1, 1] int32      number of items to run (<= W)
Output: y [nprog*W, Tb*H] fp32: row p*W + j is program p's partial for item j (rows of items >= n_items untouched).

FP8: Trainium e4m3 bytes (|w| <= 240); a uint8 / float8_e4m3fn input is reinterpreted in-kernel.
"""

import nki.isa as nisa
import nki.language as nl

P = 128  # partitions / contraction tile
CW = 512  # moving columns per matmul (one fp32 PSUM bank)
HQ = 2048  # down output columns per pass (4 PSUM banks)
TB_MAX = 128  # rows per item (tokens on partitions)
UP_RUN = 2048  # bytes per partition of one up weight DMA (row blocks of [128, nk * Ih])
NR_UP = 8  # up weight ring depth (DMA blocks)
NR_DN = 8  # down weight ring depth (row blocks of [128, HQ])
QUEUES = (nisa.engine.sync, nisa.engine.scalar)  # DMA trigger queues, alternated over weight row blocks


def expert_ffn_tkg(x, up, up_s2t, down, down_s, item_e, n_items, variant: str = "full"):
    """variant (benchmark only): full | thin (matmuls stream 2 columns: DMA-bound probe) | noload (no weight DMAs
    in the loop: compute-bound probe) | static (weight DMAs of expert 0 without a runtime offset, HWDGE) |
    static_dflt (the same, default DMA mode)."""
    W = item_e.shape[0] - 1
    E_L = up.shape[0]
    H = down_s.shape[1]
    Tb = x.shape[1] // H
    I = up.shape[1] // H
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    Ih = I // nprog
    KB, IBh, NQ = H // P, (Ih + P - 1) // P, H // HQ
    ipart = lambda ib: min(P, Ih - ib * P)  # noqa: E731  rows of intermediate tile ib
    NCU = (Ih + CW - 1) // CW
    wdt = nl.bfloat16 if up.dtype == nl.bfloat16 else nl.float8_e4m3  # BF16 weights: shared expert / dense FFN
    esz = 2 if wdt == nl.bfloat16 else 1
    nk = max(1, min(KB, UP_RUN // (Ih * esz)))  # row blocks per up DMA
    assert KB % nk == 0
    assert x.shape[0] == W and x.shape[1] == Tb * H and 0 < Tb <= TB_MAX, (x.shape, W, H)
    assert H % HQ == 0 and Ih % 32 == 0 and (Ih <= P or Ih % P == 0) and NCU <= 4, (H, I, nprog)
    assert tuple(down.shape) == (E_L, I * H) and tuple(up_s2t.shape) == (E_L, nprog * P * IBh), up_s2t.shape
    assert tuple(down_s.shape) == (E_L, H)

    upw = up if up.dtype == wdt else up.view(wdt)
    dnw = down if down.dtype == wdt else down.view(wdt)
    bf16, f32 = nl.bfloat16, nl.float32
    hw = nisa.dge_mode.hwdge
    queues = QUEUES

    y = nl.ndarray((nprog * W, Tb * H), dtype=f32, buffer=nl.shared_hbm)

    # ---- state the loop body writes: allocated before the loop
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # list position of the current item (SBUF counter)
    nisa.memset(dst=pos, value=0)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    ones = nl.ndarray((1, Tb), dtype=f32, buffer=nl.sbuf)  # broadcast stationary (down scale row -> Tb partitions)
    nisa.memset(dst=ones, value=1.0)
    x_sb = nl.ndarray((Tb, H), dtype=bf16, buffer=nl.sbuf)
    xT = nl.ndarray((P, KB, Tb), dtype=bf16, buffer=nl.sbuf)
    w_up = nl.ndarray((P, NR_UP, nk * Ih), dtype=wdt, buffer=nl.sbuf)
    w_dn = nl.ndarray((P, NR_DN, HQ), dtype=wdt, buffer=nl.sbuf)
    s2 = nl.ndarray((P, IBh), dtype=f32, buffer=nl.sbuf)
    sdn = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    hr = nl.ndarray((Tb, Ih), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((Tb, Ih), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((P, IBh, Tb), dtype=bf16, buffer=nl.sbuf)
    y_sb = nl.ndarray((Tb, H), dtype=f32, buffer=nl.sbuf)
    sdn_b = nl.ndarray((Tb, CW), dtype=f32, buffer=nl.sbuf)
    if variant == "noload":
        nisa.memset(dst=w_up, value=0.0)
        nisa.memset(dst=w_dn, value=0.0)
    mw = (lambda cw: 2) if variant == "thin" else (lambda cw: cw)  # moving columns of the weight matmuls

    def wdma(dst, src_flat, offset, pattern, engine):
        if variant == "noload":
            return
        if variant == "static_dflt":  # static, default DMA path (compiler-chosen queues / descriptors)
            nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset))
            return
        if variant == "static":
            nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset), dge_mode=hw, engine=engine)
        else:
            nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=eid, indirect_dim=0),
                          dge_mode=hw, engine=engine)

    def body(_):
        # the item's expert id (HWDGE read of the HBM list at the SBUF counter), then everything keyed by it
        nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=x_sb, src=x.ap(pattern=[[H, Tb], [1, H]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=s2, src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=p * P * IBh, scalar_offset=eid,
                                            indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=sdn, src=down_s.ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)

        # x^T [128, kb, Tb] by TensorE transposes (bf16 exact)
        Ts = Tb + Tb % 2  # PSUM slot of one transpose: bf16 slots must start 4-byte aligned
        tpb = 1024 // Ts  # transposes per 2 KiB PSUM bank (bf16 out)
        for k0 in range(0, KB, tpb):
            n = min(tpb, KB - k0)
            ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=ps_t[:, k * Ts:k * Ts + Tb], data=x_sb[:, (k0 + k) * P:(k0 + k + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT[:, k0:k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tb], engine=nisa.engine.vector)

        # up: z [Tb, Ih] accumulated over the 64 row blocks; each row block [128, Ih] streams once (2 KiB runs)
        ps_u = [nl.ndarray((Tb, min(CW, Ih - c * CW)), dtype=f32, buffer=nl.psum) for c in range(NCU)]
        for g in range(KB // nk):
            r = g % NR_UP
            wdma(w_up[:, r, :], upw, p * H * Ih + g * nk * Ih, [[KB * Ih, P], [1, nk * Ih]], queues[g % len(queues)])
            for j in range(nk):
                kb = g * nk + j
                for c in range(NCU):
                    cw = min(CW, Ih - c * CW)
                    nisa.nc_matmul(dst=ps_u[c][:, 0:mw(cw)], stationary=xT[:, kb, :],
                                   moving=w_up[:, r, j * Ih + c * CW:j * Ih + c * CW + mw(cw)], accumulate=kb > 0)
        # relu(z)^2 in fp32, ONE rounding to bf16
        for c in range(NCU):
            cw = min(CW, Ih - c * CW)
            nisa.activation(dst=hr[:, c * CW:c * CW + cw], op=nl.relu, data=ps_u[c])
        nisa.tensor_tensor(dst=hb, data1=hr, data2=hr, op=nl.multiply, engine=nisa.engine.vector)
        # h^T [128, ib, Tb]; the PSUM -> SBUF copy multiplies by up_scale^2 per partition (exact: powers of two)
        for i0 in range(0, IBh, tpb):
            n = min(tpb, IBh - i0)
            ps_h = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for i in range(n):
                ip = ipart(i0 + i)
                nisa.nc_transpose(dst=ps_h[0:ip, i * Ts:i * Ts + Tb], data=hb[:, (i0 + i) * P:(i0 + i) * P + ip],
                                  engine=nisa.engine.tensor)
            for i in range(n):
                ip = ipart(i0 + i)
                nisa.activation(dst=hT[0:ip, i0 + i, :], op=nl.copy, data=ps_h[0:ip, i * Ts:i * Ts + Tb],
                                scale=s2[0:ip, i0 + i:i0 + i + 1])

        # down: y [Tb, H] in NQ passes of HQ columns (4 PSUM banks); each [128, HQ] block streams once
        t = 0
        for q in range(NQ):
            ps_y = [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(HQ // CW)]
            for ib in range(IBh):
                r = t % NR_DN
                ip = ipart(ib)
                wdma(w_dn[0:ip, r, :], dnw, (p * Ih + ib * P) * H + q * HQ, [[H, ip], [1, HQ]], queues[t % len(queues)])
                t += 1
                for c in range(HQ // CW):
                    nisa.nc_matmul(dst=ps_y[c][:, 0:mw(CW)], stationary=hT[0:ip, ib, :],
                                   moving=w_dn[0:ip, r, c * CW:c * CW + mw(CW)], accumulate=ib > 0)
            for c in range(HQ // CW):
                col = q * HQ + c * CW
                ps_b = nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum)  # down scale row on every row partition
                nisa.nc_matmul(dst=ps_b, stationary=ones, moving=sdn[:, col:col + CW], accumulate=False)
                nisa.activation(dst=sdn_b, op=nl.copy, data=ps_b)
                nisa.tensor_tensor(dst=y_sb[:, col:col + CW], data1=ps_y[c], data2=sdn_b, op=nl.multiply,
                                   engine=nisa.engine.vector)
        nisa.dma_copy(dst=y.ap(pattern=[[H, Tb], [1, H]], offset=p * W * Tb * H, scalar_offset=pos, indirect_dim=0),
                      src=y_sb, dge_mode=hw, engine=nisa.engine.sync)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)

    nl.fori_loop(0, n_reg, body)
    return y
