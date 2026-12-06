"""EP prefill MoE kernel: one core's routed experts over a large all-gathered chunk (grouped GEMM over 128-row tiles).

`moe_ep_prefill(x_all, up, up_s2t, down, ds, nw, item_e, item_src, n_items)` -> o [W, 128*H] bf16

Work items (`moe.ep_prefill_tables`): item j = local expert slot item_e[j] x 128 route slots; slot s reads token row
item_src[j, s] of x_all (T = the zero pad row); its result is row s of o[j] (pad slots: garbage rows the combine
ignores). Items of one expert are consecutive. The two LNC programs take alternate items (program p: items p, p+2, ...),
each computing the WHOLE expert (no cross-program sum), per item:

    z = x @ up[e] (two I halves of 2048 columns, 4 PSUM banks each); h = bf16(relu(z)**2 * up_scale**2)
    y = h @ down[e] (fp32);  o = bf16(rmsnorm(y * ds[e]) * nw[e])          (eps 1e-12, full-H rows)

ds / nw rows are broadcast to the 128 row partitions on TensorE (ones [1, 128] x row; ds is a power of two, exact in
bf16; nw is split hi + lo bf16, summed in fp32 PSUM: ~2^-17 relative). o[j] is written with one contiguous DMA. The route weight and the per-token sum are NOT applied: the combine (owner side after an all-to-all, or
a local scatter for a reduce-scatter) computes sum_k w_k * o_k in fp32 like the reference.

Inputs: x_all [T+1, H] bf16; up / up_s2t / down from `moe_layout.kernel_args(..., nprog=2)` (the two I halves of the
kb-blocked layout are the two passes here); ds, nw [E_L, H] fp32; item_e [W, 1], item_src [W, 128] int32;
n_items [2, 1] int32: row p = number of items program p runs (= ceil((n - p) / 2)).
"""

import nki.isa as nisa
import nki.language as nl

P = 128
CW = 512
HQ = 2048
UP_RUN = 2048
NR_UP = 8
NR_DN = 8
EPS = 1e-12


def moe_ep_prefill(x_all, up, up_s2t, down, ds, nw, item_e, item_src, n_items, slot_dst=None, send_rows: int = 0,
                   dn_qb: bool = False, slot_w=None, planes_bf16: bool = False, x_exact: bool = False,
                   x_cols: int = 0, slot_first=None, dbg: int = 0, xpf: bool = False, x_scale=None):
    """slot_dst [W, 128] int32 + send_rows (option-A combine): o rows go straight into the all-to-all send buffer
    [send_rows + 1, H] (row slot_dst[j, s]; send_rows = the dump row) instead of o[j].
    slot_w [W, 128] fp32 (dense combine): every route row is weighted and ADDED into a per-token fp32 partial
    (DMA read-modify-write scatter, `nisa.dma_compute`): returns planes [nprog * (T + 1), H] fp32, one per LNC
    program (zeroed here; rows T are dumps), whose sum over planes [:, :T] is this rank's routed partial for every
    token - the world reduce-scatter that already carries the shared expert then sums the ranks (static shapes, no
    capacity, any routing skew).
    dbg (timing attribution only, wrong numbers): 1 no weight DMAs, 2 only the first matmul of each accumulation group,
    4 no plane scatter, 8 no plane zeroing, 16 no x row gather, 32 no x transposes.
    xpf (dense + x_exact): the next item's token rows are gathered (SWDGE) while the current item computes; item_src
    needs 2 rows beyond the last item (`moe_kl.prefill_capacity_static` keeps them).
    x_scale [T, 1] fp32 (dense + x_exact): x_all holds E4M3 token rows (x / scale, per-row scale); the item gathers
    1-byte rows and their scales, and the up projection runs TensorE double_row (two K blocks of FP8
    stationary x FP8 weights per instruction), the row scale applied at the PSUM evacuation; the down stays bf16."""
    T1, Hx = x_all.shape
    H = x_cols or Hx  # x_cols: the token rows are the first H columns of wider rows (x_all [T, Hx]; e.g. the
    #                   prefill MoE's gathered [rows | routing] buffer, no [T, H] copy)
    W, Tb = item_src.shape
    E_L = up.shape[0]
    I = up.shape[1] // H
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    NH = 2  # I halves (the kb-blocked layout's two "programs")
    Ih = I // NH
    KB, IBh, NQ = H // P, Ih // P, H // HQ
    UW = min(CW, Ih)  # up chunk width
    NCU = Ih // UW
    nk = max(1, min(KB, UP_RUN // Ih))
    assert Tb == P and Ih % P == 0 and NCU <= 4 and H % HQ == 0 and KB % nk == 0, (Tb, I, H)
    assert tuple(up_s2t.shape) == (E_L, NH * P * IBh), up_s2t.shape
    fp8, bf16, f32 = nl.float8_e4m3, nl.bfloat16, nl.float32
    upw = up if up.dtype == fp8 else up.view(fp8)
    dnw = down if down.dtype == fp8 else down.view(fp8)
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)

    dense = slot_w is not None
    # x_exact (dense mode): x_all is the T token rows WITHOUT the zero pad row (no [T+1, H] copy in the caller);
    # pad slots (index T) gather nothing (-1, skipped): their rows are stale but never added (weight 0, -1 rows)
    assert not x_exact or dense
    T = T1 if x_exact else T1 - 1
    T1 = T + 1
    if dense:
        # planes_bf16: half the planes' HBM (the DMA read-modify-write adds in fp32, stores bf16)
        o = nl.ndarray((nprog * T1, H), dtype=bf16 if planes_bf16 else f32, buffer=nl.shared_hbm)
        d_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        src_f = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        vld = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        w_sl = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        if slot_first is None and not dbg & 8:
            zt = nl.ndarray((P, H), dtype=bf16 if planes_bf16 else f32, buffer=nl.sbuf)
            nisa.memset(dst=zt, value=0.0)
            for r0 in range(0, T1, P):  # this program's plane
                nr = min(P, T1 - r0)
                nisa.dma_copy(dst=o[p * T1 + r0:p * T1 + r0 + nr, :], src=zt[0:nr, :])
        else:
            # slot_first (det tables): no zeroing (64 MiB per program at SP) - a token's first route in this
            # program is WRITTEN, later ones added; rows no route touches stay stale (the caller masks them by the
            # tables' `touched`)
            sf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            d_f = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            tf_ = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    elif slot_dst is None:
        o = nl.ndarray((W, Tb * H), dtype=bf16, buffer=nl.shared_hbm)
    else:
        o = nl.ndarray((send_rows + 1, H), dtype=bf16, buffer=nl.shared_hbm)
        dst_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)

    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_items[p:p + 1, :])
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=p)
    eid = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    src_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    x_sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
    xT = nl.ndarray((P, KB, P), dtype=bf16, buffer=nl.sbuf)
    s2 = nl.ndarray((P, NH * IBh), dtype=f32, buffer=nl.sbuf)
    hr = nl.ndarray((P, Ih), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((P, I), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((P, NH * IBh, P), dtype=bf16, buffer=nl.sbuf)
    w_up = nl.ndarray((P, NR_UP, nk, Ih) if x_scale is not None else (P, NR_UP, nk * Ih), dtype=fp8,
                      buffer=nl.sbuf)  # (x_scale: [slot, K block, Ih] - double_row pairs of K blocks)
    w_dn = nl.ndarray((P, NR_DN, HQ), dtype=fp8, buffer=nl.sbuf)
    y_sb = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
    o_sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
    ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    rstd = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    ones = nl.ndarray((1, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    dsr = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    nwr = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    ds_b = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
    nw_hi = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
    nw_lof = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    nw_lo = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
    nw_hif = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    ring = dict(up=0, dn=0, q=0)

    def wdma(dst, src_flat, offset, pattern):
        if dbg & 1:
            return
        eng = queues[ring["q"] % 2]
        ring["q"] += 1
        nisa.dma_copy(dst=dst, src=src_flat.ap(pattern=pattern, offset=offset, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=eng)

    use_xpf = xpf and dense and x_exact and not dbg & 16 and x_scale is None
    x8 = x_scale is not None
    if x8:
        assert dense and x_exact and (nk % 2 == 0 or ((KB // nk) % 2 == 0 and NR_UP % 2 == 0)), (dense, x_exact, nk)
        x_sb8 = nl.ndarray((P, H), dtype=fp8, buffer=nl.sbuf)
        sxi = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        xT8 = nl.ndarray((P, KB, P), dtype=fp8, buffer=nl.sbuf)
        xv8 = x_all if x_all.dtype == fp8 else x_all.view(fp8)
    if use_xpf:
        x_nx = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
        src_nx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        srcf_nx = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        vld_nx = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        d_nx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        pnx2 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

        def _load_rows(ptile):  # item_src row ptile -> plane / gather indices, and its token rows into x_nx
            nisa.dma_copy(dst=src_nx, src=item_src.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=ptile,
                                                      indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=srcf_nx, src=src_nx)
            nisa.tensor_scalar(dst=vld_nx, data=srcf_nx, op0=nl.less, operand0=float(T))
            nisa.tensor_scalar(dst=srcf_nx, data=srcf_nx, op0=nl.add, operand0=1.0)
            nisa.tensor_tensor(dst=srcf_nx, data1=srcf_nx, data2=vld_nx, op=nl.multiply)
            nisa.tensor_scalar(dst=srcf_nx, data=srcf_nx, op0=nl.add, operand0=-1.0)
            nisa.tensor_copy(dst=d_nx, src=srcf_nx)
            nisa.dma_copy(dst=x_nx, src=x_all.ap(pattern=[[Hx, P], [1, H]], offset=0, vector_offset=d_nx,
                                                 indirect_dim=0), oob_mode=nisa.oob_mode.skip)
        _load_rows(pos)
        nisa.memset(dst=pnx2, value=p + nprog)

    def body(_):
        nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        if not use_xpf:
            nisa.dma_copy(dst=src_i, src=item_src.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos,
                                                     indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=s2[:, 0:IBh], src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=0, scalar_offset=eid,
                                            indirect_dim=0), dge_mode=hw, engine=nisa.engine.sync)
        for hh in range(1, NH):  # half hh's scale columns (layout [NH, 128, IBh])
            nisa.dma_copy(dst=s2[:, hh * IBh:(hh + 1) * IBh],
                          src=up_s2t.ap(pattern=[[IBh, P], [1, IBh]], offset=hh * P * IBh, scalar_offset=eid,
                                        indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=dsr, src=ds.ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=nwr, src=nw.ap(pattern=[[H, 1], [1, H]], offset=0, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)
        if use_xpf:  # this item's rows were prefetched: take them, then prefetch the next item's
            nisa.tensor_copy(dst=x_sb, src=x_nx, engine=nisa.engine.gpsimd)
            nisa.tensor_copy(dst=src_f, src=srcf_nx)
            nisa.tensor_copy(dst=d_i, src=d_nx)
            _load_rows(pnx2)
            nisa.tensor_scalar(dst=pnx2, data=pnx2, op0=nl.add, operand0=nprog)
        elif dense:  # the item's token rows' plane indices (pads -> -1), also the x gather's when x_exact
            nisa.tensor_copy(dst=src_f, src=src_i)
            nisa.tensor_scalar(dst=vld, data=src_f, op0=nl.less, operand0=float(T))
            nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=1.0)
            nisa.tensor_tensor(dst=src_f, data1=src_f, data2=vld, op=nl.multiply)
            nisa.tensor_scalar(dst=src_f, data=src_f, op0=nl.add, operand0=-1.0)
            nisa.tensor_copy(dst=d_i, src=src_f)
        # the item's 128 token rows (SWDGE gather; pads read the zero row, or are skipped with x_exact) and x^T
        if dbg & 16 or use_xpf:
            pass
        elif x8:  # E4M3 rows (H bytes each) and their scales; widened to bf16 for the transposes (exact)
            nisa.dma_copy(dst=x_sb8, src=xv8.ap(pattern=[[Hx, P], [1, H]], offset=0, vector_offset=d_i,
                                                indirect_dim=0), oob_mode=nisa.oob_mode.skip)
            nisa.dma_copy(dst=sxi, src=x_scale.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=d_i,
                                                  indirect_dim=0), oob_mode=nisa.oob_mode.skip)
            nisa.tensor_copy(dst=x_sb, src=x_sb8)
        elif x_exact:
            nisa.dma_copy(dst=x_sb, src=x_all.ap(pattern=[[Hx, P], [1, H]], offset=0, vector_offset=d_i,
                                                 indirect_dim=0), oob_mode=nisa.oob_mode.skip)
        else:
            nisa.dma_copy(dst=x_sb, src=x_all.ap(pattern=[[Hx, P], [1, H]], offset=0, vector_offset=src_i,
                                                 indirect_dim=0))
        for k0 in range(0, KB if not dbg & 32 else 0, 8):
            ps_t = nl.ndarray((P, 8 * P), dtype=bf16, buffer=nl.psum)
            for k in range(8):
                nisa.nc_transpose(dst=ps_t[:, k * P:(k + 1) * P], data=x_sb[:, (k0 + k) * P:(k0 + k + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT8[:, k0:k0 + 8, :] if x8 else xT[:, k0:k0 + 8, :], src=ps_t.reshape((P, 8, P)),
                             engine=nisa.engine.vector)
        # broadcast rows: ds exactly (power of two), nw as hi + lo bf16
        nisa.tensor_copy(dst=ds_b, src=dsr)
        nisa.tensor_copy(dst=nw_hi, src=nwr)
        nisa.tensor_copy(dst=nw_hif, src=nw_hi)
        nisa.tensor_tensor(dst=nw_lof, data1=nwr, data2=nw_hif, op=nl.subtract)
        nisa.tensor_copy(dst=nw_lo, src=nw_lof)
        # up in two I halves; relu(z)^2 -> h (bf16), transposes -> h^T x up_scale^2
        for hh in range(NH):
            ps_u = [nl.ndarray((P, UW), dtype=f32, buffer=nl.psum) for _ in range(NCU)]
            for gg in range(KB // nk):
                r = ring["up"] % NR_UP
                ring["up"] += 1
                if x8:
                    wdma(w_up[:, r, :, :], upw, hh * H * Ih + gg * nk * Ih, [[KB * Ih, P], [Ih, nk], [1, Ih]])
                    if nk % 2 == 0:  # pairs of K blocks inside the slot
                        pairs = [(gg * nk + j, w_up[:, r, j:j + 2]) for j in range(0, nk, 2)]
                    elif gg % 2 == 1:  # nk 1: the K blocks of ring slots r - 1, r (consecutive)
                        pairs = [(gg - 1, w_up[:, r - 1:r + 1, 0])]
                    else:
                        pairs = []
                    for kb, wv in pairs:
                        for c in range(NCU):
                            if dbg & 2 and kb > 0:
                                continue
                            nisa.nc_matmul(dst=ps_u[c], stationary=xT8[:, kb:kb + 2, :],
                                           moving=wv[:, :, c * UW:(c + 1) * UW], accumulate=kb > 0,
                                           perf_mode=nisa.matmul_perf_mode.double_row)
                    continue
                wdma(w_up[:, r, :], upw, hh * H * Ih + gg * nk * Ih, [[KB * Ih, P], [1, nk * Ih]])
                for j in range(nk):
                    kb = gg * nk + j
                    for c in range(NCU):
                        if dbg & 2 and kb > 0:
                            continue
                        nisa.nc_matmul(dst=ps_u[c], stationary=xT[:, kb, :],
                                       moving=w_up[:, r, j * Ih + c * UW:j * Ih + (c + 1) * UW], accumulate=kb > 0)
            for c in range(NCU):
                if x8:  # relu(z * s) = s * relu(z): the row scale (> 0) at the evacuation
                    nisa.activation(dst=hr[:, c * UW:(c + 1) * UW], op=nl.relu, data=ps_u[c], scale=sxi)
                else:
                    nisa.activation(dst=hr[:, c * UW:(c + 1) * UW], op=nl.relu, data=ps_u[c])
            nisa.tensor_tensor(dst=hb[:, hh * Ih:(hh + 1) * Ih], data1=hr, data2=hr, op=nl.multiply,
                               engine=nisa.engine.vector)
        for i0 in range(0, NH * IBh, 8):
            nt = min(8, NH * IBh - i0)
            ps_h = nl.ndarray((P, nt * P), dtype=bf16, buffer=nl.psum)
            for i in range(nt):
                nisa.nc_transpose(dst=ps_h[:, i * P:(i + 1) * P], data=hb[:, (i0 + i) * P:(i0 + i + 1) * P],
                                  engine=nisa.engine.tensor)
            for i in range(nt):
                nisa.activation(dst=hT[:, i0 + i, :], op=nl.copy, data=ps_h[:, i * P:(i + 1) * P],
                                scale=s2[:, i0 + i:i0 + i + 1])
        # down: y [128, H], times the broadcast down scale on evacuation
        for q in range(NQ):
            ps_y = [nl.ndarray((P, CW), dtype=f32, buffer=nl.psum) for _ in range(HQ // CW)]
            for ib in range(NH * IBh):
                r = ring["dn"] % NR_DN
                ring["dn"] += 1
                if dn_qb:  # q-blocked down (`moe_layout.down_qblocked`, the decode long-run layout of whole experts)
                    hp, ibl = ib // IBh, ib % IBh
                    wdma(w_dn[:, r, :], dnw, ((hp * NQ + q) * P) * IBh * HQ + ibl * HQ, [[IBh * HQ, P], [1, HQ]])
                else:
                    wdma(w_dn[:, r, :], dnw, ib * P * H + q * HQ, [[H, P], [1, HQ]])
                for c in range(HQ // CW):
                    if dbg & 2 and ib > 0:
                        continue
                    nisa.nc_matmul(dst=ps_y[c], stationary=hT[:, ib, :], moving=w_dn[:, r, c * CW:(c + 1) * CW],
                                   accumulate=ib > 0)
            for c in range(HQ // CW):
                col = q * HQ + c * CW
                ps_b = nl.ndarray((P, CW), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps_b, stationary=ones, moving=ds_b[:, col:col + CW], accumulate=False)
                yc = nl.ndarray((P, CW), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=yc, src=ps_y[c], engine=nisa.engine.scalar)
                nisa.tensor_tensor(dst=y_sb[:, col:col + CW], data1=yc, data2=ps_b, op=nl.multiply,
                                   engine=nisa.engine.vector)
        # RMSNorm over the full row, x nw (hi + lo broadcast), one bf16 rounding
        nisa.activation_reduce(dst=o_sb, op=nl.square,  # o_sb as scratch (overwritten below)
                               data=y_sb, reduce_op=nl.add, reduce_res=ss)
        nisa.tensor_scalar(dst=rstd, data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=EPS)
        nisa.activation(dst=rstd, op=nl.rsqrt, data=rstd)
        for c in range(H // CW):
            col = c * CW
            ps_n = nl.ndarray((P, CW), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_n, stationary=ones, moving=nw_hi[:, col:col + CW], accumulate=False)
            nisa.nc_matmul(dst=ps_n, stationary=ones, moving=nw_lo[:, col:col + CW], accumulate=True)
            nisa.scalar_tensor_tensor(dst=o_sb[:, col:col + CW], data=y_sb[:, col:col + CW], op0=nl.multiply,
                                      operand0=rstd, op1=nl.multiply, operand1=ps_n)
        if dense:
            # weighted route rows, added into this program's plane at their token rows (pads -> -1: skipped)
            nisa.dma_copy(dst=w_sl, src=slot_w.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos,
                                                  indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
            nisa.tensor_scalar(dst=y_sb, data=o_sb, op0=nl.multiply, operand0=w_sl)
            if slot_first is not None:
                # d_first = (src + 1) * valid * first - 1, d_add = (src + 1) * valid * (1 - first) - 1 (src_f holds
                # (src + 1) * valid - 1)
                nisa.dma_copy(dst=sf, src=slot_first.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos,
                                                        indirect_dim=0), dge_mode=hw, engine=nisa.engine.sync)
                nisa.tensor_scalar(dst=tf_, data=src_f, op0=nl.add, operand0=1.0)
                nisa.tensor_tensor(dst=tf_, data1=tf_, data2=sf, op=nl.multiply)
                nisa.tensor_scalar(dst=tf_, data=tf_, op0=nl.add, operand0=-1.0)
                nisa.tensor_copy(dst=d_f, src=tf_)
                nisa.tensor_scalar(dst=sf, data=sf, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
                nisa.tensor_scalar(dst=tf_, data=src_f, op0=nl.add, operand0=1.0)
                nisa.tensor_tensor(dst=tf_, data1=tf_, data2=sf, op=nl.multiply)
                nisa.tensor_scalar(dst=tf_, data=tf_, op0=nl.add, operand0=-1.0)
                nisa.tensor_copy(dst=d_i, src=tf_)
                planef = o.ap(pattern=[[H, P], [1, H]], offset=p * T1 * H, vector_offset=d_f, indirect_dim=0)
                # (fp32 rows cast by the DMA, like the read-modify-write adds' stores: the same rounding as 0 + y)
                nisa.dma_copy(dst=planef, src=y_sb, oob_mode=nisa.oob_mode.skip)
            plane = o.ap(pattern=[[H, P], [1, H]], offset=p * T1 * H, vector_offset=d_i, indirect_dim=0)
            if not dbg & 4:
                nisa.dma_compute(dst=plane, srcs=[plane, y_sb], reduce_op=nl.add, oob_mode=nisa.oob_mode.skip)
        elif slot_dst is None:
            nisa.dma_copy(dst=o.ap(pattern=[[H, P], [1, H]], offset=0, scalar_offset=pos, indirect_dim=0), src=o_sb,
                          dge_mode=hw, engine=nisa.engine.sync)
        else:
            nisa.dma_copy(dst=dst_i, src=slot_dst.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=pos,
                                                     indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=o.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=dst_i, indirect_dim=0),
                          src=o_sb)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=nprog)

    nl.fori_loop(0, n_reg, body)
    return o
