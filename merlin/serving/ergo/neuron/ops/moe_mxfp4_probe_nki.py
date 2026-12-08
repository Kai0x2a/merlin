"""MXFP4 routed-expert FFN probe (issue #46): 4-bit E2M1 codes + E8M0 block scales streamed from HBM, unpacked on
VectorE into exact bf16 weights, multiplied on TensorE. Decode shapes (Tb rows per item), one expert per work item.

Layouts (built on the host by `moe_mxfp4_layout.py`):
  up   K = H (contraction), N = Ih = 2048 per program. Partition p holds the 32-element groups p and p + 128 h of K
       (k = (p + 128 h) * 32 + j, tile kt = 32 h + j), so one scale tile S[p, n] serves 32 weight tiles.
  down K = Ih, N = H. Partition p holds k = 16 p + j' (tile j' of 16), group p // 2.
  A weight tile is [128, 2048] columns, 1 KiB per partition: 4 output words k (512 columns each) x 256 int32 words;
  word i, output k, lane l is column 512 k + 2 i + l; its 4 bits (s, e1, e0, m) sit at the bit positions SRC[k][l].
  Unpacked as r = E2M1 * 2^-126 (a bf16 subnormal: exponent field e, mantissa MSB m) and multiplied by the bf16 scale
  2^(sb - 1) = ((sb + 126) << 7): the product is the exact bf16 weight E2M1 * 2^(sb - 127).
"""
import nki.isa as nisa
import nki.language as nl

P = 128
CW = 512
NK = 4  # weight tiles per DMA block / per unpack instruction
NRQ = 6  # packed-weight ring depth (blocks)
NRB = 2  # unpacked (extraction) buffers
NWB = 2  # bf16 weight buffers
IH = 2048
M_ALL = 0x81C081C0 - (1 << 32)  # bits 6,7,8,15 | 22,23,24,31 as int32
A3 = 0x00C000C0
B3 = 0x01000100
C3 = 0x80008000 - (1 << 32)


def expert_ffn_mxfp4(x, upq, ups, dnq, dns, item_e, n_items, variant="full"):
    """variant: "full" (production shape) or a profiling ablation: "noload" (no weight DMA), "noextract" (skip the bit
    extraction), "nomul" (copy instead of scale multiply), "dmaonly" (weight DMA only), "peonly" (TensorE matmuls on stale
    SBUF only; both are timing probes, numerically meaningless); "fixed*" runs 2 items (neuron-explorer capture)."""
    W = item_e.shape[0] - 1
    E_L = upq.shape[0]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    H = dns.shape[1] // (nprog * P)
    Tb = x.shape[1] // H
    NHS = H // 4096  # 128-group sets of the up contraction
    KBU = H // P  # up weight tiles
    NQ = H // IH  # down passes
    KBD = IH // P  # 16 down tiles per pass
    assert IH == 2048 and H % 4096 == 0 and x.shape[0] == W and 0 < Tb <= P
    assert tuple(upq.shape) == (E_L, nprog * P * KBU * 1024) and tuple(ups.shape) == (E_L, nprog * P * NHS * IH)
    assert tuple(dnq.shape) == (E_L, nprog * P * NQ * KBD * 1024) and tuple(dns.shape) == (E_L, nprog * P * H)
    bf16, f32, i32, u8 = nl.bfloat16, nl.float32, nl.int32, nl.uint8
    hw = nisa.dge_mode.hwdge
    vec = nisa.engine.vector
    queues = (nisa.engine.sync, nisa.engine.scalar)
    y = nl.ndarray((nprog * W, Tb * H), dtype=f32, buffer=nl.shared_hbm)

    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    if variant.startswith('fixed'):
        nisa.memset(dst=n_sb, value=2)
    else:
        nisa.dma_copy(dst=n_sb, src=n_items)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)
    pos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pos, value=0)
    eid = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    x_sb = nl.ndarray((Tb, H), dtype=bf16, buffer=nl.sbuf)
    xT = nl.ndarray((P, KBU, Tb), dtype=bf16, buffer=nl.sbuf)
    wring = nl.ndarray((P, NRQ, NK * 1024), dtype=u8, buffer=nl.sbuf)
    rbuf = [nl.ndarray((P, NK * 1024), dtype=i32, buffer=nl.sbuf) for _ in range(NRB)]
    tmpa = nl.ndarray((P, NK * 256), dtype=i32, buffer=nl.sbuf)
    tmpb = nl.ndarray((P, NK * 256), dtype=i32, buffer=nl.sbuf)
    tmpc = nl.ndarray((P, NK * 256), dtype=i32, buffer=nl.sbuf)
    wb = [nl.ndarray((P, NK, IH), dtype=bf16, buffer=nl.sbuf) for _ in range(NWB)]
    sbu = nl.ndarray((P, NHS * IH), dtype=u8, buffer=nl.sbuf)
    s_up = nl.ndarray((P, NHS * IH), dtype=nl.int16, buffer=nl.sbuf)
    sbd = nl.ndarray((P, H), dtype=u8, buffer=nl.sbuf)
    s_dn = nl.ndarray((P, H), dtype=nl.int16, buffer=nl.sbuf)
    hr = nl.ndarray((Tb, IH), dtype=f32, buffer=nl.sbuf)
    hb = nl.ndarray((Tb, IH), dtype=bf16, buffer=nl.sbuf)
    hT = nl.ndarray((P, KBD, Tb), dtype=bf16, buffer=nl.sbuf)
    y_sb = nl.ndarray((Tb, IH), dtype=f32, buffer=nl.sbuf)
    cnt = [0]  # global block counter (ring slots / buffers): python-level, the loop body is traced once

    def block_dma(wsrc, off, pattern, slot):
        if variant.endswith(("noload", "peonly")):
            return
        q = queues[cnt[0] % 2]
        nisa.dma_copy(dst=wring[:, slot, :], src=wsrc.ap(pattern=pattern, offset=off, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=q)

    def unpack(slot, bi, S_ap):
        """packed block (ring slot) -> wb[bi] [P, NK, IH] bf16 (exact weights)."""
        if variant.endswith(("dmaonly", "peonly")):  # isolate DMA / TensorE: no unpack at all
            return wb[bi % NWB]
        w32 = wring[:, slot, :].view(i32).reshape((P, NK, 256))
        r = rbuf[bi % NRB].reshape((P, NK, 1024))
        a3 = tmpa.reshape((P, NK, 256))
        b3 = tmpb.reshape((P, NK, 256))
        if not variant.endswith("noextract"):
            for k, d in enumerate((0, 3, 6)):
                nisa.tensor_scalar(dst=r[:, :, k * 256:(k + 1) * 256], data=w32, op0=nl.left_shift, operand0=d,
                                   op1=nl.bitwise_and, operand1=M_ALL, engine=vec)
            if not variant.endswith("ext3"):  # "ext3": timing probe of a 3-outputs-per-word layout (not exact)
                c3 = tmpc.reshape((P, NK, 256))
                nisa.tensor_scalar(dst=a3, data=w32, op0=nl.right_shift, operand0=4, op1=nl.bitwise_and, operand1=A3, engine=vec)
                nisa.tensor_scalar(dst=b3, data=w32, op0=nl.right_shift, operand0=5, op1=nl.bitwise_and, operand1=B3, engine=vec)
                nisa.tensor_scalar(dst=c3, data=w32, op0=nl.left_shift, operand0=1, op1=nl.bitwise_and, operand1=C3, engine=vec)
                nisa.tensor_tensor(dst=a3, data1=a3, data2=b3, op=nl.bitwise_or, engine=vec)
                nisa.tensor_tensor(dst=r[:, :, 768:1024], data1=a3, data2=c3, op=nl.bitwise_or, engine=vec)
        rb = r.view(bf16).reshape((P, NK, IH))
        if variant.endswith("nomul"):
            nisa.tensor_copy(dst=wb[bi % NWB], src=rb, engine=vec)
        else:
            nisa.tensor_tensor(dst=wb[bi % NWB], data1=rb, data2=S_ap.expand_dim(1).broadcast(1, NK), op=nl.multiply,
                               engine=vec)
        return wb[bi % NWB]

    def body(_):
        nisa.dma_copy(dst=eid, src=item_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        nisa.dma_copy(dst=x_sb, src=x.ap(pattern=[[H, Tb], [1, H]], offset=0, scalar_offset=pos, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=sbu, src=ups.ap(pattern=[[NHS * IH, P], [1, NHS * IH]], offset=p * P * NHS * IH,
                                          scalar_offset=eid, indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=sbd, src=dns.ap(pattern=[[H, P], [1, H]], offset=p * P * H, scalar_offset=eid, indirect_dim=0),
                      dge_mode=hw, engine=nisa.engine.sync)
        # bf16 scales 2^(sb - 1): bits (sb + 126) << 7
        nisa.tensor_scalar(dst=s_up, data=sbu, op0=nl.add, operand0=126.0, op1=nl.multiply, operand1=128.0, engine=vec)
        nisa.tensor_scalar(dst=s_dn, data=sbd, op0=nl.add, operand0=126.0, op1=nl.multiply, operand1=128.0, engine=vec)
        Ts = Tb + Tb % 2
        tpb = 1024 // Ts
        for k0 in range(0, KBU, tpb):
            n = min(tpb, KBU - k0)
            ps_t = nl.ndarray((P, n * Ts), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=ps_t[:, k * Ts:k * Ts + Tb], data=x_sb[:, (k0 + k) * P:(k0 + k + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT[:, k0:k0 + n, :], src=ps_t.reshape((P, n, Ts))[:, :, 0:Tb], engine=vec)

        # ---- up: K tiles in blocks of NK; block b covers tiles kt = NK b .. NK b + NK - 1 (same h-set: 32 % NK == 0)
        ps_u = [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(IH // CW)]
        nbu = KBU // NK
        for b in range(nbu):
            slot = cnt[0] % NRQ
            block_dma(upq, p * P * KBU * 1024 + b * NK * 1024, [[KBU * 1024, P], [1, NK * 1024]], slot)
            h = (b * NK) // 32
            wbt = unpack(slot, cnt[0], s_up[:, h * IH:(h + 1) * IH].view(bf16))
            cnt[0] += 1
            for j in range(NK):
                kt = b * NK + j
                for c in range(IH // CW):
                    if not variant.endswith("dmaonly"):
                        nisa.nc_matmul(dst=ps_u[c], stationary=xT[:, kt, :], moving=wbt[:, j, c * CW:(c + 1) * CW],
                                       accumulate=kt > 0)
        for c in range(IH // CW):
            nisa.activation(dst=hr[:, c * CW:(c + 1) * CW], op=nl.relu, data=ps_u[c])
        nisa.tensor_tensor(dst=hb, data1=hr, data2=hr, op=nl.multiply, engine=vec)
        Tp = Tb + Tb % 2
        tph = 1024 // Tp
        for i0 in range(0, KBD, tph):
            n = min(tph, KBD - i0)
            ps_h = nl.ndarray((P, n * Tp), dtype=bf16, buffer=nl.psum)
            for i in range(n):
                nisa.nc_transpose(dst=ps_h[:, i * Tp:i * Tp + Tb], data=hb[:, (i0 + i) * P:(i0 + i + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=hT[:, i0:i0 + n, :], src=ps_h.reshape((P, n, Tp))[:, :, 0:Tb], engine=vec)

        # ---- down: NQ passes of 2048 columns; K tiles in blocks of NK
        for q in range(NQ):
            ps_y = [nl.ndarray((Tb, CW), dtype=f32, buffer=nl.psum) for _ in range(IH // CW)]
            for b in range(KBD // NK):
                slot = cnt[0] % NRQ
                block_dma(dnq, p * P * NQ * KBD * 1024 + (q * KBD + b * NK) * 1024,
                          [[NQ * KBD * 1024, P], [1, NK * 1024]], slot)
                wbt = unpack(slot, cnt[0], s_dn[:, q * IH:(q + 1) * IH].view(bf16))
                cnt[0] += 1
                for j in range(NK):
                    ib = b * NK + j
                    for c in range(IH // CW):
                        if not variant.endswith("dmaonly"):
                            nisa.nc_matmul(dst=ps_y[c], stationary=hT[:, ib, :], moving=wbt[:, j, c * CW:(c + 1) * CW],
                                           accumulate=ib > 0)
            for c in range(IH // CW):
                nisa.tensor_copy(dst=y_sb[:, c * CW:(c + 1) * CW], src=ps_y[c], engine=vec)
            nisa.dma_copy(dst=y.ap(pattern=[[H, Tb], [1, IH]], offset=p * W * Tb * H + q * IH, scalar_offset=pos,
                                   indirect_dim=0), src=y_sb, dge_mode=hw, engine=nisa.engine.sync)
        nisa.tensor_scalar(dst=pos, data=pos, op0=nl.add, operand0=1)

    nl.fori_loop(0, n_reg, body)
    return y
