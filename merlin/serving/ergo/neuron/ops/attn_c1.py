"""attn: C1 decode microkernels (bounding the non-MoE part of a C1 step).

A C1 local decode layer reads ~21 MB of attention weights per rank (W_qkv [8192, 768] + W_out [512, 8192] bf16) for
1 real row (padded to the 8-row attention launch). `gemv_layers_kernel` streams exactly those weights through
TensorE for L chained layers, as the floor a fused C1 decode block can reach (no attention core, norms or RoPE):
  mode "xstat": the activations are the stationary operand ([128 k, B]), the weights stream as the moving operand
                ([128 k, NB <= 512] per matmul) -> PSUM [B, NB];
  mode "wstat": the weights are the stationary operand ([128 k, 128 n] tiles), the activations move ([128 k, B])
                -> PSUM [128 n, B];
  dma_only: the same weight DMAs, no matmuls (the HBM stream floor).
"""

from __future__ import annotations

PAGE = 128


def gemv_layers_kernel(xT, Wq, Wo, mode: str = "xstat", NB: int = 512, nbuf: int = 4, dma_only: bool = False):
    """xT [K1, B] bf16; Wq [L, K1, N1] bf16 (or fp8 e4m3: unscaled, timing / rate probe); Wo [L, K2, N2] (as Wq) (K2 = N1 rounded down to whole 128-row tiles: the
    layer's o-projection input is the first K2 columns of its QKV output) -> (yq [L, B, N1] fp32, yo [L, B, N2] fp32).
    Each layer: yq = x @ Wq[l]; yo = yq[:, :K2] @ Wo[l] (bf16 inputs, fp32 accumulation)."""
    import nki.isa as nisa
    import nki.language as nl

    K1, B = xT.shape
    L, _, N1 = Wq.shape
    _, K2, N2 = Wo.shape
    assert K1 % PAGE == 0 and K2 % PAGE == 0 and K2 <= N1 and B <= PAGE, (K1, K2, N1, B)
    f32, bf16 = nl.float32, nl.bfloat16
    yq = nl.ndarray((L, B, N1), dtype=f32, buffer=nl.shared_hbm)
    yo = nl.ndarray((L, B, N2), dtype=f32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((PAGE, K1 // PAGE, B), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=xT.ap(pattern=[[B, PAGE], [PAGE * B, K1 // PAGE], [1, B]], offset=0))
    wdt = Wq.dtype  # bf16, or fp8 (e4m3) weights: fp8 x bf16 matmuls (the TensorE fp8 rate)
    wbuf = [nl.ndarray((PAGE, NB), dtype=wdt, buffer=nl.sbuf) for _ in range(nbuf)]
    sink = nl.ndarray((PAGE, 1), dtype=bf16, buffer=nl.sbuf)  # dma_only: keeps every tile's load live
    nisa.memset(sink, value=0.0)
    it = [0]

    def load(W, l, k0, n0, nb):
        t = wbuf[it[0] % nbuf]
        it[0] += 1
        nisa.dma_copy(dst=t[:, :nb], src=W[l, nl.ds(k0, PAGE), nl.ds(n0, nb)])
        return t

    def project(W, l, src_sb, KT, N, out):
        """out [B, N] (HBM) = src @ W[l]; src_sb [128, KT, B] bf16 (k-tiles on the free axis)."""
        res = nl.ndarray((B, N), dtype=f32, buffer=nl.sbuf)
        for n0 in range(0, N, NB):
            nb = min(NB, N - n0)
            if mode == "xstat":
                ps = nl.ndarray((B, NB), dtype=f32, buffer=nl.psum)
            else:
                ps = nl.ndarray((PAGE, NB // PAGE, B), dtype=f32, buffer=nl.psum)
            for kt in range(KT):
                t = load(W, l, kt * PAGE, n0, nb)
                if dma_only:
                    nisa.tensor_tensor(dst=sink, data1=sink, data2=t[:, 0:1], op=nl.add, engine=nisa.engine.gpsimd)
                    continue
                if mode == "xstat":
                    nisa.nc_matmul(dst=ps[:, :nb], stationary=src_sb[:, kt, :], moving=t[:, :nb], accumulate=kt > 0)
                else:
                    for j in range(nb // PAGE):
                        nisa.nc_matmul(dst=ps[:, j, :], stationary=t[:, j * PAGE:(j + 1) * PAGE],
                                       moving=src_sb[:, kt, :], accumulate=kt > 0)
            if dma_only:
                nisa.memset(res[:, n0:n0 + nb], value=0.0)
            elif mode == "xstat":
                nisa.tensor_copy(dst=res[:, n0:n0 + nb], src=ps[:, :nb])
            else:  # [128 n, j, B] -> [B, n] per 128-column tile
                for j in range(nb // PAGE):
                    tsb = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=tsb, src=ps[:, j, :])
                    tp = nl.ndarray((B, PAGE), dtype=f32, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=tsb, engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=res[:, n0 + j * PAGE:n0 + (j + 1) * PAGE], src=tp)
        nisa.dma_copy(dst=out, src=res)
        return res

    for l in range(L):
        rq = project(Wq, l, x_sb, K1 // PAGE, N1, yq[l])
        # the o-projection input: yq[:, :K2] as bf16 k-tiles [128, K2 / 128, B] (transposed back through PE)
        h_sb = nl.ndarray((PAGE, K2 // PAGE, B), dtype=bf16, buffer=nl.sbuf)
        for kt in range(K2 // PAGE):
            tq = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=tq, data=rq[:, kt * PAGE:(kt + 1) * PAGE], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=h_sb[:, kt, :], src=tq)
        project(Wo, l, h_sb, K2 // PAGE, N2, yo[l])
    return yq, yo


def gemv_layers_ref(xT, Wq, Wo):
    """torch reference of gemv_layers_kernel (bf16 inputs, fp32 accumulation; yq rounded to bf16 for Wo)."""
    import torch

    x = xT.t().float()
    yq, yo = [], []
    for l in range(Wq.shape[0]):
        q = x @ Wq[l].float()
        yq.append(q)
        yo.append(q[:, :Wo.shape[1]].to(torch.bfloat16).float() @ Wo[l].float())
    return torch.stack(yq), torch.stack(yo)


def pm_layout(W):
    """[..., K, N] -> partition-major [..., 128, K / 128, N] (row kt * 128 + p at [p, kt]): each partition's rows of
    every k-tile are contiguous, so a weight DMA moves long runs per partition (moe's EP stream: 8 KiB runs)."""
    *lead, K, N = W.shape
    return W.reshape(*lead, K // PAGE, PAGE, N).transpose(-3, -2).contiguous()


def gemv_pm_kernel(xT, Wq, Wo, run_kb: int = 8, nbuf: int = 4, dq: int = 0, dma_only: bool = False):
    """As gemv_layers_kernel (mode xstat) with partition-major weights Wq [L, 128, K1 / 128, N1], Wo [L, 128,
    K2 / 128, N2] (pm_layout): each weight DMA moves [128, ~run_kb KiB] contiguous per partition, issued on HWDGE
    queues (dq 0: Sync + Scalar alternating, as moe's EP weight stream; dq 1: Sync only) into a ring of nbuf
    buffers. -> (yq [L, B, N1], yo [L, B, N2]) fp32."""
    import nki.isa as nisa
    import nki.language as nl

    K1, B = xT.shape
    L, _, KT1, N1 = Wq.shape
    _, _, KT2, N2 = Wo.shape
    K2 = KT2 * PAGE
    f32, bf16 = nl.float32, nl.bfloat16
    hw = nisa.dge_mode.hwdge
    queues = {0: (nisa.engine.sync, nisa.engine.scalar), 1: (nisa.engine.sync,)}[dq]
    yq = nl.ndarray((L, B, N1), dtype=f32, buffer=nl.shared_hbm)
    yo = nl.ndarray((L, B, N2), dtype=f32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((PAGE, KT1, B), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=xT.ap(pattern=[[B, PAGE], [PAGE * B, KT1], [1, B]], offset=0))
    RUN = run_kb * 1024 // 2  # bf16 elements per partition per DMA
    ring = [nl.ndarray((PAGE, RUN), dtype=bf16, buffer=nl.sbuf) for _ in range(nbuf)]
    sink = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(sink, value=0.0)
    st = dict(i=0)

    def blocks(KT, N):
        """(kt0, nkt, n0, nn) weight blocks of <= RUN elements per partition, in the matmuls' consumption order:
        N <= RUN: several whole k-rows per block; N > RUN: one k-row, a column range per block."""
        if N <= RUN:
            kb = max(1, RUN // N)
            return [(kt, min(kb, KT - kt), 0, N) for kt in range(0, KT, kb)]
        return [(kt, 1, n0, min(RUN, N - n0)) for n0 in range(0, N, RUN) for kt in range(KT)]

    def project(W, l, src_sb, KT, N, out):
        res = nl.ndarray((B, N), dtype=f32, buffer=nl.sbuf)
        bl = blocks(KT, N)
        # PSUM accumulators: N <= 2048 fp32 per row fit two banks: [B, N] live across all k-tiles; else per block
        if N <= RUN:
            ps = [nl.ndarray((B, min(512, N - c)), dtype=f32, buffer=nl.psum) for c in range(0, N, 512)]
        for kt0, nkt, n0, nn in bl:
            t = ring[st["i"] % nbuf]
            eng = queues[st["i"] % len(queues)]
            st["i"] += 1
            nisa.dma_copy(dst=t[:, :nkt * nn], src=W[l, :, nl.ds(kt0, nkt), nl.ds(n0, nn)].reshape((PAGE, nkt * nn)),
                          dge_mode=hw, engine=eng)
            if dma_only:
                nisa.tensor_tensor(dst=sink, data1=sink, data2=t[:, nkt * nn - 1:nkt * nn], op=nl.add,
                                   engine=nisa.engine.gpsimd)
                continue
            if N <= RUN:
                for j in range(nkt):
                    kt = kt0 + j
                    for ci, c in enumerate(range(0, N, 512)):
                        w = min(512, N - c)
                        nisa.nc_matmul(dst=ps[ci], stationary=src_sb[:, kt, :], moving=t[:, j * N + c:j * N + c + w],
                                       accumulate=kt > 0)
            else:  # one k-row of a column range: its own PSUM tiles, accumulated over the KT k-rows of that range
                if kt0 == 0:
                    pr = [nl.ndarray((B, min(512, nn - c)), dtype=f32, buffer=nl.psum) for c in range(0, nn, 512)]
                    st["pr"] = pr
                for ci, c in enumerate(range(0, nn, 512)):
                    w = min(512, nn - c)
                    nisa.nc_matmul(dst=st["pr"][ci], stationary=src_sb[:, kt0, :], moving=t[:, c:c + w],
                                   accumulate=kt0 > 0)
                if kt0 == KT - 1:
                    for ci, c in enumerate(range(0, nn, 512)):
                        w = min(512, nn - c)
                        nisa.tensor_copy(dst=res[:, n0 + c:n0 + c + w], src=st["pr"][ci])
        if dma_only:
            nisa.memset(res, value=0.0)
        elif N <= RUN:
            for ci, c in enumerate(range(0, N, 512)):
                nisa.tensor_copy(dst=res[:, c:c + min(512, N - c)], src=ps[ci])
        nisa.dma_copy(dst=out, src=res)
        return res

    for l in range(L):
        rq = project(Wq, l, x_sb, KT1, N1, yq[l])
        h_sb = nl.ndarray((PAGE, KT2, B), dtype=bf16, buffer=nl.sbuf)
        for kt in range(KT2):
            tq = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=tq, data=rq[:, kt * PAGE:(kt + 1) * PAGE], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=h_sb[:, kt, :], src=tq)
        project(Wo, l, h_sb, KT2, N2, yo[l])
    return yq, yo


def pm_gemv_kernel(x, W, run_kb: int = 8, nbuf: int = 8, dq: int = 0):
    """y [n, N] fp32 = x [n, K] (bf16 / fp32, n <= 128) @ W, W partition-major [128, K / 128, N] bf16 (pm_layout of
    [K, N]): the weight stream of moe's EP kernel (HWDGE descriptors on Sync / Scalar queues alternating, ~run_kb KiB
    contiguous per partition per DMA, a ring of nbuf buffers; j467: 0.066 vs 0.140 ms for a C1 layer's 21 MB). x is
    transposed on chip into bf16 k-tiles [128, K / 128, n] (the stationary operand)."""
    import nki.isa as nisa
    import nki.language as nl

    n, K = x.shape
    _, KT, N = W.shape
    assert K == KT * PAGE and n <= PAGE, (x.shape, W.shape)
    f32, bf16 = nl.float32, nl.bfloat16
    hw = nisa.dge_mode.hwdge
    queues = {0: (nisa.engine.sync, nisa.engine.scalar), 1: (nisa.engine.sync,)}[dq]
    y = nl.ndarray((n, N), dtype=f32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((n, K), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((PAGE, KT, n), dtype=bf16, buffer=nl.sbuf)
    for kt in range(KT):
        tp = nl.ndarray((PAGE, n), dtype=x.dtype, buffer=nl.psum)  # (PE transposes keep the input dtype)
        nisa.nc_transpose(dst=tp, data=x_sb[:, kt * PAGE:(kt + 1) * PAGE], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=xT[:, kt, :], src=tp)
    RUN = run_kb * 1024 // 2
    ring = [nl.ndarray((PAGE, RUN), dtype=bf16, buffer=nl.sbuf) for _ in range(nbuf)]
    res = nl.ndarray((n, N), dtype=f32, buffer=nl.sbuf)
    i = 0
    if N <= RUN:  # whole k-rows per DMA; PSUM [n, N] live across all k-tiles (N <= 2048: up to 4 banks)
        kb = max(1, RUN // N)
        ps = [nl.ndarray((n, min(512, N - c)), dtype=f32, buffer=nl.psum) for c in range(0, N, 512)]
        for kt0 in range(0, KT, kb):
            nkt = min(kb, KT - kt0)
            t = ring[i % nbuf]
            nisa.dma_copy(dst=t[:, :nkt * N], src=W[:, nl.ds(kt0, nkt), :].reshape((PAGE, nkt * N)), dge_mode=hw,
                          engine=queues[i % len(queues)])
            i += 1
            for j in range(nkt):
                kt = kt0 + j
                for ci, c in enumerate(range(0, N, 512)):
                    w = min(512, N - c)
                    nisa.nc_matmul(dst=ps[ci], stationary=xT[:, kt, :], moving=t[:, j * N + c:j * N + c + w],
                                   accumulate=kt > 0)
        for ci, c in enumerate(range(0, N, 512)):
            nisa.tensor_copy(dst=res[:, c:c + min(512, N - c)], src=ps[ci])
    else:  # one k-row of a column range per DMA; PSUM per range, accumulated over the KT k-rows of the range
        for n0 in range(0, N, RUN):
            nn = min(RUN, N - n0)
            pr = [nl.ndarray((n, min(512, nn - c)), dtype=f32, buffer=nl.psum) for c in range(0, nn, 512)]
            for kt in range(KT):
                t = ring[i % nbuf]
                nisa.dma_copy(dst=t[:, :nn], src=W[:, kt, nl.ds(n0, nn)], dge_mode=hw,
                              engine=queues[i % len(queues)])
                i += 1
                for ci, c in enumerate(range(0, nn, 512)):
                    w = min(512, nn - c)
                    nisa.nc_matmul(dst=pr[ci], stationary=xT[:, kt, :], moving=t[:, c:c + w], accumulate=kt > 0)
            for ci, c in enumerate(range(0, nn, 512)):
                nisa.tensor_copy(dst=res[:, n0 + c:n0 + c + min(512, nn - c)], src=pr[ci])
    nisa.dma_copy(dst=y, src=res)
    return y


def pm2_layout(W):
    """[K, N] -> [2, 128, K / 128, N / 2]: pm_layout of each column half (the two LNC2 programs' contiguous slices)."""
    K, N = W.shape
    return pm_layout(W.reshape(K, 2, N // 2).permute(1, 0, 2).contiguous())


def pm2_gemv_kernel(x, W, run_kb: int = 8, nbuf: int = 6):
    """pm_gemv_kernel split over the LNC2 program pair: W [2, 128, K / 128, N / 2] (pm2_layout); program p streams
    its half of the columns (half the bytes per core) and writes y[:, p N / 2 : (p + 1) N / 2]."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    n, K = x.shape
    _, _, KT, Nh = W.shape
    N = 2 * Nh
    assert K == KT * PAGE and n <= PAGE, (x.shape, W.shape)
    _, n_prg, prg = get_verified_program_sharding_info("pm2_gemv", (0, 1), 2)
    f32, bf16 = nl.float32, nl.bfloat16
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)
    y = nl.ndarray((n, N), dtype=f32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((n, K), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((PAGE, KT, n), dtype=bf16, buffer=nl.sbuf)
    for kt in range(KT):
        tp = nl.ndarray((PAGE, n), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=x_sb[:, kt * PAGE:(kt + 1) * PAGE], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=xT[:, kt, :], src=tp)
    RUN = run_kb * 1024 // 2
    ring = [nl.ndarray((PAGE, RUN), dtype=bf16, buffer=nl.sbuf) for _ in range(nbuf)]
    halves = range(prg, 2, n_prg)  # n_prg 2: this program's half; 1 (no LNC2 pair): both halves
    for hf in halves:
        res = nl.ndarray((n, Nh), dtype=f32, buffer=nl.sbuf)
        i = 0
        if Nh <= RUN:
            kb = max(1, RUN // Nh)
            ps = [nl.ndarray((n, min(512, Nh - c)), dtype=f32, buffer=nl.psum) for c in range(0, Nh, 512)]
            for kt0 in range(0, KT, kb):
                nkt = min(kb, KT - kt0)
                t = ring[i % nbuf]
                nisa.dma_copy(dst=t[:, :nkt * Nh], src=W[hf, :, nl.ds(kt0, nkt), :].reshape((PAGE, nkt * Nh)),
                              dge_mode=hw, engine=queues[i % 2])
                i += 1
                for j in range(nkt):
                    kt = kt0 + j
                    for ci, c in enumerate(range(0, Nh, 512)):
                        w = min(512, Nh - c)
                        nisa.nc_matmul(dst=ps[ci], stationary=xT[:, kt, :], moving=t[:, j * Nh + c:j * Nh + c + w],
                                       accumulate=kt > 0)
            for ci, c in enumerate(range(0, Nh, 512)):
                nisa.tensor_copy(dst=res[:, c:c + min(512, Nh - c)], src=ps[ci])
        else:
            for n0 in range(0, Nh, RUN):
                nn = min(RUN, Nh - n0)
                pr = [nl.ndarray((n, min(512, nn - c)), dtype=f32, buffer=nl.psum) for c in range(0, nn, 512)]
                for kt in range(KT):
                    t = ring[i % nbuf]
                    nisa.dma_copy(dst=t[:, :nn], src=W[hf, :, kt, nl.ds(n0, nn)], dge_mode=hw, engine=queues[i % 2])
                    i += 1
                    for ci, c in enumerate(range(0, nn, 512)):
                        w = min(512, nn - c)
                        nisa.nc_matmul(dst=pr[ci], stationary=xT[:, kt, :], moving=t[:, c:c + w], accumulate=kt > 0)
                for ci, c in enumerate(range(0, nn, 512)):
                    nisa.tensor_copy(dst=res[:, n0 + c:n0 + c + min(512, nn - c)], src=pr[ci])
        nisa.dma_copy(dst=y[:, nl.ds(hf * Nh, Nh)], src=res)
    return y


def nk_qkv_kernel(hidden, qkv_w):
    """nkilib qkv_tkg alone (no norm): hidden [B, 1, H] bf16, qkv_w [H, I] -> [B, 1, I] (the fused block's QKV)."""
    from ._nkl import nkl

    m = nkl("core.qkv.qkv_tkg")
    NormType = nkl("core.utils.common_types").NormType
    return m.qkv_tkg(hidden, qkv_w, norm_type=NormType.NO_NORM)


def nk_oproj_kernel(attention, weight):
    """nkilib output_projection_tkg alone: attention [D, B, N, 1] bf16, weight [N * D, H] -> [B, H]."""
    from ._nkl import nkl

    return nkl("core.output_projection.output_projection_tkg").output_projection_tkg(attention, weight)


def pm_gemv_sb(xT, W3, n: int, run_kb: int = 8, nbuf: int = 8):
    """In-kernel helper: res [n, N] fp32 (SBUF) = x @ W; xT [128, KT, n] bf16 (SBUF, the stationary k-tiles; a
    strided view is fine), W3 [128, KT, N] bf16 partition-major (HBM). moe's stream: HWDGE, Sync / Scalar queues
    alternating, ~run_kb KiB per partition per DMA, a ring of nbuf buffers."""
    import nki.isa as nisa
    import nki.language as nl

    _, KT, N = W3.shape
    f32, bf16 = nl.float32, nl.bfloat16
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)
    RUN = run_kb * 1024 // 2
    ring = [nl.ndarray((PAGE, RUN), dtype=W3.dtype, buffer=nl.sbuf) for _ in range(nbuf)]
    res = nl.ndarray((n, N), dtype=f32, buffer=nl.sbuf)
    i = 0
    if N <= RUN:
        kb = max(1, RUN // N)
        ps = [nl.ndarray((n, min(512, N - c)), dtype=f32, buffer=nl.psum) for c in range(0, N, 512)]
        for kt0 in range(0, KT, kb):
            nkt = min(kb, KT - kt0)
            t = ring[i % nbuf]
            nisa.dma_copy(dst=t[:, :nkt * N], src=W3[:, nl.ds(kt0, nkt), :].reshape((PAGE, nkt * N)), dge_mode=hw,
                          engine=queues[i % 2])
            i += 1
            for j in range(nkt):
                kt = kt0 + j
                for ci, c in enumerate(range(0, N, 512)):
                    w = min(512, N - c)
                    nisa.nc_matmul(dst=ps[ci], stationary=xT[:, kt, :], moving=t[:, j * N + c:j * N + c + w],
                                   accumulate=kt > 0)
        for ci, c in enumerate(range(0, N, 512)):
            nisa.tensor_copy(dst=res[:, c:c + min(512, N - c)], src=ps[ci])
    else:
        for n0 in range(0, N, RUN):
            nn = min(RUN, N - n0)
            pr = [nl.ndarray((n, min(512, nn - c)), dtype=f32, buffer=nl.psum) for c in range(0, nn, 512)]
            for kt in range(KT):
                t = ring[i % nbuf]
                nisa.dma_copy(dst=t[:, :nn], src=W3[:, kt, nl.ds(n0, nn)], dge_mode=hw, engine=queues[i % 2])
                i += 1
                for ci, c in enumerate(range(0, nn, 512)):
                    w = min(512, nn - c)
                    nisa.nc_matmul(dst=pr[ci], stationary=xT[:, kt, :], moving=t[:, c:c + w], accumulate=kt > 0)
            for ci, c in enumerate(range(0, nn, 512)):
                nisa.tensor_copy(dst=res[:, n0 + c:n0 + c + min(512, nn - c)], src=pr[ci])
    return res


def _pm_qkv(input, fused_qkv_weights, store_output_in_sbuf=False, **kw):
    """Drop-in for nkilib qkv() inside attention_block_tkg (no norm / bias / quantization): input X [B, S, H] (HBM,
    bf16), fused_qkv_weights = the partition-major W_qkv [128, H / 128, I] reshaped to [H, I] -> [B*S, I] (X's dtype,
    SBUF if store_output_in_sbuf, else HBM)."""
    import nki.isa as nisa
    import nki.language as nl

    B, S, H = input.shape
    n = B * S
    I = fused_qkv_weights.shape[1]
    KT = H // PAGE
    W3 = fused_qkv_weights.reshape((PAGE, KT, I))
    x_sb = nl.ndarray((n, H), dtype=input.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=input.reshape((n, H)))
    xT = nl.ndarray((PAGE, KT, n), dtype=nl.bfloat16, buffer=nl.sbuf)
    for kt in range(KT):
        tp = nl.ndarray((PAGE, n), dtype=input.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=x_sb[:, kt * PAGE:(kt + 1) * PAGE], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=xT[:, kt, :], src=tp)
    res = pm_gemv_sb(xT, W3, n)
    out = nl.ndarray((n, I), dtype=input.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=res)
    if store_output_in_sbuf:
        return out
    out_h = nl.ndarray((n, I), dtype=input.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out_h, src=out)
    return out_h


def _pm_oproj(attention, weight, bias=None, TRANSPOSE_OUT=False, OUT_IN_SB=False, **kw):
    """Drop-in for nkilib output_projection_tkg (no bias / quantization / transposed output): attention [D=128, B,
    N, S] (SBUF or HBM), weight = the partition-major W_out [128, N, H] reshaped to [N * D, H] -> [B*S, H] (HBM)."""
    import nki.isa as nisa
    import nki.language as nl

    D, B, N, S = attention.shape
    assert D == PAGE and not TRANSPOSE_OUT and not OUT_IN_SB and bias is None, (attention.shape, TRANSPOSE_OUT)
    H = weight.shape[1]
    n = B * S
    a_sb = attention
    if attention.buffer != nl.sbuf:
        a_sb = nl.ndarray((D, B, N, S), dtype=attention.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=a_sb, src=attention)
    aT = nl.ndarray((PAGE, N, n), dtype=nl.bfloat16, buffer=nl.sbuf)  # head n = k-tile n: [d, b * S + s]
    for h in range(N):
        nisa.tensor_copy(dst=aT[:, h, :].reshape((PAGE, B, S)), src=a_sb[:, :, h, :])
    res = pm_gemv_sb(aT, weight.reshape((PAGE, N, H)), n)
    out = nl.ndarray((n, H), dtype=attention.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=res)
    out_h = nl.ndarray((n, H), dtype=attention.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out_h, src=out)
    return out_h


def fused_local_kernel_pm(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask, pos_ids,
                          swa_start, slots, W_out, gamma=None, eps: float = 1e-12, scale: float = 1.0,
                          update_cache: bool = True):
    """attn (C1 lever): nkilib's fused local block (attn_local.fused_local_kernel) with its two projections replaced
    by moe's weight stream (pm_gemv_sb): W_qkv = pm_layout([H, I]).reshape(H, I), W_out = pm_layout([N*D, H])
    .reshape(N*D, H). nkilib's QK norms, RoPE, cache write and attention core are unchanged. gamma unsupported."""
    from . import attn_local as AL
    from ._nkl import nkl

    assert gamma is None
    m = nkl("experimental.transformer.attention_block_tkg")
    saved = (m.qkv, m.output_projection_tkg)
    m.qkv, m.output_projection_tkg = _pm_qkv, _pm_oproj
    try:
        return AL.fused_local_kernel(X, W_qkv, q_norm, k_norm, cos, sin, K_cache, V_cache, pages, active_mask,
                                     pos_ids, swa_start, slots, W_out, eps=eps, scale=scale,
                                     update_cache=update_cache)
    finally:
        m.qkv, m.output_projection_tkg = saved


def pm_flat(W):
    """[K, N] -> pm_layout reshaped back to [K, N] (the shape nkilib's block validates; fused_local_kernel_pm reads it
    as [128, K / 128, N])."""
    K, N = W.shape
    return pm_layout(W).reshape(K, N)
