"""Owner-side MoE combine for prefill (combine option A in docs/INTERFACES.md "MoE kernel API"): after the
all-to-all returns each token's K = 8 per-route rows o (bf16, from `moe_prefill_nki.moe_ep_prefill`) to the token's
owner, `route_owner_sum(o, w)` = sum_k w[t, k] * o[t, k, :] in fp32 (the reference's fp32 route sum; o and w are
bf16-exact, so every product is exact in fp32).

    o [T, K*H] bf16  (row t = token t's K route rows, any order of k)
    w [T, K] fp32    (bf16-exact route weights; 0 for a missing route)
    -> out [T, H] fp32

Tokens on partitions (128-token tiles, the LNC programs take alternate tiles), H in chunks of CH columns; one
fused multiply-add per route and chunk on VectorE (scalar_tensor_tensor, the route weight as a per-partition
scalar; the first route alternates VectorE / GpSimd). Rows past T in the last tile are not touched.
"""

import nki.isa as nisa
import nki.language as nl

P = 128
CH = 2048


def route_owner_sum(o, w):
    T, K = w.shape
    H = o.shape[1] // K
    assert o.shape[0] == T and H % CH == 0, (o.shape, w.shape)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    f32, bf16 = nl.float32, nl.bfloat16
    out = nl.ndarray((T, H), dtype=f32, buffer=nl.shared_hbm)
    ntile = (T + P - 1) // P
    engines = (nisa.engine.vector, nisa.engine.gpsimd)
    for ti in range(p, ntile, nprog):
        t0 = ti * P
        n = min(P, T - t0)
        wt = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt[0:n, :], src=w[t0:t0 + n, :])
        for c in range(H // CH):
            ot = nl.ndarray((P, K, CH), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=ot[0:n], src=o.ap(pattern=[[K * H, n], [H, K], [1, CH]], offset=t0 * K * H + c * CH))
            acc = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=acc[0:n], data=ot[0:n, 0, :], op0=nl.multiply, operand0=wt[0:n, 0:1],
                               engine=engines[c % 2])
            for k in range(1, K):
                nisa.scalar_tensor_tensor(dst=acc[0:n], data=ot[0:n, k, :], op0=nl.multiply, operand0=wt[0:n, k:k + 1],
                                          op1=nl.add, operand1=acc[0:n])
            nisa.dma_copy(dst=out[t0:t0 + n, c * CH:(c + 1) * CH], src=acc[0:n])
    return out


def route_owner_sum_gather(recv, gidx, w):
    """Option-A owner sum straight from the all-to-all receive buffer: recv [R, H] bf16 (block j = rows from rank
    j), gidx [T, K] int32 (row of token t's route k; -1 = no route: skipped, contributes 0), w [T, K]
    fp32 -> out [T, H] fp32 = sum_k w[t, k] * recv[gidx[t, k]]. Rows are gathered per (tile, route, chunk) with
    SWDGE vector offsets; the fused multiply-adds are as in `route_owner_sum`."""
    T, K = w.shape
    H = recv.shape[1]
    assert H % CH == 0 and tuple(gidx.shape) == (T, K)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    f32, bf16 = nl.float32, nl.bfloat16
    out = nl.ndarray((T, H), dtype=f32, buffer=nl.shared_hbm)
    ntile = (T + P - 1) // P
    for ti in range(p, ntile, nprog):
        t0 = ti * P
        n = min(P, T - t0)
        wt = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt[0:n, :], src=w[t0:t0 + n, :])
        gi = nl.ndarray((P, K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gi[0:n, :], src=gidx[t0:t0 + n, :])
        gk = [nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(K)]
        for k in range(K):
            nisa.tensor_copy(dst=gk[k][0:n], src=gi[0:n, k:k + 1])
        for c in range(H // CH):
            ot = nl.ndarray((P, K, CH), dtype=bf16, buffer=nl.sbuf)
            # zeroed first: rows of missing routes (gidx -1, outside recv) are skipped and stay 0 (never 0 * garbage)
            nisa.memset(dst=ot[0:n], value=0.0)
            for k in range(K):
                nisa.dma_copy(dst=ot[0:n, k, :], src=recv.ap(pattern=[[H, n], [1, CH]], offset=c * CH,
                                                             vector_offset=gk[k][0:n], indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip)
            acc = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=acc[0:n], data=ot[0:n, 0, :], op0=nl.multiply, operand0=wt[0:n, 0:1])
            for k in range(1, K):
                nisa.scalar_tensor_tensor(dst=acc[0:n], data=ot[0:n, k, :], op0=nl.multiply, operand0=wt[0:n, k:k + 1],
                                          op1=nl.add, operand1=acc[0:n])
            nisa.dma_copy(dst=out[t0:t0 + n, c * CH:(c + 1) * CH], src=acc[0:n])
    return out
