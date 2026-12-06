"""Page-granular KV copies for the host KV tier and prefix-cache moves: gather pages of a pool into a contiguous
buffer (device -> host staging) and scatter a contiguous buffer into pages (host -> device restore).

A pool is `[num_pages, PAGE, D]` bf16 (one layer, one KV head, K or V; docs/INTERFACES.md "Attention kernel API").
Up to 128 pages per indirect DMA (one page = one 32 KiB partition row); pages alternate between the LNC2 programs.
`ids` entries < 0 or >= num_pages are skipped (scatter) / give a zero page (gather).
"""

from __future__ import annotations


def _rows(pool):
    P, L, D = pool.shape
    return pool.reshape((P, L * D)), L * D


def page_gather_kernel(pool, ids):
    """pool [P, PAGE, D]; ids [n, 1] int32 (n multiple of 128 not required) -> out [n, PAGE, D]."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    n = ids.shape[0]
    flat, row = _rows(pool)
    out = nl.ndarray((n, pool.shape[1], pool.shape[2]), dtype=pool.dtype, buffer=nl.shared_hbm)
    out_flat = out.reshape((n, row))
    _, n_prgs, prg = get_verified_program_sharding_info("page_gather", (0, 1), 2)
    tile = nl.tile_size.pmax
    for i in range(prg, (n + tile - 1) // tile, n_prgs):
        t0 = i * tile
        m = min(tile, n - t0)
        idx = nl.ndarray((tile, 1), dtype=ids.dtype, buffer=nl.sbuf)
        nisa.dma_copy(idx[:m], ids[nl.ds(t0, m)])
        buf = nl.ndarray((tile, row), dtype=pool.dtype, buffer=nl.sbuf)
        nisa.memset(buf[:m], value=0.0)
        nisa.dma_copy(dst=buf[:m], src=flat.ap(pattern=[[row, m], [1, row]], offset=0, vector_offset=idx[:m],
                                               indirect_dim=0), oob_mode=oob_mode.skip)
        nisa.dma_copy(out_flat[nl.ds(t0, m), :], buf[:m])
    return out


def page_gather_dq_kernel(pool, scales, ids):
    """FP8 pages gathered AND dequantized (FP8 global KV, docs/INTERFACES.md "FP8 global KV"; the CP prefill chunk's
    keys / values): pool [P, PAGE, D] E4M3 bytes (uint8 / float8_e4m3fn storage, or [P, PAGE, D / 4] int32 words of
    them; read as nl.float8_e4m3), scales
    [P, PAGE] fp32 (per-token), ids [n, 1] int32 -> out [n, PAGE, D] bf16 = fp8 x scale (one rounding to bf16, as
    the torch path's fp8 -> fp32 * scale -> bf16). One page per partition (as page_gather_kernel), its 128 tokens'
    scales on the free axis, broadcast over D: one multiply per 128-page tile."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    n = ids.shape[0]
    src = pool if pool.dtype == nl.float8_e4m3 else pool.view(nl.float8_e4m3)  # int32 words: last dim x 4
    P, PG, D = src.shape
    flat = src.reshape((P, PG * D))
    out = nl.ndarray((n, PG, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    out_flat = out.reshape((n, PG * D))
    _, n_prgs, prg = get_verified_program_sharding_info("page_gather_dq", (0, 1), 2)
    tile = nl.tile_size.pmax
    for i in range(prg, (n + tile - 1) // tile, n_prgs):
        t0 = i * tile
        m = min(tile, n - t0)
        idx = nl.ndarray((tile, 1), dtype=ids.dtype, buffer=nl.sbuf)
        nisa.dma_copy(idx[:m], ids[nl.ds(t0, m)])
        buf = nl.ndarray((tile, PG * D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.memset(buf[:m], value=0.0)
        nisa.dma_copy(dst=buf[:m], src=flat.ap(pattern=[[PG * D, m], [1, PG * D]], offset=0, vector_offset=idx[:m],
                                               indirect_dim=0), oob_mode=oob_mode.skip)
        sc = nl.ndarray((tile, PG), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(sc[:m], value=0.0)
        nisa.dma_copy(dst=sc[:m], src=scales.ap(pattern=[[PG, m], [1, PG]], offset=0, vector_offset=idx[:m],
                                                indirect_dim=0), oob_mode=oob_mode.skip)
        ob = nl.ndarray((tile, PG, D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ob[:m], data1=buf[:m].reshape((m, PG, D)),
                           data2=sc[:m].expand_dim(2).broadcast(2, D), op=nl.multiply, engine=nisa.engine.vector)
        nisa.dma_copy(out_flat[nl.ds(t0, m), :], ob[:m].reshape((m, PG * D)))
    return out


def page_scatter_kernel(pool, ids, data):
    """Write data [n, PAGE, D] into pool pages ids [n, 1] int32 (in place). Returns pool."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    n = ids.shape[0]
    flat, row = _rows(pool)
    src = data.reshape((n, row))
    _, n_prgs, prg = get_verified_program_sharding_info("page_scatter", (0, 1), 2)
    tile = nl.tile_size.pmax
    for i in range(prg, (n + tile - 1) // tile, n_prgs):
        t0 = i * tile
        m = min(tile, n - t0)
        idx = nl.ndarray((tile, 1), dtype=ids.dtype, buffer=nl.sbuf)
        nisa.dma_copy(idx[:m], ids[nl.ds(t0, m)])
        buf = nl.ndarray((tile, row), dtype=pool.dtype, buffer=nl.sbuf)
        nisa.dma_copy(buf[:m], src[nl.ds(t0, m), :])
        nisa.dma_copy(dst=flat.ap(pattern=[[row, m], [1, row]], offset=0, vector_offset=idx[:m], indirect_dim=0),
                      src=buf[:m], oob_mode=oob_mode.skip)
    return pool
