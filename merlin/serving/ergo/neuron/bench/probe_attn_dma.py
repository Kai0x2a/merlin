"""DMA-form probe for the paged KV gather of long-context decode: how fast can one LNC2 core pull N random pages
(32 KiB each: 128 tokens x 128 head_dim bf16) from a pool into SBUF, per DMA form? Kernels only (bench_attn runs them,
op "dma_probe"). Each kernel loads N pages and folds one element per page into a [128, 1] accumulator (so no load is
dead), returning it.

Forms:
  gather_rows   one page per partition: 128 pages per indirect DMA (vector offset, software DGE), 32 KiB rows.
  page_hw       one HWDGE DMA per page (scalar offset), dst [128 tok, 128 d] = 128 rows of 256 B, alternating the
                sync / scalar queues (also the shape of a K^T page [128 d, 128 tok]).
  page_sw       the same per-page DMA on the software DGE (no dge_mode).
  token_rows    128 token slots per indirect DMA (vector offset), rows of 256 B (nkilib-like block_len 1).
"""

from __future__ import annotations

PAGE = 128
D = 128
NBUF = 3


def _prg():
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, n, i = get_verified_program_sharding_info("dma_probe", (0, 1), 2)
    return n, i


def _acc_init(nl, nisa):
    acc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(acc, value=0.0)
    return acc


def _fold(nl, nisa, acc, tile):
    col = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=col, src=tile[:, 0:1])
    nisa.tensor_tensor(dst=acc, data1=acc, data2=col, op=nl.add)


def _out(nl, nisa, acc):
    out = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(out, acc)
    return out


def gather_rows(pool, idsT):
    """pool [P, PAGE, D] bf16; idsT [128, N/128] int32 (column g = the page ids of gather g)."""
    import nki.isa as nisa
    import nki.language as nl

    P = pool.shape[0]
    flat = pool.reshape((P, PAGE * D))
    G = idsT.shape[1]
    ids = nl.ndarray((128, G), dtype=idsT.dtype, buffer=nl.sbuf)
    nisa.dma_copy(ids, idsT)
    acc = _acc_init(nl, nisa)
    bufs = [nl.ndarray((128, PAGE * D), dtype=pool.dtype, buffer=nl.sbuf) for _ in range(min(NBUF, G))]
    n_prg, prg = _prg()
    for g in range(prg, G, n_prg):
        vi = nl.ndarray((128, 1), dtype=idsT.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vi, src=ids[:, g:g + 1])
        buf = bufs[g % len(bufs)]
        nisa.dma_copy(dst=buf, src=flat.ap(pattern=[[PAGE * D, 128], [1, PAGE * D]], offset=0, vector_offset=vi,
                                           indirect_dim=0))
        _fold(nl, nisa, acc, buf)
    return _out(nl, nisa, acc)


def _page_loads(pool, ids_row, hw: bool):
    import nki.isa as nisa
    import nki.language as nl

    P = pool.shape[0]
    flat = pool.reshape((P, PAGE * D))
    N = ids_row.shape[1]
    ids = nl.ndarray((1, N), dtype=ids_row.dtype, buffer=nl.sbuf)
    nisa.dma_copy(ids, ids_row)
    acc = _acc_init(nl, nisa)
    bufs = [nl.ndarray((128, D), dtype=pool.dtype, buffer=nl.sbuf) for _ in range(8)]
    queues = (nisa.engine.sync, nisa.engine.scalar)
    n_prg, prg = _prg()
    for j in range(prg, N, n_prg):
        off = nl.ndarray((1, 1), dtype=ids_row.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=off, src=ids[0:1, j:j + 1])
        buf = bufs[j % len(bufs)]
        src = flat.ap(pattern=[[D, PAGE], [1, D]], offset=0, scalar_offset=off, indirect_dim=0)
        if hw:
            nisa.dma_copy(dst=buf, src=src, dge_mode=nisa.dge_mode.hwdge, engine=queues[j % 2])
        else:
            nisa.dma_copy(dst=buf, src=src)
        if j % 8 == 7:
            _fold(nl, nisa, acc, buf)
    return _out(nl, nisa, acc)


def page_hw(pool, ids_row):
    """pool [P, PAGE, D]; ids_row [1, N] int32."""
    return _page_loads(pool, ids_row, True)


def page_sw(pool, ids_row):
    return _page_loads(pool, ids_row, False)


def token_rows(pool, slotsT):
    """pool [P, PAGE, D]; slotsT [128, N] int32 (column j = 128 token slots = one page's tokens)."""
    import nki.isa as nisa
    import nki.language as nl

    P = pool.shape[0]
    flat = pool.reshape((P * PAGE, D))
    N = slotsT.shape[1]
    sl = nl.ndarray((128, N), dtype=slotsT.dtype, buffer=nl.sbuf)
    nisa.dma_copy(sl, slotsT)
    acc = _acc_init(nl, nisa)
    bufs = [nl.ndarray((128, D), dtype=pool.dtype, buffer=nl.sbuf) for _ in range(8)]
    n_prg, prg = _prg()
    for j in range(prg, N, n_prg):
        vi = nl.ndarray((128, 1), dtype=slotsT.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vi, src=sl[:, j:j + 1])
        buf = bufs[j % len(bufs)]
        nisa.dma_copy(dst=buf, src=flat.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=vi, indirect_dim=0))
        if j % 8 == 7:
            _fold(nl, nisa, acc, buf)
    return _out(nl, nisa, acc)


FORMS = {"gather_rows": gather_rows, "page_hw": page_hw, "token_rows": token_rows}  # page_sw: zeros in the simulator
