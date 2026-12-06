"""Bench-only HBM -> SBUF weight-stream probe (no compute): one EP decode item's expert weights (each LNC program its
32 MiB half: up then down, the kernel's [128 rows x run bytes] chunks of 128 KiB rows) streamed through an SBUF ring of
`nr` slots, under different DMA set-ups, to find what the EP decode item's ~124 us per 64 MiB (j394: the same with
almost all TensorE work removed, dbg 2) is bound by.

    dma_probe(up, down, e_t, run, nr, mode, dyn, reps) -> [1, 1] fp32 (one element of the last slot; consume it)

mode: 0 = HWDGE, triggers alternating SP / ACT (the kernel today); 1 = HWDGE on SP only; 2 = SWDGE (GpSimd);
3 = round robin SP / ACT HWDGE + SWDGE; 4 = static descriptors (dge none; dyn must be False).
dyn: the expert row picked at run time (scalar_offset from e_t, as the kernel's items) or a static row 0.
"""

import nki.isa as nisa
import nki.language as nl

P = 128


def dma_probe(up, down, e_t, run: int = 8192, nr: int = 4, mode: int = 0, dyn: bool = True, reps: int = 1):
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    E_L, n = up.shape
    half = n // nprog            # bytes of one expert matrix per program
    cols = half // P             # bytes per 128-row block row (the kernel layouts' row stride)
    assert cols % run == 0 and not (mode == 4 and dyn), (cols, run, mode, dyn)
    buf = nl.ndarray((P, nr, run), dtype=up.dtype, buffer=nl.sbuf)
    e_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e_sb, src=e_t[0:1, 0:1])
    hw, sw, none = nisa.dge_mode.hwdge, nisa.dge_mode.swdge, nisa.dge_mode.none
    # every DMA's slot is read on EVERY partition (4 bytes each into an accumulator) before the next DMA into it: no
    # DMA part is a dead store (j439: no readers, j455: partition 0 only read - both cost ~0 us: dropped)
    acc = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    k = 0
    for _rep in range(reps):
        for src in (up, down):
            for c in range(cols // run):
                r = k % nr
                q = k % (3 if mode == 3 else 2)
                k += 1
                off = p * half + c * run
                if dyn:
                    s_ = src.ap(pattern=[[cols, P], [1, run]], offset=off, scalar_offset=e_sb, indirect_dim=0)
                else:
                    s_ = src.ap(pattern=[[cols, P], [1, run]], offset=off)
                if mode == 0 or (mode == 3 and q < 2):
                    nisa.dma_copy(dst=buf[:, r, :], src=s_, dge_mode=hw,
                                  engine=nisa.engine.sync if q == 0 else nisa.engine.scalar)
                elif mode == 1:
                    nisa.dma_copy(dst=buf[:, r, :], src=s_, dge_mode=hw, engine=nisa.engine.sync)
                elif mode in (2, 3):
                    nisa.dma_copy(dst=buf[:, r, :], src=s_, dge_mode=sw)
                else:
                    nisa.dma_copy(dst=buf[:, r, :], src=s_, dge_mode=none)
                nisa.tensor_tensor(dst=acc, data1=acc, data2=buf[:, r, 0:4], op=nl.add,
                                   engine=nisa.engine.vector if k % 2 else nisa.engine.gpsimd)
    # (the caller zeroes it through its integer bits: a weight byte may read as a NaN float8)
    out = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc[0:1, 0:1])
    return out
