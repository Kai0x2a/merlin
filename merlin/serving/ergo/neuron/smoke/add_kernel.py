"""`add_scalar(x, c)`: out = x + c over a [128, F] fp32 tensor (DMA in, one VectorE op, DMA out).

Launched on the LNC2 grid (`kernel[2](x, c)`): program p handles columns [p * F / n, (p + 1) * F / n). Plain function:
the caller applies `nki.jit` (device, via `wrap_nki`) or `nki.simulate` (CPU)."""
import nki.isa as nisa
import nki.language as nl


def add_scalar(x, c: float = 1.0):
    P, F = x.shape
    n = nl.num_programs(0)
    p = nl.program_id(0)
    w = F // n
    out = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.shared_hbm)
    t = nl.ndarray((P, w), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x[:, p * w:(p + 1) * w])
    nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=c, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out[:, p * w:(p + 1) * w], src=t)
    return out
