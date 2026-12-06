"""Trn2 hardware probes for the MoE kernels' design (one LNC2 core, NRT device time per call):

  pe_wmov   N matmuls, FP8 weights MOVING [128, 512], BF16 stationary [128, Tb]      -> ns per 64 KiB weight tile
  pe_wsta   N matmuls, FP8 weights STATIONARY [128, 128], BF16 moving [128, Tb]      -> ns per 16 KiB weight tile
  pe_wsta2  as pe_wsta with FP8 moving (x quantized) and perf_mode double_row (K = 256) -> ns per 32 KiB
  dma       N weight-sized DMAs HBM -> SBUF of [128, run] bytes: dynamic (HWDGE, scalar_offset) or static
            (HWDGE / default), over 1 or 2 queues                                       -> GB/s

    python -m merlin.serving.ergo.neuron.bench.probe_hw --out rows.jsonl     (one process; NEURON_RT_VISIBLE_CORES = one core)
"""
from __future__ import annotations

import argparse
import json
import os

import nki.isa as nisa
import nki.language as nl

P = 128


def pe_kernel(w, x, mode: str = "wmov", n: int = 256, kr: int = 128, mcols: int = 512):
    """Matmuls over SBUF-resident operands only (weights loaded once): TensorE time per instruction."""
    Tb = x.shape[1]
    f32, bf16 = nl.float32, nl.bfloat16
    fp8 = nl.float8_e4m3
    wv = w if w.dtype == fp8 else w.view(fp8)
    out = nl.ndarray((P, 512), dtype=f32, buffer=nl.shared_hbm)
    w_sb = nl.ndarray((P, 4, 512), dtype=fp8, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=wv.ap(pattern=[[4 * 512, P], [1, 4 * 512]], offset=0))
    x_sb = nl.ndarray((P, Tb), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    acc = nl.ndarray((P, 512), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    if mode in ("wsta2", "wmov2", "wmov2s"):
        # double_row operand rows a multiple of 16 bytes apart (BIR rule): pad the token columns
        T16 = (Tb + 15) // 16 * 16
        x8f = nl.ndarray((P, 2, T16), dtype=fp8, buffer=nl.sbuf)
        nisa.tensor_copy(dst=x8f[:, 0, 0:Tb], src=x_sb)
        nisa.tensor_copy(dst=x8f[:, 1, 0:Tb], src=x_sb)
        x8 = x8f[:, :, 0:Tb]
    G = 8
    for g in range(n // G):
        if mode == "wmov":
            ps = nl.ndarray((Tb, 512), dtype=f32, buffer=nl.psum)
            for j in range(G):
                nisa.nc_matmul(dst=ps[:, 0:mcols], stationary=x_sb[0:kr, :], moving=w_sb[0:kr, j % 4, 0:mcols],
                               accumulate=j > 0)
            nisa.tensor_tensor(dst=acc[0:Tb, :], data1=acc[0:Tb, :], data2=ps, op=nl.add)
        elif mode == "wmov2":  # FP8 x stationary [128, 2, Tb], FP8 weights moving [128, 2, 512], double_row
            ps = nl.ndarray((Tb, 512), dtype=f32, buffer=nl.psum)
            for j in range(G):
                nisa.nc_matmul(dst=ps, stationary=x8, moving=w_sb[:, (j % 2) * 2:(j % 2) * 2 + 2, :],
                               accumulate=j > 0, perf_mode=nisa.matmul_perf_mode.double_row)
            nisa.tensor_tensor(dst=acc[0:Tb, :], data1=acc[0:Tb, :], data2=ps, op=nl.add)
        elif mode == "wmov2s":  # as wmov2, the moving operand's 2 rows 1024 bytes apart (the EP kernel's layout)
            ps = nl.ndarray((Tb, 512), dtype=f32, buffer=nl.psum)
            w2 = w_sb.reshape((P, 2, 1024))
            for j in range(G):
                nisa.nc_matmul(dst=ps, stationary=x8, moving=w2[:, :, (j % 2) * 512:(j % 2) * 512 + 512],
                               accumulate=j > 0, perf_mode=nisa.matmul_perf_mode.double_row)
            nisa.tensor_tensor(dst=acc[0:Tb, :], data1=acc[0:Tb, :], data2=ps, op=nl.add)
        elif mode == "wsta":
            ps = nl.ndarray((P, Tb), dtype=f32, buffer=nl.psum)
            for j in range(G):
                nisa.nc_matmul(dst=ps, stationary=w_sb[0:kr, j % 4, (j % 4) * 128:(j % 4) * 128 + 128],
                               moving=x_sb[0:kr, :], accumulate=j > 0)
            nisa.tensor_tensor(dst=acc[:, 0:Tb], data1=acc[:, 0:Tb], data2=ps, op=nl.add)
        else:  # wsta2: double_row, K = 256 = [128 partitions, 2]
            ps = nl.ndarray((P, Tb), dtype=f32, buffer=nl.psum)
            for j in range(G):
                st = w_sb[:, (j % 2) * 2:(j % 2) * 2 + 2, 0:128]
                nisa.nc_matmul(dst=ps, stationary=st, moving=x8, accumulate=j > 0,
                               perf_mode=nisa.matmul_perf_mode.double_row)
            nisa.tensor_tensor(dst=acc[:, 0:Tb], data1=acc[:, 0:Tb], data2=ps, op=nl.add)
    nisa.dma_copy(dst=out, src=acc)
    return out


def dma_kernel(w, eidx, mode: str = "dyn", run: int = 2048, n: int = 64, nq: int = 2):
    """n DMAs of [128, run] bytes from w [E, rows*...] into a ring of SBUF slots, then one touch per slot."""
    fp8 = nl.float8_e4m3
    wv = w if w.dtype == fp8 else w.view(fp8)
    E, L = w.shape
    out = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    NR = 8
    ring = nl.ndarray((P, NR, run), dtype=fp8, buffer=nl.sbuf)
    e = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e, src=eidx)
    acc = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    queues = (nisa.engine.sync, nisa.engine.scalar)[:nq]
    stride = run  # consecutive [128, run] blocks of one expert row: partition stride = n*run... keep it simple:
    for i in range(n):
        r = i % NR
        off = i * P * run
        pat = [[run, P], [1, run]]
        if mode == "dyn":
            nisa.dma_copy(dst=ring[:, r, :], src=wv.ap(pattern=pat, offset=off, scalar_offset=e, indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=queues[i % nq])
        elif mode == "dyn_sw":  # every nq-th DMA on the GpSimd software DGE queue, the rest on the HWDGE queues
            if i % (nq + 1) == nq:
                nisa.dma_copy(dst=ring[:, r, :], src=wv.ap(pattern=pat, offset=off, scalar_offset=e, indirect_dim=0),
                              dge_mode=nisa.dge_mode.swdge)
            else:
                nisa.dma_copy(dst=ring[:, r, :], src=wv.ap(pattern=pat, offset=off, scalar_offset=e, indirect_dim=0),
                              dge_mode=nisa.dge_mode.hwdge, engine=queues[i % nq])
        elif mode == "dyn_dflt":
            nisa.dma_copy(dst=ring[:, r, :], src=wv.ap(pattern=pat, offset=off, scalar_offset=e, indirect_dim=0))
        elif mode == "static_hw":
            nisa.dma_copy(dst=ring[:, r, :], src=wv.ap(pattern=pat, offset=off), dge_mode=nisa.dge_mode.hwdge,
                          engine=queues[i % nq])
        else:
            nisa.dma_copy(dst=ring[:, r, :], src=wv.ap(pattern=pat, offset=off))
        f = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=f, src=ring[:, r, 0:8])
        nisa.tensor_tensor(dst=acc, data1=acc, data2=f, op=nl.add)
    del stride, E, L
    nisa.dma_copy(dst=out, src=acc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    import torch
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron import runtime as rt

    dev = rt.device(0)
    rows = []

    def emit(rec):
        print("ROW " + json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

    pe = wrap_nki(nki.jit(pe_kernel))
    w = (torch.randn(P, 4 * 512) * 20).to(torch.float8_e4m3fn).to(dev)
    pe_modes = os.environ.get("PROBE_PE", "wmov,wsta,wsta2,wmov2").split(",")
    shapes = [(Tb, n, 128, 512) for Tb in (1, 8, 32, 128) for n in (256, 1024)]
    if os.environ.get("PROBE_PE_SHAPES"):  # "Tb:n:kr:mcols,..."
        shapes = [tuple(int(v) for v in t.split(":")) for t in os.environ["PROBE_PE_SHAPES"].split(",")]
    for mode in [m for m in pe_modes if m]:
        for Tb, n, kr, mcols in shapes:
            if True:
                rec = dict(probe="pe", mode=mode, Tb=Tb, n=n, kr=kr, mcols=mcols)
                try:
                    x = torch.randn(P, Tb).to(torch.bfloat16).to(dev)
                    fn = rt.compile(lambda w, x, mode=mode, n=n, kr=kr, mc=mcols: pe[2](w, x, mode=mode, n=n, kr=kr,
                                                                                         mcols=mc))
                    rt.wait(fn(w, x))
                    rec["device_ms"] = rt.bench(fn, w, x, iters=50, warm=5, inflight=8).pipelined_ms  # wall clock
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)[-600:]
                emit(rec)
    dk = wrap_nki(nki.jit(dma_kernel))
    n = 64
    for run in (512, 2048, 8192):
        wt = torch.zeros(2, n * P * run, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dev)
        eidx = torch.tensor([[1]], dtype=torch.int32).to(dev)
        for mode in os.environ.get("PROBE_DMA", "dyn,static_hw,static_dflt,dyn_sw,dyn_dflt").split(","):
            for nq in (1, 2):
                if mode in ("static_dflt", "dyn_dflt") and nq == 2:
                    continue
                rec = dict(probe="dma", mode=mode, run=run, n=n, nq=nq, bytes=n * P * run)
                try:
                    fn = rt.compile(lambda w, e, mode=mode, run=run, nq=nq: dk[2](w, e, mode=mode, run=run, n=n,
                                                                                 nq=nq))
                    rt.wait(fn(wt, eidx))
                    rec["device_ms"] = rt.bench(fn, wt, eidx, iters=50, warm=5, inflight=8).pipelined_ms  # wall clock
                    rec["GBps_per_lnc"] = round(rec["bytes"] * 2 / (rec["device_ms"] * 1e6), 1)  # 2 programs
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)[-600:]
                emit(rec)
    del rows


if __name__ == "__main__":
    main()
