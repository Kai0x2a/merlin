"""Device microbenchmarks of the Ergo attention kernels -> one JSONL row per item (the simulator's attention table).

    python -m merlin.serving.ergo.neuron.bench.bench_attn --grid first [--out DIR] [--workers-per-chip 1] [--only op,...]

Parent: takes NEURON_RT_VISIBLE_CORES (the job's cores), uses `--workers-per-chip` cores of every chip (default 1:
cores 0, 4, 8, ... so no two timed kernels share a chip's HBM), deals the grid's items over them (largest first,
round robin) and runs one child process per core (NEURON_RT_VISIBLE_CORES=<core>, own NEURON_RT_ROOT_COMM_ID).
Child: for each item builds synthetic inputs on neuron:0, compiles one region around the kernel (torch.compile,
native lite backend, the kernel via wrap_nki on the LNC2 grid), optionally checks the result against the CPU
reference (`check` items), and times it with `runtime.device_bench` (NRT device time per launch; 5 warm + N timed).

Rows: {op, kind, B, tq (Q heads per rank seen by the kernel), ctx (global decode: context bucket = tokens per rank;
prefill: prior tokens), T (prefill chunk), device_ms (median), p90_ms, min_ms, compile_s, core, ok, err?, check?}.
Ops:
  decode        nkilib attention_block_tkg (QKV + QK-norm + RoPE + paged attention + KV append + o-proj), one layer
  decode_noattn the same kernel with skip_attention (projections / norms / KV-free part only) -> attention = diff
  prefill_attn  nkilib attention_segmented_cte over pages (prior + chunk)
  kv_write      NKI scatter of T tokens' K/V into pages
  prefill_qkv   torch QKV + QK-norm + RoPE region;  o_proj  torch output projection region
Synthetic weights / inputs (timing does not depend on values); the global decode cache pool is capped
(page ids cycle) so long contexts fit: the kernel reads the same number of bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

KB = 1024
POOL_CAP = 16384  # pages per pool in the benchmark (512 MiB per K or V pool)


# ----------------------------------------------------------------------------------------------- grids


def grid_first():
    items = []
    # correctness on device (small, compared with the CPU reference)
    items += [dict(op="decode", kind="local", B=4, tq=8, ctx=3000, check=True),
              dict(op="decode", kind="global", B=2, tq=8, ctx=16 * KB, check=True),
              dict(op="prefill_attn", kind="global", tq=8, ctx=4096 + 128, T=2048, check=True),
              dict(op="prefill_attn", kind="local", tq=4, ctx=5000, T=2048, check=True),
              dict(op="kv_write", T=2048, check=True)]
    for tq in (8, 4, 2, 1):
        for B in (1, 4, 8, 16, 32, 64):
            items.append(dict(op="decode", kind="local", B=B, tq=tq, ctx=100_000))
            items.append(dict(op="decode_noattn", kind="global", B=B, tq=tq, ctx=16 * KB))
    for tq in (8, 4, 1):
        for B in (1, 4, 16, 32):
            for ctx in (16 * KB, 64 * KB, 256 * KB, 1024 * KB):
                if B * ctx <= 8 * 1024 * KB:
                    items.append(dict(op="decode", kind="global", B=B, tq=tq, ctx=ctx))
    for tq in (8, 4, 1):
        for T in (2048, 4096, 8192):
            items.append(dict(op="prefill_attn", kind="local", tq=tq, ctx=100_000, T=T))
            for prior in (0, 32 * KB, 128 * KB, 512 * KB):
                items.append(dict(op="prefill_attn", kind="global", tq=tq, ctx=prior, T=T))
    for T in (2048, 4096, 8192):
        items.append(dict(op="kv_write", T=T))
        for tq in (8, 4, 2, 1):
            items.append(dict(op="prefill_qkv", kind="local", tq=tq, T=T))
            items.append(dict(op="o_proj", tq=tq, T=T))
    return items


def grid_second():
    """Context-parallel partial attention (device check + timing), the attention-only decode (no projections), and
    a few decode / prefill items for the 4-cores-per-chip loaded run (--replicate-per-chip)."""
    items = [dict(op="cp_partial", B=2, tq=8, ctx=20000, c=2, check=True),
             dict(op="cp_partial", B=1, tq=8, ctx=40000, c=4, check=True)]
    for B in (1, 4, 16, 32):
        for ctx in (16 * KB, 64 * KB, 256 * KB):
            items.append(dict(op="cp_partial", B=B, tq=8, ctx=ctx, c=1))
    for B in (1, 8, 32):
        items.append(dict(op="decode_attnonly", kind="global", B=B, tq=8, ctx=64 * KB))
        items.append(dict(op="decode_attnonly", kind="local", B=B, tq=8, ctx=100_000))
    return items


def grid_loaded():
    return [dict(op="decode", kind="global", B=B, tq=8, ctx=ctx) for B, ctx in ((1, 1024 * KB), (4, 256 * KB),
                                                                                 (32, 64 * KB), (32, 256 * KB))] + \
           [dict(op="decode", kind="local", B=32, tq=8, ctx=100_000),
            dict(op="prefill_attn", kind="global", tq=8, ctx=128 * KB, T=4096),
            dict(op="prefill_qkv", kind="local", tq=8, T=4096)]


def grid_ab():
    """A/B subset (run once per library: ERGO_NKILIB unset / main): global decode, local decode, prefill."""
    items = [dict(op="decode", kind="global", B=B, tq=8, ctx=ctx) for B, ctx in
             ((1, 16 * KB), (1, 256 * KB), (1, 1024 * KB), (4, 64 * KB), (4, 256 * KB), (16, 64 * KB), (32, 64 * KB),
              (32, 256 * KB))]
    items += [dict(op="decode", kind="local", B=B, tq=8, ctx=100_000) for B in (1, 8, 32, 64)]
    items += [dict(op="prefill_attn", kind=k, tq=8, ctx=p, T=T) for k, p, T in
              (("global", 0, 4096), ("global", 128 * KB, 2048), ("global", 128 * KB, 8192), ("local", 100_000, 4096))]
    items += [dict(op="decode", kind="global", B=2, tq=8, ctx=16 * KB, check=True)]
    return [dict(i, lib=os.environ.get("ERGO_NKILIB", "2.33")) for i in items]


def grid_long():
    items = [dict(op="decode_gather", B=2, tq=8, ctx=30000, check=True),
             dict(op="decode_gather", B=1, tq=8, ctx=40000, check=True),
             dict(op="decode_long", B=2, tq=8, ctx=30000, check=True)]
    for B in (1, 4, 16, 32):
        for ctx in (16 * KB, 64 * KB, 256 * KB):
            if B * ctx <= 8 * 1024 * KB:
                items.append(dict(op="decode_gather", B=B, tq=8, ctx=ctx))
                items.append(dict(op="cp_partial", B=B, tq=8, ctx=ctx, c=1))
    items.append(dict(op="decode_gather", B=1, tq=8, ctx=1024 * KB))
    items.append(dict(op="decode_long", B=4, tq=8, ctx=64 * KB))
    return items


def grid_long2():
    """decode_gather after the item round robin; sizes of the sim's ranked list (B 32-64 rows, 16k-128k per rank)."""
    items = [dict(op="decode_gather", B=3, tq=8, ctx=16000, check=True),
             dict(op="decode_gather", B=2, tq=8, ctx=30000, check=True)]
    for B in (1, 2, 4, 8, 16, 32, 64):
        for ctx in (16 * KB, 32 * KB, 64 * KB, 128 * KB, 256 * KB):
            if B * ctx <= 8 * 1024 * KB:
                items.append(dict(op="decode_gather", B=B, tq=8, ctx=ctx))
    items += [dict(op="cp_partial", B=B, tq=8, ctx=ctx, c=1) for B, ctx in ((64, 16 * KB), (64, 64 * KB),
                                                                          (8, 32 * KB), (32, 128 * KB))]
    items.append(dict(op="decode_gather", B=1, tq=8, ctx=512 * KB))
    items.append(dict(op="decode_gather", B=1, tq=8, ctx=1024 * KB))
    return items


def grid_dma():
    return [dict(op="dma_probe", form=f, N=N) for f in ("gather_rows", "page_hw", "token_rows") for N in (512, 2048)]


def grid_v2():
    items = [dict(op="decode_global_v2", B=4, tq=8, ctx=16 * KB, check=True)]
    for B, ctx in ((1, 64 * KB), (1, 256 * KB), (1, 1024 * KB), (4, 256 * KB), (16, 64 * KB), (32, 64 * KB),
                   (32, 256 * KB), (8, 128 * KB)):
        items.append(dict(op="decode_global_v2", B=B, tq=8, ctx=ctx))
        items.append(dict(op="decode", kind="global", B=B, tq=8, ctx=ctx))
    return items


def grid_round3():
    """decode_gather v3 + composed layer v3 + CP prefill partial (device checks + timings)."""
    items = grid_long2()
    items += [dict(op="decode_global_v3", B=4, tq=8, ctx=16 * KB, check=True)]
    for B, ctx in ((1, 64 * KB), (1, 256 * KB), (1, 1024 * KB), (4, 256 * KB), (16, 64 * KB), (32, 32 * KB),
                   (32, 64 * KB), (32, 256 * KB), (8, 128 * KB)):
        items.append(dict(op="decode_global_v3", B=B, tq=8, ctx=ctx))
    items += [dict(op="prefill_cp", c=8, tq=8, ctx=12800, T=2048, check=True),
              dict(op="prefill_cp", c=4, tq=8, ctx=40960, T=2048, check=True)]
    for c in (2, 4, 8):
        for prior in (128 * KB, 512 * KB):
            for T in (2048, 4096):
                items.append(dict(op="prefill_cp", c=c, tq=8, ctx=prior, T=T))
    return items


def grid_small():
    """decode_gather with one finalize for all sequences: the small-context shapes (16k-64k per rank)."""
    items = [dict(op="decode_gather", B=20, tq=8, ctx=17000, check=True)]
    for B in (1, 4, 16, 32, 64):
        for ctx in (16 * KB, 32 * KB, 64 * KB):
            items.append(dict(op="decode_gather", B=B, tq=8, ctx=ctx))
    return items


def grid_round4():
    """v4 composed global decode (v2 / v3 with decode_gather v4) vs the fused block, and local-decode c0 variants."""
    items = [dict(op="decode_global_v2", B=4, tq=8, ctx=16 * KB, check=True),
             dict(op="decode_global_v3", B=4, tq=8, ctx=16 * KB, check=True)]
    for B, ctx in ((1, 64 * KB), (1, 1024 * KB), (4, 256 * KB), (8, 32 * KB), (16, 64 * KB), (32, 32 * KB),
                   (32, 64 * KB), (32, 256 * KB), (64, 16 * KB)):
        items += [dict(op="decode_global_v2", B=B, tq=8, ctx=ctx), dict(op="decode_global_v3", B=B, tq=8, ctx=ctx)]
        if ctx >= 16 * KB and (B * ctx) % (16 * KB) == 0:
            items.append(dict(op="decode", kind="global", B=B, tq=8, ctx=ctx))
    for B in (1, 4, 8, 32):
        for var in ("tout", "tio"):
            items.append(dict(op="decode", kind="local", B=B, tq=8, ctx=100_000, variant=var))
        items.append(dict(op="decode", kind="local", B=B, tq=8, ctx=100_000))
    return items


def grid_kvp():
    """KV-parallel overhead isolation: the CP kernel at c = 1 (KV-parallel APC mode, one rank) vs the plain segmented
    kernel at the same prior / T, and c = 8 at the matching per-rank prior."""
    items = []
    for prior in (16 * KB, 64 * KB):
        for T in (2048, 4096):
            items.append(dict(op="prefill_cp", c=1, tq=8, ctx=prior, T=T))
            items.append(dict(op="prefill_attn", kind="global", tq=8, ctx=prior, T=T))
            items.append(dict(op="prefill_cp", c=8, tq=8, ctx=prior * 8, T=T))
    return items


def grid_hostkv():
    """Host KV tier bandwidth: run with --workers-per-chip 1 (per core, chips independent) and again with
    --workers-per-chip 4 --replicate-per-chip (4 cores of every chip at once = per chip / whole node)."""
    return [dict(op="host_kv", N=N) for N in (512, 5376)]  # 16 MiB, 168 MiB (= an 11 GB reload striped over 64)


def _hk2(var, N, n):
    return [dict(op="host_kv2", var=var, N=N, start_at=time.time() + 120, phase_s=30) for _ in range(n)]


def grid_cpf():
    """CP prefill v2 (flat: gather the rank's pages + plain attention_cte with per-query bounds) vs the KV-parallel v1
    (prefill_cp) at the same shapes."""
    items = [dict(op="prefill_cp_flat", c=8, tq=8, ctx=12800, T=2048, check=True),
             dict(op="prefill_cp_flat", c=4, tq=8, ctx=40960, T=2048, check=True)]
    for c, prior in ((1, 16 * KB), (1, 64 * KB), (8, 128 * KB), (8, 512 * KB), (4, 512 * KB), (2, 128 * KB)):
        for T in (2048, 4096):
            items.append(dict(op="prefill_cp_flat", c=c, tq=8, ctx=prior, T=T))
    return items


def grid_mega():
    items = [dict(op="decode_mega", B=4, tq=8, ctx=16 * KB, check=True),
             dict(op="decode_mega", B=32, tq=8, ctx=16 * KB, check=True),
             dict(op="decode_mega", B=4, tq=1, ctx=40000, check=True)]
    for B, ctx in ((1, 64 * KB), (1, 1024 * KB), (4, 256 * KB), (8, 32 * KB), (16, 64 * KB), (32, 32 * KB),
                   (32, 64 * KB), (32, 256 * KB), (64, 16 * KB)):
        items += [dict(op="decode_mega", B=B, tq=8, ctx=ctx), dict(op="decode_global_v2", B=B, tq=8, ctx=ctx)]
    items += [dict(op="decode_mega", B=32, tq=tq, ctx=32 * KB) for tq in (4, 2, 1)]
    return items


def grid_prefill_c32():
    """Attention share of a C32 cold-prefill chunk (v1cp-c32: TP16 -> tq 4, global CP4): per-rank global flat CP
    prefill (page gather + attention_cte with bounds) at T 1024 / 4096 over P local keys (= prior / 4) incl. single
    calls up to 2048 local pages, local window prefill, QKV and o-proj at tq 4."""
    items = []
    for T in (1024, 4096):
        for P in (0, 8 * KB, 32 * KB, 64 * KB, 128 * KB, 256 * KB):
            items.append(dict(op="prefill_cp_flat", c=1, tq=4, ctx=P, T=T))
        items.append(dict(op="prefill_attn", kind="local", tq=4, ctx=100_000, T=T))
        items.append(dict(op="prefill_qkv", kind="local", tq=4, T=T))
        items.append(dict(op="o_proj", tq=4, T=T))
    items.append(dict(op="prefill_cp_flat", c=4, tq=4, ctx=40960, T=1024, check=True))
    return items


def grid_decode_cp4():
    """Decode attention on the v1cp layouts (TP16 -> tq 4; global layers CP4: every rank attends all cp*B gathered rows
    over its quarter of each sequence's pages). C32: 4 groups x B 8 = 32 rows, contexts 50k-1M (12.5k-256k per
    rank); C1: 4 rows (1 real), contexts 1k-1M. Plus the per-group pieces of the engine's cp_decode_body (QKV head and
    merge + o-proj tail, B 8 / 1) and the local fused block at tq 4."""
    items = [dict(op="decode_gather", B=32, tq=4, ctx=40000, check=True)]
    for ctx_r in (12_800, 32 * KB, 64 * KB, 128 * KB, 256 * KB):
        items.append(dict(op="decode_gather", B=32, tq=4, ctx=ctx_r))
    for ctx_r in (256, 4 * KB, 16 * KB, 64 * KB, 256 * KB):
        items.append(dict(op="decode_gather", B=4, tq=4, ctx=ctx_r))
    for B in (1, 8):
        items += [dict(op="decode", kind="local", B=B, tq=4, ctx=100_000), dict(op="v2_head", B=B, tq=4),
                  dict(op="v2_tail", B=B, tq=4)]
    # engine2's KV split over the TP16 pair (v1cps): H 8 over half the stripe vs H 4 over the stripe, Bt = 4 B rows
    for B in (8, 32):
        for ctx in (64 * KB, 256 * KB, 1024 * KB):
            items.append(dict(op="decode_gather", B=4 * B, tq=4, ctx=ctx // 4, split="today"))
            items.append(dict(op="decode_gather", B=4 * B, tq=8, ctx=ctx // 8, split="pair"))
    return items


def _agentx_mix(n=32):
    """Main-turn contexts of the uncapped AgentX corpus (agentx_survey: p50 254k, p90 651k, p99 898k, max 990k) at
    n evenly spaced quantiles (piecewise-linear CDF through (0, 1k), (.1, 50k), (.5, 254k), (.9, 651k), (.99, 898k),
    (1, 990k))."""
    pts = [(0.0, 1e3), (0.1, 50e3), (0.5, 254e3), (0.9, 651e3), (0.99, 898e3), (1.0, 990e3)]
    out = []
    for i in range(n):
        u = (i + 0.5) / n
        for (u0, x0), (u1, x1) in zip(pts, pts[1:]):
            if u <= u1:
                out.append(int(x0 + (x1 - x0) * (u - u0) / (u1 - u0)))
                break
    return out


def grid_dyn(impls=("static", "dyn")):
    """Runtime fold count (decode_gather_dyn) vs static at the AgentX length mix: C32 32 rows (CP4: keys / 4, H 4;
    TP16-pair split: keys / 8, H 8) and C1 (4 gathered rows, 1 real) at 64k / 256k / 1M."""
    mix = _agentx_mix(32)
    items = [dict(op="gather_mix", tq=4, lens=[30000, 0, 5000, 16384, 70000, 1], impl="dyn", check=True)]
    for impl in impls:
        items.append(dict(op="gather_mix", tq=4, lens=[x // 4 for x in mix], impl=impl, case="c32_cp4"))
        items.append(dict(op="gather_mix", tq=8, lens=[x // 8 for x in mix], impl=impl, case="c32_split"))
        for ctx in (64 * KB, 256 * KB, 1024 * KB):
            items.append(dict(op="gather_mix", tq=4, lens=[ctx // 4, 0, 0, 0], impl=impl, case=f"c1_{ctx // KB}k"))
            items.append(dict(op="gather_mix", tq=8, lens=[ctx // 8, 0, 0, 0], impl=impl,
                              case=f"c1_split_{ctx // KB}k"))
    return items


def grid_dyn_probe():
    """j187 hung (NRT timeout) in decode_gather_dyn: isolate the cause, one variant per core / process."""
    lens = [30000, 0, 5000, 16384, 70000, 1]
    mix = dict(op="gather_mix", tq=4, lens=lens, impl="dyn", check=True)
    return [dict(op="dyn_trips", lens=lens, nf=5, check=True),
            dict(mix, host=True, dge="hw"), dict(mix, host=False, dge="hw"), dict(mix, host=True, dge="dflt")]


def grid_dyn_bisect():
    """j191: trip counts are right on device, yet every decode_gather_dyn loop variant hangs. One stage per core /
    process (8 cores): loop mechanics, + page-id read, + K / V gathers, all but gathers, full single row, full with a
    register per row, full without zero-trip loops, full."""
    lens = [30000, 0, 5000, 16384, 70000, 1]
    base = dict(op="gather_mix", tq=4, lens=lens, impl="dyn", host=True, dge="hw", check=True)
    sm = dict(base, smoke=True)
    return [dict(sm, stage="loop"), dict(sm, stage="row"), dict(sm, stage="gather"), dict(sm, stage="nogather"),
            dict(base, lens=[70000]), dict(base, rpr=True), dict(base, lens=[20000, 40000, 17000, 70000]),
            dict(base, host=False)]


def grid_dyn_u2():
    """decode_gather_dyn with two folds per loop iteration (U = 2; j194 measured U = 1: ~39 us per iteration vs
    22.7 us per static fold, the iteration-end DMA drain serialises gather and compute): check + the dyn_time cases."""
    lens = [100000, 0, 70000, 16385, 300, 30000]
    chk = dict(op="gather_mix", tq=4, lens=lens, impl="dyn", host=False, dge="hw", U=2, check=True)
    return [chk] + [dict(it, host=False, dge="hw", U=2) for it in grid_dyn(("dyn",)) if not it.get("check")]


def grid_fp8_probe():
    """FP8 K paths on device (j199: FP8 PE transposes need a step-2 PSUM output): checks vs the dequantized reference,
    one per core / process: static and dyn x kt cast (DMA FP8 -> bf16, as nkilib) / psum2 (FP8 transposes)."""
    st = dict(op="gather_mix", tq=4, lens=[40000, 17000, 1, 50000], impl="static", fp8=True, check=True)
    dy = dict(op="gather_mix", tq=4, lens=[100000, 0, 70000, 16385, 300, 30000], impl="dyn", fp8=True, check=True)
    return [dict(st, kt="cast"), dict(st, kt="psum2"), dict(dy, kt="cast"), dict(dy, kt="psum2")]


def grid_fp8():
    """FP8 global KV timing for the K paths in ERGO_KT (comma list; those that passed grid fp8_probe): every j182 case
    static and dyn U=1 (bf16 rows: j182 / j194) + 32 uniform rows at 16k / 64k / 256k keys per rank (bf16: j178)."""
    kts = [k for k in os.environ.get("ERGO_KT", "cast").split(",") if k]
    items = []
    for kt in kts:
        for it in grid_dyn(("static", "dyn")):
            if not it.get("check"):
                items.append(dict(it, fp8=True, kt=kt, U=1) if it["impl"] == "dyn" else dict(it, fp8=True, kt=kt))
        for keys in (16 * KB, 64 * KB, 256 * KB):
            items.append(dict(op="gather_mix", tq=4, lens=[keys] * 32, impl="static", fp8=True, kt=kt,
                              case=f"u32_{keys // KB}k"))
    return items


def grid_fp8_tok():
    """j201: FP8 (TOK 64) is no faster than bf16, so decode_gather is not HBM-byte bound. TOK 128 FP8 (psum2) restores
    16 KiB per gather descriptor (a whole FP8 page) and halves the scale descriptors per key: ~2x if descriptor-rate
    bound, no change if TensorE-instruction bound (bf16 TOK 64: j182 / j194 / j178; FP8 TOK 64: j201)."""
    by = {it["case"]: it for it in grid_dyn(("static", "dyn")) if not it.get("check")}
    items = [dict(op="gather_mix", tq=4, lens=[100000, 0, 70000, 16385, 300, 30000], impl="static", fp8=True,
                  kt="psum2", TOK=128, check=True)]
    for case in ("c32_cp4", "c32_split", "c1_1024k", "c1_256k"):
        for impl in ("static", "dyn"):
            items.append(dict(by[case], impl=impl, fp8=True, kt="psum2", TOK=128, U=1))
    for keys in (64 * KB, 256 * KB):
        items.append(dict(op="gather_mix", tq=4, lens=[keys] * 32, impl="static", fp8=True, kt="psum2", TOK=128,
                          case=f"u32_{keys // KB}k"))
    return items


def grid_b1_edge():
    """j202 CP decode hang at position 128 (bf16 KV, v1cp-c32): the exact per-rank shapes of that step and the ones
    before it, one per core / process: Br 1, n 128 pages (pagesT [128, 1] / pagesR [2, 128]), H 4, lens 0 / 1 / 128."""
    b = dict(op="gather_mix", tq=4, check=True)
    return [dict(b, impl="static", lens=[1]), dict(b, impl="static", lens=[128]),
            dict(b, impl="dyn", lens=[1]), dict(b, impl="dyn", lens=[128]), dict(b, impl="dyn", lens=[0], smoke=True),
            dict(b, impl="static", lens=[0], smoke=True), dict(b, impl="dyn", lens=[129]),
            dict(b, impl="static", lens=[129])]


def grid_local_core():
    """attn_local vs attn_body's torch local decode attention core, alone in a region: C1 (B 1) / C32 (B 8 per group),
    tq 4, kvh 1, window 512 (lead's C1 item; full-model A/B: decode_bench job)."""
    return [dict(op="local_core", tq=4, B=B, impl=impl, check=True) for B in (1, 8) for impl in ("torch", "nki")]


def grid_mixrows():
    """j261: 16k-context rows decode wrongly in mixed batches (Br 32, cp_fixed_pages 2048, dyn). Br 32 at the fixed
    2048-page table, per-row check vs the torch reference, dyn and static (control)."""
    L1 = [4100, 300, 120, 0] + [0] * 28
    L2 = [300, 4100, 120, 250] + [0] * 4 + [4096, 77, 1, 0] + [0] * 20
    L3 = [4100, 4000, 3900, 300, 120, 50, 0, 0] * 4
    L4 = [129, 4100] + [0] * 30
    items = []
    for impl in ("dyn", "static"):
        for L in (L1, L2, L3, L4):
            items.append(dict(op="gather_mix", tq=4, lens=L, impl=impl, n_pages=2048, check=True))
        items.append(dict(op="gather_mix", tq=4, lens=L1, impl=impl, n_pages=128, check=True))  # small-table control
    return items


def grid_local_layers():
    """1 core: 8 chained local decode layers (attn_body, real dims) per region: torch vs fused (prep per layer, j309)
    vs fused with the prep hoisted vs fusedn (input norm in-kernel), B 1 / 8 (j309: fused only -2.2 ms per C1 step)."""
    return [dict(op="local_layers", tq=4, B=B, impl=impl, N=8) for B in (1, 8)
            for impl in ("torch", "fused", "fused_h", "fusedn")]


def grid_local_pad():
    """j315: the fused block is 0.38 ms per layer at B 1 but 0.13 ms for all 8 rows at B 8. B 1 padded to 2 / 4 / 8
    rows (MIN_B), and B 2 / 4 unpadded, fused_h; torch B 1 as the reference."""
    out = [dict(op="local_layers", tq=4, B=1, impl="torch", N=8)]
    out += [dict(op="local_layers", tq=4, B=1, impl="fused_h", N=8, min_b=m, case=f"b1_pad{m}") for m in (2, 4, 8)]
    out += [dict(op="local_layers", tq=4, B=b, impl="fused_h", N=8, case=f"b{b}") for b in (2, 4)]
    return out


def grid_local_prefill():
    """C32 prefill attribution (lead): one local layer's SP-piece prefill (attn_body, real dims, collectives stubbed,
    1 core) split into full / everything-but-the-core / the torch attention core, T 1024 (j296's piece) and 4096; the
    NKI candidates for comparison: prefill_attn (local, nkilib segmented cte, window 512) and the CP flat chunk at
    T 1024 x local keys 16k / 64k / 128k (j171 shapes)."""
    out = [dict(op="local_prefill", tq=4, T=T, part=p) for T in (1024, 4096) for p in ("full", "prepost", "core")]
    out += [dict(op="prefill_attn", B=1, T=T, ctx=300000 + T, tq=4, kind="local") for T in (1024, 4096)]
    return out


def grid_fp8kv():
    """j364: FP8 global KV on device, step by step (1 core): quantize + index_copy_ write, CPU-byte write, torch
    read-back, page_gather bytes, decode_gather on the FP8 pool."""
    return [dict(op="fp8kv", tq=4, check=True)]


def grid_fp8_cpdec():
    """C32 FP8 split decode +3 ms per global layer (j364 vs j372, ctx 8k / 131k, no split pages): the pieces that run
    on one core at the engine's shapes. decode_gather_dyn (cp_fixed_pages 2048, 32 rows, H 4, per-rank keys 2048 /
    32768 = ctx 8k / 131k over CP4) bf16 vs FP8 (psum2 / cast), and the KV write bf16 vs FP8 quantize + write."""
    out = []
    for keys in (2048, 32768):
        for fp8, kt in ((False, "psum2"), (True, "psum2"), (True, "cast")):
            out.append(dict(op="gather_mix", tq=4, lens=[keys] * 32, impl="dyn", n_pages=2048, fp8=fp8, kt=kt,
                            case=f"k{keys}_{'fp8_' + kt if fp8 else 'bf16'}"))
    out += [dict(op="cp_write", tq=4, kv=kv) for kv in ("bf16", "fp8")]
    return out


def grid_fp8_write():
    """j380: the FP8 KV write is 2.46 ms per global layer (bf16 0.018): quantize alone, the uint8 index_copy_, the
    bytes through a bf16 view, the NKI row scatter (page_scatter_kernel); FP8 variants checked byte-exact."""
    return [dict(op="cp_write", tq=4, kv=kv, check=kv != "bf16")
            for kv in ("bf16", "fp8_q", "fp8", "fp8_bfview", "fp8_nki")]


def grid_fp8_write2():
    """j386: the uint8 index_copy_ is the 2.44 ms; the NKI row scatter is 0.077 ms but its uint8 rows came back wrong
    (fp32 scales exact). Byte rows as int32 words through the same scatter; the pool held as float8_e4m3fn with
    index_copy_; the uint8 scatter again with diagnostics (where its rows landed)."""
    return [dict(op="cp_write", tq=4, kv=kv, check=True) for kv in ("fp8_pool32", "fp8_nki32", "fp8_pool8", "fp8_nki")]


# j383 (C32 FP8 service run): decode rows' contexts at 32 evenly spaced quantiles (p50 51k, p90 112k, max 900k)
J383_CTX = [107, 172, 268, 899, 3377, 18246, 24855, 30055, 34940, 36717, 37184, 42058, 45255, 48066, 50690, 51293,
            52712, 53795, 54089, 60773, 62821, 63157, 64763, 65522, 68640, 76799, 82953, 105501, 107807, 112555,
            118231, 175725]


def grid_split_gate():
    """Lowering kv_split_from (lead, 2026-12-05): a decode step with any row past the gate runs the split part too
    (cp_attn.decode_index). The kernel side per global layer at the engine's C32 shapes (32 rows, cp_fixed_pages 2048,
    FP8 psum2, dyn): "rep" = H 4 over min(ctx, gate) / 4 keys per rank, "spl" = H 8 (the pair's heads) over
    (ctx - gate) / 8. Gate 262144 = no split at this mix (today)."""
    out = []
    for gate in (262144, 131072, 65536, 32768):
        rep = [min(c, gate) // 4 for c in J383_CTX]
        spl = [max(0, c - gate) // 8 for c in J383_CTX]
        out.append(dict(op="gather_mix", tq=4, lens=rep, impl="dyn", n_pages=2048, fp8=True, kt="psum2",
                        case=f"g{gate // 1024}k_rep"))
        if any(spl):
            out.append(dict(op="gather_mix", tq=8, lens=spl, impl="dyn", n_pages=2048, fp8=True, kt="psum2",
                            case=f"g{gate // 1024}k_spl"))
    return out


# j382 (C32 BF16 service run): the median 14-row decode step's rows (group, context); max rows per group over all
# decode steps: 4 in 27 %, 5 in 57 %, 6 in 11 % (the C32 bucket pads every group to 8: Bt 32)
J382_ROWS = [(0, 21135), (0, 21838), (0, 28688), (0, 54128), (1, 11561), (1, 70178), (2, 33111), (2, 63914),
             (2, 64171), (2, 79447), (3, 43351), (3, 63801), (3, 72476), (3, 85856)]


def grid_row_bucket():
    """Lead (2026-12-05): C32 decode runs cp_attn on Bt 32 rows when ~14 are active. The global decode kernel per
    layer (dyn, cp_fixed_pages 2048, H 4, per-rank keys ctx / 4) on j382's median step at B 8 / 6 / 4 per group
    (Bt 32 / 24 / 16; padded rows 0 keys), bf16 and FP8."""
    out = []
    for fp8 in (False, True):
        for B in (8, 6, 4):
            lens = [0] * (4 * B)
            fill = [0] * 4
            for g_, c in J382_ROWS:
                lens[g_ * B + fill[g_]] = c // 4
                fill[g_] += 1
            out.append(dict(op="gather_mix", tq=4, lens=lens, impl="dyn", n_pages=2048, fp8=fp8, kt="psum2",
                            case=f"B{B}_{'fp8' if fp8 else 'bf16'}"))
    return out


def grid_shared():
    """attn (lead: batched C32 DSPARK, shared KV read): a verify step's global decode kernel per layer, 1 core, dyn,
    cp_fixed_pages 2048, H 4: G sequences x S = 4 verify pieces (row s sees base + s keys; per-rank keys = ctx / 4),
    each row re-reading the group's pages (S = 1, today) vs one gather per group (S = 4); bf16 + FP8; plus a check."""
    out = [dict(op="gather_mix", tq=4, lens=[5000 + s for s in range(4)] * 2 + [300 + s for s in range(4)] * 2,
                impl="dyn", n_pages=2048, grp=4, S=4, fp8=True, check=True, case="check_S4")]
    for G, ctx in ((16, 128 * KB), (8, 128 * KB), (16, 32 * KB), (8, 384 * KB)):
        lens = [ctx // 4 + s for _ in range(G) for s in range(4)]
        for fp8 in (True, False):
            for S in (1, 4):
                out.append(dict(op="gather_mix", tq=4, lens=lens, impl="dyn", n_pages=2048, grp=4, S=S, fp8=fp8,
                                case=f"G{G}_ctx{ctx // KB}k_S{S}_{'fp8' if fp8 else 'bf16'}"))
    return out


def grid_shared2():
    """attn: the merged loop (one fori_loop over all groups, no per-row loop setup) next to j420's shared read: verify
    steps (16 x 4 pieces at 128k, 8 x 4 at 384k) S 4 rows vs S 4 merged vs S 1 merged; plain C32 decode rows vs merged
    at j383's 32-row mix (gate 256k: H 4 over ctx / 4) and j382's 14-of-32-row step; FP8 (+ a merged device check)."""
    out = [dict(op="gather_mix", tq=4, lens=[5000 + s for s in range(4)] * 2 + [300 + s for s in range(4)] * 2,
                impl="dyn", n_pages=2048, grp=4, S=4, loop="merged", fp8=True, check=True, case="check_S4_merged")]
    for G, ctx in ((16, 128 * KB), (8, 384 * KB)):
        lens = [ctx // 4 + s for _ in range(G) for s in range(4)]
        for S, loop in ((4, "rows"), (4, "merged"), (1, "merged")):
            out.append(dict(op="gather_mix", tq=4, lens=lens, impl="dyn", n_pages=2048, grp=4, S=S, loop=loop,
                            fp8=True, case=f"G{G}_ctx{ctx // KB}k_S{S}_{loop}"))
    j382 = [0] * 32
    fill = [0] * 4
    for g_, c in J382_ROWS:
        j382[g_ * 8 + fill[g_]] = c // 4
        fill[g_] += 1
    for name, lens in (("j383_32rows", [c // 4 for c in J383_CTX]), ("j382_14of32", j382)):
        for loop in ("rows", "merged"):
            out.append(dict(op="gather_mix", tq=4, lens=lens, impl="dyn", n_pages=2048, fp8=True, loop=loop,
                            case=f"{name}_{loop}"))
    return out


def grid_shared3():
    """attn (engine2's check): cp_attn's shared part runs G = Bt / S + dp (S - 1) groups (room for plain rows): at Bt 64,
    S 4 that is 28 groups = 112 kernel rows. 16 verify blocks (128k, FP8) padded to 28 groups (12 all-zero groups) vs
    j420 / j421's 16 groups, rows and merged loops; plus a realistic 14-rows-per-group step (3 blocks + 2 plain rows in
    each of 4 groups = 20 runs in 28 groups)."""
    out = []
    blocks = [32 * KB + s for _ in range(16) for s in range(4)]
    for loop in ("rows", "merged"):
        out.append(dict(op="gather_mix", tq=4, lens=blocks + [0] * 48, impl="dyn", n_pages=2048, grp=4, S=4,
                        loop=loop, fp8=True, case=f"G28pad_16blocks_{loop}"))
    mix = []
    for g_ in range(4):
        for j in range(3):
            mix += [32 * KB + 997 * (3 * g_ + j) + s for s in range(4)]
        for j in range(2):
            mix += [20 * KB + 1500 * (2 * g_ + j)] + [0] * 3
    mix += [0] * (112 - len(mix))
    for loop in ("rows", "merged"):
        out.append(dict(op="gather_mix", tq=4, lens=mix, impl="dyn", n_pages=2048, grp=4, S=4, loop=loop, fp8=True,
                        case=f"G28_3blk2plain_{loop}"))
    plain = []  # the same step without sharing: 14 real rows per group padded to the 16-row bucket (Bt 64)
    for g_ in range(4):
        rows_ = [32 * KB + 997 * (3 * g_ + j) + s for j in range(3) for s in range(4)]
        rows_ += [20 * KB + 1500 * (2 * g_ + j) for j in range(2)]
        plain += rows_ + [0] * (16 - len(rows_))
    out.append(dict(op="gather_mix", tq=4, lens=plain, impl="dyn", n_pages=2048, fp8=True, case="Bt64_3blk2plain_S1"))
    return out


def grid_c1_bound():
    """attn (lead: C1 non-MoE breakdown): one local decode layer's floors at the real per-rank dims, 1 core. The
    attention weight stream (21 MB per layer: W_qkv + W_out) through TensorE for 8 chained layers at 8 rows (C1's
    attention launch) and 1 row, both matmul orientations, and as DMA only; next to today's fused block (nkilib
    attention_block_tkg, 8 chained layers, prep hoisted) and the NKI window-attention core."""
    out = [dict(op="gemv", tq=4, B=8, mode="xstat", check=True, case="gemv_check")]
    for B in (8, 1):
        for mode, dmo in (("xstat", False), ("wstat", False), ("xstat", True)):
            out.append(dict(op="gemv", tq=4, B=B, mode=mode, dma_only=dmo,
                            case=f"gemv_B{B}_{'dma' if dmo else mode}"))
    out.append(dict(op="gemv", tq=4, B=8, mode="xstat", nbuf=8, case="gemv_B8_xstat_nbuf8"))
    out += [dict(op="local_layers", tq=4, B=B, impl="fused_h", N=8, case=f"fused_B{B}") for B in (8, 1)]
    out.append(dict(op="local_core", tq=4, B=8, impl="nki", case="core_B8"))
    return out


def grid_c1_bound2():
    """attn: j457 put a bare bf16 GEMV of a C1 local layer's 21 MB at 0.14-0.17 ms per layer (1 core) - TensorE-bound
    (DMA alone 0.012), about today's fused block (0.132). The fp8 weight rate (fp8 x bf16 matmuls, half the bytes),
    both orientations, 8 and 1 rows; plus the moe-style weight stream (partition-major, 8 KiB HWDGE runs) in bf16."""
    out = [dict(op="gemv", tq=4, B=8, mode="xstat", fp8=True, check=True, case="fp8_check")]
    for B in (8, 1):
        for mode in ("xstat", "wstat"):
            out.append(dict(op="gemv", tq=4, B=B, mode=mode, fp8=True, nbuf=8, case=f"fp8_B{B}_{mode}"))
    out.append(dict(op="gemv", tq=4, B=8, mode="wstat", nbuf=8, case="bf16_B8_wstat_nbuf8"))
    out += [dict(op="cp_dec", tq=4, B=8, ctx=8192, stub=st, case=f"cp_dec_c1_8k_{st or 'full'}")
            for st in ("", "proj", "all")]
    out.append(dict(op="gather_mix", tq=4, lens=[2048], impl="dyn", n_pages=2048, case="c1_kernel_1row_2k"))
    out += [dict(op="local_layers", tq=4, B=8, impl="fused_h", N=8, kernel=True, fp8=f8,
                 case=f"fused_kernel_B8_{'fp8' if f8 else 'bf16'}") for f8 in (False, True)]
    out.append(dict(op="gemv_pm", tq=4, B=8, check=True, case="pm_check"))
    out += [dict(op="gemv_pm", tq=4, B=8, run_kb=rk, nbuf=nb, case=f"pm_B8_run{rk}_nbuf{nb}")
            for rk, nb in ((8, 4), (8, 8), (16, 4))]
    return out


def grid_c1_local_hw():
    """attn (lead: the C1 lever): nkilib's fused local block with moe's weight stream (fused_local_kernel_hw: HWDGE,
    Sync / Scalar alternating) vs the plain block, 8 chained layers per call at 8 rows (C1's launch; C32's 8-row
    bucket), plus the device equality checks at C1 (1 real row of 8) and C32 (8 real rows) shapes."""
    out = [dict(op="fused_hw_check", tq=4, B=8, real=1, case="eq_c1_B8_real1"),
           dict(op="fused_hw_check", tq=4, B=8, real=8, case="eq_c32_B8_real8")]
    out += [dict(op="local_layers", tq=4, B=8, impl="fused_h", N=8, kernel=True, hw=hw,
                 case=f"fused_kernel_B8_{'hw' if hw else 'plain'}") for hw in (False, True, False, True)]
    return out


def grid_c1_local_split():
    """attn: j489 - the nkilib block with its weight copies re-queued on HWDGE is no faster (1.18 vs 1.13 ms per 8
    layers). Where its 0.14 ms per layer goes: the block with skip_attention (projections, norms, RoPE, KV write) vs
    the full block, 8 chained layers at 8 rows; vs the pm-stream GEMV of the same projections (j467: 0.066)."""
    return [dict(op="local_layers", tq=4, B=8, impl="fused_h", N=8, kernel=True, skip_attn=sk,
                 case=f"fused_kernel_B8_{'skipattn' if sk else 'full'}") for sk in (False, True, False, True)] + \
        [dict(op="gemv_pm", tq=4, B=8, run_kb=8, nbuf=8, case="pm_B8_run8_nbuf8"),
         dict(op="gemv_pm", tq=4, B=8, run_kb=8, nbuf=8, dq=1, case="pm_B8_run8_nbuf8_dq1"),
         dict(op="gemv_pm", tq=4, B=8, run_kb=8, nbuf=4, case="pm_B8_run8_nbuf4"),
         dict(op="gemv_pm2", tq=4, B=8, nbuf=6, check=True, case="pm2_B8_nbuf6"),
         dict(op="gemv_pm2", tq=4, B=8, nbuf=4, case="pm2_B8_nbuf4"),
         dict(op="gemv_pm2", tq=4, B=1, nbuf=6, case="pm2_B1_nbuf6")]


def grid_c1_local_split2():
    """attn: j495 - nkilib's skip_attention path raises (nkilib 2.33 bug) and the LNC2-split GEMV cells did not run.
    The fused block's two projections alone through nkilib (qkv_tkg + output_projection_tkg, 8 chained layers) next
    to the full block, the unsplit pm-stream GEMV and the LNC2-split one (two calls per layer)."""
    return [dict(op="local_layers", tq=4, B=8, impl="fused_h", N=8, kernel=True, case="fused_kernel_B8_full"),
            dict(op="local_layers", tq=4, B=8, impl="fused_h", N=8, kernel=True, pm=True, case="fused_kernel_B8_pm"),
            dict(op="fused_hw_check", tq=4, B=8, real=1, pm=True, case="eq_pm_c1_B8_real1"),
            dict(op="fused_hw_check", tq=4, B=8, real=8, pm=True, case="eq_pm_c32_B8_real8"),
            dict(op="nk_proj", tq=4, B=8, case="nk_proj_B8"),
            dict(op="gemv_pm", tq=4, B=8, run_kb=8, nbuf=8, case="pm_B8"),
            dict(op="gemv_pm2", tq=4, B=8, nbuf=6, check=True, case="pm2_B8_nbuf6"),
            dict(op="gemv_pm2", tq=4, B=8, nbuf=4, case="pm2_B8_nbuf4"),
            dict(op="gemv_pm2", tq=4, B=1, nbuf=6, case="pm2_B1_nbuf6"),
            dict(op="nk_proj", tq=4, B=8, case="nk_proj_B8_again"),
            dict(op="local_layers", tq=4, B=8, impl="fused_h", N=8, kernel=True, case="fused_kernel_B8_full_again"),
            dict(op="local_layers", tq=4, B=8, impl="fused_h", N=8, kernel=True, pm=True,
                 case="fused_kernel_B8_pm_again")]


def grid_batch_inv():
    """attn (lead: dspark's FP8 batch-invariance finding): decode_gather_dyn FP8 / bf16 at B 1 vs the same row inside
    a 32-row batch, identical pages / scales / placement (n_pages 2048 as cp_fixed_pages), several target lengths and
    batch positions."""
    out = []
    for fp8 in (True, False):
        for tgt, pos in ((1300, 5), (40, 0), (5200, 31), (16500, 7), (129, 12)):
            out.append(dict(op="batch_inv", tq=4, fp8=fp8, tgt_len=tgt, pos=pos,
                            case=f"{'fp8' if fp8 else 'bf16'}_len{tgt}_pos{pos}"))
    return out


def grid_dyn_time():
    """The timing half of grid_dyn for one variant (ERGO_DYN_VARIANT = "host,hw" | "chip,hw" | "host,dflt")."""
    src, dge = os.environ.get("ERGO_DYN_VARIANT", "host,hw").split(",")
    return [dict(it, host=src == "host", dge=dge) for it in grid_dyn(("dyn",)) if not it.get("check")]


GRIDS = {"dyn": grid_dyn, "dyn_only": lambda: grid_dyn(("dyn",)), "dyn_probe": grid_dyn_probe,
         "dyn_time": grid_dyn_time, "dyn_bisect": grid_dyn_bisect, "dyn_u2": grid_dyn_u2, "fp8": grid_fp8, "fp8_probe": grid_fp8_probe, "fp8_tok": grid_fp8_tok, "b1_edge": grid_b1_edge, "local_core": grid_local_core, "mixrows": grid_mixrows, "local_layers": grid_local_layers, "local_prefill": grid_local_prefill, "fp8kv": grid_fp8kv, "fp8_cpdec": grid_fp8_cpdec, "fp8_write": grid_fp8_write, "fp8_write2": grid_fp8_write2, "split_gate": grid_split_gate, "row_bucket": grid_row_bucket, "shared": grid_shared, "shared2": grid_shared2, "shared3": grid_shared3, "c1_bound": grid_c1_bound, "c1_bound2": grid_c1_bound2, "c1_local_hw": grid_c1_local_hw, "c1_local_split": grid_c1_local_split, "c1_local_split2": grid_c1_local_split2, "batch_inv": grid_batch_inv,
         "gate_rows": lambda: grid_split_gate() + grid_row_bucket(), "local_pad": grid_local_pad, "decode_cp4": grid_decode_cp4, "prefill_c32": grid_prefill_c32, "mega_small_b": lambda: [dict(op="decode_mega", B=1, tq=8, ctx=16 * KB, check=True),
                                  dict(op="decode_mega", B=3, tq=8, ctx=20000, check=True),
                                  dict(op="decode_mega", B=1, tq=8, ctx=64 * KB),
                                  dict(op="decode_mega", B=1, tq=8, ctx=1024 * KB),
                                  dict(op="decode_mega", B=2, tq=8, ctx=256 * KB),
                                  dict(op="decode_global_v2", B=2, tq=8, ctx=256 * KB)],
         "mega": grid_mega, "v2parts": lambda: [dict(op=o, B=B, tq=8) for o in ("v2_head", "v2_tail", "v2_append") for B in (1, 8, 32, 64)],
         "cpf": grid_cpf, "hk2_cpu": lambda: _hk2("cpu", 5376, 16), "hk2_pre": lambda: _hk2("pre", 5376, 16),
         "hk2_pin": lambda: _hk2("pin", 5376, 16), "hk2_nb4": lambda: _hk2("nb4", 5376, 16),
         "hk2_pre_x4": lambda: _hk2("pre", 4 * 5376, 16),
         "hostkv_chip": lambda: [dict(op="host_kv", N=5376)],
         "hostkv_node": lambda: [dict(op="host_kv", N=5376, start_at=time.time() + 150, phase_s=25)
                                 for _ in range(16)],
         "hostkv_chip4": lambda: [dict(op="host_kv", N=5376, start_at=time.time() + 150, phase_s=25)],
         "hostkv": grid_hostkv, "kvp": grid_kvp, "round4": grid_round4, "small": grid_small, "round3": grid_round3, "v2": grid_v2, "long": grid_long, "long2": grid_long2, "dma": grid_dma, "first": grid_first, "second": grid_second, "loaded": grid_loaded, "ab": grid_ab,
         "smoke": lambda: [i for i in grid_first() if i.get("check")]}


def cost(it):
    """Rough relative cost (for dealing items: compile ~ constant, run ~ work)."""
    if it["op"] in ("prefill_cp", "prefill_cp_flat"):
        return 3 + it["T"] * (it["ctx"] / it["c"]) * it["tq"] / 2e11
    if it["op"] == "prefill_attn":
        return 3 + it["T"] * (it["ctx"] + it["T"]) * it["tq"] / 2e11
    if it["op"] == "decode" and it["kind"] == "global":
        return 2 + it["B"] * it["ctx"] / 4e6
    return 1


# ----------------------------------------------------------------------------------------------- child


def build(it):
    """Inputs on neuron:0 + the compiled region for one item -> (call, rec); `check` items are checked here."""
    import nki
    import torch
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import attn_decode as AD
    from merlin.serving.ergo.neuron.ops import attn_prefill as AP
    from merlin.serving.ergo.neuron.ops import attn_ref as R

    dev = rt.device(0)
    g = torch.Generator().manual_seed(0)
    rec = dict(it)
    op = it["op"]
    tq = it.get("tq", 8)
    W = None
    if op in ("decode", "decode_noattn", "decode_attnonly", "prefill_qkv", "o_proj", "decode_global_v2",
              "decode_global_v3", "v2_head", "v2_tail", "v2_append", "decode_mega"):
        W = R.shard_weights(*R.random_layer_weights(seed=0), R.NQ // tq, 0)

    def todev(d):
        return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}

    if op in ("decode", "decode_noattn"):
        B, local = it["B"], it["kind"] == "local"
        if local:
            n_pages = B * R.RING + 1
            table = torch.arange(B * R.RING, dtype=torch.int32).reshape(B, R.RING)
            pos = torch.tensor([it["ctx"] - 1 - 37 * b for b in range(B)])
            s_ctx = None
        else:
            s_ctx = it["ctx"]
            n = s_ctx // R.PAGE
            n_pages = min(B * n, POOL_CAP) + 1
            table = (torch.arange(B * n, dtype=torch.int32) % (n_pages - 1)).reshape(B, n)
            # near-full buckets: positions in the last 1/16 of the bucket, distinct per row
            pos = torch.tensor([s_ctx - 2 - (b * 97) % max(1, s_ctx // 16) for b in range(B)])
        K = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        V = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
        args = AD.decode_args(x, W, K.clone(), V.clone(), table, pos, local, s_ctx=s_ctx)
        var = it.get("variant")
        if var == "tout":
            kern = wrap_nki(nki.jit(AD.decode_kernel_local_tout))
        elif var == "tio":
            kern = wrap_nki(nki.jit(AD.decode_kernel_local_tio))
            args["X"] = x.reshape(B, 2, 128, R.H // 256).permute(2, 1, 3, 0).contiguous()
        else:
            kern = wrap_nki(nki.jit(AD.decode_kernel_noattn if op == "decode_noattn" else AD.kernel_for(local)))
        dargs = todev(args)
        fn = rt.compile(lambda **kw: kern[2](**kw))
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            Kr, Vr = K.clone(), V.clone()
            want = R.decode_step(x, W, Kr, Vr, table, pos, local)
            out = call()
            got = out[0].cpu().float().reshape(B, R.H)
            rec["check_rel_err"] = rt.rel_err(got, want)
            rec["check_k_slots_max_err"] = float((out[1].cpu().float() - Kr.float()).abs().max())
            # does the kernel write the pool passed in (in place) or only the returned tensor?
            rec["check_inplace"] = bool(torch.equal(dargs["K_cache"].cpu(), out[1].cpu()))
            rec["check_ok"] = rec["check_rel_err"] < 2e-2 and rec["check_k_slots_max_err"] < 0.07
    elif op == "prefill_attn":
        T, local, prior = it["T"], it["kind"] == "local", it["ctx"]
        s = prior
        a, lead, Tq = AP.chunk_geometry(s, T)
        n = -(-(a + Tq) // R.PAGE)
        n_pages = min(n, POOL_CAP) + 1
        table = (torch.arange(n, dtype=torch.int32) % (n_pages - 1))
        K = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        V = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        q = (torch.randn(tq, T, R.D, generator=g) * 3).to(torch.bfloat16)
        k = (torch.randn(T, R.D, generator=g) * 0.5).to(torch.bfloat16)
        v = (torch.randn(T, R.D, generator=g) * 0.5).to(torch.bfloat16)
        attn, write, lead = AP.prefill_args(q, k, v, table, s, local)
        if it.get("check"):  # the chunk's own K/V must be in the pages (pool not cycled at check sizes)
            assert n_pages > n
            R.write_kv(K, V, write["slots"].reshape(-1)[lead:lead + T].long(), k, v)
        kern = wrap_nki(nki.jit(AP.prefill_attn_kernel))
        dargs = todev(dict(q=attn["q"], k_cache=K.reshape(n_pages, 1, R.PAGE, R.D),
                           v_cache=V.reshape(n_pages, 1, R.PAGE, R.D), block_tables=attn["block_tables"],
                           prior_tokens=attn["prior_tokens"]))
        fn = rt.compile(lambda **kw: kern[2](**kw, tq=tq, local=local))
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            got = call().cpu().float().reshape(tq, -1, R.D)[:, lead:lead + T]
            pos = torch.arange(s, s + T)
            lo = max(0, s - R.WINDOW + 1) if local else 0
            kp = torch.arange(lo, s + T)
            kk, vv = R.read_kv(K, V, R.slots_of(table, kp, False))
            want = R.attend(q.float().transpose(0, 1), pos, kk, vv, kp, local).transpose(0, 1)
            rec["check_rel_err"] = rt.rel_err(got, want)
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "kv_write":
        T = it["T"]
        n_pages = T // R.PAGE + 8
        K = torch.zeros(n_pages, R.PAGE, R.D, dtype=torch.bfloat16)
        V = torch.zeros_like(K)
        k = torch.randn(T, R.D, generator=g).to(torch.bfloat16)
        v = torch.randn(T, R.D, generator=g).to(torch.bfloat16)
        perm = torch.randperm(n_pages, generator=g)[: T // R.PAGE]
        slots = (perm[torch.arange(T) // R.PAGE] * R.PAGE + torch.arange(T) % R.PAGE).to(torch.int32).reshape(T, 1)
        kern = wrap_nki(nki.jit(AP.kv_write_kernel))
        dargs = todev(dict(k=k, v=v, K_cache=K, V_cache=V, slots=slots))
        fn = rt.compile(lambda **kw: kern[2](**kw))
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            out = call()
            Ke = K.clone()
            Ke.view(-1, R.D)[slots.reshape(-1).long()] = k
            rec["check_ok"] = bool(torch.equal(out[0].cpu(), Ke))
            rec["check_inplace"] = bool(torch.equal(dargs["K_cache"].cpu(), Ke))
    elif op == "prefill_qkv":
        T, local = it["T"], it["kind"] == "local"
        x = torch.randn(T, R.H, generator=g).to(torch.bfloat16).to(dev)
        Wd = R.RankWeights(W.W_qkv.to(dev), W.W_out.to(dev), W.q_norm.to(dev), W.k_norm.to(dev), W.tq, W.kv_head)
        c, s_ = R.rope_cos_sin(torch.arange(100_000, 100_000 + T))
        c, s_ = c.to(dev), s_.to(dev)

        def f(x, c, s_):
            y = (x @ Wd.W_qkv).view(T, Wd.tq + 2, R.D)
            q, k, v = y[:, :Wd.tq].float(), y[:, Wd.tq].float(), y[:, Wd.tq + 1]
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + R.EPS) * Wd.q_norm
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + R.EPS) * Wd.k_norm
            q, k = R.rope_contig(q, c[:, None], s_[:, None]), R.rope_contig(k, c, s_)
            return q.to(torch.bfloat16).transpose(0, 1).contiguous(), k.to(torch.bfloat16), v

        fn = rt.compile(f)
        call = lambda: fn(x, c, s_)  # noqa: E731
    elif op == "cp_partial":
        from merlin.serving.ergo.neuron.ops import attn_cp as CP

        B, H, ctx, c = it["B"], tq, it["ctx"], it.get("c", 1)
        n_glob = -(-ctx // R.PAGE)
        n_loc = 16384 * -(-(-(-n_glob // c) * R.PAGE) // 16384) // R.PAGE
        n_pages = min(B * n_glob, POOL_CAP) + 1
        table = (torch.arange(B * n_glob, dtype=torch.int32) % (n_pages - 1)).reshape(B, n_glob)
        if it.get("check"):
            assert B * n_glob < POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:B * n_glob].reshape(B, n_glob).int()
        K = (torch.randn(n_pages, R.PAGE, R.D, generator=g)).to(torch.bfloat16)
        V = (torch.randn(n_pages, R.PAGE, R.D, generator=g)).to(torch.bfloat16)
        pos = torch.tensor([max(0, ctx - 1 - 211 * b) for b in range(B)])
        q = torch.randn(B, H, R.D, generator=g)
        qT = (q * R.SCALE).reshape(B * H, R.D).t().contiguous().to(torch.bfloat16)
        kern = wrap_nki(nki.jit(CP.decode_partial_kernel))
        fn = rt.compile(lambda **kw: kern[2](**kw))
        rank_args = []
        for r in range(c):
            lt = CP.local_table(table, r, c, n_loc)
            nloc = CP.n_local(pos, r, c)
            lt[torch.arange(n_loc)[None, :] * R.PAGE >= nloc[:, None]] = -1
            rank_args.append(todev(dict(qT=qT, v_zero=torch.zeros(B, 1, 1, R.D, dtype=torch.bfloat16), K_cache=K,
                                        V_cache=V, pages=lt, pos_ids=nloc.float().reshape(B, 1),
                                        active_mask=torch.zeros(1, B, H, 1, dtype=torch.uint8))))
        dargs = rank_args[0]
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            parts = []
            for ra in rank_args:
                o, m, l = fn(**ra)
                parts.append((o.cpu().float().reshape(B, H, R.D), m.cpu().reshape(B, H), l.cpu().reshape(B, H)))
            got = CP.merge(parts)
            want = []
            for b in range(B):
                kp = torch.arange(0, int(pos[b]) + 1)
                kk, vv = R.read_kv(K, V, R.slots_of(table[b], kp, False))
                want.append(R.attend(q[b:b + 1], pos[b:b + 1], kk, vv, kp, False)[0])
            rec["check_rel_err"] = rt.rel_err(got, torch.stack(want))
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "decode_attnonly":
        # the decode block without the output projection (W_out None -> attention output [B, tq, D, 1] in HBM)
        B, local = it["B"], it["kind"] == "local"
        if local:
            n_pages = B * R.RING + 1
            table = torch.arange(B * R.RING, dtype=torch.int32).reshape(B, R.RING)
            pos = torch.tensor([it["ctx"] - 1 - 37 * b for b in range(B)])
            s_ctx = None
        else:
            s_ctx = it["ctx"]
            n = s_ctx // R.PAGE
            n_pages = min(B * n, POOL_CAP) + 1
            table = (torch.arange(B * n, dtype=torch.int32) % (n_pages - 1)).reshape(B, n)
            pos = torch.tensor([s_ctx - 2 - (b * 97) % max(1, s_ctx // 16) for b in range(B)])
        K = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        V = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
        args = AD.decode_args(x, W, K, V, table, pos, local, s_ctx=s_ctx)
        del args["W_out"]
        kern = wrap_nki(nki.jit(AD.decode_kernel_local_noproj if local else AD.decode_kernel_global_noproj))
        dargs = todev(args)
        fn = rt.compile(lambda **kw: kern[2](**kw))
        call = lambda: fn(**dargs)  # noqa: E731
    elif op == "prefill_cp":
        from merlin.serving.ergo.neuron.ops import attn_prefill_cp as PC

        c, a, T = it["c"], it["ctx"], it["T"]
        npg = (a + T) // R.PAGE
        n_pages = min(npg, POOL_CAP) + 2
        if it.get("check"):
            assert npg + 2 <= POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:npg].int() + 1
        else:
            table = torch.arange(npg, dtype=torch.int32) % (n_pages - 1) + 1
        K = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        V = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        q = torch.randn(tq, T, R.D, generator=g).to(torch.bfloat16)
        kern = wrap_nki(nki.jit(PC.prefill_cp_partial_kernel))
        fn = rt.compile(lambda **kw: kern[2](**kw, c=c))
        Kd = todev(dict(k=K.reshape(n_pages, 1, R.PAGE, R.D), v=V.reshape(n_pages, 1, R.PAGE, R.D)))
        rargs = []
        for r in range(c if it.get("check") else 1):
            lt, pt, qo, rk = PC.rank_args(table, a, T, r, c)
            rargs.append(todev(dict(q=q, k_cache=K.reshape(n_pages, 1, R.PAGE, R.D),
                                    v_cache=V.reshape(n_pages, 1, R.PAGE, R.D), local_table=lt, prior_tokens=pt,
                                    q_offset=qo, rank=rk)))
        dargs = rargs[0]
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            parts = [tuple(t.cpu() for t in fn(**ra)) for ra in rargs]
            got = PC.merge(parts)
            kp = torch.arange(a + T)
            kk, vv = R.read_kv(K, V, R.slots_of(table, kp, False))
            want = R.attend(q.float().transpose(0, 1), torch.arange(a, a + T), kk, vv, kp, False).transpose(0, 1)
            rec["check_rel_err"] = rt.rel_err(got, want)
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "decode_mega":
        from merlin.serving.ergo.neuron.ops import attn_decode_mega as MG

        B, ctx = it["B"], it["ctx"]
        n = -(-ctx // 16384) * 128
        n_pages = min(B * n, POOL_CAP) + 1
        if it.get("check"):
            assert B * n < POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:B * n].reshape(B, n).int()
        else:
            table = (torch.arange(B * n, dtype=torch.int32) % (n_pages - 1)).reshape(B, n)
        K = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        V = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        pos = torch.tensor([ctx - 2 - (b * 97) % max(1, ctx // 16) for b in range(B)])
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
        args = MG.mega_args(x, W, K.clone(), V.clone(), table, pos, n)
        kern = wrap_nki(nki.jit(MG.global_decode_mega_kernel))
        dargs = todev(args)
        fn = rt.compile(lambda **kw: kern[2](**kw))
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            Kr, Vr = K.clone(), V.clone()
            want = R.decode_step(x, W, Kr, Vr, table, pos, False)
            out = call()
            rec["check_rel_err"] = rt.rel_err(out[0].cpu().float(), want)
            rec["check_k_err"] = float((out[1].cpu().float() - Kr.float()).abs().max())
            rec["check_ok"] = rec["check_rel_err"] < 2e-2 and rec["check_k_err"] < 0.07
    elif op in ("v2_head", "v2_tail", "v2_append"):
        # pieces of attn_decode_long.global_decode_layer, each in its own region, to attribute its ~0.1-0.3 ms over the
        # bare decode_gather kernel
        from merlin.serving.ergo.neuron.ops import attn_cp as CP
        from merlin.serving.ergo.neuron.ops import attn_prefill as AP

        B = it["B"]
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
        Wd = {k: v.to(dev) for k, v in dict(W_qkv=W.W_qkv, q_norm=W.q_norm.to(torch.bfloat16),
                                            k_norm=W.k_norm.to(torch.bfloat16), W_out=W.W_out).items()}
        if op == "v2_head":
            def f(x):
                y = (x @ Wd["W_qkv"]).view(B, tq + 2, R.D).float()
                q, k, v = y[:, :tq], y[:, tq], y[:, tq + 1]
                q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + R.EPS) * Wd["q_norm"]
                k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + R.EPS) * Wd["k_norm"]
                kp = torch.zeros(R.PAGE, R.D, dtype=torch.bfloat16, device=x.device)
                kp[:B] = k.to(torch.bfloat16)
                vp = torch.zeros(R.PAGE, R.D, dtype=torch.bfloat16, device=x.device)
                vp[:B] = v.to(torch.bfloat16)
                qT = (q * R.SCALE).reshape(B * tq, R.D).t().contiguous().to(torch.bfloat16)
                return qT, kp, vp
            fn = rt.compile(f)
            xd = x.to(dev)
            call = lambda: fn(xd)  # noqa: E731
        elif op == "v2_append":
            kw = wrap_nki(nki.jit(AP.kv_write_kernel))
            K = torch.zeros(4 * B + 8, R.PAGE, R.D, dtype=torch.bfloat16)
            slots = torch.full((R.PAGE, 1), -1, dtype=torch.int32)
            slots[:B, 0] = torch.arange(B, dtype=torch.int32) * R.PAGE * 2
            dargs = todev(dict(k=torch.randn(R.PAGE, R.D).to(torch.bfloat16), v=torch.randn(R.PAGE, R.D).to(torch.bfloat16),
                               K_cache=K, V_cache=K.clone(), slots=slots))
            fn = rt.compile(lambda **kw_: kw[2](**kw_))
            call = lambda: fn(**dargs)  # noqa: E731
        else:
            o = torch.randn(2, B, tq, R.D, generator=g)
            m = torch.randn(2, B * tq, generator=g)
            l_ = torch.rand(2 * B * tq, 1, generator=g) + 1

            def f(o, m, l_):
                parts = [(o[p], m[p].reshape(B, tq), l_.reshape(2, B, tq)[p]) for p in range(2)]
                att = CP.merge(parts)
                return att.reshape(B, tq * R.D).to(torch.bfloat16) @ Wd["W_out"]
            fn = rt.compile(f)
            od, md, ld = o.to(dev), m.to(dev), l_.to(dev)
            call = lambda: fn(od, md, ld)  # noqa: E731
    elif op == "prefill_cp_flat":
        from merlin.serving.ergo.neuron.ops import attn_prefill_cp as PC
        from merlin.serving.ergo.neuron.ops import kv_pages as KP

        c, a, T = it["c"], it["ctx"], it["T"]
        npg = (a + T) // R.PAGE
        n_pages = min(npg, POOL_CAP) + 2
        if it.get("check"):
            assert npg + 2 <= POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:npg].int() + 1
        else:
            table = torch.arange(npg, dtype=torch.int32) % (n_pages - 1) + 1
        K = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        V = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        q = torch.randn(tq, T, R.D, generator=g).to(torch.bfloat16)
        qs = (q.float() * R.SCALE).to(torch.bfloat16)
        gk = wrap_nki(nki.jit(KP.page_gather_kernel))
        ak = wrap_nki(nki.jit(PC.prefill_cp_flat_kernel))

        def region(qs, K, V, pages, bmin, bmax):
            L = pages.shape[0] * R.PAGE
            kf = gk[2](K, pages).reshape(1, L, R.D)
            vf = gk[2](V, pages).reshape(1, L, R.D)
            return ak[2](qs, kf, vf, bmin, bmax)

        fn = rt.compile(region)
        rargs = []
        for r in range(c if it.get("check") else 1):
            pages, bmin, bmax, L = PC.flat_rank_args(table, a, T, tq, r, c)
            rargs.append(todev(dict(qs=qs, K=K, V=V, pages=pages.reshape(-1, 1), bmin=bmin, bmax=bmax)))
        dargs = rargs[0]
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            parts = [tuple(t.cpu() for t in fn(**ra)) for ra in rargs]
            got = PC.merge_flat(parts, T)
            kp = torch.arange(a + T)
            kk, vv = R.read_kv(K, V, R.slots_of(table, kp, False))
            want = R.attend(q.float().transpose(0, 1), torch.arange(a, a + T), kk, vv, kp, False).transpose(0, 1)
            rec["check_rel_err"] = rt.rel_err(got, want)
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "decode_global_v3":
        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
        from merlin.serving.ergo.neuron.ops import attn_prefill as AP

        B, ctx = it["B"], it["ctx"]
        n = -(-ctx // 16384) * 128
        n_pages = min(B * n, POOL_CAP) + 1
        if it.get("check"):
            assert B * n < POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:B * n].reshape(B, n).int()
        else:
            table = (torch.arange(B * n, dtype=torch.int32) % (n_pages - 1)).reshape(B, n)
        K = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        V = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        pos = torch.tensor([ctx - 2 - (b * 97) % max(1, ctx // 16) for b in range(B)])
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
        da = AD.decode_args(x, W, K, V, table, pos, False, s_ctx=n * R.PAGE)
        ga = DL.gather_args(torch.zeros(B, tq, R.D), K, V, table, pos + 1, n)
        slots = torch.full((R.PAGE, 1), -1, dtype=torch.int32)
        slots[:B] = da["slots"]
        kernels = {"qkv": wrap_nki(nki.jit(AD.decode_qkv_kernel_global)),
                   "kv_write": wrap_nki(nki.jit(AP.kv_write_kernel)),
                   "gather": wrap_nki(nki.jit(DL.decode_gather_kernel))}
        dargs = todev(dict(x=x, W_qkv=W.W_qkv, q_norm=da["q_norm"], k_norm=da["k_norm"], W_out=W.W_out, K=K.clone(),
                           V=V.clone(), pages=da["pages"], active_mask=da["active_mask"], pos_ids=da["pos_ids"],
                           slots_b=da["slots"], pagesT=ga["pagesT"], lens=ga["lens"], slots=slots))
        fn = rt.compile(lambda **kw: DL.global_decode_layer_v3(kernels, **kw))
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            Kr, Vr = K.clone(), V.clone()
            want = R.decode_step(x, W, Kr, Vr, table, pos, False)
            rec["check_rel_err"] = rt.rel_err(call()[0].cpu().float(), want)
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "decode_global_v2":
        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

        B, ctx = it["B"], it["ctx"]
        n = -(-ctx // 16384) * 128
        n_pages = min(B * n, POOL_CAP) + 1
        if it.get("check"):
            assert B * n < POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:B * n].reshape(B, n).int()
        else:
            table = (torch.arange(B * n, dtype=torch.int32) % (n_pages - 1)).reshape(B, n)
        K = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        V = (torch.randn(n_pages, R.PAGE, R.D, generator=g) * 0.5).to(torch.bfloat16)
        pos = torch.tensor([ctx - 2 - (b * 97) % max(1, ctx // 16) for b in range(B)])
        x = torch.randn(B, R.H, generator=g).to(torch.bfloat16)
        lens = pos + 1
        ga = DL.gather_args(torch.zeros(B, tq, R.D), K, V, table, lens, n)
        slots = torch.full((R.PAGE, 1), -1, dtype=torch.int32)
        slots[:B, 0] = torch.stack([R.slots_of(table[b], pos[b:b + 1], False)[0] for b in range(B)]).int()
        from merlin.serving.ergo.neuron.ops import attn_prefill as AP

        kernels = {"kv_write": wrap_nki(nki.jit(AP.kv_write_kernel)), "gather": wrap_nki(nki.jit(DL.decode_gather_kernel))}
        dargs = todev(dict(x=x, W_qkv=W.W_qkv, q_norm=W.q_norm, k_norm=W.k_norm, W_out=W.W_out, K=K.clone(),
                           V=V.clone(), pagesT=ga["pagesT"], lens=ga["lens"], slots=slots))
        fn = rt.compile(lambda **kw: DL.global_decode_layer(kernels, **kw))
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("check"):
            Kr, Vr = K.clone(), V.clone()
            want = R.decode_step(x, W, Kr, Vr, table, pos, False)
            out = call()
            rec["check_rel_err"] = rt.rel_err(out[0].cpu().float(), want)
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op in ("decode_gather", "decode_long"):
        from merlin.serving.ergo.neuron.ops import attn_cp as CP
        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

        B, H, ctx = it["B"], tq, it["ctx"]
        n = -(-ctx // 16384) * 128
        n_pages = min(B * n, POOL_CAP) + 1
        if it.get("check"):
            assert B * n < POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:B * n].reshape(B, n).int()
        else:
            table = (torch.arange(B * n, dtype=torch.int32) % (n_pages - 1)).reshape(B, n)
        K = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        V = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        lens = torch.tensor([max(1, ctx - 211 * b) for b in range(B)])
        q = torch.randn(B, H, R.D, generator=g) * 2
        if op == "decode_gather":
            args = DL.gather_args(q, K, V, table, lens, n)
            kern = wrap_nki(nki.jit(DL.decode_gather_kernel))
        else:
            args = DL.kernel_args(q, DL.transpose_pool(K), V, table, lens, n)
            kern = wrap_nki(nki.jit(DL.decode_long_kernel))
        dargs = todev(args)
        fn = rt.compile(lambda **kw: kern[2](**kw))
        call = lambda: fn(**dargs)  # noqa: E731
        if it.get("smoke"):  # bisect stage: only "does it finish"
            rt.wait(call())
            rec["check_ok"] = True
        elif it.get("check"):
            o, m, l = call()
            got = CP.merge(DL.unpack(o.cpu(), m.cpu(), l.cpu(), B, H))
            want = []
            for b in range(B):
                kp = torch.arange(int(lens[b]))
                kk, vv = R.read_kv(K, V, R.slots_of(table[b], kp, False))
                want.append(R.attend(q[b:b + 1], kp[-1:], kk, vv, kp, False)[0])
            rec["check_rel_err"] = rt.rel_err(got, torch.stack(want))
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
        rec["kv_MB"] = float(lens.sum()) * 512 / 1e6
    elif op == "host_kv2":
        # host KV tier, copy-mechanism variants (synchronised start like host_kv). d2h variants:
        #   cpu   tensor.cpu() (fresh host allocation every copy)
        #   pre   _nrt_copy_neuron_to_cpu_tensor into a preallocated, pre-touched host buffer
        #   pin   the same into torch.empty(pin_memory=True) (if the runtime supports pinned host memory)
        #   nb4   pre, 4 chunks issued non_blocking, then one synchronize
        # h2d: to (tensor.to(device)) vs pre (_nrt_copy_cpu_to_neuron_tensor into a preallocated device tensor)
        import statistics

        import libtorch_neuronx_lite._compiler._C as _C

        from merlin.serving.ergo.neuron.ops import kv_pages as KP

        N, var = it["N"], it["var"]
        n_pages = N + 64
        pool = torch.zeros(n_pages, R.PAGE, R.D, dtype=torch.bfloat16).to(dev)
        ids = torch.randperm(n_pages, generator=g)[:N].int().reshape(N, 1).to(dev)
        gk = wrap_nki(nki.jit(KP.page_gather_kernel))
        fg = rt.compile(lambda pool, ids: gk[2](pool, ids))
        buf = fg(pool, ids)
        rt.wait(buf)
        rec["pinned"] = False
        host = None
        if var == "pin":
            try:
                host = torch.empty(N, R.PAGE, R.D, dtype=torch.bfloat16, pin_memory=True)
                rec["pinned"] = True
            except Exception as e:  # noqa: BLE001
                rec["pin_err"] = str(e)[-200:]
        if host is None:
            host = torch.empty(N, R.PAGE, R.D, dtype=torch.bfloat16)
        host.zero_()  # touch every page once (no page faults inside the timed copies)
        dbuf = torch.empty(N, R.PAGE, R.D, dtype=torch.bfloat16, device=dev)

        def d2h():
            if var == "cpu":
                return buf.cpu()
            if var == "nb4":
                q = N // 4
                for c in range(4):
                    _C._nrt_copy_neuron_to_cpu_tensor(buf[c * q:(c + 1) * q], host[c * q:(c + 1) * q],
                                                      non_blocking=True)
                torch.neuron.synchronize()
                return host
            _C._nrt_copy_neuron_to_cpu_tensor(buf, host, non_blocking=False)
            return host

        def h2d():
            if var == "cpu":
                d = host.to(dev)
                rt.wait(d)
                return d
            _C._nrt_copy_cpu_to_neuron_tensor(host, dbuf, non_blocking=False)
            rt.wait(dbuf)
            return dbuf

        d2h()
        h2d()
        reps = it.get("reps", 5)
        start_at = it.get("start_at")
        if start_at:
            while time.time() < start_at:
                time.sleep(0.01)
        t = {"d2h": [], "h2d": []}
        rec["d2h_t0"] = time.time()
        for _ in range(reps):
            t0 = time.perf_counter()
            d2h()
            t["d2h"].append((time.perf_counter() - t0) * 1e3)
        rec["d2h_t1"] = time.time()
        if start_at:
            while time.time() < start_at + it.get("phase_s", 25):
                time.sleep(0.01)
        rec["h2d_t0"] = time.time()
        for _ in range(reps):
            t0 = time.perf_counter()
            h2d()
            t["h2d"].append((time.perf_counter() - t0) * 1e3)
        rec["h2d_t1"] = time.time()
        rec["GB"] = N * 32768 / 1e9
        rec["reps"] = reps
        for k, v in t.items():
            rec[f"{k}_ms"] = statistics.median(v)
        if var != "cpu":  # correctness of the raw copies
            ref = buf.cpu()
            rec["copy_exact"] = bool(torch.equal(host, ref))
        rec["device_ms"] = rec["d2h_ms"]
        return None, rec
    elif op == "host_kv":
        # host KV tier: N pages (32 KiB each, one layer x one KV head) device -> host (page_gather_kernel + copy to
        # host) and host -> device (copy to device + page_scatter_kernel); wall clock, synced, median of reps
        import statistics

        from merlin.serving.ergo.neuron.ops import kv_pages as KP

        N = it["N"]
        n_pages = N + 64
        pool = torch.zeros(n_pages, R.PAGE, R.D, dtype=torch.bfloat16).to(dev)
        ids = torch.randperm(n_pages, generator=g)[:N].int().reshape(N, 1).to(dev)
        gk = wrap_nki(nki.jit(KP.page_gather_kernel))
        sk = wrap_nki(nki.jit(KP.page_scatter_kernel))
        fg = rt.compile(lambda pool, ids: gk[2](pool, ids))
        fs = rt.compile(lambda pool, ids, data: sk[2](pool, ids, data))
        host = torch.randn(N, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        try:
            host_p = host.pin_memory()
        except Exception:  # noqa: BLE001
            host_p = host
        rt.wait(fg(pool, ids))
        rt.wait(fs(pool, ids, host_p.to(dev)))
        reps = it.get("reps", 5)
        t = {"gather": [], "d2h": [], "h2d": [], "scatter": []}
        start_at = it.get("start_at")
        if start_at:  # all workers start the timed loops at the same wall-clock instant
            while time.time() < start_at:
                time.sleep(0.01)
        rec["d2h_t0"] = time.time()
        for _ in range(reps):  # device -> host loop
            t0 = time.perf_counter()
            buf = fg(pool, ids)
            rt.wait(buf)
            t1 = time.perf_counter()
            buf.cpu()
            t2 = time.perf_counter()
            t["gather"].append((t1 - t0) * 1e3)
            t["d2h"].append((t2 - t1) * 1e3)
        rec["d2h_t1"] = time.time()
        if start_at:
            while time.time() < start_at + it.get("phase_s", 20):
                time.sleep(0.01)
        rec["h2d_t0"] = time.time()
        for _ in range(reps):  # host -> device loop
            t2 = time.perf_counter()
            d = host_p.to(dev)
            rt.wait(d)
            t3 = time.perf_counter()
            rt.wait(fs(pool, ids, d))
            t4 = time.perf_counter()
            t["h2d"].append((t3 - t2) * 1e3)
            t["scatter"].append((t4 - t3) * 1e3)
        rec["h2d_t1"] = time.time()
        rec["reps"] = reps
        GB = N * 32768 / 1e9
        for k, v in t.items():
            rec[f"{k}_ms"] = statistics.median(v)
        rec["GB"] = GB
        rec["d2h_GBps"] = GB / ((rec["gather_ms"] + rec["d2h_ms"]) / 1e3)
        rec["h2d_GBps"] = GB / ((rec["h2d_ms"] + rec["scatter_ms"]) / 1e3)
        rec["copy_only_d2h_GBps"] = GB / (rec["d2h_ms"] / 1e3)
        rec["copy_only_h2d_GBps"] = GB / (rec["h2d_ms"] / 1e3)
        rec["pinned"] = host_p is not host
        rec["device_ms"] = rec["gather_ms"] + rec["d2h_ms"]
        return None, rec
    elif op == "gather_mix":
        # decode_gather (static: every row runs the bucket's folds) vs decode_gather_dyn (runtime per-row folds)
        # over rows of given per-rank key counts (0 = a padded row)
        from merlin.serving.ergo.neuron.ops import attn_cp as CP
        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

        lens = torch.tensor(it["lens"])
        B, H = len(it["lens"]), tq
        n = it.get("n_pages") or max(128, -(-int(lens.max()) // 16384) * 128)
        n_pages = min(B * n, POOL_CAP) + 1
        grp = it.get("grp", 1)  # rows sharing one page table (a DSPARK verify block's pieces); kernel S = it["S"]
        if it.get("n_pages") and grp > 1:  # one table per group of grp rows (its longest row's pages)
            G_ = B // grp
            need = [-(-max(int(x) for x in it["lens"][j * grp:(j + 1) * grp]) // R.PAGE) for j in range(G_)]
            assert sum(need) < POOL_CAP
            n_pages = min(max(sum(need) + 8, 256), POOL_CAP) + 1
            perm = torch.randperm(n_pages - 1, generator=g)
            table = torch.full((G_, n), -1, dtype=torch.int32)
            o = 0
            for j, k in enumerate(need):
                table[j, :k] = perm[o:o + k].int()
                o += k
            if it.get("S", 1) == 1:
                table = table.repeat_interleave(grp, 0)
        elif it.get("n_pages"):  # fixed table width (engine cp_fixed_pages): only each row's own pages are real
            need = [-(-int(L) // R.PAGE) for L in it["lens"]]
            assert sum(need) < POOL_CAP
            n_pages = min(max(sum(need) + 8, 256), POOL_CAP) + 1
            perm = torch.randperm(n_pages - 1, generator=g)
            table = torch.full((B, n), -1, dtype=torch.int32)
            o = 0
            for b, k in enumerate(need):
                table[b, :k] = perm[o:o + k].int()
                o += k
        elif it.get("check"):
            assert B * n < POOL_CAP
            table = torch.randperm(n_pages - 1, generator=g)[:B * n].reshape(B, n).int()
        else:
            table = (torch.arange(B * n, dtype=torch.int32) % (n_pages - 1)).reshape(B, n)
        K = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        V = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        q = torch.randn(B, H, R.D, generator=g) * 2
        Kref, Vref, sc = K, V, {}
        if it.get("fp8"):  # FP8 global KV: E4M3 pages + per-token fp32 scales (docs/INTERFACES.md "FP8 global KV")
            K8, Ks = R.kv_quant(K)
            V8, Vs = R.kv_quant(V)
            Kref, Vref = R.kv_dequant(K8, Ks), R.kv_dequant(V8, Vs)
            K, V, sc = K8, V8, dict(Ks=Ks, Vs=Vs)
        if it["impl"] == "dyn" and (it.get("S", 1) > 1 or it.get("loop", "rows") != "rows"):  # shared read /
            #   merged loop (attn): S rows per gather, one loop over all groups
            args = DL.gather_args_dyn(q, K, V, table, lens, n, S=it.get("S", 1), **sc)
            args["S"] = it.get("S", 1)
            args["loop"] = it.get("loop", "rows")
            args["kt"] = it.get("kt", "psum2")
            args["TOK"] = it.get("TOK", min(64, 512 // (args["S"] * H)))
            kern = wrap_nki(nki.jit(DL.decode_gather_dyn_kernel))
        elif it["impl"] == "dyn":
            args = DL.gather_args_dyn(q, K, V, table, lens, n, host_trips=it.get("host", False), **sc)
            args["row_dge"] = it.get("dge", "hw")
            args["stage"] = it.get("stage", "full")
            args["reg_per_row"] = it.get("rpr", False)
            args["U"] = it.get("U", 1)
            args["kt"] = it.get("kt", "psum2")
            args["TOK"] = it.get("TOK", 64)
            kern = wrap_nki(nki.jit(DL.decode_gather_dyn_kernel))
        else:
            args = DL.gather_args(q, K, V, table, lens, n, **sc)
            args["kt"] = it.get("kt", "psum2")
            args["TOK"] = it.get("TOK", 64)
            kern = wrap_nki(nki.jit(DL.decode_gather_kernel))
        dargs = todev(args)
        fn = rt.compile(lambda **kw: kern[2](**kw))
        call = lambda: fn(**dargs)  # noqa: E731
        rec["row_keys_M"] = float(lens.sum()) / 1e6
        rec["bucket_keys_M"] = B * n * R.PAGE / 1e6
        if it.get("smoke"):  # bisect stage: only "does it finish"
            rt.wait(call())
            rec["check_ok"] = True
        elif it.get("check"):
            o, m, l = call()
            got = CP.merge(DL.unpack(o.cpu(), m.cpu(), l.cpu(), B, H))
            want = []
            for b in range(B):
                L = int(lens[b])
                if L == 0:
                    want.append(torch.zeros(H, R.D))
                    continue
                kp = torch.arange(L)
                kk, vv = R.read_kv(Kref, Vref, R.slots_of(table[b // it.get("S", 1)], kp, False))
                want.append(R.attend(q[b:b + 1], kp[-1:], kk, vv, kp, False)[0])
            got = torch.nan_to_num(got)
            rec["row_rel_err"] = [round(rt.rel_err(got[b], want[b]), 5) if int(lens[b]) > 0 else
                                  round(float(got[b].abs().max()), 5) for b in range(B)]
            rec["check_rel_err"] = rt.rel_err(got, torch.stack(want))
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "local_core":
        # local decode attention core at the engine's shapes: attn_body's torch formula vs attn_local's NKI kernel,
        # each alone in a compiled region (window 512 = KEY_BLOCK slots, pool = 128 local pages per rank)
        from merlin.serving.ergo.neuron.ops import attn_local as AL
        B, kvh, S, nsl = it["B"], it.get("kvh", 1), 512, 128 * R.PAGE
        Kp = torch.randn(nsl, kvh, R.D, generator=g).to(torch.bfloat16)
        Vp = torch.randn(nsl, kvh, R.D, generator=g).to(torch.bfloat16)
        q = torch.randn(B, tq, R.D, generator=g)
        qp = [5000 + 300 * b for b in range(B)]
        sr = torch.stack([torch.randperm(nsl - 1, generator=g)[:S] for _ in range(B)])
        kp = torch.stack([torch.arange(p - S + 1, p + 1) for p in qp])
        qpos = torch.tensor(qp).reshape(B, 1)
        d = todev(dict(q=q, Kp=Kp, Vp=Vp, sr=sr, kp=kp, qpos=qpos))
        scale = R.SCALE
        if it["impl"] == "nki":
            fn = rt.compile(lambda q, Kp, Vp, sr, kp, qpos: AL.local_decode_attn(q, Kp, Vp, sr, kp, qpos, scale))
        else:
            fn = rt.compile(lambda q, Kp, Vp, sr, kp, qpos: AL._torch_ref(q, Kp, Vp, sr, kp, qpos, scale))
        call = lambda: fn(**d)  # noqa: E731
        if it.get("check"):
            want = AL._torch_ref(q, Kp, Vp, sr, kp, qpos, scale)
            rec["check_rel_err"] = rt.rel_err(call().cpu().float().reshape(want.shape), want)
            rec["check_ok"] = rec["check_rel_err"] < 1e-3
    elif op == "local_layers":
        # N chained local decode layers through neuron_ops.attn_body at the real per-rank dims (H 8192, tq 4, kvh 1,
        # window 512, 128 local pages), one region, all-reduce stubbed: torch vs local_attn fused (prep per layer, as
        # j309) vs fused with the prep hoisted (block_body) vs fusedn (input norm in-kernel)
        from merlin.serving.ergo.neuron.engine import neuron_ops as NO
        from merlin.serving.ergo.neuron.ops import attn_local as AL
        from merlin.serving.ergo.reference.ops import rope_cos_sin
        B, N, impl = it["B"], it.get("N", 8), it["impl"]
        Hd, D, npg = 8192, 128, 128
        nsl = npg * R.PAGE
        x = torch.randn(B, Hd, generator=g)
        Ls = []
        for _ in range(N):
            wq = (torch.randn((tq + 2) * D, Hd, generator=g) / Hd ** 0.5).to(torch.bfloat16)
            Ls.append(dict(wqkv=wq.t().contiguous() if impl != "torch" else wq,
                           wo_T=(torch.randn(tq * D, Hd, generator=g) / (tq * D) ** 0.5).to(torch.bfloat16),
                           wn=1 + 0.1 * torch.randn(Hd, generator=g), qn=1 + 0.1 * torch.randn(D, generator=g),
                           kn=1 + 0.1 * torch.randn(D, generator=g),
                           K=(torch.randn(nsl, 1, D, generator=g) * 0.5).to(torch.bfloat16),
                           V=torch.randn(nsl, 1, D, generator=g).to(torch.bfloat16)))
        qp = [5000 + 37 * b for b in range(B)]
        S = 512
        sr = torch.zeros(B, S, dtype=torch.long)
        kp = torch.full((B, S), 1 << 30, dtype=torch.long)
        sw = torch.zeros(B, dtype=torch.long)
        for b, p in enumerate(qp):
            lp = torch.randperm(npg - 1, generator=g)[:8]
            base = max(0, p - 511) // 128
            kpos = torch.arange(max(0, p - 511), p + 1)
            sr[b, :len(kpos)] = lp[kpos // 128 - base] * 128 + kpos % 128
            kp[b, :len(kpos)] = kpos
            sw[b] = lp[p // 128 - base] * 128 + p % 128
        qpos = torch.tensor(qp).reshape(B, 1)
        cos, sin = rope_cos_sin(qpos.reshape(-1), D, 1e6)
        rows = torch.arange(B)
        dv = todev(dict(x=x, rows=rows, cos=cos, sin=sin, qpos=qpos, sw=sw, sr=sr, kp=kp))
        Ld = [todev(L) for L in Ls]
        a_out = torch.zeros(B + 1, Hd).to(dev)
        AL.MIN_B = it.get("min_b", 1)  # fused: pad the launch to this many rows
        li = "torch" if impl == "torch" else ("fusedn" if impl == "fusedn" else "fused")
        hoist = impl in ("fused_h", "fusedn")

        def region(x, rows, cos, sin, qpos, sw, sr, kp, a_out, Ld):
            fp = AL.fused_local_prep(cos, sin, qpos, sw, sr, tq) if hoist else None
            for L in Ld:
                a_out = NO.attn_body(x, rows, rows, cos, sin, qpos, sw, sr, kp, L["wn"], L["wqkv"], L["qn"], L["kn"],
                                     L["wo_T"], L["K"], L["V"], a_out, B=B, Tq=1, tq=tq, kvh=1, D=D, eps=1e-12,
                                     local=True, scale=D ** -0.5, ar=lambda t, n: t, local_impl=li, fprep=fp)
            return a_out
        if it.get("kernel"):  # the fused kernel alone per layer (no engine glue), bf16 or fp8 projection weights
            from merlin.serving.ergo.neuron.ops import attn_c1 as C1
            fk = wrap_nki(nki.jit(C1.fused_local_kernel_pm if it.get("pm") else
                                  (AL.fused_local_kernel_hw if it.get("hw") else AL.fused_local_kernel)))
            if it.get("pm"):  # partition-major weights (read as [128, K / 128, N] by the pm projections)
                for L, Lc in zip(Ld, Ls):
                    L.update(todev(dict(wqkv=C1.pm_flat(Lc["wqkv"]), wo_T=C1.pm_flat(Lc["wo_T"]))))
            if it.get("fp8"):
                for L, Lc in zip(Ld, Ls):
                    q8, sq = AL.fp8_rows(Lc["wqkv"])
                    o8, so = AL.fp8_rows(Lc["wo_T"])
                    L.update(todev(dict(wq8=q8, sq=sq, wo8=o8, so=so)))

            def region(x, rows, cos, sin, qpos, sw, sr, kp, a_out, Ld):  # noqa: F811
                fp = AL.fused_local_prep(cos, sin, qpos, sw, sr, tq)
                h = x.index_select(0, rows)
                for L in Ld:
                    a = AL.fused_local_args(h, L["wqkv"], L["qn"], L["kn"], cos, sin, qpos, sw, sr, L["wo_T"], L["K"],
                                            L["V"], tq, prep=fp)
                    if "wq8" in L:
                        a.update(W_qkv=L["wq8"], sq=L["sq"], W_out=L["wo8"], so=L["so"])
                    out = fk[2](**a, eps=1e-12, scale=D ** -0.5,
                                **(dict(skip_attention=True) if it.get("skip_attn") else {}))[0]
                    h = out.float()[:B] * 0.01 + x.index_select(0, rows)  # chain the layers (data dependence)
                a_out[:B] = h
                return a_out
        fn = rt.compile(region)
        call = lambda: fn(**dv, a_out=a_out, Ld=Ld)  # noqa: E731
        rec["layers"] = N
    elif op == "local_prefill":
        # one local layer's SP-piece prefill through neuron_ops.attn_body at the real per-rank dims (H 8192, tq 4,
        # kvh 1, T rows, window keys bucketed as the engine: kbucket(T + 511)), collectives stubbed, 1 core:
        # part "full" (attn_body), "prepost" (everything but the attention core), "core" (the torch window gather +
        # einsum softmax + P.V alone)
        from merlin.serving.ergo.neuron.engine import neuron_ops as NO
        from merlin.serving.ergo.reference.ops import rope_cos_sin
        T, part = it["T"], it["part"]
        Hd, D, npg = 8192, 128, 128
        nsl = npg * R.PAGE
        p0 = 300000
        lo = p0 - 511
        S = NO.kbucket(T + 511)
        pos = torch.arange(p0, p0 + T)
        lp = torch.randperm(npg - 1, generator=g)[:(T + 511) // 128 + 3]
        base = lo // 128
        sl = lambda q: lp[q // 128 - base] * 128 + q % 128  # noqa: E731
        kpos = torch.arange(lo, p0 + T)
        sr = torch.full((1, S), nsl - 1, dtype=torch.long)
        kp = torch.full((1, S), 1 << 30, dtype=torch.long)
        sr[0, :len(kpos)] = sl(kpos)
        kp[0, :len(kpos)] = kpos
        cos, sin = rope_cos_sin(pos, D, 1e6)
        L = dict(wqkv=(torch.randn((tq + 2) * D, Hd, generator=g) / Hd ** 0.5).to(torch.bfloat16),
                 wo_T=(torch.randn(tq * D, Hd, generator=g) / (tq * D) ** 0.5).to(torch.bfloat16),
                 wn=1 + 0.1 * torch.randn(Hd, generator=g), qn=1 + 0.1 * torch.randn(D, generator=g),
                 kn=1 + 0.1 * torch.randn(D, generator=g),
                 K=(torch.randn(nsl, 1, D, generator=g) * 0.5).to(torch.bfloat16),
                 V=torch.randn(nsl, 1, D, generator=g).to(torch.bfloat16))
        dv = todev(dict(x=torch.randn(T, Hd, generator=g), rows=torch.arange(T), cos=cos, sin=sin,
                        qpos=pos.view(1, T), sw=sl(pos), sr=sr, kp=kp))
        Ld = todev(L)
        a_out = torch.zeros(T + 1, Hd).to(dev)
        MM = torch.bfloat16

        def full(x, rows, cos, sin, qpos, sw, sr, kp, a_out, Ld):
            return NO.attn_body(x, rows, rows, cos, sin, qpos, sw, sr, kp, Ld["wn"], Ld["wqkv"], Ld["qn"], Ld["kn"],
                                Ld["wo_T"], Ld["K"], Ld["V"], a_out, B=1, Tq=T, tq=tq, kvh=1, D=D, eps=1e-12,
                                local=True, scale=D ** -0.5, ar=lambda t, n: t)

        def prepost(x, rows, cos, sin, qpos, sw, sr, kp, a_out, Ld):
            h = NO._rms(x.index_select(0, rows), Ld["wn"], 1e-12).to(MM)
            qkv = (h @ Ld["wqkv"].T).float()
            q = NO._rms(qkv[:, :tq * D].view(-1, tq, D), Ld["qn"], 1e-12)
            k = NO._rms(qkv[:, tq * D:(tq + 1) * D].view(-1, 1, D), Ld["kn"], 1e-12)
            v = qkv[:, (tq + 1) * D:].view(-1, 1, D)
            q, k = NO._rope(q, cos, sin), NO._rope(k, cos, sin)
            Ld["K"].index_copy_(0, sw, k.to(MM))
            Ld["V"].index_copy_(0, sw, v.to(MM))
            part_ = (q.reshape(T, tq * D).to(MM) @ Ld["wo_T"]).float()  # (o stand-in: q)
            a_out.index_copy_(0, rows, part_)
            return a_out

        def core(x, rows, cos, sin, qpos, sw, sr, kp, a_out, Ld):
            q = x[:, :tq * D].view(1, T, 1, tq, D)
            K = Ld["K"].index_select(0, sr.reshape(-1)).view(1, S, 1, D).float()
            V = Ld["V"].index_select(0, sr.reshape(-1)).view(1, S, 1, D).float()
            sc = torch.einsum("btkgd,bskd->bkgts", q, K) * D ** -0.5
            m = (kp[:, None, :] <= qpos[:, :, None]) & (kp[:, None, :] > qpos[:, :, None] - 512)
            pm = torch.softmax(sc.masked_fill(~m[:, None, None], float("-inf")), dim=-1)
            o = torch.einsum("bkgts,bskd->btkgd", pm, V).reshape(T, tq * D)
            a_out[:T, :tq * D] = o
            return a_out
        fn = rt.compile(dict(full=full, prepost=prepost, core=core)[part])
        call = lambda: fn(**dv, a_out=a_out, Ld=Ld)  # noqa: E731
        rec["S"] = S
    elif op == "fp8kv":
        # j364 (FP8 global KV wrong on device): each step of the engine's FP8 KV path on device vs CPU, 1 core.
        # A: kvquant.quantize + index_copy_ into the uint8 pool / fp32 scales (device conversion to float8_e4m3fn);
        # A2: the same write with CPU-quantized bytes; B: the torch read-back (view(float8_e4m3fn).float() * s, as
        # cp_attn's prefill chunk); C: kv_pages.page_gather_kernel bytes; D: decode_gather on the FP8 pool + scales
        # vs attention over the CPU dequant of the device's own bytes
        from merlin.serving.ergo.neuron.engine import kvquant as KQ
        from merlin.serving.ergo.neuron.ops import attn_cp as CP
        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
        from merlin.serving.ergo.neuron.ops import kv_pages as KP
        P, N, D = 64, 512, R.D
        nsl = P * R.PAGE
        x = torch.randn(N, 1, D, generator=g) * torch.rand(N, 1, 1, generator=g) * 6
        slots = torch.randperm(nsl - R.PAGE, generator=g)[:N]  # (keep the last page as scratch)
        k8c, sc = KQ.quantize(x)  # CPU reference bytes / scales
        bc = k8c.view(torch.uint8)
        pool = torch.zeros(nsl, 1, D, dtype=torch.uint8)
        scl = torch.zeros(nsl)
        dpool, dscl, dx, dsl = pool.to(dev), scl.to(dev), x.to(dev), slots.to(dev)

        def write(xx, Kp, Ks, sl):
            k8, s_ = KQ.quantize(xx)
            Kp.index_copy_(0, sl, k8.view(torch.uint8))
            Ks.index_copy_(0, sl, s_.reshape(-1))
            return Kp, Ks
        fw = rt.compile(write)
        Kp_, Ks_ = fw(dx, dpool, dscl, dsl)
        hb, hs = dpool.cpu()[slots], dscl.cpu()[slots]
        rec["A_bytes_mismatch"] = int((hb != bc).sum())
        rec["A_scale_maxrel"] = float(((hs - sc.reshape(-1)).abs() / sc.reshape(-1).abs().clamp(min=1e-30)).max())
        if rec["A_bytes_mismatch"]:
            i = int((hb != bc).reshape(-1).nonzero()[0])
            rec["A_example"] = dict(cpu=int(bc.reshape(-1)[i]), dev=int(hb.reshape(-1)[i]),
                                    x=float((x / sc[..., None]).reshape(-1)[i]))
        # A2: CPU bytes written through index_copy_ on device (storage only)
        dpool2, dscl2 = pool.to(dev), scl.to(dev)

        def write2(b, s_, Kp, Ks, sl):
            Kp.index_copy_(0, sl, b)
            Ks.index_copy_(0, sl, s_)
            return Kp, Ks
        rt.compile(write2)(bc.to(dev), sc.reshape(-1).to(dev), dpool2, dscl2, dsl)
        rec["A2_bytes_mismatch"] = int((dpool2.cpu()[slots] != bc).sum())

        # B: torch read-back on device from the A2 pool (known-good bytes)
        def readb(Kp, Ks, sl):
            return Kp.index_select(0, sl).view(torch.float8_e4m3fn).float() * Ks.index_select(0, sl).view(-1, 1, 1)
        rb = rt.compile(readb)(dpool2, dscl2, dsl).cpu()
        want = k8c.float() * sc[..., None]
        rec["B_maxrel"] = float(((rb - want).abs().max() / want.abs().max()))
        # C: page_gather kernel bytes
        kern_pg = wrap_nki(nki.jit(KP.page_gather_kernel))
        ids = torch.arange(P - 1, dtype=torch.int32).reshape(-1, 1)
        pg = rt.compile(lambda Kp, ids: kern_pg[2](Kp.view(-1, R.PAGE, D), ids))(dpool2, ids.to(dev)).cpu()
        rec["C_bytes_mismatch"] = int((pg.reshape(-1) != dpool2.cpu()[:(P - 1) * R.PAGE].reshape(-1)).sum())
        # D: decode_gather on the FP8 pool (A2 bytes) + scales vs attention over the CPU dequant
        B, H = 2, 4
        n = 128
        table = torch.full((B, n), -1, dtype=torch.int32)
        lens = torch.tensor([20 * R.PAGE, 7 * R.PAGE + 50])
        for b in range(B):
            table[b, :-(-int(lens[b]) // R.PAGE)] = torch.randperm(P - 1, generator=g)[:-(-int(lens[b]) // R.PAGE)].int()
        q = torch.randn(B, H, D, generator=g)
        Kd = (dpool2.cpu().view(torch.float8_e4m3fn).float() * dscl2.cpu().view(-1, 1, 1)).view(-1, R.PAGE, D)
        args = DL.gather_args(q, dpool2.cpu().view(-1, R.PAGE, D), dpool2.cpu().view(-1, R.PAGE, D), table, lens, n,
                              Ks=dscl2.cpu().view(-1, R.PAGE), Vs=dscl2.cpu().view(-1, R.PAGE))
        kern = wrap_nki(nki.jit(DL.decode_gather_kernel))
        o, m, l = rt.compile(lambda **kw: kern[2](**kw))(**todev(args))
        got = CP.merge(DL.unpack(o.cpu(), m.cpu(), l.cpu(), B, H))
        errs = []
        for b in range(B):
            kp = torch.arange(int(lens[b]))
            kk, vv = R.read_kv(Kd, Kd, R.slots_of(table[b], kp, False))
            errs.append(rt.rel_err(got[b], R.attend(q[b:b + 1], kp[-1:], kk, vv, kp, False)[0]))
        rec["D_rel"] = max(errs)
        call = None
        rec["check_ok"] = (rec["A_bytes_mismatch"] == 0 and rec["A2_bytes_mismatch"] == 0 and rec["B_maxrel"] < 1e-6
                           and rec["C_bytes_mismatch"] == 0 and rec["D_rel"] < 2e-2)
        rec["device_ms"] = 0.0
        return None, rec
    elif op == "cp_write":
        # the CP decode KV write of one global layer (32 gathered rows = 4 groups x 8), 1 core, collectives excluded.
        # kv: bf16 (index_copy_ x 2) | fp8 (kvquant + uint8 pool / fp32 scale index_copy_ x 4: j380 2.46 ms) |
        # fp8_q (quantize only) | fp8_bfview (FP8 bytes through a bf16 view of the uint8 pool + fp32 scales) |
        # fp8_nki (bytes + scales by kv_pages.page_scatter_kernel, aliased in place). FP8 variants check the pool
        # bytes / scales read back vs a CPU quantize.
        from merlin.serving.ergo.neuron.engine import kvquant as KQ
        from merlin.serving.ergo.neuron.ops import kv_pages as KP
        rows, D, pages = 32, R.D, 3900
        nsl = pages * R.PAGE
        k = torch.randn(rows, 1, D, generator=g)
        v = torch.randn(rows, 1, D, generator=g)
        sl = torch.randperm(nsl, generator=g)[:rows]
        kv = it["kv"]
        sc_k = None
        if kv == "bf16":
            Kp = torch.zeros(nsl, 1, D, dtype=torch.bfloat16)
            Vp = torch.zeros(nsl, 1, D, dtype=torch.bfloat16)

            def wr(k, v, Kp, Vp, sl):
                Kp.index_copy_(0, sl, k.to(torch.bfloat16))
                Vp.index_copy_(0, sl, v.to(torch.bfloat16))
                return Kp
            d = todev(dict(k=k, v=v, Kp=Kp, Vp=Vp, sl=sl))
        else:
            pdt = {"fp8_pool8": torch.float8_e4m3fn, "fp8_pool32": torch.int32}.get(kv, torch.uint8)
            Kp = torch.zeros(nsl, 1, D, dtype=torch.uint8).view(pdt)  # (int32: [nsl, 1, D / 4] from the start)
            Vp = torch.zeros(nsl, 1, D, dtype=torch.uint8).view(pdt)
            Ks, Vs = torch.zeros(nsl), torch.zeros(nsl)
            scat = wrap_nki(nki.jit(KP.page_scatter_kernel))

            def put(pool, scl, x8, s_, sl):
                if kv == "fp8":
                    pool.index_copy_(0, sl, x8.view(torch.uint8))
                    scl.index_copy_(0, sl, s_.reshape(-1))
                elif kv == "fp8_bfview":
                    pool.view(torch.bfloat16).index_copy_(0, sl, x8.view(torch.uint8).view(torch.bfloat16))
                    scl.index_copy_(0, sl, s_.reshape(-1))
                elif kv == "fp8_nki":
                    ids = sl.to(torch.int32).view(-1, 1)
                    scat[2](pool=pool.view(-1, 1, pool.shape[-1]), ids=ids,
                            data=x8.view(torch.uint8).reshape(-1, 1, pool.shape[-1]))
                    scat[2](pool=scl.view(-1, 1, 1), ids=ids, data=s_.reshape(-1, 1, 1).float())
                elif kv == "fp8_nki32":  # the FP8 bytes as int32 rows (D / 4 words): the fp32 scatter is exact (j386)
                    ids = sl.to(torch.int32).view(-1, 1)
                    W = pool.shape[-1] // 4
                    scat[2](pool=pool.view(torch.int32).view(-1, 1, W), ids=ids,
                            data=x8.view(torch.uint8).view(torch.int32).reshape(-1, 1, W))
                    scat[2](pool=scl.view(-1, 1, 1), ids=ids, data=s_.reshape(-1, 1, 1).float())
                elif kv == "fp8_pool8":  # the pool held as float8_e4m3fn: index_copy_ of the FP8 rows as they are
                    pool.index_copy_(0, sl, x8)
                    scl.index_copy_(0, sl, s_.reshape(-1))
                elif kv == "fp8_pool32":  # engine2's (d): an int32 pool [nsl, 1, D / 4]; the small FP8 rows viewed as int32
                    pool.index_copy_(0, sl, x8.view(torch.uint8).view(torch.int32))
                    scl.index_copy_(0, sl, s_.reshape(-1))

            def wr(k, v, Kp, Vp, Ks, Vs, sl):
                k8, ks = KQ.quantize(k)
                v8, vs = KQ.quantize(v)
                if kv == "fp8_q":
                    return k8.view(torch.uint8), v8.view(torch.uint8), ks, vs
                put(Kp, Ks, k8, ks, sl)
                put(Vp, Vs, v8, vs, sl)
                return Kp
            d = todev(dict(k=k, v=v, Kp=Kp, Vp=Vp, Ks=Ks, Vs=Vs, sl=sl))
            sc_k = d
        fn = rt.compile(wr)
        call = lambda: fn(**d)  # noqa: E731
        if sc_k is not None and kv != "fp8_q":
            rt.wait(call())
            k8c, ksc = KQ.quantize(k)
            hp = d["Kp"].cpu().view(torch.uint8)
            rec["bytes_mismatch"] = int((hp[sl] != k8c.view(torch.uint8)).sum())
            if rec["bytes_mismatch"]:  # where did the rows go? (diagnostic: rows found anywhere in the pool / at sl)
                nz = hp.reshape(nsl, -1).ne(0).any(-1).nonzero().reshape(-1)
                want_rows = k8c.view(torch.uint8).reshape(rows, -1)
                got_rows = hp.reshape(nsl, -1)[nz]
                found = [(int(nz[j]), i) for i in range(rows) for j in range(len(nz))
                         if torch.equal(got_rows[j], want_rows[i])]
                rec["rows_found"] = len(found)
                rec["rows_at_slot"] = sum(1 for s_, i in found if s_ == int(sl[i]))
                rec["nz_slots"] = nz[:8].tolist()
                rec["want_slots"] = sl[:8].tolist()
                rec["row0_dev"] = hp[int(sl[0])].reshape(-1)[:12].tolist()
                rec["row0_cpu"] = want_rows[0][:12].tolist()
            rec["scale_maxrel"] = float(((d["Ks"].cpu()[sl] - ksc.reshape(-1)).abs() / ksc.reshape(-1)).max())
            rec["untouched_nonzero"] = int(d["Kp"].cpu().ne(0).any(-1).sum()) - rows
            rec["check_ok"] = rec["bytes_mismatch"] == 0 and rec["scale_maxrel"] < 1e-5 and \
                rec["untouched_nonzero"] <= 0
    elif op == "gemv":
        # attn C1 bound: L chained layers of the attention projections' weight stream (x @ W_qkv [8192, 768], then
        # its first 512 columns @ W_out [512, 8192]; bf16, 1 core), xstat / wstat matmul orientation or DMA only
        from merlin.serving.ergo.neuron.ops import attn_c1 as C
        L, B = it.get("L", 8), it.get("B", 8)
        K1, N1, K2, N2 = 8192, (tq + 2) * R.D, tq * R.D, 8192
        xT = (torch.randn(K1, B, generator=g) * 0.5).to(torch.bfloat16)
        Wq = (torch.randn(L, K1, N1, generator=g) / K1 ** 0.5).to(torch.bfloat16)
        Wo = (torch.randn(L, K2, N2, generator=g) / K2 ** 0.5).to(torch.bfloat16)
        if it.get("fp8"):  # fp8 (e4m3) weights, x4 so values sit in fp8's normal range (timing: the fp8 matmul rate)
            Wq, Wo = (Wq.float() * 4).to(torch.float8_e4m3fn), (Wo.float() * 4).to(torch.float8_e4m3fn)
        kern = wrap_nki(nki.jit(C.gemv_layers_kernel))
        mode, dmo, NB, nbuf = it.get("mode", "xstat"), it.get("dma_only", False), it.get("NB", 512), it.get("nbuf", 4)
        d = todev(dict(xT=xT, Wq=Wq, Wo=Wo))
        fn = rt.compile(lambda xT, Wq, Wo: kern[2](xT=xT, Wq=Wq, Wo=Wo, mode=mode, NB=NB, nbuf=nbuf, dma_only=dmo))
        call = lambda: fn(**d)  # noqa: E731
        rec["weights_MB_per_layer"] = (K1 * N1 + K2 * N2) * 2 / 1e6
        if it.get("check"):
            yq, yo = call()
            rq, ro = C.gemv_layers_ref(xT, Wq.float().to(torch.bfloat16) if it.get("fp8") else Wq,
                                       Wo.float().to(torch.bfloat16) if it.get("fp8") else Wo)
            rec["check_rel_err"] = max(rt.rel_err(yq.cpu().float(), rq), rt.rel_err(yo.cpu().float(), ro))
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "cp_dec":
        # attn C1 bound: N chained global (CP) decode layers through cp_attn.cp_decode_body at C1's shapes (one real
        # row of an 8-row attention launch, CP4 over the DP groups, v1cp-c32, ctx tokens), 1 core, collectives as
        # shape-preserving stubs (their device cost is priced separately: INTERFACES "Rank maps for collectives");
        # cp_stub "" (full) / "proj" (zero QKV / o-proj ends) / "all" (no global attention)
        from merlin.serving.ergo.neuron.engine import cp_attn as CPA
        from merlin.serving.ergo.neuron.engine.batch import SeqRows
        from merlin.serving.ergo.neuron.engine.stripes import StripeMap
        N, B, cp, ctx = it.get("N", 8), it.get("B", 8), 4, it.get("ctx", 8192)
        Hd, D, gp = 8192, R.D, 2050
        sm = StripeMap(cp, gp - 1)
        count, pages = {}, []
        for j in range(-(-ctx // 128)):
            k = sm.key(j)
            pages.append(sm.page_id(k, count.get(k, 0)))
            count[k] = count.get(k, 0) + 1
        seq = SeqRows(0, 0, ctx - 1, [5], pages, 0, [0], True)
        ix = CPA.decode_index([[seq], [], [], []], B, sm, 0, 0, gp, device=True, fixed_pages=2048)
        ixd = {k: (todev(v) if isinstance(v, dict) else v.to(dev)) for k, v in ix.items()}
        Ls = [dict(wn=1 + 0.1 * torch.randn(Hd, generator=g), qn=1 + 0.1 * torch.randn(D, generator=g),
                   kn=1 + 0.1 * torch.randn(D, generator=g),
                   wqkv=(torch.randn((tq + 2) * D, Hd, generator=g) / Hd ** 0.5).to(torch.bfloat16),
                   wo_T=(torch.randn(tq * D, Hd, generator=g) / (tq * D) ** 0.5).to(torch.bfloat16))
              for _ in range(N)]
        Ld = [todev(L) for L in Ls]
        Kp = (torch.randn(gp * 128, 1, D, generator=g) * 0.5).to(torch.bfloat16)
        Vp = torch.randn(gp * 128, 1, D, generator=g).to(torch.bfloat16)
        dv = todev(dict(x=torch.randn(B, Hd, generator=g), rows=torch.arange(B), Kp=Kp, Vp=Vp))
        a_out = torch.zeros(B + 1, Hd).to(dev)
        stub = it.get("stub", "")
        ag = lambda t, n: torch.cat([t] * cp, 0)  # noqa: E731
        a2a = lambda t, n: t + 0  # noqa: E731
        ar = lambda t, n: t + 0  # noqa: E731

        def region(x, rows, Kp, Vp, a_out, Ld, ix):
            for L in Ld:
                a_out = CPA.cp_decode_body(x, rows, rows, L["wn"], L["wqkv"], L["qn"], L["kn"], L["wo_T"], Kp, Vp,
                                           a_out, ix, B=B, tq=tq, D=D, cp=cp, eps=1e-6, scale=D ** -0.5, impl="nki",
                                           mm=torch.bfloat16, ar=ar, ag=ag, a2a=a2a, cp_stub=stub)
                x = x + a_out[:B] * 0.01  # chain the layers
            return a_out
        fn = rt.compile(region)
        call = lambda: fn(**dv, a_out=a_out, Ld=Ld, ix=ixd)  # noqa: E731
        rec["layers"] = N
    elif op == "fused_hw_check":
        # device equality (lead's rule): the fused local block with moe's weight stream vs the plain block, same
        # inputs, B rows (C1: 8-row launch, 1 real row; C32: 8 rows), output and the written K / V rows, bitwise
        from merlin.serving.ergo.neuron.ops import attn_local as AL
        from merlin.serving.ergo.reference.ops import rope_cos_sin
        B, Hd, D, npg = it["B"], 8192, R.D, 128
        nsl = npg * R.PAGE
        real = it.get("real", B)
        Kp = (torch.randn(nsl, 1, D, generator=g) * 0.5).to(torch.bfloat16)
        Vp = torch.randn(nsl, 1, D, generator=g).to(torch.bfloat16)
        h = torch.randn(B, Hd, generator=g)
        wq = (torch.randn(Hd, (tq + 2) * D, generator=g) / Hd ** 0.5).to(torch.bfloat16)
        wo = (torch.randn(tq * D, Hd, generator=g) / (tq * D) ** 0.5).to(torch.bfloat16)
        qn, kn = 1 + 0.1 * torch.randn(D, generator=g), 1 + 0.1 * torch.randn(D, generator=g)
        qp = [5000 + 777 * b if b < real else -1 for b in range(B)]
        sr = torch.full((B, 512), nsl - 1, dtype=torch.long)
        sw = torch.full((B,), nsl - 1, dtype=torch.long)
        for b, p in enumerate(qp):
            if p < 0:
                continue
            lp = torch.randperm(npg - 1, generator=g)[:6]
            base = max(0, p - 511) // 128
            kpos = torch.arange(max(0, p - 511), p + 1)
            sr[b, :len(kpos)] = lp[kpos // 128 - base] * 128 + kpos % 128
            sw[b] = lp[p // 128 - base] * 128 + p % 128
        qpos = torch.tensor(qp).reshape(B, 1)
        cos, sin = rope_cos_sin(qpos.reshape(-1).clamp(min=0), D, 1e6)
        outs = []
        from merlin.serving.ergo.neuron.ops import attn_c1 as C1
        alt = C1.fused_local_kernel_pm if it.get("pm") else AL.fused_local_kernel_hw
        for kfn in (AL.fused_local_kernel, alt):
            a = AL.fused_local_args(h, wq, qn, kn, cos, sin, qpos, sw, sr, wo, Kp.clone(), Vp.clone(), tq)
            if kfn is C1.fused_local_kernel_pm:
                a["W_qkv"], a["W_out"] = C1.pm_flat(a["W_qkv"]), C1.pm_flat(a["W_out"])
            kern = wrap_nki(nki.jit(kfn))
            dv = todev(a)
            fn = rt.compile(lambda **kw: kern[2](**kw, eps=1e-6, scale=D ** -0.5))
            o, K_, V_ = fn(**dv)
            outs.append((o.cpu().float(), K_.cpu().float().reshape(-1, D)[sw[:real]], V_.cpu().float().reshape(-1, D)[sw[:real]]))
            call = lambda: fn(**dv)  # noqa: E731  (timed: the hw kernel)
        rec["rel_out"] = rt.rel_err(outs[1][0][:real], outs[0][0][:real])
        rec["rel_kv"] = max(rt.rel_err(outs[1][1], outs[0][1]), rt.rel_err(outs[1][2], outs[0][2]))
        rec["equal_out"] = bool(torch.equal(outs[0][0][:real], outs[1][0][:real]))
        rec["equal_kv"] = bool(torch.equal(outs[0][1], outs[1][1]) and torch.equal(outs[0][2], outs[1][2]))
        rec["max_abs_diff"] = float((outs[0][0][:real] - outs[1][0][:real]).abs().max())
        rec["check_ok"] = (rec["rel_out"] < 1e-2 and rec["rel_kv"] < 1e-2) if it.get("pm") else \
            (rec["equal_out"] and rec["equal_kv"])
    elif op == "gemv_pm2":
        # attn: L chained layers of two LNC2-split pm-stream GEMV calls (QKV, then o-proj on its first 512 columns),
        # each program streaming half the columns (ops/attn_c1.pm2_gemv_kernel); one region
        from merlin.serving.ergo.neuron.ops import attn_c1 as C
        L, B = it.get("L", 8), it.get("B", 8)
        K1, N1, K2, N2 = 8192, (tq + 2) * R.D, tq * R.D, 8192
        x = (torch.randn(B, K1, generator=g) * 0.5).to(torch.bfloat16)
        Wq = [(torch.randn(K1, N1, generator=g) / K1 ** 0.5).to(torch.bfloat16) for _ in range(L)]
        Wo = [(torch.randn(K2, N2, generator=g) / K2 ** 0.5).to(torch.bfloat16) for _ in range(L)]
        kern = wrap_nki(nki.jit(C.pm2_gemv_kernel))
        nb_ = it.get("nbuf", 6)
        d = todev(dict(x=x, Wq=[C.pm2_layout(w) for w in Wq], Wo=[C.pm2_layout(w) for w in Wo]))

        def region(x, Wq, Wo):
            h = x
            for wq, wo in zip(Wq, Wo):
                yq = kern[2](x=h, W=wq, nbuf=nb_)
                yo = kern[2](x=yq[:, :K2].to(torch.bfloat16), W=wo, nbuf=nb_)
                h = (yo[:, :K1] * 0.01).to(torch.bfloat16) + x
            return h
        fn = rt.compile(region)
        call = lambda: fn(**d)  # noqa: E731
        if it.get("check"):  # (inside a compiled region: an eager wrapped-kernel call has no device dispatch)
            yq = rt.compile(lambda x, W: kern[2](x=x, W=W, nbuf=nb_))(x=d["x"], W=d["Wq"][0])
            rec["check_rel_err"] = rt.rel_err(yq.cpu().float(), x.float() @ Wq[0].float())
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "nk_proj":
        # attn C1 split: L chained layers of nkilib's qkv_tkg + output_projection_tkg alone (the fused block's two
        # projections, its default weight stream) at the real dims, one region
        from merlin.serving.ergo.neuron.ops import attn_c1 as C
        L, B, Hd, D = it.get("L", 8), it.get("B", 8), 8192, R.D
        I = (tq + 2) * D
        x = (torch.randn(B, 1, Hd, generator=g) * 0.5).to(torch.bfloat16)
        Wq = [(torch.randn(Hd, I, generator=g) / Hd ** 0.5).to(torch.bfloat16) for _ in range(L)]
        Wo = [(torch.randn(tq * D, Hd, generator=g) / (tq * D) ** 0.5).to(torch.bfloat16) for _ in range(L)]
        kq, ko = wrap_nki(nki.jit(C.nk_qkv_kernel)), wrap_nki(nki.jit(C.nk_oproj_kernel))
        d = todev(dict(x=x, Wq=Wq, Wo=Wo))

        def region(x, Wq, Wo):
            h = x
            for wq, wo in zip(Wq, Wo):
                q = kq[2](hidden=h, qkv_w=wq).reshape(B, I)
                att = q[:, :tq * D].reshape(B, tq, D).permute(2, 0, 1).reshape(D, B, tq, 1).to(torch.bfloat16)
                o = ko[2](attention=att, weight=wo).reshape(B, Hd)
                h = (o * 0.01).to(torch.bfloat16).reshape(B, 1, Hd) + x
            return h
        fn = rt.compile(region)
        call = lambda: fn(**d)  # noqa: E731
    elif op == "batch_inv":
        # attn (dspark's FP8 batch-invariance finding, j493): decode_gather_dyn at B 1 (the lone-row CP decode) vs the
        # same row (identical pages, scales, placement) inside a 32-row batch, FP8 or bf16 pools, n_pages 2048
        # (cp_fixed_pages); bitwise compare of the target row's merged output and its (m, l) per program
        from merlin.serving.ergo.neuron.ops import attn_cp as CP
        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL
        fp8, H, n = it.get("fp8", True), tq, 2048
        tgt = it.get("tgt_len", 1300)
        others = it.get("others", [5200, 120, 3000, 800, 4100, 2500, 60, 1900] * 4)[:31]
        pos = it.get("pos", 5)  # the target row's index in the batch
        lens_b = others[:pos] + [tgt] + others[pos:]
        need = [-(-L // R.PAGE) for L in lens_b]
        P = sum(need) + 9
        K = (torch.randn(P, R.PAGE, R.D, generator=g) * 2).to(torch.bfloat16)
        V = torch.randn(P, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        sc = {}
        if fp8:
            K8, Ks = R.kv_quant(K.float())
            V8, Vs = R.kv_quant(V.float())
            K, V, sc = K8, V8, dict(Ks=Ks, Vs=Vs)
        perm = torch.randperm(P - 1, generator=g)
        tab_b = torch.full((32, n), -1, dtype=torch.int32)
        o_ = 0
        for b, k in enumerate(need):
            tab_b[b, :k] = perm[o_:o_ + k].int()
            o_ += k
        qb = torch.randn(32, H, R.D, generator=g) * 2
        res = {}
        for name, rows in (("solo", [pos]), ("batch", list(range(32)))):
            q = qb[rows]
            lt = torch.tensor([lens_b[r] for r in rows])
            args = DL.gather_args_dyn(q, K, V, tab_b[rows], lt, n, **sc)
            kern = wrap_nki(nki.jit(DL.decode_gather_dyn_kernel))
            dv = todev(args)
            fn = rt.compile(lambda **kw: kern[2](**kw))
            o, m, l = fn(**dv)
            Bq = len(rows)
            mo = CP.merge(DL.unpack(o.cpu(), m.cpu(), l.cpu(), Bq, H))
            res[name] = (mo[rows.index(pos)], m.cpu().float().reshape(-1, Bq, H)[:, rows.index(pos)],
                         l.cpu().float().reshape(-1, Bq, H)[:, rows.index(pos)])
            call = lambda: fn(**dv)  # noqa: E731
        a, b_ = res["solo"], res["batch"]
        rec["equal_o"] = bool(torch.equal(a[0], b_[0]))
        rec["equal_ml"] = bool(torch.equal(a[1], b_[1]) and torch.equal(a[2], b_[2]))
        rec["max_abs_o"] = float((a[0] - b_[0]).abs().max())
        rec["rel_o"] = rt.rel_err(a[0], b_[0])
        rec["check_ok"] = rec["equal_o"]
    elif op == "gemv_pm":
        # attn C1 bound: gemv_layers with partition-major weights and moe's HWDGE ring (8 KiB runs, Sync + Scalar)
        from merlin.serving.ergo.neuron.ops import attn_c1 as C
        L, B = it.get("L", 8), it.get("B", 8)
        K1, N1, K2, N2 = 8192, (tq + 2) * R.D, tq * R.D, 8192
        xT = (torch.randn(K1, B, generator=g) * 0.5).to(torch.bfloat16)
        Wq = (torch.randn(L, K1, N1, generator=g) / K1 ** 0.5).to(torch.bfloat16)
        Wo = (torch.randn(L, K2, N2, generator=g) / K2 ** 0.5).to(torch.bfloat16)
        kern = wrap_nki(nki.jit(C.gemv_pm_kernel))
        rk, nb_, dq_ = it.get("run_kb", 8), it.get("nbuf", 4), it.get("dq", 0)
        d = todev(dict(xT=xT, Wq=C.pm_layout(Wq), Wo=C.pm_layout(Wo)))
        fn = rt.compile(lambda xT, Wq, Wo: kern[2](xT=xT, Wq=Wq, Wo=Wo, run_kb=rk, nbuf=nb_, dq=dq_))
        call = lambda: fn(**d)  # noqa: E731
        if it.get("check"):
            yq, yo = call()
            rq, ro = C.gemv_layers_ref(xT, Wq, Wo)
            rec["check_rel_err"] = max(rt.rel_err(yq.cpu().float(), rq), rt.rel_err(yo.cpu().float(), ro))
            rec["check_ok"] = rec["check_rel_err"] < 2e-2
    elif op == "dyn_trips":
        # on-chip trip counts of decode_gather_dyn vs the host's (device check, no timing)
        from merlin.serving.ergo.neuron.ops import attn_decode_long as DL

        lens, nf = it["lens"], it["nf"]
        lt = torch.tensor(lens, dtype=torch.float32).reshape(1, -1).expand(128, -1).contiguous()
        kern = wrap_nki(nki.jit(DL.dyn_trips_kernel))
        fn = rt.compile(lambda lens: kern[2](lens=lens, nf=nf))
        dl = lt.to(dev)
        call = lambda: fn(dl)  # noqa: E731
        got = call().cpu()
        want = DL.dyn_trips(lens, nf)[:, :len(lens)]
        rec["got"], rec["want"] = got.tolist(), want.tolist()
        rec["check_ok"] = bool((got == want).all())
    elif op == "dma_probe":
        from merlin.serving.ergo.neuron.bench import probe_attn_dma as PD

        N, form = it["N"], it["form"]
        n_pages = 16384
        pool = torch.randn(n_pages, R.PAGE, R.D, generator=g).to(torch.bfloat16)
        ids = torch.randperm(n_pages, generator=g)[:N].int()
        if form == "gather_rows":
            a = ids.reshape(N // 128, 128).t().contiguous()
        elif form == "token_rows":
            a = (ids[None, :] * R.PAGE + torch.arange(R.PAGE)[:, None]).int()
        else:
            a = ids.reshape(1, N)
        kern = wrap_nki(nki.jit(PD.FORMS[form]))
        dargs = todev(dict(pool=pool, ids=a))
        fn = rt.compile(lambda pool, ids: kern[2](pool, ids))
        call = lambda: fn(**dargs)  # noqa: E731
        rec["MB"] = N * 32768 / 1e6
    elif op == "o_proj":
        T = it["T"]
        o = torch.randn(tq, T, R.D, generator=g).to(torch.bfloat16).to(dev)
        Wo = W.W_out.to(dev)
        fn = rt.compile(lambda o: o.transpose(0, 1).reshape(T, tq * R.D) @ Wo)
        call = lambda: fn(o)  # noqa: E731
    else:
        raise ValueError(op)
    return call, rec


def run_item(it, iters):
    from merlin.serving.ergo.neuron import runtime as rt

    call, rec = build(it)
    if call is None:  # the item timed itself (host <-> device transfers: wall clock)
        return rec
    t0 = time.time()
    rt.wait(call())
    rec["compile_s"] = round(time.time() - t0, 1)
    b = rt.device_bench(call, iters=iters, warm=3)
    rec["device_ms"] = b["total_median_ms"]
    rec["p90_ms"] = b["p90_ms"]
    rec["n_launch"] = len(b["neffs"])
    rec["min_ms"] = min(v["min_ms"] for v in b["neffs"].values()) if len(b["neffs"]) == 1 else None
    return rec


def child(items_json, out_path, iters):
    items = json.loads(items_json)
    core = os.environ.get("NEURON_RT_VISIBLE_CORES")
    for it in items:
        t0 = time.time()
        try:
            rec = run_item(it, iters)
            rec["ok"] = rec.get("check_ok", True)
        except Exception as e:  # noqa: BLE001
            rec = dict(it, ok=False, err=f"{type(e).__name__}: {e}"[-2000:], tb=traceback.format_exc()[-3000:])
        rec["core"], rec["wall_s"] = core, round(time.time() - t0, 1)
        line = json.dumps(rec)
        print("ROW " + line, flush=True)
        with open(out_path, "a") as f:
            f.write(line + "\n")
    return 0


# ----------------------------------------------------------------------------------------------- parent


def parse_cores(v):
    out = []
    for part in v.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def free_port():
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="first")
    ap.add_argument("--only", default="", help="comma list of ops to keep")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench"))
    ap.add_argument("--workers-per-chip", type=int, default=1)
    ap.add_argument("--max-workers", type=int, default=64)
    ap.add_argument("--replicate-per-chip", action="store_true",
                    help="loaded run: every core of a chip runs the same item list at the same time")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--child", default=None)
    ap.add_argument("--rows", default=None)
    args = ap.parse_args()
    if args.child is not None:
        return child(args.child, args.rows, args.iters)
    items = GRIDS[args.grid]()
    if args.only:
        keep = set(args.only.split(","))
        items = [i for i in items if i["op"] in keep]
    cores = parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", "0"))
    by_chip = {}
    for c in cores:
        by_chip.setdefault(c // 4, []).append(c)
    workers = [c for chip in sorted(by_chip) for c in by_chip[chip][: args.workers_per_chip]][: args.max_workers]
    os.makedirs(args.out, exist_ok=True)
    rows = os.path.join(args.out, f"attn_{args.grid}{'_' + os.environ['ERGO_NKILIB'] if os.environ.get('ERGO_NKILIB') else ''}.jsonl")
    # checks first (fail fast in the log), then largest first, round robin
    items.sort(key=lambda i: (not i.get("check"), -cost(i)))
    if args.replicate_per_chip:
        chips = sorted({w // 4 for w in workers})
        per_chip = {ch: [] for ch in chips}
        load = {ch: 0.0 for ch in chips}
        for it in items:
            ch = min(chips, key=lambda c: load[c])
            per_chip[ch].append(dict(it, loaded=sum(1 for w in workers if w // 4 == ch)))
            load[ch] += cost(it)
        shards = [per_chip[w // 4] for w in workers]
    else:
        shards = [[] for _ in workers]
        load = [0.0] * len(workers)
        for it in items:
            w = min(range(len(workers)), key=lambda j: load[j])
            shards[w].append(it)
            load[w] += cost(it)
    print(json.dumps(dict(items=len(items), workers=workers, rows=rows)), flush=True)
    t0 = time.time()

    def run(j):
        env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(workers[j]), NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{free_port()}")
        p = subprocess.run([sys.executable, "-m", "merlin.serving.ergo.neuron.bench.bench_attn", "--child", json.dumps(shards[j]),
                            "--rows", rows, "--iters", str(args.iters)], env=env, capture_output=True, text=True)
        tail = (p.stderr or "")[-1500:]
        return dict(core=workers[j], rc=p.returncode, n=len(shards[j]), stderr_tail=tail if p.returncode else "")

    with ThreadPoolExecutor(max_workers=len(workers)) as ex:
        res = list(ex.map(run, range(len(workers))))
    n_rows = sum(1 for _ in open(rows)) if os.path.exists(rows) else 0
    ok = sum(1 for l in open(rows) if json.loads(l).get("ok")) if n_rows else 0
    print(json.dumps(dict(done=True, rows=n_rows, ok=ok, items=len(items), wall_s=round(time.time() - t0, 1),
                          workers=[r for r in res if r["rc"]])), flush=True)
    return 0 if ok == sum(len(x) for x in shards) else 1


if __name__ == "__main__":
    sys.exit(main())
