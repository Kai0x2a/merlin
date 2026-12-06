"""Device microbenchmark of the routed-expert FFN kernel (`moe_ffn_nki.expert_ffn_tkg`): per shape (I_l = the core's
intermediate shard, Tb = rows per work item, n = items run) the device time of one call (NRT system profile), a
correctness check against the fp32 emulation, and wall-clock latency. Random FP8 weights (timing does not depend on
values). Rows: one JSON line per (shape, n) on stdout ("ROW {...}") and in --out.

Parent mode spreads the shapes over worker processes, one per chip by default (first core of each chip, so the
measured cores do not share HBM), each with its own NEURON_RT_VISIBLE_CORES / NEURON_RT_ROOT_COMM_ID:

    python -m merlin.serving.ergo.neuron.bench.bench_moe_ffn --I 4096,2048,1024,512,256 --Tb 1,4,8,16,32 --n 1,2,4 \
        --workers 8 --out /tmp/moe_ffn.jsonl
`--per-chip 4` runs the same shape list on all 4 cores of each used chip at once (HBM shared, as in serving).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def parse_cores(v: str) -> list[int]:
    out = []
    for part in (v or "").split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def free_port() -> int:
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def child(shapes: list, ns: list, E_L: int, iters: int, out: str | None, tag: str, variants: list,
          kernel: str = "v1", G: int = 1, xt: bool = False, bf16w: bool = False, pipe: bool = False,
          hq: int = 2048) -> int:
    import torch

    from merlin.serving.ergo.neuron import runtime as rt
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron.ops import moe_layout
    from merlin.serving.ergo.neuron.ops.moe_ffn_nki import expert_ffn_tkg
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import ref_items, synthetic

    from merlin.serving.ergo.neuron.ops.moe_ffn2_nki import expert_ffn

    kern = wrap_nki(nki.jit(expert_ffn_tkg if kernel == "v1" else expert_ffn))
    dev = rt.device(0)
    H = 8192
    W = -(-max(ns) // G) * G
    for I, Tb in shapes:
        x, up, up_s, down, dn_s, item_e, _ = synthetic(E_L, H, I, W, Tb, W, seed=I + Tb, bf16_weights=bf16w)
        item_e = (torch.arange(W + 1, dtype=torch.int32) % E_L).view(W + 1, 1)  # distinct experts per item
        ka = moe_layout.kernel_args(up, up_s, down, dn_s)
        if kernel == "v1":
            args = [x.reshape(W, Tb * H), ka["up"], ka["up_s2t"], ka["down"], ka["down_s"], item_e]
        else:
            xin = moe_layout.x_items_t(x) if xt else x.reshape(W, Tb * H)
            args = [xin, ka["up"], ka["up_s2t"], ka["down"], item_e[:W]]
            dn_s = torch.ones_like(dn_s)  # v2 leaves the down scale to the combine
        args = [a.to(dev) for a in args]
        for v in variants:
            if kernel == "v1":
                fn = rt.compile(lambda *a, v=v: kern[2](*a, variant=v))
            else:
                fn = rt.compile(lambda *a, v=v: kern[2](*a, G=G, H=H, xt=xt, pipe=pipe, hq=hq, variant=v))
            for n in ns:
                rec = dict(kernel="expert_ffn_tkg" if kernel == "v1" else "expert_ffn", G=G, xt=xt, pipe=pipe, hq=hq, bf16w=bf16w, variant=v, tag=tag, H=H, I=I, Tb=Tb, n=n, E_L=E_L, W=W,
                           weight_bytes_per_item=2 * H * I * (2 if bf16w else 1), core=os.environ.get("NEURON_RT_VISIBLE_CORES"))
                try:
                    nd = torch.tensor([[n if kernel == "v1" else -(-n // G)]], dtype=torch.int32).to(dev)
                    t0 = time.time()
                    y = fn(*args, nd)
                    rt.wait(y)
                    rec["first_call_s"] = round(time.time() - t0, 2)
                    got = y.cpu().view(2, W, Tb, H).sum(0)[:n]  # v2 with n % G: items past n are extra work
                    ref = ref_items(x, up, up_s, down, dn_s, item_e, n)
                    rec["rel_err"] = rt.rel_err(got, ref)
                    # wall clock only (operator rule 2026-12-02: no NRT profiles - they leak driver memory)
                    tm = rt.bench(fn, *args, nd, iters=max(iters, 50), warm=5, inflight=8)
                    rec["latency_ms"], rec["pipelined_ms"] = tm.latency_ms, tm.pipelined_ms
                    rec["device_ms"] = tm.pipelined_ms  # per-call time back-to-back (8 in flight), not NRT device time
                    rec["GBps_per_lnc"] = round(n * rec["weight_bytes_per_item"] / (rec["device_ms"] * 1e6), 1)
                except Exception as e:  # noqa: BLE001 - record and continue with the next shape
                    rec["error"] = repr(e)[-800:]
                line = json.dumps(rec)
                print("ROW " + line, flush=True)
                if out:
                    with open(out, "a") as f:
                        f.write(line + "\n")
    # a plain run after the profiles releases the profiler's device memory on this core (GLM lesson)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--I", default="4096,2048,1024,512,256")
    ap.add_argument("--Tb", default="1,4,8,16,32")
    ap.add_argument("--n", default="1,2,4")
    ap.add_argument("--E_L", type=int, default=4)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8, help="chips used (one process per chip)")
    ap.add_argument("--chip-offset", type=int, default=0, help="skip the first visible chips")
    ap.add_argument("--per-chip", type=int, default=1, help="cores per chip running the same shapes at once")
    ap.add_argument("--timeout", type=float, default=3000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--variants", default="full", help="kernel variants (full, thin, noload, static)")
    ap.add_argument("--kernel", default="v1", choices=["v1", "v2"])
    ap.add_argument("--G", type=int, default=1, help="v2: items per loop iteration")
    ap.add_argument("--xt", action="store_true", help="v2: pre-transposed x items")
    ap.add_argument("--bf16", action="store_true", help="BF16 weights (shared expert / dense FFN shards)")
    ap.add_argument("--pipe", action="store_true", help="v2: software-pipelined items")
    ap.add_argument("--hq", type=int, default=2048, help="v2: down output columns per pass")
    a = ap.parse_args()
    ns = [int(v) for v in a.n.split(",")]
    if a.child:
        shapes = [tuple(map(int, s.split("x"))) for s in a.child.split(",")]
        return child(shapes, ns, a.E_L, a.iters, a.out, a.tag, a.variants.split(","), a.kernel, a.G, a.xt, a.bf16, a.pipe, a.hq)
    shapes = [(int(i), int(t)) for i in a.I.split(",") for t in a.Tb.split(",")]
    cores = parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", "")) or list(range(64))
    chips = sorted({c // 4 for c in cores})[a.chip_offset:a.chip_offset + a.workers]
    groups = [shapes[k::len(chips)] for k in range(len(chips))]
    jobs = []
    for chip, grp in zip(chips, groups):
        if not grp:
            continue
        for j in range(a.per_chip):
            core = chip * 4 + j
            if core in cores:
                jobs.append((core, grp))
    t0 = time.time()

    def run(job):
        core, grp = job
        env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(core), NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{free_port()}")
        cmd = [sys.executable, "-m", "merlin.serving.ergo.neuron.bench.bench_moe_ffn", "--child", ",".join(f"{i}x{t}" for i, t in grp),
               "--n", a.n, "--E_L", str(a.E_L), "--iters", str(a.iters), "--variants", a.variants,
               "--kernel", a.kernel, "--G", str(a.G)] + (["--xt"] if a.xt else []) + (["--bf16"] if a.bf16 else []) + (["--pipe"] if a.pipe else []) + ["--hq", str(a.hq), "--n", a.n,
               "--tag", a.tag or f"per_chip{a.per_chip}"] + (["--out", a.out] if a.out else [])
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
            rows = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
            return dict(core=core, rc=p.returncode, rows=len(rows), err=(p.stderr[-2000:] if p.returncode else ""))
        except subprocess.TimeoutExpired as e:
            return dict(core=core, rc=-1, rows=0, err=f"timeout; stdout tail: {str(e.stdout)[-1000:]}")

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        res = list(ex.map(run, jobs))
    print(json.dumps(dict(done=True, s=round(time.time() - t0, 1), jobs=res)), flush=True)
    return 0 if all(r["rc"] == 0 for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
