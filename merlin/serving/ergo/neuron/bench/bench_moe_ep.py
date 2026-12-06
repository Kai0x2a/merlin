"""Device microbenchmark of the EP decode MoE kernel (`moe_ep_nki.moe_ep_decode`): EP64-style core with E_L = 4 whole
experts, T all-gathered tokens, n of the 4 local experts active (rows spread round-robin over the active ones).
Wall-clock timing only (no NRT profiles): `pipelined_ms` = per call back-to-back with 8 in flight, `latency_ms` =
median synced call. Correctness vs the fp32 emulation (`test_moe_ep_nki.routed_ref`). One process per chip.

    python -m merlin.serving.ergo.neuron.bench.bench_moe_ep --T 1,8,32,64 --n 1,2,4 --workers 4 --out rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from merlin.serving.ergo.neuron.bench.bench_moe_ffn import free_port, parse_cores


def child(Ts, ns, G, iters, out, allrows=False, reps=(1,), I=4096, whole=256, usplit=1, lr=False, dbg=0):
    import torch
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.neuron.ops import moe, moe_layout
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode
    from merlin.serving.ergo.neuron.tests.test_moe_ep_nki import routed_ref
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2

    kern = wrap_nki(nki.jit(moe_ep_decode))
    dev = rt.device(0)
    g = torch.Generator().manual_seed(0)
    Hd, E, E_L = 8192, 256, 4  # I = the core's expert shard width (4096 EP; 512 / 1024 expert-TP)
    local = torch.tensor([3, 70, 140, 200])
    up, down = rand_fp8(g, E_L, Hd, I), rand_fp8(g, E_L, I, Hd)
    up_s, dn_s = rand_pow2(g, E_L, I, lo=-14, hi=-10), rand_pow2(g, E_L, Hd, lo=-12, hi=-8)
    nw = 1 + 0.1 * torch.randn(E_L, Hd, generator=g)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nsplit=usplit, qblocked=lr)
    lkw = dict(up_run=8192, nr_up=int(os.environ.get("EP_NR_UP", 4)), dn_qb=True, dn_run=8192,
               nr_dn=int(os.environ.get("EP_NR_DN", 4))) if lr else {}
    wd = [t.to(dev) for t in (ka["up"], ka["up_s2t"], ka["down"], dn_s, nw)]
    for T in Ts:
        RC = min(128, min(E_L, 8) * T)  # a token has 8 routes: at most min(E_L, 8) local ones
        x = torch.randn(T, Hd, generator=g).to(torch.bfloat16)
        xa = torch.cat([x, torch.zeros(1, Hd, dtype=torch.bfloat16)]).to(dev)
        fn = rt.compile(lambda *a: kern[2](*a, G=G, allrows=allrows, dn_early_max_ih=whole, usplit=usplit, dbg=dbg, **lkw))
        for n in ns:
            rec = dict(kernel="moe_ep_decode", dbg=dbg, nr=(lkw.get("nr_up"), lkw.get("nr_dn")), I=I, usplit=usplit, lr=lr, dn_early_max_ih=whole, allrows=allrows, T=T, n_active=n, G=G, RC=RC, core=os.environ.get("NEURON_RT_VISIBLE_CORES"))
            try:
                others = torch.tensor([e for e in range(E) if e not in local.tolist()])
                ids = torch.stack([others[torch.randperm(len(others), generator=g)[:8]] for _ in range(T)])
                ids[:, 0] = local[torch.arange(T) % n]
                if T >= 8 and n > 1:  # a second local expert for half the tokens (more routes, same experts)
                    ids[::2, 1] = local[(torch.arange(T)[::2] + 1) % n]
                w = (torch.rand(T, 8, generator=g) + 0.2).to(torch.bfloat16).float()
                tb0 = moe.ep_tables(ids, w, local, RC=RC, G=G)
                rec["routes"] = int((tb0["row_w"] > 0).sum())
                rec["items"] = int((tb0["item_dst"] < RC).any(1).sum())
                for R in reps:
                    # the item list repeated R times (same compact rows rewritten with the same values): the slope
                    # over R isolates the per-item cost from the per-call launch / epilogue on a wall clock
                    tb = dict(tb0)
                    n_it = int(tb0["n_iter"])
                    for kk in ("item_e", "item_src", "item_dst", "item_dst_tok"):
                        tb[kk] = torch.cat([tb0[kk][:n_it * G]] * R + [tb0[kk][n_it * G:]])
                    tb["n_iter"] = tb0["n_iter"] * R
                    dk = "item_dst_tok" if allrows else "item_dst"
                    args = [xa] + wd + [tb[k].to(dev) for k in ("item_e", "item_src", dk, "n_iter", "row_tok",
                                                                 "row_w", "row_slot")]
                    t0 = time.time()
                    y = fn(*args)
                    rt.wait(y)
                    rec["first_call_s"] = round(time.time() - t0, 2)
                    ref = routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
                    rec["rel_err"] = rt.rel_err(y.cpu(), ref)
                    tm = rt.bench(fn, *args, iters=iters, warm=5, inflight=8)
                    rec[f"latency_ms_r{R}"], rec[f"pipelined_ms_r{R}"] = tm.latency_ms, tm.pipelined_ms
                    if R == reps[0]:
                        rec["latency_ms"], rec["pipelined_ms"] = tm.latency_ms, tm.pipelined_ms
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[-800:]
            line = json.dumps(rec)
            print("ROW " + line, flush=True)
            if out:
                with open(out, "a") as f:
                    f.write(line + "\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="1,8,32,64")
    ap.add_argument("--n", default="1,2,3,4")
    ap.add_argument("--G", type=int, default=1)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chip-offset", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=2400)
    ap.add_argument("--out", default=None)
    ap.add_argument("--child", default=None)
    ap.add_argument("--allrows", action="store_true")
    ap.add_argument("--reps", default="1")
    ap.add_argument("--I", type=int, default=4096)
    ap.add_argument("--usplit", type=int, default=1)
    ap.add_argument("--lr", action="store_true", help="long-run DMA layouts (8 KiB up blocks, q-blocked down)")
    ap.add_argument("--whole", type=int, default=0, help="dn_early_max_ih (0 = off)")
    ap.add_argument("--dbg", type=int, default=0, help="1: no weight DMAs, 2: no weight matmuls (timing only)")
    a = ap.parse_args()
    ns = [int(v) for v in a.n.split(",")]
    if a.child:
        return child([int(v) for v in a.child.split(",")], ns, a.G, a.iters, a.out, a.allrows,
                     tuple(int(v) for v in a.reps.split(",")), a.I, a.whole, a.usplit, a.lr, a.dbg)
    Ts = [int(v) for v in a.T.split(",")]
    cores = parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", "")) or list(range(64))
    chips = sorted({c // 4 for c in cores})[a.chip_offset:a.chip_offset + a.workers]
    jobs = [(chip * 4, Ts[k::len(chips)]) for k, chip in enumerate(chips) if Ts[k::len(chips)]]

    def run(job):
        core, grp = job
        env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(core), NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{free_port()}")
        cmd = [sys.executable, "-m", "merlin.serving.ergo.neuron.bench.bench_moe_ep", "--child", ",".join(map(str, grp)), "--n", a.n,
               "--G", str(a.G), "--iters", str(a.iters)] + (["--allrows"] if a.allrows else []) + ["--reps", a.reps, "--I", str(a.I), "--whole", str(a.whole), "--usplit", str(a.usplit)] + (["--lr"] if a.lr else []) + ["--dbg", str(a.dbg)] + (["--out", a.out] if a.out else [])
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
            return dict(core=core, rc=p.returncode, err=p.stderr[-1500:] if p.returncode else "")
        except subprocess.TimeoutExpired:
            return dict(core=core, rc=-1, err="timeout")

    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        res = list(ex.map(run, jobs))
    print(json.dumps(dict(done=True, jobs=res)), flush=True)
    return 0 if all(r["rc"] == 0 for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
