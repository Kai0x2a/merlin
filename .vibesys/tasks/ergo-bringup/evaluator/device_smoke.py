"""Device smoke: run the tiny NKI kernel on every NeuronCore the job got, one process per core (the TorchNeuron lite
runtime loads a compiled NEFF on one logical core per process), and check it is exact.

    device_smoke.py [--cores N] [--time ITERS]

Parent: reads NEURON_RT_VISIBLE_CORES (the CLI's comma list), runs the first core alone (compiles, fills the compile
cache), then the rest in parallel, each child with NEURON_RT_VISIBLE_CORES=<that core> and its own
NEURON_RT_ROOT_COMM_ID. Prints one JSON line {"ok", "cores", "failed", ...}; exit 0 only if every core passed.
`--time N` also times N synced calls on the first core (median_ms, p90_ms)."""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_cores(v: str) -> list[int]:
    out = []
    for part in v.split(","):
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


def child(time_iters: int) -> int:
    """Run on neuron:0 of this process (one visible core)."""
    sys.path.insert(0, HERE)
    import nki
    import torch
    import libtorch_neuronx_lite  # noqa: F401  the "neuron" device
    from libtorch_neuronx_lite.compile.native_backend import register
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from smoke_kernel import add_scalar

    kern = wrap_nki(nki.jit(add_scalar))
    fn = torch.compile(lambda x: kern[2](x, 2.5), backend=register(), fullgraph=True, dynamic=False)
    x = torch.arange(128 * 256, dtype=torch.float32).reshape(128, 256) / 7.0
    xd = x.to("neuron:0")
    got = fn(xd).cpu()
    rec = dict(exact=bool(torch.equal(got, x + 2.5)), max_abs=float((got - (x + 2.5)).abs().max()))
    if time_iters and rec["exact"]:
        for _ in range(5):
            fn(xd).reshape(-1)[:1].cpu()
        ts = []
        for _ in range(time_iters):
            t0 = time.perf_counter()
            fn(xd).reshape(-1)[:1].cpu()
            ts.append((time.perf_counter() - t0) * 1e3)
        rec["median_ms"] = statistics.median(ts)
        rec["p90_ms"] = sorted(ts)[int(0.9 * (len(ts) - 1))]
    print("SMOKE " + json.dumps(rec), flush=True)
    return 0 if rec["exact"] else 1


def run_core(core: int, time_iters: int, timeout: float) -> dict:
    env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(core), NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{free_port()}")
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", "--time", str(time_iters)],
                           env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(core=core, ok=False, err="timeout", s=round(time.time() - t0, 1))
    line = [l for l in p.stdout.splitlines() if l.startswith("SMOKE ")]
    rec = dict(core=core, rc=p.returncode, s=round(time.time() - t0, 1))
    if line:
        rec.update(json.loads(line[-1][6:]))
    rec["ok"] = p.returncode == 0 and rec.get("exact", False)
    if not rec["ok"]:
        rec["err"] = (p.stderr or p.stdout)[-1500:]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=0, help="cores to test (0: all visible)")
    ap.add_argument("--time", type=int, default=0, help="synced timing calls on the first core")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()
    if args.child:
        return child(args.time)
    cores = parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", ""))
    if args.cores:
        cores = cores[:args.cores]
    t0 = time.time()
    results = [run_core(cores[0], args.time, args.timeout)] if cores else []
    if len(cores) > 1:
        with ThreadPoolExecutor(max_workers=32) as ex:
            results += list(ex.map(lambda c: run_core(c, 0, args.timeout), cores[1:]))
    failed = [r for r in results if not r["ok"]]
    rec = dict(ok=bool(cores) and not failed, cores=len(cores), visible=os.environ.get("NEURON_RT_VISIBLE_CORES"),
               failed=failed[:8], n_failed=len(failed), first_core_s=results[0]["s"] if results else None,
               total_s=round(time.time() - t0, 1))
    if results and "median_ms" in results[0]:
        rec["median_ms"], rec["p90_ms"] = results[0]["median_ms"], results[0]["p90_ms"]
    print(json.dumps(rec), flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
