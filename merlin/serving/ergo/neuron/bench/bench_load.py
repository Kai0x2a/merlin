"""Device job: load every rank's weights to its NeuronCore in parallel (one process per core) and measure load time,
GB/s and the HBM each core then holds (driver sysfs counters), vs the planned bytes in shards.json.

    python -m merlin.serving.ergo.neuron.bench.bench_load --shards /scratch/models/ergo/shards-c32-v0 --exclude 16-31 \
        --out $VIBESYS_ARTIFACTS_DIR/load.jsonl

Rank r runs on core r (layout world 64). Cores come from NEURON_RT_VISIBLE_CORES (the CLI's list) minus --exclude.
Each child streams its entries (ergo.weights.shard.load_rank) to neuron:0, checks a sample of tensors round-trip
bit-exactly, reports, then waits until the parent has read the HBM counters of all cores.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import subprocess
import sys
import time

SYS = "/sys/devices/virtual/neuron_device"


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


def hbm_snapshot() -> dict:
    """{device: {"<category>.<present|peak|total>": bytes summed over its physical cores}} from the driver's sysfs
    counters (device_mem/<category>/{present,peak,total} and device_mem/{present,peak,total}). On driver 2.31 the
    weights of a loaded rank show in `tensors.peak` (and the device-level `peak`); `present` stays near 0."""
    out = {}
    for dev in sorted(glob.glob(f"{SYS}/neuron*")):
        d = int(os.path.basename(dev)[6:])
        cats = {}
        for core in glob.glob(f"{dev}/neuron_core*/stats/memory_usage/device_mem"):
            for f in glob.glob(f"{core}/*/*") + glob.glob(f"{core}/*"):
                if not os.path.isfile(f):
                    continue
                rel = os.path.relpath(f, core).replace("/", ".")
                try:
                    cats[rel] = cats.get(rel, 0) + int(open(f).read().strip() or 0)
                except (OSError, ValueError):
                    pass
        if cats:
            cats["sum"] = cats.get("peak", 0)
            out[d] = cats
    return out


def child(shards: str, rank: int, readers: int, verify: int) -> int:
    import torch

    from merlin.serving.ergo.neuron import runtime as rt
    from merlin.serving.ergo.weights.shard import LoadStats, ShardSet, _read_strided, load_rank

    dev = rt.device(0)
    st = LoadStats()
    t0 = time.time()
    w = load_rank(shards, rank, device=dev, readers=readers, stats=st)
    rec = dict(rank=rank, core=os.environ.get("NEURON_RT_VISIBLE_CORES"), load=st.to_dict(), tensors=len(w),
               import_and_load_s=time.time() - t0)
    ss = ShardSet(shards)
    ents = ss.entries(rank)
    bad = []
    step = max(1, len(ents) // max(verify, 1))
    for e in ents[::step][:verify] + ents[-1:]:
        if e.sl:
            ref = _read_strided(ss.path(e), e).contiguous().view(torch.uint8).reshape(-1)
        else:
            with open(ss.path(e), "rb") as f:
                f.seek(e.offset)
                ref = torch.frombuffer(bytearray(f.read(e.nbytes)), dtype=torch.uint8)
        got = w[e.name].cpu().contiguous().view(torch.uint8).reshape(-1)
        if not torch.equal(got, ref):
            bad.append(e.name)
    rec["verified"] = min(verify, len(ents)) + 1
    rec["bad"] = bad
    print("LOADED " + json.dumps(rec), flush=True)
    sys.stdin.readline()  # hold the weights until the parent has read the HBM counters
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="/scratch/models/ergo/shards-c32-v0")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--ranks", default="", help="default: rank = core for every used core")
    ap.add_argument("--readers", type=int, default=4)
    ap.add_argument("--verify", type=int, default=24)
    ap.add_argument("--out", default="load.jsonl")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()
    if a.child:
        sys.exit(child(a.shards, a.rank, a.readers, a.verify))

    ex = set(parse_cores(a.exclude))
    cores = [c for c in parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES", "0")) if c not in ex]
    ranks = parse_cores(a.ranks) if a.ranks else cores
    plan = json.load(open(os.path.join(a.shards, "shards.json")))
    before = hbm_snapshot()
    procs = []
    logd = os.path.join(os.path.dirname(os.path.abspath(a.out)), "load-logs")
    os.makedirs(logd, exist_ok=True)
    t0 = time.time()
    for c, r in zip(cores, ranks):
        env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(c), NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{free_port()}",
                   OMP_NUM_THREADS="2")
        procs.append((c, r, subprocess.Popen([sys.executable, "-m", "merlin.serving.ergo.neuron.bench.bench_load", "--child",
                                              "--shards", a.shards, "--rank", str(r), "--readers", str(a.readers),
                                              "--verify", str(a.verify)],
                                             env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=open(os.path.join(logd, f"rank-{r:02d}.err"), "w"), text=True)))
    recs = []
    for c, r, p in procs:
        line = ""
        while True:
            line = p.stdout.readline()
            if not line or line.startswith("LOADED "):
                break
        if line.startswith("LOADED "):
            rec = json.loads(line[7:])
            rec["done_at_s"] = time.time() - t0
            recs.append(rec)
        else:
            recs.append(dict(rank=r, core=c, error=open(os.path.join(logd, f"rank-{r:02d}.err")).read()[-3000:]))
    wall = time.time() - t0
    after = hbm_snapshot()
    for _, _, p in procs:
        try:
            p.stdin.write("\n")
            p.stdin.flush()
        except BrokenPipeError:
            pass
    rcs = [p.wait(timeout=120) for _, _, p in procs]
    ok = [r for r in recs if "error" not in r and not r.get("bad")]
    tot = sum(r["load"]["bytes"] for r in ok)
    per_dev = {}
    for d in after:
        delta = {k: after[d].get(k, 0) - before.get(d, {}).get(k, 0) for k in after[d]}
        per_dev[d] = {"after": after[d], "delta": delta}
    planned = {int(r): v["hbm_bytes"] for r, v in plan["ranks"].items()}
    summary = dict(kind="summary", cores=len(cores), ok=len(ok), wall_s=wall, bytes=tot, agg_gbps=tot / wall / 1e9,
                   max_rank_wall_s=max((r["load"]["wall_s"] for r in ok), default=None),
                   median_rank_gbps=sorted(r["load"]["gbps_wall"] for r in ok)[len(ok) // 2] if ok else None,
                   rcs=rcs, planned_rank0=planned.get(0), hbm=per_dev)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps(summary) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "hbm"}))
    for d in sorted(per_dev):
        print(f"device {d}: tensors peak {per_dev[d]['after'].get('tensors.peak', 0) / 1e9:.3f} GB, device_mem peak "
              f"{per_dev[d]['after'].get('peak', 0) / 1e9:.3f} GB (4 ranks)")
    for r in recs:
        if "error" in r or r.get("bad"):
            print("FAIL", json.dumps(r)[:2000])
    sys.exit(0 if len(ok) == len(cores) else 1)


if __name__ == "__main__":
    main()
