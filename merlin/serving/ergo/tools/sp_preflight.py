"""Cheap sequence-parallel prefill preflight on device: the service on a few real layers (fast steps, same layout and
shapes as the full model) with sp_prefill=1, cold prompts (prefix cache reset before each) at every prompt length the
task's gates send cold plus tail lengths around the SP step, with the engine step trace on. A hang shows up in minutes
with the exact step (steps.jsonl) instead of burning a full-model load (j198).

    ERGO_PROFILE_OVERRIDES=sp_prefill=1 python tools/sp_preflight.py --out DIR [--layers 4] [--task ergo-agentx-uc-c32]

First a decode probe (a cold 100-token prompt, 300 new tokens: decode past global pages 1 and 2). Lengths: every oracle / long record's prompt (the fr gate's first, cold, request), the tf gate's prompt lengths reduced
to one per (length mod 4096) (the shortest), and 4096 k + r for k in 0, 1, 3 and r in 1..9, plus 4095 / 4097 / 8191 /
8193. Each request: POST /admin/reset, then a 2-token completion on random token ids. Then --concurrent cold requests at once
(40 new tokens each: decode rows in several DP groups per step). Exit 1 on the first request that
fails or exceeds --request-timeout (the service is then stopped). Writes DIR/preflight.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CKPT = "/scratch/models/ergo/fp8-row-kn"
MODEL = "Amazon-FMR/Ergo"


def http(base, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:2000]


def gate_lengths(task: str) -> dict:
    ev = ROOT / ".vibesys/tasks" / task / "evaluator"
    if not ev.is_dir():
        return {}
    sys.path.insert(0, str(ev))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        import checks  # noqa: E402  (the task's evaluator, read-only)
        import evaluate  # noqa: E402
        refs, long_refs = evaluate.load_refs()
        fr = sorted({len(r["prompt_ids"]) for r in list(refs.values()) + list(long_refs.values())})
        tf_all = sorted({len(p["prompt_ids"]) + p["step"] for p in checks.tf_positions(refs, long_refs)})
    finally:
        os.chdir(cwd)
    tf = {}
    for n in tf_all:
        tf.setdefault(n % 4096, n)
    return dict(fr=fr, tf=sorted(tf.values()), tf_distinct=len(tf_all))


def main() -> int:
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/sp_preflight"))
    ap.add_argument("--task", default="ergo-agentx-uc-c32")
    ap.add_argument("--profile", default="C32")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--shards", default="/scratch/models/ergo/shards-v1-c32")
    ap.add_argument("--max-len", type=int, default=262144, help="skip longer gate prompts (time)")
    ap.add_argument("--request-timeout", type=float, default=600)
    ap.add_argument("--lengths", default="", help="explicit prompt lengths (comma list) instead of the gate's")
    ap.add_argument("--decode-probe", type=int, default=300, help="first: a cold 100-token prompt decoding N tokens "
                    "(past global pages 1 and 2: j202's decode hang at the first token of page 1); 0 = off")
    ap.add_argument("--concurrent", type=int, default=8, help="then N cold requests at once (mixed prefill / decode "
                    "rows over the DP groups: j206 hung at its first multi-request decode step); 0 = off")
    ap.add_argument("--root", default="", help="run the service from another source tree (bisection; cwd + PYTHONPATH)")
    ap.add_argument("--ready-timeout", type=float, default=3600)
    ap.add_argument("--no-dspark", action="store_true", help="dspark_n=0 (default: the profile's DSPARK drafter; on a "
                    "truncated engine its missing target layers are zero captures - garbage drafts, exact tokens - so "
                    "the preflight exercises the verify path at accept ~0; j354: clean on device)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    over = os.environ.get("ERGO_PROFILE_OVERRIDES", "")
    if a.no_dspark and "dspark_n=" not in over:
        over = ",".join(filter(None, [over, "dspark_n=0"]))
    res = dict(started=time.time(), overrides=over, dspark=not a.no_dspark and "dspark_n=0" not in over)

    def save():
        (out / "preflight.json").write_text(json.dumps(res, indent=1, default=str))

    if a.lengths:
        g, lengths = {}, [int(x) for x in a.lengths.split(",")]
    else:
        g = gate_lengths(a.task)
        synth = sorted({4096 * k + r for k in (0, 1, 3) for r in range(1, 10)} | {4095, 4097, 8191, 8193})
        lengths = sorted({n for n in g.get("fr", []) + g.get("tf", []) + synth if n <= a.max_len})
    root = Path(a.root).resolve() if a.root else ROOT
    res.update(gate=g, lengths=lengths)
    save()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, PYTHONPATH=str(root), ERGO_CHECKPOINT=CKPT, ERGO_MODEL_DIR=CKPT, ERGO_META_DIR=CKPT,
               ERGO_WEIGHTS=f"shards:{a.shards}:{a.layers}", ERGO_PROFILE_OVERRIDES=over)
    env.setdefault("ERGO_STEP_TRACE", str(out / "steps.jsonl"))
    log = open(out / "service.log", "wb")
    def launch():
        return subprocess.Popen([sys.executable, "-m", "merlin.serving.ergo.service", "--profile", a.profile, "--host", "127.0.0.1",
                                 "--port", str(port), "--log-dir", str(out / "service"), "--meta-dir", CKPT],
                                cwd=str(root), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    proc = launch()
    tries = 1
    rc = 0
    try:
        t0 = time.time()
        while time.time() - t0 < a.ready_timeout:
            if proc.poll() is not None:
                res.setdefault("start_failures", []).append(proc.returncode)
                if tries >= 2:  # one retry: a transient 'posix_spawn failed: Bad address' in warm-up (j170 / j236)
                    raise RuntimeError(f"service exited {proc.returncode} during start-up (twice)")
                tries += 1
                proc = launch()
                continue
            try:
                if http(base, "/health", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(5)
        else:
            raise TimeoutError("service not ready")
        res["ready_s"] = round(time.time() - t0, 1)
        res["config"] = http(base, "/config")[1]
        rng = random.Random(5)
        res["requests"] = []
        plan = ([(100, a.decode_probe)] if a.decode_probe else []) + [(n, 2) for n in lengths]
        for n, new in plan:
            http(base, "/admin/reset", {})
            ids = [rng.randrange(1000, 250000) for _ in range(n)]
            t = time.time()
            try:
                st, body = http(base, "/v1/completions", dict(model=MODEL, prompt=ids, max_tokens=new, temperature=0,
                                                              ignore_eos=True), timeout=a.request_timeout)
            except OSError as e:  # timeout: the engine hung (see steps.jsonl)
                st, body = None, f"{type(e).__name__}: {e}"
            row = dict(len=n, new=new, mod4096=n % 4096, status=st, s=round(time.time() - t, 2))
            if st == 200 and isinstance(body, dict):
                row["completion_tokens"] = (body.get("usage") or {}).get("completion_tokens")
                row["text"] = ((body.get("choices") or [{}])[0].get("text") or "")[:4000]  # A/B token comparison
            if st != 200:
                row["error"] = str(body)[:500]
            res["requests"].append(row)
            save()
            if st != 200:
                rc = 1
                break
        if rc == 0 and a.concurrent:  # concurrent cold requests: 60-1000-token prompts, 40 new tokens each
            import concurrent.futures as cf
            http(base, "/admin/reset", {})
            lens = [60 + (i * 137) % 940 for i in range(a.concurrent)]

            def one(n):
                ids = [rng.randrange(1000, 250000) for _ in range(n)]
                t = time.time()
                try:
                    st, body = http(base, "/v1/completions", dict(model=MODEL, prompt=ids, max_tokens=40, temperature=0,
                                                                  ignore_eos=True), timeout=a.request_timeout)
                except OSError as e:
                    st, body = None, f"{type(e).__name__}: {e}"
                row = dict(len=n, new=40, concurrent=True, status=st, s=round(time.time() - t, 2))
                if st != 200:
                    row["error"] = str(body)[:500]
                return row
            with cf.ThreadPoolExecutor(a.concurrent) as ex:
                rows = list(ex.map(one, lens))
            res["requests"] += rows
            save()
            if any(r["status"] != 200 for r in rows):
                rc = 1
        res["passed"] = rc == 0
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        rc = 1
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            res["service_exit"] = proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            res["service_exit"] = "killed"
        res["steps"] = step_summary(env["ERGO_STEP_TRACE"])
        save()
    print(json.dumps({k: res.get(k) for k in ("ready_s", "passed", "error", "service_exit")}, default=str))
    print("requests:", len(res.get("requests", [])), "of", len(lengths), "last:", (res.get("requests") or [None])[-1])
    st = res.get("steps") or {}
    print("steps:", json.dumps({k: st.get(k) for k in ("decode", "prefill", "slow_total_s")}),
          "slow:", json.dumps(st.get("slow_steps", [])[:8]))
    return rc


# j169's tree (j204, 4 real layers, C32): the 300-token decode probe in 10.33 s with no on-demand compile = 34.4 ms per
# decode step; j204 main + static decode: 33.7 ms per step after one 41 s on-demand compile (the Br 1 real-row graph)
J169_DECODE_MS = 34.4


def step_summary(path) -> dict:
    """Per-step engine times from the step trace (ERGO_STEP_TRACE): steady decode ms (steps < 1 s: median / p90 /
    vs j169) and the slow steps (> 1 s: on-demand compiles / NEFF loads) with their rows."""
    try:
        lines = [json.loads(x) for x in open(path)]
    except OSError:
        return {}
    cur, rows = None, []
    for x in lines:
        if "step" in x:
            cur = x
        elif "done" in x and cur is not None:
            rows.append((cur.get("kind"), cur.get("seqs") or [], float(x.get("s", 0))))
    out = {}
    for kind in ("decode", "prefill"):
        t = sorted(s for k, _, s in rows if k == kind and s < 1.0)
        if t:
            out[kind] = dict(n=len(t), median_ms=round(1000 * t[len(t) // 2], 1),
                             p90_ms=round(1000 * t[min(len(t) - 1, int(0.9 * len(t)))], 1))
    if "decode" in out:
        out["decode"]["vs_j169_wall"] = round(out["decode"]["median_ms"] / J169_DECODE_MS, 2)
    slow = [dict(kind=k, s=round(s, 1), rows=len(q), seq0=q[0][:5] if q else None) for k, q, s in rows if s >= 1.0]
    out["slow_steps"] = slow[:40]
    out["slow_total_s"] = round(sum(r["s"] for r in slow), 1)
    return out


if __name__ == "__main__":
    sys.exit(main())
