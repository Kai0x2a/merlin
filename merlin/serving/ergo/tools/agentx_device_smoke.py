"""Device smoke of the Ergo service + the AgentX tasks' teacher-forced gate, one service launch (weights load once).

Runs inside an ergo-agentx-uc-c32 job on a commit that holds both the engine and the task (its evaluator and golden
records are read from .vibesys/tasks/<task>/, unchanged):

    python tools/agentx_device_smoke.py --out $VIBESYS_ARTIFACTS_DIR [--configs '[{}, {"block": 16}, ...]']

1. launch `python -m merlin.serving.ergo.service --profile C32 --meta-dir <ckpt>` (NeuronRunner: 64 rank processes, real shards)
2. smoke: a chat request (decoded), prefix reuse (cached_tokens > 0 on a repeat), POST /admin/reset (cached_tokens
   back to 0, /state.active_requests 0)
3. for each engine config (POST /admin/set, then /admin/reset): the task's `checks.tf_sequence` (tier A: zero flips,
   tier B: within budget) on the oracle + long golden records -> pass / fail with the flips
4. optionally one AgentX harness run (`--harness`, short window, --unsafe-override)
5. SIGTERM: the service must exit 0
Writes <out>/smoke.json and <out>/tf_<i>.json.

The prefix check's `same_text` (a repeat served from the prefix cache decodes the same text as the cold first request)
is informational, not a gate: the fr gate's margin tiers judge numerics. Known, explained `same_text: false` cases (do
not re-raise): FP8 global KV on C32 (diverge at token 14: FP8 KV numerics, j459 / j490), and the C1 profile with DSPARK
(diverge at token 13: a 0.12-nat near-tie against the FP32 CPU reference, dspark's j462 check; j503 the same).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import tempfile
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CKPT = "/scratch/models/ergo/fp8-row-kn"
MODEL = "Amazon-FMR/Ergo"


def http(base, path, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:2000]


def stream_chat(base, messages, n):
    body = dict(model=MODEL, messages=messages, max_completion_tokens=n, ignore_eos=True, stream=True,
                stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = dict(reasoning="", content="", usage=None)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            o = json.loads(line[6:])
            if o.get("usage"):
                out["usage"] = o["usage"]
            for c in o.get("choices", []):
                d = c.get("delta") or {}
                out["reasoning"] += d.get("reasoning_content") or ""
                out["content"] += d.get("content") or ""
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    # SIGTERM (a job's watchdog) -> SystemExit, so the finally below still stops the service (its own session)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/smoke"))
    ap.add_argument("--task", default="ergo-agentx-uc-c32")
    ap.add_argument("--profile", default="C32")
    ap.add_argument("--configs", default='[{}, {"block": 16}, {"block": 1, "moe_impl": "nki_decode"}]')
    ap.add_argument("--harness", action="store_true")
    ap.add_argument("--harness-duration", type=int, default=120, help="benchmark window, s")
    ap.add_argument("--harness-entries", type=int, default=2, help="dataset entries (traces)")
    ap.add_argument("--harness-concurrency", type=int, default=1)
    ap.add_argument("--harness-grace", type=int, default=30, help="benchmark grace period, s (the round contract: 600)")
    ap.add_argument("--harness-timeout", type=int, default=0, help="harness wall limit, s (0: 3600 + 2 x duration + grace)")
    ap.add_argument("--checks", default="fr", help="comma list per config: fr (decode-path gate), oracle")
    ap.add_argument("--harness-require-pass", action="store_true",
                    help="skip the harness when a config's gate check failed (no device time on an invalid run)")
    ap.add_argument("--tf-configs", default="0", help="comma list of config indexes that also run the teacher-forced "
                                                        "gate (1-token prefills: it never exercises decode)")
    ap.add_argument("--cases", default="", help="the task's answer cases after the gates, e.g. m64k_t1")
    ap.add_argument("--ready-timeout", type=float, default=3600)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(started=time.time())

    def save():
        (out / "smoke.json").write_text(json.dumps(res, indent=1, default=str))

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT), ERGO_CHECKPOINT=CKPT, ERGO_MODEL_DIR=CKPT, ERGO_META_DIR=CKPT)
    env.setdefault("ERGO_STEP_TRACE", str(out / "steps.jsonl"))  # engine step trace (rank 0), by default
    log = open(out / "service.log", "wb")
    def launch():
        return subprocess.Popen([sys.executable, "-m", "merlin.serving.ergo.service", "--profile", a.profile, "--host", "127.0.0.1",
                                 "--port", str(port), "--log-dir", str(out / "service"), "--meta-dir", CKPT],
                                cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    proc = launch()
    tries = 1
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
        save()
        # ---- smoke
        r = stream_chat(base, [{"role": "user", "content": "What is the capital of France? Answer in one word."}], 24)
        res["france"] = r
        long_msg = [{"role": "user", "content": "Here is a list:\n" + "".join(f"item {i}: value {i * 7}\n"
                                                                          for i in range(120)) + "What is item 17?"}]
        r1 = stream_chat(base, long_msg, 8)
        r2 = stream_chat(base, long_msg, 8)
        t1, t2 = r1["reasoning"] + r1["content"], r2["reasoning"] + r2["content"]
        res["prefix"] = dict(first=r1["usage"], repeat=r2["usage"], same_text=r1["reasoning"] == r2["reasoning"],
                             first_text=t1, repeat_text=t2,  # (where a cached repeat diverges, e.g. FP8 KV numerics)
                             diverge_at=next((i for i, (a, b) in enumerate(zip(t1, t2)) if a != b), None))
        res["reset"] = http(base, "/admin/reset", {})
        r3 = stream_chat(base, long_msg, 8)
        res["after_reset"] = dict(usage=r3["usage"], state=http(base, "/state")[1].get("active_requests"))
        save()
        # ---- the tasks' teacher-forced gate, per engine config
        ev = ROOT / ".vibesys/tasks" / a.task / "evaluator"
        sys.path.insert(0, str(ev))
        os.chdir(ROOT)
        import checks  # noqa: E402  (the task's evaluator, read-only)
        import evaluate  # noqa: E402
        refs, long_refs = evaluate.load_refs()
        tok = evaluate.tokenizer()
        res["tf"] = []
        for i, conf in enumerate(json.loads(a.configs)):
            entry = dict(config=conf)
            try:
                only = conf.get("_records")  # restrict fr to these records, run one after another (no batching)
                for k, v in conf.items():
                    if k.startswith("_"):
                        continue
                    entry.setdefault("set", []).append(http(base, "/admin/set", {"key": k, "value": v}))
                entry["reset"] = http(base, "/admin/reset", {})
                rows = {}

                def tlog(name, value, rows=rows):
                    rows[name] = value
                    (out / f"tf_{i}.json").write_text(json.dumps(dict(config=conf, **rows), default=str))
                for chk in a.checks.split(","):
                    t = time.time()
                    try:
                        if chk == "fr" and only:  # diagnosis: chosen records alone, sequentially
                            allr = {**{"oracle/" + k: v for k, v in refs.items()},
                                    **{"long/" + k: v for k, v in long_refs.items()}}
                            got = [checks.fr_record(base, tok, MODEL, n, allr[n]) for n in only]
                            tlog("fr", got)
                            entry["fr"] = dict(records=only, flips=[(f["record"], f["step"], f["tier"],
                                                                     round(f["margin"], 2)) for x in got
                                                                    for f in x["flips"]])
                        elif chk == "fr" and conf.get("_fr_batch"):  # diagnosis (engine2): these records only,
                            #   all at once (batched decode, as the gate), flips logged per record (tf_<i>.json)
                            sel = set(conf["_fr_batch"])
                            r1 = {k: v for k, v in refs.items() if "oracle/" + k in sel}
                            r2 = {k: v for k, v in long_refs.items() if "long/" + k in sel}
                            entry["fr"] = checks.fr_sequence(base, tok, r1, r2, MODEL, tlog)
                        elif chk == "fr":  # the decode-path gate: free-running greedy with restarts, tiers / budget
                            entry["fr"] = checks.fr_sequence(base, tok, refs, long_refs, MODEL, tlog)
                        elif chk == "oracle":  # greedy vs the oracle's leading tier-A tokens, EOS stop
                            entry["oracle"] = checks.oracle_checks(base, tok, refs, MODEL, tlog)
                    except AssertionError as e:
                        entry[chk] = dict(passed=False, error=str(e)[:3000])
                    entry[chk + "_seconds"] = round(time.time() - t, 1)
                    save()
                if str(i) in a.tf_configs.split(","):
                    t = time.time()
                    try:
                        tfr = conf.get("_tf_records")  # a subset: oracle/<name> / long/<name> (operator: a few examples)
                        r1 = {k: v for k, v in refs.items() if not tfr or "oracle/" + k in tfr}
                        r2 = {k: v for k, v in long_refs.items() if not tfr or "long/" + k in tfr}
                        entry["result"] = checks.tf_sequence(base, tok, r1, r2, MODEL, tlog)
                    except AssertionError as e:
                        entry["result"] = dict(passed=False, error=str(e)[:3000])
                    entry["seconds"] = round(time.time() - t, 1)
            except Exception as e:  # noqa: BLE001
                entry["error"] = f"{type(e).__name__}: {e}"[:2000]
            try:  # the replica's scheduler stats after this config (the worker reports them once a second), e.g.
                #   dspark's spec_steps / spec_accepted / spec_tokens / lsyncs next to decode_steps / decode_tokens
                time.sleep(1.5)
                entry["state"] = http(base, "/state")[1]
            except Exception:  # noqa: BLE001
                pass
            res["tf"].append(entry)
            save()
        # ---- answer cases (e.g. m64k_t1) in the same launch
        if a.cases:
            import answers  # noqa: E402  (the task's evaluator, read-only)
            http(base, "/admin/reset", {})
            cases = answers.load_cases(tok)
            res["cases"] = []
            for name in a.cases.split(","):
                c = cases[name]
                t = time.time()
                try:
                    r = checks.completion(base, MODEL, c["prompt_text"], answers.NEW_TOKENS)
                    row = dict(name=name, prompt_tokens=c["prompt_tokens"], text=r.get("text"), ttft_s=r.get("ttft_s"),
                               seconds=r.get("seconds"))
                    try:
                        checks.answer_verdict(c, r)
                        row["passed"] = True
                    except AssertionError as e:
                        row["passed"], row["error"] = False, str(e)[:600]
                except Exception as e:  # noqa: BLE001
                    row = dict(name=name, passed=False, error=f"{type(e).__name__}: {e}"[:600])
                row["wall_s"] = round(time.time() - t, 1)
                res["cases"].append(row)
                save()
        # ---- one harness run (optional)
        failed = [k for e in res.get("tf", []) for k in a.checks.split(",") + ["result"]
                  if isinstance(e.get(k), dict) and e[k].get("passed") is False] + [
            "error" for e in res.get("tf", []) if e.get("error")]
        if a.harness and a.harness_require_pass and failed:
            res["harness_skipped"] = f"gate failed: {sorted(set(failed))}"
            save()
        elif a.harness:
            http(base, "/admin/reset", {})
            hdir = out / "agentx"
            cmd = [os.environ.get("AGENTX_VENV", "/opt/agentx/venv") + "/bin/agentx", "profile", "--url", base,
                   "--endpoint", "/v1/chat/completions", "--model", MODEL, "--tokenizer", CKPT, "--concurrency",
                   str(a.harness_concurrency),
                   "--public-dataset", "semianalysis_cc_traces_weka_062126", "--random-seed", "42",
                   "--num-dataset-entries", str(a.harness_entries), "--benchmark-duration", str(a.harness_duration),
                   "--benchmark-grace-period", str(a.harness_grace),
                   "--output-artifact-dir", str(hdir), "--ui-type", "simple", "--unsafe-override"]
            henv = dict(os.environ, HF_HOME=os.environ.get("AGENTX_HF_HOME", "/opt/agentx/hf"), HF_HUB_OFFLINE="1",
                        HF_DATASETS_OFFLINE="1", AIPERF_DATASET_MMAP_CACHE_DIR=os.environ.get("SMOKE_MMAP_DIR") or tempfile.mkdtemp(prefix="aiperf-mmap-"))  # (outside --out: the job's artifacts stay small, no cleanup)
            henv.pop("PYTHONPATH", None)
            try:
                with open(out / "harness.log", "w") as hl:
                    rc = subprocess.run(cmd, stdout=hl, stderr=subprocess.STDOUT, env=henv,
                                        timeout=a.harness_timeout or (3600 + 2 * a.harness_duration
                                                                      + a.harness_grace)).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            res["harness_rc"] = rc
            time.sleep(1.5)
            res["harness_state"] = http(base, "/state")[1]  # scheduler counters after the run (dspark acceptance,
            save()  #                                         admission waits, ...), also after a harness timeout
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}"
        save()
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            res["service_exit"] = proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            res["service_exit"] = "killed"
        save()
    print(json.dumps({k: res.get(k) for k in ("ready_s", "france", "prefix", "after_reset", "service_exit")},
                     default=str)[:3000])
    for e in res.get("tf", []):
        print(json.dumps(dict(config=e["config"], fr=e.get("fr"), oracle=e.get("oracle"), tf=e.get("result"),
                              error=e.get("error")), default=str)[:2500])
    return 0 if "error" not in res else 1


if __name__ == "__main__":
    sys.exit(main())
