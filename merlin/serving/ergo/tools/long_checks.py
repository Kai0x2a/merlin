"""The AgentX task's answer-checked long-context cases through the Ergo service on device (engine2, CP4 bring-up).

Runs inside a device job on a commit that also carries the task's evaluator (read-only copy of
`.vibesys/tasks/<task>/`): launches `python -m merlin.serving.ergo.service --profile C32` (64 ranks, real weights), then
  1. per engine config (POST /admin/set + /admin/reset): the ~64k answer case m64k_t1 (CP: its pages span the 4 stripes)
     -> CP inside block-16 decode regions and with the NKI MoE decode path, one load;
  2. with --answers-config: the beyond-256k cases v400k_t1 (cold), v400k_t2 (follow-up turn: prefix reuse, TTFT <=
     0.5 x cold), v900k_needle, v900k_passkey, each judged by the evaluator's `answer_verdict` (code present, no other
     code of its session), every case run even if an earlier one fails.
Writes <out>/long.json.

    python tools/long_checks.py --out $VIBESYS_ARTIFACTS_DIR [--configs '[{}, {"block": 16}]'] [--cases v400k_t1,...]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # ergo (HBM readout, needle builder)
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


def main() -> int:
    # SIGTERM (a job's watchdog) -> SystemExit, so the finally below still stops the service (its own session)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/long"))
    ap.add_argument("--task", default="ergo-agentx-uc-c32")
    ap.add_argument("--profile", default="C32")
    ap.add_argument("--configs", default='[{}, {"block": 16}, {"block": 1, "moe_impl": "nki_decode"}]')
    ap.add_argument("--config-case", default="m64k_t1")
    ap.add_argument("--answers-config", default="{}")
    ap.add_argument("--cases", default="v400k_t1,v400k_t2,v900k_needle,v900k_passkey")
    ap.add_argument("--synthetic", type=int, default=0,
                    help="N > 0: also one needle chat request of ~N prompt tokens (cp_check.needle_prompt, 16 output)")
    ap.add_argument("--ready-timeout", type=float, default=3600)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(started=time.time(), configs=[], answers=[])

    def save():
        (out / "long.json").write_text(json.dumps(res, indent=1, default=str))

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
                if tries >= 2:  # one retry (j170: a transient 'posix_spawn failed: Bad address' in warm-up compiles)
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
        ev = ROOT / ".vibesys/tasks" / a.task / "evaluator"
        sys.path.insert(0, str(ev))
        os.chdir(ROOT)
        import answers  # noqa: E402  (the task's evaluator, read-only)
        import checks  # noqa: E402
        import evaluate  # noqa: E402
        tok = evaluate.tokenizer()
        cases = answers.load_cases(tok)
        res["case_tokens"] = {k: v["prompt_tokens"] for k, v in cases.items()}
        save()

        def run_case(name):
            c = cases[name]
            t = time.time()
            try:
                r = checks.completion(base, MODEL, c["prompt_text"], answers.NEW_TOKENS)
                row = dict(name=name, prompt_tokens=c["prompt_tokens"], text=r.get("text"), ttft_s=r.get("ttft_s"),
                           seconds=r.get("seconds"),
                           cached_tokens=((r.get("usage") or {}).get("prompt_tokens_details") or {}).get(
                               "cached_tokens"))
                try:
                    checks.answer_verdict(c, r)
                    row["passed"] = True
                except AssertionError as e:
                    row["passed"], row["error"] = False, str(e)[:600]
            except Exception as e:  # noqa: BLE001
                row = dict(name=name, passed=False, error=f"{type(e).__name__}: {e}"[:600])
            row["wall_s"] = round(time.time() - t, 1)
            row["hbm_core0"] = hbm_now()
            return row

        def hbm_now():
            try:
                from merlin.serving.ergo.neuron.engine.bringup import hbm
                h = hbm(0)
                return {k: round(h.get(k, 0) / 2**30, 3) for k in ("total", "tensors", "model_code",
                                                                    "model_shared_scratchpad", "dma_rings")}
            except Exception as e:  # noqa: BLE001
                return repr(e)

        def setconf(conf):
            got = [http(base, "/admin/set", {"key": k, "value": v}) for k, v in conf.items()]
            return got, http(base, "/admin/reset", {})

        for conf in json.loads(a.configs):
            entry = dict(config=conf)
            entry["set"], entry["reset"] = setconf(conf)
            entry["case"] = run_case(a.config_case)
            res["configs"].append(entry)
            save()
        if a.cases:
            res["answers_config"] = json.loads(a.answers_config)
            res["answers_set"] = setconf(res["answers_config"])
            for name in a.cases.split(","):
                res["answers"].append(run_case(name))
                save()
            t1 = next((x for x in res["answers"] if x["name"] == "v400k_t1"), None)
            t2 = next((x for x in res["answers"] if x["name"] == "v400k_t2"), None)
            if t1 and t2 and t1.get("ttft_s") and t2.get("ttft_s"):
                res["reuse_ttft_ratio"] = round(t2["ttft_s"] / t1["ttft_s"], 4)
                res["reuse_ok"] = res["reuse_ttft_ratio"] <= answers.REUSE_TTFT_RATIO
        if a.synthetic:
            from merlin.serving.ergo.neuron.engine.cp_check import needle_prompt
            from merlin.serving.ergo.service.tokenizer import ErgoTokenizer
            stok = ErgoTokenizer(CKPT)
            n = a.synthetic
            ids, code, name = needle_prompt(stok, n, 0.5, seed=7)
            ids, code, name = needle_prompt(stok, int(n * n / len(ids)), 0.5, seed=7)  # rescale to the target
            row = dict(name=f"synthetic_{n}", prompt_tokens=len(ids), code=code)
            t = time.time()
            try:
                r = checks.completion(base, MODEL, stok.decode(ids), 16)
                row.update(text=r.get("text"), ttft_s=r.get("ttft_s"), usage=r.get("usage"),
                           passed=code in (r.get("text") or ""))
            except Exception as e:  # noqa: BLE001
                row.update(passed=False, error=f"{type(e).__name__}: {e}"[:600])
            row["wall_s"] = round(time.time() - t, 1)
            row["hbm_core0"] = hbm_now()
            res["synthetic"] = row
            save()
        res["state"] = http(base, "/state")[1]
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}"
    finally:
        save()
        proc.send_signal(signal.SIGTERM)
        try:
            res["service_exit"] = proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            res["service_exit"] = "killed"
        save()
    print(json.dumps({k: res.get(k) for k in ("ready_s", "configs", "answers", "reuse_ttft_ratio", "error")},
                     default=str)[:6000])
    return 0 if "error" not in res else 1


if __name__ == "__main__":
    sys.exit(main())
