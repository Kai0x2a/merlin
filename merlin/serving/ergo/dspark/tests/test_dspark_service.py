"""The real service (frontend + worker + DSparkScheduler) on the CP spec stub runner (ergo/dspark/stub.py, profile STUB
with dspark_n): streamed outputs equal plain greedy (the stub model), max_tokens cuts, EOS cuts inside verify steps, a
client disconnect mid-spec, concurrent requests (spec pauses and resumes)."""

from __future__ import annotations

import json
import random
import threading
import time
import urllib.request

import pytest

from merlin.serving.ergo.tests.test_service_stub import META, MODEL, Service, get, stream  # noqa: F401  (skips without the tokenizer)

pytestmark = pytest.mark.skipif(META is None or not (META / "tokenizer.json").is_file(), reason="no Ergo tokenizer")

OVR = "dspark_n=3,sp_prefill=true"


@pytest.fixture(scope="module")
def tok():
    from merlin.serving.ergo.service.tokenizer import ErgoTokenizer
    return ErgoTokenizer(META)


def _svc(tmp, **env):
    s = Service(tmp, ERGO_PROFILE_OVERRIDES=OVR, **env)
    s.wait_ready()
    return s


def test_service_dspark_exact_cuts_disconnect(tmp_path, tok):
    from merlin.serving.ergo.dspark.stub import expected
    s = _svc(tmp_path)
    try:
        cfg = get(s.base, "/config")
        assert cfg["profile"]["dspark_n"] == 3, cfg["profile"]
        rng = random.Random(11)
        # lone requests (verify steps), several max_tokens (cuts inside a block)
        for i, mt in enumerate((1, 2, 7, 40)):
            p = [rng.randrange(1000, 30000) for _ in range(300 + 400 * i)]
            r = stream(s.base, "/v1/completions", dict(model=MODEL, prompt=p, max_tokens=mt, ignore_eos=True,
                                                       stream_options={"include_usage": True}))
            assert r["usage"]["completion_tokens"] == mt and r["finish_reason"] == "length", r
            assert r["text"] == tok.decode(expected(p, mt, stop_on_eos=False)), mt
        # a client that disconnects mid-stream (cancel while speculating), then a fresh request
        p = [rng.randrange(1000, 30000) for _ in range(900)]
        body = json.dumps(dict(model=MODEL, prompt=p, max_tokens=400, ignore_eos=True, stream=True)).encode()
        req = urllib.request.Request(s.base + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            for k, line in enumerate(resp):
                if k > 20:
                    break  # close the connection mid-stream
        time.sleep(0.5)
        q = [rng.randrange(1000, 30000) for _ in range(500)]
        r = stream(s.base, "/v1/completions", dict(model=MODEL, prompt=q, max_tokens=25, ignore_eos=True))
        assert r["text"] == tok.decode(expected(q, 25, stop_on_eos=False))
        # concurrent staggered requests: speculation pauses while several run, resumes when one is left
        prompts = [[rng.randrange(1000, 30000) for _ in range(rng.randrange(50, 1500))] for _ in range(6)]
        out = [None] * len(prompts)

        def one(i):
            time.sleep(0.03 * i)
            out[i] = stream(s.base, "/v1/completions", dict(model=MODEL, prompt=prompts[i], max_tokens=15 + 3 * i,
                                                              ignore_eos=True))
        th = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        for t in th:
            t.start()
        for t in th:
            t.join(timeout=300)
        for i, r in enumerate(out):
            assert r is not None and r["text"] == tok.decode(expected(prompts[i], 15 + 3 * i, stop_on_eos=False)), i
        st = None
        for _ in range(30):
            st = get(s.base, "/state")
            sch = st["replicas"][0].get("stats") or {}
            if sch.get("spec_steps"):
                break
            time.sleep(0.2)
        assert (st["replicas"][0].get("stats") or {}).get("spec_steps", 0) > 0, st
    finally:
        rc = s.stop()
    assert rc == 0, (s.tmp / "service.log").read_text()[-3000:]


def test_service_dspark_eos(tmp_path, tok):
    from merlin.serving.ergo.dspark.stub import EOS, expected
    rng = random.Random(12)
    p = [rng.randrange(1000, 30000) for _ in range(700)]
    eos_at = len(p) + 9
    s = _svc(tmp_path, ERGO_STUB_EOS_AT=str(eos_at))
    try:
        r = stream(s.base, "/v1/completions", dict(model=MODEL, prompt=p, max_tokens=60,
                                                   stream_options={"include_usage": True}))
        exp = expected(p, 60, eos_at={eos_at})
        assert exp[-1] == EOS and r["finish_reason"] == "stop", (r, exp[-3:])
        assert r["usage"]["completion_tokens"] == len(exp), (r["usage"], len(exp))
        assert r["text"] == tok.decode(exp[:-1]) or r["text"] == tok.decode(exp), r["text"][-50:]
    finally:
        rc = s.stop()
    assert rc == 0, (s.tmp / "service.log").read_text()[-3000:]


def test_service_dspark_pipelined_verify(tmp_path, tok):
    """ERGO_PIPELINE=1 + ERGO_DSPARK_AHEAD=1 on the spec stub: the worker's StepLoop launches verify steps ahead
    (DSparkScheduler.schedule_ahead); streamed outputs exact, a mid-stream arrival drains and resumes."""
    from merlin.serving.ergo.dspark.stub import expected
    s = _svc(tmp_path, ERGO_PIPELINE="1", ERGO_DSPARK_AHEAD="1")
    try:
        rng = random.Random(21)
        prompts = [[rng.randrange(1000, 30000) for _ in range(rng.randrange(300, 1500))] for _ in range(3)]
        out = [None] * 3

        def one(i):
            time.sleep(0.4 * i)
            out[i] = stream(s.base, "/v1/completions", dict(model=MODEL, prompt=prompts[i], max_tokens=40 + 10 * i,
                                                              ignore_eos=True))
        th = [threading.Thread(target=one, args=(i,)) for i in range(3)]
        for t in th:
            t.start()
        for t in th:
            t.join(timeout=300)
        for i, r in enumerate(out):
            assert r is not None and r["text"] == tok.decode(expected(prompts[i], 40 + 10 * i, stop_on_eos=False)), i
        st = None
        for _ in range(30):
            st = (get(s.base, "/state")["replicas"][0].get("stats") or {})
            if st.get("spec_ahead"):
                break
            time.sleep(0.2)
        assert st.get("spec_ahead", 0) > 0, st
    finally:
        rc = s.stop()
    assert rc == 0, (s.tmp / "service.log").read_text()[-3000:]
