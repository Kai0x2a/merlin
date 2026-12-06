"""Replay an AgentX run's request sequence (the harness's profile_export.jsonl) through the C32 scheduler on CPU at
the device's KV capacity (v1cpsg-c32: 2049 global pages per stripe x 8 stripes, 127 local pages, host tier per group),
no runner (max_tokens 1: the harness's warm-up primes each turn's context; outputs are irrelevant), and report the
prefix-cache hits of the second round (the harness issues a round of sessions' turns, waits for all, then the next).
Prompts are synthetic per (conversation, agent depth) token streams: turn k = stream[:ISL_k], so a turn shares its
predecessor's whole prompt (the AgentX histories do, up to the generation-prompt suffix; C1 j357 read 98.9 % cached).

    python3 tools/replay_warmup.py <profile_export.jsonl> '{"admit_hit_first": true, "sp_oldest": true,
        "admit_skip_s": 600, "host_pages": 12288}'

j372 (82 requests, steps ~ device seconds): FIFO host 4096 3 / 31 hits, 5229 steps; all three knobs + host 12288
21 / 31, 2568 steps; + host 16384 25 / 31, 2442 steps.

The scheduler runs on a virtual clock (knob "clock": "virtual", the default): each step advances it by a modeled device
step time (j397's trace: an SP prefill step of 4 x 1024 tokens ~1.04 s below 200k context, ~1.14 s to 300k, ~1.5 s
beyond; a decode step 0.13 s), so time-based admission knobs (admit_skip_s, admit_age_s) act as on the device. On the
wall clock a round replayed in seconds and they never fired (the replay ranked j397's FIFO warm-up config faster).
"returned by T" counts requests finished by virtual T s (j382 on the device: 226 at ~2820 s; j397: 79).
The harness is replayed closed loop ("harness": "closed", the default; "rounds" = the old barrier-round model): a
request starts when the request whose end it followed (within 5 s) ends in the replay. Calibration on j382's export:
j382's knobs 220 returned by 2820 s (device 226), j397's knobs 77 (device 79). Same export, phases all (warm-up end /
scored-phase first-step wait max): admit_skip_s 600 + admit_dedup, no age priority ~6000 s / 192 s; j382 (no dedup)
~7900 s / 1727 s; j397 (age 120, skip 120, dedup) > 12000 s; age 120 with admit_age_hits ~9300 s; age 600 + skip 600
~7000 s / 907 s."""
import json, random, sys, collections, time
from dataclasses import replace
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import Scheduler
from merlin.serving.ergo.neuron.engine import layout as LY

path = sys.argv[1]
knobs = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
host = int(knobs.pop("host_pages", 4096))
layout = knobs.pop("layout", "v1cpsg-c32")
gpages = int(knobs.pop("global_pages", 2050))
phases = knobs.pop("phases", "warmup")  # "warmup" | "all" (the scored phase too, in start-time order)
clocked = knobs.pop("clock", "virtual") == "virtual"
closed = knobs.pop("harness", "closed") == "closed"
decode = bool(knobs.pop("decode", False))  # scored-phase requests generate their recorded output lengths
tail_rows = int(knobs.pop("tail_rows", 0))  # what-if: prefill steps whose largest per-group piece is <= this many
tail_s = float(knobs.pop("tail_s", 0.2))    # tokens cost tail_s (small row buckets / tails through the decode graph)
tail_curve = [tuple(x) for x in knobs.pop("tail_curve", [])]  # [[rows per group, s], ...] ascending (e.g. j399's
#   block=1 decode step at 128k: 8 rows / group 0.172 s, 16 0.539, 32 0.588, 64 0.691): a prefill step whose largest
#   per-group piece fits a bucket costs that bucket's time  # closed: each request starts when the one that triggered it ends
at = [int(x) for x in str(knobs.pop("returned_at", "1800,2820,4000,6000")).split(",")]


class _Clock:  # the scheduler module's `time`: monotonic() is virtual (device seconds), the rest is the real module
    t = 0.0

    def monotonic(self):
        return self.t

    def __getattr__(self, k):
        return getattr(time, k)


clock = _Clock()
if clocked:
    import merlin.serving.ergo.service.scheduler as _SC
    _SC.time = clock


def step_s(b):
    if b.kind == "decode":
        return 0.13
    if tail_rows or tail_curve:
        per = collections.Counter()
        for s in b.seqs:
            per[s.group] += len(s.tokens)
        mx = max(per.values())
        if tail_rows and mx <= tail_rows:
            return tail_s
        for rows, sec in tail_curve:
            if mx <= rows:
                return sec
    ctx = max(s.end for s in b.seqs)
    return 1.04 if ctx < 200000 else 1.14 if ctx < 300000 else 1.5
R = [json.loads(l) for l in open(path)]
def val(r, k):
    x = (r.get("metrics") or {}).get(k); return x.get("value") if isinstance(x, dict) else None
recs = []
t0 = min(r["metadata"]["request_start_ns"] for r in R)
for r in R:
    m = r["metadata"]
    isl = val(r, "input_sequence_length") or val(r, "error_isl")
    recs.append(dict(conv=m["conversation_id"], depth=m.get("agent_depth") or 0, turn=m["turn_index"], isl=isl,
                     osl=int(val(r, "output_sequence_length") or 1),
                     sn=m.get("session_num"), start=(m["request_start_ns"] - t0) / 1e9,
                     end=(m.get("request_end_ns") or m["request_start_ns"]) / 1e9 - t0 / 1e9,
                     phase=m.get("phase_kind")))
recs = [rc for rc in recs if (phases == "all" or rc["phase"] in (None, "warmup")) and rc["isl"]]  # (no ISL: errored)
recs.sort(key=lambda rc: rc["start"])
rnd, last = -1, None  # the harness's warm-up rounds: requests issued together (a barrier between rounds)
for rc in recs:
    if last is None or rc["start"] - last > 30:
        rnd += 1
        last = rc["start"]
    rc["rnd"] = rnd
streams = {}
def prompt(rc):
    k = (rc["conv"], rc["depth"])
    if k not in streams:
        rng = random.Random(hash(k) & 0xffffffff)
        streams[k] = [rng.randrange(1000, 200000) for _ in range(800000)]
    return streams[k][:rc["isl"]]
lay = LY.get(layout)
_sf, _sr = knobs.pop("kv_split_from", None), knobs.pop("kv_split_rep_pages", None)  # what-if gate / replicated pages
if _sf is not None or _sr is not None:
    lay = replace(lay, kv_split_from=int(_sf if _sf is not None else lay.kv_split_from),
                  kv_split_rep_pages=int(_sr if _sr is not None else lay.kv_split_rep_pages))
prof = replace(S.get("C32"), layout=layout, global_pages=gpages, host_pages=host, **knobs)
sched = Scheduler(prof, 4, gpages - 1, 127, host_pages=host, max_seqs=8, cp=8, split_from=lay.kv_split_from // 128,
                  split_rep=lay.kv_split_rep_pages)
rid, info, prev_end = 0, {}, {}
steps = 0


def add(rc):
    global rid
    sched.add(rid, prompt(rc), max(1, rc["osl"]) if decode and rc.get("phase") == "profiling" else 1, ignore_eos=True)
    k = (rc["conv"], rc["depth"])
    info[rid] = dict(rc, ideal=(prev_end.get(k, 0) // 128) * 128 if prev_end.get(k) else 0, cached=None,
                     add_t=clock.t)
    if rc.get("phase") == "profiling" and sc_steps[1] is None:
        sc_steps[1] = clock.t
    prev_end[k] = max(prev_end.get(k, 0), rc["isl"])
    rc["rid"] = rid
    rid += 1


sc_steps = [0, None, 0.0]  # steps while a scored request is live, first scored add time, last scored finish


def run_step(b):
    global steps
    steps += 1
    if any(info[s.rid].get("phase") == "profiling" for s in b.seqs if s.rid in info):
        sc_steps[0] += 1
    for s in b.seqs:
        r = sched.reqs.get(s.rid)
        if r is not None and info[s.rid]["cached"] is None:
            info[s.rid]["cached"] = r.cached
            info[s.rid]["wait"] = clock.t - info[s.rid]["add_t"]
    clock.t += step_s(b)
    fins = []
    for erid, _tok, fin in sched.complete(b, {s.rid: 1000 for s in b.seqs if s.sample}):
        if fin is not None:
            info[erid]["done_t"] = clock.t
            fins.append(erid)
    return fins


if closed:
    # The harness runs closed loop (j382's warm-up: 90 % of turns start within 0.1 s of their predecessor's end; the
    # first wave at t = 0, the rest gated by it): a request whose recorded start follows another request's end within
    # 5 s starts that long after the trigger's replayed end; the others at their recorded start.
    ends = sorted(range(len(recs)), key=lambda i: recs[i]["end"])
    eidx = [recs[i]["end"] for i in ends]
    import bisect
    deps = collections.defaultdict(list)
    ready = []
    for i, rc in enumerate(recs):
        j = bisect.bisect_right(eidx, rc["start"] + 0.5) - 1
        while j >= 0 and ends[j] == i:
            j -= 1
        if j >= 0 and rc["start"] - eidx[j] <= 5.0:
            deps[ends[j]].append((i, max(0.0, rc["start"] - eidx[j])))
        else:
            ready.append((rc["start"], i))
    byrid = {}
    while ready or sched.waiting or any(sched.running):
        ready.sort()
        while ready and ready[0][0] <= clock.t:
            _, i = ready.pop(0)
            add(recs[i])
            byrid[recs[i]["rid"]] = i
        b = sched.schedule()
        if b is None:
            if sched.waiting and not ready:
                raise SystemExit("stuck")
            if ready:
                clock.t = max(clock.t, ready[0][0])
            continue
        for erid in run_step(b):
            for i, lag in deps.get(byrid[erid], ()):
                ready.append((clock.t + lag, i))
for rnd in range(0 if closed else max(rc["rnd"] for rc in recs) + 1):
    batch = sorted((rc for rc in recs if rc["rnd"] == rnd), key=lambda rc: rc["sn"])
    for rc in batch:
        add(rc)
    while True:
        b = sched.schedule()
        if b is None:
            if sched.waiting:
                raise SystemExit("stuck")
            break
        run_step(b)
r2 = [v for v in info.values() if v["rnd"] >= 1]
hit = [v for v in r2 if (v["cached"] or 0) > 0]
could = [v for v in r2 if v["ideal"] > 0]
print("knobs", knobs, "host_pages", host, "steps", steps, "rounds", max(rc["rnd"] for rc in recs) + 1,
      "harness", "closed" if closed else "rounds")
print("later-round requests", len(r2), "with an earlier turn:", len(could), "hits:", len(hit),
      "cached tokens:", sum(v["cached"] or 0 for v in r2), "of possible", sum(v["ideal"] for v in could))
st = sched.state()["kv"]
print("kv stats g0", {k: st[0][k] for k in ("hits", "hit_tokens", "host_hits", "spills", "fills", "evictions", "window_drops")})
print("prefill tokens", sched.stats["prefill_tokens"], "cached", sched.stats["cached_tokens"])
if clocked:
    done = sorted(v["done_t"] for v in info.values() if v.get("done_t") is not None)
    aw = sorted(sched.admit_waits)
    print("virtual s", round(clock.t), "returned by", {T: sum(1 for t in done if t <= T) for T in at}, "of", len(info),
          "admit wait p50 / p90 / max s", [round(aw[int(q * (len(aw) - 1))]) for q in (0.5, 0.9, 1.0)] if aw else None,
          "admit_skips", sched.stats.get("admit_skips", 0))
sc = [v for v in info.values() if v.get("phase") == "profiling"]
if sc:
    print("scored-phase requests", len(sc), "with an earlier turn", sum(1 for v in sc if v["ideal"] > 0), "hits",
          sum(1 for v in sc if (v["cached"] or 0) > 0), "cached", sum(v["cached"] or 0 for v in sc))
    w = sorted(v.get("wait") or 0.0 for v in sc)
    last = max((v.get("done_t") or 0.0) for v in sc)
    print("scored-phase steps", sc_steps[0], "span s (first scored add -> last scored done)",
          round(last - (sc_steps[1] or 0.0)), "warm-up end s",
          round(max((v.get("done_t") or 0.0) for v in info.values() if v.get("phase") != "profiling")))
    print("scored-phase first-step wait p50 / p90 / max s", [round(w[int(q * (len(w) - 1))]) for q in (0.5, 0.9, 1.0)],
          "cold (no hit) max s", round(max([v.get("wait") or 0.0 for v in sc if not v["cached"]] or [0.0])))
