"""Golden data (oracle records) from the CPU reference, for the engine tests and the vibesys AgentX tasks.

Run on the host CPU, never in a device job (fp32, 96 threads):

  python -m merlin.serving.ergo.reference.make_oracle short --out <dir>/oracle           # chat prompts, ~256 greedy steps each
  python -m merlin.serving.ergo.reference.make_oracle long  --out <dir>/long [--cases d16k_needle,...]
  python -m merlin.serving.ergo.reference.make_oracle compare --records <dir>/oracle --experts fp8:b128   # flips by margin tier

Every record is generated greedily (KV-cached, one row per step, several prompts batched per step) and then checked
against a teacher-forced pass of the generated tokens as ONE multi-row segment (short records: from an empty state;
long records: from the post-prompt state). Both passes' top-k and top1-top2 margins are stored. A position is
judged by ``min(margins, margins_tf)`` and only where both passes agree on the token (else tier C).

Record (JSON): name, kind, messages, chat_kwargs, prompt_text, prompt_ids, output_ids, output_text, stopped_on_eos,
margins, topk_ids, topk_vals (greedy pass), argmax_tf, margins_tf, topk_ids_tf, topk_vals_tf (teacher-forced pass),
answer (long records: the needle / tag the output must contain), timing, reference (model revision, experts, dtype).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch

from .config import DEFAULT_MODEL_DIR, ErgoConfig
from .model import ErgoReference
from .tokenizer import ErgoTokenizer

REVISION = "746d7568105afa62f08e88f7632cef007897e1be"
TIER_A, TIER_B = 1.5, 0.5      # GLM -ax tiers (nats): A no flip allowed, B a few, C (near-ties) report only

SHORT = [
    dict(name="france", messages=[{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]),
    dict(name="code_fib", messages=[{"role": "user", "content":
         "Write a Python function `fib(n)` that returns the n-th Fibonacci number iteratively, with a docstring."}]),
    dict(name="reason_train", messages=[{"role": "user", "content":
         "A train leaves at 09:40 and arrives at 13:10, covering 287 km. What is its average speed in km/h? "
         "Show the calculation briefly."}]),
    dict(name="agent_tool", messages=[
        {"role": "system", "content": "You are a coding agent working in a Linux repository."},
        {"role": "user", "content": "The tests in tests/test_parser.py fail. Find out why."}],
        tools=[{"type": "function", "function": {
            "name": "bash", "description": "Run a shell command and return its output.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]),
    dict(name="agent_followup", messages=[
        {"role": "system", "content": "You are a coding agent working in a Linux repository."},
        {"role": "user", "content": "How many Python files are in src/?"},
        {"role": "assistant", "content": "", "reasoning_content": "I should count them with find.",
         "tool_calls": [{"id": "c1", "function": {"name": "bash",
                                                    "arguments": {"command": "find src -name '*.py' | wc -l"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "42\n"}],
        tools=[{"type": "function", "function": {
            "name": "bash", "description": "Run a shell command and return its output.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]),
]

# ---------------------------------------------------------------------------------------------- long prompts
WORDS = ("alpha beta gamma delta sigma kappa omega lambda theta vector buffer cursor packet socket parser lexer token "
         "frame stream window cache index shard queue batch tensor kernel matrix router branch commit patch merge "
         "config option record schema column filter mapper reducer worker thread signal handler client server").split()
VAULTS = ("AMBER", "COBALT", "JUNIPER", "SAFFRON", "TUNDRA", "VIOLET", "ZEPHYR", "MAGENTA")


def filler_lines(rnd, n):
    out = []
    for _ in range(n):
        a, b, cc = rnd.choice(WORDS), rnd.choice(WORDS), rnd.choice(WORDS)
        k = rnd.randrange(7)
        if k == 0:
            out.append(f"def {a}_{b}_{rnd.randrange(1000)}(x, y):\n    return x * {rnd.randrange(97)} + y - {rnd.randrange(89)}\n")
        elif k == 1:
            out.append(f"class {a.title()}{b.title()}:\n    {cc} = {rnd.randrange(10000)}\n")
        elif k == 2:
            out.append(f"for {a} in range({rnd.randrange(64)}):\n    {b}.append({a} % {rnd.randrange(1, 13)})\n")
        elif k == 3:
            out.append(f"# {a} {b} {cc}: update the {rnd.choice(WORDS)} before the {rnd.choice(WORDS)} is flushed\n")
        elif k == 4:
            out.append(f"if {a}_{b} > {rnd.randrange(512)}:\n    raise ValueError('{cc} overflow')\n")
        elif k == 5:
            out.append(f"{a}_{b} = {{'{cc}': {rnd.randrange(100)}, '{rnd.choice(WORDS)}': {rnd.randrange(100)}}}\n")
        else:
            out.append(f"assert {a}.{b}({rnd.randrange(32)}) == {rnd.randrange(32)}, '{cc}'\n")
    return out


def context(tok, rnd, n_tokens):
    lines, count = [], 0
    while count < n_tokens:
        block = filler_lines(rnd, 64)
        count += len(tok.encode("".join(block)))
        lines.extend(block)
    return lines


def needle(name, code):
    return f"# NOTE: the access code for vault {name} is {code}.\n"


def question(name):
    return f"\nWhat is the access code for vault {name}? Answer with the number only."


def build_long_cases(tok):
    """Deterministic long prompts. Each is a chat with the reasoning block closed (``enable_thinking=False``) and the
    answer's opening words appended, so the answer tokens come first. ``new`` greedy steps."""
    rnd = random.Random(20261202)
    cases = []

    def add(name, user, answer, opening, new=12, prior=()):
        msgs = list(prior) + [dict(role="user", content=user)]
        cases.append(dict(name=name, kind="long", messages=msgs, chat_kwargs={"enable_thinking": False},
                          opening=opening, answer=answer, new=new))

    def rid():
        return "".join(rnd.choice("0123456789abcdef") for _ in range(12))

    # 16k: needle at 50 % depth; rid tag at the very beginning (copy from position ~0, beyond every local window)
    lines = context(tok, rnd, 16000)
    code = str(rnd.randrange(100000, 999999))
    lines.insert(len(lines) // 2, needle(VAULTS[0], code))
    add("d16k_needle", f"[rid:{rid()}]\n\n" + "".join(lines) + question(VAULTS[0]), code,
        f"The access code for vault {VAULTS[0]} is")
    lines = context(tok, rnd, 16000)
    r = rid()
    add("d16k_rid", f"[rid:{r}]\n\n" + "".join(lines) +
        "\nRepeat the tag in square brackets at the very beginning of this message exactly. Answer with the tag only.",
        r, "[rid:")
    # 64k: needle at 80 % depth, then a follow-up turn with a second needle
    lines = context(tok, rnd, 64000)
    code_a = str(rnd.randrange(100000, 999999))
    at = int(len(lines) * 0.8)
    lines.insert(at, needle(VAULTS[1], code_a))
    u1 = f"[rid:{rid()}]\n\n" + "".join(lines) + question(VAULTS[1])
    add("d64k_needle", u1, code_a, f"The access code for vault {VAULTS[1]} is")
    # 200k: needle at 25 % depth (only with --cases d200k_needle; see the runtime estimate in docs/INTERFACES.md)
    lines = context(tok, rnd, 200000)
    code_d = str(rnd.randrange(100000, 999999))
    lines.insert(len(lines) // 4, needle(VAULTS[3], code_d))
    add("d200k_needle", f"[rid:{rid()}]\n\n" + "".join(lines) + question(VAULTS[3]), code_d,
        f"The access code for vault {VAULTS[3]} is")
    return cases


# ---------------------------------------------------------------------------------------------- driver
def make_model(experts: str, log=None, **kw):
    from .experts import expert_source  # noqa: PLC0415
    cfg = ErgoConfig.from_model_dir(DEFAULT_MODEL_DIR)
    m = ErgoReference(DEFAULT_MODEL_DIR, cfg, log=log, **kw)
    m.experts = expert_source(experts, m.ckpt)
    return m


def _prompt(tok, c):
    text = tok.render(c["messages"], tools=c.get("tools"), **c.get("chat_kwargs", {})) + c.get("opening", "")
    return text, tok.encode(text)


def write_record(out: Path, rec: dict):
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{rec['name']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.json"))}
    (out.parent / f"{out.name}_hashes.json").write_text(json.dumps(hashes, indent=1) + "\n")


def tier(m):
    return "C" if m is None or m < TIER_B else ("A" if m >= TIER_A else "B")


def run_short(a, log):
    tok = ErgoTokenizer(DEFAULT_MODEL_DIR)
    m = make_model(a.experts, log=log)
    cases = [c for c in SHORT if not a.cases or c["name"] in a.cases.split(",")]
    prompts = [_prompt(tok, c) for c in cases]
    t0 = time.time()
    res = m.generate([p[1] for p in prompts], max_new=a.max_new, stop_on_eos=True)
    t_gen = time.time() - t0
    steps = max(len(r["output_ids"]) for r in res)
    log(f"greedy: {len(cases)} prompts, {steps} steps, {t_gen:.0f} s ({t_gen / steps:.2f} s/step)")
    t0 = time.time()
    batch = [(p[1] + r["output_ids"][:-1], m.new_state()) for p, r in zip(prompts, res)]
    want = [range(len(p[1]) - 1, len(p[1]) + len(r["output_ids"]) - 1) for p, r in zip(prompts, res)]
    tf = m.forward(batch, rows=want)
    t_tf = time.time() - t0
    log(f"teacher-forced: {sum(len(b[0]) for b in batch)} rows in one forward, {t_tf:.0f} s")
    from .model import _tf_record  # noqa: PLC0415
    for c, (text, ids), r, lg in zip(cases, prompts, res, tf):
        t = _tf_record(lg, 8)
        rec = dict(name=c["name"], kind="chat", messages=c["messages"], tools=c.get("tools"),
                   chat_kwargs=c.get("chat_kwargs", {}), prompt_text=text, prompt_ids=ids,
                   output_ids=r["output_ids"], output_text=tok.decode(r["output_ids"]),
                   stopped_on_eos=r["stopped_on_eos"], margins=r["margins"], topk_ids=r["topk_ids"],
                   topk_vals=r["topk_vals"], argmax_tf=t["argmax"], margins_tf=t["margins"],
                   topk_ids_tf=t["topk_ids"], topk_vals_tf=t["topk_vals"],
                   timing=dict(greedy_s_per_step=t_gen / steps, batch=len(cases), teacher_forced_s=t_tf),
                   reference=dict(revision=REVISION, experts=a.experts, dtype="fp32"))
        write_record(Path(a.out), rec)
        log(f"{c['name']}: {len(ids)} prompt tokens, {len(r['output_ids'])} steps, eos={r['stopped_on_eos']}, "
            f"agree={sum(x == y for x, y in zip(t['argmax'], r['output_ids']))}/{len(r['output_ids'])}, "
            f"tiers={_tiers(rec)} text={rec['output_text'][:200]!r}")


def _tiers(rec):
    out = {"A": 0, "B": 0, "C": 0}
    for i, t in enumerate(rec["output_ids"]):
        m = min(rec["margins"][i], rec["margins_tf"][i]) if rec["argmax_tf"][i] == t else None
        out[tier(m)] += 1
    return out


def run_long(a, log):
    tok = ErgoTokenizer(DEFAULT_MODEL_DIR)
    m = make_model(a.experts, log=log)
    cases = build_long_cases(tok)
    cases = [c for c in cases if c["name"] in a.cases.split(",")]
    for c in cases:
        text, ids = _prompt(tok, c)
        log(f"{c['name']}: {len(ids)} prompt tokens")
        st = m.new_state()
        t0 = time.time()
        last = m.forward([(ids, st)])[0][-1]
        t_pre = time.time() - t0
        log(f"  prefill {t_pre:.0f} s ({t_pre / len(ids) * 1e3:.1f} ms/token)")
        pre_state = st.clone()
        res = m.generate([None], max_new=c["new"], stop_on_eos=True, states=[st], first_logits=[last])[0]
        t_dec = time.time() - t0 - t_pre
        n = len(res["output_ids"])
        t1 = time.time()
        t = m.teacher_force_after(pre_state, last, res["output_ids"])
        t_tf = time.time() - t1
        del pre_state
        out_text = tok.decode(res["output_ids"])
        rec = dict(name=c["name"], kind="long", messages=c["messages"], chat_kwargs=c["chat_kwargs"],
                   opening=c["opening"], answer=c["answer"], prompt_text=text, prompt_ids=ids,
                   output_ids=res["output_ids"], output_text=out_text, stopped_on_eos=res["stopped_on_eos"],
                   answer_found=c["answer"] in out_text,
                   margins=res["margins"], topk_ids=res["topk_ids"], topk_vals=res["topk_vals"],
                   argmax_tf=t["argmax"], margins_tf=t["margins"], topk_ids_tf=t["topk_ids"],
                   topk_vals_tf=t["topk_vals"],
                   timing=dict(prompt_tokens=len(ids), prefill_s=t_pre, decode_s_per_step=t_dec / max(1, n),
                               teacher_forced_s=t_tf, threads=torch.get_num_threads()),
                   reference=dict(revision=REVISION, experts=a.experts, dtype="fp32"))
        write_record(Path(a.out), rec)
        log(f"  {n} steps ({t_dec / max(1, n):.1f} s/step), answer {'FOUND' if rec['answer_found'] else 'MISSING'}: "
            f"{out_text!r} tiers={_tiers(rec)} margins={[round(x, 2) for x in res['margins']]}")


def run_compare(a, log):
    """Teacher-force every record's prompt + oracle tokens with another expert source; count argmax flips by tier."""
    m = make_model(a.experts, log=None, act_bf16=a.act_bf16,
                   act_bf16_skip=a.act_bf16_skip.split(",") if a.act_bf16_skip else None)
    recs = [json.loads(p.read_text()) for p in sorted(Path(a.records).glob("*.json"))]
    if a.cases:
        recs = [r for r in recs if r["name"] in a.cases.split(",")]
    short = [r for r in recs if r["kind"] != "long"]
    longs = [r for r in recs if r["kind"] == "long"]
    rows = []
    batches = [short] + [[r] for r in longs]
    for b in batches:
        if not b:
            continue
        t0 = time.time()
        lgs = m.forward([(r["prompt_ids"] + r["output_ids"][:-1], m.new_state()) for r in b],
                        rows=[range(len(r["prompt_ids"]) - 1, len(r["prompt_ids"]) + len(r["output_ids"]) - 1)
                              for r in b])
        log(f"forward of {[r['name'] for r in b]}: {time.time() - t0:.0f} s")
        for r, lg in zip(b, lgs):
            got = lg.argmax(-1).tolist()
            top2 = torch.topk(lg, 2).values
            for i, want in enumerate(r["output_ids"]):
                mm = min(r["margins"][i], r["margins_tf"][i]) if r["argmax_tf"][i] == want else None
                rows.append(dict(record=r["name"], step=i, tier=tier(mm), margin=mm, want=want, got=got[i],
                                 flip=got[i] != want, margin_new=float(top2[i, 0] - top2[i, 1]),
                                 top1_logit_delta=float(lg[i, want] - r["topk_vals_tf"][i][0])
                                 if r["argmax_tf"][i] == want else None))
    summary = {}
    for k in "ABC":
        sel = [x for x in rows if x["tier"] == k]
        summary[k] = dict(positions=len(sel), flips=sum(x["flip"] for x in sel),
                          examples=[(x["record"], x["step"], round(x["margin"] or 0, 2), x["want"], x["got"])
                                    for x in sel if x["flip"]][:8])
    if getattr(m.experts, "stats", None):
        summary["expert_stats"] = m.experts.stats
    out = dict(experts=a.experts, act_bf16=a.act_bf16, act_bf16_skip=a.act_bf16_skip, records=[r["name"] for r in recs], summary=summary, rows=rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    log(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["short", "long", "compare"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default=None)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--experts", default="mxfp4")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--threads", type=int, default=96)
    ap.add_argument("--act-bf16", action="store_true", help="compare: round activations like a bf16 engine")
    ap.add_argument("--act-bf16-skip", default="", help="comma list of rounding points to leave fp32 (model._r tags)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))

    def log(s):
        print(time.strftime("%H:%M:%S"), s, flush=True)

    {"short": run_short, "long": run_long, "compare": run_compare}[a.mode](a, log)


if __name__ == "__main__":
    main()
