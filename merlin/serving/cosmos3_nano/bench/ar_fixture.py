"""Reasoner (text AR) CPU fixture: prompt ids, greedy continuation and per-step logits from the reference.

    python -m merlin.serving.cosmos3_nano.bench.ar_fixture --model ~/cosmos3/weights/Cosmos3-Nano --out ar.pt
"""

from __future__ import annotations

import argparse
import time

import torch

PROMPTS = [
    "A glass of water is knocked off a table onto a concrete floor. Describe what happens next, step by step.",
    "A robot arm must stack a red cube on top of a blue cube. List the motions it needs.",
]


def chat_ids(model: str, text: str) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(f"{model}/text_tokenizer")
    msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001 - plain-string content templates
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def greedy_with_logits(m, ids: list[int], n: int):
    x = m.heads.embed[torch.tensor(ids)]
    cos, sin = m.rope(torch.arange(len(ids)))
    h, kv = m.backbone.und(x, cos, sin)
    toks, logits = [], []
    for i in range(n):
        lg = m.logits(h[-1:]).float()[0]
        logits.append(lg)
        tok = int(lg.argmax())
        toks.append(tok)
        cos, sin = m.rope(torch.tensor([len(ids) + i]))
        h, kv = m.backbone.und(m.heads.embed[torch.tensor([tok])], cos, sin, past=kv)
    return toks, torch.stack(logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--new", type=int, default=48)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from ..model.reference import Cosmos3Omni

    tok = AutoTokenizer.from_pretrained(f"{a.model}/text_tokenizer")
    prompts = [chat_ids(a.model, p) for p in PROMPTS]
    out = {"prompts": prompts, "texts": PROMPTS}
    for name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        m = Cosmos3Omni.from_pretrained(a.model, dtype=dt)
        res = []
        for ids in prompts:
            t = time.time()
            toks, lg = greedy_with_logits(m, ids, a.new)
            res.append({"tokens": toks, "logits": lg})
            print(f"[{name}] {len(ids)} prompt tokens, {time.time() - t:.0f}s: {tok.decode(toks)!r}", flush=True)
        out[name] = res
        del m
    torch.save(out, a.out)


if __name__ == "__main__":
    main()
