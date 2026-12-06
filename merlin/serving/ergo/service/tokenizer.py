"""Ergo tokenizer + chat template + streamed response parsing, without transformers (the checkpoint's
`tokenizer_class` is a custom `ErgoTokenizer`).

- `ErgoTokenizer(meta_dir)`: the reference agent's `ergo.reference.tokenizer.ErgoTokenizer` (tokenizers library +
  sandboxed jinja2 chat template like transformers') with the service's checks.
- Chat format: turns `Label<ctrl0>...<ctrl100>` joined by "\\n"; the generation prompt is `\\nAssistant<ctrl0><ctrl1>`
  (plus `<ctrl2>` when `enable_thinking` is false), so the model's output starts inside the reasoning block:
  `reasoning<ctrl2>content(<ctrl3>{"name":..,"arguments":..}<ctrl4>)*<ctrl100>`.
- `StopMatcher` applies OpenAI `stop` strings (from the GLM service).
- `ResponseParser` splits output token ids into reasoning / content / tool-call deltas (by token id: the control
  tokens are single tokens), `TextStream` makes the per-token text deltas.

`sanitize_control_tokens` (tokenizer_config.json, true for Ergo) is honoured: see `ErgoTokenizer`.
"""

from __future__ import annotations

import json

from merlin.serving.ergo.reference.tokenizer import ErgoTokenizer as _RefTokenizer

CTRL0, CTRL1, CTRL2, CTRL3, CTRL4, CTRL100, EOS, BOS, PAD = 7, 8, 9, 10, 11, 248, 1, 2, 0


class ErgoTokenizer(_RefTokenizer):
    """The reference agent's tokenizer (`ergo.reference.tokenizer`, the single copy of the template environment) plus
    what the service needs, including `sanitize_control_tokens` (tokenizer_config.json): special-token strings that
    appear inside client text (message content, reasoning, tool arguments / results / definitions) are tokenized as
    plain text, never as the control token. The client strings are swapped for private-use sentinels before rendering;
    the rendered prompt is encoded segment by segment, sentinel spans with a copy of the tokenizer that has no added
    special tokens (the BPE never merges into control pieces, so such a span becomes ordinary pieces)."""

    _S0, _S1 = "\uf8f0", "\uf8f1"

    def __init__(self, meta_dir):
        import re

        from tokenizers import Tokenizer

        super().__init__(meta_dir)
        self.vocab_size = self.tok.get_vocab_size()
        assert self.tok.token_to_id("<ctrl1>") == CTRL1 and self.tok.token_to_id("<ctrl100>") == CTRL100
        self.sanitize = bool(self.config.get("sanitize_control_tokens", False))
        spec = json.loads(self.tok.to_str())
        specials = [t["content"] for t in spec.get("added_tokens", []) if t.get("special")]
        spec["added_tokens"] = [t for t in spec.get("added_tokens", []) if not t.get("special")]
        self.plain = Tokenizer.from_str(json.dumps(spec))
        self._special_re = re.compile("|".join(re.escape(t) for t in sorted(specials, key=len, reverse=True)))
        self._sent_re = re.compile(re.escape(self._S0) + r"(\d+)" + re.escape(self._S1))

    def _protect(self, obj, lits: list):
        if isinstance(obj, str):
            if self._S0 in obj or self._S1 in obj:
                obj = obj.replace(self._S0, " ").replace(self._S1, " ")  # never let client text forge a sentinel

            def sub(m):
                lits.append(m.group(0))
                return f"{self._S0}{len(lits) - 1}{self._S1}"

            return self._special_re.sub(sub, obj)
        if isinstance(obj, dict):
            return {k: (v if k in ("role", "type", "id", "tool_call_id") else self._protect(v, lits))
                    for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._protect(v, lits) for v in obj]
        return obj

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, sanitize=None, **kwargs) -> list[int]:
        if not (self.sanitize if sanitize is None else sanitize):
            return super().apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tools=tools,
                                               **kwargs)
        lits: list[str] = []
        msgs = self._protect(messages, lits)
        tls = self._protect(tools, lits) if tools else tools
        text = self.render(msgs, tls, add_generation_prompt, **kwargs)
        if not lits:
            return self.encode(text)
        ids, pos = [], 0
        for m in self._sent_re.finditer(text):
            if m.start() > pos:
                ids += self.encode(text[pos:m.start()])
            ids += self.plain.encode(lits[int(m.group(1))], add_special_tokens=False).ids
            pos = m.end()
        if pos < len(text):
            ids += self.encode(text[pos:])
        return ids

    def render(self, messages, tools=None, add_generation_prompt: bool = True, **kwargs) -> str:
        return super().render(messages, add_generation_prompt=add_generation_prompt, tools=tools, **kwargs)


class TextStream:
    """Per-token text deltas whose concatenation equals decode(all ids) for SentencePiece-style tokenizers (a piece's
    leading-space marker is only rendered when the piece is not first, so windows are decoded with a few tokens of
    left context; vLLM's incremental detokenization). A trailing U+FFFD (an incomplete byte-fallback character) is held
    back until a later token completes it."""

    CONTEXT = 4

    def __init__(self, decode):
        self.decode = decode
        self.ids: list[int] = []
        self.prefix = 0  # window start (context tokens)
        self.read = 0  # tokens whose text was emitted

    def push(self, tok: int) -> str:
        self.ids.append(tok)
        return self._delta(final=False)

    def _delta(self, final: bool) -> str:
        before = self.decode(self.ids[self.prefix:self.read]) if self.read > self.prefix else ""
        text = self.decode(self.ids[self.prefix:])
        if not final and text.endswith("�"):
            return ""
        if not text.startswith(before):  # a context change rewrote earlier text: emit only what is new
            return ""
        delta = text[len(before):]
        self.read = len(self.ids)
        self.prefix = max(self.prefix, self.read - self.CONTEXT)
        return delta

    def flush(self) -> str:
        return self._delta(final=True) if self.read < len(self.ids) else ""


class ResponseParser:
    """Output token ids -> deltas [(kind, value)]: ("reasoning", text) | ("content", text) |
    ("tool_call", {"name", "arguments" (JSON string)}) . `thinking=False` starts in content (the prompt closed the
    reasoning block). With split=False everything is content text (control tokens rendered)."""

    def __init__(self, decode, thinking: bool = True, split: bool = True, tools: bool = True):
        self.decode, self.split, self.tools = decode, split, tools
        self.state = "reasoning" if (thinking and split) else "content"
        self.text = TextStream(decode)
        self.call: list[int] | None = None
        self.n_calls = 0

    def _flush_text(self) -> list:
        t = self.text.flush()
        self.text = TextStream(self.decode)
        return [(self.state, t)] if t else []

    def push(self, tok: int, final: bool = False) -> list:
        out = []
        if self.split and tok == CTRL2 and self.state == "reasoning":
            out += self._flush_text()
            self.state = "content"
        elif self.split and self.tools and tok == CTRL3 and self.call is None:
            out += self._flush_text()
            self.call = []
        elif self.split and self.tools and tok == CTRL4 and self.call is not None:
            raw = self.decode(self.call)
            self.call = None
            try:
                obj = json.loads(raw)
                name, args = obj.get("name", ""), obj.get("arguments", {})
                call = {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args,
                                                                                                ensure_ascii=False)}
            except (ValueError, AttributeError):
                call = {"name": "", "arguments": raw}
            out.append(("tool_call", call))
            self.n_calls += 1
        elif self.call is not None:
            self.call.append(tok)
        else:
            d = self.text.push(tok)
            if d:
                out.append((self.state, d))
        if final:
            out += self.finish()
        return out

    def finish(self) -> list:
        """Everything held back (the end of the output)."""
        out = self._flush_text()
        if self.call:  # an unterminated tool call: surface its text as content
            out.append(("content", self.decode(self.call)))
        self.call = None
        return out


class StopMatcher:
    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.pending = ""

    def feed(self, delta: str, final: bool) -> tuple[str, bool]:
        """-> (text to emit now, matched). After a match the request is over."""
        text = self.pending + delta
        best = -1
        for s in self.stops:
            i = text.find(s)
            if i >= 0 and (best < 0 or i < best):
                best = i
        if best >= 0:
            self.pending = ""
            return text[:best], True
        if final:
            self.pending = ""
            return text, False
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(text)), hold, -1):
                if text.endswith(s[:k]):
                    hold = k
                    break
        self.pending = text[len(text) - hold:] if hold else ""
        return text[:len(text) - hold], False
