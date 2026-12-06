"""Ergo tokenizer + chat template, without transformers.

Tokenizer: ``tokenizer.json`` through the ``tokenizers`` library exactly as transformers' ``ErgoTokenizer`` (a
``TokenizersBackend`` over the same file): BPE with byte fallback, normalizer " " -> "▁", no pre-tokenizer, no
post-processor, ``add_bos_token=False`` (chat prompts carry no BOS). Control tokens (``<ctrl0>`` ...) are special added
tokens, matched in the rendered prompt text.

Chat template: ``chat_template.jinja`` rendered in a jinja2 sandbox configured like transformers'
``_compile_jinja_template`` (trim_blocks, lstrip_blocks, loopcontrols, ``tojson`` = ``json.dumps`` with
``ensure_ascii=False`` default, ``raise_exception``, ``strftime_now``).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import DEFAULT_MODEL_DIR

EOS_IDS = (1, 248)          # <eos>, <ctrl100>
CTRL = {f"<ctrl{n}>": None for n in (0, 1, 2, 3, 4, 100)}


def _env():
    import jinja2
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


class ErgoTokenizer:
    def __init__(self, model_dir=None):
        from tokenizers import Tokenizer

        d = Path(model_dir or DEFAULT_MODEL_DIR)
        self.dir = d
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.config = json.loads((d / "tokenizer_config.json").read_text())
        tmpl = d / "chat_template.jinja"
        self.chat_template = tmpl.read_text() if tmpl.exists() else self.config.get("chat_template")
        self._compiled = None
        self.ctrl = {t: self.tok.token_to_id(t) for t in CTRL}

    def encode(self, text: str) -> list:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def render(self, messages, add_generation_prompt: bool = True, tools=None, **kwargs) -> str:
        if self._compiled is None:
            self._compiled = _env().from_string(self.chat_template)
        return self._compiled.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                     bos_token=self.config.get("bos_token", "<bos>"),
                                     eos_token=self.config.get("eos_token", "<ctrl100>"), **kwargs)

    def apply_chat_template(self, messages, add_generation_prompt: bool = True, tools=None, **kwargs) -> list:
        return self.encode(self.render(messages, add_generation_prompt=add_generation_prompt, tools=tools, **kwargs))
