"""Tokenizer / chat template against the real HF files (skipped when the model dir is absent)."""

from pathlib import Path

import pytest

from merlin.serving.ergo.reference.config import DEFAULT_MODEL_DIR

D = Path(DEFAULT_MODEL_DIR)
pytestmark = pytest.mark.skipif(not (D / "tokenizer.json").exists(), reason="Ergo tokenizer files not present")


@pytest.fixture(scope="module")
def tok():
    from merlin.serving.ergo.reference.tokenizer import ErgoTokenizer
    return ErgoTokenizer(D)


def test_control_tokens(tok):
    assert tok.ctrl == {"<ctrl0>": 7, "<ctrl1>": 8, "<ctrl2>": 9, "<ctrl3>": 10, "<ctrl4>": 11, "<ctrl100>": 248}


def test_chat_prompt_shape(tok):
    text = tok.render([{"role": "user", "content": "Hi"}])
    assert text.startswith("System<ctrl0>You are Ergo")
    assert text.endswith("<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>")
    ids = tok.encode(text)
    assert ids[:2] == [4536, 7] and ids[-3:] == [70701, 7, 8] and 2 not in ids   # no BOS
    assert tok.decode(ids) == text


def test_tool_round_trip_render(tok):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "reasoning_content": "r",
             "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {"a": 1}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out"}]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {"a": {"type": "integer"}}}}}]
    t = tok.render(msgs, tools=tools)
    assert '<ctrl1>r<ctrl2><ctrl3>{"name":"f","arguments":{"a":1}}<ctrl4><ctrl100>\nCodeExecutor<ctrl0>out<ctrl100>' in t
    assert '"parameters":{"type":"object","properties":{"a":{"type":"integer"}}}' in t
    assert tok.render([{"role": "user", "content": "q"}], enable_thinking=False).endswith("<ctrl1><ctrl2>")


def test_matches_sentencepiece_model(tok):
    spm = pytest.importorskip("sentencepiece")
    sp = spm.SentencePieceProcessor(model_file=str(D / "tokenizer.model"))
    for s in ["Hello, world!", "  two  spaces\ttab\nnewline", "def f(x):\n    return x ** 2  # 日本語 🙂",
              "AMBER vault 123456 is", "ÅÉÎõü – “quotes” ‘x’ …"]:
        assert tok.encode(s) == sp.encode(s), s
