"""Pure-Python unit tests for `merlin.api` schemas and protocol."""

from __future__ import annotations

import json

from merlin.api import (
    BackendState,
    GenerateRequest,
    StreamDelta,
    UsageStats,
    make_chat_chunk,
    make_chat_response,
    make_completion_response,
    make_models_response,
    sse_data,
    sse_done,
)


def test_usage_and_chat_response():
    usage = UsageStats(prompt_tokens=100, completion_tokens=20, cached_tokens=80)
    resp = make_chat_response(
        "chatcmpl-1",
        "Amazon-FMR/Ergo",
        content="hello",
        reasoning_content="think",
        usage=usage,
        created=1234,
    )
    assert resp["object"] == "chat.completion"
    assert resp["choices"][0]["message"]["reasoning_content"] == "think"
    assert resp["usage"]["total_tokens"] == 120
    assert resp["usage"]["prompt_tokens_details"]["cached_tokens"] == 80


def test_sse_chunk_roundtrip():
    chunk = make_chat_chunk("chatcmpl-2", "ergo", delta={"content": "ok"}, created=1)
    raw = sse_data(chunk)
    assert raw.startswith(b"data: ") and raw.endswith(b"\n\n")
    parsed = json.loads(raw[len(b"data: ") :].decode("utf-8"))
    assert parsed["choices"][0]["delta"]["content"] == "ok"
    assert sse_done() == b"data: [DONE]\n\n"


def test_models_and_completion_helpers():
    models = make_models_response(["ergo", "glm5"], created=1)
    assert [m["id"] for m in models["data"]] == ["ergo", "glm5"]
    comp = make_completion_response(
        "cmpl-1", "ergo", text="world", usage=UsageStats(prompt_tokens=5, completion_tokens=1), created=1
    )
    assert comp["choices"][0]["text"] == "world"


def test_dataclasses_construct():
    req = GenerateRequest(request_id="r1", model="ergo", prompt_token_ids=[1, 2], max_tokens=16)
    delta = StreamDelta(content="hi", finish_reason="stop")
    state = BackendState(model="ergo", ready=True, profile="C32")
    assert req.temperature == 0.0
    assert delta.finish_reason == "stop"
    assert state.ready is True
