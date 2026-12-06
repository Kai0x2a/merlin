"""Pure-Python OpenAI response and SSE formatting helpers shared across serving stacks."""

from __future__ import annotations

import json
import time
from typing import Any

from .protocol import UsageStats


def sse_data(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")


def sse_done() -> bytes:
    return b"data: [DONE]\n\n"


def make_models_response(model_ids: list[str], *, created: int | None = None) -> dict[str, Any]:
    ts = int(time.time()) if created is None else created
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "created": ts, "owned_by": "merlin"} for m in model_ids],
    }


def make_chat_chunk(
    completion_id: str,
    model: str,
    *,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: UsageStats | None = None,
    created: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        out["usage"] = usage.to_openai_dict()
    return out


def make_chat_response(
    completion_id: str,
    model: str,
    *,
    content: str | None,
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    usage: UsageStats,
    created: int | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": usage.to_openai_dict(),
    }


def make_completion_response(
    completion_id: str,
    model: str,
    *,
    text: str,
    finish_reason: str = "stop",
    usage: UsageStats,
    created: int | None = None,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
        "usage": usage.to_openai_dict(),
    }
