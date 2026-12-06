"""Thin, model-agnostic OpenAI-compatible serving contract shared across Merlin serving stacks."""

from .protocol import BackendState, GenerateRequest, ServingBackend, StreamDelta, UsageStats
from .schemas import (
    make_chat_chunk,
    make_chat_response,
    make_completion_response,
    make_models_response,
    sse_data,
    sse_done,
)

__all__ = [
    "BackendState",
    "GenerateRequest",
    "ServingBackend",
    "StreamDelta",
    "UsageStats",
    "make_chat_chunk",
    "make_chat_response",
    "make_completion_response",
    "make_models_response",
    "sse_data",
    "sse_done",
]
