"""Tiny model-agnostic runtime helpers shared across Merlin projects."""

from .env import cpu_sync_collectives_enabled, env_flag

__all__ = ["cpu_sync_collectives_enabled", "env_flag"]
