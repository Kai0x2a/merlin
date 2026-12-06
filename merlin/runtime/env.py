"""Environment flag helpers shared across Neuron and CPU-emulation runners."""

from __future__ import annotations

import os


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def cpu_sync_collectives_enabled() -> bool:
    """CPU Gloo emulation defaults to synchronous c10d collectives to avoid PyTorch ProcessGroupGloo async-free races."""
    return env_flag("MERLIN_CPU_SYNC_COLL", default=env_flag("ERGO_CPU_SYNC_COLL", default=True))
