"""Shared, torch-free model facts for the service and the engine.

The model configuration itself is the reference agent's `ergo.reference.config.ErgoConfig` (re-exported here):
layer i is global (full attention, NoPE) when (i + 1) % 4 == 0 -> 3, 7, ..., 63; the other 48 are sliding-window 512
(RoPE); layer 0 is a dense ReLU^2 MLP, layers 1..63 MoE.
"""

from __future__ import annotations

import os
from pathlib import Path

from merlin.serving.ergo.reference.config import ErgoConfig, tiny_config  # noqa: F401  (owner: reference agent)

DEFAULT_META_DIRS = ("/scratch/models/ergo-meta", "/scratch/models/ergo/fp8-row-kn", "/scratch/models/ergo/mxfp4")
EOS_IDS = (1, 248)  # generation_config.json eos_token_id: <eos>, <ctrl100> (end of turn)


def meta_dir() -> Path:
    """The directory holding config.json / tokenizer.json / chat_template.jinja: $ERGO_META_DIR if it has them, else
    the first default that does, else $ERGO_MODEL_DIR."""
    cands = [os.environ.get("ERGO_META_DIR", "")] + list(DEFAULT_META_DIRS) + [os.environ.get("ERGO_MODEL_DIR", "")]
    for c in cands:
        if c and Path(c, "tokenizer.json").is_file() and Path(c, "config.json").is_file():
            return Path(c)
    raise FileNotFoundError(f"no Ergo tokenizer.json + config.json in {cands}")
