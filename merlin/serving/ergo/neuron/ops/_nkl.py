"""Which nki-library the attention kernels import: the image's `nkilib` (2.33, default) or, with ERGO_NKILIB=main, a
vendored snapshot of nki-library main at `ergo._nkimain` (only on experiment branches; used for A/B measurements)."""

import importlib
import os


def nkl(name: str):
    """nkl("core.attention.attention_tkg") -> the module from the selected library."""
    root = "merlin.serving.ergo._nkimain" if os.environ.get("ERGO_NKILIB") == "main" else "nkilib"
    return importlib.import_module(f"{root}.{name}")
