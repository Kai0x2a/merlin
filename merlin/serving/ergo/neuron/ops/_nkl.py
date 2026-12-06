"""Helper to import modules from `nkilib`."""

import importlib


def nkl(name: str):
    """Import `nkilib.<name>`."""
    return importlib.import_module(f"nkilib.{name}")
