"""Smoke test: the package skeleton imports."""
import importlib

import pytest


@pytest.mark.parametrize("mod", ["merlin.serving.ergo", "merlin.serving.ergo.reference", "merlin.serving.ergo.neuron",
                                 "merlin.serving.ergo.neuron.ops", "merlin.serving.ergo.neuron.engine",
                                 "merlin.serving.ergo.neuron.bench", "merlin.serving.ergo.neuron.tests",
                                 "merlin.serving.ergo.service"])
def test_import(mod):
    importlib.import_module(mod)
