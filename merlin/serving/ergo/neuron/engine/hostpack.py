"""Per-step index tensors in a few host->device transfers (engine2). `NeuronOps.begin` builds a step's index tensors
on the host (page tables, rope tables, CP indices, row masks, embed ids, head rows: ~20-25 small tensors); shipping
each with its own `.to(device)` cost ~1.3 ms apiece on Neuron lite (j234: 32 ms per C1 decode step, 77 ms at C32,
with the device idle). `pack` flattens a pytree of host tensors into one 1-D buffer per dtype plus a hashable spec;
the step ships the buffers (one transfer each) and the region body calls `unpack` (constant slices + views inside the
graph: the spec depends only on shapes, the same on every rank, so the graphs stay rank-uniform).

Spec leaves: ("T", dtype, offset, shape) for a tensor, ("V", value) for a hashable non-tensor; containers ("D", ((key,
spec), ...)), ("L", (spec, ...)), ("U", (spec, ...)) for dict / list / tuple."""

from __future__ import annotations

import math

import torch


def pack(tree):
    """-> ({dtype name: 1-D host tensor}, spec)."""
    parts: dict[str, list] = {}
    sizes: dict[str, int] = {}

    def walk(t):
        if isinstance(t, torch.Tensor):
            k = str(t.dtype).replace("torch.", "")
            off = sizes.get(k, 0)
            flat = t.detach().reshape(-1)
            parts.setdefault(k, []).append(flat)
            sizes[k] = off + flat.numel()
            return ("T", k, off, tuple(t.shape))
        if isinstance(t, dict):
            return ("D", tuple((key, walk(v)) for key, v in t.items()))
        if isinstance(t, list):
            return ("L", tuple(walk(v) for v in t))
        if isinstance(t, tuple):
            return ("U", tuple(walk(v) for v in t))
        hash(t)  # non-tensor leaves become graph constants: they must be hashable (and rank-uniform)
        return ("V", t)

    spec = walk(tree)
    return {k: torch.cat(v) if len(v) > 1 else v[0].clone() for k, v in parts.items()}, spec


def unpack(bufs: dict, spec):
    """Inverse of `pack` on the (device) buffers: views of constant slices (traced into the region graph)."""
    tag = spec[0]
    if tag == "T":
        _, k, off, shape = spec
        n = math.prod(shape)
        return bufs[k][off:off + n].view(shape)
    if tag == "D":
        return {key: unpack(bufs, v) for key, v in spec[1]}
    if tag == "L":
        return [unpack(bufs, v) for v in spec[1]]
    if tag == "U":
        return tuple(unpack(bufs, v) for v in spec[1])
    return spec[1]


def map_tensors(tree, fn, path=""):
    """The same pytree with every tensor t replaced by fn(path, t) (paths name the leaves stably per step layout)."""
    if isinstance(tree, torch.Tensor):
        return fn(path, tree)
    if isinstance(tree, dict):
        return {k: map_tensors(v, fn, f"{path}/{k}") for k, v in tree.items()}
    if isinstance(tree, list):
        return [map_tensors(v, fn, f"{path}/{i}") for i, v in enumerate(tree)]
    if isinstance(tree, tuple):
        return tuple(map_tensors(v, fn, f"{path}/{i}") for i, v in enumerate(tree))
    return tree
