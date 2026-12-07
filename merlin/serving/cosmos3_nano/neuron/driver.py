"""Rank-0 control plane for ``TPEngine``: broadcast a command, every rank runs it, rank 0 keeps the result.

``DeviceBackbone`` gives ``model.reference.Cosmos3Omni`` the device backbone (same und/gen contract as
``RefBackbone``), so the host-side packing, heads and the diffusers pipeline stay unchanged.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


class Driver:
    def __init__(self, engine, world: int):
        self.engine, self.world = engine, world

    def call(self, op: str, *args):
        if self.world > 1:
            dist.broadcast_object_list([(op, args)], src=0)
        return getattr(self.engine, op)(*args)

    def stop(self):
        if self.world > 1:
            dist.broadcast_object_list([("stop", ())], src=0)


def follow(engine) -> None:
    """Ranks 1..: run rank 0's commands until it says stop."""
    while True:
        box = [None]
        dist.broadcast_object_list(box, src=0)
        op, args = box[0]
        if op == "stop":
            return
        getattr(engine, op)(*args)


class DeviceBackbone:
    def __init__(self, driver: Driver):
        self.d = driver
        self.n = 0

    def und(self, x, cos, sin, past=None):
        assert past is None
        handle = f"u{self.n}"
        self.n += 1
        self.d.call("und", handle, x, cos, sin)
        return None, handle

    def gen(self, x, cos, sin, kv, key_mask=None):
        assert key_mask is None
        return self.d.call("gen", kv, x, cos, sin)


@torch.no_grad()
def greedy(driver: Driver, model, ids: list[int], n: int, ctx: int = 1024, force: list[int] | None = None,
           eos: tuple[int, ...] = (), times: list | None = None):
    """Greedy (or teacher-forced with ``force``) decoding on the device. -> (tokens, per-step logits [n, V]).
    ``times``: appended with the prefill wall time, then each decode step's (seconds)."""
    import time

    x = model.heads.embed[torch.tensor(ids)]
    cos, sin = model.rope(torch.arange(len(ids)))
    t = time.perf_counter()
    lg = driver.call("ar_prefill", x, cos, sin, ctx)
    if times is not None:
        times.append(time.perf_counter() - t)
    toks, logits = [], [lg]
    for i in range(n):
        tok = int(lg.argmax()) if force is None else force[i]
        toks.append(int(lg.argmax()))
        if i == n - 1 or (force is None and tok in eos):
            break
        p = len(ids) + i
        cos, sin = model.rope(torch.tensor([p]))
        t = time.perf_counter()
        lg = driver.call("ar_decode", model.heads.embed[torch.tensor([tok])], cos, sin, p)
        if times is not None:
            times.append(time.perf_counter() - t)
        logits.append(lg)
    return toks, torch.stack(logits)
