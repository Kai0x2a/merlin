"""TEST-ONLY CPU stand-in for the Neuron model runner (`ErgoStubRunner`), used by the service tests and the AgentX
shape test. No model: it models what the device KV pools would hold and derives every output token from what it
reads there, so a scheduling or prefix-reuse bug (a wrong page, a stale window, another request's prefix) changes the
outputs or trips an assertion.

Memory model, per DP group: global pages and local pages (128 slots each, None = never written), a host store. A step
applies its KV ops, then for every sequence: checks that every global position < start is written, that the local
window [max(0, start - 511), start) is written and equals the global copy of the same positions, writes the fed tokens
at their positions (global and local), and for a sampled sequence returns `next_token` of the context it reads:

    next(ctx) = 1000 + (31 * C + 17 * Wn + p) mod 50000, p = len(ctx) - 1
    C  = sum_j (j + 1) * S_j mod M  over global pages j of ctx, S_j = sum_i (i + 1) * tok mod M over the page's slots
    Wn = sum over the window positions q in [max(0, p - 511), p] of tok_q * (q - p + 600) mod M

`expected(prompt, n)` computes the same outputs from the token list alone (the reference for tests). Step time:
ERGO_STUB_PREFILL_MS (per prefill/mixed step, default 20) and ERGO_STUB_DECODE_MS (per decode step, default 10).
"""

from __future__ import annotations

import os
import time

from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS as PAGE, WINDOW, ModelRunner, StepBatch, resolve_feed

M = 1_000_003


def _page_sum(slots) -> int:
    return sum((i + 1) * t for i, t in enumerate(slots) if t is not None) % M


def next_token_from(ctx) -> int:
    """The stub model on a plain token list (the reference)."""
    p = len(ctx) - 1
    C = 0
    for j in range(0, p // PAGE + 1):
        C = (C + (j + 1) * _page_sum(ctx[j * PAGE:(j + 1) * PAGE])) % M
    Wn = sum(ctx[q] * (q - p + 600) for q in range(max(0, p - WINDOW + 1), p + 1)) % M
    return 1000 + (31 * C + 17 * Wn + p) % 50000


def expected(prompt, n: int) -> list[int]:
    ctx, out = list(prompt), []
    for _ in range(n):
        t = next_token_from(ctx)
        out.append(t)
        ctx.append(t)
    return out


class ErgoStubRunner(ModelRunner):
    def __init__(self, groups: int, global_pages: int, local_pages: int, max_seqs: int, check: bool = True):
        self.groups = groups
        self.cap = dict(groups=groups, global_pages=global_pages, local_pages=local_pages, max_seqs=max_seqs,
                        page_bytes={"g": 1 << 20, "l": 3 << 20})
        self.g = [[[None] * PAGE for _ in range(global_pages)] for _ in range(groups)]
        self.l = [[[None] * PAGE for _ in range(local_pages)] for _ in range(groups)]
        self.host: list[dict] = [{} for _ in range(groups)]
        self.check = check
        self.prefill_s = float(os.environ.get("ERGO_STUB_PREFILL_MS", "20")) / 1e3
        self.decode_s = float(os.environ.get("ERGO_STUB_DECODE_MS", "10")) / 1e3
        self.steps = 0
        self.ops_run = 0
        self.seen: set = set()  # rids whose resumed context was checked
        self.psum: list[dict] = [{} for _ in range(groups)]  # cached sums of complete global pages

    def launch(self, batch: StepBatch, feed=None):
        """Pipelined steps (ERGO_PIPELINE=1) run lazily in launch order, like a device queue: a step executes when its
        result or a later step's is read, so the scheduler completes step N before N + 1 has touched the pools (a page
        freed or reused too early shows up)."""
        assert not batch.feed or (feed is not None and feed.batch.step == batch.feed), (batch.step, batch.feed)
        h = _Pending(self, batch, feed, getattr(self, "_last", None))
        self._last = h
        return h

    def reset(self) -> None:
        self._last = None
        P = len(self.g[0][0])
        self.g = [[[None] * P for _ in range(len(G))] for G in self.g]
        self.l = [[[None] * P for _ in range(len(L))] for L in self.l]
        self.host = [{} for _ in range(self.groups)]
        self.seen.clear()
        self.psum = [{} for _ in range(self.groups)]

    def kv_capacity(self) -> dict:
        return dict(self.cap)

    def _ops(self, g: int, ops) -> None:
        for op in ops:
            self.ops_run += 1
            if op[0] in ("spill", "fill") and op[1] == "g":
                self.psum[g].pop(op[3] if op[0] == "fill" else op[2], None)
            if op[0] == "spill":
                _, pool, page, hid = op
                self.host[g][hid] = list((self.g if pool == "g" else self.l)[g][page])
            elif op[0] == "fill":
                _, pool, hid, page = op
                (self.g if pool == "g" else self.l)[g][page] = list(self.host[g][hid])
            elif op[0] == "hfree":
                self.host[g].pop(op[1], None)
            else:
                raise ValueError(op)

    def step(self, batch: StepBatch) -> dict[int, int]:
        t0 = time.monotonic()
        for g, ops in enumerate(batch.ops):
            self._ops(g, ops)
        out = {}
        for s in batch.seqs:
            G, Lm = self.g[s.group], self.l[s.group]

            def gslot(q):
                return G[s.gpages[q // PAGE]][q % PAGE]

            def lslot(q):
                return Lm[s.lpages[q // PAGE - s.lbase]][q % PAGE]

            if self.check:
                lo = max(0, s.start - WINDOW + 1)
                if s.rid not in self.seen:  # the reused prefix, once per request (O(L))
                    self.seen.add(s.rid)
                    for q in range(0, s.start):
                        assert gslot(q) is not None, (s.rid, "global position not written", q, s.start)
                for q in range(lo, s.start):
                    assert lslot(q) == gslot(q), (s.rid, "local window differs from global", q, s.start)
            PS = self.psum[s.group]
            for j in range(s.start // PAGE, (s.end - 1) // PAGE + 1):
                PS.pop(s.gpages[j], None)
            for i, t in enumerate(s.tokens):
                q = s.start + i
                G[s.gpages[q // PAGE]][q % PAGE] = t
                Lm[s.lpages[q // PAGE - s.lbase]][q % PAGE] = t
            if s.sample:
                p = s.end - 1
                C = 0
                for j in range(0, p // PAGE + 1):
                    pg = s.gpages[j]
                    if j == p // PAGE:
                        v = _page_sum(G[pg][:p % PAGE + 1])
                    else:
                        v = PS.get(pg)
                        if v is None:
                            v = PS[pg] = _page_sum(G[pg])
                    C = (C + (j + 1) * v) % M
                Wn = sum(lslot(q) * (q - p + 600) for q in range(max(0, p - WINDOW + 1), p + 1)) % M
                out[s.rid] = 1000 + (31 * C + 17 * Wn + p) % 50000
        self.steps += 1
        dt = (self.prefill_s if batch.kind != "decode" else self.decode_s) - (time.monotonic() - t0)
        if dt > 0:
            time.sleep(dt)
        return out


class _Pending:
    def __init__(self, runner: ErgoStubRunner, batch: StepBatch, feed, prev):
        self.runner, self.batch, self.feed, self.prev, self.out = runner, batch, feed, prev, None

    def result(self) -> dict:
        if self.out is None:
            if self.prev is not None:  # in launch order
                self.prev.result()
            b = resolve_feed(self.batch, self.feed.result()) if self.batch.feed else self.batch
            self.out = self.runner.step(b)
            self.prev = self.feed = None
        return self.out
