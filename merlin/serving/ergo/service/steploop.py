"""The worker's step driver (scaffold): schedule -> run -> complete, serial or pipelined.

Serial (default): `schedule()` a step, `runner.step()` it, `complete()` it.
Pipelined (env ERGO_PIPELINE=1, INTERFACES "Step pipelining"): a step is `launch`ed and left in flight; the next tick
builds the step after it with `schedule_ahead` (decode rows one position on, fed [FEED] from the in-flight step on
the device), launches that one, and only then reads the in-flight step's tokens and completes it, so the host work of
step N+1 (scheduling, the broadcast, the launch) runs while step N is on the device. When `schedule_ahead` declines
(prefill, an admission, KV ops, row rotation) the in-flight step completes first and the next one is scheduled as
usual (drain).
"""

from __future__ import annotations

import os
import time


def pipelined_env() -> bool:
    return os.environ.get("ERGO_PIPELINE", "0") == "1"


class StepLoop:
    def __init__(self, runner, pipelined: bool | None = None):
        self.runner = runner
        self.pipe = pipelined_env() if pipelined is None else pipelined
        self.pending = None  # (batch, handle, cached) launched, not completed
        self.t_done = None  # wall clock of the last completion (step times for Scheduler.note_step)

    def _note(self, sched, b) -> None:
        now = time.monotonic()
        if self.t_done is not None and hasattr(sched, "note_step"):
            sched.note_step(b.kind, now - self.t_done)
        self.t_done = now

    def busy(self) -> bool:
        return self.pending is not None

    def _extra(self, **ms) -> None:
        """Host section times of this step's lead-up, for the runner's step trace (NeuronRunner.trace_extra)."""
        if hasattr(self.runner, "trace_extra") or os.environ.get("ERGO_STEP_TRACE"):
            d = dict(ms, loop_ms=1e3 * self.loop_s, complete_ms=1e3 * self.complete_s)
            self.runner.trace_extra = d
            self.loop_s = 0.0

    loop_s = 0.0  # the worker's frontend-link time since the last step (worker.serve adds it)
    complete_s = 0.0  # the last complete()

    def tick(self, sched) -> list[tuple]:
        """One step of progress -> [(rid, token, finish, cached prompt tokens)] completed by it."""
        if self.pending is None:
            ts = time.monotonic()
            b = sched.schedule()
            if b is None:
                return []
            self._extra(sched_ms=1e3 * (time.monotonic() - ts))
            cached = {s.rid: sched.reqs[s.rid].cached for s in b.seqs if s.sample}
            self.t_done = time.monotonic()  # (a step started from idle: its time counts from here)
            if not self.pipe:
                toks = self.runner.step(b)
                tc = time.monotonic()
                out = self._out(sched.complete(b, toks), cached)
                self.complete_s = time.monotonic() - tc
                self._note(sched, b)
                return out
            self.pending = (b, self.runner.launch(b), cached)
            return []
        b, h, cached = self.pending
        ts = time.monotonic()
        nb = sched.schedule_ahead(b)
        nxt = None
        if nb is not None:
            self._extra(sched_ms=1e3 * (time.monotonic() - ts))
            nxt = (nb, self.runner.launch(nb, feed=h), {s.rid: sched.reqs[s.rid].cached for s in nb.seqs})
        self.pending = nxt
        tr = time.monotonic()
        toks = h.result()
        tc = time.monotonic()
        out = self._out(sched.complete(b, toks), cached)
        self.complete_s = time.monotonic() - tc
        self.result_s = tc - tr
        self._note(sched, b)
        return out

    def drain(self, sched) -> list[tuple]:
        """Complete the in-flight step (before reset / option changes / stop)."""
        if self.pending is None:
            return []
        b, h, cached = self.pending
        self.pending = None
        return self._out(sched.complete(b, h.result()), cached)

    @staticmethod
    def _out(done, cached) -> list[tuple]:
        return [(rid, tok, fin, cached.get(rid, 0)) for rid, tok, fin in done]
