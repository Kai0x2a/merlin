"""Greedy verification rule and the engine's per-request spec result (pure Python: the service imports it).

A verify block feeds [anchor, d1, .., dN] at positions p .. p + N; the target's argmax after each of them is
tokens = [g0, .., gN]. Draft d(i+1) is accepted while it equals g(i): k = accept_len(drafts, tokens) leading drafts
are accepted, the step emits g0 .. gk (k + 1 tokens: every one a target argmax on the greedy path, so the output is
plain greedy decoding's), and the next anchor is gk at position p + k + 1.
"""

from __future__ import annotations

from typing import NamedTuple


class SpecOut(NamedTuple):
    """ModelRunner.step's value for a dspark-tracked request whose row(s) were sampled: the target argmax of every
    sampled piece in group order (one entry for a prefill end / a plain decode row) and the next drafts, proposed from
    the anchor tokens[accept_len(drafts_in, tokens)]."""
    tokens: list
    drafts: list


def accept_len(drafts, tokens) -> int:
    """Number of leading drafts equal to the target's argmax at the previous position (drafts[i] vs tokens[i])."""
    k = 0
    for d, g in zip(drafts or (), tokens):
        if int(d) != int(g):
            break
        k += 1
    return k
