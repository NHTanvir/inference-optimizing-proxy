"""N samples, vote on the extracted answers, return the earliest sample whose answer won."""

from __future__ import annotations

from collections import Counter

from ..extract import extract
from .base import Ctx, Out, samples


def run(ctx: Ctx) -> Out | None:
    rs = samples(ctx, ctx.sel.n)
    if not rs:
        return None
    answers = [extract(r.text, ctx.sel.extract, ctx.sel.pattern) for r in rs]
    top = max(Counter(answers).values())
    winner = next(i for i, a in enumerate(answers) if Counter(answers)[a] == top)
    return Out(rs[winner].text, rs[winner].data)
