"""Mixture of agents: N drafts, then one aggregator call that sees all of them."""

from __future__ import annotations

from .base import Ctx, Out, base_body, call, samples

AGG = "You are given several draft answers to the user's request. Combine their best parts, fix any mistakes, and write one final answer to the user. Do not mention the drafts."


def run(ctx: Ctx) -> Out | None:
    rs = samples(ctx, ctx.sel.n, reserve=1)
    if not rs:
        return None
    drafts = "\n\n".join(f"Draft {i + 1}:\n{r.text}" for i, r in enumerate(rs))
    b = base_body(ctx)
    b["messages"] = [
        {"role": "system", "content": AGG},
        *(b.get("messages") or []),
        {"role": "user", "content": f"Drafts:\n\n{drafts}\n\nWrite the final answer."},
    ]
    r = call(ctx, b)
    return Out(r.text, r.data) if r else Out(rs[0].text, rs[0].data)
