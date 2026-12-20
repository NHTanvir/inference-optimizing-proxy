"""Best of N: N samples and one judge call that answers with a number."""

from __future__ import annotations

import re

from .base import Ctx, Out, base_body, call, samples

JUDGE = "You are choosing the best answer to the question below. Reply with only the number of the best answer."


def run(ctx: Ctx) -> Out | None:
    rs = samples(ctx, ctx.sel.n, reserve=1)
    if not rs:
        return None
    if len(rs) == 1:
        return Out(rs[0].text, rs[0].data)
    question = "\n".join(str(m.get("content", "")) for m in (ctx.body.get("messages") or []) if m.get("role") == "user")
    listing = "\n\n".join(f"Answer {i + 1}:\n{r.text}" for i, r in enumerate(rs))
    b = base_body(ctx)
    b["messages"] = [
        {"role": "system", "content": JUDGE},
        {"role": "user", "content": f"Question:\n{question}\n\n{listing}\n\nWhich answer number is best?"},
    ]
    b["temperature"] = 0
    j = call(ctx, b)
    pick = 0
    if j and (m := re.search(r"\d+", j.text)):
        pick = min(max(int(m.group(0)) - 1, 0), len(rs) - 1)
    return Out(rs[pick].text, rs[pick].data)
