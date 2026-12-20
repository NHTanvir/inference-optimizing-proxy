"""One call with think / reflect / output tags; only the output part is returned."""

from __future__ import annotations

import re

from .base import Ctx, Out, base_body, call

SYSTEM = "Think step by step inside <thinking></thinking>. Then check your reasoning for mistakes inside <reflection></reflection>. Finally give the answer to the user inside <output></output>."


def run(ctx: Ctx) -> Out | None:
    b = base_body(ctx)
    b["messages"] = [{"role": "system", "content": SYSTEM}, *(b.get("messages") or [])]
    r = call(ctx, b)
    if r is None:
        return None
    m = re.search(r"<output>(.*?)(?:</output>|$)", r.text, re.S)
    return Out(m.group(1).strip() if m else r.text, r.data)
