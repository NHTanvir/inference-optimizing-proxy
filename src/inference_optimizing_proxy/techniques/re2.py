"""Re-read: the last user message is repeated once. One call."""

from __future__ import annotations

from .base import Ctx, Out, base_body, call


def run(ctx: Ctx) -> Out | None:
    b = base_body(ctx)
    msgs = b.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            m["content"] = f"{m['content']}\n\nRead the question again: {m['content']}"
            break
    r = call(ctx, b)
    return Out(r.text, r.data) if r else None
