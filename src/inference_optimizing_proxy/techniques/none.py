from __future__ import annotations

from .base import Ctx, Out, base_body, call


def run(ctx: Ctx) -> Out | None:
    r = call(ctx, base_body(ctx))
    return Out(r.text, r.data) if r else None
