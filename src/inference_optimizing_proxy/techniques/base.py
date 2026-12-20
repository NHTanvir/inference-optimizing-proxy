"""Shared pieces: the request without proxy settings, one budgeted call, and parallel samples (never the `n` parameter)."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..budget import Budget
from ..select import Selection
from ..upstream import Reply, Upstream, UpstreamError


@dataclass
class Ctx:
    up: Upstream
    body: dict[str, Any]
    sel: Selection
    budget: Budget
    sample_temperature: float | None = None
    last_error: UpstreamError | None = None


@dataclass
class Out:
    text: str
    data: dict[str, Any] | None = None


def base_body(ctx: Ctx) -> dict[str, Any]:
    b = copy.deepcopy(ctx.body)
    b.pop("iop", None)
    b.pop("n", None)
    b["model"] = ctx.sel.model
    b["stream"] = False
    return b


def call(ctx: Ctx, body: dict[str, Any]) -> Reply | None:
    """One upstream call, if the budget allows it. Failures are remembered, not raised, so other samples can still win."""
    if not ctx.budget.acquire():
        return None
    try:
        r = ctx.up.chat(body)
    except UpstreamError as error:
        ctx.last_error = error
        return None
    ctx.budget.add(r.usage)
    return r


def samples(ctx: Ctx, n: int, body: dict[str, Any] | None = None, reserve: int = 0) -> list[Reply]:
    """n parallel single-sample requests, leaving `reserve` calls of budget for a judge or aggregator."""
    b = body or base_body(ctx)
    if ctx.sample_temperature is not None and "temperature" not in b:
        b["temperature"] = ctx.sample_temperature
    k = min(n, max(0, ctx.budget.remaining_calls() - reserve))
    if k < n:
        ctx.budget.truncated = ctx.budget.truncated or "max_calls"
    if k == 0:
        return []
    with ThreadPoolExecutor(max_workers=k) as pool:
        results = list(pool.map(lambda _: call(ctx, copy.deepcopy(b)), range(k)))
    return [r for r in results if r is not None]
