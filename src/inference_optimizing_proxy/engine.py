"""One request through one technique, with the summed bill."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from .budget import Budget
from .select import Selection
from .techniques import RUNNERS
from .techniques.base import Ctx
from .upstream import Upstream, UpstreamError


@dataclass
class Result:
    response: dict[str, Any]
    headers: dict[str, str]


def run(up: Upstream, body: dict[str, Any], sel: Selection, sample_temperature: float | None = None) -> Result:
    """Raises UpstreamError (with the last upstream status) when every call failed: never an empty 200."""
    budget = Budget(sel.max_calls, sel.max_total_tokens)
    ctx = Ctx(up, body, sel, budget, sample_temperature)
    out = RUNNERS[sel.technique](ctx)
    if out is None:
        raise ctx.last_error or UpstreamError("no upstream call could be made within the caps", 429)
    resp = {
        "id": f"chatcmpl-iop-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": sel.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": out.text}, "finish_reason": "stop"}],
        "usage": budget.usage(),
    }
    h = {"x-iop-technique": sel.technique, "x-iop-calls": str(budget.calls), "x-iop-total-tokens": str(budget.total)}
    if budget.truncated:
        h["x-iop-truncated"] = budget.truncated
    return Result(resp, h)
