from __future__ import annotations

from collections.abc import Callable

from . import bon, cot_reflection, moa, none, re2, self_consistency
from .base import Ctx, Out

RUNNERS: dict[str, Callable[[Ctx], Out | None]] = {
    "none": none.run,
    "re2": re2.run,
    "cot_reflection": cot_reflection.run,
    "self_consistency": self_consistency.run,
    "bon": bon.run,
    "moa": moa.run,
}
DESCRIPTIONS = {
    "none": "pass the request through",
    "re2": "repeat the question once (1 call)",
    "cot_reflection": "think, reflect, answer in one call; returns the answer only",
    "self_consistency": "N samples, majority vote on the extracted answer",
    "bon": "N samples and one judge call",
    "moa": "N drafts and one aggregator call",
}

__all__ = ["DESCRIPTIONS", "RUNNERS", "Ctx", "Out"]
