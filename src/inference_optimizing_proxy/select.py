"""Which technique, and with what settings: extra_body.iop wins over a model prefix, which wins over the server default."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TECHNIQUES = ("none", "re2", "cot_reflection", "self_consistency", "bon", "moa")


@dataclass
class Selection:
    technique: str
    model: str
    n: int = 3
    max_calls: int = 8
    max_total_tokens: int | None = None
    extract: str = "auto"
    pattern: str | None = None


def choose(body: dict[str, Any], default: str = "none") -> Selection:
    model = str(body.get("model", ""))
    technique = default
    for slug in TECHNIQUES:
        if slug != "none" and model.startswith(f"{slug}-"):
            technique, model = slug, model[len(slug) + 1 :]
            break
    opts: dict[str, Any] = body["iop"] if isinstance(body.get("iop"), dict) else {}
    if "technique" in opts:
        technique = str(opts["technique"])
    if technique not in TECHNIQUES:
        raise ValueError(f"unknown technique '{technique}'; use one of: {', '.join(TECHNIQUES)}")
    sel = Selection(technique, model)
    for key, caster in (("n", int), ("max_calls", int), ("max_total_tokens", int)):
        if key in opts:
            try:
                setattr(sel, key, caster(opts[key]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"iop.{key} must be a number") from error
    if sel.n < 1 or sel.n > 16 or sel.max_calls < 1:
        raise ValueError("iop.n must be 1 to 16 and iop.max_calls at least 1")
    sel.extract = str(opts.get("extract", "auto"))
    sel.pattern = opts.get("pattern")
    return sel
