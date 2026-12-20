"""Run a JSONL question set through each technique and report accuracy and cost, so you pay for a technique only where it helps."""

from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from . import engine
from .extract import extract, normalise
from .select import Selection
from .upstream import Upstream, UpstreamError


@dataclass
class Row:
    technique: str
    questions: int = 0
    correct: int = 0
    calls: int = 0
    tokens: int = 0
    ms: float = 0.0
    errors: int = 0

    @property
    def accuracy(self) -> float:
        return self.correct / self.questions if self.questions else 0.0


def load(path: Path | None = None) -> list[dict[str, Any]]:
    text = (
        path.read_text(encoding="utf-8")
        if path
        else (resources.files("inference_optimizing_proxy") / "data" / "sample.jsonl").read_text(encoding="utf-8")
    )
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def grade(item: dict[str, Any], text: str) -> bool:
    kind = item.get("grader", "exact")
    want = str(item["answer"])
    if kind == "regex":
        return re.search(want, text, re.S) is not None
    got = extract(text)
    if kind == "numeric":
        try:
            return abs(float(got.replace(",", "")) - float(want.replace(",", ""))) < 1e-6
        except ValueError:
            return False
    return got == normalise(want)


def run(
    up: Upstream, model: str, items: list[dict[str, Any]], techniques: list[str], n: int = 3, max_calls: int = 8
) -> list[Row]:
    rows = []
    for tech in techniques:
        row = Row(tech)
        for item in items:
            body = {"model": model, "messages": [{"role": "user", "content": item["question"]}]}
            t0 = time.perf_counter()
            row.questions += 1
            try:
                res = engine.run(up, body, Selection(tech, model, n=n, max_calls=max_calls))
            except UpstreamError:
                row.errors += 1
                continue
            row.ms += (time.perf_counter() - t0) * 1000
            row.calls += int(res.headers["x-iop-calls"])
            row.tokens += int(res.headers["x-iop-total-tokens"])
            row.correct += grade(item, res.response["choices"][0]["message"]["content"])
        rows.append(row)
    return rows


def table(rows: list[Row]) -> str:
    out = ["technique          accuracy  calls/q  tokens/q   ms/q  errors"]
    for r in rows:
        q = max(r.questions - r.errors, 1)
        out.append(
            f"{r.technique:<18} {r.accuracy:>7.0%} {r.calls / q:>8.1f} {r.tokens / q:>9.0f} {r.ms / q:>6.0f} {r.errors:>6}"
        )
    return "\n".join(out)


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["technique", "questions", "correct", "accuracy", "calls", "tokens", "ms", "errors"])
        for r in rows:
            w.writerow(
                [r.technique, r.questions, r.correct, f"{r.accuracy:.4f}", r.calls, r.tokens, round(r.ms), r.errors]
            )
