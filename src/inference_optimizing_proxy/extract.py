"""Final answers out of free text, so samples can be compared and voted on."""

from __future__ import annotations

import json
import re

BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
ANSWER = re.compile(r"(?:final answer|answer)\s*(?:is)?\s*[:=\-]\s*(.+)", re.I)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def normalise(s: str) -> str:
    s = s.strip().strip("*`'\" ").rstrip(".").strip()
    if re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", s):
        s = s.replace(",", "")
        return str(float(s)).rstrip("0").rstrip(".") if "." in s else s
    return s.lower()


def extract(text: str, mode: str = "auto", pattern: str | None = None) -> str:
    """boxed, an `Answer:` line, a JSON `answer` field, the last number, or the last line, in that order (or the one mode asked for)."""
    t = text.strip()
    if mode == "regex" and pattern:
        m = re.search(pattern, t, re.S)
        return normalise(m.group(1) if m and m.groups() else (m.group(0) if m else ""))
    if mode in ("auto", "boxed") and (boxed := list(BOXED.finditer(t))):
        return normalise(boxed[-1].group(1))
    if mode in ("auto", "answer") and (m2 := list(ANSWER.finditer(t))):
        return normalise(m2[-1].group(1).splitlines()[0])
    if mode in ("auto", "json"):
        for blob in re.findall(r"\{[^{}]*\}", t)[::-1]:
            try:
                v = json.loads(blob)
            except json.JSONDecodeError:
                continue
            if isinstance(v, dict) and "answer" in v:
                return normalise(str(v["answer"]))
    if mode in ("auto", "number") and (n := NUMBER.findall(t)):
        return normalise(n[-1])
    return normalise(t.splitlines()[-1]) if t else ""
