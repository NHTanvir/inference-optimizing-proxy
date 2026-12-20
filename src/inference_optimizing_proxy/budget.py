"""Counts every upstream call and token of one request, and refuses calls beyond the caps."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class Budget:
    max_calls: int = 8
    max_total_tokens: int | None = None
    calls: int = 0
    prompt: int = 0
    completion: int = 0
    truncated: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def acquire(self) -> bool:
        """Reserve one call. False means a cap was reached; the technique then returns what it has."""
        with self._lock:
            if self.calls >= self.max_calls:
                self.truncated = self.truncated or "max_calls"
                return False
            if self.max_total_tokens is not None and self.prompt + self.completion >= self.max_total_tokens:
                self.truncated = self.truncated or "max_total_tokens"
                return False
            self.calls += 1
            return True

    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls)

    def add(self, usage: dict[str, int] | None) -> None:
        if not usage:
            return
        with self._lock:
            self.prompt += int(usage.get("prompt_tokens", 0) or 0)
            self.completion += int(usage.get("completion_tokens", 0) or 0)

    @property
    def total(self) -> int:
        return self.prompt + self.completion

    def usage(self) -> dict[str, int]:
        return {"prompt_tokens": self.prompt, "completion_tokens": self.completion, "total_tokens": self.total}
