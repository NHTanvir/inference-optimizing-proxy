"""One OpenAI-compatible client over urllib: a concurrency cap per upstream and backoff that honours Retry-After."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class UpstreamError(Exception):
    def __init__(self, message: str, status: int = 502, body: bytes = b"") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


@dataclass
class Reply:
    status: int
    data: dict[str, Any]

    @property
    def text(self) -> str:
        return str(((self.data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")

    @property
    def usage(self) -> dict[str, int]:
        return self.data.get("usage") or {}


class Upstream:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        concurrency: int = 4,
        timeout: float = 300.0,
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base = base_url.rstrip("/")
        self.key = api_key
        self.timeout = timeout
        self.retries = retries
        self.sleep = sleep
        self.sem = threading.BoundedSemaphore(max(1, concurrency))

    def _request(self, path: str, body: dict[str, Any]) -> urllib.request.Request:
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        return urllib.request.Request(f"{self.base}{path}", data=json.dumps(body).encode(), headers=headers)

    def chat(self, body: dict[str, Any]) -> Reply:
        """A non-streaming chat call. 429 and 5xx are retried with the server's Retry-After (capped at 30 s); other errors raise at once."""
        last = UpstreamError("no attempt was made")
        for attempt in range(self.retries + 1):
            with self.sem:
                try:
                    with urllib.request.urlopen(
                        self._request("/chat/completions", {**body, "stream": False}), timeout=self.timeout
                    ) as r:  # noqa: S310
                        return Reply(r.status, json.loads(r.read()))
                except urllib.error.HTTPError as e:
                    raw = e.read()
                    last = UpstreamError(f"upstream returned {e.code}", e.code, raw)
                    wait = e.headers.get("Retry-After")
                    if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                        raise last from e
                    delay = (
                        min(30.0, float(wait))
                        if wait and wait.replace(".", "", 1).isdigit()
                        else min(30.0, 0.5 * 2**attempt)
                    )
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
                    last = UpstreamError(f"cannot reach the upstream: {e}")
                    if attempt == self.retries:
                        raise last from e
                    delay = min(30.0, 0.5 * 2**attempt)
            self.sleep(delay)
        raise last

    def open_stream(self, body: dict[str, Any]) -> Any:
        """The raw streaming response, for passthrough. The caller closes it."""
        try:
            return urllib.request.urlopen(
                self._request("/chat/completions", {**body, "stream": True}), timeout=self.timeout
            )  # noqa: S310
        except urllib.error.HTTPError as e:
            raise UpstreamError(f"upstream returned {e.code}", e.code, e.read()) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise UpstreamError(f"cannot reach the upstream: {e}") from e
