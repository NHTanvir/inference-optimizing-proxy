"""OpenAI-compatible endpoint on 127.0.0.1. Requests with tools, and technique `none`, pass straight through."""

from __future__ import annotations

import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import engine
from .select import TECHNIQUES, choose
from .upstream import Upstream, UpstreamError

MAX_BODY = 10 * 1024 * 1024


def make_server(
    up: Upstream,
    port: int = 8788,
    default: str = "none",
    token: str | None = None,
    sample_temperature: float | None = None,
) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(
            self, status: int, body: bytes, ctype: str = "application/json", headers: dict[str, str] | None = None
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _err(self, status: int, message: str, code: str = "iop_error", typ: str = "invalid_request_error") -> None:
            self._send(status, json.dumps({"error": {"type": typ, "message": message, "code": code}}).encode())

        def _authed(self) -> bool:
            if not token:
                return True
            given = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip() or (
                self.headers.get("x-api-key") or ""
            )
            return hmac.compare_digest(given, token)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                return self._send(200, b'{"ok": true}')
            if not self._authed():
                return self._err(401, "missing or wrong IOP_TOKEN", "unauthorized")
            if self.path.rstrip("/") == "/v1/models":
                ids = [f"{t}-<model>" for t in TECHNIQUES if t != "none"]
                return self._send(
                    200,
                    json.dumps(
                        {
                            "object": "list",
                            "data": [
                                {"id": i, "object": "model", "owned_by": "inference-optimizing-proxy"} for i in ids
                            ],
                        }
                    ).encode(),
                )
            self._err(404, "only /v1/chat/completions, /v1/models and /healthz are served", "not_found")

        def do_POST(self) -> None:
            if not self._authed():
                return self._err(401, "missing or wrong IOP_TOKEN", "unauthorized")
            if self.path.split("?")[0].rstrip("/") != "/v1/chat/completions":
                return self._err(404, "only /v1/chat/completions is served", "not_found")
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._err(413, "request body over 10 MB", "too_large")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._err(400, "the body must be a JSON object")
            try:
                sel = choose(body, default)
            except ValueError as error:
                return self._err(400, str(error))
            passthrough = sel.technique == "none" or bool(body.get("tools"))
            try:
                if passthrough:
                    clean = {k: v for k, v in body.items() if k != "iop"}
                    clean["model"] = sel.model
                    if clean.get("stream"):
                        resp = up.open_stream(clean)
                        self.send_response(200)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream"))
                        self.send_header("Connection", "close")
                        self.send_header("x-iop-technique", "none")
                        self.end_headers()
                        self.close_connection = True
                        try:
                            for line in iter(lambda: resp.read1(8192), b""):
                                self.wfile.write(line)
                                self.wfile.flush()
                        finally:
                            resp.close()
                        return
                    r = up.chat(clean)
                    return self._send(
                        r.status, json.dumps(r.data).encode(), headers={"x-iop-technique": "none", "x-iop-calls": "1"}
                    )
                res = engine.run(up, body, sel, sample_temperature)
            except UpstreamError as error:
                if error.body:
                    return self._send(error.status, error.body)
                return self._err(
                    error.status if error.status >= 400 else 502, str(error), "upstream_error", "api_error"
                )
            if body.get("stream"):
                self._send(200, stream_body(res.response), "text/event-stream", res.headers)
            else:
                self._send(200, json.dumps(res.response, ensure_ascii=False).encode(), headers=res.headers)

    server = ThreadingHTTPServer(("127.0.0.1", port), H)
    server.daemon_threads = True
    return server


def stream_body(resp: dict[str, Any]) -> bytes:
    """The finished answer as SSE chunks, then one usage chunk, then [DONE]."""
    base = {"id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"], "model": resp["model"]}
    content = resp["choices"][0]["message"]["content"]
    events = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": resp["usage"]},
    ]
    return ("".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events) + "data: [DONE]\n\n").encode()
