import itertools
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from inference_optimizing_proxy.budget import Budget
from inference_optimizing_proxy.extract import extract
from inference_optimizing_proxy.select import choose
from inference_optimizing_proxy.server import make_server
from inference_optimizing_proxy.upstream import Upstream


def fake_upstream(answers, status=200, headers=None, seen=None):
    cyc = itertools.cycle(answers)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if seen is not None:
                seen.append(body)
            if status != 200:
                raw = b'{"error":{"message":"slow"}}'
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            raw = json.dumps(
                {
                    "id": "c",
                    "model": body.get("model"),
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": next(cyc)}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 5},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def stack():
    made = []

    def build(answers, **kw):
        up = fake_upstream(answers, **kw)
        proxy = make_server(Upstream(f"http://127.0.0.1:{up.server_address[1]}/v1", retries=1, sleep=lambda s: None), 0)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        made.extend([up, proxy])
        return f"http://127.0.0.1:{proxy.server_address[1]}"

    yield build
    for s in made:
        s.shutdown()
        s.server_close()


def post(base, body):
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, dict(r.headers), json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"{}")


Q = {"model": "m", "messages": [{"role": "user", "content": "6*7? Answer: The answer is N."}]}


def test_self_consistency_majority_wins_and_bill_is_visible(stack):
    s, h, body = post(
        stack(["The answer is 42.", "The answer is 7.", "The answer is 42."]),
        {**Q, "iop": {"technique": "self_consistency", "n": 3}},
    )
    assert s == 200 and h["x-iop-technique"] == "self_consistency" and h["x-iop-calls"] == "3"
    assert "42" in body["choices"][0]["message"]["content"] and int(h["x-iop-total-tokens"]) == 42


def test_max_calls_caps_and_reports_truncation(stack):
    _, h, _ = post(stack(["a", "b", "c", "d"]), {**Q, "iop": {"technique": "self_consistency", "n": 6, "max_calls": 2}})
    assert h["x-iop-calls"] == "2" and h["x-iop-truncated"] == "max_calls"


def test_iop_field_is_not_forwarded_upstream(stack):
    seen = []
    up = fake_upstream(["x"], seen=seen)
    proxy = make_server(Upstream(f"http://127.0.0.1:{up.server_address[1]}/v1"), 0)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    post(f"http://127.0.0.1:{proxy.server_address[1]}", {**Q, "iop": {"technique": "none"}})
    proxy.shutdown()
    up.shutdown()
    assert seen and all("iop" not in b for b in seen)


def test_upstream_429_surfaces_with_status(stack):
    s, _, _ = post(stack(["x"], status=429, headers={"Retry-After": "1"}), Q)
    assert s == 429


def test_bad_technique_is_400(stack):
    assert post(stack(["x"]), {**Q, "iop": {"technique": "nope"}})[0] == 400


def test_selection_precedence_and_limits():
    assert (lambda s: (s.technique, s.model))(choose({"model": "bon-qwen", "messages": []}, "none")) == ("bon", "qwen")
    assert choose({"model": "bon-qwen", "iop": {"technique": "re2"}}, "none").technique == "re2"
    assert choose({"model": "m"}, "moa").technique == "moa"
    with pytest.raises(ValueError):
        choose({"model": "m", "iop": {"n": 99}}, "none")


def test_extract_answer_modes():
    assert extract("blah blah\n\\boxed{12}") == "12"
    assert extract("so... The answer is 42.") == "42"


def test_budget_never_exceeds_max_calls():
    b = Budget(max_calls=2)
    assert [b.acquire() for _ in range(4)] == [True, True, False, False] and b.truncated == "max_calls"
