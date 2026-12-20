"""iop serve | bench | techniques"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__, bench
from .select import TECHNIQUES
from .server import make_server
from .techniques import DESCRIPTIONS
from .upstream import Upstream, UpstreamError

EXIT_OK, EXIT_USAGE, EXIT_UPSTREAM, EXIT_PORT = 0, 2, 3, 4


def upstream_from(a: argparse.Namespace) -> Upstream:
    key = os.environ.get(a.key_env, "") if a.key_env else ""
    return Upstream(a.upstream, key, a.concurrency)


def cmd_serve(a: argparse.Namespace) -> int:
    up = upstream_from(a)
    if a.check:
        try:
            up.chat({"model": a.check_model or "x", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1})
        except UpstreamError as error:
            if error.status in (502, 504) or "cannot reach" in str(error):
                print(f"error: {error}", file=sys.stderr)
                return EXIT_UPSTREAM
    try:
        server = make_server(up, a.port, a.technique, os.environ.get("IOP_TOKEN"), a.sample_temperature)
    except OSError:
        print(f"error: port {a.port} is in use; try --port {a.port + 1}", file=sys.stderr)
        return EXIT_PORT
    print(
        f"inference-optimizing-proxy on http://127.0.0.1:{server.server_address[1]}/v1 -> {a.upstream} (default technique: {a.technique})\nUse model names like bon-<model>, moa-<model>, self_consistency-<model>, or extra_body={{'iop': {{'technique': 'bon', 'n': 5}}}}.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return EXIT_OK


def cmd_bench(a: argparse.Namespace) -> int:
    techniques = [t.strip() for t in a.techniques.split(",") if t.strip()]
    bad = [t for t in techniques if t not in TECHNIQUES]
    if bad:
        print(f"error: unknown technique(s) {bad}; known: {', '.join(TECHNIQUES)}", file=sys.stderr)
        return EXIT_USAGE
    items = bench.load(Path(a.data) if a.data else None)
    rows = bench.run(upstream_from(a), a.model, items, techniques, a.n, a.max_calls)
    print(bench.table(rows))
    bench.write_csv(rows, Path(a.csv))
    print(f"wrote {a.csv}")
    return EXIT_OK


def cmd_techniques(_: argparse.Namespace) -> int:
    for t in TECHNIQUES:
        print(f"{t:<18} {DESCRIPTIONS[t]}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="iop", description="Inference-time techniques on any OpenAI-compatible backend, with a visible bill."
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s: argparse.ArgumentParser) -> None:
        s.add_argument(
            "--upstream",
            default="http://localhost:11434/v1",
            help="OpenAI-compatible base URL (Ollama, llama.cpp, vLLM, LM Studio, ...)",
        )
        s.add_argument("--key-env", help="environment variable that holds the upstream API key")
        s.add_argument("--concurrency", type=int, default=4, help="parallel requests to the upstream")

    sv = sub.add_parser("serve")
    common(sv)
    sv.add_argument("--port", type=int, default=8788)
    sv.add_argument("--technique", choices=TECHNIQUES, default="none")
    sv.add_argument("--sample-temperature", type=float)
    sv.add_argument("--check", action="store_true", help="exit 3 if the upstream cannot be reached")
    sv.add_argument("--check-model")
    sv.set_defaults(fn=cmd_serve)
    b = sub.add_parser("bench")
    common(b)
    b.add_argument("data", nargs="?", help="JSONL: {id, question, answer, grader?}; default: the bundled 30 questions")
    b.add_argument("--model", required=True)
    b.add_argument("--techniques", default="none,self_consistency,bon")
    b.add_argument("-n", type=int, default=3)
    b.add_argument("--max-calls", type=int, default=8)
    b.add_argument("--csv", default="bench.csv")
    b.set_defaults(fn=cmd_bench)
    sub.add_parser("techniques").set_defaults(fn=cmd_techniques)
    a = p.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
