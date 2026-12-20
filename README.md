# inference-optimizing-proxy: best-of-N, self-consistency and mixture-of-agents on any backend, with a visible bill

```
iop serve --upstream http://localhost:11434/v1 --technique none      # http://127.0.0.1:8788/v1
# model "bon-llama3.2", "moa-llama3.2", "self_consistency-llama3.2", "re2-...", "cot_reflection-..."
# or per request: extra_body={"iop": {"technique": "bon", "n": 5, "max_calls": 8, "max_total_tokens": 20000}}
iop bench --model llama3.2 --techniques none,self_consistency,bon     # accuracy, calls/q, tokens/q on your own questions (bench.csv)
iop techniques
```

- **Installs in seconds.** Standard library only: no torch, no model downloads, no browser.
- **Works on every OpenAI-compatible backend.** Samples are parallel single requests, never the `n` parameter, so Ollama, llama.cpp, vLLM, LM Studio and Anthropic's OpenAI-compatible endpoint all work.
- **The bill is visible and capped.** `usage` in the response is the sum of every internal call; headers `x-iop-technique`, `x-iop-calls`, `x-iop-total-tokens` (and `x-iop-truncated` when a cap stopped it); `max_calls` and `max_total_tokens` per request; a concurrency cap and Retry-After-aware backoff per upstream.
- **Selection:** `extra_body.iop` beats a model prefix, which beats `--technique`.
- **Techniques:** `re2` (repeat the question), `cot_reflection` (think/reflect/output tags, output returned), `self_consistency` (majority vote on extracted answers; ties go to the earliest sample), `bon` (N samples + a judge call), `moa` (N drafts + an aggregator). Prompts are in `docs/techniques.md`.
- **Safe by default.** No code execution, browsing or plugins. Requests with `tools` pass through untouched. Binds `127.0.0.1`; optional `IOP_TOKEN`; the upstream key comes from `--key-env` and is never logged; 10 MB body cap. If every call fails the upstream status is returned, never an empty 200.
- `stream: true` with a technique sends the finished answer as SSE chunks plus a usage chunk; `none` streams live.

Exit codes: 0 ok, 2 usage, 3 upstream unreachable (`serve --check`), 4 port in use.

## Limits

- Not run against a real model yet; the techniques are covered only by what a fake upstream can show, so the accuracy gains are unmeasured.
- Six techniques only: no MCTS, CePO, router model, logprob decoding or plugins. No failover or key management: pair it with a gateway.
- The bundled 30 questions are arithmetic and short logic written for this project; use your own for real decisions.

MIT licensed.
