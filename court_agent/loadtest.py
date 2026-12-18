"""Closed-loop, read-only load test. Pass --stream-model to measure the LLM directly."""

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import httpx

from .planner import Plan, chat_payload

WORKLOAD = (
    ("Check court 1 tomorrow at 7 pm.", Plan(action="check", day="tomorrow", court=1, hour=19)),
    ("How does the waitlist work?", Plan(action="rules")),
)


def _preview(client, text, expected):
    result = client.post("preview", json={"text": text}).raise_for_status().json()
    if expected.action == "rules":
        return result["status"] == "policy" and result.get("citation") == "queue"
    return result["status"] in ("available", "occupied") and result.get("plan") == expected.model_dump()


def _stream(client, model, text, expected, start):
    body = chat_payload(model, text)
    body.update(stream=True, stream_options={"include_usage": True})
    chunks, ttft, tokens = [], None, None
    with client.stream("POST", "chat/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            event = json.loads(raw)
            if event.get("usage"):
                tokens = int(event["usage"]["completion_tokens"])
            if event["choices"]:
                content = event["choices"][0]["delta"].get("content")
                if content:
                    if not chunks:
                        ttft = perf_counter() - start
                    chunks.append(content)
        else:
            raise ValueError("Incomplete event stream")
    try:
        correct = Plan.model_validate_json("".join(chunks)) == expected
    except ValueError:
        correct = False
    return correct, ttft, tokens


def _percentile(values, q):
    """Nearest rank, seconds to milliseconds."""
    return round(sorted(values)[math.ceil(len(values) * q) - 1] * 1000, 3) if values else None


def run(client, requests, concurrency, model=None):
    def call(i):
        text, expected = WORKLOAD[i % len(WORKLOAD)]
        start = perf_counter()
        try:
            if model:
                correct, ttft, tokens = _stream(client, model, text, expected, start)
            else:
                correct, ttft, tokens = _preview(client, text, expected), None, None
            return perf_counter() - start, correct, ttft, tokens, None
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            error = str(exc.response.status_code) if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            return perf_counter() - start, False, None, None, error

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        warmup = max(concurrency, len(WORKLOAD))
        warm = list(pool.map(call, range(warmup)))
        start = perf_counter()
        results = list(pool.map(call, range(requests)))
        elapsed = perf_counter() - start

    latencies, flags, ttfts, usage, failures = zip(*results)
    errors = Counter(f for f in failures if f)
    result = {
        "concurrency": concurrency, "requests": requests, "warmup": warmup,
        "warmup_errors": sum(bool(r[-1]) for r in warm), "elapsed_seconds": round(elapsed, 6),
        "errors": sum(errors.values()), "error_counts": dict(errors), "correct": sum(flags),
        "qps": round(requests / elapsed, 2), "success_per_minute": round(60 * sum(flags) / elapsed, 2),
        "p50_ms": _percentile(latencies, .50), "p95_ms": _percentile(latencies, .95),
    }
    if model:
        observed = [v for v in ttfts if v is not None]
        result.update(ttft_samples=len(observed), ttft_p50_ms=_percentile(observed, .50),
                      ttft_p95_ms=_percentile(observed, .95),
                      completion_tokens_per_second=None if None in usage else round(sum(usage) / elapsed, 2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Agent root or model API base including /v1")
    parser.add_argument("--requests", type=int, default=60, help="Measured requests per concurrency level")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--stream-model", help="Use streaming chat completions instead of /preview")
    parser.add_argument("--key-env", help="Name of the environment variable containing the model API key")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 1 <= args.requests <= 2000 or len(args.concurrency) > 8 or not all(
        1 <= c <= min(args.requests, 32) for c in args.concurrency
    ):
        parser.error("Use 1–2000 requests and up to eight levels from 1 to min(32, requests)")
    if args.key_env and (not args.stream_model or not os.getenv(args.key_env)):
        parser.error("--key-env requires streaming mode and a populated variable")
    headers = {"Authorization": "Bearer " + os.environ[args.key_env]} if args.key_env else {}
    with httpx.Client(base_url=args.url, headers=headers, timeout=30, trust_env=False) as client:
        runs = [run(client, args.requests, c, args.stream_model) for c in args.concurrency]
    report = {"mode": "stream" if args.stream_model else "preview", "model": args.stream_model,
              "workload": [q for q, _ in WORKLOAD], "runs": runs}
    output = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    print(output)
    if any(r["errors"] for r in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
