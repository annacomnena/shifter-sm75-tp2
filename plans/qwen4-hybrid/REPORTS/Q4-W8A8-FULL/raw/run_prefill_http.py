#!/usr/bin/env python3
"""Measure Qwen4 prefill through the OpenAI-compatible server timing fields."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from urllib.request import Request, urlopen


def request(url: str, prompt: str) -> dict:
    payload = json.dumps(
        {
            "model": "qwen4",
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "ignore_eos": True,
            "include_performance": True,
        }
    ).encode()
    call = Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    with urlopen(call, timeout=180) as response:
        value = json.load(response)
    return {
        "wall_seconds": time.monotonic() - started,
        "prompt_tokens": value["usage"]["prompt_tokens"],
        **value["shifter"]["performance"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--sizes", default="452,944,1887")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    sizes = tuple(int(value) for value in args.sizes.split(","))
    base = (
        "Describe deterministic language model prefill measurements. "
        "Keep the text repetitive and neutral. "
    )
    for target_chars in sizes:
        prompt = (base * (target_chars // len(base) + 1))[:target_chars]
        request(args.url, prompt)
        samples = [request(args.url, prompt) for _ in range(args.repeats)]
        summary = {
            "target_chars": target_chars,
            "prompt_tokens": int(
                statistics.median(x["prompt_tokens"] for x in samples)
            ),
            "prefill_seconds": statistics.median(
                x["prefill_seconds"] for x in samples
            ),
            "full_wall_seconds": statistics.median(
                x["wall_seconds"] for x in samples
            ),
            "ttft_seconds": statistics.median(
                x["time_to_first_token_seconds"] for x in samples
            ),
            "samples": samples,
        }
        summary["prefill_tokens_per_second"] = (
            summary["prompt_tokens"] / summary["prefill_seconds"]
        )
        print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
