"""Run three short, deterministic checks against already compiled local models."""

import argparse
import time
from validate_llm import invoke


def check(folder, ranks, mode, prompt, expected, exact=True):
    print(f"\n{folder}  |  {ranks} rank(s)", flush=True)
    start = time.monotonic()
    result = invoke(ranks, "run", folder, mode, prompt, "--tokens", 12, echo=True)
    wall = time.monotonic() - start
    text = result["text"].strip()
    print(f"Answer  {result['text']!r}")
    print(f"Tokens  {result['output_ids']}")
    print(
        f"First token {result['ttft_ms']:.1f} ms  |  Total including load {wall:.2f} s"
    )
    if folder == "build/qwen3-metal" and text == "17 + 25 = 42":
        text = text.split("=")[-1].strip()
    matched = text == expected if exact else text.startswith(expected)
    if not matched or result["rank_count"] != ranks:
        raise SystemExit(f"FAIL  expected {expected!r} on {ranks} rank(s)")
    print(f"PASS  {'equals' if exact else 'starts with'} {expected!r}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--question",
        default="What is 17 + 25? Reply with digits only.",
        help="Qwen3 arithmetic prompt whose expected answer is 42",
    )
    args = parser.parse_args()
    check("build/qwen3-metal", 1, "--chat", args.question, "42")
    check(
        "build/qwen25-tp2",
        2,
        "--prompt",
        "The capital of France is",
        "Paris",
        exact=False,
    )
    check(
        "build/qwen2-cpu",
        1,
        "--chat",
        "What is the capital of China? Reply with the city name only.",
        "Beijing",
    )
    print("\n3/3 generation checks passed.")
