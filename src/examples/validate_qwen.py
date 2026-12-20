"""Compile or replay pinned local Qwen snapshots. Never download model files."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from validate_llm import invoke, worker_env

# name, HF repository, revision, target, ranks, capacity, prompt mode, text, expected prefix
CASES = {
    "qwen2-cpu": (
        "Qwen2-0.5B-Instruct",
        "c540970f9e29518b1d8f06ab8b24cba66ad77b6d",
        "cpu",
        1,
        512,
        "--chat",
        "What is the capital of China? Reply with the city name only.",
        "Beijing",
    ),
    "qwen25-tp2": (
        "Qwen2.5-0.5B",
        "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "metal",
        2,
        512,
        "--prompt",
        "The capital of France is",
        "Paris",
    ),
    "qwen3-metal": (
        "Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "metal",
        1,
        1024,
        "--chat",
        "What is 17 + 25? Reply with digits only.",
        "42",
    ),
}


def validate(name, hub, dest):
    repo, revision, target, ranks, capacity, mode, text, prefix = CASES[name]
    root = hub / ("models--Qwen--" + repo) / "snapshots" / revision
    if not (root / "config.json").is_file():
        raise FileNotFoundError(f"missing local snapshot for {repo} at {root}")
    folder = dest / name
    precision = "fp32" if target == "cpu" else "fp16"
    if not folder.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "morpharc_llm",
                "compile",
                str(root),
                str(folder),
                "--target",
                target,
                "--precision",
                precision,
                "--capacity",
                str(capacity),
                "--tp",
                str(ranks),
            ],
            env=worker_env(),
            check=True,
        )
    spec = json.loads((folder / "manifest.json").read_text())
    layout = spec["layout"]
    if (
        spec["target"],
        layout["precision"],
        layout["capacity"],
        layout["tp"],
        layout["pp"],
    ) != (target, precision, capacity, ranks, 1):
        raise ValueError(f"unexpected deployment profile in {folder}")
    options = (
        ["--ids", "9707,11,1879,0", "--chunk", 2] if repo.startswith("Qwen3") else []
    )
    verify = invoke(ranks, "verify", folder, root, *options)
    if verify["top1_matches"] != verify["checks"]:
        raise AssertionError(f"top-1 mismatch for {repo}")
    bench = invoke(
        ranks,
        "run",
        folder,
        mode,
        text,
        "--tokens",
        12,
        "--warmup",
        1,
        "--repeat",
        3,
        "--trace",
        dest / name,
    )
    if (
        bench["rank_count"] != ranks
        or bench["repeats"] != 3
        or not (
            bench["text"].strip() in ("42", "17 + 25 = 42")
            if repo.startswith("Qwen3")
            else bench["text"].strip().startswith(prefix)
        )
    ):
        raise AssertionError(f"generation regression for {repo}: {bench}")
    for rank in range(ranks):
        if not json.loads((dest / f"{name}.{rank}.json").read_text())["traceEvents"]:
            raise AssertionError(f"empty trace for rank {rank}")
    return dict(
        model=repo,
        revision=revision,
        target=target,
        prompt=text,
        verify=verify,
        bench=bench,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hub",
        type=Path,
        default=Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")),
    )
    parser.add_argument("--dest", type=Path, default=Path("build"))
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.case or CASES:
        row = validate(name, args.hub, args.dest)
        results[name] = row
        print(name, row["verify"]["top1_matches"], row["bench"]["text"], flush=True)
    (args.dest / "qwen-results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
