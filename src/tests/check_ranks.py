"""Local MLX Ring fault tests. Run via the command in docs/llm.md."""

import sys
from pathlib import Path
import mlx.core as mx
from morpharc_llm.backend import Session


def main():
    group = mx.distributed.init(strict=True, backend="ring")
    if group.size() != 2:
        raise ValueError("run with exactly two ranks")
    folder = Path(sys.argv[1])
    trial = [
        (folder, [group.rank()], "different manifests or requests"),
        (
            folder if group.rank() == 0 else folder / "missing-shard",
            [0],
            "artifact validation failed on ranks [1]",
        ),
    ]
    for root, req, expected in trial:
        try:
            Session(root, distributed=True, request=req)
        except ValueError as e:
            if expected not in str(e):
                raise
        else:
            raise AssertionError("invalid launch accepted")
    print(
        "rank",
        group.rank(),
        "rejected mismatched input and missing artifact",
        flush=True,
    )


if __name__ == "__main__":
    main()
