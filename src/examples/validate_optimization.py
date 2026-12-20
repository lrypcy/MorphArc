"""Capture reproducible training and holdout experiments on one Metal host."""

import argparse
import json
from pathlib import Path

import morpharc as arc

CASES = [
    ("qwen25", "single", 5),
    ("qwen25", "pipeline", 5),
    ("qwen25", "base", 5),
    ("qwen3", "base", 5),
    ("qwen25", "base", 3),
    ("qwen3", "base", 3),
]


def capture(root):
    root.mkdir(parents=True, exist_ok=False)
    index = {}
    for label, cases in (
        ("train", CASES),
        (
            "test",
            list(reversed(CASES[:4])) + [("qwen25", "base", 4), ("qwen3", "base", 4)],
        ),
    ):
        index[label] = []
        for model, variant, n in cases:
            settings = ["graph=false", "trace=" + str(label == "train").lower()]
            if n != 5:
                settings.append(
                    "decoder.ids=" + json.dumps([785, 6722, 315, 9625, 374][:n])
                )
            else:
                name = "Qwen2.5-0.5B" if model == "qwen25" else "Qwen3-1.7B"
                settings.append(f"parity.reference=build/parity-check/{name}.npz")
            print(label, model, variant, n, flush=True)
            run = arc.experiments.run(
                model, variant=variant, overrides=settings, root=root
            )
            index[label].append(run.name)
            (root / "index.json").write_text(json.dumps(index, indent=2) + "\n")


def evaluate(root, hardware, dest):
    from morpharc_compiler.artifacts import _publish, _store, _key
    from morpharc_compiler.cost import from_run
    from morpharc_experiments.runner import read_run

    idx = json.loads((root / "index.json").read_text())
    if len(set(idx["train"] + idx["test"])) != 12 or any(
        len(idx[k]) != 6 for k in ("train", "test")
    ):
        raise ValueError("expected six independent training runs and six holdouts")
    paths = [root / n for n in idx["train"]]
    outputs = {}
    hw = arc.hardware.load(hardware)
    result = dict(
        version=1,
        hardware=hw.name,
        hardware_sha256=_key(hw.native()),
        physical_chips=1,
        training=[],
        holdouts=[],
    )
    with _publish(dest) as folder:
        models = {
            k: arc.train_cost(hw, paths, method=k, out=folder / (k + ".json"))
            for k in ("operators", "ridge")
        }
        for group in ("train", "test"):
            for name in idx[group]:
                run = root / name
                _, r = read_run(run)
                c = r["config"]
                m = r["metrics"]
                n = len(c["decoder"]["ids"])
                key = (c["name"], r["variant"], n)
                if key in outputs and outputs[key] != m["output_ids"]:
                    raise ValueError("output IDs changed")
                outputs[key] = m["output_ids"]
                row = dict(
                    model=key[0],
                    variant=key[1],
                    prefix=n,
                    bench=c["bench"],
                    rank_count=m["rank_count"],
                    measured={
                        k: m[k]
                        for k in (
                            "ttft_ms",
                            "decode_tokens_s",
                            "samples_ms",
                            "output_ids",
                            "relative_l2",
                            "node_alerts",
                        )
                        if k in m
                    },
                )
                if group == "train":
                    row["trace_events"] = [
                        len(json.loads(p.read_text())["traceEvents"])
                        for p in sorted(run.glob("trace.*.json"))
                    ]
                    result["training"].append(row)
                    continue
                for method, predictor in {"analytical": None, **models}.items():
                    report = from_run(run, hw, predictor)
                    summary = report.summary()
                    if method == "operators" and not summary["calibrated"]:
                        row[method] = None
                        continue
                    row[method] = {
                        k: summary[k] for k in ("ttft_ms", "decode_tokens_s")
                    }
                result["holdouts"].append(row)
                print(
                    key,
                    round(m["decode_tokens_s"], 3),
                    round(row["ridge"]["decode_tokens_s"], 3),
                )
        _store(folder / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument(
        "--reuse", action="store_true", help="evaluate an existing complete study"
    )
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if not a.reuse:
        capture(a.root)
    evaluate(a.root, a.hardware, a.out)
