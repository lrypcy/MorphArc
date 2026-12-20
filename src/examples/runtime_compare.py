"""Compare two built checkouts against the same packed Qwen models and FP32 dumps."""

import argparse
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys

import numpy as np

CASES = {
    "qwen25-tp2": ("qwen25-tp2", "Qwen2.5-0.5B", 2),
    "qwen3": ("qwen3-metal", "Qwen3-1.7B", 1),
    "qwen3-tp2": ("qwen3-tp2", "Qwen3-1.7B", 2),
}
IDS = [785, 6722, 315, 9625, 374]
REPEAT = 5
STEPS = 8


def worker(args):
    from morpharc_llm.backend import Session
    from morpharc_llm.runner import generate

    folder, model, ranks = CASES[args.worker]
    session = Session(args.bundles / folder, ranks > 1, request=[IDS, STEPS, REPEAT])
    dest = args.output / args.worker
    with np.load(args.bundles / "parity-check" / (model + ".npz")) as ref:
        np.testing.assert_array_equal(IDS, ref["input_ids"])
        truth = np.vstack([ref["logits"], ref["all_logits"]]).astype("f")
        framework = str(ref["framework"])
    outputs = [np.array(session.forward(IDS))]
    session.reset()
    for t in IDS:
        outputs.append(np.array(session.forward([t])))
    generated = []
    times = []
    for _ in range(1 + REPEAT):
        tokens, elapsed = generate(session, IDS, STEPS, 128)
        generated.append(tokens)
        times.append(elapsed)
    session.profile = True
    generate(session, IDS, STEPS, 128)
    if not session.events or any(
        t != generated[0] or len(t) != STEPS for t in generated
    ):
        raise AssertionError("missing trace, early stop or inconsistent generation")
    (dest / f"rank-{session.rank}.json").write_text(json.dumps(session.events))
    if session.rank != session.output_rank:
        return
    values = np.stack(outputs).astype("f")
    np.save(dest / "logits.npy", values)
    rel = np.linalg.norm(values - truth, axis=1) / np.maximum(
        np.linalg.norm(truth, axis=1), 1e-9
    )
    hits = int((values.argmax(1) == truth.argmax(1)).sum())
    decode = [v for row in times[1:] for v in row[1:]]
    result = dict(
        framework=framework,
        top1_hits=hits,
        checks=len(rel),
        max_relative_l2=float(rel.max()),
        max_abs=float(abs(values - truth).max()),
        tokens=generated[0],
        ttft_ms=median(t[0] for t in times[1:]),
        decode_tokens_s=1000 * len(decode) / sum(decode),
        median_decode_ms=median(decode),
        samples_ms=times[1:],
    )
    (dest / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if not np.isfinite(rel).all() or max(rel) > 0.02 or hits != len(rel):
        raise AssertionError(result)


def run(args):
    env = dict(
        os.environ,
        PYTHONPATH=str(args.checkout.resolve() / "src/python"),
        MORPH_BUILD=str(args.checkout.resolve() / "build"),
    )
    report = dict(ids=IDS, steps=STEPS, repeats=REPEAT, warmup=1, cases={})
    for name, (_, _, n) in CASES.items():
        dest = args.output / name
        dest.mkdir(parents=True)
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            name,
            "--bundles",
            str(args.bundles),
            "--output",
            str(args.output),
        ]
        if n > 1:
            cmd = [
                "mlx.launch",
                "--backend",
                "ring",
                "-n",
                str(n),
                "--python",
                sys.executable,
                "--",
                "python3",
                *cmd[1:],
            ]
        with subprocess.Popen(
            cmd, env=env, start_new_session=True, stderr=subprocess.PIPE, text=True
        ) as p:
            try:
                _, err = p.communicate(timeout=240)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(p.pid, signal.SIGKILL)
                raise
            if p.returncode or "Traceback" in err or "exited with code" in err:
                raise RuntimeError(err[-2500:])
        metrics = json.loads((dest / "metrics.json").read_text())
        row = dict(current=metrics, ranks=n)
        for rank in range(n):

            def trace(root):
                events = json.loads((root / f"rank-{rank}.json").read_text())
                if not events or any(e["pid"] != rank for e in events):
                    raise AssertionError("missing or mislabeled trace")
                return [(e["name"], e["args"]) for e in events]

            events = trace(dest)
            if args.baseline and events != trace(args.baseline / name):
                raise AssertionError("rank schedule changed")
        if args.baseline:
            old = args.baseline / name
            row["baseline"] = json.loads((old / "metrics.json").read_text())
            if row["baseline"]["tokens"] != metrics["tokens"]:
                raise AssertionError("generated IDs changed")
            x, y = (np.load(d / "logits.npy") for d in (dest, old))
            np.testing.assert_array_equal(x, y)
            row["max_abs_change"] = float(abs(x - y).max())
        report["cases"][name] = row
        print(
            name,
            metrics["max_relative_l2"],
            metrics["ttft_ms"],
            metrics["decode_tokens_s"],
            flush=True,
        )
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


def summarize(paths, output):
    """Pool two independent sessions per revision in A/B/B/A order."""
    import platform
    import mlx.core as mx

    rows = [json.loads((path / "results.json").read_text()) for path in paths]
    for row in rows:
        if (row["ids"], row["steps"], row["repeats"], row["warmup"]) != (
            IDS,
            STEPS,
            REPEAT,
            1,
        ):
            raise ValueError("incompatible benchmark inputs")
    report = dict(
        hardware=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        physical_chips=1,
        python=platform.python_version(),
        mlx=mx.__version__,
        baseline="c1d4902",
        order=["baseline", "native", "native", "baseline"],
        precision="fp16",
        ids=IDS,
        steps=STEPS,
        repeats_per_session=REPEAT,
        warmup_per_session=1,
        cases={},
    )
    for name, (_, model, n) in CASES.items():
        group = [row["cases"][name]["current"] for row in rows]
        logits = np.load(paths[0] / name / "logits.npy")
        for path, result in zip(paths, group):
            np.testing.assert_array_equal(logits, np.load(path / name / "logits.npy"))
            if (
                result["tokens"] != group[0]["tokens"]
                or result["top1_hits"] != 6
                or result["max_relative_l2"] > 0.02
            ):
                raise AssertionError("prediction mismatch")
        counts = []
        for rank in range(n):
            traces = []
            for path in paths:
                events = json.loads((path / name / f"rank-{rank}.json").read_text())
                traces.append([(event["name"], event["args"]) for event in events])
            if not traces[0] or any(t != traces[0] for t in traces):
                raise AssertionError("different execution order")
            counts.append(len(traces[0]))
        entry = dict(
            model=model,
            ranks=n,
            trace_events_per_rank=counts,
            reference=group[0]["framework"],
            max_abs_change=0.0,
            max_relative_l2=group[0]["max_relative_l2"],
            top1_hits=group[0]["top1_hits"],
            checks=group[0]["checks"],
            tokens=group[0]["tokens"],
        )
        for key, indices in (("baseline", (0, 3)), ("native", (1, 2))):
            samples = [t for i in indices for t in group[i]["samples_ms"]]
            decoded = [x for t in samples for x in t[1:]]
            entry[key] = dict(
                ttft_ms=median(t[0] for t in samples),
                median_decode_ms=median(decoded),
                decode_tokens_s=1000 * len(decoded) / sum(decoded),
                samples_ms=samples,
            )
        report["cases"][name] = entry
        print(
            name,
            *(
                entry[k][metric]
                for k in ("baseline", "native")
                for metric in ("ttft_ms", "decode_tokens_s")
            ),
            entry["native"]["decode_tokens_s"] / entry["baseline"]["decode_tokens_s"]
            - 1,
        )
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, default=Path("."))
    p.add_argument("--bundles", type=Path, default=Path("build"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--worker", choices=CASES)
    p.add_argument("--summarize", type=Path, nargs=4, metavar=("A1", "B1", "B2", "A2"))
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize, args.output)
    else:
        (worker if args.worker else run)(args)
