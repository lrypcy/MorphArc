"""Exercise independent deployment, live PP, resharding and HF round trips."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
from validate_llm import worker_env
from validate_qwen import CASES

IDS = [785, 6722, 315, 9625, 374]
STEPS = 8
REPEATS = 5


def profile(folder, output):
    from morpharc_llm.backend import Session
    from morpharc_llm.runner import generate

    spec = json.loads((folder / "manifest.json").read_text())
    session = Session(
        folder, len(spec["programs"]) > 1, request=["partition", IDS, STEPS, REPEATS]
    )
    outputs = []
    result = session.forward(IDS)
    if result is not None:
        outputs.append(np.array(result))
    session.reset()
    for token in IDS:
        result = session.forward([token])
        if result is not None:
            outputs.append(np.array(result))
    expected, _ = generate(session, IDS, STEPS, 128)
    times = []
    for _ in range(REPEATS):
        tokens, elapsed = generate(session, IDS, STEPS, 128)
        if tokens != expected or len(tokens) != STEPS:
            raise AssertionError("inconsistent generation")
        times.append(elapsed)
    if session.rank == session.output_rank:
        np.savez(output, logits=np.stack(outputs), tokens=expected, times=times)


def launch(cmd):
    with subprocess.Popen(
        cmd, env=worker_env(), start_new_session=True, stderr=subprocess.PIPE, text=True
    ) as p:
        try:
            _, err = p.communicate(timeout=300)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            os.killpg(p.pid, signal.SIGKILL)
            raise
        if p.returncode or "Traceback" in err or "exited with code" in err:
            raise RuntimeError(err[-3000:])


def bench(root, out, n):
    cmd = [sys.executable, __file__, str(out), "--profile", str(root)]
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
    launch(cmd)
    with np.load(out) as data:
        return dict(data)


def summary(*runs):
    times = np.concatenate([r["times"] for r in runs])
    return dict(
        ttft_ms=float(median(times[:, 0])),
        decode_tokens_s=float(1000 / times[:, 1:].mean()),
        samples_ms=times.tolist(),
    )


def standalone(root, rank, temp):
    inputs = (
        ["--ids", ",".join(map(str, IDS))]
        if rank == 0
        else ["--inputs", str(temp / "stage-0.npy")]
    )
    launch(
        [
            sys.executable,
            "-m",
            "morpharc_debug.cli",
            "run-part",
            str(root),
            *inputs,
            "--out",
            str(temp / f"stage-{rank}.npy"),
        ]
    )


def check_weights(original, merged):
    from morpharc_llm.checkpoint import Checkpoint

    a, b = Checkpoint(original), Checkpoint(merged)
    names = {k: k for k in b.entries}
    cfg = json.loads((merged / "config.json").read_text())
    if cfg.get("tie_word_embeddings") and "lm_head.weight" in a.entries:
        names["lm_head.weight"] = "model.embed_tokens.weight"
    if set(a.entries) != set(names):
        raise AssertionError("mismatched HF tensor inventory")
    count = 0
    for key, target in names.items():
        if a.entries[key][2] != b.entries[target][2]:
            raise AssertionError("mismatched shape " + key)
        rows = a.entries[key][2][0]
        for start in range(0, rows, 1024):
            block = slice(start, start + 1024)
            expected = a.read(key, rows=block).astype("f2")
            actual = b.read(target, rows=block)
            if not np.isfinite(actual).all() or not np.array_equal(actual, expected):
                raise AssertionError("mismatched weight " + key)
            count += actual.size
    return dict(
        tensors=len(b.entries),
        source_tensors=len(names),
        elements=count,
        fp16_mismatches=0,
    )


def validate(name, dest, build, hub):
    import morpharc as arc
    from morpharc_llm.compiler import digest, read_plan

    small = name == "qwen25"
    checkpoint, revision, _, _, capacity, *_ = CASES[
        "qwen25-tp2" if small else "qwen3-metal"
    ]
    original = hub / ("models--Qwen--" + checkpoint) / "snapshots" / revision
    tp = build / (name + "-tp2")
    cuts = [10] if small else [14]
    ref = build / "parity-check" / (checkpoint + ".npz")
    with np.load(ref) as baseline:
        np.testing.assert_array_equal(baseline["input_ids"], IDS)
        truth = np.vstack([baseline["logits"], baseline["all_logits"]]).astype("f")
    with TemporaryDirectory(dir=build) as work:
        root = Path(work)
        single = (
            arc.reshard(tp, root / "single", tp=1, capacity=capacity)
            if small
            else build / "qwen3-metal"
        )
        print("Benchmarking", name, "single rank", flush=True)
        a = bench(single, root / "a.npz", 1)
        with TemporaryDirectory(dir=root) as temp:
            folder = Path(temp)
            plan = arc.partition(tp, folder / "plan", cuts=cuts, capacity=capacity)
            parts = []
            for rank in range(2):
                part = folder / str(rank)
                launch(
                    [
                        sys.executable,
                        "-m",
                        "morpharc_debug.cli",
                        "compile-part",
                        str(tp),
                        "--plan",
                        str(plan),
                        "--rank",
                        str(rank),
                        "--out",
                        str(part),
                    ]
                )
                standalone(part, rank, root)
                parts.append(part)
            linked = arc.link(parts[::-1], folder / name)
            spec, m, _ = read_plan(linked)
            np.testing.assert_array_equal(a["logits"][0], np.load(root / "stage-1.npy"))
            print("Benchmarking", name, "linked ranks", flush=True)
            b = bench(linked, root / "b.npz", 2)
            c = bench(linked, root / "c.npz", 2)
            report = arc.parity(linked, IDS, reference=ref)
            if not report.passed:
                raise AssertionError("framework comparison failed")
            report.visualize(dest / (name + ".html"))
            parity = report.summary
            events = [r.events() for r in report.trace.ranks]
            if [[e["op"] for e in group] for group in events] != [["send"], ["recv"]]:
                raise AssertionError("invalid pipeline communication")
            for rank, group in enumerate(events):
                e = group[0]
                if (
                    e["attrs"]["peer"] != 1 - rank
                    or e["attrs"]["bytes"] != len(IDS) * m.hidden * 2
                ):
                    raise AssertionError("invalid hidden-state transfer")
            if small:
                arc.merge(linked, root / "merged")
        d = bench(single, root / "d.npz", 1)
        for run in (b, c, d):
            np.testing.assert_array_equal(a["logits"], run["logits"])
            np.testing.assert_array_equal(a["tokens"], run["tokens"])
        deployed = a["logits"].astype("f")
        rel = np.linalg.norm(deployed - truth, axis=1) / np.maximum(
            np.linalg.norm(truth, axis=1), 1e-9
        )
        if (
            not np.isfinite(rel).all()
            or max(rel) > 0.02
            or not np.array_equal(deployed.argmax(1), truth.argmax(1))
        ):
            raise AssertionError("invalid FP32 parity")
        print("Restoring and comparing", checkpoint, flush=True)
        merged = root / "merged"
        if not small:
            # Release the pipeline files before writing the large checkpoint.
            arc.merge(tp, merged)
        weights = check_weights(original, merged)
        restored = root / "restored"
        restored.mkdir()
        # Recompile and execute one restored stage at a time to bound disk use.
        plan = arc.partition(
            merged, root / "restore-plan", cuts=cuts, capacity=capacity
        )
        for rank in range(2):
            with TemporaryDirectory(dir=root) as stage_dir:
                part = arc.compile_part(merged, plan, rank, Path(stage_dir) / "stage")
                filename = f"rank-{rank}.safetensors"
                if digest(part / filename) != spec["files"][filename]:
                    raise AssertionError("restored stage bytes changed")
                standalone(part, rank, restored)
        np.testing.assert_array_equal(deployed[0], np.load(restored / "stage-1.npy"))
        result = dict(
            checkpoint=checkpoint,
            revision=revision,
            cuts=cuts,
            capacity=capacity,
            single=summary(a, d),
            linked=summary(b, c),
            generated=a["tokens"].tolist(),
            logits_checked=len(rel),
            max_abs_change=0.0,
            max_fp32_relative_l2=float(max(rel)),
            top1_matches=len(rel),
            boundary_shape=[len(IDS), m.hidden],
            weights=weights,
            merge_source="pp2" if small else "tp2",
            identical_recompiled_shards=2,
            restored_prefill_max_abs_change=0.0,
            rank_events=parity["ranks"],
            communication=events,
            paired=parity["compared"],
            unpaired=parity["unpaired"],
            alerts=parity["above_limit"],
            rank_weight_bytes=[p["weight_bytes"] for p in spec["programs"]],
        )
        print(
            name,
            weights,
            result["single"]["decode_tokens_s"],
            result["linked"]["decode_tokens_s"],
            flush=True,
        )
        (dest / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--profile", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--case", choices=("qwen25", "qwen3"))
    p.add_argument(
        "--hub",
        type=Path,
        default=Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")),
    )
    args = p.parse_args()
    if args.profile:
        profile(args.profile, args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for name in [args.case] if args.case else ["qwen25", "qwen3"]:
            validate(name, args.output, Path("build"), args.hub)
