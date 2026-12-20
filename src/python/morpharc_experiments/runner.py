"""Run one frozen recipe and retain a local, inspectable evidence directory."""

from contextlib import suppress
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json, os, platform, signal, subprocess, sys, time, uuid
import numpy as np

from morpharc import BUILD, SOURCE_DIR
from morpharc_compiler.artifacts import _key, _store
from morpharc_llm.compiler import digest, pack, read_plan
from morpharc_llm.ir import Layout
from .config import _name, parse, resolve

ROOT = BUILD / "experiments"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _host():
    host = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        machine=platform.machine(),
    )
    with suppress(PackageNotFoundError):
        host["mlx"] = version("mlx")

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=SOURCE_DIR.parent, text=True, stderr=subprocess.DEVNULL
        ).strip()

    with suppress(OSError, subprocess.CalledProcessError):
        host.update(
            commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain"))
        )
    if sys.platform == "darwin":
        with suppress(OSError, subprocess.CalledProcessError):
            host["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
    code = {
        str(p.relative_to(SOURCE_DIR)): digest(p)
        for folder in ("python", "native")
        for p in (SOURCE_DIR / folder).rglob("*")
        if p.suffix in {".py", ".cpp", ".h", ".mm", ".js", ".html"} and p.is_file()
    }
    host["source_sha256"] = _key(code)
    native = BUILD / "_morpharc_core.so"
    if native.is_file():
        host["compiler_sha256"] = digest(native)
    return host


def _inputs(c):
    src = Path(c["source"])
    if c["kind"] == "matrix":
        inputs = dict(source=digest(src))
    elif (src / "manifest.json").is_file():
        # Sessions validate the actual rank files against these manifest digests.
        inputs = dict(manifest=digest(src / "manifest.json"))
    else:
        from morpharc_llm.checkpoint import Checkpoint

        checkpoint = Checkpoint(src)
        files = {entry[0] for entry in checkpoint.entries.values()}
        inputs = {
            name: digest(src / name)
            for name in (
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "model.safetensors.index.json",
            )
            if (src / name).is_file()
        }
        inputs["weights"] = sorted(digest(path) for path in files)
    if "parity" in c:
        inputs["reference"] = digest(Path(c["parity"]["reference"]))
    return inputs


def _matrix(c, folder):
    from morpharc_debug import load, visualize
    from morpharc_compiler.engine import compile_target, execute_target
    from morpharc_compiler.pipeline import Pipeline

    model = load(c["source"])
    original = model.graph
    options = c["matrix"]
    rng = np.random.default_rng(options["seed"])
    data = {
        k: rng.normal(0, 0.1, size=shape).astype("f")
        for k, shape in original.inputs.items()
    }
    expected = original.reference(data)
    pipeline = Pipeline()
    g = pipeline.run(original, options["passes"])
    _store(folder / "passes.json", pipeline.history)
    _store(folder / "optimized.json", g.schema())
    exe = compile_target(g, c["target"])

    def execute():
        return execute_target(exe, c["target"], data, options["workers"])

    for _ in range(c["bench"]["warmup"]):
        execute()
    times = []
    for _ in range(c["bench"]["repeat"]):
        start = time.perf_counter_ns()
        output = execute()
        times.append((time.perf_counter_ns() - start) / 1000)
        if not np.isfinite(output).all() or not np.isfinite(expected).all():
            raise ValueError("nonfinite matrix result")
        np.testing.assert_allclose(output, expected, rtol=1e-4, atol=1e-5)
    if c["graph"]:
        visualize(load(folder / "optimized.json"), folder / "graph.html")
    np.save(folder / "output.npy", output)
    return dict(
        median_us=median(times),
        samples_us=times,
        arena_bytes=4 * g.total,
        max_abs=float(np.max(abs(output - expected))),
        output_sha256=digest(folder / "output.npy"),
    )


def _generate(bundle, world, c, trace=None):
    d = c["decoder"]
    args = [
        "-m",
        "morpharc_llm",
        "run",
        str(bundle),
        "--ids",
        ",".join(map(str, d["ids"])),
    ]
    for key in ("chunk", "tokens"):
        args.extend(["--" + key, str(d[key])])
    for key in ("warmup", "repeat"):
        args.extend(["--" + key, str(c["bench"][key])])
    if trace is not None:
        args.extend(["--trace", str(trace)])
    args.append("--samples")
    cmd = [sys.executable, *args]
    if world > 1:
        cmd = [
            "mlx.launch",
            "--backend",
            "ring",
            "-n",
            str(world),
            "--python",
            sys.executable,
            "--",
            "python3",
            *args,
            "--distributed",
        ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(SOURCE_DIR / "python"), env.get("PYTHONPATH")])
    )
    with subprocess.Popen(
        cmd,
        env=env,
        start_new_session=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        try:
            out, err = proc.communicate(timeout=300)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            raise
        if (
            proc.returncode
            or "Traceback" in err
            or "exited with code" in err
            or not out.strip()
        ):
            raise RuntimeError("decoder launch failed: " + err[-1500:])
    result = parse(out.strip().splitlines()[-1])
    if (
        result["rank_count"] != world
        or result["prompt_ids"] != d["ids"]
        or result["repeats"] != c["bench"]["repeat"]
    ):
        raise ValueError("unexpected worker response")
    return result


def _decoder(c, folder):
    from morpharc_debug import load, parity, visualize
    from morpharc_llm.partition import reshard

    src = Path(c["source"])
    with TemporaryDirectory(dir=folder) as tmp:
        bundle = src
        if "layout" in c:
            bundle = Path(tmp) / "deployment"
            if (src / "manifest.json").exists():
                reshard(src, bundle, **c["layout"])
            else:
                pack(src, bundle, Layout(**c["layout"]), target=c["target"])
        spec, _, layout = read_plan(bundle)
        _store(folder / "deployment.json", spec)
        if c.get("trace"):
            metrics = _generate(bundle, layout.world, c, folder / "trace")
            metrics["trace_sha256"] = [
                digest(folder / f"trace.{rank}.json") for rank in range(layout.world)
            ]
        else:
            metrics = _generate(bundle, layout.world, c)
        metrics["request_ms"] = median(sum(row) for row in metrics["samples_ms"])
        ids = c["decoder"]["ids"]
        if "parity" in c:
            report = parity(bundle, ids, **c["parity"])
            _store(folder / "parity.json", report.summary)
            if c["graph"]:
                report.visualize(folder / "graph.html")
            metrics.update(
                relative_l2=report.summary["output"]["relative_l2"],
                node_alerts=report.summary["above_limit"],
                parity_passed=report.passed,
            )
        elif c["graph"]:
            model = load(bundle)
            visualize(
                model,
                folder / "graph.html",
                length=len(ids),
                ids=ids if model.metal else None,
            )
        return metrics


def _save(folder, record):
    tmp = folder / "run.tmp"
    _store(tmp, record)
    tmp.replace(folder / "run.json")


class RunFailed(RuntimeError):
    def __init__(self, folder, error):
        super().__init__(f"{folder}: {error}")
        self.folder = folder


def _execute(plan, root, parent=None, *, sweep_id=None):
    c = plan.config
    label = f"{c['name']}-{plan.variant}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(root).resolve() / f"{stamp}-{label}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(
        version=1,
        id=folder.name,
        started=_now(),
        state="running",
        config_sha256=plan.fingerprint,
        **asdict(plan),
    )
    if sweep_id:
        record["sweep_id"] = sweep_id
    if parent:
        record["replay_of"] = parent["id"]
    _store(folder / "resolved.json", c)
    _save(folder, record)
    try:
        record["host"] = _host()
        record["inputs"] = _inputs(c)
        if parent and parent.get("inputs") != record["inputs"]:
            raise ValueError("replay rejected: input fingerprint changed")
        _save(folder, record)
        record["metrics"] = (_matrix if c["kind"] == "matrix" else _decoder)(c, folder)
        if not record["metrics"].get("parity_passed", True):
            raise ValueError("framework parity failed")
        record["state"] = "passed"
    except BaseException as exc:
        record.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, Exception):
            raise RunFailed(folder, exc) from exc
        raise
    finally:
        record["finished"] = _now()
        _save(folder, record)
    return folder


def run(recipe, *, variant="base", overrides=(), root=ROOT):
    return _execute(resolve(recipe, variant=variant, overrides=overrides), root)


def read_run(path, root=ROOT):
    folder = Path(path)
    if not folder.is_dir():
        folder = Path(root) / folder
    info = parse((folder / "run.json").read_bytes())
    if info["version"] != 1 or _key(info["config"]) != info["config_sha256"]:
        raise ValueError("invalid run record")
    return folder, info


def replay(path, *, root=ROOT):
    folder, record = read_run(path, root)
    plan = resolve(folder / "resolved.json")
    if plan.fingerprint != record["config_sha256"]:
        raise ValueError("frozen configuration changed")
    # Keep the label without applying the original variant a second time.
    plan.variant = _name(record["variant"])
    return _execute(plan, root, record)


def history(root=ROOT):
    return sorted(
        (read_run(p.parent)[1] for p in Path(root).glob("*/run.json")),
        key=lambda r: r["started"],
        reverse=True,
    )


def _flatten(data, prefix=""):
    result = {}
    for key, value in data.items():
        if isinstance(value, dict):
            result.update(_flatten(value, prefix + key + "."))
        else:
            result[prefix + key] = value
    return result


def compare(left, right, *, root=ROOT):
    a, b = [read_run(path, root)[1] for path in (left, right)]

    def changes(field):
        x, y = [_flatten(run.get(field, {})) for run in (a, b)]
        return {
            k: [x.get(k), y.get(k)]
            for k in sorted(x.keys() | y.keys())
            if x.get(k) != y.get(k)
        }

    metrics = {}
    for key in (
        "median_us",
        "arena_bytes",
        "max_abs",
        "ttft_ms",
        "decode_tokens_s",
        "relative_l2",
        "node_alerts",
    ):
        x, y = [r.get("metrics", {}).get(key) for r in (a, b)]
        if x is not None and y is not None:
            metrics[key] = dict(
                before=x, after=y, percent=100 * (y - x) / x if x else None
            )
    keys = ("output_ids", "output_sha256")
    common = next(
        (k for k in keys if all(k in run.get("metrics", {}) for run in (a, b))), None
    )
    return dict(
        runs=[a["id"], b["id"]],
        states=[a["state"], b["state"]],
        settings=changes("config"),
        execution=changes("execution"),
        inputs=changes("inputs"),
        host=changes("host"),
        metrics=metrics,
        outputs_match=a["metrics"][common] == b["metrics"][common] if common else None,
        outputs=changes("metrics").get(common) if common else None,
    )
