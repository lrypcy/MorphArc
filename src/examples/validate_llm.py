"""Build and compare SmolLM2 variants. Run from MorphArc, on a Metal host."""

import argparse, json, subprocess, sys, hashlib, platform, os, signal, shlex
from contextlib import suppress
from pathlib import Path

CASES = [
    ("cpu", 1, ["--precision", "fp32", "--target", "cpu"]),
    ("metal32", 1, ["--precision", "fp32"]),
    ("metal16", 1, []),
    ("tp3", 3, ["--tp", "3"]),
    ("pp2", 2, ["--pp", "2", "--devices", str(Path(__file__).with_name("devices.json"))]),
    ("hybrid", 6, ["--tp", "3", "--pp", "2"]),
    ("mixed", 1, ["--precision", "int4", "--int4-layers", "20", "25"]),
]


def worker_env():
    """Make the checkout importable by Python and all local Ring workers."""
    env = os.environ.copy()
    python_dir = Path(__file__).resolve().parents[1] / "python"
    paths = [str(python_dir), env.get("PYTHONPATH")]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    return env


def invoke(n, action, folder, *args, echo=False):
    cmd = [sys.executable, "-m", "morpharc_llm", action, str(folder), *map(str, args)]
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
            "--distributed",
        ]
    if echo:
        print("$", shlex.join(cmd), flush=True)
    # Keep local Ring workers in a private group so a timeout cleans up the launch.
    with subprocess.Popen(
        cmd,
        env=worker_env(),
        start_new_session=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=180)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        result = subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)
    # Some mlx.launch versions exit zero even on a failed worker.
    if (
        result.returncode
        or "Traceback" in result.stderr
        or "exited with code" in result.stderr
        or not result.stdout.strip()
    ):
        raise RuntimeError(f"{cmd}: {result.stderr[-2000:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    sha = hashlib.sha256()
    with (args.source / "model.safetensors").open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            sha.update(b)
    report = dict(weights_sha256=sha.hexdigest(), host=platform.machine(), results={})
    for name, n, opts in CASES:
        dest = args.dest / name
        subprocess.run(
            [sys.executable, "-m", "morpharc_llm", "compile", args.source, dest, *opts],
            env=worker_env(),
            check=True,
        )
        verify = invoke(n, "verify", dest, args.source)
        bench = invoke(
            n,
            "run",
            dest,
            "--prompt",
            "Once upon a time",
            "--tokens",
            8,
            "--warmup",
            1,
            "--repeat",
            args.repeat,
            "--trace",
            args.dest / name,
        )
        if bench["repeats"] != args.repeat or bench["rank_count"] != n:
            raise AssertionError("launcher changed run parameters")
        if name != "mixed" and (
            verify["top1_matches"] != verify["checks"]
            or bench["output_ids"] != [28, 665, 436, 253, 1838, 8180, 3365, 14176]
        ):
            raise AssertionError(f"{name}: token regression {bench}")
        if any(
            not json.loads((args.dest / f"{name}.{i}.json").read_text())["traceEvents"]
            for i in range(n)
        ):
            raise AssertionError("missing trace")
        row = dict(verify=verify, bench=bench)
        report["results"][name] = row
        print(name, bench["decode_tokens_s"], verify["max_relative_l2"], flush=True)
        (args.dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
