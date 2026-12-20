"""Command-line experiment presets, runs and comparisons."""

from dataclasses import asdict
import json
from pathlib import Path

from .config import PRESETS, resolve, variants, EXAMPLES
from .sweeps import SWEEPS, sweep
from .runner import ROOT, _execute, compare, history, read_run, replay


def register(commands):
    parser = commands.add_parser(
        "experiment", aliases=["exp"], help="configure, run and compare experiments"
    )
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("presets", help="list available example configurations")
    for name, help_text in [
        ("show", "validate and print effective settings and origins"),
        ("run", "run a preset or JSON file"),
        ("sweep", "find the best verified configuration in a grid"),
        ("list", "show the latest runs"),
        ("compare", "compare two run IDs or paths"),
        ("replay", "rerun a frozen configuration"),
    ]:
        p = subs.add_parser(name, help=help_text)
        if name in ("show", "run", "sweep"):
            p.add_argument("recipe", help="preset name or JSON file")
            p.add_argument(
                "--set",
                dest="overrides",
                action="append",
                default=[],
                metavar="FIELD=VALUE",
            )
        if name == "sweep":
            p.add_argument(
                "--hardware",
                type=Path,
                help="estimate every candidate with this device profile",
            )
            p.add_argument(
                "--top-k",
                type=int,
                help="measure the reference and K best predictions, including ties",
            )
            p.add_argument(
                "--dry-run",
                action="store_true",
                help="plan every candidate without running it",
            )
        if name in ("show", "run"):
            choose = p.add_mutually_exclusive_group()
            choose.add_argument("--variant", "-v", default="base")
            choose.add_argument(
                "--all",
                action="store_true",
                help="base followed by every named variant",
            )
        if name == "show":
            p.add_argument(
                "--out", type=Path, help="export one effective JSON config for editing"
            )
        if name == "list":
            p.add_argument("--limit", type=int, default=10)
        if name == "compare":
            p.add_argument("left")
            p.add_argument("right")
        if name == "replay":
            p.add_argument("run")
        if name != "show":
            p.add_argument("--root", type=Path, default=ROOT, help="run directory")
    parser.set_defaults(operation=execute)


def _summary(r):
    metrics = r.get("metrics", {})
    values = []
    for key, unit in (
        ("median_us", "µs"),
        ("ttft_ms", "ms TTFT"),
        ("decode_tokens_s", "tok/s"),
        ("relative_l2", "rel L2"),
    ):
        if metrics.get(key) is not None:
            values.append(f"{metrics[key]:.6g} {unit}")
    return "  ".join([r["id"], r["state"], *values])


def execute(a):
    try:
        if a.action == "presets":
            return (
                "\n".join(
                    f"{name}: base, {', '.join(variants(name))}  {EXAMPLES / (name+'.json')}"
                    for name in PRESETS
                )
                + "\nSweeps: "
                + ", ".join(SWEEPS)
            )
        if a.action == "sweep":
            report = sweep(
                a.recipe,
                root=a.root,
                overrides=a.overrides,
                dry_run=a.dry_run,
                hardware=a.hardware,
                top_k=a.top_k,
            )
            if a.dry_run:
                return json.dumps(report, indent=2)
            lines = [
                f"{i}. {row['value']:.6g} {report['metric']}  {row['run']}  {json.dumps(row['params'])}"
                for i, row in enumerate(report["ranking"], 1)
            ]
            if "prediction_warning" in report:
                lines.insert(0, report["prediction_warning"])
            lines.extend(
                f"{r['state']}: {r['params']}  {r['reason']}"
                for r in report["trials"]
                if "reason" in r
            )
            folder = a.root.resolve() / "sweeps" / report["id"]
            return "\n".join(
                [*lines, str(folder / "sweep.json"), str(folder / "best.json")]
            )
        if a.action == "list":
            if a.limit < 1:
                raise ValueError("limit must be positive")
            return (
                "\n".join(_summary(r) for r in history(a.root)[: a.limit])
                or "No experiments yet."
            )
        if a.action == "compare":
            return json.dumps(compare(a.left, a.right, root=a.root), indent=2)
        if a.action == "replay":
            folder = replay(a.run, root=a.root)
            return _summary(read_run(folder)[1]) + "\n" + str(folder)
        names = ["base", *variants(a.recipe)] if a.all else [a.variant]
        plans = [
            resolve(a.recipe, variant=name, overrides=a.overrides) for name in names
        ]
        if a.action == "show":
            if a.out:
                if a.all:
                    raise ValueError("choose one variant for --out")
                a.out.parent.mkdir(parents=True, exist_ok=True)
                with a.out.open("x") as stream:
                    json.dump(plans[0].config, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                return a.out
            docs = [dict(**asdict(p), config_sha256=p.fingerprint) for p in plans]
            return json.dumps(docs if a.all else docs[0], indent=2)
        paths = []
        for plan in plans:
            folder = _execute(plan, a.root)
            paths.append(folder)
            print(_summary(read_run(folder)[1]), flush=True)
        return "\n".join(map(str, paths))
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"experiment: {exc}") from exc
