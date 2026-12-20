"""CLI and self-contained cost reports. Never embed weights or raw activations."""

import json
from pathlib import Path


def visualize(report, path):
    path = Path(path)
    if path.suffix != ".html":
        raise ValueError("expected an HTML report path")
    payload = json.dumps(
        report.export(), allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("cost.html").read_text()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(template.replace("/*REPORT*/", payload))
    return path


def register(commands):
    c = commands.add_parser(
        "calibrate", help="fit phase scales from completed experiment directories"
    )
    c.add_argument("runs", nargs="+")
    c.add_argument("--hardware", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.set_defaults(operation=fit)
    p = commands.add_parser(
        "estimate", help="estimate an IR graph or a decoder deployment"
    )
    p.add_argument("model", help="graph, deployment or experiment recipe")
    p.add_argument(
        "--recipe",
        action="store_true",
        help="resolve a preset or recipe without compiling it",
    )
    p.add_argument("--variant", "-v")
    p.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="FIELD=VALUE"
    )
    p.add_argument("--hardware", type=Path, required=True)
    p.add_argument("--sequence-length", type=int, default=1)
    p.add_argument(
        "--decode-tokens", type=int, default=1, help="generated IDs including the first"
    )
    p.add_argument("--chunk", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--target", choices=("vm", "cpu", "metal", "loops"), help="matrix target"
    )
    p.add_argument("--json", type=Path, help="write the full cost breakdown")
    p.add_argument("--out", type=Path, help="write a standalone HTML report")
    p.set_defaults(operation=show)


def fit(args):
    from morpharc_compiler.cost import calibrate

    try:
        return calibrate(args.hardware, args.runs).save(args.out)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise SystemExit(f"calibrate: {exc}") from exc


def show(a):
    from morpharc_compiler.cost import estimate

    try:
        model = a.model
        if a.recipe:
            from morpharc_experiments import resolve

            model = resolve(model, variant=a.variant or "base", overrides=a.overrides)
        elif a.variant or a.overrides:
            raise ValueError("--variant and --set require --recipe")
        report = estimate(
            model,
            hardware=a.hardware,
            sequence_length=a.sequence_length,
            decode_tokens=a.decode_tokens,
            chunk=a.chunk,
            workers=a.workers,
            target=a.target,
        )
        if a.json:
            a.json.parent.mkdir(parents=True, exist_ok=True)
            with a.json.open("x") as f:
                json.dump(report.export(), f, allow_nan=False, indent=2)
                f.write("\n")
        if a.out:
            report.visualize(a.out)
        return json.dumps(
            dict(
                profile=report.hardware.name,
                estimate=report.summary(),
                rank_costs=report.rank_costs(),
            ),
            indent=2,
        )
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise SystemExit(f"estimate: {exc}") from exc
