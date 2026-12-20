"""CLI and self-contained cost reports. Never embed weights or raw activations."""

import json
from pathlib import Path


def visualize(report, path, simulation=None):
    path = Path(path)
    if path.suffix != ".html":
        raise ValueError("expected an HTML report path")
    payload = json.dumps(
        report.export() | ({"simulation": simulation} if simulation else {}),
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("cost.html").read_text()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(template.replace("/*REPORT*/", payload))
    return path


def register(commands):
    train = commands.add_parser(
        "train-cost", help="fit operator or ridge predictors from experiment runs"
    )
    train.add_argument("runs", nargs="+")
    train.add_argument("--method", choices=("operators", "ridge"), default="operators")
    train.add_argument("--penalty", type=float, default=0.1)
    train.add_argument("--hardware", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.set_defaults(operation=learn)
    search = commands.add_parser(
        "optimize", help="search pass pipelines or decoder layouts"
    )
    search.add_argument("recipe")
    search.add_argument("--variant", default="base")
    search.add_argument("--set", action="append", dest="overrides", default=[])
    search.add_argument("--hardware", type=Path, required=True)
    search.add_argument("--predictor", type=Path)
    search.add_argument("--max-ranks", type=int, default=2)
    search.add_argument("--max-workers", type=int, default=2)
    search.add_argument("--max-rank-mib", type=float)
    search.add_argument("--requests", type=int, default=1)
    search.add_argument(
        "--measure",
        type=int,
        default=0,
        help="measure reference plus up to this many alternatives",
    )
    search.add_argument("--out", type=Path, required=True)
    search.set_defaults(operation=optimize)

    profile = commands.add_parser(
        "profile", help="measure local Metal and Ring rates or replay recorded samples"
    )
    profile.add_argument(
        "--out", type=Path, required=True, help="fresh output directory"
    )
    profile.add_argument(
        "--from-samples", type=Path, help="replay samples.json offline"
    )
    profile.add_argument(
        "--capacity-mib", type=int, help="lower the device planning budget"
    )
    profile.add_argument("--warmup", type=int, help="warmups per probe (default 3)")
    profile.add_argument(
        "--repeat", type=int, help="measured samples per probe (default 11)"
    )
    profile.set_defaults(operation=profile_hardware)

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
    p.add_argument("--predictor", type=Path)
    p.add_argument("--requests", type=int, help="simulate independent decoder requests")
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


def learn(a):
    from morpharc_compiler.predictor import train

    try:
        train(a.hardware, a.runs, method=a.method, penalty=a.penalty, out=a.out)
        return a.out
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise SystemExit(f"train-cost: {exc}") from exc


def optimize(a):
    from morpharc_compiler.optimization import optimize as search

    try:
        result = search(
            a.recipe,
            hardware=a.hardware,
            predictor=a.predictor,
            variant=a.variant,
            overrides=a.overrides,
            max_ranks=a.max_ranks,
            max_workers=a.max_workers,
            max_rank_mib=a.max_rank_mib,
            requests=a.requests,
            measure=a.measure,
            out=a.out,
        )
        return json.dumps(
            dict(
                state=result["state"],
                candidates=len(result["trials"]),
                predicted=result["predicted_order"][0],
                selected=result.get("selected_index"),
                decision=result.get("decision"),
                measured=[(t["index"], t["value"]) for t in result["ranking"]],
                rejected=[
                    (t["index"], t["reason"])
                    for t in result["trials"]
                    if t["state"] in ("failed", "rejected")
                ],
                metric=result["metric"],
                output=str(a.out),
            ),
            indent=2,
        )
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        raise SystemExit(f"optimize: {exc}") from exc


def profile_hardware(args):
    from dataclasses import asdict
    from morpharc_compiler import hardware

    try:
        options = {
            k: getattr(args, k)
            for k in ("warmup", "repeat")
            if getattr(args, k) is not None
        }
        if args.from_samples:
            if options:
                raise ValueError("replay uses the recorded warmup and repeat counts")
            hw = hardware.refit(
                args.from_samples, args.out, capacity_mib=args.capacity_mib
            )
        else:
            hw = hardware.profile(args.out, capacity_mib=args.capacity_mib, **options)
        summary = json.loads((args.out / "summary.json").read_text())
        return json.dumps(
            dict(
                hardware=asdict(hw),
                summary=summary,
                output=str(args.out / "hardware.json"),
            ),
            indent=2,
        )
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"profile: {exc}") from exc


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
            predictor=a.predictor,
            sequence_length=a.sequence_length,
            decode_tokens=a.decode_tokens,
            chunk=a.chunk,
            workers=a.workers,
            target=a.target,
        )
        sim = (
            report.simulate(a.requests, trace=bool(a.json or a.out))
            if a.requests is not None
            else None
        )
        if a.json:
            a.json.parent.mkdir(parents=True, exist_ok=True)
            with a.json.open("x") as f:
                json.dump(
                    report.export() | ({"simulation": sim} if sim else {}),
                    f,
                    allow_nan=False,
                    indent=2,
                )
                f.write("\n")
        if a.out:
            visualize(report, a.out, sim)
        return json.dumps(
            dict(
                profile=report.hardware.name,
                estimate=report.summary(),
                rank_costs=report.rank_costs(),
                **(
                    {"simulation": {k: v for k, v in sim.items() if k != "events"}}
                    if sim
                    else {}
                ),
            ),
            indent=2,
        )
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise SystemExit(f"estimate: {exc}") from exc
