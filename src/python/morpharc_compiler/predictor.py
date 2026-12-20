"""Measured instruction prices and a regularized decoder residual model."""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

from morpharc import native_core
from morpharc_llm.compiler import digest
from morpharc_llm.ir import Layout, Model, lower, decoder_config
from morpharc_experiments.config import parse
from morpharc_experiments.runner import read_run
from .cost import _profile, from_run
from .hardware import positive

# Synchronous runtime events cover a whole block, including its projections.
GROUPS = {
    "qkv": "attention",
    "out": "attention",
    "gate_up": "swiglu",
    "down": "swiglu",
    "candidate": "gather",
}


def _features(report, phase):
    c = report.scope
    bounds = report.details["boundaries"]
    return [
        math.log(c["hidden"]),
        math.log(c["layers"]),
        math.log(c["prefix"]),
        math.log(c["tokens"]),
        math.log(c["chunk"]),
        math.log(c["tp"]),
        math.log(c["pp"]),
        max(b - a for a, b in zip(bounds, bounds[1:])) / c["layers"],
        bounds[1] / c["layers"],
        math.log(report.phases[phase]["latency_us"]),
    ]


def _prices(folder, record, report):
    spec = parse((folder / "deployment.json").read_bytes())
    m, l = Model.parse(spec["config"]), Layout(**spec["layout"])
    c = report.scope
    calls = [
        ("prefill", p, min(c["chunk"], c["prefix"] - p))
        for p in range(0, c["prefix"], c["chunk"])
    ]
    calls.extend(("decode", c["prefix"] + j, 1) for j in range(c["tokens"] - 1))
    measured = defaultdict(float)
    hashes = record["metrics"].get("trace_sha256", [])
    if len(hashes) != l.world:
        raise ValueError("operator fitting needs trace=true on all ranks")
    for rank in range(l.world):
        path = folder / f"trace.{rank}.json"
        if digest(path) != hashes[rank]:
            raise ValueError("trace fingerprint changed")
        events = parse(path.read_bytes())["traceEvents"]
        ops = lower(m, l, rank).ops
        if len(events) != len(calls) * len(ops):
            raise ValueError("incomplete instruction trace")
        cursor = iter(events)
        for phase, pos, n in calls:
            for op in ops:
                e = next(cursor)
                if (
                    e["pid"] != rank
                    or e["ph"] != "X"
                    or e["name"] != op["code"]
                    or e["args"] != dict(layer=op["layer"], position=pos, tokens=n)
                    or not positive(e["dur"])
                ):
                    raise ValueError("trace disagrees with lowered program")
                measured[phase, e["name"]] += e["dur"] / (
                    1 if phase == "prefill" else c["tokens"] - 1
                )
    tables = {}
    for phase, info in report.phases.items():
        raw = defaultdict(float)
        names = set()
        for rank in info["ranks"]:
            for node in rank["nodes"]:
                op = node["op"]
                names.add(op)
                raw[GROUPS.get(op, op)] += node["estimated_us"]
        # Receives include waiting on upstream computation. Price both ends
        # using the sender only and let the native scheduler count them once.
        prices = {}
        for op in sorted(names):
            group = GROUPS.get(op, op)
            if group == "recv":
                group = "send"
            prices[op] = (
                measured[phase, group] / raw[group]
                if measured[phase, group] and raw[group]
                else 1.0
            )
        tables[phase] = prices
    return decoder_config(m, l), tables


def _reprice(report, config, tables):
    c = report.scope
    return native_core().estimate(
        report.hardware.native(),
        True,
        config,
        c["prefix"],
        c["tokens"],
        c["chunk"],
        tables["prefill"],
        tables.get("decode", {}),
    )


def train(hardware, runs, *, method="operators", penalty=0.1, out=None):
    """Fit a portable model from successful Metal experiments without weights."""
    hw = _profile(hardware)
    if hw.calibration or method not in ("operators", "ridge") or not positive(penalty):
        raise ValueError(
            "use an uncalibrated profile, valid method and positive penalty"
        )
    groups = defaultdict(list)
    rows = defaultdict(list)
    ids = []
    provenance = {}
    host = None
    for path in runs:
        folder, r = read_run(path)
        if (
            r["id"] in ids
            or r["config"]["kind"] != "decoder"
            or r["config"]["target"] != "metal"
        ):
            raise ValueError("expected distinct Metal decoder runs")
        report = from_run(folder, hw)
        current = {
            k: r["host"].get(k)
            for k in ("cpu", "machine", "platform", "mlx", "compiler_sha256")
        }
        current["precision"] = report.scope["precision"]
        if host is not None and current != host:
            raise ValueError("incompatible training hosts, binaries or precisions")
        host = current
        ids.append(r["id"])
        metrics = r["metrics"]
        provenance[r["id"]] = dict(
            config_sha256=r["config_sha256"],
            scope=report.scope,
            boundaries=report.details["boundaries"],
            trace_sha256=metrics.get("trace_sha256", []),
        )
        if len(metrics["samples_ms"]) != r["config"]["bench"]["repeat"] or any(
            len(s) != report.scope["tokens"] or not all(map(positive, s))
            for s in metrics["samples_ms"]
        ):
            raise ValueError("invalid training measurements")
        observed = {"prefill": metrics["ttft_ms"] * 1000}
        if "decode" in report.phases:
            if not positive(metrics["decode_tokens_s"]):
                raise ValueError("missing decode sample")
            observed["decode"] = 1e6 / metrics["decode_tokens_s"]
        if not all(map(positive, observed.values())):
            raise ValueError("invalid phase duration")
        if method == "operators":
            config, tables = _prices(folder, r, report)
            priced = _reprice(report, config, tables)
            for phase, table in tables.items():
                ratio = observed[phase] / priced[phase]["latency_us"]
                for name in table:
                    table[name] *= ratio
            groups[report.key].append((r["id"], tables))
        else:
            for phase, info in report.phases.items():
                rows[phase].append(
                    _features(report, phase)
                    + [math.log(observed[phase] / info["latency_us"])]
                )
    if not ids:
        raise ValueError("empty training set")
    model = dict(
        version=1,
        method=method,
        hardware=list(hw.native()),
        host=host,
        runs=ids,
        provenance=provenance,
    )
    if method == "operators":
        model["groups"] = {}
        for key, samples in groups.items():
            factors = {
                phase: {op: median(t[phase][op] for _, t in samples) for op in table}
                for phase, table in samples[0][1].items()
            }
            model["groups"][key] = dict(factors=factors, runs=[i for i, _ in samples])
    else:
        if any(len(set(tuple(x[:-1]) for x in data)) < 3 for data in rows.values()):
            raise ValueError("ridge requires three distinct workloads per phase")
        model.update(
            penalty=penalty,
            regression={
                phase: native_core().fit_residual(data, penalty)
                for phase, data in rows.items()
            },
        )
    if out:
        dest = Path(out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(model, allow_nan=False, indent=2)
        with dest.open("x") as stream:
            stream.write(payload + "\n")
    return model


def apply(report, config, predictor):
    model = (
        predictor
        if isinstance(predictor, dict)
        else parse(Path(predictor).read_bytes())
    )
    if (
        not isinstance(model, dict)
        or report.hardware.calibration
        or type(model.get("version")) != int
        or model["version"] != 1
        or model["hardware"] != list(report.hardware.native())
        or report.scope["target"] != "metal"
        or report.scope["precision"] != model["host"]["precision"]
        or not isinstance(model.get("runs"), list)
        or not model["runs"]
    ):
        raise ValueError("incompatible predictor or double calibration")
    method = model["method"]
    if method == "operators":
        entry = model["groups"].get(report.key)
        if entry is None:
            report.details["unmatched_predictor"] = method
            return
        tables = entry["factors"]
        if set(tables) != set(report.phases):
            raise ValueError("incomplete operator phases")
        for phase, p in report.phases.items():
            names = {e["op"] for r in p["ranks"] for e in r["nodes"]}
            if set(tables[phase]) != names or not all(
                map(positive, tables[phase].values())
            ):
                raise ValueError("invalid operator factors")
        priced = _reprice(report, config, tables)
        report.analytical = report.phases
        report.phases = priced
        report.prediction = dict(method=method, runs=entry["runs"], factors=tables)
    elif method == "ridge":
        scales = {}
        for phase in report.phases:
            x = _features(report, phase)
            if phase not in model["regression"]:
                raise ValueError("missing regression phase")
            centers, widths, weights, bias = model["regression"][phase]
            if not all(map(positive, widths)) or not all(
                math.isfinite(v) for v in [*centers, *weights, bias]
            ):
                raise ValueError("invalid regression coefficients")
            y = bias + sum(
                (v - u) / w * b
                for v, u, w, b in zip(x, centers, widths, weights, strict=True)
            )
            scales[phase] = math.exp(max(-4, min(4, y)))
        report.prediction = dict(method=method, runs=model["runs"], scales=scales)
    else:
        raise ValueError("unknown predictor")
