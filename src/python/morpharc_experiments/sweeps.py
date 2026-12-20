"""Preflight fixed-workload grids and rank verified, independent experiments."""

from itertools import product
from pathlib import Path
import hashlib
import json
import math
import uuid

import numpy as np

from morpharc_compiler.artifacts import _store
from morpharc_llm.ir import Layout, Model, lower
from .config import EXAMPLES, _fields, parse, resolve
from .runner import ROOT, RunFailed, _execute, _now, read_run

SWEEPS = ("mlp-sweep", "qwen25-cuts")
AXES = {
    "decoder": {"layout.tp", "layout.pp", "layout.cuts", "decoder.chunk"},
    "matrix": {"matrix.passes", "matrix.workers", "target"},
}


def _estimate(plan):
    source = Path(plan.config["source"])
    if (source / "manifest.json").is_file():
        cfg = parse((source / "manifest.json").read_bytes())["config"]
    else:
        cfg = parse((source / "config.json").read_bytes())
    model = Model.parse(cfg)
    layout = Layout(**plan.execution["layout"])
    sizes = []
    for rank in range(layout.world):
        program = lower(model, layout, rank)
        sizes.append(program.weight_bytes + program.kv_bytes)
    return sizes


def _prepare(path, overrides):
    raw = path.read_bytes()
    spec = parse(raw)
    _fields(spec, ("version", "recipe", "variant", "grid", "metric", "max_rank_mib"))
    if type(spec.get("version")) != int or spec["version"] != 1:
        raise ValueError("expected sweep version 1")
    if not isinstance(spec.get("recipe"), str) or not spec["recipe"]:
        raise ValueError("sweep requires a recipe path")
    recipe = path.parent / spec["recipe"]
    variant = spec.get("variant", "base")
    base = resolve(recipe, variant=variant, overrides=overrides)
    kind = base.config["kind"]
    grid = spec.get("grid")
    _fields(grid, AXES[kind], "grid.")
    if not grid or any(
        not isinstance(values, list) or not values for values in grid.values()
    ):
        raise ValueError("grid requires nonempty arrays")
    if math.prod(map(len, grid.values())) > 128:
        raise ValueError("grid exceeds 128 trials")
    for entry in overrides:
        key = entry.partition("=")[0]
        if any(
            key == axis or axis.startswith(key + ".") or key.startswith(axis + ".")
            for axis in grid
        ):
            raise ValueError(f"override conflicts with grid axis {key}")
    metric = spec.get("metric")
    allowed = ("median_us",) if kind == "matrix" else ("ttft_ms", "decode_tokens_s")
    if metric not in allowed:
        raise ValueError(f"expected metric in {allowed}")
    if metric == "decode_tokens_s" and base.config["decoder"]["tokens"] < 2:
        raise ValueError("decode throughput needs at least two tokens")
    budget = spec.get("max_rank_mib")
    if "max_rank_mib" in spec and (
        kind != "decoder" or type(budget) != int or budget < 1
    ):
        raise ValueError("max_rank_mib requires a positive decoder budget")
    trials = []
    plans = []
    seen = set()
    for values in product(*grid.values()):
        params = dict(zip(grid, values))
        settings = [f"{k}={json.dumps(v,allow_nan=False)}" for k, v in params.items()]
        plan = resolve(recipe, variant=variant, overrides=[*overrides, *settings])
        if plan.files != base.files:
            raise ValueError("recipe changed during preflight")
        if plan.fingerprint in seen:
            raise ValueError("duplicate effective configuration")
        seen.add(plan.fingerprint)
        trial = dict(
            index=len(trials),
            params=params,
            state="ready",
            config_sha256=plan.fingerprint,
        )
        if kind == "decoder":
            sizes = _estimate(plan)
            trial["rank_bytes"] = sizes
            if budget and max(sizes) > budget * 2**20:
                trial.update(state="excluded", reason="persistent rank budget exceeded")
        trials.append(trial)
        plans.append(plan)
    report = dict(
        version=1,
        state="planned",
        source=str(path),
        sweep_sha256=hashlib.sha256(raw).hexdigest(),
        spec=spec,
        overrides=overrides,
        metric=metric,
        trials=trials,
        ranking=[],
    )
    return report, plans


def _admit(reference, record, root, metric):
    if reference["inputs"] != record["inputs"]:
        return "input fingerprints differ"
    if any(
        record["host"].get(k) != reference["host"].get(k)
        for k in ("source_sha256", "compiler_sha256")
    ):
        return "compiler changed during sweep"
    m = record["metrics"]
    if record["config"]["kind"] == "decoder":
        if reference["metrics"]["output_ids"] != m["output_ids"]:
            return "generated tokens differ"
    else:
        left, right = (
            np.load(root / r["id"] / "output.npy", allow_pickle=False)
            for r in (reference, record)
        )
        if left.shape != right.shape or not np.allclose(
            left, right, rtol=1e-4, atol=1e-5
        ):
            return "matrix outputs differ"
    value = m.get(metric)
    if value is None or not math.isfinite(value) or value <= 0:
        return "missing or invalid measurement"
    return None


def _save(folder, report):
    temporary = folder / "sweep.tmp"
    _store(temporary, report)
    temporary.replace(folder / "sweep.json")


def _predict(report, plans, hardware, top_k):
    from dataclasses import asdict
    from morpharc_compiler.cost import for_recipe
    from morpharc_compiler.hardware import Hardware, load

    hw = hardware if isinstance(hardware, Hardware) else load(hardware)
    report["hardware"] = asdict(hw)
    report["top_k"] = top_k
    key = {
        "median_us": "latency_us",
        "ttft_ms": "ttft_ms",
        "decode_tokens_s": "decode_tokens_s",
    }[report["metric"]]
    ready = []
    for trial, plan in zip(report["trials"], plans):
        estimate = for_recipe(plan, hw)
        summary = estimate.summary()
        trial["estimate"] = summary
        if trial["state"] == "excluded":
            continue
        if not summary["fits_budget"]:
            trial.update(state="excluded", reason="hardware capacity exceeded")
            continue
        ready.append(trial)
    if not ready:
        return
    if len({r["estimate"]["calibrated"] for r in ready}) > 1:
        report["prediction_warning"] = (
            "Partial calibration coverage. Keeping all eligible trials without ordering."
        )
        return
    baseline = ready[0]
    order = sorted(
        ready, key=lambda t: t["estimate"][key], reverse=key == "decode_tokens_s"
    )
    report["predicted_order"] = [r["index"] for r in order]
    if top_k and top_k < len(order):
        cutoff = order[top_k - 1]["estimate"][key]
        for row in order[top_k:]:
            if row is not baseline and not math.isclose(
                row["estimate"][key], cutoff, rel_tol=1e-9
            ):
                row.update(state="pruned", reason="outside predicted shortlist")


def sweep(source, *, overrides=(), root=ROOT, dry_run=False, hardware=None, top_k=None):
    """Return the sweep report. Dry runs resolve and cost every trial without writes."""
    path = (
        EXAMPLES / f"{source}.json"
        if str(source) in SWEEPS
        else Path(source).expanduser().resolve()
    )
    report, plans = _prepare(path, list(overrides))
    if top_k is not None and (hardware is None or type(top_k) != int or top_k < 1):
        raise ValueError("top_k requires a hardware profile and a positive integer")
    if hardware is not None:
        _predict(report, plans, hardware, top_k)
    if dry_run:
        return report
    return measure(report, plans, root)


def _confirm(report, plans, root, reference):
    """Require a reproducible improvement over the original recipe."""
    baseline = report["trials"][0]
    leader = report["ranking"][0]
    metric = report["metric"]
    if leader["value"] >= baseline["value"]:
        report["decision"] = "reference retained"
        return baseline
    check = report["confirmation"] = []
    for trial in (leader, baseline):
        i = trial["index"]
        try:
            run = _execute(plans[i], root, sweep_id=report["id"])
            _, record = read_run(run)
            reason = _admit(reference, record, root, metric)
            check.append(
                dict(
                    index=i,
                    run=record["id"],
                    value=record["metrics"].get(metric),
                    reason=reason,
                )
            )
        except RunFailed as exc:
            reason = str(exc)
            check.append(dict(index=i, run=exc.folder.name, reason=reason))
        if reason:
            if i == 0:
                raise ValueError(f"invalid reference replay: {reason}")
            report["decision"] = "candidate failed confirmation"
            return baseline
    if check[0]["value"] < check[1]["value"]:
        report["decision"] = "confirmed improvement"
        return leader
    report["decision"] = "timing reversal, reference retained"
    return baseline


def measure(report, plans, root, *, confirm=False):
    root = Path(root).resolve()
    metric = report["metric"]
    report.update(id=uuid.uuid4().hex, started=_now(), state="running")
    folder = root / "sweeps" / report["id"]
    folder.mkdir(parents=True)
    reference = None
    _save(folder, report)
    try:
        for plan, trial in zip(plans, report["trials"]):
            if trial["state"] != "ready":
                continue
            try:
                run = _execute(plan, root, sweep_id=report["id"])
                _, record = read_run(run)
                trial["run"] = record["id"]
                reason = _admit(reference or record, record, root, metric)
                if reason:
                    trial.update(state="rejected", reason=reason)
                else:
                    if reference is None:
                        reference = record
                        report["reference"] = record["id"]
                    trial.update(state="passed", value=record["metrics"][metric])
                    report["ranking"].append(trial)
                    report["ranking"].sort(
                        key=lambda r: r["value"], reverse=metric == "decode_tokens_s"
                    )
            except RunFailed as error:
                trial.update(state="failed", reason=str(error), run=error.folder.name)
            _save(folder, report)
            if reference is None:
                raise ValueError(f"invalid reference: {trial['reason']}")
        if not report["ranking"]:
            raise ValueError("all configurations exceed the memory budget")
        best = (
            _confirm(report, plans, root, reference)
            if confirm
            else report["ranking"][0]
        )
        if confirm:
            report["selected_index"] = best["index"]
            report["recommended"] = plans[best["index"]].config
        _store(folder / "best.json", plans[best["index"]].config)
        report.update(state="completed", best=best["run"])
    except BaseException as error:
        report.update(state="failed", error=str(error))
        if isinstance(error, Exception):
            raise RuntimeError(f"{folder}: {error}") from error
        raise
    finally:
        report["finished"] = _now()
        _save(folder, report)
    return report
