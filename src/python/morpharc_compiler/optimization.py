"""Joint search over verified matrix pipelines or legal dense decoder layouts."""

from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from morpharc import native_core
from morpharc_llm.ir import Model, Layout, decoder_config
from .artifacts import _publish, _store, _key
from .cost import _profile, estimate
from .hardware import positive
from .pipeline import DEFAULT_PASSES


def simulate(report, requests=1, *, trace=True):
    c = report.scope
    if c["kind"] != "decoder":
        raise ValueError("pipeline simulation requires a decoder")
    if type(requests) != int or not 1 <= requests <= 256 or type(trace) != bool:
        raise ValueError("expected 1 to 256 requests and a boolean trace flag")

    def stages(key):
        if key not in report.phases:
            return []
        p = report.phases[key]
        scale = report.calibration.get("scales", {}).get(key, 1)
        if c["tp"] > 1:
            # Every rank joins the same collectives, including zero-filled
            # hybrid stages. No independent subgroups exist in this runtime.
            return [(p["latency_us"] * scale, 0)]
        rows = []
        for r in p["ranks"]:
            compute = link = 0
            for e in r["nodes"]:
                op = e["op"]
                if op == "recv":
                    continue
                if op == "token_sync" and r["rank"] != c["pp"] - 1:
                    continue
                if op in ("send", "token_sync"):
                    link += e["estimated_us"]
                else:
                    compute += e["estimated_us"]
            rows.append((compute * scale, link * scale))
        return rows

    first, step = stages("prefill"), stages("decode")
    total, ttft, completion, events = native_core().simulate_pipeline(
        first, step, requests, c["tokens"], report.hardware.shared, trace
    )
    ranks = [
        r["weight_bytes"] + requests * r["kv_bytes"]
        for r in report.phases["prefill"]["ranks"]
    ]
    resident = sum(ranks) if report.hardware.shared else max(ranks)
    return dict(
        requests=requests,
        tokens=c["tokens"],
        shared=report.hardware.shared,
        prefill_stages_us=first,
        decode_stages_us=step,
        device_bytes=resident,
        rank_bytes=ranks,
        fits_budget=resident <= report.hardware.capacity_mib * 2**20,
        makespan_us=total,
        throughput_tokens_s=requests * c["tokens"] * 1e6 / total,
        first_us=ttft,
        mean_ttft_us=mean(ttft),
        completion_us=completion,
        event_columns=["request", "token", "stage", "resource", "start_us", "end_us"],
        events=events,
    )


def _candidates(base, limit, workers, rank_mib):
    c = base.config
    yield {}
    if c["kind"] == "matrix":
        standard = list(DEFAULT_PASSES)
        pipelines = [c["matrix"]["passes"], [], standard, ["coalesce"]]
        for first in (["cse", "fuse", "fuse_rhs"], ["fuse_rhs", "fuse", "cse"]):
            prefix = ["simplify", *first, "simplify", "coalesce"]
            pipelines.extend([prefix, prefix + ["schedule"]])
        for count in range(1, workers + 1 if c["target"] == "vm" else 2):
            for passes in pipelines:
                yield {"matrix.passes": passes, "matrix.workers": count}
        return
    if c["target"] != "metal":
        raise ValueError("layout search requires a Metal decoder")
    src = Path(c["source"])
    if (src / "manifest.json").exists():
        cfg = json.loads((src / "manifest.json").read_text())["config"]
    else:
        cfg = json.loads((src / "config.json").read_text())
    m = Model.parse(cfg)
    layout = Layout(**base.execution["layout"])
    if layout.precision == "int4":
        raise ValueError("packed INT4 resharding is unsupported")
    for tp, pp, cuts in native_core().layouts(
        decoder_config(m, layout), limit, rank_mib
    ):
        if tp == layout.tp and tuple([0, *cuts, m.layers]) == tuple(layout.bounds(m)):
            continue
        yield {"layout.tp": tp, "layout.pp": pp, "layout.cuts": cuts}


def optimize(
    recipe,
    *,
    hardware,
    variant="base",
    overrides=(),
    predictor=None,
    max_ranks=2,
    max_workers=2,
    max_rank_mib=None,
    requests=1,
    measure=0,
    out=None,
):
    """Return an advisory search or benchmark the reference and a bounded shortlist."""
    from morpharc_experiments import resolve
    from morpharc_experiments.sweeps import measure as benchmark

    hw = _profile(hardware)
    if (
        type(max_workers) != int
        or not 1 <= max_workers <= 16
        or type(max_ranks) != int
        or not 1 <= max_ranks <= 16
    ):
        raise ValueError("worker and rank bounds must be between 1 and 16")
    if (
        type(measure) != int
        or not 0 <= measure <= 128
        or (measure and (requests != 1 or not out))
    ):
        raise ValueError(
            "measurement requires an output directory, one request and a limit of 1 to 128"
        )
    if out and Path(out).exists():
        raise FileExistsError(out)
    if type(requests) != int or not 1 <= requests <= 256:
        raise ValueError("invalid request count")
    overrides = list(overrides)
    base = resolve(recipe, variant=variant, overrides=overrides)
    matrix = base.config["kind"] == "matrix"
    if matrix and (requests != 1 or max_rank_mib is not None):
        raise ValueError("request count and rank limits require a decoder")
    if max_rank_mib is None:
        max_rank_mib = hw.capacity_mib
    if not positive(max_rank_mib):
        raise ValueError("expected a positive rank limit")
    if isinstance(predictor, (str, Path)):
        from morpharc_experiments.config import parse

        predictor = parse(Path(predictor).read_bytes())
    search = dict(
        version=1,
        state="planned",
        metric="median_us" if matrix else "request_ms",
        objective="latency_us" if matrix else "makespan_us",
        baseline=base.config,
        hardware=asdict(hw),
        predictor_sha256=_key(predictor) if predictor else None,
        limits=dict(
            max_ranks=max_ranks,
            max_workers=max_workers,
            max_rank_mib=max_rank_mib,
            requests=requests,
            measure=measure,
        ),
        trials=[],
        ranking=[],
    )
    plans = []
    seen = set()
    ready = []
    programs = {}
    for patch in _candidates(base, max_ranks, max_workers, max_rank_mib):
        settings = [f"{k}={json.dumps(v)}" for k, v in patch.items()]
        plan = resolve(recipe, variant=variant, overrides=overrides + settings)
        if plan.files != base.files:
            raise ValueError("recipe changed during optimization")
        if plan.fingerprint in seen:
            continue
        seen.add(plan.fingerprint)
        report = estimate(plan, hardware=hw, predictor=predictor)
        summary = report.summary()
        row = dict(
            index=len(plans),
            state="ready",
            params=patch,
            config_sha256=plan.fingerprint,
            estimate=summary,
        )
        if matrix:
            row.update(
                score_us=summary["latency_us"], peak_bytes=summary["arena_bytes"]
            )
            allowed = (
                summary["fits_budget"]
                and plan.config["matrix"]["workers"] <= max_workers
            )
        else:
            sim = simulate(report, requests, trace=False)
            row.update(
                score_us=sim["makespan_us"],
                peak_bytes=max(sim["rank_bytes"]),
                layout=plan.execution["layout"],
                device_bytes=sim["device_bytes"],
            )
            allowed = (
                sim["fits_budget"]
                and row["peak_bytes"] <= max_rank_mib * 2**20
                and plan.execution["ranks"] <= max_ranks
            )
        if matrix and report.key in programs:
            row.update(state="duplicate", equivalent_to=programs[report.key])
        elif allowed:
            if matrix:
                programs[report.key] = row["index"]
            ready.append(row)
        else:
            row.update(state="excluded", reason="memory or parallelism limit")
        plans.append(plan)
        search["trials"].append(row)
    if not ready:
        raise ValueError("no feasible candidates")
    if len({r["estimate"]["calibrated"] for r in ready}) != 1:
        raise ValueError(
            "partial predictor coverage, use an uncalibrated profile or cover all candidates"
        )
    order = sorted(
        ready, key=lambda r: (round(r["score_us"], 6), r["peak_bytes"], r["index"])
    )
    search["predicted_order"] = [r["index"] for r in order]
    predicted = plans[order[0]["index"]]
    search["recommended"] = predicted.config
    if measure:
        if ready[0]["index"] != 0:
            raise ValueError("original reference is outside measurement limits")
        shortlist = [r["index"] for r in order if r["index"] != 0][:measure]
        for row in ready[1:]:
            if row["index"] not in shortlist:
                row.update(state="pruned", reason="outside measurement limit")
    if out:
        with _publish(out) as folder:
            _store(folder / "predicted.json", predicted.config)
            _store(folder / "search.json", search)
        if measure:
            try:
                benchmark(search, plans, Path(out), confirm=True)
            finally:
                _store(Path(out) / "search.json", search)
            _store(Path(out) / "best.json", plans[search["selected_index"]].config)
    return search
