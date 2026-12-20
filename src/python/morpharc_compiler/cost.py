"""Schedule estimates and measured phase calibration for verified MorphArc programs."""

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from statistics import median

from morpharc import Graph, native_core
from morpharc_llm.ir import Layout, Model, decoder_config
from .artifacts import _key
from .hardware import Hardware, load, positive


def _profile(value):
    return value if isinstance(value, Hardware) else load(value)


@dataclass
class Report:
    hardware: Hardware
    scope: dict
    phases: dict
    arena_bytes: int = 0
    details: dict = field(default_factory=dict)

    prediction: dict = field(default_factory=dict)
    analytical: dict = field(default_factory=dict)

    def simulate(self, requests=1, *, trace=True):
        from .optimization import simulate

        return simulate(self, requests, trace=trace)

    @property
    def key(self):
        return _key([1, self.hardware.native(), self.scope])

    @property
    def calibration(self):
        if self.prediction:
            return self.prediction
        entry = self.hardware.calibration.get(self.key, {})
        if entry and entry["scope"] != self.scope:
            raise ValueError("calibration scope mismatch")
        return entry

    def rank_costs(self):
        rows = []
        for phase, info in self.phases.items():
            for rank in info["ranks"]:
                nodes = rank["nodes"]
                row = {k: v for k, v in rank.items() if k != "nodes"}
                row.update(
                    phase=phase,
                    busy_us=sum(e["estimated_us"] for e in nodes),
                    network_us=sum(e["network_us"] for e in nodes),
                    traffic_bytes=sum(e["bytes"] for e in nodes),
                    kv_traffic_bytes=sum(e["kv_traffic_bytes"] for e in nodes),
                    transfer_bytes=sum(e["transfer_bytes"] for e in nodes),
                )
                rows.append(row)
        return rows

    def summary(self):
        scales = self.calibration.get("scales", {})
        latency = {
            k: p["latency_us"] * scales.get(k, 1) for k, p in self.phases.items()
        }
        if not all(positive(t) for t in latency.values()):
            raise ValueError("invalid predicted duration")
        if "matrix" in latency:
            return dict(
                latency_us=latency["matrix"],
                arena_bytes=self.arena_bytes,
                fits_budget=self.arena_bytes <= self.hardware.capacity_mib * 2**20,
                calibrated=bool(self.calibration),
            )
        reserved = [
            r["weight_bytes"] + r["kv_bytes"] for r in self.phases["prefill"]["ranks"]
        ]
        peak = sum(reserved) if self.hardware.shared else max(reserved)
        decode = latency.get("decode")
        return dict(
            ttft_ms=latency["prefill"] / 1000,
            decode_us=decode,
            decode_tokens_s=1e6 / decode if decode else None,
            total_ms=(latency["prefill"] + (self.scope["tokens"] - 1) * (decode or 0))
            / 1000,
            max_rank_bytes=max(reserved),
            device_resident_bytes=peak,
            fits_budget=peak <= self.hardware.capacity_mib * 2**20,
            calibrated=bool(self.calibration),
        )

    def bottlenecks(self, limit=10, phase=None):
        if phase is not None and phase not in self.phases:
            raise ValueError("unknown phase")
        if type(limit) != int or limit < 1:
            raise ValueError("expected positive limit")
        rows = []
        for key, info in self.phases.items():
            if phase and phase != key:
                continue
            for rank in info["ranks"]:
                for index, e in enumerate(rank["nodes"]):
                    bound = max(
                        ("compute", "memory", "network", "launch"),
                        key=lambda k: e[k + "_us"],
                    )
                    rows.append(
                        dict(
                            phase=key, rank=rank["rank"], index=index, bound=bound, **e
                        )
                    )
        return sorted(rows, key=lambda r: -r["estimated_us"])[:limit]

    def export(self):
        return dict(
            version=1,
            hardware=asdict(self.hardware),
            scope=self.scope,
            details=self.details,
            summary=self.summary(),
            calibration=self.calibration,
            rank_costs=self.rank_costs(),
            analytical=self.analytical or self.phases,
            adjusted=self.phases if self.analytical else None,
        )

    def visualize(self, path, *, requests=None):
        from morpharc_debug.cost import visualize

        return visualize(
            self, path, self.simulate(requests) if requests is not None else None
        )


def _decoder(m, layout, hw, sequence_length, tokens, chunk, target, predictor=None):
    config = decoder_config(m, layout)
    phases = native_core().estimate(
        hw.native(), True, config, sequence_length, tokens, chunk
    )
    scope = dict(
        kind="decoder",
        target=target,
        family=m.family,
        hidden=m.hidden,
        layers=m.layers,
        ffn=m.ffn,
        heads=m.heads,
        kv=m.kv,
        dim=m.dim,
        vocab=m.vocab,
        tp=layout.tp,
        pp=layout.pp,
        precision=layout.precision,
        quant_start=layout.quant_start,
        quant_end=layout.quant_end,
        prefix=sequence_length,
        tokens=tokens,
        chunk=min(sequence_length, chunk),
    )
    report = Report(
        hw,
        scope,
        phases,
        details=dict(
            capacity=layout.capacity, boundaries=list(layout.bounds(m)), tied=m.tied
        ),
    )
    if predictor is not None:
        from .predictor import apply

        apply(report, config, predictor)
    report.summary()
    return report


def _matrix(graph, hw, workers, target):
    phases = native_core().estimate(hw.native(), False, graph._args(), workers)
    scope = dict(
        kind="matrix", target=target, workers=workers, graph=_key(graph.schema())
    )
    return Report(hw, scope, phases, 4 * graph.total)


def estimate(
    model,
    *,
    hardware,
    batch_size=1,
    sequence_length=1,
    decode_tokens=1,
    chunk=None,
    workers=1,
    target=None,
    predictor=None,
):
    """Estimate one sequence. decode_tokens counts generated IDs including the first."""
    from morpharc_debug import load as load_model

    from morpharc_experiments.config import Recipe

    hw = _profile(hardware)
    if type(batch_size) != int or batch_size != 1:
        raise ValueError("only single-sequence execution is modeled")
    if any(
        type(n) != int or n < 1 for n in (workers, sequence_length, decode_tokens)
    ) or (chunk is not None and (type(chunk) != int or chunk < 1)):
        raise ValueError("workload dimensions must be positive integers")
    if isinstance(model, Recipe):
        if (sequence_length, decode_tokens, chunk, workers, target) != (
            1,
            1,
            None,
            1,
            None,
        ):
            raise ValueError("use recipe overrides for workload or target changes")
        report = for_recipe(model, hw, predictor)
        report.details.update(
            recipe=model.config["name"],
            variant=model.variant,
            config_sha256=model.fingerprint,
        )
        return report
    if isinstance(model, (str, Path)):
        model = load_model(model)
    if not isinstance(model, Graph) and not hasattr(model, "decoder"):
        raise TypeError("expected a graph, deployment or resolved recipe")
    if isinstance(model, Graph) or not model.decoder:
        if sequence_length != 1 or decode_tokens != 1 or chunk is not None:
            raise ValueError("sequence options require a decoder")
        if predictor is not None:
            raise ValueError("predictors require a decoder")
        backend = target or "vm"
        if backend not in ("vm", "loops", "cpu", "metal") or (
            workers != 1 and backend != "vm"
        ):
            raise ValueError("invalid matrix target or worker count")
        return _matrix(
            model if isinstance(model, Graph) else model.graph, hw, workers, backend
        )
    if model.relu:
        raise ValueError("edited decoder activations are not modeled")
    if workers != 1 or target is not None:
        raise ValueError("decoder target and ranks follow the deployment")
    return _decoder(
        model.m,
        model.layout,
        hw,
        sequence_length,
        decode_tokens,
        sequence_length if chunk is None else chunk,
        "metal" if model.metal else "cpu",
        predictor,
    )


def for_recipe(plan, hardware, predictor=None):
    """Estimate an unbuilt candidate with the same lowering used for execution."""
    c = plan.config
    hw = _profile(hardware)
    if c["kind"] == "matrix":
        if predictor is not None:
            raise ValueError("predictors require a decoder")
        from morpharc_debug import load as load_model
        from .pipeline import Pipeline

        graph = Pipeline().run(load_model(c["source"]).graph, c["matrix"]["passes"])
        return _matrix(graph, hw, c["matrix"]["workers"], c["target"])
    src = Path(c["source"])
    if (src / "manifest.json").exists():
        cfg = json.loads((src / "manifest.json").read_text())["config"]
    else:
        cfg = json.loads((src / "config.json").read_text())
    d = c["decoder"]
    return _decoder(
        Model.parse(cfg),
        Layout(**plan.execution["layout"]),
        hw,
        len(d["ids"]),
        d["tokens"],
        d["chunk"],
        c["target"],
        predictor,
    )


def from_run(path, hardware, predictor=None):
    """Reconstruct the workload from a finished experiment without its weights."""
    from morpharc_experiments.runner import read_run

    folder, r = read_run(path)
    if r["state"] != "passed":
        raise ValueError("expected a successful experiment")
    hw = _profile(hardware)
    c = r["config"]
    if c["kind"] == "matrix":
        if predictor is not None:
            raise ValueError("predictors require a decoder")
        g = Graph(json.loads((folder / "optimized.json").read_text()))
        return _matrix(g, hw, c["matrix"]["workers"], c["target"])
    spec = json.loads((folder / "deployment.json").read_text())
    d = c["decoder"]
    if spec["layout"] != r["execution"]["layout"] or spec["target"] != c["target"]:
        raise ValueError("deployment differs from recorded execution")
    if len(r["metrics"]["output_ids"]) != d["tokens"]:
        raise ValueError("early stop changes the calibration workload")
    return _decoder(
        Model.parse(spec["config"]),
        Layout(**spec["layout"]),
        hw,
        len(d["ids"]),
        d["tokens"],
        d["chunk"],
        c["target"],
        predictor,
    )


def calibrate(hardware, runs):
    """Fit median observed/analytical ratios for each matching workload family."""
    from morpharc_experiments.runner import read_run

    hw = _profile(hardware)
    groups = {}
    seen = set()
    for path in runs:
        folder, record = read_run(path)
        if record["id"] in seen:
            raise ValueError("duplicate calibration run")
        seen.add(record["id"])
        report = from_run(folder, hw)
        metrics = record["metrics"]
        measured = {"matrix": metrics.get("median_us")}
        if "prefill" in report.phases:
            if any(
                len(sample) != report.scope["tokens"]
                for sample in metrics["samples_ms"]
            ):
                raise ValueError("incomplete calibration sequence")
            measured = {"prefill": metrics["ttft_ms"] * 1000}
            if "decode" in report.phases:
                if not positive(metrics.get("decode_tokens_s")):
                    raise ValueError("invalid decode measurement")
                measured["decode"] = 1e6 / metrics["decode_tokens_s"]
        host = {
            k: record["host"].get(k)
            for k in ("cpu", "machine", "platform", "mlx", "compiler_sha256")
        }
        group = groups.setdefault(
            report.key, dict(scope=report.scope, host=host, runs=[], ratios={})
        )
        if group["host"] != host:
            raise ValueError("incompatible calibration hosts or builds")
        group["runs"].append(record["id"])
        for phase, value in measured.items():
            if not positive(value):
                raise ValueError("invalid timing sample")
            group["ratios"].setdefault(phase, []).append(
                value / report.phases[phase]["latency_us"]
            )
    if not groups:
        raise ValueError("at least one calibration run is required")
    for group in groups.values():
        group["scales"] = {k: median(v) for k, v in group.pop("ratios").items()}
    return replace(hw, calibration={**hw.calibration, **groups})
