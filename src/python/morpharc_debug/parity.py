"""External framework comparisons in logical graph order and per rank."""

from dataclasses import asdict, dataclass
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

from .compare import metrics
from .interpreter import stats, tokens
from .metal import trace_metal
from .recorder import SHARDED
from .graph import load
from .viewer import write_report, add_topology


def read_reference(path, ids, vocab):
    with np.load(path, allow_pickle=False) as f:
        if (
            f["version"].item() != 1
            or f["input_ids"].dtype.kind not in "iu"
            or not np.array_equal(f["input_ids"], ids)
        ):
            raise ValueError("reference version or token mismatch")
        if f["logits"].shape != (vocab,):
            raise ValueError("reference vocabulary mismatch")
        ref = {k: f[k] for k in f.files if k != "version"}
    if "all_logits" in ref:
        if ref["all_logits"].shape != (len(ids), vocab) or not np.array_equal(
            ref["all_logits"][-1], ref["logits"]
        ):
            raise ValueError("invalid reference positions")
    for name, x in ref.items():
        if name not in ("framework", "input_ids") and (
            x.dtype.kind != "f" or not np.isfinite(x).all()
        ):
            raise ValueError("invalid reference tensor " + name)
    return ref


def torch_reference(source, ids, path, python=sys.executable):
    script = Path(__file__).with_name("torch_reference.py")
    subprocess.run(
        [
            str(python),
            str(script),
            str(Path(source).resolve()),
            json.dumps(ids),
            str(path),
        ],
        check=True,
        timeout=600,
        stdout=sys.stderr,
    )


def distance(x, y, k=0):
    d = metrics(x, y, k)
    if not d["finite"]:
        return d
    err = np.abs(x.astype("d") - y)
    i = int(err.argmax())
    d.update(
        mean_abs=float(err.mean()),
        index=[int(j) for j in np.unravel_index(i, x.shape)],
        reference=float(x.flat[i]),
        actual=float(y.flat[i]),
    )
    if k:
        a, b = [v.astype("d") for v in (x, y)]

        def log_softmax(z):
            z = z - z.max()
            return z - np.log(np.exp(z).sum())

        p, q = log_softmax(a), log_softmax(b)
        d.update(
            kl=max(0.0, float(np.dot(np.exp(p), p - q))),
            reference_ids=np.argsort(-a, kind="stable")[:k].tolist(),
            actual_ids=np.argsort(-b, kind="stable")[:k].tolist(),
        )
    return d


def match(reference, values, *, lane=None, tp=1):
    rows = {}
    for name, x in values.items():
        original = "logits" if name == "logits.shard" else name
        if original not in reference:
            continue
        a = reference[original]
        if name == "final_norm" and x.shape[0] == 1:
            a = a[-1:]
        if lane is not None and (
            name.split(".")[-1] in SHARDED or name == "logits.shard"
        ):
            a = np.split(a, tp, axis=-1)[lane]
        rows[name] = distance(a, x)
    return rows


def first(metrics, limit):
    return next(
        (k for k, v in metrics.items() if not v["finite"] or v["relative_l2"] > limit),
        None,
    )


def observations(values):
    return [dict(name=k, **stats(x)) for k, x in values.items()]


@dataclass
class Parity:
    model: object
    reference: dict
    values: dict
    trace: object
    summary: dict
    nodes: dict

    @property
    def passed(self):
        return self.summary["passed"]

    def visualize(self, path):
        model = self.model
        s = self.summary
        graph = model.nodes(len(self.reference["input_ids"]))

        def view(nodes, values, rows, timing=None):
            info = dict(
                output=s["output"],
                first_difference=first(rows, s["node_limit"]),
                passed=s["passed"],
                compared=len(rows),
                limit=s["node_limit"],
                metrics=rows,
            )
            return dict(
                nodes=nodes,
                before=timing or observations(values),
                after=[],
                changes={},
                comparisons={"Framework parity": info},
            )

        nodes = [asdict(n) for n in graph]
        for n in nodes:
            if n["name"] in self.values:
                x = self.values[n["name"]]
                n.update(dtype=str(x.dtype), shape=x.shape)
        data = view(nodes, self.values, self.nodes)
        data.update(name=model.name, parity=s, ranks=[])
        if self.trace:
            for r in self.trace.ranks:
                valid = {
                    k: v
                    for k, v in r.tensors.items()
                    if k != "logits.shard" or r.stage == model.layout.pp - 1
                }
                rows = match(self.reference, valid, lane=r.lane, tp=model.layout.tp)
                timing = [step.trace() for step in r.steps()]
                local = view(r.rows, r.tensors, rows, timing)
                local.update(rank=r.rank, lane=r.lane, stage=r.stage, events=r.events())
                data["ranks"].append(local)
            add_topology(data, model)
        return write_report(data, path)


def parity(
    model,
    ids,
    *,
    source=None,
    reference=None,
    python=sys.executable,
    limit=None,
    node_limit=None,
    strict_nodes=False,
    capture=None,
    topk=5
):
    if isinstance(model, (str, Path)):
        model = load(model)
    if not model.decoder or (source is None) == (reference is None):
        raise ValueError(
            "provide a decoder and exactly one framework checkpoint or reference archive"
        )
    ids = tokens(model, ids).tolist()
    if limit is None:
        limit = 0.001 if model.layout.precision == "fp32" else 0.02
    if node_limit is None:
        node_limit = limit
    if (
        not all(np.isfinite(v) and v >= 0 for v in (limit, node_limit))
        or not 1 <= topk <= model.m.vocab
    ):
        raise ValueError("invalid threshold or top-k")
    if (
        len(ids)
        * (model.m.vocab + model.m.layers * (12 * model.m.hidden + 3 * model.m.ffn))
        * 4
        > 512 * 2**20
    ):
        raise MemoryError("use a shorter parity prefix")
    if source is not None:
        config = json.loads((Path(source) / "config.json").read_text())
        if (
            config["model_type"],
            config["hidden_size"],
            config["num_hidden_layers"],
            config["vocab_size"],
        ) != (model.m.family, model.m.hidden, model.m.layers, model.m.vocab):
            raise ValueError("reference architecture differs from bundle")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "torch.npz"
            torch_reference(source, ids, path, python)
            ref = read_reference(path, ids, model.m.vocab)
    else:
        ref = read_reference(reference, ids, model.m.vocab)
    framework = str(ref.pop("framework", "External NPZ"))
    trace = None
    cached = None
    if model.metal:
        trace = trace_metal(model, ids, cached=True, capture=capture)
        values = trace.tensors
        cached = trace.cached
    else:
        if capture is not None:
            raise ValueError("rank replay requires Metal")
        values = model.compile().run(ids, capture_intermediates=True).tensors
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError("nonfinite deployed tensor")
    if cached is not None and not np.isfinite(cached).all():
        raise ValueError("nonfinite cached logits")
    rows = match(ref, values)
    output = distance(ref["logits"], values["logits"], topk)
    positions = []
    if cached is not None:
        for i, y in enumerate(cached):
            if "all_logits" in ref or i == len(ids) - 1:
                x = ref["all_logits"][i] if "all_logits" in ref else ref["logits"]
                positions.append(dict(position=i, **distance(x, y, topk)))
    if model.metal and not positions:
        raise ValueError("capture requires --cached for parity")
    names = [n.name for n in model.nodes(len(ids))]
    missing = [k for k in names if k not in rows]
    rows = {k: rows[k] for k in names if k in rows}
    divergent = first(rows, node_limit)
    worst = sorted(
        rows, key=lambda k: rows[k].get("relative_l2", np.inf), reverse=True
    )[:5]
    passed = all(
        d["finite"] and d["relative_l2"] <= limit and d["top1"]
        for d in [output, *positions]
    )
    if strict_nodes and (divergent or set(rows) <= {"input_ids", "logits"}):
        passed = False
    s = dict(
        framework=framework,
        target="Metal" if model.metal else "CPU",
        precision=model.layout.precision,
        tp=model.layout.tp,
        pp=model.layout.pp,
        limit=limit,
        node_limit=node_limit,
        strict_nodes=strict_nodes,
        output=output,
        positions=positions,
        passed=passed,
        compared=len(rows),
        unpaired=len(missing),
        first_difference=divergent,
        above_limit=sum(
            not v["finite"] or v["relative_l2"] > node_limit for v in rows.values()
        ),
        worst=[dict(name=k, **rows[k]) for k in worst],
        ranks=(
            [
                dict(
                    rank=r.rank,
                    stage=r.stage,
                    lane=r.lane,
                    nodes=len(r.rows),
                    communication=len(r.events()),
                    logical_bytes=sum(e["attrs"]["bytes"] for e in r.events()),
                )
                for r in trace.ranks
            ]
            if trace
            else []
        ),
    )
    return Parity(model, ref, values, trace, s, rows)
