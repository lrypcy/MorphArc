"""Offline, single-file graph reports. Only metadata and statistics are embedded."""

from dataclasses import asdict
import json
from pathlib import Path


def visualize(
    model,
    path,
    *,
    length=1,
    ids=None,
    edited=None,
    reference=None,
    modified=None,
    mutation=None,
    native=None,
    edited_native=None
):
    trace = None
    if ids is not None:
        from .metal import trace_metal

        trace = trace_metal(model, ids)
        length = len(ids)
    nodes = model.nodes(length)
    other = {n.name: n for n in edited.nodes(length)} if edited else {}
    data = dict(
        name=model.name,
        nodes=[asdict(n) for n in nodes],
        changes={
            n.name: asdict(other[n.name])
            for n in nodes
            if n.name in other and other[n.name] != n
        },
        before=reference.trace if reference else [],
        after=modified.trace if modified else [],
        comparisons={},
    )
    if edited and list(other) != [node.name for node in nodes]:
        data["editedNodes"] = [asdict(node) for node in other.values()]
    for key, report in [
        ("Edit", mutation),
        ("Original CPU", native),
        ("Edited CPU", edited_native),
    ]:
        if report:
            data["comparisons"][key] = dict(**report.summary(), metrics=report.nodes)
    if trace:
        data["ranks"] = [
            dict(
                rank=r.rank,
                lane=r.lane,
                stage=r.stage,
                events=r.events(),
                nodes=r.rows,
                before=[step.trace() for step in r.steps()],
                after=[],
                comparisons={},
                changes={},
            )
            for r in trace.ranks
        ]
        add_topology(data, model)
    return write_report(data, path)


def add_topology(data, model):
    data["topology"] = dict(
        tp=model.layout.tp,
        pp=model.layout.pp,
        precision=model.layout.precision,
        family=model.m.family,
        hidden=model.m.hidden,
        capacity=model.layout.capacity,
        layers=model.m.layers,
    )
    for local, program in zip(data["ranks"], model.programs):
        local.update(
            layers=program["layers"],
            weightBytes=program["weight_bytes"],
            kvBytes=program["kv_bytes"],
        )


def write_report(data, path):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("viewer.html").read_text()
    script = (
        Path(__file__).with_name("parity_view.js").read_text()
        if "parity" in data or "topology" in data
        else ""
    )
    template = template.replace("/*PARITY_VIEW*/", script)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix != ".html":
        raise ValueError("report path must end in .html")
    with dest.open("x") as stream:
        stream.write(template.replace("/*MODEL_DATA*/", payload))
    return dest
