"""Offline, single-file graph reports. Only metadata and statistics are embedded."""

from dataclasses import asdict
import json
from pathlib import Path


def visualize(
    model,
    path,
    *,
    length=1,
    edited=None,
    reference=None,
    modified=None,
    mutation=None,
    native=None,
    edited_native=None
):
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
    return write_report(data, path)


def write_report(data, path):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("viewer.html").read_text()
    script = (
        Path(__file__).with_name("parity_view.js").read_text()
        if "parity" in data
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
