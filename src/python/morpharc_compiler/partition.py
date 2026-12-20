"""Unified deployment API for static SSA graphs and dense decoders."""

import json
from pathlib import Path
from morpharc import Graph, native_core
from morpharc_llm import partition as decoder
from morpharc_llm.partition import merge, reshard
from .artifacts import _key, _publish, _store
from .vm import encode, VirtualMachine


def _matrix(source):
    return isinstance(source, Graph) or Path(source).is_file()


def _plan(source, cuts, pp):
    if not isinstance(source, Graph):
        from morpharc_debug import load

        source = load(source).graph
    cuts = list(cuts)
    if pp is not None:
        if (
            type(pp) != int
            or not 1 <= pp <= len(source.nodes)
            or (cuts and len(cuts) + 1 != pp)
        ):
            raise ValueError("invalid stage count")
        if not cuts:
            cuts = [len(source.nodes) * i // pp for i in range(1, pp)]
    inputs, nodes, output, planner = source._args()
    blocks = native_core().split_matrix(*source._args(), cuts)
    signature = dict(inputs=inputs, output=output, planner=planner)
    return dict(
        version=1,
        signature=signature,
        source=_key([signature, nodes]),
        cuts=cuts,
        blocks=blocks,
    )


def partition(source, output, *, tp=1, pp=None, cuts=(), capacity=None, precision=None):
    """Split at decoder layer boundaries or live SSA instruction offsets."""
    if not _matrix(source):
        return decoder.partition(
            source,
            output,
            tp=tp,
            pp=pp,
            cuts=cuts,
            capacity=capacity,
            precision=precision,
        )
    if tp != 1 or capacity is not None or precision not in (None, "fp32"):
        raise ValueError("static graphs require FP32 without TP or KV capacity")
    spec = _plan(source, cuts, pp)
    with _publish(output) as folder:
        _store(folder / "plan.json", spec)
    return Path(output)


def _programs(block):
    # MARC v1 has one result register. Preserve each live-out with its own slice.
    for i, name in enumerate(block["outputs"]):
        graph = Graph(dict(inputs=block["inputs"], nodes=block["nodes"], output=name))
        yield name, f"result-{i}", graph


def compile_part(source, plan_dir, rank, output):
    """Build an independently runnable rank from a plan and its original source."""
    if not _matrix(source):
        return decoder.compile_part(source, plan_dir, rank, output)
    plan = json.loads((Path(plan_dir) / "plan.json").read_text())
    if _key(plan) != _key(_plan(source, plan["cuts"], None)):
        raise ValueError("invalid matrix plan or source")
    blocks = plan.pop("blocks")
    if type(rank) != int or not 0 <= rank < len(blocks):
        raise ValueError("rank out of range")
    block = blocks[rank]
    with _publish(output) as folder:
        _store(folder / "segment.json", dict(plan=plan, rank=rank, block=block))
        for _, name, graph in _programs(block):
            (folder / (name + ".marc")).write_bytes(encode(graph))
            _store(folder / (name + ".json"), graph.schema())
    return Path(output)


def _read(folder):
    record = json.loads((folder / "segment.json").read_text())
    if record["plan"]["version"] != 1 or type(record["rank"]) != int:
        raise ValueError("invalid matrix segment")
    programs = {}
    for output, name, graph in _programs(record["block"]):
        blob = (folder / (name + ".marc")).read_bytes()
        if blob != encode(graph):
            raise ValueError("incompatible segment bytecode")
        programs[output] = blob
    return record, programs


def run_part(folder, inputs):
    """Execute an independent rank with named matrices, token IDs or hidden states."""
    folder = Path(folder)
    if not (folder / "segment.json").exists():
        return decoder.run_part(folder, inputs)
    record, programs = _read(folder)
    keys = record["block"]["inputs"]
    if not isinstance(inputs, dict) or not keys.keys() <= inputs.keys():
        raise ValueError("missing named matrix inputs")
    data = {name: inputs[name] for name in keys}
    return {name: VirtualMachine(blob).run(data)[0] for name, blob in programs.items()}


def link(parts, output):
    """Validate ranks in any order and publish a linked executable."""
    paths = list(map(Path, parts))
    if not any((path / "segment.json").exists() for path in paths):
        return decoder.link(paths, output)
    if not all((path / "segment.json").is_file() for path in paths):
        raise ValueError("cannot mix matrix and decoder ranks")
    items = sorted((_read(path)[0] for path in paths), key=lambda x: x["rank"])
    plan = items[0]["plan"]
    if [r["rank"] for r in items] != list(range(len(plan["cuts"]) + 1)) or any(
        r["plan"] != plan for r in items
    ):
        raise ValueError("incompatible matrix ranks")
    sig = plan["signature"]
    parts = [
        (b["inputs"], b["nodes"], "", sig["planner"], b["outputs"])
        for b in (r["block"] for r in items)
    ]
    nodes = native_core().join_matrix(
        sig["inputs"], [], sig["output"], sig["planner"], parts
    )
    graph = Graph(dict(**sig, nodes=nodes))
    if _key([sig, nodes]) != plan["source"] or _plan(graph, plan["cuts"], None)[
        "blocks"
    ] != [r["block"] for r in items]:
        raise ValueError("source mismatch after linking")
    with _publish(output) as folder:
        _store(folder / "graph.json", graph.schema())
        (folder / "program.marc").write_bytes(encode(graph))
    return Path(output)
