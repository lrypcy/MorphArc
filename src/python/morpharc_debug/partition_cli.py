"""Subcommands shared by the MorphArc graph CLI and the Python deployment API."""

from pathlib import Path
import numpy as np
from morpharc_compiler import partition as api


def register(commands):
    for name in ("partition", "reshard"):
        cmd = commands.add_parser(
            name,
            help=(
                "plan subgraphs"
                if name == "partition"
                else "repack a checkpoint with a new rank layout"
            ),
        )
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--tp", type=int, default=1)
        cmd.add_argument("--pp", type=int)
        cmd.add_argument(
            "--cuts", type=lambda value: tuple(map(int, value.split(","))), default=()
        )
        cmd.add_argument("--capacity", type=int)
        cmd.add_argument("--precision", choices=("fp16", "fp32"))
        cmd.add_argument("--out", type=Path, required=True)
        cmd.set_defaults(operation=layout_action)
    cmd = commands.add_parser("compile-part", help="compile one deployable rank")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("--plan", type=Path, required=True)
    cmd.add_argument("--rank", type=int, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.set_defaults(
        operation=lambda a: api.compile_part(a.source, a.plan, a.rank, a.out)
    )
    cmd = commands.add_parser(
        "link", help="link rank artifacts into an executable deployment"
    )
    cmd.add_argument("parts", type=Path, nargs="+")
    cmd.add_argument("--out", type=Path, required=True)
    cmd.set_defaults(operation=lambda a: api.link(a.parts, a.out))
    cmd = commands.add_parser("merge", help="restore a dense Hugging Face checkpoint")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.set_defaults(operation=lambda a: api.merge(a.source, a.out))
    cmd = commands.add_parser(
        "run-part", help="execute a MARC segment or an isolated Metal PP prefix"
    )
    cmd.add_argument("part", type=Path)
    inputs = cmd.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ids", type=lambda ids: list(map(int, ids.split(","))))
    inputs.add_argument("--inputs", type=Path, nargs="+")
    cmd.add_argument("--out", type=Path, required=True)
    cmd.set_defaults(operation=run_stage)


def layout_action(a):
    return getattr(api, a.command)(
        a.source,
        a.out,
        tp=a.tp,
        pp=a.pp,
        cuts=a.cuts,
        capacity=a.capacity,
        precision=a.precision,
    )


def run_stage(a):
    inputs = a.ids
    if a.inputs:
        inputs = {}
        for path in a.inputs:
            value = np.load(path, allow_pickle=False)
            if isinstance(value, np.ndarray):
                if len(a.inputs) != 1:
                    raise ValueError("expected one hidden matrix or named NPZ inputs")
                inputs = value
            else:
                with value:
                    if inputs.keys() & set(value.files):
                        raise ValueError("duplicate stage input")
                    inputs.update(value)
    value = api.run_part(a.part, inputs)
    with a.out.open("xb") as f:
        if isinstance(value, dict):
            np.savez(f, **value)
        else:
            np.save(f, value)
    return a.out
