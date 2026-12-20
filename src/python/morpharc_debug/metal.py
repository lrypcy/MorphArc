"""Collect rank-local graphs without moving activations through the model ring."""

import json, os, signal, subprocess, sys, tempfile
from pathlib import Path
from dataclasses import dataclass
import numpy as np

from morpharc_llm.compiler import digest
from .recorder import COMM, SHARDED
from .graph import Node
from .interpreter import Step, Result, tokens


@dataclass
class Rank:
    rank: int
    stage: int
    lane: int
    rows: list
    tensors: dict

    def steps(self):
        for row in self.rows:
            node = Node(**{k: row[k] for k in Node.__annotations__})
            yield Step(node, self.tensors[node.name], row["us"])

    def events(self):
        return [r for r in self.rows if r["op"] in COMM]


def validate_links(ranks, layout):
    if [r.rank for r in ranks] != list(range(layout.world)):
        raise ValueError("missing or unordered ranks")
    if layout.tp == 1:
        for i, r in enumerate(ranks):
            expected = (["recv"] if i else []) + (
                ["send"] if i + 1 < len(ranks) else []
            )
            if [e["op"] for e in r.events()] != expected:
                raise ValueError("invalid pipeline order")
            if i:
                prev = ranks[i - 1]
                if (
                    prev.events()[-1]["attrs"]["peer"] != i
                    or r.events()[0]["attrs"]["peer"] != i - 1
                    or not np.array_equal(prev.tensors["send"], r.tensors["recv"])
                ):
                    raise ValueError("pipeline transfer mismatch")
        return
    streams = [r.events() for r in ranks]
    if len(set(map(len, streams))) != 1 or not streams[0]:
        raise ValueError("missing collective")
    for group in zip(*streams):
        event = group[0]
        op = event["op"]
        key = event["name"]
        if op not in ("reduce", "gather", "gather_tail") or any(
            any(
                row[k] != event[k]
                for k in ("op", "name", "layer", "shape", "dtype", "attrs")
            )
            for row in group
        ):
            raise ValueError("collective order mismatch")
        parts = [r.tensors[e["inputs"][0]] for r, e in zip(ranks, group)]
        result = ranks[0].tensors[key]
        if any(not np.array_equal(result, r.tensors[key]) for r in ranks[1:]):
            raise ValueError(f"rank disagreement at {key}")
        if op == "reduce":
            # Allow rounding across different ring reduction orders.
            bound = (
                np.finfo(result.dtype).eps
                * len(parts)
                * sum(abs(x.astype("d")) for x in parts)
            )
            if np.any(
                abs(result.astype("d") - sum(x.astype("d") for x in parts)) > bound
            ):
                raise ValueError(f"invalid sum at {key}")
        elif not np.array_equal(result, np.concatenate(parts[-layout.tp :])):
            raise ValueError("gathered vocabulary mismatch")


def align(model, ranks, length):
    layout = model.layout
    validate_links(ranks, layout)
    result = {}
    for n in model.nodes(length):
        if n.layer is None:
            stage = 0 if n.name in ("embedding", "input_ids") else layout.pp - 1
        else:
            stage = next(
                i for i, b in enumerate(layout.bounds(model.m)[1:]) if n.layer < b
            )
        lanes = ranks[stage * layout.tp : (stage + 1) * layout.tp]
        if n.name.split(".")[-1] in ("activation", "scores", "probabilities"):
            continue
        values = [r.tensors[n.name] for r in lanes]
        if n.name.split(".")[-1] in SHARDED:
            value = np.concatenate(values, axis=-1)
        else:
            value = values[0]
            if any(not np.array_equal(value, v) for v in values[1:]):
                raise ValueError("replica mismatch at " + n.name)
        if value.shape != n.shape or value.dtype != np.dtype(n.dtype):
            raise ValueError("unexpected shape at " + n.name)
        result[n.name] = value
    return result


@dataclass
class MetalTrace:
    ranks: list
    tensors: dict
    cached: np.ndarray | None

    @property
    def output(self):
        return self.tensors["logits"]

    def steps(self, rank=0):
        if not 0 <= rank < len(self.ranks):
            raise ValueError("invalid rank")
        return self.ranks[rank].steps()

    def run(self, inputs, capture_intermediates=False, trace=False):
        if not np.array_equal(self.tensors["input_ids"], inputs):
            raise ValueError("different input IDs")
        duration = max(r.rows[-1]["start_us"] + r.rows[-1]["us"] for r in self.ranks)
        rows = (
            [s.trace() | dict(rank=r.rank) for r in self.ranks for s in r.steps()]
            if trace
            else []
        )
        return Result(
            self.output,
            self.tensors if capture_intermediates else {},
            rows,
            duration / 1000,
        )


def read_capture(model, ids, folder):
    folder = Path(folder)
    layout = model.layout
    expected = {f"rank-{i}.npz" for i in range(layout.world)}
    if {p.name for p in folder.glob("rank-*.npz")} != expected:
        raise ValueError("incomplete rank capture")
    ranks = []
    cached = None
    signature = digest(model.path / "manifest.json")
    for rank in range(layout.world):
        with np.load(folder / f"rank-{rank}.npz", allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            stage, lane = divmod(rank, layout.tp)
            if (
                meta["manifest"],
                meta["ids"],
                meta["rank"],
                meta["stage"],
                meta["lane"],
            ) != (signature, ids, rank, stage, lane):
                raise ValueError("rank capture does not match this request")
            rows = meta["rows"]
            values = {}
            for row in rows:
                k = row["name"]
                x = f[k]
                if (
                    k in values
                    or not set(row["inputs"]) <= values.keys()
                    or list(x.shape) != row["shape"]
                    or str(x.dtype) != row["dtype"]
                    or not np.isfinite(x).all()
                ):
                    raise ValueError(f"invalid rank {rank} observation at {k}")
                values[k] = x
            if "cached" in f:
                if rank != (layout.pp - 1) * layout.tp or f["cached"].shape != (
                    len(ids),
                    model.m.vocab,
                ):
                    raise ValueError("invalid cached logits")
                cached = f["cached"]
            r = Rank(rank, stage, lane, rows, values)
            expected_ops = [
                (op["code"], op["layer"])
                for op in model.programs[rank]["ops"]
                if op["code"] in COMM
            ]
            if [(e["op"], e["layer"]) for e in r.events()] != expected_ops:
                raise ValueError("communication differs from plan")
            ranks.append(r)
    values = align(model, ranks, len(ids))
    if not np.array_equal(values["input_ids"], ids):
        raise ValueError("capture token mismatch")
    return MetalTrace(ranks, values, cached)


def trace_metal(model, ids, *, cached=False, capture=None, timeout=300):
    if not model.metal:
        raise ValueError("expected Metal decoder")
    ids = tokens(model, ids).tolist()
    if capture is not None:
        return read_capture(model, ids, capture)
    if (
        len(ids)
        * (model.m.vocab + model.m.layers * (12 * model.m.hidden + 3 * model.m.ffn))
        * 4
        > 512 * 2**20
    ):
        raise MemoryError("use a shorter debug prefix")
    world = model.layout.world
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable,
            "-m",
            "morpharc_debug.capture",
            str(model.path),
            json.dumps(ids, separators=(",", ":")),
            tmp,
        ]
        if cached:
            cmd.append("--cached")
        if world > 1:
            cmd = [
                "mlx.launch",
                "--backend",
                "ring",
                "-n",
                str(world),
                "--python",
                sys.executable,
                "--",
                "python3",
                *cmd[1:],
            ]
        with subprocess.Popen(
            cmd,
            cwd=root,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
            if proc.returncode or "Traceback" in stderr or "exited with code" in stderr:
                raise RuntimeError((stdout + stderr)[-2500:])
        result = read_capture(model, ids, tmp)
        if cached and result.cached is None:
            raise ValueError("missing cached outputs")
        return result
