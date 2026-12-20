"""Partition dense decoders, compile independent rank bundles and stream resharding."""

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np

from morpharc import native_core
from morpharc_compiler.artifacts import _publish, _store, _key
from .checkpoint import Checkpoint
from .compiler import digest, plan, read_plan
from .ir import Layout, Model, decoder_config, lower


def _metadata(source):
    if (source / "manifest.json").exists():
        spec, m, l = read_plan(source)
        if spec["target"] != "metal" or l.precision not in ("fp16", "fp32"):
            raise ValueError("expected a dense FP16 or FP32 Metal deployment")
        return spec["config"], m, l, spec["files"], None
    spec = plan(source, Layout(capacity=1))
    cfg = spec["config"]
    ckpt = Checkpoint(source)
    for group in spec["programs"][0]["weights"].values():
        for item in group:
            name = item["source"]
            if name not in ckpt.entries or ckpt.entries[name][2] != item["shape"]:
                raise ValueError("missing or incompatible tensor " + name)
    if cfg.get("tie_word_embeddings") and "lm_head.weight" in ckpt.entries:
        for first in range(0, cfg["vocab_size"], 1024):
            rows = slice(first, first + 1024)
            if not np.array_equal(
                ckpt.read("lm_head.weight", rows=rows),
                ckpt.read("model.embed_tokens.weight", rows=rows),
            ):
                raise ValueError("conflicting tied embeddings")
    files = {p: digest(p) for p in {entry[0] for entry in ckpt.entries.values()}}
    identity = {
        name: [files[p], offset, shape, dt]
        for name, (p, offset, shape, _, dt) in ckpt.entries.items()
    }
    return cfg, Model.parse(cfg), None, dict(checkpoint=_key(identity)), ckpt


def _contract(source, *, tp=1, pp=None, cuts=(), capacity=None, precision=None):
    cfg, m, prev, files, ckpt = _metadata(source)
    if precision is None:
        precision = prev.precision if prev else "fp16"
    if precision not in ("fp16", "fp32") or (prev and prev.precision != precision):
        raise ValueError("resharding preserves FP16 or FP32 deployment precision")
    cuts = tuple(cuts)
    if pp is None:
        pp = len(cuts) + 1
    if capacity is None:
        capacity = prev.capacity if prev else min(1024, m.context)
    layout = Layout(tp, pp, capacity, precision, cuts=cuts)
    d = decoder_config(m, layout)
    tokenizer = source / "tokenizer.json"
    token_hash = digest(tokenizer) if tokenizer.is_file() else None
    if prev and token_hash != files.get("tokenizer.json"):
        raise ValueError("tokenizer integrity failure")
    contract = dict(
        version=1,
        config=cfg,
        layout=asdict(layout),
        source=_key(files),
        tokenizer=token_hash,
    )
    return contract, m, layout, prev, files, ckpt, d


def partition(source, output, **options):
    """Write a portable plan. Cuts are the first layer indices of the next stages."""
    contract, _, _, _, _, _, d = _contract(Path(source), **options)
    ports = native_core().partition(d)
    edges = native_core().link(d, ports)
    with _publish(output) as folder:
        _store(folder / "plan.json", dict(contract=contract, ports=ports, links=edges))
    return Path(output)


def _shapes(config, rank):
    shapes = {}
    for key, h, w in native_core().storage_shapes(config, rank):
        if key in shapes:
            shapes[key][0] += h
        else:
            shapes[key] = [h, w] if w else [h]
    return shapes


def _itemsize(config):
    # Decoder dimensions follow arc::Decoder, ending in bytes and INT4 bounds.
    return config[0][-3]


def _header(config, rank):
    dtype = "F16" if _itemsize(config) == 2 else "F32"
    offset = 0
    header = {"__metadata__": {"format": "pt"}}
    for key, shape in _shapes(config, rank).items():
        end = offset + math.prod(shape) * _itemsize(config)
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header, separators=(",", ":"))
    return raw + " " * (-len(raw) % 8)


def _locations(folder, d, rank, checksum):
    name = f"rank-{rank}.safetensors"
    if digest(folder / name) != checksum:
        raise ValueError(f"rank {rank} weight integrity failure")
    entries = Checkpoint(folder, filename=name).entries
    expected = _shapes(d, rank)
    if set(entries) != set(expected):
        raise ValueError("incomplete weight set")
    result = []
    for key, (path, offset, shape, _, dtype) in entries.items():
        if list(shape) != expected[key] or dtype != (
            "F16" if _itemsize(d) == 2 else "F32"
        ):
            raise ValueError("incompatible packed tensor " + key)
        result.append((key, str(path), offset, math.prod(shape) * _itemsize(d)))
    return result


def _sources(root, model, layout, files):
    config = decoder_config(model, layout)
    return config, [
        _locations(root, config, r, files[f"rank-{r}.safetensors"])
        for r in range(layout.world)
    ]


def _check_space(folder, required):
    free = shutil.disk_usage(folder).free
    if required > free:
        raise OSError(
            f"insufficient disk space for weights: need {required} bytes, have {free}"
        )


def _write_rank(path, source, ckpt, config, rank, program):
    header = _header(config, rank)
    _check_space(path.parent, 8 + len(header) + program.weight_bytes)
    if ckpt is not None:
        # The lowered slice order is the on-disk order, including fused projections.
        with path.open("xb") as out:
            out.write(struct.pack("<Q", len(header)))
            out.write(header.encode())
            for slices in program.weights.values():
                for part in slices:
                    rows = part.end - part.start if part.axis == 0 else part.shape[0]
                    width = math.prod(part.shape[1:])
                    stripe = max(1, (1 << 20) // width)
                    for first in range(0, rows, stripe):
                        values = ckpt.read(
                            part.source, part, rows=slice(first, first + stripe)
                        )
                        values.astype(
                            "<f2" if _itemsize(config) == 2 else "<f4", copy=False
                        ).tofile(out)
            if out.tell() != 8 + len(header) + program.weight_bytes:
                raise ValueError("unexpected packed size")
    else:
        old, locations = source
        native_core().redistribute(old, config, rank, locations, header, str(path))


def _compile(root, output, rank, contract, model, layout, config, ckpt, source, port):
    program = lower(model, layout, rank)
    with _publish(output) as folder:
        name = f"rank-{rank}.safetensors"
        _write_rank(folder / name, source, ckpt, config, rank, program)
        if contract["tokenizer"]:
            shutil.copyfile(root / "tokenizer.json", folder / "tokenizer.json")
        _store(
            folder / "part.json",
            dict(
                contract=contract,
                port=port,
                program=program.export(),
                checksum=digest(folder / name),
            ),
        )


def compile_part(source, plan_dir, rank, output):
    """Compile one rank using only its requested plan and source checkpoint."""
    root = Path(source)
    spec = json.loads((Path(plan_dir) / "plan.json").read_text())
    layout = Layout(**spec["contract"]["layout"])
    contract, m, l, prev, files, ckpt, d = _contract(
        root,
        tp=layout.tp,
        pp=layout.pp,
        cuts=layout.cuts,
        capacity=layout.capacity,
        precision=layout.precision,
    )
    if _key(contract) != _key(spec["contract"]):
        raise ValueError("source does not match partition plan")
    if type(rank) != int or not 0 <= rank < l.world:
        raise ValueError("rank out of range")
    if (
        native_core().link(d, spec["ports"]) != spec["links"]
        or spec["ports"][rank][0] != rank
    ):
        raise ValueError("invalid partition plan")
    packed = _sources(root, m, prev, files) if prev else None
    _compile(root, output, rank, contract, m, l, d, ckpt, packed, spec["ports"][rank])
    return Path(output)


def _load_part(folder):
    record = json.loads((folder / "part.json").read_text())
    contract = record["contract"]
    if contract["version"] != 1:
        raise ValueError("unsupported part version")
    model = Model.parse(contract["config"])
    layout = Layout(**contract["layout"])
    config = decoder_config(model, layout)
    rank = record["port"][0]
    program = lower(model, layout, rank)
    if (
        _key(record["program"]) != _key(program.export())
        or record["port"] != native_core().partition(config)[rank]
    ):
        raise ValueError("altered rank interface or program")
    _locations(folder, config, rank, record["checksum"])
    if (
        contract["tokenizer"]
        and digest(folder / "tokenizer.json") != contract["tokenizer"]
    ):
        raise ValueError("incompatible tokenizer")
    return record, model, layout


def link(parts, output):
    """Check arbitrary input order and publish a normal executable rank bundle."""
    paths = list(map(Path, parts))
    if not paths:
        raise ValueError("no subgraphs to link")
    items = [_load_part(folder) for folder in paths]
    first, m, l = items[0]
    contract = first["contract"]
    if any(r["contract"] != contract for r, _, _ in items):
        raise ValueError("mixed source or layout")
    edges = native_core().link(decoder_config(m, l), [r["port"] for r, _, _ in items])
    files = {}
    programs = [None] * l.world
    with _publish(output) as folder:
        for root, (record, _, _) in zip(paths, items):
            rank = record["port"][0]
            programs[rank] = record["program"]
            name = f"rank-{rank}.safetensors"
            try:
                os.link(root / name, folder / name)
            except OSError:
                shutil.copyfile(root / name, folder / name)
            files[name] = record["checksum"]
        if contract["tokenizer"]:
            shutil.copyfile(paths[0] / "tokenizer.json", folder / "tokenizer.json")
            files["tokenizer.json"] = contract["tokenizer"]
        _store(
            folder / "manifest.json",
            dict(
                version=1 if m.family == "llama" else 2,
                config=contract["config"],
                layout=contract["layout"],
                programs=programs,
                target="metal",
                files=files,
                links=edges,
                partition_id=_key(contract),
            ),
        )
        read_plan(folder)
    return Path(output)


def reshard(source, output, **options):
    """Stream an existing deployment or HF checkpoint into another rank layout."""
    root = Path(source)
    contract, m, l, prev, files, ckpt, d = _contract(root, **options)
    packed = _sources(root, m, prev, files) if prev else None
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        parts = []
        for rank, port in enumerate(native_core().partition(d)):
            folder = Path(tmp) / str(rank)
            _compile(root, folder, rank, contract, m, l, d, ckpt, packed, port)
            parts.append(folder)
        return link(parts, target)


def merge(source, output):
    """Unfuse packed tensors and write a dense Hugging Face checkpoint."""
    root = Path(source)
    cfg, m, l, files, _ = _metadata(root)
    if not l:
        raise ValueError("merge requires a deployed checkpoint")
    old, locations = _sources(root, m, l, files)
    target = decoder_config(m, Layout(capacity=l.capacity, precision=l.precision))
    with _publish(output) as folder:
        path = folder / "model.safetensors"
        header = _header(target, -1)
        size = sum(
            math.prod(shape) for shape in _shapes(target, -1).values()
        ) * _itemsize(target)
        _check_space(folder, 8 + len(header) + size)
        native_core().redistribute(old, target, -1, locations, header, str(path))
        Checkpoint(folder)
        cfg = dict(cfg)
        dtype = "float16" if l.precision == "fp16" else "float32"
        cfg.update(torch_dtype=dtype, dtype=dtype)
        if "generation_eos" in cfg:
            _store(
                folder / "generation_config.json",
                dict(eos_token_id=cfg.pop("generation_eos")),
            )
        _store(folder / "config.json", cfg)
        if "tokenizer.json" in files:
            if digest(root / "tokenizer.json") != files["tokenizer.json"]:
                raise ValueError("tokenizer integrity failure")
            shutil.copyfile(root / "tokenizer.json", folder / "tokenizer.json")
    return Path(output)


def run_part(folder, inputs):
    """Run one isolated PP stage on a fresh prefix. Inputs are IDs or a hidden matrix."""
    from .backend import Session

    return Session.isolated(Path(folder)).run_stage(inputs)
