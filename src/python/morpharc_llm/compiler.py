"""Produce a portable, versioned plan and packed per-rank safetensors."""

from dataclasses import asdict
import hashlib, json, shutil, tempfile
from pathlib import Path
from .ir import Layout, Model, lower
from .checkpoint import Checkpoint


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def plan(root, layout, edits=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    generation = Path(root) / "generation_config.json"
    if cfg["model_type"] in ("qwen2", "qwen3") and generation.is_file():
        eos = json.loads(generation.read_text()).get("eos_token_id")
        if eos is not None:
            cfg["generation_eos"] = eos if isinstance(eos, list) else [eos]
    if edits is not None:
        allowed = {"rms_norm_eps", "rope_theta", "eos_token_id", "swiglu"}
        if not isinstance(edits, dict) or set(edits) - allowed:
            raise ValueError("unsupported decoder edit")
        for k, v in edits.items():
            if k == "swiglu":
                if v not in ("compiled", "explicit"):
                    raise ValueError("unsupported SwiGLU implementation")
                cfg["morpharc_swiglu"] = v
            else:
                if k == "eos_token_id":
                    cfg.pop("generation_eos", None)
                elif type(v) not in (int, float):
                    raise ValueError("expected numeric attribute")
                cfg[k] = v
    m = Model.parse(cfg)
    layout.verify(m)
    return dict(
        version=1 if m.family == "llama" else 2,
        config=cfg,
        layout=asdict(layout),
        programs=[lower(m, layout, r).export() for r in range(layout.world)],
    )


def pack(source, output, layout, budget=None, target="metal", edits=None):
    if target not in ("cpu", "metal") or (
        target == "cpu" and (layout.world != 1 or layout.precision != "fp32")
    ):
        raise ValueError("native CPU requires --precision fp32 and one rank")

    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    spec = plan(source, layout, edits)
    if target == "cpu" and "morpharc_swiglu" in spec["config"]:
        raise ValueError("SwiGLU implementation selection requires Metal")
    ckpt = Checkpoint(source)
    for prog in spec["programs"]:
        if budget and prog["weight_bytes"] + prog["kv_bytes"] > budget:
            raise MemoryError("rank exceeds persistent memory budget")
        for parts in prog["weights"].values():
            for part in parts:
                if part["source"] not in ckpt.entries:
                    raise ValueError("missing checkpoint tensor: " + part["source"])
                if ckpt.entries[part["source"]][2] != part["shape"]:
                    raise ValueError("checkpoint shape mismatch: " + part["source"])
    spec["target"] = target

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        hashes = {}
        if target == "cpu":
            from .native import compile_cpu

            m = Model.parse(spec["config"])
            compile_cpu(folder, m, layout, lower(m, layout, 0), ckpt)
            hashes = {
                name: digest(folder / name) for name in ("decoder.so", "weights.bin")
            }
        else:
            from . import backend

            for rank in range(layout.world):
                path = folder / f"rank-{rank}.safetensors"
                prog = lower(Model.parse(spec["config"]), layout, rank)
                backend.pack_rank(prog, layout, ckpt, path)
                hashes[path.name] = digest(path)
        if (source / "tokenizer.json").is_file():
            shutil.copyfile(source / "tokenizer.json", folder / "tokenizer.json")
            hashes["tokenizer.json"] = digest(folder / "tokenizer.json")
        spec["files"] = hashes
        (folder / "manifest.json").write_text(json.dumps(spec, indent=2))
        folder.rename(output)


def read_plan(folder):
    spec = json.loads((Path(folder) / "manifest.json").read_text())
    m = Model.parse(spec["config"])
    layout = Layout(**spec["layout"])
    layout.verify(m)
    if (
        spec["version"] != (1 if m.family == "llama" else 2)
        or len(spec["programs"]) != layout.world
    ):
        raise ValueError("incompatible artifact")
    for r, program in enumerate(spec["programs"]):
        if program != json.loads(json.dumps(lower(m, layout, r).export())):
            raise ValueError(f"invalid program for rank {r}")
    if "links" in spec:
        from morpharc import native_core
        from .ir import decoder_config

        d = decoder_config(m, layout)
        if spec["links"] != native_core().link(d, native_core().partition(d)):
            raise ValueError("invalid communication plan")
    return spec, m, layout
