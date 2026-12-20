"""Versioned JSON recipes with explicit precedence and per-field provenance."""

from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
import re

from morpharc import SOURCE_DIR
from morpharc_compiler.artifacts import _key
from morpharc_compiler.pipeline import BUILTINS, DEFAULT_PASSES
from morpharc_llm.compiler import read_plan
from morpharc_llm.ir import Layout, Model

EXAMPLES = SOURCE_DIR / "examples" / "experiments"
PRESETS = ("mlp", "qwen25", "qwen3")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _invalid(value):
    raise ValueError(f"invalid JSON number: {value}")


def parse(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value
    ):
        raise ValueError(f"invalid experiment or variant name: {value!r}")
    return value


def _chain(recipe):
    path = (
        EXAMPLES / f"{recipe}.json"
        if str(recipe) in PRESETS
        else Path(recipe).expanduser()
    )
    chain = []
    seen = set()
    while True:
        path = path.resolve()
        if path in seen:
            raise ValueError(f"inheritance cycle at {path}")
        seen.add(path)
        raw = path.read_bytes()
        doc = parse(raw)
        if not isinstance(doc, dict):
            raise ValueError(f"expected a JSON object in {path}")
        chain.append((path, doc, hashlib.sha256(raw).hexdigest()))
        if "extends" not in doc:
            return chain[::-1]
        if not isinstance(doc["extends"], str) or not doc["extends"]:
            raise ValueError("extends must name a parent file")
        path = path.parent / doc["extends"]


def _variants(chain):
    names = []
    for path, doc, _ in chain:
        variants = doc.get("variants", {})
        if not isinstance(variants, dict):
            raise ValueError(f"invalid variants in {path}")
        for key, patch in variants.items():
            if _name(key) == "base" or not isinstance(patch, dict):
                raise ValueError(f"invalid variant: {key}")
            if key not in names:
                names.append(key)
    return names


def variants(recipe):
    return _variants(_chain(recipe))


def _apply(dest, patch, origins, label, base, prefix=""):
    for key, value in patch.items():
        field = prefix + key
        if "." in key or not key:
            raise ValueError(f"invalid option: {field}")
        if isinstance(value, dict):
            if not isinstance(dest.get(key), dict):
                dest[key] = {}
            origins.pop(field, None)
            _apply(dest[key], value, origins, label, base, field + ".")
        else:
            if field in ("source", "parity.reference"):
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{field} must be a file or directory")
                value = str((base / Path(value).expanduser()).resolve())
            dest[key] = value
            for old in list(origins):
                if old.startswith(field + "."):
                    del origins[old]
            origins[field] = label


def _override(text):
    key, sep, raw = text.partition("=")
    if not sep or not raw:
        raise ValueError("expected FIELD=VALUE")
    try:
        value = parse(raw)
    except json.JSONDecodeError:
        value = raw
    for field in reversed(key.split(".")):
        value = {field: value}
    return value


def _fields(data, allowed, group=""):
    if not isinstance(data, dict):
        raise ValueError(f"expected object for {group}")
    extra = set(data) - set(allowed)
    if extra:
        raise ValueError(f"unknown option: {group}{sorted(extra)[0]}")


def _int(value, key, minimum=1):
    if type(value) != int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")


def _validate(c, origins):
    common = {"version", "name", "kind", "source", "target", "bench", "graph"}
    matrix = c.get("kind") == "matrix"
    if not matrix and c.get("kind") != "decoder":
        raise ValueError("kind must be matrix or decoder")
    _fields(
        c, common | ({"matrix"} if matrix else {"decoder", "layout", "parity", "trace"})
    )
    if type(c.get("version")) != int or c["version"] != 1:
        raise ValueError("expected experiment version 1")
    _name(c.get("name"))
    if not isinstance(c.get("source"), str):
        raise ValueError("source is required")
    defaults = dict(
        target="vm" if matrix else "metal", bench=dict(warmup=1, repeat=3), graph=True
    )
    if matrix:
        defaults.update(matrix=dict(seed=42, workers=1, passes=list(DEFAULT_PASSES)))
    else:
        defaults.update(decoder=dict(tokens=8, chunk=128))
    result = {}
    labels = {}
    _apply(result, defaults, labels, "default", Path.cwd())
    _apply(result, c, labels, "provided", Path.cwd())
    for key, value in labels.items():
        if value == "default":
            origins[key] = "default"
    c = result
    _fields(c["bench"], ("warmup", "repeat"), "bench.")
    _int(c["bench"]["warmup"], "bench.warmup", 0)
    _int(c["bench"]["repeat"], "bench.repeat")
    if type(c["graph"]) != bool:
        raise ValueError("graph must be a boolean")
    src = Path(c["source"])
    if matrix:
        from morpharc_debug import load
        from morpharc_compiler.engine import TARGETS

        m = c["matrix"]
        _fields(m, ("workers", "seed", "passes"), "matrix.")
        _int(m["seed"], "matrix.seed", 0)
        _int(m["workers"], "matrix.workers")
        if c["target"] not in TARGETS or (c["target"] != "vm" and m["workers"] != 1):
            raise ValueError("invalid matrix target or worker count")
        if not isinstance(m["passes"], list) or any(
            p not in BUILTINS for p in m["passes"]
        ):
            raise ValueError("invalid matrix.passes")
        if not src.is_file():
            raise ValueError(f"missing matrix file: {src}")
        graph = load(src).graph
        return c, dict(action="compile", nodes=len(graph.nodes), output=graph.output)
    d = c["decoder"]
    _fields(d, ("tokens", "chunk", "ids"), "decoder.")
    for key in ("tokens", "chunk"):
        _int(d[key], "decoder." + key)
    if c["target"] not in ("cpu", "metal"):
        raise ValueError("decoder target must be cpu or metal")
    if type(c.get("trace", False)) != bool or (
        c.get("trace") and c["target"] != "metal"
    ):
        raise ValueError("trace requires a Metal decoder and a boolean flag")
    packed = (src / "manifest.json").is_file()
    if packed:
        spec, model, prior = read_plan(src)
        if spec["target"] != c["target"]:
            raise ValueError("target differs from source deployment")
    else:
        model = Model.parse(parse((src / "config.json").read_bytes()))
        prior = Layout(
            capacity=min(model.context, 256),
            precision="fp32" if c["target"] == "cpu" else "fp16",
        )
    if "layout" in c:
        l = c["layout"]
        _fields(l, ("tp", "pp", "cuts", "precision", "capacity"), "layout.")
        if not isinstance(l.get("cuts", []), list) or any(
            type(v) != int for v in l.get("cuts", [])
        ):
            raise ValueError("expected integer layout.cuts")
        if packed and (
            c["target"] != "metal"
            or prior.precision == "int4"
            or l.get("precision", prior.precision) != prior.precision
        ):
            raise ValueError(
                "packed layout changes require matching dense Metal precision"
            )
        layout = Layout(
            tp=l.get("tp", 1),
            pp=l.get("pp", 1 + len(l.get("cuts", []))),
            cuts=l.get("cuts", []),
            capacity=l.get("capacity", prior.capacity),
            precision=l.get("precision", prior.precision),
        )
    else:
        layout = prior
    layout.verify(model)
    if c["target"] == "cpu" and (layout.world != 1 or layout.precision != "fp32"):
        raise ValueError("CPU requires a single FP32 rank")
    if (
        not isinstance(d.get("ids"), list)
        or not d["ids"]
        or any(type(t) != int or not 0 <= t < model.vocab for t in d["ids"])
    ):
        raise ValueError("decoder.ids must contain valid token IDs")
    if len(d["ids"]) + d["tokens"] - 1 > layout.capacity:
        raise ValueError("generation exceeds layout capacity")
    if "layout" in c or not packed:
        c["layout"] = {
            k: v
            for k, v in asdict(layout).items()
            if k not in ("quant_start", "quant_end")
        }
        for key in c["layout"]:
            origins.setdefault("layout." + key, "inferred")
    if "parity" in c:
        p = c["parity"]
        _fields(p, ("reference", "limit", "strict_nodes"), "parity.")
        if not p.get("reference") or not Path(p["reference"]).is_file():
            raise ValueError("missing parity.reference archive")
        if "limit" not in p:
            p["limit"] = 0.001 if layout.precision == "fp32" else 0.02
            origins["parity.limit"] = "inferred"
        if "strict_nodes" not in p:
            p["strict_nodes"] = False
            origins["parity.strict_nodes"] = "default"
        if (
            type(p["limit"]) not in (float, int)
            or not math.isfinite(p["limit"])
            or p["limit"] < 0
            or type(p["strict_nodes"]) != bool
        ):
            raise ValueError("invalid parity settings")
    action = "compile" if not packed else "reshard" if "layout" in c else "reuse"
    return c, dict(
        action=action,
        ranks=layout.world,
        layout=asdict(layout),
        boundaries=layout.bounds(model),
    )


@dataclass
class Recipe:
    config: dict
    execution: dict
    origins: dict
    files: list
    variant: str
    overrides: list

    @property
    def fingerprint(self):
        return _key(self.config)


def resolve(recipe, *, variant="base", overrides=()):
    """Resolve a local recipe without creating output or launching workers."""
    chain = _chain(recipe)
    names = _variants(chain)
    if variant != "base" and variant not in names:
        raise ValueError(f"unknown variant: {variant}")
    config, origins = {}, {}
    files = []
    for path, doc, sha in chain:
        files.append(dict(path=str(path), sha256=sha))
        _apply(
            config,
            {k: v for k, v in doc.items() if k not in ("extends", "variants")},
            origins,
            str(path),
            path.parent,
        )
    for path, doc, _ in chain:
        patch = doc.get("variants", {}).get(variant, {})
        _apply(config, patch, origins, f"{path}#{variant}", path.parent)
    overrides = list(overrides)
    for entry in overrides:
        _apply(config, _override(entry), origins, "override", Path.cwd())
    effective, execution = _validate(config, origins)
    return Recipe(effective, execution, origins, files, variant, overrides)
