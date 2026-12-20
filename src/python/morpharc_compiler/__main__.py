"""Compile a matrix program and compare it with the unoptimized NumPy graph."""

import argparse, json
from pathlib import Path
import numpy as np
from morpharc import measure
from .engine import TARGETS, compile_target, execute_target, tune
from .ir import Module, default_dialect
from .pipeline import Pipeline, specialize
from .vm import encode, validate_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bind", action="append", default=[])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target", choices=TARGETS, default="loops")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--tune", type=Path)
    args = parser.parse_args()
    if (
        args.repeat < 1
        or (args.tune and args.target != "loops")
        or (args.workers != 1 and args.target != "vm")
    ):
        parser.error("use positive repeats, --tune with loops and --workers with vm")
    bindings = {}
    for pair in args.bind:
        name, _, value = pair.partition("=")
        if name in bindings or not value.isdecimal():
            parser.error("expected unique NAME=SIZE bindings")
        bindings[name] = int(value)
    if args.model.suffix == ".masm":
        from . import assemble

        if bindings:
            parser.error("assembly requires static dimensions")
        original = assemble(args.model.read_text())
    else:
        original = specialize(
            json.loads(args.model.read_text()), bindings, default_dialect()
        )
    if args.inputs:
        with np.load(args.inputs, allow_pickle=False) as archive:
            data = dict(archive)
    else:
        rng = np.random.default_rng(42)
        data = {
            k: rng.normal(0, 0.1, size=v).astype("f")
            for k, v in original.inputs.items()
        }
    validate_inputs(original, data)
    expected = original.reference(data)
    pipeline = Pipeline()
    graph = pipeline.run(original)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "module.json").write_text(Module(graph).dumps())
    (args.out / "program.marc").write_bytes(encode(graph))
    report = dict(
        target=args.target,
        bindings=bindings,
        passes=pipeline.history,
        repeat=args.repeat,
    )
    if args.tune:
        exe, report["tuning"] = tune(graph, data, args.tune, args.repeat)
    else:
        exe = compile_target(graph, args.target)
    if hasattr(exe, "path"):
        report["native_dir"] = str(exe.path)
    result, us = measure(
        lambda: execute_target(exe, args.target, data, args.workers), args.repeat
    )
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-5)
    report.update(median_us=us, max_abs=float(np.abs(result - expected).max()))
    np.save(args.out / "output.npy", result)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                report=args.out.as_posix() + "/report.json",
                median_us=us,
                max_abs=report["max_abs"],
            )
        )
    )


if __name__ == "__main__":
    main()
