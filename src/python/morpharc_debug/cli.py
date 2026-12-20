"""Inspect, interpret, edit and compare MorphArc programs."""

import argparse, json, sys
from pathlib import Path
import numpy as np
from . import Compiler, Interpreter, load, compare, visualize, parity, trace_metal


def parse():
    p = argparse.ArgumentParser(prog="morpharc", description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    from .cost import register as register_cost
    from .partition_cli import register

    from morpharc_experiments.cli import register as register_experiments

    register_cost(cmd)
    register(cmd)
    register_experiments(cmd)
    from morpharc_compiler.assembly import ABIS, PROFILES

    asm = cmd.add_parser("asm", help="compile a trusted Arm assembly kernel")
    asm.add_argument("source", type=Path)
    asm.add_argument("--isa", choices=PROFILES, required=True)
    asm.add_argument("--abi", choices=ABIS, required=True)
    asm.add_argument("--out", type=Path, required=True)
    for name in (
        "parity",
        "inspect",
        "run",
        "opt",
        "compile",
        "edit",
        "diff",
        "compare",
        "visualize",
        "debug",
    ):
        s = cmd.add_parser(name)
        s.add_argument(
            "model", type=Path, help="matrix JSON, .masm or packed decoder directory"
        )
        s.add_argument("--bindings", type=json.loads)
        if name in ("diff", "compare"):
            s.add_argument("other", type=Path, nargs="?")
        if name not in ("opt", "parity"):
            s.add_argument("--edits", type=Path, help="edit recipe")
            s.add_argument("--replace", action="append", default=[], metavar="NODE=OP")
        if name in ("inspect", "debug"):
            s.add_argument("--layer", type=int)
        if name == "inspect":
            s.add_argument(
                "--graph", action="store_true", help="print the model graph (default)"
            )
            s.add_argument("--length", type=int, default=1)
            s.add_argument(
                "--format",
                choices=["model", "json", "distributed", "tensor"],
                default="model",
            )
        if name in ("compile", "opt"):
            s.add_argument("--print-ir-before-all", action="store_true")
            s.add_argument("--print-ir-after-all", action="store_true")
        if name == "compile":
            s.add_argument(
                "--emit",
                choices=[
                    "model",
                    "tensor",
                    "distributed",
                    "passes",
                    "kernel",
                    "mlir",
                    "lowered",
                    "llvm",
                    "asm",
                    "runtime",
                ],
                default="mlir",
            )
            s.add_argument("--out", type=Path)
        if name in ("run", "compare", "debug", "visualize", "parity"):
            inputs = s.add_mutually_exclusive_group()
            inputs.add_argument("--ids")
            inputs.add_argument("--prompt")
            inputs.add_argument("--inputs", type=Path)
            s.add_argument(
                "--limit",
                type=float,
                default=None if name == "parity" else 0.001,
                help="relative L2 threshold",
            )
        if name == "parity":
            external = s.add_mutually_exclusive_group(required=True)
            external.add_argument(
                "--source", type=Path, help="local Transformers checkpoint"
            )
            external.add_argument(
                "--reference", type=Path, help="versioned NPZ reference"
            )
            s.add_argument("--torch-python", default=sys.executable)
            s.add_argument("--topk", type=int, default=5)
            s.add_argument("--strict-nodes", action="store_true")
            s.add_argument("--node-limit", type=float)
            s.add_argument("--json", type=Path, help="write per-node metrics")
            s.add_argument("--out", type=Path, help="write offline HTML")
            s.add_argument("--web", action="store_true")
        if name in ("parity", "run"):
            s.add_argument(
                "--capture",
                type=Path,
                help="replay an existing Metal capture directory",
            )
        if name == "run":
            s.add_argument("--rank", type=int, help="select a Metal rank")
            modes = s.add_mutually_exclusive_group()
            modes.add_argument("--interpreter", action="store_true", help="default")
            modes.add_argument("--compiled", action="store_true")
            s.add_argument("--step", action="store_true")
            s.add_argument("--trace", action="store_true")
            s.add_argument("--filter", default="*")
            s.add_argument("--dump-tensors", type=Path, metavar="FILE.npz")
            s.add_argument("--tensor")
        if name in ("visualize", "debug", "edit"):
            s.add_argument("--out", type=Path, required=True)
        if name in ("debug", "visualize"):
            s.add_argument("--web", action="store_true", help="open local HTML")
        if name == "compare":
            s.add_argument("--per-node", action="store_true")
    return p.parse_args()


def data_for(a, m):
    if a.prompt is not None:
        if not m.decoder:
            raise ValueError("--prompt requires a decoder")
        from morpharc_llm.runner import prompt

        return prompt(m.path, None, a.prompt)[0]
    if a.ids is not None:
        if not m.decoder:
            raise ValueError("--ids requires a decoder")
        return list(map(int, a.ids.split(",")))
    if a.inputs:
        if m.decoder:
            raise ValueError("use --ids or --prompt for a decoder")
        with np.load(a.inputs, allow_pickle=False) as f:
            return dict(f)
    return m.sample()


def print_output(result, decoder):
    y = result.output
    if decoder:
        idx = np.argsort(-y)[:5]
        print("Top 5 IDs", idx.tolist(), "logits", y[idx].astype(np.float64).round(5))
    else:
        print("Output", y.shape, y)


def show_comparison(title, report):
    out = report.output
    print(title, flush=True)
    if out["finite"]:
        print(
            f"  max abs {out['max_abs']:.6g}   relative L2 {out['relative_l2']:.6g}   cosine {out['cosine']:.9f}   top-{out['k']} overlap {out['topk_overlap']:.0%}   top-1 match {out['top1']}"
        )
    else:
        print("  Nonfinite output")
    print(
        f"  Compared {len(report.nodes)} tensors, unpaired {len(report.missing)}. First above {report.limit:g} = {report.first or 'none'}"
    )


def debug(a, original, edited, data):
    length = len(data) if original.decoder else 1
    print(
        f"1 / Graph    {original.name}    {len(original.nodes(length))} nodes",
        flush=True,
    )
    layer = 0 if original.decoder and a.layer is None else a.layer
    if layer is not None and (
        not original.decoder or not 0 <= layer < original.m.layers
    ):
        raise ValueError("invalid decoder layer")
    if original.decoder:
        print("Token IDs", data)
    print(original.dump(length=length, layer=layer))
    print("\n2 / Interpreter    Evaluating the entire graph", flush=True)
    before = Interpreter(original).run(data, True)
    before.print_trace(f"layers.{layer}.*" if layer is not None else "*")
    print_output(before, original.decoder)
    print("\n3 / Graph edit", flush=True)
    print(original.diff(edited, length) or "No graph changes")
    after = Interpreter(edited).run(data, True)
    mutation = compare(before, after, limit=a.limit)
    show_comparison("Original vs edited", mutation)
    if mutation.first:
        key = mutation.first
        for tag, run in [("Original", before), ("Edited", after)]:
            x = run.tensor(key)
            print(
                f"  {tag} {key}  min {x.min():.5g}  max {x.max():.5g}  mean {x.mean():.5g}"
            )
    print_output(after, edited.decoder)
    print("\n4 / Compile both graphs    MLIR -> LLVM -> CPU", flush=True)
    checks = []
    for label, m, ref in [("original", original, before), ("edited", edited, after)]:
        compiled = m.compile()
        print(label, compiled.path, flush=True)
        if m.decoder:
            calls = [
                line
                for line in compiled.dump("mlir").splitlines()
                if "func.call @arc_ffn" in line
            ]
            print("  MLIR", calls[layer])
        print("  Dumps   mlir / lowered / llvm / asm")
        (compiled.path / "schedule.s").write_text(compiled.dump("asm"))
        report = compare(ref, compiled, data, limit=a.limit)
        show_comparison(f"Interpreter vs native ({label})", report)
        print("PASS" if report.passed else "FAIL", flush=True)
        checks.append(report)
    visualize(
        original,
        a.out,
        length=length,
        edited=edited,
        reference=before,
        modified=after,
        mutation=mutation,
        native=checks[0],
        edited_native=checks[1],
    )
    print("\n5 / Report", a.out.resolve())
    if a.web:
        import webbrowser

        webbrowser.open(a.out.resolve().as_uri())
    if not all(r.passed for r in checks):
        raise SystemExit(1)


def run_parity(a, m, data):
    if a.web and not a.out:
        raise ValueError("--web requires --out")
    report = parity(
        m,
        data,
        source=a.source,
        reference=a.reference,
        python=a.torch_python,
        limit=a.limit,
        node_limit=a.node_limit,
        strict_nodes=a.strict_nodes,
        capture=a.capture,
        topk=a.topk,
    )
    s = report.summary
    print(
        s["framework"], "vs", s["target"], s["precision"], "TP", s["tp"], "PP", s["pp"]
    )
    print("Final logits", json.dumps(s["output"]))
    for row in s["positions"]:
        print(
            "Cached position",
            row["position"],
            "relative L2",
            row.get("relative_l2"),
            "top-1",
            row.get("top1"),
        )
    print(
        "Aligned",
        s["compared"],
        "unpaired",
        s["unpaired"],
        "above node limit",
        s["above_limit"],
        "first",
        s["first_difference"],
    )
    for row in s["worst"]:
        print("  ", row["name"], "relative L2", row.get("relative_l2"))
    for rank in s["ranks"]:
        print(
            "Rank",
            rank["rank"],
            "nodes",
            rank["nodes"],
            "communication events",
            rank["communication"],
            "logical bytes",
            rank["logical_bytes"],
        )
    if a.json:
        with a.json.open("x") as f:
            json.dump(dict(**s, metrics=report.nodes), f, allow_nan=False, indent=2)
    if a.out:
        report.visualize(a.out)
        print(a.out.resolve())
        if a.web:
            import webbrowser

            webbrowser.open(a.out.resolve().as_uri())
    print("PASS" if report.passed else "FAIL")
    if not report.passed:
        raise SystemExit(1)


def step_through(steps):
    for step in steps:
        print(step.node.text(), step.trace())
        while True:
            key = input("Enter to advance, p to print, q to quit > ")
            if key == "q":
                return
            if key != "p":
                break
            print(step.value)
    print("Output", step.value)


def run_metal(a, m, data):
    if a.interpreter or (a.step and (a.tensor or a.dump_tensors)):
        raise ValueError(
            "Metal steps replay synchronized observations from the deployed graph"
        )
    if a.rank is not None and not 0 <= a.rank < m.layout.world:
        raise ValueError("invalid rank")
    trace = trace_metal(m, data, capture=a.capture)
    if a.step:
        return step_through(trace.steps(a.rank or 0))
    ranks = trace.ranks if a.rank is None else [trace.ranks[a.rank]]
    if a.trace:
        from .interpreter import Result

        for rank in ranks:
            print("Rank", rank.rank, "stage", rank.stage, "lane", rank.lane)
            Result(
                trace.output, {}, [step.trace() for step in rank.steps()], 0
            ).print_trace(a.filter)
    values = trace.tensors if a.rank is None else ranks[0].tensors
    if a.tensor:
        print(values[a.tensor])
    if a.dump_tensors:
        with a.dump_tensors.open("xb") as f:
            np.savez(f, **values)
    print_output(trace, True)


def main():
    a = parse()
    if hasattr(a, "operation"):
        print(a.operation(a))
        return
    if a.command == "asm":
        from morpharc_compiler.assembly import compile_kernel

        print(compile_kernel(a.source, a.out, isa=a.isa, abi=a.abi))
        return
    original = load(a.model, a.bindings)
    m = original
    if getattr(a, "other", None):
        m = load(a.other, a.bindings)
    if getattr(a, "edits", None):
        m = m.edit(json.loads(a.edits.read_text()))
    for pair in getattr(a, "replace", []):
        name, op = pair.split("=", 1)
        m = m.replace_op(name, op)
    if a.command == "inspect":
        if a.layer is not None and (
            not m.decoder or not 0 <= a.layer < m.m.layers or a.format != "model"
        ):
            raise ValueError("--layer requires a valid decoder layer in model view")
        print(m.dump(a.format, a.length, a.layer))
    elif a.command == "diff":
        print(original.diff(m) or "No graph changes")
    elif a.command == "edit":
        if not m.decoder:
            doc = m.graph.schema()
        else:
            doc = dict(
                replace={f"layers.{i}.activation": "relu" for i in sorted(m.relu)},
                attributes=dict(eps=m.m.eps, theta=m.m.theta),
            )
        with a.out.open("x") as f:
            json.dump(doc, f, indent=2)
        print(original.diff(m))
    elif a.command in ("compile", "opt"):
        compiler = Compiler(a.print_ir_before_all, a.print_ir_after_all)
        if a.command == "opt":
            _, history = compiler.optimize(m)
            print(
                json.dumps(
                    [{k: v for k, v in stage.items() if k != "ir"} for stage in history]
                )
            )
        else:
            compiled = compiler.compile(m)
            text = compiled.dump(a.emit)
            if a.out:
                with a.out.open("x") as f:
                    f.write(text)
            else:
                print(text)
            print("Build directory", compiled.path, file=sys.stderr)
    else:
        data = data_for(a, m)
        if a.command == "parity":
            return run_parity(a, m, data)
        if a.command == "run":
            if m.metal:
                return run_metal(a, m, data)
            if a.rank is not None or a.capture is not None:
                raise ValueError("rank selection and capture replay require Metal")
        if a.command == "debug":
            return debug(a, original, m, data)
        if a.command == "visualize":
            visualize(
                m,
                a.out,
                length=len(data) if m.decoder else 1,
                ids=data if m.metal and (a.ids or a.prompt) else None,
            )
            if a.web:
                import webbrowser

                webbrowser.open(a.out.resolve().as_uri())
            print(a.out.resolve())
        elif a.command == "compare":
            report = compare(
                original, m if m is not original else m.compile(), data, limit=a.limit
            )
            report.print()
            if a.per_node:
                print(
                    json.dumps(
                        dict(nodes=report.nodes, unpaired=report.missing), indent=2
                    )
                )
            if not report.passed:
                raise SystemExit(1)
        elif a.step:
            if a.compiled or a.dump_tensors or a.tensor:
                raise ValueError("--step is an interactive interpreter mode")
            step_through(Interpreter(m).steps(data))
        else:
            runtime = m.compile() if a.compiled else Interpreter(m)
            r = runtime.run(
                data,
                capture_intermediates=bool(a.tensor or a.dump_tensors),
                trace=a.trace,
            )
            if a.trace:
                r.print_trace(a.filter)
            if a.tensor:
                print(r.tensor(a.tensor))
            if a.dump_tensors:
                with a.dump_tensors.open("xb") as f:
                    np.savez(f, **r.tensors)
            print_output(r, m.decoder)


if __name__ == "__main__":
    main()
