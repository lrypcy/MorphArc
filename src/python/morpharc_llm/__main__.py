import argparse, json
from pathlib import Path
from .compiler import Layout, plan, pack


def main():
    parser = argparse.ArgumentParser(prog="python3 -m morpharc_llm")
    subs = parser.add_subparsers(required=True, dest="command")
    for name in ("plan", "compile"):
        p = subs.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument(
            "--devices",
            type=Path,
            help="ordered per-rank budgets and bandwidth for automatic layer placement",
        )
        p.add_argument(
            "--edits",
            type=Path,
            help="JSON decoder attribute and implementation overrides",
        )
        p.add_argument("--tp", type=int, default=1)
        p.add_argument("--pp", type=int, default=1)
        p.add_argument("--capacity", type=int, default=256)
        p.add_argument("--precision", choices=["fp16", "fp32", "int4"], default="fp16")
        p.add_argument("--int4-layers", nargs=2, type=int, metavar=("START", "STOP"))
        if name == "compile":
            p.add_argument("folder", type=Path)
            p.add_argument("--budget-mib", type=int)
            p.add_argument("--target", choices=["cpu", "metal"], default="metal")
    for name in ("run", "verify"):
        p = subs.add_parser(name)
        p.add_argument("folder", type=Path)
        p.add_argument("--distributed", action="store_true")
        p.add_argument("--chunk", type=int, default=3 if name == "verify" else 256)
        if name == "verify":
            p.add_argument("source", type=Path)
            p.add_argument("--ids", default="504,3575,282,4649,314,260,3575,282")
        else:
            prompt = p.add_mutually_exclusive_group(required=True)
            prompt.add_argument("--ids")
            prompt.add_argument("--prompt")
            prompt.add_argument(
                "--chat", help="single Qwen user turn, non-thinking for Qwen3"
            )
            p.add_argument("--system", help="system text for --chat")
            p.add_argument("--tokens", type=int, default=16)
            p.add_argument("--warmup", type=int, default=0)
            p.add_argument("--repeat", type=int, default=1)
            p.add_argument("--trace", type=Path)
            p.add_argument(
                "--samples",
                action="store_true",
                help="include per-token timing samples in milliseconds",
            )
    a = parser.parse_args()
    if a.command == "run" and a.system is not None and a.chat is None:
        parser.error("--system requires --chat")
    if a.command in ("plan", "compile"):
        layout = Layout(a.tp, a.pp, a.capacity, a.precision, *(a.int4_layers or ()))
        edits = json.loads(a.edits.read_text()) if a.edits else None
        estimate = None
        if a.devices:
            from .placement import place
            from .ir import Model

            layout, estimate = place(
                Model.parse(json.loads((a.source / "config.json").read_text())),
                layout,
                json.loads(a.devices.read_text()),
            )
        if a.command == "plan":
            spec = plan(a.source, layout, edits)
            if estimate is not None:
                spec["estimated_slowest_stage_scan_ms"] = estimate
            print(json.dumps(spec, indent=2))
        else:
            if a.budget_mib is not None and a.budget_mib < 1:
                parser.error("budget must be positive")
            pack(
                a.source,
                a.folder,
                layout,
                a.budget_mib * 2**20 if a.budget_mib else None,
                target=a.target,
                edits=edits,
            )
    else:
        from .runner import run, verify

        (run if a.command == "run" else verify)(a)


if __name__ == "__main__":
    main()
