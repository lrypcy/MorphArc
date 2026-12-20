"""Reproduce the pinned Qwen parity suite with one temporary bundle at a time."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from validate_qwen import CASES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from morpharc_debug.parity import parity, torch_reference
from morpharc_llm.compiler import pack
from morpharc_llm.ir import Layout

IDS = [785, 6722, 315, 9625, 374]
PROFILES = {
    "qwen25-tp2": ("qwen25-tp2", Layout(2, 1, 512)),
    "qwen25-fp32": ("qwen25-tp2", Layout(2, 1, 32, "fp32")),
    "qwen25-pp2": ("qwen25-tp2", Layout(1, 2, 32)),
    "qwen25-hybrid": ("qwen25-tp2", Layout(2, 2, 32)),
    "qwen3": ("qwen3-metal", Layout(1, 1, 1024)),
    "qwen3-tp2": ("qwen3-metal", Layout(2, 1, 32)),
}


def publish(dest, results):
    links = []
    for key, s in results.items():
        model = CASES[PROFILES[key][0]][0]
        links.append(
            f'<tr><td><a href="{key}.html">{model}</a></td><td>{s["precision"]}</td>'
            f'<td>{s["tp"]} × {s["pp"]}</td><td>{s["output"]["relative_l2"]:.3g}</td>'
            f'<td>{s["above_limit"]}</td><td>{"Pass" if s["passed"] else "Fail"}</td></tr>'
        )
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MorphArc · Qwen parity</title>
<style>body{font:16px/1.6 system-ui;color:#243e50;margin:6vh auto;padding:18px;max-width:960px}
div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}a{color:#006b71}
td,th{text-align:right;padding:14px;border-bottom:1px solid #d5dfe4}th{background:#eef5f6}
td:first-child,th:first-child{text-align:left}</style>
<h1>Qwen framework parity</h1><p>Open a deployment to inspect its graph, cached predictions and rank communication.
Each run compares Metal with the same five-token prefix in PyTorch FP32.</p>
<div><table><thead><tr><th>Deployment</th><th>Precision</th><th>TP × PP</th>
<th>Logit L2</th><th>Node alerts</th><th>Output</th></tr></thead><tbody>"""
    (dest / "index.html").write_text(
        html + "".join(links) + "</tbody></table></div></html>"
    )
    (dest / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--torch-python", required=True)
    parser.add_argument(
        "--hub",
        type=Path,
        default=Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")),
    )
    parser.add_argument("--case", action="append", choices=PROFILES)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    results = {}
    with TemporaryDirectory() as tmp:
        for key in dict.fromkeys(args.case or PROFILES):
            case, layout = PROFILES[key]
            name, revision = CASES[case][:2]
            source = args.hub / ("models--Qwen--" + name) / "snapshots" / revision
            ref = Path(tmp) / (case + ".npz")
            if not ref.exists():
                torch_reference(source, IDS, ref, args.torch_python)
            with TemporaryDirectory(dir=tmp) as work:
                bundle = Path(work) / key
                pack(source, bundle, layout)
                report = parity(bundle, IDS, reference=ref)
                report.visualize(args.dest / (key + ".html"))
                s = report.summary
                results[key] = s
                print(
                    key,
                    s["passed"],
                    s["output"]["relative_l2"],
                    s["above_limit"],
                    flush=True,
                )
                del report
    publish(args.dest, results)
    if not all(s["passed"] for s in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
