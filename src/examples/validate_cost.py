"""Fit on one round, then check fresh runs in reverse order on one Metal host."""

import argparse
import json
from pathlib import Path

import morpharc as arc
from morpharc_compiler.cost import from_run
from morpharc_experiments.runner import read_run

CASES = [
    ("qwen25", "single"),
    ("qwen25", "pipeline"),
    ("qwen25", "base"),
    ("qwen3", "base"),
]


def measure(case, folder):
    name, variant = case
    print("Measuring", name, variant, flush=True)
    return arc.experiments.run(
        name, variant=variant, overrides=["graph=false"], root=folder
    )


def main(output, hardware):
    output.mkdir(parents=True, exist_ok=False)
    hw = arc.hardware.load(hardware)
    if hw.calibration:
        raise ValueError("expected an uncalibrated hardware profile")
    train = {case: measure(case, output) for case in CASES}
    fitted = arc.calibrate(hw, train.values())
    fitted.save(output / "calibrated.json")
    results = []
    for case in reversed(CASES):
        prediction = from_run(train[case], fitted)
        raw = from_run(train[case], hw)
        held = measure(case, output)
        _, a = read_run(train[case])
        _, b = read_run(held)
        for key in ("inputs", "config_sha256"):
            if a[key] != b[key]:
                raise ValueError(f"changed {key}")
        if (
            a["metrics"]["output_ids"] != b["metrics"]["output_ids"]
            or not prediction.calibration
        ):
            raise ValueError("unstable generation or missing calibration")
        row = dict(model=case[0], variant=case[1], layout=b["execution"]["layout"])
        for metric in ("ttft_ms", "decode_tokens_s"):
            measured = b["metrics"][metric]
            est = raw.summary()[metric]
            calibrated = prediction.summary()[metric]
            row[metric] = dict(
                analytical=est,
                calibrated=calibrated,
                held_out=measured,
                raw_error_pct=100 * abs(est / measured - 1),
                calibrated_error_pct=100 * abs(calibrated / measured - 1),
            )
        row.update(
            train_ms=a["metrics"]["samples_ms"], held_out_ms=b["metrics"]["samples_ms"]
        )
        results.append(row)
        print(case, row["decode_tokens_s"], flush=True)
    evidence = dict(
        host=b["host"]["cpu"],
        mlx=b["host"]["mlx"],
        physical_chips=1,
        bench=b["config"]["bench"],
        workload=b["config"]["decoder"],
        profile=hw.name,
        results=results,
    )
    (output / "cost.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--hardware",
        type=Path,
        default=Path(__file__).with_name("hardware") / "illustrative.json",
    )
    args = parser.parse_args()
    main(args.output, args.hardware)
