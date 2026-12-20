# Validation guide

## Offline and device checks

Run the [Release build](index.md#build). Offline fixtures synthesize sharded checkpoints. Metal coverage requires GPU access and MLX. Run the following in sequence to limit peak memory.

```bash
ctest --test-dir build --output-on-failure
TEST_METAL=1 ctest --test-dir build -V
python3 src/examples/qwen_smoke.py
python3 src/examples/validate_qwen.py
```

The smoke harness checks short answers. The full [Qwen suite](qwen.md) compares cached and chunked inference against a full-prefix NumPy oracle, checks every rank trace and times three runs after one warmup. Its fixed token inputs differ from the text prompts. See [the recorded output](results/qwen.json).

| Model | Deployment | Top-1 matches | Max relative L2 | Threshold |
| --- | --- | ---: | ---: | ---: |
| Qwen2-0.5B-Instruct | FP32 CPU | 11/11 | 0.00000486 | 0.001 |
| Qwen2.5-0.5B | FP16 Metal TP2 | 11/11 | 0.01429 | 0.02 |
| Qwen3-1.7B | FP16 Metal | 6/6 | 0.01808 | 0.02 |

One Apple M1 Pro ran the three profiles. TP2 used two processes. The English arithmetic prompt produced a full equation, which required a larger generation budget than a bare two-digit answer. The harness checks either exact form. These results do not establish long-context or physical multi-chip behavior.

The Release build passed the standalone C++ compiler and runtime tests and all 97 Python tests with TEST_METAL=1. Two source layout checks exercise the standalone launcher, embedded Web assets and build directory resolution from outside the repository. Coverage includes graph edit rollback, input signature checks, decoder edit rejection, explicit Metal SwiGLU, Qwen head dimensions, tensor-parallel slicing and checkpoint links.

## Optimization checks

Run the standalone native and Python suites above. Native tests cover both operand priorities, PP feedback, shared resources, hybrid layouts, infeasible budgets and regularized fitting. Python checks compare a learned model with NumPy, reject altered traces, simulate multiple sequences and verify the baseline decision on a timing reversal. The Metal test executes and compares synthetic sharded Qwen deployments.

Use the [profiling instructions](profiling.md) to obtain a hardware file. The [Qwen study](optimization.md#fit-a-predictor) requires the Qwen2.5 TP2 and Qwen3 single-rank bundles, both FP32 references under `build/parity-check` and space for temporary Qwen2.5 layouts. Run one search at a time. Use new output paths.

```bash
export PYTHONPATH="$PWD/src/python"
HW=build/local-device/hardware.json
python3 src/examples/validate_optimization.py build/study --hardware "$HW" --out build/fitted
src/tools/morpharc estimate qwen25 --recipe --variant pipeline --hardware "$HW" \
  --predictor build/fitted/operators.json --requests 4 --json build/requests.json --out build/requests.html
src/tools/morpharc optimize qwen25 --variant pipeline --hardware "$HW" \
  --set graph=false --set parity.reference=build/parity-check/Qwen2.5-0.5B.npz \
  --predictor build/fitted/operators.json --max-rank-mib 700 --measure 1 --out build/pp-search
src/tools/morpharc optimize qwen25 --variant parity --hardware "$HW" \
  --set graph=false --predictor build/fitted/operators.json --max-rank-mib 700 \
  --measure 1 --out build/tp-search
```

Use `--reuse` with a complete study to refit without executing models. Compare rates and latency against independent holdouts. The four-token prefixes are absent from training. Expect the operator table to report a miss there. In the HTML view, verify that selecting one request reduces four PP2 sequences from 128 to 32 intervals, and inspect rank 1 in the decode tab. Never assume a faster predicted layout will preserve generated IDs. See the [measurements](status.md#optimization-results).

## Hardware profile checks

The native runtime tests use synthetic nanosecond samples with known rates and reject inconsistent counts, nonpositive samples, non-increasing times and negative intercepts. Offline integration tests exercise the Python and CLI interfaces, invalid protocol records and output preservation. With `TEST_METAL=1`, a device test captures a complete profile and replays it without launching more workers. Require identical profile values and byte-identical summaries.

Follow [hardware profiling](profiling.md) to generate `build/local-device` on an idle Metal host. Run the following with the same Qwen bundles used below.

```bash
src/tools/morpharc profile --from-samples build/local-device/samples.json --out build/local-replay
diff -r build/local-device build/local-replay
PYTHONPATH=src/python python3 -u src/examples/validate_cost.py build/profile-study \
  --hardware build/local-device/hardware.json
```

Compare both hardware profiles against the same second-round timings. Use the uncalibrated predictions in [the illustrative study](results/cost.json) for the original baseline. Match models, layouts and token counts first. The [published results](status.md#hardware-profile-validation) include the limitations of the local link approximation.

## Cost model checks

Run the offline and Metal suites above. The native tests check independent arithmetic for broadcast traffic, parallel dependencies, pipeline transfers and hybrid synchronization. Python tests cover KV reservations and traffic, chunked prefill, TP payloads, recipe-only planning, invalid profiles, calibration scope, protected ties and Web report escaping.

For [Qwen](qwen.md) prepare the local Qwen2.5 TP2 and Qwen3 single-rank bundles plus the saved Qwen2.5 FP32 reference from [native runtime comparison](#native-runtime-comparison). Use a new directory for each study. The harness fits profiles on four independent benchmark runs and repeats the workloads in reverse order, checking input identity, configuration and generated IDs. The subsequent sweep also tests two cuts outside the calibration run.

```bash
export PYTHONPATH="$PWD/src/python"
python3 -u src/examples/validate_cost.py build/cost-study
src/tools/morpharc exp sweep qwen25-cuts --set graph=false \
  --set parity.reference=build/parity-check/Qwen2.5-0.5B.npz \
  --hardware build/cost-study/calibrated.json --top-k 1 --root build/cost-study/cuts
```

Inspect `cost.json`, `calibrated.json` and the new sweep record. Confirm that all tied layouts within budget ran and the over-budget trial has no run ID. For the [HTML report](cost.md), switch to mean decode, select rank 1 on Qwen2.5 TP2 and filter by `attention` and `reduce`. Expect 24 attention rows and 49 reductions. Check both sorting modes at desktop and phone widths. Compare against the [recorded errors](status.md#cost-model-validation).

## Experiment records

Run the [configuration walkthrough](experiments.md) after the Release tests. The offline suite checks inheritance, path ownership, overrides, invalid settings, cycles, duplicate keys, replay after recipe changes, rejection of modified inputs and snapshots, CLI export and a small FP32 CPU decoder run.

On one Apple M1 Pro, the Qwen2.5 base, single-rank, pipeline and parity variants produced identical four-token sequences. The Qwen2.5 TP2 and Qwen3 single-rank parity checks passed against the saved FP32 arrays. Prefill relative L2 was 0.002571 and 0.001414 respectively. There were 17 and 0 intermediate alerts. These short runs validate configuration and reporting. See the [reviewed samples](results/experiments.json) for measured results.

Run the [sweep examples](experiments.md#guarded-parameter-sweeps) after preparing the Qwen2.5 TP2 bundle and the saved reference. Check that the over-budget candidate never launches, verify the ranked measurements and rerun the exported configuration. The offline suite covers invalid grids, duplicate settings, failed references, rejected candidates and both ranking directions. See the [Qwen2.5 pipeline sweep](status.md#qwen25-pipeline-sweep).

## Partition round trip

Prepare the local checkpoints, TP2 bundles and saved FP32 references using the first code block in [Native runtime comparison](#native-runtime-comparison). Keep the two original snapshots in the Hugging Face cache or point `--hub` at its hub directory. The [partition guide](partition.md) documents each command. Use a fresh output directory and allow at least 6 GiB of temporary space beyond the existing bundles, with extra room for swap and system activity.

```bash
export PYTHONPATH="$PWD/src/python"
python3 -u src/examples/validate_partition.py build/partition-verified
```

The harness runs separate CLI processes for compilation and isolated prefill. It reverses the rank order for linking, performs live PP2 inference and checks rank count, send/receive order, peers, payload size and identical boundary values. It requires exact logits and generated IDs against the unpartitioned FP16 deployment, identical top-1 against saved FP32 logits and maximum relative L2 at most 0.02 across prefill and five cached positions. The HTML files expose aligned and unpaired intermediate tensors separately.

The Qwen2.5 case merges the linked PP2 weights. The Qwen3 case merges the original TP2 shards after releasing the temporary PP2 deployment. Keeping both a complete Qwen3 PP2 bundle and its dense export exhausted temporary disk space during a separate trial. For both cases, compare every original weight after the FP16 cast, rebuild stages from the exported checkpoint one at a time, require byte-identical rank files by SHA-256 and rerun prefill. Qwen3 stores a redundant tied head in its original checkpoint. Compare both original names to the single restored embedding.

The offline suite also covers FP32 and FP16 conversions through TP, PP and hybrid layouts, altered program and communication records, conflicting replicas, insufficient storage, branch fan-out, skipped stages and corrupt bytecode. The Metal suite covers isolated three-stage pipelines and report generation. See [measured results](status.md#pipeline-round-trip).

## Native runtime comparison

Use the [Release build](index.md#build) and [Qwen deployment instructions](qwen.md) for `build/qwen25-tp2` and `build/qwen3-metal`. Set `QWEN25` and `QWEN3` to their respective pinned source directories and `TORCH_PYTHON` to the separate [Transformers environment](parity.md). Obtain the additional TP2 bundle and reference arrays once, skipping files that already exist. The two profiles share the Qwen3 reference.

```bash
python3 -m morpharc_llm compile "$QWEN3" build/qwen3-tp2 --tp 2 --capacity 32
mkdir -p build/parity-check
python3 - "$QWEN25" "$QWEN3" "$TORCH_PYTHON" <<'PYREF'
from pathlib import Path
import sys
from morpharc_debug.parity import torch_reference
for path, name in zip(sys.argv[1:3], ("Qwen2.5-0.5B", "Qwen3-1.7B")):
    dest = Path("build/parity-check") / (name + ".npz")
    if not dest.exists():
        torch_reference(path, [785, 6722, 315, 9625, 374], dest, sys.argv[3])
PYREF
```

Run in a checkout with the baseline commit available. The harness sets each worker's source and build paths, checks every rank trace and rejects changes in generated tokens or logits. It launches the two ranks locally on one chip. Use a fresh output tree.

```bash
work=$(mktemp -d "$PWD/build/runtime.XXXXXXXX")
mkdir "$work/base"
git archive c1d4902 | tar -xf - -C "$work/base"
cmake -S "$work/base" -B "$work/base/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OBJCXX_COMPILER=/usr/bin/clang++
cmake --build "$work/base/build"
python3 src/examples/runtime_compare.py --checkout "$work/base" --output "$work/a1"
python3 src/examples/runtime_compare.py --baseline "$work/a1" --output "$work/b1"
python3 src/examples/runtime_compare.py --baseline "$work/a1" --output "$work/b2"
python3 src/examples/runtime_compare.py --checkout "$work/base" --baseline "$work/b2" --output "$work/a2"
python3 src/examples/runtime_compare.py --summarize "$work/a1" "$work/b1" "$work/b2" "$work/a2" --output "$work/summary.json"
```

See the [measurements](status.md#native-runtime-on-qwen). The seven-case SmolLM2 suite additionally covers pipeline and hybrid ranks. The TP3 timeout and subsequent verification are documented in [rank execution](runtime.md#rank-execution).

## Assembly checks

Follow the [assembly examples](runtime.md#register-based-tensor-assembly). On Apple M1 Pro, the seeded gated example had zero maximum absolute error on the loop and VM targets and 2.33e-10 on Metal. The native Arm test covers non-multiple vector tails and both FP32 and INT8 signatures. In a separate sweep, 89 dot product lengths agreed exactly with NumPy. Inspect the Mach-O object with `otool -tvV` to verify SDOT instructions. The native execution test requires Apple arm64 with DotProd.

## Native compiler regression

Run the [standalone build](init.md#native-compiler-boundary) and the default Release build. The native executable links against the compiler library without CPython. Python tests check mixed custom and native passes, independent snapshots, invalid input rejection, exact MARC registers and concurrent compilation. Compare both revisions from a checkout with the baseline commit available.

```bash
baseline=$(mktemp -d "$PWD/build/baseline.XXXXXXXX")
git archive 9ffeb03 morpharc.py morpharc_compiler morpharc_llm | tar -xf - -C "$baseline"
PYTHONPATH="$baseline" python3 src/examples/compiler_snapshot.py > "$baseline/old.jsonl"
PYTHONPATH="$PWD/src/python" python3 src/examples/compiler_snapshot.py > "$baseline/new.jsonl"
cmp "$baseline/old.jsonl" "$baseline/new.jsonl"
PYTHONPATH="$baseline" python3 src/examples/benchmark_passes.py
PYTHONPATH="$PWD/src/python" python3 src/examples/benchmark_passes.py
```

All 662 lines matched. The first 500 compare seeded graph offsets, arena sizes, pass snapshots, dispatch MLIR and MARC bytes. The remaining 162 cover stage cuts, estimated cost, ordered instructions and weight slices for every rank across Llama, Qwen2 and Qwen3. These fixtures check compatibility with the baseline. Numerical tests use separate reference paths.

On one M1 Pro, rerun the [seven decoder configurations](llm.md) with `--repeat 1` for regression checks. Both PP ranks rejected mismatched requests and missing files. The six-rank case used local processes. The largest relative L2 was 0.18023 on mixed INT4, within its 0.35 budget. The full-precision and FP16 cases met their respective 0.001 and 0.02 budgets.

All three Qwen bundles passed generation. Original and edited Qwen2 CPU builds each matched 340 paired tensors within 0.001, with 96 unpaired. For Qwen2.5 FP16 TP2 the five-token comparison used saved Transformers FP32 values. Final logits had relative L2 of 0.002571 and identical top-five IDs. Of 316 aligned tensors, 17 exceeded the 0.02 diagnostic threshold, starting at `layers.21.output`. Another 120 tensors were unpaired. Each rank reported 414 nodes and 50 communication events. See the [recorded measurements](results/compiler.json).

## Graph debugger

Run the [Qwen debugger walkthrough](debugging.md) and verify the first changed node and both native comparisons. The offline suite also tests synthetic Qwen2 and Qwen3 checkpoints, matrix snapshots, invalid inputs, HTML escaping and interactive stepping.

## Framework parity

See the [six measured Metal configurations](parity.md#measured-results) and [raw parity summaries](results/parity.json). The strict FP16 node checks expose differences in Qwen2.5 even when final logits meet the output budget.

## ONNX interchange

Run the [export checks](editing.md#export-and-verify). The edited MLP produced a 64 × 128 matrix with maximum absolute error 2.79e-9. The four-token CPU Qwen2 export produced 151936 logits with maximum absolute error 6.48e-5, relative L2 of 4.06e-6 and the same highest-scoring token as the native executable. Both rejected the wrong input shape. ONNX 1.20.1 checked the graphs and ONNX Runtime 1.27.0 executed them with the CPU provider.

## Failure triage

- For a missing checkpoint, check the revision under snapshots and the linked blob files. The harness never downloads a replacement.
- For shape or token errors, inspect the manifest, tokenizer digest, rank count and capacity. Keep the prompt plus generated positions within the compiled limit.
- For a mismatch, record the source revision, target, precision, input IDs, chunk size, error and expected result. Do not increase the numerical threshold to hide a failure.
- For a stalled launch, stop the test job and inspect rank traces. The local validation launcher has a timeout. See [distributed failure checks](llm.md#validation).
