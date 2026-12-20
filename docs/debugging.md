# Graph debugger

For Python imports and module commands, follow the [source setup](development.md#source-layout) once per shell.

## Contract

For rank-local Metal graphs and communication, use [framework parity](parity.md). The CPU interpreter accepts a matrix JSON program or a trusted single-rank FP32 decoder bundle. It uses the same named operations for inspection, step execution, graph diffs and HTML. Each decoder operation consumes a full prefix. Nodes expose their data dependencies, shape, dtype and parameters. The interpreter reads the packed checkpoint without changing it. CPU compilation emits a new native schedule and keeps the original weight layout.

## Acceptance checks

- Print the Qwen graph and inspect query, key, value, RoPE, causal attention, residual and feed-forward nodes. Step over one node at a time, with optional capture and filtering.
- Replace one layer's SiLU with ReLU on a copy. The first changed tensor must be that activation. Compare the original and edited versions against their own native code. Verify last-position logits with relative L2 at most 0.001 and matching top-1 on the demonstration input.
- Compare aligned tensors. Mark operations fused into native kernels as unavailable where the native path has no separate output. Never substitute interpreter results for native observations.
- Preserve the original graph, read-only weights and normal inference ABI. Reject unsupported edits or targets. Test finite values, shape changes, invalid inputs, fusion, serialization and graph names containing markup.
- Start the local viewer at the whole-model overview. Preserve selection across the layer graph and tensor table. Locate the first numerical difference and distinguish deliberate edits from native rounding errors. The report contains aggregate statistics, not weights or tensor dumps.

## Run the Qwen walkthrough

From the repository root, complete the [Release build](index.md#build). If the CPU bundle is missing, prepare it from the [local Qwen checkpoint](qwen.md) with `python3 src/examples/validate_qwen.py --case qwen2-cpu`.

```bash
bash src/examples/debug_qwen.sh
```

Open the [local report](http://127.0.0.1:8766/) on the same computer. The harness prints the typed graph and timing for layer 12, evaluates all layers, changes one activation, compiles both versions and checks their results. It writes the transcript to `session.log` and serves only the `web` directory of a fresh run under `build/`. Press Ctrl+C to stop serving. The standalone `web/index.html` continues to work offline. To choose a bundle, zero-based layer and port, use `bash src/examples/debug_qwen.sh build/qwen2-cpu 12 8767`.

| View | What to do |
| --- | --- |
| Overview (default) | Scan the layer-by-operation grid. Teal marks values within tolerance, warm colors mark divergence and gray marks unavailable comparisons. A diamond marks a graph edit. |
| Layer graph | Click **First difference** or double-click a cell. Follow inputs and consumers, change layers or fit the graph to the viewport. |
| Node table | Scan shapes and interpreter statistics. Search by name or operation. Switching views keeps the selected node. |

Select **Edit** for the effect of the change. **Original CPU** and **Edited CPU** each compare a native build with its own interpreter. Use **Dark mode** to toggle the palette. Matrix models open directly on their dependency graph.

## CLI

Use `src/tools/morpharc` or `python3 -m morpharc`. Give each output a fresh path. The following commands use the same five token IDs as the walkthrough.

```bash
model=build/qwen2-cpu
ids=785,6722,315,9625,374
src/tools/morpharc inspect "$model" --graph --length 5
src/tools/morpharc run "$model" --ids "$ids" --trace --filter 'layers.12.*'
src/tools/morpharc run "$model" --ids "$ids" --step
src/tools/morpharc diff "$model" --edits src/examples/debug-qwen.json
src/tools/morpharc run "$model" --ids "$ids" --compiled --edits src/examples/debug-qwen.json
src/tools/morpharc compare "$model" --ids "$ids" --per-node
src/tools/morpharc debug "$model" --ids "$ids" --layer 12 --edits src/examples/debug-qwen.json --out build/qwen-report.html --web
```

During stepping, press Enter to advance, type `p` to print the current value or `q` to exit. A trace filter changes printing only. Use `--tensor layers.12.activation` to inspect one captured value or `--dump-tensors build/trace.npz` to save all observed values locally. Treat these files as sensitive. The interpreter limits a capture to 512 MiB. Prefer shorter prefixes or streaming steps for large models.

Use `edit MODEL --replace layers.12.activation=relu --out build/change.json` to save a decoder recipe for `--edits`. Decoder recipes support layer-local SiLU and ReLU plus positive finite `eps` and `theta` attributes. Matrix edits use the [matrix recipe format](editing.md) and save a new matrix program. The debugger preserves public signatures.

```bash
src/tools/morpharc opt src/examples/mlp.json --print-ir-before-all --print-ir-after-all
src/tools/morpharc compile src/examples/mlp.json --emit asm
src/tools/morpharc compile build/qwen2-cpu --edits src/examples/debug-qwen.json --emit mlir
src/tools/morpharc visualize src/examples/mlp.json --out build/mlp.html
```

The matrix pipeline records common subexpression elimination, fusion and arena planning. The decoder records one lowering to the rank schedule. Inspect `passes`, `mlir`, `lowered`, `llvm` or `asm` with `compile --emit`. Decoder assembly covers the generated schedule and calls into external kernels. The `kernel` view aliases MLIR. The `runtime` view shows the decoder rank plan or optimized matrix graph. Use `visualize` for structure alone and `debug` for measured differences.

## Python

```python
import morpharc as arc

model = arc.load("build/qwen2-cpu")
ids = [785, 6722, 315, 9625, 374]
model.print_graph(length=len(ids), layer=12)
for step in arc.Interpreter(model).steps(ids):
    if step.node.name == "layers.12.activation":
        print(step.trace())
        break

edited = model.replace_op("layers.12.activation", "relu")
print(model.diff(edited, length=len(ids)))
before = arc.Interpreter(model).run(ids, capture_intermediates=True)
after = arc.Interpreter(edited).run(ids, capture_intermediates=True)
print(after.tensor("layers.12.activation").shape)
change = arc.compare(before, after)
print(change.first)
original_cpu = arc.compare(before, model.compile(), ids)
compiled = arc.Compiler().compile(edited)
print(compiled.dump("mlir"))
edited_cpu = arc.compare(after, compiled, ids)
assert original_cpu.passed and edited_cpu.passed
arc.visualize(model, "build/python-report.html", length=len(ids),
              edited=edited, reference=before, modified=after,
              mutation=change, native=original_cpu, edited_native=edited_cpu)
```

## Interpret results

The debugger uses the left tensor as the reference. Relative L2 is the norm of the difference divided by the larger of the reference norm and 1e-9. A comparison passes when all paired tensors and the output are finite and within the limit, and output top-1 agrees. Top-k overlap ignores order. The first difference follows graph order. Unpaired values are counted separately. Elapsed times include instrumentation overhead. Captured bytes sum tensor payloads and exclude temporary allocations.

With one model argument, `compare` checks interpreter against native execution. Supplying a second model or edits compares two interpreted graphs. The command exits nonzero on a mismatch. The `debug` command treats an intentional edit as an experiment and requires both native comparisons to pass.

On one Apple M1 Pro, Qwen2-0.5B-Instruct processed the raw prefix `The capital of France is` once per path in FP32. This correctness check used no warmup. The first changed tensor was `layers.12.activation`, shape 5 × 4864. Its minimum moved from −0.27846 to 0. The generated call changed from `@arc_ffn` to `@arc_ffn_relu`.

| Comparison | Paired tensors | Maximum absolute logit error | Relative L2 | Top-1 IDs |
| --- | ---: | ---: | ---: | --- |
| Original vs edited interpreter | 436 | 2.14856 | 0.0973872 | 32671 → 12095 |
| Original interpreter vs CPU | 340 | 4.673e-5 | 2.47272e-6 | 32671 → 32671 |
| Edited interpreter vs CPU | 340 | 5.53131e-5 | 2.50372e-6 | 12095 → 12095 |

Each row covers 151936 final-position logits. All three top-five sets matched. Online attention and fused residual projections leave four tensors per layer without separate native observations (`scores`, `probabilities`, `o_proj`, `down_proj`). Those 96 tensors remain unpaired. These checks establish parity for this input only. The CPU debugger requires one FP32 rank. Metal and distributed deployments support [synchronized capture and step replay](parity.md).
