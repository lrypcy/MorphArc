# Framework parity and rank debugging

For Python imports and module commands, follow the [source setup](development.md#source-layout) once per shell.

## Contract and acceptance

Run a trusted local Transformers checkpoint on the CPU in FP32 with eager attention, evaluation mode and no KV cache. Compare exactly the same integer prefix against the deployed decoder. Keep the optional framework in a separate process. Accept a versioned NumPy archive for other converters. Require matching input IDs, finite values and exact shapes. Never substitute a reference tensor at an unobserved kernel boundary.

Instrument the actual MLX session on every rank. Record query, key and value projections, normalization, rotary outputs, attention context, feed-forward boundaries, residuals and the head. Keep fused interiors unavailable. Reassemble TP shards in lane order. Check replicated outputs, reductions, gathers and matching pipeline sends and receives. Compare the final logits with the full-prefix reference and replay the same tokens one at a time with a KV cache. Report top-1, top-k overlap, cosine, maximum absolute error, relative L2, first divergence and worst nodes. Use a 0.02 relative L2 output budget and require top-1 agreement for the two local FP16 examples. Flag intermediate drift separately.

Provide an offline report with the global graph, rank-local dependencies and ordered communication. Distinguish logical payload bytes from wire traffic and local synchronized timings from a shared clock. Exercise missing ranks, bad shapes, nonfinite values, wrong input IDs, communication order, TP sharding, PP transfers and both Qwen families. Verify on one Apple Silicon chip and state physical coverage separately.

## Reproduce the comparison

Use the [Release build](index.md#build), the pinned [Qwen snapshots](qwen.md) in the local Hugging Face cache and an MLX environment with Metal and Ring support. Set `TORCH_PYTHON` to an existing interpreter with PyTorch, Transformers, NumPy and safetensors. These optional imports run only in a separate offline worker. The experiment used PyTorch 2.10.0 and Transformers 5.21.0.dev0. Loading Qwen3 in FP32 requires roughly 6.4 GiB for weights alone. Allow additional memory and free disk space for temporary shards and swap. Run one profile at a time on memory-constrained machines.

```bash
python3 src/examples/parity_qwen.py build/qwen-parity --torch-python "$TORCH_PYTHON"
```

The harness processes one temporary deployment at a time and shares a reference archive across profiles for the same checkpoint. Open `build/qwen-parity/index.html` locally. For a smaller run add `--case qwen25-tp2` or `--case qwen3-tp2`. Use a fresh output directory. The reports include model names, top token IDs, error samples and statistics. Treat them as sensitive when working on private inputs.

To inspect a deployed bundle, set `SOURCE` to the original Qwen2.5-0.5B snapshot directory. This example uses the raw text “The capital of France is” encoded once as integer IDs. The tokenizer and chat template are outside this comparison.

```bash
ids=785,6722,315,9625,374
src/tools/morpharc parity build/qwen25-tp2 --ids "$ids" --source "$SOURCE" \
  --torch-python "$TORCH_PYTHON" --out build/compare.html --json build/errors.json --web
src/tools/morpharc inspect build/qwen25-tp2 --format distributed
src/tools/morpharc run build/qwen25-tp2 --ids "$ids" --rank 1 --trace --filter 'layers.22.*'
src/tools/morpharc run build/qwen25-tp2 --ids "$ids" --rank 0 --step
```

The Metal debugger executes the entire prefix on all ranks before interactive stepping. This keeps every collective in order while the user pauses. Press Enter to advance, `p` to inspect the actual captured tensor and `q` to exit. Omit `--rank` with `--tensor` to read the reassembled value. The logical graph marks attention scores, probabilities and the interior SiLU activation as unobserved. The rank graph shows the fused operations. Metal applies final normalization to the last token only.

```python
import os
import morpharc as arc

model = arc.load("build/qwen25-tp2")
ids = [785, 6722, 315, 9625, 374]
report = arc.parity(model, ids, source=os.environ["SOURCE"],
                    python=os.environ["TORCH_PYTHON"])
print(report.summary["worst"])
print(report.nodes["layers.22.context"])
for step in report.trace.steps(rank=1):
    if step.node.layer == 22:
        print(step.trace())
report.visualize("build/inspect-parity.html")
assert report.passed
```

Use `arc.trace_metal(model, ids)` for capture alone. Each rank exposes `tensors`, `rows` and `events()`. The native CPU debugger also supports `parity` for its final logits and observable tensors. Per-position cached replay and rank views require Metal.

## Interpret the report

- **Overview** opens the logical graph. Select a rank to see actual local shapes, projection contributions and collective outputs. **First difference** jumps to the first paired value above the node limit in the selected graph.
- **Parity** compares prefill and cached logits with the same reference positions. Each cached step consumes the next input token, independent of the previous prediction. KL uses the reference distribution as its first argument. The largest differences table links to global nodes. Peak error coordinates are zero-based.
- **Communication** lists the observed prefill events in program order. Select a cell to open the rank graph. Each column identifies stage and lane. A gather reports its local input size. Transfer times include synchronization and host observation. Cache replay runs without observers. The viewer does not infer simultaneous execution across hosts.
- Output checks require matching top-1 and relative L2 within `--limit` at every available position. The defaults are 0.001 for FP32 and 0.02 for FP16. Set `--node-limit` independently. By default intermediate drift is diagnostic. Add `--strict-nodes` to require intermediate coverage and enforce the node limit on paired logical tensors. Unpaired operations are excluded. The CLI returns failure after writing the diagnostic report if a gate fails.

The reference uses module hooks on the original Transformers class, including inputs to output and down projections. It omits functional rotary operations. The compiler concatenates tensor-parallel shards in lane order, verifies replicated values, checks each collective against the plan, bounds reduction rounding, checks the gathered vocabulary and pairs adjacent pipeline transfers. Hybrid Ring execution includes zero contributions from inactive stages. The input and final logits count toward coverage.

## External references and cross-host replay

For a converted runtime, save a trusted NumPy archive with scalar integer `version=1`, integer vector `input_ids` and floating vector `logits` of shape [vocabulary]. Optional `all_logits` has shape [tokens, vocabulary] and ends with the same vector. Add optional scalar text `framework` and named numeric intermediates such as `layers.0.q_proj` in [tokens, width] order. Use `--reference file.npz` in place of `--source`. Without `all_logits` only the final cached position is checked. A reference archive never loads pickled Python objects.

For a provisioned multi-host Ring job, use the [distributed deployment contract](llm.md#placement-and-communication). Create a fresh capture directory on a trusted shared filesystem. Use identical project and bundle paths, the same manifest and local rank weights on each worker. The following example assumes a two-rank bundle. Apply an external job timeout.

```bash
mkdir build/capture
mlx.launch --backend ring --hostfile hosts.json -- python3 -m morpharc_debug.capture \
  build/qwen25-tp2 '[785,6722,315,9625,374]' build/capture --cached
src/tools/morpharc parity build/qwen25-tp2 --ids 785,6722,315,9625,374 \
  --capture build/capture --reference reference.npz --out build/replay.html
```

Rank capture files contain raw activations and IDs. Keep them private and separate from served HTML. Replay validates the manifest digest, IDs, complete rank set and communication sequence. Local automatic launches use a temporary capture directory and a process-group timeout.

## Measured results

One Apple M1 Pro, MLX 0.31.0, one prefill and five cached positions per configuration, no warmup. All six runs agreed with the PyTorch FP32 reference on top-1 for every position and on the final set of five highest-scoring tokens. See [measured summaries and revisions](results/parity.json).

| Model | Precision | TP × PP | Prefill relative L2 | Worst cached L2 | Paired | Node alerts |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | FP16 | 2 × 1 | 0.002571 | 0.017236 | 316/436 | 17 |
| Qwen2.5-0.5B | FP32 | 2 × 1 | 0.00000575 | 0.00000772 | 316/436 | 0 |
| Qwen2.5-0.5B | FP16 | 1 × 2 | 0.002374 | 0.010882 | 316/436 | 5 |
| Qwen2.5-0.5B | FP16 | 2 × 2 | 0.002571 | 0.017236 | 316/436 | 17 |
| Qwen3-1.7B | FP16 | 1 × 1 | 0.001414 | 0.012329 | 424/564 | 0 |
| Qwen3-1.7B | FP16 | 2 × 1 | 0.001823 | 0.019815 | 424/564 | 0 |

In the Qwen2.5 TP2 FP16 case the first alert was `layers.21.output`. The worst intermediate was `layers.22.context` at 0.05102. Repeating with FP32 reduced its relative L2 to 0.00002495. The FP16 run fails strict node parity. This comparison does not isolate a single kernel as the cause. These short-prefix checks cover multiple processes on one chip. Physical multi-chip speed, cross-host recovery and long-context accuracy remain unverified.
