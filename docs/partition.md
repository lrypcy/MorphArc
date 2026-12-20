# Graph partitioning, linking and checkpoint resharding

Use a **partition** to compile ranks separately, **link** to deploy them as one model, **reshard** to change weight placement, and **merge** to recover dense weights. The public entry points live in `morpharc` and `src/tools/morpharc`. Start with a [Release build](index.md#build). Use new output paths for each run.

## Deploy two Qwen stages

The example starts from the [Qwen2.5 TP2 deployment](qwen.md). You can also use the root directory of a supported Hugging Face safetensors checkpoint. For Qwen3-1.7B use a cut at layer 14 and a capacity of 1024. Cuts are zero-based indices of the first layer in each subsequent stage. With no cuts, `--pp N` divides the blocks as evenly as possible.

```bash
export PYTHONPATH="$PWD/src/python"
arc=src/tools/morpharc
src=build/qwen25-tp2
work=$(mktemp -d "$PWD/build/split.XXXXXXXX")
ids=785,6722,315,9625,374

$arc partition "$src" --cuts 10 --capacity 512 --out "$work/plan"
$arc compile-part "$src" --plan "$work/plan" --rank 0 --out "$work/front"
$arc compile-part "$src" --plan "$work/plan" --rank 1 --out "$work/back"

$arc run-part "$work/front" --ids "$ids" --out "$work/hidden.npy"
$arc run-part "$work/back" --inputs "$work/hidden.npy" --out "$work/logits.npy"
$arc link "$work/back" "$work/front" --out "$work/linked"
mlx.launch --backend ring -n 2 -- python3 -m morpharc_llm run "$work/linked" --distributed --ids "$ids" --tokens 8
$arc visualize "$work/linked" --ids "$ids" --out "$work/ranks.html"
```

The two compile jobs can run in either order. Each needs the plan, the same source files and a matching compiler. Each independent deployment needs only its own output directory, the runtime and Metal. The first stage accepts token IDs. A middle stage accepts and returns a finite matrix of shape `[tokens, hidden_size]` in the deployment dtype. The last stage returns logits for the last token. The file handoff uses NumPy arrays with pickle disabled.

`run-part` processes one fresh prefix with one tensor lane. Use the linked runtime for a persistent KV cache, autoregressive decoding or multiple tensor lanes. Linked stages pass activations through Ring. The file handoff is outside the linked inference path. See [distributed execution](llm.md) for rank files and launch requirements.

## Python API

```python
import morpharc as arc
from pathlib import Path
from tempfile import mkdtemp

root = Path(mkdtemp(dir="build"))
src = Path("build/qwen25-tp2")
ids = [785, 6722, 315, 9625, 374]
plan = arc.partition(src, root / "plan", cuts=[10], capacity=512)
front = arc.compile_part(src, plan, 0, root / "front")
back = arc.compile_part(src, plan, 1, root / "back")
hidden = arc.run_part(front, ids)
logits = arc.run_part(back, hidden)
linked = arc.link([back, front], root / "linked")
arc.visualize(arc.load(linked), root / "ranks.html", ids=ids)
dense = arc.merge(linked, root / "hf")
tp = arc.reshard(dense, root / "tp", tp=2, capacity=512)
```

Use `src/tools/morpharc merge "$work/linked" --out "$work/hf"` to restore a Hugging Face checkpoint. Use `src/tools/morpharc reshard "$work/linked" --tp 2 --out "$work/tp"` for a direct layout change. The latter skips the intermediate dense checkpoint. Combine `--tp 2 --pp 2` for four ranks when the model dimensions support it. One rank is one process. Physical device assignment belongs to the launcher.

## Inspect the deployment

Open the generated HTML locally. It defaults to the full model. **Subgraphs** shows the stages, local layers, tensor lanes, weight bytes and reserved KV capacity. Select a rank to open the local graph. **Communication** pairs send and receive by peer and aligns collectives by operation. Select an event to open its node. Durations are local synchronized measurements and can include waiting for another stage. The payload is the logical contribution, counted once per endpoint. It does not measure physical link traffic.

Pass explicit IDs or a prompt to `visualize` for a live Metal capture. A static graph alone has no measured traffic. Use [framework parity](parity.md) to include tensor differences in the same report. The [validation harness](testing.md#partition-round-trip) writes both reports without embedding weights or raw activations.

## Contracts and failure handling

- The C++ partitioner lowers each rank from the same decoder configuration. A port records rank, half-open layer interval, hidden width, bytes per element and ordered instructions. Rank equals stage times TP plus lane. The plan binds source digests, configuration, tokenizer and layout.
- Each compiled decoder part contains `part.json`, one packed safetensors file and an optional tokenizer. The linker rechecks executable programs, shapes, digests, source agreement and rank coverage. It emits an ordinary deployment manifest in rank order. Each link records source, peer, operation, instruction index, layer and element count. Peer `-1` denotes a collective. Counts describe a hidden vector or a vocabulary slice. The runtime derives the actual prefix size.
- A linked bundle reuses immutable rank payloads through hard links when available and copies otherwise. Moving or removing the original directory leaves the linked bundle usable. In-place writes to shared inodes affect both paths. Rebuild into a new directory for edits. Digests catch accidental changes and do not authenticate untrusted artifacts.
- C++ maps verified source shards read-only. It intersects each destination rectangle with source rows or columns, checks replicated regions byte for byte and writes stripes of up to 4 MiB or one wider row. This is a scratch-buffer bound. File mappings and the OS page cache also consume memory. Initial HF conversion uses bounded NumPy row slices. Publication uses a temporary sibling directory and a final rename. Leave space for input and output together, including duplicated tied embeddings at opposite pipeline ends.
- Dense Llama, Qwen2 and Qwen3 follow the [decoder contract](llm.md). Input HF weights may be BF16, FP16 or FP32. The default deployment precision is FP16. Packed Metal layouts retain FP16 or FP32. INT4 and native CPU bundles are rejected. Merge unfuses QKV, biases and gate/up, restores tensor names and writes `model.safetensors`, configuration, and any available tokenizer and generation EOS settings. Tied embeddings are stored once. Merge preserves deployed values. Any precision discarded during the original cast is lost. Optimizer state, training metadata and arbitrary HF sidecar files are outside the format.

## Static FP32 graphs

For a static matrix graph, cuts count live SSA instructions after dead-code removal. The C++ partitioner tracks all named values crossing a boundary, including fan-out and edges that skip stages. Supply a Graph object, static JSON or tensor assembly. Each segment exports a MARC v1 program and inspectable JSON per live result. Shared calculations can repeat when multiple results are requested because MARC v1 has a single result register.

```bash
arc=src/tools/morpharc
src=src/examples/mlp.json
work=$(mktemp -d "$PWD/build/segments.XXXXXXXX")
$arc partition "$src" --cuts 3 --out "$work/plan"
$arc compile-part "$src" --plan "$work/plan" --rank 0 --out "$work/a"
$arc compile-part "$src" --plan "$work/plan" --rank 1 --out "$work/b"
$arc link "$work/b" "$work/a" --out "$work/full"
$arc visualize "$work/a/result-0.json" --out "$work/front.html"
$arc visualize "$work/full/graph.json" --out "$work/full.html"
```

`arc.run_part(segment, named_arrays)` returns a dictionary of FP32 arrays. With the CLI, use `run-part "$work/a" --inputs inputs.npz --out "$work/a.npz"` followed by `run-part "$work/b" --inputs inputs.npz "$work/a.npz" --out "$work/b.npz"`. Input archives must have distinct keys. The linker rechecks segment bytecode and boundary shapes, reconstructs the SSA graph and emits `graph.json` and `program.marc`. These local VM segments have no Ring events.
