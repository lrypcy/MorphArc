# Decoder compilation and deployment

For Python imports and module commands, follow the [source setup](development.md#source-layout) once per shell.

## Input contract

For Llama, use a Hugging Face directory with config.json and either model.safetensors or local shards listed in model.safetensors.index.json. Source tensors may be F32, F16 or BF16. The Llama path expects dense bias-free projections, RMSNorm, standard half-rotation RoPE and SiLU gating. It supports MHA, GQA, MQA, tied embeddings and a single optional EOS. One session owns one sequence. Prompt length may vary within the compiled KV capacity.

For Qwen2, Qwen2.5 and Qwen3 text models, see [Qwen deployment](qwen.md). The Qwen paths have separate attention, tokenizer and EOS rules.

The [pinned SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) has 30 layers, width 576, FFN width 1536, nine query heads, three KV heads and 49152 vocabulary entries. The fetch script checks three SHA-256 digests. The bundled tokenizer targets its Digits and ByteLevel BPE rules. It treats special markers as ordinary text and may differ at Unicode boundaries. Supply external token IDs with `--ids 504,3575,282,4649,314`.

## Build and run

Follow the [Release build](index.md) first. Use fresh compile destinations and reuse them for run and verify. The following is a standalone sequence. Skip previously completed fetch or compile steps.

```bash
python3 src/examples/fetch_smol.py build/smol
python3 -m morpharc_llm plan build/smol --pp 2 --devices src/examples/devices.json > build/plan.json
python3 -m morpharc_llm compile build/smol build/cpu-model --target cpu --precision fp32
python3 -m morpharc_llm verify build/cpu-model build/smol
python3 -m morpharc_llm run build/cpu-model --prompt 'Once upon a time' --tokens 8
python3 -m morpharc_llm compile build/smol build/stages --pp 2 --devices src/examples/devices.json
mlx.launch --backend ring -n 2 -- python3 -m morpharc_llm run build/stages --distributed --prompt 'Once upon a time' --tokens 8 --repeat 3 --warmup 1
python3 -m morpharc_llm compile build/smol build/six --tp 3 --pp 2 --capacity 256
mlx.launch --backend ring -n 6 -- python3 -m morpharc_llm verify build/six build/smol --distributed
```

Keep the double dash after launcher options so MLX passes --repeat to the decoder. Set --chunk to bound prefill size. An extra run with --trace build/profile produces one Perfetto file per rank. Metal tracing forces evaluation after each instruction and includes synchronization. Monotonic timestamps from different machines cannot be directly aligned.

## Compiler and runtime contracts

1. ir.py validates head groups, layer coverage, divisibility and precision. The C++ compiler in `src/native/compiler/decoder.cpp` lowers each rank into instructions, weight slices, KV capacity and resident weight bytes. Placement uses the same slice builder to account for projection bias, tied weights and quantization scales.
2. checkpoint.py validates indices, file bounds, offsets and shapes before mapping shards. compiler.py packs Q/K/V and gate/up by rank and publishes the directory after all ranks complete. Each rank reconstructs the plan and checks the local digest. Digests detect corruption. Only load trusted artifacts.
3. The C++ decoder emitter embeds weight offsets, layer IDs and dimensions in MLIR. The Python driver in native.py lowers through LLVM and links C++20 kernels with Accelerate. Output projections include the residual. Online attention maintains a running maximum, denominator and weighted values. The native backend runs FP32 on one rank and prefills token by token. Deploy decoder.so, weights.bin, manifest.json, the Python package, its matching `_morpharc_core.so` in `MORPH_BUILD`, NumPy and optionally tokenizer.json on a compatible host.
4. backend.py executes rank instructions with MLX Metal matrix products, RoPE, RMSNorm, grouped attention and compiled SwiGLU. Each layer allocates KV on first use. Reset changes the logical length, and reads stay within the populated prefix. The Metal package requires MLX at runtime.
5. reference.py recomputes each full prefix from the source weights with dense NumPy operations. It shares config parsing and checkpoint reading with the compiler. Verification checks chunked prefill and cached decoding. The maximum relative L2 is the largest norm of the error divided by max(reference norm, 1e-9) across checked positions.

The [rank debugger](parity.md) attaches a synchronous observer to the Metal session for one full prefix. Standard inference leaves the observer unset.

## Placement and communication

The [native rank controller](runtime.md#rank-execution) runs the instruction stream and issues MLX Ring operations through the CPython adapter. TP3 and larger groups use the same ordered CPU communication stream as hybrid groups.

Rank equals stage × TP + lane. TP must divide KV head count, FFN width and vocabulary size. Embeddings split by vocabulary and sum local contributions. Q, K, V, gate and up split by output row. Output and down projections split by input column. Both reductions precede the residual. Each rank stores its local heads and layers.

Only the last position needs a vocabulary projection. Pure TP greedy generation gathers an eight-byte pair per rank containing a float score and local integer index. Every lane reconstructs the global winner. TP3 on this FP16 model would otherwise contribute 32768 bytes of logits per rank per step. This comparison excludes protocol overhead. Verification keeps the full logits path.

Pure pipeline parallelism sends hidden states between adjacent stages and processes a request sequentially. MLX 0.31 Ring lacks split groups. Hybrid execution uses an identical collective order across ranks. Inactive stages contribute zeros and maintain replicated residuals. Reductions, full-logit tail gathering and token synchronization use the CPU communication stream with explicit evaluation. The first lane of the final stage proposes the token for pipeline runs. All ranks exit on the same EOS. Microbatch overlap is unimplemented.

KV bytes per rank equal 2 × local layers × capacity × local KV heads × head dimension × bytes per element. --budget-mib limits weights plus full KV. Workspace, allocator reserves, compilation peaks, OS and communication memory are additional. --devices accepts per-rank MiB and GB/s. The native placement solver uses dynamic programming over contiguous cuts to minimize the largest ratio of resident bytes to bandwidth within budget. This estimate excludes compute, network and caches. The illustrative 128/256 MiB and 100/200 GB/s profile assigns 7 and 23 layers with 107560704 and 223990656 resident bytes.

For a trusted cluster, provision matching Python, MLX, project paths, manifest.json, each local rank-N.safetensors and any tokenizer.json. Set `PYTHONPATH` to the checkout’s `src/python` directory on each host and provide its matching native extension in `build/` or `MORPH_BUILD`. Each worker regenerates the rank plans when validating a bundle. Align an existing hostfile with the rank and budget order. A two-host command template is `mlx.launch --backend ring --hostfile hosts.json -- python3 -m morpharc_llm run build/stages --distributed --ids 504,3575,282 --tokens 8`. Set an external job timeout. Startup compares manifest and request digests, but a missing peer or pre-group failure can leave others waiting. Physical multi-host execution remains unverified.

## Validation

```bash
ctest --test-dir build --output-on-failure
TEST_METAL=1 ctest --test-dir build -V
python3 src/examples/validate_llm.py build/smol build/bench-new
PYTHONPATH="$PWD/src/python" mlx.launch --backend ring -n 2 -- python3 src/tests/check_ranks.py build/bench-new/pp2
```

Offline tests synthesize two mixed-dtype source shards. The seven-case device suite needs MLX, Metal and about 2.4 GiB for artifacts. It checks launcher errors, counts, per-rank traces, numerical thresholds and fixed tokens for unquantized runs. The two-rank fault test requires both processes to reject mismatched requests and a missing artifact.

## Measurements

One Apple M1 Pro, MLX 0.31.0, NumPy 2.5.2 and LLVM 22.1. The prompt 'Once upon a time' encodes to four tokens. Each case generates eight greedy tokens with one warmup and three timed runs. Time to first token is the median. Decode throughput divides subsequent token count by total subsequent time. Loading, tokenization, compilation and tracing are excluded. These short runs measure regressions on one chip. See [raw results](results/smollm2.json).

| Configuration | First token (ms) | Decode (tokens/s) | Max relative L2 | Top-1 matches |
| --- | ---: | ---: | ---: | ---: |
| Native CPU FP32 | 73.91 | 53.01 | 1.20359e-05 | 11/11 |
| Metal FP32 | 11.84 | 123.97 | 1.42013e-05 | 11/11 |
| Metal FP16 | 10.80 | 171.19 | 0.0159513 | 11/11 |
| FP16 TP3 | 95.93 | 13.20 | 0.0167746 | 11/11 |
| FP16 PP2 uneven | 12.82 | 132.53 | 0.0159513 | 11/11 |
| FP16 TP3 × PP2 | 996.48 | 1.06 | 0.00679203 | 11/11 |
| INT4 layers 20–24, otherwise FP16 | 9.89 | 182.93 | 0.180226 | 8/11 |

All six unquantized runs produced the same eight tokens. The mixed case changed the text. A previous all-layer INT4 trial exceeded the 0.35 threshold with relative L2 of 2.187 and 7/11 matches. The half-open interval selected by --precision int4 --int4-layers 20 25 uses groups of 64 with FP16 scales and biases. Selection used the same small sample, so accuracy on other prompts is unknown. Start with FP16 on Metal.

An earlier 128-token test used NumPy default_rng(28) and prefill chunks of 17. Last-position relative L2 was 5.89e-7 on CPU FP32, 5.33e-7 on Metal FP32 and 0.00152 on Metal FP16. All three agreed on top-1. Long-context quality, continuous batching, cross-host recovery and CUDA/NPU execution remain untested.

The six-rank benchmark stalled during development with mixed communication streams. The ordered version completed the suite on one host. Keep an external timeout when testing new topologies. Failure cleanup in the validation script targets the local launcher process group.
