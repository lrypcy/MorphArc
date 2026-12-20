# Deploy Qwen locally

For Python imports and module commands, follow the [source setup](development.md#source-layout) once per shell.

MorphArc accepts dense, full-attention Qwen2, Qwen2.5 and Qwen3 text checkpoints in Hugging Face safetensors format. The profiles below use one Apple Silicon host. The tensor-parallel example uses two processes on the same chip. Ollama GGUF, Qwen-VL, MoE, Qwen3.5 and sliding-window attention are outside this implementation.

## Try the deployed models

Run from the repository root. The smoke harness (`src/examples/qwen_smoke.py`) prints the actual command, response, output IDs, first-token time and elapsed time for each case. It stops on an unexpected response, worker error or rank count.

```bash
python3 src/examples/qwen_smoke.py
```

| Directory | Source | Target | Context | Smoke check |
| --- | --- | --- | ---: | --- |
| build/qwen3-metal | Qwen3-1.7B | Metal FP16 | 1024 | Arithmetic answer equals 42 |
| build/qwen25-tp2 | Qwen2.5-0.5B | Metal FP16, TP2 | 512 | Continuation starts with Paris |
| build/qwen2-cpu | Qwen2-0.5B-Instruct | CPU FP32 | 512 | Answer equals Beijing |

To use your own prompt, call the runtime directly. The output is JSON. First-token timing starts after session creation. The harness also measures wall time including imports, integrity checks and model loading.

```bash
python3 -m morpharc_llm run build/qwen3-metal --chat "Explain a compiler in one sentence." --tokens 64
mlx.launch --backend ring -n 2 -- python3 -m morpharc_llm run build/qwen25-tp2 --distributed --prompt "The capital of France is" --tokens 12
python3 -m morpharc_llm run build/qwen2-cpu --chat "What is the capital of China?" --tokens 16
```

For a direct comparison against the original Transformers checkpoint, see [framework parity and rank debugging](parity.md).

## Rebuild and verify

Complete the [Release build](index.md#build) first. Metal profiles require MLX and a GPU. The validation script (`src/examples/validate_qwen.py`) pins local revisions and reads the default Hugging Face hub cache or --hub. It does not download weights. Allow about 6 GiB for the three outputs plus temporary memory and disk headroom. Use --case qwen2-cpu to test only the native path.

```bash
python3 src/examples/validate_qwen.py
```

The script compiles missing directories, checks existing deployment profiles, compares full logits to a NumPy reference and checks greedy generation and rank traces. It writes build/qwen-results.json and per-rank traces. Reuse a bundle only with its original source revision. For another compatible snapshot, supply a local directory and a new destination.

```bash
python3 -m morpharc_llm plan "$SOURCE" --capacity 512
python3 -m morpharc_llm compile "$SOURCE" build/new-model --capacity 512
python3 -m morpharc_llm verify build/new-model "$SOURCE" --ids 9707,11,1879,0 --chunk 2
```

## Implementation boundaries

- [Qwen2 attention](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py) uses Q/K/V projection biases. MorphArc splits each bias with its projection and packs the three local vectors in Q/K/V order. Qwen2.5 uses the same architecture tag.
- [Qwen3 attention](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py) normalizes each query and key head before RoPE. The scale vectors are replicated across lanes. Query width is the head count times head dimension and can differ from residual width.
- Version 2 Qwen plans carry these operands and generation EOS IDs. Existing Llama plans retain version 1. The CPU executable uses a specialized LLVM call sequence. Metal uses the rank plan and MLX. The reference reads large embeddings by row and scores the vocabulary in blocks of 4096.
- The tokenizer supports the tested NFC, Split and ByteLevel BPE configuration. Use --prompt for raw continuation and --chat for one instruction turn. Qwen3 chat uses a non-thinking prefix. Qwen2 chat supplies a default system message unless --system overrides it. Literal control markers inside user text are ordinary bytes. Arbitrary template execution, tool use, sampling and multi-turn chat are unsupported.
- Verification checks fixed token IDs and cached decoding against an internal NumPy implementation. The smoke prompts check the tokenizer and generation together. These short tests do not measure general model quality.
