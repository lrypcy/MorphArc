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

The Release build passed the standalone C++ compiler test and all 52 Python tests with TEST_METAL=1. Two source layout checks exercise the standalone launcher, embedded Web assets and build directory resolution from outside the repository. Coverage includes graph edit rollback, input signature checks, decoder edit rejection, explicit Metal SwiGLU, Qwen head dimensions, tensor-parallel slicing and checkpoint links.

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
