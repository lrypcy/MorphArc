# Validation and performance

See the [compiler guide](init.md) for architecture, [decoder results](llm.md) for the seven-case model suite and [raw model data](results/smollm2.json) for token IDs, error thresholds and timings.

## Native runtime on Qwen

The same Apple M1 Pro ran revision `c1d4902` (A) and the C++ rank controller (B) in A/B/B/A order. Each profile used the same local FP16 weights, five input IDs and eight generated tokens. Each fresh session ran one warmup followed by five timed generations. The table pools ten generations per revision. TTFT is the median time to the first token. Decode throughput divides 70 subsequent tokens by their total time. Loading, tokenization, reference inference and per-rank tracing were outside the timed region. See [raw samples](results/runtime.json) and [reproduction steps](testing.md#native-runtime-comparison).

| Model | Ranks | TTFT A → B (ms) | Decode A → B (tokens/s) | Change | Worst relative L2 vs FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 2 | 67.31 → 62.52 | 23.67 → 24.67 | +4.2% | 0.017236 |
| Qwen3-1.7B | 1 | 59.47 → 57.58 | 32.65 → 33.27 | +1.9% | 0.012329 |
| Qwen3-1.7B | 2 | 98.03 → 100.23 | 15.56 → 16.62 | +6.8% | 0.019815 |

All logit arrays matched exactly between revisions for full prefill and five cached positions per profile. All 18 top-1 predictions matched the saved Transformers FP32 outputs. The eight generated IDs and ordered operation names, positions and layer IDs matched on every rank. The Qwen3 TP2 median TTFT increased by 2.19 ms. Short runs on a shared chip vary with system activity. Treat these numbers as local observations.

The separate TP2 debugger compared the final prefill logits to FP32. Relative L2 was 0.002571 for Qwen2.5 and 0.001823 for Qwen3. Qwen2.5 had 17 of 316 aligned tensors above the intermediate 0.02 threshold, starting at `layers.21.output`, and 120 unpaired tensors. Qwen3 had zero of 424 above threshold and 140 unpaired. Each Qwen2.5 rank reported 414 nodes and 50 communication events. Each Qwen3 rank reported 538 nodes and 58 communication events.

## Compiler pass latency

The same Apple M1 Pro ran the default pass pipeline on chains of 1 × 16 ReLU operations with CPython 3.14.3. Each row reports the median of five measurements after one warmup per implementation. Timing includes pipeline construction, verification in the passes, Python boundary costs and the three IR snapshots. It excludes initial graph construction, MLIR emission, LLVM, loading weights and executing the model. These chains stress traversal and memory planning. The ratios describe this workload only.

| Live nodes | Python at `9ffeb03` (ms) | C++20 Release via Python (ms) | Ratio |
| ---: | ---: | ---: | ---: |
| 100 | 2.838 | 0.126 | 22.5× |
| 1,000 | 27.785 | 1.042 | 26.7× |
| 10,000 | 307.249 | 13.188 | 23.3× |

Run the [compatibility comparison](testing.md#native-compiler-regression) to reproduce both versions. See the [recorded measurements](results/compiler.json) for the deployment checks.

## Matrix graph baseline

The following dispatch measurements used one Apple M1 Pro, LLVM 22.1, Apple Clang 17, Python 3.14.3, NumPy 2.5.2 and a Release build. Reproduce with the README build and the [deployment commands](init.md#native-dispatch-deployment). Both native targets passed separate-process replay. A zero latency budget was rejected. Clang reported an overridden target triple and the resulting libraries loaded locally.

Each candidate had one warmup and 21 timed runs. Medians include allocation, copies and synchronization. They exclude compilation, tuning and file I/O. The randomly initialized residual MLP tests numerical agreement with NumPy at rtol 1e-4 and atol 1e-5. It cannot measure trained model quality.

| Path | Median (µs) | NumPy in same run (µs) | Max absolute error |
| --- | ---: | ---: | ---: |
| [CPU](results/cpu.json), tile 256 | 178.917 | 89.292 | 5.59e-9 |
| [Metal](results/metal.json) | 2149.833 | 88.417 | 7.45e-9 |

The CPU kernel uses 4 × 16 NEON accumulators on aligned columns and handles tails with vector and scalar operations. The earlier unblocked implementation measured 748.917 µs. Arena reuse reduced allocation from 590848 to 361472 bytes on this graph. Metal caches the pipeline in process and copies buffers per operation. Small graphs pay for each synchronization.

For src/examples/dynamic.json at B=7, the loop target selected 32 columns in ikj order. One warmup and five measurements gave a median of 44.833 µs with maximum absolute error 7.45e-9. Reusing the SQLite schedule gave 44.333 µs. The two-worker VM matched NumPy exactly on this sample. These observations do not establish a throughput advantage over other compilers.

## Cost model

For each node take the larger of work divided by peak compute rate and minimum bytes divided by bandwidth. Use decimal GFLOP/s and GB/s. Count matrix multiplication as 2mnk operations and approximate elementwise and transcendental work with fixed weights. Add a launch cost to each node and advance a serial clock. The hypothetical 100 GFLOP/s, 50 GB/s and 2 µs profile gives 104.42624 µs for the residual MLP. It excludes cache behavior, parallel execution and transfer amplification. The dispatch Perfetto trace accumulates measured call durations and omits gaps between calls.

## Remaining work

Priorities include persistent Metal buffers, transfer profiling, multi-host tests and subgroup communication. General model import, arbitrary-rank tensors, CUDA/NPU targets and production serving are outside this release. CI runs CPU tests on macOS. Run the device suite separately with GPU access.

## Release checks

The Release build and CTest passed locally. With TEST_METAL=1, both native test executables and all 57 Python tests passed. Both ranks rejected mismatched requests and missing artifacts. After the seven-case decoder suite, a separate six-rank hybrid replay reproduced all eight expected token IDs.
