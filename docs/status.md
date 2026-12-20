# Validation and performance

See the [compiler guide](init.md) for architecture, [decoder results](llm.md) for the seven-case model suite and [raw model data](results/smollm2.json) for token IDs, error thresholds and timings.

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

The Release build and CTest passed locally. With TEST_METAL=1, the native compiler test and all 52 Python tests passed. Both ranks rejected mismatched requests and missing artifacts. After the seven-case decoder suite, a separate six-rank hybrid replay reproduced all eight expected token IDs.
