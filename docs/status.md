# Validation and performance

See the [compiler guide](init.md) for architecture, [decoder results](llm.md) for the seven-case model suite and [raw model data](results/smollm2.json) for token IDs, error thresholds and timings.

## Optimization results

One Apple M1 Pro ran C++ VM tests and local FP16 MLX 0.31.0 ranks. These [measurements](results/optimization.json) use [the profiling study](#hardware-profile-validation) for initial estimates. The matrix search benchmarks the CPU VM directly. Its GPU-derived initial estimate is only a search heuristic.

The 128 × 512 gated graph used three warmups and 31 timed executions per candidate. The new passes reduced the four live instructions to ReLU and fused SiLU-multiply. Both graphs used 786432 arena bytes. Against the one-worker default pipeline, median VM latency fell from 188.417 to 162.125 µs. In reverse order, the candidate measured 172.792 µs and the reference 183.500 µs. Maximum absolute error against NumPy was zero. A separate branch fixture reduced the arena from 75 to 60 FP32 elements by changing evaluation order.

### Prediction accuracy

Six training runs produced nine rank traces. Qwen2.5-0.5B used single rank, PP2 cut 10 and TP2. Qwen3-1.7B used one rank. All four ran with five input tokens and the two base configurations also ran with three. Each run measured five eight-token generations after one warmup. Six independent holdouts covered the four five-token cases and two new four-token prefixes. A temporary disk-space failure interrupted PP2 repacking. Retrying after space became available completed both outstanding layouts. [Raw timings and predictions](results/predictors.json) distinguish each sample.

| Prefix and metric | Analytical MAPE | Operator MAPE | Ridge MAPE |
| --- | ---: | ---: | ---: |
| Five tokens, time to first token | 63.72% | 2.54% | 2.84% |
| Five tokens, decode throughput | 62.78% | 6.55% | 6.93% |
| Four tokens, time to first token | 63.11% | No match | 8.09% |
| Four tokens, decode throughput | 83.03% | No match | 2.92% |

MAPE is mean absolute percentage error against the measured holdout. The four-token interpolation has only two examples. It cannot establish generalization to new model families or long contexts. Operator attribution uses synchronized traces for relative prices and uninstrumented runs for normalization. The measured five-token prefill relative L2 against FP32 was at most 0.002572. Qwen2.5 had 5 intermediate alerts on single rank and PP2, and 17 on TP2. Qwen3 had none. Strict node gating was disabled.

### Layout selection

Using the 700 MiB per-rank limit, a search compared Qwen2.5 TP2 with PP2 cut 12. The latter completed in 140.28 ms versus 370.49 ms but diverged on the sixth generated ID (7772 versus 10723). Both passed the prefill tolerance. The generated-token gate rejected PP2 for this reference.

With PP2 cut 10 as reference, both cuts produced identical eight-token sequences. The initial measurements favored cut 12 at 134.05 ms versus 202.24 ms. Reversing the order favored cut 10 at 129.15 ms versus 159.05 ms. The final guarded search retained cut 10 at 126.38 ms versus 146.62 ms. These short runs do not support a stable speedup claim for either cut. The [selection policy](optimization.md#verify-the-winner) requires a successful reverse-order check before replacing a reference.

## Hardware profile validation

One Apple M1 Pro running MLX 0.31.0 used two local Ring processes on the same chip. The [initial capture](results/profile-first.json) used three warmups and eleven samples. Its 64 KiB round-trip error was 20.49%. A [second capture](results/profile-samples.json) used five warmups and 21 samples per probe. Replaying it produced byte-identical artifacts. The measured round trip was 194.17 µs against a prediction of 172.45 µs, an 11.18% error.

| Effective parameter | Second capture |
| --- | ---: |
| FP32 GEMM | 3276.38 GFLOP/s |
| FP16 GEMM | 3601.37 GFLOP/s |
| Streaming traffic | 141.02 GB/s |
| Incremental dispatch | 3.25 µs |
| Local Ring link | 5.67 GB/s |
| One-way intercept | 74.67 µs |
| Recommended working set rounded down | 12124 MiB |

The [Qwen study](results/profile-qwen.json) used the second capture and the same five input IDs, eight generated tokens, one warmup and five repetitions as the [illustrative study](#cost-model-validation). The second round ran in reverse order. Generated IDs matched between rounds for each configuration. The table compares predictions to the same fresh second-round measurements.

| Model | Profile TTFT ms | Measured ms | Profile tok/s | Calibrated tok/s | Measured tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 single | 7.95 | 18.21 | 126.64 | 100.38 | 114.83 |
| Qwen2.5 PP2 cut 10 | 8.18 | 23.05 | 123.15 | 91.24 | 91.04 |
| Qwen2.5 TP2 | 16.31 | 61.41 | 61.82 | 35.92 | 36.14 |
| Qwen3 single | 25.56 | 50.03 | 39.29 | 42.08 | 42.34 |

| Mean absolute percentage error | Illustrative rates | Measured rates | Measured rates plus workload calibration |
| --- | ---: | ---: | ---: |
| TTFT | 48.02% | 60.79% | 1.24% |
| Decode throughput | 37.41% | 30.95% | 3.51% |

The measured profile improved average raw throughput predictions while worsening TTFT. The largest raw throughput error was 71.05% for TP2. The single-rank Qwen2.5 throughput error increased from 10.29% to 12.59% after calibration. Short synchronized microbenchmarks do not capture every dispatch and collective in the decoder. Treat the local link estimate as approximate. The calibrated results measure repeatability on four known workloads. See [reproduction instructions](testing.md#hardware-profile-checks).

## Cost model validation

The [cost model](cost.md) used the illustrative shared-device rates and a separate fitted ratio per workload and phase. One Apple M1 Pro running MLX 0.31.0 executed all FP16 workloads. Two ranks ran as local processes on the same chip. Each run used five input IDs, eight generated IDs, one warmup and five timed requests. TTFT is the median time to the first token. Throughput divides the 35 cached tokens by total cached time. The calibration round ran in table order and the second round in reverse. Every pair produced identical token IDs.

| Workload | Raw TTFT ms | Fitted ms | Measured ms | Raw tok/s | Fitted tok/s | Measured tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B single | 11.33 | 18.67 | 18.03 | 88.90 | 111.21 | 112.20 |
| Qwen2.5-0.5B PP2 cut 10 | 11.39 | 24.71 | 21.99 | 88.43 | 89.03 | 92.73 |
| Qwen2.5-0.5B TP2 | 14.72 | 62.48 | 62.62 | 68.58 | 34.42 | 34.80 |
| Qwen3-1.7B single | 36.18 | 50.44 | 49.96 | 27.76 | 40.68 | 41.90 |

Across four workloads, mean absolute percentage error against the second round fell from 47.36% to 4.29% for TTFT and from 39.05% to 2.22% for throughput. PP2 TTFT still differed by 12.37%. Each scope used one calibration run, so the fitted value reproduces its first measurement. This tests repeatability at a fixed workload. It says little about new prompt lengths, other devices or unseen architectures. See [timing samples](results/cost.json) and [reproduction instructions](testing.md#cost-model-checks).

A subsequent [cut sweep](results/cost-cuts.json) applied the cut 10 calibration to cuts 10, 12 and 14. All predicted 89.03 tokens/s because their aggregate serial work and transfer size were equal. With top K set to one, the tie rule retained all three. They measured 89.91, 71.04 and 87.38 tokens/s respectively. Cut 20 exceeded the 700 MiB per-rank limit. All executed cuts produced the same eight IDs and passed the FP32 output check with relative L2 of 0.002374. Each had five intermediate alerts at 0.02 with strict node gating disabled. The difference from the earlier sweep below illustrates variability in short timing runs. Use measurements to select the cut.

## Qwen2.5 pipeline sweep

A [guarded sweep](experiments.md#guarded-parameter-sweeps) varied the first layer of the second stage on one Apple M1 Pro with two local MLX Ring ranks. All trials used FP16, a capacity of 512, the same five input IDs, one warmup and five timed eight-token generations. The 700 MiB per-rank limit covers estimated resident weights and reserved KV cache. The successful manifests agreed with those estimates. Generation time excludes packing, startup and parity checks.

| Cut | Peak planned MiB per rank | Median TTFT ms | Decode tokens/s |
| ---: | ---: | ---: | ---: |
| 10 | 661.36 | 22.22 | 91.70 |
| 12 | 603.98 | 26.17 | 88.53 |
| 14 | 661.36 | 30.50 | 82.02 |
| 20 | 833.52 | Excluded | Excluded |

Cut 10 won this short throughput trial. Repeating the exported configuration yielded 89.01 tokens/s. Cut 12 used less peak rank memory. The small speed gap between these two warrants more trials before drawing a general conclusion. All three candidates and the rerun generated identical IDs. Prefill relative L2 against FP32 was 0.002374. Five intermediate comparisons exceeded 0.02 on each run. The output check passed and strict intermediate gating was disabled. See [raw measurements](results/experiments.json).

## Pipeline round trip

On one Apple M1 Pro, compare an FP16 single-rank deployment with two linked pipeline stages using MLX Ring. The [reproduction steps](testing.md#partition-round-trip) and [raw samples](results/partition.json) include fixed checkpoint revisions, five input IDs, generated tokens and measured transfers. Each layout ran two fresh sessions in A/B/B/A order. Each session ran one warmup and five timed eight-token generations. TTFT is the median of ten first-token times. Decode throughput divides 70 subsequent tokens by their total duration. Compilation, loading, isolated file handoff, tracing and merging are outside the timings.

| Model | Layers per stage | TTFT ms, single → PP2 | Decode tokens/s, single → PP2 | Change | Max relative L2 vs FP32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 10 + 14 | 17.91 → 21.55 | 116.84 → 93.19 | −20.2% | 0.010882 |
| Qwen3-1.7B | 14 + 14 | 49.94 → 53.74 | 42.20 → 34.97 | −17.1% | 0.012329 |

The linked and single-rank FP16 logits were identical for all 12 comparisons. The generated eight-token sequences matched for each model. All top-1 predictions matched FP32. Relative L2 exceeded 0.02 on 5 of 316 aligned Qwen2.5 intermediate tensors and 0 of 424 for Qwen3. There were 120 and 140 unpaired observations respectively. The two send payloads were 8,960 and 20,480 bytes per five-token prefix.

The restored checkpoints matched 290 Qwen2.5 and 311 Qwen3 source tensor names after FP16 conversion, with zero differing elements. The 311 Qwen3 names correspond to 310 unique tensors. All four independently rebuilt stage files matched their initial digests and both isolated prefill results matched the single-rank outputs. The static MLP CLI example also matched the linked VM exactly and differed from NumPy by at most 5.59e-9 with seed 15.

Two local ranks share a single GPU and this test generates one sequence at a time. Local measurements varied with system load. These figures do not establish physical multi-chip speedup or concurrent throughput.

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

The Release build and CTest passed locally. With TEST_METAL=1, both native test executables and all 97 Python tests passed. Both ranks rejected mismatched requests and missing artifacts. After the seven-case decoder suite, a separate six-rank hybrid replay reproduced all eight expected token IDs.
