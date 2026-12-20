# Optimization and deployment planning

Keep the original recipe as a measurable reference. Search verified C++ matrix rewrites, memory schedules and VM worker counts. For dense Metal decoders, generate legal TP and PP layouts from the actual model and rank memory constraints. Include per-request KV reservations, shared-device contention and the global collective order. Simulate multiple independent requests and their autoregressive feedback. Use simulation for planning only.

Fit two optional predictors from successful, full-length experiments. One uses synchronized per-rank traces to redistribute the measured uninstrumented time among lowered instructions. The other learns a regularized correction to the analytical phase cost from workload and layout features. Reject mismatched profiles, incomplete traces and invalid numerical inputs. Preserve analytical costs, training provenance, actual timing and measured rankings separately. Never deploy or label a prediction as verified.

Check the native pass semantics and schedules on hand-computed cases. Compare actual outputs against NumPy or the original decoder, check trace order on every rank and evaluate prediction errors on separate inputs. Check the shared and independent resource models and over-budget layouts. Record changes in memory, latency and numerical error.

## Start with a measured pass search

Use the [Release build](index.md#build). The gated example needs no checkpoint. Use a fresh output directory for every search.

```bash
HW=src/examples/hardware/illustrative.json
src/tools/morpharc optimize src/examples/experiments/gated.json \
  --hardware "$HW" --max-workers 2 --measure 16 --out build/gated-search
src/tools/morpharc exp run build/gated-search/best.json
```

The original recipe is trial zero. MorphArc explores the original passes, an empty pipeline, arena coalescing, the default pipeline and alternate orders of simplification, common subexpression elimination, fusion and scheduling. VM candidates vary worker count. Other matrix backends use one worker. Equivalent final graphs with the same planner, target and worker count share a measurement. The search covers a bounded set of whole-graph alternatives. There is no optimality guarantee.

| Optional native pass | Effect and guard |
| --- | --- |
| `simplify` | Remove ReLU after ReLU or fused add-ReLU. Redirect users and retain the original public output name. |
| `fuse_rhs` | Convert `x * silu(gate)` to the existing gated opcode when the SiLU result has only one use. |
| `schedule` | Try two dependency-first traversals of live SSA values. Replan the arena for each order and keep only a strict reduction in bytes. |

The original `cse`, `fuse`, `coalesce` pipeline remains the default. To inspect one candidate, run the pipeline directly and inspect `history` for the IR and arena after each pass.

```python
import morpharc as arc
from morpharc_compiler.pipeline import Pipeline

graph = arc.load("src/examples/gated.json").graph
pipeline = Pipeline()
result = pipeline.run(graph, ["simplify", "fuse_rhs", "coalesce", "schedule"])
for stage in pipeline.history:
    print(stage["name"], stage["after"], stage["bytes_after"])
print(result.schema())
```

## Search decoder layouts

Prepare a [Qwen2.5 deployment](qwen.md) and a [hardware profile](profiling.md). The following command plans four requests sharing the device. It reads model metadata without packing any weights.

```bash
HW=build/local-device/hardware.json
src/tools/morpharc optimize qwen25 --hardware "$HW" --requests 4 \
  --max-ranks 2 --max-rank-mib 700 --out build/planned
src/tools/morpharc estimate build/planned/predicted.json --recipe \
  --hardware "$HW" --requests 4 --out build/requests.html --json build/requests.json
```

The C++ planner considers TP degrees that divide the KV head count, vocabulary and FFN. It varies PP within the rank limit, then generates equal-layer and minimax resident-memory boundaries plus neighboring cuts. For two stages and up to 128 layers it enumerates all cuts. Search supports dense Metal recipes with up to 512 layers and 16 ranks. Packed INT4 resharding is unavailable. The memory check adds one capacity-sized KV allocation per request to each rank's weights and checks both the rank limit and the shared or individual device limit. Reserve additional memory for runtime buffers.

The simulator schedules each request's prefill and subsequent autoregressive steps. Each PP stage depends on its predecessor's transfer. The next token waits for the final synchronization. A shared profile serializes work and transfers. Separate-device profiles allow stage overlap with one shared transfer resource. TP and hybrid execution reserve the entire group because all ranks participate in every collective. The simulation uses mean cached-token costs and aggregated prefill chunks. It assumes simultaneous arrivals, fixed lengths and independent KV caches. It models neither continuous batching nor actual concurrent execution. Simulations allow up to 256 requests and one million request-token-stage combinations. Use the HTML request filter to isolate a sequence. JSON retains all intervals.

```python
import morpharc as arc

hw = arc.hardware.load("build/local-device/hardware.json")
plan = arc.experiments.resolve("qwen25", variant="pipeline")
report = arc.estimate(plan, hardware=hw)
print(report.simulate(4, trace=False))
report.visualize("build/stages.html", requests=4)
search = arc.optimize("qwen25", hardware=hw, max_ranks=2,
                      max_rank_mib=700, requests=4)
print(search["recommended"])
```

## Fit a predictor

Capture a trace by setting `trace=true` on a Metal experiment. A separate synchronized generation follows ordinary timed runs. Expect one fingerprinted Perfetto file per rank. Use the same uncalibrated hardware input for training and prediction.

```bash
src/tools/morpharc exp run qwen25 --set trace=true --set graph=false
src/tools/morpharc train-cost RUN_ID --method operators --hardware "$HW" \
  --out build/operators.json
src/tools/morpharc estimate qwen25 --recipe --hardware "$HW" \
  --predictor build/operators.json --out build/prices.html
```

Replace `RUN_ID` with the run directory or ID. Supply multiple runs to combine observations. The Python equivalent is `arc.train_cost(hw, runs, method="operators", out=path)`. Pass the returned dictionary or file to `arc.estimate` or `arc.optimize` as `predictor`.

- **Operator calibration** checks every rank, instruction, layer, chunk position, length and timing against the lowered program. Runtime attention includes QKV and output projections. SwiGLU includes gate/up and down projections. Their components share the block's price multiplier. Repeated instructions of the same kind share a phase price. A receive includes upstream waiting, so both endpoints use the sender cost. Native rescheduling enforces the collective barriers. A common factor maps each traced phase back to its uninstrumented duration. Multiple runs combine via median factors. This produces an attribution estimate. Synchronized instruction times cannot establish isolated kernel timings. Scope follows [phase calibration](cost.md#calibration-and-search), allowing stage cuts to vary. A missing scope returns raw costs with `calibrated=false`. Search rejects a mix of calibrated and raw candidates.
- **Ridge regression** uses `--method ridge` with at least three distinct workloads per fitted phase. Trace collection is optional. The C++ solver fits the log ratio of measured to analytical latency with standardized features, an unpenalized intercept and a positive ridge penalty (default 0.1). Features include hidden width, layers, prefix, tokens, chunk size, TP, PP, largest stage fraction, first stage fraction and analytical latency. The log correction is bounded to ±4. Predictions for new lengths or topologies require independent validation. This method adjusts totals only.
- Both methods reject duplicate IDs, failed or truncated generations and mixed training hosts, compiler binaries or precisions. Use the recorded architecture and hardware rates to decide whether to retrain after software changes. Do not combine predictors with a phase-calibrated profile. The output keeps raw analytical estimates alongside adjusted data.

## Verify the winner

`search.json` records settings, predictions, exclusions, measured run IDs and rankings. `predicted.json` contains the leading feasible recipe, ordered by estimated makespan, then peak rank bytes and input order. With `--measure K`, the original reference and up to K alternatives run against the same inputs. This is a hard trial limit, including when several cuts tie. Only one request is currently measurable. For matrix graphs, check NumPy and reference agreement. For decoders, require the full greedy token sequence to match and apply any configured parity policy. If an alternative beats the reference by median execution time or median total generation time, run the leader and then the original again. Only a second improvement with matching outputs replaces the reference in `best.json`. The confirmation pair is additional to the initial trial limit. Inspect `selected_index` and `decision` separately from the first-round ranking. Rejected candidates remain visible even when the reference wins. Model load, compilation and tracing are outside the measured interval.

Review the [measured comparison](status.md#optimization-results) and [reproduction instructions](testing.md#optimization-checks) before using these settings for another workload.
