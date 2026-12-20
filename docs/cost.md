# Cost model

Estimate a static FP32 graph or a dense decoder from verified IR without loading tensor data or starting workers. Use a versioned hardware profile, explicit workload and units. Preserve the existing matrix simulation interface. Report compute, memory traffic, communication, launch overhead and scheduled cost by node, rank and phase. Distinguish reserved bytes from per-forward traffic. Model a single sequence, with the first generated token included in prefill. Reject workloads beyond the KV capacity.

Calibration must use successful local measurements, record their provenance and stay separate from analytical predictions. A measured sweep may opt into shortlisting. Always preserve the reference trial, the memory budget and correctness checks. Retain tied predictions. Validate traffic arithmetic, dependency and communication scheduling, layout changes, calibration and held-out prediction errors. Keep measured throughput separate from estimates.

## Estimate before deploying

Start with the [Release build](index.md#build). The example profile in `src/examples/hardware/illustrative.json` contains hypothetical rates. It does not describe a measured chip. Keep a separate profile per device and runtime. Use new paths for output files.

```bash
HW=src/examples/hardware/illustrative.json
src/tools/morpharc estimate src/examples/mlp.json --hardware "$HW" --workers 2
src/tools/morpharc estimate mlp --recipe --hardware "$HW" --out build/mlp-cost.html
```

The first command costs the input graph. The second resolves the experiment recipe, runs its compiler passes and estimates the optimized graph. Open the HTML locally. It includes the profile, estimates and operation breakdown, with no external scripts.

For the following commands prepare the [Qwen2.5 TP2 bundle](qwen.md). The recipe can describe a different layout without repacking any weights. Use `--set` to change recipe fields.

```bash
src/tools/morpharc estimate build/qwen25-tp2 --hardware "$HW" \
  --sequence-length 5 --decode-tokens 8 --json build/tp2-cost.json
src/tools/morpharc estimate qwen25 --recipe --variant pipeline \
  --set 'layout.cuts=[12]' --hardware "$HW" --out build/pp2-cost.html
src/tools/morpharc exp sweep qwen25-cuts --hardware "$HW" --top-k 1 --dry-run
```

The Python API accepts an IR graph, loaded model, path or resolved recipe. With `PYTHONPATH=src/python` run the following from the repository root.

```python
import morpharc as arc

hw = arc.hardware.load("src/examples/hardware/illustrative.json")
plan = arc.experiments.resolve("qwen25", variant="pipeline")
report = arc.estimate(plan, hardware=hw)
print(report.summary())
print(report.rank_costs())
print(report.bottlenecks(limit=3, phase="decode"))
report.visualize("build/pp2-python.html")
data = report.export()
```

`summary()` reports the predicted latency or generation metrics. `rank_costs()` sums activity on each rank. `bottlenecks()` ranks individual operations by duration and labels the largest contribution. Switch between prefill and mean decode, filter a rank or operation and sort by start time in the Web view. Operation indices distinguish repeated residuals. The exported JSON keeps the analytical schedule and calibration evidence separate. The decoder details record the actual stage boundaries and KV capacity.

## Hardware and schedule

Run the [hardware profiler](profiling.md) to measure the MLX Metal path and local Ring transfers. Review the held-out round-trip error before using these parameters for layout search.

Use a named version 1 profile. Specify positive decimal GFLOP/s in `fp32_gflops` and `fp16_gflops`, decimal **GB/s** in `bandwidth_gbps` and `link_gbps`, nonnegative microseconds in `launch_us` and `link_latency_us`, a boolean `shared` and a positive integer `capacity_mib` in binary MiB.

The C++20 estimator uses these equations for a local operation or a transfer. Time is in microseconds.

```text
compute = flops / (1000 * precision_gflops)
memory  = local_bytes / (1000 * bandwidth_gbps)
network = messages * link_latency_us + transfer_bytes / (1000 * link_gbps)
duration = max(compute, memory) + launches * launch_us + network
```

- **Matrix.** Visit live operations of the verified graph. Charge 2mnk FLOPs per matrix multiply and fixed work per element for pointwise operations. Count input and output bytes once per operand. Schedule workers in graph order using the earliest available slot after dependencies finish. The legacy `Graph.simulate` uses one worker. Parallel estimates assume independent rates per worker and omit contention and synchronization overhead. The capacity check covers the planned graph arena.
- **Decoder.** Lower each rank using the compiler's actual layout. Charge projections, attention, activation, residuals, embedding and logits separately. FP16 and FP32 use their specified rates. INT4 projections use FP16 compute and 0.5 + 4/64 bytes per weight for packed data and metadata. Unpacking cost, exact fusion, cache effects and backend-specific transcendental costs are omitted. Edited decoder activations are unsupported.
- **KV cache.** With prefix length P, chunk size C and K = ceil(P/C), prefill uses P(P+1)/2 causal query-key pairs. The sum of visible cache lengths is P + C K(K−1)/2. Per layer and rank, KV traffic is twice the local KV width times element bytes times the sum of new and visible lengths. Repeated chunks reread weights. The schedule aggregates chunks by operation. Reserved KV bytes depend on capacity even for a short request.
- **Generation.** N generated IDs include the first from prefill. Require P + N − 1 within capacity. For N > 1 the mean visible length for each cached step is P + N/2. Total request time equals prefill plus (N − 1) mean steps. For N = 1 decode throughput is absent. Only single-sequence greedy execution is modeled.
- **Ranks.** On a shared device, serialize work between collective barriers and sum persistent bytes. For separate homogeneous devices, wait for the slowest rank and use the largest rank reservation. PP sends and receives share one transfer interval. Ring all-reduce charges 2(W−1)/W times the payload per rank across W ranks. Gather charges (W−1) local slices. Pure TP exchanges a compact score and ID for the final greedy selection. Hybrid plans include zero contributions, global collectives and tail gather. Both endpoints report communication, so adding rank times double counts shared intervals.

The decoder capacity check covers weights and reserved KV only. Leave extra room for activations, buffers, allocator overhead and other processes. These estimates omit process launch, model loading, queueing and overlap across requests. They do not certify a deployment will fit or predict multi-request throughput.

## Calibration and search

Run the benchmark first, then supply one or more successful run directories or IDs. Use the same hardware profile to fit and predict. A complete example for the built-in matrix recipe follows.

```python
import morpharc as arc

hw = arc.hardware.load("src/examples/hardware/illustrative.json")
runs = [arc.experiments.run("mlp") for _ in range(3)]
fitted = arc.calibrate(hw, runs)
fitted.save("build/mlp-fitted.json")
print(arc.estimate(arc.experiments.resolve("mlp"), hardware=fitted).summary())
```

The equivalent CLI is `src/tools/morpharc calibrate RUN1 RUN2 RUN3 --hardware "$HW" --out build/fitted.json`. Supply real run IDs from `src/tools/morpharc exp list`. The CLI accepts a run directory for a custom experiment root.

Fit the median ratio of observed time to analytical time independently for each phase. Decode time uses the reciprocal of measured aggregate throughput. Calibration applies only to totals. Keys include rates, sharing mode and target. Matrix keys include the optimized graph and workers. Decoder keys include family, dimensions, precision, quantized range, TP, PP, prefix, generated length and effective chunk size. Stage cuts and reservation capacity are allowed to vary. Missing matches return analytical estimates with `calibrated=false`. Each fit replaces the matching groups in the supplied profile. Keep the run IDs, host and compiler fingerprints with the profile and recalibrate after changes. The estimator can run on another host and does not check the local hardware against the profile.

Use `--hardware` with a [sweep](experiments.md#guarded-parameter-sweeps) for capacity checks and predicted ordering. Add `--top-k K` to measure the K best estimates, ties within a relative tolerance of 1e-9 and the first eligible reference. Partial calibration coverage disables ordering and pruning. Only verified measurements can win. Serial PP cuts can have equal total cost even with different memory balances. Compare their actual times before choosing a layout. See [prediction errors and cut measurements](status.md#cost-model-validation).
