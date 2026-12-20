# Local hardware profiling

Measure the execution path used by Metal decoders on one Apple Silicon device. Generate a version 1 hardware profile for the [cost model](cost.md) and keep all timing samples in a portable, independently replayable record. The Python API and CLI use the same protocol. MLX is optional for replay. Profiling requires Metal and a working local two-process MLX Ring launcher.

Use warmed, synchronized FP32 and FP16 matrix multiplication, a streaming unary operation, short and long chains of small operations, and point-to-point round trips. Validate outputs outside timed intervals. Use the Metal recommended working set as the default planning budget. Allow an explicitly smaller budget. Report effective application rates for this device and software stack. Two local ranks measure interprocess communication on one physical chip.

Reject incomplete worker results, unsupported protocols, invalid timing counts, nonpositive rates and unusable timing differences. Preserve existing reports on failure. Acceptance requires hand-computed native fixtures, offline Python and CLI replay, a real device run, a deterministic profile round trip and a comparison with independent Qwen timings. Record hardware, units, warmups, repeat counts, medians and limitations.

## Measure or replay

Use the [Release build](index.md#build) from the repository root. Run on an idle host. Use a new output directory for each capture. Hardware profiling runs no model and needs no checkpoints. The launcher starts two local MLX processes for the link probes.

```bash
src/tools/morpharc profile --warmup 5 --repeat 21 --out build/local-device
src/tools/morpharc estimate mlp --recipe --hardware build/local-device/hardware.json
```

Use the [published samples](results/profile-samples.json) for a reproducible offline run, including on a host without MLX. The resulting rates describe the original device. Lower the planning budget with `--capacity-mib` if the deployment needs headroom.

```bash
src/tools/morpharc profile --from-samples docs/results/profile-samples.json \
  --capacity-mib 8192 --out build/replayed-device
src/tools/morpharc exp sweep mlp-sweep --dry-run \
  --hardware build/replayed-device/hardware.json
```

With `PYTHONPATH=src/python` the same operations are available in Python.

```python
import morpharc as arc

hw = arc.hardware.profile("build/device-api", warmup=5, repeat=21)
replayed = arc.hardware.refit("build/device-api/samples.json", "build/refit-api")
assert hw == replayed
plan = arc.experiments.resolve("qwen25", variant="pipeline")
print(arc.estimate(plan, hardware=hw).summary())
```

The final two lines require the [Qwen2.5 TP2 bundle](qwen.md). The resulting profile also works with `calibrate`. Keep raw hardware estimates and fitted workload totals separate when evaluating prediction error.

## Output contract

| Artifact | Contents |
| --- | --- |
| `samples.json` | Protocol, UTC start, architecture, device, MLX version, working set recommendation, topology, sizes and nanosecond samples |
| `hardware.json` | Input to `estimate`, `calibrate` and `exp sweep`, with an empty calibration table |
| `summary.json` | SHA-256 fingerprints of the canonical sample and profile objects, probe medians in microseconds and a held-out message check |

The default is three warmups and eleven measurements per probe. The allowed ranges are 1–100 and 3–101 respectively. Replay uses the recorded counts. The default budget rounds the Metal recommended working set down to MiB. This is a planning limit and does not measure available memory. A failed fit or missing worker result leaves no published profile. Rerun noisy captures on an idle device. The launcher times out after 120 seconds.

## Protocol and units

`metal-ring-v1` constructs fresh lazy operations from materialized inputs. Local timing starts immediately before synchronous evaluation. Python graph construction and output validation are outside that interval. Each local probe checks its final output against an exact reference. Each Ring rank checks its final payload for every size. The C++ fitter uses medians of timed trials after warmup.

| Probe | Calculation |
| --- | --- |
| FP32 and FP16 | Square 1536 × 1536 GEMM, 2 × 1536³ FLOPs divided by elapsed nanoseconds gives GFLOP/s |
| Memory | Negate 16,777,216 FP32 values, count one read and one write for 128 MiB total, divide bytes by nanoseconds for decimal GB/s |
| Dispatch | Difference in elapsed microseconds for 128 and 16 dependent additions of 256 FP32 values, divided by 112 |
| Local link | Round-trip times for 4 bytes and 4 MiB, halved to fit a one-way latency and reciprocal bandwidth |
| Link check | Predict a separate 64 KiB round trip and report absolute percentage error against its median |

Dispatch includes small-kernel execution. GEMM and streaming rates include synchronization. The link fit includes MLX, process scheduling and synchronization at both endpoints. It approximates collective costs using point-to-point transfers. Hardware rates can vary with workload, device load and temperature. This profile cannot characterize a physical multi-chip fabric or CPU kernel throughput. See [Qwen comparison](status.md#hardware-profile-validation) for the observed error.
