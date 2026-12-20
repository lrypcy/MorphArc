# Experiment configurations

Version 1 uses local JSON files. Resolve defaults, an optional parent chain, one named variant and dotted overrides in that order. Relative paths follow the declaring file. An override path follows the caller's working directory. Reject duplicate keys, unknown options, invalid types and inheritance cycles before execution. Configurations contain data only.

Record effective settings, parameter origins, source and reference identities, revision, tool versions and measured results in a fresh directory per attempt. Keep failed experiments visible. Replay frozen settings and reject changed inputs. Compare settings and measurements separately. Verify matrix output against NumPy, exercise existing Qwen bundles and a different layout, and keep local paths and samples outside version control.

## Start with one command

After a [Release build](index.md#build), the matrix preset needs no external weights. Run these commands from the checkout. The long form of `exp` is `experiment`.

```bash
src/tools/morpharc exp presets
src/tools/morpharc exp run mlp
src/tools/morpharc exp run mlp --all --set bench.repeat=10
src/tools/morpharc exp list --limit 5
```

Each line starts with a run ID. Copy two IDs into `exp compare LEFT RIGHT` or pass their directory paths. Use `exp replay ID` to repeat an experiment. Replay creates a fresh directory. Use `--root PATH` consistently for a separate local run history.

## Make an editable configuration

```bash
src/tools/morpharc exp show mlp -v parallel --out build/my-mlp.json
src/tools/morpharc exp run build/my-mlp.json --set matrix.workers=4
```

Without `--out`, `show` prints the execution plan, effective config, file digests, origins and overrides. It validates metadata without running the model. With `--out`, it writes one complete JSON configuration with absolute local paths. It refuses to replace an existing file. Use relative paths in shared recipes. Never commit exported machine-specific settings.

The versioned examples live in `src/examples/experiments/`. Here is a complete recipe to save alongside `mlp.json` in that directory.

```json
{
  "version": 1,
  "name": "fusion-study",
  "kind": "matrix",
  "source": "../mlp.json",
  "target": "vm",
  "bench": {"warmup": 1, "repeat": 5},
  "matrix": {"seed": 42, "workers": 1},
  "variants": {
    "unfused": {"matrix": {"passes": ["cse", "coalesce"]}},
    "parallel": {"matrix": {"workers": 2}}
  }
}
```

Objects merge recursively. Lists replace whole lists. `extends` names one parent file. Child settings override inherited settings. The selected variant then applies in parent-to-child order. Finally, repeated `--set` assignments apply from left to right. Use JSON for numbers, booleans and arrays, and quote arrays in the shell. Variant names are explicit alternatives. `--all` resolves the base and every named variant before starting, runs them sequentially and stops at the first execution failure. `base` is reserved.

## Qwen experiments

Use the [Qwen deployments](qwen.md) in `build/qwen25-tp2` and `build/qwen3-metal`. The parity variants additionally require the [saved FP32 reference files](testing.md#native-runtime-comparison). The preset files resolve these locations relative to the source checkout. If your artifacts live elsewhere, override `source` and `parity.reference`.

```bash
src/tools/morpharc exp show qwen25 -v pipeline
src/tools/morpharc exp run qwen25 -v pipeline --set 'layout.cuts=[12]'
src/tools/morpharc exp run qwen25 --all --set bench.repeat=2 --set decoder.tokens=4
src/tools/morpharc exp run qwen3 -v parity --set bench.repeat=2 --set decoder.tokens=4
```

| Setting | Behavior |
| --- | --- |
| `version`, `name`, `kind`, `source` | Use version 1 and a short name of letters, digits, underscores and hyphens beginning with a letter or digit. Choose `matrix` or `decoder`. |
| `target` | Matrix supports `vm`, `loops`, `cpu` and `metal`. Decoder supports `metal` and single-rank FP32 `cpu`. An existing bundle fixes its target. |
| `bench` | `warmup` may be zero. `repeat` must be positive. Defaults are 1 and 3. |
| `graph` | Defaults to true. Write an offline graph after timing. Set false to skip HTML. |
| `matrix` | `seed`, VM `workers` and ordered `passes`. Defaults are 42, 1 and the standard pipeline. Inputs are generated FP32 arrays. |
| `decoder` | Supply token `ids`. `tokens` defaults to 8 and `chunk` to 128. The configured length must fit the KV capacity. |
| `layout` | Optional `tp`, `pp`, `cuts`, `capacity` and `precision`. A supplied layout defaults to one TP lane and one stage per interval. A packed source supplies precision and capacity. |
| `parity` | Supply an NPZ `reference` and optional `limit` and `strict_nodes`. Output top-1 and relative L2 gate success. Intermediate alerts become errors with strict node checks. |

For a deployment directory, omitting `layout` reuses the existing rank programs. Providing it requests [resharding](partition.md). For a Hugging Face source directory the runner compiles a temporary deployment. New dense Metal builds default to FP16 and a capacity up to 256. Decoder runs launch the required local process count. Keep room for the temporary weights. Each run retains the manifest and releases the temporary deployment. Graph capture, compilation, warmup and parity are outside timed samples.

## Python API

```python
from morpharc import experiments as exp

plan = exp.resolve("mlp", variant="parallel")
print(plan.config, plan.origins, plan.fingerprint)
a = exp.run("mlp")
b = exp.run("mlp", variant="parallel", overrides=["bench.repeat=10"])
print(exp.compare(a, b))
copy = exp.replay(a)
print(exp.history()[0]["id"])
```

## Read the evidence

Each attempt gets a unique directory under `build/experiments/` by default. The default follows `MORPH_BUILD`. An invalid configuration fails before creating a run. Runtime failures retain the error and any evidence written so far.

| File | Contents |
| --- | --- |
| `resolved.json` | Frozen effective configuration for replay |
| `run.json` | State, UTC timestamps, parameter provenance, checksums, execution plan, host, Git revision when available, raw samples, outputs or error |
| `deployment.json` | Decoder layout, rank programs and weight digests |
| `passes.json`, `optimized.json`, `output.npy` | Matrix pass history, compiled graph description and last output |
| `parity.json`, `graph.html` | Optional comparison summary and local interactive report |

Compare settings and input fingerprints before interpreting speed changes. A positive percentage means an increase in the metric. `outputs_match` compares generated IDs or matrix output file digests. The parity report checks numerical accuracy separately. Replay verifies the effective settings and input fingerprints against the previous run. Existing deployment manifests bind the rank checksums that workers verify at startup. Replay uses the current checkout and toolchain. Inspect the host diff to spot version changes. Local run records include paths and input IDs. Keep them private and publish only reviewed, portable measurements.

Use `--set trace=true` on Metal decoder runs to capture separate per-rank instruction traces for [operator calibration](optimization.md#fit-a-predictor). Each trace has a digest in the run record. `request_ms` is the median sum of token times per generation, including prefill.

## Guarded parameter sweeps

Estimate a preset with `src/tools/morpharc estimate mlp --recipe --hardware src/examples/hardware/illustrative.json`. For a sweep, add `--hardware PROFILE` to estimate all candidates and enforce capacity. Use `--top-k K` to limit execution while keeping the first eligible reference and ties. Partial calibration keeps all eligible trials. See the [cost model](cost.md) for units and assumptions.

A sweep expands a versioned grid in file order. Validate every configuration before launching workers. Keep the model, inputs, generation length, validation policy and repeat count fixed. Estimate persistent weight and KV bytes from each native rank program. Exclude over-budget layouts before compiling. A dry run must never create a deployment or history entry.

Use the first admitted configuration as the reference. A failed reference invalidates the sweep. Rank only successful trials with matching input identities, matching generated IDs for decoders, or matching FP32 outputs within the matrix tolerance. Retain unsuccessful trials. Save the ordered evidence and export the best eligible configuration for replay. Test both optimization directions, invalid grids, memory exclusions, failed and numerically divergent trials and a local Qwen pipeline search.

```bash
src/tools/morpharc exp sweep mlp-sweep
src/tools/morpharc exp sweep qwen25-cuts --dry-run
src/tools/morpharc exp sweep qwen25-cuts \
  --set parity.reference=build/parity-check/Qwen2.5-0.5B.npz
```

The Python equivalent is `exp.sweep("qwen25-cuts", dry_run=True)`. Omit `dry_run` to execute. Both APIs accept a preset or a sweep JSON file. The Qwen example uses the following file under `src/examples/experiments/`.

```json
{
  "version": 1,
  "recipe": "qwen25.json",
  "variant": "pipeline",
  "grid": {"layout.cuts": [[10], [12], [14], [20]]},
  "metric": "decode_tokens_s",
  "max_rank_mib": 700
}
```

The recipe path is relative to the sweep file. Each grid entry holds candidate values for one dotted field. The Qwen example uses a list of lists because each cut specification is itself an array. The optional variant defaults to `base`. Use `--set` to apply a setting to every candidate, outside the grid axes.

| Workload | Allowed grid axes | Objective |
| --- | --- | --- |
| Static FP32 graph | `matrix.workers`, `matrix.passes`, `target` | Minimize `median_us` |
| Decoder | `layout.tp`, `layout.pp`, `layout.cuts`, `decoder.chunk` | Minimize `ttft_ms` or maximize `decode_tokens_s` |

The Cartesian product is limited to 128 trials per sweep. Duplicate effective settings and invalid combinations fail preflight. A rank budget covers persistent weights and reserved KV cache only. Leave headroom for activations, runtime buffers and system use. The decoder token check compares one greedy sequence. Supply a parity reference to additionally check logits. The optional strict node policy also gates intermediate differences.

After every trial the runner updates `sweeps/<id>/sweep.json` under the experiment root. Each trial links back to a normal run ID, usable with `exp compare` and `exp replay`. Later failures and numerical mismatches remain visible but cannot win. Run `src/tools/morpharc exp run PATH/TO/best.json` to retest the selected configuration. Only the measured candidates participate in the ranking. Validate the winner on representative prompts before using it for deployment.
