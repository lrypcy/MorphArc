# Model development workflow

The coding agent maintains the design, implementation and test evidence together. Start from the [repository instructions](https://github.com/lrypcy/MorphArc/blob/main/AGENTS.md). Work through these steps for each new architecture or edit.

When changing [partition and link](partition.md), keep the C++ interface checks in sync with lowering and the artifact loaders. Run the standalone compiler tests, synthetic sharded fixtures and the [round-trip harness](testing.md#partition-round-trip). Exercise both unordered linking and failure before publication.

Keep repeatable experiments in [versioned JSON recipes](experiments.md). Put shared defaults and named variants in `src/examples/experiments/`. Store local overrides and generated evidence under `build/`. Run `exp show` before launching expensive variants and verify the execution plan and parameter origins.

Maintain the [cost model](cost.md) alongside native lowering. Add a pricing rule and byte-count test for each new decoder instruction. Check collective timing on every participant, separate logical traffic from reservations and keep predicted values out of measured rankings. Revalidate the profile on fresh runs after changing the execution path.

Keep [hardware probe](profiling.md) definitions and MLX execution in the Python target driver. Fit rates in the standalone C++ runtime. Change the protocol version when changing probe semantics. Test offline replay without importing MLX and compare the fitted rates with the independent message check.

For [optimizer changes](optimization.md), test dependency order and public signatures in C++, exercise the same passes through Python and benchmark against the original recipe. Keep the reverse-order verification gate. Record rejected candidates even when a faster configuration fails numerical validation.

## Source layout

Keep implementation code, runnable examples and tests under `src/`. Repository-level files configure builds, continuous integration and documentation. Generated artifacts stay under `build/` or the directory selected with `MORPH_BUILD`.

| Directory | Contents |
| --- | --- |
| `src/python/` | Matrix API and deployment entry points, compiler, decoder and debugger packages |
| `src/native/compiler/` | C++20 SSA, transforms, arena planning, MLIR, MARC, decoder lowering, partitioning, linking and weight redistribution |
| `src/native/runtime/` | C++ worker scheduling, CPU kernels, rank control and candidate timing |
| `src/native/bindings/` | CPython stable ABI adapter and exception conversion |
| `src/native/` | Runtime kernels, native decoder and Objective-C++ Metal dispatch |
| `src/tools/` | Command-line launcher |
| `src/examples/` | Runnable examples, validation harnesses, model recipes and JSON inputs |
| `src/tests/` | Unit, integration and distributed fault checks |

Complete the [Release build](index.md#build) first. Run commands from the repository root. For Python imports and `python3 -m` commands, add the source directory to the current shell once. CTest and the CLI launcher set their own import path.

```bash
export PYTHONPATH="$PWD/src/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import morpharc as arc; print(arc.BUILD)'
src/tools/morpharc inspect src/examples/mlp.json
```

The default build produces `build/_morpharc_core.so`. Set `MORPH_BUILD` to the absolute path of another build directory before importing MorphArc. Rebuild after compiler or binding changes and restart long-running Python processes to load the new module. The loader reports a missing module explicitly.

After moving source files, configure CMake again. Verify a clean build, native replay, standalone CLI startup, debugger HTML generation and a distributed Qwen smoke check. Keep the default build path independent of the caller's working directory.

## Specify the contract

Identify the source revision, architecture tag, tensor names, shapes, precision, tokenizer and supported targets. Describe the transformation, which values may change and which must remain invariant. Include version handling, memory estimates, unsupported variants and an acceptance test before editing implementation code.

## Build a minimal case

Use a small, seeded checkpoint or matrix graph to expose the missing behavior. Include invalid dimensions, missing weights and rejection of incompatible formats. For distributed changes reconstruct slices and compare ordered collectives across ranks. Give failures a named test.

## Implement and review

Keep graph and decoder frontends separate. Start with shape rules, then implement lowering, execution and a numerical oracle. Check the effects on packing, KV capacity, precision, rank placement and deployment. Document when an edit intentionally changes semantics. Recompile from a clean source. Retain the original bundle until comparison succeeds.

## Verify and document

Use the [graph debugger](debugging.md) to localize the first divergent tensor. Use [framework parity](parity.md) for independent reference checks and rank communication. Run the [test guide](testing.md). Report measurements with the command, hardware, source revision, warmups, repeats, threshold and worst observed error. Distinguish smoke responses from logit parity. Record failed or untested cases. Add new pages to mkdocs.yml and run a strict build. The local site and the repository read the same Markdown.

## Run the documentation site

From the repository root, skip the first two commands if build/docs311 already contains MkDocs Material. Otherwise, use uv to create a local environment.

```bash
uv venv --python 3.11 build/docs311
uv pip install --python build/docs311/bin/python mkdocs==1.6.1 mkdocs-material==9.7.1
build/docs311/bin/mkdocs build --strict
build/docs311/bin/mkdocs serve --dev-addr 127.0.0.1:8765
```

Open [the local documentation](http://127.0.0.1:8765/). The server binds to loopback and rebuilds when Markdown changes. Use Ctrl+C to stop it. Static output is under build/site.
