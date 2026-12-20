# MorphArc

MorphArc is an experimental AI compiler for Apple Silicon. It compiles FP32 matrix programs to native CPU code, Metal kernel calls or portable register bytecode. Its decoder compiler turns dense Llama and Qwen checkpoints into executable rank plans with tensor and pipeline parallelism.

Start with the [compiler and runtime guide](docs/init.md). See [decoder deployment](docs/llm.md) for checkpoint requirements and [validation results](docs/status.md) for measurements and limits. The distributed tests use multiple processes on one physical chip.

## Source layout

All implementation and test code lives under [src/](src/). The [directory guide](docs/development.md#source-layout) covers Python, the native compiler, kernels, tools, examples and tests. After the Release build, run the CLI with `src/tools/morpharc inspect src/examples/mlp.json`. For Python imports and module commands, set `PYTHONPATH` as shown in the build instructions in each new shell.

## Documentation

Open the [guide](docs/index.md), [interactive graph debugger](docs/debugging.md), [model editing and ONNX export](docs/editing.md), [development workflow](docs/development.md) or [validation results](docs/testing.md). To use search and section navigation, [run the local MkDocs site](docs/development.md#run-the-documentation-site).

## Estimate a workload

After the Release build, run `src/tools/morpharc estimate mlp --recipe --hardware src/examples/hardware/illustrative.json --out build/mlp-cost.html`. Open the local report to inspect operation costs. The [cost model](docs/cost.md) also estimates Qwen prefill, cached decode, rank memory and communication before packing. Use [local measurements](docs/status.md#cost-model-validation) to calibrate a profile and check its prediction errors.

Use [hardware profiling](docs/profiling.md) to replace the example rates with measurements. Run `src/tools/morpharc profile --out build/local-device` on a Metal host, or add `--from-samples docs/results/profile-samples.json` for offline replay. Pass `--hardware build/local-device/hardware.json` to the estimator or a sweep.

## Optimize a graph or deployment

Run `src/tools/morpharc optimize src/examples/experiments/gated.json --hardware src/examples/hardware/illustrative.json --measure 16 --out build/gated-search` for a measured pass search. Compare `predicted.json`, `search.json` and the replayable `best.json`. The [optimization guide](docs/optimization.md) covers instruction calibration, learned latency estimates, TP and PP layout search and multi-request simulation.

## Configure and compare experiments

After building, run a [versioned experiment](docs/experiments.md) with the CLI or `morpharc.experiments`. The MLP example works without downloaded checkpoints.

```bash
src/tools/morpharc exp presets
src/tools/morpharc exp run mlp --all
src/tools/morpharc exp list
```

Use `exp compare LEFT RIGHT` to compare run IDs and `exp replay ID` to reproduce the frozen settings. See the [example configurations](src/examples/experiments/).

Use [parameter sweeps](docs/experiments.md#guarded-parameter-sweeps) to compare compiler passes or pipeline layouts. Preview rank memory estimates with `src/tools/morpharc exp sweep qwen25-cuts --dry-run`. Run the built-in CPU example with `src/tools/morpharc exp sweep mlp-sweep`. The runner exports the fastest eligible settings to a new `best.json`.

## Split and recombine a model

[Partition and link](docs/partition.md) a static FP32 graph or a dense decoder with the same Python API and CLI. For an existing Qwen2.5 deployment, the following commands redistribute TP2 weights into two pipeline stages and capture their communication on Metal.

```bash
src/tools/morpharc reshard build/qwen25-tp2 --cuts 10 --out build/qwen25-pp2
src/tools/morpharc visualize build/qwen25-pp2 --ids 785,6722,315,9625,374 --out build/stages.html
```

Open **Subgraphs** to inspect each stage and **Communication** to follow its transfers. See [measured Qwen results](docs/status.md#pipeline-round-trip).

## Compare Qwen with PyTorch

Use the [framework parity guide](docs/parity.md) to capture Metal activations, inspect rank graphs, follow collectives and verify cached predictions against a local Transformers checkpoint. Run `src/tools/morpharc parity --help` for options.

## Build

Use CPython 3.10+ with development headers, NumPy, CMake 3.20+, Ninja, Apple Command Line Tools and a matching LLVM toolchain with clang, clang++, mlir-opt and mlir-translate. The examples use Homebrew LLVM 22. MLX is optional for the decoder's Metal and Ring paths. No weights are included.

```bash
export PATH="$(brew --prefix llvm@22)/bin:$PATH"
export PYTHONPATH="$PWD/src/python${PYTHONPATH:+:$PYTHONPATH}"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OBJCXX_COMPILER=/usr/bin/clang++
cmake --build build
ctest --test-dir build --output-on-failure
```

The C++20 compiler builds as `libmorph_compiler.a`. The Python API and CLI load `build/_morpharc_core.so` for graph construction, compilation and plan validation. Set `MORPH_BUILD` to the absolute build directory for a custom build. See the [native API](docs/init.md#native-compiler-boundary) for a build without Python and the [pass benchmark](docs/status.md#compiler-pass-latency) for timings.

## Write an operator in assembly

Use [tensor assembly or native Arm kernels](docs/runtime.md) for custom operators. Inspect the [Qwen before and after measurements](docs/status.md#native-runtime-on-qwen) for the C++ rank controller.

```bash
src/tools/morpharc inspect src/examples/gated.masm
python3 -m morpharc_compiler src/examples/gated.masm --tune build/tune.db --out build/gated
src/tools/morpharc asm src/examples/dot_i8.S --isa dotprod --abi i8-dot4 --out build/dot
```

## Compile a matrix program

Run from the repository root. Use a fresh output directory for each invocation. The first command searches CPU schedules and checks the output against NumPy. The second runs the same input on two VM workers.

```bash
python3 -m morpharc_compiler src/examples/dynamic.json --bind B=7 --tune build/tune.db --out build/loops
python3 -m morpharc_compiler src/examples/dynamic.json --bind B=7 --target vm --workers 2 --out build/vm
```

Inspect `module.json`, `program.marc`, `output.npy` and `report.json` in the output directory. The report includes pass snapshots and the path to any native code. Use `--inputs file.npz` to supply named matrices instead of seeded data.

## Run the local Qwen checks

The [Qwen deployment guide](docs/qwen.md) lists the three local snapshots, targets and expected answers. With those checkpoints already in the Hugging Face cache, run the first command to compile and validate them. For an existing deployment, run just the second command.

```bash
python3 src/examples/validate_qwen.py
python3 src/examples/qwen_smoke.py
```

## Compile a decoder

The download script verifies pinned SmolLM2-135M files. The native CPU path uses Accelerate and requires no MLX installation.

```bash
python3 src/examples/fetch_smol.py build/smol
python3 -m morpharc_llm compile build/smol build/cpu-model --target cpu --precision fp32
python3 -m morpharc_llm verify build/cpu-model build/smol
python3 -m morpharc_llm run build/cpu-model --prompt 'Once upon a time' --tokens 8
```

With Metal access and MLX installed, compile a three-way tensor split and check all logits against the full-prefix oracle.

```bash
python3 -m morpharc_llm compile build/smol build/three --tp 3
mlx.launch --backend ring -n 3 -- python3 -m morpharc_llm verify build/three build/smol --distributed
```
