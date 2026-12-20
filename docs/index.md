# MorphArc

Compile matrix graphs and dense language models on Apple Silicon. Start with a verified local deployment, inspect the compiler stages, or follow the steps for adding a model.

[Run Qwen](qwen.md){ .md-button .md-button--primary }
[Check an export](editing.md){ .md-button }

[Source repository](https://github.com/lrypcy/MorphArc)

## Find a task

| Goal | Guide |
| --- | --- |
| Search compiler passes and parallel layouts or simulate requests | [Optimization and deployment](optimization.md) |
| Measure Metal and local Ring rates or refit captured samples | [Hardware profiling](profiling.md) |
| Estimate latency, rank memory and communication | [Cost model](cost.md) |
| Configure, replay and compare local experiments | [Experiment configurations](experiments.md) |
| Write an assembly operator or inspect native scheduling | [Runtime and assembly](runtime.md) |
| Trace a graph from source to native loops or bytecode | [Compiler architecture](init.md) |
| Inspect tensor slices, device budgets or communication | [Decoder and parallelism](llm.md) |
| Compare Metal with PyTorch and inspect each rank | [Framework parity](parity.md) |
| Inspect a graph, step through tensors or compare builds | [Graph debugger](debugging.md) |
| Replace an operator or export a fixed-prefix model | [Editing and ONNX](editing.md) |
| Add a model with an agent | [Development workflow](development.md) |
| Run a local CPU or Metal decoder | [Qwen deployment](qwen.md) |
| Reproduce correctness checks and inspect measurements | [Validation](testing.md) and [performance](status.md) |

See the [source layout and Python setup](development.md#source-layout).

## Build

Use CPython 3.10 or newer with development headers, NumPy, CMake 3.20 or newer, Ninja, Apple Command Line Tools and matching LLVM and MLIR tools. Install MLX in the execution environment for the Metal decoder and Ring paths. Run commands from the repository root.

```bash
export PATH="$(brew --prefix llvm@22)/bin:$PATH"
export PYTHONPATH="$PWD/src/python${PYTHONPATH:+:$PYTHONPATH}"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OBJCXX_COMPILER=/usr/bin/clang++
cmake --build build
ctest --test-dir build --output-on-failure
```

The CLI and Python API require the compiled extension. See the [C++ library](init.md#native-compiler-boundary) for a standalone compiler build.

## Use an existing deployment

```bash
python3 src/examples/qwen_smoke.py
```

The smoke harness calls three local bundles in sequence. It prints the exact commands, outputs and times. For a first run, [compile the pinned snapshots](qwen.md#rebuild-and-verify). Weights and compiled libraries stay outside the documentation.
