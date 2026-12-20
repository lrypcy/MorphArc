# MorphArc compiler guide

Start with the [build and smoke tests](index.md). MorphArc has two compilation units. A matrix graph produces an executable for one set of shapes. A decoder checkpoint produces one program per rank and a shared manifest. These frontends have separate IRs and validation paths.

## Matrix source and specialization

A matrix graph (`src/examples/mlp.json`) declares ordered inputs, a topologically ordered list of SSA definitions and one computed output. Each definition has the form `[result, opcode, operand, ...]`. Input order determines native arena offsets. Weights are ordinary inputs. The ABI uses row-major FP32 matrices. Bind positive integer dimensions explicitly with `--bind` or let the engine infer them from arrays.

| Operation | Contract |
| --- | --- |
| matmul | [M,K] × [K,N] → [M,N] |
| add, add_relu, add_silu | Equal shapes or a right-hand row bias |
| mul, silu_mul | Equal shapes, with optional SiLU on the first operand |
| relu, silu, softmax | Unary, shape preserving, softmax across columns |
| nn.linear, nn.swiglu | Expand to matmul plus bias and SiLU times a second branch respectively |

```python
import json
from pathlib import Path
import numpy as np
from morpharc_compiler.engine import Engine

spec = json.loads(Path("src/examples/dynamic.json").read_text())
engine = Engine(spec, target="loops", capacity=4)
for batch in (3, 7, 3):
    inputs = {k: np.ones(tuple(batch if d == "B" else d for d in dims), "f")
              for k, dims in spec["inputs"].items()}
    assert engine.run(inputs).shape == (batch, 128)
```

Repeated symbols require equal dimensions. The engine serializes cache misses and keeps the most recently used executables in memory. Eviction leaves compiler artifacts on disk. Each specialization is static. There is no runtime shape arithmetic inside a compiled loop.

## IR and passes

1. `Dialect.define` registers a named expansion with a fixed operand count. An expansion can only use its operands and previously emitted values. See the built-in dialect (`src/python/morpharc_compiler/ir.py`).
2. Graph construction checks definitions, arity, use order, shapes and the output before pruning dead instructions. `Module` exposes typed values, use counts and versioned JSON. Load snapshots with `Module.loads`.
3. `Pipeline.run` eliminates repeated expressions, fuses single-use producers and coalesces adjacent free arena slots. It verifies each stage and preserves the input order, output name and shape. Register custom transformations with `Pipeline.register(name, transform)`. The transform receives an isolated Graph and returns a Graph. A signature check alone cannot establish numerical equivalence.
4. The CLI checks the final output against the original expanded graph. Pass snapshots record graph size, arena bytes and elapsed microseconds. For built-ins, `time_us` covers the native transform and replanning. It excludes snapshot copies and binding conversion. Custom pass timing includes isolation and verification. The planner allocates a result before retiring its operands and chooses the smallest fitting free interval. Each native call owns its arena, capped at 1 GiB.

The [optimization guide](optimization.md) describes the optional simplification, right-hand fusion and memory scheduling passes. Explicit pass lists and experiment recipes can select them without changing the default pipeline.

## Targets

| CLI target | Lowering | Execution |
| --- | --- | --- |
| loops | Tiled MLIR scf, arith, math and memref operations → LLVM IR | A CPU function over a caller-owned arena |
| cpu | MLIR dispatch calls → LLVM IR | C++20 with ARM NEON where available |
| metal | The same dispatch ABI with tile zero | Metal compute pipeline, one synchronous launch per node |
| vm | MARC v1 register instructions | C++ dependency scheduling and native CPU kernels |

The loop emitter generates two row reductions for stable softmax. Matrix multiplication tiles the column dimension, clamps the final tile and supports ijk and ikj order within each tile. Inspect loops.mlir, llvm.mlir and loops.ll under the reported native directory. `--tune build/tune.db` times six schedules after one warmup each and checks their outputs. SQLite stores the medians and winning schedule. The key includes the ordered graph, platform, available CPU identification, tool versions and schedule format version. If CPU identification is restricted, keep the database local. A hit recompiles and checks only the winner.

The C++ emitter renumbers live values after rewriting, preserves input order and writes MARC v1 with the JSON input table supplied by the caller. Reject tables over 1 MiB and programs over 100,000 instructions at both boundaries. Verify byte-for-byte compatibility on an eliminated producer and a repeated operand. The VM header stores the five bytes `MARC\x01`, input table length, instruction count and output register as little-endian fields. A JSON list of input names and shapes precedes nine-byte instructions with an opcode and two uint32 operands. The second operand uses 0xffffffff for unary operations. Each instruction defines the next register. The loader validates sizes, register dominance, shapes and reachability. Concurrent branches use separate arrays. The scheduler releases a buffer after the last reader completes. Only run trusted programs within available memory.

```python
from morpharc_compiler.vm import VirtualMachine
vm = VirtualMachine(Path("build/vm/program.marc").read_bytes())
# Use the B=7 specialization from the README.
inputs["x"] = np.ones((7, 64), "f")
output, events = vm.run(inputs, workers=2)
```

## Native dispatch deployment

```bash
bash src/examples/run.sh --hardware 100 50 2
python3 src/python/morpharc.py src/examples/mlp.json --inputs build/inputs.npz --save build/out.npy --repeat 21
python3 src/python/deploy.py "$(head -1 build/latest.txt)" build/inputs.npz build/replay.npy
TEST_METAL=1 ctest --test-dir build -V
bash src/examples/run.sh --metal
```

The script replaces its example inputs, outputs and latest.txt under build/. The replay command uses the script's artifact directory. For a manual compile use the directory printed by src/python/morpharc.py. Ship matching model.so and report.json with src/python/deploy.py, src/python/morpharc.py, the matching `_morpharc_core.so` in `MORPH_BUILD` and NumPy on a compatible host. Loading a native library executes code. Use trusted artifacts only. LLVM is unnecessary for replay. `deploy.load` returns a runtime and tile. Keep inputs unchanged until `rt.submit(pool, data, tile)` completes. Use `--budget-us` to reject a run when the best measured median exceeds a latency budget.

## Scope and design references

MorphArc implements its own passes, scheduler, bytecode and rank plans. The following projects provide design references and are absent from the build and runtime dependencies.

| Reference | Current coverage | Open work |
| --- | --- | --- |
| [IREE compilation stages](https://iree.dev/developers/general/developer-tips/) and [deployment](https://iree.dev/guides/deployment-configurations/) | Inspectable lowering, native libraries and register VM | General device abstraction, asynchronous device streams and wider GPU targets |
| [TVM Relax](https://tvm.apache.org/docs/deep_dive/relax/abstraction.html) | Shape specialization, graph rewrites and measured loop schedules | General tensor ranks, symbolic constraints, broader schedule search and frontend importers |
| [xDSL](https://docs.xdsl.dev/) and [pattern rewriting](https://docs.xdsl.dev/reference/pattern_rewriter/) | Typed SSA views, operation expansion and registered passes | Regions, control flow, general dialect parsing and conversion legality |

See [decoder internals](llm.md) for model compilation, placement, communication and verification. See [measurement boundaries](status.md) before interpreting local timings.

## Native compiler boundary

The C++20 compiler owns matrix SSA checks, shape inference, liveness, arena planning, built-in rewrites and MLIR emission. Decoder lowering produces ordered rank-local instructions, tensor slices and byte counts. Contiguous stage placement minimizes the maximum estimated scan time under per-rank budgets. The core must link and run without a Python interpreter. The CPython module adapts value types and releases the GIL during native analysis. Keep custom Python passes isolated and revalidate their results. Preserve operation IDs, the matrix arena ABI, v1 and v2 decoder manifests, rank order, weight order and KV sizing.

Check identical graph snapshots, offsets and rank plans against the previous implementation. Exercise invalid definitions, branches, repeated operands, ties in placement, odd tile tails, hybrid collectives and real checkpoint replay. Measure warmed graph transformations separately from loading, code generation and token inference.

Build and test the C++ compiler and runtime without Python with a separate build directory.

```bash
cmake -S . -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Release -DMORPH_BUILD_PYTHON=OFF
cmake --build build/core --target compiler_tests runtime_tests
ctest --test-dir build/core --output-on-failure
```

Link the `morph_compiler` CMake target. Its public headers are `graph.h` and `decoder.h`. Start with an ordered source and use the verified graph returned by the library.

```cpp
#include "graph.h"

arc::Source source{{{"x", {3, 5}}, {"bias", {1, 5}}},
                   {{"sum", "add", "x", "bias"}, {"y", "relu", "sum"}}, "y"};
auto graph = arc::verify(source);
auto history = arc::run(graph, {"cse", "fuse", "coalesce"});
auto module = arc::loops(history.back().graph, 32, "ikj", false);
```

Use `arc::lower` to build a rank, `arc::place` to choose contiguous cuts and `arc::decoderMLIR` for a single-rank FP32 CPU decoder. The C++ test in `src/tests/test_native.cpp` exercises these entry points.

One Python call handles each contiguous group of built-in passes. The binding copies the input into C++ values before releasing the GIL, then converts the completed snapshots back to Python. Custom passes operate on isolated copies and cross the verifier before the next native group. Python also handles symbol binding, dialect extensions, checkpoint I/O, LLVM tool invocation, MLX tensor operations, cache storage, model editing, exports and debugging. No Python implementation of the built-in passes runs as a fallback.

See the [native runtime and assembly guide](runtime.md) for the worker model, communication protocol and search space.

## Native runtime acceptance

Use the same Release build, local bundles and IDs on both sides of the migration. Compare FP16 prefill and every cached logit with revision `c1d4902` and saved Transformers FP32 arrays. Require equal generated tokens, finite values, top-1 agreement and at most 0.02 relative L2 against the reference. Measure TTFT and subsequent decode separately after warmup, with tracing disabled. Check rank traces in a separate pass. Keep MLX as the Metal tensor and Ring transport provider. The native controller must order rank operations, exchanges, stream fences and token selection. Test TP, PP, hybrid and failed startup.

Execute MARC dependencies with bounded native workers. Preserve repeated operands, branch lifetimes, trace identity and output ownership. Autotuning should measure validated candidates with a monotonic clock, choose the lowest median, reject invalid trials and separate cached schedules by search version.

Assembly inputs must use verified shapes, SSA and an explicit return. Test custom instruction expansion, register errors and non-aligned inputs through the existing targets. Also compile a trusted native AArch64 assembly kernel with an explicit ISA and test a real extension against a scalar reference on compatible hardware. Keep raw machine code separate from portable MARC.
