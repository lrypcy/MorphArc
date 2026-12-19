# MorphArc compiler guide

Start with the [build and smoke tests](../README.md). MorphArc has two compilation units. A matrix graph produces an executable for one set of shapes. A decoder checkpoint produces one program per rank and a shared manifest. These frontends have separate IRs and validation paths.

## Matrix source and specialization

A [matrix graph](../examples/mlp.json) declares ordered inputs, a topologically ordered list of SSA definitions and one computed output. Each definition has the form `[result, opcode, operand, ...]`. Input order determines native arena offsets. Weights are ordinary inputs. The ABI uses row-major FP32 matrices. Bind positive integer dimensions explicitly with `--bind` or let the engine infer them from arrays.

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

spec = json.loads(Path("examples/dynamic.json").read_text())
engine = Engine(spec, target="loops", capacity=4)
for batch in (3, 7, 3):
    inputs = {k: np.ones(tuple(batch if d == "B" else d for d in dims), "f")
              for k, dims in spec["inputs"].items()}
    assert engine.run(inputs).shape == (batch, 128)
```

Repeated symbols require equal dimensions. The engine serializes cache misses and keeps the most recently used executables in memory. Eviction leaves compiler artifacts on disk. Each specialization is static. There is no runtime shape arithmetic inside a compiled loop.

## IR and passes

1. `Dialect.define` registers a named expansion with a fixed operand count. An expansion can only use its operands and previously emitted values. See [the built-in dialect](../morpharc_compiler/ir.py).
2. Graph construction checks definitions, arity, use order, shapes and the output before pruning dead instructions. `Module` exposes typed values, use counts and versioned JSON. Load snapshots with `Module.loads`.
3. `Pipeline.run` eliminates repeated expressions, fuses single-use producers and coalesces adjacent free arena slots. It verifies each stage and preserves the input order, output name and shape. Register custom transformations with `Pipeline.register(name, transform)`. The transform receives an isolated Graph and returns a Graph. A signature check alone cannot establish numerical equivalence.
4. The CLI checks the final output against the original expanded graph. Pass snapshots record graph size, arena bytes and elapsed microseconds. The planner allocates a result before retiring its operands and chooses the smallest fitting free interval. Each native call owns its arena, capped at 1 GiB.

## Targets

| CLI target | Lowering | Execution |
| --- | --- | --- |
| loops | Tiled MLIR scf, arith, math and memref operations → LLVM IR | A CPU function over a caller-owned arena |
| cpu | MLIR dispatch calls → LLVM IR | C++20 with ARM NEON where available |
| metal | The same dispatch ABI with tile zero | Metal compute pipeline, one synchronous launch per node |
| vm | MARC v1 register instructions | Dependency scheduling with NumPy kernels and a bounded thread pool |

The loop emitter generates two row reductions for stable softmax. Matrix multiplication tiles the column dimension, clamps the final tile and supports ijk and ikj order within each tile. Inspect loops.mlir, llvm.mlir and loops.ll under the reported native directory. `--tune build/tune.db` times three schedules after one warmup each and checks their outputs. SQLite stores the medians and winning schedule. The key includes the ordered graph, platform, available CPU identification, tool versions and schedule format version. If CPU identification is restricted, keep the database local. A hit recompiles and checks only the winner.

The VM header stores the five bytes `MARC\x01`, input table length, instruction count and output register as little-endian fields. A JSON list of input names and shapes precedes nine-byte instructions with an opcode and two uint32 operands. The second operand uses 0xffffffff for unary operations. Each instruction defines the next register. The loader validates sizes, register dominance, shapes and reachability. Concurrent branches use separate arrays. The scheduler drops references after the last consumer is submitted. Only run trusted programs within available memory.

```python
from morpharc_compiler.vm import VirtualMachine
vm = VirtualMachine(Path("build/vm/program.marc").read_bytes())
# Use the B=7 specialization from the README.
inputs["x"] = np.ones((7, 64), "f")
output, events = vm.run(inputs, workers=2)
```

## Native dispatch deployment

```bash
bash examples/run.sh --hardware 100 50 2
python3 morpharc.py examples/mlp.json --inputs build/inputs.npz --save build/out.npy --repeat 21
python3 deploy.py "$(head -1 build/latest.txt)" build/inputs.npz build/replay.npy
TEST_METAL=1 ctest --test-dir build -V
bash examples/run.sh --metal
```

The script replaces its example inputs, outputs and latest.txt under build/. The replay command uses the script's artifact directory. For a manual compile use the directory printed by morpharc.py. Ship matching model.so and report.json with deploy.py, morpharc.py and NumPy on a compatible host. Loading a native library executes code. Use trusted artifacts only. LLVM is unnecessary for replay. `deploy.load` returns a runtime and tile. Keep inputs unchanged until `rt.submit(pool, data, tile)` completes. Use `--budget-us` to reject a run when the best measured median exceeds a latency budget.

## Scope and design references

MorphArc implements its own passes, scheduler, bytecode and rank plans. The following projects provide design references and are absent from the build and runtime dependencies.

| Reference | Current coverage | Open work |
| --- | --- | --- |
| [IREE compilation stages](https://iree.dev/developers/general/developer-tips/) and [deployment](https://iree.dev/guides/deployment-configurations/) | Inspectable lowering, native libraries and register VM | General device abstraction, asynchronous device streams and wider GPU targets |
| [TVM Relax](https://tvm.apache.org/docs/deep_dive/relax/abstraction.html) | Shape specialization, graph rewrites and measured loop schedules | General tensor ranks, symbolic constraints, broader schedule search and frontend importers |
| [xDSL](https://docs.xdsl.dev/) and [pattern rewriting](https://docs.xdsl.dev/reference/pattern_rewriter/) | Typed SSA views, operation expansion and registered passes | Regions, control flow, general dialect parsing and conversion legality |

See [decoder internals](llm.md) for model compilation, placement, communication and verification. See [measurement boundaries](status.md) before interpreting local timings.
