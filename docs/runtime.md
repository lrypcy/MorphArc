# Native scheduling and assembly

Build the [Release targets](index.md#build) first. The C++20 library `morph_runtime` owns dependency execution, rank control and schedule search. `morph_compiler` owns the tensor assembler and IR. Both build with `MORPH_BUILD_PYTHON=OFF` and have direct C++ tests.

## VM execution

`arc::execute` accepts a verified graph and ordered FP32 buffers. It derives a ready queue, producer counts and reader counts. A repeated input has one dependency and one reader per instruction. A join waits for all distinct producers. Each worker allocates a private result, runs the shared CPU kernel outside the queue lock, publishes the result and releases the last completed readers. A failure stops scheduling, wakes the other workers and propagates after joining. Workers share neither the sequential arena nor Python tensor objects.

The caller participates in execution. The worker count is bounded by the requested count (1 to 64) and one plus the number of binary joins. A chain uses one worker. Buffers and Python conversion copies can exceed the serial arena size. The binding releases the GIL around native execution. Trace events use a monotonic clock and measure kernel execution. The debugger retains independent NumPy expressions.

## Rank execution

The C++ rank controller consumes the lowered program for one rank. A transport adapter calls MLX Ring through the installed Python extension. Each rank exchanges a fixed-size startup status and request digest before executing model-dependent collectives. Failure ranks are reported before comparing digests. The controller selects peers, chooses the communication stream, issues fences, orders residual updates and synchronizes the selected token. The Python adapter retains weight loading, Metal tensor operations, KV arrays and inspection callbacks.

- Pure TP exchanges partial sums and gathers vocabulary slices. Greedy generation gathers an eight-byte score/index packet per lane.
- PP sends and receives hidden states between adjacent stages. Only the first lane on the last stage proposes a token.
- Hybrid ranks contribute zeros for inactive layers. All ranks issue the same reductions. The final gather selects the vocabulary on the last stage.
- Hybrid and TP degrees above two use explicit materialization around collectives on the CPU communication stream. TP2 uses the default stream. A missing peer still needs an external launcher timeout.

A single-chip TP3 generation trial hit a Metal command buffer timeout. After ordering wider Ring operations on the CPU stream, three separate TP3 generation runs produced the expected eight tokens. The timeout alone does not identify a driver root cause.

## Schedule search

`arc::tune` enumerates loop schedules with 16, 32 or 64 columns and both ijk and ikj orders. CPU dispatch tiles are 1, 16, 32, 64, 128 and 256. The Metal dispatch ABI offers one configuration. The controller prepares each candidate outside the timed region, warms it once, checks its output, times repeated calls, checks the last output and picks the lowest median with stable ties. Compilation and validation are excluded. The call includes Python adapter and buffer costs. Python handles LLVM invocation, NumPy comparison and SQLite storage. Search version 2 invalidates earlier loop cache keys. A cache hit rebuilds and checks the winner.

This search covers the matrix backends. Qwen uses MLX kernels and exercises the rank controller. The Qwen benchmark does not measure the effect of matrix schedule search.

## Register-based tensor assembly

The C++ assembler accepts static FP32 rank-two tensors. Use whitespace-separated instructions and `#` comments. Registers start with `%` and contain letters, digits or underscores. Each value is defined once. `.input` takes a register, rows and columns. A primitive writes its first register. Define a custom instruction with `.op`, formal registers and a body of primitive instructions. Its last definition supplies the result. Temporary names are local to each expansion. Definitions cannot be nested or recursive. Finish the file with `.return`. The expanded program has a 100,000-instruction limit and passes through the standard shape and SSA verifier.

```text
.op gate %x %up
  silu %s %x
  mul %value %s %up
.end
.input %input 3 7
.input %other 3 7
gate %out %input %other
.return %out
```

Supported primitives are `matmul`, `add`, `mul`, `relu`, `silu`, `softmax`, `add_relu`, `add_silu` and `silu_mul`. Use `morpharc_compiler.assemble(text)` from Python. The example adds a projection and bias. Run each command with a fresh output path.

```bash
src/tools/morpharc inspect src/examples/gated.masm
src/tools/morpharc compile src/examples/gated.masm --emit asm --out build/gated.s
src/tools/morpharc visualize src/examples/gated.masm --out build/gated.html
python3 -m morpharc_compiler src/examples/gated.masm --tune build/tune.db --out build/gated
python3 -m morpharc_compiler src/examples/gated.masm --target vm --workers 3 --out build/gated-vm
python3 -m morpharc_compiler src/examples/gated.masm --target metal --out build/gated-metal
```

## Native Arm kernels

Use trusted sources and libraries only. The native compiler driver runs Apple Clang, assembles a Mach-O object, links a dynamic library and checks for a public `_morph_kernel` text symbol. It publishes the files with a versioned ABI manifest. Loading a dynamic library can execute arbitrary machine code. Shape checks cannot establish that the assembler respects its declared ABI or memory bounds.

On Apple arm64, the compiler accepts `neon` and `dotprod` ISA profiles. DotProd requires a positive host feature check. Match the declared ABI to the source. The C calling convention supplies two input pointers, an output pointer and an output element count in x0 through x3. Inputs are nonempty, contiguous and equal in shape. Handle tails without overreading.

| ABI | Inputs | Output |
| --- | --- | --- |
| `f32-binary` | Two FP32 arrays | FP32, same shape |
| `i8-dot4` | Two signed INT8 arrays with final dimension divisible by four | INT32, one result for each group of four pairs |

```bash
src/tools/morpharc asm src/examples/mul_f32.S --isa neon --abi f32-binary --out build/mul
src/tools/morpharc asm src/examples/dot_i8.S --isa dotprod --abi i8-dot4 --out build/dot
otool -tvV build/dot/kernel.o
```

```python
import numpy as np
from morpharc_compiler.assembly import AssemblyKernel

dot = AssemblyKernel("build/dot")
a = np.array([[1, 2, 3, 4, -1, 2, -3, 4]], dtype=np.int8)
np.testing.assert_array_equal(dot(a, a), [[30, 30]])
```

The native kernel API runs standalone leaf functions. Portable graph expansion uses `.masm`. Raw Arm code is not embedded in MARC or dispatched to Metal.
