# Model editing and interchange

For Python imports and module commands, follow the [source setup](development.md#source-layout) once per shell.

## Contract

Graph edits operate on a copy of a matrix source before lowering. A recipe may change an input shape or allocation policy, replace an operator or its operands, insert a definition, rename a value, bypass a node or select a new output. Apply the complete sequence, then verify SSA, shapes, liveness and the public signature. Reject accidental signature changes. A failed edit must leave the original program intact.

For dense decoders the source of truth is the checkpoint configuration and the rank plan. A compiled native library has fixed offsets and shapes. Recompile to change the plan. Decoder configuration edits must preserve checkpoint geometry. Runtime implementation choices must be explicit and validated.

## Export design

The matrix path lowers the nine primitive instructions to standard ONNX operators. The decoder path targets a fixed-length FP32 CPU bundle. It accepts a single sequence of token IDs and emits last-position logits. The ONNX model reuses the packed weights through external data references. It recomputes the whole prefix for each call. The reference for verification is the original native executable.

Run an ONNX structure check and execute the output on an independent runtime. Compare logits or matrix outputs and check wrong-shape rejection. The NVIDIA engine build is a separate target-specific validation step. An ONNX file alone cannot establish TensorRT compatibility.

## Edit a graph

Use a new output file for each recipe. The [graph source format](init.md#matrix-source-and-specialization) uses named SSA values. The example changes SiLU to ReLU, renames an intermediate and coalesces free intervals. This intentionally changes the numerical result. Compare the export with the edited graph.

```bash
python3 -m morpharc_compiler.edit src/examples/mlp.json src/examples/edit.json build/edited.json
python3 -m morpharc_compiler build/edited.json --target vm --out build/edited-run
```

| Edit | Fields after edit | Result |
| --- | --- | --- |
| planner | value | Select best-fit or coalesce-v1 |
| input_shape | name, shape | Change one input declaration |
| insert | name, op, args, optional before | Define an SSA value |
| replace | name, op, optional args | Replace an expression |
| rename | name, to | Rename a computed value and its uses |
| bypass | name, to | Replace a node with one of its operands |
| output | name | Select the public output |

Use --allow-signature-change to change inputs or the output contract. For symbolic graphs, supply a bindings object beside changes in the JSON recipe. Validation covers the selected specialization.

## Edit a decoder

Pass --edits to plan or compile. The optional JSON object accepts rms_norm_eps, rope_theta, eos_token_id and swiglu. The last option selects compiled or explicit SwiGLU on Metal. Supplying eos_token_id overrides additional generation stop IDs. Changing normalization or rotary parameters changes model semantics. The verify command compares against the source configuration. For intentional changes to normalization or RoPE, provide a reference directory with the intended edited configuration. Geometry changes, arbitrary Python plugins and in-place weight surgery are unsupported.

```bash
python3 -m morpharc_llm plan "$SOURCE" --edits src/examples/decoder-edit.json
python3 -m morpharc_llm compile "$SOURCE" build/edited-decoder --edits src/examples/decoder-edit.json
```

## Export and verify

Use an interpreter with ONNX for export and an interpreter with ONNX Runtime and NumPy for verification. Both are optional. The following uses the local Conda environments named torch and base.

```bash
conda run -n torch python -m morpharc_compiler.export build/edited.json build/edited.onnx
conda run -n base python src/examples/check_onnx.py build/edited.json build/edited.onnx
conda run -n torch python -m morpharc_compiler.export build/qwen2-cpu build/qwen2-cpu/prefix.onnx --length 4
conda run -n base python src/examples/check_onnx.py build/qwen2-cpu build/qwen2-cpu/prefix.onnx
```

A matrix export takes named FP32 inputs, including parameter matrices. Use --bindings '{"B":7}' for a symbolic input. A decoder export requires a single-rank CPU FP32 bundle and a fixed length from 1 through the smaller of 2048 and its KV capacity. Keep prefix.onnx next to weights.bin. Its input is input_ids of shape [length] and type int32. Its logits have shape [1, vocabulary]. No KV state or tokenizer is exported. Metal rank bundles are unsupported.

## TensorRT target

On a supported NVIDIA target with TensorRT installed, use the [NVIDIA ONNX deployment workflow](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-onnx-deployment.html). Copy both the graph and any external weights. Start with the matrix graph.

```bash
trtexec --onnx=edited.onnx --saveEngine=edited.engine
```

The exporter can invoke this command with --engine on that host. Validate parser support, memory, numerical parity and execution there. The Apple Silicon checks cover ONNX Runtime CPU only. No TensorRT engine was built or verified.
