# MorphArc development

Use English for source, diagnostics and documentation. Keep generated artifacts, local environments and model weights out of Git.

Read [the compiler guide](docs/init.md) and [validation instructions](.agents/skills/validate/SKILL.md). Use the Release build and CTest commands in the README. Record hardware, numerical error and coverage limits. Keep hardware measurements separate from cost estimates. Fail explicitly when the requested backend is unavailable.

- Keep all implementation code, launchers, examples and tests under src/. Use the [source layout](docs/development.md#source-layout) for Python imports and command paths.
- Keep the compiler core in src/native/compiler/ as a C++20 library that builds without Python. Put CPython conversions in src/native/bindings/. Keep SSA validation, built-in transforms, memory planning, target emission, decoder lowering and rank placement in the core.
- Preserve the rank-two contiguous FP32 ABI. Keep VM scheduling, communication ordering and kernel search in src/native/runtime/. Use src/python/ for frontends, user passes, target drivers, numerical references and tooling. Test the native API and Python integration for core changes.
- Keep inspection, stepping and numerical comparison in src/python/morpharc_debug/. Follow docs/debugging.md for coverage and reporting requirements.
- Read docs/llm.md before changing src/python/morpharc_llm/. Keep plans, packing and runtime execution separate. The native decoder must work without MLX.
- Verify collective order on every rank, reversible slicing and memory budgets when changing layouts or communication. Version incompatible formats and reject incompatible executables.
- Put examples in src/examples/, regression tests in src/tests/ and measured evidence in docs/results/. Distinguish process counts from physical chips.

## Agent-driven, documentation-first model development

The coding agent owns the change from evidence collection to reproducible verification. For each model feature, follow [the development workflow](docs/development.md).

1. Inspect the actual config, tensor names, shapes, tokenizer and target constraints. Record the input contract, design, failure cases and measurable acceptance checks in docs/ before implementation.
2. Add a minimal failing fixture or reproducible harness. Keep source checkpoints read-only. Never put prompts from private sessions, credentials, weights or local paths in published results.
3. Implement the smallest end-to-end change across the relevant IR, lowering, packing, execution and reference paths. Check compatibility and memory accounting. Avoid unsupported silent fallbacks.
4. Run offline tests, then available device checks. Compare against a reference, inspect each rank and record commands, errors, failed cases and hardware limits. The agent owns review of generated code and test expectations.
5. Update design, development and testing pages plus mkdocs.yml when navigation changes. Build the site in strict mode and check the affected examples. State untested targets and obtain user authorization before publishing.
