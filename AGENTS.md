# MorphArc development

Use English for source, diagnostics and documentation. Keep generated artifacts, local environments and model weights out of Git.

Read [the compiler guide](docs/init.md) and [validation instructions](.agents/skills/validate/SKILL.md). Use the Release build and CTest commands in the README. Record hardware, numerical error and coverage limits. Keep hardware measurements separate from cost estimates. Fail explicitly when the requested backend is unavailable.

- Keep the rank-two contiguous FP32 ABI in morpharc.py and src/. Keep typed IR, transforms, scheduling and VM code in morpharc_compiler/.
- Read docs/llm.md before changing morpharc_llm/. Keep plans, packing and runtime execution separate. The native decoder must work without MLX.
- Verify collective order on every rank, reversible slicing and memory budgets when changing layouts or communication. Version incompatible formats and reject incompatible executables.
- Put examples in examples/, regression tests in tests/ and measured evidence in docs/results/. Distinguish process counts from physical chips.
