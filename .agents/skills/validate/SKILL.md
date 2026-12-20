---
name: validate
description: Validate MorphArc graph changes and compare execution against the NumPy oracle.
---
Run the Release build and CTest from the README. Cover invalid shapes, non-aligned sizes, branch lifetimes, reference execution and target backends for new operators.

Record commands, hardware, errors, warmups, repeat counts, medians and baselines. Separate estimates from measurements and report failures and untested platforms.

For decoder changes run offline sharded tests first, then follow docs/llm.md on the target device. Give src/examples/validate_llm.py a fresh output directory. Check launcher status, process counts, traces from every rank and numerical errors. Run src/tests/check_ranks.py for communication changes. Distinguish data parallelism, tensor parallelism, pipeline stages and physical chips.
