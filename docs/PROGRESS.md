# Progress

**Date:** 2026-12-26
**Current phase:** Phase 3 — Types, shapes and tensors (implementation done; PyTorch/LibTorch external exit checks pending install)

## Tasks finished

- `src/tensor/mod.rs`: Burn `0.22.1` wrapper for `create`, `matmul`, `add`, `softmax`, `layer_norm`, `embedding`, `cross_entropy`, `backward()`, and `grad()` with shape checks.
- `src/types/mod.rs`: type inference (numbers, strings, lists, functions, tensors) and compile-time shape/annotation checks (`Float[...]`, `Int[...]`, `->`), tested in `tests/tensors.rs`.
- `src/lang/`: optional type/shape annotations (`: Type`, `-> Type`), `ErrorKind::Type`, tensor values, builtins, and methods wired into `luffy run`.
- `benches/`: added `pytorch_grad_check.py`, `libtorch_bench.cpp`, `luffy_bench.luffy`; measured `target/release/luffy.exe run benches/luffy_bench.luffy` = **223.9 ms** for 50 steps (4.48 ms/step, CPU Flex).

## Quality gates

- `cargo fmt --check`: pass (exit 0)
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0)
- `cargo test`: pass (exit 0) — 181 tests (102 unit, 3 `char_lm`, 8 `cli`, 51 `programs`, 10 `ten_errors`, 4 `tensors`, 3 `tutorial_e2e`)

## Open questions / blocked

- `torch` (PyTorch) and C++ LibTorch are not installed on Windows or WSL Ubuntu, so the cross-framework `1e-4` PyTorch gradient check and LibTorch comparison benchmark could not run yet (finite-difference gradient checks pass in `tests/tensors.rs`).
- Confirm `1e-4` relative tolerance target before Phase 3 sign-off.

## Next task

Install PyTorch and LibTorch (or run `benches/pytorch_grad_check.py` and `benches/libtorch_bench.cpp` in an environment with them), record results here, sign off Phase 3, and begin Phase 4.
