# Progress

**Date:** 2026-12-26
**Current phase:** Phase 3 — Types, shapes and tensors (Phase 1 & 2 signed off)

## Tasks finished

- Phase 1: done (signed off). Burn `0.22.1` checkpoint save/reload verified.
- Phase 2: done (signed off per user instruction after agent-run test of lessons 1–5 and simulated beginner mistakes in `docs/tester-notes.md`). 50 golden tests, 10 error tests, and 5 tutorial lessons pass.
- Phase 3: `src/tensor/mod.rs` wraps Burn `0.22.1` (create, `matmul`, `add`, `softmax`, `layer_norm`, `embedding`, `cross_entropy`, `backward()`, `grad()`) with shape validation and 4 unit tests.

## Quality gates

- `cargo fmt --check`: pass (exit 0)
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0)
- `cargo test`: pass (exit 0) — 173 tests total (98 unit, 3 `char_lm`, 8 `cli`, 51 `programs`, 10 `ten_errors`, 3 `tutorial_e2e`)

## Open questions

- Confirm Phase 3 PyTorch gradient relative tolerance target (`1e-4`, proposed in `docs/MASTER_PROMPT.md`).
- Approve multi-file Phase 3 plan (`src/types/`, parser/interpreter tensor integration, PyTorch & C++ LibTorch benchmark).

## Next task

Implement `src/types/` (type inference and compile-time shape checks), expose tensor ops + `backward()` to Luffy code, and run the PyTorch/C++ LibTorch exit tests.
