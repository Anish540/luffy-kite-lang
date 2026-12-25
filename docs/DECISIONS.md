# Decisions

Each decision: date, choice, reason.

## 2026-12-25 — Tensor engine and version

**Choice:** Burn `=0.22.1` pinned in `Cargo.toml`, features `cuda` and `flex`.
CUDA is the GPU backend; Flex is the CPU fallback.
**Reason:** Master prompt requires one pinned Burn version, CUDA through
CubeCL, and Flex for CPU. `Cargo.lock` also pins `llvm-sys` to `231.0.5`.

## 2026-12-25 — Rust toolchain

**Choice:** Rust stable, edition 2024. Developed on Rust 1.100.0.
**Reason:** Master prompt fixes Rust stable installed with rustup.

## 2026-12-25 — Correctness reference

**Choice:** PyTorch is only a test-time reference. The current tests use only
the Rust standard library and Burn; no Python is needed to run them.
**Reason:** Master prompt says PyTorch is never a runtime dependency.

## 2026-12-25 — Name and file extension (open)

**Choice:** Existing code and docs use "Kite": crate and binary `kite`, file
extension `.kite`, tests in `tests/programs/*.kite`.
**Conflict:** Master prompt uses "Luffy": binary `luffy`, file extension
`.luffy`. Renaming touches many files and is a decision for the human.
**Status:** Open; waiting for the human to confirm the rename.

## 2026-12-25 — What the existing code covers

**Choice:** Keep the existing prototype and interpreter. The prototype trains
a character-level GPT in Burn (`src/model.rs`, `src/train.rs`, `src/data.rs`)
and `kite train` trains and samples it. `kite run` runs `.kite` programs.
**Gap:** No checkpoint save/reload exists yet, so the Phase 1 exit test is not
fully met. Phase 2 error messages have no suggested one-line fix yet, and the
tutorial lessons and tester sessions do not exist.
