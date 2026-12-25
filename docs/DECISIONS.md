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

## 2026-12-25 — Name and file extension

**Choice:** The project is named "Luffy". The crate and binary are `luffy`,
the file extension is `.luffy`, and tests live in `tests/programs/*.luffy`.
**Reason:** The master prompt fixes the name as Luffy. The human approved the
rename from the earlier working name, approved by the human.

## 2026-12-25 — What the existing code covers

**Choice:** Keep the existing prototype and interpreter. The prototype trains
a character-level GPT in Burn (`src/model.rs`, `src/train.rs`, `src/data.rs`)
and `luffy train` trains and samples it. `luffy run` runs `.luffy` programs.
**Status:** Checkpoint save/reload is implemented in `luffy train` with
`--checkpoint-dir`, `--save-every` and `--resume`, and a reload test confirms the
same seed gives the same sample. Phase 2 error messages now end with a one-line
`fix:` line; `tests/ten_errors.rs` checks the ten most common mistakes.
The first five tutorial lessons are in `examples/` and run end to end with
`tests/tutorial_e2e.rs`. Tester sessions do not exist yet.
