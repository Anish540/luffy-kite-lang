# Progress

**Date:** 2026-12-26
**Current phase:** 1 — learn and prototype (checkpoint save/reload done; Phase 2
error work done, tutorial lessons and tester sessions still open)

## Tasks finished

- Saved `docs/MASTER_PROMPT.md` (updated version with "Ease of learning").
- Created `AGENTS.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`.
- Renamed the project from "Kite" to "Luffy" (Step 1).
- Phase 1: checkpoint save every N steps and resume with `--checkpoint-dir`,
  `--save-every`, `--resume`; a reload test in `tests/char_lm.rs` checks that
  the same seed gives the same sample.
- Phase 2: lex, parse, and runtime errors now have a one-line `fix:` line after
  the caret. `docs/ERRORS_TEN.md` lists the ten most common mistakes, and
  `tests/ten_errors.rs` has one golden test for each of the ten.
- Existing code (from the "Luffy" prototype): Burn character-level GPT
  (`src/model.rs`, `src/train.rs`, `src/data.rs`), training loop with loss log
  and sampling, tree-walking interpreter, lexer, parser, 50 example programs.

## Tests

- `cargo fmt --check`: pass (exit 0).
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0).
- `cargo test`: pass (exit 0). Counts: 94 unit tests, 2 model tests, 8 CLI
  tests, 51 program-suite tests, 10 error tests.
- Build uses `CARGO_TARGET_DIR=/d/luffy-target`,
  `CARGO_HOME=/d/cargo-home`, `CARGO_BUILD_JOBS=1`.

## Open questions

- Phase 1 exit test: reloading a checkpoint reproduces the same output. Done on
  the available build; low-spec (8 GB RAM, 4 GB VRAM) run still to confirm.
- Phase 2 exit test: the 50 golden tests and the ten error tests pass. The
  tutorial lessons 1 to 5 and the three-tester session are not done yet.
- Disk space: the C: drive is full; the build target and cargo home are on D:.

## Next task (proposed)

Write the first five tutorial lessons as `.luffy` programs (no tensors yet) and
test them on three people who have never programmed. Record where each tester
gets stuck in this file, then fix the language or the error message.
