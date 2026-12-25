# Progress

**Date:** 2026-12-26
**Current phase:** 1 — learn and prototype (checkpoint save/reload done; Phase 2
tutorial lessons done, tester sessions still open)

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
- Phase 2: the first five tutorial lessons are in `examples/` as `.luffy`
  programs with `.out` files. `tests/tutorial_e2e.rs` runs each lesson through
  the real `luffy run` binary and checks the output, and runs one broken
  program to check the `fix:` line.
- Existing code (from the "Luffy" prototype): Burn character-level GPT
  (`src/model.rs`, `src/train.rs`, `src/data.rs`), training loop with loss log
  and sampling, tree-walking interpreter, lexer, parser, 50 example programs.

## Tests

- `cargo fmt --check`: pass (exit 0).
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0).
- `cargo test`: pass (exit 0). Counts: 94 unit tests, 2 model tests, 8 CLI
  tests, 51 program-suite tests, 10 error tests, 3 tutorial end-to-end tests.
- Build uses `CARGO_TARGET_DIR=/d/luffy-target`,
  `CARGO_HOME=/d/cargo-home`, `CARGO_BUILD_JOBS=1`.

## Open questions

- Phase 1 exit test: reloading a checkpoint reproduces the same output. Done on
  the available build; low-spec (8 GB RAM, 4 GB VRAM) run still to confirm.
- Phase 2 exit test: the 50 golden tests, the ten error tests and the tutorial
  end-to-end test pass. The three-tester session is not done yet: testers are
  people, so the human must run it and record where each tester gets stuck.
- Disk space: the C: drive is full; the build target and cargo home are on D:.

## Next task (proposed)

Test lessons 1 to 5 on three people who have never programmed. Record where
each tester gets stuck in this file, then fix the language or the error
message. After that, ask the human to sign off Phase 2 and start Phase 3
(types, shapes and tensors).
