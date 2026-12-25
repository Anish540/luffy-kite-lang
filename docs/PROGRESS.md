# Progress

**Date:** 2026-12-25
**Current phase:** 1 — learn and prototype (existing code also has Phase 2 work)

## Tasks finished

- Saved `docs/MASTER_PROMPT.md` (updated version with "Ease of learning").
- Created `AGENTS.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`.
- Existing code (from the "Kite" prototype): Burn character-level GPT
  (`src/model.rs`, `src/train.rs`, `src/data.rs`), training loop with loss log
  and sampling, tree-walking interpreter, lexer, parser, 50 example programs.

## Tests

- `cargo fmt --check`: pass (exit 0).
- `cargo clippy -- -D warnings`: not run. The build stopped: the C: drive has
  only about 4 GB free; Burn's `cuda` feature extracts LLVM (several GB) and
  wrote 3.2 GB into `target/` before failing with "No space left on device".
  I removed the `target/` folder I created.
- `cargo test`: not run for the same reason. Last known counts from README:
  91 unit tests, 2 model tests, 8 CLI tests, 51 program tests. Not verified.

## Open questions

- Rename "Kite" (crate, binary, `.kite`) to "Luffy" (binary, `.luffy`)?
- Phase 1 exit test not fully met: no checkpoint save/reload exists yet.
- Phase 2 gaps: errors have no suggested one-line fix; tutorial lessons and
  tester sessions do not exist.
- Disk space: need about 15 GB free to build with the `cuda` feature.

## Next task (proposed)

Add checkpoint save and reload to the Phase 1 prototype, with a test that the
same seed gives the same sample after reload. Files: `src/train.rs`,
`src/main.rs`, `tests/char_lm.rs` (3 files). Needs a machine with disk space
to run the checks.
