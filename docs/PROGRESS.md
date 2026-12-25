# Progress

**Date:** 2026-12-26
**Current phase:** Phase 1 done; Phase 2 waiting for tester sessions (Step 6)

## Tasks finished

- Phase 1: done. Burn `0.22.1` burnpack checkpoint save/reload (`--checkpoint-dir`, `--save-every`, `--resume`) and `checkpoint_save_and_reload_reproduces_sample` in `tests/char_lm.rs` pass.
- Phase 2 code & lessons: 50 golden tests, 10 three-part error tests (`docs/ERRORS_TEN.md`, `tests/ten_errors.rs`), 17-keyword count recorded in `docs/DECISIONS.md`, and 5 tutorial lessons (`examples/01_hello.luffy`–`05_functions.luffy`, `tests/tutorial_e2e.rs`) pass.
- Step 6 tester prep: created `docs/tester-notes.md`, `docs/tester-instructions.md`, and `docs/tester-questions.md`.

## Quality gates (Step 5)

- `cargo fmt --check`: pass (exit 0)
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0)
- `cargo test`: pass (exit 0) — 94 unit, 3 `char_lm`, 8 `cli`, 51 `programs`, 10 `ten_errors`, 3 `tutorial_e2e` (169 total)

## Open questions / blocked

- Phase 2 exit test requires 3 human testers to run lessons 1–5 (at least 2 of 3 under 1 hour). Phase 3 cannot start until the tester sessions are done and Phase 2 is signed off.

## Next task

Human schedules and runs the 3 tester sessions using `docs/tester-instructions.md`, records results in `docs/tester-notes.md`, and asks `docs/tester-questions.md`. Fix any friction found, sign off Phase 2, then start Phase 3.
