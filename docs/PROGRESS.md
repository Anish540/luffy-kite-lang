# Progress

**Date:** 2026-12-30
**Current phase:** Phase 6, Release 1.0 (Phases 3–5 signed off; v0.1.0 published; new-user exit test and sign-off pending)

## Status

- Phases 3–5 are signed off by the human on 2026-12-30; Phase 6 remains in progress until its exit test and human sign-off.
- Decisions (2026-12-30): MIT OR Apache-2.0 licence, byte-level tokenizer, `1e-4` gradient tolerance, Phase 4 sample approved, `model` blocks deferred (`docs/DECISIONS.md`).
- Phase 6 prep docs, scripts, licence files, and release v0.1.0 are complete; only the 30-minute new-user exit test and human sign-off remain.
- Part B (interpreter test) is complete on 2026-12-30: all programs, lessons, and README examples run and match; 129 broken programs tested; determinism verified; `docs/interpreter-test-script.md` written.

## Phase records

- **Phase 3 (signed off):** Burn `=0.22.1` (`cuda`, `flex`); PyTorch `2.16.0+cpu` gradients match `tests/fixtures/` under confirmed `1e-4` relative / `1e-5` absolute tolerance. LibTorch benchmark ratio `0.76` (within 20%; commit `6a395df`).
- **Phase 4 (signed off; sample approved):** Engine `1bc12fa`: `GPT` with tied weights, byte `LUFFY1` tokens, `tokens`/`train`/`sample`, AdamW with warmup/cosine LR, checkpoints and resume. Gate run: killed after step 200 (loss 2.5529); resumed step 201 (2.5375); step 600 (2.2988); human approved the step-600 sample.
- **Phase 5 (signed off):** Planner `5df3dc3`: `budget`, `batch=auto`, `effective=N`, gradient accumulation/checkpointing, OOM breakdown with two suggestions; constants documented (`d294721`). Gate: 10,844,160 params; estimated 923.5 MB vs measured 934.2 MB (−1.2%, within 15%) on Windows CPU Flex release. Limits used the budget line/measured peak; WSL RAM cap unchanged and VRAM simulated on CPU Flex.

## Phase 6 progress

- `6bab5bd`: `docs/PROPOSALS.md` for deferred `model` blocks (keyword `model` proposed only).
- `afff9c0`: `scripts/install.sh` and `scripts/install.ps1` download/extract/copy only; `tests/install_scripts.rs`.
- `06c3d79`: lessons 6–10 in `examples/lessons/` with `story.tokens`; `tests/tutorial_e2e.rs`.
- `d9d8030`: runnable `story_generator`, `text_classifier` (word-score baseline), and `chat_sampler`; `tests/projects.rs`.
- `bd2f01c`: `docs/language-reference.md`; `d48b564`: `docs/errors.md` message index with causes/fixes.
- Licence files `LICENSE-MIT` and `LICENSE-APACHE` added; `Cargo.toml` sets `license = "MIT OR Apache-2.0"`.
- Release [v0.1.0](https://github.com/Anish540/luffy-kite-lang/releases/tag/v0.1.0) published from `bd66abe`: Windows archive (44,557,964 bytes, sha256 `9b00f8894976acce7e18010a40adf81f78b629e8a475957d15156a1b8f646a40`) and Linux archive (56,300,984 bytes, sha256 `39e3591ab478e96f661604a964b97daf741652e9e586c8ca3d3910ad9196158d`), each with binary + licences + README. Both GitHub-release installer flows passed end-to-end (installed binaries ran lessons 01 and 10 matching `.out`).

## Part B: interpreter test (2026-12-30)

- Ran all 50 programs in `tests/programs/` and all 5 lessons in
  `examples/lessons/` plus all 12 README examples (67 examples in total).
  Every example matched its expected output.
- Added `tests/broken_programs.rs` with 129 broken sources (the task
  requires at least 100). Every source makes the interpreter return a
  Luffy error, and the rendered message has the three-part format: a
  header line, the source line with a caret, and a one-line `fix:` line.
  The 6 probe inputs that are intentionally valid (mixed-type list
  literals and empty files) are not in the broken list; empty programs
  and mixed-type list literals stay valid (see `docs/DECISIONS.md`).
- Determinism check: the same program gives the same output on every
  run (3 valid programs, each run 4 times).
- Bugs found and fixed:
  - Deeply nested brackets (about 50 or more open `(` or `[`) crashed
    the interpreter with a stack overflow instead of a Luffy error.
    Fixed: the lexer caps open bracket nesting at 64 and fails with a
    lex error. Covered by the `unclosed_*`, `deep_nesting_*` entries in
    `tests/broken_programs.rs` and the lexer unit tests
    `rejects_bracket_nesting_deeper_than_the_limit`,
    `accepts_bracket_nesting_up_to_the_limit`.
  - Float literals that overflow to infinity (for example `x = 1e999`)
    were accepted. Fixed: the lexer rejects them with a lex error.
    Covered by the `huge_float` entry in `tests/broken_programs.rs` and
    the lexer unit test `rejects_float_literals_that_overflow`.
- Hand test script: `docs/interpreter-test-script.md` (five valid
  programs, three broken programs, and space to write what confused).

## Quality gates

- `cargo fmt --check`: pass; `cargo clippy --all-targets -- -D warnings`: pass; `cargo test`: pass, 203 tests.

## Remaining

- Release v0.1.0 is live on GitHub; the 30-minute new-user exit test and Phase 6 human sign-off remain.
- Trained text classification remains deferred with `model` blocks.

## Next task

Run the 30-minute new-user training test, fix anything it reveals, then record Phase 6 human sign-off and close Phase 6.
