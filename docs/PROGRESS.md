# Progress

**Date:** 2026-12-30
**Current phase:** Phase 6 preparation (Phases 3–5 checks recorded; human sign-off pending)

## Status

- Phases 3–5 implementation and checks are recorded below, but this Phase 6 preparation does not mark any phase signed off.
- Phase 6 preparation items are committed; release artifacts, human sign-off, and the 30-minute new-user exit test are still pending.
- Provisional defaults and the licence TODO are in `docs/DECISIONS.md`.

## Phase 3 record (sign-off pending)

- Burn `=0.22.1` pinned with `cuda` and `flex`; PyTorch reference uses `2.16.0+cpu`. Per-op gradients match `tests/fixtures/` under the proposed `1e-4` relative tolerance (`1e-5` absolute floor).
- LibTorch `2.16.0+cpu` benchmark ratio is `0.76` (within the 20% target; commit `6a395df`). Human confirmation of the tolerance and phase is pending.

## Phase 4 record (sample approval provisional)

- Engine commit `1bc12fa`: `GPT` preset with tied weights, byte `LUFFY1` token files, `tokens`/`train`/`sample`, AdamW with warmup/cosine LR, checkpoints and resume.
- Gate run (10M model, TinyStories valid): killed after step 200 (loss 2.5529); resumed step 201 loss 2.5375, step 600 loss 2.2988. Human approval of the sample output is provisional/pending.
- Resume tests (`6bab5bd`) confirm no loss jump and identical sampling from a freshly loaded checkpoint.
- Tokenizer is byte-level (vocab 256), provisional pending the human's choice between byte-level and BPE.

## Phase 5 record (sign-off pending)

- Planner commit `5df3dc3`: `budget ram=..., vram=...`, `batch=auto`, `effective=N`, gradient accumulation, automatic gradient checkpointing, OOM breakdown with two suggestions, and named estimator constants (`d294721`).
- Gate run: 10,844,160 params; estimated peak 923.5 MB vs measured 934.2 MB (−1.2%, within 15%) on Windows CPU Flex release. Limits use the budget line and measured process peak; the WSL RAM cap was not changed and VRAM is simulated on CPU Flex.

## Phase 6 preparation completed

- `6bab5bd`: `docs/PROPOSALS.md` for user-defined `model` blocks (`model` proposed only, not implemented).
- `afff9c0`: `scripts/install.sh` and `scripts/install.ps1` download/extract/copy only; static safety tests in `tests/install_scripts.rs`. No GitHub release assets exist yet, so downloads are not end-to-end tested.
- `06c3d79`: lessons 6–10 in `examples/lessons/` with tiny `story.tokens`; `tests/tutorial_e2e.rs` checks both lesson sets.
- `d9d8030`: runnable `story_generator`, `text_classifier` (word-score baseline; trained version blocked on model blocks), and `chat_sampler` in `examples/projects/`; `tests/projects.rs` runs all three.
- `bd2f01c`: `docs/language-reference.md` for the implemented language and 19 keywords.
- `d48b564`: `docs/errors.md` index covering every test-checked message with cause and fix.

## Quality gates

- `cargo fmt --check`: pass (exit 0).
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0).
- `cargo test --quiet -j 1`: pass, 198 tests (102 lib, 5 llm, 4 memory, 51 programs, plus other suites).

## Open questions / blocked

- Human decisions pending: phase sign-off, proposed `1e-4` gradient tolerance, tokenizer (byte-level or BPE), Phase 4 sample approval, and licence (MIT, Apache-2.0, or both; TODO in `docs/DECISIONS.md`; no `LICENSE` file).
- User-defined `model` blocks await approval (`docs/PROPOSALS.md`); trained text classification is blocked until then.
- Windows/Linux release binaries and GitHub release assets needed by the installers do not exist yet; the Phase 6 new-user exit test is pending.

## Next task

Get human sign-off and decisions on the open questions, then build release artifacts, test the installers against them, and run the 30-minute new-user training test.
