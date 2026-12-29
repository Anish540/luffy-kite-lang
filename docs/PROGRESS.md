# Progress

**Date:** 2026-12-30
**Current phase:** Phase 6, Release 1.0 (local archives built; GitHub release and sign-off pending)

## Status

- Phases 3–5 implementation and checks are recorded below, but this Phase 6 work does not mark any phase signed off.
- Phase 6 preparation items and local archives are complete; GitHub publication, human sign-off, and the 30-minute new-user exit test are still pending.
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

## Phase 6 progress

- `6bab5bd`: `docs/PROPOSALS.md` for user-defined `model` blocks (`model` proposed only, not implemented).
- `afff9c0`: `scripts/install.sh` and `scripts/install.ps1` download/extract/copy only; static safety tests in `tests/install_scripts.rs`. GitHub release assets do not exist yet; the download flow is tested only against local archives.
- `06c3d79`: lessons 6–10 in `examples/lessons/` with tiny `story.tokens`; `tests/tutorial_e2e.rs` checks both lesson sets.
- `d9d8030`: runnable `story_generator`, `text_classifier` (word-score baseline; trained version blocked on model blocks), and `chat_sampler` in `examples/projects/`; `tests/projects.rs` runs all three.
- `bd2f01c`: `docs/language-reference.md` for the implemented language and 19 keywords.
- `d48b564`: `docs/errors.md` index covering every test-checked message with cause and fix.
- `992bad9`: local release archives built from HEAD with Rust 1.100.1 (Windows MSVC; Linux in WSL Ubuntu 24.04): `target/release/dist/luffy-x86_64-pc-windows-msvc.zip` (44,544,064 bytes, sha256 `78acc6d6bcf168e5c8887e3cd10ae486484fe0df89322f6578ac1cc1c7e9d01d`) and `luffy-x86_64-unknown-linux-gnu.tar.gz` (56,287,513 bytes, sha256 `3e462a909996d1d9a0b4de5ab22360d4fef8c059031a9f120a946a0f603a0aed`).
- Both installers passed end-to-end against a local HTTP server: the installed Windows and Linux binaries ran lessons 01 and 10 with output matching the `.out` files. GitHub upload is not done (`gh` unauthenticated; nothing pushed).

## Quality gates

- `cargo fmt --check`: pass (exit 0).
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0).
- `cargo test --quiet -j 1`: pass, 198 tests (102 lib, 5 llm, 4 memory, 51 programs, plus other suites).

## Open questions / blocked

- Human decisions pending: phase sign-off, proposed `1e-4` gradient tolerance, tokenizer (byte-level or BPE), Phase 4 sample approval, and licence (MIT, Apache-2.0, or both; TODO in `docs/DECISIONS.md`; no `LICENSE` file).
- User-defined `model` blocks await approval (`docs/PROPOSALS.md`); trained text classification is blocked until then.
- Release archives are built and installer-tested locally, but GitHub release assets are not uploaded (`gh` unauthenticated; no push); the Phase 6 30-minute new-user exit test is pending.

## Next task

Upload the local archives to GitHub Releases once authenticated and public-repository/licence decisions are made, run the 30-minute new-user training test, then get human sign-off.
