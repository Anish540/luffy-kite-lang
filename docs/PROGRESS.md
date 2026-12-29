# Progress

**Date:** 2026-12-30
**Current phase:** Phase 6, Release 1.0 (Phases 3–5 signed off; local archives built; GitHub release and new-user exit test pending)

## Status

- Phases 3–5 are signed off by the human on 2026-12-30; Phase 6 remains in progress until its exit test and human sign-off.
- Decisions (2026-12-30): MIT OR Apache-2.0 licence, byte-level tokenizer, `1e-4` gradient tolerance, Phase 4 sample approved, `model` blocks deferred (`docs/DECISIONS.md`).
- Phase 6 preparation docs, scripts, licence files, and local release archives are complete. GitHub Release upload and the 30-minute new-user exit test remain.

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
- Local archives in `target/release/dist/` (binary + `LICENSE-MIT` + `LICENSE-APACHE` + `README.md`): `luffy-x86_64-pc-windows-msvc.zip` (44,557,869 bytes, sha256 `b4607bef7d0e715edbd0784b52c20fdbb9a785ea6b1fb85fb3d1f9e8f94db4fe`) and `luffy-x86_64-unknown-linux-gnu.tar.gz` (56,300,889 bytes, sha256 `4a745db0f468542dfad7149d60e7410e9670a055021025eae46494e4907c49d8`). Both installer flows passed end-to-end against a local HTTP server (installed binaries ran lessons 01 and 10 matching `.out`).

## Quality gates

- `cargo fmt --check`: pass; `cargo clippy --all-targets -- -D warnings`: pass; `cargo test --quiet -j 1`: pass, 198 tests.

## Remaining

- GitHub Release assets are not uploaded (`gh` unauthenticated; no push) and the 30-minute new-user exit test is pending, so Phase 6 is not yet signed off.
- Trained text classification remains deferred with `model` blocks.

## Next task

Upload the local archives to GitHub Releases once authenticated, run the 30-minute new-user training test, then obtain Phase 6 human sign-off.
