# Progress

**Date:** 2026-12-29
**Current phase:** Phase 4 — training built-ins (engine done; custom `model` blocks and the 10M TinyStories gate pending)

## Tasks finished

- Phase 3 signed off (human delegated decisions on 2026-12-29); exit results in commit `6a395df`.
- Phase 4 engine (commit `1bc12fa`):
  - `src/llm.rs`: `GPT(...)` preset with tied embedding/output weights; byte token files mapped with `memmap2`; `tokens`; `train` with AdamW, warmup+cosine LR, checkpoints and resume; `sample`.
  - `src/lang/interp.rs` + `src/lang/value.rs`: built-ins `GPT`, `tokens`, `train`, `sample`; keyword count stays 17.
  - `scripts/prepare_tokens.py`: writes a byte-level token file from text.
  - `scripts/download_tinystories.py`: downloads TinyStories into gitignored `data/`.
  - `tests/llm.rs`: 3 tests for token header errors, built-ins, resume loss continuity, config mismatch.
- Checked GPT preset size: `print(GPT(context=256, dim=384, layers=6))` gives `params=10844160`.
- Smoke resume: loss at step 12 was `4.5317`; resumed loss at step 13 was `4.5296` (no jump).

## Quality gates

- Phase 3 checks: PyTorch gradients pass at `1e-4`; LibTorch benchmark ratio `0.76`.
- `cargo fmt --check`: pass (exit 0)
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0)
- `cargo test`: pass (exit 0) — 185 tests (102 unit, 3 `char_lm`, 8 `cli`, 1 `grad_fixtures`, 3 `llm`, 51 `programs`, 10 `ten_errors`, 4 `tensors`, 3 `tutorial_e2e`)

## Open questions / blocked

- Phase 4 gate not met yet: 10M model has not trained on TinyStories, kill/resume in a live run has not been recorded, and sample output needs human approval.
- User-defined `model` blocks are not implemented; only the `GPT(...)` preset exists. Ask the human before adding new syntax for model blocks.
- Tokenizer decision is recorded: byte-level (vocab 256); no BPE.

## Next task

Build release and run `GPT(context=256, dim=384, layers=6)` on TinyStories (download with the script, convert with `prepare_tokens.py`), kill during training, resume from the checkpoint, record loss continuity and a sample, then ask the human to approve the sample and sign off Phase 4.
