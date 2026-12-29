# Progress

**Date:** 2026-12-29
**Current phase:** Phase 4 — training built-ins (10M TinyStories gate checks pass; waiting for human sample approval and sign-off)

## Tasks finished

- Phase 3 signed off (human delegated decisions on 2026-12-29); exit results in commit `6a395df`.
- Phase 4 engine (commit `1bc12fa`): `src/llm.rs` (`GPT` preset with tied weights, mapped byte tokens, `train` with AdamW + warmup/cosine LR + checkpoints/resume, `sample`), built-ins in `src/lang/interp.rs`, scripts `prepare_tokens.py` and `download_tinystories.py`, `tests/llm.rs`. Decisions in `docs/DECISIONS.md` (commit `6b1f491`).
- Phase 4 gate run (release build, CPU Flex; `data/` and `checkpoints/` are gitignored):
  - `python scripts/download_tinystories.py --split valid` then `python scripts/prepare_tokens.py data/tinystories-valid.txt data/tinystories-valid.bin` -> 22,502,601 tokens.
  - Program `data/train_10m.luffy`: `tokens("data/tinystories-valid.bin", context=256)`, `GPT(context=256, dim=384, layers=6)` (`params=10844160`), `train(model, data, steps=600, batch=4, lr=0.0003, checkpoint=200, checkpoint_dir="checkpoints/tinystories", log_every=25)`.
  - First run killed after `step 200/600  saved checkpoint to checkpoints/tinystories`; loss at step 200 = `2.5529`.
  - Resumed same command: `resumed from checkpoint in checkpoints/tinystories at step 200`; step 201 loss = `2.5375` (no jump); step 600 loss = `2.2988` (`done: steps 200..600 in 412.3s`).
  - Sample (prompt `Once upon a time`, length 200, seed 1; control byte 0x1d shown as `\\x1d`):
    `Once upon a timed wanour the nd sost an d midupleagheitithd tof tof, wa r win the a o astlinern s hirus arm. we to\\x1diree, wa tofd he wand sthe The bin h s anend t. he an. Mat. t Henanom. On te I whe The to There w can`

## Quality gates

- `cargo fmt --check`: pass (exit 0); `cargo clippy --all-targets -- -D warnings`: pass (exit 0); `cargo test`: pass, 185 tests.
- `cargo build --release` (target `/d/luffy-target`): pass (exit 0).
- Phase 4 gate: 10M model trained on TinyStories, kill/resume loss continuity confirmed. Human sample approval and sign-off pending.

## Open questions / blocked

- Sample quality is limited by 600 CPU steps (loss 2.30); ask the human to approve it or request more steps.
- User-defined `model` blocks are still not implemented; only the `GPT(...)` preset exists. New syntax needs human approval.
- Tokenizer: byte-level, vocab 256 (recorded).

## Next task

Human approves the sample and signs off Phase 4. Then start Phase 5 (memory planner) or add `model` blocks if approved.
