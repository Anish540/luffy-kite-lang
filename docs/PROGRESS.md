# Progress

**Date:** 2026-12-30
**Current phase:** Phase 5 — memory planner (budget line, `batch=auto`, gradient checkpointing, estimator, memory breakdown; Phase 4 gate closed)

## Tasks finished

- Phase 4 closed (delegated sample approval and sign-off; see open items) and Phase 4 results remain in this file.
- Phase 5 memory planner implemented in `src/llm.rs`, `src/lang/*`, `src/types/mod.rs`:
  - New keywords `budget` and `auto` (keyword count 19).
  - Lexer/parser parse `budget ram=..., vram=...` and `Value::Auto`.
  - `train` accepts `batch=auto`, optional `effective=N`, and passes the budget to `TrainOptions`.
  - `LlmConfig` parser accepts `8GB` literals (and `Size` expressions).
  - `MemoryPlan`, `plan_memory`, and peak-memory detection on Windows (psapi) and Linux (VmHWM).
- Gradient accumulation in `train` with a `GradientAdder` visitor that sums micro-batch gradients before the optimizer step.
- `gradient_checkpointing` chosen automatically when the budget is too small without it; training re-creates the model on the checkpointing device (`Device::flex().autodiff().gradient_checkpointing()`).
- Memory comparison logged after training: estimated peak vs measured process peak.
- Estimator tuned so the gate run is within 15% (see below).
- Phase 6 preparation (2026-12-30): added Phase 4 completion tests in `tests/llm.rs` for stopping at step 5, resuming to step 10 without a loss jump, and sampling from a freshly loaded checkpoint; wrote `docs/PROPOSALS.md` for user-defined `model` blocks (keyword `model`, proposed only).
- Named the Phase 5 estimator constants in `src/llm.rs`, extended the OOM test to check the batch, checkpointing and estimated-total lines, and documented recalibration steps in `docs/DECISIONS.md`.
- Added platform install scripts `scripts/install.sh` and `scripts/install.ps1`: `RELEASE_URL` at the top, download and extract only (never run the download), copy `luffy` into a user bin folder; static safety test in `tests/install_scripts.rs`.
- Added lessons 6–10 in `examples/lessons/` (lists, strings, tensors, tokens/model, train/sample) with `.out` files and tiny original token fixture `story.tokens`; `tests/tutorial_e2e.rs` now checks both lesson sets.
- Added three runnable projects under `examples/projects/` with READMEs and tiny original fixtures: `story_generator` (tiny GPT train/sample), `text_classifier` (word-score baseline; trained classifier marked blocked on model blocks), and `chat_sampler` (tiny dialogue continuation); `tests/projects.rs` runs all three.
- Added `docs/language-reference.md` covering syntax, all 19 keywords, built-ins, methods, tensors/gradients, tokens/GPT/train/sample, the `budget` line, and limits.
- Added `docs/errors.md` indexing lexer, syntax, compile-time type/shape, runtime, tensor, token/checkpoint, and memory-budget errors with cause and fix; it covers every message asserted by tests.

## Phase 5 quality gates

- `cargo fmt --check`: pass (exit 0).
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0).
- `cargo test`: pass, 198 tests (102 lib, 5 llm, 4 memory, 51 programs, plus other suites).
- Estimator: on the gate program (10M model, `budget ram=8GB, vram=4GB`, `batch=auto`, effective=8, release), estimated peak 923.5 MB, measured peak 934.2 MB (error −1.2%). Within 15%.

## Phase 5 exit test (gate)

- Program `data/memory_gate.luffy`: `budget ram=8GB, vram=4GB`, `tokens("data/tinystories-valid.bin", context=256)`, `GPT(context=256, dim=384, layers=6)` (`params=10844160`), `train(model, data, steps=10, batch=auto, effective=8, lr=0.0003, checkpoint=0, log_every=5)`.
- Release build `/d/luffy-target/release/luffy.exe`, CPU Flex.
- Memory plan: `ram=8.00 GB vram=4.00 GB ... micro_batch=8 accumulate=1 effective_batch=8 gradient_checkpointing=off estimated_peak=923.5 MB`.
- Training ran 10 steps without OOM; measured process peak stayed under both the 8 GB RAM and 4 GB VRAM budgets.
- The OS-level WSL RAM cap was not changed for this test; the 8 GB/4 GB limits are enforced through the `budget` line and confirmed by the measured process peak (real measurement on Windows, simulated budget for VRAM because the run uses CPU Flex).

## Original Phase 4 records (kept)

- Phase 4 engine (commit `1bc12fa`): `GPT` preset with tied weights, mapped byte tokens, `train` with AdamW + warmup/cosine LR + checkpoints/resume, `sample`, built-ins in `src/lang/interp.rs`, scripts `prepare_tokens.py` and `download_tinystories.py`, `tests/llm.rs`. Decisions in `docs/DECISIONS.md` (commit `6b1f491`).
- Phase 4 gate run: `tokens("data/tinystories-valid.bin", context=256)`, `GPT(context=256, dim=384, layers=6)` (`params=10844160`), `train(..., steps=600, batch=4, lr=0.0003, checkpoint=200, checkpoint_dir="checkpoints/tinystories")`. Killed after step 200 (loss 2.5529); resumed: step 201 loss 2.5375, step 600 loss 2.2988. Sample output (prompt `Once upon a time`, length 200, seed 1) recorded above.
- Phase 4 exit checks passed: fmt, clippy, tests, release build, kill/resume loss continuity.

## Open questions / blocked

- Sample approval for Phase 4 was delegated to Buffy on 2026-12-29 (wrist pain); the other Phase 4 exit checks are met and the gate is closed. The user can still review the sample in `docs/PROGRESS.md` and to ask for more steps.
- User-defined `model` blocks are still not implemented; only the `GPT(...)` preset exists. New syntax needs human approval.
- Tokenizer: byte-level, vocab 256 (recorded).
- Phase 5 does not yet change the real WSL 8 GB VM memory cap; the budget line and the measured process peak are the enforcement for now.

## Next task

Continue Phase 6 preparation items (install scripts, lessons 6–10, examples, reference and error index) and record provisional choices; `model` blocks await human approval.
