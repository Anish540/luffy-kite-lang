# Decisions

Each decision: date, choice, reason.

## 2026-12-25 — Tensor engine and version

**Choice:** Burn `=0.22.1` pinned in `Cargo.toml`, features `cuda` and `flex`.
CUDA is the GPU backend; Flex is the CPU fallback.
**Reason:** Master prompt requires one pinned Burn version, CUDA through
CubeCL, and Flex for CPU. `Cargo.lock` also pins `llvm-sys` to `231.0.5`.

## 2026-12-25 — Rust toolchain

**Choice:** Rust stable, edition 2024. Developed on Rust 1.100.0.
**Reason:** Master prompt fixes Rust stable installed with rustup.

## 2026-12-25 — Correctness reference

**Choice:** PyTorch is only a test-time reference. The current tests use only
the Rust standard library and Burn; no Python is needed to run them.
**Reason:** Master prompt says PyTorch is never a runtime dependency.

## 2026-12-25 — Name and file extension

**Choice:** The project is named "Luffy". The crate and binary are `luffy`,
the file extension is `.luffy`, and tests live in `tests/programs/*.luffy`.
**Reason:** The master prompt fixes the name as Luffy. The human approved the
rename from the earlier working name, approved by the human.

## 2026-12-25 — What the existing code covers

**Choice:** Keep the existing prototype and interpreter. The prototype trains
a character-level GPT in Burn (`src/model.rs`, `src/train.rs`, `src/data.rs`)
and `luffy train` trains and samples it. `luffy run` runs `.luffy` programs.
**Status:** Checkpoint save/reload is implemented in `luffy train` with
`--checkpoint-dir`, `--save-every` and `--resume`, and a reload test confirms the
same seed gives the same sample. Phase 2 error messages now end with a one-line
`fix:` line; `tests/ten_errors.rs` checks the ten most common mistakes.
The first five tutorial lessons are in `examples/` and run end to end with
`tests/tutorial_e2e.rs`. Tester sessions do not exist yet.

## 2026-12-26 — Checkpoint format and version

**Choice:** Burn `0.22.1` burnpack format (`model.bpk` via
`ModuleRecord::save`/`load` + `try_load_record`, and `optimizer.bpk` via
`ModuleOptimizer::save`/`load`) stored under `checkpoints/` (gitignored).
**Reason:** Uses the pinned Burn `0.22.1` recorder API directly without extra
dependencies or format conversion.

## 2026-12-26 — Ten most common mistakes (Phase 2)

**Choice:** Standardize three-part errors (plain-English message, `file:line:col`
with source caret, and one-line `fix:` hint) for the ten most common mistakes
(detailed in `docs/ERRORS_TEN.md` and tested in `tests/ten_errors.rs`):
1. Undefined name
2. Missing colon at the end of `if` / `while` / `for` / `def`
3. Wrong indentation (blocks)
4. Unmatched parentheses, brackets, or braces
5. Bad character in source
6. Type error in a binary operator
7. Calling a non-function or non-callable value
8. Wrong number of arguments
9. Index or slice out of range
10. Division by zero and arithmetic limits

## 2026-12-29 — Phase 3 gradient tolerance and reference versions

**Choice:** Confirm gradient tolerance `1e-4` relative with `1e-5` absolute floor for the Phase 3 checks (the human confirmed it on 2026-12-30). PyTorch reference uses `2.16.0+cpu` (Windows venv at `D:\luffy-pyenv`); C++ benchmark uses LibTorch `2.16.0+cpu` in WSL Ubuntu 24.04 built with `-std=c++20`. Per-op reference gradients are plain-text fixtures in `tests/fixtures/`.
**Reason:** Phase 3 exit test requires a PyTorch gradient match and a C++ benchmark; the checks pass under this tolerance and the human confirmed it on 2026-12-30.

## 2026-12-26 — Keyword count (17 keywords)

**Choice:** Keep the current 17 keywords in `src/lang/lexer.rs`: `and`, `or`,
`not`, `if`, `elif`, `else`, `while`, `for`, `in`, `def`, `return`, `break`,
`continue`, `pass`, `True`, `False`, `None`.
**Reason:** 17 is under the 20-keyword target in `docs/MASTER_PROMPT.md` section
3, so no keywords need to be removed or renamed.

## 2026-12-29 — Phase 3 results and sign-off

**Choice:** Record the Phase 3 checks: the PyTorch gradient check passes under the confirmed tolerance `1e-4`, and the LibTorch benchmark ratio is `0.76` (within the 20% target). The human signed off Phase 3 on 2026-12-30.
**Reason:** Both Phase 3 exit checks are recorded in `docs/PROGRESS.md`; the human reviewed them and signed off the phase.

## 2026-12-29 — Phase 4 tokenizer: byte-level

**Choice:** Byte-level tokenizer with vocab 256. A token file is 6 bytes `LUFFY1`, a 4-byte little-endian vocab size (256), then one byte per token (the UTF-8 bytes of the text). The human confirmed byte-level for 1.0 on 2026-12-30.
**Reason:** No training step is needed, it works for any text, and it matches the Phase 1 character model. BPE is deferred until after 1.0.

## 2026-12-29 — Phase 4 syntax: built-in functions, no new keywords

**Choice:** `GPT(vocab=256, context=256, dim=384, layers=6, heads=auto, seed=1337)`, `tokens("file.bin", context=256)`, `train(model, data, steps=1000, batch=8, lr=0.0003, checkpoint=500, checkpoint_dir="checkpoints", seed=1337, log_every=10)`, and `sample(model, prompt="", length=100, temperature=0.8, seed=1337)`. Keyword count stays at 17.
**Reason:** Keeps the keyword list under 20 and follows the existing built-in call style. The GPT preset ties the token embedding and output projection weights.

## 2026-12-29 — memmap2 dependency and unsafe mmap

**Choice:** Add `memmap2 = "=0.9.9"` (MIT OR Apache-2.0) and use one `unsafe { Mmap::map(&file) }` call in `src/llm.rs` for the read-only token file mapping.
**Reason:** The master prompt requires memory-mapped token files. The mapping is read-only and the file is not changed by Luffy. The human delegated decisions on 2026-12-29.

## 2026-12-29 — Phase 4 training and checkpoint defaults

**Choice:** AdamW with weight decay 0.01 and gradient clipping 1.0; linear warmup then cosine decay to 10% of `lr`; checkpoints save `model.bpk`, `optimizer.bpk`, and `state.txt` (step plus GPT settings) every `checkpoint` steps. `train` continues to the requested total step count on resume, and rejects a checkpoint with different GPT settings.
**Reason:** Plain beginner defaults, and resume continues from the recorded step without a loss jump.

## 2026-12-29 — Phase 5 memory planner (Buffy takes decisions)

**Choice:** Add Phase 5 keywords `budget` and `auto` (keyword count now 19:
17 + budget + auto). Lexer/parser/AST/value/type-checker/interp support
`budget ram=..., vram=...` and `Value::Auto` and `ExprKind::Auto`. `train`
accepts `batch=auto`, optional `effective=N`, and passes the budget through
`TrainOptions` to a new memory planner in `src/llm.rs`. `LlmConfig` parser
accepts byte-size literals like `8GB` (parsed into `TokenKind::Size` and
used via `Value::Size`). `MemoryPlan`, `plan_memory`, `MemoryPlan::summary`,
peak-memory detection on Windows (psapi) and Linux (VmHWM), a memory breakdown,
gradient accumulation with a `GradientAdder` visitor, automatic gradient
checkpointing when the budget is too small, and a post-run memory comparison
(estimated peak vs measured process peak).
**Reason:** The master prompt requires a memory planner that keeps training within
the user's budget, `batch=auto` with gradient accumulation, automatic gradient
checkpointing, a memory breakdown with two suggestions when the model does not
fit, an estimator within 15% of measured peak, and enforcement of an 8 GB RAM
limit and a 4 GB VRAM limit (real or simulated). The human delegated decisions on
2026-12-29 due to a wrist injury, so Buffy chose these specifics and recorded them.

### Phase 5 estimator constants

**Choice:** The planner in `src/llm.rs` uses these named constants:
- Weights: 4 bytes per parameter (f32); gradients: 4 bytes per parameter;
  optimizer state: 8 bytes per parameter (two AdamW moment estimates).
- `BASE_OVERHEAD_BYTES`: 20 MiB for the runtime, token buffers, and allocator
  slack. This is the fixed cost that does not grow with the model or batch.
- `PER_LAYER_HIDDEN_FLOATS`: 29 floats per layer per token at hidden size
  `context * dim`, covering norms, q/k/v projections, attention output,
  feed-forward intermediate, and residuals. Attention scores add
  `2 * context * 4 * dim + heads * context * context` floats per layer, all at
  4 bytes per float.
- `CHECKPOINT_ACTIVATION_PERCENT`: 92, so gradient checkpointing keeps 92% of
  the activation estimate (an 8% reduction), matching Burn's `Balanced`
  checkpointing behavior on this transformer.
**Reason:** Calibrated against measured peak memory on small and medium models,
and a final gate run on Windows CPU Flex with Burn 0.22.1 that landed at −1.2%
error for a 10M-parameter model in release (estimated 923.5 MB, measured
934.2 MB).

**Recalibrating for new hardware or Burn versions:** these numbers are empirical
for Burn 0.22.1 Flex CPU; CUDA, a different Burn version, another transformer
layer, or a different allocator can shift the measured peak. Check the gate
program in release and read the
`memory: estimated peak ..., measured process peak ... (error ...%)` line.
Adjust `BASE_OVERHEAD_BYTES` first for a constant offset, then
`PER_LAYER_HIDDEN_FLOATS` for error that grows with model size or batch, then
`CHECKPOINT_ACTIVATION_PERCENT` if checkpointed runs drift. Re-run the gate and
`cargo test --test memory` after each change; keep the error within 15% and
record the new numbers and machine/backend here. Do not silently keep these
constants when the backend changes.

### Phase 5 VRAM simulation and unsafe FFI

**Choice:** VRAM uses `nvidia-smi` when present; on CPU Flex (the gate run uses
CPU Flex), VRAM is treated as unavailable so the budget uses only the RAM
budget. Peak memory uses `GetProcessMemoryInfo` on Windows and `/proc/self/status`
VmHWM on Linux.
**Reason:** The gate run is on Windows CPU Flex, so a real or simulated VRAM
limit is enforced through the explicit `budget vram=...` line, and the measured
process peak under both budgets confirms the limit.

### Phase 5 out-of-memory behavior

**Choice:** When the model does not fit, `train` returns one `LlmError` whose
message shows weights, gradients, optimizer state, activations with the best
attempt's batch size and checkpointing choice, budget capacity, and estimated
total, and whose one-line `fix:` suggests a smaller model or a higher budget.
**Reason:** The master prompt wants a clear breakdown and two suggestions.

### Phase 5 program-49 compatibility

**Choice:** Rename the variable `budget` in `tests/programs/49_number_stats.luffy`
to `store_budget` so LED-style `budget ...` lines no longer collide with a local
variable named `budget`.
**Reason:** The lexer now treats `budget` as a keyword, so `budget = 25.0` fails
to parse. The renamed program keeps the same behavior and updated expected output.

## 2026-12-30 — Human sign-off and Release 1.0 decisions

**Choice:** On 2026-12-30 the human confirmed these decisions after reviewing `docs/PROGRESS.md` and the gate sample:
- **Phase sign-off:** Phases 3, 4, and 5 are signed off. Phase 6 remains in progress until its exit test and human sign-off.
- **Tokenizer:** Byte-level (vocab 256, `LUFFY1` header) is confirmed for 1.0; BPE stays deferred.
- **PyTorch gradient tolerance:** `1e-4` relative with `1e-5` absolute floor is confirmed.
- **Phase 4 sample approval:** The human approved the step-600 TinyStories sample (prompt `Once upon a time`, length 200, seed 1, loaded from `checkpoints/tinystories`).
- **Licence:** MIT OR Apache-2.0. Add `LICENSE-MIT` and `LICENSE-APACHE`; `Cargo.toml` declares `license = "MIT OR Apache-2.0"`.
- **Model blocks:** Keep deferred; the language keeps 19 keywords and `docs/PROPOSALS.md` remains a proposal. The text classifier stays a word-score baseline.

**Reason:** `docs/MASTER_PROMPT.md` reserves licence, sign-off, tokenizer, tolerance, sample approval, and keyword changes to the human; the human gave these answers on 2026-12-30.

## 2026-12-30 — Release v0.1.0 published

**Choice:** Publish `v0.1.0` at `https://github.com/Anish540/luffy-kite-lang/releases/tag/v0.1.0` with `luffy-x86_64-pc-windows-msvc.zip` and `luffy-x86_64-unknown-linux-gnu.tar.gz`; both archives include the binary, `LICENSE-MIT`, `LICENSE-APACHE`, and `README.md`. The installers use `/releases/latest/download` and passed end-to-end against the live GitHub release on Windows and Linux (lessons 01 and 10 matched their `.out` files). Merge `bd66abe` preserves the public repository's initial `main` history, and `main` and `master` both point to it.
**Reason:** Phase 6 requires public Windows and Linux release binaries with install scripts; `main` is the public default branch, so it carries the release source, and the phase remains open until the 30-minute new-user exit test and human sign-off.

## 2026-12-30 — Lexer robustness for broken programs

**Choice:** The lexer caps open bracket nesting at 64 (`MAX_BRACKET_DEPTH`).
A source with more than 64 open `(` or `[` brackets fails with a lex error:
"nested brackets are too deep (max 64)". A float literal that does not parse
to a finite value (for example `1e999`) also fails with a lex error:
"float literal '1e999' is too large (max ~1.8e308)". Empty programs and
list literals with mixed element types stay valid.
**Reason:** Deeply nested brackets crashed the interpreter with a stack
overflow (about 50 or more open levels) instead of a Luffy error, and
`1e999` parsed as infinity. Existing tests (`lang::parser::tests::empty_program_has_no_statements`,
`lang::interp::tests::builtin_functions`, `lang::interp::tests::method_errors`)
and the README example (the `students` list) require empty programs and
mixed-type list literals to be valid, so those were not made errors.

## 2026-12-30 — Broken-program test list

**Choice:** `tests/broken_programs.rs` holds 129 broken sources: unfinished
lines, unclosed parentheses/brackets/strings, bad indentation, unknown names,
huge integers, huge floats, index out of range, division by zero, wrong
argument counts, and unclosed delimiters with 16 to 25 open brackets.
Two tests run each source: it must make the interpreter return a Luffy
error (message must contain the three-part format: a header line, the
source line with a caret, and a one-line `fix:` line), and the same valid
programs must give the same output on every run.
**Reason:** The task requires a test with at least 100 broken programs;
list literals with mixed element types and empty files are intentionally
valid (see the decision above), so they are not in the broken list.
