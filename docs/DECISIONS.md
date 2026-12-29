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

**Choice:** Confirm gradient tolerance `1e-4` relative with `1e-5` absolute floor (proposed in master prompt, confirmed by the human). PyTorch reference uses `2.16.0+cpu` (Windows venv at `D:\luffy-pyenv`); C++ benchmark uses LibTorch `2.16.0+cpu` in WSL Ubuntu 24.04 built with `-std=c++20`. Per-op reference gradients are plain-text fixtures in `tests/fixtures/`.
**Reason:** Phase 3 exit test requires a PyTorch gradient match and a C++ benchmark; the human confirmed the tolerance.

## 2026-12-26 — Keyword count (17 keywords)

**Choice:** Keep the current 17 keywords in `src/lang/lexer.rs`: `and`, `or`,
`not`, `if`, `elif`, `else`, `while`, `for`, `in`, `def`, `return`, `break`,
`continue`, `pass`, `True`, `False`, `None`.
**Reason:** 17 is under the 20-keyword target in `docs/MASTER_PROMPT.md` section
3, so no keywords need to be removed or renamed.

## 2026-12-29 — Phase 3 sign-off

**Choice:** Phase 3 signed off. The human confirmed tolerance `1e-4`, the PyTorch check passed, and the LibTorch benchmark ratio is `0.76` (within the 20% target). The human said to continue and take the remaining decisions while recovering from a wrist injury.
**Reason:** Both Phase 3 exit checks are recorded in `docs/PROGRESS.md`; the human approved continuing.

## 2026-12-29 — Phase 4 tokenizer: byte-level

**Choice:** Byte-level tokenizer with vocab 256. A token file is 6 bytes `LUFFY1`, a 4-byte little-endian vocab size (256), then one byte per token (the UTF-8 bytes of the text).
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
