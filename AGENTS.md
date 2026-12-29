# AGENTS.md — rules for coding agents

Read `AGENTS.md` and `docs/MASTER_PROMPT.md`, then continue from `docs/PROGRESS.md`.

## Project

Luffy (working name): a small Python-like language for building and training
LLMs on low-spec PCs.

## Targets

- User PC: 8 GB RAM, 4-core CPU, at most 4 GB VRAM.
- Developer PC: AMD Ryzen 7 7800X3D, RTX 5070 Ti (16 GB VRAM), 32 GB RAM,
  Ubuntu on WSL 2.
- Speed: aim within 20% of equivalent C++ programs (LibTorch for training).

## Stack

- Compiler and runtime: Rust.
- Tensors and gradients: Burn (CUDA on the developer PC). Pin one version.
- Keep all Burn calls in one module.
- `luffy run` uses an interpreter. An LLVM release compiler comes after 1.0.
- Python and PyTorch are only for checking results in tests.

## Current phase: 6, Release 1.0

Read `docs/PROGRESS.md` for status. Phases 3–5 are signed off (2026-12-30);
release `v0.1.0` is published at
`https://github.com/Anish540/luffy-kite-lang/releases/tag/v0.1.0` with Windows
and Linux assets, and both GitHub-release installer flows passed end-to-end.
Phase 6 remains in progress: the 30-minute new-user exit test and human sign-off
are pending. User-defined `model` blocks stay deferred unless the human approves
them.

## Working rules

- Propose a short plan and wait for approval before a change touching more than
  3 files.
- One small task per change. Add or update tests with it.
- Before saying a task is done, run `cargo fmt --check`, `cargo clippy` and
  `cargo test`, and report the real output.
- Never delete or weaken a test to make it pass.
- Check Burn's documentation for the pinned version instead of guessing its API.
- Ask before adding a dependency.
- Explain new Rust concepts briefly in plain English.
- Never commit datasets, checkpoints or API keys.

## Ease of learning (top priority)

- One standard syntax per task. Do not add a second way to do the same thing.
- Keep the keyword list small (about 20). New keywords or syntax need approval
  and three example programs a beginner could read.
- Use plain words and Python's names where they exist.
- Every setting has a default. Types are optional and never required.
- Error messages explain the problem in plain English and show a one-line fix.
- Keep the first lessons runnable on the first try. Test changes with the
  example programs in `examples/`.
