# Progress

**Date:** 2026-12-29
**Current phase:** Phase 3 — types, shapes and tensors (exit checks pass; waiting for human sign-off)

## Tasks finished

- PyTorch gradient check for five operations, fixtures in `tests/fixtures/`, Rust fixture test in `tests/grad_fixtures.rs` (commit `cd5e5ea`).
  - Command: `LUFFY_BIN=.../luffy.exe python benches/pytorch_grad_check.py` (PyTorch `2.16.0+cpu`, tolerance `1e-4` relative confirmed by human).
  - Max relative errors: matmul `2.164e-7`, softmax `2.215e-7`, layer_norm `7.580e-6`, embedding `9.892e-8`, cross_entropy `1.223e-7`.
  - Max absolute errors: matmul `7.451e-9`, softmax `1.490e-8`, layer_norm `1.863e-7`, embedding `7.451e-9`, cross_entropy `2.980e-8`.
- LibTorch benchmark build uses C++20 for LibTorch 2.16 (commit `43aa2b5`).
  - Luffy command: `./target/release/luffy.exe run benches/luffy_bench.luffy` (whole-process wall, 10 runs, release build dated 2026-12-26, no `src/` changes since).
  - Luffy: 50 steps, median **54.0 ms** (min 51, max 59); 1.08 ms/step.
  - LibTorch command (WSL Ubuntu 24.04, LibTorch `2.16.0+cpu` at `/mnt/d/luffy-libtorch/libtorch`):
    `g++ -O3 -std=c++20 benches/libtorch_bench.cpp -I$LIBTORCH/include -I$LIBTORCH/include/torch/csrc/api/include -L$LIBTORCH/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$LIBTORCH/lib -o libtorch_bench && ./libtorch_bench`
  - LibTorch: 50 steps, median **71.4 ms** (min 57.8, max 91.8); 1.43 ms/step.
  - Ratio (median Luffy / LibTorch): **0.76**; Luffy is within the 20% target (best-time ratio 0.88).

## Quality gates

- `cargo fmt --check`: pass (exit 0)
- `cargo clippy --all-targets -- -D warnings`: pass (exit 0)
- `cargo test`: pass (exit 0) — 182 tests (102 unit, 3 `char_lm`, 8 `cli`, 1 `grad_fixtures`, 51 `programs`, 10 `ten_errors`, 4 `tensors`, 3 `tutorial_e2e`)

## Open questions / blocked

- Human sign-off of Phase 3 is pending (Step A gate). No blocking technical items.
- Local tools not in the repo: PyTorch venv at `D:\luffy-pyenv`, LibTorch at `D:\luffy-libtorch`.

## Next task

Human signs off Phase 3 in this file. Then start Phase 4 (training built-ins); first ask the human to choose a byte-level or BPE tokenizer before coding.
