# Benchmarks and Reference Checks

## Phase 3: PyTorch Gradient Check (relative tolerance `1e-4`)

Requires Python with `torch` installed:

```bash
python benches/pytorch_grad_check.py
```

## Phase 3: Luffy vs C++ LibTorch Benchmark

Run the Luffy workload in release mode:

```bash
cargo build --release
./target/release/luffy run benches/luffy_bench.luffy
```

Build and run the equivalent C++ LibTorch workload (requires LibTorch in `$LIBTORCH`):

```bash
g++ -O3 -std=c++20 benches/libtorch_bench.cpp \
  -I$LIBTORCH/include -I$LIBTORCH/include/torch/csrc/api/include \
  -L$LIBTORCH/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$LIBTORCH/lib \
  -o target/libtorch_bench
./target/libtorch_bench
```
