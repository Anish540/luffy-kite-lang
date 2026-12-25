// Phase 3 C++ LibTorch reference benchmark for the same small MLP/embedding step.
// Build inside WSL / Linux with LibTorch extracted to $LIBTORCH:
//   g++ -O3 -std=c++17 benches/libtorch_bench.cpp -I$LIBTORCH/include -I$LIBTORCH/include/torch/csrc/api/include -L$LIBTORCH/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$LIBTORCH/lib -o libtorch_bench
// Run:
//   ./libtorch_bench

#include <torch/torch.h>
#include <chrono>
#include <iostream>

int main() {
    auto w = torch::ones({64, 64}, torch::requires_grad());
    auto ids = torch::zeros({8, 16}, torch::kLong);
    auto gamma = torch::ones({64}, torch::requires_grad());
    auto beta = torch::zeros({64}, torch::requires_grad());
    auto proj = torch::ones({64, 64}, torch::requires_grad());
    auto targets = torch::zeros({128}, torch::kLong);

    const int steps = 50;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        auto emb = torch::embedding(w, ids);
        auto normed = torch::layer_norm(emb, {64}, gamma, beta, 1e-5);
        auto flat = normed.reshape({128, 64});
        auto logits = torch::matmul(flat, proj);
        auto loss = torch::nn::functional::cross_entropy(logits, targets);
        loss.backward();
    }
    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "libtorch " << steps << " steps: " << ms << " ms (" << (ms / steps) << " ms/step)\n";
    return 0;
}
