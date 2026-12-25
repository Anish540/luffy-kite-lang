"""Phase 3 gradient reference check against PyTorch (relative tolerance 1e-4).

Run with:
    python benches/pytorch_grad_check.py
and compare against `cargo test --test tensors` / Luffy output.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F


def check_close(name: str, a: list[float], b: list[float], rtol: float = 1e-4, atol: float = 1e-5) -> None:
    ta = torch.tensor(a, dtype=torch.float32)
    tb = torch.tensor(b, dtype=torch.float32)
    if not torch.allclose(ta, tb, rtol=rtol, atol=atol):
        max_diff = (ta - tb).abs().max().item()
        raise AssertionError(f"{name} mismatch (max diff {max_diff}): luffy={a} torch={b}")


def run_luffy(code: str) -> list[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".luffy", delete=False) as f:
        f.write(code)
        path = Path(f.name)
    try:
        out = subprocess.check_output(["cargo", "run", "--quiet", "--", "run", str(path)], text=True)
        return [line.strip() for line in out.strip().splitlines()]
    finally:
        path.unlink(missing_ok=True)


def main() -> None:
    luffy_out = run_luffy(
        """
w = tensor([[0.2, -0.4], [0.6, 0.8], [-0.1, 0.3]], requires_grad=True)
ids = int_tensor([[0, 2]])
gamma = ones([2], requires_grad=True)
beta = zeros([2], requires_grad=True)
proj = tensor([[0.5, -0.2, 0.3], [0.7, -0.4, 0.1]], requires_grad=True)
bias = tensor([[0.1, 0.2, -0.1]], requires_grad=True)

emb = embedding(w, ids)
normed = layer_norm(emb, gamma, beta, 1e-5)
flat = normed.reshape([2, 2])
logits = matmul(flat, proj) + bias
loss = cross_entropy(logits, int_tensor([1, 2]))
grads = loss.backward()

print(grads.grad(w).tolist())
print(grads.grad(gamma).tolist())
print(grads.grad(beta).tolist())
print(grads.grad(proj).tolist())
print(grads.grad(bias).tolist())
"""
    )

    w = torch.tensor([[0.2, -0.4], [0.6, 0.8], [-0.1, 0.3]], requires_grad=True)
    ids = torch.tensor([[0, 2]], dtype=torch.long)
    gamma = torch.ones([2], requires_grad=True)
    beta = torch.zeros([2], requires_grad=True)
    proj = torch.tensor([[0.5, -0.2, 0.3], [0.7, -0.4, 0.1]], requires_grad=True)
    bias = torch.tensor([[0.1, 0.2, -0.1]], requires_grad=True)

    emb = F.embedding(ids, w)
    normed = F.layer_norm(emb, [2], gamma, beta, 1e-5)
    flat = normed.reshape(2, 2)
    logits = flat @ proj + bias
    loss = F.cross_entropy(logits, torch.tensor([1, 2], dtype=torch.long))
    loss.backward()

    pairs = [
        ("w", w.grad),
        ("gamma", gamma.grad),
        ("beta", beta.grad),
        ("proj", proj.grad),
        ("bias", bias.grad),
    ]
    for idx, (label, tgrad) in enumerate(pairs):
        flat_luffy = torch.tensor(json.loads(luffy_out[idx]), dtype=torch.float32).flatten().tolist()
        check_close(label, flat_luffy, tgrad.flatten().tolist())
    print("PyTorch gradient check passed within rtol=1e-4 for embedding, layer_norm, matmul, add, cross_entropy.")


if __name__ == "__main__":
    main()
