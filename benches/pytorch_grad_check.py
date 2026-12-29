"""Phase 3 gradient reference check against PyTorch (relative tolerance 1e-4).

For each operation (matmul, softmax, layer_norm, embedding, cross_entropy) this
script runs the same inputs and loss in Luffy and PyTorch, computes gradients in
both, writes the PyTorch reference gradients to `tests/fixtures/grad_<op>.txt`,
and prints the largest error per operation.

Run with:
    python benches/pytorch_grad_check.py
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

RTOL = 1e-4
ATOL = 1e-5
FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def flatten(value) -> list[float]:
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            out.extend(flatten(item))
        return out
    return [float(value)]


def rel_error(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-5)


def run_luffy(code: str) -> list[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".luffy", delete=False) as f:
        f.write(code)
        path = Path(f.name)
    try:
        luffy_bin = os.environ.get("LUFFY_BIN")
        if luffy_bin:
            args = [luffy_bin, "run", str(path)]
        else:
            args = ["cargo", "run", "--quiet", "--", "run", str(path)]
        out = subprocess.check_output(args, text=True)
        return [line.strip() for line in out.strip().splitlines()]
    finally:
        path.unlink(missing_ok=True)


def case_matmul():
    luffy = """\
a = tensor([[0.2, -0.4, 0.6], [0.8, -0.1, 0.3]], requires_grad=True)
b = tensor([[0.5, -0.2, 0.3, 0.1], [0.7, -0.4, 0.1, 0.9], [-0.3, 0.6, 0.2, -0.5]], requires_grad=True)
logits = matmul(a, b)
loss = cross_entropy(logits, int_tensor([1, 3]))
grads = loss.backward()
print(grads.grad(a).tolist())
print(grads.grad(b).tolist())
"""
    a = torch.tensor([[0.2, -0.4, 0.6], [0.8, -0.1, 0.3]], requires_grad=True)
    b = torch.tensor(
        [[0.5, -0.2, 0.3, 0.1], [0.7, -0.4, 0.1, 0.9], [-0.3, 0.6, 0.2, -0.5]],
        requires_grad=True,
    )
    logits = a @ b
    F.cross_entropy(logits, torch.tensor([1, 3])).backward()
    return luffy, [("a", a.grad), ("b", b.grad)]


def case_softmax():
    luffy = """\
x = tensor([[0.2, -0.4, 0.7, 0.1], [0.9, 0.3, -0.5, 0.6]], requires_grad=True)
probs = softmax(x, -1)
loss = cross_entropy(probs, int_tensor([2, 0]))
grads = loss.backward()
print(grads.grad(x).tolist())
"""
    x = torch.tensor([[0.2, -0.4, 0.7, 0.1], [0.9, 0.3, -0.5, 0.6]], requires_grad=True)
    probs = torch.softmax(x, dim=-1)
    F.cross_entropy(probs, torch.tensor([2, 0])).backward()
    return luffy, [("x", x.grad)]


def case_layer_norm():
    luffy = """\
x = tensor([[0.2, -0.4, 0.7, 0.1], [0.9, 0.3, -0.5, 0.6]], requires_grad=True)
gamma = tensor([1.2, 0.8, 1.1, 0.7], requires_grad=True)
beta = tensor([0.1, -0.2, 0.3, 0.0], requires_grad=True)
normed = layer_norm(x, gamma, beta, 1e-5)
loss = cross_entropy(normed, int_tensor([1, 2]))
grads = loss.backward()
print(grads.grad(x).tolist())
print(grads.grad(gamma).tolist())
print(grads.grad(beta).tolist())
"""
    x = torch.tensor([[0.2, -0.4, 0.7, 0.1], [0.9, 0.3, -0.5, 0.6]], requires_grad=True)
    gamma = torch.tensor([1.2, 0.8, 1.1, 0.7], requires_grad=True)
    beta = torch.tensor([0.1, -0.2, 0.3, 0.0], requires_grad=True)
    normed = F.layer_norm(x, [4], gamma, beta, 1e-5)
    F.cross_entropy(normed, torch.tensor([1, 2])).backward()
    return luffy, [("x", x.grad), ("gamma", gamma.grad), ("beta", beta.grad)]


def case_embedding():
    luffy = """\
w = tensor([[0.2, -0.4, 0.6], [0.8, -0.1, 0.3], [0.5, 0.9, -0.2], [-0.6, 0.4, 0.1], [0.7, 0.2, -0.8]], requires_grad=True)
ids = int_tensor([[0, 2], [4, 1]])
emb = embedding(w, ids)
flat = emb.reshape([4, 3])
loss = cross_entropy(flat, int_tensor([1, 0, 2, 1]))
grads = loss.backward()
print(grads.grad(w).tolist())
"""
    w = torch.tensor(
        [
            [0.2, -0.4, 0.6],
            [0.8, -0.1, 0.3],
            [0.5, 0.9, -0.2],
            [-0.6, 0.4, 0.1],
            [0.7, 0.2, -0.8],
        ],
        requires_grad=True,
    )
    ids = torch.tensor([[0, 2], [4, 1]], dtype=torch.long)
    emb = F.embedding(ids, w)
    flat = emb.reshape(4, 3)
    F.cross_entropy(flat, torch.tensor([1, 0, 2, 1])).backward()
    return luffy, [("w", w.grad)]


def case_cross_entropy():
    luffy = """\
logits = tensor([[0.2, -0.4, 0.7, 0.1], [0.9, 0.3, -0.5, 0.6]], requires_grad=True)
loss = cross_entropy(logits, int_tensor([2, 0]))
grads = loss.backward()
print(grads.grad(logits).tolist())
"""
    logits = torch.tensor(
        [[0.2, -0.4, 0.7, 0.1], [0.9, 0.3, -0.5, 0.6]], requires_grad=True
    )
    F.cross_entropy(logits, torch.tensor([2, 0])).backward()
    return luffy, [("logits", logits.grad)]


CASES = [
    ("matmul", case_matmul),
    ("softmax", case_softmax),
    ("layer_norm", case_layer_norm),
    ("embedding", case_embedding),
    ("cross_entropy", case_cross_entropy),
]


def write_fixture(op: str, source: str, grads: list[tuple[str, torch.Tensor]]) -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"op: {op}", "source_begin", source.rstrip("\n"), "source_end"]
    for name, tensor in grads:
        values = " ".join(f"{v:.9g}" for v in flatten(tensor.detach().tolist()))
        lines.append(f"grad {name}: {values}")
    path = FIXTURE_DIR / f"grad_{op}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    failed = False
    for op, case_fn in CASES:
        source, torch_grads = case_fn()
        luffy_out = run_luffy(source)
        if len(luffy_out) != len(torch_grads):
            print(f"{op}: FAIL expected {len(torch_grads)} output lines, got {len(luffy_out)}")
            failed = True
            continue
        op_max_rel = 0.0
        op_max_abs = 0.0
        ok = True
        for idx, (name, tgrad) in enumerate(torch_grads):
            luffy_vals = flatten(json.loads(luffy_out[idx]))
            torch_vals = flatten(tgrad.detach().tolist())
            if len(luffy_vals) != len(torch_vals):
                print(f"{op}.{name}: FAIL size mismatch {len(luffy_vals)} vs {len(torch_vals)}")
                ok = False
                failed = True
                continue
            for a, b in zip(luffy_vals, torch_vals):
                diff = abs(a - b)
                op_max_abs = max(op_max_abs, diff)
                op_max_rel = max(op_max_rel, rel_error(a, b))
                if diff > RTOL * max(abs(a), abs(b)) + ATOL:
                    ok = False
                    failed = True
        write_fixture(op, source, torch_grads)
        status = "PASS" if ok else "FAIL"
        print(
            f"{op}: {status} max_abs_error={op_max_abs:.3e} "
            f"max_rel_error={op_max_rel:.3e} (rtol={RTOL:g}, atol={ATOL:g})"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
