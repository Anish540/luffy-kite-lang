# Luffy language reference

This page describes the language as implemented today. For the reasoning behind
the choices, see `docs/DECISIONS.md`. For errors and fixes, see `docs/errors.md`.

## Running programs

```sh
luffy run FILE.luffy
```

`luffy run` parses, type-checks, and interprets the file. Printed output goes
to stdout. On an error, earlier output is kept, the rendered error (message,
line, caret, `fix:`) goes to stderr, and the exit code is 1.

Source files are UTF-8, use `#` comments, and separate blocks by indentation
(4 spaces per level; tabs are rejected). Newlines inside `()`, `[]`, and `{}`
are ignored.

## Keywords (19)

`and`, `or`, `not`, `if`, `elif`, `else`, `while`, `for`, `in`, `def`,
`return`, `break`, `continue`, `pass`, `True`, `False`, `None`, `budget`,
`auto`.

`budget` starts a budget statement. `auto` is the special value for
`batch=auto`. No other keywords exist. User-defined `model` blocks are a
proposal in `docs/PROPOSALS.md`, not part of the language yet.

## Values and literals

- `None`, `True`, `False`
- 64-bit signed integers: `0`, `42`, `-7`
- floats: `3.14`, `1e-5` (formatted like Python when printed)
- strings: `'...'` and `"..."`, with `\n \t \r \0 \\ \' \"` escapes
- f-strings: `f"Hello, {name}!"`; a spec after `:` uses
  `[[align]<width>[.precision][type]]` where align is `<`, `>`, `^` and type
  is `s`, `d`, or `f` (for example `f"{value:6.2f}"`)
- lists: `[1, 2, 3]`, nested lists, and comprehensions
  `[x * 2 for x in values if x > 0]`
- functions: created by `def`; can be stored and passed as values
- tensor, model, token-data, and gradient values created by the built-ins below

Types are optional. Tensor shapes can be annotated with `Float[...]` and
`Int[...]`:

```luffy
def project(x: Float[batch, dim], w: Float[dim, out]) -> Float[batch, out]:
    return matmul(x, w)

x: Float[2, 2] = ones([2, 2])
```

Shape names such as `batch` and `dim` are checked at compile time. Untyped code
still gets compile-time checks where shapes are known.

## Operators

- Arithmetic: `+`, `-`, `*`, `/` (true division), `//` (floor division),
  `%`, `**` (power)
- Comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=`, including chains such as
  `0 < x < 10`
- Logic: `and`, `or` (short-circuit and return an operand), `not`
- Membership: `in`, `not in`
- Conditional expression: `value_if_true if condition else value_if_other`
- `+` joins strings and lists; `*` repeats strings and lists; `+` adds tensors
- Integer overflow is a runtime error.

## Statements and blocks

```luffy
name = value
name += 1            # also -= *= /= //= %= **=
x: Float[2] = ones([2])

if condition:
    ...
elif other:
    ...
else:
    ...

while condition:
    break
    continue

for item in values:
    pass

def add(a, b=1):
    return a + b
```

- `if` / `elif` / `else`, `while`, and `for ... in ...` use indented blocks.
- `for` iterates over lists and strings. `range(...)` returns a real list.
- `break` and `continue` affect the nearest loop; `pass` does nothing.
- `def` supports positional arguments, keyword arguments, defaults, nested
  functions, closures, recursion, and functions as values. Defaults are
  evaluated once, when `def` runs. Recursion is capped at 100 nested calls.
- There are no block scopes: loops and `if` share the surrounding scope.
  List comprehensions get a child scope.
- Unannotated return / argument types are inferred as `any` where needed.

## Built-in functions

Core:

| Call | Result |
| --- | --- |
| `print(a, b, ...)` | Prints values separated by spaces, one line; returns `None`. |
| `len(x)` | Length of a string (characters) or list. |
| `range(stop)` / `range(start, stop[, step])` | List of integers; at most 10,000,000 items. |
| `str(x)` | String form of a value. |
| `int(x)` / `float(x)` / `bool(x)` | Conversions; `int("42")` and `float("2.5")` trim whitespace. |
| `abs(x)` | Absolute value. |
| `min(...)` / `max(...)` | Smallest / largest of several arguments or one non-empty list. |
| `sum(list[, start])` | Sum of a list, or of a float tensor (returns a tensor). |

Lists and strings:

- List methods: `append(value)`, `pop()` (last item), `pop(index)`.
- String methods: `upper()`, `lower()`, `strip()`, `split()` /
  `split(separator)`, `join(list_of_strings)`, `replace(old, new)`,
  `startswith(prefix)`, `endswith(suffix)`.
- Strings and lists support indexing `x[i]`, negative indices, and slicing
  `x[start:end]` (no step). Slice bounds are clamped.
- Lists have reference semantics (`alias = a; alias.append(1)` changes `a`);
  slices, `a[:]`, `a + b`, and `a * n` make new lists. Strings are immutable.
- Repeating a string or list is capped at 100,000,000 items.

## Tensors and gradients

All tensor calls live in the Rust tensor module; Luffy sees them as built-ins.

| Call | Meaning |
| --- | --- |
| `tensor(data, requires_grad=False)` | Float tensor from nested lists. |
| `int_tensor(data)` | Integer tensor from nested lists. |
| `zeros(shape, requires_grad=False)` / `ones(shape, requires_grad=False)` | Filled float tensor of the given shape list. |
| `matmul(a, b)` / `add(a, b)` | Matrix product / element-wise sum of float tensors. |
| `softmax(x, dim=-1)` | Softmax along an axis. |
| `layer_norm(x, gamma, beta=None, eps=1e-5)` | Layer normalization. |
| `embedding(weights, indices)` | Look up rows with an integer tensor. |
| `cross_entropy(logits, targets)` | Cross-entropy loss from float logits and integer targets. |
| `backward(loss)` | Backward pass; `loss` must be a scalar float tensor. Returns a `GradStore`. |
| `grad(grads, tensor)` | Gradient of `tensor` in a `GradStore`, or `None`. |
| `reshape(x, shape)` / `shape(x)` / `tolist(x)` | Shape helpers and conversion back to nested lists. |
| `mean(x)` | Mean of a float tensor (returns a scalar tensor). |

Methods: float tensors have `shape()`, `tolist()`, `sum()`, `mean()`,
`softmax(dim=-1)`, `reshape(shape)`, `backward()`, and `require_grad()`;
integer tensors have `shape()` and `tolist()`; a gradient store has
`grad(tensor)`.

Shape mismatches are reported as compile-time type errors where the shapes are
known, or as runtime errors with a `fix:` line otherwise.

## Tokens, models, training, and sampling

### Token files

`tokens(path, context=256)` memory-maps a byte-level token file. The format is
the 6-byte magic `LUFFY1`, a 4-byte little-endian vocab size (`256`), then one
byte per token (UTF-8 text bytes). Create one with:

```sh
python scripts/prepare_tokens.py input.txt output.bin
```

`context` must be positive, and the file must hold more than `context + 1`
tokens. The dataset and `GPT` model must use the same `context`.

### Model preset

```luffy
model = GPT(vocab=256, context=256, dim=384, layers=6, seed=1337)
```

`vocab` must be 256 (byte tokenizer). Omit `heads` to choose the largest
divisor of `dim` up to `max(1, dim / 64)`; or pass `heads=N`, which must divide
`dim`. `GPT` uses tied token-embedding and output-head weights. `GPT(...)` is
the only model constructor today.

### Budget line

```luffy
budget ram=8GB, vram=4GB
```

Use `ram=...`, `vram=...`, or both. Values are positive sizes with `KB`, `MB`,
or `GB` (or plain bytes). Without a `budget` line, Luffy uses detected system
RAM and VRAM (and a 2 GiB RAM fallback if detection fails). The planner chooses
the micro-batch size, gradient accumulation, and gradient checkpointing to fit
the smaller of the RAM and VRAM budgets.

### Training

```luffy
train(model, data, steps=1000, batch=8, lr=0.0003,
      checkpoint=500, checkpoint_dir="checkpoints",
      seed=1337, log_every=10)
```

- `model` must come from `GPT(...)`, and `data` from `tokens(...)`, with
  matching `context` and vocab.
- `steps` is the total number of optimizer steps (at least 1).
- `batch=N` is the micro-batch size (at least 1). `batch=auto` picks the
  largest micro-batch that fits and uses `effective=N` (default 8) to reach the
  requested effective batch through gradient accumulation. With a fixed
  `batch`, `effective=N` also enables accumulation.
- `lr` must be positive. The optimizer is AdamW with weight decay `0.01` and
  gradient clipping `1.0`; the schedule warms up linearly and then decays with
  cosine to 10% of `lr`.
- `checkpoint=K` saves model, optimizer, and step state every `K` steps into
  `checkpoint_dir` (`checkpoint=0` disables saving). If a saved checkpoint
  exists in that folder, training resumes from its step and continues to the
  requested total `steps`. A checkpoint saved for a different `GPT(...)` shape
  is rejected with a clear error.
- `log_every=N` prints progress (the first step after resume, the final step,
  and every Nth step).
- If the model cannot fit the budget, the error shows weights, gradients,
  optimizer state, activations, capacity, estimated total, and a `fix:` line
  suggesting a smaller model or a larger budget.

### Sampling

```luffy
text = sample(model, prompt="", length=100, temperature=0.8, seed=1337)
```

`sample` returns `prompt` plus `length` generated byte tokens decoded as
lossy UTF-8. `temperature` must be positive; `length` must be at most 100,000.
An empty prompt starts from a newline byte.

## Limits and unsupported features

Not supported yet: classes/objects, dictionaries, tuples, sets, lambdas,
exceptions, imports/modules, decorators, `global`/`nonlocal`, `while`/`for`
`else`, slice steps (`a[::2]`), `input()`, and user-defined `model` blocks.
Built-in functions can be called but are not first-class values. There are no
`luffy build` or package-manager commands yet; release install scripts are in
`scripts/install.sh` and `scripts/install.ps1`.
