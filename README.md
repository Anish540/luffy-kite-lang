# Luffy (working name)

A small Python-like language for building and training LLMs on low-spec PCs.
Work in progress: the compiler and runtime are written in Rust, tensors come from
[Burn](https://burn.dev) (pinned to `0.22.1`), and `luffy run` uses a tree-walking
interpreter. An LLVM release compiler is planned after 1.0.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Tiny character-level GPT prototype in plain Burn (train + generate, CUDA backend) | Done |
| 2 | Lexer, parser, interpreter, clear error messages with a `fix:` line, `luffy run FILE`, 50 example programs, first five tutorial lessons in `examples/`, end-to-end test in `tests/tutorial_e2e.rs` | Done |
| 3+ | See the project plan: LLM language features, training integration, packaging | Not started |

## What you can do today

This is a small Python-like language. You can:

- **Run a program from a file.**
  `cargo run -- run examples/01_hello.luffy`

- **Run one of the five tutorial lessons.**
  Start with `examples/01_hello.luffy` and go up to `examples/05_functions.luffy`.
  Each lesson has a matching `.out` file that shows the output it should print.

- **Check that the language still works after you change it.**
  `cargo test` runs 94 unit tests, 2 model tests, 8 CLI tests, 51 program tests,
  10 error tests and 3 tutorial end-to-end tests.

- **Run your own script.**
  Make a file like `myscript.luffy`, then run `cargo run -- run myscript.luffy`.

What the language can do now:
- Variables, numbers (`int` and `float`), strings, lists, and function values.
- `print`, `len`, `range`, `str`, `int`, `float`, `bool`, `abs`, `min`, `max`, `sum`.
- Arithmetic, comparisons, `and` / `or` / `not`, `in` / `not in`, and `a if cond else b`.
- Strings with `'...'` and `"..."`, f-strings, indexing and slicing.
- Lists with `append`, `pop()` and `pop(index)`.
- `if` / `elif` / `else`, `while`, `for ... in ...`, `break`, `continue`, `pass`.
- `def` with positional, keyword and default arguments, nested functions, recursion,
  and functions as values (though built-in functions can only be called, not stored).
- List comprehensions with an optional `if`.

What the language does **not** do yet:
- No type checker and no tensor types (Phase 3).
- Built-in functions are not first-class values.
- Integer overflow is a runtime error, not automatic wrapping.
- Default argument values are evaluated once, when the `def` runs.

## Quick start

Requirements: a recent Rust toolchain (edition 2024; developed on Rust 1.100.1).
The default build enables Burn's `cuda` and `flex` features, so CUDA with
`libdevice` is needed for training on a GPU; running Luffy programs does not need a GPU.

```sh
cargo build --release

# Run a Luffy program
./target/release/luffy run tests/programs/15_fizzbuzz.luffy

# Train the phase 1 prototype language model (defaults shown by --help)
./target/release/luffy train --steps 3000 --batch 32 --block 128 --dim 128 \
    --heads 4 --layers 4 --lr 0.001 --seed 1337 --sample 400 \
    --data data/tinyshakespeare.txt --device auto
```

`--device` accepts `auto`, `cuda` or `flex`. `data/tinyshakespeare.txt` is not
committed; pass `--data PATH` to use any plain-text corpus.

## Running a program

```text
luffy run FILE
```

Program output goes to stdout. On an error the output already printed is kept on
stdout, the rendered error goes to stderr, and the exit code is 1:

```text
runtime error: division by zero (line 2, column 7)
  |
2 | print(1 / 0)
  |       ^^^^^
fix: Avoid the exact value that causes the problem
```

Lex, syntax and runtime errors all use this format: a header with the message and
source position, the offending line, a caret underlining the span, and a one-line
`fix:` that says what to change.

## The language

Luffy looks like a small subset of Python: indentation-based blocks (4 spaces per
level), `#` comments, and dynamic types.

```python
def greet(name, punctuation="!"):
    return f"Hello, {name}{punctuation}"

def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

names = ["Ada", "Linus", "Grace"]
for name in names:
    print(greet(name))

evens = [n for n in range(10) if n % 2 == 0]
print(evens, fib(10))
```

Output:

```text
Hello, Ada!
Hello, Linus!
Hello, Grace!
[0, 2, 4, 6, 8] 55
```

### Supported

- **Values**: `None`, `bool`, 64-bit `int`, `float`, `str`, `list`, function values.
- **Truthiness**: `None`, `False`, `0`, `0.0`, `""` and `[]` are false; everything
  else is true.
- **Operators**: `+ - * / // % **` (Python floor-division and remainder rules),
  `== != < <= > >=` including short-circuiting chains such as `0 < x < 10`,
  `and` / `or` returning one of their operands, `not`, `in` / `not in`, and the
  conditional expression `a if cond else b`. `+` also concatenates strings and
  lists, `*` repeats strings and lists.
- **Strings**: `'...'` and `"..."` with `\n \t \r \0 \\ \' \"` escapes (unknown escapes stay verbatim), indexing and
  slicing (no step), f-strings with format specs
  `[[align]<width>[.precision][type]]` where align is `<`, `>`, `^` and type is
  `s`, `d` or `f` (for example `f"{price:.2f}"`).
- **Built-in functions**: `print`, `len`, `range` (1–3 integer arguments, eager list),
  `str`, `int`, `float`, `bool`, `abs`, `min`, `max`, `sum`.
- **List methods**: `append`, `pop()` / `pop(index)`.
- **String methods**: `upper`, `lower`, `strip`, `split` (optional separator),
  `join`, `replace`, `startswith`, `endswith`.
- **Statements**: assignment and augmented assignment (`+= -= *= /= //= %= **=`),
  `if` / `elif` / `else`, `while`, `for ... in ...`, `break`, `continue`, `pass`,
  `def` / `return`.
- **Functions**: positional and keyword arguments, default values, closures, nested
  `def`, recursion, functions as values (passing and storing them works; builtins
  can only be called, not stored).
- **Lists**: literals, indexing and assignment (including nested lists), slicing
  with clamped bounds, concatenation, repetition, equality, and list
  comprehensions with an optional `if`.

### Deliberate limits and differences from Python

- Default argument values are evaluated **once, when `def` runs**.
- Recursion is limited to 100 nested calls; `range()` builds a real list and is
  capped at 10,000,000 items; repeating a string or list is capped at 100,000,000
  items.
- There are no block scopes: loops and `if` share the surrounding function/global
  scope, while list comprehensions get their own child scope. Assignments inside a
  function are local unless they mutate a value from outside (for example a list).
- Lists have reference semantics (`alias = a; alias.append(1)` also changes `a`);
  `a[:]`, slices, `a + b` and `a * n` make new lists. Strings are immutable.
- Built-in functions are not first-class values: `print` cannot be passed around
  or assigned; call it directly.
- Numeric overflow in integer arithmetic is a runtime error.

### Not supported yet

Classes/objects, dicts, tuples, sets, lambdas, exceptions, imports/modules,
decorators, `global`/`nonlocal`, `while`/`for ... else`, slice steps (`a[::2]`),
string methods such as `find`/`index`/`format`, `chr`/`ord`, and any
tensor/LLM-specific language features (those arrive in later phases).

## Repository layout

```text
src/
  main.rs            CLI: `luffy run FILE` and `luffy train [OPTIONS]`
  lib.rs             library crate root
  rng.rs             small seeded PRNG used by the phase 1 model
  data.rs            character dataset and batching
  model.rs           tiny GPT configuration and forward pass (all Burn calls)
  train.rs           training loop and sampling helpers
  lang/
    lexer.rs         tokens, indentation tracking, f-strings
    ast.rs           abstract syntax tree
    parser.rs        recursive-descent / precedence-climbing parser
    value.rs         runtime values, formatting, equality
    env.rs           lexically scoped environments
    interp.rs        tree-walking interpreter, builtins, methods, `run()`
    error.rs         spans, error kinds, source-snippet rendering
examples/
  01_hello.luffy ... 05_functions.luffy   first five tutorial lessons
  *.out              expected output for each lesson
  README.md          lesson list and run commands
tests/
  char_lm.rs         phase 1 model tests
  cli.rs             CLI tests for `luffy run`, errors and help
  programs.rs        phase 2 acceptance harness for the 50 example programs
  ten_errors.rs      golden tests for the ten most common mistakes
  tutorial_e2e.rs    end-to-end run of the five tutorial lessons
  programs/          50 `NN_name.luffy` programs plus matching `.out` files
```

## Tests

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

- `cargo test` runs 94 unit tests (lexer, parser, values, environments,
  interpreter, errors, RNG, data), 2 model tests, 8 CLI tests, 51
  program-suite tests (the 50 example programs plus a check that every file in
  `tests/programs/` is listed and has an `.out` file), 10 error tests and 3
  end-to-end tutorial tests. Run the tutorial tests alone with
  `cargo test --test tutorial_e2e`.
- The 50 programs in `tests/programs/` double as examples: each `.luffy` file has
  an expected `.out` file, and `tests/programs.rs` asserts the interpreter prints
  exactly that. Run one by hand with
  `cargo run -- run tests/programs/41_caesar_cipher.luffy`.
- Tests intentionally use only the std library and the pinned Burn version; no
  Python or PyTorch is needed to run them.

## Notes

- Burn is pinned in `Cargo.toml` (`burn = { version = "0.22.1", features = ["cuda", "flex"] }`)
  and `Cargo.lock` pins `llvm-sys` to `231.0.5`; avoid bumping these casually.
- `luffy build` / AOT compilation, LLM-specific APIs and packaging are later phases
  of the plan; today the entry points are `luffy run` and `luffy train`.
