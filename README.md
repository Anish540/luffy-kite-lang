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
| 3 | Tensor types, compile-time shape checks, a Burn tensor wrapper with `backward()` and `grad()` | Done |
| 4+ | See the project plan: LLM-specific built-ins, training integration, packaging | Next |

## What you can do today

This is a small Python-like language. You can:

- **Run a program from a file.**
  `cargo run -- run examples/01_hello.luffy`

- **Run one of the five tutorial lessons.**
  Start with `examples/01_hello.luffy` and go up to `examples/05_functions.luffy`.
  Each lesson has a matching `.out` file that shows the output it should print.

- **Try the tensor examples.**
  See section 12 in the programs below for a tensor forward and backward example.
  Run `cargo test --test tensors` to check the tensor shape and gradient tests.

- **Check that the language still works after you change it.**
  `cargo test` runs the unit tests, the 50 program tests, the error tests, and the
  tensor integration tests.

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
- Tensor types like `Float[3, 3]`, `Int[1, 2]`, `tensor()`, `int_tensor()`, `backward()`,
  `grad()`, and `tolist()`.

What the language does **not** do yet:
- Classes, dicts, tuples, sets, lambdas, exceptions, imports, decorators, and `global`/`nonlocal`.
- Built-in functions are not first-class values.
- Integer overflow is a runtime error, not automatic wrapping.
- Default argument values are evaluated once, when the `def` runs.

## Programs from simple to harder

The examples below use real programs from this repository.

### 1. Say hello

File: `examples/01_hello.luffy`

```luffy
print("Hello, Luffy!")
name = "friend"
print("Hello, " + name + "!")
print(f"1 + 1 = {1 + 1}")
```

Output:

```text
Hello, Luffy!
Hello, friend!
1 + 1 = 2
```

What happens:
- `print` writes a line.
- `name = "friend"` stores a string in a variable.
- `f"..."` inserts values into a string using `{...}`.
- `+` can join strings.

### 2. Variables and numbers

File: `examples/02_variables.luffy`

```luffy
apples = 3
pears = 5
total = apples + pears
print("apples:", apples)
print("pears:", pears)
print("total:", total)
print("half of", total, "is", total / 2)
print("7 // 2 =", 7 // 2, "and 7 % 2 =", 7 % 2)
```

Output:

```text
apples: 3
pears: 5
total: 8
half of 8 is 4.0
7 // 2 = 3 and 7 % 2 = 1
```

What happens:
- `//` is integer division. It rounds down.
- `%` is the remainder.
- `print` can take many values on one line.

### 3. Make choices with `if`, `elif` and `else`

File: `examples/03_choices.luffy`

```luffy
weather = "rain"

if weather == "sun":
    print("Take sunglasses.")
elif weather == "rain":
    print("Take an umbrella.")
else:
    print("Take a jacket.")

age = 12
if age >= 13:
    print("You can watch the film alone.")
else:
    print("Watch the film with an adult.")
```

Output:

```text
Take an umbrella.
Watch the film with an adult.
```

What happens:
- `==` checks equality.
- The first matching branch runs.
- The other branches are skipped.

### 4. Repeat work with a loop

File: `examples/04_loops.luffy`

```luffy
for number in range(5):
    print("Count:", number)

animals = ["cat", "dog", "fox"]
for animal in animals:
    print(animal.upper(), "has", len(animal), "letters")
```

Output:

```text
Count: 0
Count: 1
Count: 2
Count: 3
Count: 4
CAT has 3 letters
DOG has 3 letters
FOX has 3 letters
```

What happens:
- `range(5)` produces `0, 1, 2, 3, 4`.
- `for ... in ...` repeats a block for each value.
- `upper()`, `len()` work on strings.

### 5. Write your own function

File: `examples/05_functions.luffy`

```luffy
def greet(name):
    return f"Hello, {name}!"

def add(a, b=1):
    return a + b

print(greet("Luffy"))
print(greet("world"))
```

Output:

```text
Hello, Luffy!
Hello, world!
```

What happens:
- `def` defines a function.
- `return` gives back the result.
- `b=1` means the second argument is optional.

### 6. Lists: literals, indexing and slicing

File: `tests/programs/18_lists_basics.luffy`

```luffy
numbers = [3, 1, 4, 1, 5]
print(numbers)
print(len(numbers))
print(numbers[0], numbers[2], numbers[-1])
numbers[0] = 10
numbers[-1] = 9
print(numbers)
print(numbers[1:4])
print(numbers[:2])
print(numbers[3:])
print(numbers[-2:])
word = "luffy"
print(word[1:3])
print(word[:-1])
print(word[:])
```

Output:

```text
[3, 1, 4, 1, 5]
5
3 4 5
[10, 1, 4, 1, 9]
[1, 4, 1]
[10, 1]
[1, 9]
[1, 9]
uf
luff
luffy
```

What happens:
- `[3, 1, 4, 1, 5]` is a list literal.
- `numbers[0]` is the first item. `numbers[-1]` is the last item.
- `numbers[a:b]` is a slice. It copies part of the list.
- Strings support the same indexing and slicing.

### 7. Sort the letters of a word

File: `tests/programs/43_anagrams.luffy`

```luffy
def sort_letters(word):
    letters = [ch for ch in word.lower() if ch != " "]
    n = len(letters)
    for i in range(n):
        for j in range(n - 1 - i):
            if letters[j] > letters[j + 1]:
                temp = letters[j]
                letters[j] = letters[j + 1]
                letters[j + 1] = temp
    return "".join(letters)

def are_anagrams(first, second):
    return sort_letters(first) == sort_letters(second)

print(sort_letters("luffy"))
print(are_anagrams("listen", "silent"))
print(are_anagrams("Dormitory", "Dirty room"))
print(are_anagrams("hello", "world"))
```

Output:

```text
ffluy
True
True
False
```

What happens:
- This uses a bubble sort written in the language itself.
- `[ch for ch in word if ...]` is a list comprehension.
- `"".join(letters)` joins the letters back into one string.
- Two words are anagrams if their sorted letters are equal.

### 8. Collatz sequence lengths

File: `tests/programs/44_collatz.luffy`

```luffy
def collatz_steps(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps

for start in range(1, 11):
    print(start, collatz_steps(start))

best = 1
best_steps = 0
for start in range(1, 21):
    steps = collatz_steps(start)
    if steps > best_steps:
        best = start
        best_steps = steps
print("record:", best, best_steps)
```

Output:

```text
1 0
2 1
3 7
4 2
5 5
6 8
7 16
8 3
9 19
10 6
record: 18 20
```

What happens:
- The Collatz rule is simple: half the number if it is even, or triple it and add 1 if it is odd.
- The function counts how many steps get to 1.
- The loop keeps track of the record holder.

### 9. Fibonacci numbers as a list

File: `tests/programs/45_fibonacci_list.luffy`

```luffy
fibs = [0, 1]
while len(fibs) < 12:
    fibs.append(fibs[-1] + fibs[-2])
print(fibs)
print("sum:", sum(fibs))
print("even fibs:", [n for n in fibs if n % 2 == 0])
print("last two:", fibs[-2], fibs[-1])
```

Output:

```text
[0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
sum: 232
even fibs: [0, 2, 8, 34]
last two: 55 89
```

What happens:
- Each new number is the sum of the two previous numbers.
- `append` adds one item to the end of a list.
- The list comprehension keeps only the even numbers.

### 10. 2x2 matrix multiplication

File: `tests/programs/46_matrix_multiply.luffy`

```luffy
def make_matrix(rows, cols):
    matrix = []
    for r in range(rows):
        row = []
        for c in range(cols):
            row.append(0)
        matrix.append(row)
    return matrix

def print_matrix(matrix):
    for row in matrix:
        parts = []
        for value in row:
            parts.append(str(value))
        print(" ".join(parts))

def multiply(a, b):
    size = len(a)
    result = make_matrix(size, len(b[0]))
    for i in range(size):
        for j in range(len(b[0])):
            total = 0
            for k in range(len(b)):
                total += a[i][k] * b[k][j]
            result[i][j] = total
    return result

a = [[1, 2], [3, 4]]
b = [[5, 6], [7, 8]]
print_matrix(a)
print("times")
print_matrix(b)
print("equals")
product = multiply(a, b)
print_matrix(product)
```

Output:

```text
1 2
3 4
times
5 6
7 8
equals
19 22
43 50
```

What happens:
- Matrices are lists of lists.
- `make_matrix` builds a zero matrix with two nested loops.
- `multiply` uses the standard row-by-column rule.

### 11. A small grade report

File: `tests/programs/50_grade_report.luffy`

```luffy
def average(numbers):
    if len(numbers) == 0:
        return 0.0
    return sum(numbers) / len(numbers)

def letter_grade(score):
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    else:
        return "D"

students = [["Ada", [92, 88, 95]], ["Linus", [70, 85, 78]], ["Grace", [100, 96, 99]]]
print("Report")
print("-" * 24)
for student in students:
    name = student[0]
    scores = student[1]
    avg = average(scores)
    print(f"{name:<8} {avg:6.2f}  {letter_grade(avg)}")

best_name = students[0][0]
best_avg = average(students[0][1])
for student in students:
    avg = average(student[1])
    if avg > best_avg:
        best_avg = avg
        best_name = student[0]
print("-" * 24)
print(f"top student: {best_name} ({best_avg:.2f})")
all_scores = []
for student in students:
    for score in student[1]:
        all_scores.append(score)
print("class average:", f"{average(all_scores):.2f}")
print("scores >= 90:", [s for s in all_scores if s >= 90])
```

Output:

```text
Report
------------------------
Ada       91.67  A
Linus     77.67  C
Grace     98.33  A
------------------------
top student: Grace (98.33)
class average: 89.22
scores >= 90: [92, 95, 100, 96, 99]
```

What happens:
- The data is a list of `[name, [scores]]`.
- `average` keeps the logic for one student.
- `letter_grade` turns a number into a letter.
- f-strings like `{avg:6.2f}` format numbers neatly.

### 12. Tensor forward pass and backward pass

This is a small training step made of tensor operations.

```luffy
w = tensor([[0.2, -0.4], [0.6, 0.8], [-0.1, 0.3]], requires_grad=True)
ids = int_tensor([[0, 2]])
gamma = ones([2], requires_grad=True)
proj = tensor([[0.5, -0.2, 0.3], [0.7, -0.4, 0.1]], requires_grad=True)
emb = embedding(w, ids)
normed = layer_norm(emb, gamma)
flat = normed.reshape([2, 2])
logits = matmul(flat, proj)
loss = cross_entropy(logits, int_tensor([1, 2]))
grads = loss.backward()
print(proj.shape())
print(grads.grad(proj).shape())
```

Output:

```text
[2, 3]
[2, 3]
```

What happens:
- `tensor(...)` and `int_tensor(...)` build tensors from nested lists. `ones([2])` builds a vector of ones.
- `requires_grad=True` tells the tensor to keep its gradient.
- `embedding`, `layer_norm`, `reshape`, `matmul`, and `cross_entropy` are tensor operations.
- `loss.backward()` builds the gradient graph and returns a `GradStore`.
- `grads.grad(proj)` reads the gradient for `proj`.
- `shape()` returns the shape as a list.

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

- **Values**: `None`, `bool`, 64-bit `int`, `float`, `str`, `list`, function values, and tensor types such as `Float[3, 3]` and `Int[1, 2]`.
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
  `str`, `int`, `float`, `bool`, `abs`, `min`, `max`, `sum`, and tensor helpers
  `tensor`, `int_tensor`, `backward`, `grad`, `tolist`.
- **List methods**: `append`, `pop()` / `pop(index)`.
- **String methods**: `upper`, `lower`, `strip`, `split` (optional separator),
  `join`, `replace`, `startswith`, `endswith`.
- **Tensor types**: `Float` and `Int` with compile-time shapes, a `GradStore` for
  gradients, and runtime shape checks that stop before execution when a shape mismatch
  is found.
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
- Tensor shapes are checked at compile time where possible. A shape mismatch is a
  clear compile-time error with a `fix:` line.

### Not supported yet

Classes/objects, dicts, tuples, sets, lambdas, exceptions, imports/modules,
decorators, `global`/`nonlocal`, `while`/`for ... else`, slice steps (`a[::2]`),
string methods such as `find`/`index`/`format`, `chr`/`ord`, and any
training-specific language features beyond the basic tensor wrapper. Those arrive
in later phases.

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
  *.out                                    expected output for each lesson
tests/
  char_lm.rs                               phase 1 model tests
  cli.rs                                   CLI tests for `luffy run`, errors and help
  programs.rs                              phase 2 acceptance harness for the 50 example programs
  ten_errors.rs                            golden tests for the ten most common mistakes
  tutorial_e2e.rs                          end-to-end run of the five tutorial lessons
  tensors.rs                               tensor integration tests for backward and grad
  programs/                                50 `NN_name.luffy` programs plus matching `.out` files
```

## Tests

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

- `cargo test` runs the unit tests, the 50 program tests, the error tests, the
  tensor integration tests, and the tutorial end-to-end tests. Run the tutorial
  tests alone with `cargo test --test tutorial_e2e`.
- The 50 programs in `tests/programs/` double as examples: each `.luffy` file has
  an expected `.out` file, and `tests/programs.rs` asserts the interpreter prints
  exactly that. Run one by hand with
  `cargo run -- run tests/programs/41_caesar_cipher.luffy`.
- The tensor tests in `tests/tensors.rs` check `backward()`, `grad()`, and the
  shapes that `Float[...]` and `Int[...]` describe.
- Tests intentionally use only the std library and the pinned Burn version; no
  Python or PyTorch is needed to run them.

## Quick start

Requirements: a recent Rust toolchain (edition 2024; developed on Rust 1.100.1).
The default build enables Burn's `cuda` and `flex` features, so CUDA with
`libdevice` is needed for training on a GPU; running Luffy programs does not need a GPU.

```sh
cargo build --release

# Run a Luffy program
./target/release/luffy run tests/programs/15_fizzbuzz.luffy

# Run the tensor tests
cargo test --test tensors

# Train the phase 1 prototype language model (defaults shown by --help)
./target/release/luffy train --steps 3000 --batch 32 --block 128 --dim 128 \
    --heads 4 --layers 4 --lr 0.001 --seed 1337 --sample 400 \
    --data data/tinyshakespeare.txt --device auto
```

`--device` accepts `auto`, `cuda` or `flex`. `data/tinyshakespeare.txt` is not
committed; pass `--data PATH` to use any plain-text corpus.

## Notes

- Burn is pinned in `Cargo.toml` (`burn = { version = "0.22.1", features = ["cuda", "flex"] }`)
  and `Cargo.lock` pins `llvm-sys` to `231.0.5`; avoid bumping these casually.
- `luffy build` / AOT compilation, LLM-specific APIs and packaging are later phases
  of the plan; today the entry points are `luffy run` and `luffy train`.
