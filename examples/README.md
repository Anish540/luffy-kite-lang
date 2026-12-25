# Luffy tutorial: first five lessons

Each lesson is a small `.luffy` program with the output it should print in the
matching `.out` file. Run a lesson from the project folder:

```sh
cargo run -- run examples/01_hello.luffy
```

1. `01_hello.luffy` — say hello with `print`, a variable, and an f-string.
2. `02_variables.luffy` — store numbers and do arithmetic.
3. `03_choices.luffy` — choose a path with `if`, `elif`, and `else`.
4. `04_loops.luffy` — repeat work with `for` and `range`, and use a list.
5. `05_functions.luffy` — write functions with `def`, `return`, and a default.

Test all five lessons end to end with:

```sh
cargo test --test tutorial_e2e
```
