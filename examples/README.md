# Luffy tutorial: ten lessons

Each lesson is a small `.luffy` program with the output it should print in the
matching `.out` file. Run a lesson from the project folder:

```sh
cargo run -- run examples/01_hello.luffy
cargo run -- run examples/lessons/06_lists.luffy
```

Lessons 1 to 5 live in `examples/`:

1. `01_hello.luffy` — say hello with `print`, a variable, and an f-string.
2. `02_variables.luffy` — store numbers and do arithmetic.
3. `03_choices.luffy` — choose a path with `if`, `elif`, and `else`.
4. `04_loops.luffy` — repeat work with `for` and `range`, and use a list.
5. `05_functions.luffy` — write functions with `def`, `return`, and a default.

Lessons 6 to 10 live in `examples/lessons/`:

6. `06_lists.luffy` — store many values in a list and loop over them.
7. `07_strings.luffy` — slice, split, join, and clean up text.
8. `08_tensors.luffy` — make tensors and check their shapes.
9. `09_tokens_and_model.luffy` — load byte tokens and build a tiny `GPT` model.
10. `10_train_and_sample.luffy` — train with `batch=auto` under a `budget` and sample text.

Lessons 9 and 10 read the tiny original story fixture
`examples/lessons/story.tokens`. Lesson 10 also prints training progress lines
before its three result lines; the `.out` file lists only the lines printed by
the program itself. To see the raw generated text, add `print(story)` at the
end of lesson 10.

Test all ten lessons end to end with:

```sh
cargo test --test tutorial_e2e
```
