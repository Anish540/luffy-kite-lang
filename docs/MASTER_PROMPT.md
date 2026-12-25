# Luffy: master prompt
Save this file as `docs/MASTER_PROMPT.md` in the repository. In each new agent session, say: "Read AGENTS.md and docs/MASTER_PROMPT.md, then continue from docs/PROGRESS.md." Work on one phase at a time.

## 1. What we are building

Luffy is a small programming language that reads like Python and runs at C++ speed for tensor work. It is used to build and train small language models (LLMs) from scratch on low-spec PCs.

- **Core promise:** before training starts, Luffy tells the user whether the model fits their memory. If it fits, Luffy picks the batch size, precision and checkpointing. If it does not, Luffy explains why and suggests changes.
- **Target user PC:** 8 GB RAM, 4-core CPU, at most 4 GB VRAM.
- **Developer PC:** AMD Ryzen 7 7800X3D, NVIDIA RTX 5070 Ti (16 GB), 32 GB RAM, Ubuntu on WSL 2. Build here, but test low-spec behaviour by limiting memory (for example, `.wslconfig` at 8 GB and 4 processors) before claiming it works on low-spec PCs.
- **Speed goal:** within 20% of an equivalent C++ program for training (reference: LibTorch). Ordinary loops run in an interpreter until the release compiler exists (after 1.0), so do not promise C++ speed for them yet.

## 2. Stack (fixed unless the human approves a change)

- **Implementation language:** Rust, stable toolchain installed with rustup.
- **Tensor engine:** Burn. Pin one exact version in `Cargo.toml` and record it in `docs/DECISIONS.md`. All Burn calls live in `src/tensor/` only.
- **GPU:** Burn's CUDA backend (through CubeCL). **CPU fallback:** Burn's Flex backend.
- **Correctness reference:** PyTorch, used only in tests and benchmarks. It is never a runtime dependency.
- **Out of scope for version 1:** class inheritance, macros, async, a package manager, and compatibility with Python libraries.

## 3. Language rules (version 1)

### Ease of learning (the top priority)

A beginner should write a useful program in their first hour, and learn the rest one step at a time.

1. **One obvious way.** Each task has one standard syntax. Do not add a second way to do the same thing.
2. **Small core.** Aim for about 20 keywords. Adding a keyword or new syntax needs the human's approval and three example programs that a beginner could read without a manual.
3. **Reads like English.** Use plain words and Python's names where they exist: `print`, `len`, `range`, `list`, `str`, `int`, `float`.
4. **Defaults first.** Every setting has a sensible default. `train model on data` works without any configuration.
5. **Types are optional.** The compiler infers types. Shape annotations like `Float[batch, time]` are allowed but never required.
6. **Tensors are hidden at first.** Beginners work with `model`, `train` and `sample`. Lower-level tensor code comes in a later lesson.
7. **No punctuation clutter.** Indentation, no semicolons, no braces.
8. **Errors teach.** Each error says what went wrong in plain English, shows the line, and gives a one-line example of the fix.
9. **Automatic memory and budget.** Users never think about memory. If no `budget` line exists, Luffy reads the PC's RAM and VRAM and uses that.

### Syntax

- File extension `.luffy`. Command-line tool `luffy`, with `luffy run file.luffy` and, later, `luffy build --release`.
- Indentation-based blocks, `def`, `for`, `while`, `if`/`elif`/`else`, lists, and f-strings.
- Memory is managed by automatic reference counting. Users never write borrow-checker code.
- Built-in LLM vocabulary: `model`, `text`, `train`, `sample`. Advanced names such as `tokens`, `checkpoint` and `budget` appear in later lessons.
- `batch = auto` picks the largest batch that fits the budget.
- Presets such as `GPT(layers=6, dim=384)` give beginners a ready-made model. Writing a model from scratch is a later lesson.

Intended shape of a beginner program (not yet working; the target for Phases 2 to 4):

```
print("Hello, Luffy!")

data = text("stories.txt")
model = GPT(layers=6, dim=384)
train model on data for 20000 steps
print(sample(model, "Once upon a time", length=100))
```

Advanced version, after the first lessons (also a target):

```
budget ram=6GB, vram=4GB

model Mine(vocab=8000, dim=384, layers=6):
    embed = Embedding(vocab, dim)
    blocks = [Block(dim) for _ in range(layers)]
    head = Linear(dim, vocab, tied=embed)

    def forward(tokens: Int[batch, time]) -> Float[batch, time, vocab]:
        x = embed(tokens)
        for block in blocks:
            x = block(x)
        return head(x)

data = tokens("stories.bin", context=256)
train Mine() on data:
    steps = 20000
    batch = auto
    checkpoint every 500
```

## 4. Repository layout

Create this in Phase 0. Start with one crate and split it only in Phase 5, after the human approves.

```
luffy/
  AGENTS.md              rules for coding agents
  docs/
    MASTER_PROMPT.md     this file
    DECISIONS.md         each decision: date, choice, reason
    PROGRESS.md          current phase, tasks done, open questions, next task
  src/
    lexer/  parser/  types/  interp/  tensor/  train/  memory/  cli/
  examples/              .luffy sample programs
  tests/                 golden tests: .luffy input plus expected output
  benches/               benchmarks, each with the command that reproduces it
```

## 5. How to work (every session)

1. Read `AGENTS.md`, this file, `docs/PROGRESS.md` and `docs/DECISIONS.md`.
2. Find the current phase in `PROGRESS.md`. Work only on that phase.
3. Propose the next task in a short plan: files to change, tests to add, and the expected result. Wait for approval if the change touches more than 3 files, adds a dependency, or changes a decision.
4. Implement one small task at a time. Write or update a test with each change.
5. Run and report `cargo fmt --check`, `cargo clippy -- -D warnings` and `cargo test`. Paste the real results. Never say a check passed unless it did.
6. Update `docs/PROGRESS.md`. Record any decision in `docs/DECISIONS.md`.
7. Commit with a clear message. Never commit datasets, checkpoints, API keys, or the `target/` folder.

Rules:

- Never delete or weaken a test to make it pass. If a test looks wrong, explain why and ask.
- Never guess a Burn API. Read the documentation for the pinned version on docs.rs, or its source.
- Ask before adding a dependency. State why it is needed and its licence.
- Avoid `unsafe` unless the human approves it. If it is used, explain why in a comment next to it.
- Explain each new Rust concept in one or two plain sentences when first used.
- After two failed attempts at the same error, stop. Summarise what you tried and ask.
- Measure before optimising. Put benchmark results in `docs/PROGRESS.md` with the command that produced them.

## 6. Phases

Each phase lists its goal, its tasks and its exit test. A phase is finished only when the exit test passes and the human signs off in `PROGRESS.md`.

### Phase 0: Setup (December 2026, before January)

**Goal:** a working environment and repository.

- Confirm WSL 2 with Ubuntu 24.04. `nvidia-smi` shows the RTX 5070 Ti. CUDA toolkit 12.x is installed inside WSL, with no Linux NVIDIA driver.
- Install rustup, and VS Code with the WSL and rust-analyzer extensions.
- Create the repository and the files in section 4, starting with `AGENTS.md`, `DECISIONS.md` and `PROGRESS.md`.
- Run Burn's text-generation example, reduced to fit the machine.
- Write three sample `.luffy` programs by hand in `examples/`. Do not write a compiler yet.

**Exit test:** the Burn example runs, and the three sample programs exist. The human signs off.

### Phase 1: Learn and prototype (January to February 2027)

**Goal:** prove the training loop in plain Burn, with no Luffy code yet.

- Build a Rust program that trains a character-level transformer of about 1 million parameters on a small text file. Start on CPU, then move to CUDA.
- Log the loss every 100 steps. Save a checkpoint, reload it, and check that the output matches for the same seed.
- Generate 200 characters from the trained model.
- Note in `DECISIONS.md` which parts were hardest to set up.

**Exit test:** the loss falls clearly over the run. The model generates readable fragments. Reloading a checkpoint reproduces the same output. Do not start the lexer or parser.

### Phase 2: Parser and interpreter (March to April 2027)

**Goal:** run Luffy source code. Tensors are not needed yet.

- Lexer that emits indentation tokens.
- Parser for variables, numbers, strings, `if`/`else`, `for` over lists, `def` with `return`, lists, and f-strings.
- Tree-walking interpreter.
- Error messages with file, line and column, plus a suggested fix for the ten most common mistakes. Each message follows the "errors teach" rule in section 3.
- The `luffy run file.luffy` command.
- Write the first five lessons of the tutorial as programs (no tensors yet). Test them on three people who have never programmed. Record in `PROGRESS.md` where each one got stuck, and fix the language or the error message, not the person.

**Exit test:** 50 golden tests in `tests/` produce the expected output. Error tests check the message text and location. At least two of the three testers finish lessons 1 to 5 in under one hour.

### Phase 3: Types, shapes and tensors (May to July 2027)

**Goal:** tensor values with checked shapes and automatic gradients.

- Type inference for numbers, strings, lists and functions.
- Tensor types with shape parameters. Shape checks happen at compile time where possible.
- Wrap Burn in `src/tensor/` only: create, matmul, add, softmax, layer norm, embedding and cross-entropy.
- `backward()` on a loss, with gradients accessible to Luffy code.
- A benchmark: the same small model in Luffy and in a C++ LibTorch program.

**Exit test:** gradients match PyTorch within a relative tolerance of 1e-4 for each operation (proposed; the human confirms it). A shape mismatch gives a clear error. Benchmark numbers go in `PROGRESS.md`. If Luffy is more than 20% slower than C++, record the gap and ask before continuing.

### Phase 4: Training built-ins (August to September 2027)

**Goal:** train a small LLM with a few lines of Luffy.

- `model` blocks for transformers, with tied weights.
- `tokens("file", context=N)` reading memory-mapped token files.
- A tokenizer. Ask the human to choose between a byte-level tokenizer and BPE before starting.
- `train` with AdamW, a learning-rate schedule, checkpoints every N steps, and resume.
- `sample` for generating text.

**Exit test:** a 10-million-parameter model trains on TinyStories. The dataset is downloaded by a script and never committed. Killing the process and resuming from a checkpoint continues without a jump in loss. The human approves the sample output.

### Phase 5: Memory planner (October to November 2027)

**Goal:** Luffy fits the training to the user's budget.

- Parse and enforce `budget ram=..., vram=...`.
- An estimator for weights, gradients, optimiser state and activations. Check it against measured peak memory. Target: within 15%.
- `batch = auto`: find the largest batch that fits, and use gradient accumulation to reach the requested effective batch size.
- Choose gradient checkpointing automatically when needed.
- When the model does not fit, show a breakdown of memory use and two suggestions.
- Split into several crates only after the human approves.

**Exit test:** peak memory stays under the budget with an 8 GB RAM limit (WSL) and a 4 GB VRAM limit (a real or simulated limit). The estimator is within 15%.

### Phase 6: Release 1.0 (December 2027)

**Goal:** a new user can train a model.

- Windows and Linux binaries on GitHub Releases, with an install script.
- A ten-lesson tutorial, from `print("Hello")` to training and sampling a model. The first lesson takes under 10 minutes, and the whole course under 30 minutes from download to a trained model.
- Three examples: a story generator, a text classifier, and a tiny chat-style sampler.
- Language reference and an index of error messages.
- Public repository. The human chooses the licence (MIT, Apache-2.0, or both).

**Exit test:** someone who has not seen the project trains a model within 30 minutes, with no help.

### After 1.0 (2028 onward, not scheduled)

Write a new section here before starting any of these:

- LLVM release compiler for `luffy build --release`.
- 8-bit optimiser.
- LoRA and QLoRA: adapt an existing 4-bit model, without training from scratch.
- Export to GGUF, the model format used by llama.cpp.

## 7. Decisions the human makes

Always stop and ask before:

- Changing the stack, or any decision in `DECISIONS.md`.
- Choosing the licence.
- Adding a dependency.
- Splitting the code into several crates.
- Accepting a benchmark that misses its target.
- Deleting data, history or tests.

## 8. End of each session

Update `docs/PROGRESS.md` with: the current phase, tasks finished, tests passing, open questions, and the next task. Keep it under 40 lines.
