# Proposals

Proposals are designs only. Nothing here works until the human approves it and
a later change implements it with tests.

## 2026-12-30 — User-defined `model` blocks (keyword `model`)

**Status:** proposed, not implemented. Needs human approval.

**Goal:** let a learner write the shape of a small transformer instead of only
calling the built-in `GPT(...)` preset. The keyword list goes from 19 to 20,
which stays within the "about 20" target in `AGENTS.md`. Existing programs do
not change.

### Syntax

```luffy
model Name(vocab=256, context=128, dim=64, layers=2, heads=4, seed=1337):
    embed = Embedding(vocab, dim)
    blocks = []
    for _ in range(layers):
        blocks.append(Block(dim, heads))
    norm = LayerNorm(dim)
    head = Linear(dim, vocab, tied=embed)

    def forward(tokens):
        x = embed(tokens)
        for block in blocks:
            x = block(x, causal=True)
        x = norm(x)
        return head(x)
```

- `model` is the only new keyword. It starts a block like `def`. The settings
  after the name are optional and have the same defaults as `GPT(...)`.
- Inside the block, the first part stores layers on the model. The allowed
  layer calls are `Embedding`, `Block`, `LayerNorm`, and `Linear`. `tied=embed`
  shares the embedding weights with the output head, as `GPT(...)` does.
- The block must define `def forward(tokens)` and return logits with shape
  `[batch, time, vocab]`. Calling `Name(...)` creates a model value that
  `train`, `sample`, `trainable` checks, and the memory planner accept.
- The memory planner reads the layer list before training starts, so it can
  estimate weights, gradients, optimizer state, and activations without
  running `forward`. An unknown layer or a missing `forward` gives a normal
  Luffy error with a one-line `fix:`.
- Checkpoints record the source of the model block (name and settings) so a
  changed block cannot silently load old weights.
- `GPT(...)` stays as a shortcut for the built-in preset. The byte tokenizer,
  `tokens`, `train`, `sample`, `budget`, and `batch=auto` keep their current
  meaning.

### Example program 1: a small transformer written out

```luffy
budget ram=4GB, vram=2GB

data = tokens("stories.tokens", context=32)

model StoryTeller(vocab=256, context=32, dim=32, layers=1, heads=2):
    embed = Embedding(vocab, dim)
    block = Block(dim, heads)
    norm = LayerNorm(dim)
    head = Linear(dim, vocab, tied=embed)

    def forward(tokens):
        x = embed(tokens)
        x = block(x, causal=True)
        x = norm(x)
        return head(x)

story = StoryTeller()
train(story, data, steps=200, batch=auto, lr=0.001, checkpoint=100, checkpoint_dir="checkpoints/story")
print(sample(story, prompt="Once", length=80, seed=1))
```

### Example program 2: defaults and a loop over blocks

```luffy
data = tokens("notes.tokens", context=16)

model Mini(context=16):
    embed = Embedding(vocab, dim)
    blocks = []
    for _ in range(layers):
        blocks.append(Block(dim, heads))
    head = Linear(dim, vocab, tied=embed)

    def forward(tokens):
        x = embed(tokens)
        for block in blocks:
            x = block(x, causal=True)
        return head(x)

tiny = Mini()
train(tiny, data, steps=20, batch=2, lr=0.01, checkpoint=20, checkpoint_dir="checkpoints/mini")
print(len(sample(tiny, prompt="a", length=20, seed=2)))
```

### Open questions for approval

1. Approve `model` as the 20th keyword and the block shape above.
2. Confirm that `Block(dim, heads)` is enough for the first version, or name
   the layer pieces a beginner should see (`Attention`, `MLP`) instead.
3. Confirm that a `model` block is next-token only for 1.0 (the current
   `train` interface), with other task heads deferred.

### Open questions for interpreter testing (2026-12-30)

1. Should `print()` with no arguments be an error, or should it print an
   empty line? (Currently an empty line is printed.)
2. Should an empty program (a file with no statements) be an error, or is
   it valid? (Currently it is valid.)
3. Should list literals with mixed element types (for example
   `[1, "two", [3]]`) be an error, or stay valid? (Currently they are
   valid.)
