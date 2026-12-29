# Text classifier

This example classifies short messages as positive, negative, or neutral using
a readable word-score baseline. Run it from the project folder:

```sh
cargo run -- run examples/projects/text_classifier/classifier.luffy
```

Expected output:

```text
Text classifier (word-score baseline)
I love this bright little lamp -> positive
The bus was slow and broken -> negative
The table has four legs -> neutral
Today felt good and happy -> positive
```

Each message is lowercased, punctuation is removed, and words are counted
against two hand-written word lists. The score is positive, negative, or zero.
This is a teaching baseline, not a trained machine-learning model.

## Trained classifier: blocked for now

A learned classifier is not runnable with the current language because Luffy
only has the next-token `GPT(...)` preset and `train()` optimizes next-token
cross-entropy. There is no classification head, label input, or labeled loss,
and user-defined `model` blocks are only a proposal in `docs/PROPOSALS.md`.
When that proposal is approved and implemented, this project can add a trained
classifier alongside this baseline.
