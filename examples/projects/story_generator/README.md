# Story generator

This example trains a tiny `GPT` model on an original short story and asks it
to continue `Once upon a time`. Run it from the project folder:

```sh
cargo run -- run examples/projects/story_generator/story.luffy
```

It uses the byte-token fixture `story.tokens` in this folder, a `budget` line,
`batch=auto` with `effective=4`, and 30 training steps. Training logs print
first. Then the program prints three stable lines and one line of generated
text:

```text
Story generator
Starts with prompt: True
Has generated text: True

Once upon a time ...
```

The exact generated text changes with the trained weights and backend; the
program checks only that the prompt is kept and that new text was added. To
train longer or sample more, change `steps` or `length` and run the command
again.
