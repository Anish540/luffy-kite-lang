# Tiny chat-style sampler

This example trains a tiny `GPT` model on a short `User:` / `Luffy:` dialogue
fixture and prints one sampled continuation per prompt. Run it from the project
folder:

```sh
cargo run -- run examples/projects/chat_sampler/chat.luffy
```

Training logs print first. Then the program prints two prompt/response pairs:

```text
you> hello
bot> ...
you> who are you
bot> ...
```

The prompt comes from a fixed list because Luffy has no keyboard-input builtin
yet, and the model is a 21K-parameter byte model trained for 30 steps, so the
replies are chat-style continuations rather than real answers. The fixture
`chat.tokens` is an original tiny dialogue file; no external chat dataset is
used. Change the `prompts` list or the `steps` and `length` settings to try more.
