# Luffy projects

Three small runnable projects. Run each command from the project root:

| Project | Command | What it shows |
| --- | --- | --- |
| [Story generator](story_generator/README.md) | `cargo run -- run examples/projects/story_generator/story.luffy` | Train a tiny `GPT` and continue a story prompt. |
| [Text classifier](text_classifier/README.md) | `cargo run -- run examples/projects/text_classifier/classifier.luffy` | A readable word-score baseline; trained classification is blocked until model blocks exist. |
| [Chat-style sampler](chat_sampler/README.md) | `cargo run -- run examples/projects/chat_sampler/chat.luffy` | Sample chat-style replies from a tiny model. |

Each folder has its own `README.md` with expected output or output pattern.
The tiny `.tokens` files here are original toy fixtures, not datasets.
