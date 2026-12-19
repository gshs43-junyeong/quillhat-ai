# Quillhat

Quillhat is a small English chat AI that runs on your own Mac. Its model, **Wizard v1.0 flash** (17.3 million parameters), is not built on another model. It started out knowing nothing and was trained on one MacBook for 6 hours and 12 minutes, in Rust.

**[See the intro site](https://quillhat-ai.pages.dev)**

![The Quillhat chat, answering a question about an uploaded file and the meaning of an English word](docs/chat.png)

## Getting started

You need a Mac with Apple silicon and [Rust](https://rustup.rs). Quillhat was built and tested on an M2 MacBook with 8 GB of memory.

```bash
git clone https://github.com/gshs43-junyeong/quillhat-ai.git
cd quillhat-ai
./ai serve
```

The first start takes a few minutes, because the program has to be built. The chat then opens in your browser. From then on, you can also double-click `Quillhat.command` in Finder.

- The page only opens on this Mac, and your chats never leave it.
- Opening `index.html` by itself does not work, because it is not connected to the AI.
- To stop, close the terminal window or press `Ctrl+C`.

## What it can do

- Everyday chat and short, simple writing
- Questions about an English `.txt` file that you upload
- Arithmetic, square roots, powers and the meanings of English words
- Edit a question, get a new answer, listen to answers, download your chats
- Interface in English and Korean (Settings → Language), light and dark theme

To chat in the terminal instead, run `./ai chat`.

## Good to know

- The model is very small and often gets things wrong. Use it for fun, not for anything important.
- It only understands English, knows few facts and forgets the start of a long chat.
- Calculations, word meanings and finding sentences in a file are done by the program, not by the model.
- Asked for its name, it gives the name of the model, Wizard.
- Your ratings are only saved on your Mac, in `data/feedback.jsonl`.

## The model

[![The intro of the model, with a wizard hat drawn from its real parameter values](docs/model.png)](https://quillhat-ai.pages.dev/#model)

| | |
|---|---|
| Design | Transformer, 8 layers, width 384, 6 attention heads |
| Parameters | 17,301,504 (69 MB) |
| Word pieces it knows | 8,192 |
| Reads at once | 512 pieces |
| Training text | About 39.9 million pieces |
| Training time | Training 4 h 50 min, reinforcement learning 1 h 22 min |

Its [page on the intro site](https://quillhat-ai.pages.dev/#model) shows real answers, every training step, exam results and typical mistakes.

## License

| Part | License | Commercial use | Change and share | What you must do |
|---|---|---|---|---|
| Code, chat page, intro site, documents | [MIT](LICENSE) | Yes | Yes | Keep the copyright notice and the license text |
| Model (`models`) | [MIT](LICENSE) | Yes, see below | Yes | Keep the copyright notice and the license text |
| Dictionary (`data/dictionary.txt`) | CC BY 4.0 and the WordNet license | Yes | Yes | Name the sources, say what you changed, and keep [`data/dictionary-license.txt`](data/dictionary-license.txt) |
| Training data | Not in this repository | – | – | Follow the license of each source |

- **No warranty.** Nobody is liable for problems caused by the code or by the model's answers.
- **Check before using the model commercially.** Much of its training text is public data written by other AI models, such as GPT and Llama. The licenses listed are the ones stated by the publishers of the data. Whether the terms of those AI models add further conditions has not been checked.

[NOTICE.md](NOTICE.md) lists every source and what was changed.

## AI disclosure

This project was made with the help of AI. [Claude](https://claude.com), an AI by Anthropic, was used for the code, the chat page, the intro site, the documents and the example chats used in training. A person decided what to build, and both tried out and rated the model.

Much of the other training text was also written by AI models, as listed in [NOTICE.md](NOTICE.md). When you chat, the answers come only from Wizard v1.0 flash and the program on your Mac. No other AI takes part.
