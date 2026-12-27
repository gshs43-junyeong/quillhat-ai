# Quillhat

Quillhat is a small English chat AI that runs on your own Mac. Its models are not built on other models. They started out knowing nothing and were trained on one MacBook, in Rust:

- **Wizard v1.1 flash** (17.3 million parameters), the newest: trained for 14 hours on 2.5 times as much text as v1.0, plus 80 minutes of reinforcement learning. It remembers what you said earlier and is not easily talked out of a right answer.
- **Wizard v1.0 flash** (17.3 million), the first model, trained for 6 hours and 12 minutes.
- **Wizard v1.0 novice** (5.2 million), smaller and twice as fast, trained for 1 hour and 20 minutes.

**[See the intro site](https://quillhat-ai.pages.dev)**

![The Quillhat chat, answering a question about an uploaded file and the meaning of an English word](docs/chat.png)

## Download

You need a Mac with Apple silicon. Paste this line into Terminal:

```bash
curl -fL https://github.com/gshs43-junyeong/quillhat-ai/releases/latest/download/Quillhat-mac.zip -o /tmp/Quillhat.zip && unzip -oq /tmp/Quillhat.zip -d ~ && open ~/Quillhat/Quillhat.command
```

It downloads Quillhat (154 MB) to the `Quillhat` folder in your home folder and opens the chat in your browser. Next time, double-click `Quillhat.command` in that folder. The same line also updates Quillhat.

You can also get the ZIP file from [Releases](https://github.com/gshs43-junyeong/quillhat-ai/releases/latest). Quillhat is not signed with an Apple developer account, so macOS may block a ZIP file that was downloaded with a browser.

- The page only opens on this Mac, and your chats never leave it.
- Opening `index.html` by itself does not work, because it is not connected to the AI.
- To stop, close the terminal window or press `Ctrl+C`.

### Build it yourself

With [Rust](https://rustup.rs) installed:

```bash
git clone https://github.com/gshs43-junyeong/quillhat-ai.git
cd quillhat-ai
./ai serve
```

Quillhat was built and tested on an M2 MacBook with 8 GB of memory.

## What it can do

- Everyday chat and short, simple writing
- Questions about an English `.txt` file that you upload
- Arithmetic, square roots, powers and the meanings of English words
- Edit a question, get a new answer, listen to answers, download your chats
- Interface in English and Korean (Settings → Language), light and dark theme

To chat in the terminal instead, run `./quillhat chat` in the downloaded folder, or `./ai chat` if you built it yourself.

## Good to know

- The models are very small and often get things wrong. Use them for fun, not for anything important.
- They only understand English, know few facts and forget the start of a long chat.
- Calculations, word meanings and finding sentences in a file are done by the program, not by the models.
- Asked for its name, the AI gives the name of the models, Wizard.
- Your ratings are only saved on your Mac, in `data/feedback.jsonl`.

## The models

[![The intro of Wizard v1.0 flash, with a wizard hat drawn from its real parameter values](docs/model.png)](https://quillhat-ai.pages.dev/#flash_v1.1)

| | Wizard v1.1 flash | Wizard v1.0 flash | Wizard v1.0 novice |
|---|---|---|---|
| Good for | Remembering what you said, standing by a correct answer, simple facts | Choosing between things | Quick, light chat |
| Design | Transformer, 8 layers, width 384, 6 attention heads | The same as v1.1 flash | Transformer, 4 layers, width 256, 4 attention heads |
| Parameters | 17,301,504 (69 MB) | 17,301,504 (69 MB) | 5,243,904 (21 MB) |
| Word pieces it knows | 8,192 | 8,192 | 8,192 |
| Reads at once | 512 pieces | 512 pieces | 512 pieces |
| Training text | About 98.9 million pieces, read 3.4 times | About 39.9 million pieces | The same as v1.0 flash, read about twice |
| Training time | Training 14 h, reinforcement learning 80 min | Training 4 h 50 min, reinforcement learning 1 h 22 min | Training 1 h, reinforcement learning 20 min |
| Writes on an M2 MacBook | About 280 pieces a second | About 280 pieces a second | About 620 pieces a second |
| Our v1.1 exam, 1,180 answers | 58% right | 19% right | 19% right |
| Our v1.0 exam, 160 questions | 140 right | 131 right | 128 right |
| More | [Intro](https://quillhat-ai.pages.dev/#flash_v1.1), [Hugging Face](https://huggingface.co/gshs43-junyeong/wizard-v1.1-flash) | [Intro](https://quillhat-ai.pages.dev/#flash_v1.0), [Hugging Face](https://huggingface.co/gshs43-junyeong/wizard-v1.0-flash) | [Intro](https://quillhat-ai.pages.dev/#novice_v1.0), [Hugging Face](https://huggingface.co/gshs43-junyeong/wizard-v1.0-novice) |

Both exams were run again on 2026-12-27 with the same program. We wrote them ourselves, so they suit the kinds of question the models learned. The v1.0 exam is in the mould of the examples that taught the v1.0 models. The intro site compares the three models with GPT-U-20M-Instruct and GPT-2 small on the same exam.

The intro pages show real answers, the training, exam results and typical mistakes. Choose the model in the menu next to the message box; Wizard v1.1 flash is the first choice, and the older models are under "More models".

## License

| Part | License | Commercial use | Change and share | What you must do |
|---|---|---|---|---|
| Code, chat page, intro site, documents | [MIT](LICENSE) | Yes | Yes | Keep the copyright notice and the license text |
| Models (`models`) | [MIT](LICENSE) | Yes, see below | Yes | Keep the copyright notice and the license text |
| Dictionary (`data/dictionary.txt`) | CC BY 4.0 and the WordNet license | Yes | Yes | Name the sources, say what you changed, and keep [`data/dictionary-license.txt`](data/dictionary-license.txt) |
| Training data | Not in this repository | – | – | Follow the license of each source |

- **No warranty.** Nobody is liable for problems caused by the code or by the answers of the models.
- **Check before using the models commercially.** Much of their training text is public data written by other AI models, such as GPT and Llama. The licenses listed are the ones stated by the publishers of the data. Whether the terms of those AI models add further conditions has not been checked.

[NOTICE.md](NOTICE.md) lists every source and what was changed.

## AI disclosure

This project was made with the help of AI. [Claude](https://claude.com), an AI by Anthropic, was used for the code, the chat page, the intro site, the documents and the example chats used in training. A person decided what to build and tried out the models. Both that person and Claude rated answers.

Much of the other training text was also written by AI models, as listed in [NOTICE.md](NOTICE.md). When you chat, the answers come only from the Wizard model you chose and the program on your Mac. No other AI takes part.
