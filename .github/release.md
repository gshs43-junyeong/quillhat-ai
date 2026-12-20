Quillhat now comes with a second model, **Wizard v1.0 novice**. It has 5.2 million parameters, less than a third of Wizard v1.0 flash, and writes about twice as fast. In short everyday chats the two are about equally good. Flash is better at choosing between things and at standing by a correct answer.

- Choose the model in the menu next to the message box. Flash is still the first choice.
- Models that are not on your Mac are shown as unavailable. Wizard sage is planned and does not exist yet.
- Read about novice, with its real answers and mistakes: https://quillhat-ai.pages.dev/#novice

You need a Mac with Apple silicon. Paste this line into Terminal:

```bash
curl -fL https://github.com/gshs43-junyeong/quillhat-ai/releases/latest/download/Quillhat-mac.zip -o /tmp/Quillhat.zip && unzip -oq /tmp/Quillhat.zip -d ~ && open ~/Quillhat/Quillhat.command
```

It downloads Quillhat to your home folder and opens the chat. Rust is not needed. If you already have Quillhat, the same line updates it and your chats stay.
