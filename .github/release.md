Quillhat now comes with **Wizard v1.1 flash**. It has the same 17.3 million parameters as v1.0 flash, but it was taught again from scratch: for 14 hours on 2.5 times as much text, then 80 minutes of reinforcement learning. On our exam of 1,180 answers it gets 58% right, against 19% for v1.0 flash.

- It remembers what you told it earlier in the chat, and it is not easily talked out of a right answer.
- It knows more simple facts, but still gets about two of three wrong. Use it for fun, not for anything important.
- Wizard v1.1 flash is the first choice in the model menu. The v1.0 models are under "More models".
- A name you give in the chat ("My name is Sam.") is now remembered for the rest of the chat.
- The intro site compares it with v1.0 and with two other small models: https://quillhat-ai.pages.dev/#flash_v1.1

You need a Mac with Apple silicon. Paste this line into Terminal:

```bash
curl -fL https://github.com/gshs43-junyeong/quillhat-ai/releases/latest/download/Quillhat-mac.zip -o /tmp/Quillhat.zip && unzip -oq /tmp/Quillhat.zip -d ~ && open ~/Quillhat/Quillhat.command
```

It downloads Quillhat to your home folder and opens the chat. Rust is not needed. If you already have Quillhat, the same line updates it and your chats stay.
