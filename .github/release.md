Quillhat now comes with **Wizard v1.2 flash**, 24.4 million parameters. It is as wide as v1.1 flash, with 12 layers instead of 8. It is the first Wizard taught on a GPU at Kaggle: about 4 hours on plain texts and then conversations, plus 30 minutes of reinforcement learning. On our exam of 1,180 answers it gets 61% right, against 58% for v1.1 flash.

- It says so when it doesn't know, and it comforts you when you tell it something sad.
- It gives in more easily than v1.1 flash when told that a right answer is wrong, and it still gets about three in four fact questions wrong. Use it for fun, not for anything important.
- Wizard v1.2 flash is the first choice in the model menu. The older flash models are under "More models".
- Asked which model it is, Quillhat answers with the model's real name and size.
- The chat no longer has rating buttons: ratings only ever stayed on your Mac.
- A model that is not downloaded is shown as unavailable.
- **Windows:** Quillhat now also runs on 64-bit Windows 10 and later. There the model answers on the processor, without a graphics card.
- **Lite downloads** with only Wizard v1.2 flash, 97 MB instead of 245 MB.
- The intro site compares it with Brandon-Tiny 10M, tiny-lm-chat and Pythia-14M: https://quillhat-ai.pages.dev/#flash_v1.2

**Mac** with Apple silicon, in Terminal:

```bash
curl -fL https://github.com/gshs43-junyeong/quillhat-ai/releases/latest/download/Quillhat-mac.zip -o /tmp/Quillhat.zip && unzip -oq /tmp/Quillhat.zip -d ~ && open ~/Quillhat/Quillhat.command
```

**Windows** 10 or later, 64-bit, in PowerShell:

```powershell
curl.exe -fL https://github.com/gshs43-junyeong/quillhat-ai/releases/latest/download/Quillhat-windows.zip -o "$env:TEMP\Quillhat.zip"; tar -xf "$env:TEMP\Quillhat.zip" -C "$HOME"; & "$HOME\Quillhat\Quillhat.cmd"
```

Each downloads Quillhat (245 MB) to your home folder and opens the chat. Rust is not needed. If you already have Quillhat, the same line updates it and your chats stay. For only Wizard v1.2 flash (97 MB), put `-lite` before `.zip`.
