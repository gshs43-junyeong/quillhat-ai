# Licenses and sources

This page says what you may do with each part of this repository. It is a summary: the license texts themselves are what counts.

## What is covered

| Part | License | Use, also commercial | Change and share | What you must do |
|---|---|---|---|---|
| Code (`src`, `ai`, `Quillhat.command`, `tools`, `Cargo.*`), `index.html`, `intro.html`, `site`, documents | [MIT](LICENSE) | Yes | Yes | Keep the copyright notice and the license text |
| Models (`models/wizard-v1.1-flash`, `models/wizard-v1.0-flash`, `models/wizard-v1.0-novice`) | [MIT](LICENSE) | Yes, see the note below | Yes | Keep the copyright notice and the license text |
| Dictionary (`data/dictionary.txt`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the WordNet license | Yes | Yes | Name both sources, say what you changed, and keep [`data/dictionary-license.txt`](data/dictionary-license.txt). Do not use the name of Princeton in advertising |
| Training data | Not in this repository | – | – | Get it from its source, under the license given there |

Everything comes **as is, without any warranty**. The models make many mistakes. Do not rely on their answers.

**Before commercial use of the models:** much of their training text was written by other AI models (see the table below). The licenses listed are the ones that the publishers of the datasets state. Nobody has checked for you whether the terms of those AI models add further conditions.

## Dictionary

A shortened version of [Open English WordNet 2026](https://en-word.net), © the Open English WordNet team, derived from [Princeton WordNet](https://wordnet.princeton.edu/). Changes: definitions were selected and shortened, and the meanings of three words were written by hand.

## Training data of Wizard v1.1 flash

Wizard v1.1 flash learned from all the text of Wizard v1.0 (see the next table) and from this:

| Dataset | Stated license | Who wrote the text | What was used and changed |
|---|---|---|---|
| [SODA](https://huggingface.co/datasets/allenai/soda), Allen Institute for AI | CC BY 4.0 | InstructGPT | About 160,000 dialogues of the train file, balanced by mood. Names were replaced. 3,000 of the test file are used for testing only |
| [Conversation Chronicles](https://huggingface.co/datasets/jihyoung/ConversationChronicles), Jihyoung Jang et al. | CC BY 4.0 | AI models | About 22,000 sessions. Speaker labels were replaced |
| [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), Lennart Finke et al. | MIT | GPT-4o mini | Short stories, a request was added to each |
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), Hugging Face | Apache 2.0 | AI models | Train file: short questions with the first paragraph of their answers |

Facts, chats about remembering, feelings, standing by an answer and unknown things, and the new example answers for reinforcement learning were made for this project with the help of Claude.

## Training data of Wizard v1.0 flash and novice

Both models learned from the same text.

| Dataset | Stated license | Who wrote the text | What was used and changed |
|---|---|---|---|
| [SODA](https://huggingface.co/datasets/allenai/soda), Allen Institute for AI | CC BY 4.0 | InstructGPT | Validation file only. Names were replaced, and questions about files were made from its stories |
| [Synthetic-Persona-Chat](https://huggingface.co/datasets/google/Synthetic-Persona-Chat), Google | CC BY 4.0 | An AI model | Names were replaced |
| [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k), Hugging Face | Apache 2.0 | Llama 3.1 70B Instruct | Short greetings and questions |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), Ronen Eldan and Yuanzhi Li | CDLA-Sharing 1.0 | GPT-4 | Validation file only. Short stories were selected, and a request was added to each |
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), Hugging Face | Apache 2.0 | AI models | Test file only. Short questions with the first paragraph of their answers |

The basic chats in `src/starter_chats.txt` and the example answers for reinforcement learning were made for this project with the help of Claude.

## AI disclosure

The code, the chat page, the intro site, the documents and the example chats were made with [Claude](https://claude.com), an AI by Anthropic. A person decided what to build and tried out the models. Both that person and Claude rated answers. Claude takes no part when you chat with the models.
