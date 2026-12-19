# Wizard v1.0 flash

A small AI model for simple English conversations, with 17.3 million parameters. It was trained from scratch on one MacBook, in Rust.

영어로 간단한 대화를 하는 작은 AI 모델입니다. 파라미터는 1,730만 개입니다. 다른 모델을 가져오지 않고, 아무것도 모르는 상태에서 맥북 한 대로 6시간 12분 동안 학습시켰습니다.

![소개 사이트의 첫 화면. 모델의 실제 파라미터 값으로 그린 마법사 모자가 있습니다.](docs/intro.png)

## 소개 사이트

`intro.html`을 내려받아 더블클릭하면 열립니다. 실제 대화 예시, 학습 과정, 시험 결과, 자주 하는 실수를 볼 수 있습니다. 한국어와 영어로 볼 수 있습니다.

## 대화해 보기

Apple Silicon 맥과 [Rust](https://rustup.rs)가 필요합니다. M2 맥북(메모리 8GB)에서 만들고 확인했습니다.

```bash
git clone https://github.com/gshs43-junyeong/wizard-ai.git
cd wizard-ai
./ai chat
```

처음에는 프로그램을 만드느라 몇 분 걸립니다. 대화는 맥 밖으로 나가지 않습니다.

```
You:    Hi! How are you today?
Wizard: I'm doing well, thank you! How about you?

You:    What is 12 x 7?
Wizard: The answer is 84.
```

`/file 파일이름.txt`로 영어 텍스트 파일에 대해 물어볼 수 있습니다. `/reset`은 새 대화, `/quit`은 끝내기입니다.

## 알아둘 점

- 아주 작은 모델이라 엉뚱한 답을 자주 합니다. 재미로 쓰고, 중요한 일은 맡기지 마세요.
- 영어만 이해합니다. 사실은 거의 모르고, 긴 대화의 앞부분은 잊습니다.
- 계산, 영어 단어 뜻, 파일에서 문장 찾기는 모델이 아니라 프로그램이 합니다.

## 사양

| | |
|---|---|
| 구조 | 트랜스포머 8층, 폭 384, 어텐션 헤드 6개 |
| 파라미터 | 17,301,504개 (69MB) |
| 아는 글자 조각 | 8,192개 |
| 한 번에 읽는 길이 | 512조각 |
| 학습에 쓴 글 | 약 3,990만 조각 |
| 학습 시간 | 학습 4시간 50분, 강화 학습 1시간 22분 |

## 라이선스

| 대상 | 라이선스 | 상업적 이용 | 수정과 재배포 | 지켜야 할 것 |
|---|---|---|---|---|
| 코드, 소개 사이트, 문서 | [MIT](LICENSE) | 가능 | 가능 | 저작권 표시와 라이선스 문구를 함께 넣기 |
| 모델 (`models`) | [MIT](LICENSE) | 가능 (아래 참고) | 가능 | 저작권 표시와 라이선스 문구를 함께 넣기 |
| 영어 사전 (`data/dictionary.txt`) | CC BY 4.0, WordNet 라이선스 | 가능 | 가능 | 출처와 바꾼 내용을 밝히고 [`data/dictionary-license.txt`](data/dictionary-license.txt)를 함께 넣기 |
| 학습 데이터 | 이 저장소에 없음 | – | – | 원래 출처의 라이선스를 따르기 |

- **보증이 없습니다.** 모델의 답이나 코드를 써서 생긴 문제를 책임지지 않습니다.
- **모델을 상업적으로 쓰기 전에 확인하세요.** 학습한 글의 많은 부분은 GPT, Llama 같은 다른 AI가 쓴 공개 데이터입니다. 여기에는 데이터를 공개한 곳이 밝힌 라이선스를 적었고, 그 AI들의 이용 약관에 다른 조건이 있는지는 확인하지 않았습니다.

데이터별 출처와 바꾼 내용은 [NOTICE.md](NOTICE.md)에 있습니다.

## Claude 활용

코드, 소개 사이트, 문서, 예시 대화는 Anthropic의 AI인 [Claude](https://claude.com)를 활용해 만들었습니다. 무엇을 만들지는 사람이 정했고, 모델을 써 보고 평가하는 일은 함께 했습니다. 대화할 때 나오는 답에는 Claude가 참여하지 않습니다.
