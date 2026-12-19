#!/bin/zsh
# Double-click: starts the AI and opens the chat page. Closing this window stops the AI.
cd "${0:A:h}" || exit 1
[[ -f "$HOME/.cargo/env" ]] && source "$HOME/.cargo/env"
print -n '\e]0;Quillhat\a'

fail() {
  print "\n$1"
  [[ -t 0 ]] && read -sk '?아무 키나 누르면 끝납니다.' && print
  exit 1
}
# Only a Quillhat server answers this with its list of models.
wizard_on() { curl -s -m 2 "http://localhost:$1/api/models" | grep -q '^\[.*\]$' }
busy() { nc -z 127.0.0.1 $1 2>/dev/null }

models=(models/*/model.safetensors(N:h:t))
(( $#models )) || fail "아직 학습된 모델이 없습니다. 먼저 학습하세요:  ./ai train --hours 2"

port=
first=${WIZARD_PORT:-8080}
for p in {$first..$((first + 9))}; do
  if wizard_on $p; then
    print "Quillhat이 이미 켜져 있어서 화면만 엽니다."
    open "http://localhost:$p/index.html"
    exit 0
  fi
  [[ -z $port ]] && ! busy $p && port=$p
done
[[ -n $port ]] || fail "쓸 수 있는 포트가 없습니다 ($first~$((first + 9)))."

print "Quillhat을 켜는 중입니다.  모델: ${(j:, :)models}"
print "끝내려면 이 창을 닫거나 Ctrl+C를 누르세요.\n"
if (( $+commands[cargo] )); then
  ./ai serve --port $port
elif [[ -x target/release/chat-ai ]]; then
  ./target/release/chat-ai serve --port $port
else
  fail "Rust가 없어서 프로그램을 만들 수 없습니다. https://rustup.rs 에서 설치하세요."
fi
code=$?
(( code == 0 || code > 128 )) || fail "Quillhat이 멈췄습니다. 위의 내용을 확인하세요."
