#!/bin/zsh
# Double-click: starts the AI and opens the chat page. Closing this window stops the AI.
cd "${0:A:h}" || exit 1
[[ -f "$HOME/.cargo/env" ]] && source "$HOME/.cargo/env"
print -n '\e]0;Quillhat\a'

fail() {
  print "\n$1"
  [[ -t 0 ]] && read -sk '?Press any key to close.' && print
  exit 1
}
# Only a Quillhat server answers this with its list of models.
wizard_on() { curl -s -m 2 "http://localhost:$1/api/models" | grep -q '^\[.*\]$' }
busy() { nc -z 127.0.0.1 $1 2>/dev/null }

models=(models/*/model.safetensors(N:h:t))
(( $#models )) || fail "There is no trained model yet. Train one first:  ./ai train --hours 2"

port=
first=${WIZARD_PORT:-8080}
for p in {$first..$((first + 9))}; do
  if wizard_on $p; then
    print "Quillhat is already running. Opening the page."
    open "http://localhost:$p/index.html"
    exit 0
  fi
  [[ -z $port ]] && ! busy $p && port=$p
done
[[ -n $port ]] || fail "No free port between $first and $((first + 9))."

print "Starting Quillhat.  Model: ${(j:, :)models}"
print "To stop, close this window or press Ctrl+C.\n"
if [[ -x ./quillhat ]]; then
  ./quillhat serve --port $port # It comes with the download.
elif (( $+commands[cargo] )); then
  ./ai serve --port $port
elif [[ -x target/release/chat-ai ]]; then
  ./target/release/chat-ai serve --port $port
else
  fail "Rust is needed to build the program. Install it from https://rustup.rs"
fi
code=$?
(( code == 0 || code > 128 )) || fail "Quillhat stopped. See the messages above."
