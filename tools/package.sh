#!/bin/bash
# Builds the downloads, ready to start without Rust: the program, the pages and the models.
#   Quillhat-<system>.zip                all the models
#   Quillhat-<system>-newest.zip         the newest model of each family: v1.2 flash and v1.0 novice
#   Quillhat-<system>-<model>.zip        only that model, as in Quillhat-mac-wizard-v1.1-flash.zip
# <system> is mac, or windows in Git Bash on Windows.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --locked
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) system=windows exe=.exe start=Quillhat.cmd target=x86_64-pc-windows-msvc ;;
  *) system=mac exe= start=Quillhat.command target=aarch64-apple-darwin ;;
esac
python=$(command -v python3 || command -v python)
out=target/package
rm -rf $out && mkdir -p $out

pack() { # the name of the download, then its models
  local name=$1 dir=$out/$1/Quillhat
  shift
  mkdir -p $dir/data $dir/models
  cp $start index.html intro.html LICENSE NOTICE.md $dir/
  cp ${CARGO_TARGET_DIR:-target}/release/chat-ai$exe $dir/quillhat$exe
  cp data/dictionary.txt data/dictionary-license.txt $dir/data/
  for m in "$@"; do cp -R models/$m $dir/models/; done
  find $dir/models -name optimizer.safetensors -delete
  "$python" tools/licenses.py $target > $dir/LICENSES-rust.txt
  if [ $system = windows ]; then
    (cd $out/$name && 7z a -tzip -bd ../$name.zip Quillhat > /dev/null)
  else
    (cd $out/$name && zip -qrX ../$name.zip Quillhat)
  fi
}
all="wizard-v1.0-flash wizard-v1.0-novice wizard-v1.1-flash wizard-v1.2-flash"
pack Quillhat-$system $all
pack Quillhat-$system-newest wizard-v1.2-flash wizard-v1.0-novice
for m in $all; do pack Quillhat-$system-$m $m; done
