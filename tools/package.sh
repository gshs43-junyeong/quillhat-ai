#!/bin/zsh
# Builds Quillhat-mac.zip: the program, the models and the pages, ready to start without Rust.
set -e
cd "${0:A:h}/.."
cargo build --release --locked
out=target/package
rm -rf $out && mkdir -p $out/Quillhat/{data,models}
cp Quillhat.command index.html intro.html LICENSE NOTICE.md $out/Quillhat/
cp ${CARGO_TARGET_DIR:-target}/release/chat-ai $out/Quillhat/quillhat
cp data/dictionary.txt data/dictionary-license.txt $out/Quillhat/data/
cp -R models/wizard-v1.0-{flash,novice} models/wizard-v1.1-flash $out/Quillhat/models/
find $out/Quillhat/models -name optimizer.safetensors -delete
python3 tools/licenses.py > $out/Quillhat/LICENSES-rust.txt
cd $out && zip -qrX Quillhat-mac.zip Quillhat
