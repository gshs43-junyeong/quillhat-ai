"""Prints the licenses of all Rust packages that are built into the program.
    python3 tools/licenses.py [target]     (aarch64-apple-darwin if none is given)"""
import json, pathlib, subprocess, sys
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""
meta = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", sys.argv[1] if len(sys.argv) > 1 else "aarch64-apple-darwin"]))
print("Quillhat is built with these Rust packages. Each keeps its own license.\n")
for p in sorted(meta["packages"], key=lambda p: p["name"]):
    if p["source"] is None:
        continue
    print("=" * 78)
    print(p["name"], p["version"], "-", p["license"] or "see below", "-", p["repository"] or "")
    found = False
    for f in sorted(pathlib.Path(p["manifest_path"]).parent.iterdir()):
        if f.is_file() and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "UNLICENSE")):
            found = True
            print(f"\n--- {f.name}\n\n{f.read_text(errors='replace').strip()}")
    if not found: # The package comes without the text of its license.
        assert "MIT" in (p["license"] or ""), p["name"]
        print(f"\nCopyright (c) {', '.join(p['authors']) or 'the authors of ' + p['name']}\n\n{MIT}")
    print()
