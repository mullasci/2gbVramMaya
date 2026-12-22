#!/bin/bash
# lib/gguf_py.sh - llama.cpp's gguf-py at 3cf03257 (the commit Maya's setup.py pins, and the fork's llama.cpp build),
# fetched alone into $MB/llama.cpp-3cf0325/gguf-py, where the drivers find it without MAYA_GGUF_PY. Light: a partial
# clone (no file contents but gguf-py's) and a sparse checkout. Downloads from GitHub.
set -eu
: "${MB:=$HOME/maya-bench}"
C=3cf03257f219afbe7334045ff7c6a06ac68c627d
D="$MB/llama.cpp-3cf0325"
mkdir -p "$MB"
if [ ! -d "$D/.git" ]; then
    git clone -q --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp "$D"
fi
git -C "$D" sparse-checkout set gguf-py
git -C "$D" checkout -q "$C"
[ "$(git -C "$D" rev-parse HEAD)" = "$C" ] && [ -d "$D/gguf-py/gguf" ]
echo "gguf-py ready: $D/gguf-py (llama.cpp $C)"
