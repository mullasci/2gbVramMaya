#!/bin/bash
# lib/venv.sh - the Python environment the tests run in: $MB/venv, a venv of its own, separate from the .venv that
# Maya's setup makes for running the engine, with the packages Maya's CI installs for its tests
# (.github/workflows/tests.yml, job "python"). Run once before m1.sh, after the performance tests (it downloads from
# PyPI). It installs nothing system-wide.
#
#   lib/venv.sh            make it (or check it)
#   lib/venv.sh --extra    also the optional packages that let a few more tests run instead of skipping: openai
#                          (plan, section 11 item 4; node and poppler are system packages: your decision)
set -eu
: "${MB:=$HOME/maya-bench}"
V="$MB/venv"
mkdir -p "$MB"
if [ ! -x "$V/bin/python" ]; then
    python3 -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null || {
        echo "Python 3.10+ with venv and ensurepip is needed: sudo apt-get install -y python3 python3-venv python3-pip" >&2
        exit 1
    }
    python3 -m venv "$V"
fi
"$V/bin/python" -m pip install --quiet --upgrade pip
"$V/bin/python" -m pip install --quiet numpy jinja2 regex pyyaml tqdm psutil 'jsonschema>=4.18,<5'
if [ "${1:-}" = "--extra" ]; then
    "$V/bin/python" -m pip install --quiet openai
fi
"$V/bin/python" -m pip freeze > "$MB/venv-freeze.txt"
echo "test venv ready: $V ($("$V/bin/python" --version)); package list in $MB/venv-freeze.txt"
