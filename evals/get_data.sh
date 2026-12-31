#!/usr/bin/env bash
# Download GitBugs and build data/work/corpus.jsonl. Leaves the reviewed query files alone.
set -euo pipefail
[ -f data/work/corpus.jsonl ] && exit 0
tmp=$(mktemp -d)
git clone -q --depth 1 https://github.com/av9ash/gitbugs "$tmp/gitbugs"
unzip -q "$tmp/gitbugs/ms_vscode_bugs/vscode_bugs.csv.zip" -d "$tmp/csv"
python evals/build_corpus.py "$tmp/csv/vscode_bugs.csv" "$tmp/gitbugs/ms_vscode_bugs/vscode_bugs-combined.csv" --corpus-only
