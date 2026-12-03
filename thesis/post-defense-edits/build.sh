#!/usr/bin/env bash
# Builds thesis/post-defense-edits.pdf from post-defense-edits.tex (this folder).
# Auxiliary files go to .build/post-defense-edits and are ignored by Git.
set -euo pipefail
src_dir="$(cd "$(dirname "$0")" && pwd)"
build_dir="$src_dir/../../.build/post-defense-edits"
[ -d "$HOME/texlive/2026/bin/x86_64-linux" ] && export PATH="$HOME/texlive/2026/bin/x86_64-linux:$PATH"
mkdir -p "$build_dir"
cd "$src_dir"
for _ in 1 2; do
  xelatex -interaction=nonstopmode -halt-on-error -output-directory="$build_dir" post-defense-edits.tex >/dev/null \
    || { tail -30 "$build_dir/post-defense-edits.log"; exit 1; }
done
cp "$build_dir/post-defense-edits.pdf" "$src_dir/../post-defense-edits.pdf"
echo "built: thesis/post-defense-edits.pdf"
