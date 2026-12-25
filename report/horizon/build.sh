#!/usr/bin/env bash
# Build the horizon brief: export data from the committed E2 results, compile with TeX Live
# 2024 (latexmk drives pdflatex + bibtex), then lint. Usage: ./build.sh
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/home/ec2-user/texlive/2024/bin/x86_64-linux:$PATH
case "$(command -v pdflatex)" in
  /home/ec2-user/texlive/2024/*) ;;
  *) echo "TeX Live 2024 is not first on PATH" >&2; exit 1 ;;
esac
node export-horizon.mjs "$@"
latexmk -pdf -bibtex -interaction=nonstopmode -halt-on-error -file-line-error horizon.tex
./lint.sh
