#!/bin/sh
# Rebuilds the paper: its figures and tables from the runs (python/paper_figures.py), then paper.pdf by LuaLaTeX.
#
#   ./build.sh                 figures and PDF
#   ./build.sh --pdf-only      the PDF from the figures already made
#   ./build.sh --clean         removes the figures, the PDF and LaTeX's files
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
case "${1:-}" in
    --clean)
        latexmk -C paper.tex >/dev/null
        rm -rf figures paper.bbl build.log
        exit 0
        ;;
    --pdf-only) ;;
    "") (cd ../python && uv run paper_figures.py) ;;
    *)
        echo "usage: $0 [--pdf-only | --clean]" >&2
        exit 2
        ;;
esac
latexmk -lualatex -interaction=nonstopmode -halt-on-error paper.tex >build.log 2>&1 || {
    tail -40 build.log >&2
    exit 1
}
echo "$here/paper.pdf"
