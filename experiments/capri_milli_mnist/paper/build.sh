#!/bin/sh
# Rebuilds the paper: its figures and tables from the runs (python/paper_figures.py), then by LuaLaTeX the English
# paper.pdf and its translations paper-french.pdf and paper-russian.pdf, which share the figures.
#
#   ./build.sh                 figures and the three PDFs
#   ./build.sh --pdf-only      the PDFs from the figures already made
#   ./build.sh --clean         removes the figures, the PDFs and LaTeX's files
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
papers="paper paper-french paper-russian"
case "${1:-}" in
    --clean)
        for paper in $papers; do
            latexmk -C "$paper.tex" >/dev/null
            rm -f "$paper.bbl" "build-$paper.log"
        done
        rm -rf figures
        exit 0
        ;;
    --pdf-only) ;;
    "") (cd ../python && uv run paper_figures.py) ;;
    *)
        echo "usage: $0 [--pdf-only | --clean]" >&2
        exit 2
        ;;
esac
for paper in $papers; do
    latexmk -lualatex -interaction=nonstopmode -halt-on-error "$paper.tex" >"build-$paper.log" 2>&1 || {
        tail -40 "build-$paper.log" >&2
        exit 1
    }
    echo "$here/$paper.pdf"
done
